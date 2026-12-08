# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Helpers for tests that compile embedding collections with the TBE sparse
transform, and for tests that compare its training with TorchRec DMP's."""

from collections.abc import Callable, Mapping
from typing import overload

import torch
import torch.distributed as dist
from recir.distributed.sharding_plan import EmbeddingShardingPlan
from recir.region_transforms.base import RegionTransform
from recir.region_transforms.tbe_sparse_embedding import TBESparseEmbeddingTransform
from torch import nn
from torch.distributed._shard.sharded_tensor import ShardedTensor
from torch.distributed.distributed_c10d import _get_default_group
from torch.distributed.tensor import DeviceMesh
from torchrec.distributed.model_parallel import DistributedModelParallel
from torchrec.distributed.sharding_plan import (
    construct_module_sharding_plan,
    ParameterShardingGenerator,
)
from torchrec.distributed.types import ModuleSharder, ShardingEnv, ShardingPlan


class TracingRowWiseAdagrad(torch.optim.Optimizer):
    """Row-wise Adagrad settings and `sum` state for the TBE transform, which
    runs the update inside the compiled step; `step` only calls the closure."""

    def __init__(self, parameters: list[nn.Parameter]) -> None:
        super().__init__(
            parameters,
            {
                "lr": 0.1,
                "eps": 1.0e-8,
                "weight_decay": 0.0,
                "stochastic_rounding": False,
            },
        )
        for parameter in parameters:
            self.state[parameter]["sum"] = torch.zeros(
                (parameter.shape[0], 1),
                device=parameter.device,
            )

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        return closure() if closure is not None else None


def tbe_sparse_transform_factory(
    embedding_plan: EmbeddingShardingPlan,
) -> Callable[[set[str], DeviceMesh, nn.Module], RegionTransform]:
    """A `HybridParallel` sparse transform factory: the TBE transform with
    ``embedding_plan``, without stochastic rounding."""

    def create(
        fqns: set[str], mesh: DeviceMesh, module: nn.Module
    ) -> TBESparseEmbeddingTransform:
        return TBESparseEmbeddingTransform(
            fqns,
            mesh,
            module,
            embedding_plan=embedding_plan,
            stochastic_rounding=False,
        )

    return create


def flatten_batch(
    batch: tuple[torch.Tensor, ...], global_loss_denom: bool
) -> tuple[torch.Tensor, ...]:
    """A `compile_hdp_step` batch flattener for batches that are flat already."""
    del global_loss_denom
    return batch


def assert_close(actual: torch.Tensor, expected: torch.Tensor, what: str) -> None:
    torch.testing.assert_close(
        actual, expected, msg=lambda message: f"{what}: {message}"
    )


def local_rows(tensor: ShardedTensor) -> tuple[int, torch.Tensor] | None:
    """The first global row and the rows of this rank's shard, if it has one."""
    shards = tensor.local_shards()
    if not shards:
        return None
    (shard,) = shards
    return shard.metadata.shard_offsets[0], shard.tensor


def sharded_dmp(
    model: nn.Module,
    module: str,
    sharder: ModuleSharder[nn.Module],
    table_shardings: Mapping[str, ParameterShardingGenerator],
    tables: Mapping[str, torch.Tensor],
    device: torch.device,
) -> DistributedModelParallel:
    """DMP of ``model`` that shards the tables of its submodule ``module`` by
    ``table_shardings`` with ``sharder``, on one node of every rank. Each
    table starts from the global rows that ``tables`` gives by FQN."""
    world_size = dist.get_world_size()
    dmp = DistributedModelParallel(
        model,
        env=ShardingEnv.from_process_group(_get_default_group()),
        device=device,
        plan=ShardingPlan(
            {
                module: construct_module_sharding_plan(
                    model.get_submodule(module),
                    dict(table_shardings),
                    local_size=world_size,
                    world_size=world_size,
                    device_type=device.type,
                )
            }
        ),
        sharders=[sharder],
    )
    state = dmp.state_dict()
    with torch.no_grad():
        for fqn, table in tables.items():
            local = local_rows(state[fqn])
            if local is not None:
                offset, shard = local
                shard.copy_(table[offset : offset + shard.shape[0]])
    return dmp


def dense_sgd(dmp: DistributedModelParallel, lr: float) -> torch.optim.SGD:
    """SGD over the parameters of ``dmp``'s `dense` submodule."""
    # Citrine C2: foreach=True for multi-tensor execution.
    return torch.optim.SGD(
        [parameter for name, parameter in dmp.named_parameters() if "dense" in name],
        lr=lr,
        foreach=True,
    )
