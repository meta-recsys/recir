# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Helpers for tests that compile embedding bag collections with the TBE sparse
transform."""

from collections.abc import Callable
from typing import overload

import torch
from recir.distributed.sharding_plan import EmbeddingShardingPlan
from recir.region_transforms.base import RegionTransform
from recir.region_transforms.tbe_sparse_embedding import TBESparseEmbeddingTransform
from torch import nn
from torch.distributed.tensor import DeviceMesh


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
