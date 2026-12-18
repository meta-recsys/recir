# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Trains a toy model with a row-wise and a table-wise table in one EBC through
RecIR's `compile_hdp_step`, on the legacy compile path, and through TorchRec's
DMP, and checks that the two agree after every step.

RecIR's TBE path never divides sparse gradients by the world size, so it matches
DMP only with TorchRec's gradient division off (`set_gradient_division(False)`),
as XSM's trainer config sets it."""

import random
from copy import deepcopy
from typing import cast

import torch
from fbgemm_gpu.split_embedding_configs import EmbOptimType
from recir.compiler.runtime import sync_device_state_to_torch
from recir.distributed.sharding_plan import EmbeddingShardingPlan, EmbeddingShardingType
from recir.ops.fake.kjt import patch_ebc_for_tracing
from recir.tests.tbe_test_utils import (
    assert_close,
    dense_sgd,
    flatten_batch,
    local_rows,
    sharded_dmp,
)
from recir.training.compile import (
    compile_hdp_step,
    RecirCompileSpec,
    RecirMode,
    TBESparseConfig,
)
from recir.training.optim import TensorLRRowWiseAdagrad
from torch import nn
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torchrec.distributed.comm_ops import set_gradient_division
from torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
from torchrec.distributed.model_parallel import DistributedModelParallel
from torchrec.distributed.sharding_plan import row_wise, table_wise
from torchrec.distributed.types import ModuleSharder
from torchrec.modules.embedding_configs import DataType, EmbeddingBagConfig
from torchrec.modules.embedding_modules import EmbeddingBagCollection
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

_KEYS: tuple[str, ...] = ("f0", "f1", "f2")
_DIM: int = 8
_LEARNING_RATE: float = 0.1
_EPS: float = 1.0e-8
# Table name -> (rows, features). `row_wise` splits its rows over every rank,
# and the last rank owns `table_wise`.
_TABLES: dict[str, tuple[int, tuple[str, ...]]] = {
    "row_wise": (40, ("f0", "f1")),
    "table_wise": (24, ("f2",)),
}
# Per step and rank: the batch's rows and each key's ID count. Step 0 is the
# trace batch: its sizes exceed 1 and differ within a rank, so every traced size
# gets its own symbol. Later steps change every size, and ranks get uneven
# batches.
_STEP_SIZES: tuple[tuple[tuple[int, tuple[int, ...]], ...], ...] = (
    ((2, (5, 7, 3)), (3, (4, 10, 6))),
    ((4, (9, 2, 11)), (2, (3, 3, 5))),
    ((3, (1, 6, 4)), (5, (12, 1, 7))),
)


class _Model(nn.Module):
    def __init__(
        self, device: torch.device, weighted: bool, data_type: DataType
    ) -> None:
        super().__init__()
        self.ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name=name,
                    embedding_dim=_DIM,
                    num_embeddings=rows,
                    feature_names=list(features),
                    data_type=data_type,
                )
                for name, (rows, features) in _TABLES.items()
            ],
            is_weighted=weighted,
            device=device,
        )
        self.dense = nn.Linear(len(_KEYS) * _DIM, 4, device=device)

    def forward(
        self, values: torch.Tensor, lengths: torch.Tensor, *weights: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        pooled = self.ebc(
            KeyedJaggedTensor(
                keys=list(_KEYS),
                values=values,
                lengths=lengths,
                weights=weights[0] if weights else None,
            )
        ).values()
        return self.dense(pooled).square().sum(dim=1), {"pooled": pooled}


def _batch(
    rank: int, step: int, device: torch.device, weighted: bool
) -> tuple[torch.Tensor, ...]:
    """The IDs, the KJT lengths with some bags empty and, for a weighted EBC,
    a weight per ID."""
    rows, counts = _STEP_SIZES[step][rank]
    rng = random.Random(1000 * step + rank)
    pools = {key: table_rows for table_rows, keys in _TABLES.values() for key in keys}
    ids, lengths = [], []
    for key, count in zip(_KEYS, counts, strict=True):
        ids += [rng.randrange(pools[key]) for _ in range(count)]
        cuts = sorted(rng.randint(0, count) for _ in range(rows - 1))
        lengths += [end - start for start, end in zip([0, *cuts], [*cuts, count])]
    batch = (
        torch.tensor(ids, dtype=torch.int64, device=device),
        torch.tensor(lengths, dtype=torch.int64, device=device),
    )
    if not weighted:
        return batch
    weights = [rng.uniform(0.5, 1.5) for _ in ids]
    return (*batch, torch.tensor(weights, dtype=torch.float32, device=device))


class _EbcDmpParityTest(DTensorTestBase):
    def _run_training(
        self,
        weighted: bool,
        data_type: DataType,
        use_experimental_tbe: bool = False,
    ) -> None:
        torch.manual_seed(0)
        device = torch.device(f"cuda:{self.rank}")
        recir_model = _Model(device, weighted, data_type)
        dmp_model = deepcopy(recir_model)
        table_fqns = {name: f"ebc.embedding_bags.{name}.weight" for name in _TABLES}
        initial_tables = {
            fqn: recir_model.get_parameter(fqn).detach().clone()
            for fqn in table_fqns.values()
        }
        owner = self.world_size - 1

        self.assertEqual(patch_ebc_for_tracing(recir_model), 1)
        # Citrine C2: foreach=True for multi-tensor execution.
        dense_optimizer = torch.optim.SGD(
            recir_model.dense.parameters(), lr=_LEARNING_RATE, foreach=True
        )
        sparse_optimizer = TensorLRRowWiseAdagrad(
            list(recir_model.ebc.parameters()),
            lr_tensor=torch.tensor(_LEARNING_RATE),
            eps=_EPS,
            weight_decay=0.0,
            stochastic_rounding=False,
        )
        train_step = compile_hdp_step(
            recir_model,
            dense_optimizer,
            sparse_optimizer,
            _batch(self.rank, 0, device, weighted),
            RecirCompileSpec(
                mode=RecirMode.HDP_GPU,
                device=device,
                world_size=self.world_size,
                rank=self.rank,
                embedding_plan=EmbeddingShardingPlan(
                    sharding_map={
                        table_fqns["row_wise"]: EmbeddingShardingType.ROW_WISE,
                        table_fqns["table_wise"]: EmbeddingShardingType.TABLE_WISE,
                    },
                    table_wise_rank_map={table_fqns["table_wise"]: owner},
                ),
                dense_style="replicate",
                use_legacy_compile=True,
                tbe_sparse_config=TBESparseConfig(
                    use_experimental_tbe=use_experimental_tbe
                ),
            ),
            flatten_batch=flatten_batch,
        )

        set_gradient_division(False)
        self.addCleanup(set_gradient_division, True)
        sharder = EmbeddingBagCollectionSharder(
            fused_params={
                "optimizer": EmbOptimType.EXACT_ROWWISE_ADAGRAD,
                "learning_rate": _LEARNING_RATE,
                "eps": _EPS,
                "stochastic_rounding": False,
                "use_experimental_tbe": use_experimental_tbe,
            }
        )
        fused = EmbeddingComputeKernel.FUSED.value
        dmp = sharded_dmp(
            dmp_model,
            "ebc",
            cast(ModuleSharder[nn.Module], sharder),
            {
                "row_wise": row_wise(compute_kernel=fused),
                "table_wise": table_wise(rank=owner, compute_kernel=fused),
            },
            initial_tables,
            device,
        )
        dmp_dense_optimizer = dense_sgd(dmp, _LEARNING_RATE)

        for step in range(len(_STEP_SIZES)):
            batch = _batch(self.rank, step, device, weighted)
            losses, named = train_step(
                recir_model, dense_optimizer, sparse_optimizer, *batch
            )
            sync_device_state_to_torch(train_step)

            dmp_dense_optimizer.zero_grad()
            expected_losses, expected_named = dmp(*batch)
            expected_losses.sum().backward()
            dmp_dense_optimizer.step()

            assert_close(losses, expected_losses.detach(), f"loss at step {step}")
            assert_close(
                named["pooled"],
                expected_named["pooled"].detach(),
                f"pooled embeddings at step {step}",
            )
            self._assert_states_match(recir_model, sparse_optimizer, dmp, step)

    def _assert_states_match(
        self,
        recir_model: _Model,
        sparse_optimizer: torch.optim.Optimizer,
        dmp: DistributedModelParallel,
        step: int,
    ) -> None:
        dmp_state = dmp.state_dict()
        dmp_optimizer_state = dmp.fused_optimizer.state_dict()["state"]
        for name in _TABLES:
            fqn = f"ebc.embedding_bags.{name}.weight"
            weight = recir_model.get_parameter(fqn)
            local = local_rows(dmp_state[fqn])
            if local is None:
                # A table-wise table's other ranks hold no rows.
                self.assertEqual(weight.shape[0], 0, fqn)
                continue
            _, expected_weight = local
            assert_close(weight, expected_weight, f"{fqn} after step {step}")
            momentum = local_rows(dmp_optimizer_state[fqn][f"{name}.momentum1"])
            assert momentum is not None
            assert_close(
                sparse_optimizer.state[weight]["sum"].flatten(),
                momentum[1].flatten(),
                f"{fqn} row-wise Adagrad state after step {step}",
            )
        for name, parameter in recir_model.dense.named_parameters():
            assert_close(
                parameter, dmp_state[f"dense.{name}"], f"dense.{name} after step {step}"
            )


class EbcDmpParityOneGpuTest(_EbcDmpParityTest):
    @property
    def world_size(self) -> int:
        return 1

    @skip_if_lt_x_gpu(1)
    @with_comms
    def test_weighted_training_matches_dmp(self) -> None:
        self._run_training(weighted=True, data_type=DataType.FP32)

    @skip_if_lt_x_gpu(1)
    @with_comms
    def test_fp16_training_matches_dmp(self) -> None:
        self._run_training(weighted=False, data_type=DataType.FP16)

    @skip_if_lt_x_gpu(1)
    @with_comms
    def test_fp16_weighted_training_matches_dmp(self) -> None:
        self._run_training(weighted=True, data_type=DataType.FP16)


class EbcDmpParityTwoGpuTest(_EbcDmpParityTest):
    @property
    def world_size(self) -> int:
        return 2

    @skip_if_lt_x_gpu(2)
    @with_comms
    def test_weighted_training_matches_dmp(self) -> None:
        self._run_training(weighted=True, data_type=DataType.FP32)

    @skip_if_lt_x_gpu(2)
    @with_comms
    def test_fp16_training_matches_dmp(self) -> None:
        self._run_training(weighted=False, data_type=DataType.FP16)

    @skip_if_lt_x_gpu(2)
    @with_comms
    def test_fp16_weighted_training_matches_dmp(self) -> None:
        self._run_training(weighted=True, data_type=DataType.FP16)

    @skip_if_lt_x_gpu(2)
    @with_comms
    def test_tbe_v2_forward_matches_dmp(self) -> None:
        self._run_training(
            weighted=False, data_type=DataType.FP16, use_experimental_tbe=True
        )
