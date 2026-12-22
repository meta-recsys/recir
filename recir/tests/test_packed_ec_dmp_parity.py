# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Trains a toy model with a packed EC through RecIR's `compile_hdp_step` and
through TorchRec's DMP, whose EC sharder uses index dedup and packed
JaggedTensors, and checks that the two agree after every step.

The two pack differently: TorchRec packs one buffer per sharding group, RecIR
one per table. The test therefore compares each feature's rows, materialized or
gathered from the packed buffer, rather than the packed buffers themselves.

RecIR's TBE path never divides sparse gradients by the world size, so it matches
DMP only with TorchRec's gradient division off (`set_gradient_division(False)`),
as XSM's trainer config sets it.

Tests train FP32 tables, and FP16 tables whose TBE writes BF16 rows. Comparisons
use `assert_close`'s default tolerances for each tensor's dtype."""

import random
from copy import deepcopy
from typing import cast

import torch
from fbgemm_gpu.split_embedding_configs import EmbOptimType, SparseType
from recir.compiler.runtime import sync_device_state_to_torch
from recir.distributed.sharding_plan import EmbeddingShardingPlan, EmbeddingShardingType
from recir.ops.fake.packed_ec import patch_ec_for_packed_tracing
from recir.tests.tbe_test_utils import (
    assert_close,
    dense_sgd,
    flatten_batch,
    local_rows,
    sharded_dmp,
    TracingRowWiseAdagrad,
)
from recir.training.compile import (
    compile_hdp_step,
    RecirCompileSpec,
    RecirMode,
    TBESparseConfig,
)
from torch import nn
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torchrec.distributed.comm_ops import set_gradient_division
from torchrec.distributed.embedding import EmbeddingCollectionSharder
from torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.distributed.model_parallel import DistributedModelParallel
from torchrec.distributed.sharding_plan import row_wise
from torchrec.distributed.types import ModuleSharder
from torchrec.modules.embedding_configs import DataType, EmbeddingConfig
from torchrec.modules.embedding_modules import EmbeddingCollection
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

_KEYS: tuple[str, ...] = ("f0", "f1", "f2")
_DIM: int = 8
_LEARNING_RATE: float = 0.1
_EPS: float = 1.0e-8
# Table name -> (rows, features, the IDs its features draw from). Few IDs per
# table, spread over both row-wise shards, so features repeat IDs within and
# across themselves.
_TABLES: dict[str, tuple[int, tuple[str, ...], tuple[int, ...]]] = {
    "table_a": (64, ("f0", "f1"), (1, 5, 9, 30, 33, 40, 47, 63)),
    "table_b": (32, ("f2",), (0, 7, 16, 31)),
}
# Per step and rank: the batch's rows and each key's ID count. Step 0 is the
# trace batch: its sizes exceed 1 and differ within a rank, so every traced size
# gets its own symbol. Later steps change every size, ranks get uneven batches,
# and step 2 gives a rank no IDs for one key.
_STEP_SIZES: tuple[tuple[tuple[int, tuple[int, ...]], ...], ...] = (
    ((2, (5, 7, 3)), (3, (4, 10, 6))),
    ((4, (9, 2, 11)), (2, (3, 3, 5))),
    ((3, (0, 6, 4)), (5, (12, 1, 7))),
)


class _Model(nn.Module):
    def __init__(self, device: torch.device, data_type: DataType) -> None:
        super().__init__()
        self.ec = EmbeddingCollection(
            tables=[
                EmbeddingConfig(
                    name=name,
                    embedding_dim=_DIM,
                    num_embeddings=rows,
                    feature_names=list(features),
                    data_type=data_type,
                )
                for name, (rows, features, _) in _TABLES.items()
            ],
            device=device,
        )
        self.dense = nn.Linear(_DIM, 4, device=device)

    def forward(
        self, *inputs: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        *per_key_ids, lengths = inputs
        # Per-key sizes from the inputs' shapes, which the trace keeps symbolic.
        features = KeyedJaggedTensor(
            keys=list(_KEYS),
            values=torch.cat(per_key_ids),
            lengths=lengths,
            length_per_key=[ids.shape[0] for ids in per_key_ids],
        )
        embeddings = self.ec(features)
        losses = []
        named = {}
        for index, key in enumerate(_KEYS):
            jt = embeddings[key]
            materialized = jt.materialize()
            gathered = jt.packed_values()[jt.reverse_indices()]
            losses.append(
                self.dense(materialized.values().float()).square().sum()
                + (index + 1) * gathered.float().square().sum()
            )
            named[f"{key}.values"] = materialized.values()
            named[f"{key}.lengths"] = materialized.lengths()
            named[f"{key}.gathered"] = gathered
        return torch.stack(losses), named


def _batch(rank: int, step: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    """Each key's IDs, then the KJT lengths, with some rows empty."""
    rows, counts = _STEP_SIZES[step][rank]
    rng = random.Random(1000 * step + rank)
    pools = {key: ids for _, keys, ids in _TABLES.values() for key in keys}
    per_key_ids = []
    lengths = []
    for key, count in zip(_KEYS, counts):
        per_key_ids.append(
            torch.tensor(
                [rng.choice(pools[key]) for _ in range(count)],
                dtype=torch.int64,
                device=device,
            )
        )
        cuts = sorted(rng.randint(0, count) for _ in range(rows - 1))
        lengths += [end - start for start, end in zip([0, *cuts], [*cuts, count])]
    return (*per_key_ids, torch.tensor(lengths, dtype=torch.int64, device=device))


class _PackedEcDmpParityTest(DTensorTestBase):
    def _run_training(self, data_type: DataType, output_dtype: torch.dtype) -> None:
        """Train tables of ``data_type`` whose TBE writes ``output_dtype``."""
        torch.manual_seed(0)
        device = torch.device(f"cuda:{self.rank}")
        recir_model = _Model(device, data_type)
        dmp_model = deepcopy(recir_model)
        table_fqns = [f"ec.embeddings.{name}.weight" for name in _TABLES]
        initial_tables = {
            fqn: recir_model.get_parameter(fqn).detach().clone() for fqn in table_fqns
        }

        self.assertEqual(patch_ec_for_packed_tracing(recir_model, output_dtype), 1)
        # Citrine C2: foreach=True for multi-tensor execution.
        dense_optimizer = torch.optim.SGD(
            recir_model.dense.parameters(), lr=_LEARNING_RATE, foreach=True
        )
        sparse_optimizer = TracingRowWiseAdagrad(list(recir_model.ec.parameters()))
        train_step = compile_hdp_step(
            recir_model,
            dense_optimizer,
            sparse_optimizer,
            _batch(self.rank, 0, device),
            RecirCompileSpec(
                mode=RecirMode.HDP_GPU,
                device=device,
                world_size=self.world_size,
                rank=self.rank,
                embedding_plan=EmbeddingShardingPlan(
                    sharding_map={
                        fqn: EmbeddingShardingType.ROW_WISE for fqn in table_fqns
                    }
                ),
                dense_style="replicate",
                use_legacy_compile=True,
                # The model builds the KJT, so it is the forward root that a
                # packed EC needs.
                tbe_sparse_config=TBESparseConfig(
                    use_index_dedup=True, forward_root_fqn=""
                ),
            ),
            flatten_batch=flatten_batch,
        )

        set_gradient_division(False)
        self.addCleanup(set_gradient_division, True)
        sharder = EmbeddingCollectionSharder(
            fused_params={
                "optimizer": EmbOptimType.EXACT_ROWWISE_ADAGRAD,
                "learning_rate": _LEARNING_RATE,
                "eps": _EPS,
                "output_dtype": SparseType.from_dtype(output_dtype),
                # Both sides round FP16 updates to nearest, so they agree.
                "stochastic_rounding": False,
            },
            use_index_dedup=True,
            use_packed_jagged_tensor=True,
        )
        dmp = sharded_dmp(
            dmp_model,
            "ec",
            cast(ModuleSharder[nn.Module], sharder),
            {
                name: row_wise(compute_kernel=EmbeddingComputeKernel.FUSED.value)
                for name in _TABLES
            },
            initial_tables,
            device,
        )
        dmp_dense_optimizer = dense_sgd(dmp, _LEARNING_RATE)

        for step in range(len(_STEP_SIZES)):
            batch = _batch(self.rank, step, device)
            losses, named = train_step(
                recir_model, dense_optimizer, sparse_optimizer, *batch
            )
            sync_device_state_to_torch(train_step)

            dmp_dense_optimizer.zero_grad()
            expected_losses, expected_named = dmp(*batch)
            expected_losses.sum().backward()
            dmp_dense_optimizer.step()

            assert_close(losses, expected_losses.detach(), f"loss at step {step}")
            self.assertEqual(named.keys(), expected_named.keys())
            for name, expected in expected_named.items():
                assert_close(named[name], expected.detach(), f"{name} at step {step}")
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
        for name, (rows, _, _) in _TABLES.items():
            fqn = f"ec.embeddings.{name}.weight"
            local_weight = local_rows(dmp_state[fqn])
            assert local_weight is not None
            offset, expected_weight = local_weight
            block = -(-rows // self.world_size)
            self.assertEqual(offset, self.rank * block)
            weight = recir_model.get_parameter(fqn)
            assert_close(weight, expected_weight, f"{fqn} after step {step}")
            local_sum = local_rows(dmp_optimizer_state[fqn][f"{name}.momentum1"])
            assert local_sum is not None
            _, expected_sum = local_sum
            assert_close(
                sparse_optimizer.state[weight]["sum"].flatten(),
                expected_sum.flatten(),
                f"{fqn} row-wise Adagrad state after step {step}",
            )
        for name, parameter in recir_model.dense.named_parameters():
            assert_close(
                parameter, dmp_state[f"dense.{name}"], f"dense.{name} after step {step}"
            )


class PackedEcDmpParityOneGpuTest(_PackedEcDmpParityTest):
    @property
    def world_size(self) -> int:
        return 1

    @skip_if_lt_x_gpu(1)
    @with_comms
    def test_fp32_tables_match_dmp(self) -> None:
        self._run_training(DataType.FP32, torch.float32)

    @skip_if_lt_x_gpu(1)
    @with_comms
    def test_fp16_tables_writing_bf16_match_dmp(self) -> None:
        self._run_training(DataType.FP16, torch.bfloat16)


class PackedEcDmpParityTwoGpuTest(_PackedEcDmpParityTest):
    @property
    def world_size(self) -> int:
        return 2

    @skip_if_lt_x_gpu(2)
    @with_comms
    def test_fp32_tables_match_dmp(self) -> None:
        self._run_training(DataType.FP32, torch.float32)

    @skip_if_lt_x_gpu(2)
    @with_comms
    def test_fp16_tables_writing_bf16_match_dmp(self) -> None:
        self._run_training(DataType.FP16, torch.bfloat16)
