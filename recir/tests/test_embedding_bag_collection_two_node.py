# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""TBE training with table-row-wise tables on two emulated nodes of two GPUs,
through the legacy compile path (no Inductor)."""

from copy import deepcopy

import torch
from recir.api import compile, sync_device_state_to_torch
from recir.distributed.parallel_mode import HybridParallel
from recir.distributed.sharding_plan import (
    EmbeddingShardingPlan,
    EmbeddingShardingType,
    row_block,
)
from recir.ops.fake.kjt import patch_ebc_for_tracing
from recir.tests.tbe_test_utils import (
    tbe_sparse_transform_factory,
    TracingRowWiseAdagrad,
)
from torch import nn
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torchrec.modules.embedding_configs import EmbeddingBagConfig, PoolingType
from torchrec.modules.embedding_modules import EmbeddingBagCollection
from torchrec.optim.rowwise_adagrad import RowWiseAdagrad
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


_EMBEDDING_DIM: int = 4
# Rows and placement of each table on two nodes of two ranks: the sharding
# type, and the node of a table-row-wise table or the owner of a table-wise
# one. Node 1 holds the MEAN table and the 1-row `node_1_short`, which leaves
# rank 3 an empty block.
_TABLES: dict[str, tuple[int, EmbeddingShardingType, int]] = {
    "node_0_sum": (17, EmbeddingShardingType.TABLE_ROW_WISE, 0),
    "node_1_mean": (16, EmbeddingShardingType.TABLE_ROW_WISE, 1),
    "node_1_short": (1, EmbeddingShardingType.TABLE_ROW_WISE, 1),
    "owned": (9, EmbeddingShardingType.TABLE_WISE, 3),
    "spread": (11, EmbeddingShardingType.ROW_WISE, 0),
}
# Each rank's batch size on uneven iterations, and on iteration 3, which
# leaves ranks without bags. Every rank's first batch has at least 2 rows: the
# trace makes batch dims of 0 or 1 rows constants.
_UNEVEN_BATCH_SIZES: tuple[int, ...] = (2, 3, 4, 2)
_ZERO_BAG_BATCH_SIZES: tuple[int, ...] = (0, 3, 4, 2)


class _TwoNodeModel(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name=name,
                    embedding_dim=_EMBEDDING_DIM,
                    num_embeddings=rows,
                    feature_names=[name],
                    pooling=PoolingType.MEAN if "mean" in name else PoolingType.SUM,
                )
                for name, (rows, _placement, _slot) in _TABLES.items()
            ],
            device=device,
        )

    def forward(self, values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.ebc(
            KeyedJaggedTensor(keys=list(_TABLES), values=values, lengths=lengths)
        ).values()


def _two_node_plan(model: nn.Module) -> EmbeddingShardingPlan:
    placements = {
        fqn: _TABLES[fqn.split(".")[-2]][1:] for fqn, _ in model.named_parameters()
    }

    def slots(sharding_type: EmbeddingShardingType) -> dict[str, int]:
        return {
            fqn: slot
            for fqn, (placed, slot) in placements.items()
            if placed == sharding_type
        }

    return EmbeddingShardingPlan(
        sharding_map={fqn: placed for fqn, (placed, _slot) in placements.items()},
        table_wise_rank_map=slots(EmbeddingShardingType.TABLE_WISE),
        table_row_wise_group_map=slots(EmbeddingShardingType.TABLE_ROW_WISE),
        table_row_wise_group_size=2,
    )


def _two_node_batch(
    rank: int, iteration: int, device: torch.device
) -> tuple[torch.Tensor, ...]:
    """Uneven batch sizes on even iterations, uniform ones on odd, and on
    iteration 3 ranks without bags."""
    batch_size = (
        _ZERO_BAG_BATCH_SIZES[rank]
        if iteration == 3
        else 3
        if iteration % 2
        else _UNEVEN_BATCH_SIZES[rank]
    )
    generator = torch.Generator().manual_seed(100 * rank + iteration)
    values, lengths = [], []
    for rows, _placement, _slot in _TABLES.values():
        feature_lengths = torch.randint(0, 4, (batch_size,), generator=generator)
        lengths.append(feature_lengths)
        values.append(
            torch.randint(0, rows, (int(feature_lengths.sum()),), generator=generator)
        )
    coefficient = torch.randn(
        batch_size, len(_TABLES) * _EMBEDDING_DIM, generator=generator
    )
    return tuple(
        tensor.to(device)
        for tensor in (torch.cat(values), torch.cat(lengths), coefficient)
    )


class EmbeddingBagCollectionTwoNodeTest(DTensorTestBase):
    """Two emulated nodes of two GPUs each, with table-row-wise tables."""

    @property
    def world_size(self) -> int:
        return 4

    @skip_if_lt_x_gpu(4)
    @with_comms
    def test_tbe_two_node_training_matches_global_eager(self) -> None:
        torch.manual_seed(0)
        device = torch.device(f"cuda:{self.rank}")
        reference = _TwoNodeModel(device)
        compiled = deepcopy(reference)
        self.assertEqual(patch_ebc_for_tracing(compiled), 1)
        compiled_optimizer = TracingRowWiseAdagrad(list(compiled.parameters()))
        reference_optimizer = RowWiseAdagrad(reference.parameters(), lr=0.1, eps=1.0e-8)
        embedding_plan = _two_node_plan(compiled)

        @compile(
            parallel_mode=HybridParallel(
                dense_style="replicate",
                embedding_plan=embedding_plan,
                sparse_transform_factory=tbe_sparse_transform_factory(embedding_plan),
            ),
        )
        def train_step(
            model: nn.Module,
            optimizer: torch.optim.Optimizer,
            *inputs: torch.Tensor,
        ) -> torch.Tensor:
            output = model(*inputs[:-1])
            (output * inputs[-1]).sum().backward()
            optimizer.step()
            return output.detach()

        iteration_count = 4
        for iteration in range(iteration_count):
            inputs = _two_node_batch(self.rank, iteration, device)
            compiled_optimizer.zero_grad()
            actual_output = train_step(
                compiled,
                compiled_optimizer,
                *inputs,
                last_train_step=iteration == iteration_count - 1,
            )
            sync_device_state_to_torch(train_step)
            expected_output = reference(*inputs[:-1]).detach()
            reference_optimizer.zero_grad()
            losses = []
            for rank in range(self.world_size):
                rank_inputs = _two_node_batch(rank, iteration, device)
                losses.append((reference(*rank_inputs[:-1]) * rank_inputs[-1]).sum())
            torch.stack(losses).sum().backward()
            reference_optimizer.step()

            torch.testing.assert_close(
                actual_output, expected_output, msg=f"iteration {iteration}"
            )
            compiled_parameters = dict(compiled.named_parameters())
            for name, reference_parameter in reference.named_parameters():
                first_row, rows = row_block(
                    reference_parameter.shape[0],
                    embedding_plan.row_ranks(name, self.world_size),
                    self.rank,
                )
                torch.testing.assert_close(
                    compiled_parameters[name],
                    reference_parameter[first_row : first_row + rows],
                    atol=1.0e-5,
                    rtol=1.0e-5,
                    msg=f"rank-local update mismatch: {name}",
                )
