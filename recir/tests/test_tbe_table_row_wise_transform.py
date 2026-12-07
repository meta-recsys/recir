# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""The TBE transform end to end on four gloo ranks, CPU.

Each rank keeps its row block of every table, runs the transform's inner
rewrite, joint trace and routing, and executes one training step. Outputs and
updated rows are checked against TorchRec's EBC trained with row-wise Adagrad
on the global batch. Each process group's members must issue the same
collectives.
"""

import os
import tempfile
import unittest
from collections import OrderedDict
from datetime import timedelta
from typing import Any
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn as nn
from functorch import make_fx
from recir.distributed.sharding_plan import (
    EmbeddingShardingPlan,
    EmbeddingShardingType,
    row_block,
)
from recir.ops.fake.kjt import patch_ebc_for_tracing
from recir.region_transforms.tbe_sparse_embedding import TBESparseEmbeddingTransform
from recir.tests.collective_test_utils import issued_collectives
from torch.distributed.tensor import DeviceMesh
from torchrec.distributed.test_utils.multi_process import MultiProcessTestBase
from torchrec.modules.embedding_configs import EmbeddingBagConfig, PoolingType
from torchrec.modules.embedding_modules import EmbeddingBagCollection
from torchrec.optim.rowwise_adagrad import RowWiseAdagrad
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


_WORLD_SIZE: int = 4
_LOCAL_SIZE: int = 2
_DIM: int = 4
# By table: rows, pooling, placement and its node or owner rank.
_Tables = dict[str, tuple[int, PoolingType, EmbeddingShardingType, int]]
# Two nodes of two ranks. `n1_short`'s one row leaves rank 3 an empty block.
_TWO_NODE_TABLES: _Tables = {
    "n0_sum": (17, PoolingType.SUM, EmbeddingShardingType.TABLE_ROW_WISE, 0),
    "n1_mean": (16, PoolingType.MEAN, EmbeddingShardingType.TABLE_ROW_WISE, 1),
    "n1_short": (1, PoolingType.SUM, EmbeddingShardingType.TABLE_ROW_WISE, 1),
    "owned": (9, PoolingType.SUM, EmbeddingShardingType.TABLE_WISE, 3),
    "owned2": (4, PoolingType.MEAN, EmbeddingShardingType.TABLE_WISE, 0),
    "spread": (11, PoolingType.SUM, EmbeddingShardingType.ROW_WISE, 0),
}
# One row-wise group: `full` covers MEAN over row-wise, `short`'s 3 rows leave
# rank 3 an empty block.
_ROW_WISE_TABLES: _Tables = {
    "full": (16, PoolingType.MEAN, EmbeddingShardingType.ROW_WISE, 0),
    "short": (3, PoolingType.SUM, EmbeddingShardingType.ROW_WISE, 0),
}
# Each step's batch size on each rank: uniform, uneven, one empty rank, and no
# bags anywhere.
_BATCH_SIZES: tuple[tuple[int, ...], ...] = (
    (3, 3, 3, 3),
    (2, 3, 4, 2),
    (2, 0, 3, 1),
    (0, 0, 0, 0),
)
_Batch = tuple[torch.Tensor, ...]


class _Model(nn.Module):
    def __init__(self, tables: _Tables) -> None:
        super().__init__()
        self.feature_keys: list[str] = list(tables)
        self.ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name=name,
                    embedding_dim=_DIM,
                    num_embeddings=rows,
                    feature_names=[name],
                    pooling=pooling,
                )
                for name, (rows, pooling, _placement, _slot) in tables.items()
            ],
            device=torch.device("cpu"),
        )

    def forward(self, values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.ebc(
            KeyedJaggedTensor(keys=self.feature_keys, values=values, lengths=lengths)
        ).values()


def _plan(model: nn.Module, tables: _Tables) -> EmbeddingShardingPlan:
    sharding_map: dict[str, EmbeddingShardingType] = {}
    owners: dict[str, int] = {}
    nodes: dict[str, int] = {}
    for fqn, _parameter in model.named_parameters():
        _rows, _pooling, placement, slot = tables[fqn.split(".")[-2]]
        sharding_map[fqn] = placement
        if placement == EmbeddingShardingType.TABLE_WISE:
            owners[fqn] = slot
        elif placement == EmbeddingShardingType.TABLE_ROW_WISE:
            nodes[fqn] = slot
    return EmbeddingShardingPlan(
        sharding_map=sharding_map,
        table_wise_rank_map=owners,
        table_row_wise_group_map=nodes,
        table_row_wise_group_size=_LOCAL_SIZE if nodes else None,
    )


def _batch(rank: int, sizes: tuple[int, ...], seed: int, tables: _Tables) -> _Batch:
    """``rank``'s IDs and lengths, and the coefficients its loss weighs the
    outputs by."""
    batch = sizes[rank]
    generator = torch.Generator().manual_seed(100 * seed + rank)
    ids, lengths = [], []
    for rows, _pooling, _placement, _slot in tables.values():
        feature_lengths = torch.randint(0, 4, (batch,), generator=generator)
        lengths.append(feature_lengths)
        ids.append(
            torch.randint(0, rows, (int(feature_lengths.sum()),), generator=generator)
        )
    coefficients = torch.randn(batch, len(tables) * _DIM, generator=generator)
    return torch.cat(ids), torch.cat(lengths), coefficients


def _shard(model: nn.Module, plan: EmbeddingShardingPlan, rank: int) -> dict[str, int]:
    """Keep ``rank``'s row block of every table; return each table's rows."""
    rows = {}
    for fqn, parameter in list(model.named_parameters()):
        first_row, block_rows = row_block(
            parameter.shape[0], plan.row_ranks(fqn, _WORLD_SIZE), rank
        )
        rows[fqn] = parameter.shape[0]
        parent = model.get_submodule(fqn.rsplit(".", 1)[0])
        parent.weight = nn.Parameter(
            parameter.detach()[first_row : first_row + block_rows].clone()
        )
    return rows


class TableRowWiseTransformTest(MultiProcessTestBase):
    @classmethod
    def _run(
        cls,
        rank: int,
        world_size: int,
        store_path: str,
        tables: _Tables,
        two_nodes: bool,
    ) -> None:
        # A file store rather than `MASTER_PORT`: ports picked per test can
        # collide when tpx runs tests in parallel.
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{store_path}",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(minutes=5),
        )
        try:
            for step, sizes in enumerate(_BATCH_SIZES):
                cls._check_step(rank, step, sizes, tables, two_nodes)
        finally:
            dist.destroy_process_group()

    @classmethod
    def _check_step(
        cls,
        rank: int,
        step: int,
        sizes: tuple[int, ...],
        tables: _Tables,
        two_nodes: bool,
    ) -> None:
        test = unittest.TestCase()
        torch.manual_seed(0)
        reference = _Model(tables)
        model = _Model(tables)
        reference.load_state_dict(model.state_dict())
        plan = _plan(model, tables)
        num_rows = _shard(model, plan, rank)
        test.assertEqual(patch_ebc_for_tracing(model), 1)
        fqns = tuple(name for name, _ in model.named_parameters())
        weights = tuple(parameter for _, parameter in model.named_parameters())
        *inputs, coefficients = _batch(rank, sizes, step, tables)

        def forward(*args: torch.Tensor) -> torch.Tensor:
            return torch.func.functional_call(
                model, dict(zip(fqns, args[: len(fqns)])), args[len(fqns) :]
            )

        def train_step(*args: torch.Tensor) -> torch.Tensor:
            output = gm(*args[:-1])
            (output * args[-1]).sum().backward()
            return output.detach()

        gm = make_fx(forward, tracing_mode="fake", _allow_non_fake_inputs=True)(
            *weights, *inputs
        )
        transform = TBESparseEmbeddingTransform(
            set(fqns),
            DeviceMesh("cpu", torch.arange(_WORLD_SIZE)),
            model,
            embedding_plan=plan,
            num_embeddings_map=num_rows,
            stochastic_rounding=False,
        )
        transform.prepare_after_shard(model, ())
        called: OrderedDict[str, tuple[nn.Module, tuple[Any, ...], dict[str, Any]]] = (
            OrderedDict({"": (model, (), {})})
        )
        transform.select_forward_root_fqns(called)
        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            transform.transform_graph(gm, called)
            joint = make_fx(
                train_step, tracing_mode="fake", _allow_non_fake_inputs=True
            )(*weights, *inputs, coefficients)
        transform.finalize_compiled_graph(joint)

        # Every rank, on a placeholder where it holds no rows, issues the same
        # collectives as the other members of each process group.
        issued = issued_collectives([joint]).by_ranks()
        every_rank: list[dict[tuple[int, ...], list[str]]] = [{}] * _WORLD_SIZE
        dist.all_gather_object(every_rank, issued)
        node, local_rank = divmod(rank, _LOCAL_SIZE)
        expected_groups = {(0, 1, 2, 3)}
        if two_nodes:
            expected_groups |= {
                (2 * node, 2 * node + 1),
                (local_rank, local_rank + _LOCAL_SIZE),
            }
        test.assertEqual(set(issued), expected_groups)
        for ranks, collectives in issued.items():
            test.assertTrue(collectives, ranks)
            for member in ranks:
                test.assertEqual(
                    every_rank[member][ranks],
                    collectives,
                    f"step {step}: ranks {rank} and {member} of group {ranks}",
                )
        output = joint(*weights, *inputs, coefficients)

        optimizer = RowWiseAdagrad(reference.parameters(), lr=0.1, eps=1.0e-8)
        optimizer.zero_grad()
        losses, expected = [], []
        for source in range(_WORLD_SIZE):
            *source_inputs, source_coefficients = _batch(source, sizes, step, tables)
            source_output = reference(*source_inputs)
            expected.append(source_output.detach().clone())
            losses.append((source_output * source_coefficients).sum())
        torch.stack(losses).sum().backward()
        optimizer.step()

        message = f"rank {rank} batch sizes {sizes}"
        torch.testing.assert_close(output, expected[rank], msg=message)
        parameters = dict(model.named_parameters())
        for fqn, trained in reference.named_parameters():
            first_row, block_rows = row_block(
                trained.shape[0], plan.row_ranks(fqn, _WORLD_SIZE), rank
            )
            torch.testing.assert_close(
                parameters[fqn].detach(),
                trained.detach()[first_row : first_row + block_rows],
                atol=1e-5,
                rtol=1e-5,
                msg=f"{message}, {fqn}",
            )

    @classmethod
    def _run_subworld_rejection(
        cls, rank: int, world_size: int, store_path: str
    ) -> None:
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{store_path}",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(minutes=5),
        )
        try:
            sub_ranks = list(range(1, world_size))
            mesh = DeviceMesh("cpu", sub_ranks)
            if rank in sub_ranks:
                plan = EmbeddingShardingPlan(
                    sharding_map={"t.weight": EmbeddingShardingType.TABLE_ROW_WISE},
                    table_row_wise_group_map={"t.weight": 0},
                    table_row_wise_group_size=_LOCAL_SIZE,
                )
                with unittest.TestCase().assertRaisesRegex(
                    NotImplementedError, "span all world ranks"
                ):
                    TBESparseEmbeddingTransform(
                        {"t.weight"},
                        mesh,
                        embedding_plan=plan,
                        num_embeddings_map={"t.weight": 8},
                    )
            dist.barrier()
        finally:
            dist.destroy_process_group()

    @unittest.skipIf(not dist.is_available(), "torch.distributed is unavailable")
    def test_table_row_wise_rejects_subworld_process_group(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self._run_multi_process_test(
                callable=self._run_subworld_rejection,
                world_size=_WORLD_SIZE + 1,
                store_path=os.path.join(directory, "store"),
            )

    @unittest.skipIf(not dist.is_available(), "torch.distributed is unavailable")
    def test_step_matches_torchrec_on_the_global_batch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self._run_multi_process_test(
                callable=self._run,
                world_size=_WORLD_SIZE,
                store_path=os.path.join(directory, "store"),
                tables=_TWO_NODE_TABLES,
                two_nodes=True,
            )

    @unittest.skipIf(not dist.is_available(), "torch.distributed is unavailable")
    def test_group_with_an_empty_trailing_block_matches_torchrec(self) -> None:
        """One TBE group of a full table and one whose last rank holds no
        rows."""
        with tempfile.TemporaryDirectory() as directory:
            self._run_multi_process_test(
                callable=self._run,
                world_size=_WORLD_SIZE,
                store_path=os.path.join(directory, "store"),
                tables=_ROW_WISE_TABLES,
                two_nodes=False,
            )
