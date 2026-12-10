# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""The TBE transform end to end on four gloo ranks, CPU.

Each rank keeps its row block of every table, runs the transform's inner
rewrite, joint trace and routing, and executes one training step. Outputs and
updated rows are checked against TorchRec's EBCs trained with row-wise Adagrad
on the global batch. Each process group's members must issue the same
collectives, and every floating-point collective must move FP32. A forward-only
graph then looks the tables up through the training groups, on the step's
batch sizes reversed across ranks.
"""

import os
import tempfile
import unittest
from collections import OrderedDict
from collections.abc import Callable
from datetime import timedelta
from typing import Any
from unittest.mock import patch

import recir.embedding.tbe.ops as tbe_ops
import torch
import torch.distributed as dist
import torch.fx as fx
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
# The tables of a weighted EBC on the same nodes. `w_n1`'s one row leaves rank 3
# an empty block.
_WEIGHTED_TWO_NODE_TABLES: _Tables = {
    "w_n0": (5, PoolingType.SUM, EmbeddingShardingType.TABLE_ROW_WISE, 0),
    "w_n1": (1, PoolingType.SUM, EmbeddingShardingType.TABLE_ROW_WISE, 1),
    "w_owned": (6, PoolingType.SUM, EmbeddingShardingType.TABLE_WISE, 2),
    "w_spread": (7, PoolingType.SUM, EmbeddingShardingType.ROW_WISE, 0),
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


def _ebc(tables: _Tables, is_weighted: bool) -> EmbeddingBagCollection:
    return EmbeddingBagCollection(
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
        is_weighted=is_weighted,
        device=torch.device("cpu"),
    )


class _Model(nn.Module):
    """An EBC of ``tables`` and, with ``weighted_tables``, a weighted EBC of
    those, whose outputs follow."""

    def __init__(self, tables: _Tables, weighted_tables: _Tables) -> None:
        super().__init__()
        self.feature_keys: list[str] = list(tables)
        self.weighted_keys: list[str] = list(weighted_tables)
        self.ebc: EmbeddingBagCollection = _ebc(tables, is_weighted=False)
        self.weighted_ebc: EmbeddingBagCollection | None = (
            _ebc(weighted_tables, is_weighted=True) if weighted_tables else None
        )

    def forward(
        self, values: torch.Tensor, lengths: torch.Tensor, *weighted: torch.Tensor
    ) -> torch.Tensor:
        pooled = self.ebc(
            KeyedJaggedTensor(keys=self.feature_keys, values=values, lengths=lengths)
        ).values()
        if self.weighted_ebc is None:
            return pooled
        weighted_values, weighted_lengths, weights = weighted
        scored = self.weighted_ebc(
            KeyedJaggedTensor(
                keys=self.weighted_keys,
                values=weighted_values,
                lengths=weighted_lengths,
                weights=weights,
            )
        ).values()
        return torch.cat((pooled, scored), dim=1)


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


def _batch(
    rank: int,
    sizes: tuple[int, ...],
    seed: int,
    tables: _Tables,
    weighted_tables: _Tables,
) -> _Batch:
    """``rank``'s IDs and lengths, then with ``weighted_tables`` their IDs,
    lengths and weights, and the coefficients its loss weighs the outputs by."""
    batch = sizes[rank]
    generator = torch.Generator().manual_seed(100 * seed + rank)

    def features(of: _Tables) -> tuple[torch.Tensor, torch.Tensor]:
        ids, lengths = [], []
        for rows, _pooling, _placement, _slot in of.values():
            feature_lengths = torch.randint(0, 4, (batch,), generator=generator)
            lengths.append(feature_lengths)
            ids.append(
                torch.randint(
                    0, rows, (int(feature_lengths.sum()),), generator=generator
                )
            )
        return torch.cat(ids), torch.cat(lengths)

    inputs = features(tables)
    if weighted_tables:
        weighted_ids, weighted_lengths = features(weighted_tables)
        weights = torch.rand(weighted_ids.numel(), generator=generator) + 0.5
        inputs += (weighted_ids, weighted_lengths, weights)
    width = (len(tables) + len(weighted_tables)) * _DIM
    return *inputs, torch.randn(batch, width, generator=generator)


def _floating_collective_dtypes(gm: fx.GraphModule) -> set[torch.dtype]:
    """The dtypes of the floating-point tensors that ``gm``'s functional
    collectives return."""
    return {
        node.meta["val"].dtype
        for node in gm.graph.nodes
        if getattr(node.target, "namespace", None) == "_c10d_functional"
        and isinstance(node.meta.get("val"), torch.Tensor)
        and node.meta["val"].is_floating_point()
    }


def _functional_forward(
    model: nn.Module, fqns: tuple[str, ...]
) -> Callable[..., torch.Tensor]:
    """``model``'s forward taking its tables first, as a trace lifts them."""

    def forward(*args: torch.Tensor) -> torch.Tensor:
        return torch.func.functional_call(
            model, dict(zip(fqns, args[: len(fqns)])), args[len(fqns) :]
        )

    return forward


def _gathered_tables(
    model: nn.Module, fqns: tuple[str, ...]
) -> dict[str, torch.Tensor]:
    """Each table whole, from every rank's row block of it, in FP32."""
    tables = {}
    for fqn in fqns:
        blocks = [torch.empty(0)] * _WORLD_SIZE
        dist.all_gather_object(blocks, model.get_parameter(fqn).detach().float())
        tables[fqn] = torch.cat(blocks)
    return tables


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
        weighted_tables: _Tables,
        two_nodes: bool,
        dtype: torch.dtype,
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
                cls._check_step(
                    rank, step, sizes, tables, weighted_tables, two_nodes, dtype
                )
        finally:
            dist.destroy_process_group()

    @classmethod
    def _check_step(
        cls,
        rank: int,
        step: int,
        sizes: tuple[int, ...],
        tables: _Tables,
        weighted_tables: _Tables,
        two_nodes: bool,
        dtype: torch.dtype,
    ) -> None:
        test = unittest.TestCase()
        torch.manual_seed(0)
        reference = _Model(tables, weighted_tables)
        model = _Model(tables, weighted_tables).to(dtype)
        # The reference pools the same rows in FP32, as DMP does.
        reference.load_state_dict(
            {name: value.float() for name, value in model.state_dict().items()}
        )
        plan = _plan(model, tables | weighted_tables)
        num_rows = _shard(model, plan, rank)
        test.assertEqual(patch_ebc_for_tracing(model), 1 + bool(weighted_tables))
        fqns = tuple(name for name, _ in model.named_parameters())
        weights = tuple(parameter for _, parameter in model.named_parameters())
        *inputs, coefficients = _batch(rank, sizes, step, tables, weighted_tables)
        forward = _functional_forward(model, fqns)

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

        # Partial sums and their gradients travel in FP32 whatever the tables'
        # dtype.
        test.assertEqual(_floating_collective_dtypes(joint), {torch.float32})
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
            *source_inputs, source_coefficients = _batch(
                source, sizes, step, tables, weighted_tables
            )
            source_output = reference(*source_inputs)
            expected.append(source_output.detach().clone())
            losses.append((source_output * source_coefficients).sum())
        torch.stack(losses).sum().backward()
        optimizer.step()

        message = f"rank {rank} batch sizes {sizes}"
        torch.testing.assert_close(output, expected[rank], msg=message)
        parameters = dict(model.named_parameters())
        # Updated FP16 rows round to FP16.
        tolerance = 2e-3 if dtype == torch.float16 else 1e-5
        for fqn, trained in reference.named_parameters():
            first_row, block_rows = row_block(
                trained.shape[0], plan.row_ranks(fqn, _WORLD_SIZE), rank
            )
            torch.testing.assert_close(
                parameters[fqn].detach().float(),
                trained.detach()[first_row : first_row + block_rows],
                atol=tolerance,
                rtol=tolerance,
                msg=f"{message}, {fqn}",
            )
        cls._check_forward_only_graph(
            rank,
            tuple(reversed(sizes)),
            model,
            fqns,
            transform,
            tables,
            weighted_tables,
        )

    @classmethod
    def _check_forward_only_graph(
        cls,
        rank: int,
        sizes: tuple[int, ...],
        model: nn.Module,
        fqns: tuple[str, ...],
        training: TBESparseEmbeddingTransform,
        tables: _Tables,
        weighted_tables: _Tables,
    ) -> None:
        """A forward-only graph looks the tables up through the training groups:
        it reads the updated rows, pools them in FP32 and keeps no autograd
        contexts."""
        test = unittest.TestCase()
        # The tables, which now view the training groups' storage.
        weights = tuple(model.get_parameter(fqn) for fqn in fqns)
        *inputs, _coefficients = _batch(
            rank, sizes, len(_BATCH_SIZES), tables, weighted_tables
        )
        gm = make_fx(
            _functional_forward(model, fqns),
            tracing_mode="fake",
            _allow_non_fake_inputs=True,
        )(*weights, *inputs)
        transform = TBESparseEmbeddingTransform(
            set(fqns),
            training.mesh,
            model,
            embedding_plan=training.embedding_plan,
            num_embeddings_map=training.num_embeddings_map,
            stochastic_rounding=False,
        )
        transform.prepare_after_shard(model, ())
        called: OrderedDict[str, tuple[nn.Module, tuple[Any, ...], dict[str, Any]]] = (
            OrderedDict({"": (model, (), {})})
        )
        transform.select_forward_root_fqns(called)

        def eval_step(*args: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                return gm(*args)

        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            transform.transform_graph(gm, called)
            joint = make_fx(
                eval_step, tracing_mode="fake", _allow_non_fake_inputs=True
            )(*weights, *inputs)
        transform.finalize_compiled_graph(joint)

        test.assertEqual(_floating_collective_dtypes(joint), {torch.float32})
        # The rows training left, which `trained` pools in FP32.
        trained = _Model(tables, weighted_tables)
        trained.load_state_dict(_gathered_tables(model, fqns))
        contexts = len(tbe_ops._TBE_CONTEXTS)
        output = joint(*weights, *inputs)
        test.assertEqual(len(tbe_ops._TBE_CONTEXTS), contexts)
        torch.testing.assert_close(
            output,
            trained(*inputs).detach(),
            atol=1e-6,
            rtol=1e-6,
            msg=f"forward-only, rank {rank} batch sizes {sizes}",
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
                weighted_tables={},
                two_nodes=True,
                dtype=torch.float32,
            )

    @unittest.skipIf(not dist.is_available(), "torch.distributed is unavailable")
    def test_weighted_step_matches_torchrec_on_the_global_batch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self._run_multi_process_test(
                callable=self._run,
                world_size=_WORLD_SIZE,
                store_path=os.path.join(directory, "store"),
                tables=_TWO_NODE_TABLES,
                weighted_tables=_WEIGHTED_TWO_NODE_TABLES,
                two_nodes=True,
                dtype=torch.float32,
            )

    @unittest.skipIf(not dist.is_available(), "torch.distributed is unavailable")
    def test_fp16_step_matches_torchrec_on_the_global_batch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self._run_multi_process_test(
                callable=self._run,
                world_size=_WORLD_SIZE,
                store_path=os.path.join(directory, "store"),
                tables=_TWO_NODE_TABLES,
                weighted_tables=_WEIGHTED_TWO_NODE_TABLES,
                two_nodes=True,
                dtype=torch.float16,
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
                weighted_tables={},
                two_nodes=False,
                dtype=torch.float32,
            )
