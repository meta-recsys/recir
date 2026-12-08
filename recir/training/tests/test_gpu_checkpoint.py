# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""RecIR's GPU checkpoint adapter: the checkpoint layout of every row-block
placement on two emulated nodes, and its refusal of MPZCH state."""

import os
import tempfile
import types
import unittest
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from recir.distributed.sharding_plan import (
    EmbeddingShardingPlan,
    EmbeddingShardingType,
    row_block,
)
from recir.training.embedding_plan import build_embedding_plan
from recir.training.gpu_checkpoint import RecirCheckpointAdapter
from recir.training.optim import (
    prime_optimizer_state,
    TensorLRAdamW,
    TensorLRRowWiseAdagrad,
    WarmupController,
)
from torch.distributed._shard.metadata import ShardMetadata
from torch.distributed._shard.sharded_tensor import ShardedTensor
from torch.distributed._shard.sharding_spec import EnumerableShardingSpec
from torchrec.distributed.sharding_plan import (
    construct_module_sharding_plan,
    row_wise,
    table_row_wise,
    table_wise,
)
from torchrec.distributed.test_utils.multi_process import MultiProcessTestBase
from torchrec.distributed.types import ShardingType
from torchrec.modules.embedding_configs import EmbeddingBagConfig
from torchrec.modules.embedding_modules import EmbeddingBagCollection
from torchrec.modules.hash_mc_evictions import (
    HashZchEvictionConfig,
    HashZchEvictionPolicyName,
)
from torchrec.modules.hash_mc_modules import HashZchManagedCollisionModule
from torchrec.modules.mc_embedding_modules import ManagedCollisionEmbeddingBagCollection
from torchrec.modules.mc_modules import ManagedCollisionCollection


_WORLD_SIZE: int = 4
_LOCAL_SIZE: int = 2
_DIM: int = 4
# Table rows and TorchRec placements. `short` leaves its group's second rank,
# and `spread` the world's last rank, an empty shard.
_TABLES: dict[str, int] = {"node_1": 5, "short": 1, "spread": 6, "owned": 3}


def _shard_rows(shard: ShardMetadata) -> tuple[int, int, int]:
    """``(rank, row offset, rows)`` of one shard."""
    assert shard.placement is not None
    rank = shard.placement.rank()
    assert rank is not None
    return (rank, shard.shard_offsets[0], shard.shard_sizes[0])


def _torchrec_shardings() -> dict[str, list[tuple[int, int, int]]]:
    """``(rank, row offset, rows)`` of each TorchRec shard, by table."""
    ebc = EmbeddingBagCollection(
        tables=[
            EmbeddingBagConfig(
                name=name, embedding_dim=_DIM, num_embeddings=rows, feature_names=[name]
            )
            for name, rows in _TABLES.items()
        ],
        device=torch.device("meta"),
    )
    module_plan = construct_module_sharding_plan(
        ebc,
        {
            "node_1": table_row_wise(host_index=1),
            "short": table_row_wise(host_index=0),
            "spread": row_wise(),
            "owned": table_wise(rank=3),
        },
        local_size=_LOCAL_SIZE,
        world_size=_WORLD_SIZE,
        device_type="cuda",
    )
    shardings = {}
    for name, parameter_sharding in module_plan.items():
        spec = parameter_sharding.sharding_spec
        assert isinstance(spec, EnumerableShardingSpec)
        shardings[name] = [_shard_rows(shard) for shard in spec.shards]
    return shardings


def _plan(node_1: int = 1, short: int = 0, owned: int = 3) -> EmbeddingShardingPlan:
    """TorchRec's placement by default: the nodes of ``node_1`` and ``short`` and
    the owner of ``owned`` are those of `_torchrec_shardings`."""
    return EmbeddingShardingPlan(
        sharding_map={
            "node_1.weight": EmbeddingShardingType.TABLE_ROW_WISE,
            "short.weight": EmbeddingShardingType.TABLE_ROW_WISE,
            "spread.weight": EmbeddingShardingType.ROW_WISE,
            "owned.weight": EmbeddingShardingType.TABLE_WISE,
        },
        location_map=dict.fromkeys(
            ("node_1.weight", "short.weight", "spread.weight", "owned.weight"), "HBM"
        ),
        table_wise_rank_map={"owned.weight": owned},
        table_row_wise_group_map={"node_1.weight": node_1, "short.weight": short},
        table_row_wise_group_size=_LOCAL_SIZE,
    )


def _own_plan(
    world_size: int = _WORLD_SIZE, local_size: int = _LOCAL_SIZE
) -> EmbeddingShardingPlan:
    """RecIR's own placement of the tables on nodes of ``local_size`` ranks:
    `build_embedding_plan` without a TorchRec plan."""
    declared = {
        "node_1": ShardingType.TABLE_ROW_WISE,
        "short": ShardingType.TABLE_ROW_WISE,
        "spread": ShardingType.ROW_WISE,
        "owned": ShardingType.TABLE_WISE,
    }
    # The plan matches tables by FQN suffix `.<table>.weight`.
    wrapper = torch.nn.Module()
    wrapper.add_module("m", _Tables())
    plan = build_embedding_plan(
        wrapper,
        set(_TABLES),
        world_size=world_size,
        embedding_tables={
            name: types.SimpleNamespace(
                num_embeddings=rows,
                embedding_dim=_DIM,
                sharding=declared[name],
                location=types.SimpleNamespace(value="HBM"),
            )
            for name, rows in _TABLES.items()
        },
        local_world_size=local_size,
    )

    def relative(placements: dict[str, Any]) -> dict[str, Any]:
        return {fqn.removeprefix("m."): value for fqn, value in placements.items()}

    return EmbeddingShardingPlan(
        sharding_map=relative(plan.sharding_map),
        location_map=relative(plan.location_map),
        table_wise_rank_map=relative(plan.table_wise_rank_map),
        table_row_wise_group_map=relative(plan.table_row_wise_group_map),
        table_row_wise_group_size=plan.table_row_wise_group_size,
    )


def _global_table(name: str, scale: float) -> torch.Tensor:
    return torch.arange(_TABLES[name] * _DIM, dtype=torch.float32).reshape(
        -1, _DIM
    ) * scale + len(name)


class _Tables(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        for name, rows in _TABLES.items():
            self.add_module(name, torch.nn.Embedding(rows, _DIM, device="meta"))
        self.dense = torch.nn.Linear(_DIM, 2)


class _Checkpointed(torch.nn.Module):
    """This rank's row blocks of ``_global_table(name, scale)``, with row-wise
    Adagrad state ``scale`` times the row index."""

    def __init__(
        self,
        rank: int,
        scale: float,
        plan: EmbeddingShardingPlan | None = None,
        world_size: int = _WORLD_SIZE,
    ) -> None:
        super().__init__()
        self._impl = _Tables()
        plan = plan or _plan()
        self.plan = plan
        self.adapter = RecirCheckpointAdapter(
            self,
            self._impl,
            plan,
            torch.device("cpu"),
            world_size=world_size,
            rank=rank,
        )
        for name in _TABLES:
            first_row, rows = row_block(
                _TABLES[name], plan.row_ranks(f"{name}.weight", world_size), rank
            )
            embedding = getattr(self._impl, name)
            embedding.weight = torch.nn.Parameter(
                _global_table(name, scale)[first_row : first_row + rows]
            )
        lrs = (torch.tensor(0.1), torch.tensor(0.2))
        dense_opt = TensorLRAdamW(
            self._impl.dense.parameters(),
            lr_tensor=lrs[0],
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.0,
        )
        self.sparse_opt = TensorLRRowWiseAdagrad(
            [getattr(self._impl, name).weight for name in _TABLES],
            lr_tensor=lrs[1],
            eps=1e-8,
            weight_decay=0.0,
        )
        prime_optimizer_state(dense_opt)
        prime_optimizer_state(self.sparse_opt)
        for name in _TABLES:
            weight = getattr(self._impl, name).weight
            if weight.shape[0] == 0:
                # The TBE transform keeps no state for tables a rank holds no
                # rows of.
                self.sparse_opt.state.pop(weight)
                continue
            first_row = row_block(
                _TABLES[name], plan.row_ranks(f"{name}.weight", world_size), rank
            )[0]
            self.sparse_opt.state[weight]["sum"].copy_(
                (torch.arange(weight.shape[0]) + first_row).reshape(-1, 1) * scale
            )
        warmup = WarmupController(
            iter_buffer=torch.zeros((), dtype=torch.int64),
            dense_base_lr=0.1,
            dense_lr_warmup_schedule=[],
            dense_lr_buffer=lrs[0],
            sparse_base_lr=0.2,
            sparse_lr_warmup_schedule=[],
            sparse_lr_buffer=lrs[1],
        )
        self.adapter.bind_optimizers(dense_opt, self.sparse_opt, warmup)


def _shards(value: ShardedTensor) -> list[tuple[int, int, int]]:
    return sorted(_shard_rows(shard) for shard in value.metadata().shards_metadata)


def _init_gloo(rank: int, world_size: int, store_path: str) -> None:
    # A file store rather than `MASTER_PORT`: ports picked per test can collide
    # when tpx runs tests in parallel.
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(minutes=5),
    )


def _load_and_check(
    checkpoint: str, plan: EmbeddingShardingPlan, world_size: int, rank: int
) -> None:
    """Loads ``checkpoint`` of `_Checkpointed(scale=1.0)` into this rank's rows
    of ``plan``, and checks each table's rows and their row-wise Adagrad state
    by global row. Empty row blocks must load no state."""
    target = _Checkpointed(rank, scale=0.0, plan=plan, world_size=world_size)
    loaded = {
        "model": target.state_dict(),
        "optimizer": target.adapter.optimizer_state_dict(),
    }
    dcp.load(loaded, checkpoint_id=checkpoint)
    target.load_state_dict(loaded["model"])
    target.adapter.load_optimizer_state_dict(loaded["optimizer"])
    for name, rows in _TABLES.items():
        first_row, block_rows = row_block(
            rows, plan.row_ranks(f"{name}.weight", world_size), rank
        )
        block = slice(first_row, first_row + block_rows)
        weight = getattr(target._impl, name).weight
        torch.testing.assert_close(weight, _global_table(name, 1.0)[block], msg=name)
        if block_rows == 0:
            unittest.TestCase().assertNotIn(weight, target.sparse_opt.state, name)
            continue
        # The source's state is each row's global index.
        torch.testing.assert_close(
            target.sparse_opt.state[weight]["sum"],
            torch.arange(rows, dtype=torch.float32)[block].unsqueeze(1),
            msg=name,
        )


class GPUCheckpointRowBlockTest(MultiProcessTestBase):
    @classmethod
    def _run_shard_layout(cls, rank: int, world_size: int, store_path: str) -> None:
        _init_gloo(rank, world_size, store_path)
        try:
            expected = _torchrec_shardings()
            source = _Checkpointed(rank, scale=1.0)
            state = source.state_dict()
            optimizer_state = source.adapter.optimizer_state_dict()["state"]
            for name in _TABLES:
                weight = state[f"_impl.{name}.weight"]
                momentum = optimizer_state[f"__sparse_fused._impl.{name}.weight"][
                    f"{name}.momentum1"
                ]
                assert isinstance(weight, ShardedTensor)
                assert isinstance(momentum, ShardedTensor)
                unittest.TestCase().assertEqual(
                    tuple(weight.metadata().size), (_TABLES[name], _DIM), name
                )
                unittest.TestCase().assertEqual(
                    tuple(momentum.metadata().size), (_TABLES[name],), name
                )
                unittest.TestCase().assertEqual(
                    _shards(weight), sorted(expected[name]), name
                )
                unittest.TestCase().assertEqual(
                    _shards(momentum), sorted(expected[name]), name
                )
        finally:
            dist.destroy_process_group()

    @classmethod
    def _run_topology_change(
        cls,
        rank: int,
        world_size: int,
        store_path: str,
        checkpoint_path: str,
        local_size: int,
    ) -> None:
        """Loads a checkpoint of TorchRec's placement on two nodes of two ranks
        into RecIR's own placement on nodes of ``local_size`` ranks. The run on
        two nodes of two ranks first saves that checkpoint."""
        _init_gloo(rank, world_size, store_path)
        test = unittest.TestCase()
        try:
            plan = _own_plan(world_size, local_size)
            if (world_size, local_size) == (_WORLD_SIZE, _LOCAL_SIZE):
                # On the saving topology, RecIR's placement differs from
                # TorchRec's for every table but the row-wise one.
                test.assertEqual(plan, _plan(node_1=0, short=1, owned=0))
                source = _Checkpointed(rank, scale=1.0)
                dcp.save(
                    {
                        "model": source.state_dict(),
                        "optimizer": source.adapter.optimizer_state_dict(),
                    },
                    checkpoint_id=checkpoint_path,
                )
            # Table-row-wise tables are row-wise on one node and table-wise on
            # nodes of one rank.
            expected = (
                EmbeddingShardingType.ROW_WISE
                if local_size == world_size
                else EmbeddingShardingType.TABLE_WISE
                if local_size == 1
                else EmbeddingShardingType.TABLE_ROW_WISE
            )
            test.assertEqual(
                [plan.sharding_map[f"{name}.weight"] for name in ("node_1", "short")],
                [expected, expected],
            )
            _load_and_check(checkpoint_path, plan, world_size, rank)
        finally:
            dist.destroy_process_group()

    @classmethod
    def _run_empty_block_round_trip(
        cls, rank: int, world_size: int, store_path: str, checkpoint_path: str
    ) -> None:
        """Saves and loads TorchRec's placement, in which `short` leaves rank 1
        and `spread` rank 3 an empty trailing block."""
        _init_gloo(rank, world_size, store_path)
        test = unittest.TestCase()
        try:
            source = _Checkpointed(rank, scale=1.0)
            model_state = source.state_dict()
            optimizer_state = source.adapter.optimizer_state_dict()
            empty = {1: "short", 3: "spread"}.get(rank)
            if empty is not None:
                weight = model_state[f"_impl.{empty}.weight"]
                momentum = optimizer_state["state"][
                    f"__sparse_fused._impl.{empty}.weight"
                ][f"{empty}.momentum1"]
                # As in TorchRec, the empty block is a 0-row shard at the end of
                # the table, for the parameter and its row-wise Adagrad state.
                for value, shape in ((weight, (0, _DIM)), (momentum, (0,))):
                    assert isinstance(value, ShardedTensor)
                    shards = value.local_shards()
                    test.assertEqual(len(shards), 1, empty)
                    test.assertEqual(tuple(shards[0].tensor.shape), shape, empty)
                    test.assertEqual(
                        shards[0].metadata.shard_offsets[0], _TABLES[empty], empty
                    )
            dcp.save(
                {"model": model_state, "optimizer": optimizer_state},
                checkpoint_id=checkpoint_path,
            )
            _load_and_check(checkpoint_path, _plan(), world_size, rank)
        finally:
            dist.destroy_process_group()

    @unittest.skipIf(not dist.is_available(), "torch.distributed is unavailable")
    def test_empty_trailing_blocks_save_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self._run_multi_process_test(
                callable=self._run_empty_block_round_trip,
                world_size=_WORLD_SIZE,
                store_path=os.path.join(directory, "store"),
                checkpoint_path=os.path.join(directory, "checkpoint"),
            )

    @unittest.skipIf(not dist.is_available(), "torch.distributed is unavailable")
    def test_torchrec_placement_checkpoint_loads_into_own_placement(self) -> None:
        # Saved with TorchRec's placement on two nodes of two ranks, with the
        # 1-row `short`; loaded with RecIR's own on the same nodes, one node of
        # two, two nodes of one and four nodes of two.
        with tempfile.TemporaryDirectory() as directory:
            for world_size, local_size in (
                (_WORLD_SIZE, _LOCAL_SIZE),
                (2, 2),
                (2, 1),
                (8, 2),
            ):
                self._run_multi_process_test(
                    callable=self._run_topology_change,
                    world_size=world_size,
                    store_path=os.path.join(
                        directory, f"store_{world_size}_{local_size}"
                    ),
                    checkpoint_path=os.path.join(directory, "checkpoint"),
                    local_size=local_size,
                )

    @unittest.skipIf(not dist.is_available(), "torch.distributed is unavailable")
    def test_row_blocks_match_torchrec_shards(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self._run_multi_process_test(
                callable=self._run_shard_layout,
                world_size=_WORLD_SIZE,
                store_path=os.path.join(directory, "store"),
            )


class MPZCHCheckpointRefusalTest(unittest.TestCase):
    """The adapter refuses MPZCH state, each rank's own, which it would save
    as if replicated."""

    def setUp(self) -> None:
        table = EmbeddingBagConfig(
            name="table", embedding_dim=4, num_embeddings=16, feature_names=["feature"]
        )
        mc_module = HashZchManagedCollisionModule(
            zch_size=16,
            device=torch.device("cpu"),
            total_num_buckets=4,
            eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
            eviction_config=HashZchEvictionConfig(features=["feature"], single_ttl=1),
        )
        self.model = ManagedCollisionEmbeddingBagCollection(
            EmbeddingBagCollection(tables=[table], device=torch.device("cpu")),
            ManagedCollisionCollection({"table": mc_module}, [table]),
        )
        plan = EmbeddingShardingPlan(
            sharding_map={
                "_embedding_module.embedding_bags.table.weight": (
                    EmbeddingShardingType.ROW_WISE
                )
            }
        )
        RecirCheckpointAdapter(
            self.model, self.model, plan, torch.device("cpu"), world_size=1, rank=0
        )

    def test_save_raises(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "MPZCH"):
            self.model.state_dict()

    def test_load_raises(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "MPZCH"):
            self.model.load_state_dict({}, strict=False)
