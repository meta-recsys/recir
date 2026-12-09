# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.


import unittest
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, cast, Optional

import torch
from fbgemm_gpu.tbe.cache.cache_config import CacheAlgorithm
from recir.distributed.sharding_plan import (
    EmbeddingCacheParams,
    EmbeddingShardingType,
    row_block,
    row_wise_local_rows,
)
from recir.training.embedding_plan import (
    build_embedding_plan,
    DEFAULT_ROW_WISE_MIN_ROWS,
    should_row_wise_shard,
)
from torch import nn
from torch.distributed._shard.metadata import ShardMetadata
from torch.distributed._shard.sharding_spec import EnumerableShardingSpec
from torch.distributed.tensor import Shard
from torchrec.distributed.embedding import EmbeddingCollectionSharder
from torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
from torchrec.distributed.planner import EmbeddingShardingPlanner, Topology
from torchrec.distributed.planner.types import ParameterConstraints
from torchrec.distributed.sharding_plan import (
    calculate_shard_sizes_and_offsets,
    construct_module_sharding_plan,
    data_parallel,
    row_wise,
    table_row_wise,
    table_wise,
)
from torchrec.distributed.types import (
    CacheParams,
    EmbeddingModuleShardingPlan,
    ModuleSharder,
    ParameterSharding,
    ShardingPlan,
    ShardingType,
)
from torchrec.modules.embedding_configs import EmbeddingBagConfig, EmbeddingConfig
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    EmbeddingCollection,
)


class _LocationType(Enum):
    HBM = "HBM"
    UVM = "UVM"
    UVM_CACHING = "UVM_CACHING"


@dataclass(frozen=True)
class _Table:
    num_embeddings: int
    embedding_dim: int
    sharding: Optional[ShardingType]
    location: _LocationType


@dataclass(frozen=True)
class _CachingTable(_Table):
    """A table with optional per-table cache settings."""

    cache_load_factor: Optional[float] = None
    cache_algorithm: Optional[CacheAlgorithm] = None


def _caching_table(
    sharding: ShardingType,
    cache_load_factor: Optional[float] = None,
    cache_algorithm: Optional[CacheAlgorithm] = None,
    num_embeddings: int = 8,
) -> _CachingTable:
    return _CachingTable(
        num_embeddings=num_embeddings,
        embedding_dim=4,
        sharding=sharding,
        location=_LocationType.UVM_CACHING,
        cache_load_factor=cache_load_factor,
        cache_algorithm=cache_algorithm,
    )


def _table(
    num_embeddings: int,
    sharding: Optional[ShardingType] = None,
    location: _LocationType = _LocationType.HBM,
) -> _Table:
    return _Table(
        num_embeddings=num_embeddings,
        embedding_dim=4,
        sharding=sharding,
        location=location,
    )


class _Sub(nn.Module):
    def __init__(self, num_embeddings: int) -> None:
        super().__init__()
        # meta avoids allocating multi-million-row tensors; the plan only reads
        # param.shape[0].
        self.weight = nn.Parameter(torch.zeros(num_embeddings, 4, device="meta"))


class _Model(nn.Module):
    """Wraps named sub-tables so FQNs are ``ec.<name>.weight``."""

    def __init__(self, sizes: dict[str, int]) -> None:
        super().__init__()
        ec = nn.Module()
        for name, n in sizes.items():
            ec.add_module(name, _Sub(n))
        self.ec = ec  # pyre-ignore


class _SharedEmbeddingContainer(nn.Module):
    def __init__(self, num_embeddings: int) -> None:
        super().__init__()
        self.primary = _Sub(num_embeddings)
        self.alias = _Sub(num_embeddings)
        self.alias.weight = self.primary.weight


class _SharedModel(nn.Module):
    def __init__(self, num_embeddings: int) -> None:
        super().__init__()
        self.ec = _SharedEmbeddingContainer(num_embeddings)


class _EmbeddingBagModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name="post_id",
                    embedding_dim=4,
                    num_embeddings=8,
                    feature_names=["post_id"],
                )
            ],
            device=torch.device("meta"),
        )


class ShouldRowWiseShardTest(unittest.TestCase):
    def test_data_parallel_never_shards_even_when_large(self) -> None:
        # The 1M-row DATA_PARALLEL "city" table: config wins over size.
        self.assertFalse(
            should_row_wise_shard(1_000_000, 8, ShardingType.DATA_PARALLEL)
        )

    def test_row_wise_large_shards(self) -> None:
        self.assertTrue(should_row_wise_shard(2_000_000, 8, ShardingType.ROW_WISE))

    def test_row_wise_allows_empty_trailing_shards(self) -> None:
        # TorchRec places 4 rows on 8 ranks as 1,1,1,1,0,0,0,0.
        self.assertTrue(should_row_wise_shard(4, 8, ShardingType.ROW_WISE))

    def test_row_wise_single_host_small_ok(self) -> None:
        # world_size <= 1 is always safe -> no raise.
        self.assertTrue(should_row_wise_shard(4, 1, ShardingType.ROW_WISE))

    def test_unset_large_shards(self) -> None:
        self.assertTrue(should_row_wise_shard(DEFAULT_ROW_WISE_MIN_ROWS, 8, None))

    def test_unset_small_replicates(self) -> None:
        self.assertFalse(should_row_wise_shard(500_000, 8, None))

    def test_non_row_wise_strategy_is_not_silently_replicated(self) -> None:
        with self.assertRaises(NotImplementedError):
            should_row_wise_shard(2_000_000, 8, ShardingType.TABLE_WISE)


class BuildEmbeddingPlanTest(unittest.TestCase):
    def test_matches_embedding_bag_collection_parameter_fqn(self) -> None:
        model = _EmbeddingBagModel()
        table_config = {"post_id": _table(8, ShardingType.ROW_WISE)}

        plan = build_embedding_plan(
            model,
            set(table_config),
            world_size=1,
            embedding_tables=cast(Any, table_config),
        )

        self.assertEqual(
            set(plan.sharding_map),
            {"ebc.embedding_bags.post_id.weight"},
        )

    def test_rejects_parameter_that_is_not_the_configured_global_shape(self) -> None:
        table_config = {"post_id": _table(8, ShardingType.ROW_WISE)}

        with self.assertRaisesRegex(ValueError, "unsharded table shape"):
            build_embedding_plan(
                _Model({"post_id": 4}),
                set(table_config),
                world_size=2,
                embedding_tables=cast(Any, table_config),
            )

    def test_honors_declared_sharding(self) -> None:
        tables_cfg = {
            "post_id": _table(2_000_000, ShardingType.ROW_WISE, _LocationType.UVM),
            "city": _table(1_000_000, ShardingType.DATA_PARALLEL),
            "tiny": _table(100, ShardingType.DATA_PARALLEL),
            "unset_big": _table(2_000_000, None),
            "unset_small": _table(500_000, None),
        }
        sizes = {n: t.num_embeddings for n, t in tables_cfg.items()}
        model = _Model(sizes)
        plan = build_embedding_plan(
            model, set(tables_cfg), world_size=8, embedding_tables=cast(Any, tables_cfg)
        )

        self.assertEqual(
            set(plan.sharding_map),
            {"ec.post_id.weight", "ec.unset_big.weight"},
        )
        # Regression: a 1M-row table declared DATA_PARALLEL must NOT be sharded.
        self.assertNotIn("ec.city.weight", plan.sharding_map)
        for st in plan.sharding_map.values():
            self.assertEqual(st, EmbeddingShardingType.ROW_WISE)
        # location_map carries location only for the row-wise tables.
        self.assertEqual(
            set(plan.location_map), {"ec.post_id.weight", "ec.unset_big.weight"}
        )
        self.assertEqual(
            plan.location_map["ec.post_id.weight"], _LocationType.UVM.value
        )


class BuildMixedPlanTest(unittest.TestCase):
    def test_shared_table_aliases_receive_one_table_wise_owner(self) -> None:
        model = _SharedModel(300)
        tables_cfg = {
            "primary": _table(300, ShardingType.TABLE_WISE),
            "alias": _table(300, ShardingType.TABLE_WISE),
        }

        plan = build_embedding_plan(
            model,
            set(tables_cfg),
            world_size=2,
            embedding_tables=cast(Any, tables_cfg),
        )

        self.assertEqual(
            plan.table_wise_rank_map,
            {
                "ec.primary.weight": 0,
                "ec.alias.weight": 0,
            },
        )
        self.assertEqual(
            plan.param_fqns,
            {fqn for fqn, _ in model.named_parameters(remove_duplicate=False)},
        )

    def test_shared_table_aliases_require_complete_consistent_configuration(
        self,
    ) -> None:
        model = _SharedModel(300)
        cases = (
            (
                {"primary"},
                {"primary": _table(300, ShardingType.DATA_PARALLEL)},
                "all have an embedding placement",
            ),
            (
                {"primary", "alias"},
                {
                    "primary": _table(300, ShardingType.TABLE_WISE),
                    "alias": _table(300, ShardingType.ROW_WISE),
                },
                "one sharding type",
            ),
            (
                {"primary", "alias"},
                {
                    "primary": _table(300, ShardingType.TABLE_WISE),
                    "alias": _table(
                        300,
                        ShardingType.TABLE_WISE,
                        _LocationType.UVM,
                    ),
                },
                "one storage location",
            ),
        )
        for table_names, tables_cfg, message in cases:
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                build_embedding_plan(
                    model,
                    table_names,
                    world_size=2,
                    embedding_tables=cast(Any, tables_cfg),
                )

    def test_resolves_table_wise_owner_and_preserves_row_wise(self) -> None:
        tables_cfg = {
            "large": _table(2_000_000, ShardingType.ROW_WISE),
            "pooled_a": _table(200, ShardingType.TABLE_WISE, _LocationType.UVM),
            "pooled_b": _table(100, ShardingType.TABLE_WISE),
            "replicated": _table(100, ShardingType.DATA_PARALLEL),
        }
        model = _Model(
            {name: table.num_embeddings for name, table in tables_cfg.items()}
        )

        plan = build_embedding_plan(
            model,
            set(tables_cfg),
            world_size=2,
            embedding_tables=cast(Any, tables_cfg),
        )

        self.assertEqual(
            plan.sharding_map,
            {
                "ec.large.weight": EmbeddingShardingType.ROW_WISE,
                "ec.pooled_a.weight": EmbeddingShardingType.TABLE_WISE,
                "ec.pooled_b.weight": EmbeddingShardingType.TABLE_WISE,
            },
        )
        self.assertEqual(
            plan.table_wise_rank_map,
            {
                "ec.pooled_a.weight": 0,
                "ec.pooled_b.weight": 1,
            },
        )
        self.assertEqual(plan.location_map["ec.pooled_a.weight"], "UVM")
        self.assertNotIn("ec.replicated.weight", plan.param_fqns)

    def test_balances_table_wise_bytes_greedily(self) -> None:
        tables_cfg = {
            "large": _table(300, ShardingType.TABLE_WISE),
            "medium": _table(200, ShardingType.TABLE_WISE),
            "small": _table(100, ShardingType.TABLE_WISE),
        }

        plan = build_embedding_plan(
            _Model({name: table.num_embeddings for name, table in tables_cfg.items()}),
            set(tables_cfg),
            world_size=2,
            embedding_tables=cast(Any, tables_cfg),
        )

        self.assertEqual(
            plan.table_wise_rank_map,
            {
                "ec.large.weight": 0,
                "ec.medium.weight": 1,
                "ec.small.weight": 1,
            },
        )

    def test_table_wise_equal_size_ties_are_deterministic(self) -> None:
        tables_cfg = {
            name: _table(100, ShardingType.TABLE_WISE)
            for name in ("zebra", "alpha", "middle")
        }

        plan = build_embedding_plan(
            _Model({name: table.num_embeddings for name, table in tables_cfg.items()}),
            set(tables_cfg),
            world_size=2,
            embedding_tables=cast(Any, tables_cfg),
        )

        self.assertEqual(
            plan.table_wise_rank_map,
            {
                "ec.alpha.weight": 0,
                "ec.middle.weight": 1,
                "ec.zebra.weight": 0,
            },
        )

    def test_rejects_unsupported_explicit_sharding(self) -> None:
        tables_cfg = {"table": _table(100, ShardingType.COLUMN_WISE)}
        with self.assertRaises(NotImplementedError):
            build_embedding_plan(
                _Model({"table": 100}),
                set(tables_cfg),
                world_size=2,
                embedding_tables=cast(Any, tables_cfg),
            )


class TableRowWisePlanTest(unittest.TestCase):
    def _plan(
        self,
        world_size: int,
        local_world_size: Optional[int],
    ) -> Any:
        tables_cfg = {
            "large": _table(1_000, ShardingType.TABLE_ROW_WISE),
            "tiny": _table(7, ShardingType.TABLE_ROW_WISE),
            "replicated": _table(100, ShardingType.DATA_PARALLEL),
        }
        return build_embedding_plan(
            _Model({name: table.num_embeddings for name, table in tables_cfg.items()}),
            set(tables_cfg),
            world_size=world_size,
            embedding_tables=cast(Any, tables_cfg),
            local_world_size=local_world_size,
        )

    def test_node_size_resolves_each_table_to_a_placement(self) -> None:
        large, tiny = "ec.large.weight", "ec.tiny.weight"
        # (world size, node size): the sharding type of both tables, their
        # owner ranks, their nodes and the plan's node size.
        cases = {
            (8, 8): (EmbeddingShardingType.ROW_WISE, {}, {}, None),
            (16, 8): (
                EmbeddingShardingType.TABLE_ROW_WISE,
                {},
                {large: 0, tiny: 1},
                8,
            ),
            (2, 1): (EmbeddingShardingType.TABLE_WISE, {large: 0, tiny: 1}, {}, None),
        }
        for (world_size, local_world_size), expected in cases.items():
            with self.subTest(world_size=world_size, local_world_size=local_world_size):
                plan = self._plan(world_size, local_world_size)

                sharding_type, owners, nodes, node_size = expected
                self.assertEqual(
                    plan.sharding_map, {large: sharding_type, tiny: sharding_type}
                )
                self.assertEqual(plan.table_wise_rank_map, owners)
                self.assertEqual(plan.table_row_wise_group_map, nodes)
                self.assertEqual(plan.table_row_wise_group_size, node_size)

    def test_balances_node_bytes_greedily_and_deterministically(self) -> None:
        tables_cfg = {
            name: _table(rows, ShardingType.TABLE_ROW_WISE)
            for name, rows in (
                ("large", 300),
                ("medium", 200),
                ("zebra", 100),
                ("alpha", 100),
            )
        }
        plans = [
            build_embedding_plan(
                _Model({name: tables_cfg[name].num_embeddings for name in order}),
                set(tables_cfg),
                world_size=4,
                embedding_tables=cast(Any, tables_cfg),
                local_world_size=2,
            )
            for order in (list(tables_cfg), list(reversed(tables_cfg)))
        ]

        # 300 | 200, then the 100-row tables in name order: alpha onto the
        # lighter node 1, zebra onto the then lighter node 0.
        expected = {
            "ec.large.weight": 0,
            "ec.medium.weight": 1,
            "ec.alpha.weight": 1,
            "ec.zebra.weight": 0,
        }
        for plan in plans:
            self.assertEqual(plan.table_row_wise_group_map, expected)

    def test_rejects_local_world_size_that_does_not_divide_the_world(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not divide"):
            self._plan(world_size=16, local_world_size=6)

    def test_requires_local_world_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "local_world_size"):
            self._plan(world_size=8, local_world_size=None)

    def test_row_wise_layout_matches_single_node_torchrec_table_row_wise(
        self,
    ) -> None:
        # Recir shards row-wise parameters with DTensor Shard(0) and routes IDs
        # with row_wise_local_rows; on one node both must equal TorchRec's
        # TABLE_ROW_WISE placement, empty shards included.
        for num_rows, world_size in (
            (7, 8),
            (13, 8),
            (32, 8),
            (100, 8),
            (3, 4),
            (5, 4),
            (1, 2),
            (16, 2),
        ):
            with self.subTest(num_rows=num_rows, world_size=world_size):
                table = torch.empty(num_rows, 4)
                torchrec_rows = [
                    size[0]
                    for size in calculate_shard_sizes_and_offsets(
                        table,
                        world_size,
                        world_size,
                        ShardingType.TABLE_ROW_WISE.value,
                    )[0]
                ]
                recir_shards, _ = Shard(0)._split_tensor(
                    table, world_size, with_padding=False
                )
                self.assertEqual(
                    [shard.shape[0] for shard in recir_shards], torchrec_rows
                )
                self.assertEqual(
                    [
                        row_wise_local_rows(num_rows, world_size, rank)
                        for rank in range(world_size)
                    ],
                    torchrec_rows,
                )


# Rows and declared sharding by table name.
_Tables = Mapping[str, tuple[int, ShardingType]]

_IMPORTED_TABLES: _Tables = {
    "node_0": (21, ShardingType.TABLE_ROW_WISE),
    "node_1": (3, ShardingType.TABLE_ROW_WISE),
    "owned": (10, ShardingType.TABLE_WISE),
    "spread": (40, ShardingType.ROW_WISE),
    "replicated": (6, ShardingType.DATA_PARALLEL),
}


class _ImportModel(nn.Module):
    """Pooled tables in ``ebc``, sequence tables, if any, in ``ec``."""

    def __init__(
        self, pooled: _Tables = _IMPORTED_TABLES, sequence: Optional[_Tables] = None
    ) -> None:
        super().__init__()
        meta = torch.device("meta")
        self.ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name=name,
                    embedding_dim=4,
                    num_embeddings=rows,
                    feature_names=[name],
                )
                for name, (rows, _sharding) in pooled.items()
            ],
            device=meta,
        )
        if sequence:
            self.ec = EmbeddingCollection(
                tables=[
                    EmbeddingConfig(
                        name=name,
                        embedding_dim=4,
                        num_embeddings=rows,
                        feature_names=[name],
                    )
                    for name, (rows, _sharding) in sequence.items()
                ],
                device=meta,
            )


def _table_configs(*tables: _Tables) -> dict[str, _Table]:
    return {
        name: _table(rows, sharding)
        for group in tables
        for name, (rows, sharding) in group.items()
    }


def _plan_with_torchrec_planner(
    model: _ImportModel, tables: _Tables, world_size: int, local_world_size: int
) -> ShardingPlan:
    """Plan as MVAI's DMP does: constraints pin each table's declared sharding
    and its kernel, as `get_train_planner_constraints` does for HBM tables."""
    planner = EmbeddingShardingPlanner(
        topology=Topology(
            world_size=world_size,
            local_world_size=local_world_size,
            compute_device="cuda",
        ),
        constraints={
            name: ParameterConstraints(
                sharding_types=[sharding.value],
                compute_kernels=[
                    (
                        EmbeddingComputeKernel.DENSE
                        if sharding == ShardingType.DATA_PARALLEL
                        else EmbeddingComputeKernel.FUSED
                    ).value
                ],
            )
            for name, (_rows, sharding) in tables.items()
        },
    )
    sharders = [
        cast(ModuleSharder[nn.Module], sharder)
        for sharder in (EmbeddingBagCollectionSharder(), EmbeddingCollectionSharder())
    ]
    return planner.plan(model, sharders)


def _planned(sharding_plan: ShardingPlan, table: str) -> ParameterSharding:
    return cast(EmbeddingModuleShardingPlan, sharding_plan.plan["ebc"])[table]


def _moved(parameter_sharding: ParameterSharding, by: int) -> ParameterSharding:
    """``parameter_sharding`` with each shard ``by`` ranks later."""
    spec = parameter_sharding.sharding_spec
    assert isinstance(spec, EnumerableShardingSpec)
    ranks = [rank + by for rank in cast(list[int], parameter_sharding.ranks)]
    parameter_sharding.ranks = ranks
    parameter_sharding.sharding_spec = EnumerableShardingSpec(
        [
            ShardMetadata(
                shard.shard_offsets, shard.shard_sizes, f"rank:{rank}/cuda:{rank}"
            )
            for rank, shard in zip(ranks, spec.shards, strict=True)
        ]
    )
    return parameter_sharding


def _fqn(module: str, table: str) -> str:
    collection = {"ebc": "embedding_bags", "ec": "embeddings"}[module]
    return f"{module}.{collection}.{table}.weight"


class ShardingPlanImportTest(unittest.TestCase):
    def _build(
        self,
        sharding_plan: ShardingPlan,
        tables: Optional[dict[str, _Table]] = None,
        model: Optional[nn.Module] = None,
        world_size: int = 8,
    ) -> Any:
        tables = _table_configs(_IMPORTED_TABLES) if tables is None else tables
        return build_embedding_plan(
            _ImportModel() if model is None else model,
            set(tables),
            world_size=world_size,
            embedding_tables=cast(Any, tables),
            sharding_plan=sharding_plan,
        )

    def _constructed_plan(
        self, local_size: int = 4, world_size: int = 8, **overrides: Any
    ) -> ShardingPlan:
        generators = {
            "node_0": table_row_wise(host_index=0),
            "node_1": table_row_wise(host_index=1),
            "owned": table_wise(rank=5),
            "spread": row_wise(),
            "replicated": data_parallel(),
            **overrides,
        }
        return ShardingPlan(
            {
                "ebc": construct_module_sharding_plan(
                    _ImportModel().ebc,
                    generators,
                    local_size=local_size,
                    world_size=world_size,
                    device_type="cuda",
                )
            }
        )

    def _with_sharding(
        self, name: str, parameter_sharding: ParameterSharding
    ) -> ShardingPlan:
        sharding_plan = self._constructed_plan()
        cast(EmbeddingModuleShardingPlan, sharding_plan.plan["ebc"])[name] = (
            parameter_sharding
        )
        return sharding_plan

    def _assert_row_blocks_match(
        self,
        plan: Any,
        sharding_plan: ShardingPlan,
        model: nn.Module,
        world_size: int = 8,
    ) -> None:
        """Every planned shard of a sharded table is RecIR's row block on its
        rank."""
        rows = {fqn: p.shape[0] for fqn, p in model.named_parameters()}
        for module, module_plan in sharding_plan.plan.items():
            for name, parameter_sharding in cast(
                EmbeddingModuleShardingPlan, module_plan
            ).items():
                fqn = _fqn(module, name)
                if fqn not in plan.sharding_map:
                    continue
                spec = parameter_sharding.sharding_spec
                assert isinstance(spec, EnumerableShardingSpec)
                ranks = plan.row_ranks(fqn, world_size)
                self.assertEqual(list(ranks), parameter_sharding.ranks, name)
                for rank, shard in zip(ranks, spec.shards, strict=True):
                    self.assertEqual(
                        row_block(rows[fqn], ranks, rank),
                        (shard.shard_offsets[0], shard.shard_sizes[0]),
                        f"{name} on rank {rank}",
                    )

    def test_imports_constructed_plan(self) -> None:
        sharding_plan = self._constructed_plan()

        plan = self._build(sharding_plan)

        self.assertEqual(
            plan.sharding_map,
            {
                _fqn("ebc", "node_0"): EmbeddingShardingType.TABLE_ROW_WISE,
                _fqn("ebc", "node_1"): EmbeddingShardingType.TABLE_ROW_WISE,
                _fqn("ebc", "owned"): EmbeddingShardingType.TABLE_WISE,
                _fqn("ebc", "spread"): EmbeddingShardingType.ROW_WISE,
            },
        )
        self.assertEqual(
            plan.table_row_wise_group_map,
            {_fqn("ebc", "node_0"): 0, _fqn("ebc", "node_1"): 1},
        )
        self.assertEqual(plan.table_row_wise_group_size, 4)
        self.assertEqual(plan.table_wise_rank_map, {_fqn("ebc", "owned"): 5})
        self._assert_row_blocks_match(plan, sharding_plan, _ImportModel())

    def test_imports_planner_placement_on_two_nodes(self) -> None:
        model = _ImportModel()
        sharding_plan = _plan_with_torchrec_planner(
            model, _IMPORTED_TABLES, world_size=8, local_world_size=4
        )

        plan = self._build(sharding_plan)

        first_ranks = {
            name: cast(list[int], _planned(sharding_plan, name).ranks)[0]
            for name in ("node_0", "node_1")
        }
        self.assertEqual(plan.table_row_wise_group_size, 4)
        self.assertEqual(
            plan.table_row_wise_group_map,
            {_fqn("ebc", name): rank // 4 for name, rank in first_ranks.items()},
        )
        self._assert_row_blocks_match(plan, sharding_plan, model)

    def test_node_of_every_rank_is_row_wise(self) -> None:
        plan = self._build(
            self._constructed_plan(local_size=8, node_1=table_row_wise(host_index=0))
        )

        self.assertEqual(
            plan.sharding_map[_fqn("ebc", "node_0")], EmbeddingShardingType.ROW_WISE
        )
        self.assertEqual(plan.table_row_wise_group_map, {})
        self.assertIsNone(plan.table_row_wise_group_size)

    def test_rejects_shards_that_are_not_row_blocks(self) -> None:
        sharding_plan = self._constructed_plan()
        spec = _planned(sharding_plan, "node_0").sharding_spec
        assert isinstance(spec, EnumerableShardingSpec)
        # A bucket-aligned split, as ZCH tables may use: the first block gains
        # a row.
        first, second = spec.shards[0], spec.shards[1]
        first.shard_sizes[0] += 1
        second.shard_offsets[0] += 1
        second.shard_sizes[0] -= 1

        with self.assertRaisesRegex(ValueError, "row blocks"):
            self._build(sharding_plan)

    def test_rejects_ranks_that_are_not_recir_placements(self) -> None:
        # Nodes of 4 ranks, but node_0 on ranks 2 to 5.
        unaligned = self._with_sharding(
            "node_0", _moved(_planned(self._constructed_plan(), "node_0"), 2)
        )
        # spread row-wise over 4 of the 8 ranks.
        partial = self._with_sharding(
            "spread", _planned(self._constructed_plan(world_size=4), "spread")
        )
        cases = [
            (unaligned, "row blocks"),
            (partial, "row blocks"),
            (self._constructed_plan(local_size=3), "nodes of 3 ranks"),
        ]
        for sharding_plan, message in cases:
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                self._build(sharding_plan)

    def test_rejects_table_row_wise_over_several_nodes(self) -> None:
        multi_node = ParameterSharding(
            sharding_type=ShardingType.TABLE_ROW_WISE.value,
            compute_kernel="fused",
            ranks=list(range(8)),
            num_twrw_groups=2,
        )
        with self.assertRaisesRegex(NotImplementedError, "on 2 nodes"):
            self._build(self._with_sharding("node_0", multi_node))

    def test_rejects_mixed_node_sizes(self) -> None:
        # node_1 on ranks 2 and 3, as nodes of two ranks would place it.
        two_ranks = _planned(self._constructed_plan(local_size=2), "node_1")
        with self.assertRaisesRegex(ValueError, "one node size"):
            self._build(self._with_sharding("node_1", two_ranks))

    def test_rejects_local_world_size_with_a_plan(self) -> None:
        tables = _table_configs(_IMPORTED_TABLES)
        with self.assertRaisesRegex(ValueError, "do not also pass local_world_size"):
            build_embedding_plan(
                _ImportModel(),
                set(tables),
                world_size=8,
                embedding_tables=cast(Any, tables),
                local_world_size=4,
                sharding_plan=self._constructed_plan(),
            )

    def test_rejects_table_the_plan_does_not_place(self) -> None:
        sharding_plan = self._constructed_plan()
        cast(EmbeddingModuleShardingPlan, sharding_plan.plan["ebc"]).pop("owned")

        with self.assertRaisesRegex(ValueError, "does not place table 'owned'"):
            self._build(sharding_plan)

    def test_rejects_plan_that_contradicts_the_declared_sharding(self) -> None:
        with self.assertRaisesRegex(ValueError, "declares table_wise"):
            self._build(self._constructed_plan(owned=row_wise()))

    def test_rejects_table_placed_by_two_modules(self) -> None:
        sharding_plan = self._constructed_plan()
        sharding_plan.plan["other_ebc"] = sharding_plan.plan["ebc"]

        with self.assertRaisesRegex(ValueError, "more than one module"):
            self._build(sharding_plan)

    def test_rejects_unsupported_planned_sharding(self) -> None:
        column_wise = ParameterSharding(
            sharding_type=ShardingType.COLUMN_WISE.value,
            compute_kernel="fused",
            ranks=[0, 1],
        )
        tables = _table_configs(_IMPORTED_TABLES)
        tables["spread"] = _table(40)
        with self.assertRaisesRegex(NotImplementedError, "COLUMN_WISE"):
            self._build(self._with_sharding("spread", column_wise), tables=tables)

    def test_derives_location_from_compute_kernel_and_rejects_mismatch(self) -> None:
        sharding_plan = self._constructed_plan(
            spread=row_wise(
                compute_kernel=EmbeddingComputeKernel.FUSED_UVM_CACHING.value
            )
        )
        # Without embedding_tables, location_map derives from compute_kernel.
        plan = build_embedding_plan(
            _ImportModel(),
            set(_IMPORTED_TABLES),
            world_size=8,
            sharding_plan=sharding_plan,
        )
        self.assertEqual(plan.location_map[_fqn("ebc", "spread")], "UVM_CACHING")

        # Conflicting EmbeddingTable.location raises.
        tables = _table_configs(_IMPORTED_TABLES)
        with self.assertRaisesRegex(ValueError, "declares HBM location"):
            self._build(sharding_plan, tables=tables)

    def test_imports_planner_placement_of_an_xsm_like_mix(self) -> None:
        # XSM's mix: mostly table-row-wise pooled tables, a few row-wise,
        # table-wise and data-parallel ones, and row-wise sequence tables in an
        # EC. Its MPZCH tables have 2880 buckets of whole rows; row-wise tables
        # of 2880 * k rows stand in for them, since TorchRec splits such a
        # table's buckets as RecIR splits its rows when the world size divides
        # 2880.
        pooled: dict[str, tuple[int, ShardingType]] = {
            f"twrw_{i}": (50_001 + 37_003 * i, ShardingType.TABLE_ROW_WISE)
            for i in range(40)
        }
        pooled |= {
            "zch_media": (2880 * 1000, ShardingType.ROW_WISE),
            "zch_author": (2880 * 500, ShardingType.ROW_WISE),
            "rw": (1_000_003, ShardingType.ROW_WISE),
            "tw_0": (20_001, ShardingType.TABLE_WISE),
            "tw_1": (30_001, ShardingType.TABLE_WISE),
            "dp_0": (50_001, ShardingType.DATA_PARALLEL),
            "dp_1": (1_001, ShardingType.DATA_PARALLEL),
            "dp_2": (5_001, ShardingType.DATA_PARALLEL),
        }
        sequence = {"seq_post": (3_000_001, ShardingType.ROW_WISE)}
        model = _ImportModel(pooled, sequence)
        tables = _table_configs(pooled, sequence)
        expected_types = {
            ShardingType.TABLE_ROW_WISE: EmbeddingShardingType.TABLE_ROW_WISE,
            ShardingType.ROW_WISE: EmbeddingShardingType.ROW_WISE,
            ShardingType.TABLE_WISE: EmbeddingShardingType.TABLE_WISE,
        }
        for world_size in (80, 192):
            with self.subTest(world_size=world_size):
                sharding_plan = _plan_with_torchrec_planner(
                    model, {**pooled, **sequence}, world_size, local_world_size=8
                )

                plan = self._build(sharding_plan, tables, model, world_size)

                self.assertEqual(
                    plan.sharding_map,
                    {
                        _fqn(module, name): expected_types[sharding]
                        for module, group in (("ebc", pooled), ("ec", sequence))
                        for name, (_rows, sharding) in group.items()
                        if sharding != ShardingType.DATA_PARALLEL
                    },
                )
                self.assertEqual(plan.table_row_wise_group_size, 8)
                self.assertGreater(len(set(plan.table_row_wise_group_map.values())), 1)
                self._assert_row_blocks_match(plan, sharding_plan, model, world_size)
                for name in ("zch_media", "zch_author"):
                    spec = _planned(sharding_plan, name).sharding_spec
                    assert isinstance(spec, EnumerableShardingSpec)
                    self.assertEqual(
                        calculate_shard_sizes_and_offsets(
                            torch.empty(pooled[name][0], 4, device="meta"),
                            world_size,
                            8,
                            ShardingType.ROW_WISE.value,
                            num_buckets=2880,
                        ),
                        (
                            [shard.shard_sizes for shard in spec.shards],
                            [shard.shard_offsets for shard in spec.shards],
                        ),
                        name,
                    )


class CacheSettingsTest(unittest.TestCase):
    _DEFAULTS: EmbeddingCacheParams = EmbeddingCacheParams(
        load_factor=0.1, algorithm="LRU"
    )

    def test_caching_tables_take_their_own_settings_then_the_defaults(
        self,
    ) -> None:
        tables = {
            "own": _caching_table(
                ShardingType.ROW_WISE,
                cache_load_factor=0.5,
                cache_algorithm=CacheAlgorithm.LFU,
            ),
            "partly_own": _caching_table(ShardingType.ROW_WISE, cache_load_factor=0.3),
            "default": _caching_table(ShardingType.ROW_WISE),
            "uncached": _table(8, ShardingType.ROW_WISE, _LocationType.UVM),
        }

        plan = build_embedding_plan(
            _Model(dict.fromkeys(tables, 8)),
            set(tables),
            world_size=2,
            embedding_tables=cast(Any, tables),
            default_cache_params=self._DEFAULTS,
        )

        self.assertEqual(
            plan.cache_params_map,
            {
                "ec.own.weight": EmbeddingCacheParams(0.5, "LFU"),
                "ec.partly_own.weight": EmbeddingCacheParams(0.3, "LRU"),
                "ec.default.weight": self._DEFAULTS,
            },
        )

    def test_caching_tables_without_settings_keep_fbgemm_defaults(self) -> None:
        tables = {"default": _caching_table(ShardingType.ROW_WISE)}

        plan = build_embedding_plan(
            _Model({"default": 8}),
            set(tables),
            world_size=2,
            embedding_tables=cast(Any, tables),
        )

        self.assertEqual(plan.location_map, {"ec.default.weight": "UVM_CACHING"})
        self.assertEqual(plan.cache_params_map, {})

    def test_imported_tables_take_the_plan_settings_then_the_defaults(self) -> None:
        # As TorchRec's sharded TBE, which takes unplanned settings from its
        # sharder's fused parameters, not from the table configs.
        model = _ImportModel()
        sharding_plan = ShardingPlan(
            {
                "ebc": construct_module_sharding_plan(
                    model.ebc,
                    {
                        "node_0": table_row_wise(host_index=0),
                        "node_1": table_row_wise(host_index=1),
                        "owned": table_wise(
                            rank=5,
                            compute_kernel=EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
                        ),
                        "spread": row_wise(
                            compute_kernel=EmbeddingComputeKernel.FUSED_UVM_CACHING.value
                        ),
                        "replicated": data_parallel(),
                    },
                    local_size=4,
                    world_size=8,
                    device_type="cuda",
                )
            }
        )
        _planned(sharding_plan, "spread").cache_params = CacheParams(
            load_factor=0.3, algorithm=CacheAlgorithm.LFU
        )
        tables = {
            "spread": _caching_table(
                ShardingType.ROW_WISE,
                cache_load_factor=0.9,
                num_embeddings=_IMPORTED_TABLES["spread"][0],
            ),
            "owned": _caching_table(
                ShardingType.TABLE_WISE,
                cache_load_factor=0.9,
                num_embeddings=_IMPORTED_TABLES["owned"][0],
            ),
        }

        plan = build_embedding_plan(
            model,
            set(tables),
            world_size=8,
            embedding_tables=cast(Any, tables),
            sharding_plan=sharding_plan,
            default_cache_params=self._DEFAULTS,
        )

        self.assertEqual(
            plan.cache_params_map,
            {
                _fqn("ebc", "spread"): EmbeddingCacheParams(0.3, "LFU"),
                _fqn("ebc", "owned"): self._DEFAULTS,
            },
        )

    def test_imports_cache_params_without_embedding_tables(self) -> None:
        model = _ImportModel()
        sharding_plan = ShardingPlan(
            {
                "ebc": construct_module_sharding_plan(
                    model.ebc,
                    {
                        "node_0": table_row_wise(host_index=0),
                        "node_1": table_row_wise(host_index=1),
                        "owned": table_wise(rank=5),
                        "spread": row_wise(
                            compute_kernel=EmbeddingComputeKernel.FUSED_UVM_CACHING.value
                        ),
                        "replicated": data_parallel(),
                    },
                    local_size=4,
                    world_size=8,
                    device_type="cuda",
                )
            }
        )
        _planned(sharding_plan, "spread").cache_params = CacheParams(
            load_factor=0.4, algorithm=CacheAlgorithm.LFU
        )

        plan = build_embedding_plan(
            model,
            {"spread"},
            world_size=8,
            sharding_plan=sharding_plan,
        )

        self.assertEqual(plan.location_map[_fqn("ebc", "spread")], "UVM_CACHING")
        self.assertEqual(
            plan.cache_params_map,
            {_fqn("ebc", "spread"): EmbeddingCacheParams(0.4, "LFU")},
        )

    def test_rejects_invalid_cache_load_factor(self) -> None:
        for bad in (0.0, -0.1, 1.5, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "load_factor"):
                EmbeddingCacheParams(load_factor=bad)
