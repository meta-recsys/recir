# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.


import unittest
from dataclasses import dataclass
from enum import Enum
from typing import Any, cast, Optional

import torch
from recir.distributed.sharding_plan import EmbeddingShardingType, row_wise_local_rows
from recir.training.embedding_plan import (
    build_embedding_plan,
    DEFAULT_ROW_WISE_MIN_ROWS,
    should_row_wise_shard,
)
from torch import nn
from torch.distributed.tensor import Shard
from torchrec.distributed.sharding_plan import calculate_shard_sizes_and_offsets
from torchrec.distributed.types import ShardingType
from torchrec.modules.embedding_configs import EmbeddingBagConfig
from torchrec.modules.embedding_modules import EmbeddingBagCollection


class _LocationType(Enum):
    HBM = "HBM"
    UVM = "UVM"


@dataclass(frozen=True)
class _Table:
    num_embeddings: int
    embedding_dim: int
    sharding: Optional[ShardingType]
    location: _LocationType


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
