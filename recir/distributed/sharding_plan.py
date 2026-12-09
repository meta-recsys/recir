# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Set


def row_wise_block_rows(num_rows: int, world_size: int) -> int:
    """Rows per rank in a row-wise placement, as TorchRec computes them."""
    return (num_rows + world_size - 1) // world_size


def row_wise_local_rows(num_rows: int, world_size: int, rank: int) -> int:
    """Rows ``rank`` owns. Trailing ranks own fewer, possibly zero, rows
    (13 rows on 8 ranks: 2,2,2,2,2,2,1,0)."""
    block_rows = row_wise_block_rows(num_rows, world_size)
    return max(0, min(block_rows, num_rows - rank * block_rows))


def row_block(num_rows: int, ranks: range, rank: int) -> tuple[int, int]:
    """``(first row, row count)`` of ``rank``'s block when a table's rows split
    over ``ranks`` as in a row-wise placement; ``(0, 0)`` outside ``ranks``."""
    if rank not in ranks:
        return 0, 0
    index = rank - ranks.start
    first_row = min(index * row_wise_block_rows(num_rows, len(ranks)), num_rows)
    return first_row, row_wise_local_rows(num_rows, len(ranks), index)


class EmbeddingShardingType(Enum):
    """Sharding strategy for an embedding table's weight parameter.

    ROW_WISE: partition the embedding table along dim 0 (vocabulary).
        Each rank owns V/N rows. At runtime, input indices are bucketized
        and routed via AllToAll to the rank that owns each row.
    TABLE_WISE: place the complete table on one owner rank. At runtime, sparse
        features are routed to the owner and pooled outputs are returned to the
        source rank.
    TABLE_ROW_WISE: partition the table along dim 0 over the ranks of one
        node, as TorchRec's single-group TABLE_ROW_WISE does.
    """

    ROW_WISE = "row_wise"
    TABLE_WISE = "table_wise"
    TABLE_ROW_WISE = "table_row_wise"


@dataclass(frozen=True)
class EmbeddingCacheParams:
    """Cache settings of a ``UVM_CACHING`` table's TBE, as TorchRec's
    ``CacheParams`` holds them, with ``algorithm`` the name of an FBGEMM
    ``CacheAlgorithm``: "LRU" or "LFU". None keeps FBGEMM's default: load
    factor 0.2, LRU."""

    load_factor: Optional[float] = None
    algorithm: Optional[str] = None

    def __post_init__(self) -> None:
        if self.algorithm not in (None, "LRU", "LFU"):
            raise ValueError(
                f"Cache algorithm must be 'LRU' or 'LFU', got {self.algorithm!r}."
            )
        if self.load_factor is not None and (
            not math.isfinite(self.load_factor) or not (0.0 < self.load_factor <= 1.0)
        ):
            raise ValueError(
                f"Cache load_factor must be in (0, 1], got {self.load_factor!r}."
            )


@dataclass
class EmbeddingShardingPlan:
    """Maps embedding parameter FQNs to their sharding strategy.

    Example::

        plan = EmbeddingShardingPlan(
            sharding_map={
                "large.weight": EmbeddingShardingType.ROW_WISE,
                "small.weight": EmbeddingShardingType.TABLE_WISE,
            },
            table_wise_rank_map={"small.weight": 1},
        )

    The FQN format matches ``model.named_parameters()`` output
    (e.g., ``"layers.0.embedding.weight"``).

    A table-row-wise table splits its rows over the
    ``table_row_wise_group_size`` consecutive ranks of the node that
    ``table_row_wise_group_map`` assigns it: node ``g`` holds ranks
    ``[g * size, (g + 1) * size)``. A node need not match a physical host.

    ``cache_params_map`` holds the cache settings of ``UVM_CACHING`` tables that
    have them.

    The plan validates its placements: ``__post_init__`` what holds for every
    world, and ``row_ranks`` what depends on the world size.
    """

    sharding_map: Dict[str, EmbeddingShardingType] = field(default_factory=dict)
    location_map: Dict[str, str] = field(default_factory=dict)
    table_wise_rank_map: Dict[str, int] = field(default_factory=dict)
    table_row_wise_group_map: Dict[str, int] = field(default_factory=dict)
    table_row_wise_group_size: Optional[int] = None
    cache_params_map: Dict[str, EmbeddingCacheParams] = field(default_factory=dict)

    def __post_init__(self) -> None:
        unexpected_locations = sorted(set(self.location_map) - set(self.sharding_map))
        if unexpected_locations:
            raise ValueError(
                "Embedding storage locations must reference sharded parameters: "
                f"unexpected={unexpected_locations}."
            )
        uncached = sorted(
            fqn
            for fqn in self.cache_params_map
            if self.location_map.get(fqn) != "UVM_CACHING"
        )
        if uncached:
            raise ValueError(
                f"Cache settings must reference UVM_CACHING tables: {uncached}."
            )
        table_wise_fqns = {
            fqn
            for fqn, sharding_type in self.sharding_map.items()
            if sharding_type == EmbeddingShardingType.TABLE_WISE
        }
        owner_fqns = set(self.table_wise_rank_map)
        if owner_fqns != table_wise_fqns:
            missing = sorted(table_wise_fqns - owner_fqns)
            unexpected = sorted(owner_fqns - table_wise_fqns)
            raise ValueError(
                "Table-wise placements must have exactly one owner rank: "
                f"missing={missing}, unexpected={unexpected}."
            )
        invalid_owners = {
            fqn: rank for fqn, rank in self.table_wise_rank_map.items() if rank < 0
        }
        if invalid_owners:
            raise ValueError(
                f"Table-wise owner ranks must be non-negative: {invalid_owners}."
            )
        table_row_wise_fqns = {
            fqn
            for fqn, sharding_type in self.sharding_map.items()
            if sharding_type == EmbeddingShardingType.TABLE_ROW_WISE
        }
        node_fqns = set(self.table_row_wise_group_map)
        if node_fqns != table_row_wise_fqns:
            raise ValueError(
                "Table-row-wise placements must have exactly one node: "
                f"missing={sorted(table_row_wise_fqns - node_fqns)}, "
                f"unexpected={sorted(node_fqns - table_row_wise_fqns)}."
            )
        node_size = self.table_row_wise_group_size
        if (node_size is None) != (not table_row_wise_fqns):
            raise ValueError(
                "table_row_wise_group_size must be set exactly when the plan has "
                f"table-row-wise placements; got {node_size}."
            )
        # `build_embedding_plan` resolves a node of one rank to table-wise.
        if node_size is not None and node_size < 2:
            raise ValueError(
                "Table-row-wise nodes need at least 2 ranks, got "
                f"{node_size}; plan a table on one rank table-wise."
            )
        invalid_nodes = {
            fqn: node for fqn, node in self.table_row_wise_group_map.items() if node < 0
        }
        if invalid_nodes:
            raise ValueError(
                f"Table-row-wise nodes must be non-negative: {invalid_nodes}."
            )

    @property
    def param_fqns(self) -> Set[str]:
        """All parameter FQNs covered by this plan."""
        return set(self.sharding_map.keys())

    def is_embedding_param(self, fqn: str) -> bool:
        """Return True if *fqn* is an embedding param in this plan."""
        return fqn in self.sharding_map

    def is_row_wise(self, fqn: str) -> bool:
        """Return True if *fqn* is assigned row-wise sharding."""
        return self.sharding_map.get(fqn) == EmbeddingShardingType.ROW_WISE

    def is_table_wise(self, fqn: str) -> bool:
        """Return True if *fqn* is assigned table-wise sharding."""
        return self.sharding_map.get(fqn) == EmbeddingShardingType.TABLE_WISE

    def table_wise_owner(self, fqn: str) -> int:
        """Return the owner rank for a table-wise embedding parameter."""
        if not self.is_table_wise(fqn):
            raise ValueError(f"Embedding parameter {fqn!r} is not table-wise.")
        return self.table_wise_rank_map[fqn]

    def row_ranks(self, fqn: str, world_size: int) -> range:
        """The ranks that hold rows of embedding parameter ``fqn``, each a
        ``row_block`` of them: every rank for row-wise, the owner for
        table-wise, and the table's node for table-row-wise."""
        sharding_type = self.sharding_map.get(fqn)
        if sharding_type == EmbeddingShardingType.ROW_WISE:
            return range(world_size)
        if sharding_type == EmbeddingShardingType.TABLE_WISE:
            owner_rank = self.table_wise_rank_map[fqn]
            ranks = range(owner_rank, owner_rank + 1)
        elif sharding_type == EmbeddingShardingType.TABLE_ROW_WISE:
            node_size = self.table_row_wise_group_size
            assert node_size is not None
            if world_size % node_size != 0 or node_size == world_size:
                raise ValueError(
                    f"Table-row-wise nodes of {node_size} ranks must split world "
                    f"size {world_size} into several nodes; a node of every rank "
                    "places a table as row-wise does."
                )
            first_rank = self.table_row_wise_group_map[fqn] * node_size
            ranks = range(first_rank, first_rank + node_size)
        else:
            raise ValueError(f"{fqn!r} is not an embedding parameter in this plan.")
        if ranks.stop > world_size:
            raise ValueError(
                "Embedding placements must be inside the world: "
                f"{fqn!r} is placed on ranks {list(ranks)}, outside world size "
                f"{world_size}."
            )
        return ranks
