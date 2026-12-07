# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.


"""Embedding sharding plan for recir.

Builds an ``EmbeddingShardingPlan`` from the model's parameter FQNs and the
config-declared ``EmbeddingTable`` entries. The per-table
``EmbeddingTable.sharding`` field is authoritative. Row-wise tables are split
across every rank, table-row-wise tables across the ranks of one node,
table-wise tables are assigned whole to one rank, and data-parallel tables are
replicated (excluded from the plan).

The plan's FQN set is what downstream optimizer setup reads to split params into
sparse vs dense (see ``setup._partition_params``).

Framework-agnostic: torch + recir.distributed.sharding_plan + the EmbeddingTable config.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, Mapping, Optional, Protocol, Set

import torch
from recir.distributed.sharding_plan import EmbeddingShardingPlan, EmbeddingShardingType
from torchrec.distributed.types import ShardingType


class EmbeddingTable(Protocol):
    """The table fields required by the embedding planner."""

    @property
    def num_embeddings(self) -> int: ...

    @property
    def embedding_dim(self) -> int: ...

    @property
    def sharding(self) -> Optional[ShardingType]: ...

    # An enum whose ``.value`` is the storage location, e.g. "HBM" or "UVM".
    @property
    def location(self) -> Any: ...


logger: logging.Logger = logging.getLogger(__name__)

# Default ROW_WISE threshold for tables that do NOT declare a sharding type.
# An explicit EmbeddingTable.sharding always overrides this.
DEFAULT_ROW_WISE_MIN_ROWS = 1_000_000


def _safe_for_row_wise(num_embeddings: int, world_size: int) -> bool:
    """Check that ``torch.chunk(num_embeddings, world_size)`` produces
    exactly ``world_size`` chunks (no rank gets a 0-row shard).

    ``torch.chunk`` uses ``chunk_size = ceil(N / W)`` then
    ``torch.split(tensor, chunk_size)``, which yields
    ``ceil(N / chunk_size)`` chunks - often fewer than W when N is small
    or not divisible by W.
    """
    if world_size <= 1:
        return True
    chunk_size = (num_embeddings + world_size - 1) // world_size
    if chunk_size == 0:
        return False
    actual_chunks = (num_embeddings + chunk_size - 1) // chunk_size
    return actual_chunks >= world_size


def should_row_wise_shard(
    num_embeddings: int,
    world_size: int,
    declared: Optional[ShardingType] = None,
) -> bool:
    """Single source of truth for "row-wise shard vs replicate" per table.

    The per-table ``EmbeddingTable.sharding`` config is authoritative:

      * ``ROW_WISE``      -> row-wise shard. As in TorchRec, trailing ranks
        may own empty shards (4 rows on 8 ranks: 1,1,1,1,0,0,0,0); a lowering
        that cannot handle them rejects them.
      * ``DATA_PARALLEL`` -> replicate (never sharded, regardless of size).
      * any other explicit ShardingType must be handled by the caller or raises;
        it must never silently change into replication.
      * ``None`` (unset)  -> size-based default: row-wise iff the table is large
        (>= ``DEFAULT_ROW_WISE_MIN_ROWS``) AND safe to chunk; otherwise
        replicate.
    """
    if declared == ShardingType.ROW_WISE:
        return True
    if declared == ShardingType.DATA_PARALLEL:
        return False
    if declared is not None:
        raise NotImplementedError(
            f"should_row_wise_shard does not resolve {declared}; "
            "use build_embedding_plan for mixed placements."
        )
    # Unset: size-based default, still safety-gated.
    return num_embeddings >= DEFAULT_ROW_WISE_MIN_ROWS and _safe_for_row_wise(
        num_embeddings, world_size
    )


def _resolve_sharding(
    fqn: str,
    param: torch.nn.Parameter,
    table: EmbeddingTable | None,
    world_size: int,
    local_world_size: int | None,
) -> EmbeddingShardingType | None:
    if table is not None:
        expected_shape = (table.num_embeddings, table.embedding_dim)
        if tuple(param.shape) != expected_shape:
            raise ValueError(
                f"Embedding parameter {fqn!r} has shape {tuple(param.shape)}, "
                f"expected unsharded table shape {expected_shape}."
            )
    declared = table.sharding if table is not None else None
    if declared == ShardingType.TABLE_WISE:
        return EmbeddingShardingType.TABLE_WISE
    if declared == ShardingType.TABLE_ROW_WISE:
        if local_world_size is None:
            raise ValueError(
                f"Embedding parameter {fqn!r} is TABLE_ROW_WISE; pass "
                "local_world_size to resolve its node placement."
            )
        # A node of every rank places rows as ROW_WISE does, and a node of one
        # rank as TABLE_WISE does.
        if local_world_size == world_size:
            return EmbeddingShardingType.ROW_WISE
        if local_world_size == 1:
            return EmbeddingShardingType.TABLE_WISE
        return EmbeddingShardingType.TABLE_ROW_WISE
    if should_row_wise_shard(param.shape[0], world_size, declared):
        return EmbeddingShardingType.ROW_WISE
    logger.info(
        "[recir plan] %s (%d rows, %d ranks, sharding=%s): replicated",
        fqn,
        param.shape[0],
        world_size,
        declared.value if declared is not None else "default",
    )
    return None


def _assign_by_bytes(
    tables: Iterable[tuple[int, list[str]]], bin_count: int
) -> Dict[str, int]:
    """Assign each ``(bytes, aliases)`` table to one of ``bin_count`` bins,
    largest first onto the bin with the fewest bytes, ties to the lower bin.
    Tables of equal size go in order of their alias lists, so every rank
    computes the same result. Only the given tables count."""
    bin_bytes = [0] * bin_count
    assignment: Dict[str, int] = {}
    for table_bytes, aliases in sorted(tables, key=lambda item: (-item[0], item[1])):
        target = min(range(bin_count), key=lambda index: (bin_bytes[index], index))
        assignment.update({fqn: target for fqn in aliases})
        bin_bytes[target] += table_bytes
    return assignment


def _validate_shared_aliases(
    parameter_aliases: Dict[int, list[str]],
    resolved_sharding: Dict[str, EmbeddingShardingType | None],
    resolved_locations: Dict[str, str],
) -> None:
    for aliases in parameter_aliases.values():
        if len(aliases) == 1:
            continue
        configured_aliases = [alias for alias in aliases if alias in resolved_sharding]
        if configured_aliases and len(configured_aliases) != len(aliases):
            raise ValueError(
                "Shared embedding parameter aliases must all have an embedding "
                f"placement: aliases={aliases!r}, configured={configured_aliases!r}."
            )
        if len({resolved_sharding[alias] for alias in configured_aliases}) > 1:
            raise ValueError(
                "Shared embedding parameter aliases must use one sharding type: "
                f"aliases={aliases!r}."
            )
        alias_locations = {
            resolved_locations.get(alias, "HBM") for alias in configured_aliases
        }
        if len(alias_locations) > 1:
            raise ValueError(
                "Shared embedding parameter aliases must use one storage location: "
                f"aliases={aliases!r}, locations={sorted(alias_locations)!r}."
            )


def build_embedding_plan(
    model: torch.nn.Module,
    table_names: Set[str],
    world_size: int = 1,
    embedding_tables: Optional[Mapping[str, EmbeddingTable]] = None,
    local_world_size: Optional[int] = None,
) -> EmbeddingShardingPlan:
    """Resolve row-wise, table-wise, table-row-wise and replicated placements.

    Walks ``model.named_parameters()`` and matches FQNs ending in
    ``.{table_name}.weight`` against ``table_names``. Explicit table-wise tables
    are assigned whole to balance table-wise-owned parameter bytes across ranks,
    and table-row-wise tables to balance their bytes across nodes; ties are
    broken by rank or node. Replicated and row-wise memory is outside this
    placement heuristic.

    ``local_world_size`` is the number of ranks per node and must divide
    ``world_size``. It is required when a table declares TABLE_ROW_WISE, which
    resolves to ROW_WISE on a single node and to TABLE_WISE on nodes of one
    rank.

    When ``embedding_tables`` is provided, the ``location`` field of each
    sharded table is stored in the plan's ``location_map`` so the compile path
    can pick the right allocator (UVM vs HBM) when materializing meta-device
    shards.
    """
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}.")
    if local_world_size is not None and (
        local_world_size <= 0 or world_size % local_world_size != 0
    ):
        raise ValueError(
            f"local_world_size {local_world_size} does not divide world size "
            f"{world_size}."
        )
    sharding_map: Dict[str, EmbeddingShardingType] = {}
    location_map: Dict[str, str] = {}
    resolved_sharding: Dict[str, EmbeddingShardingType | None] = {}
    resolved_locations: Dict[str, str] = {}
    parameter_aliases: Dict[int, list[str]] = {}
    # (bytes, aliases) by parameter.
    table_wise_tables: Dict[int, tuple[int, list[str]]] = {}
    table_row_wise_tables: Dict[int, tuple[int, list[str]]] = {}
    matched = 0
    for fqn, param in model.named_parameters(remove_duplicate=False):
        parameter_aliases.setdefault(id(param), []).append(fqn)
        for name in table_names:
            if fqn.endswith(f".{name}.weight"):
                matched += 1
                table = embedding_tables.get(name) if embedding_tables else None
                sharding = _resolve_sharding(
                    fqn, param, table, world_size, local_world_size
                )
                resolved_sharding[fqn] = sharding
                if table is not None:
                    resolved_locations[fqn] = table.location.value
                if sharding is None:
                    break
                sharding_map[fqn] = sharding
                if table is not None:
                    location_map[fqn] = table.location.value
                unassigned = {
                    EmbeddingShardingType.TABLE_WISE: table_wise_tables,
                    EmbeddingShardingType.TABLE_ROW_WISE: table_row_wise_tables,
                }.get(sharding)
                if unassigned is not None:
                    _, aliases = unassigned.setdefault(
                        id(param),
                        (int(param.numel()) * param.element_size(), []),
                    )
                    aliases.append(fqn)
                break
    _validate_shared_aliases(
        parameter_aliases,
        resolved_sharding,
        resolved_locations,
    )
    assert matched > 0, (
        "No embedding params matched the configured table names. The FQN "
        "format produced by ECSparseArch may have changed."
    )
    node_count = world_size // (local_world_size or world_size)
    return EmbeddingShardingPlan(
        sharding_map=sharding_map,
        location_map=location_map,
        table_wise_rank_map=_assign_by_bytes(table_wise_tables.values(), world_size),
        table_row_wise_group_map=_assign_by_bytes(
            table_row_wise_tables.values(), node_count
        ),
        table_row_wise_group_size=local_world_size if table_row_wise_tables else None,
    )
