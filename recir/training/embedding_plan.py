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
replicated (excluded from the plan). A TorchRec ``ShardingPlan``, when given,
places every table instead.

The plan's FQN set is what downstream optimizer setup reads to split params into
sparse vs dense (see ``setup._partition_params``).

Framework-agnostic: torch + recir.distributed.sharding_plan + the EmbeddingTable config.
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import Any, Dict, Iterable, Mapping, Optional, Protocol, Set

import torch
from recir.distributed.sharding_plan import (
    EmbeddingCacheParams,
    EmbeddingShardingPlan,
    EmbeddingShardingType,
    row_block,
)
from torch.distributed._shard.sharding_spec import EnumerableShardingSpec
from torchrec.distributed.types import (
    EmbeddingModuleShardingPlan,
    ParameterSharding,
    ShardingPlan,
    ShardingType,
)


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


_COMPUTE_KERNEL_TO_LOCATION: Dict[str, str] = {
    "fused": "HBM",
    "dense": "HBM",
    "fused_uvm": "UVM",
    "fused_uvm_caching": "UVM_CACHING",
}


def _planned_location(
    fqn: str,
    parameter_sharding: ParameterSharding,
    declared_location: str | None,
) -> str | None:
    """Resolve storage location from TorchRec's ``compute_kernel`` and verify
    consistency with any ``declared_location`` on ``EmbeddingTable``."""
    planned_location = _COMPUTE_KERNEL_TO_LOCATION.get(
        parameter_sharding.compute_kernel
    )
    if (
        declared_location is not None
        and planned_location is not None
        and declared_location != planned_location
    ):
        raise ValueError(
            f"Embedding parameter {fqn!r} declares {declared_location} location, "
            "but the sharding plan uses compute kernel "
            f"{parameter_sharding.compute_kernel!r} ({planned_location})."
        )
    return declared_location if declared_location is not None else planned_location


def _planned_placement(
    fqn: str,
    name: str,
    planned: Mapping[str, ParameterSharding],
    declared: ShardingType | None,
) -> tuple[ShardingType, int]:
    """The sharding type and node size TorchRec ``planned`` for table
    ``name``, which must agree with its ``declared`` sharding. A table-row-wise
    table's ranks are its node."""
    parameter_sharding = planned.get(name)
    if parameter_sharding is None:
        raise ValueError(f"The sharding plan does not place table {name!r}.")
    planned_type = ShardingType(parameter_sharding.sharding_type)
    if declared is not None and declared != planned_type:
        raise ValueError(
            f"Embedding parameter {fqn!r} declares {declared.value} sharding, "
            f"but the sharding plan places it {planned_type.value}."
        )
    if (parameter_sharding.num_twrw_groups or 1) > 1:
        raise NotImplementedError(
            f"The sharding plan places table-row-wise {fqn!r} on "
            f"{parameter_sharding.num_twrw_groups} nodes; RecIR places it on one."
        )
    if not parameter_sharding.ranks:
        raise ValueError(f"The sharding plan gives {fqn!r} no ranks.")
    return planned_type, len(parameter_sharding.ranks)


def _resolve_sharding(
    fqn: str,
    name: str,
    param: torch.nn.Parameter,
    table: EmbeddingTable | None,
    world_size: int,
    local_world_size: int | None,
    planned: Mapping[str, ParameterSharding] | None,
) -> EmbeddingShardingType | None:
    """Resolve the sharding table ``name`` declares, or the one TorchRec
    ``planned`` for it."""
    if table is not None:
        expected_shape = (table.num_embeddings, table.embedding_dim)
        if tuple(param.shape) != expected_shape:
            raise ValueError(
                f"Embedding parameter {fqn!r} has shape {tuple(param.shape)}, "
                f"expected unsharded table shape {expected_shape}."
            )
    declared = table.sharding if table is not None else None
    if planned is not None:
        declared, local_world_size = _planned_placement(fqn, name, planned, declared)
    if declared == ShardingType.TABLE_WISE:
        return EmbeddingShardingType.TABLE_WISE
    if declared == ShardingType.TABLE_ROW_WISE:
        if local_world_size is None:
            raise ValueError(
                f"Embedding parameter {fqn!r} is TABLE_ROW_WISE; pass "
                "local_world_size or sharding_plan to resolve its node placement."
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


def _algorithm_name(algorithm: object) -> Optional[str]:
    """``algorithm``, an FBGEMM ``CacheAlgorithm`` or its name, by name."""
    if algorithm is None or isinstance(algorithm, str):
        return algorithm
    if isinstance(algorithm, Enum):
        return algorithm.name
    raise TypeError(f"Expected an FBGEMM CacheAlgorithm, got {algorithm!r}.")


def _cache_params_map(
    location_map: Mapping[str, str],
    matched_tables: Mapping[str, tuple[str, torch.Size]],
    embedding_tables: Mapping[str, EmbeddingTable] | None,
    planned: Mapping[str, ParameterSharding] | None,
    defaults: EmbeddingCacheParams | None,
) -> Dict[str, EmbeddingCacheParams]:
    """The cache settings of the ``UVM_CACHING`` tables in ``location_map``:
    TorchRec's planned ones, else the table's own, each completed from
    ``defaults``. Tables without any keep FBGEMM's defaults."""
    defaults = defaults or EmbeddingCacheParams()
    cache_params_map: Dict[str, EmbeddingCacheParams] = {}
    for fqn, location in location_map.items():
        if location != "UVM_CACHING":
            continue
        name = matched_tables[fqn][0]
        if planned is not None:
            own = planned[name].cache_params
            load_factor = None if own is None else own.load_factor
            algorithm = None if own is None else own.algorithm
        else:
            # Table configs may optionally declare per-table cache settings.
            table = (embedding_tables or {}).get(name)
            load_factor = getattr(table, "cache_load_factor", None)
            algorithm = getattr(table, "cache_algorithm", None)
        cache_params = EmbeddingCacheParams(
            load_factor=defaults.load_factor if load_factor is None else load_factor,
            algorithm=defaults.algorithm
            if algorithm is None
            else _algorithm_name(algorithm),
        )
        if cache_params != EmbeddingCacheParams():
            cache_params_map[fqn] = cache_params
    return cache_params_map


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


def _planned_shardings(sharding_plan: ShardingPlan) -> Dict[str, ParameterSharding]:
    """TorchRec's placements by table name."""
    shardings: Dict[str, ParameterSharding] = {}
    for module_plan in sharding_plan.plan.values():
        if not isinstance(module_plan, EmbeddingModuleShardingPlan):
            continue
        for name, parameter_sharding in module_plan.items():
            if name in shardings:
                raise ValueError(
                    f"The sharding plan places table {name!r} in more than one "
                    "module; tables are matched by name."
                )
            shardings[name] = parameter_sharding
    return shardings


def _imported_plan(
    sharding_map: Dict[str, EmbeddingShardingType],
    location_map: Dict[str, str],
    cache_params_map: Dict[str, EmbeddingCacheParams],
    planned: Mapping[str, ParameterSharding],
    matched_tables: Mapping[str, tuple[str, torch.Size]],
    world_size: int,
) -> EmbeddingShardingPlan:
    """The plan with the owner ranks and nodes TorchRec ``planned``. Raises
    unless table-row-wise nodes share one size and TorchRec's shards of each
    table are RecIR's row blocks of its ranks."""
    owners: Dict[str, int] = {}
    nodes: Dict[str, int] = {}
    node_sizes: Set[int] = set()
    for fqn, sharding in sharding_map.items():
        ranks = planned[matched_tables[fqn][0]].ranks or []
        if sharding == EmbeddingShardingType.TABLE_WISE:
            owners[fqn] = ranks[0]
        elif sharding == EmbeddingShardingType.TABLE_ROW_WISE:
            node_sizes.add(len(ranks))
            nodes[fqn] = ranks[0] // len(ranks)
    if len(node_sizes) > 1:
        raise ValueError(
            "Table-row-wise tables must share one node size; the sharding plan "
            f"uses {sorted(node_sizes)}."
        )
    plan = EmbeddingShardingPlan(
        sharding_map=sharding_map,
        location_map=location_map,
        table_wise_rank_map=owners,
        table_row_wise_group_map=nodes,
        table_row_wise_group_size=next(iter(node_sizes), None),
        cache_params_map=cache_params_map,
    )
    for fqn in sharding_map:
        name, shape = matched_tables[fqn]
        _check_row_blocks(fqn, planned[name], plan.row_ranks(fqn, world_size), shape)
    return plan


def _check_row_blocks(
    fqn: str, planned: ParameterSharding, ranks: range, shape: torch.Size
) -> None:
    """Raise unless TorchRec's shards of ``fqn`` are its ``row_block``s over
    ``ranks``. RecIR always splits rows into ceil-sized blocks; TorchRec need
    not, e.g. for ZCH tables' bucket-aligned splits."""
    spec = planned.sharding_spec
    if not isinstance(spec, EnumerableShardingSpec):
        raise ValueError(f"The sharding plan gives {fqn!r} no shard layout.")
    shards = {
        None if shard.placement is None else shard.placement.rank(): (
            shard.shard_offsets,
            shard.shard_sizes,
        )
        for shard in spec.shards
    }
    expected = {}
    for rank in ranks:
        first_row, rows = row_block(shape[0], ranks, rank)
        expected[rank] = ([first_row, 0], [rows, shape[1]])
    if shards != expected:
        raise ValueError(
            f"The sharding plan splits {fqn!r} into (offsets, sizes) by rank "
            f"{shards}, not RecIR's row blocks {expected}."
        )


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
    sharding_plan: Optional[ShardingPlan] = None,
    default_cache_params: Optional[EmbeddingCacheParams] = None,
) -> EmbeddingShardingPlan:
    """Resolve row-wise, table-wise, table-row-wise and replicated placements.

    Walks ``model.named_parameters()`` and matches FQNs ending in
    ``.{table_name}.weight`` against ``table_names``. Without
    ``sharding_plan``, explicit table-wise tables are assigned whole to balance
    table-wise-owned parameter bytes across ranks, and table-row-wise tables to
    balance their bytes across nodes; ties are broken by rank or node.
    Replicated and row-wise memory is outside this placement heuristic.

    ``local_world_size`` is the number of ranks per node and must divide
    ``world_size``. It is required when a table declares TABLE_ROW_WISE, which
    resolves to ROW_WISE on a single node and to TABLE_WISE on nodes of one
    rank.

    ``sharding_plan`` is TorchRec's plan of the same tables, e.g. that of the
    DMP reference a parity test compares against. Each matched table, found by
    name, takes its sharding type and ranks from the plan, which must agree
    with the table's declared sharding and split its rows into RecIR's row
    blocks of those ranks. Table-row-wise tables must each span one node, all
    nodes of one size. The plan thus fixes the node size, so
    ``local_world_size`` must be left unset.

    When ``embedding_tables`` is provided, the ``location`` field of each
    sharded table is stored in the plan's ``location_map`` so the compile path
    can pick the right allocator (UVM vs HBM) when materializing meta-device
    shards.

    A ``UVM_CACHING`` table's cache settings come from the TorchRec plan's
    ``cache_params`` when there is a plan, as TorchRec takes them, or else from
    the table's optional ``cache_load_factor`` and ``cache_algorithm`` fields.
    Settings that neither gives come from ``default_cache_params``, as TorchRec
    takes them from its sharder's fused parameters.
    """
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}.")
    if sharding_plan is not None and local_world_size is not None:
        raise ValueError(
            "The sharding plan fixes each table's ranks; do not also pass "
            "local_world_size."
        )
    if local_world_size is not None and (
        local_world_size <= 0 or world_size % local_world_size != 0
    ):
        raise ValueError(
            f"local_world_size {local_world_size} does not divide world size "
            f"{world_size}."
        )
    planned = None if sharding_plan is None else _planned_shardings(sharding_plan)
    # Table name and unsharded shape by matched FQN.
    matched_tables: Dict[str, tuple[str, torch.Size]] = {}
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
                matched_tables[fqn] = (name, param.shape)
                table = embedding_tables.get(name) if embedding_tables else None
                sharding = _resolve_sharding(
                    fqn, name, param, table, world_size, local_world_size, planned
                )
                resolved_sharding[fqn] = sharding
                declared_location = table.location.value if table is not None else None
                location = (
                    _planned_location(fqn, planned[name], declared_location)
                    if planned is not None
                    else declared_location
                )
                if location is not None:
                    resolved_locations[fqn] = location
                if sharding is None:
                    break
                sharding_map[fqn] = sharding
                if location is not None:
                    location_map[fqn] = location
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
    cache_params_map = _cache_params_map(
        location_map, matched_tables, embedding_tables, planned, default_cache_params
    )
    if planned is not None:
        return _imported_plan(
            sharding_map,
            location_map,
            cache_params_map,
            planned,
            matched_tables,
            world_size,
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
        cache_params_map=cache_params_map,
    )
