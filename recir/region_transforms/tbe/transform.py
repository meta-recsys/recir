# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""TBE-backed sharded sparse embedding transform.

The inner rewrite replaces compatible ``aten.embedding`` and
``aten._embedding_bag`` sites with grouped, rank-local FBGEMM TBE calls. The
outer rewrite keeps routing as ordinary functional collective nodes around the
opaque native TBE operators.

Every pooled table splits its rows over a range of ranks: all of them for
row-wise, the ranks of one node for table-row-wise, its owner for table-wise.
One router serves every pooled group, at its own lookup. Ranks outside a
group's range run the same routing and a lookup of no bags, so every rank
issues the same collectives.
"""

from __future__ import annotations

import operator
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import partial
from itertools import accumulate
from typing import Any, cast

import torch
import torch.distributed._functional_collectives as funcol
import torch.fx as fx
import torch.nn as nn
from recir.distributed.sharding_plan import (
    EmbeddingCacheParams,
    EmbeddingShardingPlan,
    EmbeddingShardingType,
    row_block,
)
from recir.embedding.tbe.local import (
    DEFAULT_CACHE_ALGORITHM,
    DEFAULT_CACHE_LOAD_FACTOR,
    keep_table_parameter_in_sync,
    LocalTBEGroup,
    LocalTBETable,
)
from recir.ops.fake.managed_collision import (
    localize_mpzch_table,
    LocalMPZCHTable,
    mpzch_table_fqns,
)
from recir.region_transforms.base import RegionTransform
from recir.region_transforms.core import _GRAD_ENABLED_META
from recir.region_transforms.sparse_embedding import _is_mpzch_lookup
from recir.region_transforms.tbe.collectives import _table_row_wise_group_names
from recir.region_transforms.tbe.graph_rewrites import (
    _coalesce_flat_output_cats,
    _CompiledGroup,
    _erase_remaps,
    _FeatureSite,
    _fused_unpooled_output_dtype,
    _inline_before,
    _lookup_site_from_node,
    _LookupSite,
    _mpzch_remap,
    _pack_kjt_group_inputs,
    _POOLED_DTYPE,
    _PoolingMode,
    _raise_on_split_tables,
    _replaced_remaps,
    _rewire_site_output,
    _rewrite_relevant_kjt_permutations,
    _set_value,
    _site_bag_source,
    _site_remaps,
    _sites_already_deduped,
    _tensor_value,
)
from recir.region_transforms.tbe.router import TBEGroupRouter
from recir.utils.graph import node_argument, set_node_argument
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.distributed import ProcessGroup
from torch.distributed.tensor import DeviceMesh
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


_TBE_ROOT_NAME: str = "_recir_tbe_sparse_groups"


@dataclass(frozen=True)
class _OptimizerSettings:
    learning_rate: float
    eps: float
    stochastic_rounding: bool
    learning_rate_tensor: torch.Tensor | None


@dataclass(frozen=True)
class _TableState:
    fqn: str
    parameter: nn.Parameter
    location: str
    optimizer: torch.optim.Optimizer | None
    optimizer_group: dict[str, Any] | None
    optimizer_state: dict[str, Any] | None
    settings: _OptimizerSettings


def _as_float(value: object, name: str) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"TBE {name} tensor must contain one value.")
        # This runs once during compilation, not in the training loop.
        return float(value.detach().to(device="cpu").item())
    if isinstance(value, (int, float)):
        return float(value)
    raise TypeError(f"Expected numeric TBE {name}, got {type(value).__name__}.")


def _mean_from_pooled_sum(
    pooled: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    lengths = offsets[1:] - offsets[:-1]
    divisor = lengths.clamp_min(1).to(pooled.dtype).unsqueeze(1)
    return pooled / divisor


def _mean_from_kjt_pooled_sum(
    pooled: torch.Tensor,
    lengths: torch.Tensor,
    key_index: int,
    num_keys: int,
) -> torch.Tensor:
    bag_lengths = lengths.reshape(num_keys, -1)[key_index]
    divisor = bag_lengths.clamp_min(1).to(pooled.dtype).unsqueeze(1)
    return pooled / divisor


class TBESparseEmbeddingTransform(RegionTransform):
    """Use grouped local TBE while retaining sparse collectives in the graph.

    Supports unpooled, SUM/MEAN pooled and weighted SUM pooled one-dimensional
    feature ID tensors with Exact RowWiseAdagrad and no weight decay. Compatible
    lookup sites are grouped by placement, pooling shape, weighting, dtype,
    device, embedding dimension, storage location, and optimizer settings, and
    pooled sites also by the KJT they look up, as DMP builds one TBE per sharded
    EBC.

    Pooled table-row-wise tables split their rows over the ranks of one node,
    as the plan's ``table_row_wise_group_size`` defines nodes; the transform
    creates and caches this rank's intra-node and cross-node subgroups on
    demand.

    The MPZCH tables of one MC-EBC patched by ``patch_mc_ebc_for_tracing``
    share one group, which takes their raw IDs, routed to the owners of their
    buckets, and remaps them before its lookup.
    """

    def __init__(
        self,
        embedding_param_fqns: set[str],
        mesh: DeviceMesh,
        mod: nn.Module | None = None,
        *,
        process_group: ProcessGroup | None = None,
        embedding_plan: EmbeddingShardingPlan | None = None,
        num_embeddings_map: dict[str, int] | None = None,
        learning_rate: float = 0.1,
        eps: float = 1.0e-8,
        stochastic_rounding: bool = True,
        segments_per_feature: int = 128,
        use_index_dedup: bool = True,
        forward_root_fqn: str | None = None,
        use_experimental_tbe: bool = False,
    ) -> None:
        """``forward_root_fqn``: the called module whose forward is re-traced
        and rewritten (it must own every TBE table; ``""`` is the root module).
        Defaults to the deepest such module.

        ``num_embeddings_map`` gives each table's global row count and defaults
        to the tables of ``mod``, the pre-shard module."""
        if segments_per_feature <= 0:
            raise ValueError("TBE segments per feature must be positive.")
        self.embedding_param_fqns = embedding_param_fqns
        self._source_fqns = set(embedding_param_fqns)
        self.mesh = mesh
        self.world_size = mesh.size()
        if process_group is not None and process_group.size() != self.world_size:
            raise ValueError(
                "TBE process group size must match the embedding device mesh size."
            )
        self.group_name = funcol._resolve_group_name(
            process_group if process_group is not None else (mesh, 0)
        )
        self.mod = mod
        self.embedding_plan = embedding_plan
        self.num_embeddings_map = num_embeddings_map or (
            {fqn: int(mod.get_parameter(fqn).shape[0]) for fqn in self._source_fqns}
            if mod is not None
            else {}
        )
        self.default_settings = _OptimizerSettings(
            learning_rate, eps, stochastic_rounding, None
        )
        self._table_states: dict[str, _TableState] = {}
        self._optimizers: tuple[torch.optim.Optimizer, ...] = ()
        # The groups a training graph's transform installed, which a graph
        # without optimizers looks its tables up through.
        self._training_groups: nn.ModuleDict | None = None
        self._compiled_groups: list[_CompiledGroup] = []
        self._requested_forward_root_fqn: str | None = forward_root_fqn
        self._forward_root_fqn: str | None = None
        self._segments_per_feature: int = segments_per_feature
        self._use_index_dedup: bool = use_index_dedup
        self._use_experimental_tbe: bool = use_experimental_tbe
        self._mpzch: dict[str, LocalMPZCHTable] = {}
        for fqn in self._source_fqns:
            self._row_ranks(fqn)
        self._intra_group_name: str | None = None
        self._cross_group_name: str | None = None
        local_size = (
            None if embedding_plan is None else embedding_plan.table_row_wise_group_size
        )
        if local_size is not None:
            self._intra_group_name, self._cross_group_name = (
                _table_row_wise_group_names(
                    mesh, process_group, local_size, self.group_name
                )
            )

    def _sharding_type(self, fqn: str) -> EmbeddingShardingType:
        if self.embedding_plan is None:
            return EmbeddingShardingType.ROW_WISE
        sharding_type = self.embedding_plan.sharding_map.get(fqn)
        if sharding_type is None:
            raise ValueError(
                f"Embedding sharding plan does not classify parameter {fqn!r}."
            )
        return sharding_type

    def _row_ranks(self, fqn: str) -> range:
        self._sharding_type(fqn)
        if self.embedding_plan is None:
            return range(self.world_size)
        return self.embedding_plan.row_ranks(fqn, self.world_size)

    def _stage_group_names(self, local_size: int) -> tuple[str | None, str | None]:
        """The process groups of a pooled group's two return stages: within
        its node, and across nodes."""
        if local_size == self.world_size:
            return self.group_name, None
        if local_size == 1:
            return None, self.group_name
        return self._intra_group_name, self._cross_group_name

    def _embedding_location(self, fqn: str) -> str:
        if self.embedding_plan is None:
            return "HBM"
        return self.embedding_plan.location_map.get(fqn, "HBM")

    def _cache_params(self, fqn: str) -> EmbeddingCacheParams:
        """``fqn``'s effective cache settings, normalizing unset fields to
        FBGEMM's defaults so equivalent tables share a group."""
        if self._embedding_location(fqn) != "UVM_CACHING":
            return EmbeddingCacheParams()
        params = (
            EmbeddingCacheParams()
            if self.embedding_plan is None
            else self.embedding_plan.cache_params_map.get(fqn, EmbeddingCacheParams())
        )
        return EmbeddingCacheParams(
            load_factor=(
                DEFAULT_CACHE_LOAD_FACTOR
                if params.load_factor is None
                else params.load_factor
            ),
            algorithm=(
                DEFAULT_CACHE_ALGORITHM
                if params.algorithm is None
                else params.algorithm
            ),
        )

    def _site_output_dtype(self, site: _LookupSite) -> torch.dtype:
        """Pooled lookups default to FP32; unpooled lookups fuse any uniform
        non-widening downstream cast or keep their table's weight dtype."""
        if site.pooling != "none":
            return _POOLED_DTYPE
        return _fused_unpooled_output_dtype(site) or _tensor_value(site.output).dtype

    def _rank(self) -> int:
        coordinate = self.mesh.get_coordinate()
        if coordinate is None:
            raise RuntimeError("Current rank is not part of the TBE device mesh.")
        return coordinate[0]

    def select_forward_root_fqns(
        self,
        called_modules: OrderedDict[
            str, tuple[nn.Module, tuple[Any, ...], dict[str, Any]]
        ],
    ) -> set[str]:
        candidates = [
            fqn
            for fqn in called_modules
            if not fqn
            or all(
                source == fqn or source.startswith(f"{fqn}.")
                for source in self._source_fqns
            )
        ]
        if not candidates:
            raise RuntimeError("No called module owns all TBE embedding parameters.")
        requested = self._requested_forward_root_fqn
        if requested is not None:
            if requested not in candidates:
                raise ValueError(
                    f"TBE forward root {requested!r} is not a called module that "
                    f"owns all TBE embedding parameters; candidates: {candidates}"
                )
            self._forward_root_fqn = requested
        else:
            self._forward_root_fqn = max(candidates, key=lambda fqn: fqn.count("."))
        return {self._forward_root_fqn}

    def transform_inputs(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        for value in (*args, *kwargs.values()):
            if isinstance(value, KeyedJaggedTensor):
                value.lengths()
                value.offsets()
        return args, kwargs

    def prepare_after_shard(
        self,
        module: nn.Module,
        optimizers: Sequence[torch.optim.Optimizer],
    ) -> None:
        self.mod = module
        self._optimizers = tuple(optimizers)
        groups = getattr(module, _TBE_ROOT_NAME, None)
        # A graph without optimizers is forward-only, as
        # `_prepare_data_parallel_trace` decides.
        if not optimizers and isinstance(groups, nn.ModuleDict):
            self._training_groups = groups
            prefix = f"{_TBE_ROOT_NAME}."
            self.embedding_param_fqns.update(
                name for name, _ in module.named_parameters() if name.startswith(prefix)
            )
            return
        self._table_states = {
            fqn: self._capture_table_state(module, fqn) for fqn in self._source_fqns
        }
        self._localize_mpzch_modules(module)

    def _localize_mpzch_modules(self, module: nn.Module) -> None:
        """Rebuild each MPZCH module for this rank's row block of its table."""
        for fqn in mpzch_table_fqns(module):
            if (
                fqn not in self._table_states
                or self._sharding_type(fqn) is not EmbeddingShardingType.ROW_WISE
            ):
                raise NotImplementedError(
                    f"MPZCH table {fqn!r} must be a TBE table row-wise over every "
                    "rank: its rows and its remap state shard together by bucket."
                )
            start, rows = row_block(
                self.num_embeddings_map[fqn], self._row_ranks(fqn), self._rank()
            )
            self._mpzch[fqn] = localize_mpzch_table(
                module,
                fqn,
                range(start, start + rows),
                self._table_states[fqn].parameter.device,
                self.world_size,
            )

    def _optimizer_entry(
        self,
        fqn: str,
        parameter: nn.Parameter,
    ) -> tuple[torch.optim.Optimizer, dict[str, Any]] | None:
        found = [
            (optimizer, group)
            for optimizer in self._optimizers
            for group in optimizer.param_groups
            if any(candidate is parameter for candidate in group["params"])
        ]
        if len(found) > 1:
            raise ValueError(f"TBE embedding parameter {fqn!r} has multiple owners.")
        return found[0] if found else None

    def _capture_table_state(self, module: nn.Module, fqn: str) -> _TableState:
        parameter = module.get_parameter(fqn)
        if parameter.dim() != 2:
            raise ValueError(f"TBE embedding parameter {fqn!r} must be 2-D.")
        # A shard's own row count cannot give the table's: shards may be uneven
        # or empty.
        if fqn not in self.num_embeddings_map:
            raise ValueError(
                f"TBE table {fqn!r} needs its global row count: pass the pre-shard "
                "module or num_embeddings_map."
            )
        global_rows = self.num_embeddings_map[fqn]
        rank = self._rank()
        local_rows = int(parameter.shape[0])
        expected_local_rows = row_block(global_rows, self._row_ranks(fqn), rank)[1]
        if local_rows != expected_local_rows:
            raise NotImplementedError(
                "TBE sparse routing received an unexpected local table shape; "
                f"{fqn!r} has global_rows={global_rows}, "
                f"local_rows={local_rows}, expected_local_rows={expected_local_rows}, "
                f"rank={rank}, world_size={self.world_size}."
            )
        optimizer_entry = self._optimizer_entry(fqn, parameter)
        if optimizer_entry is None:
            return _TableState(
                fqn,
                parameter,
                self._embedding_location(fqn),
                None,
                None,
                None,
                self.default_settings,
            )
        optimizer, group = optimizer_entry
        if not type(optimizer).__name__.endswith("RowWiseAdagrad"):
            raise TypeError(
                f"TBE embedding parameter {fqn!r} must use RowWiseAdagrad; "
                f"got {type(optimizer).__name__}."
            )
        weight_decay = _as_float(group.get("weight_decay", 0.0), "weight_decay")
        if weight_decay != 0.0:
            raise NotImplementedError(
                "TBE transform does not yet migrate weight decay."
            )
        lr_value = group.get("lr", self.default_settings.learning_rate)
        lr_tensor = lr_value if isinstance(lr_value, torch.Tensor) else None
        settings = _OptimizerSettings(
            _as_float(lr_value, "learning_rate"),
            _as_float(group.get("eps", self.default_settings.eps), "eps"),
            bool(group.get("stochastic_rounding", True)),
            lr_tensor,
        )
        state = optimizer.state.get(parameter)
        return _TableState(
            fqn,
            parameter,
            self._embedding_location(fqn),
            optimizer,
            group,
            state if isinstance(state, dict) else None,
            settings,
        )

    def transform_graph(
        self,
        gm: fx.GraphModule,
        called_modules: OrderedDict[
            str, tuple[nn.Module, tuple[Any, ...], dict[str, Any]]
        ],
    ) -> None:
        if not self._source_fqns:
            return
        bound = self._training_groups is not None
        if self.mod is None or not (bound or self._table_states):
            raise RuntimeError("prepare_after_shard must run before transform_graph.")
        if self._forward_root_fqn is None:
            raise RuntimeError("TBE forward root was not selected before tracing.")
        gm.graph.eliminate_dead_code()
        root_module = called_modules[self._forward_root_fqn][0]
        relative_fqns = [
            fqn for fqn, _ in root_module.named_parameters(remove_duplicate=False)
        ]
        placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
        weight_nodes: dict[fx.Node, str] = {}
        for placeholder, relative_fqn in zip(placeholders, relative_fqns):
            full_fqn = (
                f"{self._forward_root_fqn}.{relative_fqn}"
                if self._forward_root_fqn
                else relative_fqn
            )
            if full_fqn in self._source_fqns:
                weight_nodes[placeholder] = full_fqn
        sites: list[_LookupSite] = []
        for node in gm.graph.nodes:
            site = _lookup_site_from_node(node, weight_nodes)
            if site is not None:
                sites.append(site)
        rewritten_fqns = {site.fqn for site in sites}
        missing_fqns = self._source_fqns - rewritten_fqns
        # A forward-only graph may skip whole training groups.
        if missing_fqns and not bound:
            raise RuntimeError(
                "TBE sparse transform did not find lookup sites for sharded "
                f"embedding parameters: {sorted(missing_fqns)}"
            )
        _rewrite_relevant_kjt_permutations(gm, sites)
        if self._training_groups is not None:
            self._bind_training_groups(gm, sites, self._training_groups)
        else:
            self._rewrite_compatible_groups(gm, sites)
        self._collapse_pooled_cats(gm)
        gm.graph.eliminate_dead_code()
        gm.graph.lint()
        gm.recompile()

    def _rewrite_compatible_groups(
        self,
        gm: fx.GraphModule,
        sites: Sequence[_LookupSite],
    ) -> None:
        grouped: dict[tuple[object, ...], list[_LookupSite]] = {}
        # By the KJT split of an MC-EBC call, the keys of its MPZCH lookups.
        mpzch_keys: dict[object, set[tuple[object, ...]]] = {}
        for site in sites:
            state = self._table_states[site.fqn]
            parameter = state.parameter
            sharding_type = self._sharding_type(site.fqn)
            bag_source = _site_bag_source(site)
            is_mpzch = _mpzch_remap(site.indices) is not None
            key = (
                is_mpzch,
                sharding_type,
                self._row_ranks(site.fqn),
                site.pooling
                if sharding_type == EmbeddingShardingType.TABLE_WISE
                else site.pooling != "none",
                bag_source,
                site.weights is not None,
                self._site_output_dtype(site),
                parameter.device,
                parameter.dtype,
                int(parameter.shape[1]),
                state.location,
                # FBGEMM caches a group's tables together.
                self._cache_params(site.fqn),
                state.settings.learning_rate,
                state.settings.eps,
                state.settings.stochastic_rounding,
                id(state.settings.learning_rate_tensor),
            )
            grouped.setdefault(key, []).append(site)
            if is_mpzch:
                mpzch_keys.setdefault(bag_source, set()).add(key)
        _raise_on_split_tables(grouped.values())
        for keys in mpzch_keys.values():
            if len(keys) > 1:
                tables = sorted(site.fqn for key in keys for site in grouped[key])
                # Each group would reset its own tables' rows before its own
                # lookup, out of DMP's table order.
                raise NotImplementedError(
                    f"MPZCH tables {tables} of one MC-EBC must share one TBE group: "
                    "they need equal dimensions, dtypes, storage locations, cache "
                    "settings and optimizer settings."
                )
        module = self.mod
        if module is None:
            raise RuntimeError("prepare_after_shard must set the source module.")
        if hasattr(module, _TBE_ROOT_NAME):
            raise RuntimeError(f"Module already owns {_TBE_ROOT_NAME!r}.")
        owner = nn.ModuleDict()
        module.add_module(_TBE_ROOT_NAME, owner)
        for group_index, group_sites in enumerate(grouped.values()):
            table_order = tuple(dict.fromkeys(site.fqn for site in group_sites))
            ordered_sites = tuple(
                site
                for table_fqn in table_order
                for site in group_sites
                if site.fqn == table_fqn
            )
            self._rewrite_group(gm, owner, group_index, ordered_sites)

    def _rewrite_group(
        self,
        gm: fx.GraphModule,
        owner: nn.ModuleDict,
        group_index: int,
        sites: Sequence[_LookupSite],
    ) -> None:
        is_pooled = sites[0].pooling != "none"
        if any((site.pooling != "none") != is_pooled for site in sites):
            raise RuntimeError("TBE group mixed pooled and unpooled lookup sites.")
        sharding_type = self._sharding_type(sites[0].fqn)
        ranks = self._row_ranks(sites[0].fqn)
        if sharding_type != EmbeddingShardingType.ROW_WISE and not is_pooled:
            raise NotImplementedError(
                "Table-wise and table-row-wise TBE support pooled EBC lookups only."
            )
        pooling_mode = self._tbe_pooling(sites[0])
        if any(
            self._sharding_type(site.fqn) != sharding_type
            or self._row_ranks(site.fqn) != ranks
            or (
                sharding_type == EmbeddingShardingType.TABLE_WISE
                and site.pooling != pooling_mode
            )
            for site in sites
        ):
            raise RuntimeError("TBE group mixed embedding placements or pooling modes.")
        output_dtype = self._site_output_dtype(sites[0])
        table_fqns, local_tbe = self._create_local_tbe_group(
            sites, pooling_mode, output_dtype
        )
        owner_name = f"group_{group_index}"
        owner[owner_name] = local_tbe
        graph_name = f"_recir_tbe_group_{group_index}"
        gm.add_submodule(graph_name, local_tbe)
        self._migrate_group_state(table_fqns, local_tbe)
        insertion_target, grouped_output = self._insert_group_call(
            gm,
            graph_name,
            sites,
            is_pooled,
            output_dtype,
        )
        # The group remaps instead.
        replaced_remaps = _replaced_remaps(sites)
        self._replace_group_outputs(
            gm,
            grouped_output,
            insertion_target,
            sites,
            output_dtype,
        )
        _erase_remaps(gm, replaced_remaps)
        self._compiled_groups.append(self._build_compiled_group(sites, local_tbe))

    def _tbe_pooling(self, site: _LookupSite) -> _PoolingMode:
        """The pooling that a TBE group runs for ``site``: only a table-wise
        owner pools whole bags. Row blocks sum a MEAN lookup's bags into partial
        sums, and the lookup divides their total by its bag lengths."""
        if (
            site.pooling == "mean"
            and self._sharding_type(site.fqn) != EmbeddingShardingType.TABLE_WISE
        ):
            return "sum"
        return site.pooling

    def _bind_training_groups(
        self,
        gm: fx.GraphModule,
        sites: Sequence[_LookupSite],
        groups: nn.ModuleDict,
    ) -> None:
        """Look ``sites`` up through the training graph's ``groups``. A group
        takes this graph's lookups of its tables in its feature order, all or
        none of them; lookups of one table in graph order, as training ordered
        them."""
        pending: dict[str, list[_LookupSite]] = {}
        for site in sites:
            pending.setdefault(site.fqn, []).append(site)
        for group_index, module in enumerate(groups.values()):
            group = cast(LocalTBEGroup, module)
            tables = list(group.table_names)
            if not any(pending.get(fqn) for fqn in tables):
                continue
            try:
                group_sites = [
                    pending[tables[table]].pop(0) for table in group.feature_table_map
                ]
            except (KeyError, IndexError) as error:
                raise RuntimeError(
                    "A forward-only graph must look up all or none of the features "
                    f"of the training group of tables {tables}."
                ) from error
            self._check_bound_sites(group, group_sites)
            graph_name = f"_recir_tbe_group_{group_index}"
            gm.add_submodule(graph_name, group)
            insertion_target, grouped_output = self._insert_group_call(
                gm,
                graph_name,
                group_sites,
                group.pooling_mode != "none",
                group.output_dtype,
            )
            replaced_remaps = _replaced_remaps(group_sites)
            self._replace_group_outputs(
                gm,
                grouped_output,
                insertion_target,
                group_sites,
                group.output_dtype,
            )
            _erase_remaps(gm, replaced_remaps)
            self._compiled_groups.append(self._build_compiled_group(group_sites, group))
        leftover = sorted({site.fqn for left in pending.values() for site in left})
        if leftover:
            raise RuntimeError(
                f"A forward-only graph looks up tables {leftover} that no training "
                "group holds, or more often than the training graph does."
            )

    def _check_bound_sites(
        self, group: LocalTBEGroup, sites: Sequence[_LookupSite]
    ) -> None:
        """Verify ``sites`` match ``group``'s MPZCH (read-only), pooling,
        weighting, bag-source, and output-dtype invariants."""
        remaps = _site_remaps(sites)
        if bool(group._mpzch_remaps) != (remaps is not None):
            raise RuntimeError(
                f"Forward-only graph looks up {list(group.table_names)} {'without' if remaps is None else 'through'} MPZCH remaps, unlike the training graph."
            )
        if remaps is not None and not _is_mpzch_lookup(remaps[0]):
            raise RuntimeError(
                f"Forward-only graph remaps MPZCH tables {list(group.table_names)} in training mode; trace in eval mode."
            )
        bag_sources = {
            source for s in sites if (source := _site_bag_source(s)) is not None
        }
        weighted = {s.weights is not None for s in sites}
        if (
            any(self._tbe_pooling(s) != group.pooling_mode for s in sites)
            or len(weighted) > 1
            or (True in weighted and group.pooling_mode != "sum")
            or len(bag_sources) > 1
            or (
                group.pooling_mode == "none"
                and any(self._site_output_dtype(s) != group.output_dtype for s in sites)
            )
        ):
            raise RuntimeError(
                f"Forward-only lookup for {list(group.table_names)} mismatches training pooling/output dtype/weighting or has differing bag counts."
            )

    def _create_local_tbe_group(
        self,
        sites: Sequence[_LookupSite],
        pooling_mode: _PoolingMode,
        output_dtype: torch.dtype,
    ) -> tuple[tuple[str, ...], LocalTBEGroup]:
        is_pooled = pooling_mode != "none"
        table_fqns = tuple(dict.fromkeys(site.fqn for site in sites))
        table_index = {fqn: index for index, fqn in enumerate(table_fqns)}
        first_state = self._table_states[table_fqns[0]]
        is_mpzch = any(_mpzch_remap(site.indices) is not None for site in sites)
        for site in sites:
            if site.fqn in self._mpzch and _mpzch_remap(site.indices) is None:
                raise RuntimeError(
                    f"MPZCH table {site.fqn!r} was looked up without recir::mpzch_remap; "
                    "call patch_mc_ebc_for_tracing() before compiling."
                )
        # Grouping gives every table of a group the same cache settings.
        cache_params = self._cache_params(table_fqns[0])
        source_weights = tuple(self._tbe_source_weight(fqn) for fqn in table_fqns)
        tables = tuple(
            self._local_tbe_table(fqn, int(source_weight.shape[0]), use_mpzch=is_mpzch)
            for fqn, source_weight in zip(table_fqns, source_weights)
        )
        with unset_fake_temporarily():
            local_tbe = LocalTBEGroup(
                tables,
                tuple(table_index[site.fqn] for site in sites),
                device=first_state.parameter.device,
                weight_dtype=first_state.parameter.dtype,
                learning_rate=first_state.settings.learning_rate,
                learning_rate_tensor=first_state.settings.learning_rate_tensor,
                eps=first_state.settings.eps,
                stochastic_rounding=first_state.settings.stochastic_rounding,
                segments_per_feature=1 if is_pooled else self._segments_per_feature,
                pooling_mode=pooling_mode,
                output_dtype=output_dtype,
                cache_load_factor=cache_params.load_factor,
                cache_algorithm=cache_params.algorithm,
                use_experimental_tbe=self._use_experimental_tbe,
            )
            local_tbe.load_table_weights(source_weights)
        return table_fqns, local_tbe

    def _local_tbe_table(
        self, fqn: str, local_rows: int, *, use_mpzch: bool = True
    ) -> LocalTBETable:
        state = self._table_states[fqn]
        mpzch = self._mpzch.get(fqn) if use_mpzch else None
        return LocalTBETable(
            name=fqn,
            local_rows=local_rows,
            embedding_dim=int(state.parameter.shape[1]),
            location=state.location,
            init_fn=None if mpzch is None else mpzch.init_fn,
            remap=None if mpzch is None else mpzch.remap,
            buckets=None if mpzch is None else mpzch.buckets,
        )

    def _owns_table(self, fqn: str) -> bool:
        # Ranks outside a table's placement, and empty row blocks, hold no rows.
        return int(self._table_states[fqn].parameter.shape[0]) > 0

    def _tbe_source_weight(self, fqn: str) -> torch.Tensor:
        parameter = self._table_states[fqn].parameter
        if self._owns_table(fqn):
            return parameter
        return parameter.new_zeros((1, parameter.shape[1]))

    @staticmethod
    def _insert_group_call(
        gm: fx.GraphModule,
        graph_name: str,
        sites: Sequence[_LookupSite],
        is_pooled: bool,
        output_dtype: torch.dtype,
    ) -> tuple[fx.Node, fx.Node]:
        node_positions = {node: index for index, node in enumerate(gm.graph.nodes)}
        insertion_target = min(
            sites, key=lambda site: node_positions[site.output]
        ).output
        use_flat_kjt = is_pooled and sites[0].kjt is not None
        if use_flat_kjt and any(site.kjt is None for site in sites):
            raise RuntimeError(
                "TBE pooled group mixed flat-KJT and per-feature lookup sites."
            )
        if any(
            node_positions[node] >= node_positions[insertion_target]
            for site in sites
            for node in (
                (
                    site.kjt.values,
                    site.kjt.lengths,
                    site.kjt.weights,
                )
                if use_flat_kjt and site.kjt is not None
                else (site.indices, site.offsets, site.weights)
            )
            if node is not None
        ):
            raise RuntimeError("TBE feature inputs must be available before the group.")
        if (
            is_pooled
            and not use_flat_kjt
            and any(site.offsets is None for site in sites)
        ):
            raise RuntimeError("Pooled TBE lookup site is missing offsets.")
        kwargs: dict[str, Any] = {}
        # Grouping keeps MPZCH and other lookups apart.
        remaps = _site_remaps(sites)
        remap_state_nodes: list[fx.Node] = []
        if remaps is not None:
            identities = tuple(node_argument(remap, "identities") for remap in remaps)
            kwargs["identities"] = identities
            remap_state_nodes.extend(n for n in identities if isinstance(n, fx.Node))
            if not _is_mpzch_lookup(remaps[0]):
                metadata = tuple(node_argument(remap, "metadata") for remap in remaps)
                kwargs["metadata"] = metadata
                remap_state_nodes.extend(n for n in metadata if isinstance(n, fx.Node))
        if any(
            node_positions[node] >= node_positions[insertion_target]
            for node in remap_state_nodes
        ):
            raise RuntimeError("MPZCH state inputs must be available before the group.")
        if use_flat_kjt:
            flat_values, packed_lengths, flat_weights = _pack_kjt_group_inputs(
                gm, sites, insertion_target
            )
            if flat_weights is not None:
                kwargs["weights"] = (flat_weights,)
            call_args: tuple[Any, ...] = ((flat_values,),)
            call_kwargs: dict[str, Any] = {
                **kwargs,
                "packed_lengths": packed_lengths,
                "return_flat": True,
            }
        else:
            indices = (
                tuple(cast(fx.Node, node_argument(remap, "values")) for remap in remaps)
                if remaps is not None
                else tuple(site.indices for site in sites)
            )
            if sites[0].weights is not None:
                kwargs["weights"] = tuple(site.weights for site in sites)
            call_args = (
                (indices, tuple(cast(fx.Node, site.offsets) for site in sites))
                if is_pooled
                else (indices,)
            )
            call_kwargs = {**kwargs, "return_flat": True} if is_pooled else kwargs

        with gm.graph.inserting_before(insertion_target):
            grouped_output = gm.graph.call_module(
                graph_name, args=call_args, kwargs=call_kwargs
            )
            if is_pooled:
                first_val = _tensor_value(sites[0].output)
                grouped_output.meta["val"] = first_val.new_empty(
                    (first_val.shape[0], len(sites) * int(first_val.shape[1])),
                    dtype=output_dtype,
                )
        grad_flags = [
            site.output.meta[_GRAD_ENABLED_META]
            for site in sites
            if _GRAD_ENABLED_META in site.output.meta
        ]
        if grad_flags:
            grouped_output.meta[_GRAD_ENABLED_META] = any(grad_flags)
        return insertion_target, grouped_output

    @classmethod
    def _collapse_pooled_cats(cls, gm: fx.GraphModule) -> None:
        """Coalesce contiguous unit-step dim-1 slices of 2D pooled TBE outputs
        inside ``aten.cat(..., dim=1)`` (and erase the cat when one group
        covers all columns in order)."""
        pooled_outputs = {
            node
            for node in gm.graph.nodes
            if node.op == "call_module"
            and isinstance(
                sub := gm.get_submodule(cast(str, node.target)), LocalTBEGroup
            )
            and sub.pooling_mode != "none"
        }
        _coalesce_flat_output_cats(gm, pooled_outputs)

    def _replace_group_outputs(
        self,
        gm: fx.GraphModule,
        grouped_output: fx.Node,
        insertion_target: fx.Node,
        sites: Sequence[_LookupSite],
        output_dtype: torch.dtype,
    ) -> None:
        replacements: list[tuple[fx.Node, fx.Node]] = []
        for feature_index, site in enumerate(sites):
            output = self._replacement_output(
                gm,
                grouped_output,
                insertion_target,
                feature_index,
                site,
                output_dtype,
            )
            replacements.append((site.output, output))
        for original, replacement in replacements:
            _rewire_site_output(gm, original, replacement, output_dtype)

    def _replacement_output(
        self,
        gm: fx.GraphModule,
        grouped_output: fx.Node,
        insertion_target: fx.Node,
        feature_index: int,
        site: _LookupSite,
        output_dtype: torch.dtype,
    ) -> fx.Node:
        site_value = _tensor_value(site.output)
        with gm.graph.inserting_before(insertion_target):
            if site.pooling == "none":
                output = gm.graph.call_function(
                    operator.getitem, args=(grouped_output, feature_index)
                )
            else:
                dim = int(site_value.shape[1])
                output = gm.graph.call_function(
                    torch.ops.aten.slice.Tensor,
                    args=(
                        grouped_output,
                        1,
                        feature_index * dim,
                        (feature_index + 1) * dim,
                    ),
                )
            output.meta = dict(site.output.meta)
        if site_value.dtype != output_dtype:
            _set_value(output, site_value.to(output_dtype))
        # A MEAN lookup that the group summed divides by its bag lengths.
        if self._tbe_pooling(site) != site.pooling:
            if site.kjt is not None:
                output, _ = _inline_before(
                    gm,
                    insertion_target,
                    partial(
                        _mean_from_kjt_pooled_sum,
                        key_index=site.kjt.key_index,
                        num_keys=site.kjt.num_keys,
                    ),
                    (output, site.kjt.lengths),
                )
            else:
                offsets = cast(fx.Node, site.offsets)
                output, _ = _inline_before(
                    gm, insertion_target, _mean_from_pooled_sum, (output, offsets)
                )
            output.meta = dict(site.output.meta)
            if site_value.dtype != output_dtype:
                _set_value(output, site_value.to(output_dtype))
        return output

    def _build_compiled_group(
        self, sites: Sequence[_LookupSite], group: LocalTBEGroup
    ) -> _CompiledGroup:
        return _CompiledGroup(
            sites=tuple(
                _FeatureSite(
                    site.fqn, self.num_embeddings_map[site.fqn], group.embedding_dim
                )
                for site in sites
            ),
            device=_tensor_value(sites[0].output).device,
            hash_size_cumsum=self._dedup_hash_size_cumsum(sites),
            hash_size_offset=self._dedup_hash_size_offset(sites),
            is_pooled=group.pooling_mode != "none",
            ranks=self._row_ranks(sites[0].fqn),
            handle=group._recir_handle,
            mpzch_buckets=group.mpzch_buckets,
            already_deduped=_sites_already_deduped(sites),
        )

    def _dedup_hash_size_cumsum(
        self,
        sites: Sequence[_LookupSite],
    ) -> tuple[int, ...]:
        feature_hash_sizes: list[int] = []
        for table_fqn in dict.fromkeys(site.fqn for site in sites):
            table_feature_count = sum(site.fqn == table_fqn for site in sites)
            feature_hash_sizes.extend([0] * (table_feature_count - 1))
            feature_hash_sizes.append(self.num_embeddings_map[table_fqn])
        return (0, *accumulate(feature_hash_sizes))

    @staticmethod
    def _dedup_hash_size_offset(
        sites: Sequence[_LookupSite],
    ) -> tuple[int, ...]:
        feature_hash_size_lengths: list[int] = []
        for table_fqn in dict.fromkeys(site.fqn for site in sites):
            table_feature_count = sum(site.fqn == table_fqn for site in sites)
            feature_hash_size_lengths.append(table_feature_count)
            feature_hash_size_lengths.extend([0] * (table_feature_count - 1))
        return (0, *accumulate(feature_hash_size_lengths))

    def _checkpoint_optimizer_state(
        self,
        fqn: str,
        state: _TableState,
        tbe_states: Sequence[torch.Tensor],
    ) -> torch.Tensor | None:
        if not self._owns_table(fqn) or state.optimizer is None:
            return None
        if len(tbe_states) != 1:
            raise RuntimeError(
                f"TBE table {fqn!r} must expose one RowWiseAdagrad state."
            )
        checkpoint_state = tbe_states[0]
        source_sum = (
            state.optimizer_state.get("sum")
            if state.optimizer_state is not None
            else None
        )
        if isinstance(source_sum, torch.Tensor):
            reshaped_source = source_sum.reshape(checkpoint_state.shape)
            if reshaped_source.is_meta:
                # Primed meta Adagrad state represents zero initialization.
                checkpoint_state.zero_()
            else:
                checkpoint_state.copy_(reshaped_source)
        return checkpoint_state

    def _install_checkpoint_parameter(
        self,
        fqn: str,
        local_tbe: LocalTBEGroup,
        table_index: int,
    ) -> nn.Parameter | None:
        if not self._owns_table(fqn):
            return None
        parent, attribute = self._parameter_parent(fqn)
        checkpoint_parameter = nn.Parameter(
            local_tbe.split_embedding_weights()[table_index], requires_grad=False
        )
        setattr(parent, attribute, checkpoint_parameter)
        keep_table_parameter_in_sync(parent, attribute, local_tbe)
        return checkpoint_parameter

    @staticmethod
    def _replace_optimizer_parameter(
        state: _TableState,
        checkpoint_parameter: nn.Parameter | None,
        checkpoint_state: torch.Tensor | None,
    ) -> None:
        if state.optimizer is None or state.optimizer_group is None:
            return
        replacement_parameter = (
            checkpoint_parameter
            if checkpoint_parameter is not None
            else state.parameter
        )
        state.optimizer_group["params"] = [
            replacement_parameter if parameter is state.parameter else parameter
            for parameter in state.optimizer_group["params"]
            if parameter is not state.parameter or checkpoint_parameter is not None
        ]
        state.optimizer.state.pop(state.parameter, None)
        if checkpoint_parameter is not None and checkpoint_state is not None:
            state.optimizer.state[checkpoint_parameter] = {
                "sum": checkpoint_state.reshape(-1, 1)
            }

    @torch.no_grad()
    def _migrate_group_state(
        self,
        table_fqns: Sequence[str],
        local_tbe: LocalTBEGroup,
    ) -> None:
        tbe_states = local_tbe.split_optimizer_states()
        for table_index, fqn in enumerate(table_fqns):
            state = self._table_states[fqn]
            checkpoint_state = self._checkpoint_optimizer_state(
                fqn,
                state,
                tbe_states[table_index],
            )
            checkpoint_parameter = self._install_checkpoint_parameter(
                fqn, local_tbe, table_index
            )
            self._replace_optimizer_parameter(
                state,
                checkpoint_parameter,
                checkpoint_state,
            )
            if checkpoint_parameter is not None:
                # Drop references to the copied shard and its old optimizer
                # state so setup does not keep both the shards and every
                # group's storage live at once.
                self._table_states[fqn] = replace(
                    state, parameter=checkpoint_parameter, optimizer_state=None
                )
        module = self.mod
        if module is None:
            raise RuntimeError("prepare_after_shard must set the source module.")
        prefix = f"{_TBE_ROOT_NAME}."
        self.embedding_param_fqns.update(
            name for name, _ in module.named_parameters() if name.startswith(prefix)
        )

    def _parameter_parent(self, fqn: str) -> tuple[nn.Module, str]:
        assert self.mod is not None
        atoms = fqn.split(".")
        parent = self.mod
        for atom in atoms[:-1]:
            child = getattr(parent, atom)
            if not isinstance(child, nn.Module):
                raise TypeError(
                    f"Embedding parent {'.'.join(atoms[:-1])!r} is not a module."
                )
            parent = child
        return parent, atoms[-1]

    def finalize_compiled_graph(self, gm: fx.GraphModule) -> None:
        if not self._compiled_groups:
            return
        forwards = gm.graph.find_nodes(
            op="call_function", target=torch.ops.recir.tbe_forward.default
        )
        backwards = gm.graph.find_nodes(
            op="call_function", target=torch.ops.recir.tbe_backward_update.default
        )
        bwd_handles = {cast(int, node_argument(bwd, "handle")) for bwd in backwards}
        if self._training_groups is not None and bwd_handles:
            raise NotImplementedError(
                "A graph without optimizers runs TBE backward, which would update "
                "the training graph's tables."
            )
        # By handle: a forward-only graph may look up its training groups in
        # another order than training created them.
        groups = {
            group.handle: (index, group)
            for index, group in enumerate(self._compiled_groups)
        }
        handles = [cast(int, node_argument(forward, "handle")) for forward in forwards]
        if sorted(handles) != sorted(groups):
            raise RuntimeError(
                "TBE lookups changed between inner and outer traces: expected "
                f"{len(groups)} groups, found {len(forwards)} lookups."
            )
        for forward, handle in zip(forwards, handles, strict=True):
            if handle not in bwd_handles:
                # No backward will take this lookup's autograd context.
                set_node_argument(forward, "keep_context", False)
        if self.world_size > 1:
            router = TBEGroupRouter(
                world_size=self.world_size,
                rank=self._rank(),
                group_name=self.group_name,
                segments_per_feature=self._segments_per_feature,
                use_index_dedup=self._use_index_dedup,
                stage_group_names=self._stage_group_names,
            )
            for forward, handle in zip(forwards, handles, strict=True):
                group_index, group = groups[handle]
                router.route_group(
                    gm, forward, group, group_index, handle not in bwd_handles
                )
        gm.graph.lint()
        gm.recompile()
