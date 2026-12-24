# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Single-trace TBE training.

The frontend identifies tables before sharding. Bind their local weights and
optimizer state during capture. Only routing metadata survives into the joint
FX rewrite, where the router pairs lookups and updates by TBE handle.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, ExitStack
from copy import copy
from dataclasses import dataclass
from typing import Any, cast

import torch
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
from recir.ops.fake.managed_collision import localize_mpzch_table
from recir.region_transforms.base import RegionTransform
from recir.region_transforms.tbe.frontend import (
    bind_collection,
    Collection,
    Groups,
    plan_collections,
    Pooling,
    Table,
)
from recir.region_transforms.tbe.router import _CompiledGroup, TBEGroupRouter
from recir.utils.graph import node_argument
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.distributed import ProcessGroup
from torch.distributed.tensor import DeviceMesh


_TBE_ROOT_NAME: str = "_recir_tbe_sparse_groups"


@dataclass(frozen=True)
class _OptimizerSettings:
    learning_rate: float
    eps: float
    stochastic_rounding: bool
    learning_rate_tensor: torch.Tensor | None

    def for_group(self, group: dict[str, Any]) -> _OptimizerSettings:
        for option in ("weight_decay", "lr_decay", "maximize"):
            if group.get(option, 0):
                raise NotImplementedError(f"TBE does not support {option}.")
        lr = group.get("lr", self.learning_rate)
        eps = group.get("eps", self.eps)
        if isinstance(lr, torch.Tensor):
            LocalTBEGroup.validate_learning_rate_tensor(lr)
        if isinstance(eps, torch.Tensor) or not eps >= 0:
            raise ValueError("TBE eps must be a nonnegative scalar, not a tensor.")
        rate = float(lr)
        if not rate >= 0:
            raise ValueError("TBE learning rate must be nonnegative.")
        return _OptimizerSettings(
            rate,
            float(eps),
            bool(group.get("stochastic_rounding", self.stochastic_rounding)),
            lr if isinstance(lr, torch.Tensor) else None,
        )


@dataclass(frozen=True)
class _Shard:
    table: Table
    parameter: nn.Parameter
    sharding: EmbeddingShardingType
    optimizer: torch.optim.Optimizer
    settings: _OptimizerSettings
    global_rows: int
    rows: range
    ranks: range
    pooling: Pooling
    location: str
    cache: EmbeddingCacheParams

    def group_key(self) -> tuple[object, ...]:
        # A shared LR tensor is a mutable schedule, not just its current value.
        return (
            self.table.managed is not None,
            self.sharding,
            self.ranks,
            self.pooling,
            self.parameter.device,
            self.parameter.dtype,
            self.parameter.shape[1],
            self.location,
            self.cache,
            self.settings.learning_rate,
            self.settings.eps,
            self.settings.stochastic_rounding,
            id(self.settings.learning_rate_tensor),
        )

    def local_table(self, world_size: int, rollback: ExitStack) -> LocalTBETable:
        remap = None
        if self.table.managed is not None:
            wrapper, name = self.table.managed
            modules = wrapper._managed_collision_collection._managed_collision_modules
            rollback.callback(modules.__setitem__, name, modules[name])
            remap = localize_mpzch_table(
                wrapper,
                name,
                self.table.fqn,
                self.rows,
                self.parameter.device,
                world_size,
            )
        return LocalTBETable(
            name=self.table.fqn,
            local_rows=max(1, len(self.rows)),
            embedding_dim=int(self.parameter.shape[1]),
            location=self.location,
            init_fn=None if remap is None else remap.init_fn,
            remap=None if remap is None else remap.remap,
            buckets=None if remap is None else remap.buckets,
        )

    def source_weight(self) -> torch.Tensor:
        # FBGEMM needs a placeholder row even on a non-owner.
        if self.rows:
            return self.parameter
        return self.parameter.new_zeros((1, self.parameter.shape[1]))


def _cache_params(plan: EmbeddingShardingPlan, fqn: str) -> EmbeddingCacheParams:
    if plan.location_map.get(fqn) != "UVM_CACHING":
        return EmbeddingCacheParams()
    params = plan.cache_params_map.get(fqn, EmbeddingCacheParams())
    return EmbeddingCacheParams(
        load_factor=DEFAULT_CACHE_LOAD_FACTOR
        if params.load_factor is None
        else params.load_factor,
        algorithm=DEFAULT_CACHE_ALGORITHM
        if params.algorithm is None
        else params.algorithm,
    )


class TBESparseEmbeddingTransform(RegionTransform):
    """Use grouped local TBE while retaining sparse collectives in the graph.

    Supports unpooled, SUM/MEAN pooled and weighted SUM pooled one-dimensional
    feature ID tensors with Exact RowWiseAdagrad and no weight decay. Features
    of one collection share a group when their placement, pooling, storage and
    optimizer settings agree. Each collection must run once per training step.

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
        mod: nn.Module,
        *,
        process_group: ProcessGroup | None = None,
        embedding_plan: EmbeddingShardingPlan | None = None,
        num_embeddings_map: dict[str, int] | None = None,
        learning_rate: float = 0.1,
        eps: float = 1.0e-8,
        stochastic_rounding: bool = True,
        segments_per_feature: int = 128,
        use_index_dedup: bool = True,
    ) -> None:
        """Read collection metadata before sharding can replace parameters."""
        if segments_per_feature <= 0:
            raise ValueError("TBE segments per feature must be positive.")
        self.embedding_param_fqns = embedding_param_fqns
        self.mod = mod
        self.embedding_plan = embedding_plan or EmbeddingShardingPlan(
            sharding_map=dict.fromkeys(
                embedding_param_fqns, EmbeddingShardingType.ROW_WISE
            )
        )
        self._collections = plan_collections(mod, embedding_param_fqns)
        self._placements = {
            t.fqn: self._placement(t, mesh.size(), num_embeddings_map)
            for collection in self._collections
            for t in collection.sharded
        }
        self.default_settings = _OptimizerSettings(
            learning_rate, eps, stochastic_rounding, None
        )
        self._by_handle: dict[int, _CompiledGroup] = {}
        self._use_index_dedup = use_index_dedup
        self._router = TBEGroupRouter(
            mesh,
            process_group,
            segments_per_feature,
            self.embedding_plan.table_row_wise_group_size,
        )

    def _placement(
        self, table: Table, world_size: int, sizes: dict[str, int] | None
    ) -> tuple[int, range]:
        fqn = table.fqn
        ranks = self.embedding_plan.row_ranks(fqn, world_size)
        if not self.embedding_plan.is_row_wise(fqn):
            if table.managed is not None:
                raise NotImplementedError(
                    f"MPZCH table {fqn!r} must be a TBE table row-wise over every rank: its rows and remap state shard together by bucket."
                )
            if table.pooling == "none":
                raise NotImplementedError("Unpooled TBE requires row-wise sharding.")
        # Standalone transforms may receive an already sharded model.
        if sizes is not None and fqn not in sizes:
            raise ValueError(
                f"TBE table {fqn!r} needs its global row count: pass the pre-shard module or num_embeddings_map."
            )
        rows = sizes[fqn] if sizes is not None else int(table.module.weight.shape[0])
        return rows, ranks

    def validate_optimizers(self, optimizers: Sequence[torch.optim.Optimizer]) -> None:
        # Reject invalid owners before sharding mutates the model.
        self._optimizer_owners(optimizers)

    def _optimizer_owners(
        self, optimizers: Sequence[torch.optim.Optimizer]
    ) -> dict[str, tuple[torch.optim.Optimizer, _OptimizerSettings]]:
        by_param = {id(self.mod.get_parameter(fqn)): fqn for fqn in self._placements}
        owners = {}
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                params = [p for p in group["params"] if id(p) in by_param]
                if not params:
                    continue
                if not type(optimizer).__name__.endswith("RowWiseAdagrad"):
                    raise TypeError(
                        f"TBE embedding parameter {by_param[id(params[0])]!r} must use RowWiseAdagrad."
                    )
                settings = self.default_settings.for_group(group)
                for param in params:
                    fqn = by_param[id(param)]
                    if fqn in owners:
                        raise ValueError(
                            f"TBE embedding parameter {fqn!r} has multiple owners."
                        )
                    if group.get("initial_accumulator_value", 0) and param.numel():
                        source = optimizer.state.get(param, {}).get("sum")
                        if source is None or source.is_meta:
                            raise NotImplementedError(
                                "Nonzero initial_accumulator_value requires materialized Adagrad state."
                            )
                    owners[fqn] = (optimizer, settings)
        missing = self._placements.keys() - owners.keys()
        if missing:
            raise ValueError(f"TBE tables have no optimizer owner: {sorted(missing)}")
        return owners

    def _capture_shard(
        self,
        table: Table,
        optimizer: torch.optim.Optimizer,
        settings: _OptimizerSettings,
    ) -> _Shard:
        fqn = table.fqn
        parameter = self.mod.get_parameter(fqn)
        if parameter is not table.module.weight or parameter.ndim != 2:
            raise ValueError(f"Expected a 2-D shard on the original table for {fqn!r}.")
        global_rows, ranks = self._placements[fqn]
        rank = self._router.rank
        start, expected_local_rows = row_block(global_rows, ranks, rank)
        local_rows = int(parameter.shape[0])
        if local_rows != expected_local_rows:
            raise NotImplementedError(
                "TBE sparse routing received an unexpected local table shape; "
                f"{fqn!r} has global_rows={global_rows}, "
                f"local_rows={local_rows}, expected_local_rows={expected_local_rows}, "
                f"rank={rank}, world_size={self._router.world_size}."
            )
        # Only a table-wise owner can average an entire bag at lookup time.
        pooling = table.pooling
        if pooling == "mean" and not self.embedding_plan.is_table_wise(fqn):
            pooling = "sum"
        return _Shard(
            table=table,
            parameter=parameter,
            sharding=self.embedding_plan.sharding_map[fqn],
            optimizer=optimizer,
            settings=settings,
            global_rows=global_rows,
            rows=range(start, start + local_rows),
            ranks=ranks,
            pooling=pooling,
            location=self.embedding_plan.location_map.get(fqn, "HBM"),
            cache=_cache_params(self.embedding_plan, fqn),
        )

    @contextmanager
    def prepare_after_shard(
        self, module: nn.Module, optimizers: Sequence[torch.optim.Optimizer]
    ) -> Iterator[Callable[[fx.GraphModule], None]]:
        """Bind the current shards for one trace and commit only after validation."""
        if (
            module is not self.mod
            or not self._placements
            or hasattr(module, _TBE_ROOT_NAME)
        ):
            raise ValueError(
                "TBE requires its original module without existing TBE groups."
            )
        owners = self._optimizer_owners(optimizers)
        shards = {
            t.fqn: self._capture_shard(t, *owners[t.fqn])
            for collection in self._collections
            for t in collection.sharded
        }
        with ExitStack() as rollback, ExitStack() as forwards:
            rollback.callback(self._by_handle.clear)
            forwards.callback(self._placements.clear)
            forwards.callback(self._collections.clear)
            owner = nn.ModuleDict()
            for plan in self._collections:
                groups = self._create_groups(plan, shards, owner, rollback)
                forwards.enter_context(bind_collection(plan, groups))
            self.mod.add_module(_TBE_ROOT_NAME, owner)
            rollback.callback(delattr, self.mod, _TBE_ROOT_NAME)
            rollback.callback(
                self.embedding_param_fqns.intersection_update,
                self.embedding_param_fqns.copy(),
            )
            self._migrate_state(owner, shards, rollback)
            self.embedding_param_fqns.update(
                name for name, _ in owner.named_parameters(prefix=_TBE_ROOT_NAME)
            )
            yield self._validate_capture
            for group in owner.values():
                assert isinstance(group, LocalTBEGroup)
                for fqn in group.table_names:
                    shard = shards[fqn]
                    if shard.rows:
                        keep_table_parameter_in_sync(
                            shard.table.module, "weight", group
                        )
            rollback.pop_all()

    def _create_groups(
        self,
        plan: Collection,
        by_table: dict[str, _Shard],
        owner: nn.ModuleDict,
        rollback: ExitStack,
    ) -> Groups:
        grouped: dict[tuple[object, ...], list[_Shard]] = {}
        for table in plan.sharded:
            shard = by_table[table.fqn]
            grouped.setdefault(shard.group_key(), []).append(shard)
        # All remaps must precede the first row reset in this MC-EBC.
        if sum(g[0].table.managed is not None for g in grouped.values()) > 1:
            raise NotImplementedError(
                "MPZCH tables of one MC-EBC must share one TBE group."
            )
        groups = []
        for shards in grouped.values():
            group = self._create_local_tbe_group(shards, rollback)
            owner[f"group_{len(owner)}"] = group
            self._by_handle[group._recir_handle] = _CompiledGroup.from_tables(
                group,
                [s.global_rows for s in shards],
                shards[0].ranks,
                shards[0].parameter.device,
                dedup=self._use_index_dedup and plan.packed_dtype is None,
            )
            groups.append((group, [s.table for s in shards]))
        return groups

    def _create_local_tbe_group(
        self, shards: Sequence[_Shard], rollback: ExitStack
    ) -> LocalTBEGroup:
        first = shards[0]
        is_pooled = first.pooling != "none"
        tables = [s.local_table(self._router.world_size, rollback) for s in shards]
        with unset_fake_temporarily():
            group = LocalTBEGroup(
                tables,
                tuple(i for i, s in enumerate(shards) for _ in s.table.features),
                device=first.parameter.device,
                weight_dtype=first.parameter.dtype,
                output_dtype=torch.float32 if is_pooled else None,
                learning_rate=first.settings.learning_rate,
                learning_rate_tensor=first.settings.learning_rate_tensor,
                eps=first.settings.eps,
                stochastic_rounding=first.settings.stochastic_rounding,
                segments_per_feature=1
                if is_pooled
                else self._router.segments_per_feature,
                pooling_mode=first.pooling,
                cache_load_factor=first.cache.load_factor,
                cache_algorithm=first.cache.algorithm,
            )
            group.load_table_weights(tuple(s.source_weight() for s in shards))
        return group

    @staticmethod
    @torch.no_grad()
    def _migrate_state(
        owner: nn.ModuleDict, shards: dict[str, _Shard], rollback: ExitStack
    ) -> None:
        # Rewrite each optimizer group once even when it spans several TBEs.
        optimizers = dict.fromkeys(state.optimizer for state in shards.values())
        for opt in optimizers:
            rollback.callback(setattr, opt, "state", opt.state)
            opt.state = copy(opt.state)
        replacements: dict[nn.Parameter, nn.Parameter | None] = {}
        for group in owner.values():
            assert isinstance(group, LocalTBEGroup)
            for fqn, weight, (accumulator,) in zip(
                group.table_names,
                group.split_embedding_weights(),
                group.split_optimizer_states(),
                strict=True,
            ):
                state = shards[fqn]
                original = state.parameter
                checkpoint = state.optimizer.state.pop(original, {})
                if not state.rows:
                    replacements[original] = None
                    continue
                table = state.table.module
                rollback.callback(setattr, table, "weight", original)
                view = nn.Parameter(weight, requires_grad=False)
                table.weight = view
                source = checkpoint.get("sum")
                if source is not None:
                    if source.is_meta:
                        accumulator.zero_()
                    else:
                        accumulator.copy_(source.reshape_as(accumulator))
                # TorchRec needs the original step field on reload. TensorLR has none.
                migrated = {"sum": accumulator.reshape(-1, 1)}
                if "step" in checkpoint:
                    migrated["step"] = checkpoint["step"]
                state.optimizer.state[view] = migrated
                replacements[original] = view
        for opt in optimizers:
            for params in opt.param_groups:
                rollback.callback(params.__setitem__, "params", params["params"])
                params["params"] = [
                    view
                    for p in params["params"]
                    if (view := replacements.get(p, p)) is not None
                ]

    def _validate_capture(self, gm: fx.GraphModule) -> None:
        # One return per parameter is the mandatory state echo. A second
        # occurrence in the user's outputs is an observable read too.
        (output,) = gm.graph.find_nodes(op="output")
        returned = Counter(torch.utils._pytree.tree_leaves(output.args))
        for node in gm.graph.find_nodes(op="placeholder"):
            if node.meta.get("fqn") in self._placements and (
                node.users.keys() != {output} or returned[node] != 1
            ):
                raise NotImplementedError(
                    f"Unclaimed read of TBE weight {node.meta['fqn']}"
                )
        self._group_calls(gm, torch.ops.recir.tbe_forward.default)
        self._group_calls(gm, torch.ops.recir.tbe_backward_update.default)

    def _group_calls(
        self, gm: fx.GraphModule, target: torch._ops.OpOverload
    ) -> dict[int, fx.Node]:
        nodes = gm.graph.find_nodes(op="call_function", target=target)
        by_handle = {cast(int, node_argument(n, "handle")): n for n in nodes}
        if len(nodes) != len(by_handle) or by_handle.keys() != self._by_handle.keys():
            raise NotImplementedError(
                f"Expected one {target} per TBE group. Keep stateful lookups outside checkpointed regions."
            )
        return by_handle

    def finalize_compiled_graph(self, gm: fx.GraphModule) -> None:
        if self._router.world_size == 1 or not self._by_handle:
            return
        forwards = self._group_calls(gm, torch.ops.recir.tbe_forward.default)
        updates = self._group_calls(gm, torch.ops.recir.tbe_backward_update.default)
        # Collectives follow the actual forward, not module registration order.
        for index, (handle, forward) in enumerate(forwards.items()):
            self._router.route_group(
                gm, forward, updates[handle], self._by_handle[handle], index
            )
        gm.graph.lint()
        gm.recompile()
