# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Translate TorchRec collection calls to local TBE groups during capture.

A table owns one weight but can supply several feature streams. Positions are
in collection order, not KJT or TBE group order. Only the schema is static:
IDs, bag boundaries and scores come from the current call.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import cast, Literal

import torch
import torch.nn as nn
from recir.embedding.tbe.local import LocalTBEGroup
from recir.ops.fake.kjt import (
    _register_kjt_split_op,
    _split_bags,
    _traceable_ebc_forward,
    _traceable_ec_forward,
)
from recir.ops.fake.managed_collision import _traceable_mc_ebc_forward
from recir.ops.fake.packed_ec import _packed_ec_forward, packed_output_dtype
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    EmbeddingCollection,
)
from torchrec.modules.mc_embedding_modules import (
    BaseManagedCollisionEmbeddingCollection,
    ManagedCollisionEmbeddingBagCollection,
)
from torchrec.sparse.jagged_tensor import JaggedTensor, KeyedJaggedTensor, KeyedTensor
from torchrec.sparse.tensor_dict import maybe_td_to_kjt


Pooling = Literal["none", "sum", "mean"]


@dataclass(frozen=True)
class Table:
    fqn: str
    module: nn.Embedding | nn.EmbeddingBag
    pooling: Pooling
    # (output position, input key), or one stream of unique IDs for packed EC.
    features: tuple[tuple[int, str], ...]
    managed: tuple[ManagedCollisionEmbeddingBagCollection, str] | None = None

    def remap_module(self) -> nn.Module:
        assert self.managed is not None
        wrapper, name = self.managed
        return wrapper._managed_collision_collection._managed_collision_modules[name]


@dataclass(frozen=True)
class Collection:
    module: (
        EmbeddingCollection
        | EmbeddingBagCollection
        | ManagedCollisionEmbeddingBagCollection
    )
    sharded: list[Table]
    replicas: list[Table]
    packed_dtype: torch.dtype | None


# Each lookup consumes all features of its tables in order.
Groups = Sequence[tuple[LocalTBEGroup, list[Table]]]


def _managed_wrappers(
    module: nn.Module, sharded: set[str], by_param: dict[int, str]
) -> dict[nn.Module, ManagedCollisionEmbeddingBagCollection]:
    # Check the wrapper before filtering for standard EC/EBCs. Otherwise an
    # unplanned table can remap IDs independently on each rank.
    wrappers: dict[nn.Module, ManagedCollisionEmbeddingBagCollection] = {}
    remap_ids: set[int] = set()
    for wrapper in module.modules():
        if not isinstance(wrapper, BaseManagedCollisionEmbeddingCollection):
            continue
        if not isinstance(wrapper, ManagedCollisionEmbeddingBagCollection):
            if any(by_param[id(p)] in sharded for p in wrapper.parameters()):
                raise NotImplementedError("TBE cannot route unpooled managed tables.")
            continue
        ebc = wrapper._embedding_bag_collection
        if type(ebc) is not EmbeddingBagCollection:
            raise NotImplementedError("MPZCH requires a standard TorchRec EBC.")
        if getattr(wrapper.forward, "__func__", None) is not _traceable_mc_ebc_forward:
            raise NotImplementedError("Expected a traceable MC-EBC forward.")
        collision = wrapper._managed_collision_collection
        for name, remap in collision._managed_collision_modules.items():
            remap_ids.update(
                (id(remap._hash_zch_identities), id(remap._hash_zch_metadata))
            )
            fqn = by_param[id(ebc.embedding_bags[name].weight)]
            if fqn not in sharded:
                raise NotImplementedError(
                    f"MPZCH table {fqn!r} must be a TBE table row-wise over every rank."
                )
        wrappers[ebc] = wrapper
    if remap_ids:
        # Replacing a remap cannot rebind a second path to its identities or TTL.
        paths = Counter(
            id(t) for _, t in module.named_parameters(remove_duplicate=False)
        )
        paths.update(id(t) for _, t in module.named_buffers(remove_duplicate=False))
        if any(paths[key] > 1 for key in remap_ids):
            raise NotImplementedError("TBE cannot localize aliased MPZCH state.")
    return wrappers


def plan_collections(module: nn.Module, sharded: set[str]) -> list[Collection]:
    by_param: dict[int, str] = {}
    for name, param in module.named_parameters(remove_duplicate=False):
        previous = by_param.setdefault(id(param), name)
        if previous != name and (name in sharded or previous in sharded):
            raise NotImplementedError("TBE does not support tied parameter paths.")
    managed = _managed_wrappers(module, sharded, by_param)
    plans = []
    remaining = sharded.copy()
    for collection in module.modules():
        if (
            type(collection) is not EmbeddingCollection
            and type(collection) is not EmbeddingBagCollection
        ):
            continue
        if not any(by_param[id(p)] in remaining for p in collection.parameters()):
            continue
        wrapper = managed.get(collection)
        dtype = (
            packed_output_dtype(collection)
            if isinstance(collection, EmbeddingCollection)
            else None
        )
        tables = list(_tables(collection, by_param, wrapper, packed=dtype is not None))
        local = [t for t in tables if t.fqn in sharded]
        replicas = [t for t in tables if t.fqn not in sharded]
        remaining.difference_update(t.fqn for t in local)
        target = collection if wrapper is None else wrapper
        plans.append(Collection(target, local, replicas, dtype))
    if remaining:
        raise NotImplementedError(
            f"Expected standard TorchRec EC/EBC tables, got {sorted(remaining)}"
        )
    _register_kjt_split_op()
    return plans


def _tables(
    collection: EmbeddingCollection | EmbeddingBagCollection,
    by_param: dict[int, str],
    wrapper: ManagedCollisionEmbeddingBagCollection | None,
    *,
    packed: bool,
) -> Iterator[Table]:
    if isinstance(collection, EmbeddingBagCollection):
        modules = collection.embedding_bags
        expected = _traceable_ebc_forward
    else:
        modules = collection.embeddings
        names = [
            name for group in collection.embedding_names_by_table() for name in group
        ]
        if len(set(names)) != len(names):
            raise NotImplementedError("EC requires distinct output names.")
        expected = _traceable_ec_forward
    if (
        not packed
        and "forward" in vars(collection)
        and getattr(collection.forward, "__func__", None) is not expected
    ):
        raise NotImplementedError("Cannot replace a custom collection forward.")
    managed = (
        wrapper._managed_collision_collection._managed_collision_modules
        if wrapper is not None
        else {}
    )
    position = 0
    for (name, module), keys in zip(
        modules.items(), collection._feature_names, strict=True
    ):
        _validate_table(collection, module, name)
        fqn = by_param[id(module.weight)]
        table = cast(nn.Embedding | nn.EmbeddingBag, module)
        mode = (
            cast(Pooling, table.mode) if isinstance(table, nn.EmbeddingBag) else "none"
        )
        if not keys:
            raise NotImplementedError(f"TBE table {fqn!r} needs at least one feature.")
        features = tuple(enumerate([name] if packed else keys, start=position))
        yield Table(
            fqn,
            table,
            mode,
            features,
            (wrapper, name) if wrapper is not None and name in managed else None,
        )
        position += len(features)


def _validate_table(
    collection: EmbeddingCollection | EmbeddingBagCollection,
    table: nn.Module,
    name: str,
) -> None:
    pooled = isinstance(collection, EmbeddingBagCollection)
    if (
        type(table) is not (nn.EmbeddingBag if pooled else nn.Embedding)
        or "forward" in vars(table)
        or table._forward_hooks
        or table._forward_pre_hooks
        or table._backward_hooks
        or table._backward_pre_hooks
        or table.padding_idx is not None
        or table.max_norm is not None
        or table.scale_grad_by_freq
        or table.sparse
        or not table.weight.requires_grad
        or table.weight.grad is not None
    ):
        raise NotImplementedError(f"Nonstandard embedding table {name!r}")
    if isinstance(collection, EmbeddingBagCollection) and (
        table.mode not in ("sum", "mean")
        or not table.include_last_offset
        or (collection.is_weighted() and table.mode != "sum")
    ):
        raise NotImplementedError(f"Unsupported TBE pooling for {name}")


@contextmanager
def bind_collection(plan: Collection, groups: Groups) -> Iterator[None]:
    """Bind one invocation. Only the compiled step keeps the fused lookups."""
    collection = plan.module
    replicas = plan.replicas
    called = False

    def forward(
        features: KeyedJaggedTensor, mutate_miss_lengths: bool = True
    ) -> dict[str, JaggedTensor] | KeyedTensor | tuple[KeyedTensor, None]:
        del mutate_miss_lengths  # MPZCH with fallback preserves every bag length.
        nonlocal called
        if called:
            raise NotImplementedError("TBE cannot fuse repeated collection calls.")
        called = True
        if not torch.is_grad_enabled():
            raise NotImplementedError("Training TBE cannot capture a no_grad lookup.")
        features = maybe_td_to_kjt(features, None)
        if not features.keys():
            raise NotImplementedError("TBE requires a nonempty feature schema.")
        if isinstance(collection, EmbeddingCollection):
            if (
                features.variable_stride_per_key()
                or features.inverse_indices_or_none() is not None
            ):
                raise NotImplementedError(
                    "Unpooled TBE requires fixed strides without inverse indices."
                )
            lookup = partial(_lookup_unpooled, groups, replicas)
            if plan.packed_dtype is None:
                return _traceable_ec_forward(collection, features, lookup=lookup)
            return _packed_ec_forward(
                collection, features, output_dtype=plan.packed_dtype, lookup=lookup
            )
        if isinstance(collection, ManagedCollisionEmbeddingBagCollection):
            if not collection.training:
                raise NotImplementedError(
                    "MPZCH training remap cannot run in eval mode."
                )
            return _pooled_forward(
                collection._embedding_bag_collection, groups, replicas, features
            ), None
        return _pooled_forward(collection, groups, replicas, features)

    original = vars(collection).get("forward")
    collection.forward = forward  # type: ignore[method-assign]
    try:
        yield
    finally:
        if original is None:
            del collection.forward
        else:
            collection.forward = original  # type: ignore[method-assign]


def _lookup_unpooled(
    groups: Groups, replicas: Sequence[Table], ids: list[torch.Tensor]
) -> list[torch.Tensor]:
    outputs = {}
    for group, tables in groups:
        positions = [i for table in tables for i, _ in table.features]
        results = group(tuple(ids[i] for i in positions))
        outputs.update(zip(positions, results, strict=True))
    for table in replicas:
        for i, _ in table.features:
            outputs[i] = table.module(input=ids[i])
    return [outputs[i] for i in range(len(ids))]


def _mean_from_pooled_sum(pooled: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    lengths = offsets[1:] - offsets[:-1]
    divisor = lengths.clamp_min(1).to(pooled.dtype).unsqueeze(1)
    return pooled / divisor


def _pool_replica(
    replica: Table,
    ids: torch.Tensor,
    offsets: torch.Tensor,
    scores: torch.Tensor | None,
) -> torch.Tensor:
    table = cast(nn.EmbeddingBag, replica.module)
    if table.weight.dtype not in (torch.float16, torch.bfloat16):
        return table(input=ids, offsets=offsets, per_sample_weights=scores).float()
    # Match DMP's FP32 pooling without widening the entire replicated table.
    rows = nn.functional.embedding(ids, table.weight).float()
    if scores is not None:
        rows = rows * scores.unsqueeze(1)
    sums = torch.segment_reduce(rows, "sum", offsets=offsets, axis=0)
    return _mean_from_pooled_sum(sums, offsets) if replica.pooling == "mean" else sums


def _pooled_forward(
    collection: EmbeddingBagCollection,
    groups: Groups,
    replicas: Sequence[Table],
    features: KeyedJaggedTensor,
) -> KeyedTensor:
    weighted = collection.is_weighted()
    bags = _split_bags(features, weighted)
    pooled = {}
    for group, tables in groups:
        slots = [(i, key, t.pooling) for t in tables for i, key in t.features]
        indices, offsets, scores = zip(*(bags[key] for _, key, _ in slots))
        if group.mpzch_buckets is None:
            results = group(indices, offsets, weights=scores if weighted else None)
        else:
            # Read lifted buffers, not the eager tensors from before capture.
            states = [t.remap_module() for t in tables]
            results = group(
                indices,
                offsets,
                identities=[m._hash_zch_identities for m in states],
                metadata=[m._hash_zch_metadata for m in states],
            )
        for (i, _, mode), result, bounds in zip(slots, results, offsets, strict=True):
            if mode == "mean" and group.pooling_mode == "sum":
                result = _mean_from_pooled_sum(result, bounds)
            pooled[i] = result
    for table in replicas:
        for i, key in table.features:
            pooled[i] = _pool_replica(table, *bags[key])
    outputs = [pooled[i] for i in range(len(pooled))]
    return KeyedTensor(
        keys=collection._embedding_names,
        values=torch.cat(outputs, dim=1),
        length_per_key=collection._lengths_per_embedding,
    )
