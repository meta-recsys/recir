# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Run TorchRec's MPZCH remap behind a custom op in RecIR traces.

``HashZchManagedCollisionModule.remap`` maps raw IDs to table rows and updates
the module's identity and TTL state in place. Traced as is, it would bake the
trace's wall-clock hour into the graph and collect evictions in a Python list,
and its kernels' meta functions alias their input instead of declaring the
mutation. ``recir::mpzch_remap`` declares the mutation; its real kernel runs the
module's own ``remap`` and ``evict`` on the state it is given, so the TTL clock,
opt-in random numbers and reserved slots follow TorchRec at run time. In eval
mode, TorchRec's remap is read-only, and ``recir::mpzch_lookup`` runs it.

``patch_mc_ebc_for_tracing`` makes MC-EBCs traceable as ``recir.ops.fake.kjt``
makes EBCs traceable: it remaps every MPZCH table's IDs with the op of the
MC-EBC's mode, then looks them up as the EBC does. The TBE transform replaces
those remaps with its groups' own, which run ``remap_rows`` on the modules that
``localize_mpzch_table`` rebuilds for each rank's rows.
"""

from __future__ import annotations

import itertools
import weakref
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from typing import cast

import torch
import torch.nn as nn
from recir.ops.fake.kjt import (
    _embedding_bag_mode_int,
    _patch_collection_for_tracing,
    _register_kjt_split_op,
    _validate_fixed_stride_kjt,
    kjt_slice_embedding_bag,
)
from torch.fx.experimental.proxy_tensor import _AttrProxy
from torch.nn.utils import stateless
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    process_pooled_embeddings,
    reorder_inverse_indices,
)
from torchrec.modules.hash_mc_evictions import HashZchEvictionPolicyName
from torchrec.modules.hash_mc_modules import HashZchManagedCollisionModule
from torchrec.modules.mc_embedding_modules import ManagedCollisionEmbeddingBagCollection
from torchrec.sparse.jagged_tensor import JaggedTensor, KeyedJaggedTensor, KeyedTensor

# The ops find their module by ID: a custom op takes tensors and scalars only.
# Traced graphs carry the IDs, so an ID must match across processes for
# Inductor's caches to serve a compile and must never pass to another module.
# IDs therefore number modules in the order of their first remap or lookup, not
# at random or by `id()`. A deep copy is another module, so it gets its own ID.
_MODULES: weakref.WeakValueDictionary[str, HashZchManagedCollisionModule] = (
    weakref.WeakValueDictionary()
)
_OP_IDS: weakref.WeakKeyDictionary[HashZchManagedCollisionModule, str] = (
    weakref.WeakKeyDictionary()
)
_NEXT_OP_ID = itertools.count()


def remap_rows(
    module: HashZchManagedCollisionModule,
    table: str,
    values: torch.Tensor,
    identities: torch.Tensor,
    metadata: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Remap ``values``, IDs of ``table``, through ``module`` on the given
    identities and TTL ``metadata``, updating both in place, as TorchRec's
    training mode does whatever mode the module is in. Without ``metadata``,
    remap read-only, as TorchRec's eval mode does: stored IDs find their rows,
    other IDs map to fallback rows without claiming them, and nothing changes.

    Returns the rows of the module's local shard for ``values`` and, with
    ``metadata``, the rows whose IDs the remap evicted, each once. Both are
    local to the shard: in ``[0, zch_size)``.
    """
    training = metadata is not None
    state = {HashZchManagedCollisionModule.IDENTITY_BUFFER: identities}
    if metadata is not None:
        state[HashZchManagedCollisionModule.METADATA_BUFFER] = metadata
    # One bag: the remap reads only the IDs, and its lengths pass through.
    lengths = torch.full((1,), values.shape[0], device=values.device)
    was_training = module.training
    module.training = training
    try:
        with stateless._reparametrize_module(module, state):
            remapped = module.remap({table: JaggedTensor(values, lengths=lengths)})
            evicted = module.evict() if training else None
    finally:
        module.training = was_training
    # `remap` and `evict` return global rows: local slot plus the global row of
    # the rank's first bucket.
    offset = module._output_global_offset_tensor
    start = 0 if offset is None else offset
    rows = remapped[table].values() - start
    if not training:
        return rows, None
    if evicted is None:
        return rows, torch.empty(0, dtype=torch.int64, device=values.device)
    return rows, evicted - start


@torch.library.custom_op("recir::mpzch_remap", mutates_args=("identities", "metadata"))
def _mpzch_remap(
    op_id: str,
    table: str,
    values: torch.Tensor,
    identities: torch.Tensor,
    metadata: torch.Tensor,
) -> torch.Tensor:
    # FBGEMM routes an ID to the owner of its unsigned bucket, and the module
    # probes the rows of its signed one: for a negative ID, rows of another
    # rank.
    torch._assert_async((values >= 0).all(), "MPZCH IDs must be non-negative.")
    rows, _ = remap_rows(_MODULES[op_id], table, values, identities, metadata)
    return rows


@_mpzch_remap.register_fake
def _(
    op_id: str,
    table: str,
    values: torch.Tensor,
    identities: torch.Tensor,
    metadata: torch.Tensor,
) -> torch.Tensor:
    return values.new_empty(values.shape, dtype=torch.int64)


@torch.library.custom_op("recir::mpzch_lookup", mutates_args=())
def _mpzch_lookup(
    op_id: str,
    table: str,
    values: torch.Tensor,
    identities: torch.Tensor,
) -> torch.Tensor:
    torch._assert_async((values >= 0).all(), "MPZCH IDs must be non-negative.")
    rows, _ = remap_rows(_MODULES[op_id], table, values, identities)
    return rows


@_mpzch_lookup.register_fake
def _(
    op_id: str,
    table: str,
    values: torch.Tensor,
    identities: torch.Tensor,
) -> torch.Tensor:
    return values.new_empty(values.shape, dtype=torch.int64)


def _slice_kjt_key_values(
    values: torch.Tensor,
    lengths: torch.Tensor,
    key_index: int,
    num_keys: int,
) -> torch.Tensor:
    if num_keys <= 0 or not (0 <= key_index < num_keys):
        raise ValueError(f"Invalid key_index={key_index} for num_keys={num_keys}.")
    if lengths.dim() != 1 or lengths.shape[0] % num_keys != 0:
        raise ValueError("KJT lengths must be 1-D with size divisible by num_keys.")
    stride = lengths.shape[0] // num_keys
    if stride == 0:
        return values.new_empty((0,))
    per_key_counts = lengths.reshape(num_keys, stride).sum(dim=1)
    # Citrine C6: fallback single-rank/eager slice; TBE consumes flat KJT directly.
    counts = (
        per_key_counts.to("cpu").tolist()
        if per_key_counts.is_cuda
        else per_key_counts.tolist()
    )
    start = sum(int(c) for c in counts[:key_index])
    return values[start : start + int(counts[key_index])]


def _fake_mpzch_kjt_output(values: torch.Tensor) -> torch.Tensor:
    size = torch.library.get_ctx().new_dynamic_size()
    torch._check_is_size(size)
    return values.new_empty((size,), dtype=torch.int64)


def _remap_kjt_key(
    op_id: str,
    table: str,
    values: torch.Tensor,
    lengths: torch.Tensor,
    key_index: int,
    num_keys: int,
    identities: torch.Tensor,
    metadata: torch.Tensor | None = None,
) -> torch.Tensor:
    key_values = _slice_kjt_key_values(values, lengths, key_index, num_keys)
    torch._assert_async((key_values >= 0).all(), "MPZCH IDs must be non-negative.")
    rows, _ = remap_rows(_MODULES[op_id], table, key_values, identities, metadata)
    return rows


@torch.library.custom_op(
    "recir::mpzch_kjt_remap", mutates_args=("identities", "metadata")
)
def _mpzch_kjt_remap(
    op_id: str,
    table: str,
    values: torch.Tensor,
    lengths: torch.Tensor,
    key_index: int,
    num_keys: int,
    identities: torch.Tensor,
    metadata: torch.Tensor,
) -> torch.Tensor:
    return _remap_kjt_key(
        op_id, table, values, lengths, key_index, num_keys, identities, metadata
    )


@_mpzch_kjt_remap.register_fake
def _(*args: object) -> torch.Tensor:
    return _fake_mpzch_kjt_output(cast(torch.Tensor, args[2]))


@torch.library.custom_op("recir::mpzch_kjt_lookup", mutates_args=())
def _mpzch_kjt_lookup(
    op_id: str,
    table: str,
    values: torch.Tensor,
    lengths: torch.Tensor,
    key_index: int,
    num_keys: int,
    identities: torch.Tensor,
) -> torch.Tensor:
    return _remap_kjt_key(
        op_id, table, values, lengths, key_index, num_keys, identities
    )


@_mpzch_kjt_lookup.register_fake
def _(*args: object) -> torch.Tensor:
    return _fake_mpzch_kjt_output(cast(torch.Tensor, args[2]))


def _registered(
    module: HashZchManagedCollisionModule,
) -> tuple[HashZchManagedCollisionModule, str]:
    """``module``, and the ID the ops find it by."""
    # make_fx's module-stack tracer passes short-lived proxies of submodules
    # when the traced root shares a module.
    if isinstance(module, _AttrProxy):
        # pyrefly: ignore[missing-attribute]: the tracer's proxy class defines it.
        module = cast(HashZchManagedCollisionModule, module.get_base())
    op_id = _OP_IDS.get(module)
    if op_id is None:
        op_id = _OP_IDS[module] = f"mpzch_{next(_NEXT_OP_ID)}"
        _MODULES[op_id] = module
    return module, op_id


def mpzch_remap(
    module: HashZchManagedCollisionModule,
    table: str,
    values: torch.Tensor,
) -> torch.Tensor:
    """Remap one feature's IDs through ``module``, which manages ``table``,
    to rows of its local shard, as ``remap_rows`` does."""
    module, op_id = _registered(module)
    return torch.ops.recir.mpzch_remap(
        op_id,
        table,
        values,
        module._hash_zch_identities,
        module._hash_zch_metadata,
    )


def mpzch_lookup(
    module: HashZchManagedCollisionModule,
    table: str,
    values: torch.Tensor,
) -> torch.Tensor:
    """Remap one feature's IDs through ``module``, which manages ``table``,
    read-only, as ``remap_rows`` does without metadata."""
    module, op_id = _registered(module)
    return torch.ops.recir.mpzch_lookup(
        op_id, table, values, module._hash_zch_identities
    )


def mpzch_kjt_remap(
    module: HashZchManagedCollisionModule,
    table: str,
    values: torch.Tensor,
    lengths: torch.Tensor,
    key_index: int,
    num_keys: int,
) -> torch.Tensor:
    """Remap feature ``key_index`` of a flat KJT through ``module``."""
    module, op_id = _registered(module)
    return torch.ops.recir.mpzch_kjt_remap(
        op_id,
        table,
        values,
        lengths,
        key_index,
        num_keys,
        module._hash_zch_identities,
        module._hash_zch_metadata,
    )


def mpzch_kjt_lookup(
    module: HashZchManagedCollisionModule,
    table: str,
    values: torch.Tensor,
    lengths: torch.Tensor,
    key_index: int,
    num_keys: int,
) -> torch.Tensor:
    """Read-only remap of feature ``key_index`` of a flat KJT through ``module``."""
    module, op_id = _registered(module)
    return torch.ops.recir.mpzch_kjt_lookup(
        op_id,
        table,
        values,
        lengths,
        key_index,
        num_keys,
        module._hash_zch_identities,
    )


@dataclass(frozen=True)
class LocalMPZCHTable:
    """An MPZCH table whose module serves one rank's row block."""

    # Remaps IDs to the block's rows on the given identities and, unless
    # read-only, TTL metadata, as `remap_rows` does.
    remap: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor | None],
        tuple[torch.Tensor, torch.Tensor | None],
    ]
    # How TorchRec initializes the rows that MPZCH evicts.
    init_fn: Callable[[torch.Tensor], torch.Tensor | None]
    buckets: int


def _mpzch_tables(
    module: nn.Module,
) -> Iterator[tuple[str, ManagedCollisionEmbeddingBagCollection, str]]:
    """Each MPZCH table under ``module``: its weight's FQN, its MC-EBC and its
    name."""
    for prefix, mc_ebc in module.named_modules():
        if not isinstance(mc_ebc, ManagedCollisionEmbeddingBagCollection):
            continue
        for table in mc_ebc._managed_collision_collection._managed_collision_modules:
            fqn = f"{prefix}._embedding_module.embedding_bags.{table}.weight"
            yield fqn.removeprefix("."), mc_ebc, table


def mpzch_table_fqns(module: nn.Module) -> list[str]:
    """The weight FQN of each MPZCH table of the MC-EBCs under ``module``."""
    return [fqn for fqn, _, _ in _mpzch_tables(module)]


@torch.no_grad()
def localize_mpzch_table(
    module: nn.Module, fqn: str, rows: range, device: torch.device, world_size: int
) -> LocalMPZCHTable:
    """Rebuild the MPZCH module of table ``fqn`` under ``module`` for ``rows``,
    one rank's row block of the table on ``world_size`` ranks, as DMP's sharded
    MC-EBC rebuilds it: the module offsets its rows by the block's first row,
    lives on ``device`` and starts from the block's slice of this rank's
    identities and TTL metadata or, when the old module holds them on `meta`,
    from empty state.

    Raises unless a raw ID's bucket ``ID % buckets`` picks the block that holds
    it, which needs ``input_hash_size=0`` and a bucket count that the ranks
    divide, and unless the table has an ``init_fn`` to reset evicted rows with.
    """
    ((mc_ebc, table),) = [(m, t) for f, m, t in _mpzch_tables(module) if f == fqn]
    modules = mc_ebc._managed_collision_collection._managed_collision_modules
    old = cast(HashZchManagedCollisionModule, modules[table])
    # With an input hash size, TorchRec buckets IDs by blocks of that range.
    if world_size > 1 and (old.input_size() != 0 or old.buckets() % world_size):
        raise NotImplementedError(
            f"MPZCH table {fqn!r} needs input_hash_size=0 and a bucket count "
            f"that {world_size} ranks divide."
        )
    ebc = cast(EmbeddingBagCollection, mc_ebc._embedding_module)
    (config,) = [c for c in ebc.embedding_bag_configs() if c.name == table]
    if old.output_size() != config.num_embeddings:
        raise ValueError(
            f"MPZCH table {fqn!r} has collision output_size {old.output_size()}, "
            f"expected {config.num_embeddings} to match its embedding table."
        )
    if config.init_fn is None:
        raise ValueError(
            f"MPZCH table {fqn!r} needs an init_fn, which TorchRec resets the rows "
            "MPZCH evicts with."
        )
    new = old.rebuild_with_output_id_range((rows.start, rows.stop), device=device)
    # A rebuilt module starts in training mode.
    new.train(old.training)
    # TorchRec builds the input mapper's bucket sizes and offsets on the default
    # device. Elsewhere, every remap would copy them to the IDs' device,
    # blocking the host.
    new.input_mapper.to(device)
    identities = old._hash_zch_identities
    if not identities.is_meta:
        new._hash_zch_identities.copy_(identities[rows.start : rows.stop])
        metadata = cast(torch.Tensor, old._hash_zch_metadata)
        cast(torch.Tensor, new._hash_zch_metadata).copy_(
            metadata[rows.start : rows.stop]
        )
    modules[table] = new
    return LocalMPZCHTable(
        partial(remap_rows, new, table), config.init_fn, old.buckets()
    )


def _validate_mc_ebc(fqn: str, mc_ebc: ManagedCollisionEmbeddingBagCollection) -> None:
    """Reject managed-collision setups whose traced forward would silently
    differ from TorchRec's."""
    if mc_ebc._return_remapped_features:
        raise NotImplementedError(f"{fqn}: RecIR does not return remapped features.")
    if mc_ebc._embedding_module._is_weighted:
        raise NotImplementedError(
            f"{fqn}: RecIR does not trace weighted managed-collision lookups."
        )
    collection = mc_ebc._managed_collision_collection
    for table, module in collection._managed_collision_modules.items():
        if not isinstance(module, HashZchManagedCollisionModule):
            raise NotImplementedError(
                f"{fqn}: RecIR traces MPZCH tables only; {table!r} uses "
                f"{type(module).__name__}."
            )
        # Their TTL scorer reads per-feature ID counts the op does not pass.
        per_feature_ttls = (
            module._eviction_policy_name
            is HashZchEvictionPolicyName.PER_FEATURE_TTL_EVICTION
        )
        unsupported = {
            # The op passes the metadata, which only an eviction policy keeps.
            "no eviction policy": module._hash_zch_metadata is None,
            # Misses would leave their bags.
            "disable_fallback": module._disable_fallback,
            "per-feature lookups": module._enable_per_feature_lookups,
            "per-feature TTLs": per_feature_ttls,
            # The kernel would update it without the op declaring it.
            "runtime metadata": module._hash_zch_runtime_meta is not None,
            # Traceable remap maps one feature per MPZCH table.
            "multiple features per table": len(
                collection._table_to_features.get(table, ())
            )
            != 1,
        }
        if problems := [name for name, present in unsupported.items() if present]:
            raise NotImplementedError(
                f"{fqn}: RecIR does not trace MPZCH table {table!r} with "
                f"{', '.join(problems)}."
            )


def _traceable_mc_ebc_forward(
    self: ManagedCollisionEmbeddingBagCollection,
    features: KeyedJaggedTensor,
    mutate_miss_lengths: bool = True,
) -> tuple[KeyedTensor, None]:
    """Emit flat-KJT MPZCH remap/lookup ops for managed tables and
    ``kjt_slice_embedding_bag`` for plain tables without per-feature KJT
    splitting.

    Without ``disable_fallback`` every ID gets a row, so no bag changes length
    and ``mutate_miss_lengths`` has nothing to act on.
    """
    del mutate_miss_lengths
    features = _validate_fixed_stride_kjt(features)
    keys = features.keys()
    num_keys = len(keys)
    key_to_idx = {key: idx for idx, key in enumerate(keys)}
    values = features.values()
    lengths = features.lengths()
    ebc = cast(EmbeddingBagCollection, self._embedding_module)
    collection = self._managed_collision_collection
    mc_modules = collection._managed_collision_modules
    # Remap every MPZCH table before pooling so all MPZCH state accesses
    # (including HDP DTensor wrappers) precede every embedding lookup.
    remapped_rows: dict[str, torch.Tensor] = {}
    for table, mc_mod in mc_modules.items():
        (feature_name,) = collection._table_to_features[table]
        key_idx = key_to_idx[feature_name]
        module = cast(HashZchManagedCollisionModule, mc_mod)
        if self.training:
            remapped_rows[table] = mpzch_kjt_remap(
                module, table, values, lengths, key_idx, num_keys
            )
        else:
            remapped_rows[table] = mpzch_kjt_lookup(
                module, table, values, lengths, key_idx, num_keys
            )

    flat_feature_names = [name for names in ebc._feature_names for name in names]
    inverse_indices = reorder_inverse_indices(
        inverse_indices=None,
        feature_names=flat_feature_names,
    )
    pooled_embeddings: list[torch.Tensor] = []
    for table_index, (table, raw_bag) in enumerate(ebc.embedding_bags.items()):
        embedding_bag = cast(nn.EmbeddingBag, raw_bag)
        mode = _embedding_bag_mode_int(embedding_bag.mode)
        rows = remapped_rows.get(table)
        for feature_name in ebc._feature_names[table_index]:
            key_idx = key_to_idx[feature_name]
            if rows is None:
                pooled_embeddings.append(
                    kjt_slice_embedding_bag(
                        embedding_bag.weight,
                        values,
                        lengths,
                        key_idx,
                        num_keys,
                        mode,
                        None,
                    ).float()
                )
            else:
                key_lengths = lengths.reshape(num_keys, -1)[key_idx]
                local_offsets = torch.cat(
                    (key_lengths.new_zeros((1,)), key_lengths)
                ).cumsum(dim=0)
                pooled_embeddings.append(
                    embedding_bag(input=rows, offsets=local_offsets).float()
                )
    return (
        KeyedTensor(
            keys=ebc._embedding_names,
            values=process_pooled_embeddings(
                pooled_embeddings=pooled_embeddings,
                inverse_indices=inverse_indices,
            ),
            length_per_key=ebc._lengths_per_embedding,
        ),
        None,
    )


def patch_mc_ebc_for_tracing(model: nn.Module) -> int:
    """Replace TorchRec MC-EBC forwards with the traceable MPZCH variant.

    Raises for setups whose traced forward would differ from TorchRec's.
    Returns the number of MC-EBC instances patched.
    """
    _register_kjt_split_op()
    for fqn, module in model.named_modules():
        if isinstance(module, ManagedCollisionEmbeddingBagCollection):
            _validate_mc_ebc(fqn, module)
    return _patch_collection_for_tracing(
        model,
        ManagedCollisionEmbeddingBagCollection,
        _traceable_mc_ebc_forward,
    )
