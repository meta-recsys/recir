# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""TBE lookup-site types, FX inlining helpers, and upstream KJT/MPZCH rewrites."""

from __future__ import annotations

import operator
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, cast, Literal

import torch
import torch.fx as fx
from functorch import make_fx
from recir.embedding.tbe.ops import get_permute_2d_sparse_data_op, select_kjt_keys
from recir.region_transforms.sparse_embedding import (
    _calls_op,
    _embedding_bag_mode,
    _EMBEDDING_BAG_OPS,
    _is_mpzch_lookup,
    _is_mpzch_remap,
)
from recir.utils.compile import _backed_size_oblivious
from recir.utils.graph import node_argument, pure_dtype_cast_target, set_node_argument
from torch._guards import detect_fake_mode
from torch.fx.passes.shape_prop import _extract_tensor_metadata
from torch.utils import _pytree as pytree


# Pooled TBE groups default to FP32, matching PyTorch embedding_bag accumulation
# and TorchRec DMP, so partial sums and their gradients travel and reduce in FP32.
_POOLED_DTYPE: torch.dtype = torch.float32
_TBE_OUTPUT_DTYPES: tuple[torch.dtype, ...] = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
)
_PoolingMode = Literal["none", "sum", "mean"]


_WEIGHT_PASSTHROUGH_OPS: tuple[object, ...] = (
    torch.ops.aten._to_copy.default,
    torch.ops.aten.clone.default,
    torch.ops.aten.detach.default,
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
)


def _resolve_weight_placeholder(
    weight_arg: object,
    weight_placeholders: Collection[fx.Node],
) -> fx.Node | None:
    node = weight_arg
    while isinstance(node, fx.Node) and node.op == "call_function":
        if node.target not in _WEIGHT_PASSTHROUGH_OPS and not getattr(
            node.target, "_recir_preserved_autograd_leaf", False
        ):
            break
        node = node.args[0]
    if not isinstance(node, fx.Node) or node not in weight_placeholders:
        return None
    if node is not weight_arg:
        arg_val = (
            weight_arg.meta.get("val") if isinstance(weight_arg, fx.Node) else None
        )
        root_val = node.meta.get("val")
        if arg_val is None or root_val is None or arg_val.shape != root_val.shape:
            return None
    return node


@dataclass(frozen=True)
class _FeatureSite:
    fqn: str
    global_rows: int
    embedding_dim: int


@dataclass(frozen=True)
class _KJTFeatureRef:
    """Flat-KJT coordinates of one pooled lookup feature."""

    values: fx.Node
    lengths: fx.Node
    weights: fx.Node | None
    num_keys: int
    key_index: int


@dataclass(frozen=True)
class _LookupSite:
    output: fx.Node
    indices: fx.Node
    fqn: str
    offsets: fx.Node | None = None
    pooling: _PoolingMode = "none"
    # A weighted pooled lookup's per-ID weights.
    weights: fx.Node | None = None
    # Direct flat-KJT coordinates when the lookup came from a flat KJT op
    # (`kjt_slice_embedding_bag` or `mpzch_kjt_remap` / `mpzch_kjt_lookup`).
    kjt: _KJTFeatureRef | None = None


@dataclass(frozen=True)
class _CompiledGroup:
    sites: tuple[_FeatureSite, ...]
    device: torch.device
    hash_size_cumsum: tuple[int, ...]
    hash_size_offset: tuple[int, ...]
    is_pooled: bool
    # The ranks holding the group's rows, each a `row_block` of every table.
    ranks: range
    # The `LocalTBEGroup` handle that the group's `recir::tbe_forward` takes.
    handle: int
    # For a group of MPZCH tables, each feature's bucket count.
    mpzch_buckets: tuple[int, ...] | None = None
    # True when every feature in an unpooled group looks up a distinct table
    # using already-unique IDs (e.g. from single-table packed EC dedup), so
    # routing can skip a redundant second dedup pass.
    already_deduped: bool = False


def _tensor_value(node: fx.Node) -> torch.Tensor:
    value = node.meta.get("val")
    if not isinstance(value, torch.Tensor):
        raise RuntimeError(f"Expected node {node.name} to carry tensor metadata.")
    return value


def _set_value(node: fx.Node, value: torch.Tensor) -> None:
    node.meta["val"] = value
    if "tensor_meta" in node.meta:
        node.meta["tensor_meta"] = _extract_tensor_metadata(value)


def _is_pure_non_aliasing(node: fx.Node) -> bool:
    """True when ``node`` neither mutates inputs nor returns an aliasing view."""
    if node.op == "output":
        return True
    if node.op != "call_function" or not isinstance(node.target, torch._ops.OpOverload):
        return False
    schema = node.target._schema
    return not schema.is_mutable and all(
        ret.alias_info is None for ret in schema.returns
    )


def _fused_unpooled_output_dtype(site: _LookupSite) -> torch.dtype | None:
    """Return a bandwidth-safe cast dtype to fuse into an unpooled TBE lookup.

    Fuse when every consumer casts to the same TBE-supported non-widening dtype
    (e.g. FP32->BF16 or FP16->BF16), and either there is a single cast or every
    cast consumer is pure/non-aliasing (so sharing one output cannot alias
    in-place writes across separate casts).
    """
    if site.pooling != "none" or not site.output.users:
        return None
    src_dtype = _tensor_value(site.output).dtype
    targets = {pure_dtype_cast_target(user) for user in site.output.users}
    if len(targets) != 1:
        return None
    (target_dtype,) = targets
    if (
        target_dtype is None
        or target_dtype == src_dtype
        or target_dtype not in _TBE_OUTPUT_DTYPES
        or target_dtype.itemsize > src_dtype.itemsize
    ):
        return None
    if len(site.output.users) > 1 and not all(
        _is_pure_non_aliasing(cu) for user in site.output.users for cu in user.users
    ):
        return None
    return target_dtype


def _rewire_site_output(
    gm: fx.GraphModule,
    original: fx.Node,
    output: fx.Node,
    output_dtype: torch.dtype,
) -> None:
    """Replace ``original`` with ``output`` (which carries ``output_dtype``).

    Folds downstream pure casts to ``output_dtype`` directly onto ``output``
    when safe, and inserts a lazy cast back to the traced dtype for any
    remaining consumer.
    """
    orig_dtype = _tensor_value(original).dtype
    if orig_dtype == output_dtype:
        original.replace_all_uses_with(output)
        gm.graph.erase_node(original)
        return
    if all(_is_pure_non_aliasing(user) for user in original.users):
        single_user = len(original.users) == 1
        for user in list(original.users):
            if pure_dtype_cast_target(user) == output_dtype and (
                single_user or all(_is_pure_non_aliasing(cu) for cu in user.users)
            ):
                user.replace_all_uses_with(output)
                gm.graph.erase_node(user)
    if original.users:
        with gm.graph.inserting_after(output):
            converted = gm.graph.call_function(
                torch.ops.aten._to_copy.default,
                args=(output,),
                kwargs={"dtype": orig_dtype},
            )
            converted.meta = dict(original.meta)
        original.replace_all_uses_with(converted)
    gm.graph.erase_node(original)


def _mpzch_kjt_ref(node: fx.Node) -> _KJTFeatureRef | None:
    """Extract flat-KJT coordinates from a ``recir::mpzch_kjt_{remap,lookup}``
    node, else None."""
    if not (
        _calls_op(node, "recir::mpzch_kjt_remap")
        or _calls_op(node, "recir::mpzch_kjt_lookup")
    ):
        return None
    values = node_argument(node, "values")
    lengths = node_argument(node, "lengths")
    key_index = node_argument(node, "key_index")
    num_keys = node_argument(node, "num_keys")
    if not (
        isinstance(values, fx.Node)
        and isinstance(lengths, fx.Node)
        and isinstance(key_index, int)
        and isinstance(num_keys, int)
    ):
        raise ValueError("Invalid recir::mpzch_kjt_* arguments.")
    return _KJTFeatureRef(values, lengths, None, num_keys, key_index)


def _kjt_slice_lookup_site(node: fx.Node, fqn: str) -> _LookupSite:
    values = node_argument(node, "values")
    lengths = node_argument(node, "lengths")
    key_index = node_argument(node, "key_index")
    num_keys = node_argument(node, "num_keys")
    mode = node_argument(node, "mode")
    weights = node_argument(node, "per_sample_weights")
    if not isinstance(values, fx.Node) or len(values.meta["val"].shape) != 1:
        raise ValueError("TBE sparse transform requires one-dimensional IDs.")
    if not isinstance(lengths, fx.Node) or len(lengths.meta["val"].shape) != 1:
        raise ValueError("TBE pooled transform requires one-dimensional KJT lengths.")
    if not isinstance(key_index, int) or not isinstance(num_keys, int):
        raise ValueError("kjt_slice_embedding_bag requires integer key metadata.")
    if mode not in (0, 1):
        raise NotImplementedError(
            f"TBE pooled transform supports sum(0) and mean(1) only, got {mode!r}."
        )
    if weights is not None and not isinstance(weights, fx.Node):
        raise ValueError("TBE weighted lookups need per-sample weights tensors.")
    return _LookupSite(
        output=node,
        indices=values,
        fqn=fqn,
        offsets=None,
        pooling="sum" if mode == 0 else "mean",
        weights=weights,
        kjt=_KJTFeatureRef(values, lengths, weights, num_keys, key_index),
    )


def _pooled_lookup_site(
    node: fx.Node,
    fqn: str,
) -> _LookupSite:
    indices = node_argument(node, "indices")
    offsets = node_argument(node, "offsets")
    if not isinstance(indices, fx.Node) or len(indices.meta["val"].shape) != 1:
        raise ValueError("TBE sparse transform requires one-dimensional IDs.")
    if not isinstance(offsets, fx.Node) or len(offsets.meta["val"].shape) != 1:
        raise ValueError("TBE pooled transform requires one-dimensional offsets.")
    mode = _embedding_bag_mode(node, allow_weights=True)
    weights = node_argument(node, "per_sample_weights")
    if weights is not None and not isinstance(weights, fx.Node):
        raise ValueError("TBE weighted lookups need per-sample weights tensors.")
    outputs = [
        user
        for user in node.users
        if user.op == "call_function"
        and user.target == operator.getitem
        and user.args[1] == 0
    ]
    if len(outputs) != 1 or len(node.users) != 1:
        raise NotImplementedError(
            "TBE pooled transform only supports the embedding_bag output tensor."
        )
    return _LookupSite(
        outputs[0],
        indices,
        fqn,
        offsets,
        "sum" if mode == 0 else "mean",
        weights,
        kjt=_mpzch_kjt_ref(indices),
    )


def _site_bag_source(site: _LookupSite) -> object:
    """The common KJT or offset source that determines which pooled sites may
    share one TBE group."""
    if site.kjt is not None:
        return (
            site.kjt.values,
            site.kjt.lengths,
            site.kjt.weights,
            site.kjt.num_keys,
        )
    offsets = site.offsets
    if offsets is None:
        return None
    split = offsets.args[0] if offsets.target is operator.getitem else None
    if isinstance(split, fx.Node) and _calls_op(
        split, "recir_torchrec::kjt_split_per_feature_with_offsets"
    ):
        return split
    return offsets


def _select_kjt_keys_for_group(
    lengths: torch.Tensor,
    values: torch.Tensor,
    *maybe_weights: torch.Tensor,
    key_indices: list[int],
    feature_count: int,
) -> tuple[torch.Tensor, ...]:
    sel_lengths, sel_values, sel_weights = select_kjt_keys(
        key_indices,
        lengths,
        values,
        feature_count,
        maybe_weights[0] if maybe_weights else None,
    )
    return (
        (sel_lengths, sel_values, sel_weights)
        if sel_weights is not None
        else (sel_lengths, sel_values)
    )


def _pack_kjt_group_inputs(
    gm: fx.GraphModule,
    sites: Sequence[_LookupSite],
    insertion_target: fx.Node,
) -> tuple[fx.Node, fx.Node, fx.Node | None]:
    """Build ``(values, packed_lengths, weights)`` for a pooled group sharing
    one flat KJT (zero extra ops when all keys match in order, else one
    ``recir::select_kjt_keys``)."""
    kjts = [site.kjt for site in sites]
    if any(kjt is None for kjt in kjts):
        raise RuntimeError("Expected flat-KJT coordinates on every pooled group site.")
    first = cast(_KJTFeatureRef, kjts[0])
    key_indices = [cast(_KJTFeatureRef, kjt).key_index for kjt in kjts]
    if key_indices == list(range(first.num_keys)):
        return first.values, first.lengths, first.weights

    inputs = (
        (first.lengths, first.values, first.weights)
        if first.weights is not None
        else (first.lengths, first.values)
    )
    selected, _ = _inline_before(
        gm,
        insertion_target,
        partial(
            _select_kjt_keys_for_group,
            key_indices=key_indices,
            feature_count=first.num_keys,
        ),
        inputs,
    )
    return selected[1], selected[0], selected[2] if first.weights is not None else None


def _mpzch_remap(ids: fx.Node) -> fx.Node | None:
    """``ids`` if a ``recir::mpzch_remap`` or ``recir::mpzch_lookup`` call
    returns them."""
    return ids if _is_mpzch_remap(ids) or _is_mpzch_lookup(ids) else None


def _site_lookup(site: _LookupSite) -> fx.Node:
    """The lookup node of ``site``: its output, or the pooled lookup whose
    output it is."""
    output = site.output
    return (
        cast(fx.Node, output.args[0]) if output.target is operator.getitem else output
    )


def _site_remaps(sites: Sequence[_LookupSite]) -> list[fx.Node] | None:
    """The remap of each lookup's IDs if the lookups are of MPZCH tables, which
    read the remaps' rows and nothing else does."""
    remaps = [_mpzch_remap(site.indices) for site in sites]
    if remaps[0] is None:
        return None
    for site, remap in zip(sites, remaps, strict=True):
        if remap is None:
            raise RuntimeError("A TBE group mixed MPZCH and other lookups.")
        if remap.users.keys() - {_site_lookup(site)}:
            raise NotImplementedError(
                f"RecIR's TBE group remaps the IDs of MPZCH table {site.fqn!r}, so "
                "nothing but its lookup may read its remap."
            )
    if len({_is_mpzch_lookup(cast(fx.Node, remap)) for remap in remaps}) > 1:
        raise RuntimeError("A TBE group mixed MPZCH remaps and read-only lookups.")
    return cast(list[fx.Node], remaps)


def _replaced_remaps(sites: Sequence[_LookupSite]) -> list[tuple[fx.Node, fx.Node]]:
    """Each MPZCH lookup of ``sites`` and the remap of its IDs, which a group
    replaces."""
    return [
        (_site_lookup(site), remap)
        for site in sites
        if (remap := _mpzch_remap(site.indices)) is not None
    ]


def _erase_remaps(
    gm: fx.GraphModule, replaced: Iterable[tuple[fx.Node, fx.Node]]
) -> None:
    """Erase each replaced lookup of an MPZCH table and its remap: a remap that
    mutates state would survive dead code elimination."""
    for lookup, remap in replaced:
        gm.graph.erase_node(lookup)
        gm.graph.erase_node(remap)


def _raise_on_split_tables(groups: Iterable[Sequence[_LookupSite]]) -> None:
    """Raise unless all lookups of each table share one TBE group: every group
    would train its own copy of the table's rows."""
    group_of: dict[str, int] = {}
    split: set[str] = set()
    for index, sites in enumerate(groups):
        for site in sites:
            if group_of.setdefault(site.fqn, index) != index:
                split.add(site.fqn)
    if split:
        raise NotImplementedError(
            f"Lookups of TBE tables {sorted(split)} need separate TBE groups, for "
            "example for two calls of one EBC, and each group would train its "
            "own copy of a table."
        )


def _single_table_dedup_source(node: fx.Node) -> fx.Node | None:
    """Return the ``recir::dedup_sparse_features`` node if ``node`` is its
    unique-IDs output for a single table (``hash_size_offset`` length 2 when
    known), else None."""
    if node.target != operator.getitem or len(node.args) < 2 or node.args[1] != 1:
        return None
    source = node.args[0]
    if (
        not isinstance(source, fx.Node)
        or not isinstance(source.target, torch._ops.OpOverload)
        or source.target.name() != "recir::dedup_sparse_features"
    ):
        return None
    hash_size_offset = node_argument(source, "hash_size_offset")
    if isinstance(hash_size_offset, fx.Node):
        val = hash_size_offset.meta.get("val")
        if isinstance(val, torch.Tensor) and val.shape != (2,):
            return None
    return source


def _sites_already_deduped(sites: Sequence[_LookupSite]) -> bool:
    """Whether every site in an unpooled group looks up a distinct table with
    IDs already deduplicated by its own single-table ``dedup_sparse_features``."""
    if not sites or any(site.pooling != "none" for site in sites):
        return False
    if len({site.fqn for site in sites}) != len(sites):
        return False
    sources = [_single_table_dedup_source(site.indices) for site in sites]
    return all(src is not None for src in sources) and len(set(sources)) == len(sites)


def _lookup_site_from_node(
    node: fx.Node,
    weight_nodes: dict[fx.Node, str],
) -> _LookupSite | None:
    if node.op != "call_function":
        return None
    if node.target == torch.ops.aten.embedding.default:
        root = _resolve_weight_placeholder(node_argument(node, "weight"), weight_nodes)
        indices = node_argument(node, "indices")
        if root is None:
            return None
        if not isinstance(indices, fx.Node) or len(indices.meta["val"].shape) != 1:
            raise ValueError("TBE sparse transform requires one-dimensional IDs.")
        return _LookupSite(node, indices, weight_nodes[root])
    if _calls_op(node, "recir_torchrec::kjt_slice_embedding_bag"):
        root = _resolve_weight_placeholder(node_argument(node, "weight"), weight_nodes)
        if root is None:
            return None
        return _kjt_slice_lookup_site(node, weight_nodes[root])
    if node.target not in _EMBEDDING_BAG_OPS:
        return None

    root = _resolve_weight_placeholder(node_argument(node, "weight"), weight_nodes)
    if root is None:
        return None
    return _pooled_lookup_site(node, weight_nodes[root])


def _inline_before(
    gm: fx.GraphModule,
    target: fx.Node,
    function: Any,
    input_nodes: Sequence[fx.Node],
) -> tuple[Any, set[fx.Node]]:
    """Trace ``function`` on the values of ``input_nodes`` and copy the trace
    into ``gm`` before ``target``, taking ``input_nodes`` as inputs. Returns
    the copy's outputs and its nodes.

    Fake values trace in their graph's fake mode, so sizes that the trace
    creates, such as split sizes read from the host, are symbols of the
    graph's shape environment. A graph without fake values traces in a new
    one, whose symbols the copy does not bind.
    """
    values = [_tensor_value(node) for node in input_nodes]
    in_graph_env = detect_fake_mode(values) is not None
    with _backed_size_oblivious():
        traced = make_fx(function, tracing_mode="symbolic")(*values)
    get_attrs = [node for node in traced.graph.nodes if node.op == "get_attr"]
    if get_attrs:
        inlined_name = "_recir_inlined"
        suffix = 0
        while hasattr(gm, inlined_name):
            suffix += 1
            inlined_name = f"_recir_inlined_{suffix}"
        gm.add_module(inlined_name, traced)
        for node in get_attrs:
            node.target = f"{inlined_name}.{cast(str, node.target)}"
    placeholders = [node for node in traced.graph.nodes if node.op == "placeholder"]
    val_map = dict(zip(placeholders, input_nodes))
    existing = set(gm.graph.nodes)
    with gm.graph.inserting_before(target):
        output = gm.graph.graph_copy(traced.graph, val_map=val_map)
    new_nodes = set(gm.graph.nodes) - existing
    if not in_graph_env:
        for node in new_nodes:
            node.meta.pop("unbacked_bindings", None)
    return output, new_nodes


def _refresh_value(node: fx.Node) -> None:
    """Recompute the fake value of ``node``, and of the items that its users
    take from it, after its inputs changed. Real values stay as they are:
    running the op would run it."""
    args, kwargs = fx.node.map_aggregate(
        (node.args, node.kwargs),
        lambda arg: arg.meta["val"] if isinstance(arg, fx.Node) else arg,
    )
    fake_mode = detect_fake_mode(pytree.tree_leaves((args, kwargs)))
    if fake_mode is None:
        return
    with fake_mode, _backed_size_oblivious():
        value = cast(Callable[..., Any], node.target)(*args, **kwargs)
    node.meta["val"] = value
    for user in node.users:
        if user.target is operator.getitem:
            user.meta["val"] = value[cast(int, user.args[1])]


def _lookup_dependencies(sites: Sequence[_LookupSite]) -> set[fx.Node]:
    relevant: set[fx.Node] = set()
    pending = [site.indices for site in sites]
    pending.extend(site.offsets for site in sites if site.offsets is not None)
    pending.extend(site.weights for site in sites if site.weights is not None)
    pending.extend(site.kjt.lengths for site in sites if site.kjt is not None)
    pending.extend(site.kjt.values for site in sites if site.kjt is not None)
    while pending:
        node = pending.pop()
        if node in relevant:
            continue
        relevant.add(node)
        pending.extend(node.all_input_nodes)
    return relevant


def _rewrite_relevant_kjt_permutations(
    gm: fx.GraphModule,
    sites: Sequence[_LookupSite],
) -> None:
    relevant = _lookup_dependencies(sites)
    permutation_op = get_permute_2d_sparse_data_op()

    for node in tuple(gm.graph.nodes):
        if (
            node not in relevant
            or node.op != "call_function"
            or node.target != torch.ops.fbgemm.permute_2D_sparse_data.default
        ):
            continue
        lengths_2d = node_argument(node, "lengths")
        if not (
            isinstance(lengths_2d, fx.Node)
            and lengths_2d.op == "call_function"
            and lengths_2d.target == torch.ops.aten.view.default
            and isinstance(lengths_2d.args[0], fx.Node)
        ):
            continue
        lengths_value = lengths_2d.meta.get("val")
        if not isinstance(lengths_value, torch.Tensor) or lengths_value.dim() != 2:
            continue
        feature_count = int(lengths_value.shape[0])
        flat_lengths = cast(fx.Node, lengths_2d.args[0])
        permutation = node_argument(node, "permute")
        if not isinstance(permutation, fx.Node):
            continue
        values = node_argument(node, "values")
        if not isinstance(values, fx.Node):
            continue
        with gm.graph.inserting_before(node):
            replacement = gm.graph.call_function(
                permutation_op,
                args=cast(
                    tuple[Any, ...],
                    (
                        permutation,
                        flat_lengths,
                        values,
                        feature_count,
                        node_argument(node, "weights"),
                    ),
                ),
            )
        replacement.meta = dict(node.meta)
        node.replace_all_uses_with(replacement)
        gm.graph.erase_node(node)


def _flat_slice_span(
    node: fx.Node, bases: set[fx.Node]
) -> tuple[fx.Node, int, int, int] | None:
    if node.op != "call_function" or node.target != torch.ops.aten.slice.Tensor:
        return None
    base = node_argument(node, "self")
    if not isinstance(base, fx.Node) or base not in bases:
        return None
    val = base.meta.get("val")
    if (
        not isinstance(val, torch.Tensor)
        or val.dim() != 2
        or not isinstance(val.shape[1], int)
    ):
        return None
    width = val.shape[1]
    if node_argument(node, "dim") not in (1, -1) or node_argument(node, "step") != 1:
        return None
    start = node_argument(node, "start")
    end = node_argument(node, "end")
    start = 0 if start is None else start
    end = width if end is None else end
    if (
        isinstance(start, bool)
        or isinstance(end, bool)
        or not isinstance(start, int)
        or not isinstance(end, int)
        or start < 0
        or end < 0
    ):
        return None
    clamped_end = min(end, width)
    return (base, start, clamped_end, width) if clamped_end >= start else None


def _coalesce_one_cat(gm: fx.GraphModule, node: fx.Node, bases: set[fx.Node]) -> bool:
    raw_inputs = node_argument(node, "tensors")
    if not isinstance(raw_inputs, (list, tuple)) or not raw_inputs:
        return False
    runs: list[tuple[list[fx.Node], tuple[fx.Node, int, int, int] | None]] = []
    for raw in raw_inputs:
        if not isinstance(raw, fx.Node):
            return False
        span = _flat_slice_span(raw, bases)
        prev = runs[-1][1] if runs else None
        if span and prev and prev[0] is span[0] and prev[2] == span[1]:
            runs[-1][0].append(raw)
            runs[-1] = (runs[-1][0], (prev[0], prev[1], span[2], prev[3]))
        else:
            runs.append(([raw], span))

    s0 = runs[0][1] if len(runs) == 1 else None
    can_erase = (
        s0 is not None
        and s0[1] == 0
        and s0[2] == s0[3]
        and set(s0[0].users) <= set(runs[0][0])
        and all(len(s.users) == 1 for s in runs[0][0])
    )
    if not can_erase and not any(len(ns) > 1 for ns, _ in runs):
        return False

    coalesced: list[fx.Node] = []
    maybe_dead: list[fx.Node] = []
    with gm.graph.inserting_before(node):
        for run_nodes, span in runs:
            if span is None:
                coalesced.extend(run_nodes)
            elif span[1] == 0 and span[2] == span[3]:
                coalesced.append(span[0])
                maybe_dead.extend(run_nodes)
            elif len(run_nodes) > 1:
                base, start, end, _ = span
                merged = gm.graph.call_function(
                    torch.ops.aten.slice.Tensor, args=(base, 1, start, end)
                )
                if isinstance(base_val := base.meta.get("val"), torch.Tensor):
                    _set_value(merged, base_val[:, start:end])
                coalesced.append(merged)
                maybe_dead.extend(run_nodes)
            else:
                coalesced.extend(run_nodes)

    if can_erase:
        node.replace_all_uses_with(coalesced[0])
        gm.graph.erase_node(node)
    else:
        set_node_argument(node, "tensors", coalesced)
    for old_slice in maybe_dead:
        if not old_slice.users:
            gm.graph.erase_node(old_slice)
    return True


def _coalesce_flat_output_cats(gm: fx.GraphModule, bases: set[fx.Node]) -> int:
    """Collapse contiguous dim-1 slices of flat TBE outputs inside ``aten.cat``."""
    if not bases:
        return 0
    return sum(
        _coalesce_one_cat(gm, node, bases)
        for node in tuple(gm.graph.nodes)
        if node.op == "call_function"
        and node.target == torch.ops.aten.cat.default
        and node_argument(node, "dim") in (1, -1)
    )
