# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Identify and validate TBE lookup sites in the original FX graph."""

from __future__ import annotations

import operator
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import cast, Literal

import torch
import torch.fx as fx
from recir.region_transforms.sparse_embedding import (
    _embedding_bag_mode,
    _is_mpzch_remap,
)
from recir.utils.graph import node_argument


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
class _LookupSite:
    output: fx.Node
    indices: fx.Node
    fqn: str
    offsets: fx.Node | None = None
    pooling: _PoolingMode = "none"
    # A weighted pooled lookup's per-ID weights.
    weights: fx.Node | None = None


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
    )


def _bag_source(offsets: fx.Node) -> fx.Node:
    """The KJT split whose per-key offsets ``offsets`` is, else ``offsets``
    itself: pooled lookups share a TBE group only when they pool one KJT, as
    DMP builds one TBE per sharded EBC and never merges EBCs."""
    split = offsets.args[0] if offsets.target is operator.getitem else None
    if isinstance(split, fx.Node) and isinstance(split.target, torch._ops.OpOverload):
        if split.target.name() == "recir_torchrec::kjt_split_per_feature_with_offsets":
            return split
    return offsets


def _mpzch_remap(ids: fx.Node) -> fx.Node | None:
    """``ids`` if a ``recir::mpzch_remap`` call returns them."""
    return ids if _is_mpzch_remap(ids) else None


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
    return cast(list[fx.Node], remaps)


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
    if node.target != torch.ops.aten._embedding_bag.default:
        return None

    root = _resolve_weight_placeholder(node_argument(node, "weight"), weight_nodes)
    if root is None:
        return None
    return _pooled_lookup_site(node, weight_nodes[root])
