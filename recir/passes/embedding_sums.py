# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Fuse sums of embedding lookups into one ``recir::gather_rows_sum``."""

import logging
import operator
from typing import Any

import recir.ops.packed_jagged_ops  # noqa: F401
import torch
from torch import fx

logger: logging.Logger = logging.getLogger(__name__)

_ADD: tuple[Any, ...] = (torch.ops.aten.add.Tensor, torch.ops.aten.add_.Tensor)
_EMBEDDING: Any = torch.ops.aten.embedding.default
_EMBEDDING_BACKWARD: Any = torch.ops.aten.embedding_dense_backward.default
_ZEROS: tuple[Any, ...] = (
    torch.ops.aten.zeros_like.default,
    torch.ops.aten.zeros.default,
    torch.ops.aten.new_zeros.default,
)


def _value(node: Any) -> Any:
    return node.meta.get("val") if isinstance(node, fx.Node) else None


def _lookup(node: Any) -> tuple[fx.Node, fx.Node] | None:
    """The (table, indices) of a plain f32 lookup used only once."""
    if (
        not isinstance(node, fx.Node)
        or node.target != _EMBEDDING
        or len(node.users) != 1
        or len(node.args) != 2
        or node.kwargs
    ):
        return None
    table, indices = node.args
    value = _value(table)
    if (
        not isinstance(value, torch.Tensor)
        or value.dtype != torch.float32
        or value.dim() != 2
        or not isinstance(table, fx.Node)
        or not isinstance(indices, fx.Node)
    ):
        return None
    return table, indices


def _is_zeros(node: Any, like: torch.Tensor) -> bool:
    value = _value(node)
    return (
        isinstance(node, fx.Node)
        and node.target in _ZEROS
        and len(node.users) == 1
        and isinstance(value, torch.Tensor)
        and value.shape == like.shape
        and value.dtype == like.dtype
    )


def _summed_lookups(
    node: fx.Node,
) -> tuple[list[tuple[fx.Node, fx.Node]], list[fx.Node]] | None:
    """The lookups that ``node`` adds up, first to last, and the nodes of the
    sum, users first, when ``node`` is the last add of ``zeros + e_1 + ... +
    e_k`` or ``e_1 + ... + e_k`` (k >= 2)."""
    value = _value(node)
    if node.target not in _ADD or node.kwargs or not isinstance(value, torch.Tensor):
        return None
    terms = []
    nodes = []
    current = node
    while True:
        lookup = _lookup(current.args[1])
        if lookup is None:
            return None
        terms.append(lookup)
        nodes += [current, current.args[1]]
        base = current.args[0]
        if (
            isinstance(base, fx.Node)
            and base.target in _ADD
            and not base.kwargs
            and len(base.users) == 1
            and _lookup(base.args[1]) is not None
        ):
            current = base
            continue
        first = _lookup(base)
        if first is not None:
            terms.append(first)
        elif not _is_zeros(base, value):
            return None
        nodes.append(base)
        break
    terms.reverse()
    shapes = {(_value(t).shape[1], tuple(_value(i).shape)) for t, i in terms}
    if len(terms) < 2 or len(shapes) != 1:
        return None
    return terms, nodes


def fuse_embedding_sums(gm: fx.GraphModule) -> fx.GraphModule:
    """Rewrite ``[zeros +] table_1[idx_1] + ... + table_k[idx_k]`` of f32 tables
    as ``recir::gather_rows_sum``, which adds the rows in the same order. The
    adds may be in place (``out += table[idx]``) when nothing else reads the
    tensor they update.

    RankFM's implicit action encodings sum five such lookups of [974k, 224]
    rows; as separate gathers each result is written out in f32 and read back.
    An add of +0.0 that XLA drops anyway is dropped here too.
    """
    graph = gm.graph
    fused = 0
    erased: set[fx.Node] = set()
    for node in reversed(list(graph.nodes)):
        if node in erased or node.op != "call_function":
            continue
        match = _summed_lookups(node)
        if match is None:
            continue
        terms, nodes = match
        with graph.inserting_before(node):
            summed = graph.call_function(
                torch.ops.recir.gather_rows_sum.default,
                ([t for t, _ in terms], [i for _, i in terms]),
            )
            summed.meta = node.meta.copy()
        node.replace_all_uses_with(summed)
        # Only the sum's own nodes: an in-place add upstream is not dead just
        # because nothing reads its result.
        for n in nodes:
            graph.erase_node(n)
            erased.add(n)
        fused += 1
    grads = _fuse_table_gradients(graph)
    graph.lint()
    gm.recompile()
    gm.meta["embedding_sum_fusion_count"] = fused
    gm.meta["embedding_grad_fusion_count"] = grads
    logger.info("[EMBEDDING_SUMS] fused=%d table_gradients=%d", fused, grads)
    return gm


def _fuse_table_gradients(graph: fx.Graph) -> int:
    """Rewrite the ``aten.embedding_dense_backward`` of tables looked up at the
    same rows, with one gradient, as one ``recir::embedding_dense_backward_sums``
    whose segment sums read the gradient once."""
    groups: dict[tuple[fx.Node, tuple[int, ...]], list[fx.Node]] = {}
    for node in graph.nodes:
        if (
            node.target == _EMBEDDING_BACKWARD
            and not node.kwargs
            and len(node.args) == 5
            and node.args[3] == -1
            and node.args[4] is False
            and isinstance(node.args[0], fx.Node)
            and isinstance(_value(node.args[1]), torch.Tensor)
        ):
            key = (node.args[0], tuple(_value(node.args[1]).shape))
            groups.setdefault(key, []).append(node)
    fused = 0
    for (grad, _), nodes in groups.items():
        if len(nodes) < 2:
            continue
        # Earlier groups inserted nodes, so the order is taken again.
        order = {node: i for i, node in enumerate(graph.nodes)}
        last = max([grad, *(n.args[1] for n in nodes)], key=order.__getitem__)
        if not isinstance(last, fx.Node) or any(
            order[u] <= order[last] for n in nodes for u in n.users
        ):
            continue
        with graph.inserting_after(last):
            summed = graph.call_function(
                torch.ops.recir.embedding_dense_backward_sums.default,
                (grad, [n.args[1] for n in nodes], [n.args[2] for n in nodes]),
            )
        summed.meta["val"] = [_value(n) for n in nodes]
        for i, node in enumerate(nodes):
            with graph.inserting_after(summed):
                item = graph.call_function(operator.getitem, (summed, i))
            item.meta = node.meta.copy()
            node.replace_all_uses_with(item)
            graph.erase_node(node)
        fused += 1
    return fused
