# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Feed the column blocks of a concatenation to the packed projection that
consumes it, instead of the concatenation."""

import logging
import operator
from typing import Any

import recir.ops.packed_jagged_ops  # noqa: F401
import torch
from torch import fx

logger: logging.Logger = logging.getLogger(__name__)

_CAT: Any = torch.ops.aten.cat.default
_SLICE: Any = torch.ops.aten.slice.Tensor
_GETITEM: Any = operator.getitem


def _value(node: Any) -> Any:
    return node.meta.get("val") if isinstance(node, fx.Node) else None


def _blocks(concat: fx.Node) -> list[fx.Node] | None:
    """The column blocks of a 2-D concatenation, each a whole number of lanes."""
    parts = concat.args[0]
    dim = concat.args[1] if len(concat.args) > 1 else concat.kwargs.get("dim", 0)
    value = _value(concat)
    if (
        not isinstance(value, torch.Tensor)
        or value.dim() != 2
        or dim not in (1, -1)
        or not isinstance(parts, (list, tuple))
        or len(parts) < 2
    ):
        return None
    blocks = []
    for part in parts:
        v = _value(part)
        if (
            not isinstance(part, fx.Node)
            or not isinstance(v, torch.Tensor)
            or v.dim() != 2
            or v.dtype != value.dtype
            or v.shape[1] % 128
        ):
            return None
        blocks.append(part)
    return blocks


def _block_slices(dv: fx.Node, widths: list[int]) -> dict[fx.Node, int] | None:
    """The block index each user of ``dv`` slices out, when every user slices
    out exactly one block's columns."""
    starts = [sum(widths[:i]) for i in range(len(widths))]
    total = sum(widths)
    found = {}
    for user in dv.users:
        if user.target != _SLICE or user.kwargs or user.args[0] is not dv:
            return None
        args = list(user.args) + [0, None, None, 1][len(user.args) - 1 :]
        dim, start, end, step = args[1:5]
        start = 0 if start is None else start
        end = total if end is None else end
        if not isinstance(start, int) or not isinstance(end, int):
            return None
        end = min(end, total)
        if dim not in (1, -1) or step != 1 or start not in starts:
            return None
        block = starts.index(start)
        if end != start + widths[block]:
            return None
        found[user] = block
    return found


def _backward_plan(
    backward: fx.Node, widths: list[int]
) -> tuple[dict[int, list[fx.Node]], dict[fx.Node, int]] | None:
    """The backward's output readers by output index, and the block each slice
    of its values gradient takes, when those are its only uses."""
    items: dict[int, list[fx.Node]] = {}
    for user in backward.users:
        if user.target != _GETITEM or user.args[0] is not backward:
            return None
        index = user.args[1]
        if not isinstance(index, int):
            return None
        items.setdefault(index, []).append(user)
    slices = {}
    for dv in items.get(0, []):
        found = _block_slices(dv, widths)
        if found is None:
            return None
        slices.update(found)
    return items, slices


def _replace(
    graph: fx.Graph, node: fx.Node, target: Any, args: tuple[Any, ...]
) -> fx.Node:
    with graph.inserting_before(node):
        new = graph.call_function(target, args)
    new.meta = node.meta.copy()
    node.replace_all_uses_with(new)
    graph.erase_node(node)
    return new


def fuse_packed_concat(gm: fx.GraphModule) -> fx.GraphModule:
    """Rewrite ``packed_jagged_bmm_add(cat(blocks, 1), ...)`` and its backward
    as ``packed_jagged_bmm_add_cat(blocks, ...)`` and
    ``packed_jagged_bmm_add_cat_backward``, when nothing else reads the
    concatenation and its gradient is only sliced back into the blocks.

    The grouped matmuls then read the blocks and write the blocks' gradients
    directly: the forward concatenates each tile of rows in VMEM, so its dot is
    unchanged, and the weight gradient and the transposed product contract over
    the rows and the output columns, which the blocks do not split.
    """
    graph = gm.graph
    ops = torch.ops.recir
    fused = 0
    for concat in list(graph.nodes):
        blocks = _blocks(concat) if concat.target == _CAT else None
        if blocks is None:
            continue
        widths = [_value(b).shape[1] for b in blocks]
        forwards = [
            u for u in concat.users if u.target == ops.packed_jagged_bmm_add.default
        ]
        backwards = [
            u
            for u in concat.users
            if u.target == ops.packed_jagged_bmm_add_backward.default
        ]
        plans = [_backward_plan(b, widths) for b in backwards]
        if (
            not forwards
            or len(forwards) + len(backwards) != len(concat.users)
            or any(f.args[0] is not concat or concat in f.args[1:] for f in forwards)
            or any(b.args[1] is not concat or concat in b.args[2:] for b in backwards)
            or None in plans
        ):
            continue
        for forward in forwards:
            _replace(
                graph,
                forward,
                ops.packed_jagged_bmm_add_cat.default,
                (blocks, *forward.args[1:]),
            )
        k = len(blocks)
        for backward, plan in zip(backwards, plans):
            assert plan is not None
            items, slices = plan
            old = _value(backward)
            with graph.inserting_before(backward):
                new = graph.call_function(
                    ops.packed_jagged_bmm_add_cat_backward.default,
                    (backward.args[0], blocks, *backward.args[2:]),
                )
            new.meta = backward.meta.copy()
            new.meta["val"] = [_value(b).new_empty(_value(b).shape) for b in blocks]
            new.meta["val"] += [old[1], old[2]]
            for user, block in slices.items():
                _replace(graph, user, _GETITEM, (new, block))
            for getter in items.pop(0, []):
                graph.erase_node(getter)
            for index, getters in items.items():
                for getter in getters:
                    _replace(graph, getter, _GETITEM, (new, k + index - 1))
            graph.erase_node(backward)
        graph.erase_node(concat)
        fused += 1
    graph.lint()
    gm.recompile()
    gm.meta["packed_concat_fusion_count"] = fused
    logger.info("[PACKED_CONCAT] fused=%d", fused)
    return gm


_ADD: Any = torch.ops.aten.add.Tensor


def _projection(node: Any) -> tuple[list[Any], Any, Any, Any, Any] | None:
    """(value blocks, weights, bias, offsets, max_len) of a packed projection
    whose only reader is the add being fused."""
    ops = torch.ops.recir
    if not isinstance(node, fx.Node) or len(node.users) != 1:
        return None
    if node.target == ops.packed_jagged_bmm_add.default:
        blocks = [node.args[0]]
    elif node.target == ops.packed_jagged_bmm_add_cat.default and isinstance(
        node.args[0], (list, tuple)
    ):
        blocks = list(node.args[0])
    else:
        return None
    weights, bias, offsets, max_len = node.args[1:]
    return blocks, weights, bias, offsets, max_len


def _projection_backward(node: fx.Node) -> tuple[list[Any], Any, Any] | None:
    """(value blocks, weights, bias) of a packed projection's backward whose
    outputs are only read by index."""
    ops = torch.ops.recir
    if node.target == ops.packed_jagged_bmm_add_backward.default:
        blocks = [node.args[1]]
    elif node.target == ops.packed_jagged_bmm_add_cat_backward.default and isinstance(
        node.args[1], (list, tuple)
    ):
        blocks = list(node.args[1])
    else:
        return None
    if any(u.target != _GETITEM or u.args[0] is not node for u in node.users):
        return None
    return blocks, node.args[2], node.args[3]


def _fuse_backward_pairs(graph: fx.Graph) -> int:
    """Rewrite each two packed projection backwards of one gradient over the same
    sequences as one ``packed_jagged_bmm_add_pair_backward``."""
    open_pairs: dict[tuple[Any, ...], fx.Node] = {}
    pairs = []
    for node in list(graph.nodes):
        if _projection_backward(node) is None:
            continue
        key = (node.args[0], node.args[4], node.args[5])
        if key in open_pairs:
            pairs.append((open_pairs.pop(key), node))
        else:
            open_pairs[key] = node
    fused = 0
    for first, second in pairs:
        # Afresh per pair: earlier rewrites add nodes, which can feed this one.
        order = {node: i for i, node in enumerate(graph.nodes)}
        inputs = first.all_input_nodes + second.all_input_nodes
        if max(order[n] for n in inputs) >= order[first]:
            continue
        side_a, side_b = (_projection_backward(n) for n in (first, second))
        assert side_a is not None and side_b is not None
        (blocks_a, w_a, b_a), (blocks_b, w_b, b_b) = side_a, side_b
        with graph.inserting_before(first):
            new = graph.call_function(
                torch.ops.recir.packed_jagged_bmm_add_pair_backward.default,
                (first.args[0], blocks_a, w_a, b_a, blocks_b, w_b, b_b)
                + tuple(first.args[4:6]),
            )
        new.meta = first.meta.copy()
        new.meta["val"] = [*_value(first), *_value(second)]
        base = 0
        for old, (blocks, _, _) in zip((first, second), (side_a, side_b)):
            for getter in list(old.users):
                index = getter.args[1]
                assert isinstance(index, int)
                _replace(graph, getter, _GETITEM, (new, base + index))
            graph.erase_node(old)
            base += len(blocks) + 2
        fused += 1
    return fused


def fuse_packed_pair_add(gm: fx.GraphModule) -> fx.GraphModule:
    """Rewrite ``add(projection_a, projection_b)`` of two packed projections over
    the same sequences as ``packed_jagged_bmm_add_pair``: one grouped matmul over
    both, which rounds each product as the separate ones do and writes only the
    sum. Two projection backwards of one gradient likewise become one
    ``packed_jagged_bmm_add_pair_backward``, whose grouped matmuls read the
    gradient once for both."""
    graph = gm.graph
    fused = 0
    for add in list(graph.nodes):
        if (
            add.target != _ADD
            or len(add.args) != 2
            or add.kwargs
            or add.args[0] is add.args[1]
        ):
            continue
        a, b = (_projection(x) for x in add.args)
        if a is None or b is None or a[3] is not b[3] or a[4] != b[4]:
            continue
        # The kernel takes one matmul input dtype for both sides.
        operands = a[0] + b[0] + [a[1], b[1]]
        dtypes = {_value(v).dtype for v in operands} | {_value(add).dtype}
        if len(dtypes) != 1:
            continue
        sources = list(add.args)
        _replace(
            graph,
            add,
            torch.ops.recir.packed_jagged_bmm_add_pair.default,
            (a[0], a[1], a[2], b[0], b[1], b[2], a[3], a[4]),
        )
        for source in sources:
            graph.erase_node(source)
        fused += 1
    backward = _fuse_backward_pairs(graph)
    graph.lint()
    gm.recompile()
    gm.meta["packed_pair_fusion_count"] = fused
    gm.meta["packed_pair_backward_fusion_count"] = backward
    logger.info("[PACKED_PAIR] fused=%d backward=%d", fused, backward)
    return gm
