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
