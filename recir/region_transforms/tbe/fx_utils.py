# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""FX inlining, metadata propagation, and graph traversal for TBE rewrites."""

from __future__ import annotations

import operator
from collections.abc import Callable, Iterable, Sequence
from typing import Any, cast

import torch
import torch.fx as fx
from functorch import make_fx
from torch._guards import detect_fake_mode
from torch.utils import _pytree as pytree


def _tensor_value(node: fx.Node) -> torch.Tensor:
    value = node.meta.get("val")
    if not isinstance(value, torch.Tensor):
        raise RuntimeError(f"Expected node {node.name} to carry tensor metadata.")
    return value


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
    with fake_mode:
        value = cast(Callable[..., Any], node.target)(*args, **kwargs)
    node.meta["val"] = value
    for user in node.users:
        if user.target is operator.getitem:
            user.meta["val"] = value[cast(int, user.args[1])]


def _dependency_closure(
    outputs: Iterable[fx.Node], candidates: set[fx.Node] | None = None
) -> set[fx.Node]:
    """Collect outputs and their transitive inputs, stopping at non-candidates
    when a candidate set is supplied.
    """
    closure: set[fx.Node] = set()
    pending = list(outputs)
    while pending:
        node = pending.pop()
        if node in closure or (candidates is not None and node not in candidates):
            continue
        closure.add(node)
        pending.extend(node.all_input_nodes)
    return closure
