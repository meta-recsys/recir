# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""The collectives that a rank's graphs issue, for tests that compare them
across ranks."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import cast

import torch
import torch.distributed as dist
from torch import fx, nn
from torch.distributed.distributed_c10d import GroupName

# Namespaces of c10d's ops: functional collectives, with and without autograd,
# their waits, and c10d's in-place collectives.
_C10D_NAMESPACES = (
    "_c10d_functional",
    "_c10d_functional_autograd",
    "c10d_functional",
    "c10d",
)


def _issues_collective(op: object) -> bool:
    """Whether ``op`` issues a collective: one of c10d's ops other than a
    wait."""
    return (
        isinstance(op, torch._ops.OpOverload)
        and op.namespace in _C10D_NAMESPACES
        and not op._schema.name.split("::")[1].startswith("wait")
    )


def _collective_group(node: fx.Node) -> str | None:
    """The name of the process group of the collective that ``node`` issues, if
    any. RecIR traces collectives as `_c10d_functional` ops; c10d's in-place
    collectives, which take a process group rather than its name, are
    skipped."""
    if not _issues_collective(node.target):
        return None
    schema = cast(torch._ops.OpOverload, node.target)._schema
    values = {
        argument.name: value for argument, value in zip(schema.arguments, node.args)
    } | dict(node.kwargs)
    group = values.get("group_name")
    return group if isinstance(group, str) else getattr(group, "group_name", None)


@dataclass(frozen=True)
class IssuedCollectives:
    """The collectives that one rank's graphs issue."""

    # In issue order, each op's schema name with the name of its process group.
    order: tuple[tuple[str, str], ...]
    # The global ranks of each process group; empty without dist.
    ranks: dict[str, tuple[int, ...]]

    def on(self, group: str) -> list[str]:
        """The collectives issued on ``group``, in order."""
        return [op for name, op in self.order if name == group]

    def by_ranks(self) -> dict[tuple[int, ...], list[str]]:
        """The collectives issued on each process group, keyed by its ranks,
        which name the group the same way on every member."""
        return {ranks: self.on(group) for group, ranks in self.ranks.items()}


def _graph_run_by(module: nn.Module) -> fx.GraphModule | None:
    """The graph that running ``module`` runs: the module itself, or the
    subgraph that a lowered module (`partial_lower`'s `_InductorModule`)
    compiles."""
    if isinstance(module, fx.GraphModule):
        return module
    graph = getattr(module, "gm", None)
    return graph if isinstance(graph, fx.GraphModule) else None


def _issued_in_order(gm: fx.GraphModule) -> Iterator[tuple[str, str]]:
    """The collectives that running ``gm`` issues, in order, with their process
    groups, those of its submodules' graphs included."""
    for node in gm.graph.nodes:
        if node.op == "call_module":
            graph = _graph_run_by(gm.get_submodule(cast(str, node.target)))
            if graph is not None:
                yield from _issued_in_order(graph)
        elif (group := _collective_group(node)) is not None:
            yield group, cast(torch._ops.OpOverload, node.target)._schema.name


def issued_collectives(graphs: Sequence[fx.GraphModule]) -> IssuedCollectives:
    """The collectives that running ``graphs`` in order issues on this rank."""
    order = tuple(
        collective for graph in graphs for collective in _issued_in_order(graph)
    )
    groups = dict.fromkeys(group for group, _ in order)
    if not dist.is_initialized():
        return IssuedCollectives(order, dict.fromkeys(groups, ()))
    return IssuedCollectives(
        order,
        {
            group: tuple(
                dist.get_process_group_ranks(
                    dist.distributed_c10d._resolve_process_group(GroupName(group))
                )
            )
            for group in groups
        },
    )
