# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The snapshot's observer of a backend's lowering."""

from __future__ import annotations

from recir.composite import Part
from recir.lowering.lowering_utils import (
    BuildKind,
    ExtractedSubgraph,
    LazilyBuiltModule,
)
from recir.observability.builds import BuildTicket, SubgraphBuild
from recir.observability.guard import contained
from recir.observability.inductor_build import InductorBuild
from recir.observability.stages import DispatchStage
from torch import fx, nn

# The build class of each LazilyBuiltModule.build_kind handled beyond a compile id.
_BUILD_CLASSES: dict[BuildKind | None, type[SubgraphBuild]] = {
    BuildKind.INDUCTOR: InductorBuild
}


class SnapshotLoweringObserver:
    """
    The snapshot's observer of one backend dispatch in a step compile: told
    what lowering does, input by input.

    This class is responsible for writing into the dispatch's ``stage`` each
    input before it is lowered, each subgraph extracted from it, and the
    parent left after extraction, and for giving each extracted subgraph that
    builds lazily a ticket for its build, of the class its module's
    ``build_kind`` names or a plain ``SubgraphBuild``, installed as the
    module's ``compile_scope``. A module that is not a ``LazilyBuiltModule``
    gets none, since nothing would ever enter it. Every event runs under
    ``contained``, so a fault is logged and never fails lowering; an event
    edits nothing lowering returns beyond that ``compile_scope``.
    """

    def __init__(self, stage: DispatchStage, backend: str) -> None:
        self._dispatch = stage
        self._backend = backend

    def input(self, part: Part, gm: fx.GraphModule) -> None:
        """``gm``, the dispatch input ``part``, is about to be lowered."""
        with contained(f"{part.label} input not recorded"):
            self._dispatch.add_input(part, gm)

    def subgraph_extracted(self, part: Part, subgraph: ExtractedSubgraph) -> None:
        """``subgraph`` was extracted from the dispatch input ``part``."""
        with contained(f"{part.label} {subgraph.name} build not reserved"):
            module = subgraph.module
            if isinstance(module, LazilyBuiltModule):
                build_cls = _BUILD_CLASSES.get(module.build_kind, SubgraphBuild)
                ticket = BuildTicket(build_cls, part, subgraph, self._backend)
                module.compile_scope = ticket.building
        with contained(f"{part.label} {subgraph.name} not recorded"):
            self._dispatch.add_subgraph(part, subgraph)

    def lowered(self, part: Part, lowered: nn.Module) -> None:
        """Lowering the dispatch input ``part`` returned ``lowered``."""
        with contained(f"{part.label} lowered parent not recorded"):
            self._dispatch.add_lowered(part, lowered)
