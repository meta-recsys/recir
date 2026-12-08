# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Device work of a backward graph break, run in the program that feeds it.

A backward graph break's callable launches its device work as programs of its
own after the subgraph that produced its gradients, and the TensorCore idles
through whatever of that work runs on the SparseCores. A dispatch can instead
`register` a provider. The subgraph that produces the dispatch's gradients
then asks the provider for a `Companion` taking them, and compiles itself and
the companion as one program, so XLA overlaps the companion with the rest of
the subgraph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Hashable, Optional, Tuple

import jax


@dataclass(frozen=True)
class Companion:
    """``fn(grads, *args)``: ``grads`` the subgraph's outputs the dispatch reads,
    in the order the provider was asked for, and ``args`` device arrays and host
    scalars.

    ``key`` identifies ``fn`` and the structure of ``args`` (programs are
    cached by it); ``donate`` the positions of ``args`` whose arrays the call
    consumes; ``out_shardings`` a pytree prefix of the outputs' shardings or
    formats; ``on_result`` takes the outputs.
    """

    key: Hashable
    fn: Callable[..., Any]
    args: Tuple[Any, ...]
    donate: Tuple[int, ...]
    out_shardings: Any
    on_result: Callable[[Any], None]

    def donated_leaves(self, offset: int = 0) -> Tuple[int, ...]:
        """Indices of the donated arrays among ``args``' leaves, plus ``offset``."""
        out, at = [], offset
        for i, arg in enumerate(self.args):
            n = len(jax.tree.leaves(arg))
            if i in self.donate:
                out.extend(range(at, at + n))
            at += n
        return tuple(out)

    def in_shardings(self) -> Tuple[Any, ...]:
        """Per leaf of ``args``: the array's format (sharding and layout), or
        None (replicated) for host scalars."""
        return tuple(
            (getattr(leaf, "format", None) or leaf.sharding)
            if isinstance(leaf, jax.Array)
            else None
            for leaf in jax.tree.leaves(self.args)
        )


# Per dispatch id: given the dispatch's gradient indices the subgraph produces,
# this step's companion, or None to leave the backward to the dispatch.
_providers: Dict[int, Callable[[Tuple[int, ...]], Optional[Companion]]] = {}


def register(
    dispatch_id: int, provider: Callable[[Tuple[int, ...]], Optional[Companion]]
) -> None:
    _providers[dispatch_id] = provider


def provide(dispatch_id: int, grad_indices: Tuple[int, ...]) -> Optional[Companion]:
    provider = _providers.get(dispatch_id)
    return None if provider is None else provider(grad_indices)
