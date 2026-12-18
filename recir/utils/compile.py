# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.


"""Low-level helpers shared across the recir compile/trace paths.

Kept dependency-free (torch only) so both ``recir.api`` and the lower
``recir.region_transforms`` layer can import it without an import cycle.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager
from functools import partial
from typing import Any, cast, Generator

import torch
import torch.utils._pytree as pytree
from torch._dispatch.python import enable_python_dispatcher
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental import _config as symbolic_shapes_config


@contextmanager
def _enable_compile() -> Generator[None, None, None]:
    """Make ``is_compiling()`` report True for the duration of the context.

    recir needs this while tracing for two reasons:

    - ``torch._utils.is_compiling()`` changes optimizer behavior; it must be
      True to bake ``opt.step`` into the graph (and to skip capturable-mode
      device asserts / ``.item()`` calls in ``_get_value()``). See
      https://github.com/pytorch/pytorch/blob/a524123c91ab399c9dd6882c1189596dd77e7734/torch/optim/optimizer.py#L41
    - Many ops gate data-dependent asserts / ``.item()`` behind
      ``if not torch.compiler.is_compiling():`` so they are skipped during
      capture; otherwise they run on unbacked SymInts and raise
      ``GuardOnDataDependentSymNode``.

    Used by the outer trace (``api._local_compile``) and the region-transform
    discovery + inner ``make_fx`` (``api._discover_for_region_transforms`` and
    ``region_transforms.core._apply_region_transforms``).
    """

    def _f_true() -> bool:
        return True

    orig_is_compiling_code = torch._utils.is_compiling.__code__  # pyre-ignore[16]
    torch._utils.is_compiling.__code__ = _f_true.__code__  # pyre-ignore[16]
    try:
        # Newer torch keeps the flag per thread; torch 2.10 has a module flag.
        if hasattr(torch.compiler, "_compile_session_context"):
            with torch.compiler._compile_session_context():
                yield
        else:
            # pyrefly: ignore[missing-attribute]
            orig_compiling_flag = torch.compiler._is_compiling_flag
            # pyrefly: ignore[missing-attribute]
            torch.compiler._is_compiling_flag = True
            try:
                yield
            finally:
                # pyrefly: ignore[missing-attribute]
                torch.compiler._is_compiling_flag = orig_compiling_flag
    finally:
        torch._utils.is_compiling.__code__ = orig_is_compiling_code  # pyre-ignore[16]


@contextmanager
def _symbolic_shape_tracing(fake_mode: FakeTensorMode) -> Generator[None, None, None]:
    """Trace as ``make_fx(tracing_mode="symbolic")`` would, when ``fake_mode``
    has a ShapeEnv (on the HybridParallel path, whose batch dims are symbolic):

    - Composite ops take their Python decompositions; their C++ kernels guard
      the sizes to integers (``F.pad``; dropout's ``numel() > 0``).
    - Size checks that fall back to a default for sizes without trace-time
      values (``guard_or_false``) fall back for batch dims too. Otherwise a
      batch of one, broadcast against a bias, takes the bias's size of 1, a
      constant in every later batch.

    Static-shape traces keep the C++ kernels: off CUDA, C++ dropout records the
    ``bernoulli_`` draw that ``DropoutPRNGTransform`` rewrites for TPU.
    """
    if fake_mode.shape_env is None:
        yield
        return
    with enable_python_dispatcher(), _backed_size_oblivious():
        yield


def _backed_size_oblivious() -> AbstractContextManager[None]:
    """Make fakes created in this scope give sizes of 0 and 1 size-like
    symbols, which no guard replaces with 0 or 1. HybridParallel creates its
    batch dims and traces them under this one flag."""
    return cast(Any, symbolic_shapes_config).patch(backed_size_oblivious=True)


def _static_fakes(fake_mode: FakeTensorMode, tree: Any) -> Any:
    """``tree`` with each tensor replaced by a fake of static shape.

    State shapes never change. Unlike make_fx's own conversion, static fakes
    keep their dims concrete instead of symbols that duck sizing merges with
    equal batch dims.
    """
    return pytree.tree_map_only(
        torch.Tensor, partial(fake_mode.from_tensor, static_shapes=True), tree
    )
