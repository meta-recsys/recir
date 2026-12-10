# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Workaround for JAX cuda12 plugin path lookup on Buck RE workers.

After the 2026-05-14 buckification of `jax-cuda12-pjrt==0.8.0`, the `xla_cuda_plugin.so` PJRT plugin shared
library is shipped as a `pypi_source_library` resource colocated with the
SYMLINK of `jax_plugins/xla_cuda12/__init__.py` in the buck link-tree.

However, the JAX plugin's stock `_get_library_path()` uses
`pathlib.Path(__file__).resolve().parent / 'xla_cuda_plugin.so'`. The
`.resolve()` follows the link-tree symlink to the real source location
under `third-party/pypi/jax-cuda12-pjrt/0.8.0/wheels/_whl_common_files/...`,
where the `.so` does NOT live (the `.so` is in the per-arch wheel directory
`jax_cuda12_pjrt-0.8.0-py3-none-manylinux_2_27_*_whl/...`).  Result:
`_get_library_path()` returns None, `initialize()` silently early-returns,
and the JAX `cuda` backend is never registered.

This module monkey-patches `_get_library_path` to use `os.path.dirname`
(which does NOT dereference the symlink), so the .so is found via the
link-tree symlink that Buck created for us.

Import this module BEFORE any `import jax` so the patch is in effect when
JAX calls `discover_pjrt_plugins()` (which imports `jax_plugins.xla_cuda12`
and calls its `initialize()`).
"""

import logging
import os
import pathlib
from typing import Any

logger: logging.Logger = logging.getLogger(__name__)


def _install_jax_cuda_plugin_path_fix() -> None:
    for module_name in ("jax_plugins.xla_cuda13", "jax_plugins.xla_cuda12"):
        try:
            _p: Any = __import__(module_name, fromlist=["_get_library_path"])
        except ImportError:
            continue

        module_file = _p.__file__
        if module_file is None:
            continue
        link_tree_dir = os.path.dirname(module_file)
        _orig_get_library_path = _p._get_library_path

        def _make_patched(target_dir: str, orig_fn: Any) -> Any:
            def _patched_get_library_path() -> pathlib.Path | None:
                # Stay in the link-tree directory (do NOT .resolve() __file__): the
                # .so is colocated with the symlinked __init__.py, not with its
                # resolved source target.
                candidate = pathlib.Path(target_dir) / "xla_cuda_plugin.so"
                if candidate.exists():
                    return candidate
                # Fall back to the upstream implementation (covers wheel-install paths).
                return orig_fn()

            return _patched_get_library_path

        _p._get_library_path = _make_patched(link_tree_dir, _orig_get_library_path)
        logger.debug(
            "Patched %s._get_library_path to use link-tree dir %s",
            module_name,
            link_tree_dir,
        )


_install_jax_cuda_plugin_path_fix()
