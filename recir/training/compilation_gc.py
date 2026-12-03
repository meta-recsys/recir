# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Keep the compiled training heap out of runtime cyclic-GC scans, and run full
collections at the same step on every host instead of on allocation counts."""

from __future__ import annotations

import contextlib
import contextvars
import gc
import logging
import time
from collections.abc import Iterator

logger: logging.Logger = logging.getLogger(__name__)

# A generation-2 threshold the automatic collector never reaches (C int range).
_NO_AUTO_FULL_COLLECTION: int = 1 << 30


class _CompilationHeap:
    def __init__(self) -> None:
        self.frozen = False
        self._thaw_on_close = False

    def freeze(self) -> None:
        if self.frozen or not gc.isenabled():
            return
        self._thaw_on_close = gc.get_freeze_count() == 0
        started = time.monotonic()
        collected = gc.collect()
        gc.freeze()
        self.frozen = True
        logger.info(
            "Frozen compiled Python heap: objects=%d collected=%d seconds=%.3f",
            gc.get_freeze_count(),
            collected,
            time.monotonic() - started,
        )

    def close(self) -> None:
        if self.frozen:
            if self._thaw_on_close:
                gc.unfreeze()
            self.frozen = False


class _SyncedFullCollection:
    """Full collections at step multiples of ``every``, never on allocation counts."""

    def __init__(self, every: int) -> None:
        self.every = every
        self._thresholds: tuple[int, int, int] | None = None

    def on_step(self, step: int) -> None:
        if not gc.isenabled():
            return
        if self._thresholds is None:
            # Armed at the first training step, after compilation and any heap
            # freeze, so compile-time garbage is still collected the usual way.
            self._thresholds = gc.get_threshold()
            gen0, gen1, _ = self._thresholds
            gc.set_threshold(gen0, gen1, _NO_AUTO_FULL_COLLECTION)
            logger.info(
                "Full GC moved to every %d steps (thresholds were %s)",
                self.every,
                self._thresholds,
            )
        if step % self.every == 0:
            started = time.monotonic()
            collected = gc.collect()
            logger.info(
                "Synced full GC at step %d: collected=%d seconds=%.3f",
                step,
                collected,
                time.monotonic() - started,
            )

    def close(self) -> None:
        if self._thresholds is not None:
            gc.set_threshold(*self._thresholds)
            self._thresholds = None


_HEAP: contextvars.ContextVar[_CompilationHeap | None] = contextvars.ContextVar(
    "recir_compilation_heap", default=None
)
_SYNC: contextvars.ContextVar[_SyncedFullCollection | None] = contextvars.ContextVar(
    "recir_synced_full_collection", default=None
)


def freeze_compilation_heap() -> None:
    heap = _HEAP.get()
    if heap is not None:
        heap.freeze()


def collect_on_step(step: int) -> None:
    """Call once per training step with the process-local step count (1-based).

    The count must advance identically on every host so collections line up.
    """
    sync = _SYNC.get()
    if sync is not None:
        sync.on_step(step)


@contextlib.contextmanager
def compilation_gc_scope(enabled: bool, sync_every: int = 0) -> Iterator[None]:
    heap = _CompilationHeap() if enabled else None
    sync = _SyncedFullCollection(sync_every) if sync_every > 0 else None
    token = _HEAP.set(heap)
    sync_token = _SYNC.set(sync)
    try:
        yield
    finally:
        _SYNC.reset(sync_token)
        _HEAP.reset(token)
        if sync is not None:
            sync.close()
        if heap is not None:
            heap.close()
