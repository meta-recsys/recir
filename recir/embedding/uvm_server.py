# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The window planning of host-memory SparseCore stacks, in a child process.

With RECIR_UVM=window, every step needs numpy work for each local owner device
of a window stack (`uvm_window`): write back the rows the last install dropped,
plan the window and gather the rows it gains. On trainer threads, the many short
GIL holds of that work delayed the trainer's main thread (64-chip RankFM: its
dense inputs took 4x as long to transfer). ``WindowServer`` runs it in a child
process instead. The host rows are memfd mappings both processes share. Per
step the trainer copies the requests and the dropped rows' values into a shared
buffer, and the child answers with each device's install inputs and reply in
one of its shared buffers, which goes back to it once the trainer has dropped
every view of it (as in `sparsecore_host_process`).
"""

from __future__ import annotations

import collections
import ctypes
import logging
import mmap
import os
import pickle
import socket
import subprocess
import sys
import time
import traceback
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
from recir.embedding.sparsecore_host_process import _Buffer, _map, _recv, _send
from recir.embedding.uvm_window import (
    bucket,
    install_cap,
    pack_views,
    packed_size,
    prev_fills,
    prev_index,
    stage,
    WindowPlanner,
)

logger: logging.Logger = logging.getLogger(__name__)

_CONFIG, _PLAN, _FLUSH, _STATE, _RESPONSE, _ERROR, _RESET = 0, 1, 2, 3, 4, 5, 6
# A `state` step later than any plan's: the planners' current state.
_LATEST = 2**31 - 1
_ALIGN = 64
_PR_SET_PDEATHSIG = 1


@dataclass(frozen=True)
class WindowConfig:
    """One owner device's window of one stack; its host rows hold ``width``
    uint32 words (two FP16 values each). The windows of one ``group`` (a stack's
    local devices) get install inputs of one size: ``cap`` rows, more only for a
    step that needs more (a new size compiles the install program again)."""

    rows: int
    num_sc: int
    shard_size: int
    w_sc: int
    width: int
    group: int = 0
    cap: int = 8192
    prev_cap: int = 1024


@dataclass(frozen=True)
class Staged:
    """One device's install inputs, packed (`uvm_window.pack_views` with ``cap``
    and ``prev_cap``), and the reply to its requests, views of a shared buffer;
    and the counts of fills and evictions."""

    packed: np.ndarray
    reply: np.ndarray
    fills: int
    evicts: int
    cap: int
    prev_cap: int


def host_rows(rows: int, width: int) -> Tuple[int, np.ndarray]:
    """A shared [rows, width] uint32 array: its memfd and a writable view."""
    fd = os.memfd_create("uvm-host-rows", os.MFD_CLOEXEC)
    size = rows * width * 4
    os.ftruncate(fd, size)
    return fd, np.frombuffer(mmap.mmap(fd, size), np.uint32).reshape(rows, width)


def cpu_set(spec: str) -> set[int]:
    """The CPUs of a list such as ``0-47,96`` (as for taskset)."""
    cpus: set[int] = set()
    for part in spec.split(","):
        low, _, high = part.partition("-")
        cpus.update(range(int(low), int(high or low) + 1))
    return cpus


Layout = List[Tuple[str, Tuple[int, ...], int]]


def _layout(specs: Sequence[Tuple[Any, Tuple[int, ...]]]) -> Tuple[Layout, int]:
    """Aligned offsets of arrays of the given (dtype, shape) in one buffer."""
    layout, total = [], 0
    for dtype, shape in specs:
        dt = np.dtype(dtype)
        layout.append((dt.str, tuple(shape), total))
        total += (
            -(-int(np.prod(shape, dtype=np.int64)) * dt.itemsize // _ALIGN) * _ALIGN
        )
    return layout, total


def _views(
    mapping: mmap.mmap, layout: Layout, total: int
) -> Tuple[List[np.ndarray], np.ndarray]:
    """``layout``'s arrays as views of ``mapping``, and the array they are all
    views of: it is freed with the last of them."""
    owner = np.frombuffer(mapping, np.uint8, count=max(total, 1))
    out = []
    for dtype, shape, offset in layout:
        dt = np.dtype(dtype)
        n = int(np.prod(shape, dtype=np.int64))
        out.append(owner[offset : offset + n * dt.itemsize].view(dt).reshape(shape))
    return out, owner


class WindowServer:
    """The trainer's end. Calls come from one thread at a time."""

    def __init__(
        self, configs: Sequence[WindowConfig], fds: Sequence[int], threads: int
    ) -> None:
        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        # The child imports what this process imports (this sys.path, without the
        # working directory: -P), and must not claim the TPU.
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(p for p in sys.path if p),
            JAX_PLATFORMS="cpu",
        )
        self._process: subprocess.Popen[bytes] = subprocess.Popen(
            [
                sys.executable,
                "-P",
                "-m",
                "recir.embedding.uvm_server",
                str(child.fileno()),
            ],
            pass_fds=(child.fileno(),),
            env=env,
        )
        child.close()
        self._sock: socket.socket = parent
        # Seconds to wait for each reply: a stuck child would otherwise hold up
        # the step, and every other host behind it, with nothing in the log.
        self._timeout = float(os.environ.get("RECIR_UVM_SERVER_TIMEOUT", "300"))
        # Set once the connection is unusable (no reply in time, or the child
        # exited): every later call fails with it at once instead of reading a
        # reply meant for an earlier message.
        self._failure: Optional[str] = None
        self._count = len(configs)
        for config, fd in zip(configs, fds):
            # @lint-ignore PYTHONPICKLEISBAD trusted: this trainer and its own child, over a private socketpair
            _send(self._sock, _CONFIG, pickle.dumps((config, threads)), 0, fd)
        self._inputs = _Buffer()
        self._outputs: Dict[int, mmap.mmap] = {}
        # Output buffers whose views are all gone, for the child; appended to by
        # finalizers on any thread.
        self._freed: Deque[int] = collections.deque()
        self._copy = ThreadPoolExecutor(4, thread_name_prefix="uvm-copy")

    def plan(
        self,
        step: int,
        requests: Sequence[np.ndarray],
        written: Optional[Sequence[np.ndarray]],
    ) -> Tuple[List[Staged], Dict[str, float]]:
        """Write back the evicted rows of the oldest plan whose values have not come
        back yet (``written``: the values of its evict list, per device), then plan
        ``step`` for ``requests`` (per device: the rows every device wants, -1 for
        none). Returns each device's install inputs and reply, and the child's
        timings."""
        _, payload, buffer, fds = self._call(_PLAN, step, requests, written)
        # @lint-ignore PYTHONPICKLEISBAD trusted: this trainer and its own child, over a private socketpair
        layout, total, counts, stats = pickle.loads(payload)
        if fds:
            self._outputs[buffer] = _map(fds[0])
        views, owner = _views(self._outputs[buffer], layout, total)
        weakref.finalize(owner, self._freed.append, buffer)
        del owner
        staged = [
            Staged(views[2 * i], views[2 * i + 1], *counts[i])
            for i in range(self._count)
        ]
        return staged, stats

    def flush(self, written: Sequence[np.ndarray]) -> None:
        """Write back the evicted rows of the oldest plan still owed them."""
        self._call(_FLUSH, -1, [], written)

    def state(self, after: Optional[int] = None) -> List[np.ndarray]:
        """Per device, the physical row each window row holds (-1 for none) once
        the plans up to step ``after`` are installed (by default, every plan)."""
        step = _LATEST if after is None else after
        # @lint-ignore PYTHONPICKLEISBAD trusted: this trainer and its own child, over a private socketpair
        return pickle.loads(self._call(_STATE, step, [], None)[1])

    def reset(self) -> None:
        """Forget every window's rows and the evictions owed: the host rows hold
        every row's value (they were just replaced)."""
        self._call(_RESET, -1, [], None)

    def _call(
        self,
        kind: int,
        step: int,
        requests: Sequence[np.ndarray],
        written: Optional[Sequence[np.ndarray]],
    ) -> Tuple[int, bytes, int, List[int]]:
        if self._failure is not None:
            raise RuntimeError(self._failure)
        arrays = list(requests) + list(written or [])
        layout, total = _layout([(a.dtype, a.shape) for a in arrays])
        fd = self._inputs.reserve(total)
        assert self._inputs.mapping is not None
        views, _ = _views(self._inputs.mapping, layout, total)
        list(self._copy.map(np.copyto, views, arrays))
        del views
        freed = []
        while self._freed:
            freed.append(self._freed.popleft())
        # @lint-ignore PYTHONPICKLEISBAD trusted: this trainer and its own child, over a private socketpair
        message = pickle.dumps(
            (step, layout, total, len(requests), written is not None, freed)
        )
        try:
            _send(self._sock, kind, message, 0, fd)
            self._sock.settimeout(self._timeout)
            try:
                got, buffer, payload, fds = _recv(self._sock)
            finally:
                self._sock.settimeout(None)
        except TimeoutError as e:
            self._failure = (
                f"[uvm] the window server (pid {self._process.pid}) sent no reply in "
                f"{self._timeout:g} s (RECIR_UVM_SERVER_TIMEOUT)"
            )
            # Its reply, if it ever comes, would answer the next call instead.
            self._sock.close()
            self._process.kill()
            self._process.wait()
            raise RuntimeError(self._failure) from e
        except (EOFError, BrokenPipeError, ConnectionResetError) as e:
            try:
                code = self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                code = None
            self._failure = (
                f"[uvm] the window server exited (code {code}){self._pending_error()}"
            )
            raise RuntimeError(self._failure) from e
        if got == _ERROR:
            raise RuntimeError(f"[uvm] window server failed:\n{payload.decode()}")
        return got, payload, buffer, fds

    def _pending_error(self) -> str:
        """The traceback the child sent before it exited, if one is unread: it
        answers a failed message that takes no reply (a config) that way."""
        self._sock.settimeout(1)
        try:
            got, _, payload, _ = _recv(self._sock)
        except (OSError, EOFError):
            return ""
        finally:
            self._sock.settimeout(None)
        return f":\n{payload.decode()}" if got == _ERROR else ""

    def close(self) -> None:
        self._sock.close()
        self._copy.shutdown(wait=False)
        try:
            self._process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()


class _Window:
    def __init__(self, config: WindowConfig, fd: int) -> None:
        self.config = config
        size = config.rows * config.width * 4
        try:
            mapping = mmap.mmap(fd, size, flags=mmap.MAP_SHARED)
        finally:
            os.close(fd)
        self.host: np.ndarray = np.frombuffer(mapping, np.uint32).reshape(
            config.rows, config.width
        )
        self.planner = WindowPlanner(
            config.rows, config.num_sc, config.shard_size, config.w_sc
        )
        # The rows of the plans whose evicted values have not come back, oldest
        # first: they come with later calls, one plan's per call.
        self.pending: Deque[np.ndarray] = collections.deque()
        # The last plans' (step, fill slots, evict slots, evict rows), to give the
        # windows' rows before the plans made ahead of their installs.
        self.history: Deque[Tuple[int, np.ndarray, np.ndarray, np.ndarray]] = (
            collections.deque(maxlen=8)
        )

    def held_after(self, step: int) -> np.ndarray:
        """The physical row each window row holds once the plans up to ``step``
        are installed: the current rows, with later plans' slots given back."""
        rows = self.planner.row_of_slot.copy()
        for s, fill_slots, evict_slots, evict_rows in reversed(self.history):
            if s <= step:
                break
            rows[fill_slots] = -1
            rows[evict_slots] = evict_rows
        return rows

    def reset(self) -> None:
        c = self.config
        self.planner = WindowPlanner(c.rows, c.num_sc, c.shard_size, c.w_sc)
        self.pending.clear()
        self.history.clear()

    def write_back(self, values: np.ndarray) -> None:
        rows = self.pending.popleft()
        assert values.shape[0] == rows.size, (values.shape, rows.size)
        self.host[rows] = values


class _Planning:
    """The child's state: the windows of every (stack, local device)."""

    def __init__(self) -> None:
        self.windows: List[_Window] = []
        self.pool: Optional[ThreadPoolExecutor] = None
        self.warned: Dict[int, bool] = {}

    def plan(
        self, step: int, requests: List[np.ndarray], outputs: _Buffer
    ) -> Tuple[
        Layout, int, List[Tuple[int, int, int, int]], Dict[str, float], Optional[int]
    ]:
        """Plan ``step`` and write every window's install inputs and reply into
        ``outputs``; returns their layout and its size, each window's counts and
        install sizes, the timings, and ``outputs``' memfd if it is new."""
        assert self.pool is not None
        windows, pool = self.windows, self.pool
        t0 = time.perf_counter()
        plans = list(pool.map(lambda w, r: w.planner.plan(step, r), windows, requests))
        t1 = time.perf_counter()
        # At most one earlier plan's evicted values are still on device: the
        # previous install's, which this install reads them from.
        assert all(len(w.pending) <= 1 for w in windows)
        prevs = list(
            pool.map(
                lambda w, p: prev_index(
                    p.fill_rows, w.pending[-1] if w.pending else None
                ),
                windows,
                plans,
            )
        )
        caps = self._caps(step, plans, prevs)
        specs = []
        for w, p in zip(windows, plans):
            cap, prev_cap = caps[w.config.group]
            specs += [
                (np.uint32, (packed_size(cap, prev_cap, w.config.width),)),
                (np.int32, p.reply.shape),
            ]
        layout, total = _layout(specs)
        fd = outputs.reserve(total)
        assert outputs.mapping is not None
        # Views only: a buffer that grows later must have no other exports.
        views = _views(outputs.mapping, layout, total)[0]
        prev_counts = [0] * len(windows)

        def fill(i: int, packed: np.ndarray, reply: np.ndarray) -> None:
            w, p = windows[i], plans[i]
            cap, prev_cap = caps[w.config.group]
            staged, fill_slots, evict_slots, prev = pack_views(
                packed, cap, prev_cap, w.config.width
            )
            stage(p, w.host, staged, fill_slots, evict_slots)
            prev_counts[i] = prev_fills(p, prevs[i], fill_slots, prev)
            reply[:] = p.reply
            w.pending.append(p.evict_rows)
            w.history.append((step, p.fill_slots, p.evict_slots, p.evict_rows))

        list(pool.map(fill, range(len(windows)), views[0::2], views[1::2]))
        del views
        counts = [
            (p.fill_slots.size, p.evict_slots.size, *caps[w.config.group])
            for w, p in zip(windows, plans)
        ]
        stats = {
            "server_plan_ms": 1e3 * (t1 - t0),
            "server_stage_ms": 1e3 * (time.perf_counter() - t1),
            "server_prev_fills": float(sum(prev_counts)),
        }
        return layout, total, counts, stats, fd

    def _caps(
        self, step: int, plans: List[Any], prevs: List[np.ndarray]
    ) -> Dict[int, Tuple[int, int]]:
        """Per window group, its install sizes for ``plans``: the configured caps
        unless a window's plan needs more."""
        caps: Dict[int, Tuple[int, int]] = {}
        for w, p, at in zip(self.windows, plans, prevs):
            g = w.config.group
            cap, prev_cap = caps.get(g, (w.config.cap, w.config.prev_cap))
            caps[g] = (
                max(cap, install_cap(p)),
                max(prev_cap, bucket(int((at >= 0).sum()), w.config.prev_cap)),
            )
        for w in self.windows:
            g = w.config.group
            if caps[g] != (w.config.cap, w.config.prev_cap) and not self.warned.get(g):
                self.warned[g] = True
                logger.warning(
                    "[uvm] step %d: install sizes %s for window group %d exceed its "
                    "caps %s (RECIR_UVM_INSTALL_CAP, RECIR_UVM_PREV_CAP); new "
                    "install sizes recompile",
                    step,
                    caps[g],
                    g,
                    (w.config.cap, w.config.prev_cap),
                )
        return caps


def _serve(sock: socket.socket) -> None:  # noqa: C901
    state = _Planning()
    inputs: Optional[mmap.mmap] = None
    outputs: List[_Buffer] = []
    free: List[int] = []
    while True:
        try:
            kind, _buffer, payload, fds = _recv(sock)
        except (EOFError, ConnectionResetError):
            return
        try:
            if kind == _CONFIG:
                # @lint-ignore PYTHONPICKLEISBAD trusted: this trainer and its own child, over a private socketpair
                config, threads = pickle.loads(payload)
                state.windows.append(_Window(config, fds[0]))
                if state.pool is None:
                    state.pool = ThreadPoolExecutor(threads)
                continue
            assert state.pool is not None
            if fds:
                inputs = _map(fds[0])
            # @lint-ignore PYTHONPICKLEISBAD trusted: this trainer and its own child, over a private socketpair
            step, layout, total, n_req, has_written, freed = pickle.loads(payload)
            free.extend(freed)
            arrays = []
            if layout:
                assert inputs is not None
                arrays = _views(inputs, layout, total)[0]
            requests, written = arrays[:n_req], arrays[n_req:]
            t0 = time.perf_counter()
            if has_written:
                list(state.pool.map(_Window.write_back, state.windows, written))
            write_back_ms = 1e3 * (time.perf_counter() - t0)
            if kind == _FLUSH:
                _send(sock, _RESPONSE, b"")
            elif kind == _STATE:
                rows = [w.held_after(step) for w in state.windows]
                # @lint-ignore PYTHONPICKLEISBAD trusted: this trainer and its own child, over a private socketpair
                _send(sock, _RESPONSE, pickle.dumps(rows))
            elif kind == _RESET:
                for w in state.windows:
                    w.reset()
                _send(sock, _RESPONSE, b"")
            else:
                if not free:
                    outputs.append(_Buffer())
                    free.append(len(outputs) - 1)
                index = free.pop()
                layout, total, counts, stats, fd = state.plan(
                    step, requests, outputs[index]
                )
                stats["server_write_back_ms"] = write_back_ms
                # @lint-ignore PYTHONPICKLEISBAD trusted: this trainer and its own child, over a private socketpair
                message = pickle.dumps((layout, total, counts, stats))
                _send(sock, _RESPONSE, message, index, fd)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception:
            _send(sock, _ERROR, traceback.format_exc().encode())
            raise


def child_main() -> None:
    """Serves the trainer on the socket whose descriptor is the first argument."""
    # Exit with the trainer rather than outlive it.
    ctypes.CDLL(None).prctl(_PR_SET_PDEATHSIG, 9, 0, 0, 0)
    cpus = os.environ.get("RECIR_UVM_SERVER_CPUS") or os.environ.get("RECIR_OTHER_CPUS")
    if cpus:
        os.sched_setaffinity(0, cpu_set(cpus))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s uvm-server %(name)s: %(message)s",
        force=True,
    )
    with socket.socket(fileno=int(sys.argv[1])) as sock:
        _serve(sock)


if __name__ == "__main__":
    child_main()
