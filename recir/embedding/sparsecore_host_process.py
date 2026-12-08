# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The SparseCore tables' host inputs, built in a child process.

`SparseCoreRowwiseTables` builds each step's lookup and exchange inputs from the
step's ids with numpy and JTE on threads of the trainer: ~75 ms per step on
64-chip RankFM, much of it in short GIL holds that make the trainer's other
threads wait for the GIL. ``HostInputProcess`` builds them in a child process
instead. The trainer copies the ids into a shared buffer; the child writes every
large output array into one of its shared buffers and sends a pickled skeleton
that refers to them, and the trainer rebuilds the arrays as views of the buffer.
A buffer goes back to the child, with the next request, once the trainer has
dropped every view of it.
"""

from __future__ import annotations

import collections
import ctypes
import importlib
import io
import logging
import mmap
import os
import pickle
import socket
import struct
import subprocess
import sys
import threading
import traceback
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

logger: logging.Logger = logging.getLogger(__name__)

_ALIGN = 64
# Arrays smaller than this travel in the pickle itself.
_MIN_SHARED = 4096
# Payload length, kind, buffer.
_HEADER = struct.Struct("<QbI")
_CONFIG, _REQUEST, _RESPONSE, _ERROR = 0, 1, 2, 3
_PR_SET_PDEATHSIG = 1
# A build takes ~75 ms, so this only has to clear a very slow one. Without it
# a child that wedges blocks the prefetch thread, and then the step, forever.
_REPLY_TIMEOUT_S: float = 300.0


class _ArrayPickler(pickle.Pickler):
    """Pickles every large array as its index in ``arrays``."""

    def __init__(self, file: io.BytesIO) -> None:
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self.arrays: List[np.ndarray] = []

    def persistent_id(self, obj: object) -> Optional[int]:
        if isinstance(obj, np.ndarray) and obj.nbytes >= _MIN_SHARED:
            self.arrays.append(obj)
            return len(self.arrays) - 1
        return None


class _ArrayUnpickler(pickle.Unpickler):
    def __init__(self, file: io.BytesIO, arrays: List[np.ndarray]) -> None:
        super().__init__(file)
        self._arrays = arrays

    def persistent_load(self, pid: int) -> np.ndarray:
        return self._arrays[pid]


class _Buffer:
    """A shared buffer: a memfd and its mapping, grown on demand."""

    def __init__(self) -> None:
        self.fd: Optional[int] = None
        self.mapping: Optional[mmap.mmap] = None

    def reserve(self, size: int) -> Optional[int]:
        """Make room for ``size`` bytes; the new memfd if it had to grow."""
        if self.mapping is not None and len(self.mapping) >= size:
            return None
        self.close()
        size = max(size, 1) * 5 // 4
        fd = os.memfd_create("sparsecore-host-inputs", os.MFD_CLOEXEC)
        os.ftruncate(fd, size)
        self.fd, self.mapping = fd, mmap.mmap(fd, size)
        return fd

    def close(self) -> None:
        if self.mapping is not None:
            self.mapping.close()
        if self.fd is not None:
            os.close(self.fd)
        self.fd = self.mapping = None


def _pack(obj: Any, buffer: _Buffer) -> Tuple[bytes, Optional[int]]:
    """Write ``obj``'s large arrays into ``buffer``; its skeleton, and the
    buffer's memfd if it had to grow."""
    skeleton = io.BytesIO()
    pickler = _ArrayPickler(skeleton)
    pickler.dump(obj)
    layout: List[Tuple[str, Tuple[int, ...], int]] = []
    total = 0
    for array in pickler.arrays:
        layout.append((array.dtype.str, array.shape, total))
        total += -(-array.nbytes // _ALIGN) * _ALIGN
    fd = buffer.reserve(total)
    mapping = buffer.mapping
    assert mapping is not None
    for array, (_dtype, _shape, offset) in zip(pickler.arrays, layout):
        out = np.frombuffer(
            mapping, dtype=array.dtype, count=array.size, offset=offset
        ).reshape(array.shape)
        np.copyto(out, array)
    # @lint-ignore PYTHONPICKLEISBAD trusted: this trainer and its own child, over a private socketpair
    return pickle.dumps((skeleton.getvalue(), layout, total)), fd


def _unpack(payload: bytes, mapping: mmap.mmap) -> Tuple[Any, np.ndarray]:
    """The object, its large arrays views of ``mapping``, and the array they all
    keep alive: it is freed with the last of them."""
    # @lint-ignore PYTHONPICKLEISBAD trusted: this trainer and its own child, over a private socketpair
    skeleton, layout, total = pickle.loads(payload)
    owner = np.frombuffer(mapping, dtype=np.uint8, count=total)
    arrays = []
    for dtype, shape, offset in layout:
        dt = np.dtype(dtype)
        count = int(np.prod(shape, dtype=np.int64))
        arrays.append(
            owner[offset : offset + count * dt.itemsize].view(dt).reshape(shape)
        )
    return _ArrayUnpickler(io.BytesIO(skeleton), arrays).load(), owner


def _send(
    sock: socket.socket,
    kind: int,
    payload: bytes,
    buffer: int = 0,
    fd: Optional[int] = None,
) -> None:
    header = _HEADER.pack(len(payload), kind, buffer)
    if fd is not None:
        socket.send_fds(sock, [header], [fd])
    else:
        sock.sendall(header)
    sock.sendall(payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:])
        if k == 0:
            raise EOFError("the SparseCore host-input process closed the connection")
        got += k
    return bytes(buf)


def _recv(sock: socket.socket) -> Tuple[int, int, bytes, List[int]]:
    head, fds, _flags, _addr = socket.recv_fds(sock, _HEADER.size, 1)
    if not head:
        raise EOFError("the SparseCore host-input process closed the connection")
    head += _recv_exact(sock, _HEADER.size - len(head))
    length, kind, buffer = _HEADER.unpack(head)
    return kind, buffer, _recv_exact(sock, length), list(fds)


def _map(fd: int) -> mmap.mmap:
    try:
        return mmap.mmap(
            fd, os.fstat(fd).st_size, flags=mmap.MAP_SHARED | mmap.MAP_POPULATE
        )
    finally:
        os.close(fd)


class HostInputProcess:
    """Builds `sparsecore_rowwise.host_arrays` in a child process, one call at a
    time; ``build`` may be called from any thread."""

    def __init__(self) -> None:
        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        # The child imports what this process imports: this sys.path, and not the
        # working directory in front of it (-P). It must not claim the TPU.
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
                "recir.embedding.sparsecore_host_child",
                str(child.fileno()),
            ],
            pass_fds=(child.fileno(),),
            env=env,
        )
        child.close()
        parent.settimeout(_REPLY_TIMEOUT_S)
        self._sock: socket.socket = parent
        self._failure: str | None = None
        self._lock = threading.Lock()
        self._configs: set[Any] = set()
        self._ids = _Buffer()
        self._outputs: Dict[int, mmap.mmap] = {}
        # Buffers whose views are all gone, for the child; appended to by
        # finalizers on any thread.
        self._freed: Deque[int] = collections.deque()

    def build(
        self, key: Any, config: Callable[[], Tuple[Any, ...]], host_ids: Dict[str, Any]
    ) -> Tuple[Any, ...]:
        """``host_arrays(host_ids, *args, pool, import_module(jte_module))`` for
        ``config() == (*args, jte_module)``, its large arrays views of a shared
        buffer; ``config`` is called once per ``key``. A timeout closes the
        connection and makes subsequent builds fail with the same error."""
        with self._lock:
            if self._failure is not None:
                raise RuntimeError(self._failure)
            try:
                if key not in self._configs:
                    # @lint-ignore PYTHONPICKLEISBAD trusted: this trainer and its own child, over a private socketpair
                    _send(self._sock, _CONFIG, pickle.dumps((key, config())))
                    self._configs.add(key)
                freed = []
                while self._freed:
                    freed.append(self._freed.popleft())
                message, fd = _pack((key, host_ids, freed), self._ids)
                _send(self._sock, _REQUEST, message, 0, fd)
                kind, buffer, payload, fds = _recv(self._sock)
            except TimeoutError as e:
                status = self._process.poll()
                self._failure = (
                    f"SparseCore host-input process (pid {self._process.pid}) "
                    f"did not answer in {_REPLY_TIMEOUT_S:.0f}s; it is "
                    + ("still running" if status is None else f"gone ({status})")
                )
                self._sock.close()
                self._process.kill()
                self._process.wait()
                raise RuntimeError(self._failure) from e
            if kind == _ERROR:
                raise RuntimeError(
                    f"SparseCore host-input process failed:\n{payload.decode()}"
                )
            if fds:
                self._outputs[buffer] = _map(fds[0])
            result, owner = _unpack(payload, self._outputs[buffer])
        weakref.finalize(owner, self._freed.append, buffer)
        return result

    def close(self) -> None:
        self._sock.close()
        try:
            self._process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()


def _serve(sock: socket.socket, host_arrays: Callable[..., Tuple[Any, ...]]) -> None:
    configs: Dict[Any, Tuple[Any, ...]] = {}
    ids: Optional[mmap.mmap] = None
    outputs: List[_Buffer] = []
    free: List[int] = []
    pool: Optional[ThreadPoolExecutor] = None
    while True:
        try:
            kind, _buffer, payload, fds = _recv(sock)
        except (EOFError, ConnectionResetError):
            return
        try:
            if kind == _CONFIG:
                # @lint-ignore PYTHONPICKLEISBAD trusted: this trainer and its own child, over a private socketpair
                key, config = pickle.loads(payload)
                configs[key] = config
                continue
            if fds:
                ids = _map(fds[0])
            assert ids is not None
            (key, host_ids, freed), _owner = _unpack(payload, ids)
            free.extend(freed)
            *config, jte_module = configs[key]
            if pool is None:
                # Two workers per local device, as in the trainer.
                pool = ThreadPoolExecutor(2 * config[4])
            result = host_arrays(
                host_ids, *config, pool, importlib.import_module(jte_module)
            )
            del host_ids, _owner
            if not free:
                outputs.append(_Buffer())
                free.append(len(outputs) - 1)
            index = free.pop()
            message, fd = _pack(result, outputs[index])
            _send(sock, _RESPONSE, message, index, fd)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception:
            _send(sock, _ERROR, traceback.format_exc().encode())


def child_main(host_arrays: Callable[..., Tuple[Any, ...]]) -> None:
    """The child's entry point (`sparsecore_host_child`): serves the trainer on
    the socket whose descriptor is the first argument."""
    # Exit with the trainer rather than outlive it.
    ctypes.CDLL(None).prctl(_PR_SET_PDEATHSIG, 9, 0, 0, 0)
    cpus = os.environ.get("RECIR_SPARSECORE_HOST_CPUS")
    if cpus:
        wanted = set()
        for part in cpus.split(","):
            low, _, high = part.partition("-")
            wanted.update(range(int(low), int(high or low) + 1))
        os.sched_setaffinity(0, wanted)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s sparsecore-host %(name)s: %(message)s",
        force=True,
    )
    with socket.socket(fileno=int(sys.argv[1])) as sock:
        _serve(sock, host_arrays)
