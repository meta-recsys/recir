# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Host-memory SparseCore tables with a planned HBM window per owner device.

Each owner device keeps its rows of a stack in host memory (FP16, two per
uint32) and, in HBM, a window of ``num_sc * w_sc`` rows in JTE's layout: shard
``c`` of the device owns window rows ``[c * w_sc, (c + 1) * w_sc)``. Before a
step, the owner's host learns every row any device requests from it (the
exchange's ``send_rows``, all-to-all'd), keeps the rows already resident, gives
the others the least recently used slots of their shard, gathers them from host
memory, and records which rows those slots held so that their values (updated on
device) are written back first. Requesters then look rows up by slot.

`WindowPlanner` plans one owner device's window; `stage` and `prev_fills` write
its install inputs, which `install_program` applies on device.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.layout import Format
from recir.ops.pallas.embeddings.sc_rows import gather_rows, scatter_rows


@dataclass(frozen=True)
class WindowPlan:
    """One step's residency changes for one owner device and stack."""

    step: int
    # [world * cap] int32: the shard-local slot of each request, -1 where none.
    reply: np.ndarray
    # Window rows (shard * w_sc + slot) to fill, and the physical rows they get.
    fill_slots: np.ndarray
    fill_rows: np.ndarray
    # Window rows whose physical rows leave the window; written back first.
    evict_slots: np.ndarray
    evict_rows: np.ndarray


class WindowPlanner:
    """Which of one owner device's rows of one stack the HBM window holds.

    ``rows``: the device's physical rows, ``shard * shard_size + local``.
    """

    def __init__(self, rows: int, num_sc: int, shard_size: int, w_sc: int) -> None:
        if num_sc * shard_size < rows:
            raise ValueError(f"{rows} rows do not fit {num_sc} shards of {shard_size}")
        self.num_sc, self.shard_size, self.w_sc = num_sc, shard_size, w_sc
        self.slot_of_row = np.full(rows, -1, np.int32)
        self.row_of_slot = np.full(num_sc * w_sc, -1, np.int32)
        self.last_use = np.full(num_sc * w_sc, -1, np.int32)
        # Per row, the index of one of its requests in the current plan.
        self._claim = np.zeros(rows, np.int32)

    def plan(self, step: int, requests: np.ndarray) -> WindowPlan:
        """``requests``: [world * cap] physical rows any device wants at ``step``
        (repeats across senders), -1 for none. Steps must increase."""
        valid = requests >= 0
        rows = requests[valid]
        held = self.slot_of_row[rows]
        hit = held >= 0
        self.last_use[held[hit]] = step
        # Unique by claims rather than np.unique's hashing (half the plan):
        # exactly one request of each row reads back its own index.
        wanted = rows[~hit]
        index = np.arange(wanted.size, dtype=np.int32)
        self._claim[wanted] = index
        missing = np.sort(wanted[self._claim[wanted] == index])
        bounds = np.searchsorted(
            missing, np.arange(1, self.num_sc, dtype=np.int64) * self.shard_size
        )
        # Every shard's slots are picked and checked before any changes, so a
        # refused step leaves the planner as it was.
        picks = []
        for shard, new in enumerate(np.split(missing, bounds)):
            if new.size == 0:
                continue
            lo = shard * self.w_sc
            ages = self.last_use[lo : lo + self.w_sc]
            if new.size > self.w_sc:
                raise RuntimeError(
                    f"[uvm] step {step} needs {new.size} rows of shard {shard}, "
                    f"more than its window's {self.w_sc}; raise RECIR_UVM_WINDOW_ROWS"
                )
            pick = (
                np.argpartition(ages, new.size - 1)[: new.size]
                if new.size < self.w_sc
                else np.arange(self.w_sc)
            )
            if ages[pick].max() >= step:
                raise RuntimeError(
                    f"[uvm] step {step} uses more rows of shard {shard} than its "
                    f"window's {self.w_sc}; raise RECIR_UVM_WINDOW_ROWS"
                )
            picks.append((new, (lo + pick).astype(np.int32)))
        fill_slots, fill_rows, evict_slots, evict_rows = [], [], [], []
        for new, slots in picks:
            old = self.row_of_slot[slots]
            occupied = old >= 0
            self.slot_of_row[old[occupied]] = -1
            evict_slots.append(slots[occupied])
            evict_rows.append(old[occupied])
            self.slot_of_row[new] = slots
            self.row_of_slot[slots] = new
            self.last_use[slots] = step
            fill_slots.append(slots)
            fill_rows.append(new.astype(np.int32))
        # Held rows keep their slots: they were used at this step, so none
        # of them is evicted.
        held[~hit] = self.slot_of_row[wanted]
        reply = np.full(requests.shape, -1, np.int32)
        reply[valid] = held - (rows // self.shard_size) * self.w_sc

        def cat(parts: List[np.ndarray]) -> np.ndarray:
            return np.concatenate(parts) if parts else np.zeros((0,), np.int32)

        fill_slots, fill_rows = cat(fill_slots), cat(fill_rows)
        # By slot: the install scatters into sorted, unique window rows.
        order = np.argsort(fill_slots)
        return WindowPlan(
            step=step,
            reply=reply,
            fill_slots=fill_slots[order],
            fill_rows=fill_rows[order],
            evict_slots=cat(evict_slots),
            evict_rows=cat(evict_rows),
        )


def pack_fp16(x: jax.Array) -> jax.Array:
    """[n, d] float (FP16 values) -> [n, d // 2] uint32, element 2j in the low half."""
    h = x.astype(jnp.float16).reshape(x.shape[0], x.shape[1] // 2, 2)
    return jax.lax.bitcast_convert_type(h, jnp.uint32)


def unpack_fp16(x: jax.Array) -> jax.Array:
    """`pack_fp16`'s inverse, as float32."""
    h = jax.lax.bitcast_convert_type(x, jnp.float16)
    return h.reshape(x.shape[0], x.shape[1] * 2).astype(jnp.float32)


def to_host_fp16(
    shard: jax.Array,
    out: Optional[np.ndarray] = None,
    chunk: int = 1 << 20,
    ahead: int = 4,
) -> np.ndarray:
    """One device's f32 [rows, dim] table shard as packed FP16 host rows
    [rows, dim // 2] uint32 (into ``out`` if given), in ``chunk``-row transfers
    with ``ahead`` in flight (one multi-GB transfer runs at ~0.1 GB/s)."""
    rows, dim = shard.shape
    host = np.empty((rows, dim // 2), np.uint32) if out is None else out
    pack = _pack_rows(chunk)
    pending = []
    for start in range(0, rows, chunk):
        n = min(chunk, rows - start)
        y = pack(shard, start) if n == chunk else pack_fp16(shard[start:])
        y.copy_to_host_async()
        pending.append((start, n, y))
        if len(pending) > ahead:
            s, k, y = pending.pop(0)
            host[s : s + k] = np.asarray(y)
    for s, k, y in pending:
        host[s : s + k] = np.asarray(y)
    return host


@functools.lru_cache(maxsize=None)
def _pack_rows(chunk: int) -> Any:
    return jax.jit(lambda a, s: pack_fp16(jax.lax.dynamic_slice_in_dim(a, s, chunk)))


def bucket(n: int, smallest: int = 8192) -> int:
    """``n`` rounded up to a power of two, at least ``smallest``: few distinct
    shapes, as each is compiled once per device."""
    return max(smallest, 1 << max(0, n - 1).bit_length())


def packed_size(cap: int, prev_cap: int, width: int) -> int:
    """The uint32 words of one device's packed install inputs (`pack_views`)."""
    return cap * width + 2 * cap + 2 * prev_cap


def pack_views(
    packed: np.ndarray, cap: int, prev_cap: int, width: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Views of one device's install inputs in ``packed`` (`packed_size` uint32
    words), back to back: the staged rows [cap, width] uint32, the fill and evict
    slots [cap] int32 (`stage`) and the fills from the previous install's evicted
    rows [2, prev cap] int32 (`prev_fills`). One 1-D transfer moves them all, which
    the host does not retile; `unpack_inputs` takes them apart on device."""
    n = cap * width
    return (
        packed[:n].reshape(cap, width),
        packed[n : n + cap].view(np.int32),
        packed[n + cap : n + 2 * cap].view(np.int32),
        packed[n + 2 * cap : n + 2 * cap + 2 * prev_cap]
        .view(np.int32)
        .reshape(2, prev_cap),
    )


def unpack_inputs(
    packed: jax.Array, cap: int, prev_cap: int, width: int
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """`pack_views` on device."""

    def i32(x: jax.Array) -> jax.Array:
        return jax.lax.bitcast_convert_type(x, jnp.int32)

    n = cap * width
    return (
        packed[:n].reshape(cap, width),
        i32(packed[n : n + cap]),
        i32(packed[n + cap : n + 2 * cap]),
        i32(packed[n + 2 * cap : n + 2 * cap + 2 * prev_cap]).reshape(2, prev_cap),
    )


def _install(
    window: jax.Array,
    staged: jax.Array,
    fill_slots: jax.Array,
    evict_slots: jax.Array,
    prev: jax.Array,
    prev_out: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    """Read the evicted window rows (packed FP16) and write the staged rows into
    their slots, on SparseCore (the window is in its linear layout); slots of -1
    are padding. ``prev`` [2, n]: fills whose values have not been written back to
    host memory yet, as rows of the previous install's evicted rows ``prev_out``
    and their slots (`prev_fills`); their slots in ``fill_slots`` are -1."""
    out = pack_fp16(gather_rows(window, evict_slots))
    new = scatter_rows(window, fill_slots, unpack_fp16(staged))
    rows = jnp.take(prev_out, jnp.maximum(prev[0], 0), axis=0)
    new = scatter_rows(new, prev[1], unpack_fp16(rows))
    return new, out


@functools.lru_cache(maxsize=None)
def install_program(
    mesh: jax.sharding.Mesh,
    axis: str,
    stacks: Tuple[str, ...],
    layouts: Tuple[Any, ...],
    shapes: Tuple[Tuple[int, int, int], ...],
) -> Any:
    """`_install` on every device of ``mesh`` (one host's devices), for dicts of
    ``stacks``: one program for all of them. Takes (windows, packed install inputs
    (`pack_views`), the previous install's evicted rows) and returns (windows,
    evicted rows); evicted rows are 1-D packed FP16 rows, so neither transfer is
    retiled on the host. ``shapes``: (cap, prev cap, width) per stack. Each window
    keeps its stack's layout (``layouts``)."""
    batch = jax.sharding.PartitionSpec(axis)
    sharding = jax.sharding.NamedSharding(mesh, batch)
    by_stack = dict(zip(stacks, shapes))

    def body(windows: Any, inputs: Any, prev_out: Any) -> Tuple[Any, Any]:
        new, out = {}, {}
        for s in windows:
            cap, prev_cap, width = by_stack[s]
            staged, fill_slots, evict_slots, prev = unpack_inputs(
                inputs[s], cap, prev_cap, width
            )
            new[s], out[s] = _install(
                windows[s],
                staged,
                fill_slots,
                evict_slots,
                prev,
                prev_out[s].reshape(-1, width),
            )
            out[s] = out[s].reshape(-1)
        return new, out

    return jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=batch, out_specs=batch, check_vma=False
        ),
        donate_argnums=(0,),
        out_shardings=(
            {s: Format(layout, sharding) for s, layout in zip(stacks, layouts)},
            None,
        ),
    )


def install_cap(plan: WindowPlan) -> int:
    """The staging bucket of ``plan``'s install: fills and evictions share one."""
    return bucket(max(plan.fill_slots.size, plan.evict_slots.size))


def stage(
    plan: WindowPlan,
    host: np.ndarray,
    staged: np.ndarray,
    fill: np.ndarray,
    evict: np.ndarray,
) -> None:
    """Fill one device's install inputs, arrays of `install_cap` rows: the staged
    rows from ``host`` (packed FP16 rows) and the fill and evict slots, -1 past the
    counts."""
    n_fill, n_evict = plan.fill_slots.size, plan.evict_slots.size
    np.take(host, plan.fill_rows, axis=0, out=staged[:n_fill])
    fill[:n_fill] = plan.fill_slots
    fill[n_fill:] = -1
    evict[:n_evict] = plan.evict_slots
    evict[n_evict:] = -1


def prev_fills(
    plan: WindowPlan, at: np.ndarray, fill: np.ndarray, prev: np.ndarray
) -> int:
    """Move ``plan``'s fills of rows the previous install evicted (``at``, their
    `prev_index`) from ``fill`` (their slots become -1) to ``prev`` [2, n]: their
    rows in the previous install's evicted rows and their slots, -1 past the
    count, which it returns."""
    k = np.flatnonzero(at >= 0)
    assert k.size <= prev.shape[1], (k.size, prev.shape)
    fill[k] = -1
    prev[0, : k.size] = at[k]
    prev[1, : k.size] = plan.fill_slots[k]
    prev[:, k.size :] = -1
    return int(k.size)


def prev_index(rows: np.ndarray, evicted: Optional[np.ndarray]) -> np.ndarray:
    """Per row of ``rows``, its position in ``evicted`` (the rows an install whose
    values are not back in host memory yet dropped), or -1."""
    if evicted is None or evicted.size == 0 or rows.size == 0:
        return np.full(rows.shape, -1, np.int32)
    order = np.argsort(evicted, kind="stable")
    keys = evicted[order]
    at = np.minimum(np.searchsorted(keys, rows), keys.size - 1)
    return np.where(keys[at] == rows, order[at], -1).astype(np.int32)


def device_order(arr: jax.Array, devices: Sequence[jax.Device]) -> List[jax.Array]:
    """``arr``'s addressable shards as single-device arrays, in ``devices`` order."""
    by_device = {s.device: s.data for s in arr.addressable_shards}
    return [by_device[d] for d in devices]
