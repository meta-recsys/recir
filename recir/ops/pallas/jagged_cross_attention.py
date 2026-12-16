# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Flash cross attention on packed (jagged) rows for TPU (Pallas).

The softmax heads of hammer's ``pytorch_hstu_cross_mha``, without the dense
``[B, H, Lq, Lkv]`` scores. For sequence ``b``, head ``h`` and query row ``i``,
with ``s_j = alpha * q_i . k_j``:

* ``m = max(s_j for j < kv_len)``, starting at ``-inf``: the reference sets the
  padded kv slots to ``-inf`` before its amax, so only real scores count;
* ``p_j = exp(s_j - m) / (sum_{j < kv_len} exp(s_j - m) + 1e-6)``;
* ``out_i = sum_j p_j v_j``.

A sequence with no kv rows gives zero output and lse 0.

Layout: q, out and dq are ``[q_rows, H, D]``; k, v, dk and dv ``[kv_rows,
Hkv, D]``; lse ``[q_rows, H, 128]`` (f32, lane-replicated).
Sequence ``b`` is q rows ``q_offsets[b] ..`` and kv rows ``kv_offsets[b] ..``,
truncated to ``max_q_len`` / ``max_kv_len``. With both offsets starting at 0,
every output row that is not a sequence's is zero.

One program walks the (sequence, kv tile) steps in order through
``packed_rows.window_pipeline``. Rows are stage rows: a sequence's stage
starts at the 8-row group holding its first row, so every VMEM slice is
aligned. A sequence's q-side rows are one window; its kv tile ``t`` is stage
rows ``[t * BLOCK_K, (t + 1) * BLOCK_K)``. Stage rows outside the sequence are
masked where they are loaded, never in place: the pipeline may hand the same
stage to the next step. The 8-row group a sequence ends in, which the next
sequence starts in, is handed to the next sequence through a carry and written
there.

Arithmetic is f32 with every matmul at ``Precision.HIGHEST``, more exact than
the reference's default (bf16-pass) einsums: the backward's
``ds = p * (dp - delta)``, with ``delta = sum(do * out)``, cancels to ~1e-6
for a one-row kv sequence, which a bf16-pass ``dp`` would not resolve.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from recir.ops.pallas.packed_rows import (
    ALIGNMENT_ROWS,
    in_32bit_index_mode,
    pipeline_flags,
    round_up_bits,
    tile_rows,
    window_pipeline,
)

BLOCK_Q = 128
BLOCK_K = 512
LANES = 128
_EPS = 1e-6
_TRANS_B = (((1,), (1,)), ((), ()))
_PRECISION = lax.Precision.HIGHEST
_STAGES = 2
_ZERO_ROWS = 256
_VMEM_LIMIT = 56 * 1024 * 1024
# A step's code is ``sequence << _TILE_BITS | kv tile``.
_TILE_BITS = 16


def _i32(x: int) -> Any:
    return jnp.int32(x)


def _lanes(x: Any, width: int) -> Any:
    """``[rows, 128]`` lane-replicated statistics, widened to ``width`` lanes."""
    return x if width == LANES else jnp.broadcast_to(x[:, :1], (x.shape[0], width))


def _dot(a: Any, b: Any) -> Any:
    return lax.dot(a, b, precision=_PRECISION, preferred_element_type=jnp.float32)


def _dot_t(a: Any, b: Any) -> Any:
    return lax.dot_general(
        a, b, _TRANS_B, precision=_PRECISION, preferred_element_type=jnp.float32
    )


def _q_stage_rows(max_q_len: int) -> int:
    """VMEM rows of a sequence's q-side stage: its q blocks from the 8-row group
    holding its first row."""
    return pl.cdiv(max_q_len + ALIGNMENT_ROWS - 1, BLOCK_Q) * BLOCK_Q


def _check(q: Any, k: Any, v: Any) -> None:
    if q.ndim != 3 or k.ndim != 3 or k.shape != v.shape or q.shape[2] != k.shape[2]:
        raise ValueError(f"unsupported shapes q {q.shape} k {k.shape} v {v.shape}")
    if q.shape[2] % LANES or not k.shape[1] or q.shape[1] % k.shape[1]:
        raise ValueError(f"unsupported heads q {q.shape} k {k.shape}")


def _flat(x: Any) -> Any:
    """``[rows, H, D]`` as the kernels' ``[rows, H * D]``."""
    return x.reshape(x.shape[0], x.shape[1] * x.shape[2])


def _region(starts: Any, ends: Any, length: Any, total: Any) -> tuple[Any, ...]:
    """Per sequence, for its packed rows ``[starts, starts + length)`` (and its
    owned rows up to ``ends``): the stage prefix and real end (stage rows),
    whether the next sequence starts in the group it ends in (that group is
    then the next one's to write), and the rows ``[gap_start, gap_stop)`` of
    whole groups it owns past its real end (truncation), which it zeroes. The
    last sequence with rows (``ends == total``) writes its end group; the rows
    after it are the tail."""
    prefix = jnp.bitwise_and(starts, _i32(ALIGNMENT_ROWS - 1))
    end = prefix + length
    real_end = starts + length
    last = ends == total
    # A region ending on a group boundary has no rows in the next one's group.
    shared = (
        (real_end % ALIGNMENT_ROWS != 0)
        & (real_end - real_end % ALIGNMENT_ROWS == ends - ends % ALIGNMENT_ROWS)
        & ~last
    )
    gap_start = round_up_bits(real_end)
    gap_stop = jnp.where(shared | last, gap_start, ends - ends % ALIGNMENT_ROWS)
    gap_stop = jnp.maximum(gap_stop, gap_start)
    return prefix, end, shared, gap_start, gap_stop


def _out_rows(end: Any, shared: Any, length: Any) -> Any:
    """Rows a region's output window writes: its groups before the group it
    ends in, and that group too unless the next region writes it."""
    rows = jnp.where(shared, end - end % ALIGNMENT_ROWS, round_up_bits(end))
    return jnp.where(length > 0, rows, _i32(0))


# Each pass's DMA windows, inputs then outputs in its kernel's operand order:
# the schedule fields holding a window's start and rows, and the key whose
# change starts a new window.
_FORWARD_WINDOWS = (
    (
        ("q_window_start", "q_window_rows", "sequence"),
        ("kv_window_start", "kv_window_rows", "step"),
    ),
    (("q_window_start", "q_out_rows", "sequence"),),
)
_BACKWARD_WINDOWS = (
    _FORWARD_WINDOWS[0],
    (
        ("kv_window_start", "kv_out_rows", "step"),
        ("q_window_start", "q_out_rows", "sequence"),
    ),
)


def _schedule(
    q_offsets: Any,
    kv_offsets: Any,
    *,
    max_q_len: int,
    max_kv_len: int,
    q_buffer_rows: int,
    kv_buffer_rows: int,
    backward: bool,
) -> dict[str, Any]:
    """The scalar-prefetch operands by name: per sequence, per step and per
    call. The forward steps through each sequence with queries,
    at least one step each; the backward also through each sequence with kv
    rows, which writes their dk/dv."""
    i32 = jnp.int32
    q_offsets = jnp.asarray(q_offsets).astype(i32)
    kv_offsets = jnp.asarray(kv_offsets).astype(i32)
    num = q_offsets.shape[0] - 1
    if num > 1 << (31 - _TILE_BITS):
        raise ValueError(f"{num=} sequences overflow the int32 step code")
    q_start, kv_start = q_offsets[:-1], kv_offsets[:-1]
    q_len = jnp.minimum(q_offsets[1:] - q_start, _i32(max_q_len))
    kv_len = jnp.minimum(kv_offsets[1:] - kv_start, _i32(max_kv_len))
    q_prefix, q_end, q_shared, q_gap_start, q_gap_stop = _region(
        q_start, q_offsets[1:], q_len, q_offsets[num]
    )
    kv_prefix, kv_end, kv_shared, kv_gap_start, kv_gap_stop = _region(
        kv_start, kv_offsets[1:], kv_len, kv_offsets[num]
    )
    tiles = jnp.where(kv_len > 0, (kv_end + _i32(BLOCK_K - 1)) // _i32(BLOCK_K), 0)
    has_q = (q_len > 0).astype(i32)
    count = (
        jnp.maximum(tiles, has_q)
        if backward
        else jnp.where(has_q > 0, jnp.maximum(tiles, 1), 0)
    ).astype(i32)

    max_steps = kv_buffer_rows // BLOCK_K + 2 * num
    step = jnp.arange(max_steps, dtype=i32)
    step_seq = jnp.repeat(
        jnp.arange(num, dtype=i32), count, total_repeat_length=max_steps
    )
    step_tile = step - (jnp.cumsum(count) - count)[step_seq]
    num_steps = jnp.sum(count).astype(i32).reshape(1)
    valid = step < num_steps[0]

    q_tile_rows, kv_tile_rows = tile_rows(q_buffer_rows), tile_rows(kv_buffer_rows)
    q_base = q_start - q_prefix
    q_in_start = jnp.minimum(q_base, _i32(q_tile_rows - ALIGNMENT_ROWS))
    q_in_rows = jnp.minimum(
        jnp.maximum(round_up_bits(q_end), _i32(ALIGNMENT_ROWS)),
        _i32(q_tile_rows) - q_in_start,
    )

    seq = step_seq
    tile_first = step_tile * _i32(BLOCK_K)
    kv_tile_start = jnp.minimum(
        kv_start[seq] - kv_prefix[seq] + tile_first,
        _i32(kv_tile_rows - ALIGNMENT_ROWS),
    )
    tile_end = kv_end[seq] - tile_first
    kv_in_rows = jnp.minimum(
        jnp.clip(round_up_bits(tile_end), ALIGNMENT_ROWS, BLOCK_K),
        _i32(kv_tile_rows) - kv_tile_start,
    )

    def per_step(x: Any) -> Any:
        return jnp.where(valid, x, 0).astype(i32)

    def tail(base: Any, end: Any, length: Any) -> Any:
        """The first row after the last sequence with rows (0 with none)."""
        rows = jnp.where(length > 0, base + round_up_bits(end), 0)
        return jnp.max(rows, initial=0).astype(i32).reshape(1)

    windows = {
        "q_window_start": per_step(q_in_start[seq]),
        "q_window_rows": per_step(q_in_rows[seq]),
        "q_out_rows": per_step(_out_rows(q_end, q_shared, q_len)[seq]),
        "kv_window_start": per_step(kv_tile_start),
        "kv_window_rows": per_step(kv_in_rows),
    }
    backward_fields: dict[str, Any] = {}
    if backward:
        kv_out_rows = jnp.where(
            step_tile == tiles[seq] - 1,
            _out_rows(tile_end, kv_shared[seq], kv_len[seq]),
            jnp.where(step_tile < tiles[seq], _i32(BLOCK_K), _i32(0)),
        )
        windows["kv_out_rows"] = per_step(kv_out_rows)
        backward_fields = {
            "kv_shared": kv_shared,
            "kv_gap_start": kv_gap_start,
            "kv_gap_stop": kv_gap_stop,
            "kv_tail": tail(kv_start - kv_prefix, kv_end, kv_len),
        }
    by_name = {**windows, "sequence": per_step(seq), "step": step}

    def window_fields(spec: tuple[tuple[str, ...], ...]) -> tuple[Any, ...]:
        return tuple(tuple(by_name[name] for name in window) for window in spec)

    inputs, outputs = _BACKWARD_WINDOWS if backward else _FORWARD_WINDOWS
    flags = pipeline_flags(
        window_fields(inputs), window_fields(outputs), num_steps, _STAGES
    )

    fields = {
        "q_prefix": q_prefix,
        "q_end": q_end,
        "q_shared": q_shared,
        "q_gap_start": q_gap_start,
        "q_gap_stop": q_gap_stop,
        "kv_prefix": kv_prefix,
        "kv_end": kv_end,
        "tiles": tiles,
        "count": count,
        "code": per_step(jnp.left_shift(seq, _TILE_BITS) | step_tile),
        **windows,
        "flags": flags,
        "num_steps": num_steps,
        "q_tail": tail(q_base, q_end, q_len),
        **backward_fields,
    }
    return {name: x.astype(i32) for name, x in fields.items()}


def _sequence_and_tile(code_ref: Any, step: Any) -> tuple[Any, Any]:
    """(sequence, kv tile) of the pipeline's ``step``-th step."""
    code = code_ref[step]
    return (
        jnp.right_shift(code, _TILE_BITS),
        jnp.bitwise_and(code, _i32((1 << _TILE_BITS) - 1)),
    )


def _windows(
    spec: tuple[tuple[str, ...], ...], sc: dict[str, Any], operands: tuple[Any, ...]
) -> tuple[Any, ...]:
    """``window_pipeline``'s windows: per ``spec`` window, its start and rows
    refs with its operands."""
    return tuple(
        (sc[start], sc[rows], window_operands)
        for (start, rows, _), window_operands in zip(spec, operands, strict=True)
    )


def _zero_rows(targets: tuple[Any, ...], start: Any, stop: Any) -> None:
    """DMA zeros over rows ``[start, stop)`` (8-row aligned) of each ``(hbm
    ref, zeroed VMEM ref, DMA semaphore)`` target."""
    for hbm_ref, zeros_ref, semaphore in targets:
        block = zeros_ref.shape[0]

        def _copy(
            i: Any,
            hbm_ref=hbm_ref,
            zeros_ref=zeros_ref,
            semaphore=semaphore,
            block=block,
        ):
            first = start + i * _i32(block)
            size = pl.multiple_of(
                jnp.minimum(_i32(block), stop - first), ALIGNMENT_ROWS
            )
            return pltpu.make_async_copy(
                zeros_ref.at[pl.ds(0, size)],
                hbm_ref.at[pl.ds(pl.multiple_of(first, ALIGNMENT_ROWS), size)],
                semaphore,
            )

        count = (jnp.maximum(stop - start, 0) + _i32(block - 1)) // _i32(block)
        lax.fori_loop(_i32(0), count, lambda i, c: (_copy(i).start(), c)[1], 0)
        lax.fori_loop(_i32(0), count, lambda i, c: (_copy(i).wait(), c)[1], 0)


def _take_carry(pairs: tuple[Any, ...], prefix: Any) -> None:
    """An output stage's rows before ``prefix`` (the previous sequence's) come
    from the (f32) carry."""
    row = lax.broadcasted_iota(jnp.int32, (ALIGNMENT_ROWS, 1), 0)
    for tile_ref, carry_ref in pairs:
        tile_ref[:ALIGNMENT_ROWS] = jnp.where(
            row < prefix,
            carry_ref[...].astype(tile_ref.dtype),
            tile_ref[:ALIGNMENT_ROWS],
        )


def _group_rows(tile_ref: Any, group: Any) -> Any:
    """The 8 rows from ``group`` (a multiple of 8) of ``tile_ref``, as f32. A
    16-bit stage packs 16 rows per tile, and Mosaic loads it only from a
    multiple of 16."""
    packing = max(4 // jnp.dtype(tile_ref.dtype).itemsize, 1)
    if packing == 1:
        return tile_ref[pl.ds(group, ALIGNMENT_ROWS)].astype(jnp.float32)
    rows = ALIGNMENT_ROWS * packing
    base = pl.multiple_of(group - group % rows, rows)
    chunk = tile_ref[pl.ds(base, rows)].astype(jnp.float32)
    half = (group - base) // ALIGNMENT_ROWS
    picked = chunk[:ALIGNMENT_ROWS]
    for i in range(1, packing):
        picked = jnp.where(
            half == i, chunk[i * ALIGNMENT_ROWS : (i + 1) * ALIGNMENT_ROWS], picked
        )
    return picked


def _give_carry(pairs: tuple[Any, ...], end: Any, shared: Any) -> None:
    """The group holding stage row ``end`` (exclusive) becomes the carry when
    the next sequence starts in it (``shared``); otherwise the carry is zeros,
    rows of no sequence."""
    group = pl.multiple_of(end - end % ALIGNMENT_ROWS, ALIGNMENT_ROWS)
    for tile_ref, carry_ref in pairs:

        @pl.when(shared)
        def _keep(tile_ref=tile_ref, carry_ref=carry_ref) -> None:
            carry_ref[...] = _group_rows(tile_ref, group)

        @pl.when(~shared)
        def _clear(carry_ref=carry_ref) -> None:
            carry_ref[...] = jnp.zeros(carry_ref.shape, carry_ref.dtype)


def _rows_in(first: Any, start: Any, end: Any, shape: Any, axis: int) -> Any:
    """Whether stage row ``first + i`` (along ``axis``) is in ``[start, end)``."""
    row = first + lax.broadcasted_iota(jnp.int32, shape, axis)
    return (row >= start) & (row < end)


def _masked_kv(ref: Any, cols: slice, row_ok: Any) -> Any:
    x = ref[:, cols].astype(jnp.float32)
    return x if row_ok is None else jnp.where(row_ok, x, jnp.float32(0))


def _init_zeros(*refs: Any) -> None:
    for ref in refs:
        ref[...] = jnp.zeros(ref.shape, ref.dtype)


def _forward_kernel(  # noqa: C901
    sc: dict[str, Any],
    *refs: Any,
    alpha: float,
    num_heads: int,
    group: int,
    head_dim: int,
) -> None:
    """The online softmax over each sequence's kv tiles, in order. A sequence's
    q, output, lse and softmax state stay resident across its steps; each step
    loops over the sequence's real q blocks, so each (sequence, q block) meets
    its kv tiles in ascending order."""
    (
        q_hbm,
        k_hbm,
        v_hbm,
        out_hbm,
        lse_hbm,
        m_scratch,
        l_scratch,
        acc_scratch,
        out_carry,
        lse_carry,
        out_zeros,
        lse_zeros,
        zero_semaphores,
        q_buffers,
        k_buffers,
        v_buffers,
        out_buffers,
        lse_buffers,
        q_semaphores,
        k_semaphores,
        v_semaphores,
        out_semaphores,
        lse_semaphores,
    ) = refs
    Lq = q_buffers.shape[1]
    bq, bk = _i32(BLOCK_Q), _i32(BLOCK_K)
    zero_targets = (
        (out_hbm, out_zeros, zero_semaphores.at[0]),
        (lse_hbm, lse_zeros, zero_semaphores.at[1]),
    )
    _init_zeros(out_zeros, lse_zeros, out_carry, lse_carry)
    _zero_rows(zero_targets, sc["q_tail"][0], _i32(tile_rows(out_hbm.shape[0])))

    def step_body(step: Any, inputs: Any, outputs: Any) -> None:
        (q_ref,), (k_ref, v_ref) = inputs
        ((o_ref, lse_ref),) = outputs
        b, t = _sequence_and_tile(sc["code"], step)
        q_end, kv_prefix, kv_end = sc["q_end"][b], sc["kv_prefix"][b], sc["kv_end"][b]
        kv_first = t * bk

        @pl.when(t == 0)
        def _init() -> None:
            m_scratch[...] = jnp.broadcast_to(jnp.float32(-jnp.inf), m_scratch.shape)
            l_scratch[...] = jnp.zeros(l_scratch.shape, jnp.float32)
            acc_scratch[...] = jnp.zeros(acc_scratch.shape, jnp.float32)

        def body(mask_rows: bool) -> None:
            # The score select stays on tiles inside the sequence: without it
            # XLA:CPU fuses the alpha multiply into the max subtraction (one FMA).
            kv_valid = _rows_in(kv_first, kv_prefix, kv_end, (BLOCK_Q, BLOCK_K), 1)
            row_ok = None
            if mask_rows:
                row_ok = _rows_in(kv_first, kv_prefix, kv_end, (BLOCK_K, head_dim), 0)

            def q_block(qi: Any, carry: Any) -> Any:
                rows = pl.ds(pl.multiple_of(qi * bq, BLOCK_Q), BLOCK_Q)
                for h in range(num_heads):
                    kv_cols = slice(
                        (h // group) * head_dim, (h // group + 1) * head_dim
                    )
                    q_cols = slice(h * head_dim, (h + 1) * head_dim)
                    q = q_ref[rows, q_cols].astype(jnp.float32)
                    k = _masked_kv(k_ref, kv_cols, row_ok)
                    v = _masked_kv(v_ref, kv_cols, row_ok)
                    s = jnp.where(
                        kv_valid,
                        _dot_t(q, k) * jnp.float32(alpha),
                        jnp.float32(-jnp.inf),
                    )
                    m_prev = m_scratch[h, rows, :]
                    # Each row has a real column here, so m_next is finite.
                    m_next = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
                    correction = jnp.exp(m_prev - m_next)
                    p = jnp.exp(s - _lanes(m_next, BLOCK_K))
                    l_scratch[h, rows, :] = correction * l_scratch[
                        h, rows, :
                    ] + jnp.sum(p, axis=1, keepdims=True)
                    m_scratch[h, rows, :] = m_next
                    acc_scratch[h, rows, :] = acc_scratch[h, rows, :] * _lanes(
                        correction, head_dim
                    ) + _dot(p, v)
                return carry

            num_real = jnp.minimum((q_end + bq - _i32(1)) // bq, _i32(Lq // BLOCK_Q))
            lax.fori_loop(_i32(0), num_real, q_block, _i32(0))

        run = t < sc["tiles"][b]
        inside = (kv_first >= kv_prefix) & (kv_first + bk <= kv_end)
        pl.when(run & inside)(lambda: body(False))
        pl.when(run & ~inside)(lambda: body(True))

        @pl.when(t == sc["count"][b] - 1)
        def _write() -> None:
            q_real = lax.broadcasted_iota(jnp.int32, (Lq, LANES), 0) < q_end
            out_real = lax.broadcasted_iota(jnp.int32, (Lq, head_dim), 0) < q_end
            # With no kv rows, m is still -inf: the lse of those rows is 0.
            lse_real = q_real & (kv_end > kv_prefix)
            for h in range(num_heads):
                denominator = l_scratch[h] + jnp.float32(_EPS)
                out = acc_scratch[h] / _lanes(denominator, head_dim)
                o_ref[:, h * head_dim : (h + 1) * head_dim] = jnp.where(
                    out_real, out, jnp.float32(0)
                ).astype(o_ref.dtype)
                lse = m_scratch[h] + jnp.log(denominator)
                lse_ref[:, h * LANES : (h + 1) * LANES] = jnp.where(
                    lse_real, lse, jnp.float32(0)
                )
            pairs = ((o_ref, out_carry), (lse_ref, lse_carry))
            _take_carry(pairs, sc["q_prefix"][b])
            _give_carry(pairs, q_end, sc["q_shared"][b] != 0)
            _zero_rows(zero_targets, sc["q_gap_start"][b], sc["q_gap_stop"][b])

    inputs, outputs = _FORWARD_WINDOWS
    window_pipeline(
        step_body,
        sc["num_steps"][0],
        sc["flags"],
        _windows(
            inputs,
            sc,
            (
                ((q_hbm, q_buffers, q_semaphores),),
                ((k_hbm, k_buffers, k_semaphores), (v_hbm, v_buffers, v_semaphores)),
            ),
        ),
        _windows(
            outputs,
            sc,
            (
                (
                    (out_hbm, out_buffers, out_semaphores),
                    (lse_hbm, lse_buffers, lse_semaphores),
                ),
            ),
        ),
        stages=_STAGES,
    )


def _buffer_rows(rows: int, interpret: bool) -> int:
    """Rows to give a kernel array: at least one 8-row group, so every window
    has an in-bounds start. The TPU interpreter bounds-checks the array's rows,
    not its tiles, so there it gets whole groups."""
    return max(tile_rows(rows) if interpret else rows, ALIGNMENT_ROWS)


def _hbm(rows: int, *values: Any) -> tuple[Any, ...]:
    padded = []
    for x in values:
        if x.shape[0] < rows:
            x = jnp.concatenate(
                (x, jnp.zeros((rows - x.shape[0], x.shape[1]), x.dtype))
            )
        padded.append(pltpu.with_memory_space_constraint(x, pltpu.HBM))
    return tuple(padded)


def _sem(count: int) -> Any:
    return pltpu.SemaphoreType.DMA((count,))


class _Plan(NamedTuple):
    kernel: Callable[..., None]
    scalars: dict[str, Any]
    interpret: bool
    num_heads: int
    head_dim: int
    q_buffer_rows: int
    kv_buffer_rows: int
    q_stage_rows: int
    q_width: int
    kv_width: int
    stat_width: int


def _plan(
    kernel: Callable[..., None],
    q: Any,
    k: Any,
    v: Any,
    q_offsets: Any,
    kv_offsets: Any,
    *,
    alpha: float,
    max_q_len: int,
    max_kv_len: int,
    interpret: bool,
    backward: bool,
) -> _Plan:
    """What both passes derive from the inputs: the kernel's statics, the
    schedule and the kernel arrays' sizes."""
    _check(q, k, v)
    _, num_heads, head_dim = q.shape
    q_buffer_rows = _buffer_rows(q.shape[0], interpret)
    kv_buffer_rows = _buffer_rows(k.shape[0], interpret)
    return _Plan(
        kernel=functools.partial(
            kernel,
            alpha=alpha,
            num_heads=num_heads,
            group=num_heads // k.shape[1],
            head_dim=head_dim,
        ),
        scalars=_schedule(
            q_offsets,
            kv_offsets,
            max_q_len=max_q_len,
            max_kv_len=max_kv_len,
            q_buffer_rows=q_buffer_rows,
            kv_buffer_rows=kv_buffer_rows,
            backward=backward,
        ),
        interpret=interpret,
        num_heads=num_heads,
        head_dim=head_dim,
        q_buffer_rows=q_buffer_rows,
        kv_buffer_rows=kv_buffer_rows,
        q_stage_rows=_q_stage_rows(max_q_len),
        q_width=num_heads * head_dim,
        kv_width=k.shape[1] * head_dim,
        stat_width=num_heads * LANES,
    )


def _call(
    plan: _Plan,
    *,
    name: str,
    inputs: tuple[Any, ...],
    out_shape: list[Any],
    scratch_shapes: list[Any],
) -> Any:
    space = pl.BlockSpec(memory_space=pltpu.HBM)
    names = tuple(plan.scalars)

    def kernel(*refs: Any) -> None:
        plan.kernel(dict(zip(names, refs)), *refs[len(names) :])

    return pl.pallas_call(
        kernel,
        name=name,
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(names),
            grid=(1,),
            in_specs=[space] * len(inputs),
            out_specs=[space] * len(out_shape),
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_VMEM_LIMIT),
        interpret=pltpu.InterpretParams() if plan.interpret else False,
    )(*plan.scalars.values(), *inputs)


@in_32bit_index_mode
def jagged_cross_attention_forward(
    q: Any,
    k: Any,
    v: Any,
    q_offsets: Any,
    kv_offsets: Any,
    *,
    alpha: float,
    max_q_len: int,
    max_kv_len: int,
    interpret: bool = False,
) -> tuple[Any, Any]:
    """Returns ``out [q_rows, H, D]`` (dtype of ``q``/``v`` promoted) and the
    row log-normalizer ``lse [q_rows, H, 128]`` (lane-replicated f32), where
    ``p_j = exp(s_j - lse)``. A sequence's q, output, lse and softmax state stay
    in VMEM, which grows with ``max_q_len``."""
    plan = _plan(
        _forward_kernel,
        q,
        k,
        v,
        q_offsets,
        kv_offsets,
        alpha=alpha,
        max_q_len=max_q_len,
        max_kv_len=max_kv_len,
        interpret=interpret,
        backward=False,
    )
    out_dtype = jnp.result_type(q.dtype, v.dtype)
    out, lse = _call(
        plan,
        name="jagged_cross_attention_fwd",
        inputs=(
            *_hbm(plan.q_buffer_rows, _flat(q)),
            *_hbm(plan.kv_buffer_rows, _flat(k), _flat(v)),
        ),
        out_shape=[
            jax.ShapeDtypeStruct((plan.q_buffer_rows, plan.q_width), out_dtype),
            jax.ShapeDtypeStruct((plan.q_buffer_rows, plan.stat_width), jnp.float32),
        ],
        scratch_shapes=[
            pltpu.VMEM((plan.num_heads, plan.q_stage_rows, LANES), jnp.float32),
            pltpu.VMEM((plan.num_heads, plan.q_stage_rows, LANES), jnp.float32),
            pltpu.VMEM((plan.num_heads, plan.q_stage_rows, plan.head_dim), jnp.float32),
            pltpu.VMEM((ALIGNMENT_ROWS, plan.q_width), jnp.float32),
            pltpu.VMEM((ALIGNMENT_ROWS, plan.stat_width), jnp.float32),
            pltpu.VMEM((_ZERO_ROWS, plan.q_width), out_dtype),
            pltpu.VMEM((_ZERO_ROWS, plan.stat_width), jnp.float32),
            _sem(2),
            pltpu.VMEM((_STAGES, plan.q_stage_rows, plan.q_width), q.dtype),
            pltpu.VMEM((_STAGES, BLOCK_K, plan.kv_width), k.dtype),
            pltpu.VMEM((_STAGES, BLOCK_K, plan.kv_width), v.dtype),
            pltpu.VMEM((2, plan.q_stage_rows, plan.q_width), out_dtype),
            pltpu.VMEM((2, plan.q_stage_rows, plan.stat_width), jnp.float32),
            _sem(_STAGES),
            _sem(_STAGES),
            _sem(_STAGES),
            _sem(2),
            _sem(2),
        ],
    )
    q_rows = q.shape[0]
    return (
        out[:q_rows].reshape(q.shape),
        lse[:q_rows].reshape(q_rows, plan.num_heads, LANES),
    )


def _probabilities_and_ds(
    q: Any,
    k: Any,
    v: Any,
    do: Any,
    lse: Any,
    delta: Any,
    valid: Any,
    alpha: float,
) -> tuple[Any, Any]:
    """``p`` and ``ds = dL/ds`` (before the ``alpha`` of ``s = alpha q.k``);
    ``valid`` ``None``: every entry is."""
    s = _dot_t(q, k) * jnp.float32(alpha)
    p = jnp.exp(s - _lanes(lse, BLOCK_K))
    if valid is not None:
        p = jnp.where(valid, p, jnp.float32(0))
    dp = _dot_t(do, v)
    return p, p * (dp - _lanes(delta, BLOCK_K))


def _dqkv_kernel(  # noqa: C901
    sc: dict[str, Any],
    *refs: Any,
    alpha: float,
    num_heads: int,
    group: int,
    head_dim: int,
) -> None:
    """dq, dk and dv in one walk over each sequence's kv tiles, in order. Each
    step loops over the sequence's real q blocks in ascending order: the tile's
    dk/dv adds them in turn and is written at the end of the step, and the
    sequence's dq adds its tiles in ascending order in VMEM until its last
    step, which writes it."""
    (
        q_hbm,
        k_hbm,
        v_hbm,
        do_hbm,
        lse_hbm,
        delta_hbm,
        dk_hbm,
        dv_hbm,
        dq_hbm,
        dk_scratch,
        dv_scratch,
        dq_scratch,
        dk_carry,
        dv_carry,
        dq_carry,
        dk_zeros,
        dv_zeros,
        dq_zeros,
        zero_semaphores,
        q_buffers,
        do_buffers,
        lse_buffers,
        delta_buffers,
        k_buffers,
        v_buffers,
        dk_buffers,
        dv_buffers,
        dq_buffers,
        q_semaphores,
        do_semaphores,
        lse_semaphores,
        delta_semaphores,
        k_semaphores,
        v_semaphores,
        dk_semaphores,
        dv_semaphores,
        dq_semaphores,
    ) = refs
    Lq = q_buffers.shape[1]
    bq, bk = _i32(BLOCK_Q), _i32(BLOCK_K)
    kv_zero_targets = (
        (dk_hbm, dk_zeros, zero_semaphores.at[0]),
        (dv_hbm, dv_zeros, zero_semaphores.at[1]),
    )
    q_zero_targets = ((dq_hbm, dq_zeros, zero_semaphores.at[2]),)
    _init_zeros(dk_zeros, dv_zeros, dq_zeros, dk_carry, dv_carry, dq_carry)
    _zero_rows(kv_zero_targets, sc["kv_tail"][0], _i32(tile_rows(dk_hbm.shape[0])))
    _zero_rows(q_zero_targets, sc["q_tail"][0], _i32(tile_rows(dq_hbm.shape[0])))

    def step_body(step: Any, inputs: Any, outputs: Any) -> None:
        (q_ref, do_ref, lse_ref, delta_ref), (k_ref, v_ref) = inputs
        (dk_ref, dv_ref), (dq_ref,) = outputs
        b, t = _sequence_and_tile(sc["code"], step)
        q_prefix, q_end = sc["q_prefix"][b], sc["q_end"][b]
        kv_prefix, kv_end, tiles = sc["kv_prefix"][b], sc["kv_end"][b], sc["tiles"][b]
        kv_first = t * bk

        @pl.when(t == 0)
        def _init_dq() -> None:
            dq_scratch[...] = jnp.zeros(dq_scratch.shape, jnp.float32)

        dk_scratch[...] = jnp.zeros(dk_scratch.shape, jnp.float32)
        dv_scratch[...] = jnp.zeros(dv_scratch.shape, jnp.float32)
        inside = (kv_first >= kv_prefix) & (kv_first + bk <= kv_end)

        @pl.when((t < tiles) & (q_end > q_prefix))
        def _body() -> None:
            shape = (BLOCK_Q, BLOCK_K)

            def q_blocks(masked: bool) -> Callable[[Any, Any], Any]:
                kv_valid, row_ok = None, None
                if masked:
                    kv_valid = _rows_in(kv_first, kv_prefix, kv_end, shape, 1)
                    row_ok = _rows_in(
                        kv_first, kv_prefix, kv_end, (BLOCK_K, head_dim), 0
                    )

                def q_block(qi: Any, carry: Any) -> Any:
                    row0 = pl.multiple_of(qi * bq, BLOCK_Q)
                    rows = pl.ds(row0, BLOCK_Q)
                    # Stage rows outside the sequence read as zero rows.
                    q_end_here = q_end if masked else _i32(Lq)
                    q_ok = _rows_in(row0, q_prefix, q_end_here, (BLOCK_Q, head_dim), 0)
                    stat_ok = _rows_in(row0, q_prefix, q_end_here, (BLOCK_Q, LANES), 0)
                    valid = None
                    if masked:
                        row = row0 + lax.broadcasted_iota(jnp.int32, shape, 0)
                        valid = (row < q_end) & kv_valid
                    for h in range(num_heads):
                        kh = h // group
                        q_cols = slice(h * head_dim, (h + 1) * head_dim)
                        kv_cols = slice(kh * head_dim, (kh + 1) * head_dim)
                        stat_cols = slice(h * LANES, (h + 1) * LANES)
                        zero = jnp.float32(0)
                        q = jnp.where(
                            q_ok, q_ref[rows, q_cols].astype(jnp.float32), zero
                        )
                        do = jnp.where(
                            q_ok, do_ref[rows, q_cols].astype(jnp.float32), zero
                        )
                        k = _masked_kv(k_ref, kv_cols, row_ok)
                        p, ds = _probabilities_and_ds(
                            q,
                            k,
                            _masked_kv(v_ref, kv_cols, row_ok),
                            do,
                            jnp.where(stat_ok, lse_ref[rows, stat_cols], zero),
                            jnp.where(stat_ok, delta_ref[rows, stat_cols], zero),
                            valid,
                            alpha,
                        )
                        dv_scratch[:, kv_cols] += _dot(p.T, do)
                        dk_scratch[:, kv_cols] += _dot(ds.T, q) * jnp.float32(alpha)
                        dq_scratch[h, rows, :] += _dot(ds, k) * jnp.float32(alpha)
                    return carry

                return q_block

            num_q = _i32(Lq // BLOCK_Q)
            num_real = jnp.minimum((q_end + bq - _i32(1)) // bq, num_q)
            # On a kv tile inside the sequence, the full q blocks need no masks.
            num_full = jnp.where(inside, jnp.minimum(q_end // bq, num_q), _i32(0))
            lax.fori_loop(_i32(0), num_full, q_blocks(False), _i32(0))
            lax.fori_loop(num_full, num_real, q_blocks(True), _i32(0))

        tile_ok = _rows_in(kv_first, kv_prefix, kv_end, dk_scratch.shape, 0)
        dk_ref[...] = jnp.where(tile_ok, dk_scratch[...], jnp.float32(0)).astype(
            dk_ref.dtype
        )
        dv_ref[...] = jnp.where(tile_ok, dv_scratch[...], jnp.float32(0)).astype(
            dv_ref.dtype
        )
        kv_pairs = ((dk_ref, dk_carry), (dv_ref, dv_carry))

        @pl.when((t == 0) & (tiles > 0))
        def _take_kv() -> None:
            _take_carry(kv_pairs, kv_prefix)

        @pl.when(t == tiles - 1)
        def _give_kv() -> None:
            _give_carry(kv_pairs, kv_end - kv_first, sc["kv_shared"][b] != 0)
            _zero_rows(kv_zero_targets, sc["kv_gap_start"][b], sc["kv_gap_stop"][b])

        @pl.when(t == sc["count"][b] - 1)
        def _write_dq() -> None:
            out_real = lax.broadcasted_iota(jnp.int32, (Lq, head_dim), 0) < q_end
            for h in range(num_heads):
                dq_ref[:, h * head_dim : (h + 1) * head_dim] = jnp.where(
                    out_real, dq_scratch[h], jnp.float32(0)
                ).astype(dq_ref.dtype)

            @pl.when(q_end > q_prefix)
            def _q_boundaries() -> None:
                _take_carry(((dq_ref, dq_carry),), q_prefix)
                _give_carry(((dq_ref, dq_carry),), q_end, sc["q_shared"][b] != 0)
                _zero_rows(q_zero_targets, sc["q_gap_start"][b], sc["q_gap_stop"][b])

    inputs, outputs = _BACKWARD_WINDOWS
    window_pipeline(
        step_body,
        sc["num_steps"][0],
        sc["flags"],
        _windows(
            inputs,
            sc,
            (
                (
                    (q_hbm, q_buffers, q_semaphores),
                    (do_hbm, do_buffers, do_semaphores),
                    (lse_hbm, lse_buffers, lse_semaphores),
                    (delta_hbm, delta_buffers, delta_semaphores),
                ),
                ((k_hbm, k_buffers, k_semaphores), (v_hbm, v_buffers, v_semaphores)),
            ),
        ),
        _windows(
            outputs,
            sc,
            (
                (
                    (dk_hbm, dk_buffers, dk_semaphores),
                    (dv_hbm, dv_buffers, dv_semaphores),
                ),
                ((dq_hbm, dq_buffers, dq_semaphores),),
            ),
        ),
        stages=_STAGES,
    )


@in_32bit_index_mode
def jagged_cross_attention_backward(
    do: Any,
    q: Any,
    k: Any,
    v: Any,
    out: Any,
    lse: Any,
    q_offsets: Any,
    kv_offsets: Any,
    *,
    alpha: float,
    max_q_len: int,
    max_kv_len: int,
    interpret: bool = False,
) -> tuple[Any, Any, Any]:
    """``(dq, dk, dv)`` of ``jagged_cross_attention_forward`` for cotangent
    ``do``; ``out`` and ``lse`` are the forward's.

    The gradient that reaches the reference's amax through the ``1e-6`` is left
    out (it is ``1e-6 / denominator`` of the row's gradient, rounding-level as
    the row max is a real score, so the denominator is at least 1)."""
    plan = _plan(
        _dqkv_kernel,
        q,
        k,
        v,
        q_offsets,
        kv_offsets,
        alpha=alpha,
        max_q_len=max_q_len,
        max_kv_len=max_kv_len,
        interpret=interpret,
        backward=True,
    )
    dk, dv, dq = _call(
        plan,
        name="jagged_cross_attention_dqkv",
        inputs=(
            *_hbm(plan.q_buffer_rows, _flat(q)),
            *_hbm(plan.kv_buffer_rows, _flat(k), _flat(v)),
            *_hbm(plan.q_buffer_rows, _flat(do), _flat(lse), _row_delta(do, out)),
        ),
        out_shape=[
            jax.ShapeDtypeStruct((plan.kv_buffer_rows, plan.kv_width), k.dtype),
            jax.ShapeDtypeStruct((plan.kv_buffer_rows, plan.kv_width), v.dtype),
            jax.ShapeDtypeStruct((plan.q_buffer_rows, plan.q_width), q.dtype),
        ],
        scratch_shapes=[
            pltpu.VMEM((BLOCK_K, plan.kv_width), jnp.float32),
            pltpu.VMEM((BLOCK_K, plan.kv_width), jnp.float32),
            pltpu.VMEM((plan.num_heads, plan.q_stage_rows, plan.head_dim), jnp.float32),
            pltpu.VMEM((ALIGNMENT_ROWS, plan.kv_width), jnp.float32),
            pltpu.VMEM((ALIGNMENT_ROWS, plan.kv_width), jnp.float32),
            pltpu.VMEM((ALIGNMENT_ROWS, plan.q_width), jnp.float32),
            pltpu.VMEM((_ZERO_ROWS, plan.kv_width), k.dtype),
            pltpu.VMEM((_ZERO_ROWS, plan.kv_width), v.dtype),
            pltpu.VMEM((_ZERO_ROWS, plan.q_width), q.dtype),
            _sem(3),
            pltpu.VMEM((_STAGES, plan.q_stage_rows, plan.q_width), q.dtype),
            pltpu.VMEM((_STAGES, plan.q_stage_rows, plan.q_width), do.dtype),
            pltpu.VMEM((_STAGES, plan.q_stage_rows, plan.stat_width), jnp.float32),
            pltpu.VMEM((_STAGES, plan.q_stage_rows, plan.stat_width), jnp.float32),
            pltpu.VMEM((_STAGES, BLOCK_K, plan.kv_width), k.dtype),
            pltpu.VMEM((_STAGES, BLOCK_K, plan.kv_width), v.dtype),
            pltpu.VMEM((2, BLOCK_K, plan.kv_width), k.dtype),
            pltpu.VMEM((2, BLOCK_K, plan.kv_width), v.dtype),
            pltpu.VMEM((2, plan.q_stage_rows, plan.q_width), q.dtype),
            *(_sem(_STAGES),) * 6,
            *(_sem(2),) * 3,
        ],
    )
    return (
        dq[: q.shape[0]].reshape(q.shape),
        dk[: k.shape[0]].reshape(k.shape),
        dv[: v.shape[0]].reshape(v.shape),
    )


def _row_delta(do: Any, out: Any) -> Any:
    """``sum(do * out)`` per row and head, ``[rows, H * 128]`` lane-replicated."""
    delta = (do.astype(jnp.float32) * out.astype(jnp.float32)).sum(axis=-1)
    return _flat(jnp.broadcast_to(delta[..., None], (*delta.shape, LANES)))
