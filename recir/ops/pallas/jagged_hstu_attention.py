# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Packed-input HSTU SiLU attention for TPU via Pallas.

The native paths keep Q/K/V packed in HBM. Forward and dQ programs own query
groups, keep Q (and dO for dQ) resident in VMEM, and double-buffer aligned K/V
tiles shared by the group. The dK/dV program stages an aligned sequence
superset. Native kernels write disjoint sequence slices into a compact aligned
buffer, which is gathered once into the public packed ``[T, H, D]`` layout.

Runtime-sized DMA slices are supported by native Mosaic but not by ordinary
Pallas interpret discharge. ``interpret=True`` therefore exercises the same
packed API through the existing dense Pallas interpreter path; native DMA must
be validated on a real TPU.
"""

from __future__ import annotations

import functools
import itertools
import math
import os
from collections.abc import Callable
from typing import Any, cast, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from recir.ops.pallas.hstu_attention import (
    hstu_attention_reference,
    pallas_hstu_attention,
)
from recir.ops.pallas.packed_rows import (
    ALIGNMENT_ROWS as _ALIGNMENT_ROWS,
    in_32bit_index_mode as _in_32bit_index_mode,
    pipeline_flags as _pipeline_flags,
    round_up_bits as _round_up_bits,
    tile_rows as _tile_rows,
    window as _window,
    window_pipeline as _window_pipeline,
)

_SAFE_TAIL_ROWS = _ALIGNMENT_ROWS - 1
_DEFAULT_BLOCK = 640
_DEFAULT_QUERY_TILES_PER_PROGRAM = 4
_DEFAULT_BACKWARD_QUERY_TILES_PER_PROGRAM = 2
_FUSED_BACKWARD_VMEM_LIMIT = 56 * 1024 * 1024
_FUSED_BACKWARD_SCORE_TILES = 4
# Rows per query strip when a causal tile on the diagonal is computed in strips;
# see ``_query_strips`` for the overrides.
_QUERY_STRIP_ROWS = 128
_PAD_SEQS_PER_DEVICE: int | None = None
_PADDED_NUM_SEQUENCES: int | None = None


def set_pad_seqs_per_device(
    real_batch_size: int,
    padded_batch_size: int,
    world_size: int,
) -> int:
    """Configure trailing PRT dummy sequences present on each token shard."""
    global _PAD_SEQS_PER_DEVICE, _PADDED_NUM_SEQUENCES
    if world_size < 1:
        raise ValueError("world_size must be positive")
    if real_batch_size % world_size or padded_batch_size % world_size:
        raise ValueError("real and padded batch sizes must be divisible by world_size")
    local_batch = padded_batch_size // world_size
    pad_sequences = local_batch - real_batch_size // world_size
    if not 0 <= pad_sequences < local_batch:
        raise ValueError("configured padding must leave at least one real sequence")
    _PAD_SEQS_PER_DEVICE = pad_sequences
    _PADDED_NUM_SEQUENCES = padded_batch_size
    return pad_sequences


def clear_pad_seqs_per_device() -> None:
    """Clear PRT dummy-sequence configuration between compilations."""
    global _PAD_SEQS_PER_DEVICE, _PADDED_NUM_SEQUENCES
    _PAD_SEQS_PER_DEVICE = None
    _PADDED_NUM_SEQUENCES = None


def assert_batch_aligned(seq_offsets: Any, world_size: int, total_rows: int) -> None:
    """Raise unless each of the ``world_size`` row shards holds exactly its
    whole sequences (checked only on concrete offsets)."""
    if world_size <= 1 or isinstance(seq_offsets, jax.core.Tracer):
        return
    seq_lengths = np.diff(np.asarray(seq_offsets))
    if seq_lengths.shape[0] % world_size:
        raise ValueError(
            f"packed Pallas HSTU batch {seq_lengths.shape[0]} is not divisible by "
            f"world_size {world_size}"
        )
    local_batch = seq_lengths.shape[0] // world_size
    group_sums = seq_lengths.reshape(world_size, local_batch).sum(axis=1)
    sums = [int(value) for value in group_sums]
    if any(value != total_rows // world_size for value in sums):
        raise ValueError(
            "packed Pallas HSTU requires each token shard to contain complete "
            f"sequences; per-device counts={sums}, expected={total_rows // world_size}"
        )


def device_kernel_inputs(
    seq_offsets: Any,
    num_targets: Any,
    *,
    padded_batch_size: int,
) -> tuple[Any, Any]:
    """One device's kernel inputs ``(seq_offsets, num_targets)``. With
    ``set_pad_seqs_per_device`` configured, the device's trailing pad sequences
    are dropped: their rows lie past the last offset, where the kernels write
    zeros. Unconfigured, they pass unchanged, which only one device allows."""
    if _PAD_SEQS_PER_DEVICE is None:
        if len(jax.devices()) > 1:
            raise RuntimeError(
                "packed Pallas HSTU on several devices needs set_pad_seqs_per_device"
            )
        return seq_offsets, num_targets
    if padded_batch_size != _PADDED_NUM_SEQUENCES:
        raise ValueError(
            "packed Pallas HSTU traced batch does not match its padding configuration"
        )
    keep = int(seq_offsets.shape[0]) - 1 - _PAD_SEQS_PER_DEVICE
    if keep <= 0:
        raise ValueError("packed Pallas HSTU padding removed every local sequence")
    return seq_offsets[: keep + 1], num_targets[:keep]


def _packed_to_dense(
    x: jax.Array,
    seq_offsets: jax.Array,
    max_seq_len: int,
) -> tuple[jax.Array, jax.Array]:
    """Gather packed ``[T, H, D]`` data into dense ``[B, H, N, D]``."""
    lengths = seq_offsets[1:] - seq_offsets[:-1]
    if x.shape[0] == 0:
        return (
            jnp.zeros(
                (seq_offsets.shape[0] - 1, x.shape[1], max_seq_len, x.shape[2]),
                dtype=x.dtype,
            ),
            lengths,
        )
    positions = jnp.arange(max_seq_len, dtype=seq_offsets.dtype)
    packed_rows = seq_offsets[:-1, None] + positions[None, :]
    valid = positions[None, :] < lengths[:, None]
    packed_rows = jnp.clip(packed_rows, 0, x.shape[0] - 1)
    dense = jnp.take(x, packed_rows, axis=0).transpose(0, 2, 1, 3)
    return jnp.where(valid[:, None, :, None], dense, 0), lengths


def _packed_row_sources(
    seq_offsets: jax.Array,
    total_length: int,
) -> tuple[jax.Array, jax.Array]:
    seq_offsets = seq_offsets.astype(jnp.int32)
    packed_rows = jnp.arange(total_length, dtype=seq_offsets.dtype)
    if total_length == 0:
        return packed_rows, packed_rows

    sequence_starts = seq_offsets[:-1]
    valid_starts = sequence_starts < total_length
    start_rows = jnp.minimum(sequence_starts, total_length - 1)
    boundary_counts = jnp.zeros((total_length,), dtype=seq_offsets.dtype)
    boundary_counts = boundary_counts.at[start_rows].add(
        valid_starts.astype(seq_offsets.dtype)
    )
    sequence_ids = jnp.cumsum(boundary_counts) - 1
    positions = packed_rows - seq_offsets[sequence_ids]
    return sequence_ids, positions


def _aligned_sequence_offsets(seq_offsets: jax.Array) -> jax.Array:
    seq_offsets = seq_offsets.astype(jnp.int32)
    lengths = seq_offsets[1:] - seq_offsets[:-1]
    aligned_lengths = (
        (lengths + _ALIGNMENT_ROWS - 1) // _ALIGNMENT_ROWS * _ALIGNMENT_ROWS
    )
    return jnp.concatenate(
        (
            jnp.zeros((1,), dtype=jnp.int32),
            jnp.cumsum(aligned_lengths, dtype=jnp.int32),
        )
    )


def _dense_values_to_packed(
    values: tuple[jax.Array, ...],
    seq_offsets: jax.Array,
    total_length: int,
) -> tuple[jax.Array, ...]:
    sequence_ids, positions = _packed_row_sources(seq_offsets, total_length)
    valid = jnp.arange(total_length, dtype=seq_offsets.dtype) < seq_offsets[-1]
    positions = jnp.minimum(positions, values[0].shape[2] - 1)
    feature_sizes = tuple(value.shape[-1] for value in values)
    combined = jnp.concatenate(
        tuple(value.transpose(0, 2, 1, 3) for value in values),
        axis=-1,
    )
    packed = combined[sequence_ids, positions]
    packed = jnp.where(valid[:, None, None], packed, 0)
    split_points = tuple(itertools.accumulate(feature_sizes[:-1]))
    return tuple(jnp.split(packed, split_points, axis=-1))


def _dense_gradients_to_packed(
    dq: jax.Array,
    dk: jax.Array,
    dv: jax.Array,
    seq_offsets: jax.Array,
    total_length: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Gather dense gradient rows with one shared packed-row map."""
    dq_packed, dk_packed, dv_packed = _dense_values_to_packed(
        (dq, dk, dv), seq_offsets, total_length
    )
    return dq_packed, dk_packed, dv_packed


def jagged_hstu_attention_reference(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    seq_offsets: jax.Array,
    num_targets: jax.Array,
    max_seq_len: int,
    scale: float,
    inv_n: float,
) -> jax.Array:
    """Materialized packed-input reference returning ``[B, H, N, Dv]``."""
    q_dense, lengths = _packed_to_dense(q, seq_offsets, max_seq_len)
    k_dense, _ = _packed_to_dense(k, seq_offsets, max_seq_len)
    v_dense, _ = _packed_to_dense(v, seq_offsets, max_seq_len)
    return hstu_attention_reference(
        q_dense,
        k_dense,
        v_dense,
        lengths,
        num_targets,
        scale,
        inv_n,
    )


def _cdiv(value: Any, divisor: int) -> Any:
    """``pl.cdiv`` with the divisor matched to ``value``'s dtype."""
    dtype = getattr(value, "dtype", None)
    if dtype is None:
        return pl.cdiv(value, divisor)
    return pl.cdiv(value, jnp.asarray(divisor, dtype))


def _aligned_sequence_window(start, length) -> tuple[Any, Any, Any]:
    aligned_start = pl.multiple_of(start - start % _ALIGNMENT_ROWS, _ALIGNMENT_ROWS)
    prefix = start - aligned_start
    copy_rows = pl.multiple_of(
        _cdiv(prefix + length, _ALIGNMENT_ROWS) * _ALIGNMENT_ROWS,
        _ALIGNMENT_ROWS,
    )
    return aligned_start, prefix, copy_rows


def _native_sequence_layout(
    max_seq_len: int,
    block_k: int,
    block_q: int,
    query_tiles_per_program: int = 1,
    *,
    pad_to_block_k: bool = True,
) -> tuple[int, int]:
    query_group_rows = block_q * query_tiles_per_program
    row_multiple = (
        math.lcm(query_group_rows, block_k) if pad_to_block_k else query_group_rows
    )
    sequence_pad = (-max_seq_len) % row_multiple
    padded_seq_len = max_seq_len + sequence_pad
    stage_rows = (
        pl.cdiv(padded_seq_len + _SAFE_TAIL_ROWS, _ALIGNMENT_ROWS) * _ALIGNMENT_ROWS
    )
    return padded_seq_len, stage_rows


_TAIL_ZERO_BLOCK = 2048


def _tail_zero_kernel(
    seq_off_ref, src, out_hbm_ref, zeros_ref, sem, *, rows: int, last: int
) -> None:
    """DMA zeros from ``zeros_ref`` over ``[tail start, rows)``, in one program.

    A tail of at least ``_TAIL_ZERO_BLOCK`` rows takes whole windows of that size,
    the last one ending at ``rows``; a shorter tail takes two windows of the largest
    power-of-two size that fits in it, one at each end. Windows overlap but never
    leave the tail.
    """
    del src
    # 2-D rows are tiled in groups of 8, and the 2-D kernels write the group the
    # last sequence ends in.
    align = _ALIGNMENT_ROWS if len(out_hbm_ref.shape) == 2 else 1
    if align > 1:
        rows = _tile_rows(rows)
    block = _TAIL_ZERO_BLOCK
    tail_start = seq_off_ref[last]
    tail_start = jnp.minimum(tail_start + (-tail_start) % align, rows)
    tail = rows - tail_start

    def _window(start: Any, size: int) -> Any:
        if align > 1:
            start = pl.multiple_of(start, align)
        return pltpu.make_async_copy(
            zeros_ref.at[pl.ds(0, size)], out_hbm_ref.at[pl.ds(start, size)], sem
        )

    @pl.when(tail > 0)
    def _zero_scratch() -> None:
        zeros_ref[...] = jnp.zeros_like(zeros_ref)

    @pl.when(tail >= block)
    def _whole_windows() -> None:
        def _start(i: Any) -> Any:
            return jnp.minimum(tail_start + i * block, rows - block)

        count = pl.cdiv(tail, block)
        jax.lax.fori_loop(
            0, count, lambda i, c: (_window(_start(i), block).start(), c)[1], 0
        )
        jax.lax.fori_loop(
            0, count, lambda i, c: (_window(_start(i), block).wait(), c)[1], 0
        )

    size = block // 2
    while size >= align:

        @pl.when((tail >= size) & (tail < 2 * size))
        def _two_windows(size: int = size) -> None:
            first, second = _window(tail_start, size), _window(rows - size, size)
            first.start()
            second.start()
            first.wait()
            second.wait()

        size //= 2


def _zero_unvisited_tail(
    packed: jax.Array, seq_offsets: jax.Array, *, interpret: bool = False
) -> jax.Array:
    """Zero ``[seq_offsets[-1], L)``, the rows no grid program writes (for 2-D
    ``packed``, from the next multiple of 8).

    One program DMAs a zeroed scratch over the tail. Aliasing a zeroed buffer to
    the output also works, but memsets the whole tensor.
    """
    rows = int(packed.shape[0])
    if rows < _TAIL_ZERO_BLOCK:
        # Too small for the kernel's windows; one select costs less than a launch.
        align = _ALIGNMENT_ROWS if packed.ndim == 2 else 1
        end = seq_offsets[-1].astype(jnp.int32)
        row = jnp.arange(rows, dtype=jnp.int32).reshape(-1, *(1,) * (packed.ndim - 1))
        return jnp.where(row < end + (-end) % align, packed, jnp.zeros_like(packed))
    # The TPU interpreter hands only ANY-space refs the caller's buffers.
    space = pl.ANY if interpret else pltpu.HBM
    return pl.pallas_call(
        functools.partial(
            _tail_zero_kernel, rows=rows, last=int(seq_offsets.shape[0]) - 1
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[pl.BlockSpec(memory_space=space)],
            out_specs=pl.BlockSpec(memory_space=space),
            scratch_shapes=(
                pltpu.VMEM((_TAIL_ZERO_BLOCK, *packed.shape[1:]), packed.dtype),
                pltpu.SemaphoreType.DMA,
            ),
        ),
        out_shape=jax.ShapeDtypeStruct(packed.shape, packed.dtype),
        input_output_aliases={1: 0},
        interpret=pltpu.InterpretParams() if interpret else False,
        name="pallas_jagged_tail_zero",
    )(seq_offsets.astype(jnp.int32), packed)


def _single_block_fits(max_seq_len: int, block_q: int, block_k: int) -> bool:
    """Whether every sequence fits one block from the 8-aligned row before it."""
    return block_q == block_k and _single_block_seq_rows(max_seq_len) <= block_k


def _single_block_seq_rows(max_seq_len: int) -> int:
    """The stage rows a sequence can occupy when its stage starts at the 8-aligned
    row at or before it."""
    return pl.cdiv(max_seq_len + _ALIGNMENT_ROWS - 1, _ALIGNMENT_ROWS) * _ALIGNMENT_ROWS


def _flat_rows(values: tuple[Any, ...]) -> tuple[Any, ...]:
    """``[rows, heads, dim]`` -> ``[rows, heads * dim]``. The projections produce
    the 2-D layout; giving a kernel the 3-D one makes XLA relayout every input."""
    return tuple(value.reshape(value.shape[0], -1) for value in values)


class QKVColumns(NamedTuple):
    """Where Q, K and V sit in one ``[T, W]`` projection output: each one's first
    column, and their heads and per-head widths."""

    q: int
    k: int
    v: int
    num_heads: int
    dqk: int
    dv: int


def _column_views(
    kernel: Callable[..., None], first_input: int, columns: QKVColumns
) -> Callable[..., None]:
    """``kernel`` with its Q, K and V HBM refs (inputs ``first_input`` to
    ``first_input + 2``) narrowed to their columns of the projection output: the
    kernels only DMA row windows of them, which then read a 2-D strided window
    instead of slicing Q, K and V out (a copy of each) before the call."""
    qk_width = columns.num_heads * columns.dqk
    windows = (
        (columns.q, qk_width),
        (columns.k, qk_width),
        (columns.v, columns.num_heads * columns.dv),
    )

    def run(*refs: Any) -> None:
        narrowed = list(refs)
        for i, (start, width) in enumerate(windows):
            narrowed[first_input + i] = refs[first_input + i].at[:, pl.ds(start, width)]
        kernel(*narrowed)

    return run


def _native_qkv_inputs(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    seq_offsets: jax.Array,
    num_targets: jax.Array,
    inv_n: float | jax.Array,
    tail_rows: int = _SAFE_TAIL_ROWS,
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    scalar_args = (
        seq_offsets.astype(jnp.int32),
        num_targets.astype(jnp.int32),
        jnp.asarray(inv_n, dtype=jnp.float32).reshape((1,)),
    )
    deficit = max(tail_rows - q.shape[0], 0)
    values = (
        tuple(
            jnp.concatenate(
                (x, jnp.zeros((deficit,) + x.shape[1:], dtype=x.dtype)), axis=0
            )
            for x in (q, k, v)
        )
        if deficit
        else (q, k, v)
    )
    hbm_args = tuple(
        pltpu.with_memory_space_constraint(value, pltpu.HBM) for value in values
    )
    return scalar_args, hbm_args


def _when_traced(condition: Any, body: Callable[[], None]) -> None:
    """``pl.when(condition)(body)``, or ``body()`` when ``condition`` is None."""
    if condition is None:
        body()
    else:
        pl.when(condition)(body)


def _zero_stage_outside(lead_refs, trail_refs, local_start, local_end) -> None:
    """Zero, in place, the rows of 2-D stages before ``local_start`` (in
    ``lead_refs``; ``local_start`` < 8, the start of a sequence in its first
    stage) and from ``local_end`` (in ``trail_refs``): ``_sequence_rows`` without
    the copy, and only in the stages that hold a sequence boundary."""
    if lead_refs:

        @pl.when(local_start > 0)
        def _zero_lead() -> None:
            for ref in lead_refs:
                # The packed (sublane) tile of the stage's dtype.
                sub = _ALIGNMENT_ROWS * max(4 // jnp.dtype(ref.dtype).itemsize, 1)
                row = jax.lax.broadcasted_iota(jnp.int32, (sub, 1), 0)
                ref[:sub, :] = jnp.where(
                    row >= local_start, ref[:sub, :], jnp.zeros((), ref.dtype)
                )

    if trail_refs:

        @pl.when(local_end < trail_refs[0].shape[0])
        def _zero_trail() -> None:
            for ref in trail_refs:
                row = jax.lax.broadcasted_iota(jnp.int32, (ref.shape[0], 1), 0)
                ref[...] = jnp.where(
                    row < local_end, ref[...], jnp.zeros((), ref.dtype)
                )


def _stage_bits(seq_offsets_ref, sequence):
    """``_single_block_stage`` with the 8-row rounding as bit operations, which
    for int32 give the same values as ``%`` in fewer scalar steps."""
    start = seq_offsets_ref[sequence]
    length = seq_offsets_ref[sequence + 1] - start
    prefix = jnp.bitwise_and(start, _ALIGNMENT_ROWS - 1)
    return pl.multiple_of(start - prefix, _ALIGNMENT_ROWS), length, prefix


def _out_rows_bits(local_end, block: int, last):
    """Rows an output window of ``block`` rows writes, ``local_end`` being the
    sequence's end in its rows: the 8-row groups before the end, and for the
    last sequence the group it ends in (bit operations for ``%``)."""
    low = jnp.bitwise_and(local_end, _ALIGNMENT_ROWS - 1)
    up = jnp.bitwise_and(-local_end, _ALIGNMENT_ROWS - 1)
    return jnp.where(
        local_end <= block,
        jnp.where(last, local_end + up, local_end - low),
        block,
    )


def _carry_row_groups_bits(
    tile_ref, carry_ref, prefix, end, *, starts=True, ends=True, last=False
) -> None:
    """``_carry_row_groups`` with bit operations for ``%``."""
    row = jax.lax.broadcasted_iota(jnp.int32, (_ALIGNMENT_ROWS, 1), 0)

    @pl.when(starts)
    def _take_carry() -> None:
        tile_ref[:_ALIGNMENT_ROWS] = jnp.where(
            row < prefix, carry_ref[...], tile_ref[:_ALIGNMENT_ROWS]
        )

    @pl.when(ends)
    def _carry_end() -> None:
        end_group = pl.multiple_of(
            end - jnp.bitwise_and(end, _ALIGNMENT_ROWS - 1), _ALIGNMENT_ROWS
        )
        carry_ref[...] = tile_ref[pl.ds(end_group, _ALIGNMENT_ROWS)]

        @pl.when(last)
        def _zero_past_end() -> None:
            tile_ref[pl.ds(end_group, _ALIGNMENT_ROWS)] = jnp.where(
                row < end - end_group, carry_ref[...], 0
            ).astype(tile_ref.dtype)


def _jagged_fwd_kernel(  # noqa: C901
    seq_offsets_ref,
    aligned_offsets_ref,
    num_targets_ref,
    attn_scale_ref,
    group_sequence_ref,
    group_index_ref,
    num_groups_ref,
    step_ref,
    num_steps_ref,
    kv_start_ref,
    kv_rows_ref,
    q_start_ref,
    q_rows_ref,
    out_rows_ref,
    flags_ref,
    q_hbm_ref,
    k_hbm_ref,
    v_hbm_ref,
    out_hbm_ref,
    output_acc_ref,
    out_carry_ref,
    v_save_ref,
    q_buffers,
    k_buffers,
    v_buffers,
    out_buffers,
    q_semaphores,
    k_semaphores,
    v_semaphores,
    out_semaphores,
    *,
    alpha: float,
    block_k: int,
    block_q: int,
    query_tiles_per_program: int,
    num_heads: int,
    step_bits: int,
    tanh_silu: bool = False,
    max_attn_len: int = 0,
    full_attn_size: int = 0,
) -> None:
    """The forward for sequences longer than a block, on 2-D ``[rows, heads *
    dim]`` arrays like the single-block kernel.

    The (query group, key block) steps of the query groups that hold rows of
    their sequence are one pipeline, in order (see ``_fwd_steps``): while a step
    computes, the keys and values (and at group boundaries the queries) of the
    steps ahead are staged, and a group's output is written once the next group
    computes (see ``_window_pipeline``). ``group_sequence_ref[i]`` and
    ``group_index_ref[i]``
    name the i-th group. Rows are stage rows (see ``_single_block_stage``):
    group ``g`` holds query rows ``[g * group_rows, (g + 1) * group_rows)`` of
    its sequence's stage and sees the key blocks ``[b * block_k, (b + 1) *
    block_k)`` up to them. The output is written as in
    ``_single_block_pipeline``, handing the row group a sequence ends in to the
    next sequence.

    With ``max_attn_len`` (semi-local), a group of local rows sees only the key
    blocks from ``max_attn_len`` rows before it, and each step runs
    ``_semi_local_strips``.
    """
    num_sequences = seq_offsets_ref.shape[0] - 1
    inv_n = attn_scale_ref[0]
    group_rows = block_q * query_tiles_per_program
    dim = out_hbm_ref.shape[1] // num_heads

    def _group(index):
        """(sequence, query group, stage start, length, prefix, the group's
        first stage row) of the ``index``-th group."""
        sequence = group_sequence_ref[index]
        query_group = group_index_ref[index]
        stage_start, length, prefix = _stage_bits(seq_offsets_ref, sequence)
        return (
            sequence,
            query_group,
            stage_start,
            length,
            prefix,
            query_group * group_rows,
        )

    def _step(index):
        """(group, key block) of the pipeline's ``index``-th step."""
        code = step_ref[index]
        return (
            jnp.right_shift(code, step_bits),
            jnp.bitwise_and(code, (1 << step_bits) - 1),
        )

    def _last(sequence):
        return seq_offsets_ref[sequence + 1] == seq_offsets_ref[num_sequences]

    # The windows stage only the rows up to the sequence's end (in 8-row
    # groups): the stage rows past it are never read, or are zeroed (V), or
    # meet only masked weights (K) or queries past the end. They are
    # precomputed per step (``_fwd_windows``).
    def _q_window(index):
        return _window(q_start_ref, q_rows_ref, index), 0

    def _kv_window(index):
        return _window(kv_start_ref, kv_rows_ref, index), 0

    def _out_window(index):
        return _window(q_start_ref, out_rows_ref, index), 0

    # On the diagonal, a query sees only keys at or before it. With logistic
    # SiLU, Mosaic compiles the strips into a far slower kernel (8.8 -> 30 ms for
    # a 3,584-row layer), so they are tanh-only here.
    diagonal_strips = (
        _query_strips(block_q)
        if block_q == block_k and tanh_silu and not max_attn_len
        else None
    )

    def _key_step(step, q_stage_ref, k_stage_ref, v_stage_ref, out_ref) -> None:
        group, kv_block = _step(step)
        sequence, query_group, stage_start, length, prefix, group_first = _group(group)
        end = prefix + length
        first_target = end - num_targets_ref[sequence]
        key_first = kv_block * block_k
        key_end = end - key_first

        # K and V are zeroed outside the sequence in place, as in
        # ``_sequence_rows`` but only where it changes the stage: the rows
        # before the sequence (key block 0) and, for V, the rows past its end
        # (its last key block; rows past the array's end hold stale data, which
        # must not meet a zero weight). Keys past the end only meet queries past
        # the end or masked weights, so K keeps them. The pipeline reuses a
        # stage without refetching it when the next step has the same rows (a
        # sequence ending in the first rows of a key block, the next starting
        # there): V's zeroed rows, the next sequence's, are then restored.
        # Zeroing rows before a sequence is kept: the next one starts later.
        following = jnp.minimum(step + 1, num_steps_ref[0] - 1)
        reuse = (
            (step + 1 < num_steps_ref[0])
            & (kv_start_ref[following] == kv_start_ref[step])
            & (kv_rows_ref[following] == kv_rows_ref[step])
        )
        trail = key_end < block_k

        @pl.when(reuse & trail)
        def _save_v() -> None:
            v_save_ref[...] = v_stage_ref[...]

        _zero_stage_outside(
            (k_stage_ref, v_stage_ref), (v_stage_ref,), prefix - key_first, key_end
        )

        def _accumulate_semi_local() -> None:
            band = (
                _first_global_row(first_target, full_attn_size, prefix),
                max_attn_len,
            )
            group_end = jnp.minimum(group_first + group_rows, end)

            @pl.when(
                kv_block == _band_first_kv_block(group_first, group_end, band, block_k)
            )
            def _start_group() -> None:
                output_acc_ref[...] = jnp.zeros_like(output_acc_ref)

            _semi_local_strips(
                q_stage_ref,
                k_stage_ref,
                v_stage_ref,
                output_acc_ref,
                group_first=group_first,
                group_end=group_end,
                key_first=key_first,
                first_target=first_target,
                band=band,
                alpha=alpha,
                inv_n=inv_n,
                tanh_silu=tanh_silu,
                num_heads=num_heads,
            )

        def _accumulate_query_tile(
            query_offset, query_first, masked: bool, strips, emit=False
        ) -> None:
            """Accumulate each strip's query rows [first, first + rows) of the
            query tile at ``query_offset`` against keys [0, keys) of the KV
            tile; with ``emit`` (the tile's last KV tile, the diagonal), write
            the rows' outputs instead."""
            for first, strip_rows, keys in strips:
                rows = pl.ds(
                    pl.multiple_of(
                        query_offset + first,
                        math.gcd(block_q, first) if first else block_q,
                    ),
                    strip_rows,
                )
                q_tile = _split_heads(q_stage_ref[rows, :], num_heads)
                k_tile = _split_heads(k_stage_ref[:keys, :], num_heads)
                v_tile = _split_heads(v_stage_ref[:keys, :], num_heads)
                scores = jax.lax.dot(
                    q_tile,
                    k_tile,
                    dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                    preferred_element_type=jnp.float32,
                )
                if tanh_silu:
                    _, _, weights = _tanh_silu_scores(scores, 0.5 * alpha)
                else:
                    weights = jax.nn.silu(scores * alpha) * inv_n
                if masked:
                    valid = _causal_stage_mask(
                        query_first + first,
                        strip_rows,
                        keys,
                        first_target,
                        key_first,
                    )
                    weights = jnp.where(valid[None, :, :], weights, 0)
                weights = cast(Any, weights).astype(v_tile.dtype)
                output_update = jax.lax.dot(
                    weights,
                    v_tile,
                    dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                    preferred_element_type=jnp.float32,
                )
                # Key block 0 starts each row's sum, as from a zeroed
                # accumulator: every query tile meets it first.
                acc = output_acc_ref[:, rows, :]
                acc = jnp.where(key_first == 0, jnp.zeros((), acc.dtype), acc)
                if not emit:
                    output_acc_ref[:, rows, :] = acc + output_update
                    continue
                output = acc + output_update
                for head in range(num_heads):
                    head_output = output[head]
                    if tanh_silu:
                        head_output = head_output * inv_n
                    out_ref[rows, head * dim : (head + 1) * dim] = head_output.astype(
                        out_ref.dtype
                    )

        def _query_tile(tile, carry):
            """The query tile ``tile`` of the group, which sees the KV tile.
            Rows past the sequence's end are not computed: whole tiles take
            their first rows in ``_fwd_past_end_rows`` steps, diagonal tiles
            their strips that start before the end. Each row's sum over the
            keys is the whole tile's, and the rows past the end are written
            nowhere."""
            query_offset = pl.multiple_of(tile * block_q, block_q)
            query_first = group_first + query_offset
            tile_end = end - query_first
            # Every key is history and precedes every query.
            interior = (key_first + block_k <= query_first) & (
                key_first + block_k <= first_target
            )
            compute = functools.partial(
                _accumulate_query_tile, query_offset, query_first
            )
            counts = _fwd_past_end_rows(block_q)
            for index, rows in enumerate(counts):
                fits = None
                if index:
                    fits = tile_end > counts[index - 1]
                if rows < block_q:
                    below = tile_end <= rows
                    fits = below if fits is None else fits & below
                pl.when(interior if fits is None else interior & fits)(
                    functools.partial(compute, False, [(0, rows, block_k)])
                )
            if diagonal_strips is not None:
                diagonal = key_first == query_first
                for count in range(1, len(diagonal_strips) + 1):
                    fits = tile_end > diagonal_strips[count - 1][0]
                    if count < len(diagonal_strips):
                        fits = fits & (tile_end <= diagonal_strips[count][0])
                    pl.when(diagonal & fits)(
                        functools.partial(compute, True, diagonal_strips[:count], True)
                    )
                masked_whole = ~interior & ~diagonal
            else:
                masked_whole = ~interior
            pl.when(masked_whole)(
                functools.partial(compute, True, [(0, block_q, block_k)])
            )
            return carry

        # The query tiles that hold rows of the sequence and see the KV tile.
        first_tile = jnp.maximum((key_first - group_first) // block_q, 0)
        last_tile = jnp.minimum(
            _cdiv(end - group_first, block_q), query_tiles_per_program
        )
        if diagonal_strips is not None and len(diagonal_strips) > 1:
            # A diagonal tile with all its strips and the whole tile after it
            # run as one region (one per row count of the latter), as each
            # region costs a pipeline drain: the tiles are computed as in
            # ``_query_tile``, and the loop takes the tiles after them.
            diagonal_offset = pl.multiple_of(first_tile * block_q, block_q)
            diagonal_first = group_first + diagonal_offset
            pair = (
                (key_first == diagonal_first)
                & (end - diagonal_first > diagonal_strips[-1][0])
                & (first_tile + 1 < last_tile)
                & (key_first + block_k <= first_target)
            )
            next_end = end - (diagonal_first + block_q)
            counts = _fwd_past_end_rows(block_q)

            def _pair(rows: int) -> None:
                _accumulate_query_tile(
                    diagonal_offset, diagonal_first, True, diagonal_strips, True
                )
                _accumulate_query_tile(
                    diagonal_offset + block_q,
                    diagonal_first + block_q,
                    False,
                    [(0, rows, block_k)],
                )

            for index, rows in enumerate(counts):
                fits = next_end > counts[index - 1] if index else None
                if rows < block_q:
                    below = next_end <= rows
                    fits = below if fits is None else fits & below
                pl.when(pair if fits is None else pair & fits)(
                    functools.partial(_pair, rows)
                )
            first_tile = jnp.where(pair, first_tile + 2, first_tile)
        if max_attn_len:
            _accumulate_semi_local()
        else:
            jax.lax.fori_loop(first_tile, last_tile, _query_tile, 0)

        @pl.when(reuse & trail)
        def _restore_v() -> None:
            v_stage_ref[...] = v_save_ref[...]

        # The group's last key block: its last query tile's diagonal.
        @pl.when(key_first + block_k >= jnp.minimum(group_first + group_rows, end))
        def _finish_group() -> None:
            # With diagonal strips, each query tile's diagonal (its last KV
            # tile) wrote its outputs; otherwise they are written here, for the
            # query tiles that hold rows of the sequence (the others' rows are
            # past the output window).
            if diagonal_strips is None:
                for tile in range(query_tiles_per_program):
                    tile_rows = slice(tile * block_q, (tile + 1) * block_q)

                    def _emit_tile(tile_rows=tile_rows) -> None:
                        for head in range(num_heads):
                            output = output_acc_ref[head, tile_rows, :]
                            if tanh_silu:
                                output = output * inv_n
                            out_ref[tile_rows, head * dim : (head + 1) * dim] = (
                                output.astype(out_ref.dtype)
                            )

                    _when_traced(
                        group_first + tile * block_q < end if tile else None,
                        _emit_tile,
                    )
            local_end = end - group_first
            _carry_row_groups_bits(
                out_ref,
                out_carry_ref,
                prefix,
                local_end,
                starts=query_group == 0,
                ends=local_end <= group_rows,
                last=_last(sequence),
            )

    # A step stages the K and V of the step two ahead, and two steps before a
    # group the group's queries; a group's output is written once the next
    # group computes (see ``_window_pipeline``).
    _window_pipeline(
        lambda step, inputs, outputs: _key_step(
            step, *inputs[1], *inputs[0], *outputs[0]
        ),
        num_steps_ref[0],
        flags_ref,
        (
            (
                kv_start_ref,
                kv_rows_ref,
                (
                    (k_hbm_ref, k_buffers, k_semaphores),
                    (v_hbm_ref, v_buffers, v_semaphores),
                ),
            ),
            (q_start_ref, q_rows_ref, ((q_hbm_ref, q_buffers, q_semaphores),)),
        ),
        (
            (
                q_start_ref,
                out_rows_ref,
                ((out_hbm_ref, out_buffers, out_semaphores),),
            ),
        ),
        stages=_INPUT_STAGES,
    )


# Stages of the long-layer kernels' pipelined inputs: a step's DMA has the two
# previous steps' compute to hide behind (some steps are short).
_INPUT_STAGES = 3
_BWD_INPUT_STAGES = 3
_FWD_VMEM_LIMIT = 48 * 1024 * 1024
# SMEM (1 MiB on v7x) for the long-layer kernels' per-step tables: the step
# code, its DMA windows (``_fwd_windows``, ``_bwd_windows``) and pipeline flags.
_STEP_TABLE_WORDS = 7
_STEP_TABLE_BYTES = 640 * 1024

# The fewest bits of a forward step's code (``_fwd_steps``) that hold its key
# block; more when a query group sees more key blocks.
_FWD_STEP_BITS = 4


def _fwd_steps(
    seq_offsets,
    num_targets,
    groups,
    block_rows: int,
    group_rows: int,
    max_steps: int,
    step_bits: int,
    max_attn_len: int = 0,
    full_attn_size: int = 0,
):
    """(group << step_bits | key block) of each (query group, key block)
    step of the long-layer forward, in order, padded to ``max_steps``, and their
    count: a group sees the key blocks up to its last row in its sequence, from
    the first its rows reach under the semi-local mask (``max_attn_len``)."""
    group_sequence, group_index, num_groups = groups
    max_groups = group_sequence.shape[0]
    starts = seq_offsets[group_sequence]
    ends = seq_offsets[group_sequence + 1] - starts + starts % _ALIGNMENT_ROWS
    kv_end = jnp.minimum((group_index + 1) * group_rows, ends)
    count = (kv_end + block_rows - 1) // block_rows
    first_block = 0
    if max_attn_len:
        first_target = ends - num_targets[group_sequence]
        band = (
            _first_global_row(first_target, full_attn_size, starts % _ALIGNMENT_ROWS),
            max_attn_len,
        )
        first_block = _band_first_kv_block(
            group_index * group_rows, kv_end, band, block_rows
        )
        count = count - first_block
    count = jnp.where(jnp.arange(max_groups) < num_groups[0], count, 0)
    step_group = jnp.repeat(
        jnp.arange(max_groups, dtype=jnp.int32), count, total_repeat_length=max_steps
    )
    first_step = jnp.cumsum(count) - count
    if max_attn_len:
        # The steps hold their absolute key block.
        first_step = first_step - first_block
    step_block = jnp.arange(max_steps, dtype=jnp.int32) - first_step[step_group]
    code = jnp.left_shift(step_group, step_bits) | step_block
    return code.astype(jnp.int32), jnp.sum(count).astype(jnp.int32).reshape(1)


def _fwd_windows(
    seq_offsets,
    groups,
    steps,
    *,
    rows: int,
    block_k: int,
    group_rows: int,
    step_bits: int,
):
    """The DMA windows of the long-layer forward's steps (``_fwd_steps``): K and
    V's (start, rows), the group's Q (start, rows) and its output rows (from Q's
    start). A group's queries and a key block's rows are those up to the
    sequence's end (in 8-row groups); the output's are ``_out_rows_bits``."""
    group_sequence, group_index, _ = groups
    code, _ = steps
    num_sequences = seq_offsets.shape[0] - 1
    starts = seq_offsets[group_sequence]
    prefix = jnp.bitwise_and(starts, _ALIGNMENT_ROWS - 1)
    stage_start = starts - prefix
    group_end = prefix + seq_offsets[group_sequence + 1] - starts
    group_first = group_index * group_rows
    q_start = stage_start + group_first
    q_rows = jnp.minimum(
        jnp.minimum(group_rows, _round_up_bits(group_end - group_first)), rows - q_start
    )
    last = seq_offsets[group_sequence + 1] == seq_offsets[num_sequences]
    out_rows = _out_rows_bits(group_end - group_first, group_rows, last)
    step_group = jnp.right_shift(code, step_bits)
    key_first = jnp.bitwise_and(code, (1 << step_bits) - 1) * block_k
    kv_start = stage_start[step_group] + key_first
    kv_rows = jnp.minimum(
        jnp.minimum(block_k, _round_up_bits(group_end[step_group] - key_first)),
        rows - kv_start,
    )
    # Padding steps are never staged.
    valid = jnp.arange(code.shape[0]) < steps[1][0]
    return tuple(
        jnp.where(valid, window, 0).astype(jnp.int32)
        for window in (
            kv_start,
            kv_rows,
            q_start[step_group],
            q_rows[step_group],
            out_rows[step_group],
        )
    )


def _sequence_blocks(
    seq_offsets: jax.Array, block_rows: int, max_blocks: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """(sequence, block) of each ``block_rows``-row block that holds rows of its
    sequence, in order, padded to ``max_blocks``, and their count. A sequence's
    rows are its stage rows, which start at the 8-aligned row at or before it."""
    num_sequences = seq_offsets.shape[0] - 1
    lengths = seq_offsets[1:] - seq_offsets[:-1]
    ends = seq_offsets[:-1] % _ALIGNMENT_ROWS + lengths
    blocks = jnp.where(lengths > 0, (ends + block_rows - 1) // block_rows, 0)
    block_sequence = jnp.repeat(
        jnp.arange(num_sequences, dtype=jnp.int32),
        blocks,
        total_repeat_length=max_blocks,
    )
    first_block = jnp.cumsum(blocks) - blocks
    block_index = jnp.arange(max_blocks, dtype=jnp.int32) - first_block[block_sequence]
    return (
        block_sequence,
        block_index.astype(jnp.int32),
        jnp.sum(blocks).astype(jnp.int32).reshape(1),
    )


def _native_jagged_hstu_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    seq_offsets: jax.Array,
    num_targets: jax.Array,
    max_seq_len: int,
    scale: float,
    inv_n: float,
    block_k: int,
    block_q: int,
    query_tiles_per_program: int,
    max_attn_len: int = 0,
    full_attn_size: int = 0,
    columns: QKVColumns | None = None,
) -> jax.Array:
    """With ``columns``, ``q``, ``k`` and ``v`` are the same ``[T, W]`` projection
    output, read where ``columns`` places each."""
    num_sequences = seq_offsets.shape[0] - 1
    if columns is None:
        num_heads, dqk, dv = q.shape[1], q.shape[2], v.shape[2]
        q_2d, k_2d, v_2d = _flat_rows((q, k, v))
    else:
        num_heads, dqk, dv = columns.num_heads, columns.dqk, columns.dv
        q_2d = k_2d = v_2d = q
    aligned_offsets = _aligned_sequence_offsets(seq_offsets)
    # A sequence lies in the first ``seq_rows`` rows of its stage.
    seq_rows = _single_block_seq_rows(max_seq_len)
    query_tiles_per_program = min(query_tiles_per_program, pl.cdiv(seq_rows, block_q))
    query_group_rows = block_q * query_tiles_per_program
    tail_rows = max(query_group_rows, block_k) + _ALIGNMENT_ROWS
    single_block = _single_block_fits(max_seq_len, block_q, block_k)

    def with_columns(kernel: Callable[..., None], first_input: int) -> Any:
        return (
            kernel if columns is None else _column_views(kernel, first_input, columns)
        )

    scalar_args, hbm_args = _native_qkv_inputs(
        q_2d,
        k_2d,
        v_2d,
        seq_offsets,
        num_targets,
        inv_n,
        tail_rows=tail_rows,
    )
    scalar_args = (scalar_args[0], aligned_offsets, *scalar_args[1:])
    out_shape = jax.ShapeDtypeStruct((hbm_args[0].shape[0], num_heads * dv), q.dtype)
    if single_block:
        # Per sequence: double-buffered Q, K, V stages and output tile.
        per_step = _single_block_per_step(
            backward=False,
            sequence_bytes=2
            * (4 * block_k + _ALIGNMENT_ROWS)
            * num_heads
            * max(dqk, dv)
            * q.dtype.itemsize,
        )
        output = pl.pallas_call(
            with_columns(
                functools.partial(
                    _jagged_fwd_single_block_kernel,
                    alpha=scale,
                    block=block_k,
                    seq_rows=seq_rows,
                    num_heads=num_heads,
                    tanh_silu=_tanh_silu_enabled(),
                    per_step=per_step,
                    max_attn_len=max_attn_len,
                    full_attn_size=full_attn_size,
                ),
                2,
            ),
            out_shape=out_shape,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 3,
                out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
                grid=(1,),
                scratch_shapes=(
                    pltpu.VMEM((_ALIGNMENT_ROWS, num_heads * dv), q.dtype),
                ),
            ),
            # Each sequence of a step takes its own stage and output buffers.
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=_FUSED_BACKWARD_VMEM_LIMIT,
            ),
            name="pallas_jagged_hstu_attention_fwd_single_block",
        )(
            _single_block_schedule(seq_offsets, num_targets, per_step, block_k),
            scalar_args[-1],
            *hbm_args,
        )
    else:
        groups = _sequence_blocks(
            scalar_args[0],
            query_group_rows,
            num_sequences * pl.cdiv(seq_rows, query_group_rows),
        )
        group_kv_blocks = [
            pl.cdiv(min((group + 1) * query_group_rows, seq_rows), block_k)
            for group in range(pl.cdiv(seq_rows, query_group_rows))
        ]
        step_bits = max(_FWD_STEP_BITS, (max(group_kv_blocks) - 1).bit_length())
        if num_sequences * sum(group_kv_blocks) * _STEP_TABLE_WORDS * 4 > (
            _STEP_TABLE_BYTES
        ):
            raise ValueError(
                f"the long-layer forward's step tables for {num_sequences} "
                f"sequences of up to {max_seq_len} rows exceed SMEM"
            )
        steps = _fwd_steps(
            scalar_args[0],
            scalar_args[2],
            groups,
            block_k,
            query_group_rows,
            num_sequences * sum(group_kv_blocks),
            step_bits,
            max_attn_len,
            full_attn_size,
        )
        windows = _fwd_windows(
            scalar_args[0],
            groups,
            steps,
            rows=_tile_rows(hbm_args[0].shape[0]),
            block_k=block_k,
            group_rows=query_group_rows,
            step_bits=step_bits,
        )
        kv_start, kv_rows, q_start, q_rows, out_rows = windows
        flags = _pipeline_flags(
            ((kv_start, kv_rows), (q_start, q_rows)),
            ((q_start, out_rows),),
            steps[1],
            _INPUT_STAGES,
        )
        output = pl.pallas_call(
            with_columns(
                functools.partial(
                    _jagged_fwd_kernel,
                    alpha=scale,
                    block_k=block_k,
                    block_q=block_q,
                    query_tiles_per_program=query_tiles_per_program,
                    num_heads=num_heads,
                    step_bits=step_bits,
                    tanh_silu=_tanh_silu_enabled(),
                    max_attn_len=max_attn_len,
                    full_attn_size=full_attn_size,
                ),
                15,
            ),
            out_shape=out_shape,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=15,
                in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 3,
                out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
                grid=(1,),
                scratch_shapes=(
                    pltpu.VMEM((num_heads, query_group_rows, dv), jnp.float32),
                    pltpu.VMEM((_ALIGNMENT_ROWS, num_heads * dv), q.dtype),
                    pltpu.VMEM((block_k, num_heads * dv), v.dtype),
                    # The pipeline's stages.
                    pltpu.VMEM(
                        (_INPUT_STAGES, query_group_rows, num_heads * dqk), q.dtype
                    ),
                    pltpu.VMEM((_INPUT_STAGES, block_k, num_heads * dqk), k.dtype),
                    pltpu.VMEM((_INPUT_STAGES, block_k, num_heads * dv), v.dtype),
                    pltpu.VMEM(
                        (2, query_group_rows + _ALIGNMENT_ROWS, num_heads * dv), q.dtype
                    ),
                    *(pltpu.SemaphoreType.DMA((_INPUT_STAGES,)),) * 3,
                    pltpu.SemaphoreType.DMA((2,)),
                ),
            ),
            compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_FWD_VMEM_LIMIT),
            name="pallas_jagged_hstu_attention_fwd_pipelined",
        )(*scalar_args, *groups, *steps, *windows, flags, *hbm_args)
    output = _zero_unvisited_tail(output, seq_offsets)
    return output[: q.shape[0]].reshape(q.shape[0], num_heads, dv)


def _silu_grad(x: jax.Array) -> jax.Array:
    sigmoid = jax.nn.sigmoid(x)
    return sigmoid * (1.0 + x * (1.0 - sigmoid))


def _tile_config(
    block_k: int | None,
    block_q: int | None,
    query_tiles_per_program: int | None,
    *,
    max_seq_len: int,
    backward: bool,
) -> tuple[int, int, int]:
    """Fill unset tile sizes from ``RECIR_HSTU_BLOCK`` (block_q = block_k) and
    ``RECIR_HSTU_QUERY_TILES`` / ``RECIR_HSTU_QUERY_TILES_BWD``, else the defaults.

    ``RECIR_HSTU_BLOCK`` may list several blocks (``640,512``): each call takes the
    one that pads ``max_seq_len`` least, the first listed on ties.
    """
    blocks = os.environ.get("RECIR_HSTU_BLOCK", str(_DEFAULT_BLOCK)).split(",")
    block = min((int(b) for b in blocks), key=lambda b: -(-max_seq_len // b) * b)
    if backward:
        tiles = int(
            os.environ.get(
                "RECIR_HSTU_QUERY_TILES_BWD", _DEFAULT_BACKWARD_QUERY_TILES_PER_PROGRAM
            )
        )
    else:
        tiles = int(
            os.environ.get("RECIR_HSTU_QUERY_TILES", _DEFAULT_QUERY_TILES_PER_PROGRAM)
        )
    return (
        block if block_k is None else block_k,
        block if block_q is None else block_q,
        tiles if query_tiles_per_program is None else query_tiles_per_program,
    )


def _tanh_silu_enabled() -> bool:
    """``RECIR_HSTU_TANH_SILU=1``: SiLU as ``h + h * tanh(h)`` with ``h = x / 2``.

    The logistic in ``jax.nn.silu`` dominates the VPU-bound kernels; the tanh form
    is one EUP op and two VPU ops, and the 1/n and alpha scales then move from
    every score to the output tile. Rounding differs from the default path
    (error against float64 is no larger), so it is opt-in.
    """
    value = os.environ.get("RECIR_HSTU_TANH_SILU", "0")
    if value not in ("0", "1"):
        raise ValueError(f"Invalid RECIR_HSTU_TANH_SILU: {value!r}")
    return value == "1"


def _fused_backward_enabled() -> bool:
    """``RECIR_HSTU_FUSED_BWD=1``: one backward program for single-block layers.

    When every sequence fits one tile, the dK/dV program already holds the
    scores and dP that the dQ program recomputes, so one program can emit all
    three gradients. dK and dV are unchanged; dQ is rounded differently because
    the dQ program pre-scales K and dO in bf16, so it is opt-in.
    """
    value = os.environ.get("RECIR_HSTU_FUSED_BWD", "0")
    if value not in ("0", "1"):
        raise ValueError(f"Invalid RECIR_HSTU_FUSED_BWD: {value!r}")
    return value == "1"


def _fused_backward_vmem_bytes(
    *,
    num_heads: int,
    dqk: int,
    dv: int,
    block_q: int,
    block_k: int,
    padded_seq_len: int,
    itemsize: int,
    max_attn_len: int = 0,
) -> int:
    """VMEM the multi-block fused backward needs: its scratch, its pipeline
    buffers and the f32 ``[H, block_q, block_k]`` temporaries of a query tile,
    ``[H, 128, block_k]`` with a band, which runs in 128-row query strips.

    Only the sequence's dQ accumulator grows with the layer, so a long enough
    layer cannot fit ``_FUSED_BACKWARD_VMEM_LIMIT`` and takes the unfused path.
    """
    row = num_heads * (dqk + dv) * itemsize
    kv_stages = 2 * (block_k + _ALIGNMENT_ROWS) * row
    q_pipeline = 2 * (block_q + _ALIGNMENT_ROWS) * row
    dkv_tiles = 3 * block_k * row + block_k * num_heads * (dqk + dv) * 4
    dq_pipeline = 2 * block_q * num_heads * dqk * itemsize
    dq_accumulator = num_heads * padded_seq_len * dqk * 4
    score_rows = min(block_q, _QUERY_STRIP_ROWS) if max_attn_len else block_q
    temporaries = _FUSED_BACKWARD_SCORE_TILES * num_heads * score_rows * block_k * 4
    return (
        kv_stages + q_pipeline + dkv_tiles + dq_pipeline + dq_accumulator + temporaries
    )


def _tanh_silu_grad_x2(h: jax.Array, t: jax.Array) -> jax.Array:
    """``2 * silu'(2h)`` given ``t = tanh(h)``."""
    return 1.0 + t + h * (1.0 - t * t)


def _bf16_elementwise_enabled() -> bool:
    """``RECIR_HSTU_BF16_ELEMENTWISE=1``: the tanh-SiLU per-score chain in bf16.

    With ``RECIR_HSTU_TANH_SILU=1`` the scores are scaled in f32 and rounded to
    bf16 once; tanh, the weights, SiLU's gradient and dS = dP * gradient are
    then bf16, the precision the weights and dS take anyway for the matmuls
    that use them. On v7x bf16 vregs hold twice the values, so the chain, the
    kernels' VPU work, costs about half (6144 rows/host, a 3554-long layer:
    backward 19.7 -> 18.6 ms, 17.6 ms with 256-row strips). It adds a few bf16
    roundings per score (attention outputs and gradients: about 0.4% relative
    RMS), so it is opt-in.
    """
    value = os.environ.get("RECIR_HSTU_BF16_ELEMENTWISE", "0")
    if value not in ("0", "1"):
        raise ValueError(f"Invalid RECIR_HSTU_BF16_ELEMENTWISE: {value!r}")
    return value == "1"


def _tanh_silu_scores(
    scores: jax.Array, scale: float
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``(h, t, h + h * t)`` for ``h = scores * scale`` and ``t = tanh(h)``: the
    tanh-SiLU weights before the output scales, in bf16 under
    ``RECIR_HSTU_BF16_ELEMENTWISE``."""
    h = scores * scale if scale != 1.0 else scores
    if _bf16_elementwise_enabled():
        h = h.astype(jnp.bfloat16)
    t = jnp.tanh(h)
    return h, t, h + h * t


def _tanh_silu_ds(dp: jax.Array, h: jax.Array, t: jax.Array) -> jax.Array:
    """dS before the output scales, from dP and ``_tanh_silu_scores``' h and t
    (in their dtype)."""
    return dp.astype(h.dtype) * _tanh_silu_grad_x2(h, t)


def _skip_past_end() -> str:
    """``RECIR_HSTU_SKIP_PAST_END``: in the fused backward of layers longer than
    a block, skip the diagonal tiles' query strips that start past their
    sequence's end (``1``; they add exact zeros, so results are bit-identical),
    and with ``split`` also run query tiles that end past it as
    `_SKIP_SPLIT_ROWS`-row strips, skipping those past the end. A long layer's
    sequences mostly end inside a tile (about 1/3 of RankFM's 768 per device are
    shorter than one), so the backward computes up to 1.8x the causal scores:
    at 6144 rows/host a 3554-long layer's backward takes 17.6 ms, 17.1 with
    ``1`` and 15.8 with ``split``. Split tiles sum dK and dV over strips, so
    ``split`` is not bit-identical (about 6e-6 relative RMS)."""
    value = os.environ.get("RECIR_HSTU_SKIP_PAST_END", "0")
    if value not in ("0", "1", "split"):
        raise ValueError(f"Invalid RECIR_HSTU_SKIP_PAST_END: {value!r}")
    return value


_SKIP_SPLIT_ROWS = 256
# Row counts below a block to which the long-layer forward's whole tiles cut the
# rows past their sequence's end, per block. Mosaic sums each row of a 640-key
# tile over the keys in the same order for 384, 512 and 640 query rows (per MXU
# halves of the keys, accumulated in its result buffer), but in 128-key pieces
# for 256 rows or fewer, which rounds differently.
# Row counts to which the long-layer forward's whole tiles cut the rows past
# their sequence's end, per tile rows. Fewer than 384 rows change how Mosaic
# sums a strip's weighted values (results differ in the last bits).
_FWD_PAST_END_ROWS = {640: (384, 512)}


def _fwd_past_end_rows(block_q: int) -> list[int]:
    """The row counts (ascending, the last ``block_q``) to which the long-layer
    forward's whole tiles cut the rows past their sequence's end."""
    counts = set(_FWD_PAST_END_ROWS.get(block_q, ()))
    return sorted(c for c in counts | {block_q} if 0 < c <= block_q)


def _keys_precede_queries(kv_start, block_k: int, query_start, max_id) -> Any:
    """Whether the whole key tile is history strictly before the query tile.

    Then every (query, key) pair passes the causal and target test, and keys are
    below ``length``; only queries at or past ``length`` can still be invalid.
    """
    kv_end = kv_start + block_k
    return (kv_end <= query_start) & (kv_end <= max_id)


def _attention_mask(
    query_start, block_q: int, key_positions, key_ids, max_id, length, band=None
):
    query_positions = query_start + jnp.arange(block_q, dtype=jnp.int32)
    query_ids = jnp.minimum(query_positions, max_id)
    causal = (query_ids[:, None] - key_ids[None, :]) > 0
    diagonal = query_positions[:, None] == key_positions[None, :]
    valid = (
        (causal | diagonal)
        & (query_positions[:, None] < length)
        & (key_positions[None, :] < length)
    )
    if band is not None:
        valid = valid & _in_band(query_positions[:, None], key_positions[None, :], band)
    return valid


def _first_global_row(first_target, full_attn_size: int, first_row=0):
    """The first row the semi-local mask leaves causal (hammer's
    ``full_attn_size``): the last ``full_attn_size`` history rows and the
    targets see their whole causal prefix; ``first_row`` is the sequence's."""
    return jnp.maximum(first_target - full_attn_size, first_row)


def _in_band(query_rows, key_rows, band):
    """The pairs the semi-local mask keeps on top of the causal one, ``band``
    being (first global row, ``max_attn_len``): a row before the global rows
    sees only the ``max_attn_len`` rows before it, and itself."""
    first_global, max_attn_len = band
    return (query_rows >= first_global) | (query_rows - key_rows <= max_attn_len)


def _band_first_kv_block(query_first, query_end, band, block_k: int):
    """The first KV block that query rows ``[query_first, query_end)`` see under
    the semi-local ``band``: 0 if one of them is a global row, else the block of
    the key ``max_attn_len`` rows before the first."""
    first_global, max_attn_len = band
    return jnp.where(
        query_end > first_global,
        0,
        jnp.maximum(query_first - max_attn_len, 0) // block_k,
    )


def _band_tile(query_first, query_end, key_first, block_k: int, band):
    """For the query rows ``[query_first, query_end)`` against the key tile
    from ``key_first`` under the semi-local ``band``: (whether a row may see a
    key of the tile, whether every local row sees every key of it at or before
    itself). Local rows see back ``max_attn_len`` rows; global rows see all."""
    first_global, max_attn_len = band
    reaches = (query_end > first_global) | (
        key_first + block_k + max_attn_len > query_first
    )
    covers = (query_first >= first_global) | (
        key_first + max_attn_len >= jnp.minimum(query_end, first_global) - 1
    )
    return reaches, covers


def _semi_local_strips(
    q_stage_ref,
    k_stage_ref,
    v_stage_ref,
    output_acc_ref,
    *,
    group_first,
    group_end,
    key_first,
    first_target,
    band,
    alpha: float,
    inv_n,
    tanh_silu: bool,
    num_heads: int,
) -> None:
    """Accumulate the semi-local attention of query rows ``[group_first,
    group_end)`` (stage rows, staged from ``group_first`` in ``q_stage_ref``)
    against the key block staged in ``k_stage_ref`` / ``v_stage_ref`` from
    stage row ``key_first``, into ``output_acc_ref``.

    Two loops over the 128-row query strips that see the block:
    - a strip of local rows only (``band``) runs against the lane-aligned keys
      of its band within the block, the same width for every strip;
    - a strip holding a global row runs against the whole block, masked.
    Each loop body is one strip's code, so the program stays small however many
    strips a block has.
    """
    strip = _QUERY_STRIP_ROWS
    block_k = k_stage_ref.shape[0]
    band_keys = _band_keys(band[1], block_k)
    first, band_last, global_first, last = _band_strip_ranges(
        group_first, group_end, key_first, block_k, band
    )

    def _strip(index, key_lo, keys: int) -> None:
        query_row = index * strip
        query_offset = pl.multiple_of(query_row - group_first, strip)
        q = _split_heads(q_stage_ref[pl.ds(query_offset, strip), :], num_heads)
        k, v = (
            _split_heads(ref[pl.ds(key_lo, keys), :], num_heads)
            for ref in (k_stage_ref, v_stage_ref)
        )
        scores = jax.lax.dot(
            q,
            k,
            dimension_numbers=(((2,), (2,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
        if tanh_silu:
            _, _, weights = _tanh_silu_scores(scores, 0.5 * alpha)
        else:
            weights = jax.nn.silu(scores * alpha) * inv_n
        valid = _causal_stage_mask(
            query_row, strip, keys, first_target, key_first + key_lo, band
        )
        weights = cast(Any, jnp.where(valid[None, :, :], weights, 0)).astype(v.dtype)
        update = jax.lax.dot(
            weights,
            v,
            dimension_numbers=(((2,), (1,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
        rows = pl.ds(query_offset, strip)
        output_acc_ref[:, rows, :] = output_acc_ref[:, rows, :] + update

    def _band_strip(index, carry):
        key_lo = _band_key_window(index * strip, key_first, band[1], band_keys, block_k)
        _strip(index, key_lo, band_keys)
        return carry

    def _global_strip(index, carry):
        _strip(index, 0, block_k)
        return carry

    jax.lax.fori_loop(first, band_last, _band_strip, None)
    jax.lax.fori_loop(global_first, last, _global_strip, None)


def _band_key_window(query_row, key_first, max_attn_len: int, keys: int, block_k: int):
    """The first key of the ``keys``-wide window, within the key block from
    ``key_first``, that holds every key of the block in the band of the 128-row
    query strip from ``query_row``: the strip's lane-aligned band, clipped to the
    block."""
    band_first = (
        jnp.maximum(query_row - max_attn_len, 0) // _QUERY_STRIP_ROWS
    ) * _QUERY_STRIP_ROWS
    key_lo = jnp.clip(band_first - key_first, 0, block_k - keys)
    return pl.multiple_of(key_lo, _QUERY_STRIP_ROWS)


def _band_strip_ranges(query_first, query_end, key_first, block_k: int, band):
    """The 128-row query strips of rows ``[query_first, query_end)`` that see
    the key block from ``key_first``, as (first, end of the strips of local rows
    only, first strip holding a global row, end): local strips up to the last
    whose band reaches the block, global strips from the block on."""
    first_global, max_attn_len = band
    strip = _QUERY_STRIP_ROWS
    first = jnp.maximum(query_first // strip, key_first // strip)
    last = _cdiv(query_end, strip)
    first_global_strip = first_global // strip
    band_last = jnp.minimum(
        jnp.minimum(last, first_global_strip),
        _cdiv(key_first + block_k + max_attn_len, strip),
    )
    return first, band_last, jnp.maximum(first, first_global_strip), last


def _band_keys(max_attn_len: int, block_k: int) -> int:
    """The keys a 128-row strip of local rows needs in a key block: its band,
    widened to whole lanes, at most the block."""
    return min(block_k, _QUERY_STRIP_ROWS * (1 + -(-max_attn_len // _QUERY_STRIP_ROWS)))


def _semi_local_backward_strips(
    q_stage_ref,
    do_stage_ref,
    k_masked_ref,
    v_stage_ref,
    dk_acc_ref,
    dv_acc_ref,
    dq_acc_ref,
    *,
    query_first,
    query_end,
    key_first,
    first_target,
    band,
    alpha: float,
    inv_n,
    tanh_silu: bool,
    num_heads: int,
) -> None:
    """``_semi_local_strips`` for the fused backward: accumulate dK and dV of
    the key block staged from stage row ``key_first``, and dQ of query rows
    ``[query_first, query_end)`` (staged from ``query_first``), over the query
    strips that see the block. Q, dO (in place) and K (``k_masked_ref``) are
    zeroed outside the sequence, as in ``_jagged_bwd_fused_kernel``."""
    strip = _QUERY_STRIP_ROWS
    block_k = k_masked_ref.shape[0]
    band_keys = _band_keys(band[1], block_k)
    first, band_last, global_first, last = _band_strip_ranges(
        query_first, query_end, key_first, block_k, band
    )

    def _strip(index, key_lo, keys: int) -> None:
        query_row = index * strip
        query_offset = pl.multiple_of(query_row - query_first, strip)
        q, do = (
            _split_heads(ref[pl.ds(query_offset, strip), :], num_heads)
            for ref in (q_stage_ref, do_stage_ref)
        )
        k = _split_heads(k_masked_ref[pl.ds(key_lo, keys), :], num_heads)
        v = _split_heads(v_stage_ref[pl.ds(key_lo, keys), :], num_heads)
        scores = jax.lax.dot(
            q,
            k,
            dimension_numbers=(((2,), (2,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
        if tanh_silu:
            h, t, weights = _tanh_silu_scores(scores, 0.5 * alpha)
            score_grad = _tanh_silu_grad_x2(h, t)
        else:
            scaled_scores = scores * alpha
            weights = jax.nn.silu(scaled_scores) * inv_n
            score_grad = _silu_grad(scaled_scores)
        valid = _causal_stage_mask(
            query_row, strip, keys, first_target, key_first + key_lo, band
        )
        weights = jnp.where(valid[None, :, :], weights, 0)
        dv_update = jax.lax.dot(
            cast(Any, weights).astype(do.dtype),
            do,
            dimension_numbers=(((1,), (1,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
        dp = jax.lax.dot(
            do,
            v,
            dimension_numbers=(((2,), (2,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
        ds = dp.astype(score_grad.dtype) * score_grad
        if not tanh_silu:
            ds = ds * inv_n
        ds = cast(Any, jnp.where(valid[None, :, :], ds, 0)).astype(q.dtype)
        dk_update = jax.lax.dot(
            ds,
            q,
            dimension_numbers=(((1,), (1,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
        dq_update = jax.lax.dot(
            ds,
            k,
            dimension_numbers=(((2,), (1,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
        if not tanh_silu:
            dk_update = alpha * dk_update
            dq_update = alpha * dq_update
        key_rows = pl.ds(key_lo, keys)
        dk_acc_ref[:, key_rows, :] = dk_acc_ref[:, key_rows, :] + dk_update
        dv_acc_ref[:, key_rows, :] = dv_acc_ref[:, key_rows, :] + dv_update
        dq_rows = pl.ds(pl.multiple_of(query_row, strip), strip)
        dq_acc_ref[:, dq_rows, :] = dq_acc_ref[:, dq_rows, :] + dq_update

    def _band_strip(index, carry):
        key_lo = _band_key_window(index * strip, key_first, band[1], band_keys, block_k)
        _strip(index, key_lo, band_keys)
        return carry

    def _global_strip(index, carry):
        _strip(index, 0, block_k)
        return carry

    jax.lax.fori_loop(first, band_last, _band_strip, None)
    jax.lax.fori_loop(global_first, last, _global_strip, None)


def _band_query_blocks(key_first, block_k: int, block_q: int, end, band):
    """The query blocks that see key rows ``[key_first, key_first + block_k)``
    under the semi-local ``band``, as (count, index -> query block): the blocks
    from the keys' own up to the last whose local rows reach back to them, then
    the blocks holding global rows past those. Rows run to ``end``."""
    first_global, max_attn_len = band
    first = key_first // block_q
    last = _cdiv(end, block_q)
    band_end = jnp.minimum(_cdiv(key_first + block_k + max_attn_len, block_q), last)
    global_first = jnp.maximum(first_global // block_q, band_end)
    num_band = band_end - first
    num_global = jnp.where(first_global < end, jnp.maximum(last - global_first, 0), 0)

    def block(index):
        return jnp.where(
            index < num_band, first + index, global_first + index - num_band
        )

    return num_band + num_global, block


def _jagged_bwd_dq_kernel(  # noqa: C901
    seq_offsets_ref,
    aligned_offsets_ref,
    num_targets_ref,
    attn_scale_ref,
    q_hbm_ref,
    k_hbm_ref,
    v_hbm_ref,
    do_hbm_ref,
    dq_hbm_ref,
    q_stage_ref,
    do_stage_ref,
    dq_acc_ref,
    dq_tile_ref,
    q_t_ref,
    do_t_ref,
    dma_sems,
    *,
    alpha: float,
    block_k: int,
    block_q: int,
    query_tiles_per_program: int,
    tanh_silu: bool = False,
    max_attn_len: int = 0,
    full_attn_size: int = 0,
) -> None:
    sequence = pl.program_id(0)
    query_group = pl.program_id(1)
    start = seq_offsets_ref[sequence]
    end = seq_offsets_ref[sequence + 1]
    length = end - start
    num_targets = num_targets_ref[sequence]
    inv_n = attn_scale_ref[0]
    # With tanh SiLU, K is scaled by alpha / 2 so scores are h = x / 2 directly,
    # dO by inv_n / 2 to absorb silu' = (1 + t + h (1 - t^2)) / 2, and dQ doubled
    # at the end; both halvings are exact.
    k_scale = 0.5 * alpha if tanh_silu else alpha
    do_scale = 0.5 * inv_n if tanh_silu else inv_n

    aligned_start, prefix, _ = _aligned_sequence_window(start, length)
    query_group_rows = block_q * query_tiles_per_program
    query_group_start = query_group * query_group_rows

    # A program past the end of its sequence has nothing to compute or write.
    @pl.when(query_group_start < length)
    def _query_group() -> None:
        q_stage_rows = query_group_rows + _ALIGNMENT_ROWS
        kv_stage_rows = block_k + _ALIGNMENT_ROWS

        dq_acc_ref[...] = jnp.zeros_like(dq_acc_ref)

        q_read_cap = max(q_hbm_ref.shape[0] - q_stage_rows, 0)
        q_raw_start = aligned_start + query_group_start
        q_read_start = jnp.clip(q_raw_start, 0, q_read_cap)
        q_prefix = prefix + (q_raw_start - q_read_start)

        copies = (
            pltpu.make_async_copy(
                q_hbm_ref.at[pl.ds(q_read_start, q_stage_rows), :, :],
                q_stage_ref.at[pl.ds(0, q_stage_rows), :, :],
                dma_sems.at[0],
            ),
            pltpu.make_async_copy(
                do_hbm_ref.at[pl.ds(q_read_start, q_stage_rows), :, :],
                do_stage_ref.at[pl.ds(0, q_stage_rows), :, :],
                dma_sems.at[1],
            ),
        )
        for copy in copies:
            copy.start()
        for copy in copies:
            copy.wait()

        q_t_ref[...] = jnp.swapaxes(
            q_stage_ref[pl.ds(q_prefix, query_group_rows), :, :], 0, 1
        )
        do_t_ref[...] = (
            jnp.swapaxes(do_stage_ref[pl.ds(q_prefix, query_group_rows), :, :], 0, 1)
            * do_scale
        ).astype(do_t_ref.dtype)

        # A negative count would put max_id past length, and the mask skip in
        # _keys_precede_queries reads that as the next sequence's keys being history.
        max_id = length - jnp.maximum(num_targets, 0)
        band = None
        first_kv_block = None
        if max_attn_len:
            # Local rows stream the KV blocks from ``max_attn_len`` rows back.
            band = (
                _first_global_row(max_id, full_attn_size),
                max_attn_len,
            )
            first_kv_block = _band_first_kv_block(
                query_group_start,
                jnp.minimum(query_group_start + query_group_rows, length),
                band,
                block_k,
            )

        def _kv_block(index):
            return index if first_kv_block is None else first_kv_block + index

        def _accumulate(k_stage_ref, v_stage_ref) -> None:
            kv_block = _kv_block(pl.program_id(0))
            kv_start = kv_block * block_k
            key_positions = kv_start + jnp.arange(block_k, dtype=jnp.int32)
            key_ids = jnp.minimum(key_positions, max_id)
            k_tile = (
                _head_major_rows(k_stage_ref, prefix, block_k, kv_start, length)
                * k_scale
            ).astype(k_stage_ref.dtype)
            v_tile = jnp.swapaxes(
                v_stage_ref[pl.ds(prefix, block_k), :, :],
                0,
                1,
            )

            for query_tile in range(query_tiles_per_program):
                query_offset = query_tile * block_q
                query_start = query_group_start + query_offset
                query_end = jnp.minimum(query_start + block_q, length)
                active = (query_start < length) & (kv_start < query_end)
                # Rows past ``length`` are dropped by the final store, as in forward.
                interior = _keys_precede_queries(kv_start, block_k, query_start, max_id)
                if band is not None:
                    reaches, covers = _band_tile(
                        query_start, query_end, kv_start, block_k, band
                    )
                    active = active & reaches
                    interior = interior & covers

                def _accumulate_query_tile(
                    masked: bool,
                    query_offset=query_offset,
                    query_start=query_start,
                ) -> None:
                    q_tile = q_t_ref[:, pl.ds(query_offset, block_q), :]
                    do_tile = do_t_ref[:, pl.ds(query_offset, block_q), :]
                    scores = jax.lax.dot(
                        q_tile,
                        k_tile,
                        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                        preferred_element_type=jnp.float32,
                    )
                    dp = jax.lax.dot(
                        do_tile,
                        v_tile,
                        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                        preferred_element_type=jnp.float32,
                    )
                    if tanh_silu:
                        h, t, _ = _tanh_silu_scores(scores, 1.0)
                        ds = _tanh_silu_ds(dp, h, t)
                    else:
                        ds = dp * _silu_grad(scores)
                    if masked:
                        valid = _attention_mask(
                            query_start,
                            block_q,
                            key_positions,
                            key_ids,
                            max_id,
                            length,
                            band,
                        )
                        ds = jnp.where(valid[None, :, :], ds, 0)
                    dq_update = jax.lax.dot(
                        cast(Any, ds).astype(k_tile.dtype),
                        k_tile,
                        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                        preferred_element_type=jnp.float32,
                    )
                    dq_acc_ref[:, pl.ds(query_offset, block_q), :] = (
                        dq_acc_ref[:, pl.ds(query_offset, block_q), :] + dq_update
                    )

                pl.when(active & interior)(
                    functools.partial(_accumulate_query_tile, False)
                )
                pl.when(active & ~interior)(
                    functools.partial(_accumulate_query_tile, True)
                )

        def _kv_window(kv_block):
            kv_aligned_start = pl.multiple_of(
                aligned_start + _kv_block(kv_block) * block_k,
                _ALIGNMENT_ROWS,
            )
            # A window past the buffer makes emit_pipeline read a row beyond it.
            size = jnp.minimum(kv_stage_rows, k_hbm_ref.shape[0] - kv_aligned_start)
            return pl.ds(kv_aligned_start, size), 0, 0

        query_group_end = jnp.minimum(query_group_start + query_group_rows, length)
        causal_upper = _cdiv(query_group_end, block_k)
        if first_kv_block is not None:
            causal_upper = causal_upper - first_kv_block
        kv_input_specs = (
            pl.BlockSpec(
                (
                    pl.BoundedSlice(kv_stage_rows),
                    q_hbm_ref.shape[1],
                    q_hbm_ref.shape[2],
                ),
                _kv_window,
                memory_space=pltpu.VMEM,
                pipeline_mode=pl.Buffered(buffer_count=2),
            ),
            pl.BlockSpec(
                (
                    pl.BoundedSlice(kv_stage_rows),
                    v_hbm_ref.shape[1],
                    v_hbm_ref.shape[2],
                ),
                _kv_window,
                memory_space=pltpu.VMEM,
                pipeline_mode=pl.Buffered(buffer_count=2),
            ),
        )
        pltpu.emit_pipeline(
            _accumulate,
            grid=(causal_upper,),
            in_specs=kv_input_specs,
            dimension_semantics=(pltpu.ARBITRARY,),
        )(
            k_hbm_ref,
            v_hbm_ref,
        )

        query_positions = query_group_start + jnp.arange(
            query_group_rows, dtype=jnp.int32
        )
        dq = jnp.where(
            query_positions[None, :, None] < length,
            dq_acc_ref[...] * 2.0 if tanh_silu else dq_acc_ref[...],
            0,
        )
        dq_tile_ref[...] = jnp.swapaxes(cast(Any, dq).astype(dq_tile_ref.dtype), 0, 1)

        def _emit_dq(dst_ref) -> None:
            dst_ref[...] = dq_tile_ref[...]

        def _dq_window(_):
            rows = dq_hbm_ref.shape[0]
            start = jnp.clip(
                seq_offsets_ref[sequence] + query_group_start, 0, max(rows - 1, 0)
            )
            size = jnp.clip(
                jnp.minimum(length - query_group_start, rows - start),
                0,
                query_group_rows,
            )
            return pl.ds(start, size), 0, 0

        pltpu.emit_pipeline(
            _emit_dq,
            grid=(1,),
            out_specs=(
                pl.BlockSpec(
                    (
                        pl.BoundedSlice(query_group_rows),
                        dq_hbm_ref.shape[1],
                        dq_hbm_ref.shape[2],
                    ),
                    _dq_window,
                    memory_space=pltpu.VMEM,
                ),
            ),
        )(dq_hbm_ref)


def _jagged_bwd_dkv_kernel(  # noqa: C901
    seq_offsets_ref,
    aligned_offsets_ref,
    num_targets_ref,
    attn_scale_ref,
    q_hbm_ref,
    k_hbm_ref,
    v_hbm_ref,
    do_hbm_ref,
    dk_hbm_ref,
    dv_hbm_ref,
    k_stage_ref,
    v_stage_ref,
    dk_acc_ref,
    dv_acc_ref,
    dk_tile_ref,
    dv_tile_ref,
    dma_sems,
    *,
    alpha: float,
    block_k: int,
    block_q: int,
    tanh_silu: bool = False,
    max_attn_len: int = 0,
    full_attn_size: int = 0,
) -> None:
    sequence = pl.program_id(0)
    kv_block = pl.program_id(1)
    start = seq_offsets_ref[sequence]
    end = seq_offsets_ref[sequence + 1]
    length = end - start
    num_targets = num_targets_ref[sequence]
    inv_n = attn_scale_ref[0]

    aligned_start, prefix, _ = _aligned_sequence_window(start, length)
    kv_start = kv_block * block_k
    kv_stage_rows = block_k + _ALIGNMENT_ROWS
    q_stage_rows = block_q + _ALIGNMENT_ROWS

    # A KV block past the end of its sequence has nothing to compute or write.
    @pl.when(kv_start < length)
    def _kv_block() -> None:
        dk_acc_ref[...] = jnp.zeros_like(dk_acc_ref)
        dv_acc_ref[...] = jnp.zeros_like(dv_acc_ref)

        kv_read_cap = max(k_hbm_ref.shape[0] - kv_stage_rows, 0)
        kv_raw_start = aligned_start + kv_start
        kv_read_start = jnp.clip(kv_raw_start, 0, kv_read_cap)
        kv_prefix = prefix + (kv_raw_start - kv_read_start)

        copies = (
            pltpu.make_async_copy(
                k_hbm_ref.at[pl.ds(kv_read_start, kv_stage_rows), :, :],
                k_stage_ref.at[pl.ds(0, kv_stage_rows), :, :],
                dma_sems.at[0],
            ),
            pltpu.make_async_copy(
                v_hbm_ref.at[pl.ds(kv_read_start, kv_stage_rows), :, :],
                v_stage_ref.at[pl.ds(0, kv_stage_rows), :, :],
                dma_sems.at[1],
            ),
        )
        for copy in copies:
            copy.start()
        for copy in copies:
            copy.wait()

        # A negative count would put max_id past length, and the mask skip in
        # _keys_precede_queries reads that as the next sequence's keys being history.
        max_id = length - jnp.maximum(num_targets, 0)
        key_positions = kv_start + jnp.arange(block_k, dtype=jnp.int32)
        key_ids = jnp.minimum(key_positions, max_id)
        k_tile = jnp.swapaxes(
            k_stage_ref[pl.ds(kv_prefix, block_k), :, :],
            0,
            1,
        )
        v_tile = jnp.swapaxes(
            v_stage_ref[pl.ds(kv_prefix, block_k), :, :],
            0,
            1,
        )
        first_query_block = kv_start // block_q
        num_query_blocks = _cdiv(length, block_q) - first_query_block
        band = None
        band_query_block = None
        if max_attn_len:
            band = (
                _first_global_row(max_id, full_attn_size),
                max_attn_len,
            )
            num_query_blocks, band_query_block = _band_query_blocks(
                kv_start, block_k, block_q, length, band
            )

        def _query_block(index):
            if band_query_block is None:
                return first_query_block + index
            return band_query_block(index)

        def _accumulate(q_stage_ref, do_stage_ref) -> None:
            query_block = _query_block(pl.program_id(0))
            query_start = query_block * block_q
            q_tile = _head_major_rows(q_stage_ref, prefix, block_q, query_start, length)
            do_tile = _head_major_rows(
                do_stage_ref, prefix, block_q, query_start, length
            )

            def _update(first: int, rows: int, keys: int) -> None:
                """Accumulate query rows [first, first + rows) of the block
                against keys [0, keys) of the KV tile."""
                q_rows = q_tile[:, first : first + rows, :]
                do_rows = do_tile[:, first : first + rows, :]
                k_keys, v_keys = k_tile[:, :keys, :], v_tile[:, :keys, :]
                scores = jax.lax.dot(
                    q_rows,
                    k_keys,
                    dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                    preferred_element_type=jnp.float32,
                )
                if tanh_silu:
                    # Scales move to the output tiles: dV = inv_n * sum(w dO) and
                    # dK = alpha * inv_n / 2 * sum(ds q).
                    h, t, weights = _tanh_silu_scores(scores, 0.5 * alpha)
                else:
                    scaled_scores = scores * alpha
                    weights = jax.nn.silu(scaled_scores) * inv_n

                    def _score_grad(dp: jax.Array) -> jax.Array:
                        return dp * _silu_grad(scaled_scores) * inv_n

                valid = _attention_mask(
                    query_start + first,
                    rows,
                    key_positions[:keys],
                    key_ids[:keys],
                    max_id,
                    length,
                    band,
                )
                weights = jnp.where(valid[None, :, :], weights, 0)
                dv_update = jax.lax.dot(
                    cast(Any, weights).astype(do_tile.dtype),
                    do_rows,
                    dimension_numbers=(((1,), (1,)), ((0,), (0,))),
                    preferred_element_type=jnp.float32,
                )
                dp = jax.lax.dot(
                    do_rows,
                    v_keys,
                    dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                    preferred_element_type=jnp.float32,
                )
                if tanh_silu:
                    ds = _tanh_silu_ds(dp, h, t)  # pyrefly: ignore
                else:
                    ds = dp * _silu_grad(scaled_scores) * inv_n  # pyrefly: ignore
                ds = cast(Any, jnp.where(valid[None, :, :], ds, 0)).astype(q_tile.dtype)
                dk_update = jax.lax.dot(
                    ds,
                    q_rows,
                    dimension_numbers=(((1,), (1,)), ((0,), (0,))),
                    preferred_element_type=jnp.float32,
                )
                if not tanh_silu:
                    dk_update = alpha * dk_update
                dk_acc_ref[:, :keys, :] = dk_acc_ref[:, :keys, :] + dk_update
                dv_acc_ref[:, :keys, :] = dv_acc_ref[:, :keys, :] + dv_update

            if block_q == block_k:
                # On the diagonal, a query sees only keys at or before it.
                diagonal = query_block == kv_block

                @pl.when(diagonal)
                def _diagonal() -> None:
                    for first, rows, keys in _query_strips(block_q):
                        _update(first, rows, keys)

                pl.when(~diagonal)(lambda: _update(0, block_q, block_k))
            else:
                _update(0, block_q, block_k)

        def _query_window(query_block):
            query_start = _query_block(query_block) * block_q
            query_aligned_start = pl.multiple_of(
                aligned_start + query_start,
                _ALIGNMENT_ROWS,
            )
            size = jnp.minimum(q_stage_rows, q_hbm_ref.shape[0] - query_aligned_start)
            return pl.ds(query_aligned_start, size), 0, 0

        query_input_specs = (
            pl.BlockSpec(
                (
                    pl.BoundedSlice(q_stage_rows),
                    q_hbm_ref.shape[1],
                    q_hbm_ref.shape[2],
                ),
                _query_window,
                memory_space=pltpu.VMEM,
                pipeline_mode=pl.Buffered(buffer_count=2),
            ),
            pl.BlockSpec(
                (
                    pl.BoundedSlice(q_stage_rows),
                    do_hbm_ref.shape[1],
                    do_hbm_ref.shape[2],
                ),
                _query_window,
                memory_space=pltpu.VMEM,
                pipeline_mode=pl.Buffered(buffer_count=2),
            ),
        )
        pltpu.emit_pipeline(
            _accumulate,
            grid=(num_query_blocks,),
            in_specs=query_input_specs,
            dimension_semantics=(pltpu.ARBITRARY,),
        )(
            q_hbm_ref,
            do_hbm_ref,
        )

        valid_key = key_positions[None, :, None] < length
        if tanh_silu:
            dk = jnp.where(valid_key, dk_acc_ref[...] * (0.5 * alpha * inv_n), 0)
            dv = jnp.where(valid_key, dv_acc_ref[...] * inv_n, 0)
        else:
            dk = jnp.where(valid_key, dk_acc_ref[...], 0)
            dv = jnp.where(valid_key, dv_acc_ref[...], 0)
        dk_tile_ref[...] = jnp.swapaxes(cast(Any, dk).astype(dk_tile_ref.dtype), 0, 1)
        dv_tile_ref[...] = jnp.swapaxes(cast(Any, dv).astype(dv_tile_ref.dtype), 0, 1)

        def _emit_dkv(dk_dst_ref, dv_dst_ref) -> None:
            dk_dst_ref[...] = dk_tile_ref[...]
            dv_dst_ref[...] = dv_tile_ref[...]

        def _kv_out_window(_):
            rows = dk_hbm_ref.shape[0]
            start = jnp.clip(seq_offsets_ref[sequence] + kv_start, 0, max(rows - 1, 0))
            size = jnp.clip(jnp.minimum(length - kv_start, rows - start), 0, block_k)
            return pl.ds(start, size), 0, 0

        pltpu.emit_pipeline(
            _emit_dkv,
            grid=(1,),
            out_specs=(
                pl.BlockSpec(
                    (
                        pl.BoundedSlice(block_k),
                        dk_hbm_ref.shape[1],
                        dk_hbm_ref.shape[2],
                    ),
                    _kv_out_window,
                    memory_space=pltpu.VMEM,
                ),
                pl.BlockSpec(
                    (
                        pl.BoundedSlice(block_k),
                        dv_hbm_ref.shape[1],
                        dv_hbm_ref.shape[2],
                    ),
                    _kv_out_window,
                    memory_space=pltpu.VMEM,
                ),
            ),
        )(dk_hbm_ref, dv_hbm_ref)


def _jagged_bwd_fused_kernel(  # noqa: C901
    seq_offsets_ref,
    aligned_offsets_ref,
    num_targets_ref,
    attn_scale_ref,
    block_sequence_ref,
    block_index_ref,
    num_blocks_ref,
    q_hbm_ref,
    k_hbm_ref,
    v_hbm_ref,
    do_hbm_ref,
    dk_hbm_ref,
    dv_hbm_ref,
    dq_hbm_ref,
    dk_acc_ref,
    dv_acc_ref,
    dq_acc_ref,
    dk_carry_ref,
    dv_carry_ref,
    dq_carry_ref,
    k_masked_ref,
    *,
    alpha: float,
    block_k: int,
    block_q: int,
    num_heads: int,
    tanh_silu: bool = False,
    max_attn_len: int = 0,
    full_attn_size: int = 0,
) -> None:
    """The backward for sequences longer than a block, on 2-D ``[rows, heads *
    dim]`` arrays in stage rows like ``_jagged_fwd_kernel``.

    The key blocks that hold rows of their sequence are one pipeline, in order:
    while one block computes, the next one's keys and values are staged and the
    previous one's dK and dV are written. ``block_sequence_ref[i]`` and
    ``block_index_ref[i]`` name the i-th block. A block computes dK and dV of
    key rows [key_first, key_first + block_k) of its sequence's stage against
    the query blocks that see them, and sums each query's dQ over the
    sequence's key blocks in ``dq_acc_ref``; the sequence's last block writes
    dQ. Each output hands its partial row groups on like the forward's.

    With ``max_attn_len`` (semi-local), a key block streams only the query
    blocks whose local rows reach back to it and those holding global rows
    (``_band_query_blocks``), and each query block runs
    ``_semi_local_backward_strips``: loops over its 128-row strips that see the
    key block, so no temporary is a whole tile's.
    """
    num_sequences = seq_offsets_ref.shape[0] - 1
    inv_n = attn_scale_ref[0]
    rows = _tile_rows(q_hbm_ref.shape[0])
    dim = dq_hbm_ref.shape[1] // num_heads

    def _block(index):
        """(sequence, key block, stage start, length, prefix, the block's first
        stage row) of the pipeline's ``index``-th block."""
        sequence = block_sequence_ref[index]
        kv_block = block_index_ref[index]
        stage_start, length, prefix = _stage_bits(seq_offsets_ref, sequence)
        return sequence, kv_block, stage_start, length, prefix, kv_block * block_k

    def _last(sequence):
        return seq_offsets_ref[sequence + 1] == seq_offsets_ref[num_sequences]

    _out_rows = _out_rows_bits

    def _kv_window(index):
        _, _, stage_start, _, _, key_first = _block(index)
        kv_start = stage_start + key_first
        return pl.ds(kv_start, jnp.minimum(block_k, rows - kv_start)), 0

    def _dkv_window(index):
        sequence, _, stage_start, length, prefix, key_first = _block(index)
        local_end = prefix + length - key_first
        return (
            pl.ds(
                stage_start + key_first, _out_rows(local_end, block_k, _last(sequence))
            ),
            0,
        )

    def _key_block(k_stage_ref, v_stage_ref, dk_ref, dv_ref) -> None:
        sequence, kv_block, stage_start, length, prefix, key_first = _block(
            pl.program_id(0)
        )
        end = prefix + length
        first_target = end - num_targets_ref[sequence]
        last = _last(sequence)
        # The accumulators need no zeroing: key block 0 starts each query's dQ
        # sum, and the diagonal query block (the first) each key's dK and dV
        # sums, as from zeroed accumulators (see ``_update``). Rows they never
        # reach are past the sequence's end, and written nowhere. The semi-local
        # strips only add, and skip key block 0 for local query blocks.
        if block_q != block_k or max_attn_len:
            dk_acc_ref[...] = jnp.zeros_like(dk_acc_ref)
            dv_acc_ref[...] = jnp.zeros_like(dv_acc_ref)
        if max_attn_len:

            @pl.when(kv_block == 0)
            def _clear_dq() -> None:
                dq_acc_ref[...] = jnp.zeros_like(dq_acc_ref)

        # Q, K and dO are zeroed outside the sequence, so the rows of the
        # neighbouring sequences, and the stale stage rows past the array's end,
        # add nothing to dQ, dK and dV. Q and dO are zeroed in place, and only
        # in the stages that hold a sequence boundary; K goes to a scratch
        # copy, since the pipeline reuses a K stage without refetching it when
        # the next key block has the same rows (a sequence ending in the first
        # rows of its last key block).
        k_masked_ref[...] = _sequence_rows(k_stage_ref, prefix - key_first, length)
        first_query_block = key_first // block_q
        num_query_blocks = _cdiv(end, block_q) - first_query_block
        band = None
        band_query_block = None
        if max_attn_len:
            band = (
                _first_global_row(first_target, full_attn_size, prefix),
                max_attn_len,
            )
            num_query_blocks, band_query_block = _band_query_blocks(
                key_first, block_k, block_q, end, band
            )

        def _query_block(index):
            if band_query_block is None:
                return first_query_block + index
            return band_query_block(index)

        def _accumulate(q_stage_ref, do_stage_ref) -> None:
            query_block = _query_block(pl.program_id(0))
            query_first = query_block * block_q
            query_end = end - query_first
            if (
                _skip_past_end() == "split"
                and _SKIP_SPLIT_ROWS % _strip_rows(False) == 0
            ):
                # Only the strips that start before the end are computed, and
                # each of them lies in one ``_SKIP_SPLIT_ROWS``-row window: the
                # rows past the end are zeroed in the end's window.
                _zero_stage_outside(
                    (q_stage_ref, do_stage_ref), (), prefix - query_first, query_end
                )
                for window in range(0, block_q, _SKIP_SPLIT_ROWS):
                    window_rows = min(_SKIP_SPLIT_ROWS, block_q - window)
                    in_window = (query_end > window) & (
                        query_end < window + window_rows
                    )

                    @pl.when(in_window)
                    def _zero_window(window=window, window_rows=window_rows) -> None:
                        row = window + jax.lax.broadcasted_iota(
                            jnp.int32, (window_rows, 1), 0
                        )
                        for ref in (q_stage_ref, do_stage_ref):
                            ref[window : window + window_rows, :] = jnp.where(
                                row < query_end,
                                ref[window : window + window_rows, :],
                                jnp.zeros((), ref.dtype),
                            )

            else:
                _zero_stage_outside(
                    (q_stage_ref, do_stage_ref),
                    (q_stage_ref, do_stage_ref),
                    prefix - query_first,
                    query_end,
                )
            q_dtype, do_dtype = q_stage_ref.dtype, do_stage_ref.dtype

            def _update(
                first: int,
                strip_rows: int,
                keys: int,
                masked: bool = True,
                fresh_keys: int | None = None,
            ) -> None:
                """Accumulate query rows [first, first + strip_rows) of the
                block against keys [0, keys) of the KV tile; ``masked=False``
                when every key is history before every query. On the diagonal,
                ``fresh_keys`` is where the keys that no earlier strip of the
                key block reached start."""
                q_rows = _split_heads(
                    q_stage_ref[first : first + strip_rows, :], num_heads
                )
                do_rows = _split_heads(
                    do_stage_ref[first : first + strip_rows, :], num_heads
                )
                k_keys = _split_heads(k_masked_ref[:keys, :], num_heads)
                v_keys = _split_heads(v_stage_ref[:keys, :], num_heads)
                scores = jax.lax.dot(
                    q_rows,
                    k_keys,
                    dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                    preferred_element_type=jnp.float32,
                )
                if tanh_silu:
                    # Scales move to the output tiles: dV = inv_n * sum(w dO) and
                    # dK = alpha * inv_n / 2 * sum(ds q).
                    h, t, weights = _tanh_silu_scores(scores, 0.5 * alpha)
                else:
                    scaled_scores = scores * alpha
                    weights = jax.nn.silu(scaled_scores) * inv_n

                    def _score_grad(dp: jax.Array) -> jax.Array:
                        return dp * _silu_grad(scaled_scores) * inv_n

                valid = (
                    _causal_stage_mask(
                        query_first + first, strip_rows, keys, first_target, key_first
                    )
                    if masked
                    else None
                )
                if valid is not None:
                    weights = jnp.where(valid[None, :, :], weights, 0)
                dv_update = jax.lax.dot(
                    cast(Any, weights).astype(do_dtype),
                    do_rows,
                    dimension_numbers=(((1,), (1,)), ((0,), (0,))),
                    preferred_element_type=jnp.float32,
                )
                dp = jax.lax.dot(
                    do_rows,
                    v_keys,
                    dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                    preferred_element_type=jnp.float32,
                )
                if tanh_silu:
                    ds = _tanh_silu_ds(dp, h, t)  # pyrefly: ignore
                else:
                    ds = dp * _silu_grad(scaled_scores) * inv_n  # pyrefly: ignore
                if valid is not None:
                    ds = jnp.where(valid[None, :, :], ds, 0)
                ds = cast(Any, ds).astype(q_dtype)
                dk_update = jax.lax.dot(
                    ds,
                    q_rows,
                    dimension_numbers=(((1,), (1,)), ((0,), (0,))),
                    preferred_element_type=jnp.float32,
                )
                dq_update = jax.lax.dot(
                    ds,
                    k_keys,
                    dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                    preferred_element_type=jnp.float32,
                )
                if not tanh_silu:
                    dk_update = alpha * dk_update
                    dq_update = alpha * dq_update
                dk_prev = dk_acc_ref[:, :keys, :]
                dv_prev = dv_acc_ref[:, :keys, :]
                if fresh_keys is not None:
                    key = jax.lax.broadcasted_iota(jnp.int32, (1, keys, 1), 1)
                    fresh = (key >= fresh_keys) & (query_block == kv_block)
                    dk_prev = jnp.where(fresh, jnp.zeros((), dk_prev.dtype), dk_prev)
                    dv_prev = jnp.where(fresh, jnp.zeros((), dv_prev.dtype), dv_prev)
                dk_acc_ref[:, :keys, :] = dk_prev + dk_update
                dv_acc_ref[:, :keys, :] = dv_prev + dv_update
                dq_rows = pl.ds(pl.multiple_of(query_first + first, 8), strip_rows)
                dq_prev = dq_acc_ref[:, dq_rows, :]
                dq_prev = jnp.where(
                    kv_block == 0, jnp.zeros((), dq_prev.dtype), dq_prev
                )
                dq_acc_ref[:, dq_rows, :] = dq_prev + dq_update

            if block_q == block_k:
                # On the diagonal, a query sees only keys at or before it. Below
                # it, a key tile that ends before the first target is history
                # every query sees.
                diagonal = query_block == kv_block
                history = key_first + block_k <= first_target
                skip = _skip_past_end()

                def _strips(strips, masked: bool = True) -> None:
                    """``_update`` per strip; with skipping, strips that start
                    past the sequence's end, whose rows are zero, are skipped."""
                    for first, strip_rows, keys in strips:
                        call = functools.partial(
                            _update, first, strip_rows, keys, masked
                        )
                        if first and skip != "0":
                            pl.when(query_first + first < end)(call)
                        else:
                            call()

                diagonal_strips = _query_strips(block_q)

                def _leading_strips(count: int) -> None:
                    fresh_keys = 0
                    for first, strip_rows, keys in diagonal_strips[:count]:
                        _update(first, strip_rows, keys, True, fresh_keys)
                        fresh_keys = keys

                if skip == "0":
                    pl.when(diagonal)(
                        functools.partial(_leading_strips, len(diagonal_strips))
                    )
                else:
                    # The strips that start before the end, as one region per
                    # count of strips, so that the scheduler overlaps one
                    # strip's matmuls with the previous one's tail.

                    for count in range(1, len(diagonal_strips) + 1):
                        fits = query_first + diagonal_strips[count - 1][0] < end
                        if count < len(diagonal_strips):
                            fits = fits & (
                                query_first + diagonal_strips[count][0] >= end
                            )
                        pl.when(diagonal & fits)(
                            functools.partial(_leading_strips, count)
                        )
                if skip == "split":
                    whole_tile = query_first + block_q <= end
                    split = [
                        (f, min(_SKIP_SPLIT_ROWS, block_q - f), block_k)
                        for f in range(0, block_q, _SKIP_SPLIT_ROWS)
                    ]
                    for rows_end, strips in ((whole_tile, None), (~whole_tile, split)):
                        for hist in (True, False):
                            when = (
                                ~diagonal & (history if hist else ~history) & rows_end
                            )
                            if strips is None:
                                pl.when(when)(
                                    functools.partial(
                                        _update, 0, block_q, block_k, not hist
                                    )
                                )
                            else:
                                pl.when(when)(
                                    functools.partial(_strips, strips, not hist)
                                )
                else:
                    pl.when(~diagonal & history)(
                        lambda: _update(0, block_q, block_k, masked=False)
                    )
                    pl.when(~diagonal & ~history)(lambda: _update(0, block_q, block_k))
            else:
                _update(0, block_q, block_k)

        def _accumulate_semi_local(q_stage_ref, do_stage_ref) -> None:
            assert band is not None
            query_first = _query_block(pl.program_id(0)) * block_q
            _zero_stage_outside(
                (q_stage_ref, do_stage_ref),
                (q_stage_ref, do_stage_ref),
                prefix - query_first,
                end - query_first,
            )
            _semi_local_backward_strips(
                q_stage_ref,
                do_stage_ref,
                k_masked_ref,
                v_stage_ref,
                dk_acc_ref,
                dv_acc_ref,
                dq_acc_ref,
                query_first=query_first,
                query_end=jnp.minimum(query_first + block_q, end),
                key_first=key_first,
                first_target=first_target,
                band=band,
                alpha=alpha,
                inv_n=inv_n,
                tanh_silu=tanh_silu,
                num_heads=num_heads,
            )

        def _query_window(query_block):
            query_start = pl.multiple_of(
                stage_start + _query_block(query_block) * block_q,
                _ALIGNMENT_ROWS,
            )
            return pl.ds(query_start, jnp.minimum(block_q, rows - query_start)), 0

        pltpu.emit_pipeline(
            _accumulate if band is None else _accumulate_semi_local,
            grid=(num_query_blocks,),
            in_specs=tuple(
                pl.BlockSpec(
                    (pl.BoundedSlice(block_q), ref.shape[1]),
                    _query_window,
                    memory_space=pltpu.VMEM,
                    pipeline_mode=pl.Buffered(buffer_count=2),
                )
                for ref in (q_hbm_ref, do_hbm_ref)
            ),
            dimension_semantics=(pltpu.ARBITRARY,),
        )(q_hbm_ref, do_hbm_ref)

        if tanh_silu:
            dk = dk_acc_ref[...] * (0.5 * alpha * inv_n)
            dv = dv_acc_ref[...] * inv_n
        else:
            dk = dk_acc_ref[...]
            dv = dv_acc_ref[...]
        local_end = end - key_first
        for out_ref, grad, carry_ref in (
            (dk_ref, dk, dk_carry_ref),
            (dv_ref, dv, dv_carry_ref),
        ):
            for head in range(num_heads):
                out_ref[:block_k, head * dim : (head + 1) * dim] = cast(
                    Any, grad[head]
                ).astype(out_ref.dtype)
            _carry_row_groups_bits(
                out_ref,
                carry_ref,
                prefix,
                local_end,
                starts=kv_block == 0,
                ends=local_end <= block_k,
                last=last,
            )

        dq_scale = 0.5 * alpha * inv_n if tanh_silu else 1.0

        def _emit_dq(dq_ref) -> None:
            query_block = pl.program_id(0)
            query_rows = pl.ds(pl.multiple_of(query_block * block_q, block_q), block_q)
            for head in range(num_heads):
                dq_ref[:block_q, head * dim : (head + 1) * dim] = cast(
                    Any, dq_acc_ref[head, query_rows, :] * dq_scale
                ).astype(dq_ref.dtype)
            dq_end = end - query_block * block_q
            _carry_row_groups_bits(
                dq_ref,
                dq_carry_ref,
                prefix,
                dq_end,
                starts=query_block == 0,
                ends=dq_end <= block_q,
                last=last,
            )

        def _dq_window(query_block):
            query_start = pl.multiple_of(
                stage_start + query_block * block_q, _ALIGNMENT_ROWS
            )
            dq_end = end - query_block * block_q
            return pl.ds(query_start, _out_rows(dq_end, block_q, last)), 0

        # The sequence's last key block writes its dQ.
        @pl.when(local_end <= block_k)
        def _write_dq() -> None:
            pltpu.emit_pipeline(
                _emit_dq,
                grid=(_cdiv(end, block_q),),
                out_specs=(
                    pl.BlockSpec(
                        (
                            pl.BoundedSlice(block_q + _ALIGNMENT_ROWS),
                            dq_hbm_ref.shape[1],
                        ),
                        _dq_window,
                        memory_space=pltpu.VMEM,
                    ),
                ),
            )(dq_hbm_ref)

    pltpu.emit_pipeline(
        _key_block,
        grid=(num_blocks_ref[0],),
        in_specs=tuple(
            pl.BlockSpec(
                (pl.BoundedSlice(block_k), ref.shape[1]),
                _kv_window,
                memory_space=pltpu.VMEM,
            )
            for ref in (k_hbm_ref, v_hbm_ref)
        ),
        out_specs=tuple(
            pl.BlockSpec(
                (pl.BoundedSlice(block_k + _ALIGNMENT_ROWS), ref.shape[1]),
                _dkv_window,
                memory_space=pltpu.VMEM,
            )
            for ref in (dk_hbm_ref, dv_hbm_ref)
        ),
    )(k_hbm_ref, v_hbm_ref, dk_hbm_ref, dv_hbm_ref)


# Per-sequence scalars of ``_single_block_pipeline``, in this order: stage
# start, input rows, output rows, and start, end and first target as stage rows.
_SCHEDULE_FIELDS = 6
# Sequences per step of the single-block pipelines (forward, backward), see
# ``_single_block_per_step``.
_SINGLE_BLOCK_PER_STEP = (4, 2)


def _single_block_per_step(backward: bool, sequence_bytes: int) -> int:
    """``RECIR_HSTU_SINGLE_BLOCK_PER_STEP``: sequences per step of the
    single-block pipelines (default: 4 forward, 2 backward, fewer if their
    buffers, ``sequence_bytes`` per sequence, would take more than 70% of
    ``_FUSED_BACKWARD_VMEM_LIMIT``).

    One step's sequences are one basic block, so the scheduler fills one
    sequence's matmul-bound and element-wise-bound phases with the others'
    work, and a step's DMA setup and pipeline ramp are shared. At 6144
    rows/host on v7x (768 sequences of up to 532 rows, 4 x 128 heads), one per
    step takes 1.24 ms forward and 2.83 ms backward, two 1.05 and 2.68, three
    1.02 and 2.63, four 1.01 and 2.62: the kernels then issue a matmul nearly
    every slot the MXUs allow. Each sequence takes its own VMEM buffers (about
    5 MB forward, 12 MB backward) and adds to the compile time.

    The results matched the one-sequence pipeline bit for bit for every
    setting tried except three backward steps with ``RECIR_HSTU_TANH_SILU=1``
    alone (f32 element-wise chain, 128-row strips), where a few dV values
    (5 of 9.2M) came out one bf16 ulp off: the compiler schedules the bigger
    block differently. Hence two backward."""
    value = os.environ.get("RECIR_HSTU_SINGLE_BLOCK_PER_STEP", "")
    if not value:
        fit = int(0.7 * _FUSED_BACKWARD_VMEM_LIMIT) // sequence_bytes
        return max(1, min(_SINGLE_BLOCK_PER_STEP[int(backward)], fit))
    if not value.isdigit() or int(value) <= 0:
        raise ValueError(f"Invalid RECIR_HSTU_SINGLE_BLOCK_PER_STEP: {value!r}")
    return int(value)


def _single_block_schedule(
    seq_offsets: jax.Array, num_targets: jax.Array, per_step: int, block: int
) -> jax.Array:
    """The per-sequence scalars of ``_single_block_pipeline``, computed by XLA
    so that the kernel only loads them: ``[_SCHEDULE_FIELDS * (S + per_step)]``
    int32, field-major, ``S`` the sequence count rounded up to ``per_step`` with
    zero-length sequences at the end, then ``per_step`` entries with empty
    windows, which stand for the steps before the first and after the last.

    A sequence's stage starts at the 8-aligned row at or before its start and
    takes the rows up to the end of the row group it ends in: the stage rows
    after it are stale, and the kernels zero K, V (and Q, dO in the backward)
    outside the sequence.

    Windows are capped at the stage and output buffers (``block`` and ``block +
    8`` rows): a sequence longer than the block (lengths are traced, not checked
    against ``max_seq_len``) then damages only its own rows, not the next
    sequence's buffers."""
    offsets = seq_offsets.astype(jnp.int32)
    targets = num_targets.astype(jnp.int32)
    pad = (-(offsets.shape[0] - 1)) % per_step
    if pad:
        offsets = jnp.concatenate((offsets, jnp.broadcast_to(offsets[-1:], (pad,))))
        targets = jnp.concatenate((targets, jnp.zeros((pad,), jnp.int32)))
    start, end = offsets[:-1], offsets[1:]
    align = jnp.int32(-_ALIGNMENT_ROWS)
    stage = start & align
    end_row = end - stage
    in_rows = (end_row + _SAFE_TAIL_ROWS) & align
    # A sequence writes up to the row group it ends in, which the next one
    # completes; the last one writes that group too.
    last = jnp.arange(start.shape[0], dtype=jnp.int32) == start.shape[0] - 1
    out_rows = jnp.minimum(
        jnp.where(last, in_rows, end_row & align), block + _ALIGNMENT_ROWS
    )
    in_rows = jnp.minimum(in_rows, block)
    fields = (stage, in_rows, out_rows, start - stage, end_row, end_row - targets)
    empty = jnp.zeros((per_step,), jnp.int32)
    return jnp.concatenate([part for field in fields for part in (field, empty)])


def _jagged_bwd_fused_flat_kernel(  # noqa: C901
    seq_offsets_ref,
    aligned_offsets_ref,
    num_targets_ref,
    attn_scale_ref,
    step_ref,
    num_steps_ref,
    kv_start_ref,
    kv_rows_ref,
    q_start_ref,
    q_rows_ref,
    out_rows_ref,
    flags_ref,
    q_hbm_ref,
    k_hbm_ref,
    v_hbm_ref,
    do_hbm_ref,
    dk_hbm_ref,
    dv_hbm_ref,
    dq_hbm_ref,
    dk_acc_ref,
    dv_acc_ref,
    dq_acc_ref,
    dk_carry_ref,
    dv_carry_ref,
    dq_carry_ref,
    k_save_ref,
    q_save_ref,
    do_save_ref,
    k_buffers,
    v_buffers,
    q_buffers,
    do_buffers,
    dk_buffers,
    dv_buffers,
    dq_buffers,
    k_semaphores,
    v_semaphores,
    q_semaphores,
    do_semaphores,
    dk_semaphores,
    dv_semaphores,
    dq_semaphores,
    *,
    alpha: float,
    block_k: int,
    block_q: int,
    num_heads: int,
    tanh_silu: bool = False,
) -> None:
    """``_jagged_bwd_fused_kernel`` for ``block_q == block_k`` as one pipeline
    over its (key block, query block) steps (see ``_bwd_steps``): while a step
    computes, the queries and dO (and at key block boundaries the keys and
    values) of the steps ahead are staged, and a key block's dK, dV and dQ tiles
    are written once the next key block computes (see ``_window_pipeline``). A
    query block's dQ is complete at its diagonal step, the first of the key
    block with its rows, which writes it with the key block's dK and dV.
    """
    num_sequences = seq_offsets_ref.shape[0] - 1
    inv_n = attn_scale_ref[0]
    dim = dq_hbm_ref.shape[1] // num_heads

    def _step(index):
        """(sequence, key block, query block) of the pipeline's ``index``-th
        step."""
        code = step_ref[index]
        mask = (1 << _BWD_STEP_BITS) - 1
        return (
            jnp.right_shift(code, 2 * _BWD_STEP_BITS),
            jnp.bitwise_and(jnp.right_shift(code, _BWD_STEP_BITS), mask),
            jnp.bitwise_and(code, mask),
        )

    def _block(index):
        """(sequence, key block, stage start, length, prefix, the block's first
        stage row) of the pipeline's ``index``-th step."""
        sequence, kv_block, _ = _step(index)
        stage_start, length, prefix = _stage_bits(seq_offsets_ref, sequence)
        return sequence, kv_block, stage_start, length, prefix, kv_block * block_k

    def _last(sequence):
        return seq_offsets_ref[sequence + 1] == seq_offsets_ref[num_sequences]

    # The DMA windows are precomputed per step (``_bwd_windows``).
    def _kv_window(index):
        return _window(kv_start_ref, kv_rows_ref, index), 0

    def _dkv_window(index):
        return _window(kv_start_ref, out_rows_ref, index), 0

    def _query_window(index):
        return _window(q_start_ref, q_rows_ref, index), 0

    def _key_step(
        step,
        k_stage_ref,
        v_stage_ref,
        q_stage_ref,
        do_stage_ref,
        dk_ref,
        dv_ref,
        dq_ref,
    ) -> None:
        sequence, kv_block, stage_start, length, prefix, key_first = _block(step)
        query_block = _step(step)[2]
        end = prefix + length
        first_target = end - num_targets_ref[sequence]
        last = _last(sequence)
        # The accumulators need no zeroing: key block 0 starts each query's dQ
        # sum, and the diagonal query block (the first) each key's dK and dV
        # sums, as from zeroed accumulators (see ``_update``). Rows they never
        # reach are past the sequence's end, and written nowhere.

        # Q, K and dO are zeroed outside the sequence, so the rows of the
        # neighbouring sequences, and the stale stage rows past the array's end,
        # add nothing to dQ, dK and dV. They are zeroed in place, and only in
        # the stages that hold a sequence boundary: K at the key block's first
        # step (its stage serves the key block's steps), Q and dO at each step.
        # The pipeline reuses a stage without refetching it when the next step
        # has the same rows (a sequence ending in the first rows of a block, the
        # next starting there): the zeroed rows past the end, the next
        # sequence's, are then restored after the step. (The rows zeroed before
        # a sequence are kept: the next one starts later.) K's rows past the end
        # are zeroed in the last key block, whose only step is its first.
        local_end = end - key_first
        following = jnp.minimum(step + 1, num_steps_ref[0] - 1)
        k_restore = (
            (query_block == kv_block)
            & (local_end < block_k)
            & (step + 1 < num_steps_ref[0])
            & (kv_start_ref[following] == kv_start_ref[step])
            & (kv_rows_ref[following] == kv_rows_ref[step])
        )

        @pl.when(k_restore)
        def _save_k() -> None:
            k_save_ref[...] = k_stage_ref[...]

        @pl.when(query_block == kv_block)
        def _mask_k() -> None:
            _zero_stage_outside(
                (k_stage_ref,), (k_stage_ref,), prefix - key_first, local_end
            )

        query_first = query_block * block_q
        query_end = end - query_first
        reuse = (
            (step + 1 < num_steps_ref[0])
            & (q_start_ref[following] == q_start_ref[step])
            & (q_rows_ref[following] == q_rows_ref[step])
        )
        restore = reuse & ((query_end < block_q) | (query_first < prefix))

        @pl.when(restore)
        def _save_q() -> None:
            q_save_ref[...] = q_stage_ref[...]
            do_save_ref[...] = do_stage_ref[...]

        if _skip_past_end() == "split" and _SKIP_SPLIT_ROWS % _strip_rows(False) == 0:
            # Only the strips that start before the end are computed, and
            # each of them lies in one ``_SKIP_SPLIT_ROWS``-row window: the
            # rows past the end are zeroed in the end's window.
            _zero_stage_outside(
                (q_stage_ref, do_stage_ref), (), prefix - query_first, query_end
            )
            for window in range(0, block_q, _SKIP_SPLIT_ROWS):
                window_rows = min(_SKIP_SPLIT_ROWS, block_q - window)
                in_window = (query_end > window) & (query_end < window + window_rows)

                @pl.when(in_window)
                def _zero_window(window=window, window_rows=window_rows) -> None:
                    row = window + jax.lax.broadcasted_iota(
                        jnp.int32, (window_rows, 1), 0
                    )
                    for ref in (q_stage_ref, do_stage_ref):
                        ref[window : window + window_rows, :] = jnp.where(
                            row < query_end,
                            ref[window : window + window_rows, :],
                            jnp.zeros((), ref.dtype),
                        )

        else:
            _zero_stage_outside(
                (q_stage_ref, do_stage_ref),
                (q_stage_ref, do_stage_ref),
                prefix - query_first,
                query_end,
            )
        q_dtype, do_dtype = q_stage_ref.dtype, do_stage_ref.dtype

        dq_scale = 0.5 * alpha * inv_n if tanh_silu else 1.0

        def _update(
            first: int,
            strip_rows: int,
            keys: int,
            masked: bool = True,
            fresh_keys: int | None = None,
            emit_dq: bool = False,
        ) -> None:
            """Accumulate query rows [first, first + strip_rows) of the
            block against keys [0, keys) of the KV tile; ``masked=False``
            when every key is history before every query. On the diagonal,
            ``fresh_keys`` is where the keys that no earlier strip of the
            key block reached start."""
            q_rows = _split_heads(q_stage_ref[first : first + strip_rows, :], num_heads)
            do_rows = _split_heads(
                do_stage_ref[first : first + strip_rows, :], num_heads
            )
            k_keys = _split_heads(k_stage_ref[:keys, :], num_heads)
            v_keys = _split_heads(v_stage_ref[:keys, :], num_heads)
            scores = jax.lax.dot(
                q_rows,
                k_keys,
                dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            )
            if tanh_silu:
                # Scales move to the output tiles: dV = inv_n * sum(w dO) and
                # dK = alpha * inv_n / 2 * sum(ds q).
                h, t, weights = _tanh_silu_scores(scores, 0.5 * alpha)
            else:
                scaled_scores = scores * alpha
                weights = jax.nn.silu(scaled_scores) * inv_n
            valid = (
                _causal_stage_mask(
                    query_first + first, strip_rows, keys, first_target, key_first
                )
                if masked
                else None
            )
            if valid is not None:
                weights = jnp.where(valid[None, :, :], weights, 0)
            dv_update = jax.lax.dot(
                cast(Any, weights).astype(do_dtype),
                do_rows,
                dimension_numbers=(((1,), (1,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            )
            dp = jax.lax.dot(
                do_rows,
                v_keys,
                dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            )
            if tanh_silu:
                ds = _tanh_silu_ds(dp, h, t)  # pyrefly: ignore
            else:
                ds = dp * _silu_grad(scaled_scores) * inv_n  # pyrefly: ignore
            if valid is not None:
                ds = jnp.where(valid[None, :, :], ds, 0)
            ds = cast(Any, ds).astype(q_dtype)
            dk_update = jax.lax.dot(
                ds,
                q_rows,
                dimension_numbers=(((1,), (1,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            )
            dq_update = jax.lax.dot(
                ds,
                k_keys,
                dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            )
            if not tanh_silu:
                dk_update = alpha * dk_update
                dq_update = alpha * dq_update
            dk_prev = dk_acc_ref[:, :keys, :]
            dv_prev = dv_acc_ref[:, :keys, :]
            if fresh_keys is not None:
                key = jax.lax.broadcasted_iota(jnp.int32, (1, keys, 1), 1)
                fresh = (key >= fresh_keys) & (query_block == kv_block)
                dk_prev = jnp.where(fresh, jnp.zeros((), dk_prev.dtype), dk_prev)
                dv_prev = jnp.where(fresh, jnp.zeros((), dv_prev.dtype), dv_prev)
            dk_acc_ref[:, :keys, :] = dk_prev + dk_update
            dv_acc_ref[:, :keys, :] = dv_prev + dv_update
            dq_rows = pl.ds(pl.multiple_of(query_first + first, 8), strip_rows)
            dq_prev = dq_acc_ref[:, dq_rows, :]
            dq_prev = jnp.where(kv_block == 0, jnp.zeros((), dq_prev.dtype), dq_prev)
            if not emit_dq:
                dq_acc_ref[:, dq_rows, :] = dq_prev + dq_update
                return
            # The diagonal is the rows' last key block: write their dQ.
            dq = dq_prev + dq_update
            for head in range(num_heads):
                dq_ref[first : first + strip_rows, head * dim : (head + 1) * dim] = (
                    cast(Any, dq[head] * dq_scale).astype(dq_ref.dtype)
                )

        if block_q == block_k:
            # On the diagonal, a query sees only keys at or before it. Below
            # it, a key tile that ends before the first target is history
            # every query sees.
            diagonal = query_block == kv_block
            history = key_first + block_k <= first_target
            skip = _skip_past_end()

            def _strips(strips, masked: bool = True) -> None:
                """``_update`` per strip; with skipping, strips that start
                past the sequence's end, whose rows are zero, are skipped."""
                for first, strip_rows, keys in strips:
                    call = functools.partial(_update, first, strip_rows, keys, masked)
                    if first and skip != "0":
                        pl.when(query_first + first < end)(call)
                    else:
                        call()

            diagonal_strips = _query_strips(block_q)

            def _leading_strips(count: int) -> None:
                fresh_keys = 0
                for first, strip_rows, keys in diagonal_strips[:count]:
                    _update(first, strip_rows, keys, True, fresh_keys, True)
                    fresh_keys = keys

            if skip == "0":
                pl.when(diagonal)(
                    functools.partial(_leading_strips, len(diagonal_strips))
                )
            else:
                # The strips that start before the end, as one region per
                # count of strips, so that the scheduler overlaps one
                # strip's matmuls with the previous one's tail.

                for count in range(1, len(diagonal_strips) + 1):
                    fits = query_first + diagonal_strips[count - 1][0] < end
                    if count < len(diagonal_strips):
                        fits = fits & (query_first + diagonal_strips[count][0] >= end)
                    pl.when(diagonal & fits)(functools.partial(_leading_strips, count))
            if skip == "split":
                whole_tile = query_first + block_q <= end
                split = [
                    (f, min(_SKIP_SPLIT_ROWS, block_q - f), block_k)
                    for f in range(0, block_q, _SKIP_SPLIT_ROWS)
                ]
                for rows_end, strips in ((whole_tile, None), (~whole_tile, split)):
                    for hist in (True, False):
                        when = ~diagonal & (history if hist else ~history) & rows_end
                        if strips is None:
                            pl.when(when)(
                                functools.partial(
                                    _update, 0, block_q, block_k, not hist
                                )
                            )
                        else:
                            pl.when(when)(functools.partial(_strips, strips, not hist))
            else:
                pl.when(~diagonal & history)(
                    lambda: _update(0, block_q, block_k, masked=False)
                )
                pl.when(~diagonal & ~history)(lambda: _update(0, block_q, block_k))
        else:
            _update(0, block_q, block_k)

        @pl.when(restore)
        def _restore_q() -> None:
            q_stage_ref[...] = q_save_ref[...]
            do_stage_ref[...] = do_save_ref[...]

        @pl.when(k_restore)
        def _restore_k() -> None:
            k_stage_ref[...] = k_save_ref[...]

        # The diagonal step is a query block's last: its strips wrote its dQ
        # tile (rows of strips past the end are written nowhere).
        @pl.when(query_block == kv_block)
        def _write_dq() -> None:
            _carry_row_groups_bits(
                dq_ref,
                dq_carry_ref,
                prefix,
                local_end,
                starts=kv_block == 0,
                ends=local_end <= block_q,
                last=last,
            )

        # The key block's last step: the sequence's last query block.
        def _write_dk_dv(rows: int) -> None:
            # Per head, so that each accumulator tile is loaded, scaled and
            # stored once (a whole scaled accumulator would be a VMEM temporary).
            for out_ref, acc_ref, scale in (
                (dk_ref, dk_acc_ref, 0.5 * alpha * inv_n),
                (dv_ref, dv_acc_ref, inv_n),
            ):
                for head in range(num_heads):
                    grad = acc_ref[head, :rows, :]
                    if tanh_silu:
                        grad = grad * scale
                    out_ref[:rows, head * dim : (head + 1) * dim] = cast(
                        Any, grad
                    ).astype(out_ref.dtype)

        @pl.when((query_block + 1) * block_q >= end)
        def _write_dkv() -> None:
            # The tile's rows up to the 8-row group the sequence ends in, in one
            # of up to three row counts: the rows past it are written nowhere.
            cuts = [rows for rows in (256, 512) if rows < block_k] + [block_k]
            for index, rows in enumerate(cuts):
                fits = local_end >= cuts[index - 1] if index else None
                if rows < block_k:
                    below = local_end < rows
                    fits = below if fits is None else fits & below
                _when_traced(fits, functools.partial(_write_dk_dv, rows))
            for out_ref, carry_ref in ((dk_ref, dk_carry_ref), (dv_ref, dv_carry_ref)):
                _carry_row_groups_bits(
                    out_ref,
                    carry_ref,
                    prefix,
                    local_end,
                    starts=kv_block == 0,
                    ends=local_end <= block_k,
                    last=last,
                )

    # A step stages the queries and dO of the step two ahead, and two steps
    # before a key block the key block's keys and values; a key block's dK, dV
    # and dQ tiles are written once the next key block computes (see
    # ``_window_pipeline``).
    _window_pipeline(
        lambda step, inputs, outputs: _key_step(
            step, *inputs[0], *inputs[1], *outputs[0]
        ),
        num_steps_ref[0],
        flags_ref,
        (
            (
                kv_start_ref,
                kv_rows_ref,
                (
                    (k_hbm_ref, k_buffers, k_semaphores),
                    (v_hbm_ref, v_buffers, v_semaphores),
                ),
            ),
            (
                q_start_ref,
                q_rows_ref,
                (
                    (q_hbm_ref, q_buffers, q_semaphores),
                    (do_hbm_ref, do_buffers, do_semaphores),
                ),
            ),
        ),
        (
            (
                kv_start_ref,
                out_rows_ref,
                (
                    (dk_hbm_ref, dk_buffers, dk_semaphores),
                    (dv_hbm_ref, dv_buffers, dv_semaphores),
                    (dq_hbm_ref, dq_buffers, dq_semaphores),
                ),
            ),
        ),
        stages=_BWD_INPUT_STAGES,
    )


# Bits of each field of a backward step's code (``_bwd_steps``).
_BWD_STEP_BITS = 4


def _bwd_steps(seq_offsets, block_rows: int, max_steps: int):
    """(sequence << 2 * _BWD_STEP_BITS | key block << _BWD_STEP_BITS | query
    block) of each (key block, query block) step of the long-layer backward, in
    order, padded to ``max_steps``, and their count: a key block sees the query
    blocks from its own to its sequence's last."""
    num_sequences = seq_offsets.shape[0] - 1
    lengths = seq_offsets[1:] - seq_offsets[:-1]
    ends = seq_offsets[:-1] % _ALIGNMENT_ROWS + lengths
    blocks = jnp.where(lengths > 0, (ends + block_rows - 1) // block_rows, 0)
    # Per sequence, (key block, query block) pairs with query >= key.
    count = blocks * (blocks + 1) // 2
    step_sequence = jnp.minimum(
        jnp.repeat(
            jnp.arange(num_sequences, dtype=jnp.int32),
            count,
            total_repeat_length=max_steps,
        ),
        num_sequences - 1,
    )
    first_step = jnp.cumsum(count) - count
    local = jnp.arange(max_steps, dtype=jnp.int32) - first_step[step_sequence]
    nb = blocks[step_sequence]
    # Key block k < nb's steps start at k * nb - k * (k - 1) / 2; invert that.
    key = jnp.zeros_like(local)
    for k in range(1, 1 << _BWD_STEP_BITS):
        key = key + ((k < nb) & (local >= k * nb - k * (k - 1) // 2)).astype(jnp.int32)
    query = key + local - (key * nb - key * (key - 1) // 2)
    code = (
        jnp.left_shift(step_sequence, 2 * _BWD_STEP_BITS)
        | jnp.left_shift(key, _BWD_STEP_BITS)
        | query
    )
    return code.astype(jnp.int32), jnp.sum(count).astype(jnp.int32).reshape(1)


def _bwd_windows(seq_offsets, steps, *, rows: int, block_k: int, block_q: int):
    """The DMA windows of the long-layer backward's steps (``_bwd_steps``): the
    key block's K and V (start, rows), the query block's Q and dO (start,
    rows), and the rows of the key block's dK, dV and dQ outputs
    (``_out_rows_bits``, from K's start)."""
    code, count = steps
    num_sequences = seq_offsets.shape[0] - 1
    mask = (1 << _BWD_STEP_BITS) - 1
    sequence = jnp.right_shift(code, 2 * _BWD_STEP_BITS)
    key_first = jnp.bitwise_and(jnp.right_shift(code, _BWD_STEP_BITS), mask) * block_k
    query_first = jnp.bitwise_and(code, mask) * block_q
    starts = seq_offsets[sequence]
    prefix = jnp.bitwise_and(starts, _ALIGNMENT_ROWS - 1)
    stage_start = starts - prefix
    local_end = prefix + seq_offsets[sequence + 1] - starts - key_first
    last = seq_offsets[sequence + 1] == seq_offsets[num_sequences]
    kv_start = stage_start + key_first
    q_start = stage_start + query_first
    # Padding steps are never staged.
    valid = jnp.arange(code.shape[0]) < count[0]
    return tuple(
        jnp.where(valid, window, 0).astype(jnp.int32)
        for window in (
            kv_start,
            jnp.minimum(block_k, rows - kv_start),
            q_start,
            jnp.minimum(block_q, rows - q_start),
            _out_rows_bits(local_end, block_k, last),
        )
    )


def _single_block_pipeline(
    body, sched_ref, block: int, inputs, outputs, carries, *, per_step: int
) -> None:
    """Run ``body`` on every sequence, for sequences that fit one ``block``,
    ``per_step`` sequences per call: ``body`` gets a list of ``(scalars,
    input_stages, output_tiles)``, ``scalars`` a sequence's (start, end, first
    target) as stage rows.

    The steps are one pipeline of explicit DMAs, double-buffered: while
    ``body`` computes one step, the next step's inputs are staged and the
    previous step's outputs written. The DMA windows come from ``sched_ref``
    (``_single_block_schedule``), so the loop does little scalar work and has
    no branches. Inputs and outputs are 2-D ``[rows, heads * dim]``, the layout
    of the projections around the kernel, so XLA has nothing to relayout;
    ``rows`` is a multiple of 8. Each stage and output tile holds the rows from
    the 8-aligned row at or before the sequence start, and ``body`` writes each
    output in those rows.

    Rows are tiled in groups of 8, so a sequence writes the rows from its 8-aligned
    first row up to the 8-aligned row at or before its end. The rows before its
    start come from ``carries``, one ``[8, columns]`` buffer per output that
    holds the group the previous sequences ended in, and the group the sequence
    ends in is carried on. The last sequence also writes the group it ends in,
    zeroed past its end; ``_zero_unvisited_tail`` zeroes the groups after it.
    """
    entries = sched_ref.shape[0] // _SCHEDULE_FIELDS
    num_sequences = entries - per_step
    steps = num_sequences // per_step
    n_in, n_out = len(inputs), len(outputs)

    def _field(field, sequence):
        return sched_ref[field * entries + sequence]

    def _window(sequence, rows_field):
        stage = pl.multiple_of(_field(0, sequence), _ALIGNMENT_ROWS)
        rows = pl.multiple_of(_field(rows_field, sequence), _ALIGNMENT_ROWS)
        return stage, rows

    def _pipeline(in_bufs, out_bufs, in_sems, out_sems) -> None:
        def _in_copy(k, j, slot, window):
            stage, rows = window
            return pltpu.make_async_copy(
                inputs[j].at[pl.ds(stage, rows)],
                in_bufs[k * n_in + j].at[slot, pl.ds(0, rows)],
                in_sems.at[(k * n_in + j) * 2 + slot],
            )

        def _out_copy(k, j, slot, window):
            stage, rows = window
            return pltpu.make_async_copy(
                out_bufs[k * n_out + j].at[slot, pl.ds(0, rows)],
                outputs[j].at[pl.ds(stage, rows)],
                out_sems.at[(k * n_out + j) * 2 + slot],
            )

        for k in range(per_step):
            window = _window(k, 1)
            for j in range(n_in):
                _in_copy(k, j, 0, window).start()

        def _step(step, carry):
            slot = step & 1
            first = step * per_step
            # The entries past the last sequence have empty windows: no DMA
            # after the last step and no wait before the first.
            prev_first = jnp.where(step > 0, first - per_step, num_sequences)
            # All scalars are loaded before the DMAs, whose descriptors are
            # SMEM stores that later loads would wait for.
            next_in = [_window(first + per_step + k, 1) for k in range(per_step)]
            cur_in = [_window(first + k, 1) for k in range(per_step)]
            cur_out = [_window(first + k, 2) for k in range(per_step)]
            prev_out = [_window(prev_first + k, 2) for k in range(per_step)]
            scalars = [
                tuple(_field(f, first + k) for f in (3, 4, 5)) for k in range(per_step)
            ]
            for k in range(per_step):
                for j in range(n_in):
                    _in_copy(k, j, 1 - slot, next_in[k]).start()
            for k in range(per_step):
                for j in range(n_in):
                    _in_copy(k, j, slot, cur_in[k]).wait()
            body(
                [
                    (
                        scalars[k],
                        [in_bufs[k * n_in + j].at[slot] for j in range(n_in)],
                        [out_bufs[k * n_out + j].at[slot] for j in range(n_out)],
                    )
                    for k in range(per_step)
                ]
            )
            for k in range(per_step):
                start, end, _ = scalars[k]
                for j, carry_ref in enumerate(carries):
                    _single_block_carry(
                        out_bufs[k * n_out + j].at[slot], carry_ref, start, end
                    )
            for k in range(per_step):
                for j in range(n_out):
                    _out_copy(k, j, slot, cur_out[k]).start()
            for k in range(per_step):
                for j in range(n_out):
                    _out_copy(k, j, 1 - slot, prev_out[k]).wait()
            return carry

        jax.lax.fori_loop(0, steps, _step, 0)
        for k in range(per_step):
            window = _window((steps - 1) * per_step + k, 2)
            for j in range(n_out):
                _out_copy(k, j, (steps - 1) % 2, window).wait()

    pl.run_scoped(
        _pipeline,
        [
            pltpu.VMEM((2, block, ref.shape[1]), ref.dtype)
            for _ in range(per_step)
            for ref in inputs
        ],
        [
            # The group after the block: a sequence ending at the block's end
            # carries it, and the last sequence can write it.
            pltpu.VMEM((2, block + _ALIGNMENT_ROWS, ref.shape[1]), ref.dtype)
            for _ in range(per_step)
            for ref in outputs
        ],
        pltpu.SemaphoreType.DMA((per_step * n_in * 2,)),
        pltpu.SemaphoreType.DMA((per_step * n_out * 2,)),
    )


def _single_block_carry(tile_ref, carry_ref, start, end) -> None:
    """``_carry_row_groups`` for ``_single_block_pipeline``, without branches:
    the rows before ``start`` come from ``carry_ref``, the group holding ``end``
    goes to ``carry_ref`` and is then zeroed past ``end`` in the tile, which
    only the last sequence writes."""
    row = jax.lax.broadcasted_iota(jnp.int32, (_ALIGNMENT_ROWS, 1), 0)
    tile_ref[:_ALIGNMENT_ROWS] = jnp.where(
        row < start, carry_ref[...], tile_ref[:_ALIGNMENT_ROWS]
    )
    end_group = pl.multiple_of(end & -_ALIGNMENT_ROWS, _ALIGNMENT_ROWS)
    group = tile_ref[pl.ds(end_group, _ALIGNMENT_ROWS)]
    carry_ref[...] = group
    tile_ref[pl.ds(end_group, _ALIGNMENT_ROWS)] = jnp.where(
        row < end - end_group, group, jnp.zeros((), group.dtype)
    )


def _stage_rows(stage_ref, start, end) -> Any:
    """A stage's values with the rows outside ``[start, end)``, which belong to
    the neighbouring sequences or are stale, zeroed."""
    row = jax.lax.broadcasted_iota(jnp.int32, (stage_ref.shape[0], 1), 0)
    inside = (row >= start) & (row < end)
    return jnp.where(inside, stage_ref[...], jnp.zeros((), stage_ref.dtype))


def _interleave(chains) -> None:
    """Trace generators ``chains``, each yielding between its phases, starting
    one chain per round and advancing the started ones, oldest first, so that
    one chain's element-wise phase sits between other chains' matmuls."""
    chains = list(chains)
    active: list[Any] = []
    while chains or active:
        if chains:
            active.append(chains.pop(0))
        running = []
        for chain in active:
            try:
                next(chain)
                running.append(chain)
            except StopIteration:
                pass
        active = running


def _carry_row_groups(
    tile_ref, carry_ref, prefix, end, *, starts=True, ends=True, last=False
) -> None:
    """Hand a 2-D output tile's partial row groups to and from its neighbours.

    The tile holds a sequence's stage rows; the sequence starts at ``prefix`` and
    ends at ``end``. If ``starts``, the rows before ``prefix`` are taken from
    ``carry_ref``, the group the previous sequences ended in. If ``ends``, the
    group holding ``end`` goes to ``carry_ref`` for the next sequence and, if
    ``last``, is zeroed past ``end`` so that the tile can write it.
    """
    row = jax.lax.broadcasted_iota(jnp.int32, (_ALIGNMENT_ROWS, 1), 0)

    @pl.when(starts)
    def _take_carry() -> None:
        tile_ref[:_ALIGNMENT_ROWS] = jnp.where(
            row < prefix, carry_ref[...], tile_ref[:_ALIGNMENT_ROWS]
        )

    @pl.when(ends)
    def _carry_end() -> None:
        end_group = pl.multiple_of(end - end % _ALIGNMENT_ROWS, _ALIGNMENT_ROWS)
        carry_ref[...] = tile_ref[pl.ds(end_group, _ALIGNMENT_ROWS)]

        @pl.when(last)
        def _zero_past_end() -> None:
            tile_ref[pl.ds(end_group, _ALIGNMENT_ROWS)] = jnp.where(
                row < end - end_group, carry_ref[...], 0
            ).astype(tile_ref.dtype)


def _single_block_stage(seq_offsets_ref, sequence):
    """A sequence's (first staged row, length, its first row's index in the
    stage) for ``_single_block_pipeline``. The stage starts at the 8-aligned row
    at or before the sequence start, so the sequence fits a ``block``-row stage
    when ``max_seq_len + 7 <= block``."""
    start = seq_offsets_ref[sequence]
    length = seq_offsets_ref[sequence + 1] - start
    stage_start = pl.multiple_of(start - start % _ALIGNMENT_ROWS, _ALIGNMENT_ROWS)
    return stage_start, length, start - stage_start


def _sequence_rows(stage_ref, prefix, length) -> Any:
    """A stage's values with the rows outside the sequence, which belong to its
    neighbours, zeroed."""
    row = jax.lax.broadcasted_iota(jnp.int32, (stage_ref.shape[0], 1), 0)
    inside = (row >= prefix) & (row < prefix + length)
    return jnp.where(inside, stage_ref[...], jnp.zeros((), stage_ref.dtype))


def _head_major_rows(stage_ref, prefix, rows, position, length) -> Any:
    """``stage_ref[prefix : prefix + rows]`` as ``[heads, rows, dim]``, rows at
    sequence positions ``>= length`` zeroed: they can be stale, and NaN * 0 survives."""
    positions = position + jnp.arange(rows, dtype=jnp.int32)
    tile = jnp.swapaxes(stage_ref[pl.ds(prefix, rows), :, :], 0, 1)
    return jnp.where(positions[None, :, None] < length, tile, jnp.zeros((), tile.dtype))


def _split_heads(stage, num_heads: int) -> Any:
    """``[rows, heads * dim]`` -> ``[heads, rows, dim]``: each head is a
    lane-aligned column block, so this moves no data."""
    dim = stage.shape[1] // num_heads
    return jnp.stack(
        [stage[:, head * dim : (head + 1) * dim] for head in range(num_heads)]
    )


def _causal_stage_mask(
    first, rows: int, keys: int, first_target, key_first=0, band=None
):
    """``_attention_mask`` for stage rows [first, first + rows) against stage rows
    [key_first, key_first + keys), with ``first_target`` the stage row of the
    sequence's first target: a history row sees the rows up to itself, a target
    row the history and itself. The kernels zero the keys outside the sequence,
    whose scores are then 0 and SiLU(0) = 0, so no range checks are needed.
    ``band`` (stage rows) adds the semi-local mask (``_in_band``)."""
    query_rows = first + jax.lax.broadcasted_iota(jnp.int32, (rows, 1), 0)
    key_rows = key_first + jax.lax.broadcasted_iota(jnp.int32, (1, keys), 1)
    valid = (key_rows < jnp.minimum(query_rows, first_target)) | (
        key_rows == query_rows
    )
    if band is not None:
        valid = valid & _in_band(query_rows, key_rows, band)
    return valid


def _causal_masked(x, first: int, rows: int, keys: int, first_target, band=None):
    """``where(_causal_stage_mask(first, rows, keys, first_target), x, 0)`` for
    an ``[H, rows, keys]`` strip. A key before the strip's first row precedes
    every query of the strip, so it is visible exactly when it precedes the
    first target: that part of the mask is one row of keys, not rows x keys
    compares, and only the strip's diagonal keys take the full mask."""
    if first == 0 or band is not None:
        valid = _causal_stage_mask(first, rows, keys, first_target, band=band)
        return jnp.where(valid[None, :, :], x, 0)
    before = jax.lax.broadcasted_iota(jnp.int32, (1, first), 1) < first_target
    return jnp.concatenate(
        (
            jnp.where(before[None, :, :], x[:, :, :first], 0),
            _diagonal_masked(
                x[:, :, first:], first, rows, slice(first, keys), first_target
            ),
        ),
        axis=-1,
    )


def _strip_keys(first: int, keys: int) -> list[tuple[bool, slice]]:
    """A query strip's keys in parts, as (history, keys). A key before the
    strip's first row precedes every query of the strip, so it is visible
    exactly when it precedes the first target: scored against keys zeroed
    from the first target on, its weight and score gradient are then exactly
    0 where it is masked, so only the strip's diagonal keys need the mask."""
    if first == 0:
        return [(False, slice(0, keys))]
    return [(True, slice(0, first)), (False, slice(first, keys))]


def _diagonal_masked(x, first: int, rows: int, keys: slice, first_target, band=None):
    """``x``, keys ``keys`` of an ``[H, rows, ...]`` strip, masked as
    ``_causal_stage_mask``."""
    valid = _causal_stage_mask(
        first,
        rows,
        keys.stop - keys.start,
        first_target,
        key_first=keys.start,
        band=band,
    )
    return jnp.where(valid[None, :, :], x, 0)


def _strip_rows(single_block: bool) -> int:
    """Query rows per causal strip: ``RECIR_HSTU_STRIP_ROWS`` for the diagonal
    tiles of layers longer than a block, ``RECIR_HSTU_SINGLE_BLOCK_STRIP_ROWS``
    (default: the former) for single-block layers, else 128. Larger strips cost
    more masked scores and fewer, larger matmuls; with
    ``RECIR_HSTU_BF16_ELEMENTWISE`` the best at 6144 rows/host on v7x were 256
    (3554-long layer: fwd + bwd 28.1 -> 25.5 ms with bf16) and 384 (532-long:
    5.42 -> 4.53 ms). dK and dV sum over strips in a different order, so results
    are not bit-identical across settings."""
    name = "RECIR_HSTU_SINGLE_BLOCK_STRIP_ROWS" if single_block else ""
    value = os.environ.get(name, "") if name else ""
    if not value:
        name = "RECIR_HSTU_STRIP_ROWS"
        value = os.environ.get(name, str(_QUERY_STRIP_ROWS))
    if not value.isdigit() or int(value) <= 0 or int(value) % 8:
        raise ValueError(f"Invalid {name}: {value!r}")
    return int(value)


def _query_strips(
    block: int, query_rows: int | None = None, *, single_block: bool = False
) -> list[tuple[int, int, int]]:
    """(first row, rows, keys) per query strip of a causal single-block tile's
    first ``query_rows`` rows (all by default): a query sees only keys at or
    before its own position, so a strip needs the keys up to its last row,
    rounded up to whole lanes."""
    query_rows = block if query_rows is None else query_rows
    strip_rows = _strip_rows(single_block)
    strips = []
    for first in range(0, query_rows, strip_rows):
        rows = min(strip_rows, query_rows - first)
        strips.append((first, rows, min(block, -(-(first + rows) // 128) * 128)))
    return strips


def _jagged_fwd_single_block_kernel(
    sched_ref,
    attn_scale_ref,
    q_hbm_ref,
    k_hbm_ref,
    v_hbm_ref,
    out_hbm_ref,
    out_carry_ref,
    *,
    alpha: float,
    block: int,
    seq_rows: int,
    num_heads: int,
    tanh_silu: bool = False,
    per_step: int = 1,
    max_attn_len: int = 0,
    full_attn_size: int = 0,
) -> None:
    """``_jagged_fwd_kernel`` for sequences that fit one ``block``, as one
    pipeline over the sequences, ``per_step`` at a time. A sequence lies in its
    stage's first ``seq_rows`` rows, so only those are computed."""
    inv_n = attn_scale_ref[0]
    dim = out_hbm_ref.shape[1] // num_heads

    def _band(start, first_target):
        if not max_attn_len:
            return None
        return (_first_global_row(first_target, full_attn_size, start), max_attn_len)

    def _strip(tiles, first, rows, keys):
        """One query strip of one sequence, in phases: scores, weights,
        output."""
        q_tile, k_tile, v_tile, band, first_target, out_ref = tiles
        scores = jax.lax.dot(
            q_tile[:, first : first + rows, :],
            k_tile[:, :keys, :],
            dimension_numbers=(((2,), (2,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
        yield
        if tanh_silu:
            _, _, weights = _tanh_silu_scores(scores, 0.5 * alpha)
        else:
            weights = jax.nn.silu(scores * alpha) * inv_n
        weights = cast(
            Any, _causal_masked(weights, first, rows, keys, first_target, band=band)
        ).astype(v_tile.dtype)
        yield
        output = jax.lax.dot(
            weights,
            v_tile[:, :keys, :],
            dimension_numbers=(((2,), (1,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
        if tanh_silu:
            output = output * inv_n
        for head in range(num_heads):
            out_ref[first : first + rows, head * dim : (head + 1) * dim] = cast(
                Any, output[head]
            ).astype(out_ref.dtype)

    def _sequences(sequences) -> None:
        tiles = []
        for (start, end, first_target), stages, (out_ref,) in sequences:
            q_stage_ref, k_stage_ref, v_stage_ref = stages
            # V is zeroed outside the sequence too: stage rows past its end
            # hold stale data, which must not meet a zero weight.
            q_tile = _split_heads(q_stage_ref[...], num_heads)
            k_tile = _split_heads(_stage_rows(k_stage_ref, start, end), num_heads)
            v_tile = _split_heads(_stage_rows(v_stage_ref, start, end), num_heads)
            band = _band(start, first_target)
            tiles.append((q_tile, k_tile, v_tile, band, first_target, out_ref))
        # A strip's weights are computed between other strips' matmuls.
        _interleave(
            _strip(sequence_tiles, *strip)
            for strip in _query_strips(block, seq_rows, single_block=True)
            for sequence_tiles in tiles
        )

    _single_block_pipeline(
        _sequences,
        sched_ref,
        block,
        (q_hbm_ref, k_hbm_ref, v_hbm_ref),
        (out_hbm_ref,),
        (out_carry_ref,),
        per_step=per_step,
    )


def _jagged_bwd_single_block_kernel(  # noqa: C901
    sched_ref,
    attn_scale_ref,
    q_hbm_ref,
    k_hbm_ref,
    v_hbm_ref,
    do_hbm_ref,
    dk_hbm_ref,
    dv_hbm_ref,
    dq_hbm_ref,
    dk_carry_ref,
    dv_carry_ref,
    dq_carry_ref,
    dk_acc_ref,
    dv_acc_ref,
    *,
    alpha: float,
    block: int,
    seq_rows: int,
    num_heads: int,
    tanh_silu: bool = False,
    per_step: int = 1,
    max_attn_len: int = 0,
    full_attn_size: int = 0,
) -> None:
    """``_jagged_bwd_fused_kernel`` for sequences that fit one ``block``, as one
    pipeline over the sequences, ``per_step`` at a time, with one dK and one
    dV accumulator per sequence of a step. A sequence lies in its stage's first
    ``seq_rows`` rows, so only those are computed."""
    inv_n = attn_scale_ref[0]
    dim = dq_hbm_ref.shape[1] // num_heads

    def _band(start, first_target):
        if not max_attn_len:
            return None
        return (_first_global_row(first_target, full_attn_size, start), max_attn_len)

    def _strip(tiles, first, rows, keys):
        """One query strip of one sequence."""
        q_tile, k_tile, v_tile, do_tile, histories, first_target, band = tiles[:7]
        dk_acc, dv_acc, grads = tiles[7:]
        dq_ref = grads[2]
        q_strip = q_tile[:, first : first + rows, :]
        do_strip = do_tile[:, first : first + rows, :]
        k_keys = k_tile[:, :keys, :]
        weights, ds = [], []
        for history, part in _strip_keys(first, keys):
            # History keys come from K and V zeroed from the first target on:
            # their weights, dP and so dS are then exactly 0 there.
            part_k, part_v = histories if history else (k_tile, v_tile)
            scores = jax.lax.dot(
                q_strip,
                part_k[:, part, :],
                dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            )
            dp = jax.lax.dot(
                do_strip,
                part_v[:, part, :],
                dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            )
            if tanh_silu:
                h, t, part_weights = _tanh_silu_scores(scores, 0.5 * alpha)
                part_ds = _tanh_silu_ds(dp, h, t)
            else:
                scaled_scores = scores * alpha
                part_weights = jax.nn.silu(scaled_scores) * inv_n
                part_ds = dp * _silu_grad(scaled_scores) * inv_n
            if not history or band is not None:
                part_weights = _diagonal_masked(
                    part_weights, first, rows, part, first_target, band=band
                )
                part_ds = _diagonal_masked(
                    part_ds, first, rows, part, first_target, band=band
                )
            weights.append(cast(Any, part_weights).astype(do_tile.dtype))
            ds.append(cast(Any, part_ds).astype(q_tile.dtype))
        dv_acc[:, :keys, :] += jax.lax.dot(
            jnp.concatenate(weights, axis=-1),
            do_strip,
            dimension_numbers=(((1,), (1,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
        ds = jnp.concatenate(ds, axis=-1)
        dk_acc[:, :keys, :] += jax.lax.dot(
            ds,
            q_strip,
            dimension_numbers=(((1,), (1,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
        dq = jax.lax.dot(
            ds,
            k_keys,
            dimension_numbers=(((2,), (1,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        )
        dq = dq * (0.5 * alpha * inv_n) if tanh_silu else alpha * dq
        for head in range(num_heads):
            dq_ref[first : first + rows, head * dim : (head + 1) * dim] = cast(
                Any, dq[head]
            ).astype(dq_ref.dtype)

    def _sequences(sequences) -> None:
        tiles = []
        for index, ((start, end, first_target), stages, grads) in enumerate(sequences):
            q_stage_ref, k_stage_ref, v_stage_ref, do_stage_ref = stages
            # Q and dO are zeroed outside the sequence too, so the rows of the
            # neighbouring sequences, and the stale stage rows past its end,
            # add nothing to dK and dV.
            q_tile = _split_heads(_stage_rows(q_stage_ref, start, end), num_heads)
            k_tile = _split_heads(_stage_rows(k_stage_ref, start, end), num_heads)
            v_tile = _split_heads(v_stage_ref[...], num_heads)
            do_tile = _split_heads(_stage_rows(do_stage_ref, start, end), num_heads)
            histories = tuple(
                _split_heads(_stage_rows(ref, start, first_target), num_heads)
                for ref in (k_stage_ref, v_stage_ref)
            )
            dk_acc, dv_acc = dk_acc_ref.at[index], dv_acc_ref.at[index]
            dk_acc[...] = jnp.zeros(dk_acc.shape, dk_acc.dtype)
            dv_acc[...] = jnp.zeros(dv_acc.shape, dv_acc.dtype)
            band = _band(start, first_target)
            tiles.append(
                (q_tile, k_tile, v_tile, do_tile, histories, first_target, band)
                + (dk_acc, dv_acc, grads)
            )
        # Strip by strip (``_interleave`` was slower here); a sequence's strips
        # add to its dK and dV in strip order.
        for strip in _query_strips(block, seq_rows, single_block=True):
            for sequence_tiles in tiles:
                _strip(sequence_tiles, *strip)
        for *_, dk_acc, dv_acc, (dk_ref, dv_ref, _) in tiles:
            if tanh_silu:
                dk = dk_acc[...] * (0.5 * alpha * inv_n)
                dv = dv_acc[...] * inv_n
            else:
                dk = alpha * dk_acc[...]
                dv = dv_acc[...]
            for out_ref, grad in ((dk_ref, dk), (dv_ref, dv)):
                for head in range(num_heads):
                    out_ref[:seq_rows, head * dim : (head + 1) * dim] = cast(
                        Any, grad[head, :seq_rows]
                    ).astype(out_ref.dtype)

    _single_block_pipeline(
        _sequences,
        sched_ref,
        block,
        (q_hbm_ref, k_hbm_ref, v_hbm_ref, do_hbm_ref),
        (dk_hbm_ref, dv_hbm_ref, dq_hbm_ref),
        (dk_carry_ref, dv_carry_ref, dq_carry_ref),
        per_step=per_step,
    )


def _native_jagged_hstu_attention_backward(
    grad_out: jax.Array,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    seq_offsets: jax.Array,
    num_targets: jax.Array,
    attn_scale: jax.Array,
    *,
    max_seq_len: int,
    alpha: float,
    block_k: int,
    block_q: int,
    query_tiles_per_program: int,
    max_attn_len: int = 0,
    full_attn_size: int = 0,
    columns: QKVColumns | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """With ``columns``, ``q``, ``k`` and ``v`` are the same ``[T, W]`` projection
    output, read where ``columns`` places each. The separate dQ and dK/dV
    kernels take ``[T, H, D]`` inputs, sliced out for them."""
    num_sequences = seq_offsets.shape[0] - 1
    if columns is None:
        num_heads, dqk, dv_dim = q.shape[1], q.shape[2], v.shape[2]
    else:
        num_heads, dqk, dv_dim = columns.num_heads, columns.dqk, columns.dv
    aligned_offsets = _aligned_sequence_offsets(seq_offsets)

    num_query_blocks = (max_seq_len + block_q - 1) // block_q
    query_tiles_per_program = min(query_tiles_per_program, num_query_blocks)
    query_group_rows = block_q * query_tiles_per_program
    dq_padded_seq_len, _ = _native_sequence_layout(
        max_seq_len,
        block_k,
        block_q,
        query_tiles_per_program,
        pad_to_block_k=False,
    )
    dkv_padded_seq_len, _ = _native_sequence_layout(
        max_seq_len,
        block_k,
        block_q,
    )
    num_kv_blocks = dkv_padded_seq_len // block_k
    tail_rows = max(query_group_rows, block_k) + _ALIGNMENT_ROWS
    fused = _fused_backward_enabled()
    single_block = fused and _single_block_fits(max_seq_len, block_q, block_k)
    if fused and not single_block:
        # The multi-block kernel's dQ accumulator grows with the layer; past the
        # VMEM limit the separate dQ and dK/dV programs run instead.
        fused = (
            _fused_backward_vmem_bytes(
                num_heads=num_heads,
                dqk=dqk,
                dv=dv_dim,
                block_q=block_q,
                block_k=block_k,
                padded_seq_len=pl.cdiv(_single_block_seq_rows(max_seq_len), block_q)
                * block_q,
                itemsize=q.dtype.itemsize,
                max_attn_len=max_attn_len,
            )
            <= _FUSED_BACKWARD_VMEM_LIMIT
        )
    if columns is not None and not fused:
        projections = q
        q, k, v = (
            projections[:, start : start + num_heads * width].reshape(
                projections.shape[0], num_heads, width
            )
            for start, width in (
                (columns.q, dqk),
                (columns.k, dqk),
                (columns.v, dv_dim),
            )
        )
        columns = None
    if columns is not None:
        q_in = k_in = v_in = q
    else:
        q_in, k_in, v_in = _flat_rows((q, k, v)) if fused else (q, k, v)
    scalar_args, qkv_hbm_args = _native_qkv_inputs(
        q_in,
        k_in,
        v_in,
        seq_offsets,
        num_targets,
        attn_scale,
        tail_rows=tail_rows,
    )
    scalar_args = (scalar_args[0], aligned_offsets, *scalar_args[1:])
    if fused:
        (grad_out,) = _flat_rows((grad_out,))
    grad_deficit = max(tail_rows - grad_out.shape[0], 0)
    packed_grad_out = (
        jnp.concatenate(
            (
                grad_out,
                jnp.zeros((grad_deficit,) + grad_out.shape[1:], dtype=grad_out.dtype),
            ),
            axis=0,
        )
        if grad_deficit
        else grad_out
    )
    backward_hbm_args = (
        *qkv_hbm_args,
        pltpu.with_memory_space_constraint(
            packed_grad_out,
            pltpu.HBM,
        ),
    )
    if fused:
        rows = qkv_hbm_args[0].shape[0]
        carries = (
            pltpu.VMEM((_ALIGNMENT_ROWS, num_heads * dqk), k.dtype),
            pltpu.VMEM((_ALIGNMENT_ROWS, num_heads * dv_dim), v.dtype),
            pltpu.VMEM((_ALIGNMENT_ROWS, num_heads * dqk), q.dtype),
        )
        dkv_acc = (
            pltpu.VMEM((num_heads, block_k, dqk), jnp.float32),
            pltpu.VMEM((num_heads, block_k, dv_dim), jnp.float32),
        )
        if single_block:
            # Per sequence: double-buffered Q, K, V, dO stages and dK, dV, dQ
            # tiles, and the f32 dK and dV accumulators.
            per_step = _single_block_per_step(
                backward=True,
                sequence_bytes=(
                    2 * (7 * block_k + 3 * _ALIGNMENT_ROWS) * q.dtype.itemsize
                    + 2 * block_k * 4
                )
                * num_heads
                * max(dqk, dv_dim),
            )
            kernel = functools.partial(
                _jagged_bwd_single_block_kernel,
                alpha=alpha,
                block=block_k,
                seq_rows=_single_block_seq_rows(max_seq_len),
                num_heads=num_heads,
                tanh_silu=_tanh_silu_enabled(),
                per_step=per_step,
                max_attn_len=max_attn_len,
                full_attn_size=full_attn_size,
            )
            # The pipeline's per-sequence scalars replace the offsets, aligned
            # offsets and targets.
            scalar_args = (
                _single_block_schedule(seq_offsets, num_targets, per_step, block_k),
                scalar_args[-1],
            )
            blocks = ()
            scratch = (
                *carries,
                pltpu.VMEM((per_step, num_heads, block_k, dqk), jnp.float32),
                pltpu.VMEM((per_step, num_heads, block_k, dv_dim), jnp.float32),
            )
        else:
            seq_rows = _single_block_seq_rows(max_seq_len)
            # The sequence's dQ accumulator comes on top of the dK/dV tiles.
            dq_acc = pltpu.VMEM(
                (num_heads, pl.cdiv(seq_rows, block_q) * block_q, dqk), jnp.float32
            )
            # K's masked copy (``_jagged_bwd_fused_kernel``), or the flat
            # kernel's saved K stage.
            k_masked = pltpu.VMEM((block_k, num_heads * dqk), k.dtype)
            num_blocks = pl.cdiv(seq_rows, block_k)
            num_steps = num_sequences * num_blocks * (num_blocks + 1) // 2
            # The flat kernel has no semi-local mask.
            if (
                not max_attn_len
                and block_q == block_k
                and num_blocks < 1 << _BWD_STEP_BITS
                and num_steps * _STEP_TABLE_WORDS * 4 <= _STEP_TABLE_BYTES
            ):
                kernel = functools.partial(
                    _jagged_bwd_fused_flat_kernel,
                    alpha=alpha,
                    block_k=block_k,
                    block_q=block_q,
                    num_heads=num_heads,
                    tanh_silu=_tanh_silu_enabled(),
                )
                blocks = _bwd_steps(scalar_args[0], block_k, num_steps)
                windows = _bwd_windows(
                    scalar_args[0],
                    blocks,
                    rows=_tile_rows(rows),
                    block_k=block_k,
                    block_q=block_q,
                )
                kv_start, kv_rows, q_start, q_rows, out_rows = windows
                flags = _pipeline_flags(
                    ((kv_start, kv_rows), (q_start, q_rows)),
                    ((kv_start, out_rows),),
                    blocks[1],
                    _BWD_INPUT_STAGES,
                )
                blocks = (*blocks, *windows, flags)
                scratch = (
                    *dkv_acc,
                    dq_acc,
                    *carries,
                    k_masked,
                    pltpu.VMEM((block_q, num_heads * dqk), q.dtype),
                    pltpu.VMEM((block_q, num_heads * dv_dim), grad_out.dtype),
                    # The pipeline's stages.
                    pltpu.VMEM((_BWD_INPUT_STAGES, block_k, num_heads * dqk), k.dtype),
                    pltpu.VMEM(
                        (_BWD_INPUT_STAGES, block_k, num_heads * dv_dim), v.dtype
                    ),
                    pltpu.VMEM((_BWD_INPUT_STAGES, block_q, num_heads * dqk), q.dtype),
                    pltpu.VMEM(
                        (_BWD_INPUT_STAGES, block_q, num_heads * dv_dim), grad_out.dtype
                    ),
                    pltpu.VMEM(
                        (2, block_k + _ALIGNMENT_ROWS, num_heads * dqk), k.dtype
                    ),
                    pltpu.VMEM(
                        (2, block_k + _ALIGNMENT_ROWS, num_heads * dv_dim), v.dtype
                    ),
                    pltpu.VMEM(
                        (2, block_k + _ALIGNMENT_ROWS, num_heads * dqk), q.dtype
                    ),
                    *(pltpu.SemaphoreType.DMA((_BWD_INPUT_STAGES,)),) * 4,
                    *(pltpu.SemaphoreType.DMA((2,)),) * 3,
                )
            else:
                kernel = functools.partial(
                    _jagged_bwd_fused_kernel,
                    alpha=alpha,
                    block_k=block_k,
                    block_q=block_q,
                    num_heads=num_heads,
                    tanh_silu=_tanh_silu_enabled(),
                    max_attn_len=max_attn_len,
                    full_attn_size=full_attn_size,
                )
                blocks = _sequence_blocks(
                    scalar_args[0], block_k, num_sequences * num_blocks
                )
                scratch = (*dkv_acc, dq_acc, *carries, k_masked)
        if columns is not None:
            kernel = _column_views(kernel, len(scalar_args) + len(blocks), columns)
        dk, dv, dq = pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((rows, num_heads * dqk), k.dtype),
                jax.ShapeDtypeStruct((rows, num_heads * dv_dim), v.dtype),
                jax.ShapeDtypeStruct((rows, num_heads * dqk), q.dtype),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=len(scalar_args) + len(blocks),
                in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 4,
                out_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 3,
                grid=(1,),
                scratch_shapes=scratch,
            ),
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=_FUSED_BACKWARD_VMEM_LIMIT,
            ),
            name="pallas_jagged_hstu_attention_bwd_fused",
        )(*scalar_args, *blocks, *backward_hbm_args)
        dq, dk, dv = (
            _zero_unvisited_tail(grad, seq_offsets)[: q.shape[0]].reshape(
                q.shape[0], num_heads, -1
            )
            for grad in (dq, dk, dv)
        )
        return dq, dk, dv

    kv_stage_rows = block_k + _ALIGNMENT_ROWS
    dkv_scratch = (
        pltpu.VMEM((2 * kv_stage_rows, num_heads, dqk), k.dtype),
        pltpu.VMEM((2 * kv_stage_rows, num_heads, dv_dim), v.dtype),
        pltpu.VMEM((num_heads, block_k, dqk), jnp.float32),
        pltpu.VMEM((num_heads, block_k, dv_dim), jnp.float32),
        pltpu.VMEM((block_k, num_heads, dqk), k.dtype),
        pltpu.VMEM((block_k, num_heads, dv_dim), v.dtype),
        pltpu.SemaphoreType.DMA((2,)),
    )
    dk_shape = jax.ShapeDtypeStruct((q.shape[0], num_heads, dqk), k.dtype)
    dv_shape = jax.ShapeDtypeStruct((q.shape[0], num_heads, dv_dim), v.dtype)
    dq_shape = jax.ShapeDtypeStruct((q.shape[0], num_heads, dqk), q.dtype)
    kernel_params = {
        "alpha": alpha,
        "block_k": block_k,
        "block_q": block_q,
        "tanh_silu": _tanh_silu_enabled(),
        "max_attn_len": max_attn_len,
        "full_attn_size": full_attn_size,
    }
    num_query_groups = dq_padded_seq_len // query_group_rows
    q_stage_rows = query_group_rows + _ALIGNMENT_ROWS
    dq_grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=4,
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 4,
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        grid=(num_sequences, num_query_groups),
        scratch_shapes=(
            pltpu.VMEM((2 * q_stage_rows, num_heads, dqk), q.dtype),
            pltpu.VMEM((2 * q_stage_rows, num_heads, dv_dim), grad_out.dtype),
            pltpu.VMEM((num_heads, query_group_rows, dqk), jnp.float32),
            pltpu.VMEM((query_group_rows, num_heads, dqk), q.dtype),
            pltpu.VMEM((num_heads, query_group_rows, dqk), q.dtype),
            pltpu.VMEM((num_heads, query_group_rows, dv_dim), grad_out.dtype),
            pltpu.SemaphoreType.DMA((2,)),
        ),
    )
    dq = pl.pallas_call(
        functools.partial(
            _jagged_bwd_dq_kernel,
            query_tiles_per_program=query_tiles_per_program,
            **kernel_params,
        ),
        out_shape=dq_shape,
        grid_spec=dq_grid_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel")
        ),
        name="pallas_jagged_hstu_attention_bwd_dq",
    )(*scalar_args, *backward_hbm_args)
    dk, dv = pl.pallas_call(
        functools.partial(_jagged_bwd_dkv_kernel, **kernel_params),
        out_shape=(dk_shape, dv_shape),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 4,
            out_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 2,
            grid=(num_sequences, num_kv_blocks),
            scratch_shapes=dkv_scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel")
        ),
        name="pallas_jagged_hstu_attention_bwd_dkv",
    )(*scalar_args, *backward_hbm_args)
    # The programs write every row of every sequence; only the tail after the
    # last sequence needs zeros.
    dq, dk, dv = (_zero_unvisited_tail(grad, seq_offsets) for grad in (dq, dk, dv))
    return dq, dk, dv


@_in_32bit_index_mode
def pallas_jagged_hstu_attention_backward(
    grad_out: jax.Array,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    seq_offsets: jax.Array,
    num_targets: jax.Array,
    attn_scale: jax.Array,
    *,
    max_seq_len: int,
    alpha: float,
    interpret: bool,
    block_k: int | None = None,
    block_q: int | None = None,
    query_tiles_per_program: int | None = None,
    max_attn_len: int = 0,
    full_attn_size: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute HSTU gradients while reading Q/K/V from packed storage.
    ``max_attn_len`` and ``full_attn_size`` as in ``pallas_jagged_hstu_attention``."""
    from recir.ops.pallas.hstu_attention import pallas_hstu_attention_backward

    block_k, block_q, query_tiles_per_program = _tile_config(
        block_k,
        block_q,
        query_tiles_per_program,
        max_seq_len=max_seq_len,
        backward=True,
    )
    _validate_jagged_hstu_attention_inputs(
        q,
        k,
        v,
        seq_offsets,
        num_targets,
        max_seq_len=max_seq_len,
        block_k=block_k,
        block_q=block_q,
        query_tiles_per_program=query_tiles_per_program,
        max_attn_len=max_attn_len,
        full_attn_size=full_attn_size,
    )
    if grad_out.shape != v.shape:
        raise ValueError("grad_out must have packed shape [T, H, Dv]")
    if grad_out.dtype != v.dtype:
        raise ValueError("grad_out and v must have the same dtype")

    if interpret:
        q_dense, lengths = _packed_to_dense(q, seq_offsets, max_seq_len)
        k_dense, _ = _packed_to_dense(k, seq_offsets, max_seq_len)
        v_dense, _ = _packed_to_dense(v, seq_offsets, max_seq_len)
        dq, dk, dv = pallas_hstu_attention_backward(
            _packed_to_dense(grad_out, seq_offsets, max_seq_len)[0] * attn_scale,
            q_dense,
            k_dense,
            v_dense,
            lengths,
            num_targets,
            alpha,
            1.0,
            interpret=True,
            block_k=block_k,
            block_q=block_q,
            max_attn_len=max_attn_len,
            full_attn_size=full_attn_size,
        )
        return _dense_gradients_to_packed(dq, dk, dv, seq_offsets, q.shape[0])
    else:
        if q.dtype != jnp.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
            raise ValueError(
                "the native packed Pallas backward currently requires bf16 Q/K/V"
            )
        if block_q % 128 != 0 or block_k % 128 != 0:
            raise ValueError("native TPU block_q and block_k must be multiples of 128")
        return _native_jagged_hstu_attention_backward(
            grad_out,
            q,
            k,
            v,
            seq_offsets,
            num_targets,
            attn_scale,
            max_seq_len=max_seq_len,
            alpha=alpha,
            block_k=block_k,
            block_q=block_q,
            query_tiles_per_program=query_tiles_per_program,
            max_attn_len=max_attn_len,
            full_attn_size=full_attn_size,
        )


def _validate_jagged_hstu_attention_inputs(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    seq_offsets: jax.Array,
    num_targets: jax.Array | None,
    *,
    max_seq_len: int,
    block_k: int,
    block_q: int,
    query_tiles_per_program: int,
    max_attn_len: int = 0,
    full_attn_size: int = 0,
) -> int:
    """Shape checks, returning the sequence count.

    Every sequence must be at most ``max_seq_len`` long. That cannot be checked
    here: the lengths live in ``seq_offsets``, which is traced, and the packed
    buffer's own size says nothing about them -- it is allocated for
    ``B + 1`` slots, so bounding ``q.shape[0]`` by ``B * max_seq_len`` rejects
    valid input. A longer sequence leaves rows inside ``[0, seq_offsets[-1])``
    that no grid program writes and the tail zeroing starts after; callers
    truncate with ``jagged_to_padded_dense(..., [max_seq_len])``.
    """
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("q, k, and v must have shape [T, H, D]")
    if q.shape[:2] != k.shape[:2] or q.shape[:2] != v.shape[:2]:
        raise ValueError("q, k, and v must share packed-token and head dimensions")
    if q.shape[2] != k.shape[2]:
        raise ValueError("q and k must share their feature dimension")
    if seq_offsets.ndim != 1 or seq_offsets.shape[0] < 2:
        raise ValueError("seq_offsets must have shape [B + 1]")
    num_sequences = seq_offsets.shape[0] - 1
    if num_targets is not None and num_targets.shape != (num_sequences,):
        raise ValueError("num_targets must have shape [B]")
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive")
    if min(block_q, block_k, query_tiles_per_program) <= 0:
        raise ValueError(
            "block_q, block_k, and query_tiles_per_program must be positive"
        )
    if max_attn_len < 0 or full_attn_size < 0:
        raise ValueError("max_attn_len and full_attn_size must be non-negative")
    if bool(full_attn_size) != bool(max_attn_len):
        # Without global rows Hammer keeps the targets in the band; the kernels
        # make them global.
        raise ValueError("max_attn_len and full_attn_size must be set together")
    return num_sequences


@_in_32bit_index_mode
def pallas_jagged_hstu_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    seq_offsets: jax.Array,
    num_targets: jax.Array | None = None,
    *,
    max_seq_len: int,
    scale: float | None = None,
    inv_n: float | jax.Array | None = None,
    interpret: bool = False,
    block_k: int | None = None,
    block_q: int | None = None,
    query_tiles_per_program: int | None = None,
    max_attn_len: int = 0,
    full_attn_size: int = 0,
) -> jax.Array:
    """Compute HSTU attention from packed Q/K/V and return packed output.

    ``interpret=True`` uses the dense Pallas interpreter path because native
    runtime-sized DMA extents cannot be discharged by the CPU interpreter.

    ``max_attn_len > 0`` makes the attention semi-local, as hammer's
    ``max_attn_len`` / ``full_attn_size``: the last ``full_attn_size`` history
    rows and the targets see their whole causal prefix, and every other row
    only itself and the ``max_attn_len`` rows before it. The programs skip the
    KV (or query) tiles outside the band.
    """
    block_k, block_q, query_tiles_per_program = _tile_config(
        block_k,
        block_q,
        query_tiles_per_program,
        max_seq_len=max_seq_len,
        backward=False,
    )
    num_sequences = _validate_jagged_hstu_attention_inputs(
        q,
        k,
        v,
        seq_offsets,
        num_targets,
        max_seq_len=max_seq_len,
        block_k=block_k,
        block_q=block_q,
        query_tiles_per_program=query_tiles_per_program,
        max_attn_len=max_attn_len,
        full_attn_size=full_attn_size,
    )
    if num_targets is None:
        num_targets = jnp.zeros((num_sequences,), dtype=seq_offsets.dtype)
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[2])
    if inv_n is None:
        inv_n = 1.0 / max_seq_len
    resolved_inv_n: Any = inv_n
    if interpret:
        q_dense, lengths = _packed_to_dense(q, seq_offsets, max_seq_len)
        k_dense, _ = _packed_to_dense(k, seq_offsets, max_seq_len)
        v_dense, _ = _packed_to_dense(v, seq_offsets, max_seq_len)
        # The dense kernel takes a static 1/n; an array one scales the output.
        static_inv_n = isinstance(resolved_inv_n, (int, float))
        dense_output = pallas_hstu_attention(
            q_dense,
            k_dense,
            v_dense,
            lengths,
            num_targets,
            scale=scale,
            inv_n=resolved_inv_n if static_inv_n else 1.0,
            interpret=True,
            block_q=block_q,
            block_k=block_k,
            max_attn_len=max_attn_len,
            full_attn_size=full_attn_size,
        )
        if not static_inv_n:
            dense_output = (dense_output * resolved_inv_n).astype(q.dtype)
        return _dense_values_to_packed((dense_output,), seq_offsets, q.shape[0])[0]

    if q.dtype != jnp.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("the native packed Pallas path currently requires bf16 Q/K/V")
    if block_q % 128 != 0 or block_k % 128 != 0:
        raise ValueError("native TPU block_q and block_k must be multiples of 128")
    return _native_jagged_hstu_attention(
        q,
        k,
        v,
        seq_offsets,
        num_targets,
        max_seq_len,
        scale,
        resolved_inv_n,
        block_k,
        block_q,
        query_tiles_per_program,
        max_attn_len,
        full_attn_size,
    )


def _validate_columns(projections: jax.Array, columns: QKVColumns) -> None:
    if projections.ndim != 2:
        raise ValueError("projections must have shape [T, W]")
    if projections.dtype != jnp.bfloat16:
        raise ValueError("the native packed Pallas path currently requires bf16 Q/K/V")
    qk_width = columns.num_heads * columns.dqk
    widths = (qk_width, qk_width, columns.num_heads * columns.dv)
    for start, width in zip((columns.q, columns.k, columns.v), widths):
        if start < 0 or start % 128 or start + width > projections.shape[1]:
            raise ValueError(
                f"columns {columns} do not fit lane-aligned in {projections.shape}"
            )


@_in_32bit_index_mode
def pallas_jagged_hstu_attention_columns(
    projections: jax.Array,
    columns: QKVColumns,
    seq_offsets: jax.Array,
    num_targets: jax.Array,
    *,
    max_seq_len: int,
    scale: float,
    inv_n: float | jax.Array,
) -> jax.Array:
    """``pallas_jagged_hstu_attention`` (native TPU path) on Q, K and V read in
    place from their ``columns`` of one ``[T, W]`` projection output."""
    _validate_columns(projections, columns)
    block_k, block_q, query_tiles_per_program = _tile_config(
        None,
        None,
        None,
        max_seq_len=max_seq_len,
        backward=False,
    )
    resolved_inv_n: Any = inv_n
    return _native_jagged_hstu_attention(
        projections,
        projections,
        projections,
        seq_offsets,
        num_targets,
        max_seq_len,
        scale,
        resolved_inv_n,
        block_k,
        block_q,
        query_tiles_per_program,
        columns=columns,
    )


@_in_32bit_index_mode
def pallas_jagged_hstu_attention_columns_backward(
    grad_out: jax.Array,
    projections: jax.Array,
    columns: QKVColumns,
    seq_offsets: jax.Array,
    num_targets: jax.Array,
    attn_scale: jax.Array,
    *,
    max_seq_len: int,
    alpha: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``pallas_jagged_hstu_attention_backward`` (fused native TPU path) on Q, K
    and V read in place from their ``columns`` of ``projections``."""
    _validate_columns(projections, columns)
    if grad_out.shape != (projections.shape[0], columns.num_heads, columns.dv):
        raise ValueError("grad_out must have packed shape [T, H, Dv]")
    block_k, block_q, query_tiles_per_program = _tile_config(
        None,
        None,
        None,
        max_seq_len=max_seq_len,
        backward=True,
    )
    return _native_jagged_hstu_attention_backward(
        grad_out,
        projections,
        projections,
        projections,
        seq_offsets,
        num_targets,
        attn_scale,
        max_seq_len=max_seq_len,
        alpha=alpha,
        block_k=block_k,
        block_q=block_q,
        query_tiles_per_program=query_tiles_per_program,
        columns=columns,
    )
