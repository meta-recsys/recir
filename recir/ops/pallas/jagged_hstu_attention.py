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
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from recir.ops.pallas.hstu_attention import (
    hstu_attention_reference,
    pallas_hstu_attention,
)

_ALIGNMENT_ROWS = 8
_SAFE_TAIL_ROWS = _ALIGNMENT_ROWS - 1
_DEFAULT_BLOCK = 640
_DEFAULT_QUERY_TILES_PER_PROGRAM = 4
_DEFAULT_BACKWARD_QUERY_TILES_PER_PROGRAM = 2
_FUSED_BACKWARD_VMEM_LIMIT = 56 * 1024 * 1024
_FUSED_BACKWARD_SCORE_TILES = 4
# Rows per query strip when a causal tile on the diagonal is computed in strips.
_QUERY_STRIP_ROWS = 128
_AXIS = "torch_dist"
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


def _pad_seqs_per_device(padded_batch_size: int) -> int:
    if _PAD_SEQS_PER_DEVICE is None or _PADDED_NUM_SEQUENCES is None:
        raise RuntimeError("packed Pallas HSTU padding rows were not configured")
    if padded_batch_size != _PADDED_NUM_SEQUENCES:
        raise ValueError(
            "packed Pallas HSTU traced batch does not match its padding configuration"
        )
    return _PAD_SEQS_PER_DEVICE


def _assert_batch_aligned(
    seq_lengths: Any,
    world_size: int,
    local_token_count: int,
) -> None:
    if isinstance(seq_lengths, jax.core.Tracer):
        return
    local_batch = seq_lengths.shape[0] // world_size
    group_sums = seq_lengths.reshape(world_size, local_batch).sum(axis=1)
    sums = [int(value) for value in group_sums]
    if any(value != local_token_count for value in sums):
        raise ValueError(
            "packed Pallas HSTU requires each token shard to contain complete "
            f"sequences; per-device counts={sums}, expected={local_token_count}"
        )


def _drop_pad_rows(
    seq_lengths: Any,
    num_targets: Any,
    padded_batch_size: int,
) -> tuple[Any, Any]:
    pad_sequences = _pad_seqs_per_device(padded_batch_size)
    keep = int(seq_lengths.shape[0]) - pad_sequences
    if keep <= 0:
        raise ValueError("packed Pallas HSTU padding removed every local sequence")
    return seq_lengths[:keep], num_targets[:keep]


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


def _in_32bit_index_mode(fn: Any) -> Any:
    """Trace the pallas kernels with 32-bit integer defaults.

    Scoped rather than global, so callers that need ``JAX_ENABLE_X64=1``
    elsewhere keep it.
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        previous = jax.config.values["jax_enable_x64"]
        if not previous:
            return fn(*args, **kwargs)
        jax.config.update("jax_enable_x64", False)
        try:
            return fn(*args, **kwargs)
        finally:
            jax.config.update("jax_enable_x64", previous)

    return wrapper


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


def _tail_zero_kernel(seq_off_ref, src, out_hbm_ref, *, rows: int, last: int) -> None:
    index = pl.program_id(0)
    # 2-D rows are tiled in groups of 8, and the 2-D kernels write the group the
    # last sequence ends in.
    align = _ALIGNMENT_ROWS if len(out_hbm_ref.shape) == 2 else 1
    if align > 1:
        rows = _tile_rows(rows)

    def _emit(dst_ref) -> None:
        dst_ref[...] = jnp.zeros_like(dst_ref)

    def _window(_):
        tail_start = seq_off_ref[last]
        tail_start = tail_start + (-tail_start) % align
        start_raw = jnp.maximum(index * _TAIL_ZERO_BLOCK, tail_start)
        stop = jnp.minimum((index + 1) * _TAIL_ZERO_BLOCK, rows)
        size = jnp.clip(stop - start_raw, 0, _TAIL_ZERO_BLOCK)
        start = pl.multiple_of(jnp.clip(start_raw, 0, max(rows - align, 0)), align)
        return pl.ds(start, size), *(0,) * (len(out_hbm_ref.shape) - 1)

    pltpu.emit_pipeline(
        _emit,
        grid=(1,),
        out_specs=(
            pl.BlockSpec(
                (pl.BoundedSlice(_TAIL_ZERO_BLOCK), *out_hbm_ref.shape[1:]),
                _window,
                memory_space=pltpu.VMEM,
            ),
        ),
    )(out_hbm_ref)


def _zero_unvisited_tail(packed: jax.Array, seq_offsets: jax.Array) -> jax.Array:
    """Zero ``[seq_offsets[-1], L)``, the rows no grid program writes (for 2-D
    ``packed``, from the next multiple of 8).

    Each block clamps its write to that region, so blocks before it transfer
    nothing. Aliasing a zeroed buffer to the output also works, but memsets the
    whole tensor.
    """
    rows = int(packed.shape[0])
    return pl.pallas_call(
        functools.partial(
            _tail_zero_kernel, rows=rows, last=int(seq_offsets.shape[0]) - 1
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(pl.cdiv(rows, _TAIL_ZERO_BLOCK),),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        ),
        out_shape=jax.ShapeDtypeStruct(packed.shape, packed.dtype),
        input_output_aliases={1: 0},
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


def _tile_rows(rows: int) -> int:
    """The rows of a 2-D HBM array's buffer: its (8, 128) tiles are whole, so DMA
    windows may run up to here. A window ending in a partial final tile would
    drop the rows in it."""
    return rows + (-rows) % _ALIGNMENT_ROWS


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


def _jagged_fwd_kernel(  # noqa: C901
    seq_offsets_ref,
    aligned_offsets_ref,
    num_targets_ref,
    attn_scale_ref,
    group_sequence_ref,
    group_index_ref,
    num_groups_ref,
    q_hbm_ref,
    k_hbm_ref,
    v_hbm_ref,
    out_hbm_ref,
    output_acc_ref,
    out_carry_ref,
    *,
    alpha: float,
    block_k: int,
    block_q: int,
    query_tiles_per_program: int,
    num_heads: int,
    tanh_silu: bool = False,
) -> None:
    """The forward for sequences longer than a block, on 2-D ``[rows, heads *
    dim]`` arrays like the single-block kernel.

    The query groups that hold rows of their sequence are one pipeline, in
    order: while one group computes, the next one's queries are staged and the
    previous one's output is written. ``group_sequence_ref[i]`` and
    ``group_index_ref[i]`` name the i-th group. Rows are stage rows (see
    ``_single_block_stage``): group ``g`` holds query rows ``[g * group_rows, (g
    + 1) * group_rows)`` of its sequence's stage and sees the key blocks
    ``[b * block_k, (b + 1) * block_k)`` up to them. The output is written as in
    ``_single_block_pipeline``, handing the row group a sequence ends in to the
    next sequence.
    """
    num_sequences = seq_offsets_ref.shape[0] - 1
    inv_n = attn_scale_ref[0]
    rows = _tile_rows(q_hbm_ref.shape[0])
    group_rows = block_q * query_tiles_per_program
    dim = out_hbm_ref.shape[1] // num_heads

    def _group(index):
        """(sequence, query group, stage start, length, prefix, the group's
        first stage row) of the pipeline's ``index``-th group."""
        sequence = group_sequence_ref[index]
        query_group = group_index_ref[index]
        stage_start, length, prefix = _single_block_stage(seq_offsets_ref, sequence)
        return (
            sequence,
            query_group,
            stage_start,
            length,
            prefix,
            query_group * group_rows,
        )

    def _last(sequence):
        return seq_offsets_ref[sequence + 1] == seq_offsets_ref[num_sequences]

    def _q_window(index):
        _, _, stage_start, _, _, group_first = _group(index)
        q_start = stage_start + group_first
        return pl.ds(q_start, jnp.minimum(group_rows, rows - q_start)), 0

    def _out_window(index):
        sequence, _, stage_start, length, prefix, group_first = _group(index)
        local_end = prefix + length - group_first
        out_rows = jnp.where(
            local_end <= group_rows,
            jnp.where(
                _last(sequence),
                local_end + (-local_end) % _ALIGNMENT_ROWS,
                local_end - local_end % _ALIGNMENT_ROWS,
            ),
            group_rows,
        )
        return pl.ds(stage_start + group_first, out_rows), 0

    def _query_group(q_stage_ref, out_ref) -> None:
        sequence, query_group, stage_start, length, prefix, group_first = _group(
            pl.program_id(0)
        )
        end = prefix + length
        first_target = end - num_targets_ref[sequence]
        output_acc_ref[...] = jnp.zeros_like(output_acc_ref)

        def _accumulate(k_stage_ref, v_stage_ref) -> None:
            key_first = pl.program_id(0) * block_k
            # V is zeroed outside the sequence like K: rows past the array's end
            # hold stale data, which must not meet a zero weight.
            k_tile = _split_heads(
                _sequence_rows(k_stage_ref, prefix - key_first, length), num_heads
            )
            v_tile = _split_heads(
                _sequence_rows(v_stage_ref, prefix - key_first, length), num_heads
            )

            for query_tile in range(query_tiles_per_program):
                query_offset = query_tile * block_q
                query_first = group_first + query_offset
                active = (query_first < end) & (
                    key_first < jnp.minimum(query_first + block_q, end)
                )
                # Every key is history and precedes every query.
                interior = (key_first + block_k <= query_first) & (
                    key_first + block_k <= first_target
                )

                def _accumulate_query_tile(
                    masked: bool,
                    strips: list[tuple[int, int, int]],
                    query_offset=query_offset,
                    query_first=query_first,
                ) -> None:
                    """Accumulate each strip's query rows [first, first + rows)
                    of the tile against keys [0, keys) of the KV tile."""
                    q_tile = _split_heads(
                        q_stage_ref[query_offset : query_offset + block_q, :],
                        num_heads,
                    )
                    for first, strip_rows, keys in strips:
                        scores = jax.lax.dot(
                            q_tile[:, first : first + strip_rows, :],
                            k_tile[:, :keys, :],
                            dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                            preferred_element_type=jnp.float32,
                        )
                        if tanh_silu:
                            h = scores * (0.5 * alpha)
                            weights = h + h * jnp.tanh(h)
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
                            v_tile[:, :keys, :],
                            dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                            preferred_element_type=jnp.float32,
                        )
                        acc_rows = pl.ds(query_offset + first, strip_rows)
                        output_acc_ref[:, acc_rows, :] = (
                            output_acc_ref[:, acc_rows, :] + output_update
                        )

                whole = [(0, block_q, block_k)]
                pl.when(active & interior)(
                    functools.partial(_accumulate_query_tile, False, whole)
                )
                # On the diagonal, a query sees only keys at or before it. With
                # logistic SiLU, Mosaic compiles the strips into a far slower
                # kernel (8.8 -> 30 ms for a 3,584-row layer), so they are
                # tanh-only here.
                if block_q == block_k and tanh_silu:
                    diagonal = key_first == query_first
                    pl.when(active & diagonal)(
                        functools.partial(
                            _accumulate_query_tile, True, _query_strips(block_q)
                        )
                    )
                    masked_whole = active & ~interior & ~diagonal
                else:
                    masked_whole = active & ~interior
                pl.when(masked_whole)(
                    functools.partial(_accumulate_query_tile, True, whole)
                )

        def _kv_window(kv_block):
            kv_start = pl.multiple_of(stage_start + kv_block * block_k, _ALIGNMENT_ROWS)
            return pl.ds(kv_start, jnp.minimum(block_k, rows - kv_start)), 0

        kv_specs = tuple(
            pl.BlockSpec(
                (pl.BoundedSlice(block_k), ref.shape[1]),
                _kv_window,
                memory_space=pltpu.VMEM,
                pipeline_mode=pl.Buffered(buffer_count=2),
            )
            for ref in (k_hbm_ref, v_hbm_ref)
        )
        pltpu.emit_pipeline(
            _accumulate,
            grid=(_cdiv(jnp.minimum(group_first + group_rows, end), block_k),),
            in_specs=kv_specs,
            dimension_semantics=(pltpu.ARBITRARY,),
        )(k_hbm_ref, v_hbm_ref)

        for head in range(num_heads):
            output = output_acc_ref[head]
            if tanh_silu:
                output = output * inv_n
            out_ref[:group_rows, head * dim : (head + 1) * dim] = output.astype(
                out_ref.dtype
            )
        local_end = end - group_first
        _carry_row_groups(
            out_ref,
            out_carry_ref,
            prefix,
            local_end,
            starts=query_group == 0,
            ends=local_end <= group_rows,
            last=_last(sequence),
        )

    pltpu.emit_pipeline(
        _query_group,
        grid=(num_groups_ref[0],),
        in_specs=(
            pl.BlockSpec(
                (pl.BoundedSlice(group_rows), q_hbm_ref.shape[1]),
                _q_window,
                memory_space=pltpu.VMEM,
            ),
        ),
        # The group after the tile: a sequence ending at the tile's end carries
        # it, and the last sequence can write it.
        out_specs=(
            pl.BlockSpec(
                (pl.BoundedSlice(group_rows + _ALIGNMENT_ROWS), out_hbm_ref.shape[1]),
                _out_window,
                memory_space=pltpu.VMEM,
            ),
        ),
    )(q_hbm_ref, out_hbm_ref)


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
) -> jax.Array:
    num_sequences = seq_offsets.shape[0] - 1
    num_heads = q.shape[1]
    dv = v.shape[2]
    aligned_offsets = _aligned_sequence_offsets(seq_offsets)
    # A sequence lies in the first ``seq_rows`` rows of its stage.
    seq_rows = _single_block_seq_rows(max_seq_len)
    query_tiles_per_program = min(query_tiles_per_program, pl.cdiv(seq_rows, block_q))
    query_group_rows = block_q * query_tiles_per_program
    tail_rows = max(query_group_rows, block_k) + _ALIGNMENT_ROWS
    single_block = _single_block_fits(max_seq_len, block_q, block_k)
    q_in, k_in, v_in = _flat_rows((q, k, v))
    scalar_args, hbm_args = _native_qkv_inputs(
        q_in,
        k_in,
        v_in,
        seq_offsets,
        num_targets,
        inv_n,
        tail_rows=tail_rows,
    )
    scalar_args = (scalar_args[0], aligned_offsets, *scalar_args[1:])
    out_shape = jax.ShapeDtypeStruct((hbm_args[0].shape[0], num_heads * dv), q.dtype)
    if single_block:
        output = pl.pallas_call(
            functools.partial(
                _jagged_fwd_single_block_kernel,
                alpha=scale,
                block=block_k,
                seq_rows=seq_rows,
                num_heads=num_heads,
                tanh_silu=_tanh_silu_enabled(),
            ),
            out_shape=out_shape,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=4,
                in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 3,
                out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
                grid=(1,),
                scratch_shapes=(
                    pltpu.VMEM((_ALIGNMENT_ROWS, num_heads * dv), q.dtype),
                ),
            ),
            name="pallas_jagged_hstu_attention_fwd_single_block",
        )(*scalar_args, *hbm_args)
    else:
        groups = _sequence_blocks(
            scalar_args[0],
            query_group_rows,
            num_sequences * pl.cdiv(seq_rows, query_group_rows),
        )
        output = pl.pallas_call(
            functools.partial(
                _jagged_fwd_kernel,
                alpha=scale,
                block_k=block_k,
                block_q=block_q,
                query_tiles_per_program=query_tiles_per_program,
                num_heads=num_heads,
                tanh_silu=_tanh_silu_enabled(),
            ),
            out_shape=out_shape,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=7,
                in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 3,
                out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
                grid=(1,),
                scratch_shapes=(
                    pltpu.VMEM((num_heads, query_group_rows, dv), jnp.float32),
                    pltpu.VMEM((_ALIGNMENT_ROWS, num_heads * dv), q.dtype),
                ),
            ),
            name="pallas_jagged_hstu_attention_fwd_pipelined",
        )(*scalar_args, *groups, *hbm_args)
    output = _zero_unvisited_tail(output, seq_offsets)
    return output[: q.shape[0]].reshape(q.shape[0], num_heads, dv)


def sample_sharded_jagged_hstu_attention(
    q: Any,
    k: Any,
    v: Any,
    seq_offsets: Any,
    num_targets: Any,
    attn_scale: Any,
    *,
    max_seq_len: int,
    alpha: float,
    world_size: int,
    mesh: Any,
    interpret: bool,
    run_kernel: Callable[..., Any] | None = None,
) -> Any:
    """Run packed attention shard-locally on complete sequences."""
    total_length = int(q.shape[0])
    padded_batch_size = int(seq_offsets.shape[0]) - 1
    if total_length % world_size or padded_batch_size % world_size:
        raise ValueError("packed token and sequence counts must divide world_size")
    local_token_count = total_length // world_size
    seq_lengths = seq_offsets[1:] - seq_offsets[:-1]
    _assert_batch_aligned(seq_lengths, world_size, local_token_count)

    def _default_runner(q_, k_, v_, offsets_, targets_, scale_):
        return pallas_jagged_hstu_attention(
            q_,
            k_,
            v_,
            offsets_,
            targets_,
            max_seq_len=max_seq_len,
            scale=alpha,
            inv_n=scale_,
            interpret=interpret,
        )

    runner = _default_runner if run_kernel is None else run_kernel

    def _call(q_, k_, v_, lengths_, targets_, scale_):
        lengths_, targets_ = _drop_pad_rows(lengths_, targets_, padded_batch_size)
        local_offsets = jnp.concatenate(
            (jnp.zeros((1,), dtype=lengths_.dtype), jnp.cumsum(lengths_))
        )
        return runner(q_, k_, v_, local_offsets, targets_, scale_)

    mapped: Any = jax.shard_map(
        _call,
        mesh=mesh,
        in_specs=(
            jax.sharding.PartitionSpec(_AXIS, None, None),
            jax.sharding.PartitionSpec(_AXIS, None, None),
            jax.sharding.PartitionSpec(_AXIS, None, None),
            jax.sharding.PartitionSpec(_AXIS),
            jax.sharding.PartitionSpec(_AXIS),
            jax.sharding.PartitionSpec(),
        ),
        out_specs=jax.sharding.PartitionSpec(_AXIS, None, None),
        check_vma=False,
    )
    return mapped(q, k, v, seq_lengths, num_targets, attn_scale)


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
) -> int:
    """VMEM the multi-block fused backward needs: its scratch, its pipeline
    buffers and the f32 ``[H, block_q, block_k]`` temporaries of a query tile.

    Only the sequence's dQ accumulator grows with the layer, so a long enough
    layer cannot fit ``_FUSED_BACKWARD_VMEM_LIMIT`` and takes the unfused path.
    """
    row = num_heads * (dqk + dv) * itemsize
    kv_stages = 2 * (block_k + _ALIGNMENT_ROWS) * row
    q_pipeline = 2 * (block_q + _ALIGNMENT_ROWS) * row
    dkv_tiles = 3 * block_k * row + block_k * num_heads * (dqk + dv) * 4
    dq_pipeline = 2 * block_q * num_heads * dqk * itemsize
    dq_accumulator = num_heads * padded_seq_len * dqk * 4
    temporaries = _FUSED_BACKWARD_SCORE_TILES * num_heads * block_q * block_k * 4
    return (
        kv_stages + q_pipeline + dkv_tiles + dq_pipeline + dq_accumulator + temporaries
    )


def _tanh_silu_grad_x2(h: jax.Array, t: jax.Array) -> jax.Array:
    """``2 * silu'(2h)`` given ``t = tanh(h)``."""
    return 1.0 + t + h * (1.0 - t * t)


def _keys_precede_queries(kv_start, block_k: int, query_start, max_id) -> Any:
    """Whether the whole key tile is history strictly before the query tile.

    Then every (query, key) pair passes the causal and target test, and keys are
    below ``length``; only queries at or past ``length`` can still be invalid.
    """
    kv_end = kv_start + block_k
    return (kv_end <= query_start) & (kv_end <= max_id)


def _attention_mask(query_start, block_q: int, key_positions, key_ids, max_id, length):
    query_positions = query_start + jnp.arange(block_q, dtype=jnp.int32)
    query_ids = jnp.minimum(query_positions, max_id)
    causal = (query_ids[:, None] - key_ids[None, :]) > 0
    diagonal = query_positions[:, None] == key_positions[None, :]
    return (
        (causal | diagonal)
        & (query_positions[:, None] < length)
        & (key_positions[None, :] < length)
    )


def _jagged_bwd_dq_kernel(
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

        def _accumulate(k_stage_ref, v_stage_ref) -> None:
            kv_block = pl.program_id(0)
            kv_start = kv_block * block_k
            key_positions = kv_start + jnp.arange(block_k, dtype=jnp.int32)
            key_ids = jnp.minimum(key_positions, max_id)
            k_tile = (
                jnp.swapaxes(k_stage_ref[pl.ds(prefix, block_k), :, :], 0, 1) * k_scale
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
                        ds = dp * _tanh_silu_grad_x2(scores, jnp.tanh(scores))
                    else:
                        ds = dp * _silu_grad(scores)
                    if masked:
                        valid = _attention_mask(
                            query_start, block_q, key_positions, key_ids, max_id, length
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
                aligned_start + kv_block * block_k,
                _ALIGNMENT_ROWS,
            )
            return pl.ds(kv_aligned_start, kv_stage_rows), 0, 0

        query_group_end = jnp.minimum(query_group_start + query_group_rows, length)
        causal_upper = _cdiv(query_group_end, block_k)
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

        def _accumulate(q_stage_ref, do_stage_ref) -> None:
            query_block = first_query_block + pl.program_id(0)
            query_start = query_block * block_q
            q_tile = jnp.swapaxes(
                q_stage_ref[pl.ds(prefix, block_q), :, :],
                0,
                1,
            )
            do_tile = jnp.swapaxes(
                do_stage_ref[pl.ds(prefix, block_q), :, :],
                0,
                1,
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
                    h = scores * (0.5 * alpha)
                    t = jnp.tanh(h)
                    weights = h + h * t

                    def _score_grad(dp: jax.Array) -> jax.Array:
                        return dp * _tanh_silu_grad_x2(h, t)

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
                ds = _score_grad(dp)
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
            query_start = (first_query_block + query_block) * block_q
            query_aligned_start = pl.multiple_of(
                aligned_start + query_start,
                _ALIGNMENT_ROWS,
            )
            return pl.ds(query_aligned_start, q_stage_rows), 0, 0

        num_query_blocks = _cdiv(length, block_q) - first_query_block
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
    *,
    alpha: float,
    block_k: int,
    block_q: int,
    num_heads: int,
    tanh_silu: bool = False,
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
        stage_start, length, prefix = _single_block_stage(seq_offsets_ref, sequence)
        return sequence, kv_block, stage_start, length, prefix, kv_block * block_k

    def _last(sequence):
        return seq_offsets_ref[sequence + 1] == seq_offsets_ref[num_sequences]

    def _out_rows(local_end, block: int, last):
        """Rows a block's output window writes, ``local_end`` being the
        sequence's end in the block's rows."""
        return jnp.where(
            local_end <= block,
            jnp.where(
                last,
                local_end + (-local_end) % _ALIGNMENT_ROWS,
                local_end - local_end % _ALIGNMENT_ROWS,
            ),
            block,
        )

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
        dk_acc_ref[...] = jnp.zeros_like(dk_acc_ref)
        dv_acc_ref[...] = jnp.zeros_like(dv_acc_ref)

        @pl.when(kv_block == 0)
        def _clear_dq() -> None:
            dq_acc_ref[...] = jnp.zeros_like(dq_acc_ref)

        # Q, K and dO are zeroed outside the sequence, so the rows of the
        # neighbouring sequences, and the stale stage rows past the array's end,
        # add nothing to dQ, dK and dV.
        k_tile = _split_heads(
            _sequence_rows(k_stage_ref, prefix - key_first, length), num_heads
        )
        v_tile = _split_heads(v_stage_ref[...], num_heads)
        first_query_block = key_first // block_q

        def _accumulate(q_stage_ref, do_stage_ref) -> None:
            query_block = first_query_block + pl.program_id(0)
            query_first = query_block * block_q
            q_tile = _split_heads(
                _sequence_rows(q_stage_ref, prefix - query_first, length), num_heads
            )
            do_tile = _split_heads(
                _sequence_rows(do_stage_ref, prefix - query_first, length), num_heads
            )

            def _update(
                first: int, strip_rows: int, keys: int, masked: bool = True
            ) -> None:
                """Accumulate query rows [first, first + strip_rows) of the
                block against keys [0, keys) of the KV tile; ``masked=False``
                when every key is history before every query."""
                q_rows = q_tile[:, first : first + strip_rows, :]
                do_rows = do_tile[:, first : first + strip_rows, :]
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
                    h = scores * (0.5 * alpha)
                    t = jnp.tanh(h)
                    weights = h + h * t

                    def _score_grad(dp: jax.Array) -> jax.Array:
                        return dp * _tanh_silu_grad_x2(h, t)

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
                ds = _score_grad(dp)
                if valid is not None:
                    ds = jnp.where(valid[None, :, :], ds, 0)
                ds = cast(Any, ds).astype(q_tile.dtype)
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
                dk_acc_ref[:, :keys, :] = dk_acc_ref[:, :keys, :] + dk_update
                dv_acc_ref[:, :keys, :] = dv_acc_ref[:, :keys, :] + dv_update
                dq_rows = pl.ds(pl.multiple_of(query_first + first, 8), strip_rows)
                dq_acc_ref[:, dq_rows, :] = dq_acc_ref[:, dq_rows, :] + dq_update

            if block_q == block_k:
                # On the diagonal, a query sees only keys at or before it. Below
                # it, a key tile that ends before the first target is history
                # every query sees.
                diagonal = query_block == kv_block
                history = key_first + block_k <= first_target

                @pl.when(diagonal)
                def _diagonal() -> None:
                    for first, strip_rows, keys in _query_strips(block_q):
                        _update(first, strip_rows, keys)

                pl.when(~diagonal & history)(
                    lambda: _update(0, block_q, block_k, masked=False)
                )
                pl.when(~diagonal & ~history)(lambda: _update(0, block_q, block_k))
            else:
                _update(0, block_q, block_k)

        def _query_window(query_block):
            query_start = pl.multiple_of(
                stage_start + (first_query_block + query_block) * block_q,
                _ALIGNMENT_ROWS,
            )
            return pl.ds(query_start, jnp.minimum(block_q, rows - query_start)), 0

        pltpu.emit_pipeline(
            _accumulate,
            grid=(_cdiv(end, block_q) - first_query_block,),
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
            _carry_row_groups(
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
            _carry_row_groups(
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


def _single_block_pipeline(
    body, seq_offsets_ref, block: int, inputs, outputs, carries
) -> None:
    """Run ``body(*input_stages, *output_tiles)`` once per sequence, for sequences
    that fit one ``block``, with ``pl.program_id(0)`` the sequence.

    The sequences are one pipeline: while ``body`` computes one, the next one's
    inputs are staged and the previous one's outputs written. Inputs and outputs
    are 2-D ``[rows, heads * dim]``, the layout of the projections around the
    kernel, so XLA has nothing to relayout; ``rows`` is a multiple of 8. Each
    stage and output tile holds the rows from the 8-aligned row at or before the
    sequence start (see ``_single_block_stage``), and ``body`` writes each output
    in those rows.

    Rows are tiled in groups of 8, so a sequence writes the rows from its 8-aligned
    first row up to the 8-aligned row at or before its end. The rows before its
    start come from ``carries``, one ``[8, columns]`` buffer per output that
    holds the group the previous sequences ended in, and the group the sequence
    ends in is carried on. The last sequence also writes the group it ends in,
    zeroed past its end; ``_zero_unvisited_tail`` zeroes the groups after it.
    """
    in_rows = _tile_rows(inputs[0].shape[0])
    last_sequence = seq_offsets_ref.shape[0] - 2

    def _in_window(sequence):
        stage_start, _, _ = _single_block_stage(seq_offsets_ref, sequence)
        return pl.ds(stage_start, jnp.minimum(block, in_rows - stage_start)), 0

    def _out_window(sequence):
        stage_start, length, prefix = _single_block_stage(seq_offsets_ref, sequence)
        end = prefix + length
        rows = jnp.where(
            sequence == last_sequence,
            end + (-end) % _ALIGNMENT_ROWS,
            end - end % _ALIGNMENT_ROWS,
        )
        return pl.ds(stage_start, rows), 0

    def _sequence(*refs) -> None:
        body(*refs)
        sequence = pl.program_id(0)
        _, length, prefix = _single_block_stage(seq_offsets_ref, sequence)
        for tile_ref, carry_ref in zip(refs[len(inputs) :], carries):
            _carry_row_groups(
                tile_ref,
                carry_ref,
                prefix,
                prefix + length,
                last=sequence == last_sequence,
            )

    pltpu.emit_pipeline(
        _sequence,
        grid=(last_sequence + 1,),
        in_specs=tuple(
            pl.BlockSpec(
                (pl.BoundedSlice(block), ref.shape[1]),
                _in_window,
                memory_space=pltpu.VMEM,
            )
            for ref in inputs
        ),
        # The group after the block: a sequence ending at the block's end carries
        # it, and the last sequence can write it.
        out_specs=tuple(
            pl.BlockSpec(
                (pl.BoundedSlice(block + _ALIGNMENT_ROWS), ref.shape[1]),
                _out_window,
                memory_space=pltpu.VMEM,
            )
            for ref in outputs
        ),
    )(*inputs, *outputs)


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


def _split_heads(stage, num_heads: int) -> Any:
    """``[rows, heads * dim]`` -> ``[heads, rows, dim]``: each head is a
    lane-aligned column block, so this moves no data."""
    dim = stage.shape[1] // num_heads
    return jnp.stack(
        [stage[:, head * dim : (head + 1) * dim] for head in range(num_heads)]
    )


def _causal_stage_mask(first, rows: int, keys: int, first_target, key_first=0):
    """``_attention_mask`` for stage rows [first, first + rows) against stage rows
    [key_first, key_first + keys), with ``first_target`` the stage row of the
    sequence's first target: a history row sees the rows up to itself, a target
    row the history and itself. The kernels zero the keys outside the sequence,
    whose scores are then 0 and SiLU(0) = 0, so no range checks are needed."""
    query_rows = first + jax.lax.broadcasted_iota(jnp.int32, (rows, 1), 0)
    key_rows = key_first + jax.lax.broadcasted_iota(jnp.int32, (1, keys), 1)
    return (key_rows < jnp.minimum(query_rows, first_target)) | (key_rows == query_rows)


def _query_strips(
    block: int, query_rows: int | None = None
) -> list[tuple[int, int, int]]:
    """(first row, rows, keys) per query strip of a causal single-block tile's
    first ``query_rows`` rows (all by default): a query sees only keys at or
    before its own position, so a strip needs the keys up to its last row,
    rounded up to whole lanes."""
    query_rows = block if query_rows is None else query_rows
    strips = []
    for first in range(0, query_rows, _QUERY_STRIP_ROWS):
        rows = min(_QUERY_STRIP_ROWS, query_rows - first)
        strips.append((first, rows, min(block, -(-(first + rows) // 128) * 128)))
    return strips


def _jagged_fwd_single_block_kernel(
    seq_offsets_ref,
    aligned_offsets_ref,
    num_targets_ref,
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
) -> None:
    """``_jagged_fwd_kernel`` for sequences that fit one ``block``, as one
    pipeline over the sequences. A sequence lies in its stage's first
    ``seq_rows`` rows, so only those are computed."""
    inv_n = attn_scale_ref[0]
    dim = out_hbm_ref.shape[1] // num_heads

    def _sequence(q_stage_ref, k_stage_ref, v_stage_ref, out_ref) -> None:
        sequence = pl.program_id(0)
        _, length, prefix = _single_block_stage(seq_offsets_ref, sequence)
        # V is zeroed outside the sequence too: stage rows past the input's end
        # hold stale data, which must not meet a zero weight.
        q_tile = _split_heads(q_stage_ref[...], num_heads)
        k_tile = _split_heads(_sequence_rows(k_stage_ref, prefix, length), num_heads)
        v_tile = _split_heads(_sequence_rows(v_stage_ref, prefix, length), num_heads)
        first_target = prefix + length - num_targets_ref[sequence]
        for first, rows, keys in _query_strips(block, seq_rows):
            scores = jax.lax.dot(
                q_tile[:, first : first + rows, :],
                k_tile[:, :keys, :],
                dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            )
            if tanh_silu:
                h = scores * (0.5 * alpha)
                weights = h + h * jnp.tanh(h)
            else:
                weights = jax.nn.silu(scores * alpha) * inv_n
            valid = _causal_stage_mask(first, rows, keys, first_target)
            weights = jnp.where(valid[None, :, :], weights, 0)
            output = jax.lax.dot(
                cast(Any, weights).astype(v_tile.dtype),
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

    _single_block_pipeline(
        _sequence,
        seq_offsets_ref,
        block,
        (q_hbm_ref, k_hbm_ref, v_hbm_ref),
        (out_hbm_ref,),
        (out_carry_ref,),
    )


def _jagged_bwd_single_block_kernel(  # noqa: C901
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
) -> None:
    """``_jagged_bwd_fused_kernel`` for sequences that fit one ``block``, as one
    pipeline over the sequences. A sequence lies in its stage's first
    ``seq_rows`` rows, so only those are computed."""
    inv_n = attn_scale_ref[0]
    dim = dq_hbm_ref.shape[1] // num_heads

    def _sequence(
        q_stage_ref, k_stage_ref, v_stage_ref, do_stage_ref, dk_ref, dv_ref, dq_ref
    ) -> None:
        sequence = pl.program_id(0)
        _, length, prefix = _single_block_stage(seq_offsets_ref, sequence)
        # Q and dO are zeroed outside the sequence too, so the rows of the
        # neighbouring sequences, and the stale stage rows past the input's end,
        # add nothing to dK and dV.
        q_tile = _split_heads(_sequence_rows(q_stage_ref, prefix, length), num_heads)
        k_tile = _split_heads(_sequence_rows(k_stage_ref, prefix, length), num_heads)
        v_tile = _split_heads(v_stage_ref[...], num_heads)
        do_tile = _split_heads(_sequence_rows(do_stage_ref, prefix, length), num_heads)
        first_target = prefix + length - num_targets_ref[sequence]
        dk_acc_ref[...] = jnp.zeros_like(dk_acc_ref)
        dv_acc_ref[...] = jnp.zeros_like(dv_acc_ref)
        for first, rows, keys in _query_strips(block, seq_rows):
            q_strip = q_tile[:, first : first + rows, :]
            do_strip = do_tile[:, first : first + rows, :]
            k_keys, v_keys = k_tile[:, :keys, :], v_tile[:, :keys, :]
            valid = _causal_stage_mask(first, rows, keys, first_target)
            scores = jax.lax.dot(
                q_strip,
                k_keys,
                dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            )
            if tanh_silu:
                h = scores * (0.5 * alpha)
                t = jnp.tanh(h)
                weights = h + h * t

                def _score_grad(dp: jax.Array, h=h, t=t) -> jax.Array:
                    return dp * _tanh_silu_grad_x2(h, t)

            else:
                scaled_scores = scores * alpha
                weights = jax.nn.silu(scaled_scores) * inv_n

                def _score_grad(
                    dp: jax.Array, scaled_scores=scaled_scores
                ) -> jax.Array:
                    return dp * _silu_grad(scaled_scores) * inv_n

            weights = jnp.where(valid[None, :, :], weights, 0)
            dv_acc_ref[:, :keys, :] += jax.lax.dot(
                cast(Any, weights).astype(do_tile.dtype),
                do_strip,
                dimension_numbers=(((1,), (1,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            )
            dp = jax.lax.dot(
                do_strip,
                v_keys,
                dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            )
            ds = _score_grad(dp)
            ds = cast(Any, jnp.where(valid[None, :, :], ds, 0)).astype(q_tile.dtype)
            dk_acc_ref[:, :keys, :] += jax.lax.dot(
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

        if tanh_silu:
            dk = dk_acc_ref[...] * (0.5 * alpha * inv_n)
            dv = dv_acc_ref[...] * inv_n
        else:
            dk = alpha * dk_acc_ref[...]
            dv = dv_acc_ref[...]
        for out_ref, grad in ((dk_ref, dk), (dv_ref, dv)):
            for head in range(num_heads):
                out_ref[:seq_rows, head * dim : (head + 1) * dim] = cast(
                    Any, grad[head, :seq_rows]
                ).astype(out_ref.dtype)

    _single_block_pipeline(
        _sequence,
        seq_offsets_ref,
        block,
        (q_hbm_ref, k_hbm_ref, v_hbm_ref, do_hbm_ref),
        (dk_hbm_ref, dv_hbm_ref, dq_hbm_ref),
        (dk_carry_ref, dv_carry_ref, dq_carry_ref),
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
) -> tuple[jax.Array, jax.Array, jax.Array]:
    num_sequences = seq_offsets.shape[0] - 1
    num_heads = q.shape[1]
    dqk = q.shape[2]
    dv_dim = v.shape[2]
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
            )
            <= _FUSED_BACKWARD_VMEM_LIMIT
        )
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
            kernel = functools.partial(
                _jagged_bwd_single_block_kernel,
                alpha=alpha,
                block=block_k,
                seq_rows=_single_block_seq_rows(max_seq_len),
                num_heads=num_heads,
                tanh_silu=_tanh_silu_enabled(),
            )
            blocks = ()
            scratch = (*carries, *dkv_acc)
        else:
            seq_rows = _single_block_seq_rows(max_seq_len)
            kernel = functools.partial(
                _jagged_bwd_fused_kernel,
                alpha=alpha,
                block_k=block_k,
                block_q=block_q,
                num_heads=num_heads,
                tanh_silu=_tanh_silu_enabled(),
            )
            blocks = _sequence_blocks(
                scalar_args[0], block_k, num_sequences * pl.cdiv(seq_rows, block_k)
            )
            # The sequence's dQ accumulator comes on top of the dK/dV tiles.
            dq_acc = pltpu.VMEM(
                (num_heads, pl.cdiv(seq_rows, block_q) * block_q, dqk), jnp.float32
            )
            scratch = (*dkv_acc, dq_acc, *carries)
        dk, dv, dq = pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((rows, num_heads * dqk), k.dtype),
                jax.ShapeDtypeStruct((rows, num_heads * dv_dim), v.dtype),
                jax.ShapeDtypeStruct((rows, num_heads * dqk), q.dtype),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=4 + len(blocks),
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
            alpha=alpha,
            block_k=block_k,
            block_q=block_q,
            query_tiles_per_program=query_tiles_per_program,
            tanh_silu=_tanh_silu_enabled(),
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
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute HSTU gradients while reading Q/K/V from packed storage."""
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
        )


def sample_sharded_jagged_hstu_attention_backward(
    grad_out: Any,
    q: Any,
    k: Any,
    v: Any,
    seq_offsets: Any,
    num_targets: Any,
    attn_scale: Any,
    *,
    max_seq_len: int,
    alpha: float,
    world_size: int,
    mesh: Any,
    interpret: bool,
    run_kernel: Callable[..., tuple[Any, Any, Any]] | None = None,
) -> tuple[Any, Any, Any]:
    """Run packed-input Pallas backward inside each complete-sequence shard."""
    total_length = int(q.shape[0])
    padded_batch_size = int(seq_offsets.shape[0]) - 1
    if total_length % world_size or padded_batch_size % world_size:
        raise ValueError("packed token and sequence counts must divide world_size")
    local_token_count = total_length // world_size
    seq_lengths = seq_offsets[1:] - seq_offsets[:-1]
    _assert_batch_aligned(seq_lengths, world_size, local_token_count)

    def _default_runner(do_, q_, k_, v_, offsets_, targets_, scale_):
        return pallas_jagged_hstu_attention_backward(
            do_,
            q_,
            k_,
            v_,
            offsets_,
            targets_,
            scale_,
            max_seq_len=max_seq_len,
            alpha=alpha,
            interpret=interpret,
        )

    runner = _default_runner if run_kernel is None else run_kernel

    def _call(do_, q_, k_, v_, lengths_, targets_, scale_):
        lengths_, targets_ = _drop_pad_rows(lengths_, targets_, padded_batch_size)
        local_offsets = jnp.concatenate(
            (jnp.zeros((1,), dtype=lengths_.dtype), jnp.cumsum(lengths_))
        )
        return runner(do_, q_, k_, v_, local_offsets, targets_, scale_)

    packed_spec = jax.sharding.PartitionSpec(_AXIS, None, None)
    mapped: Any = jax.shard_map(
        _call,
        mesh=mesh,
        in_specs=(
            packed_spec,
            packed_spec,
            packed_spec,
            packed_spec,
            jax.sharding.PartitionSpec(_AXIS),
            jax.sharding.PartitionSpec(_AXIS),
            jax.sharding.PartitionSpec(),
        ),
        out_specs=(packed_spec, packed_spec, packed_spec),
        check_vma=False,
    )
    return mapped(grad_out, q, k, v, seq_lengths, num_targets, attn_scale)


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
) -> jax.Array:
    """Compute HSTU attention from packed Q/K/V and return packed output.

    ``interpret=True`` uses the dense Pallas interpreter path because native
    runtime-sized DMA extents cannot be discharged by the CPU interpreter.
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
        dense_output = pallas_hstu_attention(
            q_dense,
            k_dense,
            v_dense,
            lengths,
            num_targets,
            scale=scale,
            inv_n=resolved_inv_n,
            interpret=True,
            block_q=block_q,
            block_k=block_k,
        )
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
    )
