# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.


"""Torchax JAX lowerings for recir::jagged ops with shard_map.

These lowerings run the jagged<->dense conversions inside jax.shard_map over
the "torch_dist" batch axis, making them shard-local for non-uniform offsets.
This keeps activations batch-sharded and avoids the large replicated buffer OOM due to gather
on TPU/GSPMD.
"""

import os
from typing import Any, Callable, List, Optional

import jax
import jax.numpy as jnp

# Import to register the custom ops
import recir.ops.jagged_ops  # noqa: F401
import torch
from jax.sharding import Mesh, PartitionSpec as P
from recir.ops.pallas.prefix_sums import int32_cumsum
from recir.torchax.ops.decorators import op
from recir.torchax.ops.jagged_dma_ops import copy_jagged_tiled_segments

_DP_AXIS = "torch_dist"


def _with_sharding_constraint(x: Any, spec: Any) -> Any:
    """Apply sharding constraint to keep output batch-sharded."""
    from jax.sharding import NamedSharding

    mesh = Mesh(jax.devices(), (_DP_AXIS,))
    sharding = NamedSharding(mesh, spec)
    return jax.lax.with_sharding_constraint(x, sharding)


def _device_offsets(offsets: Any, batch: int) -> Any:
    """Inside a shard_map over the batch axis: this device's ``[batch + 1]``
    offsets, sliced from the global ``[B + 1]`` offsets passed replicated.
    ``offsets[s:s + batch + 1] - offsets[s]`` is the running sum of this
    device's lengths, exactly, in the dtype the cumsum form produces."""
    start = jax.lax.axis_index(_DP_AXIS) * batch
    window = jax.lax.dynamic_slice_in_dim(offsets, start, batch + 1)
    dtype = jax.eval_shape(
        _local_offsets, jax.ShapeDtypeStruct((batch,), offsets.dtype)
    ).dtype
    return (window - window[0]).astype(dtype)


def _batch_per_device(offsets: Any, world_size: int) -> int:
    b = offsets.shape[0] - 1
    assert b % world_size == 0, (
        f"batch {b} must be divisible by world_size={world_size}"
    )
    return b // world_size


def _jax_jagged_to_padded_dense_impl(
    values: Any,
    offsets: Any,
    max_lengths: Any,
    padding_value: float = 0.0,
) -> Any:
    """Pure-JAX jagged->padded-dense gather (per-device kernel for the shard_map lowerings)."""
    seq_offsets = offsets[0]
    max_len: int = int(max_lengths[0])
    b: int = seq_offsets.shape[0] - 1
    if values.shape[0] == 0:  # every segment empty: all padding (nothing to gather)
        return jnp.full(
            (b, max_len, *values.shape[1:]), padding_value, dtype=values.dtype
        )
    starts = seq_offsets[:-1]
    lengths = seq_offsets[1:] - seq_offsets[:-1]
    col = jnp.arange(max_len)
    mask = col[None, :] < lengths[:, None]
    flat_idx = (starts[:, None] + col[None, :]).clip(0, max(values.shape[0] - 1, 0))
    if values.ndim == 1:
        packed = os.environ.get("RECIR_PACKED_JAGGED_INT64", "0")
        if packed not in ("0", "1"):
            raise ValueError(f"invalid RECIR_PACKED_JAGGED_INT64: {packed!r}")
        if packed == "1" and values.dtype in (jnp.int64, jnp.uint64):
            bits = jax.lax.bitcast_convert_type(values, jnp.uint32)
            gathered_bits = bits[flat_idx.reshape(-1), :].reshape(b, max_len, 2)
            gathered = jax.lax.bitcast_convert_type(gathered_bits, values.dtype)
        else:
            gathered = values[flat_idx.reshape(-1)].reshape(b, max_len)
        return jnp.where(mask, gathered, jnp.asarray(padding_value, dtype=values.dtype))
    gathered = values[flat_idx.reshape(-1)].reshape(b, max_len, values.shape[-1])
    return jnp.where(
        mask[:, :, None], gathered, jnp.asarray(padding_value, dtype=values.dtype)
    )


def _tile_dma_rows(x: Any) -> bool:
    """Whether jagged <-> padded conversions copy ``x``'s rows per sequence with the
    output-tile DMA kernel, bit-identical to the gather: lane-dense floats (the
    activations), as the kernel's blocks are 128 lanes wide. Only on TPU (elsewhere
    the kernel would run in Pallas interpret mode), and RECIR_JAGGED_PADDED_DMA=0
    keeps the gather there too."""
    enabled = os.environ.get("RECIR_JAGGED_PADDED_DMA", "1")
    if enabled not in ("0", "1"):
        raise ValueError(f"invalid RECIR_JAGGED_PADDED_DMA: {enabled!r}")
    return (
        enabled == "1"
        and jax.default_backend() == "tpu"
        and x.dtype in (jnp.bfloat16, jnp.float32)
        and x.shape[-1] % 128 == 0
    )


def _jax_jagged_to_padded_dense_forward(
    values: Any,
    offsets: Any,
    max_lengths: Any,
    padding_value: float = 0.0,
) -> Any:
    seq_offsets = offsets[0]
    max_len: int = int(max_lengths[0])
    b: int = seq_offsets.shape[0] - 1
    if (
        values.ndim != 2
        or padding_value != 0.0
        or b == 0
        or max_len == 0
        or not _tile_dma_rows(values)
    ):
        return _jax_jagged_to_padded_dense_impl(
            values, offsets, max_lengths, padding_value
        )
    lengths = jnp.diff(seq_offsets)
    out = copy_jagged_tiled_segments(
        values,
        # In-bounds starts even for malformed offsets (the kernel clamps sizes).
        jnp.clip(seq_offsets[:-1], 0, values.shape[0]),
        jnp.arange(b, dtype=jnp.int32) * max_len,
        jnp.minimum(lengths, max_len),
        b * max_len,
        jax.default_backend() != "tpu",
        pad_sources=False,
    )
    return out.reshape(b, max_len, values.shape[1])


def _jax_dense_to_jagged_scatter_impl(
    dense: Any,
    offsets: Any,
    total_L: Any = None,
) -> Any:
    """Compact a padded [B, N, ...] tensor into a packed [total_L, ...] one."""
    seq_offsets = offsets[0]
    b: int = dense.shape[0]
    n: int = dense.shape[1]
    if total_L is None:
        total_L = b * n
    feature = dense.shape[2:]
    zeros_tail = (jnp.zeros((), seq_offsets.dtype),) * len(feature)
    buf = jnp.zeros((total_L + n,) + feature, dtype=dense.dtype)
    for i in range(b):
        buf = jax.lax.dynamic_update_slice(
            buf, dense[i], (seq_offsets[i],) + zeros_tail
        )
    return jax.lax.dynamic_update_slice(
        buf,
        jnp.zeros((n,) + feature, dtype=dense.dtype),
        (seq_offsets[b],) + zeros_tail,
    )[:total_L]


@jax.custom_jvp
def _positive_zero(x: Any) -> Any:
    return jnp.where(x == 0, jnp.zeros_like(x), x)


@_positive_zero.defjvp
def _positive_zero_jvp(primals: tuple[Any], tangents: tuple[Any]) -> tuple[Any, Any]:
    return _positive_zero(primals[0]), tangents[0]


def _jax_dense_to_jagged_gather_impl(
    dense: Any, offsets: Any, total_L: Any = None
) -> Any:
    """Gather the represented prefix of each sequence into packed rows."""
    seq_offsets = offsets[0]
    b, n = dense.shape[:2]
    if total_L is None:
        total_L = b * n
    if total_L == 0 or b == 0 or n == 0:
        return jnp.zeros((total_L, *dense.shape[2:]), dtype=dense.dtype)

    def gather() -> Any:
        positions = jnp.arange(total_L, dtype=jnp.int32)
        groups = jnp.minimum(_segment_id_by_cumsum(seq_offsets[1:-1], total_L), b - 1)
        starts = _segment_broadcast(seq_offsets[:-1], seq_offsets[:-1], total_L)
        local = positions - starts
        valid = (positions < seq_offsets[-1]) & (local < n)
        indices = jnp.clip(groups * n + local, 0, b * n - 1)
        flat = dense.reshape((b * n, *dense.shape[2:]))
        packed = os.environ.get("RECIR_PACKED_JAGGED_INT64", "0")
        if packed not in ("0", "1"):
            raise ValueError(f"invalid RECIR_PACKED_JAGGED_INT64: {packed!r}")
        if packed == "1" and dense.dtype in (jnp.int64, jnp.uint64):
            words = jax.lax.bitcast_convert_type(flat, jnp.uint32)
            result = jax.lax.bitcast_convert_type(words[indices], dense.dtype)
        else:
            result = flat[indices]
        result = jnp.where(_bcast_mask(valid, result.ndim), result, 0)
        return result

    lengths = jnp.diff(seq_offsets)
    fits = (seq_offsets[0] == 0) & jnp.all(lengths >= 0) & (seq_offsets[-1] <= total_L)
    return jax.lax.cond(
        fits,
        gather,
        lambda: _jax_dense_to_jagged_scatter_impl(dense, offsets, total_L),
    )


def _jax_dense_to_jagged_dma_impl(dense: Any, offsets: Any, total_L: int) -> Any:
    """The represented prefix of each sequence, copied with the output-tile DMA
    kernel; equal bit for bit to the scatter and the gather."""
    seq_offsets = offsets[0]
    b, n, d = dense.shape
    return copy_jagged_tiled_segments(
        dense.reshape(b * n, d),
        jnp.arange(b, dtype=jnp.int32) * n,
        seq_offsets[:-1],
        jnp.clip(jnp.diff(seq_offsets), 0, n),
        total_L,
        jax.default_backend() != "tpu",
        pad_sources=False,
    )


def _jax_dense_to_jagged_forward_impl(
    dense: Any, offsets: Any, total_L: Any = None
) -> Any:
    gather = os.environ.get("RECIR_DENSE_TO_JAGGED_GATHER", "0")
    if gather not in ("0", "1"):
        raise ValueError(f"invalid RECIR_DENSE_TO_JAGGED_GATHER: {gather!r}")
    if gather == "1":
        fallback = _jax_dense_to_jagged_gather_impl
    else:
        fallback = _jax_dense_to_jagged_scatter_impl
    if total_L is None:
        total_L = dense.shape[0] * dense.shape[1]
    if (
        dense.ndim != 3
        or total_L == 0
        or dense.shape[0] * dense.shape[1] == 0
        or not _tile_dma_rows(dense)
    ):
        return fallback(dense, offsets, total_L)
    # Malformed offsets give unspecified rows instead of the fallback's, but
    # every copy stays in bounds: the kernel clamps each size to both arrays.
    return _jax_dense_to_jagged_dma_impl(dense, offsets, total_L)


def on_each_device(
    per_device: Callable[..., Any],
    arrays: tuple[Any, ...],
    offsets: tuple[Any, ...],
    replicated: tuple[Any, ...] = (),
) -> Any:
    """``per_device(*arrays, *offsets, *replicated)`` on each device's batch
    shard, with local offsets sliced from the global ones (``_device_offsets``):
    every array is batch-sharded on dim 0 (jagged ones batch-aligned);
    ``replicated`` reaches every device whole."""
    world_size = len(jax.devices())
    if world_size <= 1:
        return per_device(*arrays, *offsets, *replicated)
    num_arrays, num_offsets = len(arrays), len(offsets)
    batch = [_batch_per_device(o, world_size) for o in offsets]

    def body(*args: Any) -> Any:
        global_offsets = args[num_arrays : num_arrays + num_offsets]
        return per_device(
            *args[:num_arrays],
            *(_device_offsets(o, b) for o, b in zip(global_offsets, batch)),
            *args[num_arrays + num_offsets :],
        )

    sharded: Callable[..., Any] = jax.shard_map(
        body,
        mesh=Mesh(jax.devices(), (_DP_AXIS,)),
        in_specs=(
            *(P(_DP_AXIS) for _ in arrays),
            *(P() for _ in range(num_offsets + len(replicated))),
        ),
        out_specs=P(_DP_AXIS),
        check_vma=False,
    )
    result = sharded(*arrays, *offsets, *replicated)
    return jax.tree.map(lambda x: _with_sharding_constraint(x, P(_DP_AXIS)), result)


@op(torch.ops.recir.dense_to_jagged.default)  # pyre-ignore[56]
def _recir_dense_to_jagged(
    dense: Any,
    offsets: List[Any],
    total_L: Optional[int] = None,
) -> Any:
    """Lowering for recir::dense_to_jagged with shard_map.
    Runs the gather inside shard_map over the batch axis so each device
    processes its local batch shard. The output stays batch-sharded.
    Each device slices its local offsets from the replicated global offsets
    (``_device_offsets``) and operates on its local batch slice.
    """
    seq_offsets = offsets[0]
    B = dense.shape[0]
    N = dense.shape[1]
    if total_L is None:
        # Static fallback (fully-padded): B*N.
        total_L = B * N
    world_size = len(jax.devices())
    if world_size <= 1:
        result = _jax_dense_to_jagged_forward_impl(dense, offsets, total_L)
        return result, seq_offsets
    batch_per_device = _batch_per_device(seq_offsets, world_size)
    # pyrefly: ignore [unsupported-operation]
    assert total_L % world_size == 0, (
        f"total_L={total_L} must be divisible by world_size={world_size} for batch-aligned sharding"
    )
    # pyrefly: ignore [unsupported-operation]
    local_total_L = total_L // world_size
    mesh = Mesh(jax.devices(), (_DP_AXIS,))

    def _per_device_dense_to_jagged(
        dense_s: Any,
        offsets_s: Any,
    ) -> Any:
        local_offsets = _device_offsets(offsets_s, batch_per_device)
        result = _jax_dense_to_jagged_forward_impl(
            dense_s, [local_offsets], local_total_L
        )
        return result

    dense_spec = P(*([_DP_AXIS] + [None] * (dense.ndim - 1)))
    jagged_out_spec = P(*([_DP_AXIS] + [None] * (dense.ndim - 2)))
    result = jax.shard_map(
        _per_device_dense_to_jagged,
        mesh=mesh,
        in_specs=(
            dense_spec,  # dense batch-sharded on dim 0
            P(),  # offsets: replicated
        ),
        out_specs=jagged_out_spec,  # jagged [local_total_L(, D)] batch-sharded
        check_vma=False,
        # pyrefly: ignore [bad-argument-count]
    )(dense, seq_offsets)
    result = _with_sharding_constraint(result, jagged_out_spec)
    return result, seq_offsets


@op(torch.ops.recir.jagged_to_padded_dense.default)  # pyre-ignore[56]
def _recir_jagged_to_padded_dense(
    values: Any,
    offsets: List[Any],
    max_lengths: List[int],
    padding_value: float = 0.0,
) -> Any:
    """Lowering for recir::jagged_to_padded_dense with shard_map.
    Runs the gather inside shard_map over the batch axis so each device
    processes its local batch shard. The output stays batch-sharded.
    """
    seq_offsets = offsets[0]
    world_size = len(jax.devices())
    if world_size <= 1:
        return _jax_jagged_to_padded_dense_forward(
            values, offsets, max_lengths, padding_value
        )
    batch_per_device = _batch_per_device(seq_offsets, world_size)
    total_L = values.shape[0]
    assert total_L % world_size == 0, (
        f"total_L={total_L} must be divisible by world_size={world_size}"
    )
    mesh = Mesh(jax.devices(), (_DP_AXIS,))

    def _per_device_jagged_to_padded(
        values_s: Any,
        offsets_s: Any,
    ) -> Any:
        local_offsets = _device_offsets(offsets_s, batch_per_device)
        return _jax_jagged_to_padded_dense_forward(
            values_s, [local_offsets], max_lengths, padding_value
        )

    values_spec = P(*([_DP_AXIS] + [None] * (values.ndim - 1)))
    dense_out_spec = P(*([_DP_AXIS] + [None] * values.ndim))
    result = jax.shard_map(
        _per_device_jagged_to_padded,
        mesh=mesh,
        in_specs=(
            values_spec,  # values batch-sharded on the jagged dim
            P(),  # offsets: replicated
        ),
        out_specs=dense_out_spec,  # dense [B_local, max_len(, D)] batch-sharded
        check_vma=False,
        # pyrefly: ignore [bad-argument-count]
    )(values, seq_offsets)
    result = _with_sharding_constraint(result, dense_out_spec)
    return result


def _bcast_mask(mask: Any, ndim: int) -> Any:
    """Reshape a [N] mask to broadcast against an [N, ...] tensor (1D or 2D values)."""
    return mask.reshape(mask.shape + (1,) * (ndim - mask.ndim))


def _segment_id_by_cumsum(boundaries: Any, n: int) -> Any:
    """Vectorized replacement for ``clip(searchsorted(cum, arange(n), "right"), 0, B-1)``.

    ``searchsorted`` over a monotonically increasing offsets array lowers to a
    serialized binary-search ``while`` loop on TPU (memory-bound, ~0 FLOPs). The
    same "which segment does flat position p fall into" mapping is O(n) and
    fully vectorized: scatter-add a 1 at each interior segment start, then take
    an inclusive prefix sum.

    Args:
        boundaries: ``[num_segments - 1]`` int32 -- the interior segment-start
            positions (i.e. the cumulative offsets EXCLUDING the leading 0 and
            the trailing total). Duplicate values (empty segments) accumulate,
            and out-of-range values (>= n) are dropped, so the result saturates
            at ``num_segments - 1`` for trailing positions -- matching the
            ``clip(..., 0, num_segments - 1)`` in the searchsorted form.
        n: static output length.

    Returns:
        ``[n]`` int32 segment id for each position ``0..n-1``.
    """
    return _scatter_add_cumsum(boundaries, 1, n)


def _segment_broadcast(per_segment: Any, starts: Any, n: int) -> Any:
    """``_segment_id_by_cumsum`` for an arbitrary per-segment value, not just the id.

    ``per_segment[segment_id]`` gives the same ``[n]`` array but lowers to a
    lookup into a length-B table with a length-n index vector, which on TPU runs
    about two orders of magnitude below a scan. ``starts`` is the position each
    segment begins at; out-of-range and duplicate entries behave as they do
    there.
    """
    values = per_segment.astype(jnp.int32)
    jumps = jnp.diff(values, prepend=jnp.zeros((1,), jnp.int32))
    return _scatter_add_cumsum(starts, jumps, n)


def _scatter_add_cumsum(positions: Any, updates: Any, n: int) -> Any:
    """``cumsum`` of ``updates`` scatter-added at ``positions``, ignoring those
    ``>= n``. They land in one spare slot so every scatter index is in range;
    out-of-range scatters halt the TPU core even with ``mode="drop"``."""
    index = jnp.minimum(positions.astype(jnp.int32), n)
    delta = (
        jnp.zeros((n + 1,), jnp.int32).at[index].add(updates, mode="promise_in_bounds")
    )
    return int32_cumsum(delta[:n])


def _segment_dma_enabled(values: Any) -> bool:
    implementation = os.environ.get("RECIR_JAGGED_CONCAT_SPLIT_IMPL", "gather")
    if implementation not in (
        "gather",
        "sparsecore_gather",
        "segment_dma",
        "output_tile_dma",
    ):
        raise ValueError(f"Invalid RECIR_JAGGED_CONCAT_SPLIT_IMPL: {implementation!r}")
    return implementation not in ("gather", "sparsecore_gather") and values.dtype in (
        jnp.bfloat16,
        jnp.float32,
        jnp.int32,
        jnp.uint32,
        jnp.int64,
        jnp.uint64,
    )


def _sparsecore_gather() -> bool:
    return os.environ.get("RECIR_JAGGED_CONCAT_SPLIT_IMPL") == "sparsecore_gather"


def _gather_rows(table: Any, index: Any, valid: Any) -> Any:
    """``table[index]`` for a 1-D index, unspecified where ``valid`` is False.

    With RECIR_JAGGED_CONCAT_SPLIT_IMPL=sparsecore_gather the gather is shaped for
    SparseCore: libtpu offloads it only with an index count that is a multiple of 8
    (and pads it to a multiple of 512 itself), and SparseCore serializes reads of
    one row, so the invalid and padded entries read distinct rows instead of all
    reading the clipped last one (5 ms for 3k such entries at RankFM's sizes).
    """
    if not _sparsecore_gather():
        return table[index]
    n, rows = index.shape[0], table.shape[0]
    spare = jnp.arange(n + (-n % 512), dtype=index.dtype)
    if spare.shape[0] > 3 * rows:
        spare = spare % rows
    else:
        # Wrapped by subtraction: TPUs emulate integer division.
        for _ in range(-(-spare.shape[0] // rows) - 1):
            spare = jnp.where(spare < rows, spare, spare - rows)
    index = jnp.concatenate([jnp.where(valid, index, spare[:n]), spare[n:]])
    return table[index][:n]


def _bf16_out(outputs: Any) -> Any:
    """``outputs`` of a concat/split DMA cond, behind an optimization barrier when
    bf16, so XLA leaves the consumers' f32 upcast outside both branches."""
    if any(x.dtype != jnp.bfloat16 for x in jax.tree.leaves(outputs)):
        return outputs
    return jax.lax.optimization_barrier(outputs)


def _jax_concat_2d_jagged(
    values_left: Any,
    offsets_left: Any,
    values_right: Any,
    offsets_right: Any,
    out_total: int,
) -> Any:
    if not _segment_dma_enabled(values_left) or values_left.dtype != values_right.dtype:
        return _jax_concat_2d_jagged_gather(
            values_left, offsets_left, values_right, offsets_right, out_total
        )
    from recir.torchax.ops.jagged_dma_ops import (
        concat_jagged_dma,
        concat_jagged_tiled_dma,
    )

    concat = (
        concat_jagged_tiled_dma
        if os.environ["RECIR_JAGGED_CONCAT_SPLIT_IMPL"] == "output_tile_dma"
        else concat_jagged_dma
    )

    valid_sources = (offsets_left[-1] <= values_left.shape[0]) & (
        offsets_right[-1] <= values_right.shape[0]
    )
    return _bf16_out(
        jax.lax.cond(
            valid_sources,
            lambda: concat(
                values_left, offsets_left, values_right, offsets_right, out_total
            ),
            lambda: _jax_concat_2d_jagged_gather(
                values_left, offsets_left, values_right, offsets_right, out_total
            ),
        )
    )


def _jax_split_2d_jagged(
    values: Any,
    offsets_left: Any,
    offsets_right: Any,
    seq_len_a: int,
    seq_len_b: int,
) -> Any:
    if not _segment_dma_enabled(values):
        return _jax_split_2d_jagged_gather(
            values, offsets_left, offsets_right, seq_len_a, seq_len_b
        )
    from recir.torchax.ops.jagged_dma_ops import (
        split_jagged_dma,
        split_jagged_tiled_dma,
    )

    split = (
        split_jagged_tiled_dma
        if os.environ["RECIR_JAGGED_CONCAT_SPLIT_IMPL"] == "output_tile_dma"
        else split_jagged_dma
    )

    return _bf16_out(
        jax.lax.cond(
            offsets_left[-1] + offsets_right[-1] <= values.shape[0],
            lambda: split(values, offsets_left, offsets_right, seq_len_a, seq_len_b),
            lambda: _jax_split_2d_jagged_gather(
                values, offsets_left, offsets_right, seq_len_a, seq_len_b
            ),
        )
    )


def _jax_place_jagged_side(
    values: Any, offsets: Any, other_offsets: Any, out_total: int, left: bool
) -> Any:
    """The concat of ``values`` with an empty other side, as a scatter of its
    rows into zeros: a gather of every output row costs far more when the
    rows are few."""
    batch_size = offsets.shape[0] - 1
    rows = jnp.arange(values.shape[0], dtype=jnp.int32)
    # The other side's rows before each row: those of the earlier samples, and
    # of its own sample when ``values`` is the right side.
    before = other_offsets[:batch_size] if left else other_offsets[1:]
    position = rows + _segment_broadcast(before, offsets[:batch_size], rows.shape[0])
    valid = (rows < offsets[batch_size]) & (position < out_total)
    position = jnp.where(valid, position, out_total + rows)
    return (
        jnp.zeros((out_total,) + values.shape[1:], values.dtype)
        .at[position]
        .set(values, mode="drop", indices_are_sorted=True, unique_indices=True)
    )


def _jax_concat_2d_jagged_gather(
    values_left: Any,
    offsets_left: Any,
    values_right: Any,
    offsets_right: Any,
    out_total: int,
) -> Any:
    """Per-sample interleave: combined[b] = cat(left[b], right[b]).

    Each output row comes from either the left or the right values, decided by
    which sample it falls in and how far into that sample it sits. Indexing
    dominates this op on TPU, so the per-sample quantities are built by
    ``_segment_broadcast`` instead of looked up per position, and the operands
    share one index space so the left/right choice applies to the source index
    before a single fetch rather than to two fetched rows.
    """
    n_left, n_right = values_left.shape[0], values_right.shape[0]
    if (n_left == 0) != (n_right == 0) and 8 * (n_left + n_right) <= out_total:
        return _jax_place_jagged_side(
            values_left if n_left else values_right,
            offsets_left if n_left else offsets_right,
            offsets_right if n_left else offsets_left,
            out_total,
            left=n_left > 0,
        )
    batch_size = offsets_left.shape[0] - 1
    combined_offsets = offsets_left + offsets_right  # cumulative, [batch_size + 1]
    lengths_left = offsets_left[1:] - offsets_left[:-1]  # [batch_size]
    starts = combined_offsets[:batch_size]
    positions = jnp.arange(out_total)

    # pos_* are per output position; the arrays they broadcast from are per
    # sample, so the two are never a plural apart.
    pos_sample_start = _segment_broadcast(starts, starts, out_total)
    pos_left_len = _segment_broadcast(lengths_left, starts, out_total)
    pos_left_off = _segment_broadcast(offsets_left[:batch_size], starts, out_total)
    pos_right_off = _segment_broadcast(offsets_right[:batch_size], starts, out_total)

    intra_offset = positions - pos_sample_start  # offset within the sample
    is_left = intra_offset < pos_left_len

    # A shard may legitimately receive 0 rows, which contribute no index space.
    left_base, right_base = 0, n_left
    if n_left == 0:
        combined = values_right
    elif n_right == 0:
        combined = values_left
    elif _sparsecore_gather():
        # The second operand starts on a whole tile: XLA concatenates at an
        # unaligned row by shifting every row of it (2.5x slower). The larger
        # operand goes first: XLA pads a small operand out to the whole buffer
        # slower than it copies a large one into it (0.34 vs 0.21 ms for 328k
        # rows of 512).
        first, second = values_left, values_right
        if n_right > n_left:
            first, second = values_right, values_left
        second_base = first.shape[0] + (-first.shape[0] % 32)
        if n_right > n_left:
            left_base, right_base = second_base, 0
        else:
            right_base = second_base
        trailing = values_left.ndim - 1
        dtype = jnp.result_type(values_left, values_right)
        combined = jax.lax.dynamic_update_slice(
            jnp.pad(
                first.astype(dtype),
                ((0, second_base - first.shape[0] + second.shape[0]),)
                + ((0, 0),) * trailing,
            ),
            second.astype(dtype),
            (second_base,) + (0,) * trailing,
        )
    else:
        combined = jnp.concatenate([values_left, values_right], axis=0)

    valid = positions < combined_offsets[batch_size]
    # An empty side reads as zeros whatever its offsets.
    if n_left == 0:
        valid = valid & ~is_left
    elif n_right == 0:
        valid = valid & is_left
    if combined.shape[0] == 0:
        out = jnp.zeros((out_total,) + values_left.shape[1:], dtype=values_left.dtype)
    else:
        source: Any = jnp.where(
            is_left,
            left_base + pos_left_off + intra_offset,
            right_base + pos_right_off + (intra_offset - pos_left_len),
        )
        out = _gather_rows(combined, jnp.clip(source, 0, combined.shape[0] - 1), valid)

    # pyrefly: ignore [missing-attribute, no-matching-overload]
    return jnp.where(_bcast_mask(valid, out.ndim), out, 0)


def _jax_split_2d_jagged_gather(
    values: Any,
    offsets_left: Any,
    offsets_right: Any,
    seq_len_a: int,
    seq_len_b: int,
) -> Any:
    """Inverse of _jax_concat_2d_jagged: recover the left and right jagged tensors.

    For each output row we need the sample it belongs to so we can index back
    into the interleaved `values` buffer. left[p] lives at
    values[p + offsets_right[sample]]; right[p] lives at
    values[p + offsets_left[sample + 1]]. Both of those per-sample values are
    built by ``_segment_broadcast`` rather than looked up per position, for the
    reason given there.
    """
    batch_size = offsets_left.shape[0] - 1
    # Guard against an empty input buffer
    if values.shape[0] == 0:
        left = jnp.zeros((seq_len_a,) + values.shape[1:], dtype=values.dtype)
        right = jnp.zeros((seq_len_b,) + values.shape[1:], dtype=values.dtype)
        return left, right
    positions_left = jnp.arange(seq_len_a)
    pos_right_off = _segment_broadcast(
        offsets_right[:batch_size], offsets_left[:batch_size], seq_len_a
    )
    valid_left = positions_left < offsets_left[batch_size]
    left = _gather_rows(
        values,
        jnp.clip(positions_left + pos_right_off, 0, values.shape[0] - 1),
        valid_left,
    )
    left = jnp.where(_bcast_mask(valid_left, left.ndim), left, 0)
    positions_right = jnp.arange(seq_len_b)
    pos_next_left_off = _segment_broadcast(
        offsets_left[1 : batch_size + 1], offsets_right[:batch_size], seq_len_b
    )
    valid_right = positions_right < offsets_right[batch_size]
    right = _gather_rows(
        values,
        jnp.clip(positions_right + pos_next_left_off, 0, values.shape[0] - 1),
        valid_right,
    )
    right = jnp.where(_bcast_mask(valid_right, right.ndim), right, 0)
    return left, right


@op(torch.ops.recir.concat_2d_jagged.default)  # pyre-ignore[56]
def _recir_concat_2d_jagged(
    values_left: Any,
    offsets_left: Any,
    values_right: Any,
    offsets_right: Any,
    output_size: int | None = None,
) -> Any:
    """recir::concat_2d_jagged lowering: per-sample interleave inside shard_map."""
    resolved_output_size: int = (
        values_left.shape[0] + values_right.shape[0]
        if output_size is None
        else output_size
    )
    return _recir_concat_2d_jagged_with_output_size(
        values_left, offsets_left, values_right, offsets_right, resolved_output_size
    )


def _recir_concat_2d_jagged_with_output_size(
    values_left: Any,
    offsets_left: Any,
    values_right: Any,
    offsets_right: Any,
    output_size: int,
) -> Any:
    """Lower concat with independent physical input and output capacities."""

    world_size = len(jax.devices())
    if world_size <= 1:
        return _jax_concat_2d_jagged(
            values_left, offsets_left, values_right, offsets_right, output_size
        )

    batch_per_device = _batch_per_device(offsets_left, world_size)
    total_left = values_left.shape[0]
    total_right = values_right.shape[0]
    assert total_left % world_size == 0 and total_right % world_size == 0, (
        f"concat totals ({total_left},{total_right}) must be divisible by "
        f"world_size={world_size}"
    )
    assert output_size % world_size == 0, (
        f"concat output size {output_size} must be divisible by world_size={world_size}"
    )
    local_out = output_size // world_size
    mesh = Mesh(jax.devices(), (_DP_AXIS,))

    def _per_device(
        values_left_shard: Any,
        offsets_left_shard: Any,
        values_right_shard: Any,
        offsets_right_shard: Any,
    ) -> Any:
        offsets_left_local = _device_offsets(offsets_left_shard, batch_per_device)
        offsets_right_local = _device_offsets(offsets_right_shard, batch_per_device)
        return _jax_concat_2d_jagged(
            values_left_shard,
            offsets_left_local,
            values_right_shard,
            offsets_right_local,
            local_out,
        )

    values_left_spec = P(*([_DP_AXIS] + [None] * (values_left.ndim - 1)))
    values_right_spec = P(*([_DP_AXIS] + [None] * (values_right.ndim - 1)))
    out_spec = P(*([_DP_AXIS] + [None] * (values_left.ndim - 1)))
    result = jax.shard_map(
        _per_device,
        mesh=mesh,
        in_specs=(values_left_spec, P(), values_right_spec, P()),
        out_specs=out_spec,
        check_vma=False,
        # pyrefly: ignore [bad-argument-count]
    )(values_left, offsets_left, values_right, offsets_right)
    return _with_sharding_constraint(result, out_spec)


@op(torch.ops.recir.split_2d_jagged.default)  # pyre-ignore[56]
def _recir_split_2d_jagged(
    values: Any,
    offsets_left: Any,
    offsets_right: Any,
    seq_len_a: int,
    seq_len_b: int,
) -> Any:
    """recir::split_2d_jagged lowering: inverse interleave inside shard_map.

    seq_len_a / seq_len_b are STATIC output sizes supplied by the caller (the mot
    path passes concrete totals), required because the split sizes are otherwise
    data-dependent.
    """
    world_size = len(jax.devices())
    if world_size <= 1:
        return _jax_split_2d_jagged(
            values, offsets_left, offsets_right, seq_len_a, seq_len_b
        )

    batch_per_device = _batch_per_device(offsets_left, world_size)
    assert seq_len_a % world_size == 0 and seq_len_b % world_size == 0, (
        f"split sizes ({seq_len_a},{seq_len_b}) must be divisible by world_size={world_size}"
    )
    local_a = seq_len_a // world_size
    local_b = seq_len_b // world_size
    mesh = Mesh(jax.devices(), (_DP_AXIS,))

    def _per_device(
        values_shard: Any, offsets_left_shard: Any, offsets_right_shard: Any
    ) -> Any:
        offsets_left_local = _device_offsets(offsets_left_shard, batch_per_device)
        offsets_right_local = _device_offsets(offsets_right_shard, batch_per_device)
        return _jax_split_2d_jagged(
            values_shard, offsets_left_local, offsets_right_local, local_a, local_b
        )

    values_spec = P(*([_DP_AXIS] + [None] * (values.ndim - 1)))
    out_spec = P(*([_DP_AXIS] + [None] * (values.ndim - 1)))
    # pyrefly: ignore [not-iterable]
    left, right = jax.shard_map(
        _per_device,
        mesh=mesh,
        in_specs=(values_spec, P(), P()),
        out_specs=(out_spec, out_spec),
        check_vma=False,
        # pyrefly: ignore [bad-argument-count]
    )(values, offsets_left, offsets_right)
    return (
        _with_sharding_constraint(left, out_spec),
        _with_sharding_constraint(right, out_spec),
    )


def _local_offsets(lengths: Any) -> Any:
    return jnp.concatenate([jnp.zeros(1, dtype=lengths.dtype), jnp.cumsum(lengths)])


def _replace_last_n_destinations(
    offsets_left: Any, offsets_right: Any, num_left: int, num_right: int
) -> tuple[Any, Any]:
    """The left row each right row replaces (distinct out-of-range rows if none).

    Right row ``i`` of sequence ``b`` replaces left row
    ``offsets_left[b + 1] - (offsets_right[b + 1] - i)`` when that row is still
    inside sequence ``b``, so only the right rows are touched instead of every
    left row.
    """
    rows = jnp.arange(num_right, dtype=jnp.int32)
    groups = jnp.minimum(
        _segment_id_by_cumsum(offsets_right[1:-1], num_right),
        offsets_right.shape[0] - 2,
    )
    left_end = offsets_left[1:].astype(jnp.int32)[groups]
    right_end = offsets_right[1:].astype(jnp.int32)[groups]
    destination = left_end - (right_end - rows)
    valid = (rows < offsets_right[-1]) & (
        destination >= offsets_left[:-1].astype(jnp.int32)[groups]
    )
    return jnp.where(valid, destination, num_left + rows), valid


def _jax_replace_last_n_jagged(
    values_left: Any, offsets_left: Any, values_right: Any, offsets_right: Any
) -> Any:
    if values_right.shape[0] == 0 or offsets_right.shape[0] < 2:
        return values_left
    destination, _ = _replace_last_n_destinations(
        offsets_left, offsets_right, values_left.shape[0], values_right.shape[0]
    )
    # TPU scatters sorted rows several times faster.
    order = jnp.argsort(destination)
    return values_left.at[destination[order]].set(
        values_right[order], mode="drop", unique_indices=True, indices_are_sorted=True
    )


def _jax_replace_last_n_jagged_backward(
    grad: Any, offsets_left: Any, offsets_right: Any, num_right: int
) -> tuple[Any, Any]:
    if num_right == 0 or offsets_right.shape[0] < 2:
        return grad, jnp.zeros((num_right, *grad.shape[1:]), grad.dtype)
    destination, valid = _replace_last_n_destinations(
        offsets_left, offsets_right, grad.shape[0], num_right
    )
    grad_right = jnp.where(
        _bcast_mask(valid, grad.ndim),
        grad[jnp.minimum(destination, grad.shape[0] - 1)],
        0,
    )
    grad_left = grad.at[jnp.sort(destination)].set(
        0, mode="drop", unique_indices=True, indices_are_sorted=True
    )
    # The CPU form accumulates into zeros with index_add, which turns -0.0 into 0.0.
    return grad_left, _positive_zero(grad_right)


def _shard_replace_last_n(
    fn: Any,
    row_inputs: tuple[Any, ...],
    offsets_left: Any,
    offsets_right: Any,
    out_specs: Any,
) -> Any:
    """Run ``fn(*row_shards, local_offsets_left, local_offsets_right)`` per device."""
    world_size = len(jax.devices())
    for x in row_inputs:
        assert x.shape[0] % world_size == 0, (
            f"replace rows {x.shape[0]} must be divisible by world_size={world_size}"
        )

    batch_per_device = _batch_per_device(offsets_left, world_size)

    def _per_device(*args: Any) -> Any:
        *shards, left_s, right_s = args
        return fn(
            *shards,
            _device_offsets(left_s, batch_per_device),
            _device_offsets(right_s, batch_per_device),
        )

    row_specs = tuple(P(*([_DP_AXIS] + [None] * (x.ndim - 1))) for x in row_inputs)
    return jax.shard_map(
        _per_device,
        mesh=Mesh(jax.devices(), (_DP_AXIS,)),
        in_specs=(*row_specs, P(), P()),
        out_specs=out_specs,
        check_vma=False,
        # pyrefly: ignore [bad-argument-count]
    )(*row_inputs, offsets_left, offsets_right)


@op(torch.ops.recir.replace_last_n_jagged.default)  # pyre-ignore[56]
def _recir_replace_last_n_jagged(
    values_left: Any, offsets_left: Any, values_right: Any, offsets_right: Any
) -> Any:
    """recir::replace_last_n_jagged lowering: scatter the right rows inside shard_map."""
    if len(jax.devices()) <= 1:
        return _jax_replace_last_n_jagged(
            values_left, offsets_left, values_right, offsets_right
        )
    out_spec = P(*([_DP_AXIS] + [None] * (values_left.ndim - 1)))
    result = _shard_replace_last_n(
        lambda left, right, off_l, off_r: _jax_replace_last_n_jagged(
            left, off_l, right, off_r
        ),
        (values_left, values_right),
        offsets_left,
        offsets_right,
        out_spec,
    )
    return _with_sharding_constraint(result, out_spec)


@op(torch.ops.recir.replace_last_n_jagged_backward.default)  # pyre-ignore[56]
def _recir_replace_last_n_jagged_backward(
    grad: Any, offsets_left: Any, offsets_right: Any, num_right: int
) -> Any:
    """recir::replace_last_n_jagged_backward lowering inside shard_map."""
    world_size = len(jax.devices())
    if world_size <= 1:
        return _jax_replace_last_n_jagged_backward(
            grad, offsets_left, offsets_right, num_right
        )
    assert num_right % world_size == 0, (
        f"replace rows {num_right} must be divisible by world_size={world_size}"
    )
    local_right = num_right // world_size
    out_spec = P(*([_DP_AXIS] + [None] * (grad.ndim - 1)))
    # pyrefly: ignore [not-iterable]
    grad_left, grad_right = _shard_replace_last_n(
        lambda g, off_l, off_r: _jax_replace_last_n_jagged_backward(
            g, off_l, off_r, local_right
        ),
        (grad,),
        offsets_left,
        offsets_right,
        (out_spec, out_spec),
    )
    return (
        _with_sharding_constraint(grad_left, out_spec),
        _with_sharding_constraint(grad_right, out_spec),
    )
