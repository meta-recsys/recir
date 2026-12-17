# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""Shard-local grouped matmuls without a [batch, max_len, width] buffer."""

import functools
import os
from typing import Any, Callable, cast

import jax
import jax.numpy as jnp
import recir.ops.packed_jagged_ops  # noqa: F401
import torch
from hammer.v3.modules.mot.loss import packed_supervision  # noqa: F401
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas.ops.tpu.megablox import common
from jax.sharding import Mesh, PartitionSpec as P
from recir.ops.pallas.row_gather import gather_rows_sum, masked_add_rows
from recir.torchax.ops import mappings
from recir.torchax.ops.decorators import op
from recir.torchax.ops.jagged_ops import (
    _DP_AXIS,
    _segment_broadcast,
    _segment_id_by_cumsum,
)
from recir.torchax.ops.onehot_segment_sum import (
    onehot_gather,
    onehot_gather_enabled,
    onehot_segment_sum,
    onehot_segment_sum_enabled,
    onehot_window_segment_sum,
)
from recir.torchax.ops.weight_norm import weight_norm, weight_norm_backward

# Query selections look up a few thousand positions in batch-size offset tables.
# Up to this many (position, entry) pairs, comparing each position with every
# entry beats a TPU gather of that many scalars (13 us for 2k), which a
# scan_unrolled search runs once per halving step.
_COMPARE_LOOKUP_PAIRS = 1 << 22


def _count_at_most(offsets: Any, positions: Any) -> Any:
    """``searchsorted(offsets, positions, side="right")`` for sorted offsets."""
    if offsets.shape[0] * positions.shape[0] > _COMPARE_LOOKUP_PAIRS:
        return jnp.searchsorted(
            offsets, positions, side="right", method="scan_unrolled"
        )
    return jnp.sum(offsets <= positions[:, None], axis=1, dtype=jnp.int32)


def _lookup(table: Any, index: Any) -> Any:
    """``table[index]`` for indices into the table."""
    if table.shape[0] * index.shape[0] > _COMPARE_LOOKUP_PAIRS:
        return table[index]
    hits = index[:, None] == jnp.arange(table.shape[0], dtype=index.dtype)
    return jnp.sum(jnp.where(hits, table, 0), axis=1, dtype=table.dtype)


def select_concat_split_right(
    left: Any,
    ca: Any,
    right: Any,
    cb: Any,
    capacity: int,
    sa: Any,
    sb: Any,
    query_capacity: int,
    left_capacity: int | None = None,
) -> Any:
    left_prefix = left_capacity is not None
    left_capacity = left.shape[0] if left_capacity is None else left_capacity
    if (
        max(capacity, query_capacity, left.shape[0], left_capacity + right.shape[0])
        >= 1 << 31
    ):
        raise ValueError("Jagged query composition requires int32 capacities")
    shape = (query_capacity,) + left.shape[1:]
    if capacity == 0 or left_capacity + right.shape[0] == 0 or ca.shape[0] <= 1:
        return jnp.zeros(shape, jnp.result_type(left, right))
    positions = jnp.arange(query_capacity, dtype=jnp.int32)
    group = jnp.clip(_count_at_most(sb, positions) - 1, 0, sb.shape[0] - 2)
    selected_row = jnp.clip(positions + _lookup(sa[1:], group), 0, capacity - 1)
    combined_offsets = ca + cb
    group = jnp.clip(
        _count_at_most(combined_offsets, selected_row) - 1, 0, ca.shape[0] - 2
    )
    intra = selected_row - _lookup(combined_offsets, group)
    left_length = _lookup(jnp.diff(ca), group)
    source = jnp.where(
        intra < left_length,
        _lookup(ca, group) + intra,
        left_capacity + _lookup(cb, group) + intra - left_length,
    )
    source = jnp.clip(source, 0, left_capacity + right.shape[0] - 1)
    from_left = source < left_capacity
    left_position = jnp.clip(source, 0, max(0, left_capacity - 1))
    left_valid = jnp.ones_like(from_left)
    if left_prefix:
        group = jnp.clip(_count_at_most(ca, left_position) - 1, 0, ca.shape[0] - 2)
        left_source = jnp.clip(
            left_position + _lookup(cb, group), 0, max(0, left.shape[0] - 1)
        )
        left_valid = left_position < ca[-1]
    else:
        left_source = jnp.clip(left_position, 0, max(0, left.shape[0] - 1))
    left_values = left[left_source] if left.shape[0] else jnp.zeros(shape, left.dtype)
    right_values = (
        right[jnp.clip(source - left_capacity, 0, right.shape[0] - 1)]
        if right.shape[0]
        else jnp.zeros(shape, right.dtype)
    )
    mask_shape = (query_capacity,) + (1,) * (left_values.ndim - 1)
    value = jnp.where(from_left.reshape(mask_shape), left_values, right_values)
    valid = (
        (positions < sb[-1])
        & (selected_row < combined_offsets[-1])
        & (~from_left | left_valid)
    )
    return jnp.where(valid.reshape(mask_shape), value, 0)


@op(torch.ops.recir.jagged_concat_split_right.default)
def _jagged_concat_split_right(
    left: Any,
    ca: Any,
    right: Any,
    cb: Any,
    capacity: int,
    sa: Any,
    sb: Any,
    query_capacity: int,
    left_capacity: int,
    left_is_prefix: bool,
) -> Any:
    world_size = len(jax.devices())
    if any(offsets.shape != ca.shape for offsets in (cb, sa, sb)):
        raise ValueError("Jagged query offsets must have the same batch size")
    if world_size == 1:
        return select_concat_split_right(
            left,
            ca,
            right,
            cb,
            capacity,
            sa,
            sb,
            query_capacity,
            left_capacity if left_is_prefix else None,
        )
    if any(
        size % world_size
        for size in (
            left.shape[0],
            right.shape[0],
            capacity,
            query_capacity,
            left_capacity,
        )
    ):
        raise ValueError("Jagged query capacities must be divisible by world size")
    mesh = Mesh(jax.devices(), (_DP_AXIS,))
    values_spec = P(*([_DP_AXIS] + [None] * (left.ndim - 1)))

    def per_device(
        values_left: Any, lc: Any, values_right: Any, rc: Any, ls: Any, rs: Any
    ) -> Any:
        offsets = [
            jnp.concatenate((jnp.zeros(1, jnp.int32), jnp.cumsum(lengths))).astype(
                jnp.int32
            )
            for lengths in (lc, rc, ls, rs)
        ]
        return select_concat_split_right(
            values_left,
            offsets[0],
            values_right,
            offsets[1],
            capacity // world_size,
            offsets[2],
            offsets[3],
            query_capacity // world_size,
            left_capacity // world_size if left_is_prefix else None,
        )

    mapped = cast(
        Callable[..., Any],
        jax.shard_map(
            per_device,
            mesh=mesh,
            in_specs=(
                values_spec,
                P(_DP_AXIS),
                values_spec,
                P(_DP_AXIS),
                P(_DP_AXIS),
                P(_DP_AXIS),
            ),
            out_specs=values_spec,
            check_vma=False,
        ),
    )
    return mapped(left, jnp.diff(ca), right, jnp.diff(cb), jnp.diff(sa), jnp.diff(sb))


def _valid_rows(offsets: Any, capacity: int, max_len: int) -> tuple[Any, Any]:
    positions = jnp.arange(capacity, dtype=jnp.int32)
    groups = _segment_id_by_cumsum(offsets[1:-1], capacity)
    groups = jnp.minimum(groups, offsets.shape[0] - 2)
    starts = _segment_broadcast(offsets[:-1], offsets[:-1], capacity)
    valid = (positions < offsets[-1]) & (positions - starts < max_len)
    return groups, valid


# A grid step of the grouped matmuls takes up to 2048 rows (a tile) and visits
# the groups with rows in it in order, multiplying 512 rows (a chunk) at a time
# and skipping the chunks outside the group: chunks at group boundaries are
# multiplied once per group, and the weight gradient sums 512-row products in
# row order whatever the tile. A group's weights are copied in while the
# previous group is multiplied.
_GROUP_TILE_ROWS = 2048
_GROUP_CHUNK_ROWS = 512
# VMEM for the double-buffered row blocks of a step.
_GROUP_TILE_BYTES = 16 << 20


def _group_tile(rows: int, row_bytes: int) -> int:
    tile = _GROUP_TILE_ROWS
    while tile > _GROUP_CHUNK_ROWS and (
        tile // 2 >= rows or 2 * tile * row_bytes > _GROUP_TILE_BYTES
    ):
        tile //= 2
    return tile


def _tile_groups(offsets: Any, rows: int, tile: int) -> Any:
    """Tile ``t`` of ``rows`` visits groups ``bounds[t]`` to ``bounds[t + 1]``:
    from the previous tile's last group to the group of its own last row, the
    last group owning the rows past the end. Every group, empty or not, is new
    in exactly one tile."""
    groups = offsets.shape[0] - 1
    last = jnp.arange(1, pl.cdiv(rows, tile) + 1, dtype=jnp.int32) * tile
    owner = _count_at_most(offsets[1:], jnp.minimum(last, rows) - 1)
    owner = jnp.minimum(owner, groups - 1).astype(jnp.int32).at[-1].set(groups - 1)
    return jnp.concatenate([jnp.zeros((1,), jnp.int32), owner])


def _tile_block(step: Any, bounds: Any, offsets: Any) -> Any:
    return step, 0


def _visit_groups(
    bounds: Any,
    offsets: Any,
    tile: int,
    max_len: int,
    copies: Callable[[Any], list[Any]],
    visit: Callable[..., None],
) -> None:
    """Calls ``visit(group, new, first, start, end, owned)`` for each group of
    the step's tile: whether the group is new in this tile, the tile's first
    row, the group's valid rows [start, end) and the end of the rows it owns.
    ``copies(group)`` copy a group's operands into VMEM slot ``group % 2``; a
    new group waits for its copies and starts the next group's."""
    step = pl.program_id(0)
    groups = offsets.shape[0] - 1
    first = step * tile

    @pl.when(step == 0)
    def _prologue() -> None:
        for copy in copies(0):
            copy.start()

    def body(group: Any, carry: Any) -> Any:
        new = (group > bounds[step]) | (step == 0)

        @pl.when(new)
        def _arrive() -> None:
            for copy in copies(group):
                copy.wait()

            @pl.when(group + 1 < groups)
            def _prefetch() -> None:
                for copy in copies(group + 1):
                    copy.start()

        start = offsets[group]
        end = jnp.minimum(offsets[group + 1], start + max_len)
        owned = jnp.where(group == groups - 1, first + tile, offsets[group + 1])
        visit(group, new, first, start, end, owned)
        return carry

    jax.lax.fori_loop(bounds[step], bounds[step + 1] + 1, body, 0)


def _row_chunks(
    tile: int, first: Any, start: Any, end: Any, owned: Any
) -> list[tuple[Any, Any, Any, Any]]:
    """Per chunk of a step: its rows, first row, whether all its rows are valid
    rows of the group, and whether any is one of the group's rows."""
    chunks = []
    for index in range(tile // _GROUP_CHUNK_ROWS):
        lo = first + index * _GROUP_CHUNK_ROWS
        hi = lo + _GROUP_CHUNK_ROWS
        rows = pl.ds(index * _GROUP_CHUNK_ROWS, _GROUP_CHUNK_ROWS)
        chunks.append(
            (rows, lo, (start <= lo) & (hi <= end), (lo < owned) & (hi > start))
        )
    return chunks


def _chunk_rows(lo: Any) -> Any:
    return lo + jax.lax.broadcasted_iota(jnp.int32, (_GROUP_CHUNK_ROWS, 1), 0)


def _native_pair_forward_enabled() -> bool:
    implementation = os.environ.get("RECIR_PACKED_FORWARD_IMPL", "gmm")
    if implementation not in (
        "gmm",
        "native_pair",
        "native_pair_slice",
        "native_pair_dma",
        "native_pair_prefix_dma",
    ):
        raise ValueError(f"Invalid RECIR_PACKED_FORWARD_IMPL: {implementation!r}")
    return implementation != "gmm"


def _packed_bmm_native_pair(
    values: Any,
    weights: Any,
    bias: Any,
    offsets: Any,
    max_len: int,
    interpret: bool = False,
) -> Any:
    groups, k, n = weights.shape
    capacity = values.shape[0]
    if groups == 0 or capacity == 0 or max_len == 0:
        return jnp.zeros((capacity, n), jnp.float32)
    extra_group = groups % 2
    starts = offsets[:-1].astype(jnp.int32)
    sizes = jnp.diff(offsets).astype(jnp.int32)
    if extra_group:
        starts = jnp.concatenate((starts, offsets[-1:].astype(jnp.int32)))
        sizes = jnp.pad(sizes, (0, 1))
    implementation = os.environ.get("RECIR_PACKED_FORWARD_IMPL")
    use_prefix_read = implementation == "native_pair_prefix_dma"
    use_dma = implementation in ("native_pair_dma", "native_pair_prefix_dma")
    read_rows = ((max_len + 7 + 127) // 128) * 128 if use_dma else max_len
    if use_prefix_read:
        read_rows = max(read_rows, 520)
    x = jnp.pad(values, ((0, read_rows), (0, (-k) % 128 if use_dma else 0)))
    w = jnp.pad(weights, ((0, extra_group), (0, 0), (0, 0)))
    b = jnp.pad(bias, ((0, extra_group), (0, 0)))
    columns = jnp.arange(max_len, dtype=jnp.int32)
    use_slice = implementation == "native_pair_slice"
    store_impl = os.environ.get("RECIR_PACKED_STORE_IMPL", "full")
    if store_impl not in ("full", "prefix_dma"):
        raise ValueError(f"Invalid RECIR_PACKED_STORE_IMPL: {store_impl!r}")
    use_prefix = store_impl == "prefix_dma" and n % 128 == 0

    def project(pair: Any, out: Any) -> Any:
        first = pair * 2
        row_starts = jax.lax.dynamic_slice(starts, (first,), (2,))
        lengths = jax.lax.dynamic_slice(sizes, (first,), (2,))
        source = row_starts[:, None] + columns[None, :]
        valid = (columns[None, :] < lengths[:, None]) & (source < capacity)
        if use_prefix_read:
            pair_values = _packed_native_pair_prefix_dma_read(
                x, row_starts, lengths, max_len, k, capacity, interpret
            ).reshape(2, max_len, k)
        elif use_dma:
            pair_values = _packed_native_pair_dma_read(
                x, row_starts, max_len, k, interpret
            ).reshape(2, max_len, k)
        elif use_slice:
            pair_values = jnp.stack(
                (
                    jax.lax.dynamic_slice(x, (row_starts[0], 0), (max_len, k)),
                    jax.lax.dynamic_slice(x, (row_starts[1], 0), (max_len, k)),
                )
            )
            pair_values = jax.lax.optimization_barrier(
                pair_values.reshape(2 * max_len, k)
            ).reshape(2, max_len, k)
        else:
            pair_values = x[source]
        lhs = jnp.where(valid[:, :, None], pair_values, 0).astype(jnp.float32)
        rhs = jax.lax.dynamic_slice(w, (first, 0, 0), (2, k, n)).astype(jnp.float32)
        pair_bias = jax.lax.dynamic_slice(b, (first, 0), (2, n))
        projected = lhs @ rhs + pair_bias[:, None, :].astype(jnp.float32)
        projected = jnp.where(valid[:, :, None], projected, 0)
        if use_prefix:
            return _packed_native_pair_prefix_store(
                projected, out, row_starts, lengths, capacity, interpret
            )
        out = jax.lax.dynamic_update_slice(out, projected[0], (row_starts[0], 0))
        return jax.lax.dynamic_update_slice(out, projected[1], (row_starts[1], 0))

    with jax.enable_x64(False):
        out = jax.lax.fori_loop(
            0,
            (groups + 1) // 2,
            project,
            jnp.zeros(
                (capacity + max(max_len, 128 if use_prefix else 0), n), jnp.float32
            ),
        )[:capacity]
    return jnp.where(out == 0, jnp.zeros_like(out), out)


def _packed_native_pair_dma_read(
    values: Any, starts: Any, max_len: int, k: int, interpret: bool = False
) -> Any:
    rows = ((max_len + 7 + 127) // 128) * 128
    kt = 128

    def kernel(
        off: Any,
        xx: Any,
        out: Any,
        tile: Any,
        pair: Any,
        flat: Any,
        read_sem: Any,
        write_sem: Any,
    ) -> None:
        column = pl.program_id(0) * kt

        def user(group: Any, unused: Any) -> Any:
            start = off[group]
            aligned = pl.multiple_of(start // 8 * 8, 8)
            shift = start - aligned
            copy = pltpu.async_copy(
                xx.at[pl.ds(aligned, rows), pl.ds(column, kt)], tile, read_sem
            )
            copy.wait()
            rotation = jnp.where(shift == 0, 0, rows - shift)
            if values.dtype == jnp.bfloat16:
                bits = jax.lax.bitcast_convert_type(tile[...], jnp.uint16).astype(
                    jnp.uint32
                )
                rotated = pltpu.roll(bits, rotation, axis=0).astype(jnp.uint16)
                selected = jax.lax.bitcast_convert_type(rotated, jnp.bfloat16)
            else:
                selected = pltpu.roll(tile[...], rotation, axis=0)
            pair.at[group, :, :][...] = selected[:max_len]
            return unused

        jax.lax.fori_loop(0, 2, user, jnp.int32(0))
        flat[...] = pair[...].reshape(2 * max_len, kt)
        write = pltpu.async_copy(flat, out.at[:, pl.ds(column, kt)], write_sem)
        write.wait()

    result = pl.pallas_call(
        kernel,
        name="packed_native_pair_dma_read",
        out_shape=jax.ShapeDtypeStruct((2 * max_len, values.shape[1]), values.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=((k + kt - 1) // kt,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((rows, kt), values.dtype),
                pltpu.VMEM((2, max_len, kt), values.dtype),
                pltpu.VMEM((2 * max_len, kt), values.dtype),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
            ],
        ),
        interpret=interpret,
    )(starts.astype(jnp.int32), values)
    return result[:, :k]


def _packed_native_pair_prefix_dma_read(
    values: Any,
    starts: Any,
    sizes: Any,
    max_len: int,
    k: int,
    capacity: int,
    interpret: bool = False,
) -> Any:
    block_rows = 512
    read_rows = 520
    pair_rows = ((max_len + block_rows - 1) // block_rows) * block_rows
    kt = 128
    bitdtype = jnp.uint16 if values.dtype == jnp.bfloat16 else jnp.uint32
    raw_values = jax.lax.bitcast_convert_type(values, bitdtype)

    def kernel(
        off: Any,
        lengths: Any,
        xx: Any,
        out: Any,
        tile: Any,
        pair: Any,
        flat: Any,
        read_sem: Any,
        write_sem: Any,
    ) -> None:
        column = pl.program_id(0) * kt
        pair[...] = jnp.zeros((2, pair_rows, kt), bitdtype)

        def user(group: Any, unused: Any) -> Any:
            start = off[group]
            length = jnp.maximum(
                0, jnp.minimum(lengths[group], jnp.minimum(max_len, capacity - start))
            )
            aligned = pl.multiple_of(start // 8 * 8, 8)
            shift = start - aligned
            count = (length + block_rows - 1) // block_rows

            def block(index: Any, carry: Any) -> Any:
                source = aligned + index * block_rows
                copy = pltpu.async_copy(
                    xx.at[pl.ds(source, read_rows), pl.ds(column, kt)], tile, read_sem
                )
                copy.wait()
                rotation = jnp.where(shift == 0, 0, read_rows - shift)
                bits = tile[...].astype(jnp.uint32)
                rotated = pltpu.roll(bits, rotation, axis=0)[:block_rows]
                position = index * block_rows + jax.lax.broadcasted_iota(
                    jnp.int32, (block_rows, kt), 0
                )
                selected_bits = jnp.where(
                    position < length, rotated, jnp.zeros((block_rows, kt), jnp.uint32)
                )
                selected = selected_bits.astype(bitdtype)
                pair.at[group, pl.ds(index * block_rows, block_rows), :][...] = selected
                return carry

            jax.lax.fori_loop(0, count, block, jnp.int32(0))
            return unused

        jax.lax.fori_loop(0, 2, user, jnp.int32(0))
        flat[...] = pair[:, :max_len, :].reshape(2 * max_len, kt)
        write = pltpu.async_copy(flat, out.at[:, pl.ds(column, kt)], write_sem)
        write.wait()

    result = pl.pallas_call(
        kernel,
        name="packed_native_pair_prefix_read",
        out_shape=jax.ShapeDtypeStruct((2 * max_len, values.shape[1]), bitdtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=((k + kt - 1) // kt,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((read_rows, kt), bitdtype),
                pltpu.VMEM((2, pair_rows, kt), bitdtype),
                pltpu.VMEM((2 * max_len, kt), bitdtype),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
            ],
        ),
        interpret=interpret,
    )(starts.astype(jnp.int32), sizes.astype(jnp.int32), raw_values)
    if k % 128 == 0:
        pair_bits = jax.lax.optimization_barrier(result.reshape(2, max_len, k))
        return jax.lax.bitcast_convert_type(pair_bits, values.dtype).reshape(
            2 * max_len, k
        )
    return jax.lax.bitcast_convert_type(result[:, :k], values.dtype)


def _packed_native_pair_prefix_store(
    projected: Any,
    existing: Any,
    starts: Any,
    sizes: Any,
    capacity: int,
    interpret: bool = False,
) -> Any:
    _, max_len, n = projected.shape
    rows = ((max_len + 7 + 127) // 128) * 128 + 8
    projected = jnp.pad(projected, ((0, 0), (0, rows - max_len), (0, 0)))

    def kernel(
        off: Any,
        lengths: Any,
        xx: Any,
        old: Any,
        out: Any,
        tile: Any,
        previous: Any,
        result: Any,
        read_sem: Any,
        old_sem: Any,
        write_sem: Any,
    ) -> None:
        def user(group: Any, unused: Any) -> Any:
            start = off[group]
            length = jnp.maximum(
                0, jnp.minimum(lengths[group], jnp.minimum(max_len, capacity - start))
            )
            aligned = pl.multiple_of(start // 8 * 8, 8)
            shift = start - aligned
            count = jnp.where(length > 0, (length + shift + 127) // 128, 0)

            def block(index: Any, carry: Any) -> Any:
                destination = aligned + index * 128
                source = jnp.maximum(0, index * 128 - jnp.where(shift > 0, 8, 0))
                source = pl.multiple_of(source, 8)
                copy = pltpu.async_copy(
                    xx.at[group, pl.ds(source, 136), :], tile, read_sem
                )
                copy.wait()
                rotation = jnp.where(
                    index == 0, shift, jnp.where(shift > 0, 136 - (8 - shift), 0)
                )
                selected = pltpu.roll(tile[...], rotation, axis=0)[:128]
                position = (
                    index * 128
                    + jax.lax.broadcasted_iota(jnp.int32, (128, n), 0)
                    - shift
                )
                valid = (position >= 0) & (position < length)

                def edge() -> None:
                    read = pltpu.async_copy(
                        out.at[pl.ds(destination, 128), :], previous, old_sem
                    )
                    read.wait()
                    result[...] = jnp.where(valid, selected, previous[...])

                def middle() -> None:
                    result[...] = selected

                full = (index * 128 >= shift) & ((index + 1) * 128 <= shift + length)
                jax.lax.cond(full, middle, edge)
                write = pltpu.async_copy(
                    result, out.at[pl.ds(destination, 128), :], write_sem
                )
                write.wait()
                return carry

            jax.lax.fori_loop(0, count, block, jnp.int32(0))
            return unused

        jax.lax.fori_loop(0, 2, user, jnp.int32(0))

    return pl.pallas_call(
        kernel,
        name="packed_native_pair_prefix_store",
        out_shape=jax.ShapeDtypeStruct(existing.shape, existing.dtype),
        input_output_aliases={3: 0},
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(1,),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((136, n), jnp.float32),
                pltpu.VMEM((128, n), jnp.float32),
                pltpu.VMEM((128, n), jnp.float32),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
            ],
        ),
        interpret=interpret,
    )(starts.astype(jnp.int32), sizes.astype(jnp.int32), projected, existing)


def _packed_bmm(
    values: Any, weights: Any, offsets: Any, max_len: int, interpret: bool = False
) -> Any:
    if _native_pair_forward_enabled():
        return _packed_bmm_native_pair(
            values,
            weights,
            jnp.zeros((weights.shape[0], weights.shape[2]), jnp.float32),
            offsets,
            max_len,
            interpret,
        )
    return _grouped_matmul(
        values, weights, None, offsets, max_len, jnp.float32, interpret
    )


def _read_parts(x_refs: tuple[Any, ...], rows: Any) -> Any:
    """Rows of the column concatenation of ``x_refs``, built in VMEM."""
    if len(x_refs) == 1:
        return x_refs[0][rows, :]
    return jnp.concatenate([x_ref[rows, :] for x_ref in x_refs], axis=1)


def _grouped_matmul_kernel(
    bounds: Any,
    offsets: Any,
    *refs: Any,
    tile: int,
    max_len: int,
    input_dtype: Any,
    parts: int = 1,
) -> None:
    x_refs, w_hbm, refs = refs[:parts], refs[parts], refs[parts + 1 :]
    if len(refs) == 5:
        b_hbm, out_ref, w_ref, b_ref, sem = refs
        operands = [(w_hbm, w_ref), (b_hbm, b_ref)]
    else:
        out_ref, w_ref, sem = refs
        operands = [(w_hbm, w_ref)]

    def copies(group: Any) -> list[Any]:
        slot = group % 2
        return [
            pltpu.make_async_copy(src.at[group], dst.at[slot], sem.at[slot])
            for src, dst in operands
        ]

    def visit(
        group: Any, new: Any, first: Any, start: Any, end: Any, owned: Any
    ) -> None:
        slot = group % 2

        def project(rows: Any) -> Any:
            out = jnp.dot(
                _read_parts(x_refs, rows).astype(input_dtype),
                w_ref[slot].astype(input_dtype),
                preferred_element_type=jnp.float32,
            )
            for _, bias_ref in operands[1:]:
                out = out + bias_ref[slot]
            return out

        for rows, lo, inside, touched in _row_chunks(tile, first, start, end, owned):

            @pl.when(inside)
            def _store(rows: Any = rows) -> None:
                out_ref[rows, :] = project(rows).astype(out_ref.dtype)

            @pl.when(touched & ~inside)
            def _store_rows(rows: Any = rows, lo: Any = lo) -> None:
                row = _chunk_rows(lo)
                valid = jnp.where((row >= start) & (row < end), project(rows), 0.0)
                out_ref[rows, :] = jnp.where(
                    (row >= start) & (row < owned),
                    valid.astype(out_ref.dtype),
                    out_ref[rows, :],
                )

    _visit_groups(bounds, offsets, tile, max_len, copies, visit)


def _grouped_matmul(
    values: Any,
    weights: Any,
    bias: Any,
    offsets: Any,
    max_len: int,
    dtype: Any,
    interpret: bool,
) -> Any:
    """``values @ weights[group] (+ bias[group])``, summed in f32 and stored as
    ``dtype``, on each group's first ``max_len`` rows; the other rows are zero.
    ``values`` may be a tuple of column blocks of the rows, read in place of
    their concatenation."""
    parts = values if isinstance(values, tuple) else (values,)
    m, k = parts[0].shape[0], sum(x.shape[1] for x in parts)
    groups, _, n = weights.shape
    if m == 0 or groups == 0:
        return jnp.zeros((m, n), dtype)
    itemsize = parts[0].dtype.itemsize
    tile = _group_tile(m, k * itemsize + n * jnp.dtype(dtype).itemsize)
    operands = [*parts, weights]
    scratch_shapes = [pltpu.VMEM((2, k, n), weights.dtype)]
    if bias is not None:
        operands.append(bias.astype(jnp.float32)[:, None, :])
        scratch_shapes.append(pltpu.VMEM((2, 1, n), jnp.float32))
    with jax.enable_x64(False):
        offsets = offsets.astype(jnp.int32)
        return pl.pallas_call(
            functools.partial(
                _grouped_matmul_kernel,
                tile=tile,
                max_len=max_len,
                input_dtype=common.select_input_dtype(parts[0], weights),
                parts=len(parts),
            ),
            name="grouped_matmul",
            out_shape=jax.ShapeDtypeStruct((m, n), dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(pl.cdiv(m, tile),),
                in_specs=[pl.BlockSpec((tile, x.shape[1]), _tile_block) for x in parts]
                + [pl.BlockSpec(memory_space=pltpu.HBM)] * (len(operands) - len(parts)),
                out_specs=pl.BlockSpec((tile, n), _tile_block),
                scratch_shapes=[*scratch_shapes, pltpu.SemaphoreType.DMA((2,))],
            ),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
            interpret=interpret,
        )(_tile_groups(offsets, m, tile), offsets, *operands)


def _grouped_matmul_pair_kernel(
    bounds: Any,
    offsets: Any,
    *refs: Any,
    tile: int,
    max_len: int,
    input_dtype: Any,
    parts: tuple[int, int],
) -> None:
    a, b = parts
    xa_refs, wa_hbm, ba_hbm = refs[:a], refs[a], refs[a + 1]
    xb_refs, wb_hbm, bb_hbm = refs[a + 2 : a + 2 + b], refs[a + 2 + b], refs[a + 3 + b]
    out_ref, wa_ref, ba_ref, wb_ref, bb_ref, sem = refs[a + 4 + b :]
    operands = [(wa_hbm, wa_ref), (ba_hbm, ba_ref), (wb_hbm, wb_ref), (bb_hbm, bb_ref)]

    def copies(group: Any) -> list[Any]:
        slot = group % 2
        return [
            pltpu.make_async_copy(src.at[group], dst.at[slot], sem.at[slot])
            for src, dst in operands
        ]

    def visit(
        group: Any, new: Any, first: Any, start: Any, end: Any, owned: Any
    ) -> None:
        slot = group % 2

        def one(x_refs: Any, w_ref: Any, b_ref: Any, rows: Any) -> Any:
            out = jnp.dot(
                _read_parts(x_refs, rows).astype(input_dtype),
                w_ref[slot].astype(input_dtype),
                preferred_element_type=jnp.float32,
            )
            # Each projection is rounded to the output dtype before the sum, as
            # the two separate products and their elementwise add are.
            return (out + b_ref[slot]).astype(out_ref.dtype).astype(jnp.float32)

        def project(rows: Any) -> Any:
            return one(xa_refs, wa_ref, ba_ref, rows) + one(
                xb_refs, wb_ref, bb_ref, rows
            )

        for rows, lo, inside, touched in _row_chunks(tile, first, start, end, owned):

            @pl.when(inside)
            def _store(rows: Any = rows) -> None:
                out_ref[rows, :] = project(rows).astype(out_ref.dtype)

            @pl.when(touched & ~inside)
            def _store_rows(rows: Any = rows, lo: Any = lo) -> None:
                row = _chunk_rows(lo)
                valid = jnp.where((row >= start) & (row < end), project(rows), 0.0)
                out_ref[rows, :] = jnp.where(
                    (row >= start) & (row < owned),
                    valid.astype(out_ref.dtype),
                    out_ref[rows, :],
                )

    _visit_groups(bounds, offsets, tile, max_len, copies, visit)


def _grouped_matmul_pair(
    values_a: Any,
    weights_a: Any,
    bias_a: Any,
    values_b: Any,
    weights_b: Any,
    bias_b: Any,
    offsets: Any,
    max_len: int,
    dtype: Any,
    interpret: bool,
) -> Any:
    """``_grouped_matmul(values_a, weights_a, bias_a, ...) +
    _grouped_matmul(values_b, weights_b, bias_b, ...)`` in ``dtype``, bit for bit,
    in one pass: each product is rounded to ``dtype`` and the two are added as
    an elementwise add of them does, without writing either of them out."""
    pa = values_a if isinstance(values_a, tuple) else (values_a,)
    pb = values_b if isinstance(values_b, tuple) else (values_b,)
    m = pa[0].shape[0]
    ka, kb = sum(x.shape[1] for x in pa), sum(x.shape[1] for x in pb)
    groups, _, n = weights_a.shape
    if m == 0 or groups == 0:
        return jnp.zeros((m, n), dtype)
    itemsize = pa[0].dtype.itemsize
    tile = _group_tile(m, (ka + kb) * itemsize + n * jnp.dtype(dtype).itemsize)
    operands = [
        *pa,
        weights_a,
        bias_a.astype(jnp.float32)[:, None, :],
        *pb,
        weights_b,
        bias_b.astype(jnp.float32)[:, None, :],
    ]
    hbm = [pl.BlockSpec(memory_space=pltpu.HBM)] * 2
    with jax.enable_x64(False):
        offsets = offsets.astype(jnp.int32)
        return pl.pallas_call(
            functools.partial(
                _grouped_matmul_pair_kernel,
                tile=tile,
                max_len=max_len,
                input_dtype=common.select_input_dtype(pa[0], weights_a),
                parts=(len(pa), len(pb)),
            ),
            name="grouped_matmul_pair",
            out_shape=jax.ShapeDtypeStruct((m, n), dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(pl.cdiv(m, tile),),
                in_specs=[pl.BlockSpec((tile, x.shape[1]), _tile_block) for x in pa]
                + hbm
                + [pl.BlockSpec((tile, x.shape[1]), _tile_block) for x in pb]
                + hbm,
                out_specs=pl.BlockSpec((tile, n), _tile_block),
                scratch_shapes=[
                    pltpu.VMEM((2, ka, n), weights_a.dtype),
                    pltpu.VMEM((2, 1, n), jnp.float32),
                    pltpu.VMEM((2, kb, n), weights_b.dtype),
                    pltpu.VMEM((2, 1, n), jnp.float32),
                    pltpu.SemaphoreType.DMA((2,)),
                ],
            ),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
            interpret=interpret,
        )(_tile_groups(offsets, m, tile), offsets, *operands)


def _packed_bmm_add(
    values: Any,
    weights: Any,
    bias: Any,
    offsets: Any,
    max_len: int,
    interpret: bool = False,
) -> Any:
    if _native_pair_forward_enabled():
        return _packed_bmm_native_pair(
            values, weights, bias, offsets, max_len, interpret
        ).astype(values.dtype)
    return _grouped_matmul(
        values, weights, bias, offsets, max_len, values.dtype, interpret
    )


def _packed_bmm_backward(
    grad: Any,
    values: Any,
    weights: Any,
    offsets: Any,
    max_len: int,
    interpret: bool = False,
) -> tuple[Any, Any]:
    if values.shape[0] == 0:
        return jnp.zeros_like(values), jnp.zeros_like(weights)
    if values.dtype == weights.dtype == jnp.bfloat16:
        grad = grad.astype(jnp.bfloat16)
    dv = _grouped_matmul_transposed(
        grad, weights, offsets, max_len, values.dtype, interpret
    )
    dw = _packed_weight_grad(
        values, grad, offsets.astype(jnp.int32), max_len, weights.dtype, interpret
    )
    return dv, dw


def _grouped_matmul_transposed_kernel(
    bounds: Any,
    offsets: Any,
    g_ref: Any,
    w_hbm: Any,
    *refs: Any,
    tile: int,
    max_len: int,
    input_dtype: Any,
    widths: tuple[int, ...],
) -> None:
    out_refs, (w_ref, sem) = refs[: len(widths)], refs[len(widths) :]
    starts = [sum(widths[:i]) for i in range(len(widths))]

    def copies(group: Any) -> list[Any]:
        slot = group % 2
        return [pltpu.make_async_copy(w_hbm.at[group], w_ref.at[slot], sem.at[slot])]

    def visit(
        group: Any, new: Any, first: Any, start: Any, end: Any, owned: Any
    ) -> None:
        def project(g: Any) -> Any:
            return jax.lax.dot_general(
                g.astype(input_dtype),
                w_ref[group % 2].astype(input_dtype),
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            ).astype(out_refs[0].dtype)

        for rows, lo, inside, touched in _row_chunks(tile, first, start, end, owned):

            @pl.when(inside)
            def _store(rows: Any = rows) -> None:
                out = project(g_ref[rows, :])
                for out_ref, at, width in zip(out_refs, starts, widths):
                    out_ref[rows, :] = out[:, at : at + width]

            @pl.when(touched & ~inside)
            def _store_rows(rows: Any = rows, lo: Any = lo) -> None:
                row = _chunk_rows(lo)
                valid = (row >= start) & (row < end)
                zero = jnp.zeros((), out_refs[0].dtype)
                g = jnp.where(valid, g_ref[rows, :], jnp.zeros((), g_ref.dtype))
                out = jnp.where(valid, project(g), zero)
                for out_ref, at, width in zip(out_refs, starts, widths):
                    out_ref[rows, :] = jnp.where(
                        (row >= start) & (row < owned),
                        out[:, at : at + width],
                        out_ref[rows, :],
                    )

    _visit_groups(bounds, offsets, tile, max_len, copies, visit)


def _grouped_matmul_transposed(
    grad: Any,
    weights: Any,
    offsets: Any,
    max_len: int,
    dtype: Any,
    interpret: bool,
    widths: tuple[int, ...] | None = None,
) -> Any:
    """``grad @ weights[group].T`` as ``dtype`` on each group's first ``max_len``
    rows; the other rows are zero. With ``widths``, the column blocks of that
    many columns each, as a tuple."""
    m, n = grad.shape
    groups, k, _ = weights.shape
    blocks = widths or (k,)
    if groups == 0:
        zeros = tuple(jnp.zeros((m, w), dtype) for w in blocks)
        return zeros if widths else zeros[0]
    tile = _group_tile(m, n * grad.dtype.itemsize + k * jnp.dtype(dtype).itemsize)
    with jax.enable_x64(False):
        offsets = offsets.astype(jnp.int32)
        out = pl.pallas_call(
            functools.partial(
                _grouped_matmul_transposed_kernel,
                tile=tile,
                max_len=max_len,
                input_dtype=common.select_input_dtype(grad, weights),
                widths=blocks,
            ),
            name="grouped_matmul_transposed",
            out_shape=tuple(jax.ShapeDtypeStruct((m, w), dtype) for w in blocks),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(pl.cdiv(m, tile),),
                in_specs=[
                    pl.BlockSpec((tile, n), _tile_block),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=tuple(pl.BlockSpec((tile, w), _tile_block) for w in blocks),
                scratch_shapes=[
                    pltpu.VMEM((2, k, n), weights.dtype),
                    pltpu.SemaphoreType.DMA((2,)),
                ],
            ),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
            interpret=interpret,
        )(_tile_groups(offsets, m, tile), offsets, grad, weights)
    return out if widths else out[0]


def _grouped_matmul_transposed_pair_kernel(
    bounds: Any,
    offsets: Any,
    g_ref: Any,
    wa_hbm: Any,
    wb_hbm: Any,
    *refs: Any,
    tile: int,
    max_len: int,
    input_dtype: Any,
    widths: tuple[tuple[int, ...], tuple[int, ...]],
) -> None:
    blocks = len(widths[0]) + len(widths[1])
    out_refs, (wa_ref, wb_ref, sem) = refs[:blocks], refs[blocks:]
    sides = (
        (wa_ref, out_refs[: len(widths[0])], widths[0]),
        (wb_ref, out_refs[len(widths[0]) :], widths[1]),
    )

    def copies(group: Any) -> list[Any]:
        slot = group % 2
        return [
            pltpu.make_async_copy(src.at[group], dst.at[slot], sem.at[slot])
            for src, dst in ((wa_hbm, wa_ref), (wb_hbm, wb_ref))
        ]

    def visit(
        group: Any, new: Any, first: Any, start: Any, end: Any, owned: Any
    ) -> None:
        def project(g: Any, w_ref: Any) -> Any:
            return jax.lax.dot_general(
                g.astype(input_dtype),
                w_ref[group % 2].astype(input_dtype),
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            ).astype(out_refs[0].dtype)

        for rows, lo, inside, touched in _row_chunks(tile, first, start, end, owned):

            @pl.when(inside)
            def _store(rows: Any = rows) -> None:
                g = g_ref[rows, :]
                for w_ref, side_refs, side_widths in sides:
                    out, at = project(g, w_ref), 0
                    for out_ref, width in zip(side_refs, side_widths):
                        out_ref[rows, :] = out[:, at : at + width]
                        at += width

            @pl.when(touched & ~inside)
            def _store_rows(rows: Any = rows, lo: Any = lo) -> None:
                row = _chunk_rows(lo)
                valid = (row >= start) & (row < end)
                zero = jnp.zeros((), out_refs[0].dtype)
                g = jnp.where(valid, g_ref[rows, :], jnp.zeros((), g_ref.dtype))
                for w_ref, side_refs, side_widths in sides:
                    out, at = jnp.where(valid, project(g, w_ref), zero), 0
                    for out_ref, width in zip(side_refs, side_widths):
                        out_ref[rows, :] = jnp.where(
                            (row >= start) & (row < owned),
                            out[:, at : at + width],
                            out_ref[rows, :],
                        )
                        at += width

    _visit_groups(bounds, offsets, tile, max_len, copies, visit)


def _grouped_matmul_transposed_pair(
    grad: Any,
    weights_a: Any,
    weights_b: Any,
    offsets: Any,
    max_len: int,
    dtype: Any,
    interpret: bool,
    widths: tuple[tuple[int, ...], tuple[int, ...]],
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """``_grouped_matmul_transposed`` of ``grad`` against both weights, column
    blocks ``widths[0]`` and ``widths[1]``, bit for bit, reading ``grad`` once."""
    m, n = grad.shape
    groups, ka, _ = weights_a.shape
    kb = weights_b.shape[1]
    blocks = (*widths[0], *widths[1])
    if groups == 0:
        zeros = tuple(jnp.zeros((m, w), dtype) for w in blocks)
        return zeros[: len(widths[0])], zeros[len(widths[0]) :]
    tile = _group_tile(
        m, n * grad.dtype.itemsize + (ka + kb) * jnp.dtype(dtype).itemsize
    )
    with jax.enable_x64(False):
        offsets = offsets.astype(jnp.int32)
        out = pl.pallas_call(
            functools.partial(
                _grouped_matmul_transposed_pair_kernel,
                tile=tile,
                max_len=max_len,
                input_dtype=common.select_input_dtype(grad, weights_a),
                widths=widths,
            ),
            name="grouped_matmul_transposed_pair",
            out_shape=tuple(jax.ShapeDtypeStruct((m, w), dtype) for w in blocks),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(pl.cdiv(m, tile),),
                in_specs=[pl.BlockSpec((tile, n), _tile_block)]
                + [pl.BlockSpec(memory_space=pltpu.HBM)] * 2,
                out_specs=tuple(pl.BlockSpec((tile, w), _tile_block) for w in blocks),
                scratch_shapes=[
                    pltpu.VMEM((2, ka, n), weights_a.dtype),
                    pltpu.VMEM((2, kb, n), weights_b.dtype),
                    pltpu.SemaphoreType.DMA((2,)),
                ],
            ),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
            interpret=interpret,
        )(_tile_groups(offsets, m, tile), offsets, grad, weights_a, weights_b)
    return out[: len(widths[0])], out[len(widths[0]) :]


def _packed_weight_grad(
    values: Any,
    grad: Any,
    offsets: Any,
    max_len: int,
    dtype: Any,
    interpret: bool,
) -> Any:
    parts = values if isinstance(values, tuple) else (values,)
    if parts[0].dtype == jnp.bfloat16:
        grad = grad.astype(jnp.bfloat16)
    reduction = os.environ.get("RECIR_PACKED_WEIGHT_GRAD_REDUCTION", "tgmm")
    if reduction == "aligned_full_k":
        return _packed_weight_grad_aligned(
            jnp.concatenate(parts, axis=1), grad, offsets, max_len, dtype, interpret
        )
    if reduction != "tgmm":
        raise ValueError(f"Invalid RECIR_PACKED_WEIGHT_GRAD_REDUCTION: {reduction!r}")
    groups = offsets.shape[0] - 1
    if max_len == 0 or groups == 0 or parts[0].shape[0] == 0:
        k = sum(x.shape[1] for x in parts)
        return jnp.zeros((groups, k, grad.shape[1]), dtype)
    return _grouped_weight_grad(values, grad, offsets, max_len, dtype, interpret)


def _grouped_weight_grad_kernel(
    bounds: Any,
    offsets: Any,
    *refs: Any,
    tile: int,
    max_len: int,
    input_dtype: Any,
    parts: int = 1,
) -> None:
    x_refs = refs[:parts]
    g_ref, out_hbm, acc_ref, stage_ref, sem = refs[parts:]
    step, last = pl.program_id(0), pl.num_programs(0) - 1
    groups = offsets.shape[0] - 1

    def store(group: Any) -> Any:
        slot = group % 2
        return pltpu.make_async_copy(
            stage_ref.at[slot], out_hbm.at[group], sem.at[slot]
        )

    def accumulate(x: Any, g: Any) -> None:
        acc_ref[...] += jax.lax.dot_general(
            x.astype(input_dtype),
            g.astype(input_dtype),
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def visit(
        group: Any, new: Any, first: Any, start: Any, end: Any, owned: Any
    ) -> None:
        stop = offsets[group + 1]

        @pl.when(new)
        def _zero() -> None:
            acc_ref[...] = jnp.zeros_like(acc_ref)

        for rows, lo, inside, touched in _row_chunks(tile, first, start, end, end):

            @pl.when(inside)
            def _add(rows: Any = rows) -> None:
                accumulate(_read_parts(x_refs, rows), g_ref[rows, :])

            @pl.when(touched & ~inside)
            def _add_rows(rows: Any = rows, lo: Any = lo) -> None:
                row = _chunk_rows(lo)
                valid = (row >= start) & (row < end)
                x = _read_parts(x_refs, rows)
                accumulate(
                    jnp.where(valid, x, jnp.zeros((), x.dtype)),
                    jnp.where(valid, g_ref[rows, :], jnp.zeros((), g_ref.dtype)),
                )

        @pl.when((new | (stop > first)) & ((stop <= first + tile) | (step == last)))
        def _store() -> None:
            @pl.when(group >= 2)
            def _drain() -> None:
                store(group - 2).wait()

            stage_ref[group % 2] = acc_ref[...].astype(stage_ref.dtype)
            store(group).start()

    _visit_groups(bounds, offsets, tile, max_len, lambda group: [], visit)

    @pl.when(step == last)
    def _finish() -> None:
        for group in range(max(groups - 2, 0), groups):
            store(group).wait()


def _grouped_weight_grad(
    values: Any, grad: Any, offsets: Any, max_len: int, dtype: Any, interpret: bool
) -> Any:
    """``values[rows].T @ grad[rows]`` as ``dtype`` over each group's first
    ``max_len`` rows. ``values`` may be a tuple of column blocks of the rows."""
    parts = values if isinstance(values, tuple) else (values,)
    m, k = parts[0].shape[0], sum(x.shape[1] for x in parts)
    n = grad.shape[1]
    tile = _group_tile(m, k * parts[0].dtype.itemsize + n * grad.dtype.itemsize)
    with jax.enable_x64(False):
        offsets = offsets.astype(jnp.int32)
        return pl.pallas_call(
            functools.partial(
                _grouped_weight_grad_kernel,
                tile=tile,
                max_len=max_len,
                input_dtype=common.select_input_dtype(parts[0], grad),
                parts=len(parts),
            ),
            name="grouped_weight_grad",
            out_shape=jax.ShapeDtypeStruct((offsets.shape[0] - 1, k, n), dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(pl.cdiv(m, tile),),
                in_specs=[pl.BlockSpec((tile, x.shape[1]), _tile_block) for x in parts]
                + [pl.BlockSpec((tile, n), _tile_block)],
                out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
                scratch_shapes=[
                    pltpu.VMEM((k, n), jnp.float32),
                    pltpu.VMEM((2, k, n), dtype),
                    pltpu.SemaphoreType.DMA((2,)),
                ],
            ),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
            interpret=interpret,
        )(_tile_groups(offsets, m, tile), offsets, *parts, grad)


def _grouped_weight_grad_pair_kernel(  # noqa: C901
    bounds: Any,
    offsets: Any,
    *refs: Any,
    tile: int,
    max_len: int,
    input_dtype: Any,
    parts: tuple[int, int],
) -> None:
    a, b = parts
    xa_refs, xb_refs = refs[:a], refs[a : a + b]
    g_ref, out_a, out_b, acc_a, acc_b, stage_a, stage_b, sem = refs[a + b :]
    sides = ((xa_refs, out_a, acc_a, stage_a), (xb_refs, out_b, acc_b, stage_b))
    step, last = pl.program_id(0), pl.num_programs(0) - 1
    groups = offsets.shape[0] - 1

    def stores(group: Any) -> list[Any]:
        slot = group % 2
        return [
            pltpu.make_async_copy(stage.at[slot], out.at[group], sem.at[slot])
            for _, out, _, stage in sides
        ]

    def accumulate(rows: Any, valid: Any = None) -> None:
        g = g_ref[rows, :]
        if valid is not None:
            g = jnp.where(valid, g, jnp.zeros((), g.dtype))
        for x_refs, _, acc_ref, _ in sides:
            x = _read_parts(x_refs, rows)
            if valid is not None:
                x = jnp.where(valid, x, jnp.zeros((), x.dtype))
            acc_ref[...] += jax.lax.dot_general(
                x.astype(input_dtype),
                g.astype(input_dtype),
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

    def visit(
        group: Any, new: Any, first: Any, start: Any, end: Any, owned: Any
    ) -> None:
        stop = offsets[group + 1]

        @pl.when(new)
        def _zero() -> None:
            acc_a[...] = jnp.zeros_like(acc_a)
            acc_b[...] = jnp.zeros_like(acc_b)

        for rows, lo, inside, touched in _row_chunks(tile, first, start, end, end):
            pl.when(inside)(functools.partial(accumulate, rows))

            @pl.when(touched & ~inside)
            def _add_rows(rows: Any = rows, lo: Any = lo) -> None:
                row = _chunk_rows(lo)
                accumulate(rows, (row >= start) & (row < end))

        @pl.when((new | (stop > first)) & ((stop <= first + tile) | (step == last)))
        def _store() -> None:
            @pl.when(group >= 2)
            def _drain() -> None:
                for store in stores(group - 2):
                    store.wait()

            for _, _, acc_ref, stage_ref in sides:
                stage_ref[group % 2] = acc_ref[...].astype(stage_ref.dtype)
            for store in stores(group):
                store.start()

    _visit_groups(bounds, offsets, tile, max_len, lambda group: [], visit)

    @pl.when(step == last)
    def _finish() -> None:
        for group in range(max(groups - 2, 0), groups):
            for store in stores(group):
                store.wait()


def _grouped_weight_grad_pair(
    values_a: tuple[Any, ...],
    values_b: tuple[Any, ...],
    grad: Any,
    offsets: Any,
    max_len: int,
    dtype: Any,
    interpret: bool,
) -> tuple[Any, Any]:
    """``_grouped_weight_grad`` of ``values_a`` and of ``values_b`` against the
    same ``grad``, bit for bit, reading ``grad`` once."""
    m, n = values_a[0].shape[0], grad.shape[1]
    ka, kb = (sum(x.shape[1] for x in v) for v in (values_a, values_b))
    groups = offsets.shape[0] - 1
    itemsize = values_a[0].dtype.itemsize
    tile = _group_tile(m, (ka + kb) * itemsize + n * grad.dtype.itemsize)
    with jax.enable_x64(False):
        offsets = offsets.astype(jnp.int32)
        return pl.pallas_call(
            functools.partial(
                _grouped_weight_grad_pair_kernel,
                tile=tile,
                max_len=max_len,
                input_dtype=common.select_input_dtype(values_a[0], grad),
                parts=(len(values_a), len(values_b)),
            ),
            name="grouped_weight_grad_pair",
            out_shape=(
                jax.ShapeDtypeStruct((groups, ka, n), dtype),
                jax.ShapeDtypeStruct((groups, kb, n), dtype),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(pl.cdiv(m, tile),),
                in_specs=[
                    pl.BlockSpec((tile, x.shape[1]), _tile_block)
                    for x in (*values_a, *values_b)
                ]
                + [pl.BlockSpec((tile, n), _tile_block)],
                out_specs=(
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ),
                scratch_shapes=[
                    pltpu.VMEM((ka, n), jnp.float32),
                    pltpu.VMEM((kb, n), jnp.float32),
                    pltpu.VMEM((2, ka, n), dtype),
                    pltpu.VMEM((2, kb, n), dtype),
                    pltpu.SemaphoreType.DMA((2,)),
                ],
            ),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
            interpret=interpret,
        )(_tile_groups(offsets, m, tile), offsets, *values_a, *values_b, grad)


def _packed_weight_grad_aligned(
    values: Any, grad: Any, offsets: Any, max_len: int, dtype: Any, interpret: bool
) -> Any:
    groups = offsets.shape[0] - 1
    k, n = values.shape[1], grad.shape[1]
    if max_len == 0 or groups == 0 or values.shape[0] == 0:
        return jnp.zeros((groups, k, n), dtype)
    if values.dtype == jnp.bfloat16:
        grad = grad.astype(jnp.bfloat16)
    input_dtype = common.select_input_dtype(values, grad)
    rows = ((max_len + 7 + 127) // 128) * 128
    tm, tn = min(256, ((k + 127) // 128) * 128), min(256, ((n + 127) // 128) * 128)
    k_pad, n_pad = (-k) % tm, (-n) % tn
    x = jnp.pad(values, ((0, rows), (0, k_pad)))
    g = jnp.pad(grad, ((0, rows), (0, n_pad)))

    def kernel(
        off: Any,
        xx: Any,
        gg: Any,
        out: Any,
        x_tile: Any,
        g_tile: Any,
        x_sem: Any,
        g_sem: Any,
    ) -> None:
        ki, ni, group = pl.program_id(0), pl.program_id(1), pl.program_id(2)
        start = off[group]
        aligned = pl.multiple_of((start // 8) * 8, 8)
        shift = start - aligned
        rotation = jnp.where(shift == 0, 0, rows - shift)
        length = jnp.minimum(off[group + 1] - start, max_len)
        x_copy = pltpu.async_copy(
            xx.at[pl.ds(aligned, rows), pl.ds(ki * tm, tm)], x_tile, x_sem
        )
        g_copy = pltpu.async_copy(
            gg.at[pl.ds(aligned, rows), pl.ds(ni * tn, tn)], g_tile, g_sem
        )
        x_copy.wait()
        g_copy.wait()
        valid = jnp.arange(rows)[:, None] < length
        lhs = jnp.where(
            valid, pltpu.roll(x_tile[...].astype(jnp.float32), rotation, axis=0), 0
        )
        rhs = jnp.where(
            valid, pltpu.roll(g_tile[...].astype(jnp.float32), rotation, axis=0), 0
        )
        out[...] = jax.lax.dot_general(
            lhs[:max_len].astype(input_dtype),
            rhs[:max_len].astype(input_dtype),
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(dtype)

    def output_index(ki: Any, ni: Any, group: Any, off: Any) -> Any:
        return group, ki, ni

    with jax.enable_x64(False):
        result = pl.pallas_call(
            kernel,
            name="packed_weight_grad_aligned",
            out_shape=jax.ShapeDtypeStruct((groups, k + k_pad, n + n_pad), dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=((k + k_pad) // tm, (n + n_pad) // tn, groups),
                in_specs=[
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=pl.BlockSpec((None, tm, tn), output_index),
                scratch_shapes=[
                    pltpu.VMEM((rows, tm), values.dtype),
                    pltpu.VMEM((rows, tn), grad.dtype),
                    pltpu.SemaphoreType.DMA,
                    pltpu.SemaphoreType.DMA,
                ],
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel", "parallel")
            ),
            interpret=interpret,
        )(offsets.astype(jnp.int32), x, g)
    return result[:, :k, :n]


def _packed_add(values: Any, bias: Any, offsets: Any, max_len: int) -> Any:
    groups, valid = _valid_rows(offsets, values.shape[0], max_len)
    return jnp.where(valid[:, None], values + bias[groups], 0)


def _packed_add_backward(
    grad: Any, bias: Any, offsets: Any, max_len: int
) -> tuple[Any, Any]:
    groups, valid = _valid_rows(offsets, grad.shape[0], max_len)
    dv = jnp.where(valid[:, None], grad, 0)
    if onehot_segment_sum_enabled(bias.shape[0]):
        # The sorted scatter takes 2.4 ms on RankFM's [325619, 512] -> 257. The
        # kernel masks the rows itself: the packed projections' backward only
        # needs the bias gradient, and a masked copy costs 0.6 ms per call.
        db = onehot_segment_sum(grad, groups, bias.shape[0], valid=valid)
        return dv, db.astype(bias.dtype)
    db = jax.ops.segment_sum(
        dv.astype(jnp.float32),
        groups,
        num_segments=bias.shape[0],
        indices_are_sorted=True,
    )
    return dv, db.astype(bias.dtype)


def _packed_bmm_add_cat(
    values: tuple[Any, ...],
    weights: Any,
    bias: Any,
    offsets: Any,
    max_len: int,
    interpret: bool = False,
) -> Any:
    """``_packed_bmm_add`` of the column concatenation of ``values``; the
    grouped matmul reads the blocks in place of it."""
    if _native_pair_forward_enabled():
        return _packed_bmm_add(
            jnp.concatenate(values, axis=1), weights, bias, offsets, max_len, interpret
        )
    return _grouped_matmul(
        values, weights, bias, offsets, max_len, values[0].dtype, interpret
    )


def _packed_bmm_add_pair(
    values_a: tuple[Any, ...],
    values_b: tuple[Any, ...],
    weights_a: Any,
    bias_a: Any,
    weights_b: Any,
    bias_b: Any,
    offsets: Any,
    max_len: int,
    interpret: bool = False,
) -> Any:
    """The sum of the ``_packed_bmm_add_cat`` of ``values_a`` and of
    ``values_b``, as one grouped matmul over both."""
    if _native_pair_forward_enabled():
        return _packed_bmm_add_cat(
            values_a, weights_a, bias_a, offsets, max_len, interpret
        ) + _packed_bmm_add_cat(
            values_b, weights_b, bias_b, offsets, max_len, interpret
        )
    return _grouped_matmul_pair(
        values_a,
        weights_a,
        bias_a,
        values_b,
        weights_b,
        bias_b,
        offsets,
        max_len,
        values_a[0].dtype,
        interpret,
    )


def _packed_bmm_add_cat_backward(
    grad: Any,
    values: tuple[Any, ...],
    weights: Any,
    bias: Any,
    offsets: Any,
    max_len: int,
    interpret: bool = False,
) -> tuple[Any, ...]:
    """``_packed_bmm_add_backward`` of the column concatenation of ``values``,
    with the values gradient as one block per value."""
    if values[0].shape[0] == 0:
        dvs = tuple(jnp.zeros_like(v) for v in values)
        dw = jnp.zeros_like(weights)
    else:
        g = grad
        if values[0].dtype == weights.dtype == jnp.bfloat16:
            g = grad.astype(jnp.bfloat16)
        widths = tuple(v.shape[1] for v in values)
        dvs = _grouped_matmul_transposed(
            g, weights, offsets, max_len, values[0].dtype, interpret, widths
        )
        dw = _packed_weight_grad(
            values, g, offsets.astype(jnp.int32), max_len, weights.dtype, interpret
        )
    _, db = _packed_add_backward(grad, bias, offsets, max_len)
    return (*dvs, dw, db)


def _packed_bmm_add_pair_backward(
    grad: Any,
    values_a: tuple[Any, ...],
    values_b: tuple[Any, ...],
    weights_a: Any,
    bias_a: Any,
    weights_b: Any,
    bias_b: Any,
    offsets: Any,
    max_len: int,
    interpret: bool = False,
) -> tuple[Any, ...]:
    """``_packed_bmm_add_cat_backward`` of the two projections of
    ``_packed_bmm_add_pair``: (values_a gradients, values_b gradients, dW_a,
    dB_a, dW_b, dB_b), each grouped matmul reading ``grad`` once for both."""
    operands = (*values_a, *values_b, weights_a, weights_b)
    if values_a[0].shape[0] == 0 or any(v.dtype != jnp.bfloat16 for v in operands):
        a = _packed_bmm_add_cat_backward(
            grad, values_a, weights_a, bias_a, offsets, max_len, interpret
        )
        b = _packed_bmm_add_cat_backward(
            grad, values_b, weights_b, bias_b, offsets, max_len, interpret
        )
        ka, kb = len(values_a), len(values_b)
        return (*a[:ka], *b[:kb], *a[ka:], *b[kb:])
    g = grad.astype(jnp.bfloat16)
    widths = (tuple(v.shape[1] for v in values_a), tuple(v.shape[1] for v in values_b))
    dvs_a, dvs_b = _grouped_matmul_transposed_pair(
        g, weights_a, weights_b, offsets, max_len, jnp.bfloat16, interpret, widths
    )
    dw_a, dw_b = _grouped_weight_grad_pair(
        values_a,
        values_b,
        g,
        offsets.astype(jnp.int32),
        max_len,
        jnp.bfloat16,
        interpret,
    )
    _, db_a = _packed_add_backward(grad, bias_a, offsets, max_len)
    db_b = (
        db_a
        if bias_b.dtype == bias_a.dtype
        else _packed_add_backward(grad, bias_b, offsets, max_len)[1]
    )
    return (*dvs_a, *dvs_b, dw_a, db_a, dw_b, db_b)


def _packed_bmm_add_backward(
    grad: Any,
    values: Any,
    weights: Any,
    bias: Any,
    offsets: Any,
    max_len: int,
    interpret: bool = False,
) -> tuple[Any, Any, Any]:
    dv, dw = _packed_bmm_backward(grad, values, weights, offsets, max_len, interpret)
    _, db = _packed_add_backward(grad, bias, offsets, max_len)
    return dv, dw, db


def _shard_local(
    fn: Callable[..., Any],
    token_inputs: tuple[Any, ...],
    batch_inputs: tuple[Any, ...],
    offsets: Any,
    max_len: int,
    backward: bool = False,
    token_outputs: int = 1,
) -> Any:
    world_size = len(jax.devices())
    if world_size == 1:
        return fn(*token_inputs, *batch_inputs, offsets, max_len)
    for x in token_inputs:
        if x.shape[0] % world_size:
            raise ValueError("Packed token capacity must be divisible by world size")
    mesh = Mesh(jax.devices(), ("torch_dist",))
    token_spec = P("torch_dist", None)
    batch_specs = tuple(P("torch_dist", *([None] * (x.ndim - 1))) for x in batch_inputs)
    out_spec = (
        (*([token_spec] * token_outputs), *batch_specs) if backward else token_spec
    )

    def local(*args: Any) -> Any:
        tokens = args[: len(token_inputs)]
        batches = args[len(token_inputs) : -1]
        lengths = args[-1]
        local_offsets = jnp.concatenate(
            (jnp.zeros((1,), lengths.dtype), jnp.cumsum(lengths))
        )
        return fn(*tokens, *batches, local_offsets, max_len)

    mapped = cast(
        Callable[..., Any],
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(
                *([token_spec] * len(token_inputs)),
                *batch_specs,
                P("torch_dist"),
            ),
            out_specs=out_spec,
            check_vma=False,
        ),
    )
    return mapped(*token_inputs, *batch_inputs, jnp.diff(offsets))


@op(torch.ops.recir.packed_jagged_bmm.default)
def _recir_packed_bmm(values: Any, weights: Any, offsets: Any, max_len: int) -> Any:
    return _shard_local(_packed_bmm, (values,), (weights,), offsets, max_len)


@op(torch.ops.recir.packed_jagged_bmm_backward.default)
def _recir_packed_bmm_backward(
    grad: Any, values: Any, weights: Any, offsets: Any, max_len: int
) -> Any:
    return _shard_local(
        _packed_bmm_backward,
        (grad, values),
        (weights,),
        offsets,
        max_len,
        backward=True,
    )


@op(torch.ops.recir.packed_jagged_add.default)
def _recir_packed_add(values: Any, bias: Any, offsets: Any, max_len: int) -> Any:
    return _shard_local(_packed_add, (values,), (bias,), offsets, max_len)


@op(torch.ops.recir.packed_jagged_add_backward.default)
def _recir_packed_add_backward(grad: Any, bias: Any, offsets: Any, max_len: int) -> Any:
    return _shard_local(
        _packed_add_backward, (grad,), (bias,), offsets, max_len, backward=True
    )


@op(torch.ops.recir.packed_jagged_bmm_add.default)
def _recir_packed_bmm_add(
    values: Any, weights: Any, bias: Any, offsets: Any, max_len: int
) -> Any:
    return _shard_local(_packed_bmm_add, (values,), (weights, bias), offsets, max_len)


@op(torch.ops.recir.packed_jagged_bmm_add_cat.default)
def _recir_packed_bmm_add_cat(
    values: Any, weights: Any, bias: Any, offsets: Any, max_len: int
) -> Any:
    k = len(values)
    return _shard_local(
        lambda *a: _packed_bmm_add_cat(a[:k], *a[k:]),
        tuple(values),
        (weights, bias),
        offsets,
        max_len,
    )


@op(torch.ops.recir.packed_jagged_bmm_add_pair.default)
def _recir_packed_bmm_add_pair(
    values_a: Any,
    weights_a: Any,
    bias_a: Any,
    values_b: Any,
    weights_b: Any,
    bias_b: Any,
    offsets: Any,
    max_len: int,
) -> Any:
    ka, kb = len(values_a), len(values_b)
    return _shard_local(
        lambda *a: _packed_bmm_add_pair(a[:ka], a[ka : ka + kb], *a[ka + kb :]),
        (*values_a, *values_b),
        (weights_a, bias_a, weights_b, bias_b),
        offsets,
        max_len,
    )


@op(torch.ops.recir.packed_jagged_bmm_add_cat_backward.default)
def _recir_packed_bmm_add_cat_backward(
    grad: Any, values: Any, weights: Any, bias: Any, offsets: Any, max_len: int
) -> Any:
    k = len(values)
    return list(
        _shard_local(
            lambda g, *a: _packed_bmm_add_cat_backward(g, a[:k], *a[k:]),
            (grad, *values),
            (weights, bias),
            offsets,
            max_len,
            backward=True,
            token_outputs=k,
        )
    )


@op(torch.ops.recir.packed_jagged_bmm_add_pair_backward.default)
def _recir_packed_bmm_add_pair_backward(
    grad: Any,
    values_a: Any,
    weights_a: Any,
    bias_a: Any,
    values_b: Any,
    weights_b: Any,
    bias_b: Any,
    offsets: Any,
    max_len: int,
) -> Any:
    ka, kb = len(values_a), len(values_b)
    out = _shard_local(
        lambda g, *a: _packed_bmm_add_pair_backward(
            g, a[:ka], a[ka : ka + kb], *a[ka + kb :]
        ),
        (grad, *values_a, *values_b),
        (weights_a, bias_a, weights_b, bias_b),
        offsets,
        max_len,
        backward=True,
        token_outputs=ka + kb,
    )
    return [*out[:ka], *out[ka + kb : ka + kb + 2], *out[ka : ka + kb], *out[-2:]]


@op(torch.ops.recir.packed_jagged_bmm_add_backward.default)
def _recir_packed_bmm_add_backward(
    grad: Any, values: Any, weights: Any, bias: Any, offsets: Any, max_len: int
) -> Any:
    return _shard_local(
        _packed_bmm_add_backward,
        (grad, values),
        (weights, bias),
        offsets,
        max_len,
        backward=True,
    )


def _normalized_local(
    input: Any,
    weight: Any,
    bias: Any,
    norm_weight: Any,
    norm_bias: Any,
    *,
    eps: float,
    dtype: Any,
) -> tuple[Any, Any, Any, Any]:
    rows = input.shape[0]
    padded = jnp.pad(input, ((0, -rows % 8), (0, 0)))
    pre_norm = (jnp.matmul(padded, weight.T) + bias).astype(jnp.float32)
    pre_norm = pre_norm.reshape(padded.shape[0], *norm_weight.shape)
    out, mean, rstd = weight_norm(
        pre_norm,
        norm_weight.astype(jnp.float32),
        norm_bias.astype(jnp.float32),
        rows,
        eps,
        dtype,
    )
    return out, pre_norm, mean, rstd


def _pad_samples(values: Any, shards: int) -> Any:
    parts = values.reshape(shards, -1, *values.shape[1:])
    widths = [(0, 0)] * parts.ndim
    widths[1] = (0, -parts.shape[1] % 8)
    return jnp.pad(parts, widths).reshape(-1, *values.shape[1:])


def _unpad_samples(values: Any, rows: int, shards: int) -> Any:
    parts = values.reshape(shards, -1, *values.shape[1:])
    return parts[:, : rows // shards].reshape(rows, *values.shape[1:])


def _normalized_backward(
    grad: Any,
    input: Any,
    weight: Any,
    pre_norm: Any,
    mean: Any,
    rstd: Any,
    norm_weight: Any,
    shards: int,
) -> tuple[Any, ...]:
    def local(*args: Any) -> tuple[Any, ...]:
        dx, *sums = weight_norm_backward(*args)
        return dx, *(total[None] for total in sums)

    dx, d_norm_weight, d_norm_bias, d_bias = _shard_samples(
        local,
        (grad, pre_norm, mean, rstd),
        (norm_weight.astype(jnp.float32),),
        (True, True, True, True),
        shards,
    )
    # The matmuls and the sums over devices stay outside the per-device map,
    # where the partitioner reduces the weight gradients as for any batch matmul.
    dx = dx.reshape(dx.shape[0], -1)
    d_input = _unpad_samples(jnp.matmul(dx, weight), input.shape[0], shards)
    d_weight = jnp.matmul(
        dx.T, _pad_samples(input, shards), preferred_element_type=jnp.float32
    )
    return (
        d_input.astype(input.dtype),
        d_weight.astype(weight.dtype),
        d_bias.sum(0).reshape(-1).astype(weight.dtype),
        d_norm_weight.sum(0),
        d_norm_bias.sum(0),
    )


def _shard_samples(
    fn: Callable[..., Any],
    batched: tuple[Any, ...],
    replicated: tuple[Any, ...],
    split_outputs: tuple[bool, ...],
    shards: int,
) -> Any:
    """``fn`` over each device's samples: ``batched`` inputs split on dim 0 into
    ``shards`` parts, one per device, and ``replicated`` inputs whole; outputs
    split on dim 0 where ``split_outputs`` says so, replicated otherwise."""
    world_size = len(jax.devices())
    if shards != world_size:
        raise ValueError(f"{shards} sample shards on {world_size} devices")
    if world_size == 1:
        return fn(*batched, *replicated)
    mapped = cast(
        Callable[..., Any],
        jax.shard_map(
            fn,
            mesh=Mesh(jax.devices(), (_DP_AXIS,)),
            in_specs=(*[P(_DP_AXIS)] * len(batched), *[P()] * len(replicated)),
            out_specs=tuple(P(_DP_AXIS) if split else P() for split in split_outputs),
            check_vma=False,
        ),
    )
    return mapped(*batched, *replicated)


@op(torch.ops.recir.normalized_linear_weights.default)
def _recir_normalized_linear_weights(
    input: Any,
    weight: Any,
    bias: Any,
    norm_weight: Any,
    norm_bias: Any,
    eps: float,
    shards: int,
    dtype: Any,
) -> Any:
    return _shard_samples(
        functools.partial(_normalized_local, eps=eps, dtype=mappings.t2j_dtype(dtype)),
        (input,),
        (weight, bias, norm_weight, norm_bias),
        (True, True, True, True),
        shards,
    )


@op(torch.ops.recir.normalized_linear_weights_backward.default)
def _recir_normalized_linear_weights_backward(
    grad: Any,
    input: Any,
    weight: Any,
    pre_norm: Any,
    mean: Any,
    rstd: Any,
    norm_weight: Any,
    shards: int,
) -> Any:
    return _normalized_backward(
        grad, input, weight, pre_norm, mean, rstd, norm_weight, shards
    )


def _packed_position_indices(
    values: Any, position_indices: Any, time_indices: Any, offsets: Any, max_len: int
) -> tuple[Any, Any, Any]:
    groups, valid = _valid_rows(offsets, values.shape[0], max_len)
    starts = _segment_broadcast(offsets[:-1], offsets[:-1], values.shape[0])
    columns = jnp.arange(values.shape[0], dtype=jnp.int32) - starts
    columns = jnp.clip(columns, 0, max_len - 1)
    # TPU gathers a two-element row far faster than two scalars (0.4 ms vs 19 ms
    # for 328k tokens), so fetch each token's (position, time) pair at once.
    pairs = jnp.stack(
        (position_indices.astype(jnp.int32), time_indices.astype(jnp.int32)), axis=-1
    )
    picked = pairs[groups, columns]
    return picked[:, 0], picked[:, 1], valid


def _packed_position_add(
    values: Any,
    position: Any,
    time: Any,
    position_indices: Any,
    time_indices: Any,
    offsets: Any,
    max_len: int,
) -> Any:
    if values.shape[0] == 0 or max_len == 0 or position_indices.shape[0] == 0:
        return jnp.zeros_like(values)
    pi, ti, valid = _packed_position_indices(
        values, position_indices, time_indices, offsets, max_len
    )
    return masked_add_rows(values, valid, (time, position), (ti, pi))


def _packed_position_add_backward(
    grad: Any,
    values: Any,
    position: Any,
    time: Any,
    position_indices: Any,
    time_indices: Any,
    offsets: Any,
    max_len: int,
) -> tuple[Any, Any, Any]:
    if values.shape[0] == 0 or max_len == 0 or position_indices.shape[0] == 0:
        return jnp.zeros_like(values), jnp.zeros_like(position), jnp.zeros_like(time)
    pi, ti, valid = _packed_position_indices(
        values, position_indices, time_indices, offsets, max_len
    )
    dv = jnp.where(valid[:, None], grad.astype(values.dtype), 0)
    dv = jnp.where(dv == 0, jnp.zeros_like(dv), dv)
    if onehot_segment_sum_enabled(max(position.shape[0], time.shape[0])):
        # No sort: the sorted segment sum spends 5 ms per table on 328k tokens,
        # mostly serializing the runs of equal indices that sorting creates.
        # Positions and time buckets change little along a sequence.
        dp = onehot_window_segment_sum(dv, pi, position.shape[0])
        dt = onehot_window_segment_sum(dv, ti, time.shape[0])
        return dv, dp.astype(position.dtype), dt.astype(time.dtype)
    # Sorting (index, row) pairs yields the sorted indices with the order, which
    # spares the scalar gathers index[order] (2.4 ms each on 328k tokens).
    rows = jnp.arange(pi.shape[0], dtype=jnp.int32)
    sorted_pi, position_order = jax.lax.sort((pi, rows), num_keys=1, is_stable=True)
    sorted_ti, time_order = jax.lax.sort((ti, rows), num_keys=1, is_stable=True)
    dp = jax.ops.segment_sum(
        dv[position_order].astype(position.dtype),
        sorted_pi,
        num_segments=position.shape[0],
        indices_are_sorted=True,
    )
    dt = jax.ops.segment_sum(
        dv[time_order].astype(time.dtype),
        sorted_ti,
        num_segments=time.shape[0],
        indices_are_sorted=True,
    )
    return dv, dp, dt


def _shard_position(
    values: Any,
    position: Any,
    time: Any,
    position_indices: Any,
    time_indices: Any,
    offsets: Any,
    max_len: int,
    grad: Any = None,
) -> Any:
    if values.shape[0] >= 2**31 or position_indices.size >= 2**31:
        raise ValueError("Packed position indices must fit int32")
    world_size = len(jax.devices())
    if world_size == 1:
        if grad is None:
            return _packed_position_add(
                values, position, time, position_indices, time_indices, offsets, max_len
            )
        return _packed_position_add_backward(
            grad,
            values,
            position,
            time,
            position_indices,
            time_indices,
            offsets,
            max_len,
        )
    if values.shape[0] % world_size or position_indices.shape[0] % world_size:
        raise ValueError("Packed position capacity and batch must divide world size")
    token_spec, index_spec, table_spec = (
        P("torch_dist", None),
        P("torch_dist", None),
        P(),
    )

    def local(v: Any, p: Any, t: Any, pi: Any, ti: Any, sizes: Any, *g: Any) -> Any:
        off = jnp.concatenate((jnp.zeros((1,), jnp.int32), jnp.cumsum(sizes)))
        if not g:
            return _packed_position_add(v, p, t, pi, ti, off, max_len)
        dv, dp, dt = _packed_position_add_backward(g[0], v, p, t, pi, ti, off, max_len)
        return dv, jax.lax.psum(dp, "torch_dist"), jax.lax.psum(dt, "torch_dist")

    backward = grad is not None
    mapped = cast(
        Callable[..., Any],
        jax.shard_map(
            local,
            mesh=Mesh(jax.devices(), ("torch_dist",)),
            in_specs=(
                token_spec,
                table_spec,
                table_spec,
                index_spec,
                index_spec,
                P("torch_dist"),
                *([token_spec] if backward else []),
            ),
            out_specs=(token_spec, table_spec, table_spec) if backward else token_spec,
            check_vma=False,
        ),
    )
    with jax.enable_x64(False):
        return mapped(
            values,
            position,
            time,
            position_indices.astype(jnp.int32),
            time_indices.astype(jnp.int32),
            jnp.diff(offsets.astype(jnp.int32)),
            *([grad] if backward else []),
        )


@op(torch.ops.recir.gather_rows_sum.default)
def _recir_gather_rows_sum(tables: Any, indices: Any) -> Any:
    """Each device sums the rows of its batch shard of the indices; the tables
    are replicated, as for ``aten.embedding``."""
    tables, indices = tuple(tables), tuple(indices)
    k, width = len(tables), tables[0].shape[1]

    def per_device(*args: Any) -> Any:
        ids = args[k:]
        rows = gather_rows_sum(args[:k], [i.reshape(-1) for i in ids])
        return rows.reshape(*ids[0].shape, width)

    devices = len(jax.devices())
    if devices <= 1 or _DP_AXIS in jax.sharding.get_abstract_mesh().manual_axes:
        return per_device(*tables, *indices)
    if indices[0].shape[0] % devices:
        total = tables[0][indices[0]]
        for table, index in zip(tables[1:], indices[1:]):
            total = total + table[index]
        return total
    batch = P(_DP_AXIS, *([None] * (indices[0].ndim - 1)))
    return jax.shard_map(
        per_device,
        mesh=Mesh(jax.devices(), (_DP_AXIS,)),
        in_specs=(*([P()] * k), *([batch] * k)),
        out_specs=P(*batch, None),
        check_vma=False,
    )(*tables, *indices)


@op(torch.ops.recir.packed_position_add.default)
def _recir_packed_position_add(
    values: Any,
    position: Any,
    time: Any,
    position_indices: Any,
    time_indices: Any,
    offsets: Any,
    max_len: int,
) -> Any:
    return _shard_position(
        values, position, time, position_indices, time_indices, offsets, max_len
    )


@op(torch.ops.recir.packed_position_add_backward.default)
def _recir_packed_position_add_backward(
    grad: Any,
    values: Any,
    position: Any,
    time: Any,
    position_indices: Any,
    time_indices: Any,
    offsets: Any,
    max_len: int,
) -> Any:
    return _shard_position(
        values, position, time, position_indices, time_indices, offsets, max_len, grad
    )


def _take_pairs(pairs: Any, rows: Any, bound: int) -> Any:
    """``pairs[rows]`` for an int32 [batch, 2] table with entries in ``[0, bound]``.
    With RECIR_ONEHOT_GATHER=1 and at most 1024 rows, an exact one-hot matmul: the
    TensorCore gather writes each two-word row padded to 128 lanes."""
    if bound < 2**24 and onehot_gather_enabled(pairs.shape[0], pairs.shape[1]):
        flat = onehot_gather(pairs.astype(jnp.float32), rows.reshape(-1))
        return flat.astype(jnp.int32).reshape(*rows.shape, 2)
    return pairs[rows]


def _local_supervision_gather(
    values: Any, lengths: Any, indices: Any, max_len: int, owner: Any, batch_size: int
) -> Any:
    two_words = values.ndim == 2
    if values.shape[0] == 0 or max_len == 0:
        return jnp.zeros(
            (*indices.shape, 2) if two_words else indices.shape, jnp.uint32
        )
    global_rows = indices // max_len
    columns = indices % max_len
    rows = jnp.clip(global_rows - owner * batch_size, 0, batch_size - 1)
    starts = jnp.cumsum(lengths) - lengths
    # One gather of (start, length) pairs instead of two scalar gathers.
    row_start, row_length = jnp.moveaxis(
        _take_pairs(
            jnp.stack((starts, lengths), axis=-1),
            rows,
            max(values.shape[0], max_len),
        ),
        -1,
        0,
    )
    valid = (
        (global_rows >= owner * batch_size)
        & (global_rows < (owner + 1) * batch_size)
        & (columns < row_length)
    )
    # The entries of other devices' rows read distinct rows: clipped, they would
    # all read the same few rows, which serializes the gather on the SparseCore.
    spread = jnp.arange(indices.shape[0], dtype=jnp.int32) % values.shape[0]
    source = jnp.where(
        valid, jnp.clip(row_start + columns, 0, values.shape[0] - 1), spread
    )
    return jnp.where(
        valid[:, None] if two_words else valid, values[source], jnp.uint32(0)
    )


@op(torch.ops.hammer.packed_supervision_gather.default)
def _recir_packed_supervision_gather(
    values: Any, offsets: Any, indices: Any, max_len: int
) -> Any:
    world_size = len(jax.devices())
    batch_size = (offsets.shape[0] - 1) // world_size
    if max_len * (offsets.shape[0] - 1) >= 2**31 or values.shape[0] >= 2**31:
        raise ValueError("Packed supervision indices must fit int32")
    if (offsets.shape[0] - 1) % world_size or values.shape[0] % world_size:
        raise ValueError("Packed supervision capacity and batch must divide world size")
    if batch_size == 0 or values.shape[0] == 0 or max_len == 0:
        return jnp.zeros(indices.shape, values.dtype)
    bits_dtype = {1: jnp.uint8, 2: jnp.uint16, 4: jnp.uint32, 8: jnp.uint32}[
        values.dtype.itemsize
    ]
    words = jax.lax.bitcast_convert_type(values, bits_dtype).astype(jnp.uint32)

    def local(x: Any, lengths: Any, flat: Any) -> Any:
        owner = jax.lax.axis_index("torch_dist")
        result = _local_supervision_gather(x, lengths, flat, max_len, owner, batch_size)
        return jax.lax.psum(result, "torch_dist")

    mapped = cast(
        Callable[..., Any],
        jax.shard_map(
            local,
            mesh=Mesh(jax.devices(), ("torch_dist",)),
            in_specs=(
                P("torch_dist", None) if words.ndim == 2 else P("torch_dist"),
                P("torch_dist"),
                P(),
            ),
            out_specs=P(),
            check_vma=False,
        ),
    )
    with jax.enable_x64(False):
        result = mapped(
            words, jnp.diff(offsets.astype(jnp.int32)), indices.astype(jnp.int32)
        )
    result = jax.lax.optimization_barrier(result.astype(bits_dtype))
    return jax.lax.bitcast_convert_type(result, values.dtype)
