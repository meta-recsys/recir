# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Segment sums into, and gathers from, small tables as one-hot matmuls on the
TPU MXU.

A scatter-add of N rows into a table of a few thousand rows serializes on
conflicting rows: RankFM's 325k-row embedding and position gradients take
1.8-4.7 ms each that way. Multiplying a one-hot [segments, rows] tile into the
rows does the same reduction on the MXU. Each f32 row is split into three bf16
terms (8 + 8 + 8 mantissa bits), so every product is exact and the result
differs from a scatter-add only in the f32 summation order. Gradients of bf16
activations are bf16 values in f32: in blocks of rows whose two low terms are
zero, only the first is multiplied.

The forward lookups into the same tables are TensorCore gathers at ~3.7 ns per
row whatever the row width (1.2 ms for 325k rows), and libtpu does not offload
them to SparseCore because every table row repeats thousands of times. For
tables of a few hundred rows, the one-hot product of the table's terms is
cheaper, and each output row is exactly one table row.
"""

import functools
import os
from typing import Any, Sequence

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_BLOCK_ROWS = 2048
_BLOCK_SEGMENTS = 512
# The f32 output rows that stay in VMEM while the kernel walks the rows once.
_GROUP_BYTES = 4 << 20
# Above this the one-hot work (segments x rows) outgrows the scatter.
_MAX_SEGMENTS = 4096
# Above this it outgrows the gather (2002 rows: 1.21 vs 1.22 ms per 325k rows).
_MAX_GATHER_SEGMENTS = 512
# Rows narrower than a lane tile (written transposed): the TensorCore gather pads
# each to 128 lanes, and the one-hot work is per segment, not per value.
_MAX_NARROW_GATHER_SEGMENTS = 1024
# A window of segments for each run of rows: 520 segments starting at the run's
# smallest id rounded down to 8 span 512 consecutive ids.
_WINDOW_ROWS = 512
_WINDOW_SEGMENTS = 520


def onehot_segment_sum_enabled(num_segments: int) -> bool:
    """``RECIR_ONEHOT_SEGMENT_SUM=1``: embedding, packed-position and packed
    bias gradients of tables up to 4096 rows use ``onehot_segment_sum``."""
    value = os.environ.get("RECIR_ONEHOT_SEGMENT_SUM", "0")
    if value not in ("0", "1"):
        raise ValueError(f"Invalid RECIR_ONEHOT_SEGMENT_SUM: {value!r}")
    return value == "1" and 0 < num_segments <= _MAX_SEGMENTS


def onehot_gather_enabled(num_segments: int, width: int | None = None) -> bool:
    """``RECIR_ONEHOT_GATHER=1``: embedding lookups into tables up to 512 rows,
    or 1024 rows narrower than 128 values (``width``), use ``onehot_gather``."""
    value = os.environ.get("RECIR_ONEHOT_GATHER", "0")
    if value not in ("0", "1"):
        raise ValueError(f"Invalid RECIR_ONEHOT_GATHER: {value!r}")
    narrow = width is not None and width < 128
    limit = _MAX_NARROW_GATHER_SEGMENTS if narrow else _MAX_GATHER_SEGMENTS
    return value == "1" and 0 < num_segments <= limit


def _truncate_to_bf16(x: Any) -> Any:
    # Masking the low mantissa bits instead of round-tripping through bf16:
    # XLA may drop an f32 -> bf16 -> f32 convert pair (excess precision).
    bits = jax.lax.bitcast_convert_type(x, jnp.uint32) & jnp.uint32(0xFFFF0000)
    return jax.lax.bitcast_convert_type(bits, jnp.float32)


def _bf16_terms(x: Any) -> tuple[Any, ...]:
    if x.dtype == jnp.bfloat16:
        return (x,)
    x = x.astype(jnp.float32)
    # Inf and NaN ride in the high term alone: masking a signalling NaN's
    # payload can leave +Inf, and Inf - Inf would make every later term NaN.
    finite = jnp.isfinite(x)
    high = jnp.where(finite, _truncate_to_bf16(x), x)
    rest = jnp.where(finite, x - high, 0.0)
    middle = _truncate_to_bf16(rest)
    low = rest - middle
    return tuple(t.astype(jnp.bfloat16) for t in (high, middle, low))


def _accumulate_block(
    ids: Any, out_ref: Any, part: Any, first: Any, high: Any, rest: Any, exact: Any
) -> None:
    segment = jax.lax.broadcasted_iota(jnp.int32, (part.size, ids.shape[1]), 0)
    onehot = (segment + first == ids).astype(jnp.bfloat16)

    def add(*terms: Any) -> None:
        total = out_ref[part, :]
        for term in terms:
            total += jnp.dot(onehot, term, preferred_element_type=jnp.float32)
        out_ref[part, :] = total

    if rest is None:
        add(high)
        return
    pl.when(exact)(lambda: add(high))

    @pl.when(jnp.logical_not(exact))
    def _three_terms() -> None:
        middle = _truncate_to_bf16(rest)
        add(high, middle.astype(jnp.bfloat16), (rest - middle).astype(jnp.bfloat16))


def _segment_sum_kernel(
    ids_ref: Any,
    values_ref: Any,
    *refs: Any,
    num_rows: int,
    num_segments: int,
    block_segments: int,
    per_group: int,
) -> None:
    valid_ref, out_ref = refs if len(refs) == 2 else (None, refs[0])
    group, step = pl.program_id(0), pl.program_id(1)

    @pl.when(step == 0)
    def _init() -> None:
        out_ref[...] = jnp.zeros_like(out_ref)

    # Rows past the end of the values are unspecified; zero them, since a zero
    # one-hot weight does not cancel a NaN.
    row = jax.lax.broadcasted_iota(jnp.int32, values_ref.shape, 0)
    keep = row < num_rows - step * _BLOCK_ROWS
    if valid_ref is not None:
        # The mask comes lane-dense; a row's flag is needed along its lanes.
        flags = jnp.broadcast_to(valid_ref[...], (8, _BLOCK_ROWS))
        keep = keep & (jnp.transpose(flags)[:, :1] != 0)
    x = jnp.where(keep, values_ref[...], 0)
    high, rest, exact = x, None, None
    if x.dtype != jnp.bfloat16:
        finite = jnp.isfinite(x)
        high = jnp.where(finite, _truncate_to_bf16(x), x)
        rest = jnp.where(finite, x - high, 0.0)
        exact = jnp.max(jnp.abs(rest)) == 0
        high = high.astype(jnp.bfloat16)
    tail = pl.cdiv(num_segments, block_segments) % per_group
    for block in range(per_group):
        first = (group * per_group + block) * block_segments
        accumulate = functools.partial(
            _accumulate_block,
            ids_ref[...],
            out_ref,
            pl.ds(block * block_segments, block_segments),
            first,
            high,
            rest,
            exact,
        )
        if tail and block >= tail:
            pl.when(first < num_segments)(accumulate)
        else:
            accumulate()


def onehot_segment_sum(
    values: Any, segment_ids: Any, num_segments: int, valid: Any = None
) -> Any:
    """``zeros([num_segments, D]).at[segment_ids].add(values)`` in f32.

    ``values`` is [N, D]. Negative ids count from the end and ids outside
    ``[-num_segments, num_segments)`` are dropped, like the scatter's default
    mode. A row holding Inf or NaN reaches every segment, not just its own:
    the one-hot's zeros multiply it into every other row. With the [N] mask
    ``valid``, the values are ``where(valid, values, 0)``, read in place of a
    masked copy.
    """
    n, d = values.shape
    rows = pl.cdiv(max(n, 1), _BLOCK_ROWS) * _BLOCK_ROWS
    block_segments = min(_BLOCK_SEGMENTS, pl.cdiv(num_segments, 128) * 128)
    blocks = pl.cdiv(num_segments, block_segments)
    row_bytes = pl.cdiv(d, 128) * 128 * 4
    per_group = max(1, min(blocks, _GROUP_BYTES // (block_segments * row_bytes)))
    groups = pl.cdiv(blocks, per_group)
    per_group = pl.cdiv(blocks, groups)
    ids = segment_ids.astype(jnp.int32)
    ids = jnp.where(ids < 0, ids + num_segments, ids)
    ids = jnp.pad(ids, (0, rows - n), constant_values=-1).reshape(1, rows)
    if values.dtype != jnp.bfloat16:
        values = values.astype(jnp.float32)
    if n < _BLOCK_ROWS:
        values = jnp.pad(values, ((0, _BLOCK_ROWS - n), (0, 0)))
    group_segments = per_group * block_segments
    masks = []
    if valid is not None:
        masks = [jnp.pad(valid.astype(jnp.int32), (0, rows - n)).reshape(1, rows)]
    with jax.enable_x64(False):
        out = pl.pallas_call(
            functools.partial(
                _segment_sum_kernel,
                num_rows=n,
                num_segments=num_segments,
                block_segments=block_segments,
                per_group=per_group,
            ),
            name="onehot_segment_sum",
            out_shape=jax.ShapeDtypeStruct((groups * group_segments, d), jnp.float32),
            grid=(groups, rows // _BLOCK_ROWS),
            in_specs=[
                pl.BlockSpec((1, _BLOCK_ROWS), lambda g, r: (0, r)),
                pl.BlockSpec((_BLOCK_ROWS, d), lambda g, r: (r, 0)),
            ]
            + [pl.BlockSpec((1, _BLOCK_ROWS), lambda g, r: (0, r))] * len(masks),
            out_specs=pl.BlockSpec((group_segments, d), lambda g, r: (g, 0)),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "arbitrary")
            ),
        )(ids, values, *masks)
    return out[:num_segments]


def _segment_sums_kernel(
    *refs: Any,
    num_rows: int,
    segments: tuple[int, ...],
    block_segments: tuple[int, ...],
) -> None:
    k = len(segments)
    ids_refs, values_ref, out_refs = refs[:k], refs[k], refs[k + 1 :]
    step = pl.program_id(0)

    @pl.when(step == 0)
    def _init() -> None:
        for out_ref in out_refs:
            out_ref[...] = jnp.zeros_like(out_ref)

    row = jax.lax.broadcasted_iota(jnp.int32, values_ref.shape, 0)
    x = jnp.where(row < num_rows - step * _BLOCK_ROWS, values_ref[...], 0)
    high, rest, exact = x, None, None
    if x.dtype != jnp.bfloat16:
        high = _truncate_to_bf16(x)
        rest = x - high
        exact = jnp.max(jnp.abs(rest)) == 0
        high = high.astype(jnp.bfloat16)
    for ids_ref, out_ref, num, size in zip(
        ids_refs, out_refs, segments, block_segments
    ):
        ids = ids_ref[...]
        for block in range(pl.cdiv(num, size)):
            _accumulate_block(
                ids, out_ref, pl.ds(block * size, size), block * size, high, rest, exact
            )


def onehot_segment_sums(
    values: Any, segment_ids: Sequence[Any], num_segments: Sequence[int]
) -> list[Any]:
    """``onehot_segment_sum(values, segment_ids[k], num_segments[k])`` for each
    k, bit for bit, reading ``values`` once: the gradients of several embedding
    tables looked up at the same rows."""
    n, d = values.shape
    rows = pl.cdiv(max(n, 1), _BLOCK_ROWS) * _BLOCK_ROWS
    sizes = tuple(min(_BLOCK_SEGMENTS, pl.cdiv(s, 128) * 128) for s in num_segments)
    ids = []
    for i, num in zip(segment_ids, num_segments):
        i = i.astype(jnp.int32)
        i = jnp.where(i < 0, i + num, i)
        ids.append(jnp.pad(i, (0, rows - n), constant_values=-1).reshape(1, rows))
    if values.dtype != jnp.bfloat16:
        values = values.astype(jnp.float32)
    if n < _BLOCK_ROWS:
        values = jnp.pad(values, ((0, _BLOCK_ROWS - n), (0, 0)))
    out_rows = [pl.cdiv(s, size) * size for s, size in zip(num_segments, sizes)]
    out_bytes = sum(r * pl.cdiv(d, 128) * 128 * 4 for r in out_rows)
    with jax.enable_x64(False):
        outs = pl.pallas_call(
            functools.partial(
                _segment_sums_kernel,
                num_rows=n,
                segments=tuple(num_segments),
                block_segments=sizes,
            ),
            name="onehot_segment_sums",
            out_shape=[jax.ShapeDtypeStruct((r, d), jnp.float32) for r in out_rows],
            grid=(rows // _BLOCK_ROWS,),
            in_specs=[pl.BlockSpec((1, _BLOCK_ROWS), lambda r: (0, r))] * len(ids)
            + [pl.BlockSpec((_BLOCK_ROWS, d), lambda r: (r, 0))],
            out_specs=[pl.BlockSpec((r, d), lambda r_: (0, 0)) for r in out_rows],
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=2 * out_bytes + (32 << 20),
            ),
        )(*ids, values)
    return [out[:s] for out, s in zip(outs, num_segments)]


def _window_sum_kernel(
    first_ref: Any,
    count_ref: Any,
    ids_ref: Any,
    values_ref: Any,
    out_ref: Any,
    *,
    num_rows: int,
) -> None:
    step = pl.program_id(0)

    @pl.when(step == 0)
    def _init() -> None:
        out_ref[...] = jnp.zeros_like(out_ref)

    row = jax.lax.broadcasted_iota(jnp.int32, values_ref.shape, 0)
    x = jnp.where(row < num_rows - step * _BLOCK_ROWS, values_ref[...], 0)
    high, rest, exact = x, None, None
    if x.dtype != jnp.bfloat16:
        finite = jnp.isfinite(x)
        high = jnp.where(finite, _truncate_to_bf16(x), x)
        rest = jnp.where(finite, x - high, 0.0)
        exact = jnp.max(jnp.abs(rest)) == 0
        high = high.astype(jnp.bfloat16)
    runs = _BLOCK_ROWS // _WINDOW_ROWS
    for run in range(runs):
        rows = slice(run * _WINDOW_ROWS, (run + 1) * _WINDOW_ROWS)
        ids = ids_ref[:, rows]
        index = step * runs + run

        def window(
            w: Any, carry: Any, ids: Any = ids, rows: slice = rows, index: Any = index
        ) -> Any:
            first = pl.multiple_of(first_ref[index] + w * _WINDOW_SEGMENTS, 8)
            _accumulate_block(
                ids,
                out_ref,
                pl.ds(first, _WINDOW_SEGMENTS),
                first,
                high[rows],
                None if rest is None else rest[rows],
                exact,
            )
            return carry

        jax.lax.fori_loop(0, count_ref[index], window, 0)


def onehot_window_segment_sum(values: Any, segment_ids: Any, num_segments: int) -> Any:
    """``onehot_segment_sum`` for ids that change little from row to row, such
    as positions along sequences: each 512 rows multiply only the windows of
    520 segments that span their ids instead of every segment. The sums differ
    from ``onehot_segment_sum`` only in the f32 summation order, and when the
    windows would not do much less work, it runs instead.

    Ids outside ``[0, num_segments)``, negative ones included, are dropped, as
    by ``jax.ops.segment_sum``; unlike ``onehot_segment_sum``, negative ids do
    not count from the end. Both paths follow this."""
    n, d = values.shape
    rows = pl.cdiv(max(n, 1), _BLOCK_ROWS) * _BLOCK_ROWS
    kept = segment_ids.astype(jnp.int32)
    kept = jnp.where((kept >= 0) & (kept < num_segments), kept, num_segments)
    ids = jnp.pad(kept, (0, rows - n), constant_values=num_segments)
    ids = jnp.where(ids < num_segments, ids, -1)
    runs = ids.reshape(-1, _WINDOW_ROWS)
    low = jnp.min(jnp.where(runs < 0, num_segments, runs), axis=1) // 8 * 8
    high = jnp.max(runs, axis=1)
    count = jnp.where(high >= low, (high - low) // _WINDOW_SEGMENTS + 1, 0)
    # Per one-hot entry, the windows cost up to twice the dense kernel.
    dense = rows * pl.cdiv(num_segments, _BLOCK_SEGMENTS) * _BLOCK_SEGMENTS
    most_windows = dense // (2 * _WINDOW_ROWS * _WINDOW_SEGMENTS)
    window_values = values
    if window_values.dtype != jnp.bfloat16:
        window_values = window_values.astype(jnp.float32)
    if n < _BLOCK_ROWS:
        window_values = jnp.pad(window_values, ((0, _BLOCK_ROWS - n), (0, 0)))
    out_rows = pl.cdiv(num_segments, 8) * 8 + _WINDOW_SEGMENTS

    def windows() -> Any:
        with jax.enable_x64(False):
            out = pl.pallas_call(
                functools.partial(_window_sum_kernel, num_rows=n),
                name="onehot_window_segment_sum",
                out_shape=jax.ShapeDtypeStruct((out_rows, d), jnp.float32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=2,
                    grid=(rows // _BLOCK_ROWS,),
                    in_specs=[
                        pl.BlockSpec((1, _BLOCK_ROWS), lambda r, *_: (0, r)),
                        pl.BlockSpec((_BLOCK_ROWS, d), lambda r, *_: (r, 0)),
                    ],
                    out_specs=pl.BlockSpec((out_rows, d), lambda r, *_: (0, 0)),
                ),
                compiler_params=pltpu.CompilerParams(
                    dimension_semantics=("arbitrary",)
                ),
            )(low, count, ids.reshape(1, rows), window_values)
        return out[:num_segments]

    return jax.lax.cond(
        jnp.sum(count) <= most_windows,
        windows,
        # `kept` maps every dropped id to num_segments, which
        # `onehot_segment_sum` drops too, rather than letting a negative one
        # count from the end.
        lambda: onehot_segment_sum(values, kept, num_segments),
    )


def _onehot_gather_rows(table: Any, ids: Any) -> Any:
    num_segments, d = table.shape
    n = ids.shape[0]
    rows = pl.cdiv(max(n, 1), _BLOCK_ROWS) * _BLOCK_ROWS
    segments = pl.cdiv(num_segments, 128) * 128
    ids = ids.astype(jnp.int32)
    ids = jnp.where(ids < 0, ids + num_segments, ids)
    ids = jnp.pad(ids, (0, rows - n), constant_values=-1).reshape(1, rows)
    terms = _bf16_terms(jnp.pad(table, ((0, segments - num_segments), (0, 0))))

    def kernel(ids_ref: Any, *refs: Any) -> None:
        *term_refs, out_ref = refs
        # A one-hot row needs its id along the lanes.
        column = jnp.transpose(jnp.broadcast_to(ids_ref[...], (8, _BLOCK_ROWS)))
        segment = jax.lax.broadcasted_iota(jnp.int32, (_BLOCK_ROWS, segments), 1)
        onehot = (segment == column[:, :1]).astype(jnp.bfloat16)
        total = jnp.dot(onehot, term_refs[0][...], preferred_element_type=jnp.float32)
        for term_ref in term_refs[1:]:
            total += jnp.dot(onehot, term_ref[...], preferred_element_type=jnp.float32)
        in_range = (column[:, :1] >= 0) & (column[:, :1] < num_segments)
        out_ref[...] = jnp.where(in_range, total, jnp.float32(jnp.nan))

    with jax.enable_x64(False):
        out = pl.pallas_call(
            kernel,
            name="onehot_gather_rows",
            out_shape=jax.ShapeDtypeStruct((n, d), jnp.float32),
            grid=(rows // _BLOCK_ROWS,),
            in_specs=[pl.BlockSpec((1, _BLOCK_ROWS), lambda r: (0, r))]
            + [pl.BlockSpec((segments, d), lambda r: (0, 0))] * len(terms),
            out_specs=pl.BlockSpec((_BLOCK_ROWS, d), lambda r: (r, 0)),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(ids, *terms)
    return out.astype(table.dtype)


def onehot_gather(table: Any, ids: Any) -> Any:
    """``table[ids]`` for a [segments, D] table of at most 512 rows (1024 when D <
    128) and 1-D ids.

    Each output row equals its table row bit for bit (a -0.0 entry reads as
    +0.0). Negative ids count from the end; ids outside ``[-segments,
    segments)`` give NaN rows, as ``jnp.take``'s default fill mode does. Rows of
    128 or more values are written as they are; narrower ones transposed,
    [D, N], which keeps the stores lane-dense, and transposed back by XLA.
    """
    if table.shape[1] >= 128:
        return _onehot_gather_rows(table, ids)
    num_segments, d = table.shape
    n = ids.shape[0]
    rows = pl.cdiv(max(n, 1), _BLOCK_ROWS) * _BLOCK_ROWS
    segments = pl.cdiv(num_segments, 128) * 128
    width = pl.cdiv(d, 8) * 8
    ids = ids.astype(jnp.int32)
    ids = jnp.where(ids < 0, ids + num_segments, ids)
    ids = jnp.pad(ids, (0, rows - n), constant_values=-1).reshape(1, rows)
    terms = [
        t.T
        for t in _bf16_terms(
            jnp.pad(table, ((0, segments - num_segments), (0, width - d)))
        )
    ]

    def kernel(ids_ref: Any, *refs: Any) -> None:
        *term_refs, out_ref = refs
        segment = jax.lax.broadcasted_iota(jnp.int32, (segments, _BLOCK_ROWS), 0)
        onehot = (segment == ids_ref[...]).astype(jnp.bfloat16)
        total = jnp.dot(term_refs[0][...], onehot, preferred_element_type=jnp.float32)
        for term_ref in term_refs[1:]:
            total += jnp.dot(term_ref[...], onehot, preferred_element_type=jnp.float32)
        # An id matching no iota value leaves a zero row; jnp.take fills it, so
        # an out-of-range id stays as loud here as it is in the gather.
        in_range = (ids_ref[...] >= 0) & (ids_ref[...] < num_segments)
        out_ref[...] = jnp.where(in_range, total, jnp.float32(jnp.nan))

    with jax.enable_x64(False):
        out = pl.pallas_call(
            kernel,
            name="onehot_gather",
            out_shape=jax.ShapeDtypeStruct((width, rows), jnp.float32),
            grid=(rows // _BLOCK_ROWS,),
            in_specs=[pl.BlockSpec((1, _BLOCK_ROWS), lambda r: (0, r))]
            + [pl.BlockSpec((width, segments), lambda r: (0, 0))] * len(terms),
            out_specs=pl.BlockSpec((width, _BLOCK_ROWS), lambda r: (0, r)),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(ids, *terms)
    return out.T[:n, :d].astype(table.dtype)
