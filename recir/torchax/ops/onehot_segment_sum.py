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
from typing import Any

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


def onehot_segment_sum_enabled(num_segments: int) -> bool:
    """``RECIR_ONEHOT_SEGMENT_SUM=1``: embedding, packed-position and packed
    bias gradients of tables up to 4096 rows use ``onehot_segment_sum``."""
    value = os.environ.get("RECIR_ONEHOT_SEGMENT_SUM", "0")
    if value not in ("0", "1"):
        raise ValueError(f"Invalid RECIR_ONEHOT_SEGMENT_SUM: {value!r}")
    return value == "1" and 0 < num_segments <= _MAX_SEGMENTS


def onehot_gather_enabled(num_segments: int) -> bool:
    """``RECIR_ONEHOT_GATHER=1``: embedding lookups into tables up to 512 rows
    use ``onehot_gather``."""
    value = os.environ.get("RECIR_ONEHOT_GATHER", "0")
    if value not in ("0", "1"):
        raise ValueError(f"Invalid RECIR_ONEHOT_GATHER: {value!r}")
    return value == "1" and 0 < num_segments <= _MAX_GATHER_SEGMENTS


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
    ids_ref: Any, out_ref: Any, part: Any, first: Any, high: Any, rest: Any, exact: Any
) -> None:
    segment = jax.lax.broadcasted_iota(jnp.int32, (part.size, _BLOCK_ROWS), 0)
    onehot = (segment + first == ids_ref[...]).astype(jnp.bfloat16)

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
    out_ref: Any,
    *,
    num_rows: int,
    num_segments: int,
    block_segments: int,
    per_group: int,
) -> None:
    group, step = pl.program_id(0), pl.program_id(1)

    @pl.when(step == 0)
    def _init() -> None:
        out_ref[...] = jnp.zeros_like(out_ref)

    # Rows past the end of the values are unspecified; zero them, since a zero
    # one-hot weight does not cancel a NaN.
    row = jax.lax.broadcasted_iota(jnp.int32, values_ref.shape, 0)
    x = jnp.where(row < num_rows - step * _BLOCK_ROWS, values_ref[...], 0)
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
            ids_ref,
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


def onehot_segment_sum(values: Any, segment_ids: Any, num_segments: int) -> Any:
    """``zeros([num_segments, D]).at[segment_ids].add(values)`` in f32.

    ``values`` is [N, D]. Negative ids count from the end and ids outside
    ``[-num_segments, num_segments)`` are dropped, like the scatter's default
    mode. A row holding Inf or NaN reaches every segment, not just its own:
    the one-hot's zeros multiply it into every other row.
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
            ],
            out_specs=pl.BlockSpec((group_segments, d), lambda g, r: (g, 0)),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "arbitrary")
            ),
        )(ids, values)
    return out[:num_segments]


def onehot_gather(table: Any, ids: Any) -> Any:
    """``table[ids]`` for a [segments, D] table of at most 512 rows and 1-D ids.

    Each output row equals its table row bit for bit (a -0.0 entry reads as
    +0.0). Negative ids count from the end; ids outside ``[-segments,
    segments)`` give NaN rows, as ``jnp.take``'s default fill mode does. The
    kernel writes the rows transposed, [D, N], so that it reads the ids
    lane-dense.
    """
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
