# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Per-head RMSNorm ([rows, H, D] input, [H, D] weight) as single-pass Pallas
kernels for head widths that are not a multiple of 128.

The kernels take x as [rows, H * D]: the H heads of a row side by side in the
lanes, which is the [rows, H, D] input's row-major order (a Linear's output
viewed as heads). The block is lane-dense whatever D is (32 x 192 = 6144
lanes, 4 x 32 = 128).

Per-head sums, two ways:
- D divides 128 (heads never straddle a 128-lane column): a column times the
  block-diagonal 0/1 "same head" matrix on the MXU gives every lane its head's
  sum. Operands are split into bf16 parts, each pass exact against a 0/1
  matrix with f32 accumulation: two parts hold a bf16 value's square exactly,
  three move any f32 value. rstd is stored as [Hp, rows] (Hp = H rounded up to
  8), lane-dense on rows.
- Otherwise: a head's 128-lane columns, masked where shared with a neighbour,
  summed then reduced across lanes once. rstd is stored as an [rows, H] block.

The backward writes each step's [8, H * D] f32 weight-gradient partial; their
sum in ``rmsnorm_backward`` runs in a fixed order, so dweight is
deterministic.
"""

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_LANES = 128
_BLOCK_ELEMS = 1 << 21
_MAX_COLUMNS = 128
_MIN_HEAD_DIM = 16
_VMEM_LIMIT = 56 << 20

# A column: lanes [lo, hi) of a row, and its heads as (head, a, b), the head's
# lanes [a, b) relative to lo.
_Column = tuple[int, int, tuple[tuple[int, int, int], ...]]


def supported(heads: int, d: int, dtype: Any) -> bool:
    return (
        dtype in (jnp.float32, jnp.bfloat16)
        and d % _LANES != 0
        and d >= _MIN_HEAD_DIM
        and heads <= _LANES
        and pl.cdiv(heads * d, _LANES) <= _MAX_COLUMNS
    )


def _mxu(d: int) -> bool:
    return _LANES % d == 0


def _columns(heads: int, d: int) -> list[_Column]:
    width = heads * d
    cols = []
    for lo in range(0, width, _LANES):
        hi = min(lo + _LANES, width)
        segs = tuple(
            (h, max(h * d, lo) - lo, min((h + 1) * d, hi) - lo)
            for h in range(lo // d, (hi - 1) // d + 1)
        )
        cols.append((lo, hi, segs))
    return cols


def _pow2_at_most(v: int) -> int:
    return 1 << (max(v, 1).bit_length() - 1)


def _rows(heads: int, d: int, dtype: Any, rows: int) -> int:
    """Rows per grid step: a multiple of 128 when rstd is stored [Hp, rows]."""
    lanes = pl.cdiv(heads * d, _LANES) * _LANES
    unit = _LANES if _mxu(d) else 8
    # f32 blocks at 2M elements overflow VMEM in the SiLU backward.
    elems = _BLOCK_ELEMS if jnp.dtype(dtype).itemsize == 2 else _BLOCK_ELEMS // 2
    n = max(unit, min(8192, _pow2_at_most(elems // lanes)))
    return min(n, pl.cdiv(rows, unit) * unit)


def _iota2(shape: tuple[int, int]) -> tuple[Any, Any]:
    return (
        jax.lax.broadcasted_iota(jnp.int32, shape, 0),
        jax.lax.broadcasted_iota(jnp.int32, shape, 1),
    )


def _mm(a: Any, b: Any, parts: int) -> Any:
    """a (f32) @ b (0/1) as ``parts`` bf16 passes with f32 accumulation."""
    b = b.astype(jnp.bfloat16)
    out = None
    for i in range(parts):
        p = a.astype(jnp.bfloat16)
        term = jnp.dot(p, b, preferred_element_type=jnp.float32)
        out = term if out is None else out + term
        if i + 1 < parts:
            a = a - p.astype(jnp.float32)
    return out


def _same_head(w: int, d: int) -> Any:
    i, j = _iota2((w, w))
    return i // d == j // d


def _first_lane_to_head(c: int, w: int, d: int) -> Any:
    """[w, 128]: each head's first lane in column c to lane h."""
    lane, slot = _iota2((w, _LANES))
    return (lane % d == 0) & (c * (_LANES // d) + lane // d == slot)


def _head_to_lanes(c: int, w: int, d: int) -> Any:
    """[128, w]: lane h to every lane of head h in column c."""
    slot, lane = _iota2((_LANES, w))
    return c * (_LANES // d) + lane // d == slot


def _head_sums(vals: list[Any], cols: list[_Column], heads: int, d: int) -> list[Any]:
    """Per head, the [m, 1] sum of ``vals`` (one [m, w] array per column)
    over its lanes."""
    sums: list[Any] = [None] * heads
    acc: dict[int, Any] = {}
    for v, (lo, hi, segs) in zip(vals, cols):
        lane = jax.lax.broadcasted_iota(jnp.int32, v.shape, 1)
        for h, a, b in segs:
            piece = v
            if a > 0 or b < hi - lo:
                piece = jnp.where((lane >= a) & (lane < b), v, 0.0)
            if hi - lo < _LANES:
                piece = jnp.sum(piece, axis=1, keepdims=True)
            prev = acc.get(h)
            if prev is None:
                acc[h] = piece
            elif prev.shape == piece.shape:
                acc[h] = prev + piece
            else:
                acc[h] = jnp.sum(prev, axis=1, keepdims=True) + jnp.sum(
                    piece, axis=1, keepdims=True
                )
            if lo + b == (h + 1) * d:
                total = acc.pop(h)
                if total.shape[1] != 1:
                    total = jnp.sum(total, axis=1, keepdims=True)
                sums[h] = total
    return sums


def _spread(per_head: list[Any], segs: tuple[tuple[int, int, int], ...], w: int) -> Any:
    """[m, w] holding each head's [m, 1] value on that head's lanes."""
    out = per_head[segs[-1][0]]
    if len(segs) == 1:
        return out
    lane = jax.lax.broadcasted_iota(jnp.int32, (out.shape[0], w), 1)
    out = jnp.broadcast_to(out, lane.shape)
    for h, _, b in reversed(segs[:-1]):
        out = jnp.where(lane < b, per_head[h], out)
    return out


def _gather_heads(per_head: list[Any], m: int, heads: int) -> Any:
    lane = jax.lax.broadcasted_iota(jnp.int32, (m, heads), 1)
    out = jnp.broadcast_to(per_head[heads - 1], (m, heads))
    for h in range(heads - 1):
        out = jnp.where(lane == h, per_head[h], out)
    return out


def _fwd_kernel(
    x_ref: Any,
    w_ref: Any,
    y_ref: Any,
    rstd_ref: Any,
    *,
    heads: int,
    d: int,
    eps: float,
    silu: bool,
) -> None:
    n = x_ref.shape[0]
    cols = _columns(heads, d)

    def finish(lo: int, hi: int, x: Any, r: Any) -> None:
        y = x * r * w_ref[:, lo:hi]
        if silu:
            y = y * jax.nn.sigmoid(y)
        y_ref[:, lo:hi] = y.astype(y_ref.dtype)

    def mxu_body() -> None:
        stored = None
        for c, (lo, hi, _) in enumerate(cols):
            x = x_ref[:, lo:hi].astype(jnp.float32)
            r = jax.lax.rsqrt(_mm(x * x, _same_head(hi - lo, d), 2) * (1.0 / d) + eps)
            finish(lo, hi, x, r)
            part = _mm(r, _first_lane_to_head(c, hi - lo, d), 3)
            stored = part if stored is None else stored + part
        assert stored is not None
        rstd_ref[...] = stored.T[: rstd_ref.shape[0], :]

    def vpu_body() -> None:
        xs = [x_ref[:, lo:hi].astype(jnp.float32) for lo, hi, _ in cols]
        r = [
            jax.lax.rsqrt(s * (1.0 / d) + eps)
            for s in _head_sums([x * x for x in xs], cols, heads, d)
        ]
        for x, (lo, hi, segs) in zip(xs, cols):
            finish(lo, hi, x, _spread(r, segs, hi - lo))
        rstd_ref[...] = _gather_heads(r, n, heads)

    (mxu_body if _mxu(d) else vpu_body)()


def _specs(rows: int, heads: int, d: int, dtype: Any) -> tuple[Any, ...]:
    n = _rows(heads, d, dtype, rows)
    steps = pl.cdiv(rows, n)
    block = pl.BlockSpec((n, heads * d), lambda i: (i, 0))
    if _mxu(d):
        hp = pl.cdiv(heads, 8) * 8
        stat = pl.BlockSpec((hp, n), lambda i: (0, i))
        stat_shape = jax.ShapeDtypeStruct((hp, rows), jnp.float32)
    else:
        stat = pl.BlockSpec((n, heads), lambda i: (i, 0))
        stat_shape = jax.ShapeDtypeStruct((rows, heads), jnp.float32)
    weight = pl.BlockSpec((1, heads * d), lambda i: (0, 0))
    return n, steps, block, stat, stat_shape, weight


def _params() -> Any:
    return pltpu.CompilerParams(
        dimension_semantics=("parallel",), vmem_limit_bytes=_VMEM_LIMIT
    )


def rmsnorm_fwd(
    x: Any, weight: Any, eps: float, silu: bool, interpret: bool = False
) -> tuple[Any, Any]:
    """(y, rstd) for x [rows, H * D] and weight [H, D]; rstd is [rows, H]."""
    rows, width = x.shape
    heads, d = weight.shape
    n, steps, block, stat, stat_shape, wspec = _specs(rows, heads, d, x.dtype)
    with jax.enable_x64(False):
        y, rstd = pl.pallas_call(
            functools.partial(_fwd_kernel, heads=heads, d=d, eps=eps, silu=silu),
            name="batched_rmsnorm_fwd",
            out_shape=(jax.ShapeDtypeStruct((rows, width), x.dtype), stat_shape),
            grid=(steps,),
            in_specs=[block, wspec],
            out_specs=(block, stat),
            compiler_params=_params(),
            interpret=interpret,
        )(x, weight.astype(jnp.float32).reshape(1, width))
    return y, (rstd[:heads].T if _mxu(d) else rstd)


def _bwd_kernel(
    grad_ref: Any,
    x_ref: Any,
    rstd_ref: Any,
    w_ref: Any,
    dx_ref: Any,
    dw_ref: Any,
    *,
    heads: int,
    d: int,
    silu: bool,
    rows: int,
) -> None:
    n = x_ref.shape[0]
    cols = _columns(heads, d)
    first_row = pl.program_id(0) * n
    dw_ref[...] = jnp.zeros(dw_ref.shape, jnp.float32)

    def load(lo: int, hi: int, rr: Any) -> tuple[Any, Any, Any]:
        xhat = x_ref[:, lo:hi].astype(jnp.float32) * rr
        w = w_ref[:, lo:hi]
        dy = grad_ref[:, lo:hi].astype(jnp.float32)
        if silu:
            pre = xhat * w
            sig = jax.nn.sigmoid(pre)
            dy = dy * (sig + pre * sig * (1.0 - sig))
        return xhat, dy, dy * w

    def finish(lo: int, hi: int, rr: Any, saved: Any, c1: Any) -> None:
        xhat, dy, wdy = saved
        dx_ref[:, lo:hi] = ((wdy - xhat * c1) * rr).astype(dx_ref.dtype)
        part = dy * xhat
        if rows % n:
            row = first_row + jax.lax.broadcasted_iota(jnp.int32, part.shape, 0)
            part = jnp.where(row < rows, part, 0.0)
        dw_ref[0, :, lo:hi] += jnp.sum(part.reshape(n // 8, 8, hi - lo), axis=0)

    def mxu_body() -> None:
        stored = rstd_ref[...]
        pad = jnp.zeros((_LANES - stored.shape[0], n), jnp.float32)
        src = jnp.concatenate([stored, pad], axis=0).T
        for c, (lo, hi, _) in enumerate(cols):
            rr = _mm(src, _head_to_lanes(c, hi - lo, d), 3)
            saved = load(lo, hi, rr)
            c1 = _mm(saved[0] * saved[2], _same_head(hi - lo, d), 2) * (1.0 / d)
            finish(lo, hi, rr, saved, c1)

    def vpu_body() -> None:
        stored = rstd_ref[...]
        r = [stored[:, h : h + 1] for h in range(heads)]
        rrs = [_spread(r, segs, hi - lo) for lo, hi, segs in cols]
        saved = [load(lo, hi, rr) for (lo, hi, _), rr in zip(cols, rrs)]
        c1 = _head_sums([s[0] * s[2] for s in saved], cols, heads, d)
        c1 = [v * (1.0 / d) for v in c1]
        for (lo, hi, segs), rr, s in zip(cols, rrs, saved):
            finish(lo, hi, rr, s, _spread(c1, segs, hi - lo))

    (mxu_body if _mxu(d) else vpu_body)()


def rmsnorm_backward(
    grad: Any,
    x: Any,
    weight: Any,
    rstd: Any,
    silu: bool,
    interpret: bool = False,
) -> tuple[Any, Any]:
    """(dx, dweight) for ``rmsnorm_fwd``; dweight is the f32 [H, D] sum over
    rows."""
    rows, width = x.shape
    heads, d = weight.shape
    n, steps, block, stat, _, wspec = _specs(rows, heads, d, x.dtype)
    if _mxu(d):
        rstd = jnp.pad(rstd.T, ((0, pl.cdiv(heads, 8) * 8 - heads), (0, 0)))
    with jax.enable_x64(False):
        dx, partial = pl.pallas_call(
            functools.partial(_bwd_kernel, heads=heads, d=d, silu=silu, rows=rows),
            name="batched_rmsnorm_backward",
            out_shape=(
                jax.ShapeDtypeStruct((rows, width), x.dtype),
                jax.ShapeDtypeStruct((steps, 8, width), jnp.float32),
            ),
            grid=(steps,),
            in_specs=[block, block, stat, wspec],
            out_specs=(block, pl.BlockSpec((1, 8, width), lambda i: (i, 0, 0))),
            compiler_params=_params(),
            interpret=interpret,
        )(grad, x, rstd, weight.astype(jnp.float32).reshape(1, width))
    return dx, jnp.sum(partial, axis=(0, 1)).reshape(heads, d)
