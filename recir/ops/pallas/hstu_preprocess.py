# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Fused HSTU input preprocessing: ``layer_norm(x) @ weight + bias`` in pieces.

Hammer's PyTorch ``hstu_compute_uqvk`` normalizes the layer input and projects
it to u, v, q and k with one addmm. XLA runs the layer norm as three passes over
``x`` and the projection as one matmul per piece; its backward is a matmul fusion
that also forms the layer-norm row sums, an elementwise pass, one column sum per
bias piece and one weight-gradient matmul per piece.

The forward normalizes each row tile in VMEM and projects it to every piece. The
backward forms the normalized input's gradient in VMEM, applies the layer-norm
backward to it (plus an optional residual gradient), and accumulates the bias,
weight and layer-norm parameter gradients, recomputing the normalization from
``x``. Gradients of the parameters are f32 sums over the rows of the call.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from recir.ops.pallas.hstu_postproc import _in_32bit_index_mode, _statistics

_LANES = 128
_VMEM_LIMIT_BYTES = 64 * 1024 * 1024


def _offsets(widths: Sequence[int]) -> list[int]:
    offsets = [0]
    for w in widths:
        offsets.append(offsets[-1] + w)
    return offsets


def _fwd_kernel(
    x_ref: Any,
    lw_ref: Any,
    lb_ref: Any,
    w_ref: Any,
    b_ref: Any,
    *out_refs: Any,
    eps: float,
    chunks: int,
    offsets: Sequence[int],
) -> None:
    rows = x_ref.shape[0]
    sub = rows // chunks
    lw = lw_ref[...].astype(jnp.float32)
    lb = lb_ref[...].astype(jnp.float32)
    # bf16(f32(a) + f32(b)) of two bf16 numbers is their exact sum rounded once
    # to bf16 (f32 keeps 24 >= 2 * 8 + 2 bits, so the intermediate rounding is
    # innocuous), which is what the VPU's bf16 add computes: one add on the
    # packed product instead of widening it and the bias, adding and narrowing.
    bf16_sum = all(r.dtype == jnp.bfloat16 for r in (*out_refs, b_ref))
    for c in range(chunks):
        part = slice(c * sub, (c + 1) * sub)
        centered, rstd = _statistics(x_ref[part, :].astype(jnp.float32), eps)
        normed = (centered * rstd * lw + lb).astype(x_ref.dtype)
        for i, out_ref in enumerate(out_refs):
            cols = slice(offsets[i], offsets[i + 1])
            product = jnp.dot(
                normed, w_ref[:, cols], preferred_element_type=jnp.float32
            )
            # Rounded before the bias is added, as XLA's addmm does.
            rounded = product.astype(out_ref.dtype)
            if bf16_sum:
                out_ref[part, :] = rounded + b_ref[:, cols]
            else:
                out_ref[part, :] = (
                    rounded.astype(jnp.float32) + b_ref[:, cols].astype(jnp.float32)
                ).astype(out_ref.dtype)


def _bwd_kernel(
    *refs: Any,
    eps: float,
    chunks: int,
    offsets: Sequence[int],
    total_rows: int,
    residual: bool,
) -> None:
    pieces = len(offsets) - 1
    grad_refs = refs[:pieces]
    x_ref, *rest = refs[pieces:]
    res_ref = rest.pop(0) if residual else None
    lw_ref, lb_ref, wt_ref = rest[:3]
    dx_ref, dlw_ref, dlb_ref, db_ref, dw_ref = rest[3:8]
    dlw_acc, dlb_acc, db_acc, dw_acc = rest[8:]
    rows, dim = x_ref.shape
    step = pl.program_id(0)

    @pl.when(step == 0)
    def _init() -> None:
        dlw_acc[...] = jnp.zeros_like(dlw_acc)
        dlb_acc[...] = jnp.zeros_like(dlb_acc)
        db_acc[...] = jnp.zeros_like(db_acc)
        dw_acc[...] = jnp.zeros_like(dw_acc)

    # Rows past the end of the last tile are unspecified: zeroed, they add
    # nothing to the weight and bias sums.
    @pl.when((step + 1) * rows > total_rows)
    def _zero_tail() -> None:
        past = jax.lax.broadcasted_iota(jnp.int32, (rows, 1), 0) >= (
            total_rows - step * rows
        )
        for ref in (*grad_refs, x_ref):
            ref[...] = jnp.where(past, jnp.zeros((), ref.dtype), ref[...])

    lw = lw_ref[...].astype(jnp.float32)
    lb = lb_ref[...].astype(jnp.float32)
    sub = rows // chunks
    # The normalization of every chunk first: it needs none of the matmuls, and
    # issued ahead of the chunk loop it packs around the first chunk's
    # input-gradient matmuls (0.5% at RankFM's shapes).
    stats = []
    for c in range(chunks):
        part = slice(c * sub, (c + 1) * sub)
        centered, rstd = _statistics(x_ref[part, :].astype(jnp.float32), eps)
        xhat = centered * rstd
        # The weight gradient contracts over rows: one transpose of the
        # normalized chunk serves every piece.
        stats.append((rstd, xhat, (xhat * lw + lb).astype(x_ref.dtype).T))
    for c in range(chunks):
        part = slice(c * sub, (c + 1) * sub)
        grads = [r[part, :] for r in grad_refs]
        g = jnp.zeros((sub, dim), jnp.float32)
        for i, grad in enumerate(grads):
            g += jnp.dot(
                grad,
                wt_ref[offsets[i] : offsets[i + 1], :],
                preferred_element_type=jnp.float32,
            )
        rstd, xhat, normed_t = stats[c]
        a = g * lw
        sum_a = jnp.sum(a, axis=-1, keepdims=True)
        sum_ax = jnp.sum(a * xhat, axis=-1, keepdims=True)
        dx = (rstd * (1.0 / dim)) * ((a * dim - sum_a) - xhat * sum_ax)
        if res_ref is not None:
            dx = dx + res_ref[part, :].astype(jnp.float32)
        dx_ref[part, :] = dx.astype(dx_ref.dtype)
        dlw_acc[...] += jnp.sum(g * xhat, axis=0, keepdims=True)
        dlb_acc[...] += jnp.sum(g, axis=0, keepdims=True)
        for i, grad in enumerate(grads):
            cols = slice(offsets[i], offsets[i + 1])
            db_acc[:, cols] += jnp.sum(grad.astype(jnp.float32), axis=0, keepdims=True)
            dw_acc[:, cols] += jnp.dot(
                normed_t, grad, preferred_element_type=jnp.float32
            )

    @pl.when(step == pl.num_programs(0) - 1)
    def _finish() -> None:
        dlw_ref[...] = dlw_acc[...]
        dlb_ref[...] = dlb_acc[...]
        db_ref[...] = db_acc[...]
        dw_ref[...] = dw_acc[...]


def _check(x: Any, weight: Any, widths: Sequence[int], rows: int, chunks: int) -> None:
    n, dim = x.shape
    if (
        dim % _LANES
        or weight.shape != (dim, sum(widths))
        or any(w % _LANES for w in widths)
        or rows % (8 * chunks)
    ):
        raise ValueError(
            f"unsupported shapes x={x.shape} weight={weight.shape} widths={widths} "
            f"rows={rows} chunks={chunks}"
        )


def _row_spec(rows: int, width: int) -> Any:
    return pl.BlockSpec((rows, width), lambda i: (i, 0))


def _const_spec(shape: tuple[int, int]) -> Any:
    return pl.BlockSpec(shape, lambda i: (0, 0))


def _params(semantics: pltpu.GridDimensionSemantics) -> Any:
    return pltpu.CompilerParams(
        dimension_semantics=(semantics,), vmem_limit_bytes=_VMEM_LIMIT_BYTES
    )


@_in_32bit_index_mode
def hstu_preprocess_fwd(
    x: Any,
    ln_weight: Any,
    ln_bias: Any,
    weight: Any,
    bias: Any,
    *,
    eps: float,
    widths: Sequence[int],
    rows: int = 4096,
    chunks: int = 8,
    interpret: bool = False,
) -> list[Any]:
    """The pieces of ``layer_norm(x) @ weight + bias``, ``x`` [n, dim], ``weight``
    [dim, sum(widths)], in ``x``'s dtype.

    Rows are independent here, so the tile only sets the step count: 4096-row
    tiles of 512-row chunks halve the per-step ramp and drain of 2048-row ones
    (6% at RankFM's shapes) and give the same bits."""
    _check(x, weight, widths, rows, chunks)
    n, dim = x.shape
    total = sum(widths)
    kernel = functools.partial(
        _fwd_kernel, eps=eps, chunks=chunks, offsets=_offsets(widths)
    )
    return pl.pallas_call(
        kernel,
        name="hstu_preprocess_fwd",
        out_shape=[jax.ShapeDtypeStruct((n, w), x.dtype) for w in widths],
        grid=(pl.cdiv(n, rows),),
        in_specs=[
            _row_spec(rows, dim),
            _const_spec((1, dim)),
            _const_spec((1, dim)),
            _const_spec((dim, total)),
            _const_spec((1, total)),
        ],
        out_specs=[_row_spec(rows, w) for w in widths],
        compiler_params=_params(pltpu.PARALLEL),
        interpret=interpret,
    )(
        x,
        ln_weight.reshape(1, dim),
        ln_bias.reshape(1, dim),
        weight.astype(x.dtype),
        bias.reshape(1, total),
    )


@_in_32bit_index_mode
def hstu_preprocess_bwd(
    grads: Sequence[Any],
    x: Any,
    ln_weight: Any,
    ln_bias: Any,
    weight: Any,
    residual: Any = None,
    *,
    eps: float,
    rows: int = 1024,
    chunks: int = 2,
    interpret: bool = False,
) -> tuple[Any, Any, Any, Any, Any]:
    """``(dx, dln_weight, dln_bias, dweight, dbias)`` for the gradients of the
    pieces; ``dx`` also holds ``residual`` when it is given."""
    widths = [g.shape[1] for g in grads]
    _check(x, weight, widths, rows, chunks)
    n, dim = x.shape
    total = sum(widths)
    kernel = functools.partial(
        _bwd_kernel,
        eps=eps,
        chunks=chunks,
        offsets=_offsets(widths),
        total_rows=n,
        residual=residual is not None,
    )
    in_specs = [_row_spec(rows, w) for w in widths] + [_row_spec(rows, dim)]
    operands = [*grads, x]
    if residual is not None:
        in_specs.append(_row_spec(rows, dim))
        operands.append(residual)
    dx, dlw, dlb, db, dw = pl.pallas_call(
        kernel,
        name="hstu_preprocess_bwd",
        out_shape=(
            jax.ShapeDtypeStruct((n, dim), x.dtype),
            jax.ShapeDtypeStruct((1, dim), jnp.float32),
            jax.ShapeDtypeStruct((1, dim), jnp.float32),
            jax.ShapeDtypeStruct((1, total), jnp.float32),
            jax.ShapeDtypeStruct((dim, total), jnp.float32),
        ),
        grid=(pl.cdiv(n, rows),),
        in_specs=in_specs
        + [_const_spec((1, dim)), _const_spec((1, dim)), _const_spec((total, dim))],
        out_specs=[
            _row_spec(rows, dim),
            _const_spec((1, dim)),
            _const_spec((1, dim)),
            _const_spec((1, total)),
            _const_spec((dim, total)),
        ],
        scratch_shapes=[
            pltpu.VMEM((1, dim), jnp.float32),
            pltpu.VMEM((1, dim), jnp.float32),
            pltpu.VMEM((1, total), jnp.float32),
            pltpu.VMEM((dim, total), jnp.float32),
        ],
        compiler_params=_params(pltpu.ARBITRARY),
        interpret=interpret,
    )(
        *operands,
        ln_weight.reshape(1, dim),
        ln_bias.reshape(1, dim),
        weight.astype(x.dtype).T,
    )
    return dx, dlw.reshape(dim), dlb.reshape(dim), dw, db.reshape(total)


def hstu_preprocess_reference(
    x: Any,
    ln_weight: Any,
    ln_bias: Any,
    weight: Any,
    bias: Any,
    *,
    eps: float,
    widths: Sequence[int],
) -> list[Any]:
    """The forward in plain JAX, in f32, cast to ``x``'s dtype per piece."""
    xf = x.astype(jnp.float32)
    mean = jnp.mean(xf, axis=1, keepdims=True)
    var = jnp.var(xf, axis=1, keepdims=True)
    normed = (xf - mean) * jax.lax.rsqrt(var + eps) * ln_weight.astype(
        jnp.float32
    ) + ln_bias.astype(jnp.float32)
    y = normed @ weight.astype(jnp.float32) + bias.astype(jnp.float32)
    offsets = _offsets(widths)
    return [
        y[:, offsets[i] : offsets[i + 1]].astype(x.dtype) for i in range(len(widths))
    ]
