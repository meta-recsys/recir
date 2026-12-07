# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Layer norm over each sample's [rows, cols] weight matrix, as a whole.

A per-sample weight of 896 x 512 floats fits in VMEM, so one grid step reads a
sample once and makes every pass over it there: the mean, the variance and the
normalized output forward; the two sums and the input gradient backward, with
the norm's own gradients summed over the samples in VMEM. XLA reads the input
three times forward and twice backward, and copies it to and from the 8-row
padding its relayout needs.
"""

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# A sample's statistic, broadcast over one f32 tile.
_STAT = (8, 128)
# Samples per forward grid step: their passes interleave, and the step moves
# enough data to keep the copies going (0.72 vs 1.22 ms for 769 x 896 x 512).
_FORWARD_SAMPLES = 4
# Samples per backward grid step. The norm weight and bias gradients sum the
# samples in steps of this many, so it fixes their summation order.
_BACKWARD_SAMPLES = 2


def _chunk_rows(rows: int) -> int:
    return next(chunk for chunk in (64, 32, 16, 8) if rows % chunk == 0)


def _fold(values: Any) -> Any:
    return jnp.sum(values.reshape(-1, 8, values.shape[-1]), axis=0)


def _chunks(rows: int) -> tuple[int, Any]:
    chunk = _chunk_rows(rows)

    def at(index: Any) -> Any:
        return pl.ds(pl.multiple_of(index * chunk, chunk), chunk)

    return rows // chunk, at


def _norm_kernel(
    x_ref: Any,
    weight_ref: Any,
    bias_ref: Any,
    out_ref: Any,
    mean_ref: Any,
    rstd_ref: Any,
    *,
    eps: float,
) -> None:
    rows, cols = weight_ref.shape
    count, at = _chunks(rows)
    samples = range(x_ref.shape[0])

    def totals(term: Any) -> list[Any]:
        partial = jax.lax.fori_loop(
            0,
            count,
            lambda index, acc: tuple(
                a + _fold(term(j, at(index))) for j, a in zip(samples, acc)
            ),
            tuple(jnp.zeros((8, cols), jnp.float32) for _ in samples),
            unroll=True,
        )
        return [jnp.sum(p) for p in partial]

    means = [t / (rows * cols) for t in totals(lambda j, r: x_ref[j, r, :])]
    variances = totals(lambda j, r: jnp.square(x_ref[j, r, :] - means[j]))
    rstds = [jax.lax.rsqrt(v / (rows * cols) + eps) for v in variances]

    def normalize(index: Any, carry: Any) -> Any:
        r = at(index)
        for j in samples:
            out = (x_ref[j, r, :] - means[j]) * rstds[j] * weight_ref[r, :]
            out_ref[j, r, :] = (out + bias_ref[r, :]).astype(out_ref.dtype)
        return carry

    jax.lax.fori_loop(0, count, normalize, 0, unroll=True)
    for j in samples:
        mean_ref[j] = jnp.full(mean_ref.shape[1:], means[j], jnp.float32)
        rstd_ref[j] = jnp.full(rstd_ref.shape[1:], rstds[j], jnp.float32)


def weight_norm(
    x: Any, weight: Any, bias: Any, samples: int, eps: float, dtype: Any
) -> tuple[Any, Any, Any]:
    """``layer_norm(x[:samples], weight.shape, weight, bias, eps)`` as ``dtype``,
    with each sample's mean and reciprocal standard deviation. ``x`` is f32
    [padded, rows, cols], rows a multiple of 8 and cols of 128."""
    _, rows, cols = x.shape
    sample = pl.BlockSpec((_FORWARD_SAMPLES, rows, cols), lambda i: (i, 0, 0))
    whole = pl.BlockSpec((rows, cols), lambda i: (0, 0))
    stat = pl.BlockSpec((_FORWARD_SAMPLES, *_STAT), lambda i: (i, 0, 0))
    with jax.enable_x64(False):
        out, mean, rstd = pl.pallas_call(
            functools.partial(_norm_kernel, eps=eps),
            name="weight_norm",
            out_shape=(
                jax.ShapeDtypeStruct((samples, rows, cols), dtype),
                jax.ShapeDtypeStruct((samples, *_STAT), jnp.float32),
                jax.ShapeDtypeStruct((samples, *_STAT), jnp.float32),
            ),
            grid=(pl.cdiv(samples, _FORWARD_SAMPLES),),
            in_specs=[sample, whole, whole],
            out_specs=(sample, stat, stat),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(x, weight, bias)
    return out, mean[:, 0, 0], rstd[:, 0, 0]


def _norm_backward_kernel(
    mean_ref: Any,
    rstd_ref: Any,
    *refs: Any,
    samples: int,
) -> None:
    grad_refs = refs[:_BACKWARD_SAMPLES]
    x_refs = refs[_BACKWARD_SAMPLES : 2 * _BACKWARD_SAMPLES]
    weight_ref, dx_ref, dweight_hbm, dbias_hbm, dsum_hbm = refs[
        2 * _BACKWARD_SAMPLES : 2 * _BACKWARD_SAMPLES + 5
    ]
    dweight_ref, dbias_ref, dsum_ref, sem = refs[2 * _BACKWARD_SAMPLES + 5 :]
    step = pl.program_id(0)
    rows, cols = weight_ref.shape
    n = rows * cols
    count, at = _chunks(rows)
    sums = (dweight_ref, dbias_ref, dsum_ref)

    @pl.when(step == 0)
    def _zero() -> None:
        for ref in sums:
            ref[...] = jnp.zeros_like(ref)

    terms = []
    for j, (grad_ref, x_ref) in enumerate(zip(grad_refs, x_refs)):
        sample = step * _BACKWARD_SAMPLES + j
        stat = jnp.minimum(sample, samples - 1)
        mean, rstd = mean_ref[stat], rstd_ref[stat]

        def parts(
            r: Any,
            grad_ref: Any = grad_ref,
            x_ref: Any = x_ref,
            valid: Any = sample < samples,
            mean: Any = mean,
            rstd: Any = rstd,
        ) -> tuple[Any, Any, Any]:
            grad = jnp.where(valid, grad_ref[0, r, :], 0).astype(jnp.float32)
            xhat = (x_ref[0, r, :] - mean) * rstd
            return grad, xhat, grad * weight_ref[r, :]

        def accumulate(index: Any, acc: Any, parts: Any = parts) -> Any:
            _, xhat, g = parts(at(index))
            return acc[0] + _fold(g), acc[1] + _fold(g * xhat)

        zero = jnp.zeros((8, cols), jnp.float32)
        g_sum, gx_sum = jax.lax.fori_loop(0, count, accumulate, (zero, zero))
        terms.append((parts, rstd, jnp.sum(g_sum), jnp.sum(gx_sum)))

    def backward(index: Any, carry: Any) -> Any:
        r = at(index)
        totals = [0.0, 0.0, 0.0]
        for j, (parts, rstd, g_sum, gx_sum) in enumerate(terms):
            grad, xhat, g = parts(r)
            dx = (rstd / n) * (g * n - g_sum - xhat * gx_sum)
            dx_ref[j, r, :] = dx.astype(dx_ref.dtype)
            for k, value in enumerate((grad * xhat, grad, dx)):
                totals[k] = totals[k] + value
        for ref, value in zip(sums, totals):
            ref[r, :] += value
        return carry

    jax.lax.fori_loop(0, count, backward, 0)

    @pl.when(step == pl.num_programs(0) - 1)
    def _store() -> None:
        outputs = (dweight_hbm, dbias_hbm, dsum_hbm)
        copies = [
            pltpu.make_async_copy(src, dst, sem.at[i])
            for i, (src, dst) in enumerate(zip(sums, outputs))
        ]
        for copy in copies:
            copy.start()
        for copy in copies:
            copy.wait()


def weight_norm_backward(
    grad: Any, x: Any, mean: Any, rstd: Any, weight: Any
) -> tuple[Any, Any, Any, Any]:
    """The gradients of ``weight_norm`` for ``grad`` [samples, rows, cols]: the
    input gradient as ``grad.dtype`` over x's padded samples, zero past
    ``samples``; the norm weight and bias gradients; and the sum over samples
    of the f32 input gradient."""
    samples = grad.shape[0]
    padded, rows, cols = x.shape

    def sample(j: int, last: int) -> Any:
        return pl.BlockSpec(
            (1, rows, cols),
            lambda i, m, s: (jnp.minimum(i * _BACKWARD_SAMPLES + j, last), 0, 0),
        )

    total = jax.ShapeDtypeStruct((rows, cols), jnp.float32)
    with jax.enable_x64(False):
        return pl.pallas_call(
            functools.partial(_norm_backward_kernel, samples=samples),
            name="weight_norm_backward",
            out_shape=(
                jax.ShapeDtypeStruct(x.shape, grad.dtype),
                total,
                total,
                total,
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(padded // _BACKWARD_SAMPLES,),
                in_specs=[
                    *[sample(j, samples - 1) for j in range(_BACKWARD_SAMPLES)],
                    *[sample(j, padded - 1) for j in range(_BACKWARD_SAMPLES)],
                    pl.BlockSpec((rows, cols), lambda i, m, s: (0, 0)),
                ],
                out_specs=(
                    pl.BlockSpec(
                        (_BACKWARD_SAMPLES, rows, cols), lambda i, m, s: (i, 0, 0)
                    ),
                    *[pl.BlockSpec(memory_space=pltpu.HBM)] * 3,
                ),
                scratch_shapes=[
                    *[pltpu.VMEM((rows, cols), jnp.float32)] * 3,
                    pltpu.SemaphoreType.DMA((3,)),
                ],
            ),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        )(mean, rstd, *[grad] * _BACKWARD_SAMPLES, *[x] * _BACKWARD_SAMPLES, weight)
