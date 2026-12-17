# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Fused HSTU output prologue: ``dropout(cat([silu(u), x, silu(u) * norm(x)]))``.

Hammer's PyTorch ``norm_mul_dropout`` with ``mul_u_activation_type="silu"``,
``silu_u``, ``concat_u`` and ``concat_x``, where ``x`` is the attention output
and ``norm`` a layer norm over its last dimension. With ``silu=False`` it is
GR's ``mul_u_activation_type="none"`` form, ``cat([u, x, u * norm(x)])``. XLA materializes f32 copies of
``x``, ``silu(u)``, the product and the gradient of the concatenation; these
kernels read each input once per pass and keep the rest in VMEM. The backward
recomputes the layer-norm statistics and ``silu(u)`` from the bf16 inputs.

The dropout mask comes from the TPU's hardware PRNG, seeded per row tile with
the dropout key and the tile's first row in the whole batch, so the backward
draws the same bits as the forward without storing them. A hash of each
element's position (``RECIR_DROPOUT_PRNG_IMPL=hash``) costs more VPU work than
the rest of either kernel. The keep probability is ``round(keep_prob * 65536) /
65536``, as with the hash.

``hstu_postproc_proj_fwd`` and ``_bwd`` also apply the output projection,
``res + y @ out_weight``: each row tile multiplies its prologue output in VMEM
by the resident weight, and the backward recomputes it for the weight gradient,
so the [n, 3 * dim] prologue output never reaches HBM.
"""

from __future__ import annotations

import functools
import os
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_ROWS = 2048
# Row sub-blocks per tile of the projection kernels. At 404k rows x 512 on v7x
# (one DLRMv3 core) the forward is fastest in 4 (2: 0.846 ms, 4: 0.805; with
# SiLU 0.983 -> 0.947) and the backward, whose weight-gradient matmuls then take
# the whole tile, in 1 (2: 2.406 ms, 1: 2.146; with SiLU 2.515 -> 2.475).
_PROJ_FWD_CHUNKS = 4
_PROJ_BWD_CHUNKS = 1
_LANES = 128
_VMEM_LIMIT_BYTES = 64 * 1024 * 1024


def _in_32bit_index_mode(fn: Any) -> Any:
    """Trace the kernels with 32-bit integer defaults (see jagged_hstu_attention)."""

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


def keep_threshold(keep_prob: float) -> int:
    # The threshold is compared against a 16-bit half and is shifted up by 16
    # to compare against a whole word, so it has to fit in 16 bits: 65535/65536
    # is the largest keep rate this quantization represents.
    threshold = int(np.round(np.float32(keep_prob) * np.float32(65536)))
    return min(threshold, 0xFFFF)


def keep_scale(keep_prob: float) -> float:
    return float(np.float32(1) / np.float32(keep_prob))


def _statistics(x: Any, eps: float) -> tuple[Any, Any]:
    dim = x.shape[-1]
    mean = jnp.sum(x, axis=-1, keepdims=True) * (1.0 / dim)
    centered = x - mean
    var = jnp.sum(centered * centered, axis=-1, keepdims=True) * (1.0 / dim)
    return centered, jax.lax.rsqrt(var + eps)


def _sigmoid(u: Any) -> Any:
    return 1 / (1 + jnp.exp(-u))


def _tanh_silu_enabled() -> bool:
    """``RECIR_HSTU_POSTPROC_TANH_SILU=1``: ``silu(u)`` as ``h + h * tanh(h)``
    with ``h = u / 2``, and the sigmoid as ``(1 + tanh(h)) / 2``: one EUP op
    instead of an exponential and a divide (the projection kernels' forward
    -5.5%, backward -1.5% at 6144 rows/host). Rounding differs (outputs move by
    about 2e-5 relative RMS), so it is opt-in."""
    value = os.environ.get("RECIR_HSTU_POSTPROC_TANH_SILU", "0")
    if value not in ("0", "1"):
        raise ValueError(f"Invalid RECIR_HSTU_POSTPROC_TANH_SILU: {value!r}")
    return value == "1"


def _silu_sigmoid(u: Any, tanh: bool) -> tuple[Any, Any]:
    """``(silu(u), sigmoid(u))`` for the backward kernels."""
    sig = 0.5 + 0.5 * jnp.tanh(u * 0.5) if tanh else _sigmoid(u)
    return u * sig, sig


def _u_grad(total: Any, u: Any, sig: Any | None) -> Any:
    """``u``'s gradient from the activated ``u``'s: through ``silu`` given
    ``sigmoid(u)``, or unchanged when ``sig`` is None (no activation)."""
    if sig is None:
        return total
    return (total * sig) * (u * (1 - sig) + 1)


def _silu(u: Any, tanh: bool) -> Any:
    """``silu(u)`` for the forward kernels: ``h + h * tanh(h)``, ``h = u / 2``,
    is the cheapest tanh form there (the backward also needs the sigmoid, so it
    takes ``u * sigmoid(u)``; the two differ in rounding only)."""
    if tanh:
        h = u * 0.5
        return h + h * jnp.tanh(h)
    return u * _sigmoid(u)


def _paired_masks() -> bool:
    """``RECIR_DROPOUT_MASK_BITS=16``: two of a tile's three masks from the two
    16-bit halves of one PRNG word, as in recir/torchax/ops/jrandom.py."""
    bits = os.environ.get("RECIR_DROPOUT_MASK_BITS", "32")
    if bits not in ("16", "32"):
        raise ValueError(f"Unsupported RECIR_DROPOUT_MASK_BITS: {bits}")
    return bits == "16"


def _keep_scales(
    row0: Any,
    key: Any,
    rows: int,
    dim: int,
    threshold: int,
    scale: float,
    paired: bool,
) -> list[Any]:
    """The dropout multipliers of the three [rows, dim] pieces of this row tile."""
    pltpu.prng_seed(key, row0 + pl.program_id(0) * rows)

    def draw() -> Any:
        return pltpu.bitcast(pltpu.prng_random_bits((rows, dim)), jnp.uint32)

    # A word's high half is below the threshold iff the word is below the
    # threshold shifted up.
    high = jnp.uint32(threshold << 16)
    if paired:
        first, second = draw(), draw()
        low = first & jnp.uint32(0xFFFF)
        keep = [first < high, low < jnp.uint32(threshold), second < high]
    else:
        keep = [draw() < high for _ in range(3)]
    return [jnp.where(k, scale, 0.0) for k in keep]


def _fwd_kernel(
    row0_ref: Any,
    key_ref: Any,
    x_ref: Any,
    u_ref: Any,
    w_ref: Any,
    b_ref: Any,
    y_ref: Any,
    *,
    eps: float,
    threshold: int,
    scale: float,
    dropout: bool,
    paired: bool,
    tanh: bool,
    silu: bool,
) -> None:
    rows, dim = x_ref.shape
    x = x_ref[...].astype(jnp.float32)
    u = u_ref[...].astype(jnp.float32)
    centered, rstd = _statistics(x, eps)
    w = w_ref[...].astype(jnp.float32)
    normed = centered * rstd * w + b_ref[...].astype(jnp.float32)
    silu_u = _silu(u, tanh) if silu else u
    pieces = (silu_u, x, silu_u * normed)
    if dropout:
        multipliers = _keep_scales(
            row0_ref[0], key_ref[0], rows, dim, threshold, scale, paired
        )
        pieces = tuple(p * m for p, m in zip(pieces, multipliers))
    for i, p in enumerate(pieces):
        y_ref[:, i * dim : (i + 1) * dim] = p.astype(y_ref.dtype)


def _bwd_kernel(
    row0_ref: Any,
    key_ref: Any,
    g_ref: Any,
    x_ref: Any,
    u_ref: Any,
    w_ref: Any,
    b_ref: Any,
    dx_ref: Any,
    du_ref: Any,
    dw_ref: Any,
    db_ref: Any,
    dw_acc: Any,
    db_acc: Any,
    *,
    eps: float,
    threshold: int,
    scale: float,
    dropout: bool,
    paired: bool,
    total_rows: int,
    tanh: bool,
    silu: bool,
) -> None:
    rows, dim = x_ref.shape
    step = pl.program_id(0)

    @pl.when(step == 0)
    def _init() -> None:
        dw_acc[...] = jnp.zeros_like(dw_acc)
        db_acc[...] = jnp.zeros_like(db_acc)

    x = x_ref[...].astype(jnp.float32)
    u = u_ref[...].astype(jnp.float32)
    w = w_ref[...].astype(jnp.float32)
    centered, rstd = _statistics(x, eps)
    xhat = centered * rstd
    normed = xhat * w + b_ref[...].astype(jnp.float32)
    silu_u, sig = _silu_sigmoid(u, tanh) if silu else (u, None)
    grads = [g_ref[:, i * dim : (i + 1) * dim].astype(jnp.float32) for i in range(3)]
    if dropout:
        multipliers = _keep_scales(
            row0_ref[0], key_ref[0], rows, dim, threshold, scale, paired
        )
        grads = [g * m for g, m in zip(grads, multipliers)]
    g_silu, g_x, g_prod = grads
    total = g_silu + g_prod * normed
    du = _u_grad(total, u, sig)
    g_normed = g_prod * silu_u
    a = g_normed * w
    sum_a = jnp.sum(a, axis=-1, keepdims=True)
    sum_ax = jnp.sum(a * xhat, axis=-1, keepdims=True)
    dx = g_x + (rstd * (1.0 / dim)) * ((a * dim - sum_a) - xhat * sum_ax)
    dx_ref[...] = dx.astype(dx_ref.dtype)
    du_ref[...] = du.astype(du_ref.dtype)
    valid = (
        jax.lax.broadcasted_iota(jnp.int32, (rows, 1), 0) + step * rows
    ) < total_rows
    dw_acc[...] += jnp.sum(
        jnp.where(valid, g_normed * xhat, 0.0), axis=0, keepdims=True
    )
    db_acc[...] += jnp.sum(jnp.where(valid, g_normed, 0.0), axis=0, keepdims=True)

    @pl.when(step == pl.num_programs(0) - 1)
    def _finish() -> None:
        dw_ref[...] = dw_acc[...]
        db_ref[...] = db_acc[...]


def _row_spec(rows: int, width: int) -> Any:
    return pl.BlockSpec((rows, width), lambda i, *_: (i, 0))


def _vector_spec(width: int) -> Any:
    return pl.BlockSpec((1, width), lambda i, *_: (0, 0))


def _check(x: Any, u: Any) -> tuple[int, int]:
    n, dim = x.shape
    if u.shape != x.shape or dim % _LANES:
        raise ValueError(f"unsupported shapes x={x.shape} u={u.shape}")
    return n, dim


def _scalars(row0: Any, key: Any) -> tuple[Any, Any]:
    return (
        jnp.asarray(row0, jnp.int32).reshape(1),
        jnp.asarray(key).astype(jnp.int32).reshape(1),
    )


def _interpret_mode(interpret: bool) -> Any:
    # The generic interpreter has no hardware PRNG; TPU interpret mode runs it
    # (its bits are not the hardware's).
    return pltpu.InterpretParams() if interpret else False


def _params(semantics: pltpu.GridDimensionSemantics) -> Any:
    return pltpu.CompilerParams(
        dimension_semantics=(semantics,), vmem_limit_bytes=_VMEM_LIMIT_BYTES
    )


@_in_32bit_index_mode
def hstu_postproc_fwd(
    x: Any,
    u: Any,
    weight: Any,
    bias: Any,
    key: Any,
    *,
    eps: float,
    keep_prob: float,
    row0: Any = 0,
    rows: int = _ROWS,
    silu: bool = True,
    interpret: bool = False,
) -> Any:
    """``y`` [n, 3 * dim] for ``x`` and ``u`` [n, dim].

    ``row0`` is the batch row of ``x[0]``; ``key`` an int32 dropout seed.
    """
    n, dim = _check(x, u)
    kernel = functools.partial(
        _fwd_kernel,
        eps=eps,
        threshold=keep_threshold(keep_prob),
        scale=keep_scale(keep_prob),
        dropout=keep_prob < 1.0,
        paired=_paired_masks(),
        tanh=_tanh_silu_enabled(),
        silu=silu,
    )
    return pl.pallas_call(
        kernel,
        name="hstu_postproc_fwd",
        out_shape=jax.ShapeDtypeStruct((n, 3 * dim), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(pl.cdiv(n, rows),),
            in_specs=[
                _row_spec(rows, dim),
                _row_spec(rows, dim),
                _vector_spec(dim),
                _vector_spec(dim),
            ],
            out_specs=_row_spec(rows, 3 * dim),
        ),
        compiler_params=_params(pltpu.PARALLEL),
        interpret=_interpret_mode(interpret),
    )(*_scalars(row0, key), x, u, weight.reshape(1, dim), bias.reshape(1, dim))


@_in_32bit_index_mode
def hstu_postproc_bwd(
    grad: Any,
    x: Any,
    u: Any,
    weight: Any,
    bias: Any,
    key: Any,
    *,
    eps: float,
    keep_prob: float,
    row0: Any = 0,
    rows: int = _ROWS,
    silu: bool = True,
    interpret: bool = False,
) -> tuple[Any, Any, Any, Any]:
    """``(dx, du, dweight, dbias)``; the last two are f32 sums over the rows of
    this call. ``key``, ``row0`` and ``rows`` must be the forward's."""
    n, dim = _check(x, u)
    kernel = functools.partial(
        _bwd_kernel,
        eps=eps,
        threshold=keep_threshold(keep_prob),
        scale=keep_scale(keep_prob),
        dropout=keep_prob < 1.0,
        paired=_paired_masks(),
        total_rows=n,
        tanh=_tanh_silu_enabled(),
        silu=silu,
    )
    dx, du, dw, db = pl.pallas_call(
        kernel,
        name="hstu_postproc_bwd",
        out_shape=(
            jax.ShapeDtypeStruct((n, dim), x.dtype),
            jax.ShapeDtypeStruct((n, dim), u.dtype),
            jax.ShapeDtypeStruct((1, dim), jnp.float32),
            jax.ShapeDtypeStruct((1, dim), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(pl.cdiv(n, rows),),
            in_specs=[
                _row_spec(rows, 3 * dim),
                _row_spec(rows, dim),
                _row_spec(rows, dim),
                _vector_spec(dim),
                _vector_spec(dim),
            ],
            out_specs=[
                _row_spec(rows, dim),
                _row_spec(rows, dim),
                _vector_spec(dim),
                _vector_spec(dim),
            ],
            scratch_shapes=[
                pltpu.VMEM((1, dim), jnp.float32),
                pltpu.VMEM((1, dim), jnp.float32),
            ],
        ),
        compiler_params=_params(pltpu.ARBITRARY),
        interpret=_interpret_mode(interpret),
    )(
        *_scalars(row0, key),
        grad,
        x,
        u,
        weight.reshape(1, dim),
        bias.reshape(1, dim),
    )
    return dx, du, dw.reshape(dim), db.reshape(dim)


def _draw_bits(
    row0: Any, key: Any, tile: Any, rows: int, dim: int, draws: int, dst: Any
) -> None:
    """The PRNG words of row tile ``tile``, seeded and drawn as ``_keep_scales``
    draws them, into ``dst[j]``."""
    pltpu.prng_seed(key, row0 + tile * rows)
    for j in range(draws):
        dst[j] = pltpu.prng_random_bits((rows, dim))


def _stored_keep_scales(
    bits: Any, part: Any, threshold: int, scale: float, paired: bool
) -> list[Any]:
    """``_keep_scales`` of rows ``part`` of a tile from its ``_draw_bits`` words."""
    high = jnp.uint32(threshold << 16)

    def word(j: int) -> Any:
        return pltpu.bitcast(bits[j, part, :], jnp.uint32)

    if paired:
        first, second = word(0), word(1)
        low = first & jnp.uint32(0xFFFF)
        keep = [first < high, low < jnp.uint32(threshold), second < high]
    else:
        keep = [word(j) < high for j in range(3)]
    return [jnp.where(k, scale, 0.0) for k in keep]


def _proj_fwd_kernel(
    row0_ref: Any,
    key_ref: Any,
    res_ref: Any,
    x_ref: Any,
    u_ref: Any,
    w_ref: Any,
    b_ref: Any,
    wo_ref: Any,
    out_ref: Any,
    *bits: Any,
    eps: float,
    threshold: int,
    scale: float,
    dropout: bool,
    paired: bool,
    chunks: int,
    tanh: bool,
    silu: bool,
) -> None:
    rows, dim = x_ref.shape
    step = pl.program_id(0)
    draws = 2 if paired else 3
    # bf16(f32(a) + f32(b)) of two bf16 numbers is their exact sum rounded once
    # to bf16 (rounding through f32 first is harmless: 24 >= 2 * 8 + 2 bits),
    # which is what the VPU's bf16 add computes: one add on the packed vregs
    # instead of widening both terms, adding and narrowing the sum.
    bf16_sum = res_ref.dtype == jnp.bfloat16 and out_ref.dtype == jnp.bfloat16

    def body(cur: Any, nxt: Any) -> None:
        w = w_ref[...].astype(jnp.float32)
        b = b_ref[...].astype(jnp.float32)
        if nxt is not None:
            # The next tile's PRNG words. The hardware PRNG issues a word every
            # other bundle; drawn for this tile, its ~4k-bundle chain gated
            # the masks and the matmuls behind them. Nothing in this step reads
            # these words, so the draws fill slots around this tile's work.
            _draw_bits(row0_ref[0], key_ref[0], step + 1, rows, dim, draws, nxt)
        sub = rows // chunks
        for c in range(chunks):
            part = slice(c * sub, (c + 1) * sub)
            x = x_ref[part, :].astype(jnp.float32)
            u = u_ref[part, :].astype(jnp.float32)
            centered, rstd = _statistics(x, eps)
            normed = centered * rstd * w + b
            silu_u = _silu(u, tanh) if silu else u
            pieces = (silu_u, x, silu_u * normed)
            if cur is not None:
                multipliers = _stored_keep_scales(cur, part, threshold, scale, paired)
                pieces = tuple(p * m for p, m in zip(pieces, multipliers))
            # Accumulated through the matmuls' accumulator operand rather than
            # summed after them: the MXU keeps the partial products.
            product = jnp.zeros((sub, wo_ref.shape[1]), jnp.float32)
            for i, p in enumerate(pieces):
                product += jnp.dot(
                    p.astype(x_ref.dtype),
                    wo_ref[i * dim : (i + 1) * dim, :],
                    preferred_element_type=jnp.float32,
                )
            if bf16_sum:
                out_ref[part, :] = product.astype(out_ref.dtype) + res_ref[part, :]
            else:
                out_ref[part, :] = (
                    product.astype(out_ref.dtype).astype(jnp.float32)
                    + res_ref[part, :].astype(jnp.float32)
                ).astype(out_ref.dtype)

    if not dropout:
        body(None, None)
        return

    @pl.when(step == 0)
    def _first() -> None:
        _draw_bits(row0_ref[0], key_ref[0], 0, rows, dim, draws, bits[0])

    # One copy of the body per buffer parity: with static addresses the
    # scheduler sees that this tile's reads and the next tile's writes never
    # meet (indexing one buffer by the parity serializes them: +40%).
    @pl.when(step % 2 == 0)
    def _even() -> None:
        body(bits[0], bits[1])

    @pl.when(step % 2 == 1)
    def _odd() -> None:
        body(bits[1], bits[0])


def _proj_bwd_kernel(  # noqa: C901
    row0_ref: Any,
    key_ref: Any,
    g_ref: Any,
    x_ref: Any,
    u_ref: Any,
    w_ref: Any,
    b_ref: Any,
    wo_t_ref: Any,
    dx_ref: Any,
    du_ref: Any,
    dw_ref: Any,
    db_ref: Any,
    dwo_ref: Any,
    dw_acc: Any,
    db_acc: Any,
    *bits: Any,
    eps: float,
    threshold: int,
    scale: float,
    dropout: bool,
    paired: bool,
    total_rows: int,
    chunks: int,
    tanh: bool,
    silu: bool,
) -> None:
    rows, dim = x_ref.shape
    step = pl.program_id(0)

    @pl.when(step == 0)
    def _init() -> None:
        dw_acc[...] = jnp.zeros_like(dw_acc)
        db_acc[...] = jnp.zeros_like(db_acc)
        # The weight gradient accumulates in its output block, which stays in
        # VMEM until the last step (its block index is constant).
        dwo_ref[...] = jnp.zeros_like(dwo_ref)
        if bits:
            _draw_bits(row0_ref[0], key_ref[0], 0, rows, dim, 2, bits[0])

    # Rows past the end of the last tile are unspecified: zeroed, they add
    # nothing to the weight and bias gradients.
    @pl.when((step + 1) * rows > total_rows)
    def _zero_tail() -> None:
        past = jax.lax.broadcasted_iota(jnp.int32, (rows, 1), 0) >= (
            total_rows - step * rows
        )
        for ref in (g_ref, x_ref, u_ref):
            ref[...] = jnp.where(past, jnp.zeros((), ref.dtype), ref[...])

    def body(cur: Any, nxt: Any) -> None:
        w = w_ref[...].astype(jnp.float32)
        b = b_ref[...].astype(jnp.float32)
        multipliers = None
        if nxt is not None:
            # The next tile's PRNG words, as in the forward: drawn for this
            # tile, the ~1.5k serial draws before its first chunk's last mask
            # held up that chunk's weight-gradient matmuls and epilogue.
            _draw_bits(row0_ref[0], key_ref[0], step + 1, rows, dim, 2, nxt)
        elif dropout:
            multipliers = _keep_scales(
                row0_ref[0], key_ref[0], rows, dim, threshold, scale, paired
            )

        def data_grads(part: Any) -> list[Any]:
            # The output weight comes transposed, [out_dim, 3 * dim]: plain
            # row-major matmuls against its column blocks. The MXU runs them
            # in program order, and the vector work after them waits on their
            # results: g_prod, which most of it needs, first and g_x, which
            # only dx's last add needs, last, so that the work overlaps the
            # later matmuls instead of all of it following the third.
            g = g_ref[part, :]
            grads: list[Any] = [None] * 3
            for i in (2, 0, 1):
                grads[i] = jnp.dot(
                    g,
                    wo_t_ref[:, i * dim : (i + 1) * dim],
                    preferred_element_type=jnp.float32,
                ).astype(g_ref.dtype)
            return grads

        sub = rows // chunks
        for c in range(chunks):
            part = slice(c * sub, (c + 1) * sub)
            g = g_ref[part, :]
            x = x_ref[part, :].astype(jnp.float32)
            u = u_ref[part, :].astype(jnp.float32)
            centered, rstd = _statistics(x, eps)
            xhat = centered * rstd
            normed = xhat * w + b
            silu_u, sig = _silu_sigmoid(u, tanh) if silu else (u, None)
            if cur is not None:
                masks = _stored_keep_scales(cur, part, threshold, scale, paired)
            elif multipliers is not None:
                masks = [m[part, :] for m in multipliers]
            else:
                masks = [jnp.ones((), jnp.float32)] * 3
            g_t = g.T
            for i, p in enumerate((silu_u, x, silu_u * normed)):
                # The prologue output as the forward multiplied it.
                y = (p * masks[i]).astype(x_ref.dtype)
                dwo_ref[:, i * dim : (i + 1) * dim] += jnp.dot(
                    g_t, y, preferred_element_type=jnp.float32
                )
            g_silu, g_x, g_prod = (
                gd.astype(jnp.float32) * m for gd, m in zip(data_grads(part), masks)
            )
            total = g_silu + g_prod * normed
            du = _u_grad(total, u, sig)
            g_normed = g_prod * silu_u
            a = g_normed * w
            sum_a = jnp.sum(a, axis=-1, keepdims=True)
            sum_ax = jnp.sum(a * xhat, axis=-1, keepdims=True)
            dx = g_x + (rstd * (1.0 / dim)) * ((a * dim - sum_a) - xhat * sum_ax)
            dx_ref[part, :] = dx.astype(dx_ref.dtype)
            du_ref[part, :] = du.astype(du_ref.dtype)
            dw_acc[...] += jnp.sum(g_normed * xhat, axis=0, keepdims=True)
            db_acc[...] += jnp.sum(g_normed, axis=0, keepdims=True)

    if not bits:
        body(None, None)
    else:
        # One copy of the body per buffer parity, as in the forward.
        @pl.when(step % 2 == 0)
        def _even() -> None:
            body(bits[0], bits[1])

        @pl.when(step % 2 == 1)
        def _odd() -> None:
            body(bits[1], bits[0])

    @pl.when(step == pl.num_programs(0) - 1)
    def _finish() -> None:
        dw_ref[...] = dw_acc[...]
        db_ref[...] = db_acc[...]


def _check_proj(x: Any, u: Any, out_weight: Any, rows: int, chunks: int) -> None:
    _check(x, u)
    dim = x.shape[1]
    if (
        out_weight.ndim != 2
        or out_weight.shape[0] != 3 * dim
        or out_weight.shape[1] % _LANES
        or rows % (8 * chunks)
    ):
        raise ValueError(
            f"unsupported projection out_weight={out_weight.shape} for dim {dim}, "
            f"rows={rows}, chunks={chunks}"
        )


@_in_32bit_index_mode
def hstu_postproc_proj_fwd(
    res: Any,
    x: Any,
    u: Any,
    weight: Any,
    bias: Any,
    out_weight: Any,
    key: Any,
    *,
    eps: float,
    keep_prob: float,
    row0: Any = 0,
    rows: int = _ROWS,
    chunks: int = _PROJ_FWD_CHUNKS,
    silu: bool = True,
    interpret: bool = False,
) -> Any:
    """``res + hstu_postproc_fwd(x, u, ...) @ out_weight``, [n, out_dim], with the
    same dropout masks as ``hstu_postproc_fwd`` for the same ``key``, ``row0`` and
    ``rows``."""
    _check_proj(x, u, out_weight, rows, chunks)
    n, dim = x.shape
    out_dim = out_weight.shape[1]
    dropout = keep_prob < 1.0
    paired = _paired_masks()
    kernel = functools.partial(
        _proj_fwd_kernel,
        eps=eps,
        threshold=keep_threshold(keep_prob),
        scale=keep_scale(keep_prob),
        dropout=dropout,
        paired=paired,
        chunks=chunks,
        tanh=_tanh_silu_enabled(),
        silu=silu,
    )
    # Each step draws the next tile's PRNG words into the other buffer, so the
    # steps run in order.
    bits = [pltpu.VMEM((2 if paired else 3, rows, dim), jnp.int32)] * 2
    return pl.pallas_call(
        kernel,
        name="hstu_postproc_proj_fwd",
        out_shape=jax.ShapeDtypeStruct((n, out_dim), res.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(pl.cdiv(n, rows),),
            in_specs=[
                _row_spec(rows, out_dim),
                _row_spec(rows, dim),
                _row_spec(rows, dim),
                _vector_spec(dim),
                _vector_spec(dim),
                pl.BlockSpec((3 * dim, out_dim), lambda i, *_: (0, 0)),
            ],
            out_specs=_row_spec(rows, out_dim),
            scratch_shapes=bits if dropout else [],
        ),
        compiler_params=_params(pltpu.ARBITRARY if dropout else pltpu.PARALLEL),
        interpret=_interpret_mode(interpret),
    )(
        *_scalars(row0, key),
        res,
        x,
        u,
        weight.reshape(1, dim),
        bias.reshape(1, dim),
        out_weight.astype(x.dtype),
    )


@_in_32bit_index_mode
def hstu_postproc_proj_bwd(
    grad: Any,
    x: Any,
    u: Any,
    weight: Any,
    bias: Any,
    out_weight: Any,
    key: Any,
    *,
    eps: float,
    keep_prob: float,
    row0: Any = 0,
    rows: int = _ROWS,
    chunks: int = _PROJ_BWD_CHUNKS,
    silu: bool = True,
    interpret: bool = False,
) -> tuple[Any, Any, Any, Any, Any]:
    """``(dx, du, dweight, dbias, dout_weight)`` for the gradient of
    ``hstu_postproc_proj_fwd``'s output; the last three are f32 sums over the rows
    of this call. ``key``, ``row0`` and ``rows`` must be the forward's."""
    _check_proj(x, u, out_weight, rows, chunks)
    n, dim = x.shape
    out_dim = out_weight.shape[1]
    dropout = keep_prob < 1.0
    paired = _paired_masks()
    kernel = functools.partial(
        _proj_bwd_kernel,
        eps=eps,
        threshold=keep_threshold(keep_prob),
        scale=keep_scale(keep_prob),
        dropout=dropout,
        paired=paired,
        total_rows=n,
        chunks=chunks,
        tanh=_tanh_silu_enabled(),
        silu=silu,
    )
    # The weight and its gradient keep one block for the whole call: single
    # buffers, which with the gradient accumulated in its output block make
    # room for the next tile's PRNG words (16-bit masks only: three words a
    # row would not fit).
    one = {"pipeline_mode": pl.Buffered(1)}
    bits = [pltpu.VMEM((2, rows, dim), jnp.int32)] * 2 if dropout and paired else []
    weight_spec = pl.BlockSpec((out_dim, 3 * dim), lambda i, *_: (0, 0), **one)
    # The weight gradient is accumulated transposed: one transpose of each
    # gradient chunk instead of one of each of its three prologue pieces.
    weight_grad_spec = pl.BlockSpec((out_dim, 3 * dim), lambda i, *_: (0, 0), **one)
    dx, du, dw, db, dwo_t = pl.pallas_call(
        kernel,
        name="hstu_postproc_proj_bwd",
        out_shape=(
            jax.ShapeDtypeStruct((n, dim), x.dtype),
            jax.ShapeDtypeStruct((n, dim), u.dtype),
            jax.ShapeDtypeStruct((1, dim), jnp.float32),
            jax.ShapeDtypeStruct((1, dim), jnp.float32),
            jax.ShapeDtypeStruct((out_dim, 3 * dim), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(pl.cdiv(n, rows),),
            in_specs=[
                _row_spec(rows, out_dim),
                _row_spec(rows, dim),
                _row_spec(rows, dim),
                _vector_spec(dim),
                _vector_spec(dim),
                weight_spec,
            ],
            out_specs=[
                _row_spec(rows, dim),
                _row_spec(rows, dim),
                _vector_spec(dim),
                _vector_spec(dim),
                weight_grad_spec,
            ],
            scratch_shapes=[
                pltpu.VMEM((1, dim), jnp.float32),
                pltpu.VMEM((1, dim), jnp.float32),
            ]
            + bits,
        ),
        compiler_params=_params(pltpu.ARBITRARY),
        interpret=_interpret_mode(interpret),
    )(
        *_scalars(row0, key),
        grad,
        x,
        u,
        weight.reshape(1, dim),
        bias.reshape(1, dim),
        out_weight.astype(x.dtype).T,
    )
    return dx, du, dw.reshape(dim), db.reshape(dim), dwo_t.T


def hstu_postproc_reference(
    x: Any,
    u: Any,
    weight: Any,
    bias: Any,
    keep: Any = None,
    *,
    eps: float,
    keep_prob: float = 1.0,
    silu: bool = True,
) -> Any:
    """The forward in plain JAX, as XLA computes Hammer's PyTorch version, with
    an explicit [n, 3 * dim] keep mask."""
    xf, uf = x.astype(jnp.float32), u.astype(jnp.float32)
    mean = jnp.mean(xf, axis=1, keepdims=True)
    var = jnp.var(xf, axis=1, keepdims=True)
    normed = (xf - mean) * jax.lax.rsqrt(var + eps) * weight.astype(
        jnp.float32
    ) + bias.astype(jnp.float32)
    silu_u = uf * _sigmoid(uf) if silu else uf
    z = jnp.concatenate([silu_u, xf, silu_u * normed], axis=1)
    if keep is not None:
        z = z * jnp.where(keep, jnp.float32(keep_scale(keep_prob)), jnp.float32(0))
    return z.astype(x.dtype)
