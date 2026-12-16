# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""``jagged_cross_attention_forward`` / ``_backward`` (the native kernels in
the TPU interpreter) against a dense JAX copy of hammer's
``pytorch_hstu_cross_mha`` softmax heads, forward and q/k/v grads, on packed q
and k/v with truncated sequences and slack rows; also under
``jax_enable_x64``."""

from __future__ import annotations

import unittest
from typing import Any

import jax
import jax.experimental
import jax.extend
import jax.numpy as jnp
import numpy as np
from jax import lax
from recir.ops.pallas import jagged_cross_attention as jca

D = 128
_WIDE = {np.dtype(t) for t in (np.float64, np.int64, np.uint64, np.complex128)}


def _kernel_jaxprs(jaxpr: Any) -> list[Any]:
    """The body of every ``pallas_call`` in ``jaxpr``."""
    found = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "pallas_call":
            found.append(eqn.params["jaxpr"])
            continue
        for sub in jax.core.jaxprs_in_params(eqn.params):
            found += _kernel_jaxprs(sub)
    return found


def _is_wide(var: Any) -> bool:
    dtype = getattr(getattr(var.aval, "inner_aval", var.aval), "dtype", None)
    try:
        return dtype is not None and np.dtype(dtype) in _WIDE
    except TypeError:  # semaphores
        return False


def _wide_values(jaxpr: Any) -> set[str]:
    """``primitive: aval`` of every 64-bit value in ``jaxpr``, nested included.

    Constant ref indices (``ref[h]`` with a Python int) are skipped: Mosaic
    lowers them as index constants, never as i64 values."""
    wide = {
        f"input: {v.aval}" for v in (*jaxpr.invars, *jaxpr.constvars) if _is_wide(v)
    } | {f"output: {v.aval}" for v in jaxpr.outvars if _is_wide(v)}
    for eqn in jaxpr.eqns:
        indexing = eqn.primitive.name in ("get", "swap", "addupdate")
        for var in (*eqn.invars, *eqn.outvars):
            if indexing and isinstance(var, jax.extend.core.Literal):
                continue
            if _is_wide(var):
                wide.add(f"{eqn.primitive.name}: {var.aval}")
        for sub in jax.core.jaxprs_in_params(eqn.params):
            wide |= _wide_values(sub)
    return wide


def _bf16_highest_dots(jaxpr: Any) -> set[str]:
    """Matmuls with a bf16 operand at ``Precision.HIGHEST``, nested included:
    Mosaic fails to compile them ("Bad lhs type")."""
    found = set()
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "dot_general" and lax.Precision.HIGHEST in (
            eqn.params["precision"] or ()
        ):
            dtypes = [np.dtype(v.aval.dtype) for v in eqn.invars]
            if np.dtype(jnp.bfloat16) in dtypes:
                found.add(f"dot_general: {dtypes}")
        for sub in jax.core.jaxprs_in_params(eqn.params):
            found |= _bf16_highest_dots(sub)
    return found


def _owned(offsets: Any, max_len: int, rows: int) -> Any:
    """``[rows, 1, 1]``: whether a packed row is one of a sequence's first
    ``max_len`` rows."""
    owned = np.zeros(rows, bool)
    for start, stop in zip(offsets[:-1], offsets[1:]):
        owned[start : min(stop, start + max_len)] = True
    return owned[:, None, None]


def _padded_index(offsets: Any, max_len: int, rows: int) -> tuple[Any, Any]:
    """The packed row of each padded slot, and whether the slot is real."""
    starts = np.asarray(offsets[:-1])
    lengths = np.minimum(np.diff(offsets), max_len)
    index = np.clip(starts[:, None] + np.arange(max_len)[None, :], 0, max(rows - 1, 0))
    return index, (np.arange(max_len)[None, :] < lengths[:, None])[..., None]


def _reference(q, k, v, q_offsets, kv_offsets, alpha, max_q_len, max_kv_len):
    """pytorch_hstu_cross_mha's softmax path on packed q/k/v: padded to the
    max lengths (truncating), the padded kv slots ``-inf`` in the amax and the
    exp, ``+1e-6``, a row with no real kv zero; back to packed rows, zero off
    the sequences."""
    q_index, q_real = _padded_index(q_offsets, max_q_len, q.shape[0])
    kv_index, kv_real = _padded_index(kv_offsets, max_kv_len, k.shape[0])
    group = q.shape[1] // k.shape[1]
    qh = jnp.where(q_real[..., None], q[q_index], jnp.zeros((), q.dtype))
    kd = jnp.where(kv_real[..., None], k[kv_index], jnp.zeros((), k.dtype))
    vd = jnp.where(kv_real[..., None], v[kv_index], jnp.zeros((), v.dtype))
    kh, vh = jnp.repeat(kd, group, 2), jnp.repeat(vd, group, 2)
    s = jnp.einsum("bqhd,bkhd->bhqk", qh, kh, precision="highest") * alpha
    valid = (q_real[..., 0][:, :, None] & kv_real[..., 0][:, None, :])[:, None]
    m = jnp.max(jnp.where(valid, s, -jnp.inf), axis=-1, keepdims=True)
    e = jnp.exp(jnp.where(valid, s - m, -jnp.inf))
    p = jnp.where(valid, e / (jnp.sum(e, axis=-1, keepdims=True) + 1e-6), 0.0)
    out = jnp.einsum("bhqk,bkhd->bqhd", p, vh, precision="highest")
    flat = out.reshape(-1, *out.shape[2:])
    packed = jnp.zeros((q.shape[0], *out.shape[2:]), out.dtype)
    return packed.at[q_index.reshape(-1)].add(
        jnp.where(q_real.reshape(-1, 1, 1), flat, 0.0)
    )


def _error(actual: Any, expected: Any, rows: Any) -> float:
    """Max abs difference over the real rows, over max |expected|."""
    actual = np.where(rows, np.asarray(actual, np.float64), 0.0)
    expected = np.where(rows, np.asarray(expected, np.float64), 0.0)
    return float(np.max(np.abs(actual - expected))) / max(
        float(np.max(np.abs(expected))), 1e-30
    )


def _offsets(lengths: list[int]) -> Any:
    return np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)


def _forward_and_grads(q, k, v, do, q_offsets, kv_offsets, **kwargs) -> tuple[Any, ...]:
    out, lse = jca.jagged_cross_attention_forward(
        q, k, v, q_offsets, kv_offsets, interpret=True, **kwargs
    )
    grads = jca.jagged_cross_attention_backward(
        do,
        q,
        k,
        v,
        out,
        lse,
        q_offsets,
        kv_offsets,
        interpret=True,
        **kwargs,
    )
    return (out, lse, *grads)


class JaggedCrossAttentionTest(unittest.TestCase):
    def _check(
        self,
        num_heads: int,
        num_kv_heads: int,
        q_lengths: list[int],
        kv_lengths: list[int],
        max_q_len: int,
        max_kv_len: int,
        alpha: float,
        q_shift: float = 0.0,
        k_shift: float = 0.0,
        tolerance: float = 1e-5,
        slack: int = 0,
        kv_dtype: Any = jnp.float32,
    ) -> None:
        """Out and grads at rounding level against the dense reference (within
        a few times the f32 reference's own error from an f64 one), finite on
        every row, and exactly zero on packed rows that are not one of a
        sequence's first ``max_*_len`` rows. Those rows, and the ``slack`` rows
        past the last sequence, hold NaN in q, k, v and do, to show they are
        masked."""
        q_offsets, kv_offsets = _offsets(q_lengths), _offsets(kv_lengths)
        q_rows, kv_rows = int(q_offsets[-1]) + slack, int(kv_offsets[-1]) + slack
        q_owned = _owned(q_offsets, max_q_len, q_rows)
        kv_owned = _owned(kv_offsets, max_kv_len, kv_rows)
        keys = jax.random.split(jax.random.PRNGKey(q_rows + kv_rows), 4)
        q_shape, kv_shape = (q_rows, num_heads, D), (kv_rows, num_kv_heads, D)
        q = jax.random.normal(keys[0], q_shape, jnp.float32) + q_shift
        k = jax.random.normal(keys[1], kv_shape, jnp.float32) + k_shift
        v = jax.random.normal(keys[2], kv_shape, jnp.float32)
        do = jax.random.normal(keys[3], q_shape, jnp.float32)
        q, do = (jnp.where(q_owned, x, jnp.nan) for x in (q, do))
        k, v = (jnp.where(kv_owned, x, jnp.nan).astype(kv_dtype) for x in (k, v))
        kwargs = {"alpha": alpha, "max_q_len": max_q_len, "max_kv_len": max_kv_len}

        def run(q: Any, k: Any, v: Any, do: Any) -> Any:
            return _forward_and_grads(q, k, v, do, q_offsets, kv_offsets, **kwargs)

        kernels = _kernel_jaxprs(jax.make_jaxpr(run)(q, k, v, do).jaxpr)
        self.assertEqual(len(kernels), 2)
        for jaxpr in kernels:
            self.assertEqual(_wide_values(jaxpr), set())
            self.assertEqual(_bf16_highest_dots(jaxpr), set())
        out, lse, dq, dk, dv = jax.jit(run)(q, k, v, do)

        # The references see zeros where the kernel sees NaN.
        clean = [
            jnp.where(owned, x, jnp.zeros((), x.dtype))
            for x, owned in ((q, q_owned), (k, kv_owned), (v, kv_owned), (do, q_owned))
        ]

        def reference(q: Any, k: Any, v: Any) -> Any:
            return _reference(
                q, k, v, q_offsets, kv_offsets, alpha, max_q_len, max_kv_len
            )

        ref, vjp = jax.vjp(reference, *clean[:3])
        f32_results = (ref, *vjp(clean[3]))
        with jax.experimental.enable_x64():
            args = [jnp.asarray(np.asarray(x, np.float64)) for x in clean]
            ref64, vjp64 = jax.vjp(reference, *args[:3])
            f64_results = [np.asarray(x) for x in (ref64, *vjp64(args[3]))]
        for name, got, f32, f64, owned in zip(
            ("out", "dq", "dk", "dv"),
            (out, dq, dk, dv),
            f32_results,
            f64_results,
            (q_owned, q_owned, kv_owned, kv_owned),
        ):
            got = np.asarray(got, np.float64)
            self.assertTrue(bool(np.all(np.isfinite(got))), name)
            np.testing.assert_array_equal(np.where(owned, 0.0, got), 0.0, name)
            kernel_rel = _error(got, f64, owned)
            dense_rel = _error(f32, f64, owned)
            # Rounding level: within a few times the f32 dense reference's own error.
            self.assertLess(kernel_rel, max(tolerance, 4 * dense_rel), name)
        lse = np.asarray(lse)
        self.assertTrue(bool(np.all(np.isfinite(lse))))
        np.testing.assert_array_equal(np.where(q_owned, 0.0, lse), 0.0)

    def test_ragged_mha(self) -> None:
        # Empty, partial and full rows on both sides; kv full (kv_len ==
        # max_kv_len) and short; starts at every residue mod 8.
        self._check(
            num_heads=2,
            num_kv_heads=2,
            q_lengths=[0, 37, 256, 128, 200, 5],
            kv_lengths=[700, 1000, 2, 0, 513, 1000],
            max_q_len=256,
            max_kv_len=1000,
            alpha=0.1,
        )

    def test_ragged_gqa(self) -> None:
        self._check(
            num_heads=4,
            num_kv_heads=2,
            q_lengths=[129, 0, 256],
            kv_lengths=[256, 300, 1000],
            max_q_len=256,
            max_kv_len=1000,
            alpha=0.088,
        )

    def test_single_key_rows(self) -> None:
        """A one-row kv sequence: p = 1 / (1 + 1e-6), so ds = p * (dp - delta)
        is the ~1e-6 difference of two O(10) terms, and the kernel's f32
        ``delta = sum(do * out)`` rounds differently from the dense autograd."""
        self._check(
            num_heads=2,
            num_kv_heads=2,
            q_lengths=[256, 100],
            kv_lengths=[1, 700],
            max_q_len=256,
            max_kv_len=1000,
            alpha=0.088,
            tolerance=3e-4,
        )

    def test_very_negative_scores(self) -> None:
        # Every real score far below zero (about -256): the running max starts
        # at -inf, so it shifts by the real row max; a 0 start underflows.
        self._check(
            num_heads=1,
            num_kv_heads=1,
            q_lengths=[128, 100, 64],
            kv_lengths=[200, 600, 1000],
            max_q_len=128,
            max_kv_len=1000,
            alpha=0.5,
            q_shift=-2.0,
            k_shift=2.0,
        )

    def test_truncated_and_slack_rows(self) -> None:
        # Truncated q and kv (longer than the max lengths), leaving gaps of
        # whole 8-row groups and partial ones; one-row, empty and tile-multiple
        # kv sequences; slack rows past the last sequence.
        self._check(
            num_heads=2,
            num_kv_heads=2,
            q_lengths=[0, 37, 300, 128, 200, 5, 270],
            kv_lengths=[700, 1100, 1, 0, 512, 1000, 256],
            max_q_len=256,
            max_kv_len=1000,
            alpha=0.1,
            tolerance=2e-4,
            slack=21,
        )

    def test_long_gaps_and_tail(self) -> None:
        # Truncation gaps and tails longer than one zeroing chunk on both sides.
        self._check(
            num_heads=1,
            num_kv_heads=1,
            q_lengths=[600, 40],
            kv_lengths=[900, 1500],
            max_q_len=128,
            max_kv_len=512,
            alpha=0.1,
            slack=300,
        )

    def test_gqa_bf16_kv(self) -> None:
        self._check(
            num_heads=4,
            num_kv_heads=2,
            q_lengths=[129, 0, 256, 64],
            kv_lengths=[256, 300, 0, 40],
            max_q_len=256,
            max_kv_len=1000,
            alpha=0.1,
            kv_dtype=jnp.bfloat16,
        )

    def test_short_sequences_share_groups(self) -> None:
        # Several sequences inside one 8-row group on both sides, and empty
        # sequences between them: the boundary groups pass through carries.
        self._check(
            num_heads=1,
            num_kv_heads=1,
            q_lengths=[3, 2, 0, 1, 5, 9, 0, 4],
            kv_lengths=[2, 0, 3, 1, 6, 600, 0, 5],
            max_q_len=128,
            max_kv_len=1000,
            alpha=0.1,
        )

    def test_empty_kv_sequences(self) -> None:
        # Empty kv sequences at row 0, after a tile edge, and at the end,
        # some with real queries.
        self._check(
            num_heads=2,
            num_kv_heads=2,
            q_lengths=[64, 37, 200, 0, 256, 129],
            kv_lengths=[0, 512, 0, 1024, 0, 0],
            max_q_len=256,
            max_kv_len=1100,
            alpha=0.1,
        )

    def test_no_kv_rows(self) -> None:
        # No sequence has kv rows, only slack: out and every grad are zero.
        self._check(
            num_heads=2,
            num_kv_heads=2,
            q_lengths=[256, 37, 0],
            kv_lengths=[0, 0, 0],
            max_q_len=256,
            max_kv_len=1000,
            alpha=0.1,
            slack=21,
        )

    def test_no_queries(self) -> None:
        # No sequence has queries: dk and dv are zero, out has only slack rows.
        self._check(
            num_heads=2,
            num_kv_heads=2,
            q_lengths=[0, 0],
            kv_lengths=[300, 40],
            max_q_len=256,
            max_kv_len=1000,
            alpha=0.1,
            slack=11,
        )

    def _check_zero_rows(self, q_lengths: list[int], kv_lengths: list[int]) -> None:
        """q or k/v with no rows at all: every output is zero."""
        q_offsets, kv_offsets = _offsets(q_lengths), _offsets(kv_lengths)
        q_shape = (int(q_offsets[-1]), 2, D)
        kv_shape = (int(kv_offsets[-1]), 2, D)
        keys = jax.random.split(jax.random.PRNGKey(0), 4)
        inputs = [
            jax.random.normal(key, shape, jnp.float32)
            for key, shape in zip(keys, (q_shape, kv_shape, kv_shape, q_shape))
        ]

        def run(q: Any, k: Any, v: Any, do: Any) -> Any:
            return _forward_and_grads(
                q,
                k,
                v,
                do,
                q_offsets,
                kv_offsets,
                alpha=0.1,
                max_q_len=256,
                max_kv_len=1000,
            )

        lse_shape = (q_shape[0], 2, jca.LANES)
        shapes = (q_shape, lse_shape, q_shape, kv_shape, kv_shape)
        for got, shape in zip(jax.jit(run)(*inputs), shapes):
            self.assertEqual(got.shape, shape)
            np.testing.assert_array_equal(np.asarray(got), 0.0)

    def test_no_kv_rows_at_all(self) -> None:
        self._check_zero_rows([256, 37, 0], [0, 0, 0])

    def test_no_q_rows_at_all(self) -> None:
        self._check_zero_rows([0, 0], [300, 40])


class JaggedCrossAttentionX64Test(JaggedCrossAttentionTest):
    """The same cases with ``jax_enable_x64`` set globally, as production TPU
    runs set it: Python scalars default to f64/i64 there, which Mosaic fails to
    legalize, so the kernels are traced with 32-bit defaults."""

    def setUp(self) -> None:
        super().setUp()
        previous = jax.config.values["jax_enable_x64"]
        jax.config.update("jax_enable_x64", True)
        self.addCleanup(jax.config.update, "jax_enable_x64", previous)

    def test_tpu_lowering(self) -> None:
        """Lowers the forward and backward kernels for TPU at the production
        shapes, f32 q and kv (Pallas to Mosaic; Mosaic's own compile only runs
        on a TPU)."""
        H, rows = 4, 2013
        q_offsets = jnp.asarray([0, 640, 1280, 1280], jnp.int32)
        kv_offsets = jnp.asarray([0, 1500, 1500, 2013], jnp.int32)
        q = jnp.zeros((1280, H, D), jnp.float32)
        kv = jnp.zeros((rows, H, D), jnp.float32)
        kwargs = {"alpha": 0.1, "max_q_len": 640, "max_kv_len": 16384}

        def run(q: Any, k: Any, v: Any, do: Any) -> Any:
            out, lse = jca.jagged_cross_attention_forward(
                q, k, v, q_offsets, kv_offsets, **kwargs
            )
            return (
                out,
                *jca.jagged_cross_attention_backward(
                    do,
                    q,
                    k,
                    v,
                    out,
                    lse,
                    q_offsets,
                    kv_offsets,
                    **kwargs,
                ),
            )

        text = (
            jax.jit(run)
            .trace(q, kv, kv, q)
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
        for name in ("fwd", "dqkv"):
            self.assertIn(f"jagged_cross_attention_{name}", text)
