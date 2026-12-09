# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import itertools
import os
import unittest
from typing import Any
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from parameterized import parameterized
from recir.ops.pallas import batched_rmsnorm as kernel
from recir.torchax.ops import jrmsnorm

_EPS = 1e-6


def _inputs(
    rows: int, heads: int, dim: int, dtype: Any, seed: int = 0
) -> tuple[Any, Any, Any]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, heads, dim)) * 3.0
    x[min(3, rows - 1)] = 0.0
    x[min(5, rows - 1), heads // 2] = 0.0
    weight = 1.0 + 0.5 * rng.standard_normal((heads, dim))
    grad = rng.standard_normal((rows, heads, dim))
    return (
        jnp.asarray(x, dtype),
        jnp.asarray(weight, jnp.float32),
        jnp.asarray(grad, dtype),
    )


def _assert_close(actual: Any, expected: Any) -> None:
    tol = 2e-2 if expected.dtype == jnp.bfloat16 else 2e-5
    np.testing.assert_allclose(
        np.asarray(actual, np.float32),
        np.asarray(expected, np.float32),
        rtol=tol,
        atol=tol,
    )


def _assert_close_sum(actual: Any, expected: Any, dtype: Any) -> None:
    """For a sum over rows: the max error relative to the sum's largest
    magnitude. Two f32 summation orders over 2100 rows differ by ~1e-7 of that
    magnitude, which elementwise atol misreads near zero entries."""
    tol = 2e-2 if dtype == jnp.bfloat16 else 2e-5
    actual = np.asarray(actual, np.float64)
    expected = np.asarray(expected, np.float64)
    scale = max(1.0, float(np.abs(expected).max()))
    np.testing.assert_array_less(np.abs(actual - expected).max(), tol * scale)


def _has_pallas_call(fn: Any, *args: Any) -> bool:
    return "pallas_call" in str(jax.make_jaxpr(fn)(*args))


def _fwd_bwd(x: Any, w: Any, g: Any, silu: bool) -> tuple[Any, ...]:
    y, rstd = jrmsnorm.rmsnorm_fwd(x, w, _EPS, silu)
    return (y, rstd) + jrmsnorm.rmsnorm_backward(g, x, w, rstd, silu)


class BatchedRMSNormKernelTest(unittest.TestCase):
    @parameterized.expand(
        itertools.product(
            # Ragged row counts: one partial block, and many blocks with a
            # partial last one.
            (37, 2100),
            # Both sum paths: D dividing 128 (MXU) and not (lane columns).
            ((1, 32), (4, 32), (33, 32), (32, 192), (33, 192), (3, 48)),
            (jnp.float32, jnp.bfloat16),
            (False, True),
        )
    )
    def test_kernel_matches_xla(
        self, rows: int, shape: tuple[int, int], dtype: Any, silu: bool
    ) -> None:
        heads, dim = shape
        x, weight, grad = _inputs(rows, heads, dim, dtype)

        y_ref, rstd_ref = jrmsnorm.xla_rmsnorm_fwd(x, weight, _EPS, silu)
        dx_ref, dw_ref = jrmsnorm.xla_rmsnorm_backward(grad, x, weight, rstd_ref, silu)
        flat = (rows, heads * dim)
        y, rstd = kernel.rmsnorm_fwd(
            x.reshape(flat), weight, _EPS, silu, interpret=True
        )
        dx, dweight = kernel.rmsnorm_backward(
            grad.reshape(flat), x.reshape(flat), weight, rstd, silu, interpret=True
        )

        self.assertEqual((y.dtype, dx.dtype), (dtype, dtype))
        self.assertEqual((rstd.shape, rstd.dtype), ((rows, heads), jnp.float32))
        self.assertEqual((dweight.shape, dweight.dtype), ((heads, dim), jnp.float32))
        _assert_close(y.reshape(x.shape), y_ref)
        _assert_close(rstd, rstd_ref)
        _assert_close(dx.reshape(x.shape), dx_ref)
        _assert_close_sum(dweight, dw_ref, dtype)

    def test_dweight_is_deterministic(self) -> None:
        x, weight, grad = _inputs(3000, 4, 32, jnp.float32, seed=1)
        flat = (3000, 128)
        _, rstd = kernel.rmsnorm_fwd(x.reshape(flat), weight, _EPS, False, True)
        runs = [
            kernel.rmsnorm_backward(
                grad.reshape(flat), x.reshape(flat), weight, rstd, False, True
            )[1]
            for _ in range(2)
        ]
        np.testing.assert_array_equal(np.asarray(runs[0]), np.asarray(runs[1]))

    def test_flag_off_does_not_use_the_kernel(self) -> None:
        x, weight, grad = _inputs(2048, 32, 192, jnp.bfloat16)
        with mock.patch.dict(os.environ, {"RECIR_RMSNORM_KERNEL": "0"}):
            self.assertFalse(
                _has_pallas_call(
                    lambda x, w, g: _fwd_bwd(x, w, g, True), x, weight, grad
                )
            )

    @parameterized.expand([((32, 192),), ((4, 32),), ((33, 192),)])
    def test_flag_on_matches_xla_across_devices(self, shape: tuple[int, int]) -> None:
        self.assertEqual(len(jax.devices()), 2)
        heads, dim = shape
        x, weight, grad = _inputs(2 * 3 * 50, heads, dim, jnp.float32, seed=2)
        x = x.reshape(2, 150, heads, dim)
        grad = grad.reshape(2, 150, heads, dim)

        expected = _fwd_bwd(x, weight, grad, True)
        with mock.patch.dict(os.environ, {"RECIR_RMSNORM_KERNEL": "1"}):
            self.assertTrue(
                _has_pallas_call(
                    lambda x, w, g: _fwd_bwd(x, w, g, True), x, weight, grad
                )
            )
            actual = jax.jit(lambda x, w, g: _fwd_bwd(x, w, g, True))(x, weight, grad)

        for a, e in zip(actual, expected):
            self.assertEqual((a.shape, a.dtype), (e.shape, e.dtype))
            _assert_close(a, e)

    def test_flag_on_falls_back_where_the_kernel_does_not_apply(self) -> None:
        cases = [
            # Head width below the kernel's minimum.
            _inputs(64, 4, 8, jnp.float32)[:2],
            # Head width a multiple of 128.
            _inputs(64, 2, 256, jnp.float32)[:2],
            # Rows not divisible by the device count.
            _inputs(63, 4, 32, jnp.float32)[:2],
            # Unsupported dtype.
            tuple(a.astype(jnp.float16) for a in _inputs(64, 4, 32, jnp.float32)[:2]),
        ]
        with mock.patch.dict(os.environ, {"RECIR_RMSNORM_KERNEL": "1"}):
            for x, weight in cases:
                self.assertFalse(
                    _has_pallas_call(
                        lambda x, w: jrmsnorm.rmsnorm_fwd(x, w, _EPS, False),
                        x,
                        weight,
                    )
                )
