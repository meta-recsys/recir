# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The fused HSTU input preprocessing kernels against plain JAX, in interpret mode."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from recir.ops.pallas.hstu_preprocess import (
    hstu_preprocess_bwd,
    hstu_preprocess_fwd,
    hstu_preprocess_reference,
)

_EPS = 1e-6


def _rel(a: jax.Array, b: jax.Array) -> float:
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


class HstuPreprocessTest(unittest.TestCase):
    # 300 rows over 128-row tiles: the last tile is partial.
    ROWS, DIM, TILE, WIDTHS = 300, 256, 128, (256, 256, 128, 128)

    def _inputs(self) -> tuple[jax.Array, ...]:
        k = jax.random.split(jax.random.PRNGKey(0), 7)
        total = sum(self.WIDTHS)
        x = jax.random.normal(k[0], (self.ROWS, self.DIM)).astype(jnp.bfloat16)
        lw = (1 + 0.1 * jax.random.normal(k[1], (self.DIM,))).astype(jnp.bfloat16)
        lb = (0.1 * jax.random.normal(k[2], (self.DIM,))).astype(jnp.bfloat16)
        w = (jax.random.normal(k[3], (self.DIM, total)) / 16).astype(jnp.bfloat16)
        b = (0.1 * jax.random.normal(k[4], (total,))).astype(jnp.bfloat16)
        grads = jax.random.normal(k[5], (self.ROWS, total)) * 0.01
        res = (jax.random.normal(k[6], (self.ROWS, self.DIM)) * 0.01).astype(
            jnp.bfloat16
        )
        return x, lw, lb, w, b, grads.astype(jnp.bfloat16), res

    def _split(self, a: jax.Array) -> list[jax.Array]:
        offsets = np.cumsum((0,) + self.WIDTHS)
        return [a[:, offsets[i] : offsets[i + 1]] for i in range(len(self.WIDTHS))]

    def test_forward_matches_reference(self) -> None:
        x, lw, lb, w, b, _, _ = self._inputs()
        pieces = hstu_preprocess_fwd(
            x,
            lw,
            lb,
            w,
            b,
            eps=_EPS,
            widths=self.WIDTHS,
            rows=self.TILE,
            interpret=True,
        )
        expected = hstu_preprocess_reference(
            x, lw, lb, w, b, eps=_EPS, widths=self.WIDTHS
        )
        for got, want in zip(pieces, expected):
            self.assertEqual(got.shape, want.shape)
            self.assertLess(_rel(got, want), 1e-2)

    def test_backward_matches_reference_gradients(self) -> None:
        x, lw, lb, w, b, grads, res = self._inputs()

        def forward(x: jax.Array, *params: jax.Array) -> jax.Array:
            pieces = hstu_preprocess_reference(
                x.astype(jnp.float32), *params, eps=_EPS, widths=self.WIDTHS
            )
            return jnp.concatenate(pieces, axis=1)

        f32 = [t.astype(jnp.float32) for t in (x, lw, lb, w, b)]
        _, vjp = jax.vjp(forward, *f32)
        dx, dlw, dlb, dw, db = vjp(grads.astype(jnp.float32))
        for residual in (None, res):
            with self.subTest(residual=residual is not None):
                got = hstu_preprocess_bwd(
                    self._split(grads),
                    x,
                    lw,
                    lb,
                    w,
                    residual,
                    eps=_EPS,
                    rows=self.TILE,
                    interpret=True,
                )
                want_dx = dx if residual is None else dx + res.astype(jnp.float32)
                for name, got_, want in zip(
                    ("dx", "dlw", "dlb", "dw", "db"), got, (want_dx, dlw, dlb, dw, db)
                ):
                    with self.subTest(name):
                        self.assertEqual(got_.shape, want.shape)
                        self.assertLess(_rel(got_, want), 1e-2)
