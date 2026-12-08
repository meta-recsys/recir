# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The fused HSTU output prologue kernels against plain JAX, in interpret mode.

Interpret mode does not emulate the hardware PRNG's bits, so the dropout mask
itself is checked on TPU; here dropout only has to run.
"""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from recir.ops.pallas.hstu_postproc import (
    hstu_postproc_bwd,
    hstu_postproc_fwd,
    hstu_postproc_reference,
    keep_scale,
    keep_threshold,
)

_EPS = 1e-6


def _inputs(rows: int, dim: int) -> tuple[jax.Array, ...]:
    k = jax.random.split(jax.random.PRNGKey(0), 5)
    x = (jax.random.normal(k[0], (rows, dim)) * 0.05).astype(jnp.bfloat16)
    u = jax.random.normal(k[1], (rows, dim)).astype(jnp.bfloat16)
    w = (1 + 0.1 * jax.random.normal(k[2], (dim,))).astype(jnp.bfloat16)
    b = (0.1 * jax.random.normal(k[3], (dim,))).astype(jnp.bfloat16)
    g = (jax.random.normal(k[4], (rows, 3 * dim)) * 0.01).astype(jnp.bfloat16)
    return x, u, w, b, g


def _rel(a: jax.Array, b: jax.Array) -> float:
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


class HstuPostprocTest(unittest.TestCase):
    # 300 rows over 128-row tiles: the last tile is partial.
    ROWS, DIM, TILE = 300, 256, 128

    def test_forward_matches_reference(self) -> None:
        x, u, w, b, _ = _inputs(self.ROWS, self.DIM)
        y = hstu_postproc_fwd(
            x, u, w, b, 7, eps=_EPS, keep_prob=1.0, rows=self.TILE, interpret=True
        )
        expected = hstu_postproc_reference(x, u, w, b, eps=_EPS)
        self.assertEqual(y.shape, (self.ROWS, 3 * self.DIM))
        self.assertLess(_rel(y, expected), 1e-3)

    def test_backward_matches_reference_gradients(self) -> None:
        x, u, w, b, g = _inputs(self.ROWS, self.DIM)
        dx, du, dw, db = hstu_postproc_bwd(
            g, x, u, w, b, 7, eps=_EPS, keep_prob=1.0, rows=self.TILE, interpret=True
        )
        _, vjp = jax.vjp(
            lambda x, u, w, b: hstu_postproc_reference(x, u, w, b, eps=_EPS).astype(
                jnp.float32
            ),
            x,
            u,
            w.astype(jnp.float32),
            b.astype(jnp.float32),
        )
        expected = vjp(g.astype(jnp.float32))
        for name, got, want in zip(
            ("dx", "du", "dw", "db"), (dx, du, dw, db), expected
        ):
            with self.subTest(name):
                self.assertLess(_rel(got, want), 1e-3)

    def test_dropout_runs(self) -> None:
        x, u, w, b, g = _inputs(self.ROWS, self.DIM)
        y = hstu_postproc_fwd(
            x, u, w, b, 7, eps=_EPS, keep_prob=0.9, rows=self.TILE, interpret=True
        )
        grads = hstu_postproc_bwd(
            g, x, u, w, b, 7, eps=_EPS, keep_prob=0.9, rows=self.TILE, interpret=True
        )
        self.assertEqual(y.shape, (self.ROWS, 3 * self.DIM))
        self.assertEqual([t.shape for t in grads[:2]], [x.shape, u.shape])

    def test_keep_threshold_and_scale_match_the_hash_dropout(self) -> None:
        # recir/torchax/ops/jrandom.py: round(f32(p) * 65536), and noise / p.
        self.assertEqual(keep_threshold(0.9), 58982)
        self.assertEqual(keep_scale(0.9), float(np.float32(1) / np.float32(0.9)))
