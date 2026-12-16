# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The fused HSTU output prologue kernels against plain JAX, in interpret mode.

Interpret mode does not emulate the hardware PRNG's bits, so the dropout mask
itself is checked on TPU; here dropout only has to run.
"""

import os
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from recir.ops.pallas.hstu_postproc import (
    hstu_postproc_bwd,
    hstu_postproc_fwd,
    hstu_postproc_proj_bwd,
    hstu_postproc_proj_fwd,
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


def _projection_inputs(rows: int, dim: int) -> tuple[jax.Array, ...]:
    k = jax.random.split(jax.random.PRNGKey(1), 3)
    res = jax.random.normal(k[0], (rows, dim)).astype(jnp.bfloat16)
    wo = (jax.random.normal(k[1], (3 * dim, dim)) * 0.05).astype(jnp.bfloat16)
    g = (jax.random.normal(k[2], (rows, dim)) * 0.01).astype(jnp.bfloat16)
    return res, wo, g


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
        for bits in ("32", "16"):
            with (
                self.subTest(bits=bits),
                mock.patch.dict(os.environ, {"RECIR_DROPOUT_MASK_BITS": bits}),
            ):
                y = hstu_postproc_fwd(
                    x,
                    u,
                    w,
                    b,
                    7,
                    eps=_EPS,
                    keep_prob=0.9,
                    rows=self.TILE,
                    interpret=True,
                )
                grads = hstu_postproc_bwd(
                    g,
                    x,
                    u,
                    w,
                    b,
                    7,
                    eps=_EPS,
                    keep_prob=0.9,
                    rows=self.TILE,
                    interpret=True,
                )
                self.assertEqual(y.shape, (self.ROWS, 3 * self.DIM))
                self.assertEqual([t.shape for t in grads[:2]], [x.shape, u.shape])

    def test_projection_matches_the_prologue_kernel_and_a_matmul(self) -> None:
        x, u, w, b, _ = _inputs(self.ROWS, self.DIM)
        res, wo, _ = _projection_inputs(self.ROWS, self.DIM)
        for keep_prob in (1.0, 0.9):
            with self.subTest(keep_prob=keep_prob):
                common = {"eps": _EPS, "keep_prob": keep_prob, "rows": self.TILE}
                out = hstu_postproc_proj_fwd(
                    res, x, u, w, b, wo, 7, **common, interpret=True
                )
                y = hstu_postproc_fwd(x, u, w, b, 7, **common, interpret=True)
                expected = res.astype(jnp.float32) + jnp.dot(
                    y, wo, preferred_element_type=jnp.float32
                )
                self.assertEqual(out.shape, res.shape)
                self.assertLess(_rel(out, expected), 1e-2)

    def test_projection_backward_matches_the_prologue_kernels(self) -> None:
        x, u, w, b, _ = _inputs(self.ROWS, self.DIM)
        _, wo, g = _projection_inputs(self.ROWS, self.DIM)
        for keep_prob in (1.0, 0.9):
            with self.subTest(keep_prob=keep_prob):
                common = {"eps": _EPS, "keep_prob": keep_prob, "rows": self.TILE}
                got = hstu_postproc_proj_bwd(
                    g, x, u, w, b, wo, 7, **common, interpret=True
                )
                y = hstu_postproc_fwd(x, u, w, b, 7, **common, interpret=True)
                expected = (
                    *hstu_postproc_bwd(
                        jnp.dot(g, wo.T), x, u, w, b, 7, **common, interpret=True
                    ),
                    jnp.dot(y.T, g, preferred_element_type=jnp.float32),
                )
                for name, got_, want in zip(
                    ("dx", "du", "dw", "db", "dwo"), got, expected
                ):
                    with self.subTest(name):
                        self.assertEqual(got_.shape, want.shape)
                        self.assertLess(_rel(got_, want), 1e-2)

    def test_tanh_silu_moves_results_at_rounding_level(self) -> None:
        x, u, w, b, _ = _inputs(self.ROWS, self.DIM)
        res, wo, g = _projection_inputs(self.ROWS, self.DIM)
        common = {"eps": _EPS, "keep_prob": 1.0, "rows": self.TILE}
        results = {}
        for value in ("0", "1"):
            env = {"RECIR_HSTU_POSTPROC_TANH_SILU": value}
            with mock.patch.dict(os.environ, env):
                results[value] = (
                    hstu_postproc_proj_fwd(
                        res, x, u, w, b, wo, 7, **common, interpret=True
                    ),
                    *hstu_postproc_proj_bwd(
                        g, x, u, w, b, wo, 7, **common, interpret=True
                    ),
                )
        for name, tanh, logistic in zip(
            ("out", "dx", "du", "dw", "db", "dwo"), results["1"], results["0"]
        ):
            with self.subTest(name):
                self.assertLess(_rel(tanh, logistic), 1e-3)
        with mock.patch.dict(os.environ, {"RECIR_HSTU_POSTPROC_TANH_SILU": "2"}):
            with self.assertRaisesRegex(ValueError, "TANH_SILU"):
                hstu_postproc_proj_fwd(res, x, u, w, b, wo, 7, **common, interpret=True)

    def test_without_silu_matches_reference(self) -> None:
        # GR's mul_u_activation_type="none" form: cat([u, x, u * norm(x)]).
        x, u, w, b, g = _inputs(self.ROWS, self.DIM)
        common = {"eps": _EPS, "keep_prob": 1.0, "rows": self.TILE, "silu": False}
        y = hstu_postproc_fwd(x, u, w, b, 7, **common, interpret=True)
        reference = hstu_postproc_reference(x, u, w, b, eps=_EPS, silu=False)
        self.assertLess(_rel(y, reference), 1e-3)
        grads = hstu_postproc_bwd(g, x, u, w, b, 7, **common, interpret=True)
        _, vjp = jax.vjp(
            lambda x, u, w, b: hstu_postproc_reference(
                x, u, w, b, eps=_EPS, silu=False
            ).astype(jnp.float32),
            x,
            u,
            w.astype(jnp.float32),
            b.astype(jnp.float32),
        )
        for name, got, want in zip(
            ("dx", "du", "dw", "db"), grads, vjp(g.astype(jnp.float32))
        ):
            with self.subTest(name):
                self.assertLess(_rel(got, want), 1e-3)
        res, wo, g_out = _projection_inputs(self.ROWS, self.DIM)
        out = hstu_postproc_proj_fwd(res, x, u, w, b, wo, 7, **common, interpret=True)
        expected = res.astype(jnp.float32) + jnp.dot(
            y, wo, preferred_element_type=jnp.float32
        )
        self.assertLess(_rel(out, expected), 1e-2)
        got = hstu_postproc_proj_bwd(g_out, x, u, w, b, wo, 7, **common, interpret=True)
        expected_grads = (
            *hstu_postproc_bwd(
                jnp.dot(g_out, wo.T), x, u, w, b, 7, **common, interpret=True
            ),
            jnp.dot(y.T, g_out, preferred_element_type=jnp.float32),
        )
        for name, got_, want in zip(
            ("dx", "du", "dw", "db", "dwo"), got, expected_grads
        ):
            with self.subTest(f"proj {name}"):
                self.assertLess(_rel(got_, want), 1e-2)

    def test_keep_threshold_and_scale_match_the_hash_dropout(self) -> None:
        # recir/torchax/ops/jrandom.py: round(f32(p) * 65536), and noise / p.
        self.assertEqual(keep_threshold(0.9), 58982)
        self.assertEqual(keep_scale(0.9), float(np.float32(1) / np.float32(0.9)))

    @unittest.skipUnless(
        jax.devices()[0].platform == "tpu",
        "the masks come from pltpu.prng_random_bits, which interpret mode "
        "does not reproduce bit for bit",
    )
    def test_paired_masks_are_pairwise_independent(self) -> None:
        """Masks 0 and 1 are the two 16-bit halves of one PRNG word, drawn at
        the same element position, and they gate ``silu(u)[r, c]`` and
        ``x[r, c]`` -- the gate and the residual feature of one unit. Dropping
        them together more often than ``p**2`` is the correlation the dropout
        exists to avoid, and no shape assertion can see it."""
        rows, dim, keep_prob = 2048, 512, 0.9
        k = jax.random.split(jax.random.PRNGKey(1), 4)
        # Offset away from zero: a kept element must not be mistaken for a
        # dropped one, and the mask is only observable as an exact zero.
        x = (jax.random.normal(k[0], (rows, dim)) * 0.05 + 1.0).astype(jnp.bfloat16)
        u = (jax.random.normal(k[1], (rows, dim)) + 2.0).astype(jnp.bfloat16)
        w = (1 + 0.1 * jax.random.normal(k[2], (dim,))).astype(jnp.bfloat16)
        b = (0.1 * jax.random.normal(k[3], (dim,))).astype(jnp.bfloat16)
        with mock.patch.dict(os.environ, {"RECIR_DROPOUT_MASK_BITS": "16"}):
            y = hstu_postproc_fwd(
                x, u, w, b, 7, eps=_EPS, keep_prob=keep_prob, rows=self.TILE
            )
        kept = [
            np.asarray(y[:, i * dim : (i + 1) * dim], np.float32) != 0 for i in range(3)
        ]
        n = rows * dim
        # ~1e6 samples: the standard error of a rate is under 5e-4.
        for i, mask in enumerate(kept):
            with self.subTest(marginal=i):
                self.assertAlmostEqual(mask.mean(), keep_prob, delta=3e-3)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            with self.subTest(pair=(i, j)):
                joint = float((kept[i] & kept[j]).sum()) / n
                self.assertAlmostEqual(joint, keep_prob**2, delta=3e-3)

    def test_keep_threshold_fits_sixteen_bits_just_below_one(self) -> None:
        # A keep probability within 1/65536 of 1 rounds to 65536, which
        # overflows uint32 once shifted up by 16.
        self.assertEqual(int(np.round(np.float32(0.999999) * np.float32(65536))), 65536)
        for keep_prob in (0.999999, 0.9999999, 1.0 - 1e-9):
            with self.subTest(keep_prob=keep_prob):
                threshold = keep_threshold(keep_prob)
                self.assertEqual(threshold, 0xFFFF)
                self.assertLess(threshold << 16, 1 << 32)
