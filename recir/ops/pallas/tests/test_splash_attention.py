# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""CPU parity test for the Splash attention wrapper.

Runs the vendored Splash Pallas kernel under ``interpret=True`` (the CPU
emulator) at toy shapes and checks it against a plain einsum-softmax reference.
``interpret`` is far too slow for the real 8704x32 shapes -- those only ever run
on the chip -- but the kernel logic is identical, so toy shapes exercise it.
"""

from __future__ import annotations

import inspect
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
from parameterized import parameterized
from recir.ops.pallas.splash_attention import splash_attention


def _compute_full_attention_reference(
    q: jax.Array, k: jax.Array, v: jax.Array
) -> jax.Array:
    # Non-causal, no-mask scaled dot-product attention -- the formula Splash
    # replaces (mirrors recir's _sdpa_reference without the zero bias).
    scale = 1.0 / (q.shape[-1] ** 0.5)
    weights = jnp.einsum("bhqd,bhkd->bhqk", q, k) * scale
    weights = jax.nn.softmax(weights, axis=-1)
    return jnp.einsum("bhqk,bhkd->bhqd", weights, v)


def _compute_causal_attention_reference(
    q: jax.Array, k: jax.Array, v: jax.Array
) -> jax.Array:
    # Causal SDPA: query i attends only to keys 0..i (lower triangle).
    scale = 1.0 / (q.shape[-1] ** 0.5)
    weights = jnp.einsum("bhqd,bhkd->bhqk", q, k) * scale
    seq = q.shape[2]
    causal = jnp.tril(jnp.ones((seq, seq), dtype=bool))
    weights = jnp.asarray(jnp.where(causal, weights, -jnp.inf))
    weights = jax.nn.softmax(weights, axis=-1)
    return jnp.einsum("bhqk,bhkd->bhqd", weights, v)


class SplashAttentionParityTest(unittest.TestCase):
    def test_matches_full_attention_reference_on_cpu(self) -> None:
        batch, heads, seq, head_dim = 1, 4, 512, 128
        key_q, key_k, key_v = jax.random.split(jax.random.PRNGKey(0), 3)
        q = jax.random.normal(key_q, (batch, heads, seq, head_dim), jnp.float32)
        k = jax.random.normal(key_k, (batch, heads, seq, head_dim), jnp.float32)
        v = jax.random.normal(key_v, (batch, heads, seq, head_dim), jnp.float32)

        out = splash_attention(q, k, v, block_q=128, block_kv=128, interpret=True)
        ref = _compute_full_attention_reference(q, k, v)

        self.assertEqual(out.shape, ref.shape)
        max_diff = float(jnp.max(jnp.abs(out.astype(jnp.float32) - ref)))
        self.assertLess(max_diff, 2e-2, f"max abs diff {max_diff}")

    def test_causal_mask_matches_reference(self) -> None:
        # mask="causal" exercises the _MASK_BUILDERS lookup end-to-end; if the
        # CausalMask constructor were wrong this build+run would fail here.
        batch, heads, seq, head_dim = 1, 4, 512, 128
        key_q, key_k, key_v = jax.random.split(jax.random.PRNGKey(1), 3)
        q = jax.random.normal(key_q, (batch, heads, seq, head_dim), jnp.float32)
        k = jax.random.normal(key_k, (batch, heads, seq, head_dim), jnp.float32)
        v = jax.random.normal(key_v, (batch, heads, seq, head_dim), jnp.float32)

        out = splash_attention(
            q, k, v, mask="causal", block_q=128, block_kv=128, interpret=True
        )
        ref = _compute_causal_attention_reference(q, k, v)

        self.assertEqual(out.shape, ref.shape)
        max_diff = float(jnp.max(jnp.abs(out.astype(jnp.float32) - ref)))
        self.assertLess(max_diff, 2e-2, f"max abs diff {max_diff}")

    def test_head_slice_matches_unsharded_slice(self) -> None:
        # The property head-parallel TP relies on: running the kernel on a SLICE of
        # the heads reproduces the matching slice of the whole-head run. Inside the
        # TP shard_map the kernel gets exactly this -- the local heads and nothing
        # else -- and sizes both its grid and its mask from them.
        batch, heads, seq, head_dim = 1, 4, 512, 128
        shards = 2
        per_shard = heads // shards
        key_q, key_k, key_v = jax.random.split(jax.random.PRNGKey(2), 3)
        q = jax.random.normal(key_q, (batch, heads, seq, head_dim), jnp.float32)
        k = jax.random.normal(key_k, (batch, heads, seq, head_dim), jnp.float32)
        v = jax.random.normal(key_v, (batch, heads, seq, head_dim), jnp.float32)

        whole = splash_attention(q, k, v, block_q=128, block_kv=128, interpret=True)

        pieces = []
        for shard in range(shards):
            lo, hi = shard * per_shard, (shard + 1) * per_shard
            pieces.append(
                splash_attention(
                    q[:, lo:hi],
                    k[:, lo:hi],
                    v[:, lo:hi],
                    block_q=128,
                    block_kv=128,
                    interpret=True,
                )
            )
        stitched = jnp.concatenate(pieces, axis=1)

        self.assertEqual(stitched.shape, whole.shape)
        max_diff = float(jnp.max(jnp.abs(stitched - whole)))
        self.assertLess(max_diff, 1e-5, f"max abs diff {max_diff}")

    def test_rejects_unknown_mask(self) -> None:
        q = jnp.zeros((1, 4, 512, 128), jnp.float32)
        with self.assertRaises(ValueError):
            splash_attention(
                q, q, q, mask="nonsense", block_q=128, block_kv=128, interpret=True
            )

    def test_rejects_indivisible_block(self) -> None:
        q = jnp.zeros((1, 4, 512, 128), jnp.float32)
        with self.assertRaises(ValueError):
            splash_attention(q, q, q, block_q=100, block_kv=100, interpret=True)

    def test_rejects_mask_sharding_options(self) -> None:
        # Q/K/V: [1 batch, 4 local heads, 512 tokens, 128 channels per head].
        query = jnp.zeros((1, 4, 512, 128), jnp.float32)
        signature = inspect.signature(splash_attention)
        with self.assertRaisesRegex(TypeError, "head_shards"):
            signature.bind(query, query, query, head_shards=2)
        with self.assertRaisesRegex(TypeError, "q_seq_shards"):
            signature.bind(query, query, query, q_seq_shards=2)

    @parameterized.expand(
        [
            (name, shape)
            for name in ("K", "V")
            for shape in (
                (2, 4, 512, 128),
                (1, 8, 512, 128),
                (1, 4, 1024, 128),
                (1, 4, 512, 64),
            )
        ]
    )
    def test_rejects_mismatched_operand_shape_before_kernel_build(
        self, name: str, shape: tuple[int, ...]
    ) -> None:
        """Reject each K/V batch, head, sequence or channel mismatch without a kernel."""
        query = jnp.zeros((1, 4, 512, 128), jnp.float32)
        wrong = jnp.zeros(shape, jnp.float32)
        key = wrong if name == "K" else query
        value = wrong if name == "V" else query
        with (
            patch("recir.ops.pallas.splash_attention._build_splash_kernel") as build,
            self.assertRaisesRegex(ValueError, f"{name} must have the same shape as Q"),
        ):
            splash_attention(q=query, k=key, v=value, interpret=True)
        build.assert_not_called()

    @parameterized.expand([(name, rank) for name in ("Q", "K", "V") for rank in (3, 5)])
    def test_rejects_wrong_operand_rank_before_kernel_build(
        self, name: str, rank: int
    ) -> None:
        """Reject rank-three/five Q, K or V before constructing mask/kernel metadata."""
        valid = jnp.zeros((1, 4, 512, 128), jnp.float32)
        wrong_shape = (4, 512, 128) if rank == 3 else (1, 1, 4, 512, 128)
        wrong = jnp.zeros(wrong_shape, jnp.float32)
        query = wrong if name == "Q" else valid
        key = wrong if name == "K" else valid
        value = wrong if name == "V" else valid
        message = (
            "Q must have rank 4"
            if name == "Q"
            else f"{name} must have the same shape as Q"
        )
        with (
            patch("recir.ops.pallas.splash_attention._build_splash_kernel") as build,
            self.assertRaisesRegex(ValueError, message),
        ):
            splash_attention(q=query, k=key, v=value, interpret=True)
        build.assert_not_called()

    @parameterized.expand(
        [(name, dtype) for name in ("K", "V") for dtype in ("bfloat16", "float16")]
    )
    def test_rejects_mismatched_operand_dtype_before_kernel_build(
        self, name: str, dtype: str
    ) -> None:
        """Reject independent K/V bf16 or f16 against f32 Q without a kernel."""
        query = jnp.zeros((1, 4, 512, 128), jnp.float32)
        wrong = jnp.zeros(query.shape, jnp.dtype(dtype))
        key = wrong if name == "K" else query
        value = wrong if name == "V" else query
        with (
            patch("recir.ops.pallas.splash_attention._build_splash_kernel") as build,
            self.assertRaisesRegex(ValueError, f"{name} must have the same dtype as Q"),
        ):
            splash_attention(q=query, k=key, v=value, interpret=True)
        build.assert_not_called()

    def test_matching_bfloat16_inputs_preserve_cpu_parity(self) -> None:
        """Run the real kernel for matching bf16 [1,2,128,128] inputs, not a mock."""
        keys = jax.random.split(jax.random.PRNGKey(7), 3)
        query, key, value = [
            jax.random.normal(seed, (1, 2, 128, 128), jnp.bfloat16) for seed in keys
        ]
        result = splash_attention(
            q=query, k=key, v=value, block_q=128, block_kv=128, interpret=True
        )
        reference = _compute_full_attention_reference(q=query, k=key, v=value)
        self.assertEqual(result.shape, query.shape)
        self.assertEqual(result.dtype, query.dtype)
        self.assertLess(
            float(jnp.max(jnp.abs(result.astype(jnp.float32) - reference))), 2e-2
        )
