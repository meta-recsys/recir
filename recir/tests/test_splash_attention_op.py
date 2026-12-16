# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""CPU/Meta tests for the recir::splash_attention op.

Covers the plain-torch half (no JAX): the eager fallback matches stock SDPA and
the fake kernel propagates the right shape. The TPU lowering (jsplash_attention.py
-> Splash Pallas kernel) is exercised on the chip, not here.
"""

from __future__ import annotations

import unittest

import recir.ops.splash_attention_op  # noqa: F401 -- registers recir::splash_attention
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode


class SplashAttentionOpTest(unittest.TestCase):
    def test_cpu_fallback_matches_sdpa(self) -> None:
        torch.manual_seed(0)
        q = torch.randn(1, 4, 128, 32)
        k = torch.randn(1, 4, 128, 32)
        v = torch.randn(1, 4, 128, 32)
        out = torch.ops.recir.splash_attention(q, k, v)
        ref = F.scaled_dot_product_attention(q, k, v)
        self.assertEqual(out.shape, ref.shape)
        self.assertTrue(torch.allclose(out, ref, atol=1e-5))

    def test_propagates_meta_output_shape_dtype_and_device(self) -> None:
        q = torch.empty(2, 8, 256, 64, device="meta")
        out = torch.ops.recir.splash_attention(q, q, q)
        self.assertEqual(tuple(out.shape), (2, 8, 256, 64))
        self.assertEqual(out.device.type, "meta")
        self.assertEqual(out.dtype, q.dtype)

    def test_propagates_output_shape_for_different_value_width(self) -> None:
        # Q: [2 batches, 8 heads, 16 queries, 64 channels per head].
        # K/V: [1 batch, 8 heads, 32 keys, 64 (K) or 128 (V) channels].
        q = torch.empty(2, 8, 16, 64)
        k = torch.empty(1, 8, 32, 64)
        v = torch.empty(1, 8, 32, 128)
        eager_output = torch.ops.recir.splash_attention(q, k, v)
        meta_output = torch.ops.recir.splash_attention(
            q.to("meta"), k.to("meta"), v.to("meta")
        )
        self.assertEqual(eager_output.shape, (2, 8, 16, 128))
        self.assertEqual(meta_output.shape, eager_output.shape)
        self.assertEqual(meta_output.dtype, eager_output.dtype)
        self.assertEqual(meta_output.device.type, "meta")

    def test_broadcasts_query_batch_in_fake_output(self) -> None:
        # Q supplies one batch; K/V supply two. All have [4 heads, 16 tokens,
        # 32 channels per head].
        query = torch.zeros(1, 4, 16, 32)
        key_value = torch.zeros(2, 4, 16, 32)
        eager_output = torch.ops.recir.splash_attention(query, key_value, key_value)
        meta_output = torch.ops.recir.splash_attention(
            query.to("meta"), key_value.to("meta"), key_value.to("meta")
        )
        self.assertEqual(eager_output.shape, (2, 4, 16, 32))
        self.assertEqual(meta_output.shape, eager_output.shape)

    def test_preserves_fake_output_strides_for_transposed_queries(self) -> None:
        # Swap the token and head axes to make [2 batches, 4 heads, 16 tokens,
        # 32 channels per head] noncontiguous, as in the Flux2 host trace.
        query = torch.zeros(2, 16, 4, 32).transpose(1, 2)
        eager_output = torch.ops.recir.splash_attention(query, query, query)
        with FakeTensorMode() as mode:
            fake_query = mode.from_tensor(query)
            fake_output = torch.ops.recir.splash_attention(
                fake_query, fake_query, fake_query
            )
        self.assertFalse(eager_output.is_contiguous())
        self.assertEqual(fake_output.stride(), eager_output.stride())

    def test_shard_mode_accepted_and_ignored_off_tpu(self) -> None:
        # Q/K/V: [1 batch, 4 heads, 128 tokens, 32 channels per head].
        torch.manual_seed(0)
        q = torch.randn(1, 4, 128, 32)
        expected = F.scaled_dot_product_attention(q, q, q)
        for shard_mode in ("none", "batch", "head"):
            with self.subTest(shard_mode=shard_mode):
                output = torch.ops.recir.splash_attention(q, q, q, shard_mode)
                torch.testing.assert_close(output, expected)
