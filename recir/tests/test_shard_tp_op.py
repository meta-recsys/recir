# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Check the plain-Torch sharding markers without importing JAX."""

from __future__ import annotations

import functools
import sys
import unittest
import warnings

import recir.ops.seq_embedding_op  # noqa: F401 -- registers the legacy marker
import recir.ops.shard_tp_op  # noqa: F401 -- registers the TP marker
import torch
from parameterized import parameterized
from torch._subclasses.fake_tensor import FakeTensorMode


class ShardTpOpTest(unittest.TestCase):
    """Check both marker schemas, storage isolation and differentiation."""

    @parameterized.expand([("batch", None), ("tp_batch", 0), ("tp_heads", 1)])
    def test_preserve_values_without_aliasing(self, name: str, dim: int | None) -> None:
        # Use [B, H, D] = [2, 8, 16] float32 CPU activations with a strided view.
        x = torch.arange(256, dtype=torch.float32).reshape(2, 16, 8).transpose(1, 2)
        out = (
            torch.ops.recir.shard_batch0(x)
            if dim is None
            else torch.ops.recir.shard_tp(x, dim)
        )
        self.assertTrue(torch.equal(out, x))
        self.assertEqual(out.stride(), x.stride())
        self.assertNotEqual(
            out.untyped_storage().data_ptr(), x.untyped_storage().data_ptr()
        )
        out.zero_()
        self.assertTrue(
            torch.equal(
                x,
                torch.arange(256, dtype=torch.float32)
                .reshape(2, 16, 8)
                .transpose(1, 2),
            )
        )

    @parameterized.expand([("batch", None), ("tp", 1)])
    def test_match_torch_schema_and_autograd(self, name: str, dim: int | None) -> None:
        # Use [B, H] = [2, 3] float64 CPU activations for numerical gradient checks.
        x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
        marker = (
            torch.ops.recir.shard_batch0.default
            if dim is None
            else torch.ops.recir.shard_tp.default
        )
        args = (x,) if dim is None else (x, dim)
        self.assertIsNone(marker._schema.returns[0].alias_info)
        results = torch.library.opcheck(marker, args)
        self.assertTrue(all(result == "SUCCESS" for result in results.values()))
        checked_marker = marker if dim is None else functools.partial(marker, dim=dim)
        self.assertTrue(torch.autograd.gradcheck(checked_marker, (x,)))
        self.assertTrue(torch.autograd.gradgradcheck(checked_marker, (x,)))
        with warnings.catch_warnings(record=True) as captured:
            marker(*args).square().sum().backward()
        self.assertEqual(captured, [])
        torch.testing.assert_close(x.grad, 2 * x.detach())

    def test_preserve_meta_and_fake_metadata(self) -> None:
        # Use [B, H, D] = [4, 32, 128] float16 activations on Meta and fake CPU.
        for mode in ("meta", "fake"):
            with self.subTest(mode=mode):
                with FakeTensorMode():
                    x = torch.empty(
                        4,
                        32,
                        128,
                        dtype=torch.float16,
                        device="meta" if mode == "meta" else "cpu",
                    )
                    out = torch.ops.recir.shard_tp(x, 1)
                    self.assertEqual(out.shape, x.shape)
                    self.assertEqual(out.device, x.device)
                    self.assertEqual(out.dtype, x.dtype)
                    self.assertEqual(out.requires_grad, x.requires_grad)

    def test_load_without_jax(self) -> None:
        self.assertNotIn("jax", sys.modules)
        self.assertEqual(
            str(torch.ops.recir.shard_batch0.default._schema),
            "recir::shard_batch0(Tensor x) -> Tensor",
        )
        self.assertEqual(
            str(torch.ops.recir.shard_tp.default._schema),
            "recir::shard_tp(Tensor x, int dim) -> Tensor",
        )
