# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from parameterized import parameterized
from recir.examples.dlrmv3.torchtpu import tpu_kernels

# Row lengths with an empty row and a row longer than MAX_LEN (truncated).
LENGTHS = [3, 0, 7, 1, 5]
MAX_LEN = 4
DIM = 6


def _offsets(lengths: list[int], dtype: torch.dtype = torch.int64) -> torch.Tensor:
    return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=dtype)


class FbgemmParityTest(unittest.TestCase):
    """Each kernel matches fbgemm's CPU kernel of the same op."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.total = sum(LENGTHS)

    @parameterized.expand([("int64", torch.int64), ("int32", torch.int32)])
    def test_jagged_to_padded_dense_forward(self, _: str, dtype: torch.dtype) -> None:
        values = torch.randn(self.total, DIM)
        offsets = [_offsets(LENGTHS, dtype)]

        actual = tpu_kernels.jagged_to_padded_dense_forward(
            values, offsets, [MAX_LEN], -1.0
        )

        expected = torch.ops.fbgemm.jagged_to_padded_dense_forward(
            values, offsets, [MAX_LEN], -1.0
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_jagged_to_padded_dense_forward_empty_values(self) -> None:
        values = torch.randn(0, DIM)
        offsets = [_offsets([0, 0])]

        actual = tpu_kernels.jagged_to_padded_dense_forward(values, offsets, [MAX_LEN])

        torch.testing.assert_close(actual, torch.zeros(2, MAX_LEN, DIM))

    def test_dense_to_jagged_forward(self) -> None:
        dense = torch.randn(len(LENGTHS), MAX_LEN, DIM)
        offsets = [_offsets(LENGTHS)]

        actual = tpu_kernels.dense_to_jagged_forward(dense, offsets, self.total)

        expected = torch.ops.fbgemm.dense_to_jagged_forward(dense, offsets, self.total)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_dense_to_jagged_forward_infers_total(self) -> None:
        dense = torch.randn(len(LENGTHS), MAX_LEN, DIM)
        offsets = [_offsets(LENGTHS)]

        actual = tpu_kernels.dense_to_jagged_forward(dense, offsets)

        self.assertEqual(actual.shape, (self.total, DIM))

    def test_jagged_to_padded_dense_backward(self) -> None:
        grad = torch.randn(len(LENGTHS), MAX_LEN, DIM)
        offsets = [_offsets(LENGTHS)]

        actual = tpu_kernels.jagged_to_padded_dense_backward(grad, offsets, self.total)

        expected = torch.ops.fbgemm.jagged_to_padded_dense_backward(
            grad, offsets, self.total
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @parameterized.expand(
        [
            ("1d_int64", (5,), torch.int64),
            ("1d_int32", (5,), torch.int32),
            ("2d_int64", (3, 4), torch.int64),
        ]
    )
    def test_asynchronous_complete_cumsum(
        self, _: str, shape: tuple[int, ...], dtype: torch.dtype
    ) -> None:
        t = torch.randint(0, 9, shape, dtype=dtype)

        actual = tpu_kernels.asynchronous_complete_cumsum(t)

        expected = torch.ops.fbgemm.asynchronous_complete_cumsum(t)
        self.assertEqual(actual.dtype, expected.dtype)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_jagged_index_select_and_add(self) -> None:
        lengths = torch.tensor(LENGTHS)
        indices = torch.tensor([2, 0, 2, 4, 1])
        values = torch.randn(self.total, DIM)
        input_offsets = lengths.cumsum(0)
        output_offsets = lengths[indices].cumsum(0)
        num_out = int(output_offsets[-1])

        selected = tpu_kernels.jagged_index_select_2d_forward_v2(
            values, indices, input_offsets, output_offsets, num_out
        )
        # The backward's argument order: the selected rows' offsets come first.
        added = tpu_kernels.jagged_index_add_2d_forward_v2(
            selected, indices, output_offsets, input_offsets, self.total, num_out
        )

        torch.testing.assert_close(
            selected,
            torch.ops.fbgemm.jagged_index_select_2d_forward_v2(
                values, indices, input_offsets, output_offsets, num_out
            ),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            added,
            torch.ops.fbgemm.jagged_index_add_2d_forward_v2(
                selected, indices, output_offsets, input_offsets, self.total, num_out
            ),
        )

    def test_unsupported_shapes_raise(self) -> None:
        offsets = _offsets(LENGTHS)
        with self.assertRaises(NotImplementedError):
            tpu_kernels.jagged_to_padded_dense_forward(
                torch.randn(self.total, DIM), [offsets, offsets], [MAX_LEN, MAX_LEN]
            )
        with self.assertRaises(NotImplementedError):
            tpu_kernels.asynchronous_complete_cumsum(torch.zeros(2, 2, 2))


class RegisterTest(unittest.TestCase):
    def test_register_fills_missing_kernels_once(self) -> None:
        has_kernel = torch._C._dispatch_has_kernel_for_dispatch_key

        first = tpu_kernels.register("PrivateUse1")
        second = tpu_kernels.register("PrivateUse1")

        for name in tpu_kernels.fbgemm_kernels():
            self.assertTrue(has_kernel(f"fbgemm::{name}", "PrivateUse1"))
        self.assertIn("fbgemm::jagged_to_padded_dense_forward", first)
        self.assertIn("AutocastPrivateUse1:aten::layer_norm", first)
        self.assertTrue(has_kernel("aten::layer_norm", "AutocastPrivateUse1"))
        self.assertEqual(second, [])


class AutocastFp32Test(unittest.TestCase):
    @parameterized.expand([("eager", False), ("compiled", True)])
    def test_layer_norm_runs_in_fp32_under_autocast(
        self, _: str, compiled: bool
    ) -> None:
        lib = torch.library.Library("aten", "IMPL")
        self.addCleanup(lib._destroy)
        for name in tpu_kernels.autocast_fp32_ops():
            op = getattr(torch.ops.aten, name)
            lib.impl(name, tpu_kernels.autocast_fp32(op, "AutocastCPU"), "AutocastCPU")
        torch.manual_seed(0)
        linear, norm = torch.nn.Linear(DIM, DIM), torch.nn.LayerNorm(DIM)
        x = torch.randn(5, DIM)

        def forward(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                hidden = linear(x)
                return hidden, norm(hidden)

        if compiled:
            forward = torch.compile(forward, backend="aot_eager", fullgraph=True)
        hidden, out = forward(x)

        self.assertEqual(hidden.dtype, torch.bfloat16)
        self.assertEqual(out.dtype, torch.float32)
        torch.testing.assert_close(out, norm(hidden.float()))
