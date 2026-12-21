# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from generative_recommenders.common import HammerKernel
from generative_recommenders.modules.action_encoder import ActionEncoder
from generative_recommenders.ops.pytorch.pt_position import (
    pytorch_add_timestamp_positional_embeddings,
)
from parameterized import parameterized
from recir.examples.dlrmv3.torchtpu import tpu_kernels

# Row lengths with an empty row and a row longer than MAX_LEN (truncated).
LENGTHS = [3, 0, 7, 1, 5]
MAX_LEN = 4
DIM = 6
GR_ACTION_ENCODER_FORWARD = ActionEncoder.forward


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


class ConcatSplitTest(unittest.TestCase):
    """GR's jagged concat and split as recir's ops, against a per-row cat."""

    LEFT = [3, 0, 7, 0, 2]
    RIGHT = [1, 2, 0, 0, 4]

    def test_concat_and_split_match_per_row_cat(self) -> None:
        torch.manual_seed(0)
        left = torch.randn(sum(self.LEFT), DIM, requires_grad=True)
        right = torch.randn(sum(self.RIGHT), DIM, requires_grad=True)
        off_l, off_r = _offsets(self.LEFT, torch.int32), _offsets(self.RIGHT)
        expected = torch.cat(
            [
                part
                for b in range(len(self.LEFT))
                for part in (
                    left[off_l[b] : off_l[b + 1]],
                    right[off_r[b] : off_r[b + 1]],
                )
            ]
        )
        grad = torch.randn_like(expected)
        exp_l, exp_r = torch.autograd.grad(expected, (left, right), grad)

        actual = tpu_kernels.concat_2D_jagged_jagged(
            left, right, max(self.LEFT), max(self.RIGHT), off_l, off_r
        )
        act_l, act_r = torch.autograd.grad(actual, (left, right), grad)

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(act_l, exp_l, rtol=0, atol=0)
        torch.testing.assert_close(act_r, exp_r, rtol=0, atol=0)

        merged = expected.detach().requires_grad_()
        split_l, split_r = tpu_kernels.split_2D_jagged_jagged(
            0, merged, off_l, off_r, total_len_right=right.shape[0]
        )
        torch.testing.assert_close(split_l, left, rtol=0, atol=0)
        torch.testing.assert_close(split_r, right, rtol=0, atol=0)
        (split_grad,) = torch.autograd.grad((split_l, split_r), merged, (exp_l, exp_r))
        torch.testing.assert_close(split_grad, grad, rtol=0, atol=0)


class RecirKernelsTest(unittest.TestCase):
    """The TorchTPU kernels of recir's concat and split match recir's own."""

    LEFT = [3, 0, 7, 0, 2]
    RIGHT = [1, 2, 0, 0, 4]

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.left = torch.randn(sum(self.LEFT), DIM)
        self.right = torch.randn(sum(self.RIGHT), DIM)
        self.off_l, self.off_r = _offsets(self.LEFT), _offsets(self.RIGHT)

    @parameterized.expand(
        [("both", True, True), ("no_left", False, True), ("no_right", True, False)]
    )
    def test_concat(self, _: str, has_left: bool, has_right: bool) -> None:
        left = self.left if has_left else self.left[:0]
        right = self.right if has_right else self.right[:0]
        n = self.left.shape[0] + self.right.shape[0] + 3

        actual = tpu_kernels.concat_2d_jagged(left, self.off_l, right, self.off_r, n)

        expected = torch.ops.recir.concat_2d_jagged(
            left, self.off_l, right, self.off_r, n
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_split(self) -> None:
        values = torch.randn(self.left.shape[0] + self.right.shape[0] + 3, DIM)
        a, b = self.left.shape[0] + 2, self.right.shape[0] + 1

        actual = tpu_kernels.split_2d_jagged(values, self.off_l, self.off_r, a, b)

        expected = torch.ops.recir.split_2d_jagged(values, self.off_l, self.off_r, a, b)
        for x, y in zip(actual, expected):
            torch.testing.assert_close(x, y, rtol=0, atol=0)


class PositionalEmbeddingsTest(unittest.TestCase):
    # GR's version needs num_targets and every sequence no longer than MAX_LEN.
    LENGTHS = [3, 0, 4, 1, 2]

    @parameterized.expand([("sqrt", "sqrt", 0), ("log_contextual", "log", 2)])
    def test_matches_gr(
        self, _: str, time_bucket_fn: str, max_contextual_seq_len: int
    ) -> None:
        torch.manual_seed(0)
        offsets = _offsets(self.LENGTHS)
        seq = torch.randn(sum(self.LENGTHS), DIM).bfloat16().requires_grad_()
        pos = torch.randn(MAX_LEN + 2, DIM, requires_grad=True)
        ts = torch.randn(DIM + 1, DIM, requires_grad=True)
        kwargs = {
            "seq_offsets": offsets,
            "timestamps": torch.randint(0, 10**6, (sum(self.LENGTHS),)),
            "max_seq_len": MAX_LEN,
            "max_contextual_seq_len": max_contextual_seq_len,
            "seq_lengths": torch.tensor(self.LENGTHS),
            "num_targets": torch.tensor([1, 0, 2, 0, 1]),
            "interleave_targets": False,
            "time_bucket_fn": time_bucket_fn,
        }
        results = []
        for fn in (
            pytorch_add_timestamp_positional_embeddings,
            tpu_kernels.add_timestamp_positional_embeddings,
        ):
            out = fn(seq_embeddings=seq, pos_embeddings=pos, ts_embeddings=ts, **kwargs)
            grads = torch.autograd.grad(out, (seq, pos, ts), torch.ones_like(out))
            results.append((out, *grads))
        for expected, actual in zip(*results):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class ActionEncoderTest(unittest.TestCase):
    def test_matches_gr(self) -> None:
        torch.manual_seed(0)
        encoder = ActionEncoder(
            action_embedding_dim=4,
            action_feature_name="actions",
            action_weights=[1, 2, 4],
            watchtime_feature_name="watchtime",
            watchtime_to_action_thresholds_and_weights=[(10, 8)],
        )
        encoder.recursive_setattr("_hammer_kernel", HammerKernel.PYTORCH)
        uih, targets = [3, 0, 2, 1], [1, 2, 0, 1]
        rows = sum(uih)
        kwargs = {
            "max_uih_len": max(uih),
            "max_targets": max(targets),
            "uih_offsets": _offsets(uih),
            "target_offsets": _offsets(targets),
            "seq_embeddings": torch.randn(rows + sum(targets), DIM),
            "seq_payloads": {
                "actions": torch.randint(0, 8, (rows,)),
                "watchtime": torch.randint(0, 20, (rows,)),
            },
        }
        params = (
            encoder._action_embedding_table,
            encoder._target_action_embedding_table,
        )
        grad = torch.randn(rows + sum(targets), encoder.output_embedding_dim)
        results = []
        for forward in (GR_ACTION_ENCODER_FORWARD, tpu_kernels.action_encoder_forward):
            out = forward(encoder, **kwargs)
            grads = torch.autograd.grad(out, params, grad)
            results.append((out, *grads))
        (out, *grads), (expected_out, *expected_grads) = results[1], results[0]
        torch.testing.assert_close(out, expected_out, rtol=0, atol=0)
        # The table gradients sum over the rows in a different order.
        for actual, expected in zip(grads, expected_grads):
            torch.testing.assert_close(actual, expected)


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
