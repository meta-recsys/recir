#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest

import recir.ops.jagged_ops
import torch
from functorch import make_fx


class JaggedOpsTest(unittest.TestCase):
    def test_fixed_capacity_split_concat_round_trip_and_backward(self) -> None:
        offsets_left = torch.tensor([0, 1, 3])
        offsets_right = torch.tensor([0, 2, 3])
        values = torch.tensor(
            [[1.0], [10.0], [11.0], [2.0], [3.0], [12.0]],
            requires_grad=True,
        )

        left, right = torch.ops.recir.split_2d_jagged(
            values, offsets_left, offsets_right, 5, 4
        )
        torch.testing.assert_close(
            left, torch.tensor([[1.0], [2.0], [3.0], [0.0], [0.0]])
        )
        torch.testing.assert_close(right, torch.tensor([[10.0], [11.0], [12.0], [0.0]]))

        round_trip = torch.ops.recir.concat_2d_jagged(
            left, offsets_left, right, offsets_right, values.shape[0]
        )
        torch.testing.assert_close(round_trip, values)
        round_trip.sum().backward()
        torch.testing.assert_close(values.grad, torch.ones_like(values))

    def test_fixed_capacity_concat_pads_output_and_gradients(self) -> None:
        offsets_left = torch.tensor([0, 1, 2])
        offsets_right = torch.tensor([0, 2, 2])

        for feature_width in (None, 3):
            with self.subTest(feature_width=feature_width):
                left = torch.tensor([1.0, 2.0, 0.0, 0.0, 0.0])
                right = torch.tensor([10.0, 11.0, 0.0, 0.0])
                expected = torch.tensor([1.0, 10.0, 11.0, 2.0, 0.0, 0.0, 0.0])
                if feature_width is not None:
                    left = left.unsqueeze(1).expand(-1, feature_width).clone()
                    right = right.unsqueeze(1).expand(-1, feature_width).clone()
                    expected = expected.unsqueeze(1).expand(-1, feature_width).clone()
                left.requires_grad_()
                right.requires_grad_()

                actual = torch.ops.recir.concat_2d_jagged(
                    left,
                    offsets_left,
                    right,
                    offsets_right,
                    7,
                )

                torch.testing.assert_close(actual, expected)
                actual.sum().backward()
                expected_left_grad = torch.zeros_like(left)
                expected_left_grad[:2] = 1
                expected_right_grad = torch.zeros_like(right)
                expected_right_grad[:2] = 1
                torch.testing.assert_close(left.grad, expected_left_grad)
                torch.testing.assert_close(right.grad, expected_right_grad)

    def test_fixed_capacity_handles_empty_sides(self) -> None:
        cases = (
            (
                "empty_left",
                torch.tensor([10.0, 11.0, 12.0]),
                torch.tensor([0, 0, 0]),
                torch.tensor([0, 2, 3]),
                0,
                5,
                5,
                torch.empty(0),
                torch.tensor([10.0, 11.0, 12.0, 0.0, 0.0]),
                torch.tensor([10.0, 11.0, 12.0, 0.0, 0.0]),
            ),
            (
                "empty_right",
                torch.tensor([1.0, 2.0, 3.0]),
                torch.tensor([0, 1, 3]),
                torch.tensor([0, 0, 0]),
                5,
                0,
                5,
                torch.tensor([1.0, 2.0, 3.0, 0.0, 0.0]),
                torch.empty(0),
                torch.tensor([1.0, 2.0, 3.0, 0.0, 0.0]),
            ),
            (
                "both_empty",
                torch.empty(0),
                torch.tensor([0, 0, 0]),
                torch.tensor([0, 0, 0]),
                2,
                3,
                4,
                torch.tensor([0.0, 0.0]),
                torch.tensor([0.0, 0.0, 0.0]),
                torch.tensor([0.0, 0.0, 0.0, 0.0]),
            ),
        )
        for (
            name,
            values,
            offsets_left,
            offsets_right,
            left_capacity,
            right_capacity,
            output_capacity,
            expected_left,
            expected_right,
            expected_output,
        ) in cases:
            with self.subTest(name=name):
                left, right = torch.ops.recir.split_2d_jagged(
                    values,
                    offsets_left,
                    offsets_right,
                    left_capacity,
                    right_capacity,
                )
                torch.testing.assert_close(left, expected_left)
                torch.testing.assert_close(right, expected_right)

                output = torch.ops.recir.concat_2d_jagged(
                    left,
                    offsets_left,
                    right,
                    offsets_right,
                    output_capacity,
                )
                torch.testing.assert_close(output, expected_output)

    def test_concat_reads_an_empty_side_as_zeros(self) -> None:
        offsets_left = torch.tensor([0, 1, 3])
        offsets_right = torch.tensor([0, 2, 3])
        right = torch.tensor([[10.0], [11.0], [12.0]])
        left = torch.tensor([[1.0], [2.0], [3.0]])

        empty_left = torch.ops.recir.concat_2d_jagged(
            torch.empty(0, 1), offsets_left, right, offsets_right, 7
        )
        empty_right = torch.ops.recir.concat_2d_jagged(
            left, offsets_left, torch.empty(0, 1), offsets_right, 7
        )

        torch.testing.assert_close(
            empty_left,
            torch.tensor([[0.0], [10.0], [11.0], [0.0], [0.0], [12.0], [0.0]]),
        )
        torch.testing.assert_close(
            empty_right, torch.tensor([[1.0], [0.0], [0.0], [2.0], [3.0], [0.0], [0.0]])
        )

    def test_split_backward_with_one_output_unused(self) -> None:
        offsets_left = torch.tensor([0, 1, 3])
        offsets_right = torch.tensor([0, 2, 3])
        # Combined rows 0, 3 and 4 are left rows; 1, 2 and 5 right rows.
        for used, rows in ((0, [0, 3, 4]), (1, [1, 2, 5])):
            with self.subTest(used=used):
                values = torch.arange(6.0).unsqueeze(1).requires_grad_()

                outputs = torch.ops.recir.split_2d_jagged(
                    values, offsets_left, offsets_right, 5, 4
                )
                outputs[used].sum().backward()

                expected = torch.zeros_like(values)
                expected[rows] = 1.0
                torch.testing.assert_close(values.grad, expected)

    def test_split_accepts_dynamic_output_sizes(self) -> None:
        def round_trip(
            left: torch.Tensor,
            offsets_left: torch.Tensor,
            right: torch.Tensor,
            offsets_right: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            combined = torch.ops.recir.concat_2d_jagged(
                left,
                offsets_left,
                right,
                offsets_right,
            )
            return torch.ops.recir.split_2d_jagged(
                combined,
                offsets_left,
                offsets_right,
                left.shape[0],
                right.shape[0],
            )

        trace_inputs = (
            torch.randn(3, 4),
            torch.tensor([0, 2, 3]),
            torch.randn(2, 4),
            torch.tensor([0, 1, 2]),
        )
        traced = make_fx(round_trip, tracing_mode="symbolic")(*trace_inputs)

        left = torch.randn(5, 4, requires_grad=True)
        right = torch.randn(3, 4, requires_grad=True)
        actual_left, actual_right = traced(
            left,
            torch.tensor([0, 3, 5]),
            right,
            torch.tensor([0, 1, 3]),
        )
        torch.testing.assert_close(actual_left, left)
        torch.testing.assert_close(actual_right, right)

        (actual_left.sum() + actual_right.sum()).backward()
        torch.testing.assert_close(left.grad, torch.ones_like(left))
        torch.testing.assert_close(right.grad, torch.ones_like(right))


def _offsets(lengths: list[int], dtype: torch.dtype = torch.int64) -> torch.Tensor:
    return torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=dtype)


class GatherOnlyKernelsTest(unittest.TestCase):
    LEFT = [3, 0, 7, 0, 2]
    RIGHT = [1, 2, 0, 0, 4]

    def test_concat_and_split_match_per_row_cat(self) -> None:
        torch.manual_seed(0)
        left = torch.randn(sum(self.LEFT), 6)
        right = torch.randn(sum(self.RIGHT), 6)
        off_l, off_r = _offsets(self.LEFT, torch.int32), _offsets(self.RIGHT)
        per_row = torch.cat(
            [
                part
                for b in range(len(self.LEFT))
                for part in (
                    left[off_l[b] : off_l[b + 1]],
                    right[off_r[b] : off_r[b + 1]],
                )
            ]
        )
        expected = torch.cat([per_row, per_row.new_zeros(3, 6)])

        actual = torch.ops.recir.concat_2d_jagged(
            left, off_l, right, off_r, per_row.shape[0] + 3
        )
        split_l, split_r = torch.ops.recir.split_2d_jagged(
            actual, off_l, off_r, left.shape[0], right.shape[0]
        )

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(split_l, left, rtol=0, atol=0)
        torch.testing.assert_close(split_r, right, rtol=0, atol=0)

    def test_dense_to_jagged_leaves_rows_past_max_len_zero(self) -> None:
        lengths, max_len = [3, 0, 5, 1], 4
        offsets = _offsets(lengths)
        dense = torch.randn(len(lengths), max_len, 2)
        expected = torch.zeros(sum(lengths), 2)
        for b, n in enumerate(lengths):
            kept = min(n, max_len)
            start = int(offsets[b])
            expected[start : start + kept] = dense[b, :kept]

        actual, _ = torch.ops.recir.dense_to_jagged(dense, [offsets], sum(lengths))

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_jagged_to_padded_dense_of_empty_values_is_padding(self) -> None:
        actual = torch.ops.recir.jagged_to_padded_dense(
            torch.zeros(0, 2), [_offsets([0, 0])], [3], -1.0
        )

        torch.testing.assert_close(actual, torch.full((2, 3, 2), -1.0))

    def test_kernels_move_rows_without_searchsorted_or_scatter(self) -> None:
        off_l, off_r = _offsets(self.LEFT), _offsets(self.RIGHT)
        left, right = torch.randn(sum(self.LEFT), 4), torch.randn(sum(self.RIGHT), 4)
        dense = torch.randn(len(self.LEFT), 7, 4)
        calls = {
            "concat": lambda: recir.ops.jagged_ops.concat_2d_jagged(
                left, off_l, right, off_r
            ),
            "split": lambda: recir.ops.jagged_ops.split_2d_jagged(
                torch.cat([left, right]), off_l, off_r, left.shape[0], right.shape[0]
            ),
            "dense_to_jagged": lambda: recir.ops.jagged_ops.dense_to_jagged_forward(
                dense, [off_l], sum(self.LEFT)
            ),
            "jagged_to_padded_dense": (
                lambda: recir.ops.jagged_ops.jagged_to_padded_dense_forward(
                    left, [off_l], [7]
                )
            ),
        }
        for name, call in calls.items():
            targets = {
                str(n.target)
                for n in make_fx(call)().graph.nodes
                if n.op == "call_function"
            }
            banned = {t for t in targets if "searchsorted" in t or "index_put" in t}
            self.assertEqual(banned, set(), name)
