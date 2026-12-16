# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import recir.ops.packed_jagged_ops  # noqa: F401
import torch
from recir.backends.xla import XLAGSPMDBackend
from recir.passes.packed_concat import fuse_packed_concat, fuse_packed_pair_add
from torch.fx.experimental.proxy_tensor import make_fx

_OPS = torch.ops.recir


def _inputs() -> tuple[torch.Tensor, ...]:
    gen = torch.Generator().manual_seed(0)
    blocks = [torch.randn(9, w, generator=gen) for w in (128, 256, 128)]
    weights = torch.randn(2, 512, 3, generator=gen)
    bias = torch.randn(2, 3, generator=gen)
    grad = torch.randn(9, 3, generator=gen)
    return (*blocks, weights, bias, torch.tensor([0, 4, 9]), grad)


def _count(gm: torch.fx.GraphModule, target: object) -> int:
    return sum(1 for node in gm.graph.nodes if node.target == target)


class FusePackedConcatTest(unittest.TestCase):
    def test_projection_of_a_concat_reads_the_blocks(self) -> None:
        def step(a, b, c, w, bias, offsets, grad):
            x = torch.cat([a, b, c], dim=1)
            y = _OPS.packed_jagged_bmm_add(x, w, bias, offsets, 3)
            dx, dw, db = _OPS.packed_jagged_bmm_add_backward(
                grad, x, w, bias, offsets, 3
            )
            return y, dx[:, :128], dx[:, 128:384], dx[:, 384:], dw, db

        inputs = _inputs()
        gm = make_fx(step, tracing_mode="fake")(*inputs)

        fuse_packed_concat(gm)

        self.assertEqual(gm.meta["packed_concat_fusion_count"], 1)
        self.assertEqual(_count(gm, torch.ops.aten.cat.default), 0)
        self.assertEqual(_count(gm, _OPS.packed_jagged_bmm_add_cat.default), 1)
        self.assertEqual(_count(gm, _OPS.packed_jagged_bmm_add_cat_backward.default), 1)
        for actual, expected in zip(gm(*inputs), step(*inputs)):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_other_uses_of_the_concat_are_left_alone(self) -> None:
        def step(a, b, c, w, bias, offsets, grad):
            x = torch.cat([a, b, c], dim=1)
            y = _OPS.packed_jagged_bmm_add(x, w, bias, offsets, 3)
            dx, dw, db = _OPS.packed_jagged_bmm_add_backward(
                grad, x, w, bias, offsets, 3
            )
            # A slice across two blocks, and a second reader of the concat.
            return y, dx[:, 64:256], dw, db, x.sum()

        inputs = _inputs()
        for drop_reader in (False, True):
            if drop_reader:
                step_fn = lambda *a: step(*a)[:4]  # noqa: E731
            else:
                step_fn = step
            gm = make_fx(step_fn, tracing_mode="fake")(*inputs)
            before = gm.code

            fuse_packed_concat(gm)

            self.assertEqual(gm.code, before)
            self.assertEqual(gm.meta["packed_concat_fusion_count"], 0)

    def test_backend_adds_the_pass(self) -> None:
        self.assertEqual(
            XLAGSPMDBackend(fuse_packed_concat=True).optimize_passes,
            (fuse_packed_concat,),
        )

    def test_backend_adds_the_pair_pass_after_the_concat_pass(self) -> None:
        self.assertEqual(
            XLAGSPMDBackend(
                fuse_packed_concat=True, fuse_packed_pair=True
            ).optimize_passes,
            (fuse_packed_concat, fuse_packed_pair_add),
        )


def _pair_inputs() -> tuple[torch.Tensor, ...]:
    gen = torch.Generator().manual_seed(1)
    blocks = [torch.randn(9, w, generator=gen) for w in (128, 256)]
    other = torch.randn(9, 128, generator=gen)
    wa = torch.randn(2, 384, 3, generator=gen)
    wb = torch.randn(2, 128, 3, generator=gen)
    ba, bb = torch.randn(2, 3, generator=gen), torch.randn(2, 3, generator=gen)
    return (*blocks, other, wa, ba, wb, bb, torch.tensor([0, 4, 9]))


class FusePackedPairAddTest(unittest.TestCase):
    def test_sum_of_two_projections_is_one_pair(self) -> None:
        def step(a, b, c, wa, ba, wb, bb, offsets):
            ya = _OPS.packed_jagged_bmm_add_cat([a, b], wa, ba, offsets, 3)
            yb = _OPS.packed_jagged_bmm_add(c, wb, bb, offsets, 3)
            return ya + yb

        inputs = _pair_inputs()
        gm = make_fx(step, tracing_mode="fake")(*inputs)

        fuse_packed_pair_add(gm)

        self.assertEqual(gm.meta["packed_pair_fusion_count"], 1)
        self.assertEqual(_count(gm, _OPS.packed_jagged_bmm_add_pair.default), 1)
        self.assertEqual(_count(gm, _OPS.packed_jagged_bmm_add_cat.default), 0)
        self.assertEqual(_count(gm, _OPS.packed_jagged_bmm_add.default), 0)
        torch.testing.assert_close(gm(*inputs), step(*inputs), rtol=0, atol=0)

    def test_two_backwards_of_one_gradient_are_one_pair(self) -> None:
        def step(a, b, c, wa, ba, wb, bb, offsets, grad):
            da, db_, dwa, dba = _OPS.packed_jagged_bmm_add_cat_backward(
                grad, [a, b], wa, ba, offsets, 3
            )
            dc, dwb, dbb = _OPS.packed_jagged_bmm_add_backward(
                grad, c, wb, bb, offsets, 3
            )
            return da, db_, dc, dwa, dba, dwb, dbb

        inputs = (*_pair_inputs(), torch.randn(9, 3))
        gm = make_fx(step, tracing_mode="fake")(*inputs)

        fuse_packed_pair_add(gm)

        self.assertEqual(gm.meta["packed_pair_backward_fusion_count"], 1)
        self.assertEqual(
            _count(gm, _OPS.packed_jagged_bmm_add_pair_backward.default), 1
        )
        self.assertEqual(_count(gm, _OPS.packed_jagged_bmm_add_cat_backward.default), 0)
        self.assertEqual(_count(gm, _OPS.packed_jagged_bmm_add_backward.default), 0)
        for got, want in zip(gm(*inputs), step(*inputs)):
            torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_a_pair_fed_by_an_earlier_pairs_gradient_is_fused_too(self) -> None:
        def step(a, b, c, wa, ba, wb, bb, offsets, grad, w3, b3, w4, b4):
            da, db_, dwa, dba = _OPS.packed_jagged_bmm_add_cat_backward(
                grad, [a, b], wa, ba, offsets, 3
            )
            dc, dwb, dbb = _OPS.packed_jagged_bmm_add_backward(
                grad, c, wb, bb, offsets, 3
            )
            # The second pair's gradient is an output of the first.
            dx, dw3, db3 = _OPS.packed_jagged_bmm_add_backward(
                dc, a, w3, b3, offsets, 3
            )
            dy, dw4, db4 = _OPS.packed_jagged_bmm_add_backward(
                dc, c, w4, b4, offsets, 3
            )
            return da, db_, dwa, dba, dwb, dbb, dx, dw3, db3, dy, dw4, db4

        gen = torch.Generator().manual_seed(2)
        extra = (
            torch.randn(2, 128, 128, generator=gen),
            torch.randn(2, 128, generator=gen),
            torch.randn(2, 128, 128, generator=gen),
            torch.randn(2, 128, generator=gen),
        )
        inputs = (*_pair_inputs(), torch.randn(9, 3, generator=gen), *extra)
        gm = make_fx(step, tracing_mode="fake")(*inputs)

        fuse_packed_pair_add(gm)

        self.assertEqual(gm.meta["packed_pair_backward_fusion_count"], 2)
        for got, want in zip(gm(*inputs), step(*inputs)):
            torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_projections_read_elsewhere_or_over_other_offsets_are_left_alone(
        self,
    ) -> None:
        def shared(a, b, c, wa, ba, wb, bb, offsets):
            ya = _OPS.packed_jagged_bmm_add_cat([a, b], wa, ba, offsets, 3)
            yb = _OPS.packed_jagged_bmm_add(c, wb, bb, offsets, 3)
            return ya + yb, yb.sum()

        def other_offsets(a, b, c, wa, ba, wb, bb, offsets):
            ya = _OPS.packed_jagged_bmm_add_cat([a, b], wa, ba, offsets, 3)
            yb = _OPS.packed_jagged_bmm_add(c, wb, bb, offsets.flip(0), 3)
            return ya + yb

        def doubled(a, b, c, wa, ba, wb, bb, offsets):
            yb = _OPS.packed_jagged_bmm_add(c, wb, bb, offsets, 3)
            return yb + yb

        def other_weight_dtype(a, b, c, wa, ba, wb, bb, offsets):
            ya = _OPS.packed_jagged_bmm_add_cat([a, b], wa, ba, offsets, 3)
            yb = _OPS.packed_jagged_bmm_add(c, wb.double(), bb, offsets, 3)
            return ya + yb

        inputs = _pair_inputs()
        for step in (shared, other_offsets, doubled, other_weight_dtype):
            gm = make_fx(step, tracing_mode="fake")(*inputs)
            before = gm.code

            fuse_packed_pair_add(gm)

            self.assertEqual(gm.code, before)
            self.assertEqual(gm.meta["packed_pair_fusion_count"], 0)
