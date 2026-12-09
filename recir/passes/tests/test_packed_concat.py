# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import recir.ops.packed_jagged_ops  # noqa: F401
import torch
from recir.backends.xla import XLAGSPMDBackend
from recir.passes.packed_concat import fuse_packed_concat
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
