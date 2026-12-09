# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
import torch.nn.functional as F
from recir.backends.xla import XLAGSPMDBackend
from recir.passes.concat_row_sums import split_concat_row_sums
from recir.passes.embedding_sums import fuse_embedding_sums
from torch.fx.experimental.proxy_tensor import make_fx


_Three = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _inputs() -> tuple[_Three, _Three, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    t0, t1, t2 = (torch.randn(rows, 6, generator=gen) for rows in (5, 9, 4))
    tables = (t0, t1, t2)
    i0, i1, i2 = (torch.randint(0, t.shape[0], (7,), generator=gen) for t in tables)
    return tables, (i0, i1, i2), torch.randn(7, 6, generator=gen)


def _count(gm: torch.fx.GraphModule, target: object) -> int:
    return sum(1 for node in gm.graph.nodes if node.target == target)


class FuseEmbeddingSumsTest(unittest.TestCase):
    def test_zero_based_and_plain_sums_become_one_op(self) -> None:
        def step(t0, t1, t2, i0, i1, i2, base):
            implicit = torch.zeros_like(base)
            for table, index in ((t0, i0), (t1, i1), (t2, i2)):
                implicit = implicit + F.embedding(index, table)
            # Added to a real tensor afterwards, like the action embeddings.
            out = base + implicit
            return out, F.embedding(i1, t1) + F.embedding(i2, t2)

        tables, indices, base = _inputs()
        gm = make_fx(step, tracing_mode="fake")(*tables, *indices, base)
        self.assertEqual(_count(gm, torch.ops.aten.embedding.default), 5)

        fuse_embedding_sums(gm)

        self.assertEqual(gm.meta["embedding_sum_fusion_count"], 2)
        self.assertEqual(_count(gm, torch.ops.aten.embedding.default), 0)
        self.assertEqual(_count(gm, torch.ops.aten.zeros_like.default), 0)
        fused = [
            node
            for node in gm.graph.nodes
            if node.target == torch.ops.recir.gather_rows_sum.default
        ]
        self.assertEqual([len(node.args[0]) for node in fused], [3, 2])
        for actual, expected in zip(
            gm(*tables, *indices, base), step(*tables, *indices, base)
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_in_place_sums_become_one_op(self) -> None:
        def step(t0, t1, t2, i0, i1, i2, base):
            implicit = torch.zeros_like(base)
            for table, index in ((t0, i0), (t1, i1), (t2, i2)):
                implicit = implicit + F.embedding(index, table)
            return base + implicit

        tables, indices, base = _inputs()
        gm = make_fx(step, tracing_mode="fake")(*tables, *indices, base)
        # The training graph keeps `implicit += ...` as in-place adds.
        for node in gm.graph.nodes:
            if node.target == torch.ops.aten.add.Tensor and node.args[1].target == (
                torch.ops.aten.embedding.default
            ):
                node.target = torch.ops.aten.add_.Tensor
        gm.recompile()

        fuse_embedding_sums(gm)

        self.assertEqual(gm.meta["embedding_sum_fusion_count"], 1)
        self.assertEqual(_count(gm, torch.ops.aten.add_.Tensor), 0)
        torch.testing.assert_close(
            gm(*tables, *indices, base), step(*tables, *indices, base), rtol=0, atol=0
        )

    def test_in_place_add_feeding_the_zeros_is_kept(self) -> None:
        def step(t0, t1, t2, i0, i1, i2, base):
            x = base.clone()
            implicit = torch.zeros_like(x.add_(1.0))
            implicit = implicit + F.embedding(i0, t0) + F.embedding(i1, t1)
            # `x` is read after its in-place add, whose own result is unused.
            return implicit, x * 2

        tables, indices, base = _inputs()
        gm = make_fx(step, tracing_mode="fake")(*tables, *indices, base)
        # Only the zeros_like reads the in-place add's result; `x * 2` reads
        # the tensor it updated.
        for node in gm.graph.nodes:
            if node.target == torch.ops.aten.add_.Tensor:
                for user in list(node.users):
                    if user.target != torch.ops.aten.zeros_like.default:
                        user.replace_input_with(node, node.args[0])
                break
        gm.recompile()
        self.assertEqual(_count(gm, torch.ops.aten.add_.Tensor), 1)

        fuse_embedding_sums(gm)

        self.assertEqual(gm.meta["embedding_sum_fusion_count"], 1)
        self.assertEqual(_count(gm, torch.ops.aten.add_.Tensor), 1)
        for actual, expected in zip(
            gm(*tables, *indices, base), step(*tables, *indices, base)
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_other_sums_are_left_alone(self) -> None:
        def step(t0, t1, t2, i0, i1, i2, base):
            single = F.embedding(i0, t0) + base
            # The first term is not a lookup, so the lookups cannot go first.
            shifted = base + F.embedding(i0, t0) + F.embedding(i1, t1)
            reused = F.embedding(i2, t2)
            return single, shifted, reused + F.embedding(i0, t0), reused * 2

        tables, indices, base = _inputs()
        gm = make_fx(step, tracing_mode="fake")(*tables, *indices, base)
        before = gm.code

        fuse_embedding_sums(gm)

        self.assertEqual(gm.code, before)
        self.assertEqual(gm.meta["embedding_sum_fusion_count"], 0)

    def test_table_gradients_of_one_gradient_become_one_op(self) -> None:
        def step(i0, i1, i2, other, grad, grad2):
            backward = torch.ops.aten.embedding_dense_backward
            return (
                backward(grad, i0, 5, -1, False),
                backward(grad, i1, 9, -1, False),
                backward(grad, i2, 4, -1, False),
                # Another gradient, and other indices shapes, stay apart.
                backward(grad2, i0, 5, -1, False),
                backward(grad, other, 5, -1, False),
            )

        tables, indices, base = _inputs()
        other = indices[0].reshape(7, 1)
        grad2 = base * 2
        gm = make_fx(step, tracing_mode="fake")(*indices, other, base, grad2)
        fuse_embedding_sums(gm)

        self.assertEqual(gm.meta["embedding_grad_fusion_count"], 1)
        fused = [
            node
            for node in gm.graph.nodes
            if node.target == torch.ops.recir.embedding_dense_backward_sums.default
        ]
        self.assertEqual([len(node.args[1]) for node in fused], [3])
        self.assertEqual(_count(gm, torch.ops.aten.embedding_dense_backward.default), 2)
        for actual, expected in zip(
            gm(*indices, other, base, grad2),
            step(*indices, other, base, grad2),
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_backend_adds_the_pass_after_the_concat_row_sum_split(self) -> None:
        self.assertEqual(
            XLAGSPMDBackend(fuse_embedding_sums=True).optimize_passes,
            (fuse_embedding_sums,),
        )
        self.assertEqual(
            XLAGSPMDBackend(
                split_concat_row_sums=True, fuse_embedding_sums=True
            ).optimize_passes,
            (split_concat_row_sums, fuse_embedding_sums),
        )
