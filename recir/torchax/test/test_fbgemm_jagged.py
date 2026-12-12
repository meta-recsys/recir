# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.


"""Numerical tests for the fbgemm jagged op lowering (torch fallback).

Focus: the scatter-free (gather) ``dense_to_jagged`` lowering in
``recir.lowering.fbgemm_fallback`` -- the ``recir @compile`` /
``SPMD_DECOMP_TABLE`` path used by large TPU training graphs. It replaced an
XLA scatter-add that dominated TPU step time. We verify it against an independent
oracle and via a jagged->padded->jagged round trip (the forward + backward
pattern exercised in training), plus the opt-in uniform fast path.

Also tests the new recir::dense_to_jagged and recir::jagged_to_padded_dense
custom ops with non-uniform offsets (Phase A shard-local implementation).
"""

import contextlib
import os

# Force multiple CPU devices so the multi-device shard_map branch of the
# jagged lowerings is actually exercised by tests below (must be set before
# jax initializes its backend).
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import random
import unittest
from typing import Any
from unittest import mock

# fbgemm_fallback registers the torch.ops.fbgemm op schemas (fbgemm_gpu is not
# loaded in this CPU test env).
import recir.lowering.fbgemm_fallback  # noqa: F401
import recir.ops.jagged_ops  # noqa: F401  # Register custom ops
import torch


def _offsets(lengths: list[int]) -> list[int]:
    o = [0]
    for length in lengths:
        o.append(o[-1] + length)
    return o


def _ref_dense_to_jagged_2d(
    dense: list[list[float]], lengths: list[int], total_l: int
) -> list[float]:
    """Oracle: concatenate the valid prefix of each row, pad to total_l."""
    out: list[float] = []
    for b, length in enumerate(lengths):
        for i in range(length):
            out.append(dense[b][i])
    out = out[:total_l] + [0.0] * max(0, total_l - len(out))
    return out


class RecirJaggedOpsTest(unittest.TestCase):
    """Tests for recir::dense_to_jagged and recir::jagged_to_padded_dense custom ops.

    These ops are the Phase A shard-local implementation that routes fbgemm ops
    through custom ops with shard_map lowerings. Tests verify numerics for
    non-uniform offsets and the single-device short-circuit path.
    """

    def _run_recir_d2j(self, dense: list[list[float]], lengths: list[int]) -> None:
        """Test recir::dense_to_jagged with non-uniform offsets."""
        offsets = _offsets(lengths)
        total_l = offsets[-1]
        dense_t = torch.tensor(dense, dtype=torch.float32)
        off_t = [torch.tensor(offsets, dtype=torch.int32)]

        # Call the custom op
        result, result_offsets = torch.ops.recir.dense_to_jagged(
            dense_t, off_t, total_l
        )

        # Verify against oracle
        want = _ref_dense_to_jagged_2d(dense, lengths, total_l)
        self.assertEqual(
            [round(x, 5) for x in result.tolist()],
            [round(x, 5) for x in want],
        )
        self.assertEqual(result.shape[0], total_l)
        # Offsets should be passed through
        self.assertTrue(torch.equal(result_offsets, off_t[0]))

    def _run_recir_j2pd(
        self,
        jagged: list[list[float]],
        lengths: list[int],
        max_len: int,
    ) -> None:
        """Test recir::jagged_to_padded_dense with non-uniform offsets."""
        offsets = _offsets(lengths)
        jagged_t = torch.tensor(jagged, dtype=torch.float32)
        off_t = [torch.tensor(offsets, dtype=torch.int32)]

        result = torch.ops.recir.jagged_to_padded_dense(jagged_t, off_t, [max_len], 0.0)

        # Verify shape
        B = len(lengths)
        D = len(jagged[0]) if jagged else 0
        self.assertEqual(tuple(result.shape), (B, max_len, D))

        # Verify values match expected padded layout
        for b, length in enumerate(lengths):
            for i in range(length):
                for d in range(D):
                    self.assertAlmostEqual(
                        result[b, i, d].item(),
                        jagged[offsets[b] + i][d],
                        places=5,
                    )
            # Padding should be zero
            for i in range(length, max_len):
                for d in range(D):
                    self.assertAlmostEqual(result[b, i, d].item(), 0.0, places=5)

    def test_non_uniform_d2j(self) -> None:
        """Non-uniform lengths: recir::dense_to_jagged matches oracle."""
        self._run_recir_d2j(
            [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]],
            [2, 4, 1],
        )

    def test_non_uniform_j2pd(self) -> None:
        """Non-uniform lengths: recir::jagged_to_padded_dense pads correctly."""
        jagged = [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
            [7.0, 8.0],
            [9.0, 10.0],
            [11.0, 12.0],
            [13.0, 14.0],
        ]
        # lengths: [2, 3, 2] -> offsets [0, 2, 5, 7]
        self._run_recir_j2pd(jagged, [2, 3, 2], max_len=4)

    def test_zero_length_segments(self) -> None:
        """Zero-length segments handled correctly."""
        self._run_recir_d2j(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            [2, 0, 1],
        )

    def test_single_device_short_circuit(self) -> None:
        """Single-device path produces correct results (no shard_map)."""
        # This tests the CPU fallback which is the single-device path
        dense = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        lengths = [2, 3]
        offsets = _offsets(lengths)
        total_l = offsets[-1]
        dense_t = torch.tensor(dense, dtype=torch.float32)
        off_t = [torch.tensor(offsets, dtype=torch.int32)]

        result, _ = torch.ops.recir.dense_to_jagged(dense_t, off_t, total_l)
        want = _ref_dense_to_jagged_2d(dense, lengths, total_l)
        self.assertEqual(
            [round(x, 5) for x in result.tolist()],
            [round(x, 5) for x in want],
        )

    def test_roundtrip_via_custom_ops(self) -> None:
        """Round-trip through custom ops recovers original values."""
        random.seed(23)
        B = 3
        max_len = 5
        D = 4
        lengths = [2, 4, 1]
        offsets = _offsets(lengths)
        total_l = offsets[-1]

        jagged = [[round(random.random(), 3) for _ in range(D)] for _ in range(total_l)]
        jagged_t = torch.tensor(jagged, dtype=torch.float32)
        off_t = [torch.tensor(offsets, dtype=torch.int32)]

        # jagged -> padded
        padded = torch.ops.recir.jagged_to_padded_dense(jagged_t, off_t, [max_len], 0.0)
        self.assertEqual(tuple(padded.shape), (B, max_len, D))

        # padded -> jagged (back)
        back, _ = torch.ops.recir.dense_to_jagged(padded, off_t, total_l)
        self.assertEqual(tuple(back.shape), (total_l, D))
        self.assertTrue(
            bool(torch.allclose(back, jagged_t, atol=1e-5)),
            "Custom op round-trip failed",
        )


class GenRecJaggedConcatSplitLoweringTest(unittest.TestCase):
    """generative_recommenders' PyTorch 2D-jagged concat/split need no routing:
    they are static-shape and built from fbgemm jagged<->dense ops, so under
    recir's SPMD decompositions the traced graph holds only recir's shard-local
    jagged ops (forward and backward), and numerics match the recir ops."""

    def _trace(self) -> "Any":
        from generative_recommenders.ops.pytorch import pt_jagged_tensors
        from recir.ops.decompositions import SPMD_DECOMP_TABLE
        from torch.fx.experimental.proxy_tensor import make_fx

        ll, lr = [2, 1, 3], [1, 2, 1]
        max_seq_len = max(a + b for a, b in zip(ll, lr))

        def step(
            vl: torch.Tensor, vr: torch.Tensor, ol: torch.Tensor, orr: torch.Tensor
        ) -> "Any":
            vl = vl.detach().requires_grad_()
            vr = vr.detach().requires_grad_()
            merged = pt_jagged_tensors.pytorch_concat_2D_jagged(
                values_left=vl,
                values_right=vr,
                max_len_left=max(ll),
                max_len_right=max(lr),
                offsets_left=ol,
                offsets_right=orr,
            )
            left, right = pt_jagged_tensors.pytorch_split_2D_jagged(
                max_seq_len=max_seq_len,
                values=merged * 2.0,
                max_len_left=None,
                max_len_right=None,
                offsets_left=ol,
                offsets_right=orr,
                total_len_left=sum(ll),
                total_len_right=sum(lr),
            )
            grads = torch.autograd.grad(left.sum() + right.square().sum(), (vl, vr))
            return merged, left, right, *grads

        D = 4
        args = (
            torch.randn(sum(ll), D),
            torch.randn(sum(lr), D),
            torch.tensor(_offsets(ll), dtype=torch.int64),
            torch.tensor(_offsets(lr), dtype=torch.int64),
        )
        gm = make_fx(step, tracing_mode="fake", decomposition_table=SPMD_DECOMP_TABLE)(
            *args
        )
        return gm, args

    def test_traces_to_recir_shard_local_ops(self) -> None:
        gm, _ = self._trace()
        namespaces = {
            n.target.namespace
            for n in gm.graph.nodes
            if n.op == "call_function" and isinstance(n.target, torch._ops.OpOverload)
        }
        self.assertIn("recir", namespaces)
        self.assertNotIn("fbgemm", namespaces)

    def test_numerics_match_recir_ops(self) -> None:
        gm, (vl, vr, ol, orr) = self._trace()
        merged, left, right, g_left, g_right = gm(vl, vr, ol, orr)
        self.assertTrue(
            torch.equal(merged, torch.ops.recir.concat_2d_jagged(vl, ol, vr, orr))
        )
        self.assertTrue(torch.equal(left, 2.0 * vl))
        self.assertTrue(torch.equal(right, 2.0 * vr))
        self.assertTrue(torch.equal(g_left, torch.full_like(vl, 2.0)))
        self.assertTrue(torch.allclose(g_right, 8.0 * vr))


class RecirJaggedOpsMakeFxTest(unittest.TestCase):
    """Regression for 'Mixing fake modes NYI': the register_fake kernels must
    allocate outputs in the ambient fake mode (no new FakeTensorMode). Tracing
    the custom ops under make_fx(tracing_mode='fake') exercises the fake kernels
    the same way recir.trace / make_fx does on the TPU path (the plain CPU tests
    call the impls directly and do NOT catch this)."""

    def test_dense_to_jagged_make_fx_fake(self) -> None:
        from torch.fx.experimental.proxy_tensor import make_fx

        def f(dense: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
            out, _ = torch.ops.recir.dense_to_jagged(
                dense, [offsets], dense.shape[0] * dense.shape[1]
            )
            return out

        dense = torch.randn(3, 4, 8)
        offsets = torch.tensor([0, 4, 8, 12], dtype=torch.int64)
        gm = make_fx(f, tracing_mode="fake")(dense, offsets)
        self.assertTrue(any(n.op == "call_function" for n in gm.graph.nodes))

    def test_jagged_to_padded_dense_make_fx_fake(self) -> None:
        from torch.fx.experimental.proxy_tensor import make_fx

        def f(values: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
            return torch.ops.recir.jagged_to_padded_dense(values, [offsets], [4], 0.0)

        values = torch.randn(12, 8)
        offsets = torch.tensor([0, 4, 8, 12], dtype=torch.int64)
        gm = make_fx(f, tracing_mode="fake")(values, offsets)
        self.assertTrue(any(n.op == "call_function" for n in gm.graph.nodes))

    def test_load_ops_imports_jagged_ops(self) -> None:
        # Regression guard for "torchax Tensors can only do math within the
        # torchax environment": Environment.load_ops() MUST import jagged_ops so
        # the custom-op JAX lowerings register in all_aten_ops before the env
        # snapshots it. Dropped twice already; if it regresses the bench dies
        # ~15 min into a TPU run. Checking the source catches the drop on CPU in
        # ms (constructing the env is unreliable here due to an unrelated
        # aten.prod overload).
        import inspect

        from recir.torchax.tensor import Environment

        src = inspect.getsource(Environment.load_ops)
        self.assertIn(
            "jagged_ops",
            src,
            "Environment.load_ops() must import recir.torchax.ops.jagged_ops so "
            "the recir::dense_to_jagged / jagged_to_padded_dense JAX lowerings "
            "register before the torchax env snapshots all_aten_ops.",
        )


class RecirJaggedOpsMultiDeviceJitTest(unittest.TestCase):
    """Exercises the MULTI-device shard_map branch UNDER jax.jit -- the path the
    TPU bench actually uses. The other tests only hit the single-device
    short-circuit, so they missed every multi-device bug (shard_map shape
    mismatch, int(seq_offsets[-1]) ConcretizationTypeError). XLA_FLAGS at the top
    of this module forces >=2 CPU devices so these run on CI."""

    def _uniform_offsets(self, b: int, length: int) -> "Any":
        import jax.numpy as jnp

        return jnp.arange(0, (b + 1) * length, length, dtype=jnp.int32)

    def test_dense_to_jagged_multidevice_jit(self) -> None:
        import jax
        import jax.numpy as jnp
        from recir.torchax.ops.jagged_ops import _recir_dense_to_jagged

        w = len(jax.devices())
        if w < 2:
            self.skipTest("need >= 2 jax devices")
        b, n, d = 4 * w, 4, 8  # uniform L=n so total_L == b*n, divisible by w
        dense = jnp.arange(b * n * d, dtype=jnp.float32).reshape(b, n, d)
        offs = self._uniform_offsets(b, n)
        total_l: int = b * n

        def f(dense_in: "Any", offs_in: "Any") -> "Any":
            out, _ = _recir_dense_to_jagged(dense_in, [offs_in], total_l)
            return out

        # jit-tracing raises ConcretizationTypeError if the lowering int()'d a
        # traced offset; the >=2-device mesh runs the shard_map branch.
        out = jax.jit(f)(dense, offs)
        self.assertEqual(tuple(out.shape), (total_l, d))

    def test_jagged_to_padded_dense_multidevice_jit(self) -> None:
        import jax
        import jax.numpy as jnp
        from recir.torchax.ops.jagged_ops import _recir_jagged_to_padded_dense

        w = len(jax.devices())
        if w < 2:
            self.skipTest("need >= 2 jax devices")
        b, d = 4 * w, 8
        length: int = 4
        total_l = b * length
        values = jnp.arange(total_l * d, dtype=jnp.float32).reshape(total_l, d)
        offs = self._uniform_offsets(b, length)

        def f(values_in: "Any", offs_in: "Any") -> "Any":
            return _recir_jagged_to_padded_dense(values_in, [offs_in], [length], 0.0)

        out = jax.jit(f)(values, offs)
        self.assertEqual(tuple(out.shape), (b, length, d))

    def test_jagged_to_padded_dense_1d_multidevice_jit(self) -> None:
        # 1D jagged values (mask/timestamp tensors) -> dense [B, max_len].
        # Regression for shard_map "in_specs entry too long" on rank-1 values.
        import jax
        import jax.numpy as jnp
        from recir.torchax.ops.jagged_ops import _recir_jagged_to_padded_dense

        w = len(jax.devices())
        if w < 2:
            self.skipTest("need >= 2 jax devices")
        b = 4 * w
        length: int = 4
        total_l = b * length
        values = jnp.arange(total_l, dtype=jnp.float32)  # rank-1
        offs = self._uniform_offsets(b, length)

        def f(values_in: "Any", offs_in: "Any") -> "Any":
            return _recir_jagged_to_padded_dense(values_in, [offs_in], [length], 0.0)

        out = jax.jit(f)(values, offs)
        self.assertEqual(tuple(out.shape), (b, length))  # dense [B, max_len]

    def test_dense_to_jagged_2d_multidevice_jit(self) -> None:
        # 2D dense [B, N] -> 1D jagged [total_L].
        import jax
        import jax.numpy as jnp
        from recir.torchax.ops.jagged_ops import _recir_dense_to_jagged

        w = len(jax.devices())
        if w < 2:
            self.skipTest("need >= 2 jax devices")
        b, n = 4 * w, 4
        dense = jnp.arange(b * n, dtype=jnp.float32).reshape(b, n)  # rank-2
        offs = self._uniform_offsets(b, n)
        total_l: int = b * n

        def f(dense_in: "Any", offs_in: "Any") -> "Any":
            out, _ = _recir_dense_to_jagged(dense_in, [offs_in], total_l)
            return out

        out = jax.jit(f)(dense, offs)
        self.assertEqual(tuple(out.shape), (total_l,))  # jagged 1D

    def test_concat_split_numerics_multidevice_jit(self) -> None:
        """Numerics for the concat/split lowerings on the production path:
        multi-device shard_map under jax.jit, with
        NON-UNIFORM per-sample lengths.

        Each sample's left/right lengths differ (la=[1,3,2], lb=[2,1,2]), and the
        pattern repeats once per device so every device's local total is equal --
        i.e. the even (batch-sharded) split lands on sample boundaries, the
        precondition the lowering's shard_map relies on. We check the concat
        against an explicit per-sample-interleave oracle (cat(left[b], right[b])
        for each sample b) and that split inverts it. This is what catches a
        flat-concat / flat-split implementation (which would interleave across
        sample boundaries); shape-only tests do not.
        """
        import jax
        import jax.numpy as jnp
        import numpy as np
        from recir.torchax.ops.jagged_ops import (
            _recir_concat_2d_jagged,
            _recir_split_2d_jagged,
        )

        w = len(jax.devices())
        if w < 2:
            self.skipTest("need >= 2 jax devices")
        # per-device-repeating non-uniform lengths -> each device's total equal
        la = np.array([1, 3, 2] * w, dtype=np.int32)
        lb = np.array([2, 1, 2] * w, dtype=np.int32)
        b = la.shape[0]
        ol = np.concatenate([[0], np.cumsum(la)]).astype(np.int32)
        orr = np.concatenate([[0], np.cumsum(lb)]).astype(np.int32)
        tl, tr = int(ol[-1]), int(orr[-1])

        left_capacity = 8
        right_capacity = 8
        output_capacity = 13
        for d in (1, 4):  # 1D and 2D jagged values
            shp_l = (tl,) if d == 1 else (tl, d)
            shp_r = (tr,) if d == 1 else (tr, d)
            vl = np.arange(int(np.prod(shp_l)), dtype=np.float32).reshape(shp_l)
            vr = (np.arange(int(np.prod(shp_r)), dtype=np.float32) + 1000.0).reshape(
                shp_r
            )

            # oracle concat: per-sample [left[i], right[i]] concatenated in order
            parts = []
            for i in range(b):
                parts.append(vl[ol[i] : ol[i + 1]])
                parts.append(vr[orr[i] : orr[i + 1]])
            oracle = np.concatenate(parts, axis=0)

            out = jax.jit(lambda a, b_, c, e: _recir_concat_2d_jagged(a, b_, c, e))(
                jnp.asarray(vl), jnp.asarray(ol), jnp.asarray(vr), jnp.asarray(orr)
            )
            np.testing.assert_allclose(np.asarray(out), oracle)

            left, right = jax.jit(
                lambda v, a, c: _recir_split_2d_jagged(v, a, c, tl, tr)
            )(jnp.asarray(oracle), jnp.asarray(ol), jnp.asarray(orr))
            np.testing.assert_allclose(np.asarray(left), vl)
            np.testing.assert_allclose(np.asarray(right), vr)

            padded_left = np.concatenate(
                [
                    np.pad(
                        vl[device * 6 : (device + 1) * 6],
                        ((0, left_capacity - 6),) + ((0, 0),) * (len(shp_l) - 1),
                    )
                    for device in range(w)
                ]
            )
            padded_right = np.concatenate(
                [
                    np.pad(
                        vr[device * 5 : (device + 1) * 5],
                        ((0, right_capacity - 5),) + ((0, 0),) * (len(shp_r) - 1),
                    )
                    for device in range(w)
                ]
            )
            fixed_out = jax.jit(
                lambda a, b_, c, e: _recir_concat_2d_jagged(
                    a, b_, c, e, output_capacity * w
                )
            )(
                jnp.asarray(padded_left),
                jnp.asarray(ol),
                jnp.asarray(padded_right),
                jnp.asarray(orr),
            )
            actual_per_device = 11
            padded_oracle = np.concatenate(
                [
                    np.pad(
                        oracle[
                            device * actual_per_device : (device + 1)
                            * actual_per_device
                        ],
                        ((0, output_capacity - actual_per_device),)
                        + ((0, 0),) * (len(shp_l) - 1),
                    )
                    for device in range(w)
                ]
            )
            np.testing.assert_allclose(np.asarray(fixed_out), padded_oracle)

            fixed_left, fixed_right = jax.jit(
                lambda v, a, c: _recir_split_2d_jagged(
                    v, a, c, left_capacity * w, right_capacity * w
                )
            )(fixed_out, jnp.asarray(ol), jnp.asarray(orr))
            np.testing.assert_allclose(np.asarray(fixed_left), padded_left)
            np.testing.assert_allclose(np.asarray(fixed_right), padded_right)


class RecirJaggedToPaddedDenseEmptyTest(unittest.TestCase):
    """jagged_to_padded_dense on values with no rows (every segment of length 0, e.g. a
    feature absent from the whole batch): the result is all padding, as dense_to_jagged
    returns no rows for total_L == 0. The gather clamps its indices to the last row,
    which does not exist here."""

    def test_torch_op(self) -> None:
        offs = [torch.zeros(4, dtype=torch.int64)]
        for shape, want in (((0,), (3, 2)), ((0, 5), (3, 2, 5))):
            values = torch.zeros(shape, dtype=torch.float32)
            out = torch.ops.recir.jagged_to_padded_dense(values, offs, [2], -1.0)
            self.assertEqual(tuple(out.shape), want)
            self.assertTrue(bool((out == -1.0).all()))

    def test_jax_kernel_jit(self) -> None:
        import jax
        import jax.numpy as jnp
        from recir.torchax.ops.jagged_ops import _jax_jagged_to_padded_dense_impl

        offs = jnp.zeros(4, dtype=jnp.int32)
        for shape, want in (((0,), (3, 2)), ((0, 5), (3, 2, 5))):
            values = jnp.zeros(shape, dtype=jnp.float32)
            out = jax.jit(
                lambda v, o: _jax_jagged_to_padded_dense_impl(v, [o], [2], -1.0)
            )(values, offs)
            self.assertEqual(tuple(out.shape), want)
            self.assertTrue(bool((out == -1.0).all()))

    def test_multidevice_jit(self) -> None:
        import jax
        import jax.numpy as jnp
        from recir.torchax.ops.jagged_ops import _recir_jagged_to_padded_dense

        w = len(jax.devices())
        if w < 2:
            self.skipTest("need >= 2 jax devices")
        b, d = 2 * w, 4
        values = jnp.zeros((0, d), dtype=jnp.float32)
        offs = jnp.zeros(b + 1, dtype=jnp.int32)
        out = jax.jit(lambda v, o: _recir_jagged_to_padded_dense(v, [o], [3], 0.0))(
            values, offs
        )
        self.assertEqual(tuple(out.shape), (b, 3, d))
        self.assertTrue(bool((out == 0.0).all()))


class RecirConcatJaggedEdgeCaseTest(unittest.TestCase):
    """Empty and zero-length operands for ``_jax_concat_2d_jagged`` -- shapes a
    shard_map shard can legitimately receive. An operand with no rows contributes
    no index space and is skipped rather than concatenated, so it takes a branch
    the common path never reaches. ``test_concat_split_numerics_multidevice_jit``
    keeps every sample non-empty and both operands populated, so it passes clean
    through a bug there: mis-selecting which operand survives fails only
    ``test_empty_left_operand``."""

    def _assert_matches_oracle(self, la: list[int], lb: list[int], d: int) -> None:
        """Compare against a per-sample cat(left[i], right[i]) oracle at width d."""
        import jax.numpy as jnp
        import numpy as np
        from recir.torchax.ops.jagged_ops import _jax_concat_2d_jagged

        ol = np.array(_offsets(la), dtype=np.int32)
        orr = np.array(_offsets(lb), dtype=np.int32)
        tl, tr = int(ol[-1]), int(orr[-1])
        shp_l = (tl,) if d == 1 else (tl, d)
        shp_r = (tr,) if d == 1 else (tr, d)
        vl = np.arange(int(np.prod(shp_l)), dtype=np.float32).reshape(shp_l)
        vr = (np.arange(int(np.prod(shp_r)), dtype=np.float32) + 1000.0).reshape(shp_r)

        parts = []
        for i in range(len(la)):
            parts.append(vl[ol[i] : ol[i + 1]])
            parts.append(vr[orr[i] : orr[i + 1]])
        oracle = np.concatenate(parts, axis=0)

        out = _jax_concat_2d_jagged(
            jnp.asarray(vl),
            jnp.asarray(ol),
            jnp.asarray(vr),
            jnp.asarray(orr),
            tl + tr,
        )
        self.assertEqual(np.asarray(out).shape, oracle.shape)
        np.testing.assert_allclose(np.asarray(out), oracle)

    def test_empty_left_operand(self) -> None:
        for d in (1, 4):
            self._assert_matches_oracle([0, 0, 0], [2, 1, 2], d)

    def test_empty_right_operand(self) -> None:
        for d in (1, 4):
            self._assert_matches_oracle([1, 3, 2], [0, 0, 0], d)

    def test_both_operands_empty(self) -> None:
        for d in (1, 4):
            self._assert_matches_oracle([0, 0], [0, 0], d)

    def test_zero_length_samples(self) -> None:
        for d in (1, 4):
            self._assert_matches_oracle([2, 0, 3, 0], [0, 1, 0, 2], d)

    def test_samples_empty_on_both_sides(self) -> None:
        # Combined length 0 repeats a segment start, so the per-sample jumps
        # land on one index. They telescope, so the scan still resolves to the
        # last segment starting at or before each position.
        for d in (1, 4):
            self._assert_matches_oracle([2, 0, 3], [1, 0, 2], d)
            self._assert_matches_oracle([2, 0, 0, 3], [1, 0, 0, 2], d)

    def test_leading_and_trailing_empty_samples(self) -> None:
        for d in (1, 4):
            self._assert_matches_oracle([0, 2, 0], [0, 3, 0], d)

    def test_single_sample(self) -> None:
        for d in (1, 4):
            self._assert_matches_oracle([3], [2], d)

    def test_trailing_empty_samples_scatter_in_range(self) -> None:
        # Trailing empty samples start at the total length; their scatter
        # index is clipped into a spare slot, never past the buffer.
        import jax
        import jax.numpy as jnp
        from recir.torchax.ops.jagged_ops import _jax_concat_2d_jagged

        self._assert_matches_oracle([2, 0, 0], [1, 0, 0], 4)
        jaxpr = jax.make_jaxpr(
            lambda vl, ol, vr, orr: _jax_concat_2d_jagged(vl, ol, vr, orr, 3)
        )(
            jnp.zeros((2, 4)),
            jnp.asarray([0, 2, 2, 2], jnp.int32),
            jnp.zeros((1, 4)),
            jnp.asarray([0, 1, 1, 1], jnp.int32),
        )
        scatters = [e for e in jaxpr.jaxpr.eqns if e.primitive.name == "scatter-add"]
        self.assertTrue(scatters)
        for eqn in scatters:
            self.assertEqual(
                eqn.params["mode"], jax.lax.GatherScatterMode.PROMISE_IN_BOUNDS
            )

    def test_empty_operand_with_lengths_reads_as_zeros(self) -> None:
        """A split's backward passes an output without a gradient as an empty
        operand whose lengths are still the split's: its rows are zeros. A few
        present rows are scattered into zeros, many gathered and masked."""
        import jax.numpy as jnp
        import numpy as np
        from recir.torchax.ops.jagged_ops import _jax_concat_2d_jagged

        absent = [5, 7, 9]
        for impl in ("gather", "sparsecore_gather", "segment_dma", "output_tile_dma"):
            for present in ([1, 0, 2], [3, 4, 2]):
                for empty_left in (True, False):
                    values = np.arange(sum(present) * 4, dtype=np.float32) + 1.0
                    values = values.reshape(-1, 4)
                    starts = _offsets(present)
                    parts = []
                    for i, length in enumerate(absent):
                        own = values[starts[i] : starts[i + 1]]
                        zeros = np.zeros((length, 4), np.float32)
                        parts += [zeros, own] if empty_left else [own, zeros]
                    oracle = np.concatenate(parts, axis=0)
                    la, lb = (absent, present) if empty_left else (present, absent)
                    empty = np.zeros((0, 4), np.float32)

                    import jax.experimental.pallas.tpu as pltpu

                    dma = impl in ("segment_dma", "output_tile_dma")
                    ctx = (
                        pltpu.force_tpu_interpret_mode()
                        if dma
                        else contextlib.nullcontext()
                    )
                    with (
                        mock.patch.dict(
                            os.environ, {"RECIR_JAGGED_CONCAT_SPLIT_IMPL": impl}
                        ),
                        ctx,
                    ):
                        out = _jax_concat_2d_jagged(
                            jnp.asarray(empty if empty_left else values),
                            jnp.asarray(_offsets(la), jnp.int32),
                            jnp.asarray(values if empty_left else empty),
                            jnp.asarray(_offsets(lb), jnp.int32),
                            oracle.shape[0],
                        )

                    with self.subTest(impl=impl, present=present, left=empty_left):
                        np.testing.assert_array_equal(np.asarray(out), oracle)


class RecirJaggedGradientTest(unittest.TestCase):
    """Independent padding and gradient oracles for the reused movement ops."""

    def test_concat_padding_and_gradients(self) -> None:
        import jax
        import jax.numpy as jnp
        import numpy as np
        from recir.torchax.ops.jagged_ops import (
            _jax_concat_2d_jagged,
            _jax_split_2d_jagged,
        )

        left_offsets = jnp.array([0, 0, 0, 4, 4, 6, 6], dtype=jnp.int32)
        right_offsets = jnp.array([0, 1, 1, 1, 4, 4, 4], dtype=jnp.int32)
        left = jnp.arange(9, dtype=jnp.float32)
        right = jnp.arange(6, dtype=jnp.float32) + 10
        expected = [10, 0, 1, 2, 3, 11, 12, 13, 4, 5, 0, 0, 0, 0]
        with jax.default_device(jax.devices("cpu")[0]):
            result = jax.jit(
                lambda a, b: _jax_concat_2d_jagged(
                    a, left_offsets, b, right_offsets, 14
                )
            )(left, right)
            np.testing.assert_array_equal(result, expected)
            gradients = jax.jit(
                jax.grad(
                    lambda a, b: jnp.sum(
                        _jax_concat_2d_jagged(a, left_offsets, b, right_offsets, 14)
                    ),
                    argnums=(0, 1),
                )
            )(left, right)
        np.testing.assert_array_equal(gradients[0], [1] * 6 + [0] * 3)
        np.testing.assert_array_equal(gradients[1], [1] * 4 + [0] * 2)

    def test_split_matches_oracle_values_and_gradients(self) -> None:
        import jax
        import jax.numpy as jnp
        import numpy as np
        from recir.torchax.ops.jagged_ops import (
            _jax_concat_2d_jagged,
            _jax_split_2d_jagged,
        )

        left_offsets = jnp.array([0, 0, 2, 2, 5], dtype=jnp.int32)
        right_offsets = jnp.array([0, 1, 1, 3, 4], dtype=jnp.int32)
        for dtype in (jnp.float32, jnp.bfloat16):
            values = jnp.arange(13 * 4, dtype=jnp.float32).reshape(13, 4).astype(dtype)

            def oracle(x: Any, dtype: Any = dtype) -> Any:
                left = jnp.concatenate(
                    (x[jnp.array([1, 2, 5, 6, 7])], jnp.zeros((3, 4), dtype))
                )
                right = jnp.concatenate(
                    (x[jnp.array([0, 3, 4, 8])], jnp.zeros((3, 4), dtype))
                )
                return left, right

            def actual(x: Any) -> Any:
                return _jax_split_2d_jagged(x, left_offsets, right_offsets, 8, 7)

            def loss(fn: Any, x: Any) -> Any:
                a, b = fn(x)
                return jnp.sum(jnp.sin(a).astype(jnp.float32)) + jnp.sum(
                    jnp.cos(b).astype(jnp.float32)
                )

            expected = jax.jit(oracle)(values)
            outputs = jax.jit(actual)(values)
            for a, b in zip(outputs, expected):
                np.testing.assert_array_equal(a, b)
            ga = jax.jit(jax.grad(lambda x: loss(actual, x)))(values)
            gb = jax.jit(jax.grad(lambda x: loss(oracle, x)))(values)
            np.testing.assert_array_equal(ga, gb)


def _compact_oracle(dense, lengths, total_l):
    """Concatenate each sequence's valid rows."""
    import numpy as np

    out = np.zeros((total_l,) + dense.shape[2:], dtype=dense.dtype)
    pos = 0
    for i, length in enumerate(lengths):
        out[pos : pos + length] = dense[i, :length]
        pos += int(length)
    return out


class RecirDenseToJaggedOracleTest(unittest.TestCase):
    """dense_to_jagged must match a plain row-by-row compaction."""

    def _check(self, b, n, d, dtype, label, make, rng, ndims=(2, 3), totals=None):
        import jax.numpy as jnp
        import numpy as np
        from recir.torchax.ops.jagged_ops import _jax_dense_to_jagged_forward_impl

        lengths = np.asarray(make(b, n), dtype=np.int32)
        offs = jnp.asarray(np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32))
        packed = int(lengths.sum())
        checked = 0
        for ndim in ndims:
            shape = (b, n) if ndim == 2 else (b, n, d)
            host = np.asarray(
                jnp.asarray(rng.standard_normal(shape).astype(np.float32)).astype(dtype)
            )
            dense = jnp.asarray(host)
            for total_l in totals or (b * n, packed, packed + 3):
                got = np.asarray(
                    _jax_dense_to_jagged_forward_impl(dense, [offs], total_l)
                )
                want = _compact_oracle(host, lengths, total_l)
                msg = f"{label} b={b} n={n} shape={shape} L={total_l}"
                self.assertEqual(got.shape, want.shape, msg)
                np.testing.assert_array_equal(got, want, err_msg=msg)
                checked += 1
        return checked

    def test_matches_oracle(self) -> None:
        import numpy as np

        rng = np.random.default_rng(0)
        patterns = {
            "random": lambda b, n: rng.integers(0, n + 1, size=b),
            "all_full": lambda b, n: np.full(b, n),
            "all_zero": lambda b, n: np.zeros(b, dtype=int),
            "some_zero": lambda b, n: np.where(
                rng.random(b) < 0.4, 0, rng.integers(0, n + 1, size=b)
            ),
            "only_first": lambda b, n: np.array([n] + [0] * (b - 1)),
            "only_last": lambda b, n: np.array([0] * (b - 1) + [n]),
        }
        checked = 0
        for b, n, d in [(5, 7, 4), (1, 3, 2), (8, 1, 16), (3, 9, 1), (65, 13, 8)]:
            for label, make in patterns.items():
                checked += self._check(
                    b, n, d, __import__("jax").numpy.float32, label, make, rng
                )
        self.assertEqual(checked, 180)

    def test_matches_oracle_at_prod_shapes(self) -> None:
        import jax.numpy as jnp
        import numpy as np

        rng = np.random.default_rng(0)
        # Shapes and dtypes taken from the 64-chip trace. The length patterns
        # and total_L variants live in test_matches_oracle, which covers them
        # far more cheaply; what these add is dtype and width coverage.
        cases = [
            (65, 1032, 512, jnp.float32),
            (65, 1032, 896, jnp.float32),
            (65, 1032, 216, jnp.float32),
            (65, 1032, 512, jnp.bfloat16),
            (65, 1042, 512, jnp.bfloat16),
        ]

        def mixed(b, n):
            # Empty, full and partial sequences in one deterministic pass.
            return np.array([(0, n, n // 2)[i % 3] for i in range(b)])

        checked = 0
        for b, n, d, dtype in cases:
            checked += self._check(
                b, n, d, dtype, "mixed", mixed, rng, ndims=(3,), totals=(b * n,)
            )
        self.assertEqual(checked, 5)


class CoScalingJaggedDmaTest(unittest.TestCase):
    """Lane-dense float jagged <-> padded conversions copy with the DMA kernel on
    TPU (forced here, in Pallas interpret mode on CPU) and must equal the gather
    they replace bit for bit. Each op is the other's backward (fbgemm_fallback routes both directions
    here), so this covers forward and backward."""

    @staticmethod
    def _bits(x: "Any") -> "Any":
        import jax.numpy as jnp
        import numpy as np

        if x.dtype == jnp.bfloat16:
            return np.asarray(x.view(jnp.uint16))
        if x.dtype == jnp.float32:
            return np.asarray(x.view(jnp.uint32))
        return np.asarray(x)

    @staticmethod
    def _values(rng: "Any", shape: tuple[int, ...], dtype: "Any") -> "Any":
        import jax.numpy as jnp
        import numpy as np

        if dtype == jnp.int32:
            return jnp.asarray(rng.integers(-1000, 1000, shape), jnp.int32)
        x = rng.standard_normal(shape).astype(np.float32)
        x.reshape(-1)[:: max(1, x.size // 7)] = -0.0  # sign of zero must survive
        return jnp.asarray(x, dtype)

    @staticmethod
    def _dma(dtype: "Any", width: int) -> bool:
        import jax.numpy as jnp

        return dtype in (jnp.float32, jnp.bfloat16) and width % 128 == 0

    @staticmethod
    def _gather() -> "Any":
        """The row gather the DMA path replaced, as the reference."""
        from unittest.mock import patch

        from recir.torchax.ops import jagged_ops

        return patch.object(jagged_ops, "_tile_dma_rows", return_value=False)

    @staticmethod
    def _copy() -> "Any":
        """The DMA path as on TPU, for the arrays it takes there."""
        from unittest.mock import patch

        from recir.torchax.ops import jagged_ops

        return patch.object(
            jagged_ops,
            "_tile_dma_rows",
            side_effect=lambda x: CoScalingJaggedDmaTest._dma(x.dtype, x.shape[-1]),
        )

    def _cases(self) -> "Any":
        import jax.numpy as jnp
        import numpy as np

        rng = np.random.default_rng(0)
        for case in range(12):
            for dtype in (jnp.float32, jnp.bfloat16, jnp.int32):
                b = int(rng.integers(1, 6))
                n = int(rng.integers(1, 300))
                width = (128, 256, 8)[case % 3]  # 8: stays on the gather
                lengths = rng.integers(0, n + 40, size=b)  # some over-length
                lengths[case % b] = 0
                offsets = jnp.asarray(
                    np.concatenate([[0], np.cumsum(lengths)]), jnp.int32
                )
                # >= 1 row: the gather cannot index empty values.
                total = int(lengths.sum()) + int(rng.integers(1, 9))
                yield rng, dtype, b, n, width, offsets, total

    def test_copy_only_on_tpu_unless_disabled(self) -> None:
        from unittest.mock import patch

        import jax
        import jax.numpy as jnp
        from recir.torchax.ops.jagged_ops import (
            _jax_jagged_to_padded_dense_forward,
            _tile_dma_rows,
        )

        x = jnp.zeros((16, 128), jnp.bfloat16)
        offsets = jnp.asarray([0, 5, 16], jnp.int32)
        jaxpr = jax.make_jaxpr(
            lambda v, o: _jax_jagged_to_padded_dense_forward(v, [o], (8,))
        )(x, offsets)
        self.assertNotIn("pallas_call", str(jaxpr))
        with patch.object(jax, "default_backend", return_value="tpu"):
            self.assertTrue(_tile_dma_rows(x))
            self.assertFalse(_tile_dma_rows(x.astype(jnp.int32)))
            self.assertFalse(_tile_dma_rows(jnp.zeros((16, 8), jnp.bfloat16)))
            with patch.dict("os.environ", {"RECIR_JAGGED_PADDED_DMA": "0"}):
                self.assertFalse(_tile_dma_rows(x))
            with patch.dict("os.environ", {"RECIR_JAGGED_PADDED_DMA": "yes"}):
                with self.assertRaises(ValueError):
                    _tile_dma_rows(x)

    def test_jagged_to_padded_dense_bit_exact(self) -> None:
        import jax
        from recir.torchax.ops.jagged_ops import _jax_jagged_to_padded_dense_forward

        for rng, dtype, _, n, width, offsets, total in self._cases():
            values = self._values(rng, (total, width), dtype)

            # A fresh closure per path: jax caches traces per function.
            def f(v: "Any", o: "Any", n: int = n) -> "Any":
                return _jax_jagged_to_padded_dense_forward(v, [o], (n,))

            with self._gather():
                want = jax.jit(f)(values, offsets)
            with self._copy():
                got = jax.jit(lambda v, o: f(v, o))(values, offsets)
                jaxpr = jax.make_jaxpr(lambda v, o: f(v, o))(values, offsets)
            self.assertEqual(self._dma(dtype, width), "pallas_call" in str(jaxpr))
            self.assertEqual(got.dtype, want.dtype)
            self.assertEqual(got.shape, want.shape)
            self.assertTrue((self._bits(got) == self._bits(want)).all())

    def test_dense_to_jagged_bit_exact(self) -> None:
        from unittest.mock import patch

        import jax
        from recir.torchax.ops import jagged_ops
        from recir.torchax.ops.jagged_ops import _jax_dense_to_jagged_forward_impl

        for rng, dtype, b, n, width, offsets, total in self._cases():
            dense = self._values(rng, (b, n, width), dtype)

            def f(x: "Any", o: "Any", total: int = total) -> "Any":
                return _jax_dense_to_jagged_forward_impl(x, [o], total)

            for gather in ("0", "1"):
                env = {"RECIR_DENSE_TO_JAGGED_GATHER": gather}
                with patch.dict("os.environ", env), self._gather():
                    want = jax.jit(lambda x, o: f(x, o))(dense, offsets)
                with (
                    patch.dict("os.environ", env),
                    self._copy(),
                    patch.object(
                        jagged_ops,
                        "copy_jagged_tiled_segments",
                        wraps=jagged_ops.copy_jagged_tiled_segments,
                    ) as dma,
                ):
                    got = jax.jit(lambda x, o: f(x, o))(dense, offsets)
                self.assertEqual(self._dma(dtype, width), dma.called)
                self.assertEqual(got.dtype, want.dtype)
                self.assertTrue((self._bits(got) == self._bits(want)).all())

    def test_multidevice_lowerings_bit_exact(self) -> None:
        from unittest.mock import patch

        import jax
        import jax.numpy as jnp
        import numpy as np
        from recir.torchax.ops.jagged_ops import (
            _recir_dense_to_jagged,
            _recir_jagged_to_padded_dense,
        )

        w = len(jax.devices())
        if w < 2:
            self.skipTest("need >= 2 jax devices")
        rng = np.random.default_rng(1)
        per_device, n, d, local_total = 3, 50, 256, 120
        lengths = np.concatenate(
            [
                (lambda x: np.minimum(x, local_total // per_device))(
                    rng.integers(0, n + 10, per_device)
                )
                for _ in range(w)
            ]
        )
        lengths[1] = 0
        offsets = jnp.asarray(np.concatenate([[0], np.cumsum(lengths)]), jnp.int32)
        values = self._values(rng, (w * local_total, d), jnp.bfloat16)
        dense = self._values(rng, (w * per_device, n, d), jnp.float32)

        def run() -> tuple["Any", "Any"]:
            padded = jax.jit(
                lambda v, o: _recir_jagged_to_padded_dense(v, [o], [n], 0.0)
            )(values, offsets)
            jagged = jax.jit(
                lambda x, o: _recir_dense_to_jagged(x, [o], w * local_total)[0]
            )(dense, offsets)
            return padded, jagged

        with patch.dict("os.environ", {"RECIR_DENSE_TO_JAGGED_GATHER": "1"}):
            with self._gather():
                want = run()
            with self._copy():
                got = run()
                jaxpr = jax.make_jaxpr(
                    lambda v, o: _recir_jagged_to_padded_dense(v, [o], [n], 0.0)
                )(values, offsets)
        self.assertIn("pallas_call", str(jaxpr))
        for g, r in zip(got, want):
            self.assertTrue((self._bits(g) == self._bits(r)).all())

    @staticmethod
    def _np_copy(
        values: "Any",
        starts: list[int],
        destinations: list[int],
        sizes: list[int],
        capacity: int,
    ) -> "Any":
        """``copy_jagged_tiled_segments`` in numpy."""
        import numpy as np

        v = np.asarray(values)
        out = np.zeros((capacity,) + v.shape[1:], v.dtype)
        for start, destination, size in zip(starts, destinations, sizes):
            size = max(0, min(size, v.shape[0] - start, capacity - destination))
            out[destination : destination + size] = v[start : start + size]
        return out

    def test_packed_merge_matches_numpy(self) -> None:  # noqa: C901
        """bf16 windows merge as packed words: in-place, padded, concat, split
        copies equal numpy bit for bit (incl. -0.0) with odd and even shifts,
        segments starting near source row 0 (negative shifts) and windows
        running past the source's end; f32 takes the unpacked merge.
        Lowers for TPU with every in-kernel roll shift in 32 bits under x64."""
        import jax
        import jax.numpy as jnp
        import numpy as np
        from recir.torchax.ops.jagged_dma_ops import (
            concat_jagged_tiled_dma,
            copy_jagged_tiled_segments,
            split_jagged_tiled_dma,
        )

        rng = np.random.default_rng(8)
        starts = [0, 3, 1501, 4999, 2100, 700, 1, 4470]
        sizes = [1100, 0, 2600, 1, 2900, 513, 527, 530]
        destinations = [5, 1105, 1106, 3711, 3713, 6612, 7130, 7660]
        offsets_left = [0, 1701, 1701, 4100, 5000]
        offsets_right = [0, 513, 1300, 1303, 1900]
        starts_a, sizes_a, destinations_a, left_a, right_a = (
            jnp.asarray(x, jnp.int32)
            for x in (
                starts,
                sizes,
                destinations,
                offsets_left,
                offsets_right,
            )
        )

        def copies(v: "Any", w: "Any") -> "Any":
            both = concat_jagged_tiled_dma(v, left_a, w, right_a, 6900, True)
            return (
                copy_jagged_tiled_segments(
                    v, starts_a, destinations_a, sizes_a, 8200, True, False
                ),
                copy_jagged_tiled_segments(
                    v, starts_a, destinations_a, sizes_a, 6000, True, True
                ),
                both,
                *split_jagged_tiled_dma(both, left_a, right_a, 5000, 1900, True),
            )

        for dtype, width, rows in (
            (jnp.bfloat16, 512, 5000),
            (jnp.bfloat16, 128, 5003),
            (jnp.bfloat16, 1152, 5000),
            (jnp.float32, 256, 5000),
        ):
            values = self._values(rng, (rows, width), dtype)
            other = self._values(rng, (1900, width), dtype)
            v, w = np.asarray(values), np.asarray(other)
            concat = np.concatenate(
                [
                    part
                    for i in range(4)
                    for part in (
                        v[offsets_left[i] : offsets_left[i + 1]],
                        w[offsets_right[i] : offsets_right[i + 1]],
                    )
                ]
            )
            copied = self._np_copy(v, starts, destinations, sizes, 8200)
            want = (
                copied,
                self._np_copy(v, starts, destinations, sizes, 6000),
                concat,
                v[:5000],
                w,
            )
            got = jax.jit(copies)(values, other)
            case = (dtype, width, rows)
            for i, (g, expected) in enumerate(zip(got, want, strict=True)):
                self.assertEqual(g.dtype, values.dtype, case)
                same = self._bits(g) == self._bits(jnp.asarray(expected))
                self.assertTrue(same.all(), (case, i))

        # Short sources (one window or less) and every shift parity of a single
        # copied segment, against numpy.
        for rows in (1, 9, 527, 528, 529, 1055, 1057):
            values = self._values(rng, (rows, 128), jnp.bfloat16)
            ref = self._bits(values)
            for start in sorted({0, 1, 7, 8, 9, max(0, rows - 3)}):
                if start >= rows:
                    continue
                for destination in (0, 1, 6, 511, 513):
                    size = rows - start
                    got = copy_jagged_tiled_segments(
                        values,
                        jnp.asarray([start], jnp.int32),
                        jnp.asarray([destination], jnp.int32),
                        jnp.asarray([size], jnp.int32),
                        destination + size + 5,
                        True,
                        pad_sources=False,
                    )
                    want = np.zeros((destination + size + 5, 128), np.uint16)
                    want[destination : destination + size] = ref[start:]
                    self.assertTrue(
                        (self._bits(got) == want).all(), (rows, start, destination)
                    )

        def tpu_copy(v: "Any") -> "Any":
            return copy_jagged_tiled_segments(
                v, starts_a, destinations_a, sizes_a, 8200, False, False
            )

        def wide_shifts(jaxpr: "Any") -> list[str]:
            found = []
            for eqn in jaxpr.eqns:
                if "roll" in eqn.primitive.name or "rotate" in eqn.primitive.name:
                    for v in eqn.invars:
                        dtype = getattr(v.aval, "dtype", None)
                        if dtype is not None and np.dtype(dtype).itemsize == 8:
                            found.append(f"{eqn.primitive}: {v.aval}")
                for sub in jax.core.jaxprs_in_params(eqn.params):
                    found += wide_shifts(sub)
            return found

        values = jnp.zeros((5000, 512), jnp.bfloat16)
        text = (
            jax.jit(tpu_copy).trace(values).lower(lowering_platforms=("tpu",)).as_text()
        )
        self.assertIn("jagged_output_tile_dma", text)
        with jax.enable_x64(True):
            self.assertEqual([], wide_shifts(jax.make_jaxpr(tpu_copy)(values).jaxpr))

    @staticmethod
    def _largest_pad_rows(jaxpr: "Any") -> int:
        """Rows of the largest 2-D ``pad`` output anywhere in the program."""
        largest = 0
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "pad" and eqn.outvars[0].aval.ndim >= 2:
                largest = max(largest, eqn.outvars[0].aval.shape[0])
            for param in eqn.params.values():
                for sub in param if isinstance(param, (list, tuple)) else [param]:
                    inner = getattr(sub, "jaxpr", sub)
                    if hasattr(inner, "eqns"):
                        largest = max(
                            largest, CoScalingJaggedDmaTest._largest_pad_rows(inner)
                        )
        return largest

    def test_unpadded_sources_match_padded(self) -> None:
        """pad_sources=False reads the source in place (window clamped at row 0,
        a two-window tail copy past the end) and equals the padded-source kernel
        and a numpy copy bit for bit, at every source edge."""
        import jax
        import jax.numpy as jnp
        import numpy as np
        from recir.torchax.ops.jagged_dma_ops import copy_jagged_tiled_segments

        rng = np.random.default_rng(3)
        for rows in (1, 7, 519, 520, 521, 1039, 1041, 2051, 2603):
            for dtype, width in ((jnp.bfloat16, 128), (jnp.float32, 256)):
                values = self._values(rng, (rows, width), dtype)
                # Segments at row 0, at the very end, one past the end (clamped),
                # and random ones; destinations packed with random gaps.
                starts = [0, max(0, rows - 1), max(0, rows - 9), max(0, rows - 600)]
                sizes = [min(rows, 3), 1, 50, 700]
                for _ in range(6):
                    start = int(rng.integers(0, rows))
                    starts.append(start)
                    sizes.append(int(rng.integers(0, rows - start + 20)))
                destinations, position = [], int(rng.integers(0, 9))
                for size in sizes:
                    destinations.append(position)
                    position += size + int(rng.integers(0, 9))
                capacity = position - int(rng.integers(0, 5))
                want = np.zeros((capacity, width), np.float32)
                ref = np.asarray(values.astype(jnp.float32))
                for start, destination, size in zip(starts, destinations, sizes):
                    size = max(0, min(size, rows - start, capacity - destination))
                    want[destination : destination + size] = ref[start : start + size]
                args = [
                    jnp.asarray(x, jnp.int32) for x in (starts, destinations, sizes)
                ]

                def copy(
                    v: "Any", pad: bool, capacity: int = capacity, args: "Any" = args
                ) -> "Any":
                    return copy_jagged_tiled_segments(
                        v, args[0], args[1], args[2], capacity, True, pad_sources=pad
                    )

                padded = jax.jit(lambda v: copy(v, True))(values)
                got = jax.jit(lambda v: copy(v, False))(values)
                case = (rows, dtype, width)
                self.assertTrue((self._bits(got) == self._bits(padded)).all(), case)
                self.assertTrue(
                    (self._bits(got) == self._bits(jnp.asarray(want, dtype))).all(),
                    case,
                )
                # A read window is 528 rows for bf16 (packed merge), 520 else.
                span = 528 if dtype == jnp.bfloat16 else 520
                largest = self._largest_pad_rows(
                    jax.make_jaxpr(lambda v: copy(v, False))(values).jaxpr
                )
                self.assertLessEqual(largest, 2 * span, case)
                self.assertEqual(
                    self._largest_pad_rows(
                        jax.make_jaxpr(lambda v: copy(v, True))(values).jaxpr
                    ),
                    rows + 512 + span,
                )

    def test_multitile_no_full_size_pad(self) -> None:
        """Sources and outputs over one 2048-row tile, rows not a multiple of 8,
        the last segment ending on the source's last row: both directions stay
        bit-exact with the gather, with no cond, and pad nothing near the
        source's size."""
        from unittest.mock import patch

        import jax
        import jax.numpy as jnp
        import numpy as np
        from recir.torchax.ops.jagged_ops import (
            _jax_dense_to_jagged_forward_impl,
            _jax_jagged_to_padded_dense_forward,
        )

        rng = np.random.default_rng(4)
        b, n, d = 7, 333, 128
        lengths = rng.integers(200, n + 40, size=b)
        lengths[2] = 0
        offsets = jnp.asarray(np.concatenate([[0], np.cumsum(lengths)]), jnp.int32)
        total = int(lengths.sum())
        values = self._values(rng, (total, d), jnp.bfloat16)
        dense = self._values(rng, (b, n, d), jnp.bfloat16)

        def j2pd(v: "Any", o: "Any") -> "Any":
            return _jax_jagged_to_padded_dense_forward(v, [o], (n,))

        def d2j(x: "Any", o: "Any") -> "Any":
            return _jax_dense_to_jagged_forward_impl(x, [o], total)

        with patch.dict("os.environ", {"RECIR_DENSE_TO_JAGGED_GATHER": "1"}):
            with self._gather():
                want = (
                    jax.jit(lambda v, o: j2pd(v, o))(values, offsets),
                    jax.jit(lambda x, o: d2j(x, o))(dense, offsets),
                )
            with self._copy():
                padded = jax.jit(lambda v, o: j2pd(v, o))(values, offsets)
                jagged = jax.jit(lambda x, o: d2j(x, o))(dense, offsets)
                jaxprs = (
                    jax.make_jaxpr(lambda v, o: j2pd(v, o))(values, offsets).jaxpr,
                    jax.make_jaxpr(lambda x, o: d2j(x, o))(dense, offsets).jaxpr,
                )
        self.assertTrue((self._bits(padded) == self._bits(want[0])).all())
        self.assertTrue((self._bits(jagged) == self._bits(want[1])).all())
        for jaxpr in jaxprs:
            # Two 528-row bf16 windows at most.
            self.assertLessEqual(self._largest_pad_rows(jaxpr), 1056)
            # No lax.cond fallback around the copy (the kernel's own pl.when
            # conds live inside the pallas_call).
            self.assertNotIn("cond", {e.primitive.name for e in jaxpr.eqns})


class JaggedDmaBf16OutTest(unittest.TestCase):
    """The bf16 outputs of the concat/split DMA conds sit behind an
    optimization barrier, so the consumers' upcast stays out of the cond
    branches. Split and concat (each the other's backward), followed by f32
    layer-norm-style consumers of the upcast outputs, give the same bits as
    the conds without the barrier, single- and multi-device."""

    @staticmethod
    def _bits(x: "Any") -> "Any":
        import numpy as np

        return np.asarray(x).view(np.uint16 if x.dtype.itemsize == 2 else np.uint32)

    @staticmethod
    def _consume(x: "Any") -> "Any":
        """What the CoScaling layer norm and its backward read of an upcast
        output: row means and variances, the normalized rows, a column sum."""
        import jax
        import jax.numpy as jnp

        f = x.astype(jnp.float32)
        mean = f.mean(axis=-1, keepdims=True)
        var = ((f - mean) ** 2).mean(axis=-1, keepdims=True)
        normed = ((f - mean) * jax.lax.rsqrt(var + 1e-5)).astype(jnp.bfloat16)
        return mean, var, normed, f.sum(axis=0), f

    def _check(self, split: "Any", concat: "Any", args: "Any") -> None:
        import functools
        from unittest.mock import patch

        import jax
        from recir.torchax.ops import jagged_dma_ops, jagged_ops

        def step(values: "Any", *rest: "Any") -> "Any":
            left, right = split(values, *rest)
            joined = concat(left, right, *rest)
            return [self._consume(x) for x in (left, right, joined)]

        results, jaxprs = {}, {}
        for barrier in (False, True):
            bf16_out = jagged_ops._bf16_out if barrier else (lambda outputs: outputs)
            # The lowerings call the kernels without interpret on CPU.
            with (
                patch.dict(
                    "os.environ", {"RECIR_JAGGED_CONCAT_SPLIT_IMPL": "output_tile_dma"}
                ),
                patch.object(jagged_ops, "_bf16_out", bf16_out),
                patch.object(
                    jagged_dma_ops,
                    "concat_jagged_tiled_dma",
                    functools.partial(
                        jagged_dma_ops.concat_jagged_tiled_dma, interpret=True
                    ),
                ),
                patch.object(
                    jagged_dma_ops,
                    "split_jagged_tiled_dma",
                    functools.partial(
                        jagged_dma_ops.split_jagged_tiled_dma, interpret=True
                    ),
                ),
            ):
                # A fresh function per setting: jit caches traces by function.
                results[barrier] = jax.jit(lambda *a: step(*a))(*args)
                jaxprs[barrier] = str(jax.make_jaxpr(lambda *a: step(*a))(*args))
        # One barrier per cond (the interpret-mode kernels have their own).
        barriers = {b: j.count("optimization_barrier") for b, j in jaxprs.items()}
        self.assertEqual(barriers[True] - barriers[False], 2, barriers)
        self.assertIn("pallas_call", jaxprs[True])
        for got, want in zip(
            jax.tree.leaves(results[True]), jax.tree.leaves(results[False])
        ):
            self.assertEqual(got.dtype, want.dtype)
            self.assertTrue((self._bits(got) == self._bits(want)).all())

    def _inputs(self, devices: int) -> "Any":
        import jax.numpy as jnp
        import numpy as np

        rng = np.random.default_rng(7)
        left = np.tile(np.array([3, 0, 130, 7], np.int32), devices)
        right = np.tile(np.array([1, 20, 0, 140], np.int32), devices)
        offsets_left = jnp.asarray(np.concatenate([[0], np.cumsum(left)]), jnp.int32)
        offsets_right = jnp.asarray(np.concatenate([[0], np.cumsum(right)]), jnp.int32)
        x = rng.standard_normal((int(left.sum() + right.sum()), 256))
        x.reshape(-1)[::9] = -0.0
        values = jnp.asarray(x.astype(np.float32), jnp.bfloat16)
        return values, offsets_left, offsets_right, int(left.sum()), int(right.sum())

    def test_single_device_bit_exact(self) -> None:
        from recir.torchax.ops.jagged_ops import (
            _jax_concat_2d_jagged,
            _jax_split_2d_jagged,
        )

        values, offsets_left, offsets_right, a, b = self._inputs(1)
        self._check(
            lambda v, ol, orr: _jax_split_2d_jagged(v, ol, orr, a, b),
            lambda left, right, ol, orr: _jax_concat_2d_jagged(
                left, ol, right, orr, a + b
            ),
            (values, offsets_left, offsets_right),
        )

    def test_multidevice_bit_exact(self) -> None:
        import jax
        from recir.torchax.ops.jagged_ops import (
            _recir_concat_2d_jagged,
            _recir_split_2d_jagged,
        )

        w = len(jax.devices())
        if w < 2:
            self.skipTest("need >= 2 jax devices")
        values, offsets_left, offsets_right, a, b = self._inputs(w)
        self._check(
            lambda v, ol, orr: _recir_split_2d_jagged(v, ol, orr, a, b),
            lambda left, right, ol, orr: _recir_concat_2d_jagged(left, ol, right, orr),
            (values, offsets_left, offsets_right),
        )


if __name__ == "__main__":
    unittest.main()
