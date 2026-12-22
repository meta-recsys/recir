# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""HSTU layers on the fused input and output kernels against GR's, with the
kernels in Pallas interpret mode."""

import contextlib
import functools
import unittest
from collections.abc import Iterator
from typing import Any
from unittest import mock

import jax
import jax.numpy as jnp
import torch
from generative_recommenders.common import HammerKernel
from generative_recommenders.modules.stu import STULayer, STULayerConfig, STUStack
from recir.examples.dlrmv3.torchtpu import attention, fused_hstu, recompute
from recir.examples.dlrmv3.torchtpu.tests.pallas_cpu import cpu_fused_ops

_SEED = torch.tensor(7, dtype=torch.int32)
# Five sequences, 4,500 rows: every kernel's last row tile is partial.
_LENGTHS = torch.tensor([700, 1100, 900, 1300, 500])
_DIM = 128


def _stack(dim: int = _DIM, dropout: float = 0.0) -> STUStack:
    torch.manual_seed(0)
    layer = STULayer(
        STULayerConfig(
            embedding_dim=dim,
            num_heads=1,
            hidden_dim=dim,
            attention_dim=dim,
            output_dropout_ratio=dropout,
        )
    )
    with torch.no_grad():
        for p in (layer._input_norm_weight, layer._output_norm_weight):
            p.uniform_(0.5, 1.5)
        for p in (layer._input_norm_bias, layer._output_norm_bias, layer._uvqk_beta):
            p.normal_(0.0, 0.1)
    stack = STUStack([layer])
    stack.recursive_setattr("_hammer_kernel", HammerKernel.PYTORCH)
    return stack


@contextlib.contextmanager
def _fused() -> Iterator[None]:
    with mock.patch.object(
        fused_hstu, "_installed", fused_hstu._Installed(cpu_fused_ops(), True)
    ):
        yield


def _run(stack: STUStack) -> tuple[torch.Tensor, list[torch.Tensor | None]]:
    """Output and input and parameter gradients of a fixed jagged batch."""
    torch.manual_seed(1)
    x = torch.randn(int(_LENGTHS.sum()), _DIM, requires_grad=True)
    out = stack(
        x=x,
        x_lengths=_LENGTHS,
        x_offsets=torch.ops.fbgemm.asynchronous_complete_cumsum(_LENGTHS),
        max_seq_len=int(_LENGTHS.max()),
        num_targets=torch.tensor([1, 2, 1, 3, 2]),
    )
    (out * torch.randn_like(out)).sum().backward()
    grads = [x.grad] + [p.grad for p in stack.parameters()]
    stack.zero_grad(set_to_none=True)
    return out.detach(), grads


def _layer(stack: STUStack) -> STULayer:
    layer = stack._stu_layers[0]
    assert isinstance(layer, STULayer)
    return layer


def _layer_forward(stack: STUStack, salt: int = 0) -> None:
    """Run ``stack``'s layer through ``recompute.train_forward`` uncheckpointed."""
    layer = _layer(stack)
    layer.forward = functools.partial(recompute.train_forward, layer, salt, _SEED)


class FusedLayerTest(unittest.TestCase):
    def test_matches_gr_kernels_without_dropout(self) -> None:
        stack = _stack()
        _layer_forward(stack)
        expected = _run(stack)

        with _fused():
            got = _run(stack)

        torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)

    def test_recompute_redraws_the_forward_dropout(self) -> None:
        checkpointed = _stack(dropout=0.3)
        uncheckpointed = _stack(dropout=0.3)
        _layer_forward(uncheckpointed)
        recompute.checkpoint_layers(checkpointed, _SEED)

        with _fused():
            got, expected = _run(checkpointed), _run(uncheckpointed)

        torch.testing.assert_close(got, expected)

    def test_each_layer_and_step_gets_its_own_dropout_key(self) -> None:
        ops = cpu_fused_ops()
        keys = []

        def postproc(*args: Any) -> torch.Tensor:
            keys.append(int(args[6]))
            return ops.postproc(*args)

        recording = fused_hstu._Installed(
            fused_hstu.FusedOps(ops.preprocess, postproc), True
        )
        layer = _layer(_stack(dropout=0.3))
        x = torch.randn(int(_LENGTHS.sum()), _DIM)
        offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(_LENGTHS)
        targets = torch.tensor([1, 2, 1, 3, 2])
        with mock.patch.object(fused_hstu, "_installed", recording), torch.no_grad():
            for salt, seed in ((0, 7), (0, 7), (1, 7), (0, 8)):
                recompute.train_forward(
                    layer,
                    salt,
                    torch.tensor(seed, dtype=torch.int32),
                    x,
                    _LENGTHS,
                    offsets,
                    int(_LENGTHS.max()),
                    targets,
                )

        self.assertEqual(keys[0], keys[1])
        self.assertEqual(len(set(keys)), 3)

    def test_other_shapes_keep_gr_kernels(self) -> None:
        narrow, supported = _layer(_stack(dim=96)), _layer(_stack())

        with _fused():
            self.assertFalse(fused_hstu.applies(narrow, torch.zeros(4, 96)))
            self.assertTrue(fused_hstu.applies(supported, torch.zeros(4, _DIM)))
        self.assertFalse(fused_hstu.applies(supported, torch.zeros(4, _DIM)))


class TpuExportTest(unittest.TestCase):
    """torch_tpu's ``jax_op`` exports each kernel for TPU with JAX on the CPU."""

    @mock.patch.object(attention, "tpu_device_kind", return_value="TPU7x")
    def test_exports_native_kernels_for_tpu(self, _: mock.Mock) -> None:
        rows, dim = 4096, 256

        def bf16(*shape: int) -> jax.ShapeDtypeStruct:
            return jax.ShapeDtypeStruct(shape, jnp.bfloat16)

        def f32(*shape: int) -> jax.ShapeDtypeStruct:
            return jax.ShapeDtypeStruct(shape, jnp.float32)

        x, key = bf16(rows, dim), jax.ShapeDtypeStruct((), jnp.int32)
        post = (x, x, f32(dim), f32(dim), f32(3 * dim, dim), key)
        for fn, args, static, shapes in (
            (
                fused_hstu.preprocess_fwd,
                (x, f32(dim), f32(dim), f32(dim, 4 * dim), f32(4 * dim)),
                {"eps": 1e-6, "widths": [dim] * 4},
                [(rows, dim)] * 4,
            ),
            (
                fused_hstu.preprocess_bwd,
                (x, x, x, x, x, f32(dim), f32(dim), f32(dim, 4 * dim)),
                {"eps": 1e-6},
                [(rows, dim), (dim,), (dim,), (dim, 4 * dim), (4 * dim,)],
            ),
            (
                fused_hstu.postproc_fwd,
                (f32(rows, dim), *post),
                {"eps": 1e-6, "keep_prob": 0.8},
                [(rows, dim)],
            ),
            (
                fused_hstu.postproc_bwd,
                (x, *post),
                {"eps": 1e-6, "keep_prob": 0.8},
                [(rows, dim), (rows, dim), (dim,), (dim,), (3 * dim, dim)],
            ),
        ):
            with self.subTest(fn=fn.__name__):
                exported = jax.export.export(
                    jax.jit(functools.partial(fn, **static, interpret=False)),
                    platforms=["tpu"],
                    disabled_checks=[jax.export.DisabledSafetyCheck.custom_call("ALL")],
                )(*args)
                self.assertEqual([a.shape for a in exported.out_avals], shapes)
