# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The Pallas attention adapter, with its kernels in Pallas interpret mode."""

import functools
import os
import unittest
from collections.abc import Callable
from typing import Any
from unittest import mock

import jax
import jax.numpy as jnp
import torch
from generative_recommenders.ops.pytorch.pt_hstu_attention import pytorch_hstu_mha
from recir.examples.dlrmv3.torchtpu import attention
from recir.examples.dlrmv3.torchtpu.tests.pallas_cpu import cpu_ops


def _jagged_inputs() -> dict[str, Any]:
    torch.manual_seed(0)
    lengths = torch.tensor([5, 9, 1, 7])
    total, heads, dim = int(lengths.sum()), 2, 8
    return {
        "max_seq_len": 10,
        "alpha": 0.3,
        "q": torch.randn(total, heads, dim),
        "k": torch.randn(total, heads, dim),
        "v": torch.randn(total, heads, dim),
        "seq_offsets": torch.ops.fbgemm.asynchronous_complete_cumsum(lengths),
        "num_targets": torch.tensor([2, 3, 0, 1]),
    }


def _attention_and_grads(
    fn: Callable[..., torch.Tensor], inputs: dict[str, Any]
) -> list[torch.Tensor]:
    qkv = [inputs[name].clone().requires_grad_(True) for name in "qkv"]
    out = fn(**{**inputs, **dict(zip("qkv", qkv))})
    out.backward(torch.linspace(-1, 1, out.numel()).view_as(out))
    return [out.detach()] + [t.grad for t in qkv]


class AdapterTest(unittest.TestCase):
    @mock.patch.dict(os.environ, {"RECIR_HSTU_BLOCK": "4"})
    def test_matches_pytorch_hstu_mha(self) -> None:
        inputs = _jagged_inputs()
        expected = _attention_and_grads(pytorch_hstu_mha, inputs)

        actual = _attention_and_grads(
            attention.make_hstu_mha(cpu_ops(), interpret=True), inputs
        )

        for name, a, e in zip(("out", "dq", "dk", "dv"), actual, expected):
            torch.testing.assert_close(a, e, atol=1e-5, rtol=1e-5, msg=name)

    def test_rejects_unsupported_arguments(self) -> None:
        inputs = _jagged_inputs()
        hstu_mha = attention.make_hstu_mha(cpu_ops(), interpret=True)
        for bad in (
            {"causal": False},
            {"dropout_pr": 0.1},
            {"attn_scale": torch.tensor(0.5)},
            {"max_attn_len": 4},
            {"contextual_seq_len": 1},
            {"min_full_attn_seq_len": 2},
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                hstu_mha(**{**inputs, **bad})


class TpuExportTest(unittest.TestCase):
    """torch_tpu's ``jax_op`` exports each kernel for TPU with JAX on the CPU."""

    @mock.patch.object(attention, "tpu_device_kind", return_value="TPU7x")
    def test_exports_native_kernels_for_tpu(self, _: mock.Mock) -> None:
        qkv = jax.ShapeDtypeStruct((1280, 2 * 128), jnp.bfloat16)
        jagged = (
            qkv,
            qkv,
            qkv,
            jax.ShapeDtypeStruct((3,), jnp.int32),
            jax.ShapeDtypeStruct((2,), jnp.int32),
        )
        static = {
            "alpha": 0.1,
            "max_seq_len": 640,
            "num_heads": 2,
            "interpret": False,
        }
        for fn, args, num_outputs in (
            (attention.hstu_attention_fwd, jagged, 1),
            (attention.hstu_attention_bwd, (qkv, *jagged), 3),
        ):
            exported = jax.export.export(
                jax.jit(functools.partial(fn, **static)),
                platforms=["tpu"],
                disabled_checks=[jax.export.DisabledSafetyCheck.custom_call("ALL")],
            )(*args)
            self.assertEqual(
                [a.shape for a in exported.out_avals], [qkv.shape] * num_outputs
            )
