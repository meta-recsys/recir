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
import torch.nn.functional as F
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

    @mock.patch.dict(os.environ, {"RECIR_HSTU_BLOCK": "4"})
    def test_uvqk_matches_hstu_mha_on_its_slices(self) -> None:
        inputs = _jagged_inputs()
        rows, heads, dim = inputs["q"].shape
        torch.manual_seed(1)
        uvqk = torch.randn(rows, 4 * heads * dim)
        grads = (torch.randn(rows, heads * dim), torch.randn(rows, heads * dim))

        def run(fn: Callable[[torch.Tensor], tuple[torch.Tensor, ...]]) -> list[Any]:
            x = uvqk.clone().requires_grad_(True)
            outs = [out.reshape(rows, -1) for out in fn(x)]
            torch.autograd.backward(outs, grads)
            return [out.detach() for out in outs] + [x.grad]

        def sliced(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
            u, v, q, k = (t.view(rows, heads, dim) for t in x.split(heads * dim, 1))
            attn = attention.make_hstu_mha(cpu_ops(), interpret=True)(
                inputs["max_seq_len"],
                inputs["alpha"],
                q,
                k,
                v,
                inputs["seq_offsets"],
                num_targets=inputs["num_targets"],
            )
            return F.silu(u), attn

        def in_place(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return attention.make_uvqk_attention(cpu_ops(), interpret=True)(
                x,
                num_heads=heads,
                attn_dim=dim,
                hidden_dim=dim,
                max_seq_len=inputs["max_seq_len"],
                alpha=inputs["alpha"],
                seq_offsets=inputs["seq_offsets"],
                num_targets=inputs["num_targets"],
                causal=True,
                max_attn_len=0,
                contextual_seq_len=0,
                min_full_attn_seq_len=0,
            )

        for name, a, e in zip(("u", "attn", "grad"), run(in_place), run(sliced)):
            torch.testing.assert_close(a, e, atol=0, rtol=0, msg=name)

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
        rows, heads, dim = 1280, 2, 128
        uvqk = jax.ShapeDtypeStruct((rows, 4 * heads * dim), jnp.bfloat16)
        jagged = (
            uvqk,
            jax.ShapeDtypeStruct((3,), jnp.int32),
            jax.ShapeDtypeStruct((2,), jnp.int32),
        )
        static = {
            "alpha": 0.1,
            "max_seq_len": 640,
            "num_heads": heads,
            "qk_dim": dim,
            "v_dim": dim,
            "interpret": False,
        }
        grad_out = jax.ShapeDtypeStruct((rows, heads * dim), jnp.bfloat16)
        for fn, args, out_shapes in (
            (attention.hstu_attention_fwd, jagged, [grad_out.shape]),
            (attention.hstu_attention_bwd, (grad_out, *jagged), [grad_out.shape] * 3),
        ):
            exported = jax.export.export(
                jax.jit(functools.partial(fn, **static)),
                platforms=["tpu"],
                disabled_checks=[jax.export.DisabledSafetyCheck.custom_call("ALL")],
            )(*args)
            self.assertEqual([a.shape for a in exported.out_avals], out_shapes)
