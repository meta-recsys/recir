# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Checkpointed HSTU layers and their keyed dropout, on CPU."""

import collections
import os
import unittest
from typing import Any
from unittest import mock

import generative_recommenders.ops.hstu_attention as gr_hstu_attention
import torch
from generative_recommenders.common import HammerKernel
from generative_recommenders.modules.stu import STU, STULayer, STULayerConfig, STUStack
from recir.examples.dlrmv3.torchtpu import attention, recompute
from recir.examples.dlrmv3.torchtpu.tests.pallas_cpu import cpu_ops
from torch.utils._python_dispatch import TorchDispatchMode

_SEED = torch.tensor(7, dtype=torch.int32)


def _stack(dropout: float) -> STUStack:
    layers: list[STU] = [
        STULayer(
            STULayerConfig(
                embedding_dim=32,
                num_heads=2,
                hidden_dim=16,
                attention_dim=16,
                output_dropout_ratio=dropout,
            )
        )
        for _ in range(2)
    ]
    stack = STUStack(layers)
    stack.recursive_setattr("_hammer_kernel", HammerKernel.PYTORCH)
    return stack


def _forward(stack: STUStack) -> tuple[torch.Tensor, torch.Tensor]:
    """Input and output of a fixed jagged batch."""
    torch.manual_seed(1)
    lengths = torch.tensor([5, 9, 3])
    x = torch.randn(int(lengths.sum()), 32, requires_grad=True)
    out = stack(
        x=x,
        x_lengths=lengths,
        x_offsets=torch.ops.fbgemm.asynchronous_complete_cumsum(lengths),
        max_seq_len=9,
        num_targets=torch.tensor([1, 2, 1]),
    )
    return x, out


def _run(stack: STUStack) -> tuple[torch.Tensor, list[torch.Tensor | None]]:
    """Output and parameter gradients of a fixed jagged batch."""
    x, out = _forward(stack)
    out.square().sum().backward()
    grads = [x.grad] + [p.grad for p in stack.parameters()]
    stack.zero_grad(set_to_none=True)
    return out.detach(), grads


class _OpCounter(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.calls: collections.Counter[str] = collections.Counter()

    def __torch_dispatch__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        self.calls[func.name()] += 1
        return func(*args, **(kwargs or {}))


class KeyedDropoutTest(unittest.TestCase):
    def test_mask_depends_only_on_seed_salt_and_index(self) -> None:
        x = torch.ones(64, 48)

        a = recompute.keyed_dropout(x, 0.3, _SEED, 0)

        torch.testing.assert_close(recompute.keyed_dropout(x, 0.3, _SEED, 0), a)
        self.assertFalse(torch.equal(recompute.keyed_dropout(x, 0.3, _SEED, 1), a))
        self.assertFalse(torch.equal(recompute.keyed_dropout(x, 0.3, _SEED + 1, 0), a))

    def test_drops_p_and_rescales_the_rest(self) -> None:
        y = recompute.keyed_dropout(torch.ones(512, 512), 0.3, _SEED, 3)

        kept = y != 0
        self.assertAlmostEqual(kept.float().mean().item(), 0.7, delta=0.01)
        torch.testing.assert_close(y[kept], torch.full_like(y[kept], 1 / 0.7))

    def test_zero_ratio_is_identity(self) -> None:
        x = torch.randn(4, 4)

        self.assertIs(recompute.keyed_dropout(x, 0.0, _SEED, 0), x)


class CheckpointLayersTest(unittest.TestCase):
    def test_matches_gr_layers_without_dropout(self) -> None:
        torch.manual_seed(0)
        stack = _stack(dropout=0.0)
        expected = _run(stack)

        recompute.checkpoint_layers(stack, _SEED)

        torch.testing.assert_close(_run(stack), expected)

    def test_recompute_redraws_the_forward_dropout(self) -> None:
        torch.manual_seed(0)
        stack = _stack(dropout=0.3)
        uncheckpointed = _stack(dropout=0.3)
        uncheckpointed.load_state_dict(stack.state_dict())
        for salt, layer in enumerate(uncheckpointed._stu_layers):
            assert isinstance(layer, STULayer)
            layer.forward = lambda *a, layer=layer, salt=salt, **kw: (
                recompute.train_forward(layer, salt, _SEED, *a, **kw)
            )

        recompute.checkpoint_layers(stack, _SEED)

        torch.testing.assert_close(_run(stack), _run(uncheckpointed))

    @mock.patch.dict(os.environ, {"RECIR_HSTU_BLOCK": "32"})
    def test_pallas_layers_read_uvqk_in_place(self) -> None:
        torch.manual_seed(0)
        stack = _stack(dropout=0.0)
        recompute.checkpoint_layers(stack, _SEED)
        sliced = attention.make_hstu_mha(cpu_ops(), interpret=True)
        with mock.patch.object(gr_hstu_attention, "pytorch_hstu_mha", sliced):
            expected = _run(stack)

        in_place = attention.make_uvqk_attention(cpu_ops(), interpret=True)
        with mock.patch.object(attention, "uvqk_attention", in_place):
            with mock.patch.object(gr_hstu_attention, "pytorch_hstu_mha", None):
                actual = _run(stack)

        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    @mock.patch.dict(os.environ, {"RECIR_HSTU_BLOCK": "32"})
    def test_backward_reuses_the_pallas_attention_output(self) -> None:
        stack = _stack(dropout=0.0)
        recompute.checkpoint_layers(stack, _SEED)
        pallas = attention.make_uvqk_attention(cpu_ops(), interpret=True)

        with mock.patch.object(attention, "uvqk_attention", pallas):
            _, out = _forward(stack)
            with _OpCounter() as counter:
                out.square().sum().backward()

        self.assertEqual(counter.calls["dlrmv3_tpu_test::hstu_attention_fwd"], 0)
        self.assertEqual(counter.calls["dlrmv3_tpu_test::hstu_attention_bwd"], 2)
