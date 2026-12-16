# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Verify how insert_tensor_parallel_markers constrains FX graph edges.

Traces a param-free stand-in with ``make_fx`` (fake mode, CPU) that mirrors the two
graph shapes the pass targets in the fork: the attention head-split
(``qkv.view(B,L,3,H,-1).unbind(2).transpose(1,2)`` -> ``scaled_dot_product_attention``)
and the SiLU-gated MLP (``silu(x1) * x2`` over the two halves of a fused
up-projection). The projection Linears are omitted (their outputs are passed in as
tensors) so the module carries no real Parameters -- fake-mode make_fx rejects those
-- but the nodes the pass matches (the SDPA node, the silu*mul) are identical to the
real trace. Checks: q/k/v marked on the head axis, the two MLP halves on the hidden
axis, a 1-head (VAE-shaped) attention skipped, and a loud failure when nothing matches.
"""

from __future__ import annotations

import inspect
import unittest
from typing import cast

import torch
import torch.nn.functional as F
from recir.passes.flux2.shard_tp_insert import insert_tensor_parallel_markers
from recir.passes.flux2.splash_attention_swap import swap_sdpa_for_splash
from torch.fx.experimental.proxy_tensor import make_fx

_ATTN = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default

_HIDDEN, _HEADS, _MLP = 512, 4, 384  # head_dim = 512/4 = 128 (DiT-shaped)


class _Block(torch.nn.Module):
    # qkv: [B, L, 3*hidden] (fused QKV projection output);
    # up_out: [B, L, 2*mlp] (fused gated up-projection output).
    def __init__(self, heads: int) -> None:
        super().__init__()
        self.heads = heads

    def forward(
        self, qkv: torch.Tensor, up_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, l, _ = qkv.shape
        qkv = qkv.view(b, l, 3, self.heads, -1)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        x1, x2 = up_out.chunk(2, dim=-1)
        h = F.silu(x1) * x2
        return attn, h


class _AttnOnly1Head(torch.nn.Module):
    # VAE-shaped: 1-head attention (head_dim != 128), no gated MLP -> no match.
    def forward(self, qkv: torch.Tensor) -> torch.Tensor:
        b, l, _ = qkv.shape
        qkv = qkv.view(b, l, 3, 1, -1)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        return F.scaled_dot_product_attention(q, k, v)


def _trace_module(mod: torch.nn.Module, *args: torch.Tensor) -> torch.fx.GraphModule:
    return make_fx(mod, tracing_mode="fake")(*args)


def _list_tensor_parallel_markers(gm: torch.fx.GraphModule) -> list[torch.fx.Node]:
    shard_tp = torch.ops.recir.shard_tp.default
    return [
        n for n in gm.graph.nodes if n.op == "call_function" and n.target is shard_tp
    ]


def _make_block_inputs(
    *, sequence_length: int = 16
) -> tuple[torch.Tensor, torch.Tensor]:
    """Make bf16 fused QKV [2, sequence, 3 * _HIDDEN], then gate/up [2, sequence, 2 * _MLP].

    The axes are batch, sequence and fused projection channels.
    """
    qkv = torch.randn(2, sequence_length, 3 * _HIDDEN, dtype=torch.bfloat16)
    up_out = torch.randn(2, sequence_length, 2 * _MLP, dtype=torch.bfloat16)
    return qkv, up_out


class ShardTpInsertTest(unittest.TestCase):
    def test_marks_attention_heads_and_mlp_hidden(self) -> None:
        gm = insert_tensor_parallel_markers(
            _trace_module(_Block(_HEADS), *_make_block_inputs())
        )
        markers = _list_tensor_parallel_markers(gm)
        dims = sorted(cast(int, m.args[1]) for m in markers)
        # 3 attention inputs on head axis (dim 1) + 2 MLP halves on hidden axis
        # ([B, L, mlp] -> dim 2).
        self.assertEqual(len(markers), 5)
        self.assertEqual(dims, [1, 1, 1, 2, 2])

    def test_attention_still_consumes_marked_qkv(self) -> None:
        gm = insert_tensor_parallel_markers(
            _trace_module(_Block(_HEADS), *_make_block_inputs())
        )
        attn = next(
            n for n in gm.graph.nodes if n.op == "call_function" and n.target is _ATTN
        )
        for inp in attn.args[:3]:
            self.assertIs(inp.target, torch.ops.recir.shard_tp.default)
            self.assertEqual(inp.args[1], 1)

    def test_marks_attention_after_splash_swap(self) -> None:
        gm = _trace_module(_Block(_HEADS), *_make_block_inputs(sequence_length=512))
        swap_sdpa_for_splash(gm)
        insert_tensor_parallel_markers(gm)
        splash_target = torch.ops.recir.splash_attention.default
        splash = next(node for node in gm.graph.nodes if node.target is splash_target)
        for operand in splash.args[:3]:
            assert isinstance(operand, torch.fx.Node)
            self.assertIs(operand.target, torch.ops.recir.shard_tp.default)
            self.assertEqual(operand.args[1], 1)
        dims = sorted(
            cast(int, marker.args[1]) for marker in _list_tensor_parallel_markers(gm)
        )
        self.assertEqual(dims, [1, 1, 1, 2, 2])

    def test_mark_attention_is_keyword_only(self) -> None:
        signature = inspect.signature(insert_tensor_parallel_markers)
        self.assertIs(
            signature.parameters["mark_attention"].kind, inspect.Parameter.KEYWORD_ONLY
        )

    def test_requires_attention_match_even_when_mlp_matches(self) -> None:
        # A single-head attention must not satisfy the attention requirement.
        gm = _trace_module(_Block(1), *_make_block_inputs())
        with self.assertRaisesRegex(AssertionError, "no DiT attention inputs"):
            insert_tensor_parallel_markers(gm)

    def test_mlp_only_marks_hidden_not_attention(self) -> None:
        gm = insert_tensor_parallel_markers(
            _trace_module(_Block(_HEADS), *_make_block_inputs()), mark_attention=False
        )
        dims = sorted(cast(int, m.args[1]) for m in _list_tensor_parallel_markers(gm))
        self.assertEqual(dims, [2, 2])  # only the 2 MLP halves; no head-axis markers
        attn = next(
            n for n in gm.graph.nodes if n.op == "call_function" and n.target is _ATTN
        )
        for inp in attn.args[:3]:
            self.assertIsNot(
                inp.target, torch.ops.recir.shard_tp.default
            )  # attention inputs remain unmarked

    def test_shared_qkv_uses_one_marker(self) -> None:
        q = torch.randn(2, _HEADS, 16, 128, dtype=torch.bfloat16)
        gm = make_fx(
            lambda x: F.scaled_dot_product_attention(x, x, x), tracing_mode="fake"
        )(q)
        expected = gm(q)
        gm = insert_tensor_parallel_markers(gm)
        self.assertEqual(len(_list_tensor_parallel_markers(gm)), 1)
        torch.testing.assert_close(gm(q), expected)

    def test_raises_when_nothing_matches(self) -> None:
        qkv = torch.randn(2, 16, 3 * _HIDDEN, dtype=torch.bfloat16)
        gm = _trace_module(_AttnOnly1Head(), qkv)
        with self.assertRaises(AssertionError):
            insert_tensor_parallel_markers(gm)
