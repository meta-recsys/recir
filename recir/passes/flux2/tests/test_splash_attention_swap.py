# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Verify which host-traced SDPA nodes can safely become Splash attention."""

from __future__ import annotations

import inspect
import unittest
from collections.abc import Callable

import torch
import torch.nn.functional as F
from recir.passes.flux2.splash_attention_swap import swap_sdpa_for_splash
from torch.fx.experimental.proxy_tensor import make_fx

_FOR_CPU = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default


class SplashAttentionSwapTest(unittest.TestCase):
    def test_swaps_dit_attention(self) -> None:
        gm = swap_sdpa_for_splash(_trace_attention(_make_query()))
        splash_target = _get_splash_target()
        splash = next(node for node in gm.graph.nodes if node.target is splash_target)
        self.assertEqual(
            splash.args[3], splash_target._schema.arguments[-1].default_value
        )
        self.assertNotIn(_FOR_CPU, _list_call_targets(gm))

    def test_shard_mode_is_keyword_only_and_reaches_splash(self) -> None:
        signature = inspect.signature(swap_sdpa_for_splash)
        self.assertIs(
            signature.parameters["shard_mode"].kind, inspect.Parameter.KEYWORD_ONLY
        )
        for shard_mode in ("none", "batch", "head"):
            with self.subTest(shard_mode=shard_mode):
                gm = swap_sdpa_for_splash(
                    _trace_attention(_make_query()), shard_mode=shard_mode
                )
                splash_target = _get_splash_target()
                splash = next(
                    node for node in gm.graph.nodes if node.target is splash_target
                )
                self.assertEqual(splash.args[3], shard_mode)

    def test_rejects_unknown_shard_mode(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown shard_mode"):
            swap_sdpa_for_splash(_trace_attention(_make_query()), shard_mode="nonsense")

    def test_skips_single_head_attention(self) -> None:
        gm = _trace_two_attention_calls(_make_query(), _make_query(num_heads=1))
        swap_sdpa_for_splash(gm)
        self.assertEqual(_list_call_targets(gm).count(_get_splash_target()), 1)
        self.assertEqual(_list_call_targets(gm).count(_FOR_CPU), 1)

    def test_skips_sequence_not_divisible_by_splash_tiles(self) -> None:
        gm = _trace_two_attention_calls(
            _make_query(), _make_query(sequence_length=2816)
        )
        swap_sdpa_for_splash(gm)
        self.assertEqual(_list_call_targets(gm).count(_get_splash_target()), 1)
        self.assertEqual(_list_call_targets(gm).count(_FOR_CPU), 1)
        unswapped = next(node for node in gm.graph.nodes if node.target is _FOR_CPU)
        query = unswapped.args[0]
        self.assertIsInstance(query, torch.fx.Node)
        assert isinstance(query, torch.fx.Node)
        self.assertEqual(query.meta["val"].shape[2], 2816)

    def test_preserves_sdpa_with_custom_scale(self) -> None:
        def attend(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                F.scaled_dot_product_attention(q, q, q),
                F.scaled_dot_product_attention(q, q, q, scale=0.5),
            )

        q = _make_query()
        gm = make_fx(attend, tracing_mode="fake")(q)
        expected = gm(q)
        swap_sdpa_for_splash(gm)
        self.assertEqual(_list_call_targets(gm).count(_FOR_CPU), 1)
        self.assertEqual(_list_call_targets(gm).count(_get_splash_target()), 1)
        torch.testing.assert_close(gm(q), expected)

    def test_preserves_sdpa_with_live_logsumexp(self) -> None:
        def attend(
            q: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            output, logsumexp = _FOR_CPU(q, q, q)
            return F.scaled_dot_product_attention(q, q, q), output, logsumexp

        q = _make_query()
        gm = make_fx(attend, tracing_mode="fake")(q)
        expected = gm(q)
        swap_sdpa_for_splash(gm)
        self.assertEqual(_list_call_targets(gm).count(_FOR_CPU), 1)
        self.assertEqual(_list_call_targets(gm).count(_get_splash_target()), 1)
        torch.testing.assert_close(gm(q), expected)

    def test_raises_when_no_eligible_attention(self) -> None:
        gm = _trace_attention(_make_query(num_heads=1))
        with self.assertRaisesRegex(AssertionError, "no eligible"):
            swap_sdpa_for_splash(gm)


def _make_query(*, num_heads: int = 4, sequence_length: int = 512) -> torch.Tensor:
    """Make bf16 Q with shape [1 batch, heads, sequence length, 128 head dim]."""
    return torch.randn(1, num_heads, sequence_length, 128, dtype=torch.bfloat16)


def _trace_attention(q: torch.Tensor) -> torch.fx.GraphModule:
    """Trace one host SDPA on four-dimensional Q, reused as K and V."""
    return make_fx(
        lambda x: F.scaled_dot_product_attention(x, x, x), tracing_mode="fake"
    )(q)


def _trace_two_attention_calls(
    first_query: torch.Tensor, second_query: torch.Tensor
) -> torch.fx.GraphModule:
    """Trace two independent four-dimensional Q/K/V groups in the same graph."""

    def attend(q1: torch.Tensor, q2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            F.scaled_dot_product_attention(q1, q1, q1),
            F.scaled_dot_product_attention(q2, q2, q2),
        )

    return make_fx(attend, tracing_mode="fake")(first_query, second_query)


def _get_splash_target() -> torch._ops.OpOverload:
    """Look up the Torch operator after the swap registers it."""
    return torch.ops.recir.splash_attention.default


def _list_call_targets(gm: torch.fx.GraphModule) -> list[Callable[..., object] | str]:
    return [node.target for node in gm.graph.nodes if node.op == "call_function"]
