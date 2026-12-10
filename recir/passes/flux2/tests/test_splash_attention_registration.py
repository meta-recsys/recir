# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Check first-use Splash registration in a dedicated test process."""

from __future__ import annotations

import sys
import unittest
from importlib import import_module

import torch
import torch.nn.functional as F
from recir.torchax.ops import ops_registry
from recir.torchax.tensor import Environment
from torch.fx.experimental.proxy_tensor import make_fx

# @dep=//recir/passes/flux2:splash_attention_swap


class SplashAttentionRegistrationTest(unittest.TestCase):
    def test_registers_schema_and_lowering_on_first_swap_only(self) -> None:
        self.assertFalse(hasattr(torch.ops.recir, "splash_attention"))
        swap_module = import_module("recir.passes.flux2.splash_attention_swap")
        self.assertFalse(hasattr(torch.ops.recir, "splash_attention"))
        self.assertNotIn("recir.torchax.ops.jsplash_attention", sys.modules)

        # TorchAX may construct the environment before the pass runs.
        environment = Environment()

        # Q/K/V each have [1 batch, 4 heads, 512 tokens, 128 channels per head].
        query = torch.empty(1, 4, 512, 128, dtype=torch.bfloat16)
        trace_attention = make_fx(
            lambda x: F.scaled_dot_product_attention(x, x, x), tracing_mode="fake"
        )
        first_graph = swap_module.swap_sdpa_for_splash(trace_attention(query))
        splash_packet = torch.ops.recir.splash_attention
        splash_target = splash_packet.default
        self.assertIn(splash_target, [node.target for node in first_graph.graph.nodes])
        first_registration = ops_registry.all_aten_ops[splash_packet]
        self.assertIs(environment._get_op_or_decomp(splash_target), first_registration)

        second_graph = swap_module.swap_sdpa_for_splash(trace_attention(query))
        self.assertIn(splash_target, [node.target for node in second_graph.graph.nodes])
        self.assertIs(ops_registry.all_aten_ops[splash_packet], first_registration)
