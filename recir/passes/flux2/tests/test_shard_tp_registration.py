# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Exercise marker registration in a separate lazy-import process."""

from __future__ import annotations

import _imp
import unittest
from importlib import import_module

import torch

# @dep=//recir/passes/flux2:shard_tp_insert
# @dep=//recir/torchax:torchax


def _build_mlp_graph() -> torch.fx.GraphModule:
    """Build a SiLU-gated graph with [batch=1, sequence=2, hidden=4] inputs."""
    graph = torch.fx.Graph()
    gate = graph.placeholder("gate")
    up = graph.placeholder("up")
    gate.meta["val"] = up.meta["val"] = torch.empty((1, 2, 4), device="meta")
    silu = graph.call_function(torch.ops.aten.silu.default, args=(gate,))
    graph.output(graph.call_function(torch.ops.aten.mul.Tensor, args=(silu, up)))
    return torch.fx.GraphModule({}, graph)


class ShardTpRegistrationTest(unittest.TestCase):
    def test_registers_marker_schema_and_lowering_on_first_pass_use(self) -> None:
        self.assertTrue(vars(_imp)["is_lazy_imports_enabled"]())
        self.assertFalse(hasattr(torch.ops.recir, "shard_tp"))
        self.assertFalse(hasattr(torch.ops.recir, "splash_attention"))
        marker_pass = import_module("recir.passes.flux2.shard_tp_insert")
        self.assertIs(
            marker_pass.shard_tp_insert, marker_pass.insert_tensor_parallel_markers
        )
        self.assertFalse(hasattr(torch.ops.recir, "shard_tp"))
        self.assertFalse(hasattr(torch.ops.recir, "splash_attention"))

        gm = marker_pass.shard_tp_insert(gm=_build_mlp_graph(), mark_attention=False)
        packet = torch.ops.recir.shard_tp
        self.assertEqual(
            [n.args[1] for n in gm.graph.nodes if n.target is packet.default], [2, 2]
        )
        self.assertFalse(hasattr(torch.ops.recir, "splash_attention"))
        registry = import_module("recir.torchax.ops.ops_registry").all_aten_ops
        lowering = registry[packet]
        marker_pass.insert_tensor_parallel_markers(
            gm=_build_mlp_graph(), mark_attention=False
        )
        self.assertIs(registry[packet], lowering)
