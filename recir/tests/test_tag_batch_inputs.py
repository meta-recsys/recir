# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Exercise batch roles and placement through tracing and XLA lowering on CPU."""

from __future__ import annotations

import unittest
from unittest import mock

import jax
import torch
from jax.sharding import PartitionSpec
from recir.api import compile as compile_step, compile_from_gm, trace
from recir.backends.types import BackendType
from recir.backends.xla import XLAGSPMDBackend
from recir.distributed.parallel_mode import GSPMDParallel
from recir.lowering.xla_lower import _XLAModule, partial_lower_xla
from torch import fx, nn


def _evaluate(model: nn.Module, batch: torch.Tensor) -> torch.Tensor:
    """Evaluate a model with enough ATen ops on either side of an eager negation.

    Args:
        model (nn.Module): Model to run.
        batch (torch.Tensor): Model input batch.

    Returns:
        torch.Tensor: Output after the operations on both sides of the break.
    """
    value = model(batch)
    for _ in range(10):
        value = value + 0.1
    value = value.neg()
    for _ in range(10):
        value = value * 0.9
    return value


def _allow_xla_dispatch(node: fx.Node) -> bool:
    """Keep the negation in Torch.

    Args:
        node (fx.Node): Candidate node for XLA dispatch.

    Returns:
        bool: Whether this node may be dispatched to XLA.
    """
    return node.target != torch.ops.aten.neg.default


class _BoundaryGSPMDBackend(XLAGSPMDBackend):
    def dispatch(self, gm: fx.GraphModule) -> nn.Module:
        """Dispatch the graph while forcing an eager break at the negation.

        Args:
            gm (fx.GraphModule): Traced graph to segment.

        Returns:
            nn.Module: Graph containing XLA segments and the eager negation.
        """
        return partial_lower_xla(
            gm, backend_type=BackendType.XLA_GSPMD, node_predicate=_allow_xla_dispatch
        )


class TagBatchInputsTest(unittest.TestCase):
    def _check_batch_placement(self, *, shard_batch: bool, batch_size: int) -> None:
        """Check role, donation, and placement for a real traced graph.

        Args:
            shard_batch (bool): Whether to partition the batch across CPU devices.
            batch_size (int): Number of examples on this process.
        """
        self.assertEqual(jax.device_count(), 2)
        mode = GSPMDParallel(num_ranks=2, num_processes=1, shard_batch=shard_batch)
        model = nn.Linear(4, 4, bias=False).requires_grad_(False)
        batch = torch.arange(batch_size * 4, dtype=torch.float32).reshape(-1, 4)
        gm, flat_state = trace(_evaluate, model, batch, parallel_mode=mode)
        placeholders = [
            node
            for node in gm.graph.nodes
            if node.op == "placeholder"
            and isinstance(node.meta.get("val"), torch.Tensor)
        ]
        weight, user_input = placeholders
        self.assertTrue(weight.meta["is_state_input"])
        self.assertTrue(weight.meta["is_weight"])
        self.assertFalse(weight.meta["is_batch_input"])
        self.assertFalse(user_input.meta["is_state_input"])
        self.assertFalse(user_input.meta["is_weight"])
        self.assertTrue(user_input.meta["is_batch_input"])
        self.assertEqual(user_input.meta["batch_dim"], 0)
        self.assertEqual(tuple(user_input.meta["val"].shape), tuple(batch.shape))

        compiled = compile_from_gm(
            gm, flat_state, parallel_mode=mode, backend=_BoundaryGSPMDBackend()
        )
        segments = [m for m in compiled.gm.children() if isinstance(m, _XLAModule)]
        first, second = segments
        expected = _evaluate(model, batch)
        with mock.patch.object(jax, "jit", wraps=jax.jit) as jit:
            actual = compiled.gm(*compiled.flat_state, model, batch)[0]
        torch.testing.assert_close(actual, expected)

        first_jit, second_jit = [
            call.kwargs
            for call in jit.call_args_list
            if "donate_argnums" in call.kwargs
        ]
        user_index = next(
            index
            for index, node in enumerate(
                n for n in first.gm.graph.nodes if n.op == "placeholder"
            )
            if node.meta["is_batch_input"]
        )
        self.assertIn(user_index, first.safe_donate_indices or set())
        self.assertNotIn(user_index, first_jit["donate_argnums"])
        self.assertIn(0, second.safe_donate_indices or set())
        self.assertEqual(second_jit["donate_argnums"], ())

        input_spec = (
            PartitionSpec("torch_dist", None) if shard_batch else PartitionSpec()
        )
        output_spec = PartitionSpec("torch_dist") if shard_batch else PartitionSpec()
        self.assertEqual(first_jit["in_shardings"][user_index].spec, input_spec)
        self.assertEqual(first_jit["out_shardings"][0].spec, output_spec)
        self.assertEqual(second_jit["in_shardings"][0].spec, input_spec)

    def test_replicate_single_example_without_donating_batch(self) -> None:
        """Replicate a size-one batch across an eager break and protect it from donation."""
        self._check_batch_placement(shard_batch=False, batch_size=1)

    def test_shard_batch_at_eager_boundary_when_enabled(self) -> None:
        """Keep existing GSPMD data-parallel placement on both sides of a break."""
        self._check_batch_placement(shard_batch=True, batch_size=2)

    def test_reject_multi_process_replicated_batch_before_trace(self) -> None:
        """Reject multi-process replicated batches in standalone and legacy tracing."""
        mode = GSPMDParallel(num_ranks=2, num_processes=2, shard_batch=False)
        model = nn.Linear(4, 4)
        batch = torch.ones(1, 4)
        with mock.patch.object(model, "forward", wraps=model.forward) as forward:
            with self.assertRaisesRegex(ValueError, "requires a single process"):
                trace(_evaluate, model, batch, parallel_mode=mode)
            with self.assertRaisesRegex(ValueError, "requires a single process"):
                compile_step(mode)(_evaluate)(model, batch)
        forward.assert_not_called()
