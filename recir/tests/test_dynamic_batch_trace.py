# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""A symbolic batch dimension survives the HybridParallel trace machinery."""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn
from recir.compiler.tracing import _discover_for_region_transforms
from recir.ops.decompositions import SPMD_DECOMP_TABLE
from recir.region_transforms.inference_swap import InferenceSwapTransform
from torch._dynamo.source import LocalSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import (
    DimDynamic,
    ShapeEnv,
    StatelessSymbolicContext,
)


class _PaddedOffsets(nn.Module):
    def forward(self, lengths: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.pad(torch.cumsum(lengths, dim=0), (1, 0))


def _symbolic_lengths(mode: FakeTensorMode) -> torch.Tensor:
    return mode.from_tensor(
        torch.arange(16, dtype=torch.int32),
        static_shapes=False,
        source=LocalSource("lengths"),
        symbolic_context=StatelessSymbolicContext(dynamic_sizes=[DimDynamic.DYNAMIC]),
    )


def _step(mod: nn.Module, lengths: torch.Tensor) -> torch.Tensor:
    return mod(lengths)


def _shape_env(mode: FakeTensorMode) -> ShapeEnv:
    shape_env = mode.shape_env
    assert shape_env is not None
    return shape_env


class DynamicBatchTraceTest(unittest.TestCase):
    def test_pad_keeps_batch_symbolic_under_fake_tracing(self) -> None:
        mode = FakeTensorMode(allow_non_fake_inputs=True, shape_env=ShapeEnv())
        lengths = _symbolic_lengths(mode)

        gm = make_fx(
            _PaddedOffsets(),
            tracing_mode="fake",
            decomposition_table=SPMD_DECOMP_TABLE,
            _allow_non_fake_inputs=False,
        )(lengths)

        output = next(n for n in gm.graph.nodes if n.op == "output").args[0]
        self.assertEqual(str(output.meta["val"].shape[0]), f"{lengths.shape[0]} + 1")
        self.assertEqual(_shape_env(mode).guards, [])
        example = torch.tensor([2, 0, 3], dtype=torch.int32)
        torch.testing.assert_close(gm(example), torch.tensor([0, 2, 2, 5]))

    def test_discovery_adds_no_guards_to_the_trace_shape_env(self) -> None:
        mode = FakeTensorMode(allow_non_fake_inputs=True, shape_env=ShapeEnv())
        lengths = _symbolic_lengths(mode)
        mod = _PaddedOffsets()

        discovery = _discover_for_region_transforms(
            [InferenceSwapTransform()],
            _step,
            (mod, lengths),
            {},
            mod=mod,
            fake_mode=mode,
        )

        self.assertIsNotNone(discovery)
        shape_env = _shape_env(mode)
        batch = lengths.shape[0]
        assert isinstance(batch, torch.SymInt)
        self.assertEqual(shape_env.guards, [])
        self.assertNotIn(batch.node.expr, shape_env.replacements)
