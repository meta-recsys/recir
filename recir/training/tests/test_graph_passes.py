# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import os
import unittest
from unittest import mock

import torch
from recir.distributed.sharding_plan import EmbeddingShardingPlan
from recir.passes import pass_registry, remove_copy_from_optimizer
from recir.training import compile as recir_compile
from recir.training.compile import (
    compile_gspmd_step,
    compile_hdp_step,
    RecirCompileSpec,
    RecirMode,
)


def _my_pass(_gm: object) -> None:
    pass


class GraphPassesTest(unittest.TestCase):
    def test_hdp_caller_preserves_defaults_before_spec_passes(self) -> None:
        spec = RecirCompileSpec(
            mode=RecirMode.HDP_GPU,
            device=torch.device("cpu"),
            embedding_plan=EmbeddingShardingPlan(),
            graph_passes=(_my_pass,),
        )
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        with (
            mock.patch.object(recir_compile, "build_default_pg_mesh"),
            mock.patch.object(recir_compile, "compile_step") as compile_step,
        ):
            compile_hdp_step(
                model,
                optimizer,
                optimizer,
                None,
                spec,
                flatten_batch=lambda batch, **kwargs: (),
            )
        backend = compile_step.call_args.kwargs["backend"]
        self.assertEqual(
            (remove_copy_from_optimizer, _my_pass), tuple(backend.optimize_passes)
        )

    def test_spec_reads_pass_names_from_the_environment(self) -> None:
        with mock.patch.dict(os.environ, {"RECIR_GRAPH_PASSES": "a,b"}):
            spec = RecirCompileSpec(
                mode=RecirMode.GSPMD_TPU, device=torch.device("cpu")
            )
        self.assertEqual(("a", "b"), tuple(spec.graph_passes))

    def test_gspmd_backend_runs_the_spec_passes(self) -> None:
        spec = RecirCompileSpec(
            mode=RecirMode.GSPMD_TPU,
            device=torch.device("cpu"),
            graph_passes=("mine",),
        )
        model = torch.nn.Linear(2, 2)
        with (
            mock.patch.object(
                pass_registry, "named_graph_passes", return_value={"mine": _my_pass}
            ),
            mock.patch.object(recir_compile, "compile_step") as compile_step,
        ):
            compile_gspmd_step(
                model,
                torch.optim.SGD(model.parameters(), lr=0.1),
                None,
                [],
                spec,
                flatten_batch=lambda batch, **kwargs: (),
            )
        backend = compile_step.call_args.kwargs["backend"]
        self.assertEqual((_my_pass,), tuple(backend.optimize_passes))
