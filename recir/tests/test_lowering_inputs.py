# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``lower_inputs`` and the subgraphs ``segment_and_lower`` reports as it extracts them."""

import dataclasses
import sys
import types
import unittest
from contextlib import contextmanager
from typing import Any, cast, Iterator
from unittest import mock

import torch
import torch.nn as nn
from recir.composite import Part
from recir.lowering.lowering_inputs import lower_inputs, WHOLE
from recir.lowering.lowering_utils import (
    ExtractedSubgraph,
    LazilyBuiltModule,
    segment_and_lower,
)
from recir.lowering.torchtpu_lower import _TorchTPUModule
from recir.observability import lowering_observer
from recir.observability.lowering_observer import SnapshotLoweringObserver
from recir.passes.iter_graph_module import IterGraphModule
from recir.pipeline import build_pipeline, PipelinedGraphModule, SteadyStateGraphModule
from recir.pipeline_strategies import sdd_pipeline_config
from recir.tests.test_utils import _graph, _NoopBackend, _region_graph, _two_runs
from torch import fx
from torch.fx.experimental.proxy_tensor import make_fx


def _pipeline() -> PipelinedGraphModule:
    gm = build_pipeline(_region_graph(), sdd_pipeline_config())
    assert isinstance(gm, PipelinedGraphModule)
    return gm


def _steady_state() -> SteadyStateGraphModule:
    config = dataclasses.replace(sdd_pipeline_config(), materialize_steady_state=True)
    gm = build_pipeline(_region_graph(), config)
    assert isinstance(gm, SteadyStateGraphModule)
    return gm


def _stages(gm: PipelinedGraphModule) -> list[nn.Module]:
    return [gm.split_gm.get_submodule(cast(str, c.target)) for c in gm._stage_calls]


def _iter_graph() -> IterGraphModule:
    gm = mock.MagicMock(spec=IterGraphModule)
    gm.setup_gm, gm.main_gm, gm.cleanup_gm = _graph(), _graph(), _graph()
    gm.lower_parts = lambda lower: IterGraphModule.lower_parts(gm, lower)
    return gm


def _lower(
    gm: fx.GraphModule,
    *,
    on_subgraph_extracted: Any = None,
    reject: Any = None,
    module_factory: Any = lambda sub: sub,
) -> fx.GraphModule:
    return segment_and_lower(
        gm,
        compatibility_fn=lambda n: (n is not reject, "rejected"),
        module_factory=module_factory,
        on_subgraph_extracted=on_subgraph_extracted,
    )


def _extract_once(
    gm: fx.GraphModule, *, on_subgraph_extracted: Any = None
) -> fx.GraphModule:
    on_subgraph_extracted(ExtractedSubgraph("subgraph_0", gm, nn.Identity()))
    return gm


def _recorder() -> Any:
    return mock.create_autospec(SnapshotLoweringObserver, instance=True)


class ExtractReportTest(unittest.TestCase):
    def test_each_subgraph_is_reported_in_extraction_order(self) -> None:
        gm = make_fx(_two_runs)(torch.randn(4))
        middle = [n for n in gm.graph.nodes if n.op == "call_function"][12]
        subgraphs: list[ExtractedSubgraph] = []
        lowered = _lower(gm, on_subgraph_extracted=subgraphs.append, reject=middle)
        self.assertEqual([s.name for s in subgraphs], ["subgraph_0", "subgraph_1"])
        for subgraph in subgraphs:
            self.assertIs(subgraph.module, lowered.get_submodule(subgraph.name))


class TraversalTest(unittest.TestCase):
    def lowered(self, gm: Any) -> list[fx.GraphModule]:
        seen: list[fx.GraphModule] = []

        def lower(
            graph: fx.GraphModule, *, on_subgraph_extracted: Any = None
        ) -> fx.GraphModule:
            seen.append(graph)
            return graph

        lower_inputs(gm, lower)
        return seen

    def test_whole_graph(self) -> None:
        gm = _graph()
        self.assertEqual(self.lowered(gm), [gm])

    def test_iter_graph_phases(self) -> None:
        gm = _iter_graph()
        phases = [gm.setup_gm, gm.main_gm, gm.cleanup_gm]
        self.assertEqual(self.lowered(gm), phases)

    def test_pipeline_stages(self) -> None:
        gm = _pipeline()
        self.assertEqual(self.lowered(gm), list(gm.stage_graph_modules()))

    def test_pipeline_stages_are_replaced_by_the_lowered_modules(self) -> None:
        gm = _pipeline()
        lowered: list[nn.Module] = []

        def lower(
            graph: fx.GraphModule, *, on_subgraph_extracted: Any = None
        ) -> nn.Module:
            lowered.append(nn.Identity())
            return lowered[-1]

        lower_inputs(gm, lower)
        self.assertEqual(_stages(gm), lowered)

    def test_steady_state_graph(self) -> None:
        gm = _steady_state()
        steady = gm.steady_gm
        self.assertEqual(self.lowered(gm), [steady])

    def test_without_an_observer_lower_gets_no_callback(self) -> None:
        lower = mock.Mock(side_effect=lambda gm: gm)
        gm = _graph()
        self.assertIs(lower_inputs(gm, lower), gm)
        lower.assert_called_once_with(gm)


class ObserverTest(unittest.TestCase):
    def parts(self, gm: Any) -> list[Part]:
        observer = _recorder()
        lower_inputs(gm, _extract_once, observer)
        return [c.args[0] for c in observer.subgraph_extracted.call_args_list]

    def test_whole_graph(self) -> None:
        self.assertEqual(self.parts(_graph()), [WHOLE])

    def test_iter_graph_phases(self) -> None:
        self.assertEqual(
            self.parts(_iter_graph()), [Part("setup"), Part("main"), Part("cleanup")]
        )

    def test_pipeline_stages_are_numbered(self) -> None:
        gm = _pipeline()
        self.assertEqual(
            self.parts(gm),
            [Part(name, index) for index, name in enumerate(gm._stage_names)],
        )

    def test_steady_state_graph(self) -> None:
        self.assertEqual(self.parts(_steady_state()), [Part("steady")])

    def test_observer_fault_never_fails_lowering(self) -> None:
        def lower(gm: fx.GraphModule, **kwargs: Any) -> fx.GraphModule:
            return _lower(gm, module_factory=lambda sub: LazilyBuiltModule(), **kwargs)

        with (
            mock.patch.object(
                lowering_observer, "BuildTicket", side_effect=RuntimeError
            ),
            self.assertLogs("recir.observability", level="WARNING") as logs,
        ):
            lowered = lower_inputs(
                _graph(), lower, SnapshotLoweringObserver(mock.Mock(), "test")
            )
        self.assertIn("subgraph_0", dict(lowered.named_children()))
        self.assertIn("whole subgraph_0 build not reserved", logs.output[0])


def _events(observer: Any) -> list[tuple[str, str]]:
    return [(name, args[0].name) for name, args, _ in observer.mock_calls]


def _raising(
    gm: fx.GraphModule, *, on_subgraph_extracted: Any = None
) -> fx.GraphModule:
    raise RuntimeError("lowering")


class LifecycleTest(unittest.TestCase):
    def test_each_input_is_reported_before_its_subgraphs(self) -> None:
        observer = _recorder()
        lower_inputs(_graph(), _extract_once, observer)
        self.assertEqual(
            _events(observer)[:2],
            [("input", "whole"), ("subgraph_extracted", "whole")],
        )

    def test_every_phase_is_reported_in_order(self) -> None:
        observer = _recorder()
        lower_inputs(_iter_graph(), _extract_once, observer)
        self.assertEqual(
            [e for e in _events(observer) if e[0] == "input"],
            [("input", "setup"), ("input", "main"), ("input", "cleanup")],
        )

    def test_lowered_reports_the_result(self) -> None:
        observer = _recorder()
        result = lower_inputs(_graph(), _extract_once, observer)
        self.assertEqual(
            _events(observer),
            [("input", "whole"), ("subgraph_extracted", "whole"), ("lowered", "whole")],
        )
        observer.lowered.assert_called_once_with(WHOLE, result)

    def test_a_raising_lowering_raises_after_its_input_is_reported(self) -> None:
        observer = _recorder()
        with self.assertRaisesRegex(RuntimeError, "lowering"):
            lower_inputs(_graph(), _raising, observer)
        self.assertEqual(_events(observer), [("input", "whole")])


class _LoweringBackend(_NoopBackend):
    def dispatch(self, gm: fx.GraphModule) -> nn.Module:
        return self._lower_inputs(gm, _lower)


class BackendLowerInputsTest(unittest.TestCase):
    def test_plain_graph_is_lowered(self) -> None:
        lowered = _LoweringBackend().dispatch(_graph())
        self.assertIn("subgraph_0", dict(lowered.named_children()))

    def test_every_backend_lowers_each_pipeline_stage(self) -> None:
        seen: list[fx.GraphModule] = []

        def lower(
            graph: fx.GraphModule, *, on_subgraph_extracted: Any = None
        ) -> fx.GraphModule:
            seen.append(graph)
            return graph

        pipeline = _pipeline()
        _LoweringBackend()._lower_inputs(pipeline, lower)
        self.assertEqual(seen, list(pipeline.stage_graph_modules()))


class PartTest(unittest.TestCase):
    def test_labels_are_identifiers_and_unique_within_a_module(self) -> None:
        self.assertEqual(Part("main").label, "main")
        self.assertEqual(
            [Part("route start", 0).label, Part("a", 1).label, Part("a", 2).label],
            ["stage0_route_start", "stage1_a", "stage2_a"],
        )


class TorchTPUCompileScopeTest(unittest.TestCase):
    def test_tpu_backend_compiles_inside_the_compile_scope(self) -> None:
        inside, seen = [False], []

        @contextmanager
        def scope() -> Iterator[None]:
            inside[0] = True
            try:
                yield
            finally:
                inside[0] = False

        class _FakeTpuBackend:
            def __call__(self, gm: fx.GraphModule, args: Any) -> fx.GraphModule:
                seen.append(inside[0])
                return gm

        backend = types.ModuleType("torch_tpu._internal.compile._backend")
        vars(backend)["TpuBackend"] = _FakeTpuBackend
        fake_torch_tpu = {
            name: types.ModuleType(name)
            for name in (
                "torch_tpu",
                "torch_tpu._internal",
                "torch_tpu._internal.compile",
            )
        }
        module = _TorchTPUModule(_graph())
        module.compile_scope = scope
        with (
            mock.patch.dict(sys.modules, {**fake_torch_tpu, backend.__name__: backend}),
            mock.patch.object(_TorchTPUModule, "_to_tpu", side_effect=list),
        ):
            module(torch.randn(4))
            module(torch.randn(4))
        self.assertEqual(seen, [True])
