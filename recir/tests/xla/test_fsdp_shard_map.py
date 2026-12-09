# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.


"""Unit tests for FSDP support in the shard_map path (R5).

R5 makes ``_XLAModule._jit_shard_map`` consume the typed ``recir_state_layout``
meta (via ``get_state_layout``) produced by ``DataParallel`` / ``ParallelMode``
(R4), replacing the old ``is_fsdp_sharded`` bool. These tests assert that, given
placeholders tagged with an ``FSDPWeightShardSpec``, ``_jit_shard_map`` builds
the shard_map in/out ``PartitionSpec``s that the original FSDP-on-XLA path produced:

  * FSDP-weight and batch inputs -> ``P("torch_dist")`` (Shard(0)); everything
    else replicated ``P()``.
  * FSDP-derived outputs (including user diagnostics that carry /N shards) ->
    ``P("torch_dist", None...)`` (Shard(0)); other user and replicated outputs
    -> ``P()``.

These are STRUCTURAL: the specs are captured by patching ``shard_map`` to record
them and short-circuit before JAX lowering, so the test is hermetic and does not
execute the multi-device all_gather / reduce_scatter collectives. A full numeric
shard_map FSDP forward+step needs the multi-GPU / multi-process harness in
test_gspmd.py (``DataParallel`` + ``XLAShardMapBackend`` under DTensorTestBase);
the single-process end-to-end numeric analogue for the GSPMD path lives in
test_fsdp_gspmd.py::TestGSPMDFSDPSingleProcess.
"""

import unittest
from typing import Any, Dict, Optional, Tuple
from unittest import mock
from unittest.mock import patch

import jax
import torch
import torch.fx as fx
from jax.sharding import PartitionSpec as P
from recir.backends.types import BackendType
from recir.distributed.sharding_spec import FSDPWeightShardSpec, set_state_layout
from recir.lowering.xla_lower import _XLAModule, logger as xla_lower_logger

# IMPORTANT: must run BEFORE any `import jax` so the cuda plugin path patch
# is in effect when jax.devices() / jax.* first triggers plugin discovery.
from recir.tests.xla import _jax_cuda_plugin_fix  # noqa: F401, I001


class _StopBeforeLowering(Exception):
    """Sentinel raised from the patched ``shard_map`` once specs are captured,
    so ``_jit_shard_map`` stops before the JAX lower/compile (no collectives)."""


def _set_val(node: fx.Node, shape: Tuple[int, ...]) -> None:
    """Attach a fake ``node.meta['val']`` so ``_leaf_ndim`` sees an ndim."""
    node.meta["val"] = torch.empty(shape)


class ShardMapFsdpSpecsTest(unittest.TestCase):
    """``_jit_shard_map`` in/out specs are driven by ``recir_state_layout``."""

    N: int = 4  # device world size (P * D)
    PROC: int = 2  # process world size

    def _fsdp_spec(self) -> FSDPWeightShardSpec:
        return FSDPWeightShardSpec(
            shard_dim=0, device_world_size=self.N, process_world_size=self.PROC
        )

    def _capture_specs(
        self,
        gm: fx.GraphModule,
        torch_output_indices: Optional[set[int]] = None,
        device_output_indices: Optional[set[int]] = None,
        final_output_indices: Optional[set[int]] = None,
        break_input_indices: Optional[set[int]] = None,
    ) -> Tuple[Any, Any]:
        """Run the real ``_jit_shard_map`` and capture the specs it hands to
        ``shard_map``, short-circuiting before the JAX lowering."""
        module = _XLAModule(gm, backend_type=BackendType.XLA_SHARD_MAP)
        module.torch_output_indices = torch_output_indices
        module.device_output_indices = device_output_indices or set()
        module.final_output_indices = final_output_indices or set()
        # A device-resident output feeds a graph break.
        module.break_input_indices = (
            break_input_indices or set()
        ) | module.device_output_indices
        captured: Dict[str, Any] = {}

        def _fake_shard_map(
            fn: Any, mesh: Any, in_specs: Any, out_specs: Any, **kwargs: Any
        ) -> Any:
            captured["in_specs"] = in_specs
            captured["out_specs"] = out_specs
            raise _StopBeforeLowering()

        with patch("recir.lowering.xla_lower.shard_map", _fake_shard_map):
            with self.assertRaises(_StopBeforeLowering):
                module._jit_shard_map(lambda *a: a, (), torch.device("cpu"))
        return captured["in_specs"], captured["out_specs"]

    def test_state_layout_drives_in_and_out_specs(self) -> None:
        # placeholders: w (FSDP weight), x (batch input), b (replicated).
        graph = fx.Graph()
        w = graph.placeholder("w")
        set_state_layout(w, self._fsdp_spec())
        _set_val(w, (self.N, 3))
        x = graph.placeholder("x")
        x.meta["is_batch_input"] = True
        _set_val(x, (8, 3))
        b = graph.placeholder("b")
        _set_val(b, (3,))
        # outputs: updated FSDP weight (Shard(0)) + replicated bias (P()).
        graph.output((w, b))
        gm = fx.GraphModule(torch.nn.Module(), graph)

        in_specs, out_specs = self._capture_specs(gm)

        # FSDP + batch inputs -> Shard(0); replicated input -> P().
        self.assertEqual(in_specs, (P("torch_dist"), P("torch_dist"), P()))
        # FSDP-derived 2D output -> Shard(0) = P("torch_dist", None);
        # replicated output -> P().
        self.assertEqual(out_specs, (P("torch_dist", None), P()))

    def test_legacy_is_fsdp_sharded_bool_is_ignored(self) -> None:
        # A placeholder carrying ONLY the legacy ``is_fsdp_sharded`` bool (no
        # typed ``recir_state_layout``) must be treated as replicated: the R5
        # shard_map path reads the spec via ``get_state_layout``, not the bool.
        graph = fx.Graph()
        w = graph.placeholder("w")
        w.meta["is_fsdp_sharded"] = True  # legacy bool, deliberately no spec
        _set_val(w, (self.N, 3))
        graph.output((w,))
        gm = fx.GraphModule(torch.nn.Module(), graph)

        in_specs, out_specs = self._capture_specs(gm)

        self.assertEqual(in_specs, (P(),))
        self.assertEqual(out_specs, (P(),))

    def test_fsdp_derived_torch_output_keeps_sharded_layout(self) -> None:
        graph = fx.Graph()
        w = graph.placeholder("w")
        set_state_layout(w, self._fsdp_spec())
        _set_val(w, (self.N, 3))
        diagnostic = graph.call_function(torch.ops.aten.clone.default, args=(w,))
        _set_val(diagnostic, (self.N, 3))
        scalar = graph.call_function(torch.ops.aten.sum.default, args=(w,))
        _set_val(scalar, ())
        graph.output((diagnostic, scalar))
        gm = fx.GraphModule(torch.nn.Module(), graph)

        in_specs, out_specs = self._capture_specs(
            gm,
            torch_output_indices={0, 1},
        )

        self.assertEqual(in_specs, (P("torch_dist"),))
        self.assertEqual(out_specs, (P("torch_dist", None), P()))

    def test_dead_state_inputs_are_donated_but_batch_inputs_are_not(self) -> None:
        graph = fx.Graph()
        w = graph.placeholder("w")
        set_state_layout(w, self._fsdp_spec())
        _set_val(w, (self.N, 3))
        x = graph.placeholder("x")
        x.meta["is_batch_input"] = True
        _set_val(x, (8, 3))
        state = graph.placeholder("state")
        _set_val(state, (3,))
        graph.output((w, state))
        gm = fx.GraphModule(torch.nn.Module(), graph)
        module = _XLAModule(gm, backend_type=BackendType.XLA_SHARD_MAP)
        module.safe_donate_indices = {0, 1, 2}
        captured: Dict[str, Any] = {}

        def _fake_shard_map(fn: Any, **kwargs: Any) -> Any:
            return fn

        def _fake_jit(fn: Any, **kwargs: Any) -> Any:
            captured.update(kwargs)
            raise _StopBeforeLowering()

        with (
            patch("recir.lowering.xla_lower.shard_map", _fake_shard_map),
            patch("recir.lowering.xla_lower.jax.jit", _fake_jit),
        ):
            with self.assertRaises(_StopBeforeLowering):
                module._jit_shard_map(lambda *a: a, (), torch.device("cpu"))

        self.assertEqual(captured["donate_argnums"], (0, 2))

    def test_donated_state_output_feeds_the_next_step(self) -> None:
        graph = fx.Graph()
        state = graph.placeholder("state")
        _set_val(state, (2,))
        batch = graph.placeholder("batch")
        batch.meta["is_batch_input"] = True
        _set_val(batch, (2,))
        updated = graph.call_function(torch.ops.aten.add.Tensor, args=(state, batch))
        _set_val(updated, (2,))
        graph.output((updated,))
        gm = fx.GraphModule(torch.nn.Module(), graph)
        module = _XLAModule(gm, backend_type=BackendType.XLA_SHARD_MAP)
        module.safe_donate_indices = {0}
        module.keep_jax_output = True
        _, run = module._jit_shard_map(
            lambda state_value, batch_value: (state_value + batch_value,),
            (torch.tensor([1.0, 2.0]), torch.tensor([2.0, 3.0])),
            torch.device("cpu"),
        )

        first = run(torch.tensor([1.0, 2.0]), torch.tensor([2.0, 3.0]))
        second = run(first[0], torch.tensor([4.0, 5.0]))

        self.assertEqual(jax.device_get(second[0]).tolist(), [7.0, 10.0])

    def test_fsdp_input_uses_process_count_for_global_shape(self) -> None:
        graph = fx.Graph()
        weight = graph.placeholder("weight")
        set_state_layout(weight, self._fsdp_spec())
        _set_val(weight, (8, 3))
        graph.output((weight,))
        gm = fx.GraphModule(torch.nn.Module(), graph)
        module = _XLAModule(gm, backend_type=BackendType.XLA_SHARD_MAP)
        fake_compiled = mock.Mock(return_value=())
        fake_compiled.memory_analysis = None
        fake_lowered = mock.Mock()
        fake_lowered.compile.return_value = fake_compiled
        fake_jitted = mock.Mock()
        fake_jitted.lower.return_value = fake_lowered

        with (
            patch(
                "recir.lowering.xla_lower._get_global_devices",
                return_value=list(jax.devices()),
            ),
            patch(
                "recir.lowering.xla_lower._get_local_devices",
                return_value=list(jax.devices())[:1],
            ),
            patch("recir.lowering.xla_lower.shard_map", side_effect=lambda fn, **_: fn),
            patch("recir.lowering.xla_lower.jax.jit", return_value=fake_jitted),
            mock.patch.object(
                module,
                "_to_sharded_jax",
                return_value=mock.sentinel.sharded_weight,
            ) as to_sharded_jax,
        ):
            _, run = module._jit_shard_map(
                lambda value: (value,),
                (torch.ones(8, 3),),
                torch.device("cpu"),
            )
            run(torch.ones(8, 3))

        self.assertEqual(2, to_sharded_jax.call_count)
        for call in to_sharded_jax.call_args_list:
            self.assertEqual(
                len(jax.devices()),
                call.kwargs["fsdp_host_shard_count"],
            )

    def test_fsdp_output_without_ndim_meta_raises(self) -> None:
        # An FSDP-derived (non-torch) output leaf with no usable ndim meta is a
        # meta-propagation gap: building a replicated P() spec would read only
        # device-0's shard and shrink the updated /N weight by mesh size every
        # step, so _jit_shard_map must raise instead of silently mis-sharding.
        graph = fx.Graph()
        w = graph.placeholder("w")
        set_state_layout(w, self._fsdp_spec())
        _set_val(w, (self.N, 3))
        # An op tracing back to the FSDP weight but carrying NO val meta.
        relu = graph.call_function(torch.ops.aten.relu.default, args=(w,))
        graph.output((relu,))
        gm = fx.GraphModule(torch.nn.Module(), graph)
        module = _XLAModule(gm, backend_type=BackendType.XLA_SHARD_MAP)
        module.torch_output_indices = None
        with self.assertRaises(RuntimeError):
            module._jit_shard_map(lambda *a: a, (), torch.device("cpu"))

    def test_device_resident_output_is_batch_sharded(self) -> None:
        # A device-resident graph break reads each device's block, so its input
        # is Shard(0); a host-bound output keeps P().
        graph = fx.Graph()
        x = graph.placeholder("x")
        x.meta["is_batch_input"] = True
        _set_val(x, (8, 3))
        ids = graph.call_function(torch.ops.aten.relu.default, args=(x,))
        _set_val(ids, (8, 3))
        host = graph.call_function(torch.ops.aten.sum.default, args=(x,))
        _set_val(host, ())
        graph.output((ids, host))
        gm = fx.GraphModule(torch.nn.Module(), graph)

        _, out_specs = self._capture_specs(gm, device_output_indices={0})

        self.assertEqual(out_specs, (P("torch_dist", None), P()))

    def test_per_device_handoff_is_sharded_along_its_batch_dim(self) -> None:
        # In a subgraph next to a device-resident break, a batch value handed to
        # the next subgraph is this device's block along its batch_dim, entering
        # and leaving; a final output keeps P().
        graph = fx.Graph()
        x = graph.placeholder("x")
        x.meta.update(is_batch_input=True, batch_dim=1)
        _set_val(x, (3, 8))
        handoff = graph.call_function(torch.ops.aten.relu.default, args=(x,))
        handoff.meta.update(is_batch_input=True, batch_dim=1)
        _set_val(handoff, (3, 8))
        ids = graph.call_function(torch.ops.aten.neg.default, args=(x,))
        _set_val(ids, (3, 8))
        loss = graph.call_function(torch.ops.aten.sum.default, args=(x,))
        loss.meta["is_batch_input"] = True
        _set_val(loss, (1,))
        graph.output((handoff, ids, loss))
        gm = fx.GraphModule(torch.nn.Module(), graph)

        in_specs, out_specs = self._capture_specs(
            gm, device_output_indices={1}, final_output_indices={2}
        )

        self.assertEqual(in_specs, (P(None, "torch_dist"),))
        self.assertEqual(out_specs, (P(None, "torch_dist"), P("torch_dist", None), P()))

    def test_batch_handoff_without_device_resident_break_is_sharded(self) -> None:
        # The parent graph holds every device's rows, so a batch value handed to
        # an eager node leaves sharded even with no device-resident break.
        graph = fx.Graph()
        x = graph.placeholder("x")
        x.meta.update(is_batch_input=True, batch_dim=0)
        _set_val(x, (8, 3))
        handoff = graph.call_function(torch.ops.aten.relu.default, args=(x,))
        handoff.meta.update(is_batch_input=True, batch_dim=0)
        _set_val(handoff, (8, 3))
        graph.output((handoff,))
        gm = fx.GraphModule(torch.nn.Module(), graph)

        _, out_specs = self._capture_specs(gm, torch_output_indices={0})

        self.assertEqual(out_specs, (P("torch_dist", None),))

    def test_untagged_break_input_is_sharded_on_dim_0(self) -> None:
        # A graph break reads each device's block stacked on dim 0, even when
        # batch propagation lost the tag on the way (e.g. through ``>>``).
        graph = fx.Graph()
        x = graph.placeholder("x")
        x.meta.update(is_batch_input=True, batch_dim=0)
        _set_val(x, (8,))
        ids = graph.call_function(torch.ops.aten.__rshift__.Scalar, args=(x, 1))
        _set_val(ids, (8,))
        graph.output((ids,))
        gm = fx.GraphModule(torch.nn.Module(), graph)

        _, out_specs = self._capture_specs(
            gm, torch_output_indices={0}, break_input_indices={0}
        )

        self.assertEqual(out_specs, (P("torch_dist"),))

    def test_break_input_handed_on_enters_on_dim_0(self) -> None:
        # The producer stacks a break input on dim 0 for the break, so a later
        # subgraph reads it there too, whatever its batch_dim.
        graph = fx.Graph()
        h = graph.placeholder("h")
        h.meta.update(is_batch_input=True, batch_dim=1, xla_break_input=True)
        _set_val(h, (4, 8))
        graph.output((h,))
        in_specs, _ = self._capture_specs(
            fx.GraphModule(torch.nn.Module(), graph), final_output_indices={0}
        )
        self.assertEqual(in_specs, (P("torch_dist"),))

    def test_untagged_handoff_crosses_on_dim_0(self) -> None:
        # Producer and consumer of a handoff agree on dim 0, so each device
        # reads back its own block whether the value is per device or not.
        graph = fx.Graph()
        x = graph.placeholder("x")
        x.meta.update(is_batch_input=True, batch_dim=0)
        _set_val(x, (8,))
        ids = graph.call_function(torch.ops.aten.__rshift__.Scalar, args=(x, 1))
        ids.meta["xla_handoff"] = True
        _set_val(ids, (8,))
        graph.output((ids,))
        _, out_specs = self._capture_specs(fx.GraphModule(torch.nn.Module(), graph))
        self.assertEqual(out_specs, (P("torch_dist"),))

        graph = fx.Graph()
        h = graph.placeholder("h")
        h.meta["xla_handoff"] = True
        _set_val(h, (8, 3))
        graph.output((h,))
        in_specs, _ = self._capture_specs(
            fx.GraphModule(torch.nn.Module(), graph), final_output_indices={0}
        )
        self.assertEqual(in_specs, (P("torch_dist"),))

    def test_weights_only_handoff_leaves_one_copy_per_device(self) -> None:
        graph = fx.Graph()
        w = graph.placeholder("w")
        _set_val(w, (3,))
        out = graph.call_function(torch.ops.aten.relu.default, args=(w,))
        out.meta["xla_handoff"] = True
        _set_val(out, (3,))
        graph.output((out,))
        in_specs, out_specs = self._capture_specs(
            fx.GraphModule(torch.nn.Module(), graph)
        )
        self.assertEqual((in_specs, out_specs), ((P(),), (P("torch_dist"),)))

    def test_0d_handoff_out_is_logged_with_its_op(self) -> None:
        graph = fx.Graph()
        x = graph.placeholder("x")
        _set_val(x, (3,))
        total = graph.call_function(torch.ops.aten.sum.default, args=(x,))
        total.meta["xla_handoff"] = True
        _set_val(total, ())
        graph.output((total,))
        with self.assertLogs(xla_lower_logger, level="INFO") as logs:
            self._capture_specs(fx.GraphModule(torch.nn.Module(), graph))
        self.assertIn(
            f"shard_map: 0-d handoffs out: {total.name}=aten.sum.default(x)",
            "\n".join(logs.output),
        )


class CompileXlaRouteTest(unittest.TestCase):
    """``_compile_xla`` runs a collective-free subgraph in ``shard_map`` when it
    has batch inputs, exchanges values with a device-resident graph break, or
    hands values to or from another subgraph."""

    def _route(
        self,
        device_output_indices: set[int],
        args: Tuple[Any, ...],
        is_batch: bool = False,
        handoff: bool = False,
    ) -> Any:
        graph = fx.Graph()
        x = graph.placeholder("x")
        x.meta["is_batch_input"] = is_batch
        x.meta["xla_handoff"] = handoff
        _set_val(x, (8, 3))
        graph.output((x,))
        module = _XLAModule(
            fx.GraphModule(torch.nn.Module(), graph),
            backend_type=BackendType.XLA_SHARD_MAP,
        )
        module.device_output_indices = device_output_indices
        with (
            patch.object(
                _XLAModule, "_jit_shard_map", return_value=(None, "shard_map")
            ),
            patch.object(_XLAModule, "_jit_plain", return_value=(None, "plain")),
        ):
            return module._compile_xla(*args)

    def test_routes(self) -> None:
        host_arg = (torch.ones(8, 3),)
        self.assertEqual("plain", self._route(set(), host_arg))
        self.assertEqual("shard_map", self._route({0}, host_arg))
        self.assertEqual("shard_map", self._route(set(), (jax.numpy.ones((8, 3)),)))
        self.assertEqual("shard_map", self._route(set(), host_arg, is_batch=True))
        self.assertEqual("shard_map", self._route(set(), host_arg, handoff=True))


if __name__ == "__main__":
    unittest.main()
