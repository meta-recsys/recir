# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-ignore-all-errors

import copy
import operator
import unittest
from typing import Any, Tuple

import torch
import torch.nn as nn
from functorch import make_fx
from recir.backends.types import BackendType
from recir.lowering.xla_lower import (
    _defer_late_graph_breaks,
    _XLAModule,
    partial_lower_xla,
)


class SimpleModel(nn.Module):
    def __init__(self, layers: int = 6, dim: int = 16) -> None:
        super().__init__()
        modules = []
        for _ in range(layers):
            modules.extend([nn.Linear(dim, dim), nn.ReLU()])
        self.mod = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mod(x)


def _get_test_graph_module(device: str = "cuda") -> torch.fx.GraphModule:
    """Trace a simple model to get an fx.GraphModule for testing."""
    model = SimpleModel().to(device)
    x = torch.randn(4, 16, device=device)

    def fn(params, x):
        return torch.func.functional_call(model, params, (x,))

    params = dict(model.named_parameters())
    gm = make_fx(fn)(params, x)
    return gm


class TestPartialLowerXLA(unittest.TestCase):
    """Test partial_lower_xla graph segmentation and lowering."""

    def test_small_segment_before_break_lowered_only_under_shard_map(self) -> None:
        """Under shard_map the parent graph holds global arrays, so even a
        one-op segment must run per device; GSPMD keeps it eager."""

        def _break(t: torch.Tensor) -> torch.Tensor:
            return t

        for backend_type, expected in (
            (BackendType.XLA_SHARD_MAP, 1),
            (BackendType.XLA_GSPMD, 0),
        ):
            graph = torch.fx.Graph()
            x = graph.placeholder("x")
            x.meta["val"] = torch.empty(1)
            scalar = graph.call_function(torch.ops.aten.view.default, (x, []))
            scalar.meta["val"] = torch.empty(())
            out = graph.call_function(_break, (scalar,))
            out.meta["xla_graph_break"] = True
            graph.output(out)
            gm = torch.fx.GraphModule(torch.nn.Module(), graph)
            lowered = partial_lower_xla(gm, backend_type=backend_type)
            modules = [m for m in lowered.modules() if isinstance(m, _XLAModule)]
            self.assertEqual(len(modules), expected, backend_type)
            for m in modules:
                self.assertEqual(m.break_input_indices, {0})
            self.assertEqual(bool(scalar.meta.get("xla_break_input")), bool(expected))

    def test_handoff_between_subgraphs_is_stamped(self) -> None:
        """An output read only by later subgraphs and graph breaks is a
        handoff; one an eager op also reads is not."""

        def _break(t: torch.Tensor) -> torch.Tensor:
            return t

        graph = torch.fx.Graph()

        def _node(target: Any, args: Tuple[Any, ...]) -> torch.fx.Node:
            n = graph.call_function(target, args)
            n.meta["val"] = torch.empty(4)
            return n

        x = graph.placeholder("x")
        x.meta["val"] = torch.empty(4)
        a = _node(torch.ops.aten.relu.default, (x,))
        d = _node(torch.ops.aten.neg.default, (x,))
        b = _node(_break, (a,))
        b.meta["xla_graph_break"] = True
        e = _node(torch.ops.aten.abs.default, (d,))
        c = _node(torch.ops.aten.add.Tensor, (b, a))
        f = _node(torch.ops.aten.add.Tensor, (c, d))
        graph.output(_node(torch.ops.aten.add.Tensor, (f, e)))
        partial_lower_xla(
            torch.fx.GraphModule(torch.nn.Module(), graph),
            backend_type=BackendType.XLA_SHARD_MAP,
            node_predicate=lambda n: n is not e,
        )
        self.assertTrue(a.meta.get("xla_handoff"))
        self.assertFalse(d.meta.get("xla_handoff"))

    def test_subgraph_naming(self) -> None:
        """Verify XLA subgraphs are named with xla_ prefix."""
        gm = _get_test_graph_module()
        lowered = partial_lower_xla(
            gm,
            subgraph_predicate=lambda nodes: len(nodes) >= 1,
        )
        for name, mod in lowered.named_modules():
            if isinstance(mod, _XLAModule):
                self.assertTrue(
                    name.startswith("xla_subgraph_"),
                    f"Expected xla_ prefix, got: {name}",
                )

    def test_custom_node_predicate(self) -> None:
        """Verify node_predicate can exclude specific nodes."""
        gm = _get_test_graph_module()
        lowered = partial_lower_xla(
            gm,
            node_predicate=lambda _n: False,
        )
        xla_modules = [mod for mod in lowered.modules() if isinstance(mod, _XLAModule)]
        self.assertEqual(len(xla_modules), 0)

    def test_backend_type_propagated_to_module(self) -> None:
        """Verify the backend_type is correctly passed to _XLAModule."""
        gm = _get_test_graph_module()
        lowered = partial_lower_xla(
            gm,
            backend_type=BackendType.XLA_SHARD_MAP,
            subgraph_predicate=lambda nodes: len(nodes) >= 1,
        )
        for mod in lowered.modules():
            if isinstance(mod, _XLAModule):
                self.assertEqual(mod.backend_type, BackendType.XLA_SHARD_MAP)

    def test_to_sharded_jax_bfloat16(self) -> None:
        """Verify _to_sharded_jax handles bfloat16 tensors.

        Numpy lacks a native bfloat16 dtype, so the conversion goes
        through ``ml_dtypes.bfloat16`` (zero-copy
        ``view(int16) -> view(bfloat16)``). This test asserts bit-
        identical roundtrip in float32 space.
        """
        import jax
        import jax.numpy as jnp
        from jax.sharding import Mesh

        devices = jax.local_devices()
        mesh = Mesh(devices, axis_names=("torch_dist",))
        bf16_tensor = torch.randn(4, 8).to(torch.bfloat16)
        jax_array = _XLAModule._to_sharded_jax(bf16_tensor, mesh)
        self.assertEqual(jax_array.dtype, jnp.bfloat16)
        # Verify values are preserved (compare in float32 to avoid precision issues)
        expected = bf16_tensor.float().cpu().numpy()
        actual = jax_array.astype(jnp.float32).__array__()
        torch.testing.assert_close(
            torch.tensor(actual),
            torch.tensor(expected),
            atol=0,
            rtol=0,
        )

    def test_to_sharded_jax_bfloat16_bit_identical(self) -> None:
        """Verify _to_sharded_jax preserves bf16 bits exactly.

        The ``ml_dtypes.bfloat16`` numpy view path is a pure bit
        reinterpretation. Reading the JAX array back as ``int16`` (same
        16-bit storage) must yield the same uint16 pattern as the
        original torch tensor's ``view(torch.int16)``.
        """
        import jax
        import jax.numpy as jnp
        from jax.sharding import Mesh

        devices = jax.local_devices()
        mesh = Mesh(devices, axis_names=("torch_dist",))
        bf16_tensor = torch.randn(4, 8).to(torch.bfloat16)
        jax_array = _XLAModule._to_sharded_jax(bf16_tensor, mesh)
        self.assertEqual(jax_array.dtype, jnp.bfloat16)

        # Bit-identical roundtrip: bf16 -> int16 view both sides.
        original_bits = bf16_tensor.contiguous().view(torch.int16).cpu().numpy()
        roundtrip_bits = jnp.asarray(jax_array).view(jnp.int16).__array__()
        self.assertEqual(original_bits.tobytes(), roundtrip_bits.tobytes())

    def test_to_sharded_jax_bfloat16_no_convert_element_type(self) -> None:
        """Regression: bf16 inputs must NOT trigger jit(convert_element_type).

        Prior to this fix, ``_to_sharded_jax`` cast bf16 weights through
        ``bf16 torch -> fp32 torch -> numpy fp32 -> astype(jnp.bfloat16)``.
        The trailing ``astype(jnp.bfloat16)`` is a JAX primitive bind
        that emits a ``jit(convert_element_type)`` event under
        ``JAX_LOG_COMPILES=1``. Under multi-host TPU with
        ``JAX_SHARE_BINARY_BETWEEN_HOSTS=true`` the per-weight rendezvous
        deadlocked once the bf16 weight count crossed ~50.

        The post-fix path uses ``ml_dtypes.bfloat16`` + ``np.split``
        (pure CPU, zero JAX entry) before ``jax.device_put``, so no
        ``convert_element_type`` event reaches the JAX logger.
        """
        import io
        import logging

        import jax
        from jax.sharding import Mesh

        devices = jax.local_devices()
        mesh = Mesh(devices, axis_names=("torch_dist",))

        # Capture JAX compile log via a buffered handler on the 'jax'
        # logger (the destination JAX_LOG_COMPILES routes through).
        # JAX_LOG_COMPILES=1 lowers the level to INFO so the messages
        # are emitted.
        prev_log_compiles = jax.config.jax_log_compiles
        jax.config.update("jax_log_compiles", True)
        buf = io.StringIO()
        handler = logging.StreamHandler(buf)
        handler.setLevel(logging.INFO)
        jax_logger = logging.getLogger("jax")
        prev_level = jax_logger.level
        jax_logger.setLevel(logging.INFO)
        jax_logger.addHandler(handler)
        try:
            # 8 bf16 weights is well below the ~50 deadlock threshold
            # but still proves the principle: zero compile events should
            # be emitted by the bf16 conversion path itself.
            for _ in range(8):
                bf16_tensor = torch.randn(4, 8).to(torch.bfloat16)
                _ = _XLAModule._to_sharded_jax(bf16_tensor, mesh)
            handler.flush()
            log_text = buf.getvalue()
        finally:
            jax_logger.removeHandler(handler)
            jax_logger.setLevel(prev_level)
            jax.config.update("jax_log_compiles", prev_log_compiles)

        # The forbidden primitive — old fp32-round-trip path emitted
        # one of these per bf16 weight at trace time.
        self.assertNotIn(
            "convert_element_type",
            log_text,
            f"bf16 conversion must not emit convert_element_type compiles; "
            f"captured jax log:\n{log_text}",
        )

    def test_to_sharded_jax_bool(self) -> None:
        """Verify _to_sharded_jax handles bool tensors (existing behavior)."""
        import jax
        import jax.numpy as jnp
        from jax.sharding import Mesh

        devices = jax.local_devices()
        mesh = Mesh(devices, axis_names=("torch_dist",))
        bool_tensor = torch.tensor([True, False, True, False])
        jax_array = _XLAModule._to_sharded_jax(bool_tensor, mesh)
        self.assertEqual(jax_array.dtype, jnp.bool_)

    def test_to_sharded_jax_float32(self) -> None:
        """Verify _to_sharded_jax passes through float32 without extra casts."""
        import jax
        import jax.numpy as jnp
        from jax.sharding import Mesh

        devices = jax.local_devices()
        mesh = Mesh(devices, axis_names=("torch_dist",))
        f32_tensor = torch.randn(4, 8)
        jax_array = _XLAModule._to_sharded_jax(f32_tensor, mesh)
        self.assertEqual(jax_array.dtype, jnp.float32)

    def test_numerical_correctness_after_lowering(self) -> None:
        """Verify that a lowered graph produces numerically correct output.
        Compiles subgraphs through torchax -> JAX -> XLA and verifies
        the outputs match the original un-lowered graph.
        Uses CUDA tensors to exercise the GPU XLA compilation path.
        """
        torch.manual_seed(42)
        device = "cuda"
        model = SimpleModel().to(device)
        x = torch.randn(4, 16, device=device)

        def fn(params, x):
            return torch.func.functional_call(model, params, (x,))

        params = dict(model.named_parameters())
        gm = make_fx(fn)(params, x)
        ref_output = gm(params, x)
        lowered_gm = partial_lower_xla(
            copy.deepcopy(gm),
            backend_type=BackendType.XLA_SHARD_MAP,
        )
        lowered_output = lowered_gm(params, x)
        self.assertEqual(ref_output.shape, lowered_output.shape)
        self.assertEqual(ref_output.device, lowered_output.device)
        torch.testing.assert_close(ref_output, lowered_output, atol=1e-4, rtol=1e-4)

    def test_numerical_correctness_multiple_inputs(self) -> None:
        """Verify numerical parity across several random CUDA inputs."""
        torch.manual_seed(123)
        device = "cuda"
        model = SimpleModel().to(device)

        def fn(params, x):
            return torch.func.functional_call(model, params, (x,))

        params = dict(model.named_parameters())
        gm = make_fx(fn)(params, torch.randn(4, 16, device=device))
        lowered_gm = partial_lower_xla(
            copy.deepcopy(gm),
            backend_type=BackendType.XLA_SHARD_MAP,
        )
        for _ in range(5):
            x = torch.randn(4, 16, device=device)
            ref = gm(params, x)
            low = lowered_gm(params, x)
            self.assertEqual(ref.device, low.device)
            torch.testing.assert_close(ref, low, atol=1e-4, rtol=1e-4)

    def test_xla_shard_map_produces_xla_hlo(self) -> None:
        """Verify that XLA_SHARD_MAP backend produces an XLA HLO graph on GPU.

        After lowering, each _XLAModule should have:
          - xla_hlo_text: the StableHLO/HLO text representation
        """
        torch.manual_seed(42)
        device = "cuda"
        model = SimpleModel().to(device)
        x = torch.randn(4, 16, device=device)

        def fn(params, x):
            return torch.func.functional_call(model, params, (x,))

        params = dict(model.named_parameters())
        gm = make_fx(fn)(params, x)
        lowered_gm = partial_lower_xla(
            copy.deepcopy(gm),
            backend_type=BackendType.XLA_SHARD_MAP,
            capture_hlo_text=True,
        )
        lowered_gm(params, x)
        for mod in lowered_gm.modules():
            if isinstance(mod, _XLAModule):
                self.assertIsNotNone(mod.xla_hlo_text)
                self.assertIsInstance(mod.xla_hlo_text, str)
                self.assertGreater(len(mod.xla_hlo_text), 0)

    def test_full_like_is_xla_compatible(self) -> None:
        """Verify aten.full_like.default is in the XLA allowlist and does not
        cause a graph break despite lacking a Meta kernel registration."""
        from recir.lowering.xla_lower import _is_xla_compatible

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        full_like = graph.call_function(torch.ops.aten.full_like.default, args=(x, 0.0))
        graph.output(full_like)

        for node in graph.nodes:
            if node.op == "call_function":
                compatible, reason = _is_xla_compatible(node)
                self.assertTrue(
                    compatible,
                    f"{node.target} should be XLA-compatible but got: {reason}",
                )

    def test_full_like_no_graph_break(self) -> None:
        """Verify that a graph with full_like has no graph breaks during XLA lowering."""
        gm = _get_test_graph_module()

        # Inject a full_like node into the graph before the output
        output_node = None
        last_call = None
        for node in gm.graph.nodes:
            if node.op == "output":
                output_node = node
            elif node.op == "call_function":
                last_call = node

        assert output_node is not None and last_call is not None

        with gm.graph.inserting_before(output_node):
            gm.graph.call_function(
                torch.ops.aten.full_like.default,
                args=(last_call, 0.0),
            )

        gm.recompile()

        lowered = partial_lower_xla(
            gm,
            backend_type=BackendType.XLA_SHARD_MAP,
            subgraph_predicate=lambda nodes: len(nodes) >= 1,
        )
        # No graph breaks means the entire graph is lowered into exactly one _XLAModule
        xla_modules = [mod for mod in lowered.modules() if isinstance(mod, _XLAModule)]
        self.assertEqual(
            len(xla_modules), 1, "Expected exactly one _XLAModule (no graph breaks)"
        )

    def test_foreach_ops_are_xla_compatible(self) -> None:
        """Verify that foreach ops are no longer blocked by _is_xla_compatible."""
        from recir.lowering.xla_lower import _is_xla_compatible

        # Build a graph containing foreach ops
        graph = torch.fx.Graph()
        p1 = graph.placeholder("p1")
        p2 = graph.placeholder("p2")
        foreach_add = graph.call_function(
            torch.ops.aten._foreach_add.Scalar, args=([p1, p2], 1.0)
        )
        foreach_mul = graph.call_function(
            torch.ops.aten._foreach_mul.Scalar, args=([p1, p2], 2.0)
        )
        graph.output((foreach_add, foreach_mul))

        for node in graph.nodes:
            if node.op == "call_function":
                compatible, reason = _is_xla_compatible(node)
                self.assertTrue(
                    compatible,
                    f"{node.target} should be XLA-compatible but got: {reason}",
                )

    def test_foreach_add_no_graph_break(self) -> None:
        """Verify that a graph with foreach_add has no graph breaks during XLA lowering."""
        gm = _get_test_graph_module()

        # Inject a foreach_add node into the graph before the output
        output_node = None
        last_call = None
        for node in gm.graph.nodes:
            if node.op == "output":
                output_node = node
            elif node.op == "call_function":
                last_call = node

        assert output_node is not None and last_call is not None

        # Splice in a _foreach_add.Scalar node
        with gm.graph.inserting_before(output_node):
            gm.graph.call_function(
                torch.ops.aten._foreach_add.Scalar,
                args=([last_call], 0.0),
            )

        gm.recompile()

        lowered = partial_lower_xla(
            gm,
            backend_type=BackendType.XLA_SHARD_MAP,
            subgraph_predicate=lambda nodes: len(nodes) >= 1,
        )
        # No graph breaks means the entire graph is lowered into exactly one _XLAModule
        xla_modules = [mod for mod in lowered.modules() if isinstance(mod, _XLAModule)]
        self.assertEqual(
            len(xla_modules), 1, "Expected exactly one _XLAModule (no graph breaks)"
        )

    def test_strip_profiler_nodes(self) -> None:
        """Verify strip_profiler_nodes removes profiler ops from the graph.

        Profiler ops like _record_function_enter_new return ScriptObject
        handles that JAX cannot represent. strip_profiler_nodes runs on
        the parent graph before segmentation so ScriptObject handles never
        become XLA subgraph inputs.
        """
        from recir.lowering.lowering_utils import strip_profiler_nodes

        # Build a graph with profiler nodes interleaved with aten ops
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        record_fn = graph.call_function(
            torch.ops.profiler._record_function_enter_new.default,
            args=("## test_block ##",),
        )
        relu = graph.call_function(torch.ops.aten.relu.default, args=(x,))
        graph.call_function(
            torch.ops.profiler._record_function_exit.default,
            args=(record_fn,),
        )
        graph.output((record_fn, relu))
        gm = torch.fx.GraphModule(root={}, graph=graph)

        # Before stripping: profiler nodes present
        profiler_nodes = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function"
            and isinstance(n.target, torch._ops.OpOverload)
            and n.target.name().startswith("profiler::")
        ]
        self.assertGreater(len(profiler_nodes), 0)

        # Strip using module-level function (called by partial_lower_xla)
        stripped = strip_profiler_nodes(gm)

        # After stripping: no profiler nodes remain
        profiler_nodes_after = [
            n
            for n in stripped.graph.nodes
            if n.op == "call_function"
            and isinstance(n.target, torch._ops.OpOverload)
            and n.target.name().startswith("profiler::")
        ]
        self.assertEqual(len(profiler_nodes_after), 0)

        # The relu node should still be present
        relu_nodes = [
            n
            for n in stripped.graph.nodes
            if n.op == "call_function" and n.target == torch.ops.aten.relu.default
        ]
        self.assertEqual(len(relu_nodes), 1)

        # ScriptObject handles (produced by profiler ops) should be cleaned
        # up by eliminate_dead_code since their only consumers were removed.
        for n in stripped.graph.nodes:
            val = n.meta.get("val", None)
            self.assertNotIsInstance(
                val,
                torch.ScriptObject,
                f"ScriptObject handle should be removed but found in node {n.name}",
            )

    def test_strip_profiler_nodes_no_profiler(self) -> None:
        """Verify strip_profiler_nodes is a no-op on graphs without profiler ops."""
        from recir.lowering.lowering_utils import strip_profiler_nodes

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        relu = graph.call_function(torch.ops.aten.relu.default, args=(x,))
        graph.output(relu)
        gm = torch.fx.GraphModule(root={}, graph=graph)

        node_count_before = len(list(gm.graph.nodes))
        stripped = strip_profiler_nodes(gm)
        node_count_after = len(list(stripped.graph.nodes))
        self.assertEqual(node_count_before, node_count_after)

    def test_strip_profiler_nodes_iter_graph_module(self) -> None:
        """Regression: strip_profiler_nodes must work on IterGraphModule.

        v7.1's XLABackend sets ``default_uses_iter_graph=True`` so
        ``partial_lower_xla`` now receives an ``IterGraphModule``.
        ``IterGraphModule.erase_node`` cascades the erase to the
        mirrored setup/cleanup graphs without first calling
        ``replace_all_uses_with(None)`` on the mirror node. If
        ``strip_profiler_nodes`` erases ``_record_function_enter_new``
        while its paired ``_record_function_exit`` mirror still
        references it, torch.fx raises:

            RuntimeError: Tried to erase Node
            _record_function_enter_new but it still had 1 users in
            the graph: {_record_function_exit: None}!

        The fix is to iterate in reverse topological order so the
        ``_record_function_exit`` mirror is erased before the
        ``_record_function_enter_new`` mirror in all three graphs.
        """
        from recir.lowering.lowering_utils import strip_profiler_nodes
        from recir.passes.iter_graph_module import IterGraphModule

        # Build a tiny graph with a paired enter/exit profiler block
        # wrapping an aten op (mirrors what the trace emits when user
        # code calls ``with record_function(...)``).
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        record_fn = graph.call_function(
            torch.ops.profiler._record_function_enter_new.default,
            args=("## test_block ##",),
        )
        relu = graph.call_function(torch.ops.aten.relu.default, args=(x,))
        graph.call_function(
            torch.ops.profiler._record_function_exit.default,
            args=(record_fn,),
        )
        graph.output(relu)
        gm = torch.fx.GraphModule(root={}, graph=graph)

        # Wrap in IterGraphModule. This duplicates the main graph into
        # setup_gm + cleanup_gm and installs the mirror mappings that
        # IterGraphModule.erase_node depends on.
        iter_gm = IterGraphModule(gm)

        # Before the fix this raised RuntimeError due to the cascade
        # erasing the setup-graph mirror of _record_function_enter_new
        # while its _record_function_exit mirror still referenced it.
        stripped = strip_profiler_nodes(iter_gm)

        # All three sub-graphs (main + setup + cleanup) should have
        # their profiler nodes removed.
        for sub_gm_name in ("main_gm", "setup_gm", "cleanup_gm"):
            sub_gm = getattr(stripped, sub_gm_name)
            profiler_nodes = [
                n
                for n in sub_gm.graph.nodes
                if n.op == "call_function"
                and isinstance(n.target, torch._ops.OpOverload)
                and n.target.name().startswith("profiler::")
            ]
            self.assertEqual(
                len(profiler_nodes),
                0,
                f"profiler nodes still present in {sub_gm_name}: "
                f"{[n.name for n in profiler_nodes]}",
            )
            # The aten relu should still be present in each sub-graph.
            relu_nodes = [
                n
                for n in sub_gm.graph.nodes
                if n.op == "call_function" and n.target == torch.ops.aten.relu.default
            ]
            self.assertEqual(
                len(relu_nodes),
                1,
                f"relu missing from {sub_gm_name}",
            )


def _backward_dispatch(grad: torch.Tensor) -> torch.Tensor:
    return grad


class DeferLateGraphBreaksTest(unittest.TestCase):
    def _order(self, writes_grad: bool, uses_result: bool) -> list:
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        grad = graph.call_function(torch.ops.aten.relu.default, (x,))
        dispatch = graph.call_function(_backward_dispatch, (grad,))
        dispatch.meta["xla_graph_break"] = True
        dispatch.meta["late_graph_break"] = True
        if writes_grad:
            graph.call_function(torch.ops.aten.add_.Tensor, (grad, 1.0))
        outputs = [graph.call_function(torch.ops.aten.mul.Tensor, (x, 2.0))]
        if uses_result:
            outputs.append(graph.call_function(torch.ops.aten.neg.default, (dispatch,)))
        graph.output(tuple(outputs))
        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        _defer_late_graph_breaks(gm)
        gm.graph.lint()
        return [node.target for node in gm.graph.nodes if node.op == "call_function"]

    def test_moves_before_the_output(self) -> None:
        self.assertEqual(
            self._order(writes_grad=False, uses_result=False),
            [
                torch.ops.aten.relu.default,
                torch.ops.aten.mul.Tensor,
                _backward_dispatch,
            ],
        )

    def test_moves_before_its_first_user(self) -> None:
        self.assertEqual(
            self._order(writes_grad=False, uses_result=True),
            [
                torch.ops.aten.relu.default,
                torch.ops.aten.mul.Tensor,
                _backward_dispatch,
                torch.ops.aten.neg.default,
            ],
        )

    def test_stays_before_a_write_to_its_input(self) -> None:
        self.assertEqual(
            self._order(writes_grad=True, uses_result=False),
            [
                torch.ops.aten.relu.default,
                _backward_dispatch,
                torch.ops.aten.add_.Tensor,
                torch.ops.aten.mul.Tensor,
            ],
        )

    def _optimizer_graph(self) -> torch.fx.GraphModule:
        """A graph shaped like the real step: the dispatch takes a view of the
        sparse embedding gradient, the dense gradients are all-reduced in
        place, and the optimizer writes parameters and state in place."""
        graph = torch.fx.Graph()
        sparse_act = graph.placeholder("sparse_act")
        dense_grad = graph.placeholder("dense_grad")
        param = graph.placeholder("param")
        exp_avg = graph.placeholder("exp_avg")

        sparse_grad = graph.call_function(torch.ops.aten.relu.default, (sparse_act,))
        view = graph.call_function(torch.ops.aten.view.default, (sparse_grad, [-1]))
        dispatch = graph.call_function(_backward_dispatch, (view,))
        dispatch.meta["xla_graph_break"] = True
        dispatch.meta["late_graph_break"] = True

        graph.call_function(torch.ops.aten.div_.Tensor, (dense_grad, 64.0))
        graph.call_function(torch.ops.aten.mul_.Tensor, (exp_avg, 0.9))
        graph.call_function(
            torch.ops.aten.addcmul_.default, (exp_avg, dense_grad, dense_grad)
        )
        graph.call_function(
            torch.ops.aten.addcdiv_.default, (param, dense_grad, exp_avg)
        )
        graph.output((param, exp_avg))
        return torch.fx.GraphModule(torch.nn.Module(), graph)

    def test_the_alias_closure_does_not_hold_back_an_optimizer_step(self) -> None:
        """The closure must only catch writes that reach the dispatch's own
        buffer. Nothing in the dense optimizer aliases a sparse embedding
        gradient, so the dispatch still reaches the end of the step -- which is
        the whole point of the flag."""
        gm = self._optimizer_graph()
        _defer_late_graph_breaks(gm)
        gm.graph.lint()

        order = [node.target for node in gm.graph.nodes if node.op == "call_function"]
        self.assertEqual(order[-1], _backward_dispatch)
        self.assertEqual(order.index(torch.ops.aten.addcdiv_.default), len(order) - 2)

    def test_stays_before_a_write_through_a_split_element(self) -> None:
        """``split`` returns views of its input, taken out with ``getitem``.
        A write to one of them reaches the buffer the dispatch reads, so the
        dispatch must not move past it."""
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        base = graph.call_function(torch.ops.aten.relu.default, (x,))
        dispatch = graph.call_function(_backward_dispatch, (base,))
        dispatch.meta["xla_graph_break"] = True
        dispatch.meta["late_graph_break"] = True
        pieces = graph.call_function(torch.ops.aten.split.Tensor, (base, 2))
        first = graph.call_function(operator.getitem, (pieces, 0))
        write = graph.call_function(torch.ops.aten.add_.Tensor, (first, 1.0))
        graph.output((graph.call_function(torch.ops.aten.mul.Tensor, (x, 2.0)),))
        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        _defer_late_graph_breaks(gm)
        gm.graph.lint()

        order = {node: i for i, node in enumerate(gm.graph.nodes)}
        self.assertLess(order[dispatch], order[write])

    def test_an_earlier_dispatch_follows_a_later_one_to_the_end(self) -> None:
        """Two dispatches with no users: the later one reaches the output, and
        the earlier one follows it there instead of staying put because the
        later one stood in its way. Their order is kept."""
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        first = graph.call_function(_backward_dispatch, (x,))
        second = graph.call_function(_backward_dispatch, (x,))
        for dispatch in (first, second):
            dispatch.meta["xla_graph_break"] = True
            dispatch.meta["late_graph_break"] = True
        graph.output((graph.call_function(torch.ops.aten.mul.Tensor, (x, 2.0)),))
        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        _defer_late_graph_breaks(gm)
        gm.graph.lint()

        nodes = [n for n in gm.graph.nodes if n.op == "call_function"]
        self.assertEqual(nodes, [nodes[0], first, second])
        self.assertIs(nodes[0].target, torch.ops.aten.mul.Tensor)

    def test_stays_before_a_write_reached_through_a_view(self) -> None:
        """The dispatch reads a view; the write is to the view's base.

        A view and its base are one buffer, so this is the same hazard as
        `test_stays_before_a_write_to_its_input` -- but the write's inputs
        name the base and the dispatch's name the view, so a guard comparing
        the two node sets directly sees no overlap and moves the dispatch past
        the mutation.
        """
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        base = graph.call_function(torch.ops.aten.relu.default, (x,))
        view = graph.call_function(torch.ops.aten.view.default, (base, [-1]))
        dispatch = graph.call_function(_backward_dispatch, (view,))
        dispatch.meta["xla_graph_break"] = True
        dispatch.meta["late_graph_break"] = True
        graph.call_function(torch.ops.aten.add_.Tensor, (base, 1.0))
        graph.output((graph.call_function(torch.ops.aten.mul.Tensor, (x, 2.0)),))
        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        _defer_late_graph_breaks(gm)
        gm.graph.lint()

        order = {node: i for i, node in enumerate(gm.graph.nodes)}
        moved_past = (
            order[dispatch]
            > order[
                next(
                    n for n in gm.graph.nodes if n.target is torch.ops.aten.add_.Tensor
                )
            ]
        )
        self.assertFalse(
            moved_past,
            "the dispatch was moved past an in-place write to the base of the "
            "view it reads, so it now reads post-mutation values",
        )


def _small_ints(*shape: int) -> torch.Tensor:
    return torch.randint(-3, 4, shape, generator=torch.Generator().manual_seed(0)).to(
        torch.float32
    )


class MatmulPerSplitPieceTest(unittest.TestCase):
    def _rewrite(self, fn, *inputs) -> tuple:
        from recir.lowering.xla_lower import _matmul_per_split_piece

        gm = make_fx(fn, tracing_mode="fake")(*inputs)
        rewritten = _matmul_per_split_piece(gm)
        gm.graph.lint()
        # Small integers keep every sum exact, whatever order the matmuls add in.
        for expected, actual in zip(fn(*inputs), gm(*inputs), strict=True):
            self.assertTrue(torch.equal(expected, actual))
        targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
        return rewritten, targets

    def test_addmm_split_becomes_an_addmm_per_piece(self) -> None:
        def fn(x, w, b):
            u, v, q, k = torch.addmm(b, x, w).split([128, 128, 128, 128], dim=1)
            return u * 2, v, q.view(-1, 2, 64), k

        rewritten, targets = self._rewrite(
            fn, _small_ints(64, 256), _small_ints(256, 512), _small_ints(512)
        )
        self.assertEqual(rewritten, 1)
        self.assertNotIn(torch.ops.aten.split_with_sizes.default, targets)
        self.assertEqual(targets.count(torch.ops.aten.addmm.default), 4)

    def test_mm_split_through_a_view(self) -> None:
        def fn(x, w):
            return torch.mm(x, w).view(4, 16, 512).split(256, dim=-1)

        rewritten, targets = self._rewrite(
            fn, _small_ints(64, 256), _small_ints(256, 512)
        )
        self.assertEqual(rewritten, 1)
        self.assertNotIn(torch.ops.aten.split.Tensor, targets)
        self.assertEqual(targets.count(torch.ops.aten.mm.default), 2)

    def test_keeps_the_split_when_rereading_x_costs_more(self) -> None:
        def fn(x, w, b):
            return torch.addmm(b, x, w).split(128, dim=1)

        rewritten, targets = self._rewrite(
            fn, _small_ints(64, 1024), _small_ints(1024, 512), _small_ints(512)
        )
        self.assertEqual(rewritten, 0)
        self.assertEqual(targets.count(torch.ops.aten.addmm.default), 1)


class MatmulPerCatPieceTest(unittest.TestCase):
    def _rewrite(self, fn, *inputs) -> tuple:
        from recir.lowering.xla_lower import _matmul_per_cat_piece

        gm = make_fx(fn, tracing_mode="fake")(*inputs)
        rewritten = _matmul_per_cat_piece(gm)
        gm.graph.lint()
        for expected, actual in zip(fn(*inputs), gm(*inputs), strict=True):
            self.assertTrue(torch.equal(expected, actual))
        targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
        return rewritten, targets

    def test_weight_gradient_becomes_a_matmul_per_piece(self) -> None:
        def fn(x, a, b, c, d):
            return (x.t() @ torch.cat([a, b, c, d], dim=1),)

        rewritten, targets = self._rewrite(
            fn, _small_ints(256, 64), *(_small_ints(256, 128) for _ in range(4))
        )
        self.assertEqual(rewritten, 1)
        self.assertEqual(targets.count(torch.ops.aten.mm.default), 4)
        self.assertEqual(targets.count(torch.ops.aten.cat.default), 1)

    def test_keeps_the_cat_for_its_other_users(self) -> None:
        def fn(x, a, b):
            g = torch.cat([a, b], dim=-1)
            return x.t() @ g, g.sum(0)

        rewritten, targets = self._rewrite(
            fn, _small_ints(256, 64), _small_ints(256, 128), _small_ints(256, 128)
        )
        self.assertEqual(rewritten, 1)
        self.assertEqual(targets.count(torch.ops.aten.mm.default), 2)
        self.assertEqual(targets.count(torch.ops.aten.cat.default), 2)

    def test_keeps_the_matmul_when_rereading_costs_more(self) -> None:
        def fn(x, a, b):
            return (x.t() @ torch.cat([a, b], dim=1),)

        rewritten, targets = self._rewrite(
            fn, _small_ints(256, 512), _small_ints(256, 128), _small_ints(256, 128)
        )
        self.assertEqual(rewritten, 0)
        self.assertEqual(targets.count(torch.ops.aten.mm.default), 1)
