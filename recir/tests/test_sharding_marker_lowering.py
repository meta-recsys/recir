# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Exercise sharding-marker lowerings on four CPU devices without networking."""

from __future__ import annotations

import contextlib
import functools
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from parameterized import parameterized
from recir.torchax.gspmd_context import gspmd_mesh_context
from recir.torchax.ops.jseq_embedding import _jshard_batch0
from recir.torchax.ops.jshard_tp import _apply_shard_tp


class ShardingMarkerLoweringTest(unittest.TestCase):
    """Check mesh selection, resource differences and local manual execution."""

    @parameterized.expand([("first", 0), ("last", -1)])
    def test_use_context_device_subset_and_order(self, name: str, dim: int) -> None:
        # Use [B, H] = [8, 4] float32 CPU activations on two reversed devices.
        x = jnp.arange(32, dtype=jnp.float32).reshape(8, 4)
        mesh = Mesh(np.asarray(jax.devices())[1::2][::-1], ("torch_dist",))
        spec = P("torch_dist", None) if dim == 0 else P(None, "torch_dist")
        sharding = NamedSharding(mesh, spec)
        with (
            gspmd_mesh_context(
                mesh=mesh,
                batch_axis_resource="torch_dist",
                fsdp_axis_size=2,
                hybrid_fsdp=False,
            ),
            patch(
                "jax.devices",
                side_effect=AssertionError("Do not enumerate raw devices in a context"),
            ),
        ):
            traced = jax.make_jaxpr(functools.partial(_apply_shard_tp, dim=dim))(x)
            actual = jax.jit(
                functools.partial(_apply_shard_tp, dim=dim), out_shardings=sharding
            )(x)
        constraint = traced.jaxpr.eqns[0].params["sharding"]
        self.assertEqual(constraint.mesh, mesh)
        self.assertEqual(constraint.spec, spec)
        self.assertEqual(actual.sharding, sharding)
        np.testing.assert_array_equal(actual, x)

    def test_keep_hybrid_batch_and_tp_resources_distinct(self) -> None:
        # Use [B, H] = [8, 4] float32 activations; data and TP each span two CPUs.
        x = jnp.arange(32, dtype=jnp.float32).reshape(8, 4)
        mesh = Mesh(
            np.asarray(jax.devices())[::-1].reshape(2, 2), ("gspmd_data", "torch_dist")
        )
        with gspmd_mesh_context(
            mesh=mesh,
            batch_axis_resource=("gspmd_data", "torch_dist"),
            fsdp_axis_size=2,
            hybrid_fsdp=True,
        ):
            tp_trace = jax.make_jaxpr(functools.partial(_apply_shard_tp, dim=0))(x)
            batch_trace = jax.make_jaxpr(_jshard_batch0)(x)
            tp = jax.jit(functools.partial(_apply_shard_tp, dim=0))(x)
            batch = jax.jit(_jshard_batch0)(x)
        self.assertEqual(
            tp_trace.jaxpr.eqns[0].params["sharding"].spec, P("torch_dist", None)
        )
        self.assertEqual(
            batch_trace.jaxpr.eqns[0].params["sharding"].spec,
            P(("gspmd_data", "torch_dist"), None),
        )
        self.assertTrue(
            tp.sharding.is_equivalent_to(
                NamedSharding(mesh, P("torch_dist", None)), ndim=x.ndim
            )
        )
        self.assertTrue(
            batch.sharding.is_equivalent_to(
                NamedSharding(mesh, P(("gspmd_data", "torch_dist"), None)), ndim=x.ndim
            )
        )
        np.testing.assert_array_equal(tp, x)
        np.testing.assert_array_equal(batch, x)

    @parameterized.expand([("contextless", False), ("context", True)])
    def test_preserve_manual_shards(self, name: str, has_context: bool) -> None:
        # Use [B, H] = [8, 4] float32 activations; shard_map supplies [2, 4] locally.
        x = jnp.arange(32, dtype=jnp.float32).reshape(8, 4)
        mesh = Mesh(np.asarray(jax.devices())[::-1], ("torch_dist",))
        sharding = NamedSharding(mesh, P("torch_dist", None))
        context = (
            gspmd_mesh_context(
                mesh=mesh,
                batch_axis_resource="torch_dist",
                fsdp_axis_size=4,
                hybrid_fsdp=False,
            )
            if has_context
            else contextlib.nullcontext()
        )
        with context:
            mapped_tp = jax.shard_map(
                functools.partial(_apply_shard_tp, dim=0),
                mesh=mesh,
                in_specs=P("torch_dist", None),
                out_specs=P("torch_dist", None),
                check_vma=False,
            )
            mapped_batch = jax.shard_map(
                _jshard_batch0,
                mesh=mesh,
                in_specs=P("torch_dist", None),
                out_specs=P("torch_dist", None),
                check_vma=False,
            )
            with patch(
                "jax.devices",
                side_effect=AssertionError("Manual shards must not enumerate devices"),
            ):
                tp = jax.jit(mapped_tp)(x)
                batch = jax.jit(mapped_batch)(x)
        self.assertTrue(tp.sharding.is_equivalent_to(sharding, ndim=x.ndim))
        self.assertTrue(batch.sharding.is_equivalent_to(sharding, ndim=x.ndim))
        np.testing.assert_array_equal(tp, x)
        np.testing.assert_array_equal(batch, x)

    def test_constrain_only_automatic_axes_in_a_hybrid_manual_mesh(self) -> None:
        # Use [B, H] = [8, 4] float32 activations with TP-local [4, 4] shards.
        x = jnp.arange(32, dtype=jnp.float32).reshape(8, 4)
        mesh = Mesh(
            np.asarray(jax.devices()).reshape(2, 2), ("gspmd_data", "torch_dist")
        )
        with gspmd_mesh_context(
            mesh=mesh,
            batch_axis_resource=("gspmd_data", "torch_dist"),
            fsdp_axis_size=2,
            hybrid_fsdp=True,
        ):
            mapped_tp = jax.shard_map(
                functools.partial(_apply_shard_tp, dim=0),
                mesh=mesh,
                axis_names={"torch_dist"},
                in_specs=P("torch_dist", None),
                out_specs=P("torch_dist", None),
                check_vma=False,
            )
            mapped_batch = jax.shard_map(
                _jshard_batch0,
                mesh=mesh,
                axis_names={"torch_dist"},
                in_specs=P("torch_dist", None),
                out_specs=P("torch_dist", None),
                check_vma=False,
            )
            with (
                patch(
                    "jax.devices",
                    side_effect=AssertionError("Do not enumerate raw devices"),
                ),
                patch(
                    "jax.lax.with_sharding_constraint",
                    wraps=jax.lax.with_sharding_constraint,
                ) as constraint,
            ):
                tp = jax.jit(mapped_tp)(x)
                constraint.assert_not_called()
                batch = jax.jit(mapped_batch)(x)
                self.assertEqual(constraint.call_count, 1)
                self.assertEqual(
                    constraint.call_args.args[1].spec, P("gspmd_data", None)
                )
                self.assertEqual(constraint.call_args.args[1].mesh, mesh)
        np.testing.assert_array_equal(tp, x)
        np.testing.assert_array_equal(batch, x)

    def test_preserve_contextless_full_world_fallback(self) -> None:
        # Use [B, H] = [8, 4] float32 activations over the four default CPUs.
        x = jnp.arange(32, dtype=jnp.float32).reshape(8, 4)
        expected = NamedSharding(
            Mesh(np.asarray(jax.devices()), ("torch_dist",)), P("torch_dist", None)
        )
        tp_trace = jax.make_jaxpr(functools.partial(_apply_shard_tp, dim=0))(x)
        batch_trace = jax.make_jaxpr(_jshard_batch0)(x)
        self.assertEqual(tp_trace.jaxpr.eqns[0].params["sharding"], expected)
        self.assertEqual(batch_trace.jaxpr.eqns[0].params["sharding"], expected)

    def test_propagate_jax_gradient(self) -> None:
        # Use [B, H] = [8, 4] float32 activations and gradients of the same shape.
        x = jnp.arange(32, dtype=jnp.float32).reshape(8, 4)
        mesh = Mesh(np.asarray(jax.devices()), ("torch_dist",))
        with gspmd_mesh_context(
            mesh=mesh,
            batch_axis_resource="torch_dist",
            fsdp_axis_size=4,
            hybrid_fsdp=False,
        ):
            actual = jax.jit(
                jax.grad(
                    lambda activation: jnp.sum(
                        _apply_shard_tp(x=activation, dim=1) ** 2
                    )
                )
            )(x)
        self.assertEqual(actual.shape, x.shape)
        np.testing.assert_array_equal(actual, 2 * x)

    @parameterized.expand([("too_large", 2), ("too_negative", -3)])
    def test_reject_invalid_lowering_dimension(self, name: str, dim: int) -> None:
        with self.assertRaises(IndexError):
            _apply_shard_tp(x=jnp.zeros((8, 4)), dim=dim)
