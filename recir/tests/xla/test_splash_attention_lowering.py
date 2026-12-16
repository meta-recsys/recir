# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Exercise Splash's trace dispatch on CPU without running the TPU kernel."""

from __future__ import annotations

import contextlib
import unittest
from collections.abc import Callable
from typing import cast
from unittest.mock import patch

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from recir.torchax.gspmd_context import gspmd_mesh_context
from recir.torchax.ops import jsplash_attention


class SplashAttentionLoweringTest(unittest.TestCase):
    @staticmethod
    def _encode_local_batch_size(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
        """Return Q plus its local batch size to expose the layout, not numerics.

        Q/K/V and the result have axes [batch, heads, sequence, head dimension].
        For example, each shard of a batch of two adds one under two-rank DP.
        """
        return q + q.shape[0]

    def test_plain_jit_does_not_use_visible_mesh(self) -> None:
        # Q has two examples, four heads, one token and one value per head.
        q = jnp.zeros((2, 4, 1, 1))
        with (
            patch.object(
                jsplash_attention,
                "_run_splash_kernel",
                self._encode_local_batch_size,
            ),
            patch.object(jax, "shard_map", wraps=jax.shard_map) as shard_map,
        ):
            output = jax.jit(
                lambda x: jsplash_attention._lower_splash_attention(
                    x, x, x, shard_mode="head"
                )
            )(q)
        shard_map.assert_not_called()
        self.assertTrue(bool(jnp.all(output == 2)))

    def test_gspmd_uses_active_mesh_even_with_one_rank(self) -> None:
        for num_ranks in (1, 2):
            with self.subTest(num_ranks=num_ranks):
                self._check_gspmd_batch_shards(num_ranks=num_ranks)

    def test_manual_axis_does_not_nest_a_shard_map(self) -> None:
        for num_ranks in (1, 2):
            with self.subTest(num_ranks=num_ranks):
                self._check_manual_batch_shards(num_ranks=num_ranks)

    def test_rejects_batch_not_divisible_by_gspmd_shards(self) -> None:
        mesh = Mesh(jax.devices()[:2], axis_names=("torch_dist",))
        # Q/K/V: [1 batch, 4 heads, 1 token, 1 channel per head].
        query = jnp.zeros((1, 4, 1, 1))
        with (
            gspmd_mesh_context(
                mesh=mesh,
                batch_axis_resource="torch_dist",
                fsdp_axis_size=2,
                hybrid_fsdp=False,
            ),
            self.assertRaisesRegex(ValueError, "batch size 1 must be divisible by 2"),
        ):
            jsplash_attention._lower_splash_attention(query, query, query)

    @staticmethod
    def _encode_broadcast_shard(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
        """Combine equal-shaped inputs and expose local batch size without Pallas.

        For example, [2,8,1,1] shards add two to the sum of the Q/K/V values.
        """
        if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
            raise ValueError("fake kernel requires equal rank-four shapes")
        if q.dtype != k.dtype or q.dtype != v.dtype:
            raise ValueError("fake kernel requires matching dtypes")
        return q + k + v + q.shape[0]

    def test_broadcasts_leading_axes_before_direct_or_data_sharded_kernel(self) -> None:
        """Broadcast singleton batch or head axes, including a singleton Q."""
        # Q/K/V use [batch, heads, sequence=1, head dimension=1]; no Pallas runs.
        full = jnp.arange(32, dtype=jnp.float32).reshape((4, 8, 1, 1))
        batch_one = jnp.full((1, 8, 1, 1), 2.0)
        head_one = jnp.arange(4, dtype=jnp.float32).reshape((4, 1, 1, 1))
        cases = (
            ("kv_batch", full, batch_one, batch_one),
            ("kv_heads", full, head_one, head_one),
            ("q_batch", batch_one, full, full),
            ("q_heads", head_one, full, full),
            ("different_k_v", full, batch_one, head_one),
        )
        for num_ranks in (0, 1, 2):
            context = (
                gspmd_mesh_context(
                    mesh=Mesh(jax.devices()[:num_ranks], axis_names=("torch_dist",)),
                    batch_axis_resource="torch_dist",
                    fsdp_axis_size=num_ranks,
                    hybrid_fsdp=False,
                )
                if num_ranks
                else contextlib.nullcontext()
            )
            with (
                context,
                patch.object(
                    jsplash_attention,
                    "_run_splash_kernel",
                    self._encode_broadcast_shard,
                ),
            ):
                # The active mesh context is not part of JAX's compilation cache key.
                lower_in_context = jax.jit(
                    lambda q, k, v: jsplash_attention._lower_splash_attention(
                        q=q, k=k, v=v
                    )
                )
                for name, q, k, v in cases:
                    with self.subTest(name=name, num_ranks=num_ranks):
                        output = lower_in_context(q=q, k=k, v=v)
                        self.assertEqual(output.shape, full.shape)
                        expected = q + k + v + 4 // max(1, num_ranks)
                        self.assertTrue(bool(jnp.array_equal(output, expected)))

    def test_broadcasts_local_inputs_without_nesting_manual_shard_map(self) -> None:
        """Under a manual axis, a replicated K/V row expands to local Q's two rows."""
        mesh = Mesh(jax.devices()[:2], axis_names=("torch_dist",))
        batch_spec = PartitionSpec("torch_dist")
        q = jnp.zeros((4, 8, 1, 1))
        kv = jnp.ones((1, 8, 1, 1))
        run_on_local_batch = cast(
            Callable[[jax.Array, jax.Array, jax.Array], jax.Array],
            jax.shard_map(
                lambda q, k, v: jsplash_attention._lower_splash_attention(
                    q=q, k=k, v=v
                ),
                mesh=mesh,
                in_specs=(batch_spec, PartitionSpec(), PartitionSpec()),
                out_specs=batch_spec,
                check_vma=False,
            ),
        )
        with (
            gspmd_mesh_context(
                mesh=mesh,
                batch_axis_resource="torch_dist",
                fsdp_axis_size=2,
                hybrid_fsdp=False,
            ),
            patch.object(
                jsplash_attention, "_run_splash_kernel", self._encode_broadcast_shard
            ),
            patch.object(jax, "shard_map", wraps=jax.shard_map) as shard_map,
        ):
            output = run_on_local_batch(q, kv, kv)
        shard_map.assert_not_called()
        self.assertEqual(output.shape, q.shape)
        self.assertTrue(bool(jnp.all(output == 4)))

    def test_rejects_nonbroadcastable_or_nonleading_shape_changes(self) -> None:
        """Only singleton batch/head axes can expand; e.g. sequence one cannot."""
        q = jnp.zeros((4, 8, 4, 1), dtype=jnp.float32)
        for name, operand in (
            ("batch", jnp.zeros((2, 8, 4, 1))),
            ("heads", jnp.zeros((4, 2, 4, 1))),
            ("sequence", jnp.zeros((1, 8, 1, 1))),
            ("channels", jnp.zeros((1, 8, 4, 2))),
            ("rank", jnp.zeros((8, 4, 1))),
            ("dtype", jnp.zeros((1, 8, 4, 1), dtype=jnp.bfloat16)),
        ):
            with (
                self.subTest(name=name),
                patch.object(jsplash_attention, "_run_splash_kernel") as kernel,
                self.assertRaises(ValueError),
            ):
                jsplash_attention._lower_splash_attention(q=q, k=operand, v=q)
            kernel.assert_not_called()

    def test_preserves_equal_shape_operands_on_the_direct_path(self) -> None:
        """Equal-shaped Q/K/V reach the kernel as the same three input objects."""
        q, k, v = (jnp.full((2, 4, 1, 1), x) for x in (0.0, 1.0, 2.0))
        with patch.object(
            jsplash_attention, "_run_splash_kernel", return_value=q
        ) as kernel:
            output = jsplash_attention._lower_splash_attention(q=q, k=k, v=v)
        kernel.assert_called_once()
        for name, original in (("q", q), ("k", k), ("v", v)):
            self.assertIs(kernel.call_args.kwargs[name], original)
        self.assertIs(output, q)

    def _check_manual_batch_shards(self, *, num_ranks: int) -> None:
        """Verify that an already-manual axis takes priority over the GSPMD mesh."""
        mesh = Mesh(jax.devices()[:num_ranks], axis_names=("torch_dist",))
        batch_spec = PartitionSpec("torch_dist")
        # The outer map gives each device one example and all four heads.
        q = jnp.zeros((num_ranks, 4, 1, 1))
        run_on_local_batch = jax.shard_map(
            lambda x: jsplash_attention._lower_splash_attention(
                x, x, x, shard_mode="head"
            ),
            mesh=mesh,
            in_specs=batch_spec,
            out_specs=batch_spec,
        )
        with (
            gspmd_mesh_context(
                mesh=mesh,
                batch_axis_resource="torch_dist",
                fsdp_axis_size=num_ranks,
                hybrid_fsdp=False,
            ),
            patch.object(
                jsplash_attention,
                "_run_splash_kernel",
                self._encode_local_batch_size,
            ),
            patch.object(jax, "shard_map", wraps=jax.shard_map) as shard_map,
        ):
            output = run_on_local_batch(q)
        shard_map.assert_not_called()
        self.assertTrue(bool(jnp.all(output == 1)))

    def test_gspmd_head_mode_keeps_batch_and_shards_heads(self) -> None:
        def encode_local_head_count(
            q: jax.Array, k: jax.Array, v: jax.Array
        ) -> jax.Array:
            # Q/K/V and output: [batch, heads, sequence, head dimension].
            return q + q.shape[1]

        mesh = Mesh(jax.devices(), axis_names=("torch_dist",))
        head_sharding = NamedSharding(mesh, PartitionSpec(None, "torch_dist"))
        # Both shards get two examples, two heads, one token and one value per head.
        q = jax.device_put(jnp.zeros((2, 4, 1, 1)), head_sharding)
        with (
            gspmd_mesh_context(
                mesh=mesh,
                batch_axis_resource="torch_dist",
                fsdp_axis_size=2,
                hybrid_fsdp=False,
            ),
            patch.object(
                jsplash_attention, "_run_splash_kernel", encode_local_head_count
            ),
        ):
            output = jax.jit(
                lambda x: jsplash_attention._lower_splash_attention(
                    x, x, x, shard_mode="head"
                )
            )(q)
        self.assertTrue(bool(jnp.all(output == 2)))
        self.assertEqual(
            [shard.data.shape for shard in output.addressable_shards],
            [(2, 2, 1, 1), (2, 2, 1, 1)],
        )

    def test_shards_broadcast_heads_without_splitting_the_batch(self) -> None:
        """Broadcast singleton heads, e.g. [2,1,1,1], before splitting four heads."""
        mesh = Mesh(jax.devices("cpu")[:2], axis_names=("torch_dist",))
        # [batch=2, heads=4 (or 1), sequence=1, head dimension=1]. Distinct
        # values per row/head expose a transpose or reordering in the result.
        full = jnp.arange(8, dtype=jnp.float32).reshape((2, 4, 1, 1))
        singleton = jnp.array([10.0, 20.0]).reshape((2, 1, 1, 1))
        with (
            gspmd_mesh_context(
                mesh=mesh,
                batch_axis_resource="torch_dist",
                fsdp_axis_size=2,
                hybrid_fsdp=False,
            ),
            patch.object(
                jsplash_attention, "_run_splash_kernel", self._encode_broadcast_shard
            ),
        ):
            lower = jax.jit(
                lambda q, k, v: jsplash_attention._lower_splash_attention(
                    q=q, k=k, v=v, shard_mode="head"
                )
            )
            for label, q, k, v in (
                ("kv", full, singleton, singleton),
                ("q", singleton, full, full),
            ):
                with self.subTest(operand=label):
                    output = lower(q=q, k=k, v=v)
                    self.assertEqual(output.shape, (2, 4, 1, 1))
                    self.assertEqual(
                        [shard.data.shape for shard in output.addressable_shards],
                        [(2, 2, 1, 1), (2, 2, 1, 1)],
                    )
                    self.assertTrue(bool(jnp.array_equal(output, q + k + v + 2)))
            # Singleton K/V normalize to three heads, which still cannot be split.
            with self.assertRaisesRegex(ValueError, "divisible"):
                lower(q=full[:, :3], k=singleton, v=singleton)

    def _check_gspmd_batch_shards(self, *, num_ranks: int) -> None:
        """Check that GSPMD wraps Splash and uses only the selected CPU devices."""
        mesh = Mesh(jax.devices()[:num_ranks], axis_names=("torch_dist",))
        batch_sharding = NamedSharding(mesh, PartitionSpec("torch_dist"))
        # Q has one example per rank, four heads, one token and one value per head.
        q = jax.device_put(jnp.zeros((num_ranks, 4, 1, 1)), batch_sharding)
        with (
            gspmd_mesh_context(
                mesh=mesh,
                batch_axis_resource="torch_dist",
                fsdp_axis_size=num_ranks,
                hybrid_fsdp=False,
            ),
            patch.object(
                jsplash_attention,
                "_run_splash_kernel",
                self._encode_local_batch_size,
            ),
            patch.object(jax, "shard_map", wraps=jax.shard_map) as shard_map,
        ):
            output = jax.jit(
                lambda x: jsplash_attention._lower_splash_attention(x, x, x)
            )(q)
        shard_map.assert_called_once()
        self.assertEqual(shard_map.call_args.kwargs["mesh"], mesh)
        self.assertTrue(bool(jnp.all(output == 1)))
