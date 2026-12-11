# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Exercise Splash's trace dispatch on CPU without running the TPU kernel."""

from __future__ import annotations

import unittest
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
