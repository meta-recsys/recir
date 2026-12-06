# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
import os
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from recir.torchax.gspmd_context import gspmd_mesh_context
from recir.torchax.ops.jrandom import _bernoulli, _jbernoulli_keyed


class HardwareRNGTests(unittest.TestCase):
    def test_context_mesh_controls_device_order_and_batch_sharding(self) -> None:
        devices = np.asarray(jax.devices())[::2][::-1]
        shape = (4 * 1024, 16)
        for grid, names, resource in (
            (devices, ("batch",), "batch"),
            (devices.reshape(2, 2), ("data", "fsdp"), ("data", "fsdp")),
        ):
            with self.subTest(names=names):
                mesh = Mesh(grid, names)
                sharding = NamedSharding(mesh, PartitionSpec(resource, None))
                with (
                    patch.dict(os.environ, {"RECIR_DROPOUT_PRNG_IMPL": "rbg"}),
                    gspmd_mesh_context(
                        mesh, resource, int(mesh.shape[names[-1]]), len(names) == 2
                    ),
                    patch("jax.devices", side_effect=AssertionError("raw devices")),
                    patch("jax.device_count", side_effect=AssertionError("raw count")),
                ):
                    actual = jax.jit(
                        lambda: _jbernoulli_keyed(
                            jnp.zeros(shape), 0.9, jnp.uint32(500), 2, 0
                        ),
                        out_shardings=sharding,
                    )()
                key = jax.random.fold_in(jax.random.key(0, impl="rbg"), 500)
                key = jax.random.fold_in(key, 2)
                expected = np.concatenate(
                    [
                        np.asarray(
                            jax.random.bernoulli(
                                jax.random.fold_in(key, chip), 0.9, (1024, 16)
                            )
                        )
                        for chip in range(4)
                    ]
                )
                np.testing.assert_array_equal(np.asarray(actual), expected)
                self.assertEqual(actual.sharding, sharding)

    def test_context_does_not_partition_a_hidden_dimension(self) -> None:
        mesh = Mesh(np.asarray(jax.devices()), ("batch",))
        shape = (7, 16)
        with (
            patch.dict(os.environ, {"RECIR_DROPOUT_PRNG_IMPL": "rbg"}),
            gspmd_mesh_context(mesh, "batch", 8, False),
            self.assertLogs("recir.torchax.ops.jrandom", level="WARNING"),
        ):
            actual = jax.jit(
                lambda: _jbernoulli_keyed(jnp.zeros(shape), 0.9, jnp.uint32(500), 2, 0)
            )()
        key = jax.random.fold_in(jax.random.key(0, impl="rbg"), 500)
        key = jax.random.fold_in(key, 2)
        expected = jax.random.bernoulli(key, 0.9, shape)
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))

    def test_nonshardable_draw_is_logged_and_keeps_the_original_key(self) -> None:
        shape = (7, 5)
        counter = jnp.uint32(500)
        with patch.dict(os.environ, {"RECIR_DROPOUT_PRNG_IMPL": "rbg"}):
            with self.assertLogs("recir.torchax.ops.jrandom", level="WARNING") as logs:
                actual = jax.jit(
                    lambda: _jbernoulli_keyed(jnp.zeros(shape), 0.9, counter, 2, 0)
                )()
        key = jax.random.fold_in(jax.random.key(0, impl="rbg"), counter)
        key = jax.random.fold_in(key, 2)
        expected = jax.random.bernoulli(key, jnp.float32(0.9), shape).astype(
            actual.dtype
        )
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
        self.assertIn("no shardable axis", " ".join(logs.output))
        self.assertIn("unsharded RBG draw", " ".join(logs.output))

    def test_sharded_masks_are_repeatable_and_independent(self) -> None:
        self.assertEqual(jax.device_count(), 8)
        shape = (8 * 32768, 32)
        mesh = Mesh(np.asarray(jax.devices()), ("chips",))
        sharding = NamedSharding(mesh, PartitionSpec("chips", None))
        with patch.dict(os.environ, {"RECIR_DROPOUT_PRNG_IMPL": "rbg"}):
            fn = jax.jit(
                lambda c: _jbernoulli_keyed(
                    jnp.zeros(shape, dtype=jnp.bfloat16), 0.9, c, 2, 0
                ),
                out_shardings=sharding,
            )
            first = np.asarray(fn(jnp.uint32(500))).reshape(8, -1)
            repeated = np.asarray(fn(jnp.uint32(500))).reshape(8, -1)
            later = np.asarray(fn(jnp.uint32(501))).reshape(8, -1)
        np.testing.assert_array_equal(first, repeated)
        means = first.astype(np.float32).mean(axis=1)
        np.testing.assert_allclose(means, 0.9, atol=0.005, rtol=0)
        for chip in range(1, 8):
            agreement = np.mean(first[0] == first[chip])
            self.assertLess(abs(float(agreement) - 0.82), 0.005)
        self.assertLess(abs(float(np.mean(first == later)) - 0.82), 0.005)
        print("HARDWARE_RNG_CHIP_MEANS", means.tolist(), flush=True)

    def test_shard_map_devices_draw_their_own_masks(self) -> None:
        """Each data-parallel device masks its own rows independently, as each
        production rank draws its own."""
        mesh = Mesh(np.asarray(jax.devices()), ("torch_dist",))
        with patch.dict(os.environ, {"RECIR_DROPOUT_PRNG_IMPL": "threefry2x32"}):
            fn = jax.jit(
                jax.shard_map(
                    lambda c: _jbernoulli_keyed(jnp.zeros((4096, 32)), 0.9, c, 2, 0),
                    mesh=mesh,
                    in_specs=PartitionSpec(),
                    out_specs=PartitionSpec("torch_dist"),
                    check_vma=False,
                )
            )
            masks = np.asarray(fn(jnp.uint32(500))).reshape(8, -1)
            repeated = np.asarray(fn(jnp.uint32(500))).reshape(8, -1)
        np.testing.assert_array_equal(masks, repeated)
        for chip in range(1, 8):
            agreement = np.mean(masks[0] == masks[chip])
            self.assertLess(abs(float(agreement) - 0.82), 0.01)

    def test_probability_edges_and_output_dtypes(self) -> None:
        with patch.dict(os.environ, {"RECIR_DROPOUT_PRNG_IMPL": "rbg"}):
            for dtype in (jnp.float32, jnp.bfloat16):
                for p in (0.0, 1.0):
                    result = jax.jit(
                        lambda dtype=dtype, p=p: _jbernoulli_keyed(
                            jnp.zeros((32, 16), dtype=dtype), p, jnp.uint32(0), 2, 0
                        )
                    )()
                    self.assertEqual(result.dtype, dtype)
                    np.testing.assert_array_equal(
                        np.asarray(result), np.full((32, 16), p)
                    )

    def test_folded_site_changes_the_mask(self) -> None:
        with patch.dict(os.environ, {"RECIR_DROPOUT_PRNG_IMPL": "rbg"}):
            first = jax.jit(
                lambda: _jbernoulli_keyed(
                    jnp.zeros((8192, 32)), 0.9, jnp.uint32(500), 2, 0
                )
            )()
            second = jax.jit(
                lambda: _jbernoulli_keyed(
                    jnp.zeros((8192, 32)), 0.9, jnp.uint32(500), 3, 0
                )
            )()
            self.assertLess(
                abs(float(np.mean(np.asarray(first) == np.asarray(second))) - 0.82),
                0.005,
            )

    def test_the_two_halves_of_an_rbg_word_are_independent(self) -> None:
        """The 16-bit mask takes two draws from one 32-bit RBG word. If the
        halves correlated, the paired masks would agree more often than
        p**2 + (1 - p)**2 and dropout would stop being independent per row."""
        p = 0.9
        rows = 8192
        with patch.dict(os.environ, {"RECIR_DROPOUT_MASK_BITS": "16"}):
            mask = np.asarray(
                jax.jit(
                    lambda: _bernoulli(jax.random.key(0, impl="rbg"), p, (rows, 32))
                )()
            )

        agree = float(np.mean(mask[: rows // 2] == mask[rows // 2 :]))
        self.assertLess(abs(agree - (p**2 + (1 - p) ** 2)), 0.005)
        self.assertLess(abs(float(mask.mean()) - p), 0.005)

    def test_sixteen_bit_masks_need_the_rbg_impl(self) -> None:
        """Without this the flag is a silent no-op and an A/B of it would
        compare two 32-bit draws."""
        with patch.dict(
            os.environ,
            {
                "RECIR_DROPOUT_MASK_BITS": "16",
                "RECIR_DROPOUT_PRNG_IMPL": "threefry2x32",
            },
        ):
            with self.assertRaisesRegex(ValueError, "RECIR_DROPOUT_PRNG_IMPL=rbg"):
                _jbernoulli_keyed(jnp.zeros((32, 16)), 0.9, jnp.uint32(0), 2, 0)

    def test_an_odd_leading_dimension_cannot_pair_and_says_so(self) -> None:
        with patch.dict(os.environ, {"RECIR_DROPOUT_MASK_BITS": "16"}):
            with self.assertLogs("recir.torchax.ops.jrandom", level="WARNING"):
                mask = jax.jit(
                    lambda: _bernoulli(jax.random.key(0, impl="rbg"), 0.9, (7, 16))
                )()

        self.assertEqual(mask.shape, (7, 16))

    def test_an_unshardable_shape_still_honours_the_mask_bits(self) -> None:
        """The axis-is-None fallback used to bypass _bernoulli, so the flag
        went unhonoured on exactly the shapes that log a warning."""
        with patch.dict(
            os.environ,
            {"RECIR_DROPOUT_MASK_BITS": "16", "RECIR_DROPOUT_PRNG_IMPL": "rbg"},
        ):
            with self.assertLogs("recir.torchax.ops.jrandom", level="WARNING"):
                mask = np.asarray(
                    jax.jit(
                        lambda: _jbernoulli_keyed(
                            jnp.zeros((8190, 5)), 0.9, jnp.uint32(500), 2, 0
                        )
                    )()
                )

        key = jax.random.fold_in(jax.random.key(0, impl="rbg"), jnp.uint32(500))
        key = jax.random.fold_in(key, 2)
        with patch.dict(os.environ, {"RECIR_DROPOUT_MASK_BITS": "16"}):
            expected = np.asarray(jax.jit(lambda: _bernoulli(key, 0.9, (8190, 5)))())
        np.testing.assert_array_equal(mask, expected.astype(mask.dtype))


class HashDropoutTests(unittest.TestCase):
    def _mask(self, shape, p=0.9, counter=500, site=2, **jit_kwargs):
        with patch.dict(os.environ, {"RECIR_DROPOUT_PRNG_IMPL": "hash"}):
            return np.asarray(
                jax.jit(
                    lambda: _jbernoulli_keyed(
                        jnp.zeros(shape), p, jnp.uint32(counter), site, 0
                    ),
                    **jit_kwargs,
                )()
            )

    def test_keeps_each_element_with_the_16_bit_probability(self) -> None:
        mask = self._mask((8192, 32))
        self.assertEqual(set(np.unique(mask)), {0.0, 1.0})
        # 262144 draws: five standard deviations are 0.003.
        self.assertLess(abs(float(mask.mean()) - round(0.9 * 65536) / 65536), 0.003)
        # Rows and columns are not correlated.
        self.assertLess(float(np.abs(mask.mean(axis=1) - 0.9).max()), 0.3)
        self.assertLess(float(np.abs(mask.mean(axis=0) - 0.9).max()), 0.02)

    def test_counter_and_site_give_independent_masks(self) -> None:
        first = self._mask((8192, 32))
        np.testing.assert_array_equal(first, self._mask((8192, 32)))
        for other in (
            self._mask((8192, 32), site=3),
            self._mask((8192, 32), counter=501),
        ):
            # Two independent masks agree with probability 0.9^2 + 0.1^2.
            self.assertLess(abs(float(np.mean(first == other)) - 0.82), 0.005)

    def test_positions_within_one_mask_are_independent(self) -> None:
        """A row is hashed once and the hash reused for every column, so two
        elements of one mask could agree more often than chance. The marginal
        rates above cannot see that -- a mask whose columns were all copies of
        one draw would pass them. Comparing the mask with itself shifted along
        each axis is what measures it.
        """
        p = 0.9
        agree = p**2 + (1 - p) ** 2
        mask = self._mask((8192, 32), p=p).astype(bool)
        # ~2.6e5 pairs per comparison: five standard deviations are ~0.004.
        for name, a, b in (
            ("column+1", mask[:, :-1], mask[:, 1:]),
            ("column+7", mask[:, :-7], mask[:, 7:]),
            ("row+1", mask[:-1, :], mask[1:, :]),
            ("row+256", mask[:-256, :], mask[256:, :]),
            ("diagonal", mask[:-1, :-1], mask[1:, 1:]),
        ):
            with self.subTest(shift=name):
                self.assertLess(abs(float(np.mean(a == b)) - agree), 0.005)

    def test_mask_depends_only_on_position_not_on_the_mesh(self) -> None:
        shape = (4 * 1024, 16)
        mesh = Mesh(np.asarray(jax.devices())[:4], ("batch",))
        sharding = NamedSharding(mesh, PartitionSpec("batch", None))
        with gspmd_mesh_context(mesh, "batch", 4, False):
            sharded = self._mask(shape, out_shardings=sharding)
        np.testing.assert_array_equal(sharded, self._mask(shape))

    def test_probability_edges(self) -> None:
        np.testing.assert_array_equal(self._mask((32, 16), p=0.0), 0.0)
        np.testing.assert_array_equal(self._mask((32, 16), p=1.0), 1.0)
