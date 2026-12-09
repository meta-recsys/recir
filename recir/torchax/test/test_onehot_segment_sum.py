# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The one-hot gather and segment sums against a gather and a scatter-add, in
TPU interpret mode on CPU."""

import os
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.pallas import tpu as pltpu
from recir.torchax.ops.onehot_segment_sum import (
    _bf16_terms,
    onehot_gather,
    onehot_gather_enabled,
    onehot_segment_sum,
    onehot_segment_sum_enabled,
    onehot_segment_sums,
    onehot_window_segment_sum,
)


def _scatter(values, ids, num_segments):
    """The reduction onehot_segment_sum replaces."""
    return np.asarray(
        jnp.zeros((num_segments, values.shape[1]), jnp.float32).at[ids].add(values)
    )


def _run(values, ids, num_segments):
    with pltpu.force_tpu_interpret_mode():
        return np.asarray(onehot_segment_sum(values, ids, num_segments))


class EnabledGateTest(unittest.TestCase):
    def test_zero_segments_is_not_enabled(self):
        # An empty table divided by zero when sizing the segment blocks.
        with mock.patch.dict("os.environ", {"RECIR_ONEHOT_SEGMENT_SUM": "1"}):
            self.assertFalse(onehot_segment_sum_enabled(0))
            self.assertTrue(onehot_segment_sum_enabled(1))
            self.assertTrue(onehot_segment_sum_enabled(4096))
            self.assertFalse(onehot_segment_sum_enabled(4097))

    def test_flag_off(self):
        with mock.patch.dict("os.environ", {"RECIR_ONEHOT_SEGMENT_SUM": "0"}):
            self.assertFalse(onehot_segment_sum_enabled(512))


class NonFiniteTermsTest(unittest.TestCase):
    def test_terms_reconstruct_every_value(self):
        x = jnp.array([np.inf, -np.inf, np.nan, 1.5, 1e-30, 3.7e20], jnp.float32)

        total = sum(np.asarray(t.astype(jnp.float32)) for t in _bf16_terms(x))

        np.testing.assert_array_equal(total, np.asarray(x))

    def test_signalling_nan_payload_stays_nan(self):
        # Masking the low mantissa off 0x7F800001 leaves the +Inf bit pattern.
        bits = jnp.array([0x7F800001, 0x7F8000FF, 0x7FC00001], jnp.uint32)
        x = jax.lax.bitcast_convert_type(bits, jnp.float32)

        high = _bf16_terms(x)[0].astype(jnp.float32)

        self.assertFalse(bool(jnp.isinf(high).any()))
        self.assertTrue(bool(jnp.isnan(high).all()))

    def test_finite_values_decompose_exactly(self):
        x = jax.random.normal(jax.random.key(4), (4096,), jnp.float32) * 1e6

        terms = [np.asarray(t.astype(jnp.float32)) for t in _bf16_terms(x)]

        np.testing.assert_array_equal(sum(terms), np.asarray(x))

    def test_bfloat16_passes_through(self):
        x = jnp.arange(8, dtype=jnp.bfloat16)

        self.assertEqual(len(_bf16_terms(x)), 1)

    def test_a_non_finite_row_reaches_every_segment(self):
        """Documented divergence from the scatter: the one-hot's zeros multiply
        an Inf row into every other row, so one bad row poisons the table."""
        values = jnp.ones((4, 8), jnp.float32).at[1].set(jnp.inf)
        ids = jnp.array([0, 1, 2, 3], jnp.int32)

        got = _run(values, ids, 128)

        self.assertTrue(bool(np.isinf(got[1]).all()))
        self.assertEqual(int(np.isnan(got).any(axis=1).sum()), 127)

    def test_non_finite_rows_in_both_decomposition_paths(self):
        ids = jnp.array([0, 1, 2, 3], jnp.int32)
        for finite_value in (1.0, 1.1):
            for bits in (0x7F800000, 0xFF800000, 0x7F800001):
                with self.subTest(finite_value=finite_value, bits=bits):
                    bad = jax.lax.bitcast_convert_type(jnp.uint32(bits), jnp.float32)
                    values = jnp.full((4, 8), finite_value, jnp.float32).at[1].set(bad)

                    got = _run(values, ids, 128)

                    expected = np.full((128, 8), np.nan, np.float32)
                    expected[1] = np.asarray(bad)
                    np.testing.assert_array_equal(got, expected)


class NegativeIdTest(unittest.TestCase):
    def test_negative_ids_count_from_the_end(self):
        values = jnp.arange(1, 33, dtype=jnp.float32).reshape(4, 8)
        ids = jnp.array([0, -1, 2, -128], jnp.int32)

        got = _run(values, ids, 128)

        np.testing.assert_array_equal(got, _scatter(values, ids, 128))

    def test_ids_outside_the_table_are_dropped(self):
        values = jnp.ones((3, 8), jnp.float32)
        ids = jnp.array([0, 128, -129], jnp.int32)

        got = _run(values, ids, 128)

        np.testing.assert_array_equal(got, _scatter(values, ids, 128))
        self.assertEqual(float(got.sum()), 8.0)

    def test_matches_the_scatter_on_in_range_ids(self):
        values = jax.random.normal(jax.random.key(5), (5000, 32), jnp.float32)
        ids = jax.random.randint(jax.random.key(6), (5000,), 0, 512, jnp.int32)

        got = _run(values, ids, 512)

        np.testing.assert_allclose(got, _scatter(values, ids, 512), atol=1e-5)


def _segment_sum(values: np.ndarray, ids: np.ndarray, num_segments: int) -> np.ndarray:
    keep = (ids >= 0) & (ids < num_segments)
    out = np.zeros((num_segments, values.shape[1]), np.float64)
    np.add.at(out, ids[keep], values[keep].astype(np.float64))
    return out


class OnehotWindowSegmentSumTest(unittest.TestCase):
    def _assert_matches(
        self, values: np.ndarray, ids: np.ndarray, segments: int
    ) -> None:
        with pltpu.force_tpu_interpret_mode():
            out = jax.jit(onehot_window_segment_sum, static_argnums=2)(
                jnp.asarray(values), jnp.asarray(ids, jnp.int32), segments
            )
        np.testing.assert_allclose(
            np.asarray(out), _segment_sum(values, ids, segments), rtol=1e-6, atol=1e-5
        )

    def test_ids_along_sequences(self) -> None:
        # Descending runs, like positions counted back from each sequence's end,
        # with out-of-range ids that are dropped.
        rng = np.random.default_rng(0)
        ids = np.concatenate([np.arange(n)[::-1] for n in (700, 1300, 90, 2911)])
        ids[[5, 1500, 4000]] = [-1, 1100, 5000]
        values = rng.normal(size=(ids.shape[0], 128)).astype(np.float32)
        self._assert_matches(values, ids, 1100)
        self._assert_matches(values.astype(jnp.bfloat16), ids, 1100)

    def test_unordered_ids_use_every_segment(self) -> None:
        # Unordered ids take the dense fallback; its negative and too-large ids
        # must be dropped as in the window path, not counted from the end.
        rng = np.random.default_rng(1)
        ids = rng.integers(0, 1100, 5001)
        ids[[3, 700, 2500, 4999]] = [-1, -5, -1100, 1100]
        values = rng.normal(size=(ids.shape[0], 128)).astype(np.float32)
        self._assert_matches(values, ids, 1100)

    def test_fewer_rows_than_a_block(self) -> None:
        rng = np.random.default_rng(2)
        ids = np.arange(300) // 3
        values = rng.normal(size=(ids.shape[0], 256)).astype(np.float32)
        self._assert_matches(values, ids, 100)

    def test_an_infinite_value_reaches_its_segment(self) -> None:
        # Splitting an Inf into bf16 terms must not leave Inf - Inf = NaN in the
        # remainder; 1.1 takes the inexact path, 1.0 the exact one.
        ids = np.arange(64) // 2
        for finite_value in (1.0, 1.1):
            for bad in (np.inf, -np.inf):
                with self.subTest(finite_value=finite_value, bad=bad):
                    values = np.full((64, 128), finite_value, np.float32)
                    values[5] = bad
                    with pltpu.force_tpu_interpret_mode():
                        out = jax.jit(onehot_window_segment_sum, static_argnums=2)(
                            jnp.asarray(values), jnp.asarray(ids, jnp.int32), 32
                        )
                    np.testing.assert_array_equal(
                        np.asarray(out)[2], np.full(128, bad, np.float32)
                    )


class OnehotSegmentSumMaskTest(unittest.TestCase):
    def test_mask_matches_summing_the_masked_rows(self) -> None:
        rng = np.random.default_rng(3)
        n, segments = 5000, 300
        ids = np.sort(rng.integers(0, segments, n)).astype(np.int32)
        valid = rng.random(n) < 0.8
        for dtype in (jnp.bfloat16, jnp.float32):
            values = rng.normal(size=(n, 256)).astype(np.float32)
            # Masked rows can hold anything, NaN included.
            values[~valid] = np.nan
            values = jnp.asarray(values, dtype)
            mask = jnp.asarray(valid)
            with pltpu.force_tpu_interpret_mode():
                fn = jax.jit(onehot_segment_sum, static_argnums=2)
                got = fn(values, jnp.asarray(ids), segments, mask)
                want = fn(
                    jnp.where(mask[:, None], values, 0), jnp.asarray(ids), segments
                )
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


class OnehotSegmentSumsTest(unittest.TestCase):
    def test_one_pass_matches_each_table(self) -> None:
        rng = np.random.default_rng(5)
        n, segments = 4500, (200, 1100, 37)
        ids = [jnp.asarray(rng.integers(-3, s + 3, n), jnp.int32) for s in segments]
        for dtype in (jnp.bfloat16, jnp.float32):
            values = jnp.asarray(rng.normal(size=(n, 224)), dtype)
            with pltpu.force_tpu_interpret_mode():
                got = jax.jit(onehot_segment_sums, static_argnums=2)(
                    values, ids, segments
                )
                want = [
                    jax.jit(onehot_segment_sum, static_argnums=2)(values, i, s)
                    for i, s in zip(ids, segments)
                ]
            for a, b in zip(got, want):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


class OnehotGatherTest(unittest.TestCase):
    def test_rows_match_the_table(self) -> None:
        # 224 columns are written as rows, 2 transposed; negative ids count from
        # the end and ids out of range give NaN rows, as jnp.take does.
        rng = np.random.default_rng(3)
        for segments, width in ((300, 224), (300, 2), (769, 2)):
            with self.subTest(width=width):
                table = rng.normal(size=(segments, width)).astype(np.float32)
                ids = rng.integers(-segments - 5, segments + 5, 2100)
                with pltpu.force_tpu_interpret_mode():
                    out = jax.jit(onehot_gather)(
                        jnp.asarray(table), jnp.asarray(ids, jnp.int32)
                    )
                inside = (ids >= -segments) & (ids < segments)
                expected = np.where(inside[:, None], table[ids % segments], np.nan)
                np.testing.assert_array_equal(np.asarray(out), expected)

    def test_narrow_tables_take_more_rows(self) -> None:
        with mock.patch.dict(os.environ, {"RECIR_ONEHOT_GATHER": "1"}):
            self.assertTrue(onehot_gather_enabled(512))
            self.assertFalse(onehot_gather_enabled(769))
            self.assertFalse(onehot_gather_enabled(769, 224))
            self.assertTrue(onehot_gather_enabled(769, 2))
            self.assertFalse(onehot_gather_enabled(1025, 2))
