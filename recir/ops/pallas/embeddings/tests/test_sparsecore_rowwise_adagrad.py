# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The SparseCore row-wise Adagrad kernel's FP16 stochastic writeback and the runs
of equal rows it updates, on CPU: the rounding, the random bits it draws and the
run layout (the kernel itself needs a SparseCore)."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from recir.ops.pallas.embeddings.sparsecore_rowwise_adagrad import (
    _hash32,
    _row_runs,
    _stochastic_round_fp16,
    fp16_rounding_key,
)

_DRAWS = 8192


def _round(values: np.ndarray, seed: int = 7) -> np.ndarray:
    """Each value rounded _DRAWS times with independent random bits."""
    x = jnp.broadcast_to(jnp.asarray(values, jnp.float32), (_DRAWS, len(values)))
    counters = jnp.arange(x.size, dtype=jnp.int32).reshape(x.shape)
    bits = _hash32(_hash32(counters) ^ jnp.int32(seed))
    return np.asarray(jax.jit(_stochastic_round_fp16)(x, bits))


class StochasticRoundFp16Test(unittest.TestCase):
    def test_rounds_to_adjacent_fp16_values_without_bias(self) -> None:
        rng = np.random.default_rng(0)
        values = np.concatenate(
            [
                rng.uniform(-0.05, 0.05, 24),  # embedding-scale normals
                rng.uniform(-(2.0**-14), 2.0**-14, 8),  # FP16 subnormals
                rng.uniform(1000, 60000, 4),
            ]
        ).astype(np.float32)

        rounded = _round(values)

        lower = np.where(
            values.astype(np.float16).astype(np.float32) <= values,
            values.astype(np.float16),
            np.nextafter(values.astype(np.float16), np.float16(-np.inf)),
        ).astype(np.float32)
        upper = np.nextafter(lower.astype(np.float16), np.float16(np.inf)).astype(
            np.float32
        )
        self.assertTrue(
            np.array_equal(rounded.astype(np.float16).astype(np.float32), rounded)
        )
        self.assertTrue(np.all((rounded == lower) | (rounded == upper)))
        gap = upper - lower
        bias = np.abs(rounded.mean(axis=0) - values) / gap
        self.assertLess(float(bias.max()), 5 / np.sqrt(_DRAWS))

    def test_fp16_values_signed_zero_and_specials_pass_through(self) -> None:
        values = np.array(
            [1.0, -0.5, 2.0**-24, 0.0, -0.0, np.inf, -np.inf, np.nan], np.float32
        )

        rounded = _round(values)

        np.testing.assert_array_equal(
            rounded[:, :4], np.broadcast_to(values[:4], (_DRAWS, 4))
        )
        self.assertTrue(np.all(np.signbit(rounded[:, 4]) & (rounded[:, 4] == 0)))
        self.assertTrue(np.all(np.isposinf(rounded[:, 5])))
        self.assertTrue(np.all(np.isneginf(rounded[:, 6])))
        self.assertTrue(np.all(np.isnan(rounded[:, 7])))

    def test_beyond_fp16_range_converts_as_fp16(self) -> None:
        values = np.array([65510.0, -65510.0, 65520.0, -70000.0], np.float32)

        rounded = _round(values)

        np.testing.assert_array_equal(
            rounded,
            np.broadcast_to(
                values.astype(np.float16).astype(np.float32), rounded.shape
            ),
        )


class Fp16RoundingKeyTest(unittest.TestCase):
    def test_keys_differ_across_steps_streams_and_devices(self) -> None:
        keys = {
            int(fp16_rounding_key(jnp.int32(counter), stream, jnp.int32(device)))
            for counter in range(64)
            for stream in range(4)
            for device in range(16)
        }

        self.assertEqual(64 * 4 * 16, len(keys))


class RowRunsTest(unittest.TestCase):
    def test_runs_of_equal_rows(self) -> None:
        rng = np.random.default_rng(0)
        for rows in (
            rng.integers(-1, 6, 64),
            np.full(16, -1),
            np.arange(16)[::-1],
            np.zeros(16),
        ):
            rows = rows.astype(np.int32)
            unique_rows, unique_table_rows, positions, slots, run_offsets = (
                np.asarray(a) for a in _row_runs(jnp.asarray(rows))
            )
            np.testing.assert_array_equal(unique_table_rows, unique_rows)
            valid = np.sort(rows[rows >= 0])
            runs, counts = np.unique(valid, return_counts=True)
            bounds = np.concatenate(([0], np.cumsum(counts)))
            np.testing.assert_array_equal(unique_rows[: len(runs)], runs)
            np.testing.assert_array_equal(unique_rows[len(runs) :], -1)
            np.testing.assert_array_equal(run_offsets[: len(bounds)], bounds)
            np.testing.assert_array_equal(run_offsets[len(bounds) :], len(valid))
            np.testing.assert_array_equal(rows[positions[: len(valid)]], valid)
            np.testing.assert_array_equal(
                slots[: len(valid)], np.repeat(np.arange(len(runs)), counts) % 16
            )

    def test_each_run_takes_the_table_row_of_its_rows(self) -> None:
        rng = np.random.default_rng(1)
        rows = rng.integers(-1, 40, 128).astype(np.int32)
        # A window of the table: row r's weights are at window row where[r].
        where = rng.permutation(64).astype(np.int32)
        table_rows = np.where(rows >= 0, where[rows], -1).astype(np.int32)

        unique_rows, unique_table_rows, _, _, _ = (
            np.asarray(a) for a in _row_runs(jnp.asarray(rows), jnp.asarray(table_rows))
        )

        runs = np.unique(rows[rows >= 0])
        np.testing.assert_array_equal(unique_rows[: len(runs)], runs)
        np.testing.assert_array_equal(unique_table_rows[: len(runs)], where[runs])
        np.testing.assert_array_equal(unique_table_rows[len(runs) :], -1)
