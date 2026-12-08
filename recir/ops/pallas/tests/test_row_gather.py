# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The VMEM row gather against XLA gathers, in TPU interpret mode on CPU."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.pallas import tpu as pltpu
from recir.ops.pallas.row_gather import (
    _tpu_rows_sum,
    _xla_masked_add,
    _xla_rows_sum,
    gather_rows_sum,
)


class GatherRowsSumTest(unittest.TestCase):
    def _assert_exact(self, sizes: tuple[int, ...], d: int, n: int) -> None:
        rng = np.random.default_rng(n)
        tables = tuple(jnp.asarray(rng.normal(size=(s, d)), jnp.float32) for s in sizes)
        # Negative ids count from the end; the rest are clamped.
        ids = tuple(
            jnp.asarray(rng.integers(-s - 2, s + 3, n), jnp.int32) for s in sizes
        )
        with pltpu.force_tpu_interpret_mode():
            got = jax.jit(_tpu_rows_sum)(tables, ids)
        np.testing.assert_array_equal(
            np.asarray(got), np.asarray(_xla_rows_sum(tables, ids))
        )

    def test_two_tables_of_four_lane_tiles(self) -> None:
        self._assert_exact((61, 37), 512, 3001)

    def test_partial_lane_tile(self) -> None:
        self._assert_exact((19,), 224, 2500)

    def test_three_tables(self) -> None:
        self._assert_exact((9, 300, 17), 130, 600)

    def test_fewer_rows_than_a_block(self) -> None:
        self._assert_exact((5,), 128, 3)

    def test_masked_add_matches_xla(self) -> None:
        rng = np.random.default_rng(7)
        tables = tuple(
            jnp.asarray(rng.normal(size=(s, 256)), jnp.float32) for s in (13, 40)
        )
        ids = tuple(jnp.asarray(rng.integers(0, s, 1500), jnp.int32) for s in (13, 40))
        valid = jnp.asarray(rng.random(1500) < 0.8)
        for dtype in (jnp.bfloat16, jnp.float32):
            values = jnp.asarray(rng.normal(size=(1500, 256)), dtype)
            # Rows that cancel exactly, to check that -0.0 comes out as +0.0.
            values = values.at[:7].set(-_xla_rows_sum(tables, ids)[:7].astype(dtype))
            with pltpu.force_tpu_interpret_mode():
                got = jax.jit(_tpu_rows_sum)(tables, ids, values, valid)
            want = _xla_masked_add(values, valid, _xla_rows_sum(tables, ids))
            np.testing.assert_array_equal(
                np.asarray(
                    got.view(jnp.uint16 if dtype == jnp.bfloat16 else jnp.uint32)
                ),
                np.asarray(
                    want.view(jnp.uint16 if dtype == jnp.bfloat16 else jnp.uint32)
                ),
            )

    def test_falls_back_off_tpu(self) -> None:
        table = jnp.arange(12.0, dtype=jnp.float32).reshape(3, 4)
        ids = jnp.asarray([2, -1, 0, 7], jnp.int32)
        np.testing.assert_array_equal(
            np.asarray(gather_rows_sum([table], [ids])), np.asarray(table)[[2, 2, 0, 2]]
        )
