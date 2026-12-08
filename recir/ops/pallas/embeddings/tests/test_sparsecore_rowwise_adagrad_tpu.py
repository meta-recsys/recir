# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The SparseCore row-wise Adagrad kernel on a window of the table (``table_rows``)
updates the same rows as on the whole table, bit for bit; and a row's update, FP16
rounding included, does not depend on the other rows of the call (an update split
into two calls gives the same table). Needs a SparseCore: skips elsewhere."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from recir.ops.pallas.embeddings.sparsecore_rowwise_adagrad import (
    fp16_rounding_key,
    rowwise_adagrad_update,
)


@unittest.skipUnless(jax.default_backend() == "tpu", "needs a TPU with SparseCores")
class WindowAdagradTest(unittest.TestCase):
    def test_window_rows_update_as_the_table_rows_do(self) -> None:
        rng = np.random.default_rng(0)
        rows_in_table, window_rows, n, dim = 4096, 2048, 2000, 256
        rows = rng.integers(0, rows_in_table, size=n).astype(np.int32)
        rows[rng.random(n) < 0.1] = -1
        used = np.unique(rows[rows >= 0])
        slot_of = np.full(rows_in_table, -1, np.int32)
        slot_of[used] = rng.permutation(window_rows)[: used.size]
        table = (rng.standard_normal((rows_in_table, dim)) * 0.05).astype(np.float16)
        table = table.astype(np.float32)
        window = np.zeros((window_rows, dim), np.float32)
        window[slot_of[used]] = table[used]
        momentum = np.abs(rng.standard_normal(rows_in_table)).astype(np.float32) * 0.01
        grads = rng.standard_normal((n, dim)).astype(np.float32)
        table_rows = np.where(rows >= 0, slot_of[np.maximum(rows, 0)], -1)
        key = fp16_rounding_key(jnp.int32(7), 1, jnp.int32(3))
        lr = jnp.float32(0.01)

        new_table, m1 = jax.jit(
            lambda r, g, t, m: rowwise_adagrad_update(r, g, t, m, lr, 1e-8, key)
        )(rows, grads, table, momentum)
        new_window, m2 = jax.jit(
            lambda r, g, t, m, tr: rowwise_adagrad_update(
                r, g, t, m, lr, 1e-8, key, table_rows=tr
            )
        )(rows, grads, window, momentum, table_rows.astype(np.int32))

        new_table, new_window = np.asarray(new_table), np.asarray(new_window)
        self.assertFalse(np.array_equal(new_table[used], table[used]))
        np.testing.assert_array_equal(new_window[slot_of[used]], new_table[used])
        np.testing.assert_array_equal(np.asarray(m2), np.asarray(m1))
        others = np.setdiff1d(np.arange(window_rows), slot_of[used])
        np.testing.assert_array_equal(new_window[others], window[others])


@unittest.skipUnless(jax.default_backend() == "tpu", "needs a TPU with SparseCores")
class SplitAdagradTest(unittest.TestCase):
    def test_an_update_split_in_two_calls_is_the_same_update(self) -> None:
        rng = np.random.default_rng(1)
        rows_in_table, n, dim = 1 << 14, 1 << 13, 256
        rows = rng.integers(0, rows_in_table // 4, size=n).astype(np.int32)
        rows[rng.random(n) < 0.2] = -1
        table = (rng.standard_normal((rows_in_table, dim)) * 0.02).astype(np.float16)
        table = table.astype(np.float32)
        momentum = rng.random(rows_in_table).astype(np.float32) * 0.01
        grads = (rng.standard_normal((n, dim)) * 0.03).astype(np.float32)
        first = rng.random(rows_in_table) < 0.4
        mine = rows >= 0
        part = mine & first[np.maximum(rows, 0)]
        now = np.where(part, rows, -1).astype(np.int32)
        later = np.where(mine & ~part, rows, -1).astype(np.int32)
        key = fp16_rounding_key(jnp.int32(11), 2, jnp.int32(5))
        lr = jnp.float32(0.01)
        update = jax.jit(
            lambda r, t, m: rowwise_adagrad_update(r, grads, t, m, lr, 1e-8, key)
        )

        whole = update(rows, table, momentum)
        split = update(later, *update(now, table, momentum))

        # Every row of a 16-run block, the first included, rounds by its own bits.
        self.assertGreater(np.unique(rows[rows >= 0]).size, 16 * 64)
        np.testing.assert_array_equal(np.asarray(split[0]), np.asarray(whole[0]))
        np.testing.assert_array_equal(np.asarray(split[1]), np.asarray(whole[1]))
