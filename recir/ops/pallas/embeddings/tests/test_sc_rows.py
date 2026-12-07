# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""SparseCore row gathers and scatters on a table in SparseCore's linear layout
match numpy indexing. Needs a SparseCore: skips elsewhere."""

import unittest

import jax
import numpy as np
from jax.experimental.layout import Format, Layout
from jax.sharding import SingleDeviceSharding
from recir.ops.pallas.embeddings.sc_rows import gather_rows, scatter_rows


@unittest.skipUnless(jax.default_backend() == "tpu", "needs a TPU with SparseCores")
class ScRowsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.device = jax.devices()[0]
        self.linear = Format(
            Layout(major_to_minor=(0, 1), tiling=((8,),)),
            SingleDeviceSharding(self.device),
        )
        rng = np.random.default_rng(0)
        self.table = rng.standard_normal((65536, 256)).astype(np.float32)
        # 1,024 distinct rows in random order, then padding.
        self.index = np.full(1040, -1, np.int32)
        self.index[:1024] = rng.permutation(65536)[:1024]
        self.rows = rng.standard_normal((1040, 256)).astype(np.float32)

    def test_gather_reads_the_indexed_rows(self) -> None:
        table = jax.device_put(self.table, self.linear)

        out = np.asarray(jax.jit(gather_rows)(table, self.index))

        np.testing.assert_array_equal(out[:1024], self.table[self.index[:1024]])

    def test_scatter_writes_the_indexed_rows_only(self) -> None:
        table = jax.device_put(self.table, self.linear)

        new = jax.jit(scatter_rows, donate_argnums=(0,), out_shardings=self.linear)(
            table, self.index, self.rows
        )

        want = self.table.copy()
        want[self.index[:1024]] = self.rows[:1024]
        np.testing.assert_array_equal(np.asarray(new), want)
