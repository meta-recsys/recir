# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The fused unstack and sub-table sum against JAX TPU Embedding's unstacking
(reshape, slice) and an add, in TPU interpret mode on CPU."""

import unittest

import jax.numpy as jnp
import numpy as np
from jax.experimental.pallas import tpu as pltpu
from recir.ops.pallas.embeddings.activation_unstack import (
    fused_unstack_supported,
    summed_feature_activation,
)


def _unstacked_sum(
    stacked: list[np.ndarray], offsets: list[int], num_sc: int, rows: int
) -> np.ndarray:
    total = None
    for x, offset in zip(stacked, offsets):
        part = x.reshape(num_sc, -1, x.shape[1])[:, offset : offset + rows]
        part = part.reshape(num_sc * rows, x.shape[1])
        total = part if total is None else total + part
    assert total is not None
    return total


class SummedFeatureActivationTest(unittest.TestCase):
    def _check(
        self, shares: list[int], offsets: list[int], rows: int, dim: int, block: int
    ) -> None:
        rng = np.random.default_rng(len(shares) * rows + dim)
        num_sc = 2
        stacked = [
            rng.normal(size=(num_sc * share, dim)).astype(np.float32)
            for share in shares
        ]
        self.assertTrue(
            fused_unstack_supported(
                [x.shape for x in stacked], offsets, num_sc, rows, dim
            )
        )
        with pltpu.force_tpu_interpret_mode():
            out = summed_feature_activation(
                [jnp.asarray(x) for x in stacked],
                offsets,
                num_sc,
                rows,
                block_rows=block,
            )
        expected = _unstacked_sum(stacked, offsets, num_sc, rows)
        np.testing.assert_array_equal(np.asarray(out), expected)

    def test_two_sub_tables_with_a_partial_last_block(self) -> None:
        self._check(shares=[200, 136], offsets=[40, 16], rows=88, dim=256, block=32)

    def test_one_table_in_one_block(self) -> None:
        self._check(shares=[64], offsets=[8], rows=48, dim=128, block=64)

    def test_unsupported_shapes(self) -> None:
        self.assertFalse(fused_unstack_supported([(64, 200)], [0], 2, 16, 200))
        self.assertFalse(fused_unstack_supported([(64, 128)], [4], 2, 16, 128))
        self.assertFalse(fused_unstack_supported([(64, 128)], [0], 2, 12, 128))
        self.assertFalse(fused_unstack_supported([(64, 256)], [0], 2, 16, 128))
