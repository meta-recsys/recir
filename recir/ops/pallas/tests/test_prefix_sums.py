# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The lane prefix-sum kernel under jax_default_matmul_precision="highest", in
TPU interpret mode on CPU."""

import unittest
from typing import Any, Iterator

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.pallas import tpu as pltpu
from recir.ops.pallas.prefix_sums import _tpu_int32_cumsum


def _dot_precisions(jaxpr: Any) -> Iterator[Any]:
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "dot_general":
            yield eqn.params["precision"]
        for param in eqn.params.values():
            for sub in param if isinstance(param, (list, tuple)) else [param]:
                inner = getattr(sub, "jaxpr", sub)
                if hasattr(inner, "eqns"):
                    yield from _dot_precisions(inner)


class Int32CumsumHighestPrecisionTest(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.x = jnp.asarray(
            rng.integers(-(2**31), 2**31, size=3000, dtype=np.dtype(np.int64)).astype(
                np.int32
            )
        )

    def test_kernel_dots_ignore_global_precision(self) -> None:
        with jax.default_matmul_precision("highest"):
            jaxpr = jax.make_jaxpr(_tpu_int32_cumsum)(self.x).jaxpr
        precisions = list(_dot_precisions(jaxpr))
        self.assertEqual(len(precisions), 4)
        for precision in precisions:
            self.assertEqual(
                precision, (jax.lax.Precision.DEFAULT, jax.lax.Precision.DEFAULT)
            )

    def test_matches_cumsum_under_highest(self) -> None:
        with jax.default_matmul_precision("highest"), pltpu.force_tpu_interpret_mode():
            got = _tpu_int32_cumsum(self.x)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(jnp.cumsum(self.x)))


if __name__ == "__main__":
    unittest.main()
