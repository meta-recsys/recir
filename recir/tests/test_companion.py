# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""A backward dispatch's companion, compiled into the program that feeds it, on
CPU."""

import unittest
from typing import Any, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from recir.lowering import companion as companion_lib
from recir.lowering.companion import Companion
from recir.lowering.xla_lower import _compile_with_companion


def _companion(results: List[Any]) -> Companion:
    # Scales each table by the sum of the gradients it is handed.
    return Companion(
        key="test",
        fn=lambda grads, tables, scale: {
            k: v * scale * sum(g.sum() for g in grads) for k, v in tables.items()
        },
        args=({"a": jnp.arange(4.0), "b": jnp.ones(3)}, np.float32(2.0)),
        donate=(0,),
        out_shardings=None,
        on_result=results.append,
    )


class CompanionTest(unittest.TestCase):
    def test_providers_answer_for_their_dispatch(self) -> None:
        asked: List[Tuple[int, ...]] = []

        def provider(grad_indices: Tuple[int, ...]) -> Companion:
            asked.append(grad_indices)
            return _companion([])

        companion_lib.register(7, provider)

        self.assertIsNotNone(companion_lib.provide(7, (0, 2)))
        self.assertIsNone(companion_lib.provide(8, (0,)))
        self.assertEqual(asked, [(0, 2)])

    def test_donated_leaves_follow_the_args_leaves(self) -> None:
        companion = _companion([])
        self.assertEqual(companion.donated_leaves(), (0, 1))
        self.assertEqual(companion.donated_leaves(offset=3), (3, 4))
        self.assertIsNone(companion.in_shardings()[-1])

    def test_compiled_with_a_subgraph_it_reads_the_subgraph_outputs(self) -> None:
        companion = _companion([])
        x = jnp.arange(6.0).reshape(2, 3)
        compiled = _compile_with_companion(
            lambda a: (a + 1, a * 0 + 0.5),
            (x,),
            [None],
            (None, None),
            (),
            companion,
            (1,),
        )

        out, companion_out = compiled(x, *jax.tree.leaves(companion.args))

        np.testing.assert_array_equal(np.asarray(out[0]), np.asarray(x + 1))
        # The companion saw output 1: six halves, summing to 3.
        np.testing.assert_array_equal(
            np.asarray(companion_out["a"]), np.arange(4.0) * 2 * 3
        )
        np.testing.assert_array_equal(np.asarray(companion_out["b"]), np.ones(3) * 6)
