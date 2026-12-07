# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""TBE group behavior that needs CUDA: FBGEMM resets rows only there."""

import unittest
from collections.abc import Callable
from functools import partial
from unittest.mock import patch

import torch
from recir.embedding.tbe.local import LocalTBEGroup, LocalTBETable

_ROWS = 16
_DIM = 8
_INIT = partial(torch.nn.init.uniform_, a=-1.0, b=1.0)


def _init_in_place(rows: torch.Tensor) -> None:
    """An ``init_fn`` that returns nothing."""
    _INIT(rows)


@unittest.skipIf(not torch.cuda.is_available(), "TBE row resets need CUDA")
class ResetRowsTest(unittest.TestCase):
    def test_resets_rows_of_one_table(self) -> None:
        for name, feature_table_map, init_fn in (
            ("table_order", (0, 1), _INIT),
            # FBGEMM finds a table's rows and optimizer state by feature.
            ("features_reversed", (1, 0), _INIT),
            ("init_fn_returns_none", (0, 1), _init_in_place),
        ):
            with self.subTest(name):
                self._check_reset(feature_table_map, init_fn)

    def _check_reset(
        self,
        feature_table_map: tuple[int, ...],
        init_fn: Callable[[torch.Tensor], torch.Tensor | None],
    ) -> None:
        device = torch.device("cuda")
        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled", return_value=False
        ):
            group = LocalTBEGroup(
                tables=(
                    LocalTBETable("table_0", _ROWS, _DIM),
                    LocalTBETable("table_1", _ROWS, _DIM, init_fn=init_fn),
                ),
                feature_table_map=feature_table_map,
                device=device,
                weight_dtype=torch.float32,
                learning_rate=0.1,
                eps=1.0e-8,
                stochastic_rounding=False,
            )
        initial = torch.arange(_ROWS * _DIM, dtype=torch.float32).reshape(_ROWS, _DIM)
        group.load_table_weights(
            (initial / initial.numel(), -initial / initial.numel())
        )
        # Trains row 3 of table_0 and rows 2 and 7 of table_1.
        trained = ([3], [2, 7, 7])
        ids = [trained[table] for table in feature_table_map]
        group.forward_flat(
            torch.tensor(ids[0] + ids[1], device=device),
            torch.tensor([0, len(ids[0]), len(ids[0]) + len(ids[1])], device=device),
        ).sum().backward()
        weights = [weight.clone() for weight in group.split_embedding_weights()]
        sums = [states[0].clone() for states in group.split_optimizer_states()]
        # Row 2 of table_1 has trained, and row 11 has not.
        rows = torch.tensor([2, 11], device=device)
        self.assertGreater(float(sums[1][2]), 0.0)

        torch.manual_seed(0)
        group._reset_rows_impl(1, rows)
        torch.manual_seed(0)
        weights[1][rows] = _INIT(torch.empty(2, _DIM, device=device))
        sums[1][rows] = 0

        for actual, expected in zip(group.split_embedding_weights(), weights):
            torch.testing.assert_close(actual, expected)
        for states, expected in zip(group.split_optimizer_states(), sums):
            torch.testing.assert_close(states[0], expected)
