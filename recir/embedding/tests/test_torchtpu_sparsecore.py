# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from typing import Any, List
from unittest.mock import MagicMock

import torch
import torch.nn as nn
from recir.embedding.torchtpu_sparsecore import (
    TorchTPUSparseCoreBackedEC,
    _resolve_optimizer_type,
)
from recir.examples.dlrmv3.common.data import TokenBudgetBatch
from recir.examples.dlrmv3.torchtpu.sparsecore_train import _sc_kjt_for_batch
from torchrec.distributed.embedding_types import OptimType
from torchrec.optim.rowwise_adagrad import RowWiseAdagrad
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


class TorchTPUSparseCoreTorchRecTest(unittest.TestCase):
    def test_optimizer_mapping_uses_rowwise_adagrad(self) -> None:
        self.assertIs(
            _resolve_optimizer_type(OptimType.ROWWISE_ADAGRAD), RowWiseAdagrad
        )
        self.assertIs(
            _resolve_optimizer_type(OptimType.ADAGRAD), torch.optim.Adagrad
        )
        self.assertIs(_resolve_optimizer_type(OptimType.ADAM), torch.optim.Adam)
        self.assertIs(_resolve_optimizer_type(OptimType.SGD), torch.optim.SGD)
        with self.assertRaises(NotImplementedError):
            _resolve_optimizer_type(OptimType.LAMB)
        with self.assertRaises(NotImplementedError):
            _resolve_optimizer_type(OptimType.PARTIAL_ROWWISE_ADAM)

    def test_update_preprocessing_parameters_calibrates_multiple_batches(
        self,
    ) -> None:
        fake_sc = nn.Module()
        fake_sc.stacked_configs = []  # type: ignore[assignment]
        fake_sc.learning_rates = {}  # type: ignore[assignment]

        preprocessor = MagicMock()
        preprocessor._allow_id_dropping = True
        backed = TorchTPUSparseCoreBackedEC(
            fake_sc,
            preprocessor=preprocessor,
            rows=4,
            feature_totals={"f0": 8},
            embedding_lr=0.05,
            device=torch.device("cpu"),
        )
        b0, b1 = MagicMock(), MagicMock()
        backed.update_preprocessing_parameters([b0, b1])
        self.assertEqual(preprocessor.call_count, 2)
        preprocessor.sync_online_fdo.assert_called_once_with()
        self.assertFalse(preprocessor._allow_id_dropping)
        preprocessor._rebuild_backend.assert_called_once()
        with self.assertRaisesRegex(ValueError, "at least one batch"):
            backed.update_preprocessing_parameters([])

    def test_sc_kjt_for_batch_excludes_trailing_dummy_rows(self) -> None:
        captured: List[Any] = []

        class _FakeLayout:
            def rows(self, real_rows: int) -> int:
                return real_rows + 2

        class _FakeModule:
            layout = _FakeLayout()
            _real_rows = 2

            def _kjts(
                self,
                uih_seq: torch.Tensor,
                uih_lengths: torch.Tensor,
                ctx: torch.Tensor,
                cand: torch.Tensor,
            ) -> Any:
                captured.append((uih_seq, uih_lengths, ctx, cand))
                uih = KeyedJaggedTensor.from_lengths_sync(
                    keys=["u"], values=uih_seq, lengths=uih_lengths
                )
                c = KeyedJaggedTensor.from_lengths_sync(
                    keys=["c"],
                    values=cand.reshape(-1),
                    lengths=torch.ones(cand.shape[0], dtype=torch.int64),
                )
                return uih, c

        batch = TokenBudgetBatch(
            uih_seq=torch.tensor([11, 12, 13, 0, 0]),
            uih_lengths=torch.tensor([2, 1, 1, 1]),
            ctx=torch.tensor([[1], [2], [0], [0]]),
            cand=torch.tensor([[21], [22], [0], [0]]),
            cand_weight=torch.tensor([[1.0], [1.0], [0.0], [0.0]]),
        )
        kjt = _sc_kjt_for_batch(batch, _FakeModule())  # type: ignore[arg-type]
        self.assertEqual(len(captured), 1)
        uih_seq, uih_lens, ctx, cand = captured[0]
        torch.testing.assert_close(uih_seq, torch.tensor([11, 12, 13]))
        torch.testing.assert_close(uih_lens, torch.tensor([2, 1]))
        torch.testing.assert_close(ctx, torch.tensor([[1], [2]]))
        torch.testing.assert_close(cand, torch.tensor([[21], [22]]))
        self.assertEqual(kjt.stride(), 2)

        unpadded = _FakeModule()
        unpadded._real_rows = None  # type: ignore[assignment]
        kjt_full = _sc_kjt_for_batch(batch, unpadded)  # type: ignore[arg-type]
        self.assertEqual(kjt_full.stride(), 4)


if __name__ == "__main__":
    unittest.main()
