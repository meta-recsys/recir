# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
from recir.examples.dlrmv3.common.config import OptimizerConfig
from torchrec.distributed.embedding_types import OptimType
from torchrec.modules.embedding_configs import EmbeddingConfig
from torchrec.modules.embedding_modules import EmbeddingCollection
from torchrec.optim.rowwise_adagrad import RowWiseAdagrad

# torchrec.experimental.torch_tpu has no Buck targets for its datasets/ and
# fused modules, so the backend is importable only where torchrec is pip-installed.
_TORCH_TPU_IMPORT_ERROR: ModuleNotFoundError | None = None
try:
    from recir.embedding import torchtpu_sparsecore
    from recir.embedding.torchtpu_sparsecore import (
        _resolve_optimizer_type,
        install_sparsecore_embeddings,
        TorchTPUSparseCoreBackedEC,
    )
except ModuleNotFoundError as e:
    if not (e.name or "").startswith("torchrec.experimental.torch_tpu"):
        raise
    _TORCH_TPU_IMPORT_ERROR = e


@unittest.skipIf(
    _TORCH_TPU_IMPORT_ERROR is not None,
    f"torchrec.experimental.torch_tpu unavailable: {_TORCH_TPU_IMPORT_ERROR}",
)
class TorchTPUSparseCoreTorchRecTest(unittest.TestCase):
    def test_optimizer_mapping_uses_rowwise_adagrad(self) -> None:
        self.assertIs(
            _resolve_optimizer_type(OptimType.ROWWISE_ADAGRAD), RowWiseAdagrad
        )
        self.assertIs(_resolve_optimizer_type(OptimType.ADAGRAD), torch.optim.Adagrad)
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
        fake_sc.register_buffer(
            "learning_rate", torch.tensor(0.05, dtype=torch.float32)
        )

        preprocessor = MagicMock()
        preprocessor._allow_id_dropping = True
        backed = TorchTPUSparseCoreBackedEC(
            fake_sc,
            preprocessor=preprocessor,
            rows=4,
            feature_totals={"f0": 8},
        )
        self.assertIs(backed.lr_buffer, fake_sc.learning_rate)
        b0, b1 = MagicMock(), MagicMock()
        backed.update_preprocessing_parameters([b0, b1])
        self.assertEqual(preprocessor.call_count, 2)
        preprocessor.sync_online_fdo.assert_called_once_with(
            device=fake_sc.learning_rate.device
        )
        self.assertFalse(preprocessor._allow_id_dropping)
        preprocessor._rebuild_backend.assert_called_once()
        with self.assertRaisesRegex(ValueError, "at least one batch"):
            backed.update_preprocessing_parameters([])

    def test_install_passes_per_feature_max_seq_len_and_wrap_dtensor_false(
        self,
    ) -> None:
        rows = 4
        tables = [
            EmbeddingConfig(
                name="track_id",
                embedding_dim=8,
                num_embeddings=16,
                feature_names=["uih_track_id", "item_track_id"],
            ),
            EmbeddingConfig(
                name="user_id",
                embedding_dim=8,
                num_embeddings=16,
                feature_names=["user_id"],
            ),
        ]
        owner = nn.Module()
        owner.add_module(
            "collection",
            EmbeddingCollection(tables=tables, device=torch.device("meta")),
        )
        fake_sc = nn.Module()
        fake_sc.stacked_configs = []  # type: ignore[assignment]
        fake_sc.register_buffer(
            "learning_rate", torch.tensor(0.05, dtype=torch.float32)
        )
        sparse_cfg = OptimizerConfig(
            optim_type=OptimType.ROWWISE_ADAGRAD,
            lr=0.05,
        )
        with (
            patch.object(
                torchtpu_sparsecore,
                "SparseCoreFusedEmbeddingCollection",
                return_value=fake_sc,
            ) as sc_ec_cls,
            patch.object(
                torchtpu_sparsecore,
                "SparseCoreInputPreprocessor",
                return_value=MagicMock(),
            ) as preproc_cls,
        ):
            backed = install_sparsecore_embeddings(
                owner,
                "collection",
                tables,
                sparse_cfg,
                rows=rows,
                feature_totals={
                    "uih_track_id": 768 * rows,
                    "item_track_id": 10 * rows,
                    "user_id": 5,
                },
                world_size=2,
                device=torch.device("cpu"),
                num_sc_per_device=2,
            )

        sc_tables = sc_ec_cls.call_args.kwargs["tables"]
        self.assertEqual(
            sc_tables[0].max_seq_len,
            {"uih_track_id": 768, "item_track_id": 10},
        )
        self.assertEqual(sc_tables[1].max_seq_len, {"user_id": 2})
        self.assertIs(sc_ec_cls.call_args.kwargs["optimizer_type"], RowWiseAdagrad)
        self.assertFalse(sc_ec_cls.call_args.kwargs["wrap_dtensor"])
        self.assertIs(preproc_cls.call_args.kwargs["tables"], sc_tables)
        self.assertIs(backed.lr_buffer, fake_sc.learning_rate)


if __name__ == "__main__":
    unittest.main()
