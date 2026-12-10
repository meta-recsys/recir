# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The host-side id layout of the SparseCore lookup (no SparseCores needed)."""

import unittest

import torch
from recir.examples.dlrmv3.torchtpu import sparsecore

_TABLES = {"track": ["track_id", "item_track_id"], "user": ["user_id"]}


class SpreadTailTest(unittest.TestCase):
    def test_tail_counts_up_modulo_the_table(self) -> None:
        ids = torch.tensor([7, 8, 0, 0, 0, 0])

        out = sparsecore.spread_tail(ids, 4, num_embeddings=3)

        self.assertEqual(out.tolist(), [7, 8, 0, 1, 2, 0])
        self.assertEqual(ids.tolist(), [7, 8, 0, 0, 0, 0])

    def test_no_tail_keeps_the_ids(self) -> None:
        ids = torch.tensor([7, 8])

        self.assertIs(sparsecore.spread_tail(ids, 0, num_embeddings=3), ids)


class MergeTableIdsTest(unittest.TestCase):
    def test_one_key_per_table_in_feature_order(self) -> None:
        features = {
            "track_id": torch.tensor([5, 6, 7]),
            "item_track_id": torch.tensor([8, 9]),
            "user_id": torch.tensor([1, 2]),
        }

        kjt = sparsecore.merge_table_ids(_TABLES, features, rows=2)

        self.assertEqual(kjt.keys(), ["track", "user"])
        self.assertEqual(kjt["track"].values().tolist(), [5, 6, 7, 8, 9])
        self.assertEqual(kjt["user"].values().tolist(), [1, 2])
        self.assertEqual(kjt["track"].lengths().tolist(), [5, 0])


class SparseCoreTablesPreprocessTest(unittest.TestCase):
    def test_spreads_dummy_ids_of_table_features_only(self) -> None:
        tables = object.__new__(sparsecore.SparseCoreTables)
        tables.table_features = _TABLES
        tables.feature_rows = {"track_id": 10, "item_track_id": 10, "user_id": 4}
        tables.rows = 2
        tables.preprocessor = lambda kjt: kjt
        features = {
            "track_id": torch.tensor([5, 6, 0, 0]),
            "item_track_id": torch.tensor([8, 0]),
            "user_id": torch.tensor([1, 0]),
            "action_timestamp": torch.tensor([3, 4, 0, 0]),
        }

        kjt = tables.preprocess(
            features,
            {"track_id": 2, "item_track_id": 1, "user_id": 1, "action_timestamp": 2},
        )

        self.assertEqual(kjt["track"].values().tolist(), [5, 6, 0, 1, 8, 0])
        self.assertEqual(kjt["user"].values().tolist(), [1, 0])


class SplitTableActivationsTest(unittest.TestCase):
    def test_rows_go_back_to_their_features(self) -> None:
        activations = {
            "track": torch.arange(10.0).view(5, 2),
            "user": torch.arange(4.0).view(2, 2),
        }
        lengths = {
            "track_id": torch.tensor([3]),
            "item_track_id": torch.tensor([2]),
            "user_id": torch.tensor([1, 1]),
        }

        out = sparsecore.split_table_activations(
            _TABLES,
            activations,
            {"track_id": 3, "item_track_id": 2, "user_id": 2},
            lengths,
        )

        torch.testing.assert_close(out["track_id"].embedding, activations["track"][:3])
        torch.testing.assert_close(
            out["item_track_id"].embedding, activations["track"][3:]
        )
        torch.testing.assert_close(out["user_id"].embedding, activations["user"])
        self.assertIs(out["item_track_id"].lengths, lengths["item_track_id"])
