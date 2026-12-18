# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import os
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from recir.examples.dlrmv3.common.preprocess_yambda import convert

# (uid, timestamp, item_id, is_organic, played_ratio_pct, track_length_seconds, event_type)
EVENTS = [
    (100, 10, 5, 1, 100, 200, "listen"),
    (100, 20, 7, 0, 30, 100, "listen"),
    (100, 25, 5, 0, None, None, "like"),
    (100, 30, 5, 0, 60, 100, "listen"),
    (100, 5000, 7, 0, None, None, "dislike"),
    (100, 5001, 9, 0, None, None, "like"),
    (300, 40, 9, 0, 0, 50, "listen"),
    (300, 40, 9, 0, None, None, "like"),
    (300, 26_000_000, 7, 0, 100, 10, "listen"),
    (300, 26_000_000, 7, 0, None, None, "dislike"),
]


class PreprocessYambdaTest(unittest.TestCase):
    def test_convert(self) -> None:
        # 1-3 rows per chunk split users across reads; 1000 reads it all at once.
        for chunk_rows in (1, 2, 3, 1000):
            with self.subTest(chunk_rows=chunk_rows):
                self._check_convert(chunk_rows)

    def _check_convert(self, chunk_rows: int) -> None:
        cols = list(zip(*EVENTS))
        table = pa.table(
            {
                "uid": pa.array(cols[0], pa.uint32()),
                "timestamp": pa.array(cols[1], pa.uint32()),
                "item_id": pa.array(cols[2], pa.uint32()),
                "is_organic": pa.array(cols[3], pa.uint8()),
                "played_ratio_pct": pa.array(cols[4], pa.uint16()),
                "track_length_seconds": pa.array(cols[5], pa.uint32()),
                "event_type": pa.array(cols[6]).dictionary_encode(),
            }
        )
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "multi_event.parquet")
            pq.write_table(table, path)
            out = os.path.join(d, "out")
            meta = convert(path, out, chunk_rows)
            self.assertEqual(
                sorted(os.listdir(out)),
                sorted(
                    f"{n}.npy"
                    for n in (
                        "item_vocab",
                        "item_id",
                        "timestamp",
                        "action",
                        "watch_time",
                        "user_offsets",
                        "user_ids",
                    )
                ),
            )

            def load(name: str) -> list[int]:
                return np.load(os.path.join(out, f"{name}.npy")).tolist()

            self.assertEqual(
                np.load(os.path.join(out, "item_id.npy")).dtype, np.dtype(np.int32)
            )

            self.assertEqual(load("item_vocab"), [5, 7, 9])
            self.assertEqual(load("item_id"), [1, 2, 1, 3, 2])
            self.assertEqual(load("timestamp"), [10, 20, 30, 40, 26_000_000])
            self.assertEqual(load("action"), [11, 0, 1, 2, 5])
            self.assertEqual(load("watch_time"), [200, 30, 60, 0, 10])
            self.assertEqual(load("user_offsets"), [0, 3, 5])
            self.assertEqual(load("user_ids"), [100, 300])

        self.assertEqual(meta["num_users"], 2)
        self.assertEqual(meta["num_items"], 3)
        self.assertEqual(
            meta["stats"],
            {
                "listens": 5,
                "like_events": 3,
                "like_attached": 2,
                "dislike_events": 2,
                "dislike_attached": 1,
                "train_listens": 4,
                "test_listens": 1,
            },
        )

    def test_chunked_matches_whole_file(self) -> None:
        rng = np.random.default_rng(0)
        n = 5000
        uid = np.sort(rng.integers(0, 60, n)).astype(np.uint32)
        ts = np.empty(n, np.uint32)
        for u in np.unique(uid):
            rows = uid == u
            ts[rows] = np.sort(rng.integers(0, 26_000_000, rows.sum()))
        kinds = rng.choice(["listen", "like", "dislike"], n, p=[0.8, 0.1, 0.1])
        table = pa.table(
            {
                "uid": uid,
                "timestamp": ts,
                "item_id": rng.integers(0, 40, n).astype(np.uint32),
                "is_organic": rng.integers(0, 2, n).astype(np.uint8),
                "played_ratio_pct": rng.integers(0, 101, n).astype(np.uint16),
                "track_length_seconds": rng.integers(1, 400, n).astype(np.uint32),
                "event_type": pa.array(kinds).dictionary_encode(),
            }
        )
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "multi_event.parquet")
            pq.write_table(table, path, row_group_size=700)
            whole = os.path.join(d, "whole")
            chunked = os.path.join(d, "chunked")
            meta_whole = convert(path, whole, chunk_rows=n)
            meta_chunked = convert(path, chunked, chunk_rows=97)
            self.assertEqual(meta_whole, meta_chunked)
            for name in sorted(os.listdir(whole)):
                np.testing.assert_array_equal(
                    np.load(os.path.join(whole, name)),
                    np.load(os.path.join(chunked, name)),
                    err_msg=name,
                )
