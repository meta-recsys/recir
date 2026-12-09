# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Host-memory SparseCore tables (RECIR_UVM=window) against the same tables in HBM,
on one TPU host: identical activations at every step, with rows evicted from the
windows and filled again, and identical checkpoints, which either kind loads.
Needs a TPU with SparseCores and JAX TPU Embedding (the TPU runtime image): skips
elsewhere."""

import importlib.util
import os
import unittest
from typing import Any, Dict, List, Optional, Set, Tuple
from unittest.mock import patch

import jax
import numpy as np
from jax.sharding import Mesh
from recir.embedding.sparsecore_rowwise import SparseCoreRowwiseTables, SparseCoreTable

_ROWS = 1 << 21
_SIZES = {"fa": 4096, "fb": 1024, "fu": 256}
_STEPS = 12


def _has_sparsecore_and_jte() -> bool:
    return (
        jax.default_backend() == "tpu"
        and importlib.util.find_spec("jax_tpu_embedding") is not None
    )


@unittest.skipUnless(_has_sparsecore_and_jte(), "needs a TPU and jax_tpu_embedding")
class WindowTablesTest(unittest.TestCase):
    def setUp(self) -> None:
        env = patch.dict(
            os.environ,
            {
                "RECIR_SPARSECORE_SUB_TABLE_ROWS": str(_ROWS // 2),
                "RECIR_SPARSECORE_EXCHANGE_CAP_SCALE": "0.5",
                # 4096 rows per shard: most rows leave the window and come back.
                "RECIR_UVM_WINDOW_ROWS": "4096",
                "RECIR_UVM_TABLES": "post",
                "RECIR_SPARSECORE_FP16_INIT_EXACT": "1",
                "RECIR_UVM_NEXT_TIMEOUT": "60",
            },
        )
        env.start()
        self.addCleanup(env.stop)
        self.mesh = Mesh(np.array(jax.devices()), ("x",))
        rng = np.random.default_rng(0)
        hot = rng.integers(0, _ROWS, size=_ROWS // 64)
        world = self.mesh.size

        def ids() -> Dict[str, np.ndarray]:
            out = {"fu": rng.integers(0, 65536, size=world * _SIZES["fu"])}
            for f in ("fa", "fb"):
                n = world * _SIZES[f]
                # Half from a hot set, so that rows recur across steps.
                out[f] = np.where(
                    rng.random(n) < 0.5,
                    hot[rng.integers(0, hot.size, size=n)],
                    rng.integers(0, _ROWS, size=n),
                )
            return {f: out[f].astype(np.int64) for f in _SIZES}

        self.steps = [ids() for _ in range(_STEPS)]

    def tables(self, window: bool) -> SparseCoreRowwiseTables:
        specs = [
            SparseCoreTable("post", _ROWS, 256, ("fa", "fb"), 0.05, fp16=True),
            SparseCoreTable("user", 65536, 256, ("fu",), 0.05, fp16=True),
        ]
        with patch.dict(os.environ, {"RECIR_UVM": "window" if window else ""}):
            tables = SparseCoreRowwiseTables(
                specs,
                self.mesh,
                "x",
                eps=1e-8,
                lr=lambda: 0.01,
                max_ids_per_partition=12288,
                max_unique_ids_per_partition=12288,
            )
            tables.initialize({f: n * self.mesh.size for f, n in _SIZES.items()}, {})
        return tables

    def run_steps(
        self,
        tables: SparseCoreRowwiseTables,
        first: int,
        last: int,
        ahead: int,
        stale: bool = False,
        end: Optional[int] = None,
        fetched: Optional[Set[int]] = None,
    ) -> List[List[np.ndarray]]:
        """The activations of steps ``[first, last)`` (from 0), prefetching
        ``ahead`` steps like the producer, which numbers them from 1 and has no
        data from step ``end`` (default ``last``) on. ``fetched``: the steps
        already prefetched. With ``stale``, each lookup's ids are prefetched again
        after it, as a stale entry."""
        end = last if end is None else end
        fetched = set() if fetched is None else fetched
        grad = jax.jit(lambda x: x * 0.5 + 0.01)
        tables.end_prefetch(end + 1)
        out = []
        for k in range(first, last):
            for j in range(k + 1, min(end, k + 1 + ahead)):
                if j not in fetched:
                    fetched.add(j)
                    tables.prefetch(self.steps[j], step=j + 1)
            acts = tables.lookup(self.steps[k])
            if stale:
                tables.prefetch({f: v.copy() for f, v in self.steps[k].items()}, k + 1)
            out.append([np.asarray(a) for a in acts])
            for i, a in enumerate(acts):
                tables.backward(grad(a), i)
        jax.block_until_ready(tables.ev_w)
        return out

    def assert_same(self, got: Any, want: Any) -> None:
        for k, (g, w) in enumerate(zip(got, want)):
            for x, y in zip(g, w):
                np.testing.assert_array_equal(x, y, err_msg=f"step {k + 1}")

    def check(self, ahead: int, stale: bool = False) -> None:
        with patch.dict(os.environ, {"RECIR_UVM_AHEAD": str(ahead)}):
            want = self.run_steps(self.tables(window=False), 0, _STEPS, ahead)
            got = self.run_steps(self.tables(window=True), 0, _STEPS, ahead, stale)
        self.assert_same(got, want)

    def test_windows_planned_one_step_ahead(self) -> None:
        self.check(ahead=1)

    def test_windows_planned_two_steps_ahead(self) -> None:
        self.check(ahead=2)

    def test_stale_prefetches_do_not_change_the_plans(self) -> None:
        self.check(ahead=2, stale=True)

    def export(
        self, tables: SparseCoreRowwiseTables
    ) -> Tuple[Dict[Tuple[str, str], np.ndarray], int]:
        """What a checkpoint holds: every table's weights and momentum, as
        `export_table` gives them, and the FP16 rounding counter."""
        values = {
            (t, part): tables.export_table(t, part).copy()
            for t in ("post", "user")
            for part in ("weights", "momentum")
        }
        return values, tables.rounding_counter

    def load(
        self,
        tables: SparseCoreRowwiseTables,
        checkpoint: Tuple[Dict[Tuple[str, str], np.ndarray], int],
    ) -> None:
        values, counter = checkpoint
        for (t, part), v in values.items():
            tables.import_table(t, part, v)
        tables.rounding_counter = counter

    def assert_same_checkpoint(self, got: Any, want: Any) -> None:
        self.assertEqual(want[1], got[1])
        for key, v in want[0].items():
            np.testing.assert_array_equal(got[0][key], v, err_msg=str(key))

    def test_window_tables_save_what_hbm_tables_save(self) -> None:
        half = _STEPS // 2
        with patch.dict(os.environ, {"RECIR_UVM_AHEAD": "2"}):
            hbm, window = self.tables(window=False), self.tables(window=True)
            seen_hbm: Set[int] = set()
            seen_window: Set[int] = set()
            self.run_steps(hbm, 0, half, 2, end=_STEPS, fetched=seen_hbm)
            self.run_steps(window, 0, half, 2, end=_STEPS, fetched=seen_window)

            # The plan of the next step is made, not installed.
            self.assert_same_checkpoint(self.export(window), self.export(hbm))
            want = self.run_steps(hbm, half, _STEPS, 2, fetched=seen_hbm)
            got = self.run_steps(window, half, _STEPS, 2, fetched=seen_window)

        self.assert_same(got, want)
        self.assert_same_checkpoint(self.export(window), self.export(hbm))

    def test_checkpoints_load_across_window_and_hbm_tables(self) -> None:
        half = _STEPS // 2
        with patch.dict(os.environ, {"RECIR_UVM_AHEAD": "2"}):
            hbm, window = self.tables(window=False), self.tables(window=True)
            seen: Set[int] = set()
            self.run_steps(hbm, 0, half, 2, end=_STEPS, fetched=seen)
            self.run_steps(window, 0, half, 2, end=_STEPS)
            from_hbm, from_window = self.export(hbm), self.export(window)
            want = self.run_steps(hbm, half, _STEPS, 2, fetched=seen)
            del hbm, window

            loaded = self.tables(window=True)
            self.load(loaded, from_hbm)
            got_window = self.run_steps(loaded, half, _STEPS, 2)
            del loaded
            loaded = self.tables(window=False)
            self.load(loaded, from_window)
            got_hbm = self.run_steps(loaded, half, _STEPS, 2)

        self.assert_same(got_window, want)
        self.assert_same(got_hbm, want)
