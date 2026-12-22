# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Host-side input preparation of the SparseCore tables: the lookup's COO input and
per-position slots, and the backward's exchange layout."""

import collections
import os
import re
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import unittest
import unittest.mock
from types import SimpleNamespace
from typing import Any, cast, Dict, List, NamedTuple, Tuple
from unittest import mock
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.pallas import tpu as pltpu
from jax.interpreters import mlir
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from recir.embedding import sparsecore_rowwise
from recir.embedding.sparsecore_custom_call import _sc_fwd_p
from recir.embedding.sparsecore_rowwise import (
    _bag_index,
    _coo_inputs,
    _device_inputs,
    _exchange_jobs,
    _exchange_layout,
    _ExchangeInputs,
    _fan_out,
    _GATHER_BLOCK,
    _HostInputs,
    _owner_sizes,
    _pool_rows,
    _request_ids,
    _round_up,
    _SEGMENT_ROWS,
    _send_to_owners,
    _sort_by_slot,
    _sort_pair,
    _split_table,
    _stack_rows,
    _SUB_TABLE_MAX_ROWS,
    _SubTable,
    _summable_stacks,
    _take_rows,
    _unique_activations,
    _unique_inverse,
    SparseCoreRowwiseTables,
    SparseCoreTable,
    uvm_ahead,
    uvm_rows,
    uvm_window_stacks,
)
from recir.embedding.uvm_server import Staged, WindowConfig

_NUM_SC = 2
_WORLD = 4
# (shard_size, rotation, row offset): 8 shards of 125 rows, so 250 rows per device.
_LAYOUT = (125, 3, 0)


def _phys(ids: np.ndarray) -> np.ndarray:
    shard_size, rotation, offset = _LAYOUT
    shards = _WORLD * _NUM_SC
    return ((ids % shards + rotation) % shards) * shard_size + ids // shards + offset


class DeviceInputsTest(unittest.TestCase):
    def test_coo_and_slots_rebuild_every_position(self) -> None:
        rng = np.random.default_rng(0)
        ids = rng.integers(0, 600, size=(2, 37))
        ids[:, ::3] = 499  # a hot id
        padded = 38
        subs = [_SubTable("t@0", "t", 0, 300), _SubTable("t@1", "t", 300, 300)]
        slots = np.empty(ids.shape, np.int32)

        for d in range(2):
            coo, sorted_uniq, inv = _device_inputs(
                ids[d], d, padded, _NUM_SC, subs, slots
            )

            rebuilt = np.full(2 * padded, -1)
            for (samples, values, order), sub in zip(coo, subs):
                self.assertTrue(np.all(np.diff(samples) > 0))
                self.assertTrue(np.all(rebuilt[samples] == -1))
                rebuilt[samples] = values + sub.start
                np.testing.assert_array_equal(sorted_uniq[order], values + sub.start)
            self.assertTrue(np.array_equal(rebuilt[d * padded + slots[d]], ids[d]))
            self.assertTrue(np.array_equal(sorted_uniq[inv], ids[d]))
            per_sc = np.bincount(
                (np.flatnonzero(rebuilt >= 0) - d * padded) // (padded // _NUM_SC),
                minlength=_NUM_SC,
            )
            self.assertLessEqual(per_sc.max() - per_sc.min(), 1)
            self.assertEqual(np.unique(ids[d]).size, per_sc.sum())


class PooledBagsTest(unittest.TestCase):
    """A pooled feature's per-position bags and the bag sums of its rows, with
    their backward."""

    def test_bag_index_from_each_devices_bag_lengths(self) -> None:
        # Device 0: bags of 2, 0 and 1 ids, its last position in no bag (3);
        # device 1: bags of 2, 1 and 1 ids.
        np.testing.assert_array_equal(
            _bag_index(np.array([2, 0, 1, 2, 1, 1]), local=2, positions=4),
            [0, 0, 2, 3, 0, 0, 1, 2],
        )

    def test_bags_holding_more_ids_than_positions_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "more than its 4 positions"):
            _bag_index(np.array([2, 0, 1, 3, 1, 1]), local=2, positions=4)

    def test_pool_sums_weighted_rows_and_fan_out_is_its_backward(self) -> None:
        rng = np.random.default_rng(0)
        rows = rng.standard_normal((7, 16)).astype(np.float32)
        # The last position belongs to no bag.
        bag = np.array([0, 0, 1, 1, 1, 3, 4], np.int32)
        weight = rng.random(7).astype(np.float32)
        grad = rng.standard_normal((4, 16)).astype(np.float32)
        for w in (None, weight):
            with self.subTest(weighted=w is not None):
                scaled = rows if w is None else rows * w[:, None]
                want = np.zeros((5, 16), np.float32)
                np.add.at(want, bag, scaled)

                pooled, vjp = jax.vjp(
                    lambda r, w=w: _pool_rows(r, jnp.asarray(bag), w, 4), rows
                )

                np.testing.assert_allclose(pooled, want[:4], rtol=1e-6)
                np.testing.assert_allclose(
                    _fan_out(jnp.asarray(grad), jnp.asarray(bag), w),
                    vjp(jnp.asarray(grad))[0],
                    rtol=1e-6,
                )


class UniqueInverseTest(unittest.TestCase):
    def test_matches_np_unique(self) -> None:
        rng = np.random.default_rng(0)
        cases = [
            rng.integers(0, 3_000_000_000, size=5000),
            rng.integers(0, 50, size=5000).astype(np.int32),
            np.array([7], np.int64),
            np.zeros(0, np.int64),
            # Outside what the packed sort handles: falls back to np.unique.
            np.array([-3, 5, -3]),
            np.array([2**62, 1, 2**62]),
        ]
        for values in cases:
            want_values, want_inverse = np.unique(values, return_inverse=True)
            got_values, got_inverse = _unique_inverse(values)
            self.assertEqual(got_values.dtype, want_values.dtype)
            self.assertTrue(np.array_equal(got_values, want_values))
            self.assertTrue(np.array_equal(got_inverse, want_inverse.reshape(-1)))


class TakeRowsTest(unittest.TestCase):
    def test_matches_indexing_for_any_count(self) -> None:
        rng = np.random.default_rng(0)
        table = jnp.asarray(rng.standard_normal((50, 3)).astype(np.float32))
        for n in (1, 7, 8, 13, 16):
            index = jnp.asarray(rng.integers(0, 50, size=n).astype(np.int32))
            got = jax.jit(_take_rows)(table, index)
            self.assertEqual(got.shape, (n, 3))
            self.assertTrue(np.array_equal(got, np.asarray(table)[np.asarray(index)]))


class StackRowsTest(unittest.TestCase):
    def test_parts_start_on_whole_tiles(self) -> None:
        parts = [jnp.full((n, 2), k + 1.0) for k, n in enumerate((5, 16, 3))]
        got = np.asarray(jax.jit(_stack_rows, static_argnums=1)(parts, -1.0))
        self.assertEqual(got.shape, (_GATHER_BLOCK, 2))
        expected = np.full((_GATHER_BLOCK, 2), -1.0)
        expected[0:5], expected[8:24], expected[24:27] = 1.0, 2.0, 3.0
        self.assertTrue(np.array_equal(got, expected))


class SortPairTest(unittest.TestCase):
    """Each stack's valid entries must come out as the stack sorted on its own, the
    second stack's from a whole block of segment-sum rows."""

    def _check(self, d1: np.ndarray, d2: np.ndarray, w1: int, w2: int) -> None:
        a = _stack_rows([jnp.asarray(d1)], w1)
        b = _stack_rows([jnp.asarray(d2)], w2)
        rows, ids = jax.jit(_sort_pair, static_argnums=(2, 3))(a, b, w1, w2)
        rows = np.asarray(rows)
        self.assertEqual(rows.shape, (a.shape[0] + _SEGMENT_ROWS,))
        self.assertTrue(np.all((rows >= 0) & (rows < a.shape[0])))
        for k, (d, w, i) in enumerate(((a, w1, ids[0]), (b, w2, ids[1]))):
            d, i = np.asarray(d), np.asarray(i)
            self.assertTrue(np.all(np.diff(i) >= 0))
            order = np.argsort(d, kind="stable")
            order = order[d[order] < w]
            where = np.nonzero((i >= 0) & (i < w))[0]
            self.assertTrue(np.array_equal(rows[where], order))
            self.assertTrue(np.array_equal(i[where], d[order]))
            if where.size:
                self.assertTrue(np.array_equal(where, where[0] + np.arange(where.size)))
                self.assertEqual(where[0] % _SEGMENT_ROWS, 0)
                if k == 0:
                    self.assertEqual(where[0], 0)

    def test_each_stack_sorts_as_on_its_own(self) -> None:
        rng = np.random.default_rng(0)
        w1, w2 = 300, 200
        for n, first in ((1500, 700), (1500, 512), (1100, 0), (900, 900), (7, 3)):
            owner = rng.permutation(np.r_[np.zeros(first), np.ones(n - first)])
            owner[(owner == 1) & (rng.random(n) < 0.05)] = 2  # in neither stack
            d1 = np.where(owner == 0, rng.integers(0, w1, n), w1).astype(np.int32)
            d2 = np.where(owner == 1, rng.integers(0, w2, n), w2).astype(np.int32)
            self._check(d1, d2, w1, w2)


class SortBySlotTest(unittest.TestCase):
    def test_matches_stable_argsort_and_gather(self) -> None:
        rng = np.random.default_rng(1)
        for n in (1, 9, 1000):
            # Few distinct slots, so ties are frequent.
            dest = jnp.asarray(rng.integers(0, 6, size=n).astype(np.int32))
            got_dest, got_order = jax.jit(_sort_by_slot)(dest)
            order = jnp.argsort(dest, stable=True).astype(jnp.int32)
            self.assertEqual(got_order.dtype, jnp.int32)
            self.assertTrue(np.array_equal(got_order, order))
            self.assertTrue(
                np.array_equal(got_dest, np.asarray(dest)[np.asarray(order)])
            )


def _concat_stack_rows(parts: Any, tile: int) -> Any:
    """``_stack_rows(parts, 0.0, tile)`` as XLA's concat of the zero-padded parts."""
    padded, total = [], 0
    for k, part in enumerate(parts):
        total += part.shape[0]
        last = k == len(parts) - 1
        pad = _round_up(total, _GATHER_BLOCK if last else tile) - total
        total += pad
        padded.append(jnp.pad(part, ((0, pad), (0, 0))))
    return jnp.concatenate(padded)


class StackRowsKernelTest(unittest.TestCase):
    """Zero-padded 2-D parts go through `stack_rows` (in TPU interpret mode
    here): the stack equals the padded concat bit for bit (incl. -0.0)."""

    # Rows per part of sort_local's stacks at 256 and 640 rows/host, then small
    # mixes; the wide ones run narrow.
    _SIZES = (
        [148467, 148467, 660, 660, 660],
        [364419, 364419, 1620, 1620, 1620],
        [81],
        [13, 7, 21, 16, 3],
        [131073, 5],
    )

    def test_matches_padded_concat(self) -> None:
        rng = np.random.default_rng(3)
        for case, sizes in enumerate(self._SIZES):
            width = 256 if case >= 2 else 8
            for dtype, tile in ((jnp.float32, 8), (jnp.bfloat16, 16)):
                parts = []
                for n in sizes:
                    g = rng.standard_normal((n, width)).astype(np.float32)
                    g.reshape(-1)[::5] = -0.0
                    parts.append(jnp.asarray(g, dtype))
                want = jax.jit(lambda *p, tile=tile: _concat_stack_rows(p, tile))(
                    *parts
                )
                with pltpu.force_tpu_interpret_mode():
                    got = jax.jit(lambda *p, tile=tile: _stack_rows(p, 0.0, tile))(
                        *parts
                    )
                np.testing.assert_array_equal(
                    np.asarray(got).view(np.uint16 if tile == 16 else np.uint32),
                    np.asarray(want).view(np.uint16 if tile == 16 else np.uint32),
                    str((sizes, dtype)),
                )

    def test_no_full_size_concat_on_tpu(self) -> None:
        """At the 640 rows/host stack, lowered for TPU: the padded concat has
        the f32[734208, 256] concatenate; ``_stack_rows`` runs one
        ``stack_rows_dma`` kernel, with no concatenate, pad or update of the
        stack."""
        parts = [jax.ShapeDtypeStruct((n, 256), jnp.float32) for n in self._SIZES[1]]
        rows = _round_up(sum(_round_up(n, 8) for n in self._SIZES[1]), _GATHER_BLOCK)
        texts = {
            name: jax.jit(lambda *p, fn=fn: fn(p, 8))
            .trace(*parts)
            .lower(lowering_platforms=("tpu",))
            .as_text()
            for name, fn in (
                ("concat", _concat_stack_rows),
                ("kernel", lambda p, tile: _stack_rows(p, 0.0, tile)),
            )
        }

        def full_size(text: str, op: str) -> List[str]:
            return [
                line
                for line in text.splitlines()
                if f"stablehlo.{op}" in line and f"{rows}x256" in line.split("->")[-1]
            ]

        self.assertTrue(full_size(texts["concat"], "concatenate"))
        new = texts["kernel"]
        self.assertEqual(full_size(new, "concatenate"), [])
        self.assertEqual(full_size(new, "pad"), [])
        self.assertIn("stack_rows_dma", new)
        self.assertNotIn("dynamic_update_slice", new)


class ExchangeLayoutTest(unittest.TestCase):
    def _parts(
        self, sub: _SubTable
    ) -> Tuple[List[Tuple[np.ndarray, np.ndarray, _SubTable]], List[np.ndarray]]:
        # Two features of one stack; id 7 appears in both, 999 is outside the sub-table.
        a = np.array([7, 3, 7, 650, 12])
        b = np.array([999, 7, 640])
        parts = [(*np.unique(ids, return_inverse=True), sub) for ids in (a, b)]
        return parts, [a, b]

    def test_positions_map_to_their_rows(self) -> None:
        sub = _SubTable("t@0", "t", 0, 700)
        parts, features = self._parts(sub)
        cap = 8

        dest, send_rows, fill, slots_of_ids = _exchange_layout(
            parts, _LAYOUT, _WORLD, _NUM_SC, cap
        )

        np.testing.assert_array_equal(
            np.concatenate([s[inv] for s, (_, inv, _) in zip(slots_of_ids, parts)]),
            dest,
        )
        per_device = _LAYOUT[0] * _NUM_SC
        flat_rows = send_rows.reshape(-1)
        self.assertEqual(dest.size, sum(len(ids) for ids in features))
        pos, seen = 0, {}
        for ids in features:
            inside = (ids >= sub.start) & (ids < sub.start + sub.rows)
            d = dest[pos : pos + len(ids)]
            self.assertTrue(np.all(d[~inside] == _WORLD * cap))
            got = (d[inside] // cap) * per_device + flat_rows[d[inside]]
            self.assertTrue(np.array_equal(got, _phys(ids[inside] - sub.start)))
            for i, slot in zip(ids[inside], d[inside]):
                self.assertEqual(seen.setdefault(int(i), int(slot)), int(slot))
            pos += len(ids)
        self.assertEqual(len(seen), int((send_rows >= 0).sum()))
        self.assertAlmostEqual(
            np.bincount(_phys(np.array(sorted(seen)) - sub.start) // per_device).max()
            / cap,
            fill,
        )

    def test_rows_out_of_owner_order_are_refused(self) -> None:
        """`_send_to_owners` sends an owner the first `counts[owner]` slots of
        its block, which is only the right set while each owner's rows sit in
        a dense prefix of it. That holds because `rows` comes back ascending.

        If it ever stopped, the ragged send would still carry the right COUNT
        of rows per owner and silently carry the wrong ones -- and the padded
        path, which is the default and all the CPU tests exercise, would stay
        correct. So the layout has to refuse it rather than compute it.
        """
        sub = _SubTable("t@0", "t", 0, 700)
        parts, _ = self._parts(sub)
        real = sparsecore_rowwise._unique_inverse

        def shuffled(phys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            rows, row_of = real(phys)
            order = np.argsort(-rows)  # descending: owner stops ascending
            back = np.empty_like(order)
            back[order] = np.arange(order.size)
            return rows[order], back[row_of]

        with mock.patch.object(
            sparsecore_rowwise, "_unique_inverse", side_effect=shuffled
        ):
            with self.assertRaises(AssertionError):
                _exchange_layout(parts, _LAYOUT, _WORLD, _NUM_SC, cap=8)

    def test_overflow_is_refused(self) -> None:
        sub = _SubTable("t@0", "t", 0, 1000)
        ids = np.arange(0, 640, 16)  # every id lands on one owner under _LAYOUT
        parts = [(*np.unique(ids, return_inverse=True), sub)]

        with self.assertRaisesRegex(RuntimeError, "more than the exchange buffer"):
            _exchange_layout(parts, _LAYOUT, _WORLD, _NUM_SC, cap=ids.size - 1)


class SplitTableTest(unittest.TestCase):
    def test_sub_tables_cover_every_id_within_both_limits(self) -> None:
        # (rows, dim, devices, sub-tables): the int32 bound decides the first,
        # the 16 GiB per-device tensor limit the second.
        for rows, dim, world, expected in [
            (3_000_000_000, 256, 128, 2),
            (3_000_000_000, 256, 64, 3),
            (1_000, 256, 4, 1),
        ]:
            t = SparseCoreTable("t", rows, dim, ("f",), 0.1)
            subs = _split_table(t, _SUB_TABLE_MAX_ROWS, world, _NUM_SC)

            self.assertEqual(len(subs), expected, (rows, world))
            self.assertEqual(subs[0].start, 0)
            for a, b in zip(subs, subs[1:]):
                self.assertEqual(b.start, a.start + a.rows)
            self.assertEqual(subs[-1].start + subs[-1].rows, rows)
            for sub in subs:
                self.assertLessEqual(sub.rows, _SUB_TABLE_MAX_ROWS)
                device_rows = -(-sub.rows // world) + 8 * _NUM_SC
                self.assertLessEqual(device_rows * dim * 4, 16 * 2**30)


class RequestIdsTest(unittest.TestCase):
    """Window stacks look rows up by request: each COO id becomes its row's index
    in the device's flat send buffer, in JTE's id form."""

    def test_each_id_becomes_its_rows_request_index(self) -> None:
        layout = (500, 0, 0)  # window stacks are unrotated
        sub = _SubTable("t@0", "t", 0, 4000)
        subs = {"f": [sub], "g": [sub]}
        rng = np.random.default_rng(0)
        host_ids = {
            "f": rng.integers(0, 4000, 2 * 37),
            "g": rng.integers(0, 4000, 2 * 9),
        }
        sizes = {"f": (37, 48), "g": (9, 16)}
        cap = 64
        exchange = ({"t@0": ["f", "g"]}, {"t@0": cap}, {"t@0": layout})
        with ThreadPoolExecutor(2) as pool:
            indices, values, _, _, per_device = _coo_inputs(
                host_ids, sizes, subs, 2, _NUM_SC, pool
            )
        layouts = [
            _exchange_layout(*job)
            for job in _exchange_jobs(per_device, exchange, subs, _WORLD, _NUM_SC, 2)
        ]
        original = {k: v.copy() for k, v in values.items()}

        _request_ids(
            values, per_device, layouts, exchange, subs, ["t@0"], 2, _WORLD, _NUM_SC
        )

        shards = _WORLD * _NUM_SC
        for f in ("f", "g"):
            name = f"{f}@t@0"
            ids, new = original[name], values[name]
            # JTE partitions both alike, by id % shards.
            np.testing.assert_array_equal(new % shards, ids % shards)
            device = indices[name][:, 0] // sizes[f][1]
            request = new // shards - 1
            send_rows = np.stack([o[1].reshape(-1) for o in layouts])
            phys = ((ids % shards) * layout[0]) + ids // shards
            per_device_rows = layout[0] * _NUM_SC
            np.testing.assert_array_equal(
                (request // cap) * per_device_rows + send_rows[device, request], phys
            )


class UvmEnvTest(unittest.TestCase):
    def test_window_stacks_are_those_of_the_named_tables(self) -> None:
        stacks = ["post@0", "post@1", "viewer@0"]
        with patch.dict(
            os.environ, {"RECIR_UVM": "window", "RECIR_UVM_TABLES": "post"}
        ):
            self.assertEqual(["post@0", "post@1"], uvm_window_stacks(stacks))
        with patch.dict(os.environ, {"RECIR_UVM": ""}):
            self.assertEqual([], uvm_window_stacks(stacks))

    def test_rows_per_table_override_the_default(self) -> None:
        with patch.dict(os.environ, {"RECIR_UVM_WINDOW_ROWS": "1000,viewer:30"}):
            self.assertEqual(1000, uvm_rows("RECIR_UVM_WINDOW_ROWS", "post@0", 8))
            self.assertEqual(32, uvm_rows("RECIR_UVM_WINDOW_ROWS", "viewer@0", 8))
        self.assertEqual(16, uvm_rows("RECIR_UVM_UNSET_ROWS", "post@0", 9))

    def test_plans_are_one_or_two_steps_ahead(self) -> None:
        with patch.dict(os.environ, {"RECIR_UVM_AHEAD": "2"}):
            self.assertEqual(2, uvm_ahead())
        for bad in ("0", "3"):
            with patch.dict(os.environ, {"RECIR_UVM_AHEAD": bad}):
                with self.assertRaisesRegex(ValueError, "RECIR_UVM_AHEAD"):
                    uvm_ahead()


class SendToOwnersTest(unittest.TestCase):
    """XLA:CPU has no ragged all-to-all: on CPU, the rows placed by the sizes the
    ragged transfer is given stand in for it."""

    def setUp(self) -> None:
        self.cap, dim = 12, 8
        self.mesh = Mesh(np.array(jax.devices()[:_WORLD]), ("x",))
        rng = np.random.default_rng(0)
        counts = rng.integers(0, self.cap + 1, size=(_WORLD, _WORLD))
        counts[0, 1], counts[2, 3] = 0, self.cap
        self.counts = counts
        self.send = np.zeros((_WORLD, _WORLD * self.cap, dim), np.float32)
        send_rows = np.full((_WORLD, _WORLD * self.cap), -1, np.int32)
        for d in range(_WORLD):
            for owner in range(_WORLD):
                rows = slice(owner * self.cap, owner * self.cap + counts[d, owner])
                self.send[d, rows] = rng.standard_normal((counts[d, owner], dim))
                send_rows[d, rows] = np.arange(counts[d, owner])
        sharding = NamedSharding(self.mesh, P("x"))
        self.args = (
            jax.device_put(self.send.reshape(-1, dim), sharding),
            jax.device_put(send_rows.reshape(-1), sharding),
        )

    def _run(self, fn: Any) -> Any:
        mapped = jax.shard_map(
            fn,
            mesh=self.mesh,
            in_specs=(P("x"), P("x")),
            out_specs=P("x"),
            check_vma=False,
        )
        return jax.tree.map(np.asarray, jax.jit(mapped)(*self.args))

    def test_sizes_are_the_rows_each_owner_gets(self) -> None:
        sizes, recv_sizes = self._run(
            lambda s, r: _owner_sizes(r, _WORLD, self.cap, "x")
        )
        np.testing.assert_array_equal(sizes.reshape(_WORLD, _WORLD), self.counts)
        np.testing.assert_array_equal(recv_sizes.reshape(_WORLD, _WORLD), self.counts.T)

    def test_rows_placed_by_the_sizes_are_the_padded_transfer(self) -> None:
        cap = self.cap
        padded = self._run(
            lambda s, r: _send_to_owners(s, r, _WORLD, cap, "x", False)
        ).reshape(_WORLD, _WORLD * cap, -1)
        placed = np.zeros_like(padded)
        for owner in range(_WORLD):
            for d in range(_WORLD):
                n = self.counts[d, owner]
                placed[owner, d * cap : d * cap + n] = self.send[
                    d, owner * cap : owner * cap + n
                ]
        np.testing.assert_array_equal(placed, padded)
        if jax.default_backend() == "tpu":
            ragged = self._run(
                lambda s, r: _send_to_owners(s, r, _WORLD, cap, "x", True)
            )
            np.testing.assert_array_equal(ragged.reshape(padded.shape), padded)


@dataclass(frozen=True)
class _StackedSpec:
    suggested_coo_buffer_size_per_device: int = 0


class TableLimitsTest(unittest.TestCase):
    """The max ids per partition each stack's TableSpec and buffer get, with and
    without RECIR_SPARSECORE_MAX_IDS_PER_PARTITION_BY_TABLE."""

    _ENV = "RECIR_SPARSECORE_MAX_IDS_PER_PARTITION_BY_TABLE"

    def _specs(self, env: Dict[str, str]) -> Dict[str, Tuple[int, int, int]]:
        """stack -> (max ids, max unique ids, buffer size) for 2 hosts of 4
        devices; table "big" (two sub-tables) has 96 ids per host, "small" 16."""
        tables = [
            SparseCoreTable("big", 100, 4, ("a", "b"), 0.1),
            SparseCoreTable("small", 100, 4, ("c",), 0.1),
        ]
        sc = SparseCoreRowwiseTables.__new__(SparseCoreRowwiseTables)
        sc._limits, sc._stack_limits = (8192, 2048), {}
        sc._world, sc._local_devices, sc._num_sc = 8, 4, _NUM_SC
        sc._tables = {t.name: t for t in tables}
        sc._feature_table = {f: t.name for t in tables for f in t.feature_names}
        sc._subs = {
            "big": [
                _SubTable("big@0", "big", 0, 50),
                _SubTable("big@1", "big", 50, 50),
            ],
            "small": [_SubTable("small@0", "small", 0, 100)],
        }

        def stack_tables(specs: Any, table_names: Any, **kwargs: Any) -> None:
            for spec in specs.values():
                if spec.table_spec.name in table_names:
                    spec.table_spec.setting_in_stack = True
                    spec.table_spec.stacked_table_spec = _StackedSpec()

        def ceiling(max_ids: int, world: int, num_sc: int) -> int:
            return 1 << 30

        sc._jte_spec = SimpleNamespace(
            TableSpec=lambda **kw: SimpleNamespace(setting_in_stack=None, **kw),
            FeatureSpec=lambda **kw: SimpleNamespace(**kw),
            SGDOptimizerSpec=lambda **kw: None,
        )
        sc._jte_stacking = SimpleNamespace(stack_tables=stack_tables)
        sc._jte_embedding = SimpleNamespace(
            pybind_input_preprocessing=SimpleNamespace(
                compute_theoretical_max_coo_buffer_size=ceiling
            )
        )
        with mock.patch.dict(os.environ, env):
            if not env:
                os.environ.pop(self._ENV, None)
            specs = sc._feature_specs({"a": 64, "b": 128, "c": 32}, {})
        out: Dict[str, Tuple[int, int, int]] = {}
        for spec in specs.values():
            ts = spec.table_spec
            out[ts.name] = (
                ts.max_ids_per_partition,
                ts.max_unique_ids_per_partition,
                ts.stacked_table_spec.suggested_coo_buffer_size_per_device,
            )
        return out

    def test_unset_keeps_the_global_limits(self) -> None:
        # The buffer is the global limit's floor, 8192 per SparseCore.
        self.assertEqual(
            {s: (8192, 2048, 8192 * _NUM_SC) for s in ("big@0", "big@1", "small@0")},
            self._specs({}),
        )

    def test_set_caps_each_table_by_its_per_host_ids_and_the_overrides(self) -> None:
        # Per host: big 4 x (64 + 128) / 8 = 96 ids, small 4 x 32 / 8 = 16; plus
        # the 8-id padding. "small=8" lowers small further. The buffers drop
        # from the global floor to the stack's needed size (ids per device plus
        # 8 per SparseCore partition).
        for value, small in (("", 24), ("small=8", 8)):
            with self.subTest(value=value):
                self.assertEqual(
                    {
                        "big@0": (104, 104, 288),
                        "big@1": (104, 104, 288),
                        "small@0": (small, small, 272),
                    },
                    self._specs({self._ENV: value}),
                )

    def test_rejects_a_malformed_entry(self) -> None:
        for value in ("small", "small=x", "small=-1", "small=0", "small=8,other=1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self._specs({self._ENV: value})


class _Variables(NamedTuple):
    table: Any


def _matmul(
    row_pointers: Any,
    ids: Any,
    samples: Any,
    gains: Any,
    table: Any,
    init: Any,
    **params: Any,
) -> Any:
    """A stand-in for JTE's SparseCore matmul: each COO entry adds its gain times
    its row to its sample's activation."""
    return init.at[samples].add(gains[:, None] * table[ids])


def _unstack(
    stacked: Dict[str, Any], specs: Dict[str, Any], world: int, num_sc: int
) -> Dict[str, Any]:
    """JTE 0.2.0's default unstacking: per SparseCore, each feature's rows sit at
    its row offset in the stack's activations."""
    out = {}
    for name, spec in specs.items():
        act = stacked[spec.table_spec.stacked_table_spec.stack_name]
        per_sc = act.reshape(num_sc, -1, act.shape[-1])
        lo = spec.id_transformation.row_offset // (world * num_sc)
        n = spec.output_shape[0] // (world * num_sc)
        out[name] = per_sc[:, lo : lo + n].reshape(-1, act.shape[-1])
    return out


def _stacked_specs(specs: Dict[str, Any]) -> Dict[str, Any]:
    return {
        s.table_spec.stacked_table_spec.stack_name: s.table_spec.stacked_table_spec
        for s in specs.values()
    }


def _tpu_sparse_dense_matmul(
    csr: Any,
    ev_w: Any,
    feature_specs: Dict[str, Any],
    global_device_count: int,
    sharding_strategy: str,
    num_sc_per_device: int,
) -> Dict[str, Any]:
    inputs = csr.sparse_dense_matmul_input
    stacked = {
        name: _matmul(
            inputs.lhs_row_pointers[name],
            inputs.lhs_embedding_ids[name],
            inputs.lhs_sample_ids[name],
            inputs.lhs_gains[name],
            ev_w[name].table,
            jnp.zeros(
                (
                    spec.total_sample_count // global_device_count,
                    ev_w[name].table.shape[1],
                ),
                jnp.float32,
            ),
        )
        for name, spec in _stacked_specs(feature_specs).items()
    }
    return _unstack(stacked, feature_specs, global_device_count, num_sc_per_device)


_FAKE_JTE = SimpleNamespace(
    unstack_embedding_activations=_unstack,
    get_stacked_table_specs=_stacked_specs,
)


def _bits(a: Any) -> np.ndarray:
    return np.asarray(a, np.float32).view(np.uint32)


class SubTableLookupTest(unittest.TestCase):
    """The lookup of a table split into two sub-tables (rows 0-29 and 30-59, two
    features) next to an unsplit one, through ``_unique_activations`` with a
    stand-in for JTE's matmul. Each stack's own activation buffer, and summing
    the sub-tables' stacked activations before unstacking, must give the
    per-feature sums of JTE's unstacked activations bit for bit."""

    _D, _SUB_ROWS, _COO = 4, 30, 16
    # feature -> (table, positions); every position's row is its own sample.
    _FEATURES = {"a": ("big", 8), "b": ("big", 4), "c": ("small", 4)}
    _STACKS = {"big": ["big@0", "big@1"], "small": ["small@0"]}

    @classmethod
    def setUpClass(cls) -> None:
        mlir.register_lowering(
            _sc_fwd_p,
            mlir.lower_fun(_matmul, multiple_results=False),
            platform="cpu",
        )

    def _specs(self, b_offset: int = 8) -> Dict[str, Any]:
        specs, offsets = {}, {}
        for f, (t, n) in self._FEATURES.items():
            for stack in self._STACKS[t]:
                offset = offsets.get(stack, 0)
                if f == "b" and stack == "big@1":
                    offset = b_offset
                offsets[stack] = offset + n
                specs[f"{f}@{stack}"] = SimpleNamespace(
                    output_shape=(n, self._D),
                    id_transformation=SimpleNamespace(row_offset=offset),
                    table_spec=SimpleNamespace(
                        stacked_table_spec=SimpleNamespace(
                            stack_name=stack,
                            total_sample_count=12 if t == "big" else 4,
                            stack_embedding_dim=self._D,
                            max_ids_per_partition=64,
                            max_unique_ids_per_partition=64,
                        )
                    ),
                )
        return specs

    def _sub_of(self, specs: Dict[str, Any]) -> Dict[str, List[str]]:
        return {f: [s for s in specs if s.startswith(f + "@")] for f in self._FEATURES}

    def _coo(self, ids: Dict[str, np.ndarray], specs: Dict[str, Any]) -> Dict[str, Any]:
        """Per stack, (samples, sub-table ids), padded with zero-gain entries."""
        entries: Dict[str, List[Tuple[int, int]]] = {}
        for f, values in ids.items():
            n = values.size
            for p, v in enumerate(values):
                sub = int(v) // self._SUB_ROWS if self._FEATURES[f][0] == "big" else 0
                stack = self._STACKS[self._FEATURES[f][0]][sub]
                spec = specs[f"{f}@{stack}"]
                per_sc = (
                    spec.table_spec.stacked_table_spec.total_sample_count // _NUM_SC
                )
                sc, j = divmod(p, n // _NUM_SC)
                row = sc * per_sc + spec.id_transformation.row_offset // _NUM_SC + j
                entries.setdefault(stack, []).append(
                    (row, int(v) - sub * self._SUB_ROWS)
                )
        coo = {}
        for stacks in self._STACKS.values():
            for stack in stacks:
                e = entries.get(stack, [])
                pad = self._COO - len(e)
                coo[stack] = (
                    np.array([r for r, _ in e] + [0] * pad, np.int32),
                    np.array([i for _, i in e] + [0] * pad, np.int32),
                    np.array([1.0] * len(e) + [0.0] * pad, np.float32),
                )
        return coo

    def _steps(
        self, sum_stacks: bool, reference: bool = False, steps: int = 3
    ) -> Dict[str, Any]:
        """``steps`` SGD steps of a linear model on the looked-up rows, with
        row-wise Adagrad on the tables. ``reference``: JTE's unstacked lookup,
        summed per feature."""
        rng = np.random.default_rng(0)
        specs = self._specs()
        sub_of = self._sub_of(specs)
        sums = _summable_stacks(specs, sub_of) if sum_stacks else {}
        tables = {
            s: rng.standard_normal((self._SUB_ROWS, self._D)).astype(np.float32)
            for stacks in self._STACKS.values()
            for s in stacks
        }
        # A -0.0 entry: the sum with the other sub-table's +0.0 row must stay +0.0.
        tables["big@1"][3, 1] = -0.0
        mom = {s: np.zeros(self._SUB_ROWS, np.float32) for s in tables}
        w = rng.standard_normal(self._D).astype(np.float32)

        @jax.jit
        def lookup(coo: Any, tables: Any) -> Any:
            csr = SimpleNamespace(
                sparse_dense_matmul_input=SimpleNamespace(
                    lhs_row_pointers={s: jnp.arange(4, dtype=jnp.int32) for s in coo},
                    lhs_sample_ids={s: c[0] for s, c in coo.items()},
                    lhs_embedding_ids={s: c[1] for s, c in coo.items()},
                    lhs_gains={s: c[2] for s, c in coo.items()},
                ),
                num_minibatches=jnp.array(1, jnp.int32),
            )
            ev_w = {s: _Variables(t) for s, t in tables.items()}
            if not reference:
                return _unique_activations(
                    _FAKE_JTE, csr, ev_w, specs, sub_of, sums, 1, _NUM_SC
                )
            acts = _tpu_sparse_dense_matmul(csr, ev_w, specs, 1, "MOD", _NUM_SC)
            out = {}
            for f, subs in sub_of.items():
                out[f] = acts[subs[0]]
                for sub in subs[1:]:
                    out[f] = out[f] + acts[sub]
            return out

        def loss_fn(acts: Any, w: Any) -> Any:
            return sum(jnp.mean((a @ w) ** 2) for a in acts.values())

        losses, first_acts = [], None
        for _ in range(steps):
            ids = {
                "a": rng.integers(0, 60, 8),
                "b": rng.integers(0, 60, 4),
                "c": rng.integers(0, 30, 4),
            }
            # Rows that repeat across steps (33 holds the -0.0), so updates show.
            ids["a"][:2] = [3, 33]
            ids["b"][:1] = [33]
            coo = self._coo(ids, specs)
            acts = lookup(coo, tables)
            if first_acts is None:
                first_acts = {f: np.asarray(a) for f, a in acts.items()}
            loss, (g_acts, g_w) = jax.value_and_grad(loss_fn, argnums=(0, 1))(acts, w)
            losses.append(float(loss))
            w = w - 0.1 * np.asarray(g_w)
            for f, values in ids.items():
                g = np.asarray(g_acts[f])
                t = self._FEATURES[f][0]
                for p, v in enumerate(values):
                    sub = int(v) // self._SUB_ROWS if t == "big" else 0
                    stack, row = self._STACKS[t][sub], int(v) - sub * self._SUB_ROWS
                    mom[stack][row] += np.mean(g[p] * g[p])
                    tables[stack][row] -= 0.1 * g[p] / (np.sqrt(mom[stack][row]) + 1e-8)
        return {
            "losses": losses,
            "acts": first_acts,
            "w": w,
            "tables": tables,
            "mom": mom,
        }

    def test_lookup_changes_no_bit_over_steps(self) -> None:
        off = self._steps(sum_stacks=False, reference=True)
        for sum_stacks in (False, True):
            on = self._steps(sum_stacks)
            msg = f"sum_stacks={sum_stacks}"
            self.assertEqual(off["losses"], on["losses"], msg)
            for f in off["acts"]:
                np.testing.assert_array_equal(
                    _bits(off["acts"][f]), _bits(on["acts"][f]), msg
                )
            np.testing.assert_array_equal(_bits(off["w"]), _bits(on["w"]), msg)
            for s in off["tables"]:
                np.testing.assert_array_equal(
                    _bits(off["tables"][s]), _bits(on["tables"][s]), msg
                )
                np.testing.assert_array_equal(
                    _bits(off["mom"][s]), _bits(on["mom"][s]), msg
                )
        # The rows are real (both sub-tables), and the updates move them.
        self.assertTrue(np.all(np.any(off["acts"]["a"] != 0, axis=1)))
        # Row 33's -0.0 plus the first sub-table's +0.0 is +0.0.
        self.assertEqual(0, _bits(off["acts"]["a"])[1, 1])
        self.assertNotEqual(off["losses"][0], off["losses"][1])

    def test_only_stacks_with_the_same_layout_are_summed(self) -> None:
        specs = self._specs()
        self.assertEqual(
            {"big@0": ["big@0", "big@1"]}, _summable_stacks(specs, self._sub_of(specs))
        )
        # Feature b at another row of the second sub-table's stack.
        specs = self._specs(b_offset=10)
        self.assertEqual({}, _summable_stacks(specs, self._sub_of(specs)))

    def test_own_inits_lower_to_jte_custom_calls_with_their_own_buffers(self) -> None:
        specs = self._specs()
        coo = self._coo(
            {"a": np.arange(8), "b": np.arange(4), "c": np.arange(4)}, specs
        )
        tables = {
            s: jnp.zeros((self._SUB_ROWS, self._D), jnp.float32)
            for stacks in self._STACKS.values()
            for s in stacks
        }

        def lookup(coo: Any, tables: Any) -> Any:
            csr = SimpleNamespace(
                sparse_dense_matmul_input=SimpleNamespace(
                    lhs_row_pointers={
                        s: jnp.arange(4, dtype=jnp.int32) + 1 for s in coo
                    },
                    lhs_sample_ids={s: c[0] for s, c in coo.items()},
                    lhs_embedding_ids={s: c[1] for s, c in coo.items()},
                    lhs_gains={s: c[2] for s, c in coo.items()},
                ),
            )
            ev_w = {s: _Variables(t) for s, t in tables.items()}
            return _unique_activations(
                _FAKE_JTE, csr, ev_w, specs, self._sub_of(specs), {}, 1, _NUM_SC
            )

        hlo = (
            jax.jit(lookup)
            .trace(coo, tables)
            .lower(lowering_platforms=("tpu",))
            .as_text()
        )
        calls = re.findall(
            r"stablehlo.custom_call @SparseDenseMatmulOp\(([^)]*)\)", hlo
        )
        self.assertEqual(3, len(calls))
        operands = [[o.strip() for o in c.split(",")] for c in calls]
        # The 4 COO arrays, the table and the activation buffer, as JTE's call has.
        self.assertEqual([6, 6, 6], [len(o) for o in operands])
        self.assertEqual(3, len({o[-1] for o in operands}))
        self.assertEqual(3, hlo.count("stablehlo.optimization_barrier"))
        self.assertEqual(3, hlo.count("\\22pad_value\\22: 2147483647"))
        self.assertIn("\\22device_type\\22: \\22DEVICE_TYPE_SPARSECORE\\22", hlo)


class IdOrderBlocksTest(unittest.TestCase):
    """export_table / import_table on 8 CPU devices with a layout JTE does not use
    for single-table stacks (rotation 3, offset 2), so every term of it counts."""

    _N, _D, _SC = 1003, 4, 2
    _SUBS = [_SubTable("t@0", "t", 0, 600), _SubTable("t@1", "t", 600, 403)]

    def setUp(self) -> None:
        os.environ["RECIR_SPARSECORE_CKPT_CHUNK_ROWS"] = "50"
        devices = jax.devices()[:8]
        world, shards = len(devices), len(devices) * self._SC
        self.shards = shards
        self.layout = {
            sub.stack: (-(-sub.rows // shards) + 2, 3, 2) for sub in self._SUBS
        }
        sc = SparseCoreRowwiseTables.__new__(SparseCoreRowwiseTables)
        sc._mesh, sc._axis = Mesh(np.array(devices), ("x",)), "x"
        sc._world, sc._num_sc, sc._programs = world, self._SC, {}
        sc._tables = {"t": SparseCoreTable("t", self._N, self._D, ("f",), 0.1)}
        sc._subs, sc._layout = {"t": self._SUBS}, self.layout
        sc._host_blocks, sc._uvm_stacks = {}, []
        sharding = NamedSharding(sc._mesh, P("x"))
        sc.ev_w, sc.momentum = {}, {}
        for sub in self._SUBS:
            rows = shards * self.layout[sub.stack][0]
            w = np.full((rows, self._D), -1.0, np.float32)
            m = np.full((rows,), -1.0, np.float32)
            phys = self._phys(sub, np.arange(sub.rows))
            ids = sub.start + np.arange(sub.rows)
            w[phys] = ids[:, None] + np.arange(self._D) / 10
            m[phys] = ids
            sc.ev_w[sub.stack] = _Variables(jax.device_put(jnp.asarray(w), sharding))
            sc.momentum[sub.stack] = jax.device_put(jnp.asarray(m), sharding)
        self.sc = sc

    def tearDown(self) -> None:
        del os.environ["RECIR_SPARSECORE_CKPT_CHUNK_ROWS"]

    def _phys(self, sub: _SubTable, u: np.ndarray) -> np.ndarray:
        size, rotation, offset = self.layout[sub.stack]
        shards = self.shards
        return ((u % shards + rotation) % shards) * size + u // shards + offset

    def test_export_gives_rows_in_id_order(self) -> None:
        weights = self.sc.export_table("t", "weights")
        momentum = self.sc.export_table("t", "momentum")

        ids = np.arange(self._N)
        padded = 8 * -(-self._N // 8)
        self.assertEqual((padded, self._D), weights.shape)
        np.testing.assert_array_equal(
            weights[: self._N],
            (ids[:, None] + np.arange(self._D) / 10).astype(np.float32),
        )
        np.testing.assert_array_equal(momentum[: self._N, 0], ids)
        self.assertFalse(weights[self._N :].any())

    def test_import_puts_each_id_at_its_sparsecore_row(self) -> None:
        rng = np.random.default_rng(0)
        padded = 8 * -(-self._N // 8)
        weights = rng.standard_normal((padded, self._D)).astype(np.float32)
        momentum = rng.uniform(0, 1, (padded, 1)).astype(np.float32)

        self.sc.import_table("t", "weights", weights)
        self.sc.import_table("t", "momentum", momentum)

        for sub in self._SUBS:
            table = np.asarray(self.sc.ev_w[sub.stack].table)
            mom = np.asarray(self.sc.momentum[sub.stack])
            phys = self._phys(sub, np.arange(sub.rows))
            np.testing.assert_array_equal(
                table[phys], weights[sub.start : sub.start + sub.rows]
            )
            np.testing.assert_array_equal(
                mom[phys], momentum[sub.start : sub.start + sub.rows, 0]
            )
            untouched = np.setdiff1d(np.arange(table.shape[0]), phys)
            self.assertTrue((table[untouched] == -1).all())


class PrefetchTest(unittest.TestCase):
    """``prefetch`` builds a lookup's host inputs on a worker; the lookup of the
    same id arrays takes them, any other lookup builds its own."""

    # 4 positions per device, padded to whole 8-row tiles per SparseCore.
    _SIZES = {"f": (4, 8 * _NUM_SC)}

    def setUp(self) -> None:
        sc = SparseCoreRowwiseTables.__new__(SparseCoreRowwiseTables)
        sc._local_devices, sc._num_sc, sc._limits = 2, _NUM_SC, (8, 8)
        sc._stack_limits = {}
        sc._exchange_fill, sc._lookups = 0.0, 0
        sc._prefetcher, sc._prefetched, sc._prefetch_end = None, [], None
        sc._prefetch_lock = threading.Lock()
        sc._prefetch_cond = threading.Condition(sc._prefetch_lock)
        sc._program_lock, sc._step_base = threading.RLock(), None
        sc._uvm_stacks = []
        sc._host_process_enabled, sc._host_process_count = False, 1
        sc._host_processes, sc._prefetches = [], 0
        sc.ev_w = {"t@0": "weights"}
        self.built: List[Tuple[str, Any]] = []

        def host_inputs(host_ids: Any, sizes: Any, specs: Any, exchange: Any) -> Any:
            self.built.append((threading.current_thread().name, host_ids))
            per_partition = {"t@0": np.array([1])}
            done: Future[_ExchangeInputs] = Future()
            done.set_result(_ExchangeInputs(dest={}, send_rows={}, fill=0.5))
            return _HostInputs(
                csr=f"csr{len(self.built)}",
                slots={},
                exchange=done,
                stats=SimpleNamespace(
                    max_ids_per_partition=per_partition,
                    max_unique_ids_per_partition=per_partition,
                ),
            )

        sc._host_inputs = host_inputs
        sc._host_plans = {tuple(sorted(self._SIZES.items())): ("specs", "exchange")}
        sc._programs = {
            (tuple(sorted(self._SIZES.items())), ()): (
                "specs",
                lambda csr, ev_w, slots, bags, weights: {"f": csr},
                None,
                "exchange",
            )
        }
        self.sc = sc
        self.ids = np.arange(16)

    def tearDown(self) -> None:
        if self.sc._prefetcher is not None:
            self.sc._prefetcher.shutdown()

    def test_lookup_takes_the_inputs_prefetched_from_the_same_memory(self) -> None:
        self.sc.prefetch({"f": self.ids[:8]})
        # A separate view of the same memory, as each slicing of the step's ids is.
        acts = self.sc.lookup({"f": self.ids[:8]})

        self.assertEqual(["csr1"], acts)
        self.assertEqual(1, len(self.built))
        self.assertTrue(self.built[0][0].startswith("sparsecore-prefetch"))
        self.assertEqual([], self.sc._prefetched)
        self.assertEqual(0.5, self.sc._step_inputs[1].result().fill)

    def test_every_step_the_producer_runs_ahead_stays_prefetched(self) -> None:
        """At ``RECIR_PREPROC_LOOKAHEAD=k`` the producer has k+1 un-consumed
        prefetches outstanding when the oldest is looked up.

        A fixed number of slots silently drops that oldest entry, so the
        lookup misses, rebuilds the inputs inline on its own thread, and the
        prefetch that the knob was raised to buy is paid for twice instead.
        """
        lookahead = 3
        # 8 ids per batch, as the fixture's size key requires; overlapping
        # windows give each one its own memory, as a real step's slices do.
        batches = [{"f": self.ids[i * 2 : i * 2 + 8]} for i in range(lookahead + 1)]
        with unittest.mock.patch.dict(
            os.environ, {"RECIR_PREPROC_LOOKAHEAD": str(lookahead)}
        ):
            for batch in batches:
                self.sc.prefetch(batch)
            # The prefetches build on the single worker in order: a no-op
            # queued behind them returns once every one has been built.
            prefetcher = self.sc._prefetcher
            assert prefetcher is not None
            prefetcher.submit(lambda: None).result()
            built_before = len(self.built)
            self.sc.lookup(batches[0])

        self.assertEqual(
            built_before,
            len(self.built),
            f"the oldest of {lookahead + 1} outstanding prefetches was evicted, "
            "so the lookup rebuilt its host inputs inline",
        )

    def test_lookup_of_other_ids_builds_its_own_inputs(self) -> None:
        self.sc.prefetch({"f": self.ids[:8]})
        acts = self.sc.lookup({"f": self.ids[:8].copy()})

        self.assertEqual(["csr2"], acts)
        self.assertEqual(threading.main_thread().name, self.built[1][0])
        self.assertEqual(1, len(self.sc._prefetched))

    def test_only_the_last_three_prefetches_are_kept(self) -> None:
        for start in (0, 2, 4, 6):
            self.sc.prefetch({"f": self.ids[start : start + 8]})

        self.assertEqual([2, 4, 6], [ids["f"][0] for ids, *_ in self.sc._prefetched])

    def test_numbered_prefetches_are_kept_until_their_lookup(self) -> None:
        for step, start in enumerate((0, 2, 4, 6, 8), start=1):
            self.sc.prefetch({"f": self.ids[start : start + 8]}, step=step)

        self.assertEqual([1, 2, 3, 4, 5], [e[3] for e in self.sc._prefetched])
        acts = self.sc.lookup({"f": self.ids[2:10]})

        self.assertEqual(["csr2"], acts)
        # Step 1's ids can match no later lookup.
        self.assertEqual([3, 4, 5], [e[3] for e in self.sc._prefetched])

    def test_the_earliest_end_of_the_data_stands(self) -> None:
        self.sc.end_prefetch(12)
        self.sc.end_prefetch(10)
        self.sc.end_prefetch(11)

        self.assertEqual(10, self.sc._prefetch_end)

    def test_consecutive_prefetches_go_to_different_host_processes(self) -> None:
        self.sc._host_process_enabled, self.sc._host_process_count = True, 2
        used = {}

        def remote(process: Any, host_ids: Any, *args: Any) -> Any:
            used[int(host_ids["f"][0])] = process
            return self.sc._host_inputs(host_ids, *args)

        with (
            patch.object(self.sc, "_remote_host_inputs", remote),
            patch(
                "recir.embedding.sparsecore_rowwise.HostInputProcess",
                side_effect=object,
            ),
        ):
            for start in (0, 2, 4):
                self.sc.prefetch({"f": self.ids[start : start + 8]})
            for _, _, future, _ in self.sc._prefetched:
                future.result()

        self.assertIs(used[0], used[4])
        self.assertIsNot(used[0], used[2])
        self.assertEqual(2, len(self.sc._host_processes))

    def test_prefetch_waits_for_a_lookup_to_build_the_program(self) -> None:
        self.sc._host_plans = {}

        self.sc.prefetch({"f": self.ids[:8]})

        self.assertIsNone(self.sc._prefetcher)
        self.assertEqual([], self.sc._prefetched)

    def test_a_rewritten_id_buffer_is_not_taken_for_its_prefetch(self) -> None:
        """_same_arrays only says the memory matches. A producer that wrote the
        next step's ids into the buffer it handed over would otherwise be served
        the previous step's inputs, with nothing to notice it."""
        ids = self.ids[:8].copy()
        self.sc.prefetch({"f": ids})
        ids[0] = 999

        acts = self.sc.lookup({"f": ids})

        self.assertEqual(["csr2"], acts)
        self.assertEqual(threading.main_thread().name, self.built[1][0])

    def test_an_untouched_buffer_is_still_taken(self) -> None:
        ids = self.ids[:8].copy()
        self.sc.prefetch({"f": ids})

        acts = self.sc.lookup({"f": ids})

        self.assertEqual(["csr1"], acts)
        self.assertEqual(1, len(self.built))

    def test_exchange_inputs_join_each_stacks_devices(self) -> None:
        def on_device(local: np.ndarray) -> jax.Array:
            return jnp.asarray(local)

        self.sc._global = on_device

        def done(d: int) -> Any:
            future: Future[Any] = Future()
            future.set_result((np.array([d]), np.array([[d, -1]]), 0.1 * d))
            return future

        # Stack-major, two local devices per stack.
        out = self.sc._exchange_inputs(["s0", "s1"], [done(d) for d in range(4)])

        np.testing.assert_array_equal([0, 1], out.dest["s0"])
        np.testing.assert_array_equal([2, 3], out.dest["s1"])
        np.testing.assert_array_equal([2, -1, 3, -1], out.send_rows["s1"])
        self.assertAlmostEqual(0.3, out.fill)


class BackwardFailureTest(unittest.TestCase):
    """The exchange layout is built on a pool thread, so an overflowing batch
    raises inside ``backward`` rather than before the step runs."""

    def _tables(self) -> SparseCoreRowwiseTables:
        sc = SparseCoreRowwiseTables.__new__(SparseCoreRowwiseTables)
        sc._expected, sc._pending = None, {}
        overflowed: Future[Any] = Future()
        overflowed.set_exception(
            RuntimeError("a device sends 9 unique rows to one owner")
        )
        sc._step_inputs = ({"f": (4, 4)}, overflowed, {})
        return sc

    def test_an_overflow_does_not_leave_the_step_behind(self) -> None:
        sc = self._tables()

        with self.assertRaisesRegex(RuntimeError, "unique rows to one owner"):
            sc.backward(jnp.zeros((4, 4)), 0)

        self.assertEqual({}, sc._pending)
        self.assertIsNone(sc._step_inputs)

    def test_the_next_backward_is_refused_rather_than_mixed_in(self) -> None:
        sc = self._tables()
        with self.assertRaises(RuntimeError):
            sc.backward(jnp.zeros((4, 4)), 0)

        with self.assertRaisesRegex(RuntimeError, "without a preceding lookup"):
            sc.backward(jnp.zeros((4, 4)), 0)


class UvmPlanTest(unittest.TestCase):
    """`_uvm_plan` with two window stacks whose rows have different widths."""

    def test_each_stack_uses_its_own_row_width(self) -> None:
        devices = jax.devices()[:8]
        widths = {"a": 4, "b": 8}
        sc = SparseCoreRowwiseTables.__new__(SparseCoreRowwiseTables)
        sc._mesh, sc._axis, sc._world, sc._hosts = (
            Mesh(np.array(devices), "x"),
            "x",
            8,
            1,
        )
        sc._uvm_stacks = list(widths)
        sc._uvm_configs = [
            WindowConfig(16, 1, 16, 8, widths[s], group, cap=8, prev_cap=16)
            for group, s in enumerate(widths)
            for _ in devices
        ]
        sc._uvm_io_cpus, sc._uvm_mesh = None, None
        sc._uvm_stats = collections.defaultdict(float)
        written: List[np.ndarray] = []

        def plan(step: int, requests: Any, back: Any) -> Any:
            written.extend(back)
            staged = [
                Staged(np.zeros(64, np.uint32), np.full(2, -1, np.int32), 0, 0, 8, 16)
                for _ in requests
            ]
            return staged, {}

        sc._uvm_server = cast(Any, SimpleNamespace(plan=plan))
        evicted = [
            (np.arange(8 * widths[s], dtype=np.uint32), 3)
            for s in widths
            for _ in devices
        ]

        out = sc._uvm_plan(1, [np.full(2, -1, np.int32)] * 16, evicted)

        self.assertEqual([w.shape for w in written], [(3, 4)] * 8 + [(3, 8)] * 8)
        self.assertEqual(out["a"][3], (8, 16, 4))
        self.assertEqual(out["b"][3], (8, 16, 8))


class OverlapCompanionTest(unittest.TestCase):
    """``overlap_companion``: the step's update as a companion, counted as done
    only once its program ran; declined (for `backward` to apply) when the
    program does not output every expected gradient."""

    _SIZES = {"f0": (4, 8), "f1": (4, 8)}

    def _sc(self, expected: Any) -> SparseCoreRowwiseTables:
        sc = SparseCoreRowwiseTables.__new__(SparseCoreRowwiseTables)
        exchange: Future[_ExchangeInputs] = Future()
        exchange.set_result(_ExchangeInputs(dest={}, send_rows={}, fill=0.5))
        sc._step_inputs = (self._SIZES, exchange, {})
        sc._overlap_done, sc._expected, sc._rounding_counter = False, expected, 0
        sc._exchange_fill, sc._world, sc._uvm_stacks = 0.0, 1, []
        sc._lr = lambda: 0.1
        sc._merged_bwd = {(tuple(sorted(self._SIZES.items())), ()): None}
        sc._feature_table = {"f0": "t", "f1": "t"}
        sc._tables = {"t": cast(Any, SimpleNamespace(embedding_dim=8))}
        sc.ev_w, sc.momentum = {}, {}
        return sc

    def test_the_update_counts_as_done_only_once_its_program_ran(self) -> None:
        sc = self._sc({0, 1})

        companion = sc.overlap_companion((0, 1))

        self.assertIsNotNone(companion)
        self.assertFalse(sc._overlap_done)
        companion.on_result(({"t@0": "w"}, {"t@0": "m"}))
        self.assertTrue(sc._overlap_done)
        self.assertEqual({"t@0": "w"}, sc.ev_w)
        self.assertIsNone(sc.overlap_companion((0, 1)))

    def test_declines_a_program_missing_an_expected_gradient(self) -> None:
        sc = self._sc({0, 1})

        with self.assertLogs(level="WARNING") as logs:
            self.assertIsNone(sc.overlap_companion((0,)))
            self.assertIsNone(sc.overlap_companion((1,)))

        self.assertEqual(1, len(logs.records))
        self.assertFalse(sc._overlap_done)
        self.assertEqual(0, sc._rounding_counter)

    def test_without_expected_gradients_every_lookup_output_is_expected(self) -> None:
        sc = self._sc(None)

        self.assertIsNone(sc.overlap_companion((1,)))
        self.assertIsNotNone(sc.overlap_companion((0, 1)))


class UvmSyncHostRowsTest(unittest.TestCase):
    """`_uvm_sync_host_rows` flushes each window stack's evicted rows with its
    own row width."""

    def test_each_stack_flushes_with_its_own_row_width(self) -> None:
        devices = jax.devices()[:8]
        widths = {"a": 4, "b": 8}
        sc = SparseCoreRowwiseTables.__new__(SparseCoreRowwiseTables)
        sc._mesh, sc._axis, sc._world, sc._hosts = (
            Mesh(np.array(devices), "x"),
            "x",
            8,
            1,
        )
        sc._uvm_configs = [
            WindowConfig(16, 1, 16, 8, widths[s], group, cap=8, prev_cap=16)
            for group, s in enumerate(widths)
            for _ in devices
        ]
        sc._uvm_pairs = [(s, d) for s in widths for d in range(len(devices))]
        sc._uvm_exec = ThreadPoolExecutor(1)
        self.addCleanup(sc._uvm_exec.shutdown)
        sc._uvm_installed = 1
        sc._uvm_evicted = collections.deque(
            [
                [
                    (np.arange(8 * widths[s], dtype=np.uint32), 3)
                    for s in widths
                    for _ in devices
                ]
            ]
        )
        flushed: List[np.ndarray] = []
        sc._uvm_server = cast(
            Any, SimpleNamespace(flush=flushed.extend, state=lambda installed: [])
        )

        sc._uvm_sync_host_rows(set(widths))

        self.assertEqual([w.shape for w in flushed], [(3, 4)] * 8 + [(3, 8)] * 8)
