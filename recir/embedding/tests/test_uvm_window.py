# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The window planner against a reference model of the window, and the install
inputs it stages, on CPU."""

import unittest

import jax.numpy as jnp
import numpy as np
from recir.embedding.uvm_window import (
    install_cap,
    pack_fp16,
    pack_views,
    packed_size,
    prev_fills,
    prev_index,
    stage,
    unpack_fp16,
    unpack_inputs,
    WindowPlan,
    WindowPlanner,
)


class WindowPlannerTest(unittest.TestCase):
    def test_replies_point_at_the_window_rows_holding_the_requests(self) -> None:
        rng = np.random.default_rng(0)
        rows, num_sc, w_sc, world, cap = 4000, 2, 600, 8, 128
        shard_size = rows // num_sc
        planner = WindowPlanner(rows, num_sc, shard_size, w_sc)
        # What each window row holds after each step's install.
        window = np.full(num_sc * w_sc, -1, np.int64)
        popular = rng.zipf(1.3, size=100000) % rows
        for step in range(1, 61):
            requests = np.full((world, cap), -1, np.int32)
            for sender in range(world):
                ids = np.unique(rng.choice(popular, size=500 // world))[:cap]
                requests[sender, : ids.size] = ids
            requests = requests.reshape(-1)

            plan = planner.plan(step, requests)

            # Each wanted row is filled once, however many senders request it.
            self.assertEqual(np.unique(plan.fill_rows).size, plan.fill_rows.size)
            np.testing.assert_array_equal(window[plan.evict_slots], plan.evict_rows)
            window[plan.evict_slots] = -1
            self.assertTrue((window[plan.fill_slots] == -1).all())
            window[plan.fill_slots] = plan.fill_rows
            valid = requests >= 0
            shard = requests[valid] // shard_size
            slot = plan.reply[valid]
            self.assertTrue(((slot >= 0) & (slot < w_sc)).all())
            np.testing.assert_array_equal(window[shard * w_sc + slot], requests[valid])
            self.assertTrue((plan.reply[~valid] == -1).all())
            held = window >= 0
            np.testing.assert_array_equal(planner.row_of_slot[held], window[held])
            np.testing.assert_array_equal(
                planner.slot_of_row[window[held]], np.nonzero(held)[0]
            )

    def test_every_update_survives_eviction(self) -> None:
        rows, w_sc = 3000, 300
        rng = np.random.default_rng(1)
        planner = WindowPlanner(rows, 2, rows // 2, w_sc)
        host = np.zeros(rows, np.int64)
        window = np.zeros(2 * w_sc, np.int64)
        updates = np.zeros(rows, np.int64)
        for step in range(1, 200):
            ids = np.unique(rng.integers(0, rows, size=200)).astype(np.int32)
            requests = np.concatenate([ids, np.full(256 - ids.size, -1, np.int32)])

            plan = planner.plan(step, requests)

            host[plan.evict_rows] = window[plan.evict_slots]
            window[plan.fill_slots] = host[plan.fill_rows]
            window[(ids // (rows // 2)) * w_sc + plan.reply[: ids.size]] += 1
            updates[ids] += 1
        held = planner.row_of_slot >= 0
        host[planner.row_of_slot[held]] = window[held]
        np.testing.assert_array_equal(host, updates)

    def test_a_step_needing_more_rows_than_the_window_is_refused(self) -> None:
        planner = WindowPlanner(100, 1, 100, 10)

        with self.assertRaisesRegex(RuntimeError, "RECIR_UVM_WINDOW_ROWS"):
            planner.plan(1, np.arange(20, dtype=np.int32))

    def test_a_refused_step_leaves_every_shard_unchanged(self) -> None:
        # Shard 0's row fits; shard 1 needs 3 rows of a 2-row window.
        planner = WindowPlanner(20, 2, 10, 2)

        with self.assertRaisesRegex(RuntimeError, "RECIR_UVM_WINDOW_ROWS"):
            planner.plan(1, np.array([0, 10, 11, 12], np.int32))

        np.testing.assert_array_equal(planner.slot_of_row, -1)
        np.testing.assert_array_equal(planner.row_of_slot, -1)
        plan = planner.plan(2, np.array([0], np.int32))
        np.testing.assert_array_equal(plan.fill_rows, [0])


class InstallInputsTest(unittest.TestCase):
    def test_stage_writes_the_fills_rows_and_both_slot_lists(self) -> None:
        rng = np.random.default_rng(2)
        rows, w_sc = 5000, 400
        planner = WindowPlanner(rows, 2, rows // 2, w_sc)
        host = rng.integers(0, 2**32, size=(rows, 4), dtype=np.dtype("uint64"))
        host = host.astype(np.uint32)
        for step in range(1, 30):
            requests = np.unique(rng.integers(0, rows, size=300)).astype(np.int32)
            plan = planner.plan(step, requests)
            cap = install_cap(plan)
            staged = np.full((cap, 4), 7, np.uint32)
            fill = np.zeros(cap, np.int32)
            evict = np.zeros(cap, np.int32)

            stage(plan, host, staged, fill, evict)

            n_fill, n_evict = plan.fill_slots.size, plan.evict_slots.size
            self.assertTrue((np.diff(plan.fill_slots) > 0).all())
            np.testing.assert_array_equal(staged[:n_fill], host[plan.fill_rows])
            np.testing.assert_array_equal(fill[:n_fill], plan.fill_slots)
            self.assertTrue((fill[n_fill:] == -1).all())
            np.testing.assert_array_equal(evict[:n_evict], plan.evict_slots)
            self.assertTrue((evict[n_evict:] == -1).all())

    def test_prev_index_finds_rows_among_the_evicted(self) -> None:
        evicted = np.array([40, 7, 99, 12], np.int32)
        rows = np.array([5, 7, 12, 41, 99, 40], np.int32)

        self.assertEqual([-1, 1, 3, -1, 2, 0], prev_index(rows, evicted).tolist())
        self.assertEqual([-1] * 6, prev_index(rows, None).tolist())
        self.assertEqual([-1] * 6, prev_index(rows, np.zeros(0, np.int32)).tolist())
        self.assertEqual(0, prev_index(np.zeros(0, np.int32), evicted).size)

    def test_prev_fills_move_from_the_fill_list(self) -> None:
        plan = WindowPlan(
            step=1,
            reply=np.zeros(0, np.int32),
            fill_slots=np.array([3, 8, 9, 20], np.int32),
            fill_rows=np.array([5, 7, 12, 41], np.int32),
            evict_slots=np.zeros(0, np.int32),
            evict_rows=np.zeros(0, np.int32),
        )
        fill = np.array([3, 8, 9, 20, -1, -1, -1, -1], np.int32)
        prev = np.zeros((2, 4), np.int32)
        at = prev_index(plan.fill_rows, np.array([12, 99, 7], np.int32))

        self.assertEqual(2, prev_fills(plan, at, fill, prev))
        self.assertEqual([3, -1, -1, 20, -1, -1, -1, -1], fill.tolist())
        self.assertEqual([[2, 0, -1, -1], [8, 9, -1, -1]], prev.tolist())

    def test_packed_inputs_unpack_on_device_as_on_the_host(self) -> None:
        cap, prev_cap, width = 32, 16, 4
        packed = np.zeros(packed_size(cap, prev_cap, width), np.uint32)
        staged, fill, evict, prev = pack_views(packed, cap, prev_cap, width)
        staged[:] = np.arange(cap * width, dtype=np.uint32).reshape(cap, width)
        fill[:] = np.arange(cap) - 5
        evict[:] = -np.arange(cap)
        prev[:] = np.arange(2 * prev_cap).reshape(2, prev_cap) - 3

        on_device = unpack_inputs(jnp.asarray(packed), cap, prev_cap, width)

        for got, want in zip(on_device, (staged, fill, evict, prev)):
            np.testing.assert_array_equal(np.asarray(got), want)

    def test_packed_fp16_rows_round_trip(self) -> None:
        rows = np.random.default_rng(3).standard_normal((8, 6)).astype(np.float16)

        packed = pack_fp16(jnp.asarray(rows, jnp.float32))

        self.assertEqual((8, 3), packed.shape)
        np.testing.assert_array_equal(
            np.asarray(packed)[:, 0] & 0xFFFF, rows[:, 0].view(np.uint16)
        )
        np.testing.assert_array_equal(
            np.asarray(unpack_fp16(packed)), rows.astype(np.float32)
        )
