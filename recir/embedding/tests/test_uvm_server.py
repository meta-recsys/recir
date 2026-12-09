# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The window server (a child process) against in-process planners, over a run of
steps with the trainer's install and write-back protocol simulated on host
windows: replies, fills (staged or from the previous install's evicted rows),
evictions, the values written back, and every row's value at the end."""

import collections
import gc
import os
import signal
import threading
import time
import unittest
from typing import Any, Deque, List, Optional, Tuple
from unittest import mock

import numpy as np
from recir.embedding.uvm_server import (  # @dep=//recir/embedding:uvm_server
    host_rows,
    Staged,
    WindowConfig,
    WindowServer,
)
from recir.embedding.uvm_window import pack_views, WindowPlanner


def _copy(x: Staged, width: int) -> Tuple[Any, ...]:
    """One device's install inputs, copied out of the server's buffer as the trainer
    transfers them: (staged rows, fill slots, evict slots, previous fills, reply)."""
    return (*pack_views(x.packed.copy(), x.cap, x.prev_cap, width), x.reply.copy())


class _Run:
    """``devices`` windows of one stack, planned ``ahead`` steps before their
    installs (RECIR_UVM_AHEAD): each request carries the evicted values of the
    install ``ahead`` steps before its own."""

    def __init__(
        self,
        test: unittest.TestCase,
        devices: int = 3,
        rows: int = 20000,
        w_sc: int = 3000,
        width: int = 8,
        world: int = 4,
        cap: int = 2048,
        prev_cap: int = 1024,
        seed: int = 0,
    ) -> None:
        self.test = test
        self.rng = np.random.default_rng(seed)
        self.devices, self.rows, self.w_sc, self.width = devices, rows, w_sc, width
        self.world, self.cap = world, cap
        self.num_sc = 2
        self.shard_size = rows // self.num_sc
        configs, fds = [], []
        self.hosts: List[np.ndarray] = []
        self.refs: List[WindowPlanner] = []
        for _ in range(devices):
            fd, host = host_rows(rows, width)
            host[:] = self.rng.integers(
                0, 2**32, size=(rows, width), dtype=np.dtype("uint64")
            )
            configs.append(
                WindowConfig(
                    rows, self.num_sc, self.shard_size, w_sc, width, prev_cap=prev_cap
                )
            )
            fds.append(fd)
            self.hosts.append(host)
            self.refs.append(WindowPlanner(rows, self.num_sc, self.shard_size, w_sc))
        self.server = WindowServer(configs, fds, 4)
        test.addCleanup(self.server.close)
        self.windows = [
            np.zeros((self.num_sc * w_sc, width), np.uint32) for _ in range(devices)
        ]
        # Every row's value: its first host value, plus one per step requesting it.
        self.truth = [h.copy() for h in self.hosts]
        self.popular = self.rng.zipf(1.2, size=200000) % rows
        # Evicted values of installs no request carried yet, oldest first.
        self.owed: Deque[List[np.ndarray]] = collections.deque()
        self.prev_out: List[Optional[np.ndarray]] = [None] * devices
        self.planned: dict = {}
        self.prev_fills = 0

    def request(self, step: int, big: bool = False) -> None:
        requests = []
        for _ in range(self.devices):
            r = np.full(self.world * self.cap, -1, np.int32)
            if big:
                ids = self.rng.integers(0, self.rows, size=self.world * self.cap)
            else:
                ids = self.rng.choice(self.popular, size=1500)
            ids = np.unique(ids).astype(np.int32)
            r[: ids.size] = ids
            requests.append(self.rng.permutation(r))
        written = self.owed.popleft() if self.owed else None
        staged, _ = self.server.plan(step, requests, written)
        # Copy the install inputs and drop the views at once, as the trainer does:
        # the server then reuses the buffer for a later plan.
        copies = [_copy(x, self.width) for x in staged]
        counts = [(x.fills, x.evicts) for x in staged]
        del staged
        gc.collect()
        plans = [ref.plan(step, r) for ref, r in zip(self.refs, requests)]
        self.planned[step] = (requests, copies, counts, plans)

    def install(self, step: int) -> None:
        requests, copies, counts, plans = self.planned.pop(step)
        outs = []
        for i, (inputs, (fills, evicts), plan) in enumerate(zip(copies, counts, plans)):
            staged, fill, evict, (src, slot), reply = inputs
            t = self.test
            t.assertEqual(
                (plan.fill_slots.size, plan.evict_slots.size), (fills, evicts)
            )
            np.testing.assert_array_equal(reply, plan.reply)
            np.testing.assert_array_equal(evict[:evicts], plan.evict_slots)
            # Fills from the previous install's evicted rows have -1 in the fill
            # slots; together the two lists are the plan's fills.
            main, moved = fill[:fills] >= 0, slot >= 0
            np.testing.assert_array_equal(fill[:fills][main], plan.fill_slots[main])
            np.testing.assert_array_equal(np.sort(slot[moved]), plan.fill_slots[~main])
            t.assertTrue((fill[fills:] == -1).all() and (src[~moved] == -1).all())
            window = self.windows[i]
            out = window[evict[:evicts]].copy()
            window[fill[:fills][main]] = staged[:fills][main]
            if moved.any():
                prev_out = self.prev_out[i]
                assert prev_out is not None
                window[slot[moved]] = prev_out[src[moved]]
                self.prev_fills += int(moved.sum())
            # Every filled row comes in with its latest value.
            np.testing.assert_array_equal(
                window[plan.fill_slots], self.truth[i][plan.fill_rows]
            )
            valid = requests[i] >= 0
            shard = requests[i][valid] // self.shard_size
            window[np.unique(shard * self.w_sc + reply[valid])] += np.uint32(1)
            self.truth[i][np.unique(requests[i][valid])] += np.uint32(1)
            outs.append(out)
            self.prev_out[i] = out
        self.owed.append(outs)

    def finish(self) -> None:
        """Write back every eviction owed; host rows overwritten by the windows'
        rows are then every row's latest value."""
        while self.owed:
            self.server.flush(self.owed.popleft())
        state = self.server.state()
        for i in range(self.devices):
            np.testing.assert_array_equal(state[i], self.refs[i].row_of_slot)
            rows = self.hosts[i].copy()
            held = state[i] >= 0
            rows[state[i][held]] = self.windows[i][held]
            np.testing.assert_array_equal(rows, self.truth[i])


class WindowServerTest(unittest.TestCase):
    def _run(self, steps: int, ahead: int, big_every: int = 0, **kw: Any) -> _Run:
        run = _Run(self, **kw)
        for step in range(1, ahead):
            run.request(step)
        for step in range(1, steps + 1):
            later = step + ahead - 1
            if later <= steps:
                run.request(later, big=bool(big_every) and later % big_every == 0)
            run.install(step)
        run.finish()
        return run

    def test_plans_one_step_ahead(self) -> None:
        self._run(steps=40, ahead=1)

    def test_a_stopped_server_fails_the_call_after_the_deadline(self) -> None:
        with mock.patch.dict(os.environ, {"RECIR_UVM_SERVER_TIMEOUT": "2"}):
            run = _Run(self, devices=1)
        run.request(1)
        pid = run.server._process.pid
        os.kill(pid, signal.SIGSTOP)
        # The timeout kills the child; continue it only if it is still there.
        self.addCleanup(
            lambda: run.server._process.poll() is None and os.kill(pid, signal.SIGCONT)
        )
        errors: List[BaseException] = []

        def call() -> None:
            try:
                run.request(2)
            except RuntimeError as e:
                errors.append(e)

        thread = threading.Thread(target=call, daemon=True)
        thread.start()
        thread.join(30)

        self.assertFalse(thread.is_alive(), "the call is still waiting")
        self.assertEqual(len(errors), 1)
        self.assertIn("RECIR_UVM_SERVER_TIMEOUT", str(errors[0]))
        # The child is gone, and a later call (here a checkpoint's `state`) fails
        # at once with the same error rather than reading the late reply.
        self.assertIsNotNone(run.server._process.poll())
        start = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "RECIR_UVM_SERVER_TIMEOUT"):
            run.server.state()
        self.assertLess(time.monotonic() - start, 1)

    def test_a_server_that_fails_its_setup_reports_why(self) -> None:
        # A pipe cannot be mapped as host rows: the child sends its traceback in
        # answer to a message that takes no reply, and exits.
        read, write = os.pipe()
        self.addCleanup(os.close, write)
        server = WindowServer([WindowConfig(16, 2, 8, 4, 2)], [read], 1)
        self.addCleanup(server.close)
        os.close(read)
        server._process.wait(timeout=60)

        with self.assertRaisesRegex(
            RuntimeError, r"(?s)window server exited.*Traceback"
        ):
            server.plan(1, [np.full(4, -1, np.int32)], None)

    def test_a_dead_server_is_named_in_the_error(self) -> None:
        run = _Run(self, devices=1)
        run.request(1)
        run.server._process.kill()
        run.server._process.wait()

        with self.assertRaisesRegex(RuntimeError, "window server exited"):
            run.request(2)

    def test_plans_two_steps_ahead(self) -> None:
        run = self._run(steps=40, ahead=2)
        # Some fills come from the previous install's evicted rows.
        self.assertGreater(run.prev_fills, 0)

    def test_previous_fills_beyond_their_cap_grow_it(self) -> None:
        self._run(steps=30, ahead=2, prev_cap=16, seed=3)

    def test_install_sizes_grow_and_shrink_back(self) -> None:
        self._run(
            steps=24, ahead=2, rows=60000, w_sc=12000, cap=4096, big_every=3, seed=5
        )

    def test_many_devices_and_wide_rows(self) -> None:
        self._run(
            steps=12,
            ahead=2,
            devices=16,
            rows=200000,
            w_sc=40000,
            width=128,
            world=16,
            cap=8192,
            seed=1,
        )

    def test_state_before_the_plans_made_ahead(self) -> None:
        run = _Run(self)
        # Install plans until one evicts rows in every window; make it, not install it.
        for step in range(1, 100):
            run.request(step)
            _, _, counts, plans = run.planned[step]
            if all(evicts for _, evicts in counts):
                break
            run.install(step)
        else:
            self.fail("no plan evicted rows")

        installed = run.server.state(after=step - 1)
        latest = run.server.state()

        for i, (ref, plan) in enumerate(zip(run.refs, plans)):
            np.testing.assert_array_equal(latest[i], ref.row_of_slot)
            window = installed[i]
            # The rows the plan puts in empty slots are not held yet; the rows it
            # evicts still are.
            fill_only = plan.fill_slots[~np.isin(plan.fill_slots, plan.evict_slots)]
            self.assertTrue((window[fill_only] == -1).all())
            np.testing.assert_array_equal(window[plan.evict_slots], plan.evict_rows)
            rest = np.ones(window.size, bool)
            rest[plan.fill_slots] = False
            rest[plan.evict_slots] = False
            np.testing.assert_array_equal(window[rest], latest[i][rest])

    def test_reset_forgets_every_windows_rows(self) -> None:
        run = _Run(self)
        run.request(1)
        run.install(1)

        run.server.reset()

        for rows in run.server.state():
            self.assertTrue((rows == -1).all())
        # Planning starts over: the next plan fills every row it is asked for.
        requests = [np.arange(64, dtype=np.int32)] * run.devices
        staged, _ = run.server.plan(2, requests, None)
        self.assertEqual([64] * run.devices, [x.fills for x in staged])
        self.assertEqual([0] * run.devices, [x.evicts for x in staged])
