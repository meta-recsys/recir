# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The host inputs built by the child process are the ones built in-process."""

import gc
import socket
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import numpy as np
from recir.embedding.sparsecore_host_process import (  # @dep=//recir/embedding:sparsecore_host_child
    HostInputProcess,
)
from recir.embedding.sparsecore_rowwise import _SubTable, host_arrays

_LOCAL, _WORLD, _NUM_SC = 2, 4, 2
_SUBS = [_SubTable("t@0", "t", 0, 300), _SubTable("t@1", "t", 300, 300)]
_LAYOUT = (125, 3, 0)


def preprocess_sparse_dense_matmul_input_from_sparse_tensor(
    indices: Dict[str, np.ndarray],
    values: Dict[str, np.ndarray],
    dense_shapes: Dict[str, np.ndarray],
    **_kwargs: Any,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], SimpleNamespace]:
    """Stands in for JTE's preprocessing: its "CSR input" is the COO input."""
    csr = {
        name: {"samples": indices[name][:, 0], "ids": values[name].astype(np.int64)}
        for name in indices
    }
    return csr, SimpleNamespace(max_ids={n: s[0] for n, s in dense_shapes.items()})


def _config(
    n: int,
) -> Tuple[
    Dict[str, Tuple[int, int]],
    Dict[str, Any],
    None,
    Tuple[Any, Any, Any],
    int,
    int,
    int,
    List[str],
]:
    padded = -(-n // (8 * _NUM_SC)) * 8 * _NUM_SC
    cap = 2 * padded + 1024
    exchange = (
        {"t@0": ["f"], "t@1": ["f"]},
        {"t@0": cap, "t@1": cap},
        {"t@0": _LAYOUT, "t@1": _LAYOUT},
    )
    return (
        {"f": (n, padded)},
        {"f": _SUBS},
        None,
        exchange,
        _LOCAL,
        _WORLD,
        _NUM_SC,
        [],
    )


def _ids(n: int, seed: int) -> Dict[str, np.ndarray]:
    ids = np.random.default_rng(seed).integers(0, 600, size=_LOCAL * n)
    ids[::5] = 499
    return {"f": ids}


class HostInputProcessTest(unittest.TestCase):
    def setUp(self) -> None:
        self.process = HostInputProcess()
        self.addCleanup(self.process.close)
        self.pool = ThreadPoolExecutor(4)
        self.addCleanup(self.pool.shutdown)
        self.fake_jte = __name__

    def _build(self, n: int, seed: int) -> Tuple[Any, ...]:
        return self.process.build(
            ("f", n), lambda: (*_config(n), self.fake_jte), _ids(n, seed)
        )

    def _assert_same(self, got: Any, want: Any) -> None:
        if isinstance(want, np.ndarray):
            self.assertEqual(want.dtype, got.dtype)
            np.testing.assert_array_equal(want, got)
        elif isinstance(want, dict):
            self.assertEqual(sorted(want), sorted(got))
            for k in want:
                self._assert_same(got[k], want[k])
        elif isinstance(want, (tuple, list)):
            self.assertEqual(len(want), len(got))
            for a, b in zip(got, want):
                self._assert_same(a, b)
        elif isinstance(want, SimpleNamespace):
            self._assert_same(vars(got), vars(want))
        else:
            self.assertEqual(want, got)

    def test_matches_the_inputs_built_in_process(self) -> None:
        for n, seed in [(37, 0), (37, 1), (53, 2)]:
            with self.subTest(n=n, seed=seed):
                want = host_arrays(
                    _ids(n, seed), *_config(n), self.pool, sys.modules[__name__]
                )
                self._assert_same(self._build(n, seed), want)

    def test_reuses_a_buffer_once_its_arrays_are_dropped(self) -> None:
        for seed in range(6):
            result = self._build(37, seed)
            del result
            gc.collect()
        self.assertEqual(1, len(self.process._outputs))

    def test_keeps_a_buffer_while_its_arrays_live(self) -> None:
        first = self._build(37, 0)
        second = self._build(37, 1)
        self.assertEqual(2, len(self.process._outputs))
        self.assertFalse(np.shares_memory(first[2]["f"], second[2]["f"]))

    def test_a_child_failure_is_raised(self) -> None:
        self.fake_jte = "recir.embedding.tests.no_such_module"
        with self.assertRaisesRegex(RuntimeError, "ModuleNotFoundError"):
            self._build(37, 0)

    def test_the_child_serves_more_requests_after_a_failure(self) -> None:
        first = self._build(53, 0)
        self.fake_jte = "recir.embedding.tests.no_such_module"
        for seed in range(2):
            with self.assertRaisesRegex(RuntimeError, "ModuleNotFoundError"):
                self._build(37, seed)
        self.fake_jte = __name__
        want = host_arrays(_ids(53, 1), *_config(53), self.pool, sys.modules[__name__])
        self._assert_same(self._build(53, 1), want)
        self._assert_same(
            first,
            host_arrays(_ids(53, 0), *_config(53), self.pool, sys.modules[__name__]),
        )


class HostInputProcessTimeoutTest(unittest.TestCase):
    """A child that stops answering must surface as an error, not a stall."""

    def test_the_reply_socket_carries_a_deadline(self) -> None:
        process = HostInputProcess()
        self.addCleanup(process.close)
        self.assertIsNotNone(
            process._sock.gettimeout(),
            "the reply socket blocks forever, so a wedged child stalls the step",
        )

    def test_a_silent_child_raises_instead_of_blocking(self) -> None:
        process = HostInputProcess()
        self.addCleanup(process.close)
        self.addCleanup(process._sock.close)
        # Stand in a socket nobody answers: the child is alive but mute,
        # which a dead child's EOF would not reproduce.
        mute, _other = socket.socketpair()
        self.addCleanup(mute.close)
        self.addCleanup(_other.close)
        mute.settimeout(0.5)
        process._sock = mute

        with self.assertRaises(RuntimeError) as caught:
            process.build(("f", 37), lambda: (*_config(37), __name__), _ids(37, 0))
        self.assertIn("did not answer", str(caught.exception))

    def test_a_timeout_closes_the_connection_and_rejects_later_builds(self) -> None:
        process = HostInputProcess()
        self.addCleanup(process.close)
        with patch(
            "recir.embedding.sparsecore_host_process._recv", side_effect=TimeoutError
        ):
            with self.assertRaisesRegex(RuntimeError, "did not answer") as caught:
                process.build(("f", 37), lambda: (*_config(37), __name__), _ids(37, 0))
        self.assertEqual(-1, process._sock.fileno())
        self.assertIsNotNone(process._process.poll())
        with patch("recir.embedding.sparsecore_host_process._recv") as recv:
            with self.assertRaises(RuntimeError) as repeated:
                process.build(("f", 53), lambda: (*_config(53), __name__), _ids(53, 1))
        self.assertEqual(str(caught.exception), str(repeated.exception))
        recv.assert_not_called()
