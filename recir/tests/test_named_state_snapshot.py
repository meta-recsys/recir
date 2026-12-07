# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for bringing named state entries host-ward from device copies."""

import unittest

import jax.numpy as jnp
import torch
from recir.lowering.xla_device_state import XLADeviceStateManager


def _manager() -> XLADeviceStateManager:
    manager = XLADeviceStateManager()
    manager.state_fqns = ["weight", "_lr_dense_buffer", "_lr_iter_buffer"]
    manager.device_state = [
        jnp.arange(2.0),
        jnp.asarray(0.5, dtype=jnp.float32),
        jnp.asarray(7, dtype=jnp.int32),
    ]
    return manager


def _host_state() -> list[torch.Tensor]:
    return [torch.zeros(2), torch.zeros(()), torch.zeros((), dtype=torch.int32)]


class NamedStateSnapshotTest(unittest.TestCase):
    def test_snapshot_holds_only_the_named_entries(self) -> None:
        snapshot = _manager().snapshot_named_state(["_lr_"])

        self.assertEqual([1, 2], sorted(snapshot))

    def test_snapshot_outlives_the_donated_entries(self) -> None:
        manager = _manager()
        flat_state = _host_state()
        snapshot = manager.snapshot_named_state(["_lr_"])
        device_state = manager.device_state
        assert device_state is not None
        for entry in device_state:
            entry.delete()

        manager.copy_snapshot_to_host(flat_state, snapshot)

        self.assertTrue(torch.equal(torch.zeros(2), flat_state[0]))
        self.assertTrue(torch.equal(torch.tensor(0.5), flat_state[1]))
        self.assertTrue(torch.equal(torch.tensor(7, dtype=torch.int32), flat_state[2]))

    def test_snapshot_of_a_host_entry_ignores_later_writes(self) -> None:
        manager = XLADeviceStateManager()
        manager.state_fqns = ["_lr_dense_buffer"]
        entry = torch.tensor(0.5)
        manager.device_state = [entry]
        flat_state = [torch.zeros(())]
        snapshot = manager.snapshot_named_state(["_lr_"])
        entry.fill_(9.0)

        manager.copy_snapshot_to_host(flat_state, snapshot)

        self.assertTrue(torch.equal(torch.tensor(0.5), flat_state[0]))

    def test_named_copy_writes_the_live_entries(self) -> None:
        manager = _manager()
        flat_state = _host_state()

        manager.copy_named_state_to_host(flat_state, ["_lr_iter"])

        self.assertTrue(torch.equal(torch.zeros(()), flat_state[1]))
        self.assertTrue(torch.equal(torch.tensor(7, dtype=torch.int32), flat_state[2]))
