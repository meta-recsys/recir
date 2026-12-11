# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import recir.ops.pallas.jagged_hstu_attention as jagged_hstu

_WORLD_SIZE = 2
_LOCAL_PADDED_BATCH = 4
_LOCAL_REAL_BATCH = 3
_LOCAL_TOKENS = 20
_REAL_LENGTHS = ((4, 3, 5), (2, 5, 4))
_PAD_LENGTHS = (8, 9)
_TARGETS = (1, 2, 3, 99, 4, 5, 6, 98)


def _offsets() -> jax.Array:
    lengths: list[int] = []
    for device in range(_WORLD_SIZE):
        lengths.extend(_REAL_LENGTHS[device])
        lengths.append(_PAD_LENGTHS[device])
    return jnp.concatenate(
        (
            jnp.zeros((1,), dtype=jnp.int32),
            jnp.cumsum(jnp.asarray(lengths, dtype=jnp.int32)),
        )
    )


def _device_window(device: int) -> tuple[jax.Array, jax.Array]:
    """A device's offsets and targets as ``on_each_device`` slices them."""
    offsets = _offsets()
    start = device * _LOCAL_PADDED_BATCH
    window = offsets[start : start + _LOCAL_PADDED_BATCH + 1] - offsets[start]
    targets = jnp.asarray(_TARGETS, dtype=jnp.int32)
    return window, targets[start : start + _LOCAL_PADDED_BATCH]


class PallasJaggedHSTUShardingTest(unittest.TestCase):
    def setUp(self) -> None:
        jagged_hstu.set_pad_seqs_per_device(
            real_batch_size=_LOCAL_REAL_BATCH * _WORLD_SIZE,
            padded_batch_size=_LOCAL_PADDED_BATCH * _WORLD_SIZE,
            world_size=_WORLD_SIZE,
        )

    def tearDown(self) -> None:
        jagged_hstu.clear_pad_seqs_per_device()

    def _inputs(self, device: int, **kwargs: int) -> tuple[jax.Array, ...]:
        offsets, targets = _device_window(device)
        return jagged_hstu.device_kernel_inputs(
            offsets,
            targets,
            padded_batch_size=kwargs.get(
                "padded_batch_size", _LOCAL_PADDED_BATCH * _WORLD_SIZE
            ),
        )

    def test_drops_configured_pad_sequences(self) -> None:
        expected = (([0, 4, 7, 12], [1, 2, 3]), ([0, 2, 7, 11], [4, 5, 6]))
        for device, (offsets, targets) in enumerate(expected):
            local_offsets, local_targets = self._inputs(device)
            self.assertEqual(local_offsets.tolist(), offsets)
            self.assertEqual(local_targets.tolist(), targets)

    def test_rejects_an_unconfigured_layout_on_several_devices(self) -> None:
        jagged_hstu.clear_pad_seqs_per_device()
        offsets, targets = _device_window(0)
        with mock.patch.object(
            jagged_hstu.jax, "devices", return_value=[None] * _WORLD_SIZE
        ):
            with self.assertRaisesRegex(RuntimeError, "set_pad_seqs_per_device"):
                jagged_hstu.device_kernel_inputs(
                    offsets,
                    targets,
                    padded_batch_size=_LOCAL_PADDED_BATCH * _WORLD_SIZE,
                )

    def test_rejects_a_batch_other_than_the_configured_one(self) -> None:
        with self.assertRaisesRegex(ValueError, "padding configuration"):
            self._inputs(0, padded_batch_size=_LOCAL_PADDED_BATCH)

    def test_rejects_crossed_sequence_boundaries(self) -> None:
        # Device 0's sequences take 21 rows of its 20.
        bad_offsets = _offsets().at[4].set(_offsets()[4] + 1)
        jagged_hstu.assert_batch_aligned(
            _offsets(), _WORLD_SIZE, _LOCAL_TOKENS * _WORLD_SIZE
        )
        with self.assertRaisesRegex(ValueError, "complete sequences"):
            jagged_hstu.assert_batch_aligned(
                bad_offsets, _WORLD_SIZE, _LOCAL_TOKENS * _WORLD_SIZE
            )
