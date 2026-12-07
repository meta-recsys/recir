# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""``aten.embedding_dense_backward`` of a data-parallel table on 8 spoofed CPU
devices: the table gradient equals a single scatter-add of every device's rows,
whether the devices all-reduce it or gather each other's rows."""

import os

# Must be set before jax initializes its CPU backend.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import unittest
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from parameterized import parameterized
from recir.torchax.ops import jaten

_AXIS = "torch_dist"
_IDS_PER_DEVICE, _DIM = 6, 3


class DenseEmbeddingGradTest(unittest.TestCase):
    def setUp(self) -> None:
        self.assertEqual(len(jax.devices()), 8)
        self.mesh: Mesh = Mesh(jax.devices(), (_AXIS,))

    def _check(self, num_weights: int, scale_grad_by_freq: bool) -> None:
        rng = np.random.default_rng(num_weights)
        num_ids = len(jax.devices()) * _IDS_PER_DEVICE
        # Repeated ids, within a device and across devices.
        indices = rng.integers(0, min(num_weights, 9), num_ids)
        grad = rng.standard_normal((num_ids, _DIM)).astype(np.float32)
        batch = NamedSharding(self.mesh, P(_AXIS))

        def backward(grad: Any, indices: Any) -> Any:
            return jaten._aten_embedding_dense_backward(
                grad,
                indices,
                num_weights,
                padding_idx=2,
                scale_grad_by_freq=scale_grad_by_freq,
            )

        actual = jax.jit(backward)(
            jax.device_put(grad, batch), jax.device_put(indices, batch)
        )
        expected = np.zeros((num_weights, _DIM), np.float32)
        np.add.at(expected, indices, grad)
        if scale_grad_by_freq:
            counts = np.bincount(indices, minlength=num_weights)
            expected /= np.maximum(counts, 1)[:, None]
        expected[2] = 0
        np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-6, atol=1e-6)

    @parameterized.expand([(False,), (True,)])
    def test_small_table_all_reduces(self, scale_grad_by_freq: bool) -> None:
        # 48 rows touched of 16: the devices all-reduce the table.
        self._check(16, scale_grad_by_freq)

    @parameterized.expand([(False,), (True,)])
    def test_large_table_gathers_rows(self, scale_grad_by_freq: bool) -> None:
        # 48 rows touched of 4096: the devices gather each other's rows.
        self._check(4096, scale_grad_by_freq)

    def test_large_table_does_not_all_reduce_the_table(self) -> None:
        num_ids = len(jax.devices()) * _IDS_PER_DEVICE
        hlo = (
            jax.jit(
                lambda g, i: jaten._aten_embedding_dense_backward(g, i, 4096),
                in_shardings=NamedSharding(self.mesh, P(_AXIS)),
            )
            .lower(
                jnp.zeros((num_ids, _DIM), jnp.float32),
                jnp.zeros((num_ids,), jnp.int32),
            )
            .as_text()
        )
        self.assertIn("all_gather", hlo)
        self.assertNotIn("all_reduce", hlo)
