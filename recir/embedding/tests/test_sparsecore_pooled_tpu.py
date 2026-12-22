# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Pooled, weighted SparseCore lookups on one TPU host, against the unpooled
lookup of the same ids: the forward is its weighted bag sums, and one update
from bag gradients equals the update from the gradients fanned out to the
positions. Needs a TPU with SparseCores and JAX TPU Embedding (the TPU runtime
image): skips elsewhere."""

import importlib.util
import unittest

import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from recir.embedding.sparsecore_rowwise import SparseCoreRowwiseTables, SparseCoreTable

_ROWS, _D, _POSITIONS, _BAGS = 4096, 128, 64, 16


def _has_sparsecore_and_jte() -> bool:
    return (
        jax.default_backend() == "tpu"
        and importlib.util.find_spec("jax_tpu_embedding") is not None
    )


@unittest.skipUnless(_has_sparsecore_and_jte(), "needs a TPU and jax_tpu_embedding")
class PooledLookupTest(unittest.TestCase):
    def _tables(self, mesh: Mesh) -> SparseCoreRowwiseTables:
        tables = SparseCoreRowwiseTables(
            [SparseCoreTable("t", _ROWS, _D, ("f",), 0.05)],
            mesh,
            "x",
            eps=1e-3,
            lr=lambda: 0.1,
            max_ids_per_partition=4096,
            max_unique_ids_per_partition=4096,
        )
        tables.initialize({"f": _POSITIONS * jax.device_count()}, {})
        return tables

    def test_pooled_lookup_and_update_match_the_unpooled_ones(self) -> None:
        devices = jax.device_count()
        mesh = Mesh(np.array(jax.devices()), ("x",))
        batch = NamedSharding(mesh, P("x", None))
        rng = np.random.default_rng(0)
        ids = rng.integers(0, _ROWS, devices * _POSITIONS)
        weights = rng.random(ids.size).astype(np.float32)
        # Up to 4 ids per bag: each device's bags fit its positions, the rest pad.
        lengths = rng.integers(0, 5, (devices, _BAGS))
        bag_grad = rng.standard_normal((devices * _BAGS, _D)).astype(np.float32)
        # Each position's global bag, -1 past its device's bags.
        bag_of = np.full((devices, _POSITIONS), -1)
        for d in range(devices):
            local = np.repeat(np.arange(_BAGS), lengths[d])
            bag_of[d, : local.size] = local + d * _BAGS
        bag_of = bag_of.reshape(-1)
        used = bag_of >= 0

        unpooled, pooled = self._tables(mesh), self._tables(mesh)
        for part in ("weights", "momentum"):
            pooled.import_table("t", part, unpooled.export_table("t", part))

        rows = np.asarray(unpooled.lookup({"f": ids})[0])
        (got,) = pooled.lookup(
            {"f": ids}, bags={"f": lengths.reshape(-1)}, weights={"f": weights}
        )
        want = np.zeros((devices * _BAGS, _D), np.float32)
        np.add.at(want, bag_of[used], rows[used] * weights[used, None])
        np.testing.assert_allclose(np.asarray(got), want, rtol=1e-5, atol=1e-6)

        position_grad = np.zeros((ids.size, _D), np.float32)
        position_grad[used] = bag_grad[bag_of[used]] * weights[used, None]
        unpooled.backward(jax.device_put(position_grad, batch), 0)
        pooled.backward(jax.device_put(bag_grad, batch), 0)
        for part in ("weights", "momentum"):
            np.testing.assert_allclose(
                pooled.export_table("t", part),
                unpooled.export_table("t", part),
                rtol=1e-6,
                atol=1e-7,
                err_msg=part,
            )
