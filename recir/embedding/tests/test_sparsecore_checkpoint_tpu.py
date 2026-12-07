# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""SparseCore checkpoint import on one TPU host: a table imported chunk by chunk
exports exactly what was imported. Needs a TPU with SparseCores and JAX TPU
Embedding (the TPU runtime image): skips elsewhere."""

import importlib.util
import os
import unittest
from unittest.mock import patch

import jax
import numpy as np
from jax.sharding import Mesh
from recir.embedding.sparsecore_rowwise import SparseCoreRowwiseTables, SparseCoreTable

_ROWS = 1 << 24


def _has_sparsecore_and_jte() -> bool:
    return (
        jax.default_backend() == "tpu"
        and importlib.util.find_spec("jax_tpu_embedding") is not None
    )


@unittest.skipUnless(_has_sparsecore_and_jte(), "needs a TPU and jax_tpu_embedding")
class ImportTest(unittest.TestCase):
    def setUp(self) -> None:
        env = patch.dict(
            os.environ,
            {
                "RECIR_SPARSECORE_SUB_TABLE_ROWS": str(_ROWS // 2),
                # 2 GB of FP16 rows per chunk on an 8-device host: a chunk's
                # transfer is still running when the next chunk is staged.
                "RECIR_SPARSECORE_CKPT_CHUNK_ROWS": str(1 << 19),
            },
        )
        env.start()
        self.addCleanup(env.stop)

    def test_imports_in_chunks_load_every_row(self) -> None:
        tables = SparseCoreRowwiseTables(
            [SparseCoreTable("post", _ROWS, 256, ("f",), 0.05, fp16=True)],
            Mesh(np.array(jax.devices()), ("x",)),
            "x",
            eps=1e-8,
            lr=lambda: 0.01,
            max_ids_per_partition=12288,
            max_unique_ids_per_partition=12288,
        )
        tables.initialize({"f": 4096 * jax.device_count()}, {})
        rows = tables.export_table("post", "weights").shape[0]
        rng = np.random.default_rng(0)
        f32 = np.dtype(np.float32)
        parts = {
            "weights": rng.standard_normal((rows, 256), f32).astype(np.float16),
            "momentum": rng.random((rows, 1), f32),
        }

        for part, values in parts.items():
            tables.import_table("post", part, values)

        for part, values in parts.items():
            np.testing.assert_array_equal(
                tables.export_table("post", part), values, err_msg=part
            )
