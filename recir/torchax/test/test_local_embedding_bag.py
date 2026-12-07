# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""``RECIR_LOCAL_EMBEDDING_BAG=1`` on 8 spoofed CPU devices: each device pools
and differentiates its own bags, and a batch whose bags do not start at each
device's first id takes the global path."""

import os

# Must be set before jax initializes its CPU backend.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import itertools
import unittest
from typing import Any
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from recir.torchax.gspmd_context import gspmd_mesh_context
from recir.torchax.ops import jaten

_AXIS = "torch_dist"
_IDS, _BAGS, _ROWS, _DIM = 16, 8, 10, 3


def _lengths(rng: np.random.Generator, chips: int, aligned: bool) -> np.ndarray:
    """Bag lengths whose bags cover each device's ids exactly when ``aligned``."""
    if not aligned:
        cuts = np.sort(rng.integers(0, chips * _IDS + 1, chips * _BAGS - 1))
        return np.diff(np.concatenate([[0], cuts, [chips * _IDS]]))
    per_device = []
    for _ in range(chips):
        cuts = np.sort(rng.integers(0, _IDS + 1, _BAGS - 1))
        per_device.append(np.diff(np.concatenate([[0], cuts, [_IDS]])))
    return np.concatenate(per_device)


class LocalEmbeddingBagTest(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(jax.enable_x64(True))
        self.chips: int = len(jax.devices())
        self.assertEqual(self.chips, 8)
        self.mesh: Mesh = Mesh(jax.devices(), (_AXIS,))
        self.enterContext(gspmd_mesh_context(self.mesh, _AXIS, 1, False))

    def _inputs(self, seed: int, aligned: bool, sentinel: bool) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        ends = np.cumsum(_lengths(rng, self.chips, aligned))
        offsets = np.concatenate([[0], ends if sentinel else ends[:-1]])
        num_ids, num_bags = self.chips * _IDS, self.chips * _BAGS
        batch = NamedSharding(self.mesh, P(_AXIS))
        return {
            "weight": jnp.asarray(rng.standard_normal((_ROWS, _DIM)), jnp.float32),
            "indices": jax.device_put(rng.integers(0, _ROWS, num_ids), batch),
            "offsets": jnp.asarray(offsets, jnp.int64),
            "psw": jax.device_put(
                jnp.asarray(rng.standard_normal(num_ids), jnp.float32), batch
            ),
            "cotangent": jnp.asarray(
                rng.standard_normal((num_bags, _DIM)), jnp.float32
            ),
        }

    def _run(
        self, inputs: dict[str, Any], mode: int, sentinel: bool, weighted: bool
    ) -> list[Any]:
        def step(weight: Any, indices: Any, offsets: Any, psw: Any, cot: Any) -> Any:
            psw = psw if weighted else None
            pooled, offset2bag, sizes, maximum = jaten._aten__embedding_bag(
                weight,
                indices,
                offsets,
                mode=mode,
                per_sample_weights=psw,
                include_last_offset=sentinel,
            )
            grad = jaten._aten__embedding_bag_backward(
                cot,
                indices,
                offsets,
                offset2bag,
                sizes,
                maximum,
                _ROWS,
                mode=mode,
                per_sample_weights=psw,
            )
            return pooled, offset2bag, sizes, grad

        keys = ("weight", "indices", "offsets", "psw", "cotangent")
        return list(jax.jit(step)(*(inputs[k] for k in keys)))

    def _compare(self, aligned: bool) -> None:
        for mode, sentinel, weighted in itertools.product(
            (0, 1), (False, True), (False, True)
        ):
            with self.subTest(mode=mode, sentinel=sentinel, weighted=weighted):
                inputs = self._inputs(
                    mode * 4 + sentinel * 2 + weighted, aligned, sentinel
                )
                expected = self._run(inputs, mode, sentinel, weighted)
                with mock.patch.dict(os.environ, {"RECIR_LOCAL_EMBEDDING_BAG": "1"}):
                    actual = self._run(inputs, mode, sentinel, weighted)
                for name, a, e in zip(
                    ("pooled", "offset2bag", "bag_size", "grad"), actual, expected
                ):
                    self.assertEqual(a.dtype, e.dtype, name)
                    np.testing.assert_allclose(a, e, rtol=1e-6, atol=1e-6, err_msg=name)

    def test_aligned_bags_match_the_global_path(self) -> None:
        self._compare(aligned=True)

    def test_misaligned_bags_match_the_global_path(self) -> None:
        self._compare(aligned=False)

    def test_scatter_and_search_above_the_mask_limit(self) -> None:
        with mock.patch.object(jaten, "_LOCAL_BAG_MASK_MAX", 0):
            self._compare(aligned=True)

    def test_aligned_bags_never_run_the_global_path(self) -> None:
        def poisoned(fn: Any) -> Any:
            return lambda *args: jax.tree.map(
                lambda x: x * jnp.nan if jnp.issubdtype(x.dtype, jnp.floating) else x,
                fn(*args),
            )

        env = {"RECIR_LOCAL_EMBEDDING_BAG": "1"}
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(jaten, "_pooled_bags", poisoned(jaten._pooled_bags)),
            mock.patch.object(
                jaten, "_bag_weight_grad", poisoned(jaten._bag_weight_grad)
            ),
        ):
            for aligned in (True, False):
                inputs = self._inputs(0, aligned, sentinel=True)
                pooled, _, _, grad = self._run(inputs, 0, True, False)
                finite = bool(
                    jnp.all(jnp.isfinite(pooled)) & jnp.all(jnp.isfinite(grad))
                )
                self.assertEqual(finite, aligned)


class SumRowsByIdPrecisionTest(unittest.TestCase):
    """`_sum_rows_by_id` picks its branch on `num_ids * n * d`, so one shape
    can take the mask path and a slightly larger one the segment-sum path.

    Both have to accumulate in the same type, or a bf16 table's gradient
    changes precision partway through a run depending only on its shape. The
    existing tests use an f32 weight, where both paths are f32 either way.
    """

    def test_both_branches_accumulate_bf16_rows_the_same_way(self) -> None:
        rng = np.random.default_rng(0)
        num_ids, per_id, dim = 4, 1024, 8
        # Zero-mean and gradient-scale, as a real bag gradient is.
        raw = rng.normal(0.0, 0.01, size=(num_ids * per_id, dim))
        rows = jnp.asarray(raw, jnp.bfloat16)
        ids = jnp.asarray(np.repeat(np.arange(num_ids), per_id), jnp.int32)

        # f64 over the bf16-rounded inputs: the value both paths approximate.
        exact = np.zeros((num_ids, dim), np.float64)
        for i, r in zip(np.asarray(ids), np.asarray(rows, np.float64)):
            exact[i] += r

        with mock.patch.object(jaten, "_LOCAL_BAG_MASK_MAX", 1 << 40):
            masked = np.asarray(jaten._sum_rows_by_id(rows, ids, num_ids), np.float64)
        with mock.patch.object(jaten, "_LOCAL_BAG_MASK_MAX", 0):
            scattered = np.asarray(
                jaten._sum_rows_by_id(rows, ids, num_ids), np.float64
            )

        scale = np.abs(exact).max()
        mask_err = np.abs(masked - exact).max() / scale
        scatter_err = np.abs(scattered - exact).max() / scale
        # One bf16 rounding of a correct sum is ~2**-8; an accumulator that
        # narrows every partial sum is far worse and grows with per_id.
        self.assertLess(
            scatter_err,
            4 * mask_err + 2**-7,
            f"the segment-sum branch is {scatter_err:.2e} against the mask "
            f"branch's {mask_err:.2e}; they are not accumulating alike",
        )
