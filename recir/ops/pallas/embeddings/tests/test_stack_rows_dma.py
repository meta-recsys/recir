# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""``stack_rows`` against the zero-padded ``jnp.concatenate``, bit for bit, in
TPU interpret mode on CPU; its kernel under ``jax_enable_x64`` (as production
TPU runs set it) and its TPU lowering."""

import unittest
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.pallas import tpu as pltpu
from recir.ops.pallas.embeddings.stack_rows_dma import stack_rows

_WIDE = {np.dtype(t) for t in (np.float64, np.int64, np.uint64, np.complex128)}


def _blocks(
    rng: Any, sizes: Sequence[tuple[int, int]], width: int
) -> tuple[list[jax.Array], list[int]]:
    blocks = []
    for n, _ in sizes:
        x = rng.standard_normal((n, width)).astype(np.float32)
        x.reshape(-1)[::7] = -0.0  # sign of zero must survive
        blocks.append(jnp.asarray(x))
    return blocks, [r for _, r in sizes]


def _reference(blocks: Sequence[jax.Array], rows: Sequence[int]) -> np.ndarray:
    return np.concatenate(
        [
            np.pad(np.asarray(b), ((0, r - b.shape[0]), (0, 0)))
            for b, r in zip(blocks, rows)
        ]
    )


def _bits(x: Any) -> np.ndarray:
    return np.asarray(x).view(np.uint32)


def _wide_values(jaxpr: Any) -> set[str]:
    """``primitive: aval`` of every 64-bit value in ``jaxpr``, nested included."""
    wide = set()
    for eqn in jaxpr.eqns:
        for var in (*eqn.invars, *eqn.outvars):
            dtype = getattr(getattr(var.aval, "inner_aval", var.aval), "dtype", None)
            # Semaphore refs carry a non-numpy dtype.
            if isinstance(dtype, np.dtype) and dtype in _WIDE:
                wide.add(f"{eqn.primitive.name}: {var.aval}")
        for sub in jax.core.jaxprs_in_params(eqn.params):
            wide |= _wide_values(sub)
    return wide


def _kernel_jaxprs(jaxpr: Any) -> list[Any]:
    """The bodies and index maps of every ``pallas_call`` in ``jaxpr``."""
    found = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "pallas_call":
            found.append(eqn.params["jaxpr"])
            found += [
                m.index_map_jaxpr.jaxpr
                for m in eqn.params["grid_mapping"].block_mappings
            ]
            continue
        for sub in jax.core.jaxprs_in_params(eqn.params):
            found += _kernel_jaxprs(sub)
    return found


def _dma_memory_spaces(jaxpr: Any) -> list[tuple[str, ...]]:
    """The memory spaces of the refs of every DMA started in ``jaxpr``."""
    found = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "dma_start":
            found.append(
                tuple(
                    str(v.aval.memory_space)
                    for v in eqn.invars
                    if hasattr(v.aval, "memory_space")
                )
            )
        for sub in jax.core.jaxprs_in_params(eqn.params):
            found += _dma_memory_spaces(sub)
    return found


class StackRowsTest(unittest.TestCase):
    def test_matches_padded_concat(self) -> None:
        rng = np.random.default_rng(0)
        for sizes, width in (
            # sort_local's stack at 256 rows/host, narrowed.
            ([(148467, 148472), (148467, 148472), (660, 664), (660, 664)], 8),
            # ... and at 640 rows/host: several DMAs per block.
            (
                [
                    (364419, 364424),
                    (364419, 364424),
                    (1620, 1624),
                    (1620, 1624),
                    (1620, 1624),
                ],
                8,
            ),
            ([(81, 88)], 256),
            ([(13, 16), (7, 8), (21, 24), (16, 16), (0, 8), (3, 8)], 256),
            ([(32768, 32768), (32769, 32776)], 128),
            ([(5, 8), (8, 16)], 40),
        ):
            blocks, rows = _blocks(rng, sizes, width)
            with pltpu.force_tpu_interpret_mode():
                got = jax.jit(lambda *b, rows=rows: stack_rows(b, rows))(*blocks)
            want = _reference(blocks, rows)
            self.assertEqual(got.shape, want.shape)
            self.assertEqual(got.dtype, jnp.float32)
            np.testing.assert_array_equal(_bits(got), _bits(want), str(sizes))

    def test_int32(self) -> None:
        blocks = [
            jnp.arange(21 * 128, dtype=jnp.int32).reshape(21, 128),
            -jnp.ones((9, 128), jnp.int32),
        ]
        with pltpu.force_tpu_interpret_mode():
            got = jax.jit(lambda *b: stack_rows(b, [24, 16]))(*blocks)
        np.testing.assert_array_equal(np.asarray(got), _reference(blocks, [24, 16]))

    def test_bfloat16_in_16_row_tiles(self) -> None:
        rng = np.random.default_rng(1)
        blocks = [
            jnp.asarray(rng.standard_normal((n, 256)), jnp.bfloat16)
            for n in (37, 16, 5000)
        ]
        rows = [48, 16, 5008]
        with pltpu.force_tpu_interpret_mode():
            got = jax.jit(lambda *b: stack_rows(b, rows))(*blocks)
        want = _reference(blocks, rows)
        self.assertEqual(got.dtype, jnp.bfloat16)
        np.testing.assert_array_equal(
            np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16)
        )

    def test_rejects_unaligned_rows_and_8_bit(self) -> None:
        x = jnp.zeros((5, 128), jnp.float32)
        with self.assertRaisesRegex(ValueError, "multiple of 8"):
            stack_rows([x], [6])
        with self.assertRaisesRegex(ValueError, "multiple of 8"):
            stack_rows([x, x], [8, 0])
        with self.assertRaisesRegex(ValueError, "multiple of 16"):
            stack_rows([x.astype(jnp.bfloat16)], [8])
        with self.assertRaisesRegex(ValueError, "16- or 32-bit"):
            stack_rows([x.astype(jnp.int8)], [8])

    def test_no_64_bit_values_under_x64(self) -> None:
        blocks = [jnp.zeros((364419, 256), jnp.float32), jnp.zeros((1620, 256))]
        with jax.enable_x64(True):
            jaxpr = jax.make_jaxpr(lambda *b: stack_rows(b, [364424, 1624]))(
                *blocks
            ).jaxpr
        kernels = _kernel_jaxprs(jaxpr)
        self.assertTrue(kernels)
        for kernel in kernels:
            self.assertEqual(_wide_values(kernel), set(), kernel)

    def test_every_dma_goes_through_vmem(self) -> None:
        """No HBM -> HBM DMA, the path that ran at about 66 GB/s on TPU."""
        blocks = [jnp.zeros((364419, 256), jnp.float32), jnp.zeros((1620, 256))]
        jaxpr = jax.make_jaxpr(lambda *b: stack_rows(b, [364424, 1624]))(*blocks)
        (kernel,) = [k for k in _kernel_jaxprs(jaxpr.jaxpr) if k.eqns]
        spaces = _dma_memory_spaces(kernel)
        self.assertTrue(spaces)
        for refs in spaces:
            self.assertEqual(sum("vmem" in r.lower() for r in refs), 1, refs)

    def test_tpu_lowering(self) -> None:
        """At sort_local's 640 rows/host stack: one Mosaic kernel and no
        concatenate of full-size rows, also under x64."""
        shapes = [(364419, 256), (364419, 256), (1620, 256), (1620, 256)]
        rows = [364424, 364424, 1624, 1624]
        blocks = [jax.ShapeDtypeStruct(s, jnp.float32) for s in shapes]
        for x64 in (False, True):
            with jax.enable_x64(x64):
                text = (
                    jax.jit(lambda *b: stack_rows(b, rows))
                    .trace(*blocks)
                    .lower(lowering_platforms=("tpu",))
                    .as_text()
                )
            self.assertIn("stack_rows_dma", text)
            self.assertIn("tpu_custom_call", text)
            for line in text.splitlines():
                if "stablehlo.concatenate" in line:
                    self.assertNotIn("364", line)
