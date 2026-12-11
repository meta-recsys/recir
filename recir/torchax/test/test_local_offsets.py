# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The shard_map jagged lowerings slice their local offsets from replicated
global offsets. Results (forward and gradients) must equal the per-device
kernels on offsets rebuilt from each device's own lengths, bit for bit, and the
offsets must not move through an all-to-all or a collective-permute."""

import os

# Must be set before jax initializes its backend.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import unittest
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import recir.lowering.fbgemm_fallback  # noqa: F401
import recir.ops.jagged_ops  # noqa: F401
from jax.experimental import enable_x64
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from recir.torchax.ops.jagged_ops import (
    _device_offsets,
    _jax_concat_2d_jagged,
    _jax_dense_to_jagged_forward_impl,
    _jax_jagged_to_padded_dense_forward,
    _jax_replace_last_n_jagged,
    _jax_split_2d_jagged,
    _recir_concat_2d_jagged_with_output_size,
    _recir_dense_to_jagged,
    _recir_jagged_to_padded_dense,
    _recir_replace_last_n_jagged,
    _recir_split_2d_jagged,
)

_COLLECTIVES = ("all-to-all", "collective-permute")


def _bits(x: Any) -> np.ndarray:
    x = np.asarray(x)
    if x.dtype == np.float32:
        return x.view(np.uint32)
    return x


class LocalOffsetsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.w = len(jax.devices())
        if self.w < 2:
            self.skipTest("need >= 2 jax devices")
        self.mesh = Mesh(jax.devices(), ("torch_dist",))

    def _lengths(self, rng: Any, per_device: int, cap: int) -> np.ndarray:
        """Per-device lengths whose local sums fit the per-device capacity."""
        out = []
        for d in range(self.w):
            x = rng.integers(0, cap // per_device + 3, per_device)
            x = np.minimum(x, cap // per_device)
            x[d % per_device] = 0
            out.append(x)
        return np.concatenate(out)

    def _program(self, n: int, cap: int, cap_r: int) -> Any:
        """All five lowerings, wired the way the model uses them, as a function
        of (values, values_right, dense, lengths, lengths_right). Offsets are
        built in the graph from batch-sharded lengths like fbgemm_fallback's
        complete cumsum, so GSPMD picks their sharding as it does on TPU."""
        w = self.w

        def offsets_of(lengths: Any) -> Any:
            cumsum = jnp.cumsum(lengths.astype(jnp.int32)).astype(lengths.dtype)
            return jnp.concatenate([jnp.zeros(1, lengths.dtype), cumsum])

        def program(
            values: Any, values_r: Any, dense: Any, lengths: Any, lengths_r: Any
        ) -> Any:
            o = offsets_of(lengths)
            o_r = offsets_of(lengths_r)
            padded = _recir_jagged_to_padded_dense(values, [o], [n], 0.0)
            jagged, _ = _recir_dense_to_jagged(dense * padded, [o], w * cap)
            both = _recir_concat_2d_jagged_with_output_size(
                jagged, o, values_r, o_r, w * (cap + cap_r)
            )
            left, right = _recir_split_2d_jagged(both, o, o_r, w * cap, w * cap_r)
            replaced = _recir_replace_last_n_jagged(left, o, right, o_r)
            return (replaced * replaced).sum() + (right * 3.0).sum(), (
                padded,
                jagged,
                both,
                left,
                right,
                replaced,
            )

        return program

    def _reference(self, n: int, cap: int, cap_r: int) -> Any:
        """``_program`` as each device's kernels on its own shard, with local
        offsets rebuilt from that device's lengths (the cumsum form)."""
        w = self.w

        def program(
            values: Any, values_r: Any, dense: Any, lengths: Any, lengths_r: Any
        ) -> Any:
            per_device = lengths.shape[0] // w
            outs = []
            for d in range(w):
                batch = slice(d * per_device, (d + 1) * per_device)
                o, o_r = (
                    jnp.concatenate([jnp.zeros(1, x.dtype), jnp.cumsum(x[batch])])
                    for x in (lengths, lengths_r)
                )
                v = values[d * cap : (d + 1) * cap]
                v_r = values_r[d * cap_r : (d + 1) * cap_r]
                padded = _jax_jagged_to_padded_dense_forward(v, [o], [n])
                jagged = _jax_dense_to_jagged_forward_impl(
                    dense[batch] * padded, [o], cap
                )
                both = _jax_concat_2d_jagged(jagged, o, v_r, o_r, cap + cap_r)
                left, right = _jax_split_2d_jagged(both, o, o_r, cap, cap_r)
                replaced = _jax_replace_last_n_jagged(left, o, right, o_r)
                outs.append((padded, jagged, both, left, right, replaced))
            aux = tuple(jnp.concatenate(parts) for parts in zip(*outs))
            return (aux[5] * aux[5]).sum() + (aux[4] * 3.0).sum(), aux

        return program

    def _run(self, args: tuple[Any, ...], program: Any) -> Any:
        fn = jax.jit(jax.value_and_grad(program, argnums=(0, 1, 2), has_aux=True))
        (value, aux), grads = fn(*args)
        hlo = fn.lower(*args).compile().as_text()
        return value, aux, grads, hlo

    def test_matches_per_device_kernels_without_offset_reshard(self) -> None:
        rng = np.random.default_rng(0)
        per_device, n, d, cap, cap_r = 5, 12, 16, 48, 8
        b = self.w * per_device
        batch = NamedSharding(self.mesh, P("torch_dist"))
        with enable_x64():
            for dtype in (jnp.int64, jnp.int32):
                lengths = self._lengths(rng, per_device, cap)
                lengths_r = self._lengths(rng, per_device, cap_r)
                args = tuple(
                    jax.device_put(x, batch)
                    for x in (
                        jnp.asarray(
                            rng.standard_normal((self.w * cap, d)), jnp.float32
                        ),
                        jnp.asarray(
                            rng.standard_normal((self.w * cap_r, d)), jnp.float32
                        ),
                        jnp.asarray(rng.standard_normal((b, n, d)), jnp.float32),
                        jnp.asarray(lengths, dtype),
                        jnp.asarray(lengths_r, dtype),
                    )
                )
                want = self._run(args, self._reference(n, cap, cap_r))
                got = self._run(args, self._program(n, cap, cap_r))
                # The scalar loss is a cross-device sum whose order follows the
                # compiled program, so compare the tensors and their gradients.
                # The reference's slices transpose to zero-padded adds, which
                # turn -0.0 gradients into +0.0, so gradients compare by value.
                for g, r in zip(jax.tree.leaves(got[1]), jax.tree.leaves(want[1])):
                    self.assertEqual(g.dtype, r.dtype)
                    self.assertEqual(g.shape, r.shape)
                    np.testing.assert_array_equal(_bits(g), _bits(r))
                for g, r in zip(jax.tree.leaves(got[2]), jax.tree.leaves(want[2])):
                    self.assertEqual(g.dtype, r.dtype)
                    np.testing.assert_array_equal(
                        _bits(np.asarray(g) + 0.0), _bits(np.asarray(r) + 0.0)
                    )
                # The forward is not trivially zero, so equality means something.
                self.assertTrue(np.abs(np.asarray(want[1][5])).sum() > 0)
                found = [c for c in _COLLECTIVES if f"{c}(" in got[3]]
                self.assertFalse(found, found)

    def test_device_offsets_equal_cumsum_of_local_lengths(self) -> None:
        rng = np.random.default_rng(1)
        per_device = 6
        with enable_x64():
            for dtype in (jnp.int64, jnp.int32):
                lengths = jnp.asarray(rng.integers(0, 9, self.w * per_device), dtype)
                offsets = jnp.concatenate([jnp.zeros(1, dtype), jnp.cumsum(lengths)])
                sharded: Callable[..., Any] = jax.shard_map(
                    lambda o: _device_offsets(o, per_device)[None],
                    mesh=self.mesh,
                    in_specs=P(),
                    out_specs=P("torch_dist"),
                    check_vma=False,
                )
                got = sharded(offsets)
                for d in range(self.w):
                    local = lengths[d * per_device : (d + 1) * per_device]
                    want = jnp.concatenate([jnp.zeros(1, dtype), jnp.cumsum(local)])
                    self.assertEqual(got.dtype, want.dtype)
                    np.testing.assert_array_equal(np.asarray(got[d]), want)
