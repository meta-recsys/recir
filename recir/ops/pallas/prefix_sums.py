# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Exact int32 prefix sums with the lane-row scans on the MXU."""

from typing import Any

import jax
import jax.numpy as jnp
from jax._src import config as jax_config
from jax.experimental import pallas as pl

_PREFIX_BLOCK_ROWS = 512


def _lane_prefix_kernel(x_ref: Any, out_ref: Any) -> None:
    """Each row's inclusive prefix sums along its 128 lanes, as one matmul per
    byte with an upper-triangular ones matrix: bytes are exact in bf16, their
    sums exact in f32, and recombining them wraps like int32 addition."""
    lanes = x_ref[...]
    row = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1)
    upper = (row <= col).astype(jnp.bfloat16)
    within = jnp.zeros(lanes.shape, jnp.int32)
    for shift in (0, 8, 16, 24):
        part = lanes >> shift
        if shift < 24:
            part = part & 0xFF
        sums = jnp.dot(
            part.astype(jnp.float32).astype(jnp.bfloat16),
            upper,
            precision=jax.lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        )
        within = within + (sums.astype(jnp.int32) << shift)
    out_ref[...] = within


def int32_cumsum(x: Any) -> Any:
    """``jnp.cumsum`` of an int32 vector, bit for bit.

    XLA scans an [n] vector as a reduce-window over [n / 128, 128] with a
    transposing copy, 150 us for 975k rows; a kernel forms each lane row's prefix
    sums on the MXU (28 us) and only the row totals are scanned. The matmuls stay
    inside the kernel: as XLA dots in the training step they changed how XLA
    compiled its float ops, and with them the training metrics. Other platforms
    the computation is lowered for use ``jnp.cumsum``.

    Under Pallas TPU interpret mode it is ``jnp.cumsum`` outright: there the
    kernel's branch carries an ordered I/O effect that the default branch does
    not, and ``platform_dependent``'s ``cond`` fails to lower.
    """
    if jax_config.pallas_tpu_interpret_mode_context_manager.value is not None:
        return jnp.cumsum(x)
    return jax.lax.platform_dependent(x, tpu=_tpu_int32_cumsum, default=jnp.cumsum)


def _tpu_int32_cumsum(x: Any) -> Any:
    n = x.shape[0]
    rows = -(-max(n, 1) // 128)
    rows = -(-rows // 8) * 8
    block = min(_PREFIX_BLOCK_ROWS, rows)
    rows = -(-rows // block) * block
    lanes = jnp.pad(x.astype(jnp.int32), (0, rows * 128 - n)).reshape(rows, 128)
    with jax.enable_x64(False):
        within = pl.pallas_call(
            _lane_prefix_kernel,
            name="lane_prefix_sums",
            out_shape=jax.ShapeDtypeStruct((rows, 128), jnp.int32),
            grid=(rows // block,),
            in_specs=[pl.BlockSpec((block, 128), lambda i: (i, 0))],
            out_specs=pl.BlockSpec((block, 128), lambda i: (i, 0)),
        )(lanes)
    totals = within[:, -1]
    carry = jnp.cumsum(totals) - totals
    return (within + carry[:, None]).reshape(-1)[:n]
