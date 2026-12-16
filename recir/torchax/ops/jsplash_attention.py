# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Lower ``recir::splash_attention`` within the active TorchAX trace."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import jax
import jax.numpy as jnp
import torch
from jax.sharding import PartitionSpec
from recir.ops.pallas.splash_attention import splash_attention as _run_splash_kernel
from recir.ops.splash_attention_op import SHARD_MODE_HEAD, SHARD_MODE_NONE, SHARD_MODES
from recir.torchax.gspmd_context import batch_mesh_layout, current_gspmd_mesh_context
from recir.torchax.ops.decorators import op

_AXIS: str = "torch_dist"


@op(torch.ops.recir.splash_attention)
def _lower_splash_attention(
    q: jax.Array, k: jax.Array, v: jax.Array, shard_mode: str = SHARD_MODE_NONE
) -> jax.Array:
    """Lower rank-four Q/K/V with broadcastable batch and head axes.

    For example, Q [2,4,512,128] and K/V [2,1,512,128] produce
    [2,4,512,128], with [2,2,512,128] per shard on a two-rank head mesh.
    Sequence length, head dimension, and dtype must match. An already-manual
    axis uses local shapes; a trace without a mesh calls the kernel directly.
    In GSPMD, ``head`` splits heads; ``batch`` or no preference splits examples.
    """
    if shard_mode not in SHARD_MODES:
        raise ValueError(f"unknown shard_mode {shard_mode!r}")
    if q.shape != k.shape or q.shape != v.shape:
        q, k, v = _broadcast_leading_attention_axes(q=q, k=k, v=v)

    context = current_gspmd_mesh_context()
    if _AXIS in jax.sharding.get_abstract_mesh().manual_axes or context is None:
        return _run_splash_kernel(q=q, k=k, v=v)

    # GSPMD cannot partition the Mosaic kernel, even on a one-rank mesh.
    # Use the trace's mesh from xla_lower.py, not all visible JAX devices.
    mesh = context.mesh
    if shard_mode == SHARD_MODE_HEAD:
        spec = PartitionSpec(None, _AXIS, None, None)
    else:
        _, batch_axis, num_batch_shards = batch_mesh_layout()
        _validate_batch_shard_size(batch_size=q.shape[0], num_shards=num_batch_shards)
        spec = PartitionSpec(batch_axis, None, None, None)

    # The Splash wrapper builds its mask from the device-local heads in Q.
    run_on_attention_shards = cast(
        Callable[[jax.Array, jax.Array, jax.Array], jax.Array],
        jax.shard_map(
            _run_splash_kernel,
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=spec,
            check_vma=False,
        ),
    )
    return run_on_attention_shards(q, k, v)


def _broadcast_leading_attention_axes(
    *, q: jax.Array, k: jax.Array, v: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Expand only singleton batch/head axes before applying a shard layout.

    For example, [4,1,512,128] Q and [1,8,512,128] K/V become [4,8,512,128].
    """
    if not (q.ndim == k.ndim == v.ndim == 4):
        raise ValueError("Splash requires rank-four Q/K/V")
    if not (q.shape[2:] == k.shape[2:] == v.shape[2:]):
        raise ValueError("Splash requires matching Q/K/V sequence and head dimensions")
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError("Splash requires matching Q/K/V dtypes")

    leading_shape = jax.lax.broadcast_shapes(q.shape[:2], k.shape[:2], v.shape[:2])
    shape = (*leading_shape, *q.shape[2:])
    return (
        q if q.shape == shape else jnp.broadcast_to(q, shape=shape),
        k if k.shape == shape else jnp.broadcast_to(k, shape=shape),
        v if v.shape == shape else jnp.broadcast_to(v, shape=shape),
    )


def _validate_batch_shard_size(*, batch_size: int, num_shards: int) -> None:
    """Reject GSPMD batches that would give the Splash shards unequal sizes.

    For example, a two-rank data mesh accepts a batch of two but not one.
    """
    if batch_size % num_shards:
        raise ValueError(
            f"Splash batch size {batch_size} must be divisible by {num_shards} "
            "GSPMD batch shards; pad the batch or use fewer data-parallel ranks"
        )
