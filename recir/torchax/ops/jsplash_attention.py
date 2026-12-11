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
    """Lower attention on [batch, heads, sequence, head dimension] Q/K/V.

    Return an array shaped like Q. Call the local kernel directly if the trace
    already binds ``torch_dist`` manually or has no GSPMD mesh. Otherwise, wrap
    the kernel on the trace's GSPMD mesh, even if that mesh has only one rank.

    ``shard_mode`` selects the GSPMD layout: ``head`` splits heads, while
    ``batch`` or no preference splits examples. Two head shards of four heads
    each receive two heads and keep the entire batch and sequence.
    """
    if shard_mode not in SHARD_MODES:
        raise ValueError(f"unknown shard_mode {shard_mode!r}")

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


def _validate_batch_shard_size(*, batch_size: int, num_shards: int) -> None:
    """Reject GSPMD batches that would give the Splash shards unequal sizes.

    For example, a two-rank data mesh accepts a batch of two but not one.
    """
    if batch_size % num_shards:
        raise ValueError(
            f"Splash batch size {batch_size} must be divisible by {num_shards} "
            "GSPMD batch shards; pad the batch or use fewer data-parallel ranks"
        )
