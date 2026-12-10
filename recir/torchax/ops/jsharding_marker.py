# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Share sharding constraints without equating hybrid batch and TP resources."""

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from recir.torchax.gspmd_context import current_gspmd_mesh_context

_TP_AXIS: str = "torch_dist"


def apply_sharding_marker(
    x: jax.Array, dim: int, *, should_use_batch_resource: bool
) -> jax.Array:
    """Constrain an activation dimension on the active trace's mesh.

    Args:
        x: Activation of shape [S0, ..., Sn], with each Si an activation
            dimension; dtype follows the caller and devices follow the mesh.
            For [B, L, H, D] = [2, 4, 8, 16], dim=2 selects attention heads.
        dim: Static dimension index, including Python-style negative indices.
        should_use_batch_resource: Select the context's batch resource for the legacy
            batch marker. TP always selects only "torch_dist", even when the
            context's batch resource includes both data and TP/FSDP axes.

    Returns:
        An array with x's shape, dtype and values. Automatic mesh axes receive
        a constraint. shard_map owns the local layout for manual axes, so
        those axes receive no new constraint. Without a context, the legacy
        full-world "torch_dist" mesh remains the fallback.
    """
    if not -x.ndim <= dim < x.ndim:
        raise IndexError(f"sharding dimension {dim} is invalid for rank {x.ndim}")
    context = current_gspmd_mesh_context()
    resource = (
        context.batch_axis_resource
        if context is not None and should_use_batch_resource
        else _TP_AXIS
    )
    axes = (resource,) if isinstance(resource, str) else tuple(resource)
    manual_axes = jax.sharding.get_abstract_mesh().manual_axes
    automatic_axes = tuple(axis for axis in axes if axis not in manual_axes)
    if not automatic_axes:
        return x
    resource = automatic_axes[0] if len(automatic_axes) == 1 else automatic_axes
    spec = PartitionSpec(
        *(resource if index == dim % x.ndim else None for index in range(x.ndim))
    )
    mesh = context.mesh if context is not None else Mesh(jax.devices(), (_TP_AXIS,))
    return jax.lax.with_sharding_constraint(x, NamedSharding(mesh, spec))
