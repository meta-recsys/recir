# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Lower ``recir::shard_tp`` using the active RecIR mesh, not raw device order."""

import jax
import recir.ops.shard_tp_op  # noqa: F401 -- defines recir::shard_tp
import torch
from recir.torchax.ops.decorators import op
from recir.torchax.ops.jsharding_marker import apply_sharding_marker


@op(torch.ops.recir.shard_tp)
def _apply_shard_tp(x: jax.Array, dim: int) -> jax.Array:
    """Constrain dim of x on "torch_dist" while retaining the trace's mesh.

    x and the result have shape [S0, ..., Sn], with each Si an activation
    dimension, and the same dtype and values. For [B, L, H, D] = [2, 4, 8, 16],
    dim=2 splits the H attention heads across an automatic "torch_dist" axis
    and replicates B, L and D. For a manual "torch_dist" axis, shard_map owns
    x's local layout and the lowering leaves that layout unchanged.
    """
    return apply_sharding_marker(x=x, dim=dim, should_use_batch_resource=False)
