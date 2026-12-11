# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Define the value-preserving ``recir::shard_tp(x, dim)`` marker without JAX.

The legacy schema declares no input/output alias, so eager and fake kernels
return independent storage. The JAX lowering constrains the selected activation
dimension across the TP mesh axis; the marker's backward passes gradients to x.
"""

import torch
from recir.ops.sharding_marker import clone_sharding_marker

_LIB: torch.library.Library = torch.library.Library("recir", "FRAGMENT")
_SCHEMA: str = "shard_tp(Tensor x, int dim) -> Tensor"
_LIB.define(_SCHEMA)


def _clone_shard_tp(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Copy x without interpreting the lowering-only dimension dim.

    x and the output have shape [S0, ..., Sn], with each Si an activation
    dimension, and the same dtype/device. For [B, H, D] = [2, 8, 16], dim=1
    selects heads only in the JAX lowering. Eager execution preserves values.
    """
    return clone_sharding_marker(x=x)


_LIB.impl("shard_tp", _clone_shard_tp, "CompositeExplicitAutograd")


@torch.library.register_fake("recir::shard_tp")
def _clone_shard_tp_meta(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Copy fake x's [S0, ..., Sn] metadata using the eager kernel's contract."""
    return clone_sharding_marker(x=x)


def _propagate_shard_tp_gradient(
    ctx: object, grad_out: torch.Tensor
) -> tuple[torch.Tensor, None]:
    """Pass the activation gradient through and give dim no gradient.

    grad_out and the returned activation gradient have the forward input's
    shape [S0, ..., Sn], dtype and device. For [B, H, D] = [2, 8, 16], each
    batch/head/feature receives its corresponding output gradient unchanged.
    """
    return grad_out, None


torch.library.register_autograd("recir::shard_tp", _propagate_shard_tp_gradient)
