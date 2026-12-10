# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Share the non-aliasing eager implementation of RecIR sharding markers."""

import torch


def clone_sharding_marker(x: torch.Tensor) -> torch.Tensor:
    """Copy a marker's activation without changing its values or metadata.

    Args:
        x: Activation of shape [S0, ..., Sn], where each Si is an activation
            dimension. For example, [B, H, D] = [2, 8, 16] represents batches,
            attention heads and per-head features. The dtype and device vary
            with the caller.

    Returns:
        A tensor with x's shape, dtype and device, and independent storage.
        Torch's clone preserves strides for non-overlapping dense inputs.
    """
    return x.clone()
