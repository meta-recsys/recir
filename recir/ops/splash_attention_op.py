# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Define the Torch graph op for Splash attention without importing JAX.

The FX swap uses this op for unmasked, noncausal SDPA. The CPU fallback runs
Torch SDPA; the fake kernel mirrors SDPA's output shape, dtype and device.
The TorchAX lowering in jsplash_attention.py runs the Pallas kernel.

``shard_mode`` selects the layout only if the lowering needs a GSPMD shard_map.
``head`` splits heads, ``batch`` splits examples, and ``none`` leaves the choice
at the GSPMD batch default. A plain jit or an already-manual ``torch_dist``
axis runs the local kernel directly. CPU and Meta ignore the layout hint.
"""

import torch
import torch.nn.functional as F

_LIB = torch.library.Library("recir", "FRAGMENT")

SHARD_MODE_NONE: str = "none"
SHARD_MODE_BATCH: str = "batch"
SHARD_MODE_HEAD: str = "head"
SHARD_MODES: frozenset[str] = frozenset(
    {SHARD_MODE_NONE, SHARD_MODE_BATCH, SHARD_MODE_HEAD}
)

_SCHEMA: str = (
    'splash_attention(Tensor q, Tensor k, Tensor v, str shard_mode="none") -> Tensor'
)
_LIB.define(_SCHEMA)


def _run_sdpa_fallback(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    shard_mode: str = SHARD_MODE_NONE,
) -> torch.Tensor:
    # Match the non-causal, unmasked SDPA that the FX pass replaces.
    return F.scaled_dot_product_attention(q, k, v)


_LIB.impl("splash_attention", _run_sdpa_fallback, "CompositeExplicitAutograd")


@torch.library.register_fake("recir::splash_attention")
def _make_attention_output_placeholder(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    shard_mode: str = SHARD_MODE_NONE,
) -> torch.Tensor:
    # SDPA broadcasts the leading axes. Q supplies the query length, and V
    # supplies the number of channels through which each query is projected.
    leading_shape = torch.broadcast_shapes(q.shape[:-2], k.shape[:-2], v.shape[:-2])
    output_shape = (*leading_shape, q.shape[-2], v.shape[-1])
    if output_shape == q.shape:
        # CPU flash SDPA preserves Q's strides for dense noncontiguous inputs.
        return torch.empty_like(q)
    return q.new_empty(output_shape)
