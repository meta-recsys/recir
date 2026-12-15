# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The ``recir::splash_attention`` custom op -- the graph handle for Splash.

The FX pass ``recir/passes/flux2/splash_attention_swap.py`` replaces the DiT's stock
SDPA node with ``recir::splash_attention``; this module defines that op's schema,
its ``Meta`` (shape-prop) kernel, and its CPU/eager fallback. The TPU lowering to
the Splash Pallas kernel is registered separately in
``recir/torchax/ops/jsplash_attention.py`` -- the same two-file split ring-shift
uses (``recir/ops/seq_embedding_op.py`` + ``recir/torchax/ops/jseq_embedding.py``),
because the op schema must load in a plain-torch process with no JAX.

Inference only: forward, no autograd. The CPU fallback is stock SDPA -- the exact
op being replaced -- so the op is correct off-TPU and doubles as the parity
reference. ``CompositeExplicitAutograd`` keeps it opaque to ``make_fx`` (one node,
which is what the swap pass matches on).

The legacy ``sharded`` argument is accepted for graph compatibility. It does
not select the TPU lowering; that lowering uses the active trace context.
"""

import torch
import torch.nn.functional as F

_LIB = torch.library.Library("recir", "FRAGMENT")

_SCHEMA = "splash_attention(Tensor q, Tensor k, Tensor v, bool sharded=False) -> Tensor"
_LIB.define(_SCHEMA)


def _run_sdpa_fallback(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sharded: bool = False
) -> torch.Tensor:
    # Match the non-causal, unmasked SDPA that the FX pass replaces.
    return F.scaled_dot_product_attention(q, k, v)


_LIB.impl("splash_attention", _run_sdpa_fallback, "CompositeExplicitAutograd")


@torch.library.register_fake("recir::splash_attention")
def _make_attention_output_placeholder(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sharded: bool = False
) -> torch.Tensor:
    # SDPA broadcasts the leading axes. Q supplies the query length, and V
    # supplies the number of channels through which each query is projected.
    leading_shape = torch.broadcast_shapes(q.shape[:-2], k.shape[:-2], v.shape[:-2])
    output_shape = (*leading_shape, q.shape[-2], v.shape[-1])
    if output_shape == q.shape:
        # CPU flash SDPA preserves Q's strides for dense noncontiguous inputs.
        return torch.empty_like(q)
    return q.new_empty(output_shape)
