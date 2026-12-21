# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Per-layer activation checkpointing of GR's HSTU layers on TorchTPU.

Each ``STULayer`` saves its input and the Pallas attention output (see
``attention.py``) and recomputes the rest in backward.
Its output dropout cannot stay ``F.dropout``: a recomputed random op has to
replay the forward's RNG state, and AOTAutograd's replay
(``run_and_save_rng_state``) has no TPU backend. The layers draw a keyed mask
instead, a hash of (step seed, layer, element), so the recompute redraws the
same mask; GR's Triton kernels and recir's ``DropoutPRNGTransform`` do the
same with a seed.
"""

import functools

import torch
from generative_recommenders.modules.stu import STU, STULayer, STUStack
from generative_recommenders.ops.hstu_compute import hstu_preprocess_and_attention
from generative_recommenders.ops.layer_norm import layer_norm
from generative_recommenders.ops.mm import addmm
from generative_recommenders.ops.pytorch.pt_hstu_linear import pytorch_norm_mul_dropout
from recir.examples.dlrmv3.torchtpu import attention
from torch.utils.checkpoint import (
    checkpoint,
    CheckpointPolicy,
    create_selective_checkpoint_contexts,
)

# lowbias32 (Wellons' hash-prospector), as signed int32.
_MUL1 = 0x7FEB352D
_MUL2 = 0x846CA68B - (1 << 32)
_GOLDEN = 0x9E3779B9 - (1 << 32)
_MASK_BITS = 24

# The Pallas attention forward of attention.py, in any op namespace. Saving all
# of a layer's activations runs out of HBM at 512 rows per device.
_SAVED_OP = "::hstu_attention_fwd"


def _save_policy(
    ctx: object, op: torch._ops.OpOverload, *args: object, **kwargs: object
) -> CheckpointPolicy:
    if op.name().endswith(_SAVED_OP):
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def _mix32(h: torch.Tensor) -> torch.Tensor:
    # `>>` is arithmetic on int32; the masks make it logical.
    h = h ^ ((h >> 16) & 0xFFFF)
    h = h * _MUL1
    h = h ^ ((h >> 15) & 0x1FFFF)
    h = h * _MUL2
    return h ^ ((h >> 16) & 0xFFFF)


def keyed_dropout(
    x: torch.Tensor, p: float, seed: torch.Tensor, salt: int
) -> torch.Tensor:
    """Inverted dropout of ``x`` whose keep mask is a function of ``seed`` (a
    0-d int32 tensor), ``salt`` and the element index only."""
    if p == 0.0:
        return x
    index = torch.arange(x.numel(), dtype=torch.int32, device=x.device).view(x.shape)
    key = _mix32(seed * _GOLDEN + salt)
    bits = _mix32(index ^ key) & ((1 << _MASK_BITS) - 1)
    keep = bits >= round(p * (1 << _MASK_BITS))
    return torch.where(keep, x / (1.0 - p), torch.zeros_like(x))


def train_forward(
    layer: STULayer,
    salt: int,
    seed: torch.Tensor,
    x: torch.Tensor,
    x_lengths: torch.Tensor,
    x_offsets: torch.Tensor,
    max_seq_len: int,
    num_targets: torch.Tensor,
    max_kv_caching_len: int = 0,
    kv_caching_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """``STULayer.forward`` for training with GR's PyTorch kernels, with the
    output dropout keyed."""
    if max_kv_caching_len or kv_caching_lengths is not None:
        raise NotImplementedError("activation checkpointing is for training")
    if attention.uvqk_attention is not None:
        u, attn = _uvqk_preprocess_and_attention(
            layer, x, x_offsets, max_seq_len, num_targets
        )
    else:
        u, attn, _, _ = hstu_preprocess_and_attention(
            x=x,
            norm_weight=layer._input_norm_weight.to(x.dtype),
            norm_bias=layer._input_norm_bias.to(x.dtype),
            norm_eps=1e-6,
            num_heads=layer._num_heads,
            attn_dim=layer._attention_dim,
            hidden_dim=layer._hidden_dim,
            uvqk_weight=layer._uvqk_weight.to(x.dtype),
            uvqk_bias=layer._uvqk_beta.to(x.dtype),
            max_seq_len=max_seq_len,
            seq_offsets=x_offsets,
            attn_alpha=layer._attn_alpha,
            causal=layer._causal,
            num_targets=num_targets if layer._target_aware else None,
            max_attn_len=layer._max_attn_len,
            contextual_seq_len=layer._contextual_seq_len,
            recompute_uvqk_in_backward=False,
            recompute_normed_x_in_backward=False,
            sort_by_length=layer._sort_by_length,
            kernel=layer.hammer_kernel(),
            min_full_attn_seq_len=layer._min_full_attn_seq_len,
        )
    y = pytorch_norm_mul_dropout(
        x=attn,
        u=u,
        weight=layer._output_norm_weight.to(x.dtype),
        bias=layer._output_norm_bias.to(x.dtype),
        eps=1e-6,
        dropout_ratio=0.0,
        training=False,
        concat_u=True,
        concat_x=True,
        group_norm=layer._use_group_norm,
        num_heads=layer._num_heads,
        linear_dim=layer._hidden_dim,
    )
    p = layer._output_dropout_ratio if layer.training else 0.0
    y = keyed_dropout(y, p, seed, salt)
    return torch.addmm(x, y, layer._output_weight.to(x.dtype)).to(x.dtype)


def _uvqk_preprocess_and_attention(
    layer: STULayer,
    x: torch.Tensor,
    x_offsets: torch.Tensor,
    max_seq_len: int,
    num_targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GR's ``hstu_preprocess_and_attention`` for the PyTorch kernels, with the
    attention reading q, k and v from the uvqk projection in place."""
    assert attention.uvqk_attention is not None
    kernel = layer.hammer_kernel()
    normed_x = layer_norm(
        x,
        weight=layer._input_norm_weight.to(x.dtype),
        bias=layer._input_norm_bias.to(x.dtype),
        eps=1e-6,
        kernel=kernel,
    )
    uvqk = addmm(
        layer._uvqk_beta.to(x.dtype), normed_x, layer._uvqk_weight.to(x.dtype), kernel
    )
    return attention.uvqk_attention(
        uvqk,
        num_heads=layer._num_heads,
        attn_dim=layer._attention_dim,
        hidden_dim=layer._hidden_dim,
        max_seq_len=max_seq_len,
        alpha=layer._attn_alpha,
        seq_offsets=x_offsets,
        num_targets=num_targets if layer._target_aware else None,
        causal=layer._causal,
        max_attn_len=layer._max_attn_len,
        contextual_seq_len=layer._contextual_seq_len,
        min_full_attn_seq_len=layer._min_full_attn_seq_len,
    )


def checkpoint_layers(stack: STU, seed: torch.Tensor) -> None:
    """Make every layer of ``stack``, an ``STUStack`` of ``STULayer``s,
    recompute its activations in backward, with dropout keyed on ``seed``,
    which the caller advances every step."""
    if not isinstance(stack, STUStack):
        raise TypeError(f"expected an STUStack, got {type(stack).__name__}")
    for salt, layer in enumerate(stack._stu_layers):
        if not isinstance(layer, STULayer):
            raise TypeError(f"expected an STULayer, got {type(layer).__name__}")
        if layer._fp8_addmm_fwd:
            raise NotImplementedError("fp8 HSTU layers are not supported")
        layer.forward = functools.partial(
            checkpoint,
            functools.partial(train_forward, layer, salt),
            seed,
            use_reentrant=False,
            # Nothing in the layer draws from the RNG.
            preserve_rng_state=False,
            context_fn=functools.partial(
                create_selective_checkpoint_contexts, _save_policy
            ),
        )
