# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Run Splash attention with a mask sized to the tensors on one device."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import jax
from jax.experimental.pallas.ops.tpu.splash_attention import (
    splash_attention_kernel as splash_kernel_lib,
    splash_attention_mask as mask_lib,
)

# Both the Klein9B DiT sequence (8704) and the toy sequence (512) are tileable.
DEFAULT_BLOCK_Q: int = 512
DEFAULT_BLOCK_KV: int = 512

_MASK_BUILDERS: dict[str, Callable[[int], mask_lib.Mask]] = {
    "full": lambda seq_len: mask_lib.FullMask((seq_len, seq_len)),
    "causal": lambda seq_len: mask_lib.CausalMask((seq_len, seq_len)),
}


def splash_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    mask: str = "full",
    scale: float | None = None,
    block_q: int = DEFAULT_BLOCK_Q,
    block_kv: int = DEFAULT_BLOCK_KV,
    interpret: bool = False,
) -> jax.Array:
    """Compute batched attention over the heads in the local Q/K/V tensors.

    Q, K, and V have the same dtype and shape [batch, heads, sequence, head
    dimension], and the result has that shape and dtype. For example, when a
    head-sharding map gives a device two of four heads in [1, 4, 512, 128],
    that device receives and returns [1, 2, 512, 128].

    ``mask`` selects full or causal attention. ``scale`` defaults to the
    inverse square root of the head dimension. ``block_q`` and ``block_kv``
    must divide the sequence length. ``interpret`` enables CPU emulation.
    """
    _validate_attention_inputs(q=q, k=k, v=v)
    _, num_heads, sequence_length, head_dim = q.shape
    if sequence_length % block_q or sequence_length % block_kv:
        raise ValueError(
            f"seq_len {sequence_length} not divisible by block_q {block_q} / "
            f"block_kv {block_kv}"
        )

    # Splash computes QKᵀ without a scale argument, so scale Q first.
    softmax_scale = head_dim**-0.5 if scale is None else scale
    scaled_query = (q * softmax_scale).astype(q.dtype)

    kernel = _build_splash_kernel(
        mask=mask,
        num_heads=num_heads,
        sequence_length=sequence_length,
        block_q=block_q,
        block_kv=block_kv,
        interpret=interpret,
    )
    return cast(jax.Array, jax.vmap(kernel)(scaled_query, k, v))


def _validate_attention_inputs(*, q: jax.Array, k: jax.Array, v: jax.Array) -> None:
    """Enforce matching local [batch, heads, sequence, head dimension] operands.

    All three inputs must have rank four, the same shape and the same dtype.
    For example, Q=[1,4,512,128] and K=[1,4,1024,128] raise ValueError before
    scaling Q or constructing Pallas mask/kernel metadata. Valid inputs are not
    converted, copied or otherwise changed by this check.
    """
    if q.ndim != 4:
        raise ValueError(f"Q must have rank 4; got shape {q.shape}")
    for name, tensor in (("K", k), ("V", v)):
        if tensor.shape != q.shape:
            raise ValueError(
                f"{name} must have the same shape as Q: got {tensor.shape}, expected {q.shape}"
            )
        if tensor.dtype != q.dtype:
            raise ValueError(
                f"{name} must have the same dtype as Q: got {tensor.dtype}, expected {q.dtype}"
            )


def _build_splash_kernel(
    *,
    mask: str,
    num_heads: int,
    sequence_length: int,
    block_q: int,
    block_kv: int,
    interpret: bool,
) -> Callable[[jax.Array, jax.Array, jax.Array], jax.Array]:
    """Build an attention kernel for one [heads, sequence, head dimension] example.

    For example, two local heads and 512 tokens produce mask metadata for
    two heads, each with 512 query positions and 512 key positions.
    """
    if mask not in _MASK_BUILDERS:
        raise ValueError(
            f"unknown mask {mask!r}; expected one of {sorted(_MASK_BUILDERS)}"
        )
    per_head_mask = _MASK_BUILDERS[mask](sequence_length)
    multi_head_mask = mask_lib.MultiHeadMask(masks=(per_head_mask,) * num_heads)
    block_sizes = splash_kernel_lib.BlockSizes(block_q=block_q, block_kv=block_kv)

    # The Pallas factory partitions mask metadata, not the operands. Keep
    # one mask shard so the metadata indexes match the device-local heads.
    return cast(
        Callable[[jax.Array, jax.Array, jax.Array], jax.Array],
        splash_kernel_lib.make_splash_mha_single_device(
            mask=multi_head_mask,
            block_sizes=block_sizes,
            interpret=interpret,
        ),
    )
