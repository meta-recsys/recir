# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""recir's fused HSTU layer input and output kernels for the TorchTPU trainers.

GR's ``STULayer`` normalizes its input and projects it to u, v, q and k, and
after the attention returns ``x + dropout(cat([u, attn, u * norm(attn)])) @
output_weight`` with ``u = silu(u)``. XLA runs each as several passes over HBM;
``recir.ops.pallas.hstu_preprocess`` and ``hstu_postproc`` (``proj``) run each
pass as one Pallas kernel, as the torchax trainer does with
``RECIR_HSTU_FUSED_PREPROC=1`` and ``RECIR_HSTU_FUSED_POSTPROC=proj``. Here they
are PyTorch ops made by ``torch.tpu.pallas.jax_op``, like the attention kernels
of ``attention.py``.

:func:`install` makes ``recompute.train_forward`` run its layers through
:func:`layer_forward`. The output kernel applies the SiLU to u itself and draws
its dropout mask from the TPU's PRNG under a per-layer key, so the recompute and
the backward redraw the forward's mask.
"""

import logging
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import torch
from generative_recommenders.modules.stu import STULayer
from generative_recommenders.ops.hstu_attention import hstu_mha
from recir.examples.dlrmv3.torchtpu.attention import target_tpu
from recir.ops.pallas import hstu_postproc, hstu_preprocess

logger: logging.Logger = logging.getLogger(__name__)

Tensor = torch.Tensor

_EPS = 1e-6
_LANES = 128


def preprocess_fwd(
    x: jax.Array,
    ln_weight: jax.Array,
    ln_bias: jax.Array,
    weight: jax.Array,
    bias: jax.Array,
    eps: float,
    widths: list[int],
    interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    with target_tpu(interpret):
        u, v, q, k = hstu_preprocess.hstu_preprocess_fwd(
            x,
            ln_weight,
            ln_bias,
            weight,
            bias,
            eps=eps,
            widths=widths,
            interpret=interpret,
        )
    return u, v, q, k


def preprocess_bwd(
    du: jax.Array,
    dv: jax.Array,
    dq: jax.Array,
    dk: jax.Array,
    x: jax.Array,
    ln_weight: jax.Array,
    ln_bias: jax.Array,
    weight: jax.Array,
    eps: float,
    interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    with target_tpu(interpret):
        return hstu_preprocess.hstu_preprocess_bwd(
            (du, dv, dq, dk),
            x,
            ln_weight,
            ln_bias,
            weight,
            eps=eps,
            interpret=interpret,
        )


def postproc_fwd(
    res: jax.Array,
    attn: jax.Array,
    u: jax.Array,
    weight: jax.Array,
    bias: jax.Array,
    out_weight: jax.Array,
    key: jax.Array,
    eps: float,
    keep_prob: float,
    interpret: bool,
) -> jax.Array:
    with target_tpu(interpret):
        return hstu_postproc.hstu_postproc_proj_fwd(
            res,
            attn,
            u,
            weight,
            bias,
            out_weight,
            key,
            eps=eps,
            keep_prob=keep_prob,
            interpret=interpret,
        )


def postproc_bwd(
    grad: jax.Array,
    attn: jax.Array,
    u: jax.Array,
    weight: jax.Array,
    bias: jax.Array,
    out_weight: jax.Array,
    key: jax.Array,
    eps: float,
    keep_prob: float,
    interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    with target_tpu(interpret):
        return hstu_postproc.hstu_postproc_proj_bwd(
            grad,
            attn,
            u,
            weight,
            bias,
            out_weight,
            key,
            eps=eps,
            keep_prob=keep_prob,
            interpret=interpret,
        )


class FusedOps(NamedTuple):
    preprocess: Callable[..., tuple[Tensor, Tensor, Tensor, Tensor]]
    postproc: Callable[..., Tensor]


def make_ops(
    jax_op: Callable[[str, Callable[..., Any]], Any], namespace: str
) -> FusedOps:
    """The kernels as PyTorch ops made by ``jax_op(name, fn)``, each forward
    differentiable through its backward."""
    pre_fwd = jax_op(f"{namespace}::hstu_preprocess_fwd", preprocess_fwd)
    pre_bwd = jax_op(f"{namespace}::hstu_preprocess_bwd", preprocess_bwd)
    post_fwd = jax_op(f"{namespace}::hstu_postproc_fwd", postproc_fwd)
    post_bwd = jax_op(f"{namespace}::hstu_postproc_bwd", postproc_bwd)

    def pre_setup(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        x, ln_weight, ln_bias, weight, bias, eps, _, interpret = inputs
        ctx.save_for_backward(x, ln_weight, ln_bias, weight)
        ctx.static = (eps, interpret)
        ctx.bias_dtype = bias.dtype

    def pre_backward(ctx: Any, *grads: Tensor) -> tuple[Tensor | None, ...]:
        x, ln_weight, ln_bias, weight = ctx.saved_tensors
        dx, dlw, dlb, dw, db = pre_bwd(
            *(g.contiguous() for g in grads), x, ln_weight, ln_bias, weight, *ctx.static
        )
        return (
            dx,
            dlw.to(ln_weight.dtype),
            dlb.to(ln_bias.dtype),
            dw.to(weight.dtype),
            db.to(ctx.bias_dtype),
            None,
            None,
            None,
        )

    def post_setup(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:
        _, *tensors, eps, keep_prob, interpret = inputs
        ctx.save_for_backward(*tensors)
        ctx.static = (eps, keep_prob, interpret)

    def post_backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, ...]:
        attn, u, weight, bias, out_weight, key = ctx.saved_tensors
        dattn, du, dw, db, dwo = post_bwd(
            grad.to(attn.dtype).contiguous(),
            attn,
            u,
            weight,
            bias,
            out_weight,
            key,
            *ctx.static,
        )
        return (
            grad,
            dattn,
            du,
            dw.to(weight.dtype),
            db.to(bias.dtype),
            dwo.to(out_weight.dtype),
            None,
            None,
            None,
            None,
        )

    pre_fwd.register_autograd(pre_backward, setup_context=pre_setup)
    post_fwd.register_autograd(post_backward, setup_context=post_setup)
    return FusedOps(pre_fwd, post_fwd)


class _Installed(NamedTuple):
    ops: FusedOps
    interpret: bool


_installed: _Installed | None = None


def _widths(layer: STULayer) -> list[int]:
    hidden = layer._hidden_dim * layer._num_heads
    attn = layer._attention_dim * layer._num_heads
    return [hidden, hidden, attn, attn]


def applies(layer: STULayer, x: Tensor) -> bool:
    """Whether :func:`install` was called and the kernels take ``layer``'s
    shapes; otherwise ``recompute.train_forward`` runs GR's kernels."""
    if _installed is None or layer._use_group_norm or x.dim() != 2:
        return False
    dim = layer._hidden_dim * layer._num_heads
    return (
        x.shape[1] % _LANES == 0
        and all(w % _LANES == 0 for w in _widths(layer))
        and layer._output_weight.shape == (3 * dim, x.shape[1])
    )


def _compute_dtype(x: Tensor) -> torch.dtype:
    """The autocast dtype the trunk's matmuls run in, else ``x``'s."""
    device = x.device.type
    if torch.is_autocast_enabled(device):
        return torch.get_autocast_dtype(device)
    return x.dtype


def layer_forward(
    layer: STULayer,
    key: Tensor,
    x: Tensor,
    x_offsets: Tensor,
    max_seq_len: int,
    num_targets: Tensor,
) -> Tensor:
    """``recompute.train_forward`` with the fused kernels; the output dropout
    mask is a function of ``key`` (a 0-d int32 tensor) and the row only."""
    assert _installed is not None
    ops, interpret = _installed
    heads = layer._num_heads
    xc = x.to(_compute_dtype(x))
    u, v, q, k = ops.preprocess(
        xc,
        layer._input_norm_weight,
        layer._input_norm_bias,
        layer._uvqk_weight,
        layer._uvqk_beta,
        _EPS,
        _widths(layer),
        interpret,
    )
    attn = hstu_mha(
        max_seq_len=max_seq_len,
        alpha=layer._attn_alpha,
        q=q.view(-1, heads, layer._attention_dim),
        k=k.view(-1, heads, layer._attention_dim),
        v=v.view(-1, heads, layer._hidden_dim),
        seq_offsets=x_offsets,
        causal=layer._causal,
        dropout_pr=0.0,
        training=False,
        num_targets=num_targets if layer._target_aware else None,
        max_attn_len=layer._max_attn_len,
        contextual_seq_len=layer._contextual_seq_len,
        min_full_attn_seq_len=layer._min_full_attn_seq_len,
        sort_by_length=layer._sort_by_length,
        kernel=layer.hammer_kernel(),
    ).view(-1, heads * layer._hidden_dim)
    p = layer._output_dropout_ratio if layer.training else 0.0
    return ops.postproc(
        x,
        attn.to(xc.dtype),
        u,
        layer._output_norm_weight,
        layer._output_norm_bias,
        layer._output_weight,
        key,
        _EPS,
        1.0 - p,
        interpret,
    )


def install(ops: FusedOps | None = None, interpret: bool = False) -> None:
    """Run ``recompute.train_forward``'s layers through the fused kernels,
    process-wide: ``ops`` (torch_tpu's by default, which needs torch_tpu
    loaded), with the kernels in Pallas interpret mode when ``interpret``."""
    global _installed
    if ops is None:
        # As in `attention.install`: JAX exports the kernels from the CPU.
        jax.config.update("jax_platforms", "cpu")
        ops = make_ops(torch.get_device_module("tpu").pallas.jax_op, "dlrmv3_tpu")
    _installed = _Installed(ops, interpret)
    logger.info("HSTU layer input and output: fused Pallas kernels")
