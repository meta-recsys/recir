# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""RankFM's packed Pallas HSTU attention for the vanilla TorchTPU trainer.

DLRMv3's STU calls ``generative_recommenders.ops.hstu_attention.hstu_mha``,
which with ``HammerKernel.PYTORCH`` runs the dense ``pytorch_hstu_mha``: q/k/v
padded to ``[B, H, N, D]`` and a ``[B, H, N, N]`` score tensor kept for the
backward. :func:`install` rebinds that name to an adapter calling the packed
forward and backward kernels of ``recir.ops.pallas.jagged_hstu_attention``,
made PyTorch ops by ``torch.tpu.pallas.jax_op``: JAX only traces and exports
them, and torch_tpu's compiler puts the kernels in the step's program. Each
process holds whole sequences of its own batch, so the kernels run on it as is.
"""

import contextlib
import functools
import inspect
import logging
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple

import generative_recommenders.ops.hstu_attention as gr_hstu_attention
import jax
import jax.numpy as jnp
import recir.ops.pallas.jagged_hstu_attention as pallas
import torch

logger: logging.Logger = logging.getLogger(__name__)

Tensor = torch.Tensor


@functools.cache
def tpu_device_kind() -> str:
    """The PJRT device kind of torch_tpu's device, e.g. ``"TPU7x"``."""
    return torch.get_device_module("tpu")._get_local_device_attributes()["device_kind"]


@contextlib.contextmanager
def _target_tpu(interpret: bool) -> Iterator[None]:
    """Mosaic lowering reads the TPU generation from JAX's default device, which
    here is the CPU; an abstract mesh names the TPU instead."""
    if interpret:
        yield
        return
    fields: dict[str, Any] = {"device_kind": tpu_device_kind(), "num_cores": 1}
    # Older JAX has no `platform` field.
    if "platform" in inspect.signature(jax.sharding.AbstractDevice).parameters:
        fields["platform"] = "tpu"
    device = jax.sharding.AbstractDevice(**fields)
    mesh = jax.sharding.AbstractMesh(
        (1,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=device,
    )
    with jax.sharding.use_abstract_mesh(mesh):
        yield


def _split_heads(num_heads: int, *xs: jax.Array) -> list[jax.Array]:
    """``[rows, heads * dim]`` -> ``[rows, heads, dim]``, the kernels' API."""
    return [x.reshape(x.shape[0], num_heads, -1) for x in xs]


def hstu_attention_fwd(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    seq_offsets: jax.Array,
    num_targets: jax.Array,
    alpha: float,
    max_seq_len: int,
    num_heads: int,
    interpret: bool,
) -> jax.Array:
    with _target_tpu(interpret):
        out = pallas.pallas_jagged_hstu_attention(
            *_split_heads(num_heads, q, k, v),
            seq_offsets,
            num_targets,
            max_seq_len=max_seq_len,
            scale=alpha,
            inv_n=1.0 / max_seq_len,
            interpret=interpret,
        )
    return out.reshape(out.shape[0], -1)


def hstu_attention_bwd(
    grad_out: jax.Array,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    seq_offsets: jax.Array,
    num_targets: jax.Array,
    alpha: float,
    max_seq_len: int,
    num_heads: int,
    interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    with _target_tpu(interpret):
        grads = pallas.pallas_jagged_hstu_attention_backward(
            *_split_heads(num_heads, grad_out, q, k, v),
            seq_offsets,
            num_targets,
            jnp.asarray(1.0 / max_seq_len, jnp.float32),
            max_seq_len=max_seq_len,
            alpha=alpha,
            interpret=interpret,
        )
    return tuple(g.reshape(g.shape[0], -1) for g in grads)


class HstuOps(NamedTuple):
    fwd: Callable[..., Tensor]
    bwd: Callable[..., tuple[Tensor, Tensor, Tensor]]


def make_ops(
    jax_op: Callable[[str, Callable[..., Any]], Any], namespace: str
) -> HstuOps:
    """The two kernels as PyTorch ops made by ``jax_op(name, fn)``, the forward
    differentiable through the backward."""
    fwd = jax_op(f"{namespace}::hstu_attention_fwd", hstu_attention_fwd)
    bwd = jax_op(f"{namespace}::hstu_attention_bwd", hstu_attention_bwd)

    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:
        *tensors, alpha, max_seq_len, num_heads, interpret = inputs
        ctx.save_for_backward(*tensors)
        ctx.static = (alpha, max_seq_len, num_heads, interpret)

    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        grads = bwd(grad_out.contiguous(), *ctx.saved_tensors, *ctx.static)
        return (*grads, None, None, None, None, None, None)

    fwd.register_autograd(backward, setup_context=setup_context)
    return HstuOps(fwd, bwd)


def _check_supported(
    causal: bool,
    dropout_pr: float,
    attn_scale: Tensor | None,
    max_attn_len: int,
    contextual_seq_len: int,
    min_full_attn_seq_len: int,
) -> None:
    if not causal:
        raise ValueError("packed HSTU attention needs causal attention")
    if dropout_pr != 0.0:
        raise ValueError("packed HSTU attention does not support dropout")
    if attn_scale is not None:
        raise ValueError("packed HSTU attention here scales by 1/max_seq_len only")
    if max_attn_len or contextual_seq_len or min_full_attn_seq_len:
        raise ValueError("packed HSTU attention does not support attention windows")


def make_hstu_mha(ops: HstuOps, interpret: bool = False) -> Callable[..., Tensor]:
    """A ``pytorch_hstu_mha`` replacement calling ``ops.fwd``."""

    def hstu_mha(
        max_seq_len: int,
        alpha: float,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        seq_offsets: Tensor,
        causal: bool = True,
        dropout_pr: float = 0.0,
        training: bool = True,
        num_targets: Tensor | None = None,
        attn_scale: Tensor | None = None,
        max_attn_len: int = 0,
        contextual_seq_len: int = 0,
        min_full_attn_seq_len: int = 0,
    ) -> Tensor:
        _check_supported(
            causal,
            dropout_pr,
            attn_scale,
            max_attn_len,
            contextual_seq_len,
            min_full_attn_seq_len,
        )
        # The kernels index in int32 (JAX's default integer width).
        offsets = seq_offsets.to(torch.int32)
        targets = (
            offsets.new_zeros(offsets.shape[0] - 1)
            if num_targets is None
            else num_targets.to(torch.int32)
        )
        rows, num_heads = q.shape[:2]
        # The op takes and returns [rows, heads * dim]: at its boundary a
        # [rows, heads, dim] tensor gets a different TPU layout, and converting
        # costs a copy. q/k/v are column slices of GR's fused uvqk projection;
        # saved for backward as views, each would cross into the backward graph
        # as the whole [T, 2048] buffer.
        out = ops.fwd(
            q.reshape(rows, -1).contiguous(),
            k.reshape(rows, -1).contiguous(),
            v.reshape(rows, -1).contiguous(),
            offsets,
            targets,
            alpha,
            max_seq_len,
            num_heads,
            interpret,
        )
        return out.view(rows, num_heads, -1)

    return hstu_mha


def install() -> None:
    """Route ``hstu_mha``'s PyTorch path to the Pallas kernels, process-wide.

    Call after torch_tpu is loaded and before the step is compiled.
    """
    # jax_op exports for platforms=["tpu"] without a JAX backend; keep JAX off
    # libtpu, which torch_tpu holds.
    jax.config.update("jax_platforms", "cpu")
    ops = make_ops(torch.get_device_module("tpu").pallas.jax_op, "dlrmv3_tpu")
    gr_hstu_attention.pytorch_hstu_mha = make_hstu_mha(ops)
    logger.info("HSTU attention: packed Pallas kernels")
