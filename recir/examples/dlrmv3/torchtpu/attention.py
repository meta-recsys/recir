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
import torch.nn.functional as F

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


def _vqk(
    source: jax.Array, num_heads: int, qk_dim: int, v_dim: int
) -> tuple[list[jax.Array], tuple[int, int, int]]:
    """q, k and v as ``[rows, heads, dim]`` and their first columns in
    ``source``, whose last columns hold v, q and k in that order."""
    k_column = source.shape[1] - num_heads * qk_dim
    q_column = k_column - num_heads * qk_dim
    v_column = q_column - num_heads * v_dim
    qkv = [
        source[:, column : column + num_heads * dim].reshape(-1, num_heads, dim)
        for column, dim in ((q_column, qk_dim), (k_column, qk_dim), (v_column, v_dim))
    ]
    return qkv, (q_column, k_column, v_column)


def hstu_attention_fwd(
    source: jax.Array,
    seq_offsets: jax.Array,
    num_targets: jax.Array,
    alpha: float,
    max_seq_len: int,
    num_heads: int,
    qk_dim: int,
    v_dim: int,
    interpret: bool,
) -> jax.Array:
    qkv, columns = _vqk(source, num_heads, qk_dim, v_dim)
    with _target_tpu(interpret):
        out = pallas.pallas_jagged_hstu_attention(
            *qkv,
            seq_offsets,
            num_targets,
            max_seq_len=max_seq_len,
            scale=alpha,
            inv_n=1.0 / max_seq_len,
            interpret=interpret,
            packed_qkv=None if interpret else (source, columns),
        )
    return out.reshape(out.shape[0], -1)


def hstu_attention_bwd(
    grad_out: jax.Array,
    source: jax.Array,
    seq_offsets: jax.Array,
    num_targets: jax.Array,
    alpha: float,
    max_seq_len: int,
    num_heads: int,
    qk_dim: int,
    v_dim: int,
    interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    qkv, columns = _vqk(source, num_heads, qk_dim, v_dim)
    with _target_tpu(interpret):
        dq, dk, dv = pallas.pallas_jagged_hstu_attention_backward(
            grad_out.reshape(qkv[2].shape),
            *qkv,
            seq_offsets,
            num_targets,
            jnp.asarray(1.0 / max_seq_len, jnp.float32),
            max_seq_len=max_seq_len,
            alpha=alpha,
            interpret=interpret,
            packed_qkv=None if interpret else (source, columns),
        )
    return tuple(g.reshape(g.shape[0], -1) for g in (dq, dk, dv))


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
        *tensors, alpha, max_seq_len, num_heads, qk_dim, v_dim, interpret = inputs
        ctx.save_for_backward(*tensors)
        ctx.static = (alpha, max_seq_len, num_heads, qk_dim, v_dim, interpret)

    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        saved = ctx.saved_tensors
        source = saved[0]
        dq, dk, dv = bwd(grad_out.contiguous(), *saved, *ctx.static)
        lead = dv.new_zeros(
            source.shape[0], source.shape[1] - 2 * dq.shape[1] - dv.shape[1]
        )
        return (torch.cat([lead, dv, dq, dk], dim=1), *(None,) * 8)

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


def _int32_offsets_and_targets(
    seq_offsets: Tensor, num_targets: Tensor | None
) -> tuple[Tensor, Tensor]:
    # The kernels index in int32 (JAX's default integer width).
    offsets = seq_offsets.to(torch.int32)
    if num_targets is None:
        return offsets, offsets.new_zeros(offsets.shape[0] - 1)
    return offsets, num_targets.to(torch.int32)


def _attend(
    ops: HstuOps,
    interpret: bool,
    source: Tensor,
    num_heads: int,
    qk_dim: int,
    v_dim: int,
    max_seq_len: int,
    alpha: float,
    seq_offsets: Tensor,
    num_targets: Tensor | None,
) -> Tensor:
    """``[rows, heads * v_dim]`` attention of the q, k and v in the last columns
    of ``source`` (see ``_vqk``)."""
    offsets, targets = _int32_offsets_and_targets(seq_offsets, num_targets)
    return ops.fwd(
        source,
        offsets,
        targets,
        alpha,
        max_seq_len,
        num_heads,
        qk_dim,
        v_dim,
        interpret,
    )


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
        rows, num_heads, qk_dim = q.shape
        # The op takes and returns 2-D tensors: at its boundary a
        # [rows, heads, dim] tensor gets a different TPU layout, and converting
        # costs a copy.
        source = torch.cat([x.reshape(rows, -1) for x in (v, q, k)], dim=1)
        out = _attend(
            ops,
            interpret,
            source,
            num_heads,
            qk_dim,
            v.shape[2],
            max_seq_len,
            alpha,
            seq_offsets,
            num_targets,
        )
        return out.view(rows, num_heads, -1)

    return hstu_mha


def make_uvqk_attention(
    ops: HstuOps, interpret: bool = False
) -> Callable[..., tuple[Tensor, Tensor]]:
    """``(silu(u), attention)`` of GR's fused ``[rows, u | v | q | k]``
    projection, as GR's ``hstu_preprocess_and_attention`` returns them. The
    kernels read q, k and v from the projection in place, where ``hstu_mha``
    gets them as slices and has to copy them, and the backward writes the
    projection's gradient in one concatenation."""

    class _UvqkAttention(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            uvqk: Tensor,
            offsets: Tensor,
            targets: Tensor,
            *static: Any,
        ) -> tuple[Tensor, Tensor]:
            _, _, num_heads, qk_dim, v_dim, _ = static
            ctx.u_dim = uvqk.shape[1] - num_heads * (2 * qk_dim + v_dim)
            ctx.static = static
            ctx.save_for_backward(uvqk, offsets, targets)
            attn = ops.fwd(uvqk, offsets, targets, *static)
            return F.silu(uvqk[:, : ctx.u_dim]), attn

        @staticmethod
        def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor | None, ...]:
            grad_u, grad_attn = grad_outputs
            uvqk, offsets, targets = ctx.saved_tensors
            dq, dk, dv = ops.bwd(
                grad_attn.contiguous(), uvqk, offsets, targets, *ctx.static
            )
            du = torch.ops.aten.silu_backward(grad_u, uvqk[:, : ctx.u_dim])
            return (
                torch.cat([du, dv, dq, dk], dim=1),
                *(None,) * (2 + len(ctx.static)),
            )

    def uvqk_attention(
        uvqk: Tensor,
        num_heads: int,
        attn_dim: int,
        hidden_dim: int,
        max_seq_len: int,
        alpha: float,
        seq_offsets: Tensor,
        num_targets: Tensor | None,
        causal: bool,
        max_attn_len: int,
        contextual_seq_len: int,
        min_full_attn_seq_len: int,
    ) -> tuple[Tensor, Tensor]:
        _check_supported(
            causal, 0.0, None, max_attn_len, contextual_seq_len, min_full_attn_seq_len
        )
        if uvqk.shape[1] != 2 * num_heads * (hidden_dim + attn_dim):
            raise ValueError("uvqk must be [rows, u | v | q | k]")
        offsets, targets = _int32_offsets_and_targets(seq_offsets, num_targets)
        return _UvqkAttention.apply(
            uvqk,
            offsets,
            targets,
            alpha,
            max_seq_len,
            num_heads,
            attn_dim,
            hidden_dim,
            interpret,
        )

    return uvqk_attention


# Set by ``install``.
uvqk_attention: Callable[..., tuple[Tensor, Tensor]] | None = None


def install() -> None:
    """Route ``hstu_mha``'s PyTorch path to the Pallas kernels, process-wide.

    Call after torch_tpu is loaded and before the step is compiled.
    """
    # jax_op exports for platforms=["tpu"] without a JAX backend; keep JAX off
    # libtpu, which torch_tpu holds.
    jax.config.update("jax_platforms", "cpu")
    ops = make_ops(torch.get_device_module("tpu").pallas.jax_op, "dlrmv3_tpu")
    gr_hstu_attention.pytorch_hstu_mha = make_hstu_mha(ops)
    global uvqk_attention
    uvqk_attention = make_uvqk_attention(ops)
    logger.info("HSTU attention: packed Pallas kernels")
