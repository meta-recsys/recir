# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""TorchTPU kernels, in plain ATen ops, for the fbgemm ops ``DlrmHSTU`` runs.

generative-recommenders' PyTorch kernels call fbgemm's jagged ops, which
fbgemm_gpu registers for CPU, CUDA and Meta only. ``register()`` gives each op
the implementation below as its PrivateUse1 (TorchTPU) kernel: eager TorchTPU
runs it, and torch_tpu's compiler records its ATen ops when it lowers a graph
that holds the fbgemm op. The public ops (``jagged_to_padded_dense``,
``dense_to_jagged``, ``jagged_index_select``) are CompositeImplicitAutograd
wrappers around the ``*_forward`` ops below, whose backward calls the others.

Every output size comes from an argument (``max_lengths``, ``total_L``,
``num_dense_output_rows``), so nothing reads tensor data on the host.

``register()`` also gives ATen ops that torch_tpu has no kernel for (the
multitask loss's ``log_sigmoid``) their ``torch._decomp`` decomposition, and
runs ``layer_norm`` in fp32 under TorchTPU autocast, as CUDA autocast does.
torch_tpu's autocast lets it through with a bf16 input and fp32 weights, which
its compiler cannot lower.
"""

import logging
from collections.abc import Callable, Sequence

import torch
import torch.utils._pytree as pytree
from torch._decomp import get_decompositions

logger: logging.Logger = logging.getLogger(__name__)

Tensor = torch.Tensor


def _one_offsets(offsets: Sequence[Tensor]) -> Tensor:
    if len(offsets) != 1:
        raise NotImplementedError(
            f"only one jagged dimension is supported, got {len(offsets)}"
        )
    return offsets[0].long()


def _exclusive(inclusive: Tensor) -> Tensor:
    return torch.cat([inclusive.new_zeros(1), inclusive[:-1]])


def _padded_positions(offsets: Tensor, max_len: int) -> tuple[Tensor, Tensor]:
    """``[B, max_len]`` positions in the jagged values, and which are real."""
    starts = offsets[:-1]
    pos = torch.arange(max_len, device=offsets.device)
    mask = pos[None, :] < (offsets[1:] - starts)[:, None]
    return starts[:, None] + pos[None, :], mask


def jagged_to_padded_dense_forward(
    values: Tensor,
    offsets: Sequence[Tensor],
    max_lengths: Sequence[int],
    padding_value: float = 0.0,
) -> Tensor:
    off = _one_offsets(offsets)
    (max_len,) = max_lengths
    positions, mask = _padded_positions(off, max_len)
    inner = values.shape[1:]
    if values.shape[0] == 0:
        return values.new_full((positions.shape[0], max_len, *inner), padding_value)
    gathered = values[torch.where(mask, positions, 0)]
    mask = mask.reshape(*mask.shape, *([1] * len(inner)))
    return torch.where(mask, gathered, values.new_full((), padding_value))


def dense_to_jagged_forward(
    dense: Tensor, offsets: Sequence[Tensor], total_L: int | None = None
) -> Tensor:
    off = _one_offsets(offsets)
    if total_L is None:
        total_L = int(off[-1].item())
    batch, max_len = dense.shape[:2]
    inner = dense.shape[2:]
    positions, mask = _padded_positions(off, max_len)
    # Padding slots all write one spare row, dropped below. Jagged positions
    # past max_len are not written and stay 0, as in fbgemm.
    target = torch.where(mask, positions, total_L).reshape(-1)
    out = dense.new_zeros((total_L + 1, *inner))
    out = out.index_put((target,), dense.reshape(batch * max_len, *inner))
    return out[:total_L]


def jagged_to_padded_dense_backward(
    grad_output: Tensor, offsets: Sequence[Tensor], total_L: int
) -> Tensor:
    return dense_to_jagged_forward(grad_output, offsets, total_L)


def asynchronous_complete_cumsum(t: Tensor) -> Tensor:
    if t.dim() == 1:
        return torch.cat([t.new_zeros(1), t.cumsum(0, dtype=t.dtype)])
    if t.dim() == 2:
        return torch.cat([t.new_zeros(t.shape[0], 1), t.cumsum(1, dtype=t.dtype)], 1)
    raise NotImplementedError(f"asynchronous_complete_cumsum of a {t.dim()}D tensor")


def _segment_rows(
    row_offsets: Tensor, indices: Tensor, other_offsets: Tensor, num_rows: int
) -> Tensor:
    """For every row of a jagged tensor whose segments end at ``row_offsets``
    (inclusive), the matching row of segment ``indices[s]`` of the jagged
    tensor whose segments end at ``other_offsets``."""
    rows = torch.arange(num_rows, device=row_offsets.device)
    seg = torch.searchsorted(row_offsets, rows, right=True)
    within = rows - _exclusive(row_offsets)[seg]
    return _exclusive(other_offsets)[indices.long()[seg]] + within


def jagged_index_select_2d_forward_v2(
    values: Tensor,
    indices: Tensor,
    input_offsets: Tensor,
    output_offsets: Tensor,
    num_dense_output_rows: int | None = None,
) -> Tensor:
    output_offsets = output_offsets.long()
    if num_dense_output_rows is None:
        num_dense_output_rows = int(output_offsets[-1].item())
    src = _segment_rows(
        output_offsets, indices, input_offsets.long(), num_dense_output_rows
    )
    return values[src]


def jagged_index_add_2d_forward_v2(
    values: Tensor,
    indices: Tensor,
    input_offsets: Tensor,
    output_offsets: Tensor,
    num_output_rows: int,
    num_dense_input_rows: int,
) -> Tensor:
    dst = _segment_rows(
        input_offsets.long(), indices, output_offsets.long(), num_dense_input_rows
    )
    out = values.new_zeros((num_output_rows, *values.shape[1:]))
    return out.index_add(0, dst, values)


def fbgemm_kernels() -> dict[str, Callable[..., Tensor]]:
    """fbgemm op name -> its ATen implementation."""
    return {
        "jagged_to_padded_dense_forward": jagged_to_padded_dense_forward,
        "jagged_to_padded_dense_backward": jagged_to_padded_dense_backward,
        "dense_to_jagged_forward": dense_to_jagged_forward,
        "asynchronous_complete_cumsum": asynchronous_complete_cumsum,
        "jagged_index_select_2d_forward_v2": jagged_index_select_2d_forward_v2,
        "jagged_index_add_2d_forward_v2": jagged_index_add_2d_forward_v2,
    }


def aten_decomposed() -> list[torch._ops.OpOverload]:
    """ATen ops the HSTU multitask loss reaches that torch_tpu may lack."""
    return [
        torch.ops.aten.binary_cross_entropy_with_logits.default,
        torch.ops.aten.log_sigmoid_forward.default,
        torch.ops.aten.log_sigmoid_backward.default,
    ]


def autocast_fp32_ops() -> list[str]:
    """ATen ops CUDA autocast runs in fp32 that ``DlrmHSTU`` reaches."""
    return ["layer_norm", "native_layer_norm"]


def autocast_fp32(
    op: torch._ops.OpOverloadPacket, autocast_key: str
) -> Callable[..., Tensor]:
    """An ``autocast_key`` kernel for ``op`` that runs it on fp32 inputs."""
    excluded = torch._C.DispatchKeySet(getattr(torch._C.DispatchKey, autocast_key))

    def upcast(t: Tensor) -> Tensor:
        return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t

    def kernel(*args: object, **kwargs: object) -> Tensor:
        args, kwargs = pytree.tree_map_only(Tensor, upcast, (args, kwargs))
        with torch._C._ExcludeDispatchKeyGuard(excluded):
            return op(*args, **kwargs)

    return kernel


_LIBS: dict[str, torch.library.Library] = {}


def _impl(namespace: str, name: str, fn: Callable[..., Tensor], key: str) -> None:
    if namespace not in _LIBS:
        _LIBS[namespace] = torch.library.Library(namespace, "IMPL")
    _LIBS[namespace].impl(name, fn, key)


def _aten_name(op: torch._ops.OpOverload) -> str:
    name = op._schema.name.split("::", 1)[1]
    if op._overloadname != "default":
        name = f"{name}.{op._overloadname}"
    return name


def register(key: str = "PrivateUse1") -> list[str]:
    """Register the kernels above for dispatch key ``key``, and the fp32
    autocast policy for ``Autocast<key>``, where it has none.

    Call after ``fbgemm_gpu`` is imported (it defines the fbgemm ops) and after
    torch_tpu is loaded. Returns the ops that got a kernel.
    """
    has_kernel = torch._C._dispatch_has_kernel_for_dispatch_key
    registered = []
    for name, fn in fbgemm_kernels().items():
        if not has_kernel(f"fbgemm::{name}", key):
            _impl("fbgemm", name, fn, key)
            registered.append(f"fbgemm::{name}")
    for op, fn in get_decompositions(aten_decomposed()).items():
        assert isinstance(op, torch._ops.OpOverload)
        name = _aten_name(op)
        if not has_kernel(f"aten::{name}", key):
            _impl("aten", name, fn, key)
            registered.append(f"aten::{name}")
    autocast_key = f"Autocast{key}"
    for name in autocast_fp32_ops():
        if not has_kernel(f"aten::{name}", autocast_key):
            op = getattr(torch.ops.aten, name)
            _impl("aten", name, autocast_fp32(op, autocast_key), autocast_key)
            registered.append(f"{autocast_key}:aten::{name}")
    logger.info("TorchTPU kernels registered for: %s", registered)
    return registered
