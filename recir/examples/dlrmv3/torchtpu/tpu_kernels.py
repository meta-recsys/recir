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
``num_dense_output_rows``), so nothing reads tensor data on the host. The
jagged <-> dense kernels are recir's (``recir.ops.jagged_ops``), which move rows
with gathers only: TPU scatters serialize on colliding writes.

``register()`` also routes GR's jagged concat and split to recir's
``concat_2d_jagged`` and ``split_2d_jagged``, which gather only the real rows
and are each other's backward; recir gives them their kernel on every backend.
GR's PyTorch versions pad both sides to the longer one's max length and convert
back.

``register()`` also gives ATen ops that torch_tpu has no kernel for (the
multitask loss's ``log_sigmoid``) their ``torch._decomp`` decomposition, and
runs ``layer_norm`` in fp32 under TorchTPU autocast, as CUDA autocast does.
torch_tpu's autocast lets it through with a bf16 input and fp32 weights, which
its compiler cannot lower.
"""

import logging
from collections.abc import Callable, Sequence

import generative_recommenders.ops.pytorch.pt_jagged_tensors as gr_jagged
import torch
import torch.utils._pytree as pytree
from recir.ops import jagged_ops
from torch._decomp import get_decompositions

logger: logging.Logger = logging.getLogger(__name__)

Tensor = torch.Tensor


def _exclusive(inclusive: Tensor) -> Tensor:
    return torch.cat([inclusive.new_zeros(1), inclusive[:-1]])


def jagged_to_padded_dense_backward(
    grad_output: Tensor, offsets: Sequence[Tensor], total_L: int
) -> Tensor:
    return jagged_ops.dense_to_jagged_forward(grad_output, offsets, total_L)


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
        "jagged_to_padded_dense_forward": jagged_ops.jagged_to_padded_dense_forward,
        "jagged_to_padded_dense_backward": jagged_to_padded_dense_backward,
        "dense_to_jagged_forward": jagged_ops.dense_to_jagged_forward,
        "asynchronous_complete_cumsum": asynchronous_complete_cumsum,
        "jagged_index_select_2d_forward_v2": jagged_index_select_2d_forward_v2,
        "jagged_index_add_2d_forward_v2": jagged_index_add_2d_forward_v2,
    }


def concat_2D_jagged_jagged(
    values_left: Tensor,
    values_right: Tensor,
    max_len_left: int,
    max_len_right: int,
    offsets_left: Tensor,
    offsets_right: Tensor,
) -> Tensor:
    """GR's ``_concat_2D_jagged_jagged``, as recir's gather-only op."""
    return torch.ops.recir.concat_2d_jagged(
        values_left, offsets_left.long(), values_right, offsets_right.long()
    )


def split_2D_jagged_jagged(
    max_seq_len: int,
    values: Tensor,
    offsets_left: Tensor,
    offsets_right: Tensor,
    total_len_left: int | None = None,
    total_len_right: int | None = None,
) -> tuple[Tensor, Tensor]:
    """GR's ``_split_2D_jagged_jagged``, as recir's gather-only op."""
    if total_len_left is None and total_len_right is None:
        total_len_left = int(offsets_left[-1].item())
    if total_len_left is None:
        assert total_len_right is not None
        total_len_left = values.shape[0] - total_len_right
    if total_len_right is None:
        total_len_right = values.shape[0] - total_len_left
    return torch.ops.recir.split_2d_jagged(
        values,
        offsets_left.long(),
        offsets_right.long(),
        total_len_left,
        total_len_right,
    )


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


def _impl(namespace: str, name: str, fn: Callable[..., object], key: str) -> None:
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
    if gr_jagged._concat_2D_jagged_jagged is not concat_2D_jagged_jagged:
        gr_jagged._concat_2D_jagged_jagged = concat_2D_jagged_jagged
        gr_jagged._split_2D_jagged_jagged = split_2D_jagged_jagged
        registered.append("generative_recommenders: concat/split -> recir")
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
