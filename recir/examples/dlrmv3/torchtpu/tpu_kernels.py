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
``num_dense_output_rows``), so nothing reads tensor data on the host. Every
kernel moves rows with gathers: TPU scatters serialize on colliding writes.
Per-row offsets come from ``_segment_broadcast``, not from ``searchsorted``
or a lookup into a per-sequence table, which TorchTPU lowers to a gather of
one element per row.

``register()`` also routes GR's jagged concat and split to recir's
``concat_2d_jagged`` and ``split_2d_jagged``, which gather only the real rows
and are each other's backward. GR's PyTorch versions pad both sides to the
longer one's max length and scatter back.

``register()`` also routes GR's PyTorch timestamp and position embeddings to
:func:`add_timestamp_positional_embeddings`, which reads them at the jagged
rows. GR's version pads the activations to ``[B, max_seq_len]`` and back.

It also makes GR's ``ActionEncoder`` concatenate each row's action bits and
build the embeddings after: its ``[rows, 32]`` embedding concat gathers
element by element on TPU, whose layout puts the narrow dimension major.

``register()`` also gives ATen ops that torch_tpu has no kernel for (the
multitask loss's ``log_sigmoid``) their ``torch._decomp`` decomposition, and
runs ``layer_norm`` in fp32 under TorchTPU autocast, as CUDA autocast does.
torch_tpu's autocast lets it through with a bf16 input and fp32 weights, which
its compiler cannot lower.
"""

import logging
from collections.abc import Callable, Sequence

import generative_recommenders.ops.position as gr_position
import generative_recommenders.ops.pytorch.pt_jagged_tensors as gr_jagged
import recir.ops.jagged_ops  # noqa: F401 (defines torch.ops.recir.*)
import torch
import torch.utils._pytree as pytree
from generative_recommenders.common import jagged_to_padded_dense
from generative_recommenders.modules.action_encoder import ActionEncoder
from generative_recommenders.ops.jagged_tensors import concat_2D_jagged
from generative_recommenders.ops.pytorch.pt_position import _get_col_indices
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


def _segment_broadcast(per_segment: Tensor, starts: Tensor, n: int) -> Tensor:
    """``[n]`` int32: ``per_segment[s]`` at every position of segment ``s``, the
    segments starting at the non-decreasing ``starts``; positions past the last
    start take the last value. Each value's jump from its predecessor is added at
    its start and the sum taken: one scatter of len(starts) elements and a cumsum."""
    values = per_segment.int()
    jumps = values - torch.cat([values.new_zeros(1), values[:-1]])
    delta = values.new_zeros(n + 1).index_add(0, starts.clamp(max=n), jumps)
    return delta[:n].cumsum(0, dtype=torch.int32)


def dense_to_jagged_forward(
    dense: Tensor, offsets: Sequence[Tensor], total_L: int | None = None
) -> Tensor:
    off = _one_offsets(offsets)
    if total_L is None:
        total_L = int(off[-1].item())
    batch, max_len = dense.shape[:2]
    inner = dense.shape[2:]
    if batch * max_len == 0:
        return dense.new_zeros((total_L, *inner))
    starts = off[:-1]
    rows = torch.arange(total_L, device=off.device, dtype=torch.int32)
    seg_base = torch.arange(batch, device=off.device) * max_len - starts
    src = rows + _segment_broadcast(seg_base, starts, total_L)
    # Jagged positions past max_len are not written and stay 0, as in fbgemm.
    limit = _segment_broadcast(starts + max_len, starts, total_L)
    valid = (rows < limit) & (rows < off[-1])
    gathered = dense.reshape(batch * max_len, *inner)[src.clamp(0, batch * max_len - 1)]
    valid = valid.reshape(-1, *([1] * len(inner)))
    return torch.where(valid, gathered, dense.new_zeros(()))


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


def concat_2d_jagged(
    values_left: Tensor,
    offsets_left: Tensor,
    values_right: Tensor,
    offsets_right: Tensor,
    output_size: int | None = None,
) -> Tensor:
    """recir's ``concat_2d_jagged``: sequence b is left b then right b, read with
    one gather from the two value tensors stacked. An empty side reads as zeros
    whatever its offsets, as split's backward passes it."""
    n_left, n_right = values_left.shape[0], values_right.shape[0]
    n = n_left + n_right if output_size is None else output_size
    batch = offsets_left.shape[0] - 1
    off_l, off_r = offsets_left.int(), offsets_right.int()
    starts = (off_l + off_r)[:batch]
    rows = torch.arange(n, device=values_left.device, dtype=torch.int32)
    # Left row off_l[b] + i sits at output starts[b] + i, and right row
    # off_r[b] + j at starts[b] + len_left[b] + j = off_r[b] + off_l[b + 1] + j.
    right_off = _segment_broadcast(off_r[:batch], starts, n)
    left_end = _segment_broadcast(off_l[1:], starts, n)
    is_left = rows < right_off + left_end
    src = torch.where(is_left, rows - right_off, n_left + rows - left_end)
    valid = rows < off_l[-1] + off_r[-1]
    if n_left == 0:
        valid = valid & ~is_left
    if n_right == 0:
        valid = valid & is_left
    stacked = torch.cat([values_left, values_right])
    if stacked.shape[0] == 0:
        return values_left.new_zeros((n, *values_left.shape[1:]))
    out = stacked[src.clamp(0, stacked.shape[0] - 1)]
    valid = valid.reshape(-1, *([1] * (out.dim() - 1)))
    return torch.where(valid, out, out.new_zeros(()))


def split_2d_jagged(
    values: Tensor,
    offsets_left: Tensor,
    offsets_right: Tensor,
    seq_len_a: int,
    seq_len_b: int,
) -> tuple[Tensor, Tensor]:
    """recir's ``split_2d_jagged``, the inverse of :func:`concat_2d_jagged`."""
    batch = offsets_left.shape[0] - 1
    off_l, off_r = offsets_left.int(), offsets_right.int()
    inner = values.shape[1:]

    def side(n: int, starts: Tensor, shift: Tensor, total: Tensor) -> Tensor:
        if values.shape[0] == 0:
            return values.new_zeros((n, *inner))
        rows = torch.arange(n, device=values.device, dtype=torch.int32)
        src = rows + _segment_broadcast(shift, starts, n)
        out = values[src.clamp(0, values.shape[0] - 1)]
        valid = (rows < total).reshape(-1, *([1] * len(inner)))
        return torch.where(valid, out, out.new_zeros(()))

    left = side(seq_len_a, off_l[:batch], off_r[:batch], off_l[-1])
    right = side(seq_len_b, off_r[:batch], off_l[1:], off_r[-1])
    return left, right


def add_timestamp_positional_embeddings(
    seq_embeddings: Tensor,
    seq_offsets: Tensor,
    pos_embeddings: Tensor,
    ts_embeddings: Tensor,
    timestamps: Tensor,
    max_seq_len: int,
    max_contextual_seq_len: int,
    seq_lengths: Tensor,
    num_targets: Tensor | None,
    interleave_targets: bool,
    time_bucket_fn: str,
) -> Tensor:
    """GR's ``pytorch_add_timestamp_positional_embeddings``: its ``[B,
    max_seq_len]`` position and time bucket indices are taken to the jagged
    rows, and the embeddings added there. Like GR's, it needs every sequence
    no longer than ``max_seq_len``."""
    pos_inds = _get_col_indices(
        max_seq_len=max_seq_len,
        max_contextual_seq_len=max_contextual_seq_len,
        max_pos_ind=int(pos_embeddings.size(0)),
        seq_lengths=seq_lengths,
        num_targets=num_targets,
        interleave_targets=interleave_targets,
    )
    # GR's time buckets, as in pytorch_add_timestamp_positional_embeddings.
    num_time_buckets = ts_embeddings.size(1) - 1
    padded_ts = jagged_to_padded_dense(
        values=timestamps.unsqueeze(-1),
        offsets=[seq_offsets],
        max_lengths=[max_seq_len],
        padding_value=0.0,
    ).squeeze(-1)
    query_time = torch.gather(
        padded_ts, dim=1, index=(seq_lengths - 1).unsqueeze(1).clamp(min=0)
    )
    ts = (query_time - padded_ts).clamp(min=1e-6) / 60.0
    ts = torch.log(ts) if time_bucket_fn == "log" else torch.sqrt(ts)
    ts = torch.clamp(ts.clamp(min=0).int(), min=0, max=num_time_buckets)

    off, total = [seq_offsets], seq_embeddings.shape[0]
    embeddings = torch.index_select(
        ts_embeddings, 0, dense_to_jagged_forward(ts, off, total)
    ) + torch.index_select(
        pos_embeddings, 0, dense_to_jagged_forward(pos_inds, off, total)
    )
    return seq_embeddings + embeddings.to(seq_embeddings.dtype)


def action_encoder_forward(
    self: ActionEncoder,
    max_uih_len: int,
    max_targets: int,
    uih_offsets: Tensor,
    target_offsets: Tensor,
    seq_embeddings: Tensor,
    seq_payloads: dict[str, Tensor],
) -> Tensor:
    """GR's ``ActionEncoder.forward``, concatenating each history row's action
    bits and a target flag instead of the embeddings built from them."""
    seq_actions = seq_payloads[self._action_feature_name]
    for threshold, weight in self._watchtime_to_action_thresholds_and_weights:
        watchtimes = seq_payloads[self._watchtime_feature_name]
        seq_actions = torch.bitwise_or(
            seq_actions, (watchtimes >= threshold).to(torch.int64) * weight
        )
    total_targets = seq_embeddings.size(0) - seq_actions.size(0)
    actions, is_target = concat_2D_jagged(
        max_seq_len=max_uih_len + max_targets,
        values_left=torch.stack([seq_actions, torch.zeros_like(seq_actions)], 1),
        values_right=seq_actions.new_tensor([0, 1]).expand(total_targets, 2),
        max_len_left=max_uih_len,
        max_len_right=max_targets,
        offsets_left=uih_offsets,
        offsets_right=target_offsets,
        kernel=self.hammer_kernel(),
    ).unbind(1)
    exploded = (
        torch.bitwise_and(
            actions.unsqueeze(-1), self._combined_action_weights.unsqueeze(0)
        )
        > 0
    )
    action_embeddings = (
        exploded.unsqueeze(-1) * self._action_embedding_table.unsqueeze(0)
    ).view(-1, self._num_action_types * self._action_embedding_dim)
    return torch.where(
        is_target.bool().unsqueeze(-1),
        self._target_action_embedding_table,
        action_embeddings,
    )


def recir_kernels() -> dict[str, Callable[..., object]]:
    """recir op name -> its TorchTPU implementation."""
    return {
        "concat_2d_jagged": concat_2d_jagged,
        "split_2d_jagged": split_2d_jagged,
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
    for name, fn in recir_kernels().items():
        if not has_kernel(f"recir::{name}", key):
            _impl("recir", name, fn, key)
            registered.append(f"recir::{name}")
    if gr_jagged._concat_2D_jagged_jagged is not concat_2D_jagged_jagged:
        gr_jagged._concat_2D_jagged_jagged = concat_2D_jagged_jagged
        gr_jagged._split_2D_jagged_jagged = split_2D_jagged_jagged
        registered.append("generative_recommenders: concat/split -> recir")
    if (
        gr_position.pytorch_add_timestamp_positional_embeddings
        is not add_timestamp_positional_embeddings
    ):
        gr_position.pytorch_add_timestamp_positional_embeddings = (
            add_timestamp_positional_embeddings
        )
        registered.append("generative_recommenders: jagged position embeddings")
    if ActionEncoder.forward is not action_encoder_forward:
        ActionEncoder.forward = action_encoder_forward
        registered.append("generative_recommenders: ActionEncoder concats actions")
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
