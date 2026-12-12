# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.


"""``recir::dense_to_jagged``, ``recir::jagged_to_padded_dense``,
``recir::concat_2d_jagged``, ``recir::split_2d_jagged`` and
``recir::replace_last_n_jagged`` custom ops.

These ops provide shard-local jagged operations for non-uniform offsets
on TPU/GSPMD. The torchax lowering runs inside jax.shard_map over the
"torch_dist" batch axis, keeping activations batch-sharded and avoiding
the 122GB replicated buffer OOM.

The ops are each other's backward:
- dense_to_jagged <-> jagged_to_padded_dense
- concat_2d_jagged <-> split_2d_jagged
"""

from typing import Any, List, Optional, Sequence

import torch
# Pure-torch jagged<->dense gathers (eager-CPU fallback for the custom ops
# below). Self-contained so this module is a leaf -- fbgemm_fallback routes
# to these custom ops rather than importing a shared impl, so no BUCK cycle.


def _jagged_to_padded_dense_impl(
    values: torch.Tensor,
    offsets: List[torch.Tensor],
    max_lengths: Sequence[int],
    padding_value: float = 0.0,
) -> torch.Tensor:
    seq_offsets = offsets[0]
    max_len = max_lengths[0]
    B = seq_offsets.shape[0] - 1

    # Fully-padded fast path
    if values.shape[0] == B * max_len:
        if values.dim() == 1:
            return values.reshape(B, max_len)
        return values.reshape(B, max_len, *values.shape[1:])

    # No values (every segment empty): all padding; the gather below would index row 0
    if values.shape[0] == 0:
        return torch.full(
            (B, max_len, *values.shape[1:]),
            padding_value,
            dtype=values.dtype,
            device=values.device,
        )

    starts = seq_offsets[:-1]  # (B,)
    lengths = seq_offsets[1:] - seq_offsets[:-1]  # (B,)
    col_range = torch.arange(max_len, device=values.device)  # (N,)
    mask = col_range.unsqueeze(0) < lengths.unsqueeze(1)  # (B, N)

    flat_indices = starts.unsqueeze(1) + col_range.unsqueeze(0)  # (B, N)
    flat_indices = flat_indices.clamp(0, max(values.shape[0] - 1, 0))

    if values.dim() == 1:
        gathered = values[flat_indices.reshape(-1)].reshape(B, max_len)
        result = torch.where(mask, gathered, torch.full_like(gathered, padding_value))
    else:
        flat_idx = flat_indices.reshape(-1)
        gathered = values[flat_idx].reshape(B, max_len, *values.shape[1:])
        mask_exp = mask.reshape(B, max_len, *([1] * (values.dim() - 1)))
        mask_exp = mask_exp.expand_as(gathered)
        result = torch.where(
            mask_exp, gathered, torch.full_like(gathered, padding_value)
        )
    return result


def _dense_to_jagged_forward_impl(
    dense: torch.Tensor,
    offsets: List[torch.Tensor],
    total_L: Optional[int] = None,
) -> torch.Tensor:
    """Forward-only variant: returns just the jagged values tensor."""
    seq_offsets = offsets[0]  # (B+1,)
    B = dense.shape[0]
    N = dense.shape[1]

    if total_L is None:
        total_L = int(seq_offsets[-1].item())

    device = dense.device
    if total_L == 0:
        out_shape = (0,) if dense.dim() == 2 else (0, dense.shape[2])
        return torch.zeros(out_shape, dtype=dense.dtype, device=device)

    # Fully-padded fast path
    if total_L == B * N:
        if dense.dim() == 2:
            return dense.reshape(total_L)
        return dense.reshape(total_L, dense.shape[2])

    lengths = seq_offsets[1:] - seq_offsets[:-1]  # (B,)

    j = torch.arange(total_L, device=device)  # (total_L,)
    markers = torch.zeros(total_L, dtype=torch.int64, device=device)
    boundaries = seq_offsets[1:-1]  # (B-1,) interior segment starts
    in_range = (boundaries < total_L).to(torch.int64)  # (B-1,)
    bidx = boundaries.clamp(0, max(total_L - 1, 0)).to(torch.int64)  # (B-1,)
    markers = markers.scatter_add(0, bidx, in_range)  # tiny scatter: B-1 updates
    seg = torch.cumsum(markers, 0).clamp(0, B - 1)  # (total_L,) segment id
    intra = j - seq_offsets[seg]  # (total_L,) offset within segment
    valid = (j < seq_offsets[B]) & (intra >= 0) & (intra < lengths[seg])
    flat_src = (seg * N + intra).clamp(0, max(B * N - 1, 0))  # (total_L,)

    zero = torch.zeros((), dtype=dense.dtype, device=device)
    if dense.dim() == 2:
        gathered = dense.reshape(B * N)[flat_src]
        return torch.where(valid, gathered, zero)
    else:
        D = dense.shape[2]
        gathered = dense.reshape(B * N, D)[flat_src]
        return torch.where(valid.unsqueeze(1), gathered, zero)


_LIB = torch.library.Library("recir", "FRAGMENT")

# Schema for dense_to_jagged: (dense, offsets, total_L?) -> (jagged, offsets)
# Returns offsets for API compatibility with fbgemm op
_DENSE_TO_JAGGED_SCHEMA = "dense_to_jagged(Tensor dense, Tensor[] offsets, int? total_L=None) -> (Tensor, Tensor)"

# Schema for jagged_to_padded_dense: (values, offsets, max_lengths, padding_value?) -> Tensor
_JAGGED_TO_PADDED_DENSE_SCHEMA = "jagged_to_padded_dense(Tensor values, Tensor[] offsets, int[] max_lengths, float padding_value=0) -> Tensor"

# Schema for concat_2d_jagged: (values_left, offsets_left, values_right, offsets_right) -> Tensor
# Concatenates two jagged tensors along the sequence dimension. The backward is
# split_2d_jagged (registered via register_autograd), so no separate backward op.
_CONCAT_2D_JAGGED_SCHEMA = "concat_2d_jagged(Tensor values_left, Tensor offsets_left, Tensor values_right, Tensor offsets_right, SymInt? output_size=None) -> Tensor"

# Schema for split_2d_jagged: (values, offsets_left, offsets_right) -> (Tensor, Tensor)
# Splits a jagged tensor into left and right parts. The backward is
# concat_2d_jagged (registered via register_autograd), so no separate backward op.
_SPLIT_2D_JAGGED_SCHEMA = "split_2d_jagged(Tensor values, Tensor offsets_left, Tensor offsets_right, SymInt seq_len_a, SymInt seq_len_b) -> (Tensor, Tensor)"

# Schema for replace_last_n_jagged: the last len(right) rows of each left
# sequence take the right rows (hammer's replace_last_n_with_jagged). The
# backward is replace_last_n_jagged_backward.
_REPLACE_LAST_N_JAGGED_SCHEMA = "replace_last_n_jagged(Tensor values_left, Tensor offsets_left, Tensor values_right, Tensor offsets_right) -> Tensor"
_REPLACE_LAST_N_JAGGED_BACKWARD_SCHEMA = "replace_last_n_jagged_backward(Tensor grad, Tensor offsets_left, Tensor offsets_right, SymInt num_right) -> (Tensor, Tensor)"

_LIB.define(_DENSE_TO_JAGGED_SCHEMA)
_LIB.define(_JAGGED_TO_PADDED_DENSE_SCHEMA)
_LIB.define(_CONCAT_2D_JAGGED_SCHEMA)
_LIB.define(_SPLIT_2D_JAGGED_SCHEMA)
_LIB.define(_REPLACE_LAST_N_JAGGED_SCHEMA)
_LIB.define(_REPLACE_LAST_N_JAGGED_BACKWARD_SCHEMA)


def _dense_to_jagged_cpu(
    dense: torch.Tensor,
    offsets: List[torch.Tensor],
    total_L: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU fallback: use the existing fbgemm_fallback implementation."""
    result = _dense_to_jagged_forward_impl(dense, offsets, total_L)
    return result, offsets[0]


def _jagged_to_padded_dense_cpu(
    values: torch.Tensor,
    offsets: List[torch.Tensor],
    max_lengths: List[int],
    padding_value: float = 0.0,
) -> torch.Tensor:
    """CPU fallback: use the existing fbgemm_fallback implementation."""
    return _jagged_to_padded_dense_impl(values, offsets, max_lengths, padding_value)


# Register CPU implementations
_LIB.impl("dense_to_jagged", _dense_to_jagged_cpu, "CompositeExplicitAutograd")
_LIB.impl(
    "jagged_to_padded_dense", _jagged_to_padded_dense_cpu, "CompositeExplicitAutograd"
)


# Fake tensor implementations for torch.compile
@torch.library.register_fake("recir::dense_to_jagged")
def _dense_to_jagged_fake(
    dense: torch.Tensor,
    offsets: List[torch.Tensor],
    total_L: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fake tensor implementation: infer output shape from inputs."""
    seq_offsets = offsets[0]
    if total_L is None:
        total_L = int(seq_offsets[-1].item()) if seq_offsets.numel() > 0 else 0

    # Output is [total_L, D] where D is dense.shape[2] if 3D, else 1D
    if dense.dim() == 2:
        out_shape = (total_L,)
    else:
        out_shape = (total_L, dense.shape[2])

    # Allocate outputs in the AMBIENT fake mode (do NOT open a new
    # FakeTensorMode -- the inputs belong to make_fx's fake mode and mixing
    # modes is unsupported -> "Mixing fake modes NYI"). new_empty/empty_like
    # inherit the input's fake mode + device (output follows the dense/compute
    # device).
    out = dense.new_empty(out_shape)
    out_offsets = torch.empty_like(seq_offsets)
    return out, out_offsets


@torch.library.register_fake("recir::jagged_to_padded_dense")
def _jagged_to_padded_dense_fake(
    values: torch.Tensor,
    offsets: List[torch.Tensor],
    max_lengths: List[int],
    padding_value: float = 0.0,
) -> torch.Tensor:
    """Fake tensor implementation: infer output shape from inputs."""
    seq_offsets = offsets[0]
    B = seq_offsets.shape[0] - 1
    max_len = max_lengths[0]

    # Output is [B, max_len, D] where D is values.shape[1] if 2D
    if values.dim() == 1:
        out_shape = (B, max_len)
    else:
        out_shape = (B, max_len, values.shape[1])

    # Allocate in the ambient fake mode (no new FakeTensorMode -- see above).
    out = values.new_empty(out_shape)
    return out


def _concat_2d_jagged_with_output_size_cpu(
    values_left: torch.Tensor,
    offsets_left: torch.Tensor,
    values_right: torch.Tensor,
    offsets_right: torch.Tensor,
    output_size: int,
) -> torch.Tensor:
    """CPU fallback: per-sample interleave concat via searchsorted+index_select.

    Self-contained to avoid a dependency cycle with dispatchers that route
    into this op.
    """
    n = offsets_left.shape[0] - 1
    la = offsets_left[1:] - offsets_left[:-1]
    comb = offsets_left + offsets_right  # cumulative combined offsets
    p = torch.arange(output_size, device=values_left.device)
    b = torch.clamp(torch.searchsorted(comb[1:], p, right=True), 0, n - 1)
    intra = p - comb[b]
    is_left = intra < la[b]
    valid = p < comb[-1]
    safe_left = torch.cat(
        [values_left, values_left.new_zeros((1,) + values_left.shape[1:])], dim=0
    )
    safe_right = torch.cat(
        [values_right, values_right.new_zeros((1,) + values_right.shape[1:])],
        dim=0,
    )
    src_left = offsets_left[b] + intra
    src_right = offsets_right[b] + intra - la[b]
    src_left = torch.where(valid & is_left, src_left, values_left.shape[0])
    src_right = torch.where(valid & ~is_left, src_right, values_right.shape[0])
    # An empty side reads as zeros whatever its offsets.
    if values_left.shape[0] == 0:
        src_left = torch.zeros_like(src_left)
    if values_right.shape[0] == 0:
        src_right = torch.zeros_like(src_right)
    return safe_left.index_select(0, src_left) + safe_right.index_select(0, src_right)


def _concat_2d_jagged_cpu(
    values_left: torch.Tensor,
    offsets_left: torch.Tensor,
    values_right: torch.Tensor,
    offsets_right: torch.Tensor,
    output_size: Optional[int] = None,
) -> torch.Tensor:
    if output_size is None:
        output_size = values_left.shape[0] + values_right.shape[0]
    return _concat_2d_jagged_with_output_size_cpu(
        values_left,
        offsets_left,
        values_right,
        offsets_right,
        output_size,
    )


def _split_2d_jagged_cpu(
    values: torch.Tensor,
    offsets_left: torch.Tensor,
    offsets_right: torch.Tensor,
    seq_len_a: int,
    seq_len_b: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU fallback: inverse interleave split via searchsorted+index_select.

    Self-contained to avoid a dependency cycle with the dispatcher that routes
    into this op.
    """
    n = offsets_left.shape[0] - 1
    safe_values = torch.cat([values, values.new_zeros((1,) + values.shape[1:])], dim=0)
    zero_index = values.shape[0]
    pa = torch.arange(seq_len_a, device=values.device)
    valid_left = pa < offsets_left[-1]
    ba = torch.clamp(torch.searchsorted(offsets_left[1:], pa, right=True), 0, n - 1)
    left_index = torch.where(valid_left, pa + offsets_right[ba], zero_index)
    left = safe_values.index_select(0, left_index)
    pb = torch.arange(seq_len_b, device=values.device)
    valid_right = pb < offsets_right[-1]
    bb = torch.clamp(torch.searchsorted(offsets_right[1:], pb, right=True), 0, n - 1)
    right_index = torch.where(valid_right, pb + offsets_left[bb + 1], zero_index)
    right = safe_values.index_select(0, right_index)
    return left, right


# Register CPU implementations
_LIB.impl("concat_2d_jagged", _concat_2d_jagged_cpu, "CompositeExplicitAutograd")
_LIB.impl("split_2d_jagged", _split_2d_jagged_cpu, "CompositeExplicitAutograd")


# Fake tensor implementations
@torch.library.register_fake("recir::concat_2d_jagged")
def _concat_2d_jagged_fake(
    values_left: torch.Tensor,
    offsets_left: torch.Tensor,
    values_right: torch.Tensor,
    offsets_right: torch.Tensor,
    output_size: Optional[int] = None,
) -> torch.Tensor:
    """Fake tensor implementation for concat."""
    total_L = (
        values_left.shape[0] + values_right.shape[0]
        if output_size is None
        else output_size
    )
    if values_left.dim() == 1:
        out_shape = (total_L,)
    else:
        out_shape = (total_L, values_left.shape[1])
    out = values_left.new_empty(out_shape)
    return out


@torch.library.register_fake("recir::split_2d_jagged")
def _split_2d_jagged_fake(
    values: torch.Tensor,
    offsets_left: torch.Tensor,
    offsets_right: torch.Tensor,
    seq_len_a: int,
    seq_len_b: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fake tensor implementation for split with caller-provided output sizes."""
    if values.dim() == 1:
        left_shape = (seq_len_a,)
        right_shape = (seq_len_b,)
    else:
        D = values.shape[1]
        left_shape = (seq_len_a, D)
        right_shape = (seq_len_b, D)

    left = values.new_empty(left_shape)
    right = values.new_empty(right_shape)
    return left, right


# Autograd for concat/split (they are duals)
def _concat_2d_jagged_autograd_setup_context(
    ctx: Any,
    inputs: tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[int]
    ],
    output: torch.Tensor,
) -> None:
    values_left, offsets_left, values_right, offsets_right, output_size = inputs
    ctx.save_for_backward(offsets_left, offsets_right)
    ctx.left_shape = values_left.shape
    ctx.right_shape = values_right.shape


def _concat_2d_jagged_autograd_backward(
    ctx: Any,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, None, torch.Tensor, None, None]:
    # Backward of concat is split (per-sample), NOT a flat slice.
    offsets_left, offsets_right = ctx.saved_tensors
    seq_len_a = ctx.left_shape[0]
    seq_len_b = ctx.right_shape[0]
    grad_left, grad_right = torch.ops.recir.split_2d_jagged(
        grad_output, offsets_left, offsets_right, seq_len_a, seq_len_b
    )
    return grad_left, None, grad_right, None, None


def _split_2d_jagged_autograd_setup_context(
    ctx: Any,
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int],
    output: tuple[torch.Tensor, torch.Tensor],
) -> None:
    values, offsets_left, offsets_right, seq_len_a, seq_len_b = inputs
    ctx.save_for_backward(offsets_left, offsets_right)
    ctx.values_shape = values.shape
    ctx.set_materialize_grads(False)


def _split_2d_jagged_autograd_backward(
    ctx: Any,
    grad_left: torch.Tensor | None,
    grad_right: torch.Tensor | None,
) -> tuple[torch.Tensor | None, None, None, None, None]:
    # Backward of split is concat (per-sample), NOT a flat cat. An output
    # without a gradient becomes an empty side, which concat reads as zeros.
    if grad_left is None and grad_right is None:
        return None, None, None, None, None
    offsets_left, offsets_right = ctx.saved_tensors
    present = grad_left if grad_left is not None else grad_right
    assert present is not None
    empty = present.new_empty((0,) + tuple(present.shape[1:]))
    grad_output = torch.ops.recir.concat_2d_jagged(
        empty if grad_left is None else grad_left,
        offsets_left,
        empty if grad_right is None else grad_right,
        offsets_right,
        ctx.values_shape[0],
    )
    return grad_output, None, None, None, None


torch.library.register_autograd(
    "recir::concat_2d_jagged",
    _concat_2d_jagged_autograd_backward,
    setup_context=_concat_2d_jagged_autograd_setup_context,
)
torch.library.register_autograd(
    "recir::split_2d_jagged",
    _split_2d_jagged_autograd_backward,
    setup_context=_split_2d_jagged_autograd_setup_context,
)


def _replace_zone(
    offsets_left: torch.Tensor,
    offsets_right: torch.Tensor,
    total_len: int,
    num_right: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per left row: whether a right row replaces it, and which (num_right if none)."""
    lengths_left = offsets_left[1:] - offsets_left[:-1]
    lengths_right = offsets_right[1:] - offsets_right[:-1]
    positions = torch.arange(total_len, device=offsets_left.device)
    batch = torch.searchsorted(offsets_left[1:], positions, right=True)
    # ``values_left`` may be padded past the last sequence, as recir's packed
    # layout pads it; searchsorted puts those rows one batch past the end.
    packed = positions < offsets_left[-1]
    batch = batch.clamp(max=lengths_left.numel() - 1)
    local = positions - offsets_left[batch]
    threshold = lengths_left[batch] - lengths_right[batch]
    right_index = (offsets_right[batch] + (local - threshold)).clamp(
        min=0, max=num_right
    )
    return packed & (local >= threshold), right_index


def _replace_last_n_jagged_cpu(
    values_left: torch.Tensor,
    offsets_left: torch.Tensor,
    values_right: torch.Tensor,
    offsets_right: torch.Tensor,
) -> torch.Tensor:
    """CPU fallback, the formulation of hammer's pytorch_replace_last_n_with_jagged."""
    in_zone, right_index = _replace_zone(
        offsets_left, offsets_right, values_left.shape[0], values_right.shape[0]
    )
    safe_right = torch.nn.functional.pad(values_right, (0, 0, 0, 1))
    return torch.where(
        in_zone.unsqueeze(-1), safe_right.index_select(0, right_index), values_left
    )


def _replace_last_n_jagged_backward_cpu(
    grad: torch.Tensor,
    offsets_left: torch.Tensor,
    offsets_right: torch.Tensor,
    num_right: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The autograd of ``_replace_last_n_jagged_cpu``: where, then index_add."""
    in_zone, right_index = _replace_zone(
        offsets_left, offsets_right, grad.shape[0], num_right
    )
    zone = in_zone.unsqueeze(-1)
    zeros = torch.zeros_like(grad)
    grad_right = grad.new_zeros((num_right + 1, *grad.shape[1:])).index_add(
        0, right_index, torch.where(zone, grad, zeros)
    )
    return torch.where(zone, zeros, grad), grad_right[:num_right]


_LIB.impl(
    "replace_last_n_jagged", _replace_last_n_jagged_cpu, "CompositeExplicitAutograd"
)
_LIB.impl(
    "replace_last_n_jagged_backward",
    _replace_last_n_jagged_backward_cpu,
    "CompositeExplicitAutograd",
)


@torch.library.register_fake("recir::replace_last_n_jagged")
def _replace_last_n_jagged_fake(
    values_left: torch.Tensor,
    offsets_left: torch.Tensor,
    values_right: torch.Tensor,
    offsets_right: torch.Tensor,
) -> torch.Tensor:
    return values_left.new_empty(values_left.shape)


@torch.library.register_fake("recir::replace_last_n_jagged_backward")
def _replace_last_n_jagged_backward_fake(
    grad: torch.Tensor,
    offsets_left: torch.Tensor,
    offsets_right: torch.Tensor,
    num_right: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return grad.new_empty(grad.shape), grad.new_empty((num_right, *grad.shape[1:]))


def _replace_last_n_jagged_autograd_setup_context(
    ctx: Any,
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    output: torch.Tensor,
) -> None:
    _, offsets_left, values_right, offsets_right = inputs
    ctx.save_for_backward(offsets_left, offsets_right)
    ctx.num_right = values_right.shape[0]


def _replace_last_n_jagged_autograd_backward(
    ctx: Any,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, None, torch.Tensor, None]:
    offsets_left, offsets_right = ctx.saved_tensors
    grad_left, grad_right = torch.ops.recir.replace_last_n_jagged_backward(
        grad_output, offsets_left, offsets_right, ctx.num_right
    )
    return grad_left, None, grad_right, None


torch.library.register_autograd(
    "recir::replace_last_n_jagged",
    _replace_last_n_jagged_autograd_backward,
    setup_context=_replace_last_n_jagged_autograd_setup_context,
)
