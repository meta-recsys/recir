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

# The ops' implementation on every backend (CompositeExplicitAutograd), also
# the TorchTPU trainers' fbgemm jagged kernels. Rows move with gathers only:
# TPU scatters serialize on colliding writes. Per-row values come from
# ``_segment_broadcast``, not from ``torch.searchsorted`` or a per-row lookup
# into a per-segment table, which TorchTPU lowers to one gather per row.
# Self-contained so this module is a leaf -- fbgemm_fallback routes to these
# custom ops rather than importing a shared impl, so no BUCK cycle.


def _segment_broadcast(
    per_segment: torch.Tensor, starts: torch.Tensor, n: int
) -> torch.Tensor:
    """``[n]`` int32: ``per_segment[s]`` at every position of segment ``s``, the
    segments starting at the non-decreasing ``starts``; positions past the last
    start take the last value. Each value's jump from its predecessor is added at
    its start and the sum taken: one scatter of len(starts) elements and a cumsum."""
    values = per_segment.int()
    jumps = values - torch.cat([values.new_zeros(1), values[:-1]])
    delta = values.new_zeros(n + 1).index_add(0, starts.clamp(max=n), jumps)
    return delta[:n].cumsum(0, dtype=torch.int32)


def _one_offsets(offsets: Sequence[torch.Tensor]) -> torch.Tensor:
    if len(offsets) != 1:
        raise NotImplementedError(
            f"only one jagged dimension is supported, got {len(offsets)}"
        )
    return offsets[0].long()


def jagged_to_padded_dense_forward(
    values: torch.Tensor,
    offsets: Sequence[torch.Tensor],
    max_lengths: Sequence[int],
    padding_value: float = 0.0,
) -> torch.Tensor:
    """``[B, max_len, ...]``: row ``b`` of the jagged ``values``, padded."""
    off = _one_offsets(offsets)
    (max_len,) = max_lengths
    batch = off.shape[0] - 1
    inner = values.shape[1:]
    if values.shape[0] == 0:
        return values.new_full((batch, max_len, *inner), padding_value)
    starts = off[:-1]
    pos = torch.arange(max_len, device=off.device)
    mask = pos[None, :] < (off[1:] - starts)[:, None]
    positions = torch.where(mask, starts[:, None] + pos[None, :], 0)
    gathered = values[positions]
    mask = mask.reshape(*mask.shape, *([1] * len(inner)))
    return torch.where(mask, gathered, values.new_full((), padding_value))


def dense_to_jagged_forward(
    dense: torch.Tensor,
    offsets: Sequence[torch.Tensor],
    total_L: Optional[int] = None,
) -> torch.Tensor:
    """``[total_L, ...]``: the first ``len(b)`` rows of each ``dense[b]``. Jagged
    positions past ``max_len`` are zeros, as in fbgemm."""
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
    limit = _segment_broadcast(starts + max_len, starts, total_L)
    valid = (rows < limit) & (rows < off[-1])
    gathered = dense.reshape(batch * max_len, *inner)[src.clamp(0, batch * max_len - 1)]
    valid = valid.reshape(-1, *([1] * len(inner)))
    return torch.where(valid, gathered, dense.new_zeros(()))


def concat_2d_jagged(
    values_left: torch.Tensor,
    offsets_left: torch.Tensor,
    values_right: torch.Tensor,
    offsets_right: torch.Tensor,
    output_size: Optional[int] = None,
) -> torch.Tensor:
    """Sequence b is left b then right b, read with one gather from the two value
    tensors stacked. Rows past the sequences, up to ``output_size``, are zeros;
    an empty side reads as zeros whatever its offsets, as split's backward
    passes it."""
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
    values: torch.Tensor,
    offsets_left: torch.Tensor,
    offsets_right: torch.Tensor,
    seq_len_a: int,
    seq_len_b: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The inverse of :func:`concat_2d_jagged`: ``seq_len_a`` left and
    ``seq_len_b`` right rows, zeros past the sequences."""
    batch = offsets_left.shape[0] - 1
    off_l, off_r = offsets_left.int(), offsets_right.int()
    inner = values.shape[1:]

    def side(
        n: int, starts: torch.Tensor, shift: torch.Tensor, total: torch.Tensor
    ) -> torch.Tensor:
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


def _dense_to_jagged_kernel(
    dense: torch.Tensor,
    offsets: List[torch.Tensor],
    total_L: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return dense_to_jagged_forward(dense, offsets, total_L), offsets[0]


_LIB.impl("dense_to_jagged", _dense_to_jagged_kernel, "CompositeExplicitAutograd")
_LIB.impl(
    "jagged_to_padded_dense",
    jagged_to_padded_dense_forward,
    "CompositeExplicitAutograd",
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


_LIB.impl("concat_2d_jagged", concat_2d_jagged, "CompositeExplicitAutograd")
_LIB.impl("split_2d_jagged", split_2d_jagged, "CompositeExplicitAutograd")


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
