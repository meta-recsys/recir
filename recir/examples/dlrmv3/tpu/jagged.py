# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Packed jagged concat/split for the DLRMv3 step on TPU.

With ``HammerKernel.PYTORCH``, generative-recommenders' ``concat_2D_jagged`` and
``split_2D_jagged`` pad both sides to ``[B, max_len]``, interleave them and
convert back to jagged (``jagged_to_padded_dense`` + ``dense_to_jagged``). On
TPU that is a gather over ~4x the real tokens (half of a token-budget block's
rows are empty dummy rows, padded anyway) plus a per-sequence block copy.
While the step is traced, :func:`recir_jagged_ops` rebinds them to recir's
packed ops (``torch.ops.recir.concat_2d_jagged`` / ``split_2d_jagged``), which
index only real tokens and run sample-sharded: each device's block is whole
sequences, as DLRMv3's token-budget batches guarantee.
"""

import contextlib
import functools
from collections.abc import Iterator
from typing import Any, Callable, Optional, Tuple

import generative_recommenders.ops.jagged_tensors as gr_jagged_tensors
import generative_recommenders.ops.position as gr_position
import jax
import jax.numpy as jnp
import recir.ops.jagged_ops  # noqa: F401 -- registers torch.ops.recir.*_2d_jagged
import torch
from generative_recommenders.common import jagged_to_padded_dense
from generative_recommenders.ops.pytorch.pt_position import _get_col_indices
from jax.sharding import Mesh, PartitionSpec as P
from recir.torchax.ops.decorators import op
from recir.torchax.ops.jagged_ops import _DP_AXIS, _segment_broadcast


def _offsets(
    offsets: Optional[torch.Tensor],
    max_len: Optional[int],
    other: Optional[torch.Tensor],
) -> torch.Tensor:
    """``offsets``, or those of a dense side: ``max_len`` per row."""
    if offsets is not None:
        return offsets
    assert max_len is not None and other is not None
    return max_len * torch.arange(
        other.shape[0], device=other.device, dtype=other.dtype
    )


def concat_2D_jagged(
    values_left: torch.Tensor,
    values_right: torch.Tensor,
    max_len_left: Optional[int],
    max_len_right: Optional[int],
    offsets_left: Optional[torch.Tensor],
    offsets_right: Optional[torch.Tensor],
) -> torch.Tensor:
    """``pytorch_concat_2D_jagged`` as ``torch.ops.recir.concat_2d_jagged``."""
    return torch.ops.recir.concat_2d_jagged(
        values_left,
        _offsets(offsets_left, max_len_left, offsets_right),
        values_right,
        _offsets(offsets_right, max_len_right, offsets_left),
    )


def split_2D_jagged(
    max_seq_len: int,
    values: torch.Tensor,
    max_len_left: Optional[int],
    max_len_right: Optional[int],
    offsets_left: Optional[torch.Tensor],
    offsets_right: Optional[torch.Tensor],
    total_len_left: Optional[int] = None,
    total_len_right: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``pytorch_split_2D_jagged`` as ``torch.ops.recir.split_2d_jagged``, which
    needs both totals statically; with neither known it keeps GR's version."""
    if total_len_left is None and total_len_right is None:
        return _ORIGINAL_SPLIT(
            max_seq_len,
            values,
            max_len_left,
            max_len_right,
            offsets_left,
            offsets_right,
            total_len_left,
            total_len_right,
        )
    total = int(values.shape[0])
    if total_len_left is None:
        assert total_len_right is not None
        total_len_left = total - total_len_right
    if total_len_right is None:
        total_len_right = total - total_len_left
    return torch.ops.recir.split_2d_jagged(
        values,
        _offsets(offsets_left, max_len_left, offsets_right),
        _offsets(offsets_right, max_len_right, offsets_left),
        total_len_left,
        total_len_right,
    )


_ORIGINAL_SPLIT = gr_jagged_tensors.pytorch_split_2D_jagged


_ORIGINAL_POSITIONS = gr_position.pytorch_add_timestamp_positional_embeddings

# GR's positional encoder pads the sequences to ``[B, max_seq_len]`` to index its
# tables and converts back to jagged. ``dlrmv3::position_indices`` gives each
# token its position and time bucket directly, so the tables are read per token.
_POSITION_LIB: Optional[torch.library.Library] = None


def _position_indices_eager(
    seq_offsets: torch.Tensor,
    num_targets: torch.Tensor,
    timestamps: torch.Tensor,
    max_contextual_seq_len: int,
    max_pos_ind: int,
    num_time_buckets: int,
    log_time_buckets: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``pytorch_add_timestamp_positional_embeddings``' position and time-bucket
    indices, for the tokens instead of the padded ``[B, max_seq_len]`` grid."""
    lengths = seq_offsets[1:] - seq_offsets[:-1]
    n = timestamps.shape[0]
    sample = torch.repeat_interleave(
        torch.arange(lengths.numel(), device=lengths.device), lengths, output_size=n
    )
    pos = torch.arange(n, device=lengths.device) - seq_offsets[:-1][sample]
    high = (lengths - num_targets)[sample]
    col = (high - torch.minimum(pos, high) + max_contextual_seq_len).clamp(
        max=max_pos_ind - 1
    )
    col = torch.where(pos < max_contextual_seq_len, pos, col)
    query_time = timestamps[(seq_offsets[1:] - 1).clamp(min=0)][sample]
    ts = (query_time - timestamps).clamp(min=1e-6) / 60.0
    ts = torch.log(ts) if log_time_buckets else torch.sqrt(ts)
    return col, ts.clamp(min=0).int().clamp(min=0, max=num_time_buckets)


def _position_indices_fake(
    seq_offsets: torch.Tensor,
    num_targets: torch.Tensor,
    timestamps: torch.Tensor,
    max_contextual_seq_len: int,
    max_pos_ind: int,
    num_time_buckets: int,
    log_time_buckets: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n = timestamps.shape[0]
    return (
        timestamps.new_empty((n,), dtype=torch.int64),
        timestamps.new_empty((n,), dtype=torch.int32),
    )


def _broadcast_per_sample(per_sample: Any, starts: Any, n: int) -> Any:
    """``_segment_broadcast`` for any integer width: 64-bit values go as two
    32-bit words, which its wrapping int32 prefix sum reproduces exactly."""
    if per_sample.dtype.itemsize <= 4:
        return _segment_broadcast(per_sample, starts, n).astype(per_sample.dtype)
    words = jax.lax.bitcast_convert_type(per_sample, jnp.int32)
    columns = [_segment_broadcast(words[:, k], starts, n) for k in range(2)]
    return jax.lax.bitcast_convert_type(jnp.stack(columns, -1), per_sample.dtype)


def _position_indices_local(
    lengths: Any,
    num_targets: Any,
    timestamps: Any,
    max_contextual_seq_len: int,
    max_pos_ind: int,
    num_time_buckets: int,
    log_time_buckets: bool,
) -> Tuple[Any, Any]:
    """One device's tokens: whole sequences, as DLRMv3's token-budget blocks are."""
    n = timestamps.shape[0]
    lengths = lengths.astype(jnp.int32)
    ends = jnp.cumsum(lengths)
    starts = ends - lengths
    pos = jnp.arange(n, dtype=jnp.int32) - _segment_broadcast(starts, starts, n)
    high = _segment_broadcast(lengths - num_targets.astype(jnp.int32), starts, n)
    col = jnp.minimum(
        high - jnp.minimum(pos, high) + max_contextual_seq_len, max_pos_ind - 1
    )
    col = jnp.where(pos < max_contextual_seq_len, pos, col)
    last = timestamps[jnp.clip(ends - 1, 0, max(n - 1, 0))]
    delta = _broadcast_per_sample(last, starts, n) - timestamps
    # As torchax lowers GR's ``clamp(min=1e-6)`` on the integer delta: to JAX's
    # default float, float64 under JAX_ENABLE_X64. Bucketing in float32 instead
    # puts ~0.002% of tokens one bucket higher than the traced GR version.
    ts = jnp.clip(delta, 1e-6) / 60.0
    ts = jnp.log(ts) if log_time_buckets else jnp.sqrt(ts)
    ts = jnp.clip(jnp.maximum(ts, 0).astype(jnp.int32), 0, num_time_buckets)
    return col.astype(jnp.int64), ts


def _position_indices_jax(
    seq_offsets: Any,
    num_targets: Any,
    timestamps: Any,
    max_contextual_seq_len: int,
    max_pos_ind: int,
    num_time_buckets: int,
    log_time_buckets: bool,
) -> Tuple[Any, Any]:
    local = functools.partial(
        _position_indices_local,
        max_contextual_seq_len=max_contextual_seq_len,
        max_pos_ind=max_pos_ind,
        num_time_buckets=num_time_buckets,
        log_time_buckets=log_time_buckets,
    )
    lengths = jnp.diff(seq_offsets)
    if len(jax.devices()) <= 1:
        return local(lengths, num_targets, timestamps)
    spec = P(_DP_AXIS)
    sharded: Callable[..., Any] = jax.shard_map(
        local,
        mesh=Mesh(jax.devices(), (_DP_AXIS,)),
        in_specs=(spec, spec, spec),
        out_specs=(spec, spec),
        check_vma=False,
    )
    return sharded(lengths, num_targets, timestamps)


def _register_position_op() -> None:
    global _POSITION_LIB
    if _POSITION_LIB is not None:
        return
    lib = torch.library.Library("dlrmv3", "DEF")
    lib.define(
        "position_indices(Tensor seq_offsets, Tensor num_targets, Tensor timestamps, "
        "int max_contextual_seq_len, int max_pos_ind, int num_time_buckets, "
        "bool log_time_buckets) -> (Tensor, Tensor)"
    )
    lib.impl("position_indices", _position_indices_eager, "CompositeExplicitAutograd")
    torch.library.register_fake(
        "dlrmv3::position_indices", _position_indices_fake, lib=lib
    )
    op(torch.ops.dlrmv3.position_indices.default)(_position_indices_jax)
    lib.define(
        "padded_rows(Tensor values, Tensor seq_offsets, int max_seq_len) -> Tensor"
    )
    lib.impl("padded_rows", _padded_rows_eager, "CompositeExplicitAutograd")
    torch.library.register_fake("dlrmv3::padded_rows", _padded_rows_fake, lib=lib)
    op(torch.ops.dlrmv3.padded_rows.default)(_padded_rows_jax)
    _POSITION_LIB = lib


def _padded_rows_eager(
    values: torch.Tensor, seq_offsets: torch.Tensor, max_seq_len: int
) -> torch.Tensor:
    """``jagged_to_padded_dense`` flattened to ``[B * max_seq_len, D]``."""
    return torch.ops.fbgemm.jagged_to_padded_dense(
        values, [seq_offsets], [max_seq_len], 0.0
    ).reshape(-1, values.shape[-1])


def _padded_rows_fake(
    values: torch.Tensor, seq_offsets: torch.Tensor, max_seq_len: int
) -> torch.Tensor:
    return values.new_empty(
        ((seq_offsets.shape[0] - 1) * max_seq_len, values.shape[-1])
    )


def _padded_rows_local(values: Any, lengths: Any, max_seq_len: int) -> Any:
    """Rows gathered straight into the flat padded layout: building the
    ``[B, max_seq_len, D]`` padded tensor and flattening it costs a layout
    copy on TPU (1.4 ms per DLRMv3 step at f32 x 512)."""
    lengths = lengths.astype(jnp.int32)
    starts = jnp.cumsum(lengths) - lengths
    column = jnp.arange(max_seq_len, dtype=jnp.int32)
    index = jnp.clip(starts[:, None] + column, 0, max(values.shape[0] - 1, 0))
    valid = (column < lengths[:, None]).reshape(-1, 1)
    return jnp.where(valid, values[index.reshape(-1)], jnp.zeros((), values.dtype))


def _padded_rows_jax(values: Any, seq_offsets: Any, max_seq_len: int) -> Any:
    local = functools.partial(_padded_rows_local, max_seq_len=max_seq_len)
    lengths = jnp.diff(seq_offsets)
    if len(jax.devices()) <= 1:
        return local(values, lengths)
    spec = P(_DP_AXIS)
    sharded: Callable[..., Any] = jax.shard_map(
        local,
        mesh=Mesh(jax.devices(), (_DP_AXIS,)),
        in_specs=(P(_DP_AXIS, None), spec),
        out_specs=P(_DP_AXIS, None),
        check_vma=False,
    )
    return sharded(values, lengths)


def add_timestamp_positional_embeddings(
    seq_embeddings: torch.Tensor,
    seq_offsets: torch.Tensor,
    pos_embeddings: torch.Tensor,
    ts_embeddings: torch.Tensor,
    timestamps: torch.Tensor,
    max_seq_len: int,
    max_contextual_seq_len: int,
    seq_lengths: torch.Tensor,
    num_targets: Optional[torch.Tensor],
    interleave_targets: bool,
    time_bucket_fn: str,
) -> torch.Tensor:
    """``pytorch_add_timestamp_positional_embeddings`` on the packed tokens."""
    if interleave_targets:
        return _ORIGINAL_POSITIONS(
            seq_embeddings,
            seq_offsets,
            pos_embeddings,
            ts_embeddings,
            timestamps,
            max_seq_len,
            max_contextual_seq_len,
            seq_lengths,
            num_targets,
            interleave_targets,
            time_bucket_fn,
        )
    pos_inds, ts_inds = torch.ops.dlrmv3.position_indices(
        seq_offsets,
        torch.zeros_like(seq_lengths) if num_targets is None else num_targets,
        timestamps,
        max_contextual_seq_len,
        int(pos_embeddings.size(0)),
        # GR clamps to the embedding width, not the table's rows.
        int(ts_embeddings.size(1)) - 1,
        time_bucket_fn == "log",
    )
    pos_grid, ts_grid = _padded_position_indices(
        seq_offsets,
        pos_embeddings,
        ts_embeddings,
        timestamps,
        max_seq_len,
        max_contextual_seq_len,
        seq_lengths,
        num_targets,
        time_bucket_fn,
    )
    added = _PositionalEmbeddings.apply(
        pos_embeddings,
        ts_embeddings,
        pos_inds,
        ts_inds,
        pos_grid,
        ts_grid,
        seq_offsets,
        max_seq_len,
    )
    return seq_embeddings + added.to(seq_embeddings.dtype)


def _padded_position_indices(
    seq_offsets: torch.Tensor,
    pos_embeddings: torch.Tensor,
    ts_embeddings: torch.Tensor,
    timestamps: torch.Tensor,
    max_seq_len: int,
    max_contextual_seq_len: int,
    seq_lengths: torch.Tensor,
    num_targets: Optional[torch.Tensor],
    time_bucket_fn: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """GR's position and time-bucket indices on its padded ``[B, max_seq_len]``
    grid, by the same ops as ``pytorch_add_timestamp_positional_embeddings``."""
    pos_grid = _get_col_indices(
        max_seq_len=max_seq_len,
        max_contextual_seq_len=max_contextual_seq_len,
        max_pos_ind=int(pos_embeddings.size(0)),
        seq_lengths=seq_lengths,
        num_targets=num_targets,
        interleave_targets=False,
    )
    padded = jagged_to_padded_dense(
        values=timestamps.unsqueeze(-1),
        offsets=[seq_offsets],
        max_lengths=[max_seq_len],
        padding_value=0.0,
    ).squeeze(-1)
    query_time = torch.gather(
        padded, dim=1, index=(seq_lengths - 1).unsqueeze(1).clamp(min=0)
    )
    ts = ((query_time - padded) + 0).clamp(min=1e-6) / 60.0
    ts = torch.log(ts) if time_bucket_fn == "log" else torch.sqrt(ts)
    ts = (ts / 1.0).clamp(min=0).int()
    return pos_grid, torch.clamp(ts, min=0, max=int(ts_embeddings.size(1)) - 1)


class _PositionalEmbeddings(torch.autograd.Function):
    """The tables' per-token rows, ``ts[ts_inds] + pos[pos_inds]``, with GR's
    backward: each table's gradient is scattered over the padded grid in GR's
    order (zeros on the padding), so it is bit-identical to GR's."""

    @staticmethod
    def forward(
        ctx: Any,
        pos_embeddings: torch.Tensor,
        ts_embeddings: torch.Tensor,
        pos_inds: torch.Tensor,
        ts_inds: torch.Tensor,
        pos_grid: torch.Tensor,
        ts_grid: torch.Tensor,
        seq_offsets: torch.Tensor,
        max_seq_len: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(pos_grid, ts_grid, seq_offsets)
        ctx.max_seq_len = max_seq_len
        ctx.pos_shape = list(pos_embeddings.shape)
        ctx.ts_shape = list(ts_embeddings.shape)
        return torch.index_select(ts_embeddings, 0, ts_inds) + torch.index_select(
            pos_embeddings, 0, pos_inds
        )

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        (grad,) = grad_outputs
        pos_grid, ts_grid, seq_offsets = ctx.saved_tensors
        padded = torch.ops.dlrmv3.padded_rows(grad, seq_offsets, ctx.max_seq_len)
        grad_pos = torch.ops.aten.index_select_backward(
            padded, ctx.pos_shape, 0, pos_grid.reshape(-1)
        )
        grad_ts = torch.ops.aten.index_select_backward(
            padded, ctx.ts_shape, 0, ts_grid.reshape(-1)
        )
        return grad_pos, grad_ts, None, None, None, None, None, None


@contextlib.contextmanager
def recir_jagged_ops(positions: bool = False) -> Iterator[None]:
    """Trace GR's jagged concat/split as recir's packed ops inside the block."""
    position = gr_position.pytorch_add_timestamp_positional_embeddings
    if positions:
        _register_position_op()
        gr_position.pytorch_add_timestamp_positional_embeddings = (
            add_timestamp_positional_embeddings
        )
    concat = gr_jagged_tensors.pytorch_concat_2D_jagged
    split = gr_jagged_tensors.pytorch_split_2D_jagged
    gr_jagged_tensors.pytorch_concat_2D_jagged = concat_2D_jagged
    gr_jagged_tensors.pytorch_split_2D_jagged = split_2D_jagged
    try:
        yield
    finally:
        gr_jagged_tensors.pytorch_concat_2D_jagged = concat
        gr_jagged_tensors.pytorch_split_2D_jagged = split
        gr_position.pytorch_add_timestamp_positional_embeddings = position
