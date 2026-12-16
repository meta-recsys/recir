# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""Packed per-sequence projections, with explicit first-order gradients."""

from typing import Any

import torch

_LIB = torch.library.Library("recir", "FRAGMENT")
_LIB.define(
    "jagged_concat_split_right(Tensor values_left, Tensor offsets_left, Tensor values_right, Tensor offsets_right, int capacity, Tensor split_left, Tensor split_right, int query_capacity, int left_capacity, bool left_is_prefix) -> Tensor"
)
_LIB.define(
    "packed_jagged_bmm(Tensor values, Tensor weights, Tensor offsets, int max_len) -> Tensor"
)
_LIB.define(
    "packed_jagged_bmm_backward(Tensor grad, Tensor values, Tensor weights, Tensor offsets, int max_len) -> (Tensor, Tensor)"
)
_LIB.define(
    "packed_jagged_bmm_add(Tensor values, Tensor weights, Tensor bias, Tensor offsets, int max_len) -> Tensor"
)
_LIB.define(
    "packed_jagged_bmm_add_backward(Tensor grad, Tensor values, Tensor weights, Tensor bias, Tensor offsets, int max_len) -> (Tensor, Tensor, Tensor)"
)
_LIB.define(
    "packed_jagged_add(Tensor values, Tensor bias, Tensor offsets, int max_len) -> Tensor"
)
_LIB.define(
    "packed_jagged_add_backward(Tensor grad, Tensor bias, Tensor offsets, int max_len) -> (Tensor, Tensor)"
)
_LIB.define("gather_rows_sum(Tensor[] tables, Tensor[] indices) -> Tensor")
_LIB.define(
    "embedding_dense_backward_sums(Tensor grad, Tensor[] indices, int[] num_weights) -> Tensor[]"
)
_LIB.define(
    "packed_jagged_bmm_add_cat(Tensor[] values, Tensor weights, Tensor bias, Tensor offsets, int max_len) -> Tensor"
)
_LIB.define(
    "packed_jagged_bmm_add_cat_backward(Tensor grad, Tensor[] values, Tensor weights, Tensor bias, Tensor offsets, int max_len) -> Tensor[]"
)
_LIB.define(
    "packed_jagged_bmm_add_pair(Tensor[] values_a, Tensor weights_a, Tensor bias_a, Tensor[] values_b, Tensor weights_b, Tensor bias_b, Tensor offsets, int max_len) -> Tensor"
)
_LIB.define(
    "packed_jagged_bmm_add_pair_backward(Tensor grad, Tensor[] values_a, Tensor weights_a, Tensor bias_a, Tensor[] values_b, Tensor weights_b, Tensor bias_b, Tensor offsets, int max_len) -> Tensor[]"
)
_LIB.define(
    "packed_position_add(Tensor values, Tensor position, Tensor time, Tensor position_indices, Tensor time_indices, Tensor offsets, int max_len) -> Tensor"
)
_LIB.define(
    "packed_position_add_backward(Tensor grad, Tensor values, Tensor position, Tensor time, Tensor position_indices, Tensor time_indices, Tensor offsets, int max_len) -> (Tensor, Tensor, Tensor)"
)


def _gather_rows_sum(
    tables: list[torch.Tensor], indices: list[torch.Tensor]
) -> torch.Tensor:
    out = torch.nn.functional.embedding(indices[0], tables[0])
    for table, index in zip(tables[1:], indices[1:]):
        out = out + torch.nn.functional.embedding(index, table)
    return out


_LIB.impl("gather_rows_sum", _gather_rows_sum, "CompositeExplicitAutograd")


def _embedding_dense_backward_sums(
    grad: torch.Tensor, indices: list[torch.Tensor], num_weights: list[int]
) -> list[torch.Tensor]:
    return [
        torch.ops.aten.embedding_dense_backward(grad, index, n, -1, False)
        for index, n in zip(indices, num_weights)
    ]


_LIB.impl(
    "embedding_dense_backward_sums",
    _embedding_dense_backward_sums,
    "CompositeExplicitAutograd",
)


@torch.library.register_fake("recir::embedding_dense_backward_sums")
def _embedding_dense_backward_sums_fake(
    grad: torch.Tensor, indices: list[torch.Tensor], num_weights: list[int]
) -> list[torch.Tensor]:
    return [grad.new_empty((n, grad.shape[-1])) for n in num_weights]


@torch.library.register_fake("recir::gather_rows_sum")
def _gather_rows_sum_fake(
    tables: list[torch.Tensor], indices: list[torch.Tensor]
) -> torch.Tensor:
    return tables[0].new_empty((*indices[0].shape, tables[0].shape[1]))


def _bmm_add_cat(
    values: list[torch.Tensor],
    weights: torch.Tensor,
    bias: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> torch.Tensor:
    return torch.ops.recir.packed_jagged_bmm_add(
        torch.cat(values, dim=1), weights, bias, offsets, max_len
    )


def _bmm_add_cat_backward(
    grad: torch.Tensor,
    values: list[torch.Tensor],
    weights: torch.Tensor,
    bias: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> list[torch.Tensor]:
    dv, dw, db = torch.ops.recir.packed_jagged_bmm_add_backward(
        grad, torch.cat(values, dim=1), weights, bias, offsets, max_len
    )
    blocks = dv.split([v.shape[1] for v in values], dim=1)
    return [block.contiguous() for block in blocks] + [dw, db]


_LIB.impl("packed_jagged_bmm_add_cat", _bmm_add_cat, "CompositeExplicitAutograd")
_LIB.impl(
    "packed_jagged_bmm_add_cat_backward",
    _bmm_add_cat_backward,
    "CompositeExplicitAutograd",
)


def _bmm_add_pair(
    values_a: list[torch.Tensor],
    weights_a: torch.Tensor,
    bias_a: torch.Tensor,
    values_b: list[torch.Tensor],
    weights_b: torch.Tensor,
    bias_b: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> torch.Tensor:
    return _bmm_add_cat(values_a, weights_a, bias_a, offsets, max_len) + _bmm_add_cat(
        values_b, weights_b, bias_b, offsets, max_len
    )


_LIB.impl("packed_jagged_bmm_add_pair", _bmm_add_pair, "CompositeExplicitAutograd")


@torch.library.register_fake("recir::packed_jagged_bmm_add_pair")
def _bmm_add_pair_fake(
    values_a: list[torch.Tensor],
    weights_a: torch.Tensor,
    bias_a: torch.Tensor,
    values_b: list[torch.Tensor],
    weights_b: torch.Tensor,
    bias_b: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> torch.Tensor:
    return values_a[0].new_empty((values_a[0].shape[0], weights_a.shape[2]))


def _bmm_add_pair_backward(
    grad: torch.Tensor,
    values_a: list[torch.Tensor],
    weights_a: torch.Tensor,
    bias_a: torch.Tensor,
    values_b: list[torch.Tensor],
    weights_b: torch.Tensor,
    bias_b: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> list[torch.Tensor]:
    return _bmm_add_cat_backward(
        grad, values_a, weights_a, bias_a, offsets, max_len
    ) + _bmm_add_cat_backward(grad, values_b, weights_b, bias_b, offsets, max_len)


_LIB.impl(
    "packed_jagged_bmm_add_pair_backward",
    _bmm_add_pair_backward,
    "CompositeExplicitAutograd",
)


@torch.library.register_fake("recir::packed_jagged_bmm_add_pair_backward")
def _bmm_add_pair_backward_fake(
    grad: torch.Tensor,
    values_a: list[torch.Tensor],
    weights_a: torch.Tensor,
    bias_a: torch.Tensor,
    values_b: list[torch.Tensor],
    weights_b: torch.Tensor,
    bias_b: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> list[torch.Tensor]:
    return _bmm_add_cat_backward_fake(
        grad, values_a, weights_a, bias_a, offsets, max_len
    ) + _bmm_add_cat_backward_fake(grad, values_b, weights_b, bias_b, offsets, max_len)


@torch.library.register_fake("recir::packed_jagged_bmm_add_cat")
def _bmm_add_cat_fake(
    values: list[torch.Tensor],
    weights: torch.Tensor,
    bias: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> torch.Tensor:
    return values[0].new_empty((values[0].shape[0], weights.shape[2]))


@torch.library.register_fake("recir::packed_jagged_bmm_add_cat_backward")
def _bmm_add_cat_backward_fake(
    grad: torch.Tensor,
    values: list[torch.Tensor],
    weights: torch.Tensor,
    bias: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> list[torch.Tensor]:
    return [torch.empty_like(v) for v in values] + [
        torch.empty_like(weights),
        torch.empty_like(bias),
    ]


def _position_add(
    values: torch.Tensor,
    position: torch.Tensor,
    time: torch.Tensor,
    position_indices: torch.Tensor,
    time_indices: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> torch.Tensor:
    result = torch.zeros_like(values)
    for row in range(position_indices.shape[0]):
        start = int(offsets[row].item())
        stop = min(int(offsets[row + 1].item()), start + max_len)
        length = stop - start
        embedding = (
            time[time_indices[row, :length]] + position[position_indices[row, :length]]
        ).to(values.dtype)
        result[start:stop] = values[start:stop] + embedding
    return result + torch.zeros_like(result)


def _position_add_backward(
    grad: torch.Tensor,
    values: torch.Tensor,
    position: torch.Tensor,
    time: torch.Tensor,
    position_indices: torch.Tensor,
    time_indices: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    grad = grad.to(values.dtype)
    dv, dp, dt = (
        torch.zeros_like(values),
        torch.zeros_like(position),
        torch.zeros_like(time),
    )
    for row in range(position_indices.shape[0]):
        start = int(offsets[row].item())
        stop = min(int(offsets[row + 1].item()), start + max_len)
        length = stop - start
        dv[start:stop] = grad[start:stop]
        dp.index_add_(
            0, position_indices[row, :length], grad[start:stop].to(position.dtype)
        )
        dt.index_add_(0, time_indices[row, :length], grad[start:stop].to(time.dtype))
    return dv + torch.zeros_like(dv), dp, dt


_LIB.impl("packed_position_add", _position_add, "CompositeExplicitAutograd")
_LIB.impl(
    "packed_position_add_backward", _position_add_backward, "CompositeExplicitAutograd"
)


@torch.library.register_fake("recir::packed_position_add")
def _position_add_fake(
    values: torch.Tensor,
    position: torch.Tensor,
    time: torch.Tensor,
    position_indices: torch.Tensor,
    time_indices: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> torch.Tensor:
    return torch.empty_like(values)


@torch.library.register_fake("recir::packed_position_add_backward")
def _position_add_backward_fake(
    grad: torch.Tensor,
    values: torch.Tensor,
    position: torch.Tensor,
    time: torch.Tensor,
    position_indices: torch.Tensor,
    time_indices: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(values), torch.empty_like(position), torch.empty_like(time)


def _setup_position(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    *tensors, ctx.max_len = inputs
    ctx.save_for_backward(*tensors)


def _backward_position(ctx: Any, grad: torch.Tensor) -> tuple[Any, ...]:
    dv, dp, dt = torch.ops.recir.packed_position_add_backward(
        grad, *ctx.saved_tensors, ctx.max_len
    )
    return dv, dp, dt, None, None, None, None


torch.library.register_autograd(
    "recir::packed_position_add", _backward_position, setup_context=_setup_position
)


def _jagged_concat_split_right(
    values_left: torch.Tensor,
    offsets_left: torch.Tensor,
    values_right: torch.Tensor,
    offsets_right: torch.Tensor,
    capacity: int,
    split_left: torch.Tensor,
    split_right: torch.Tensor,
    query_capacity: int,
    left_capacity: int,
    left_is_prefix: bool,
) -> torch.Tensor:
    if left_is_prefix:
        values_left = torch.ops.recir.split_2d_jagged(
            values_left, offsets_left, offsets_right, left_capacity, 0
        )[0]
    combined = torch.ops.recir.concat_2d_jagged(
        values_left, offsets_left, values_right, offsets_right, capacity
    )
    return torch.ops.recir.split_2d_jagged(
        combined, split_left, split_right, 0, query_capacity
    )[1]


_LIB.impl(
    "jagged_concat_split_right",
    _jagged_concat_split_right,
    "CompositeExplicitAutograd",
)


@torch.library.register_fake("recir::jagged_concat_split_right")
def _jagged_concat_split_right_fake(
    values_left: torch.Tensor,
    offsets_left: torch.Tensor,
    values_right: torch.Tensor,
    offsets_right: torch.Tensor,
    capacity: int,
    split_left: torch.Tensor,
    split_right: torch.Tensor,
    query_capacity: int,
    left_capacity: int,
    left_is_prefix: bool,
) -> torch.Tensor:
    return values_left.new_empty(
        (query_capacity,) + values_left.shape[1:],
        dtype=torch.promote_types(values_left.dtype, values_right.dtype),
    )


def _bmm(
    values: torch.Tensor,
    weights: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> torch.Tensor:
    out = values.new_zeros((values.shape[0], weights.shape[2]), dtype=torch.float32)
    for b in range(weights.shape[0]):
        start = int(offsets[b].item())
        end = min(int(offsets[b + 1].item()), start + max_len)
        out[start:end] = values[start:end].float() @ weights[b].float()
    return out


def _bmm_backward(
    grad: torch.Tensor,
    values: torch.Tensor,
    weights: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    dv = torch.zeros_like(values)
    dw = torch.zeros_like(weights)
    if values.dtype == weights.dtype == torch.bfloat16:
        grad = grad.to(torch.bfloat16)
    for b in range(weights.shape[0]):
        start = int(offsets[b].item())
        end = min(int(offsets[b + 1].item()), start + max_len)
        dv[start:end] = grad[start:end].float() @ weights[b].float().T
        dw[b] = values[start:end].float().T @ grad[start:end].float()
    return dv, dw


def _add(
    values: torch.Tensor,
    bias: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> torch.Tensor:
    out = torch.zeros_like(values)
    for b in range(bias.shape[0]):
        start = int(offsets[b].item())
        end = min(int(offsets[b + 1].item()), start + max_len)
        out[start:end] = values[start:end] + bias[b]
    return out


def _add_backward(
    grad: torch.Tensor,
    bias: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    dv = torch.zeros_like(grad)
    db = torch.zeros_like(bias)
    for b in range(bias.shape[0]):
        start = int(offsets[b].item())
        end = min(int(offsets[b + 1].item()), start + max_len)
        dv[start:end] = grad[start:end]
        db[b] = grad[start:end].float().sum(0)
    return dv, db


def _bmm_add(
    values: torch.Tensor,
    weights: torch.Tensor,
    bias: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> torch.Tensor:
    out = _add(_bmm(values, weights, offsets, max_len), bias, offsets, max_len)
    return out.to(values.dtype)


def _bmm_add_backward(
    grad: torch.Tensor,
    values: torch.Tensor,
    weights: torch.Tensor,
    bias: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dv, dw = _bmm_backward(grad, values, weights, offsets, max_len)
    _, db = _add_backward(grad, bias, offsets, max_len)
    return dv, dw, db


_LIB.impl("packed_jagged_bmm", _bmm, "CompositeExplicitAutograd")
_LIB.impl("packed_jagged_bmm_backward", _bmm_backward, "CompositeExplicitAutograd")
_LIB.impl("packed_jagged_bmm_add", _bmm_add, "CompositeExplicitAutograd")
_LIB.impl(
    "packed_jagged_bmm_add_backward", _bmm_add_backward, "CompositeExplicitAutograd"
)
_LIB.impl("packed_jagged_add", _add, "CompositeExplicitAutograd")
_LIB.impl("packed_jagged_add_backward", _add_backward, "CompositeExplicitAutograd")


@torch.library.register_fake("recir::packed_jagged_bmm")
def _bmm_fake(
    values: torch.Tensor,
    weights: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> torch.Tensor:
    return values.new_empty((values.shape[0], weights.shape[2]), dtype=torch.float32)


@torch.library.register_fake("recir::packed_jagged_bmm_backward")
def _bmm_backward_fake(
    grad: torch.Tensor,
    values: torch.Tensor,
    weights: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(values), torch.empty_like(weights)


@torch.library.register_fake("recir::packed_jagged_bmm_add")
def _bmm_add_fake(
    values: torch.Tensor,
    weights: torch.Tensor,
    bias: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> torch.Tensor:
    return values.new_empty((values.shape[0], weights.shape[2]))


@torch.library.register_fake("recir::packed_jagged_bmm_add_backward")
def _bmm_add_backward_fake(
    grad: torch.Tensor,
    values: torch.Tensor,
    weights: torch.Tensor,
    bias: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(values), torch.empty_like(weights), torch.empty_like(bias)


@torch.library.register_fake("recir::packed_jagged_add")
def _add_fake(
    values: torch.Tensor,
    bias: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> torch.Tensor:
    return torch.empty_like(values)


@torch.library.register_fake("recir::packed_jagged_add_backward")
def _add_backward_fake(
    grad: torch.Tensor,
    bias: torch.Tensor,
    offsets: torch.Tensor,
    max_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(grad), torch.empty_like(bias)


def _setup_bmm(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    values, weights, offsets, ctx.max_len = inputs
    ctx.save_for_backward(values, weights, offsets)


def _backward_bmm(ctx: Any, grad: torch.Tensor) -> tuple[Any, ...]:
    values, weights, offsets = ctx.saved_tensors
    dv, dw = torch.ops.recir.packed_jagged_bmm_backward(
        grad, values, weights, offsets, ctx.max_len
    )
    return dv, dw, None, None


def _setup_bmm_add(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    values, weights, bias, offsets, ctx.max_len = inputs
    ctx.save_for_backward(values, weights, bias, offsets)


def _backward_bmm_add(ctx: Any, grad: torch.Tensor) -> tuple[Any, ...]:
    values, weights, bias, offsets = ctx.saved_tensors
    dv, dw, db = torch.ops.recir.packed_jagged_bmm_add_backward(
        grad, values, weights, bias, offsets, ctx.max_len
    )
    return dv, dw, db, None, None


def _setup_add(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    _, bias, offsets, ctx.max_len = inputs
    ctx.save_for_backward(bias, offsets)


def _backward_add(ctx: Any, grad: torch.Tensor) -> tuple[Any, ...]:
    bias, offsets = ctx.saved_tensors
    dv, db = torch.ops.recir.packed_jagged_add_backward(
        grad, bias, offsets, ctx.max_len
    )
    return dv, db, None, None


torch.library.register_autograd(
    "recir::packed_jagged_bmm", _backward_bmm, setup_context=_setup_bmm
)
torch.library.register_autograd(
    "recir::packed_jagged_bmm_add", _backward_bmm_add, setup_context=_setup_bmm_add
)
torch.library.register_autograd(
    "recir::packed_jagged_add", _backward_add, setup_context=_setup_add
)


def jagged_dense_bmm(
    max_seq_len: int,
    seq_offsets: torch.Tensor,
    jagged: torch.Tensor,
    dense: torch.Tensor,
) -> torch.Tensor:
    return torch.ops.recir.packed_jagged_bmm(
        _matmul_input(jagged), _matmul_input(dense), seq_offsets, max_seq_len
    ).to(jagged.dtype)


def jagged_dense_broadcast_add(
    max_seq_len: int,
    seq_offsets: torch.Tensor,
    jagged: torch.Tensor,
    dense: torch.Tensor,
) -> torch.Tensor:
    return torch.ops.recir.packed_jagged_add(
        jagged.float(), dense.float(), seq_offsets, max_seq_len
    ).to(jagged.dtype)


def jagged_dense_bmm_add(
    max_seq_len: int,
    seq_offsets: torch.Tensor,
    jagged: torch.Tensor,
    dense: torch.Tensor,
    bias: torch.Tensor,
    elementwise: bool = False,
) -> torch.Tensor:
    if elementwise:
        out = torch.ops.recir.packed_jagged_bmm(
            _matmul_input(jagged), _matmul_input(dense), seq_offsets, max_seq_len
        )
        out = out + bias
    else:
        out = torch.ops.recir.packed_jagged_bmm_add(
            _matmul_input(jagged),
            _matmul_input(dense),
            bias.float(),
            seq_offsets,
            max_seq_len,
        )
    return out.to(jagged.dtype)


def _matmul_input(values: torch.Tensor) -> torch.Tensor:
    return values if values.dtype == torch.bfloat16 else values.float()


_LIB.define(
    "normalized_linear_weights(Tensor input, Tensor weight, Tensor bias, Tensor norm_weight, Tensor norm_bias, float eps, int shards, ScalarType dtype) -> (Tensor, Tensor, Tensor, Tensor)"
)
_LIB.define(
    "normalized_linear_weights_backward(Tensor grad, Tensor input, Tensor weight, Tensor pre_norm, Tensor mean, Tensor rstd, Tensor norm_weight, int shards) -> (Tensor, Tensor, Tensor, Tensor, Tensor)"
)


def _shard_padded_rows(rows: int, shards: int) -> int:
    local = rows // shards
    return shards * (local + -local % 8)


def _pad_shards(values: torch.Tensor, shards: int) -> torch.Tensor:
    parts = values.reshape(shards, -1, *values.shape[1:])
    local = parts.shape[1]
    padded = parts.new_zeros((shards, local + -local % 8, *values.shape[1:]))
    padded[:, :local] = parts
    return padded.reshape(-1, *values.shape[1:])


def _unpad_shards(values: torch.Tensor, rows: int, shards: int) -> torch.Tensor:
    parts = values.reshape(shards, -1, *values.shape[1:])
    return parts[:, : rows // shards].reshape(rows, *values.shape[1:])


def _normalized_linear_weights(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    eps: float,
    shards: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    shape = list(norm_weight.shape)
    padded = _pad_shards(input.float(), shards)
    pre_norm = torch.nn.functional.linear(padded, weight.float(), bias.float())
    pre_norm = pre_norm.reshape(-1, *shape)
    out, mean, rstd = torch.ops.aten.native_layer_norm(
        _unpad_shards(pre_norm, input.shape[0], shards),
        shape,
        norm_weight.float(),
        norm_bias.float(),
        eps,
    )
    return out.to(dtype), pre_norm, mean.flatten(), rstd.flatten()


def _normalized_linear_weights_backward(
    grad: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    pre_norm: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    norm_weight: torch.Tensor,
    shards: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = input.shape[0]
    shape = list(norm_weight.shape)
    stat = (rows,) + (1,) * len(shape)
    dx, d_norm_weight, _ = torch.ops.aten.native_layer_norm_backward(
        grad.float(),
        _unpad_shards(pre_norm, rows, shards),
        shape,
        mean.reshape(stat),
        rstd.reshape(stat),
        norm_weight.float(),
        None,
        [True, True, False],
    )
    dx = dx.reshape(rows, -1)
    rounded = dx.to(grad.dtype).float()
    return (
        (rounded @ weight.float()).to(input.dtype),
        (rounded.T @ input.float()).to(weight.dtype),
        dx.sum(0).to(weight.dtype),
        d_norm_weight,
        grad.float().sum(0),
    )


_LIB.impl(
    "normalized_linear_weights", _normalized_linear_weights, "CompositeExplicitAutograd"
)
_LIB.impl(
    "normalized_linear_weights_backward",
    _normalized_linear_weights_backward,
    "CompositeExplicitAutograd",
)


@torch.library.register_fake("recir::normalized_linear_weights")
def _normalized_linear_weights_fake(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    eps: float,
    shards: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, shape = input.shape[0], norm_weight.shape
    padded = _shard_padded_rows(rows, shards)
    stat = input.new_empty((rows,), dtype=torch.float32)
    return (
        input.new_empty((rows, *shape), dtype=dtype),
        input.new_empty((padded, *shape), dtype=torch.float32),
        stat,
        torch.empty_like(stat),
    )


@torch.library.register_fake("recir::normalized_linear_weights_backward")
def _normalized_linear_weights_backward_fake(
    grad: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    pre_norm: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    norm_weight: torch.Tensor,
    shards: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(input),
        torch.empty_like(weight),
        weight.new_empty(weight.shape[:1]),
        torch.empty_like(norm_weight, dtype=torch.float32),
        torch.empty_like(norm_weight, dtype=torch.float32),
    )


def _setup_normalized(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    input, weight, _, norm_weight, _, _, ctx.shards, _ = inputs
    _, pre_norm, mean, rstd = output
    ctx.save_for_backward(input, weight, pre_norm, mean, rstd, norm_weight)
    ctx.set_materialize_grads(False)


def _backward_normalized(ctx: Any, grad: Any, *unused: Any) -> tuple[Any, ...]:
    if grad is None:
        return (None,) * 8
    grads = torch.ops.recir.normalized_linear_weights_backward(
        grad, *ctx.saved_tensors, ctx.shards
    )
    return (*grads, None, None, None)


torch.library.register_autograd(
    "recir::normalized_linear_weights",
    _backward_normalized,
    setup_context=_setup_normalized,
)


def normalized_linear_weights(
    input: torch.Tensor,
    linear: torch.nn.Linear,
    norm: torch.nn.LayerNorm,
    shards: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """``norm(linear(input).reshape(-1, *norm.normalized_shape)).to(dtype)``:
    one weight matrix per sample, normalized as a whole. The batch is split into
    ``shards`` equal parts, each padded to a multiple of 8 samples in the
    pre-norm activations kept for the backward."""
    return torch.ops.recir.normalized_linear_weights(
        input,
        linear.weight,
        linear.bias,
        norm.weight,
        norm.bias,
        norm.eps,
        shards,
        dtype,
    )[0]
