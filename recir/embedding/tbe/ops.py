# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Graph-visible custom operators around rank-local FBGEMM TBE."""

from __future__ import annotations

import itertools
import weakref
from functools import lru_cache
from typing import Any

import fbgemm_gpu.sparse_ops  # noqa: F401 - registers sparse op implementations
import torch
from torch.nn.utils import stateless
from torch.utils._python_dispatch import _disable_current_modes


class _HostIterationCounter:
    """Avoid TBE's first-call GPU sync for plain Exact RowWiseAdagrad."""

    def __init__(self) -> None:
        self._value: int = 1

    def cpu(self) -> _HostIterationCounter:
        return self

    def item(self) -> int:
        return self._value

    def add_(self, increment: int) -> _HostIterationCounter:
        self._value += increment
        return self


_TBE_GROUPS: weakref.WeakValueDictionary[int, Any] = weakref.WeakValueDictionary()
_TBE_CONTEXTS: dict[int, tuple[int, torch.Tensor]] = {}
_TBE_ITER_CPU: dict[int, _HostIterationCounter] = {}
_NEXT_CONTEXT = itertools.count()


@torch.library.custom_op("recir::dedup_sparse_features", mutates_args=())
def dedup_sparse_features(
    feature_lengths: torch.Tensor,
    indices: torch.Tensor,
    hash_size_cumsum: torch.Tensor,
    hash_size_offset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deduplicate EC indices using TorchRec's FBGEMM primitive."""
    if hash_size_cumsum.numel() != hash_size_offset.numel():
        raise ValueError("Dedup hash metadata must have one entry per feature.")
    offsets = torch.cat((feature_lengths.new_zeros((1,)), feature_lengths)).cumsum(
        dim=0
    )
    dedup_lengths, _dedup_offsets, unique_indices, reverse_indices = (
        torch.ops.fbgemm.jagged_unique_indices(
            hash_size_cumsum,
            hash_size_offset,
            offsets.to(torch.int64),
            indices.to(torch.int64),
        )
    )
    return dedup_lengths, unique_indices, reverse_indices


@dedup_sparse_features.register_fake
def _fake_dedup_sparse_features(
    feature_lengths: torch.Tensor,
    indices: torch.Tensor,
    hash_size_cumsum: torch.Tensor,
    hash_size_offset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del hash_size_cumsum, hash_size_offset
    unique_count = torch.library.get_ctx().new_dynamic_size()
    torch._check_is_size(unique_count)
    return (
        feature_lengths.new_empty(feature_lengths.shape),
        indices.new_empty((unique_count,), dtype=torch.int64),
        indices.new_empty(indices.shape, dtype=torch.int64),
    )


@torch.library.custom_op("recir::bucketize_sparse_features", mutates_args=())
def bucketize_sparse_features(
    feature_lengths: torch.Tensor,
    indices: torch.Tensor,
    block_sizes: torch.Tensor,
    world_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bucketize grouped features by destination rank with FBGEMM."""
    batch_size = feature_lengths.numel() // block_sizes.numel()
    (
        bucketized_lengths,
        bucketized_indices,
        _bucketized_weights,
        _bucketized_positions,
        unbucketize_permute,
    ) = torch.ops.fbgemm.block_bucketize_sparse_features(
        feature_lengths,
        indices,
        bucketize_pos=False,
        sequence=True,
        block_sizes=block_sizes,
        my_size=world_size,
        weights=None,
        batch_size_per_feature=None,
        max_B=batch_size,
        keep_orig_idx=False,
    )
    if unbucketize_permute is None:
        raise RuntimeError("Expected sequence bucketization to return a permutation.")
    bucketize_permute = torch.ops.fbgemm.invert_permute(unbucketize_permute)
    return (
        bucketized_lengths,
        bucketized_indices,
        bucketize_permute,
        unbucketize_permute,
    )


@bucketize_sparse_features.register_fake
def _fake_bucketize_sparse_features(
    feature_lengths: torch.Tensor,
    indices: torch.Tensor,
    block_sizes: torch.Tensor,
    world_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bucketized_lengths = feature_lengths.new_empty(
        (feature_lengths.shape[0] * world_size,)
    )
    return (
        bucketized_lengths,
        indices.new_empty(indices.shape),
        indices.new_empty(indices.shape),
        indices.new_empty(indices.shape),
    )


@torch.library.custom_op("recir::permute_sparse_data_2d", mutates_args=())
def permute_sparse_data_2d(
    permutation: torch.Tensor,
    lengths: torch.Tensor,
    values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Permute fixed-width groups of variable-length segments with FBGEMM."""
    permuted_lengths, permuted_values, _permuted_weights = (
        torch.ops.fbgemm.permute_2D_sparse_data(
            permutation,
            lengths,
            values,
            None,
            values.numel(),
        )
    )
    return permuted_lengths, permuted_values


@permute_sparse_data_2d.register_fake
def _fake_permute_sparse_data_2d(
    permutation: torch.Tensor,
    lengths: torch.Tensor,
    values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del permutation
    return lengths.new_empty(lengths.shape), values.new_empty(values.shape)


def _permute_2d_sparse_data_stride(
    lengths: torch.Tensor,
    feature_count: int,
) -> int:
    if feature_count <= 0:
        raise ValueError("KJT feature count must be positive.")
    if lengths.dim() != 1:
        raise ValueError("KJT lengths must be one-dimensional.")
    length_count = lengths.numel()
    if isinstance(length_count, torch.SymInt):
        torch._check(
            length_count % feature_count == 0,
            lambda: "KJT lengths must contain the same stride for every feature.",
        )
    elif length_count % feature_count != 0:
        raise ValueError("KJT lengths must contain the same stride for every feature.")
    return length_count // feature_count


@torch.library.custom_op(
    "recir::permute_2d_sparse_data",
    mutates_args=(),
    schema=(
        "(Tensor permutation, Tensor lengths, Tensor values, "
        "SymInt feature_count, Tensor? weights=None) -> "
        "(Tensor, Tensor, Tensor?)"
    ),
)
def permute_2d_sparse_data(
    permutation: torch.Tensor,
    lengths: torch.Tensor,
    values: torch.Tensor,
    feature_count: int,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Permute feature-major KJT data with a runtime-derived stride."""
    stride = _permute_2d_sparse_data_stride(lengths, feature_count)
    if stride == 0:
        return (
            lengths.new_empty(0),
            values.new_empty(0),
            None if weights is None else weights.new_empty(0),
        )
    return torch.ops.fbgemm.permute_2D_sparse_data_input1D(
        permutation,
        lengths,
        values,
        stride,
        weights,
        None,
    )


def _fake_permute_2d_result(
    lengths: torch.Tensor,
    values: torch.Tensor,
    feature_count: int,
    output_key_count: int,
    weights: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    stride = _permute_2d_sparse_data_stride(lengths, feature_count)
    output_lengths = lengths.new_empty((output_key_count * stride,))
    output_size = torch.library.get_ctx().new_dynamic_size()
    torch._check_is_size(output_size)
    return (
        output_lengths,
        values.new_empty((output_size,)),
        weights.new_empty((output_size,)) if weights is not None else None,
    )


@permute_2d_sparse_data.register_fake
def _fake_permute_2d_sparse_data(
    permutation: torch.Tensor,
    lengths: torch.Tensor,
    values: torch.Tensor,
    feature_count: int,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    return _fake_permute_2d_result(
        lengths, values, feature_count, permutation.shape[0], weights
    )


def get_permute_2d_sparse_data_op() -> torch._ops.OpOverload:
    return torch.ops.recir.permute_2d_sparse_data.default


@lru_cache(maxsize=None)
def _cached_key_perm_tensor(
    key_indices: tuple[int, ...], device: torch.device
) -> torch.Tensor:
    return torch.tensor(key_indices, dtype=torch.int32, device=device)


def _key_perm_tensor(
    key_indices: tuple[int, ...], device: torch.device
) -> torch.Tensor:
    if device.type == "cuda" and (
        torch.cuda.is_current_stream_capturing()
        or torch.cuda.current_stream(device) != torch.cuda.default_stream(device)
    ):
        return torch.tensor(key_indices, dtype=torch.int32, device=device)
    return _cached_key_perm_tensor(key_indices, device)


@torch.library.custom_op(
    "recir::select_kjt_keys",
    mutates_args=(),
    schema=(
        "(int[] key_indices, Tensor lengths, Tensor values, "
        "SymInt feature_count, Tensor? weights=None) -> "
        "(Tensor, Tensor, Tensor?)"
    ),
)
def select_kjt_keys(
    key_indices: list[int],
    lengths: torch.Tensor,
    values: torch.Tensor,
    feature_count: int,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Select static ``key_indices`` (subset, reordered, or repeated for shared
    features) from a feature-major KJT with FBGEMM."""
    if not key_indices:
        raise ValueError("select_kjt_keys requires at least one key index.")
    if any(k < 0 or k >= feature_count for k in key_indices):
        raise ValueError(
            f"select_kjt_keys key_indices {key_indices} out of range for "
            f"feature_count={feature_count}."
        )
    perm = _key_perm_tensor(tuple(key_indices), lengths.device)
    return permute_2d_sparse_data(perm, lengths, values, feature_count, weights)


@select_kjt_keys.register_fake
def _fake_select_kjt_keys(
    key_indices: list[int],
    lengths: torch.Tensor,
    values: torch.Tensor,
    feature_count: int,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    return _fake_permute_2d_result(
        lengths, values, feature_count, len(key_indices), weights
    )


def _build_static_source_to_feature_perm(
    world_size: int,
    feature_count: int,
    local_size: int,
    device: torch.device,
) -> torch.Tensor:
    source_order = (
        torch.arange(world_size, dtype=torch.int32, device=device)
        .reshape(world_size // local_size, local_size)
        .t()
        .reshape(-1)
    )
    return (
        (
            source_order[None, :] * feature_count
            + torch.arange(feature_count, dtype=torch.int32, device=device)[:, None]
        )
        .reshape(-1)
        .contiguous()
    )


@lru_cache(maxsize=None)
def _cached_static_source_to_feature_perm(
    world_size: int,
    feature_count: int,
    local_size: int,
    device: torch.device,
) -> torch.Tensor:
    return _build_static_source_to_feature_perm(
        world_size, feature_count, local_size, device
    )


def _static_source_to_feature_perm(
    world_size: int,
    feature_count: int,
    local_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Cached 2D row permutation from source-major ``[world_size, feature_count]``
    to feature-major ``[feature_count, world_size]`` with sources in
    ``(local_rank, node)`` order.

    Skips global caching on CUDA during graph capture or on non-default streams
    so cached tensors are never tied to a capture pool or an unsynchronized
    stream."""
    if device.type == "cuda" and (
        torch.cuda.is_current_stream_capturing()
        or torch.cuda.current_stream(device) != torch.cuda.default_stream(device)
    ):
        return _build_static_source_to_feature_perm(
            world_size, feature_count, local_size, device
        )
    return _cached_static_source_to_feature_perm(
        world_size, feature_count, local_size, device
    )


def _per_bag_source_to_feature_permute(
    source_major_lengths: torch.Tensor,
    batch_sizes: torch.Tensor,
    feature_count: int,
    local_size: int,
) -> torch.Tensor:
    """Per-bag permutation from source-major to feature-major bags when source
    batch sizes differ."""
    world_size = batch_sizes.shape[0]
    if local_size <= 0 or world_size % local_size != 0:
        raise ValueError(
            f"local_size {local_size} must be positive and divide world_size "
            f"{world_size}."
        )
    source_spans = batch_sizes * feature_count
    source_ids = torch.repeat_interleave(
        torch.arange(world_size, device=batch_sizes.device),
        source_spans,
        output_size=source_major_lengths.shape[0],
    )
    source_starts = source_spans.cumsum(dim=0) - source_spans
    source_indices = torch.arange(
        source_major_lengths.shape[0], device=source_major_lengths.device
    )
    source_positions = source_indices - source_starts[source_ids]
    source_batch_sizes = batch_sizes[source_ids]
    feature_ids = torch.div(
        source_positions,
        source_batch_sizes,
        rounding_mode="floor",
    )
    bag_ids = torch.remainder(source_positions, source_batch_sizes)
    source_order = (
        torch.arange(world_size, device=batch_sizes.device)
        .reshape(world_size // local_size, local_size)
        .t()
        .reshape(-1)
    )
    ordered_sizes = batch_sizes[source_order]
    batch_starts = torch.empty_like(batch_sizes).scatter(
        0, source_order, ordered_sizes.cumsum(dim=0) - ordered_sizes
    )
    target_positions = (
        feature_ids * batch_sizes.sum() + batch_starts[source_ids] + bag_ids
    )
    return torch.empty_like(source_indices).scatter(
        0,
        target_positions,
        source_indices,
    )


@torch.library.custom_op(
    "recir::pooled_sources_to_features",
    mutates_args=(),
    schema=(
        "(Tensor received_lengths, Tensor received_indices, Tensor received_bags, "
        "Tensor received_bags_cpu, int feature_count, int local_size, "
        "Tensor? received_weights=None) -> (Tensor, Tensor, Tensor?)"
    ),
)
def pooled_sources_to_features(
    received_lengths: torch.Tensor,
    received_indices: torch.Tensor,
    received_bags: torch.Tensor,
    received_bags_cpu: torch.Tensor,
    feature_count: int,
    local_size: int,
    received_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Regroup source-major received pooled bags into feature-major order with
    sources in ``(local_rank, node)`` order.

    Reads ``received_bags_cpu`` (already on the host from the routing metadata
    copy) to select the cheapest kernel without adding a host sync: empty
    outputs on zero bags, a cached static 2D row permute when all sources share
    a batch size, or a per-bag 1D permute using device-resident
    ``received_bags`` (avoiding H2D transfer) for uneven batches. Permutes
    optional ``received_weights`` in the same FBGEMM kernel."""
    if received_lengths.dim() != 1 or received_bags.dim() != 1:
        raise ValueError("Pooled lengths and batch sizes must be one-dimensional.")
    if received_bags_cpu.device.type != "cpu":
        raise ValueError(
            "received_bags_cpu must be on CPU to avoid an implicit host sync, "
            f"got {received_bags_cpu.device}."
        )
    if feature_count <= 0:
        raise ValueError("Pooled feature count must be positive.")
    bags = [int(count) for count in received_bags_cpu.tolist()]
    world_size = len(bags)
    if world_size != received_bags.shape[0]:
        raise ValueError(
            f"received_bags_cpu length {world_size} does not match "
            f"received_bags length {received_bags.shape[0]}."
        )
    if local_size <= 0 or world_size % local_size != 0:
        raise ValueError(
            f"local_size {local_size} must be positive and divide world_size "
            f"{world_size}."
        )
    if any(b < 0 for b in bags):
        raise ValueError(f"Bag counts must be non-negative, got {bags}.")
    if not any(bags):
        return (
            received_lengths.new_empty(0),
            received_indices.new_empty(0),
            None if received_weights is None else received_weights.new_empty(0),
        )
    if len(set(bags)) == 1:
        perm = _static_source_to_feature_perm(
            world_size, feature_count, local_size, received_lengths.device
        )
        return torch.ops.fbgemm.permute_2D_sparse_data_input1D(
            perm,
            received_lengths.contiguous(),
            received_indices,
            bags[0],
            received_weights,
            received_indices.numel(),
        )
    perm = _per_bag_source_to_feature_permute(
        received_lengths,
        received_bags,
        feature_count,
        local_size,
    ).to(torch.int32)
    return torch.ops.fbgemm.permute_1D_sparse_data(
        perm,
        received_lengths,
        received_indices,
        received_weights,
        received_indices.numel(),
    )


@pooled_sources_to_features.register_fake
def _fake_pooled_sources_to_features(
    received_lengths: torch.Tensor,
    received_indices: torch.Tensor,
    received_bags: torch.Tensor,
    received_bags_cpu: torch.Tensor,
    feature_count: int,
    local_size: int,
    received_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    del received_bags, received_bags_cpu, feature_count, local_size
    return (
        received_lengths.new_empty(received_lengths.shape),
        received_indices.new_empty(received_indices.shape),
        None
        if received_weights is None
        else received_weights.new_empty(received_weights.shape),
    )


def register_tbe_group(group: Any) -> int:
    handle = id(group)
    _TBE_GROUPS[handle] = group
    _TBE_ITER_CPU[handle] = _HostIterationCounter()
    return handle


def _get_tbe_group(handle: int) -> Any:
    group = _TBE_GROUPS.get(handle)
    if group is None:
        raise RuntimeError(f"Unknown ReCIR TBE group handle: {handle}.")
    return group


@torch.library.custom_op("recir::tbe_forward", mutates_args=())
def tbe_forward(
    handle: int,
    state_token: torch.Tensor,
    autograd_placeholder: torch.Tensor,
    tbe_state: list[torch.Tensor],
    learning_rate: torch.Tensor,
    indices: torch.Tensor,
    offsets: torch.Tensor,
    pooled: bool,
    per_sample_weights: torch.Tensor | None = None,
    keep_context: bool = True,
    lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Look up ``indices`` in the group's TBE. With ``keep_context``, keep the
    lookup's autograd graph until ``tbe_backward_update`` takes the returned
    context; a graph without TBE backward passes False, and the lookup records
    no autograd. Optional ``lengths`` carries the pre-routing pooled bag lengths
    explicitly so distributed routing does not unwrap ``offsets``."""
    del state_token, autograd_placeholder, lengths
    group = _get_tbe_group(handle)
    if pooled != (group.pooling_mode != "none"):
        raise RuntimeError("TBE pooling metadata does not match the registered group.")
    autograd_key = (
        torch._C.DispatchKey.AutogradCUDA
        if indices.device.type == "cuda"
        else torch._C.DispatchKey.AutogradCPU
    )
    autograd_key_set = torch._C.DispatchKeySet(autograd_key)
    include = torch._C._dispatch_tls_local_include_set() | autograd_key_set
    exclude = torch._C._dispatch_tls_local_exclude_set() - autograd_key_set
    if len(tbe_state) != len(group._recir_tbe_state_names):
        raise RuntimeError(
            "TBE state count changed after tracing: "
            f"expected {len(group._recir_tbe_state_names)}, got {len(tbe_state)}."
        )
    state = dict(zip(group._recir_tbe_state_names, tbe_state))
    if learning_rate.device.type != "cpu":
        raise RuntimeError("TBE learning-rate tensor must be on CPU.")
    if learning_rate.dtype != torch.float32 or learning_rate.dim() != 0:
        raise RuntimeError("TBE learning-rate tensor must be a float32 scalar.")
    iter_cpu = _TBE_ITER_CPU.get(handle)
    if iter_cpu is None:
        raise RuntimeError(
            f"No host iteration counter registered for TBE handle {handle}."
        )
    with (
        _disable_current_modes(),
        torch.inference_mode(False),
        torch.set_grad_enabled(keep_context),
        torch._C._ForceDispatchKeyGuard(include, exclude),
    ):
        # AOT runtime inputs are detached; native TBE needs a local autograd leaf.
        state["placeholder_autograd_tensor"] = torch.empty(
            0, dtype=torch.float32, device=indices.device, requires_grad=keep_context
        )
        with stateless._reparametrize_module(group.tbe, state):
            group.tbe.iter_cpu = iter_cpu
            group.tbe.learning_rate_tensor = learning_rate
            output = group._forward_impl(indices, offsets, per_sample_weights)
    if not keep_context:
        return output, torch.full((), -1, dtype=torch.int64, device="cpu")
    context_id = next(_NEXT_CONTEXT)
    _TBE_CONTEXTS[context_id] = (handle, output)
    context = torch.tensor(context_id, dtype=torch.int64, device="cpu")
    return output.detach(), context


@tbe_forward.register_fake
def _fake_tbe_forward(
    handle: int,
    state_token: torch.Tensor,
    autograd_placeholder: torch.Tensor,
    tbe_state: list[torch.Tensor],
    learning_rate: torch.Tensor,
    indices: torch.Tensor,
    offsets: torch.Tensor,
    pooled: bool,
    per_sample_weights: torch.Tensor | None = None,
    keep_context: bool = True,
    lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    del state_token, autograd_placeholder, tbe_state, learning_rate, per_sample_weights
    del keep_context, lengths
    group = _get_tbe_group(handle)
    if pooled != (group.pooling_mode != "none"):
        raise RuntimeError("TBE pooling metadata does not match the registered group.")
    if not pooled:
        output_shape = (indices.shape[0], group.embedding_dim)
    else:
        feature_count = len(group.feature_table_map)
        output_shape = (
            (offsets.shape[0] - 1) // feature_count,
            feature_count * group.embedding_dim,
        )
    output = indices.new_empty(output_shape, dtype=group.output_dtype)
    context = torch.empty((), dtype=torch.int64, device="cpu")
    return output, context


@torch.library.custom_op("recir::tbe_backward_update", mutates_args=("state_token",))
def tbe_backward_update(
    handle: int,
    state_token: torch.Tensor,
    tbe_state: list[torch.Tensor],
    context: torch.Tensor,
    grad_output: torch.Tensor,
) -> torch.Tensor:
    del tbe_state
    context_id = int(context.item())
    context_handle, forward_output = _TBE_CONTEXTS.pop(context_id)
    if context_handle != handle:
        raise RuntimeError("TBE backward context belongs to a different group.")
    torch.autograd.backward(forward_output, grad_output.contiguous())
    _get_tbe_group(handle).mark_cache_dirty()
    state_token.add_(1)
    return grad_output.new_empty((0,))


@tbe_backward_update.register_fake
def _fake_tbe_backward_update(
    handle: int,
    state_token: torch.Tensor,
    tbe_state: list[torch.Tensor],
    context: torch.Tensor,
    grad_output: torch.Tensor,
) -> torch.Tensor:
    del handle, state_token, tbe_state, context
    return grad_output.new_empty((0,))


def _resolve_mpzch_counts(
    feature_id_counts: list[int],
    feature_lengths: torch.Tensor | None,
    num_features: int,
) -> list[int]:
    if feature_lengths is None:
        return feature_id_counts
    if feature_lengths.dim() != 1 or feature_lengths.shape[0] % num_features != 0:
        raise ValueError(
            "MPZCH feature_lengths must be 1-D with size divisible by feature count."
        )
    counts = feature_lengths.reshape(num_features, -1).sum(dim=1)
    # Citrine C6: single-rank flat-KJT MPZCH path; multi-rank routing replaces
    # `feature_lengths` with host-side `feature_id_counts` from routing metadata.
    return [
        int(c)
        for c in (counts.to("cpu").tolist() if counts.is_cuda else counts.tolist())
    ]


@torch.library.custom_op(
    "recir::mpzch_prepare_lookup",
    mutates_args=("identities", "metadata", "state_token"),
)
def mpzch_prepare_lookup(
    handle: int,
    raw_indices: torch.Tensor,
    feature_id_counts: list[int],
    identities: list[torch.Tensor],
    metadata: list[torch.Tensor],
    state_token: torch.Tensor,
    tbe_state: list[torch.Tensor],
    feature_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Remap the raw IDs of a group of MPZCH tables, one feature per table, to
    local rows, updating each table's ``identities`` and TTL ``metadata``, and
    reset the rows whose IDs the remaps evicted.

    Mutating ``state_token`` orders the resets before the group's lookup, which
    takes the token too.
    """
    group = _get_tbe_group(handle)
    counts = _resolve_mpzch_counts(feature_id_counts, feature_lengths, len(identities))
    state = dict(zip(group._recir_tbe_state_names, tbe_state, strict=True))
    with stateless._reparametrize_module(group.tbe, state):
        rows = group._remap_mpzch_impl(raw_indices, counts, identities, metadata)
    state_token.add_(1)
    return rows


@torch.library.custom_op("recir::mpzch_lookup_group", mutates_args=())
def mpzch_lookup_group(
    handle: int,
    raw_indices: torch.Tensor,
    feature_id_counts: list[int],
    identities: list[torch.Tensor],
    feature_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Remap the raw IDs of a group of MPZCH tables, one feature per table, to
    local rows, read-only: as TorchRec's eval mode does, it inserts no IDs and
    resets no rows."""
    counts = _resolve_mpzch_counts(feature_id_counts, feature_lengths, len(identities))
    return _get_tbe_group(handle)._remap_mpzch_impl(raw_indices, counts, identities)


@mpzch_lookup_group.register_fake
def _fake_mpzch_lookup_group(
    handle: int,
    raw_indices: torch.Tensor,
    feature_id_counts: list[int],
    identities: list[torch.Tensor],
    feature_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    del handle, feature_id_counts, identities, feature_lengths
    return raw_indices.new_empty(raw_indices.shape, dtype=torch.int64)


@mpzch_prepare_lookup.register_fake
def _fake_mpzch_prepare_lookup(
    handle: int,
    raw_indices: torch.Tensor,
    feature_id_counts: list[int],
    identities: list[torch.Tensor],
    metadata: list[torch.Tensor],
    state_token: torch.Tensor,
    tbe_state: list[torch.Tensor],
    feature_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    del handle, state_token, tbe_state, feature_id_counts, identities, metadata
    del feature_lengths
    return raw_indices.new_empty(raw_indices.shape, dtype=torch.int64)


class TBEFunction(torch.autograd.Function):
    """Expose separate graph nodes while retaining TBE's native autograd state."""

    @staticmethod
    def forward(
        ctx: Any,
        handle: int,
        state_token: torch.Tensor,
        autograd_placeholder: torch.Tensor,
        tbe_state: list[torch.Tensor],
        learning_rate: torch.Tensor,
        indices: torch.Tensor,
        offsets: torch.Tensor,
        pooled: bool,
        per_sample_weights: torch.Tensor | None,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if ctx.needs_input_grad[8]:
            raise NotImplementedError(
                "TBE per-sample weights must not require grad: TBE computes no "
                "weight gradient."
            )
        output, context = tbe_forward(
            handle,
            state_token,
            autograd_placeholder,
            tbe_state,
            learning_rate,
            indices,
            offsets,
            pooled,
            per_sample_weights,
            True,
            lengths,
        )
        ctx.handle = handle
        ctx.tbe_state = tbe_state
        ctx.save_for_backward(state_token, context)
        return output

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        if len(grad_outputs) != 1 or not isinstance(grad_outputs[0], torch.Tensor):
            raise RuntimeError("TBEFunction expects one tensor gradient.")
        state_token, context = ctx.saved_tensors
        tbe_backward_update(
            ctx.handle,
            state_token,
            ctx.tbe_state,
            context,
            grad_outputs[0].contiguous(),
        )
        return None, None, None, None, None, None, None, None, None, None
