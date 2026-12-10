# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Pure-tensor distributed routing collectives and process-group helpers for TBE."""

from __future__ import annotations

import weakref
from collections.abc import Sequence

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
from recir.distributed.sharding_plan import row_wise_block_rows
from recir.embedding.tbe.local import balanced_segment_lengths
from recir.region_transforms.sparse_collectives import (
    declare_split_invariants,
    materialize_splits,
    split_lists,
)
from torch.distributed import ProcessGroup
from torch.distributed.tensor import DeviceMesh


def received_segments(segments_per_feature: int, world_size: int) -> int:
    """Work items per source and feature on the receiving rank: together about
    ``segments_per_feature`` per feature, as on the sending rank."""
    if segments_per_feature <= 0:
        raise ValueError(
            f"segments_per_feature must be positive, got {segments_per_feature}."
        )
    if world_size <= 0:
        raise ValueError(f"world_size must be positive, got {world_size}.")
    return -(-segments_per_feature // world_size)


def route_row_wise_indices_grouped(
    *route_inputs: torch.Tensor,
    feature_count: int,
    num_embeddings: tuple[int, ...],
    group_name: str,
    world_size: int,
    use_index_dedup: bool,
    segments_per_feature: int,
) -> tuple[
    tuple[torch.Tensor | None, ...],
    tuple[torch.Tensor, ...],
    tuple[torch.Tensor, ...],
]:
    """Route an unpooled TBE group with one per-feature counts all-to-all and
    one indices all-to-all. Without ``use_index_dedup``, ``reverse_indices`` is
    None.

    FBGEMM bucketizes, permutes, and looks up unpooled IDs in parallel over
    work items. The sender splits each feature into ``segments_per_feature``
    items and exchanges only each destination's ID count per feature; the
    receiver re-splits each ``(source, feature)`` count into
    ``received_segments`` items so its kernels also see about
    ``segments_per_feature`` items per feature regardless of ``world_size``."""
    expected_input_count = feature_count + (2 if use_index_dedup else 0)
    if len(route_inputs) != expected_input_count:
        raise ValueError(
            "Sparse routing inputs do not match features and hash metadata."
        )
    feature_indices = route_inputs[:feature_count]
    if feature_count != len(num_embeddings):
        raise ValueError("Feature and table cardinality counts must match.")

    feature_lengths = torch.stack(
        tuple(
            torch.scalar_tensor(
                indices.shape[0],
                dtype=torch.int64,
                device=indices.device,
            )
            for indices in feature_indices
        )
    )
    packed_lengths = balanced_segment_lengths(
        feature_lengths, segments_per_feature
    ).reshape(-1)
    packed_indices = torch.cat(
        tuple(indices.reshape(-1) for indices in feature_indices)
    )
    reverse_indices: torch.Tensor | None = None
    if use_index_dedup:
        hash_size_cumsum = route_inputs[feature_count]
        hash_size_offset = route_inputs[feature_count + 1]
        dedup_lengths, unique_indices, reverse_indices = (
            torch.ops.recir.dedup_sparse_features(
                packed_lengths,
                packed_indices,
                hash_size_cumsum,
                hash_size_offset,
            )
        )
        packed_lengths = dedup_lengths.reshape(packed_lengths.shape)
        reverse_indices = reverse_indices.reshape(packed_indices.shape)
        packed_indices = unique_indices
    block_sizes = torch.stack(
        tuple(
            packed_indices.new_full((), row_wise_block_rows(rows, world_size))
            for rows in num_embeddings
        )
    )
    (
        bucketized_lengths,
        bucketized_indices,
        bucketize_permute,
        unbucketize_permute,
    ) = torch.ops.recir.bucketize_sparse_features(
        packed_lengths,
        packed_indices,
        block_sizes,
        world_size,
    )

    # Destination-major: each destination's ID count per feature.
    sent_counts = bucketized_lengths.reshape(
        world_size * feature_count, segments_per_feature
    ).sum(dim=1)
    pending_received_counts = torch.ops._c10d_functional.all_to_all_single(
        sent_counts,
        [feature_count] * world_size,
        [feature_count] * world_size,
        group_name,
    )
    received_counts = torch.ops._c10d_functional.wait_tensor(pending_received_counts)
    received_lengths = balanced_segment_lengths(
        received_counts, received_segments(segments_per_feature, world_size)
    )
    input_splits = sent_counts.reshape(world_size, feature_count).sum(dim=1)
    output_splits = received_counts.reshape(world_size, feature_count).sum(dim=1)
    input_split_list, output_split_list, cpu_splits = materialize_splits(
        input_splits, output_splits
    )
    declare_split_invariants(input_split_list, packed_indices.shape[0])
    declare_split_invariants(output_split_list)

    pending_received_indices = torch.ops._c10d_functional.all_to_all_single(
        bucketized_indices,
        output_split_list,
        input_split_list,
        group_name,
    )
    received_indices = torch.ops._c10d_functional.wait_tensor(pending_received_indices)

    receive_recat = (
        torch.arange(
            world_size * feature_count,
            dtype=torch.int32,
            device=received_lengths.device,
        )
        .reshape(world_size, feature_count)
        .permute(1, 0)
        .reshape(-1)
    )
    feature_major_lengths, feature_major_indices = (
        torch.ops.recir.permute_sparse_data_2d(
            receive_recat,
            received_lengths,
            received_indices,
        )
    )
    offsets = torch.cat(
        (
            feature_major_lengths.new_zeros((1,)),
            feature_major_lengths.reshape(-1),
        )
    ).cumsum(dim=0)
    start_boundary: tuple[torch.Tensor, ...] = (
        sent_counts,
        pending_received_counts,
        bucketized_indices,
        bucketize_permute,
        unbucketize_permute,
    )
    if reverse_indices is not None:
        start_boundary += (reverse_indices,)
    return (
        (
            feature_major_indices,
            offsets,
            bucketize_permute,
            unbucketize_permute,
            receive_recat,
            received_lengths,
            feature_major_lengths,
            cpu_splits,
            reverse_indices,
        ),
        start_boundary,
        (
            pending_received_indices,
            received_lengths,
            cpu_splits,
        ),
    )


def _exchange_routing_counts(
    send_counts: torch.Tensor, group_name: str, *, per_feature: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Exchange a pooled group's routing counts in one all-to-all.

    ``send_counts`` holds, for each rank, the batch size this rank sends it and
    either its total ID count (``per_feature=False``) or its ID count per
    feature (``per_feature=True``). Returns the batch size each rank sends this
    rank, on the device, then, from one device-to-host copy, the IDs this rank
    sends each rank, the bags and IDs it receives from each rank, and, when
    ``per_feature`` is set, the IDs it receives of each feature.
    """
    world_size, columns = send_counts.shape
    splits = [columns] * world_size
    received = torch.ops._c10d_functional.wait_tensor(
        torch.ops._c10d_functional.all_to_all_single(
            send_counts.reshape(-1), splits, splits, group_name
        )
    ).view(world_size, columns)
    received_bags = received[:, 0]
    # Citrine C6: one batched D2H copy supplies every routing stage.
    if not per_feature:
        ids_sent, bags_received, ids_received = (
            torch.cat((send_counts[:, 1], received_bags, received[:, 1]))
            .to(device="cpu", copy=True)
            .split(world_size)
        )
        return received_bags, ids_sent, bags_received, ids_received, None
    host_counts = torch.cat(
        (
            send_counts[:, 1:].sum(dim=1),
            received_bags,
            received[:, 1:].sum(dim=1),
            received[:, 1:].sum(dim=0),
        )
    ).to(device="cpu", copy=True)
    ids_sent, bags_received, ids_received, feature_ids_received = host_counts.split(
        [world_size, world_size, world_size, columns - 1]
    )
    return received_bags, ids_sent, bags_received, ids_received, feature_ids_received


def _rows_by_local_rank(bags_received: Sequence[int], local_size: int) -> list[int]:
    """The bags this rank received from the sources of each local rank, over
    every node; nodes are ``local_size`` consecutive ranks."""
    return [sum(bags_received[peer::local_size]) for peer in range(local_size)]


def route_row_block_pooled_indices(
    indices: torch.Tensor,
    lengths: torch.Tensor,
    weights: torch.Tensor | None = None,
    *,
    num_embeddings: tuple[int, ...],
    ranks: range,
    group_name: str,
    world_size: int,
    buckets: tuple[int, ...] | None = None,
) -> tuple[
    tuple[torch.Tensor | None, ...],
    tuple[torch.Tensor, ...],
    tuple[torch.Tensor, ...],
]:
    """Route a pooled group's IDs to the ranks that hold their rows.

    Each feature's table splits its rows in ceil blocks over ``ranks``: every
    rank for row-wise, the owner for table-wise, and one node for
    table-row-wise. ``lengths`` holds the source's bag lengths, feature-major,
    with one batch size for every feature, and ``indices`` their IDs.

    One all-to-all tells each rank every source's batch size and ID count; one
    device-to-host copy gives every split of the group's routing, forward and
    backward. Ranks outside ``ranks`` receive no bags.

    With ``buckets``, each feature's MPZCH bucket count, raw IDs go unchanged
    to the owner of bucket ``ID % buckets`` among ``ranks``, as TorchRec's
    MPZCH input distribution with ``input_hash_size=0`` sends them, for that
    rank to remap.

    ``weights``, one per ID, travel with their IDs in one more all-to-all.

    Returns this rank's feature-major IDs and offsets, sources ordered by
    (local rank, node), on the host the bags it received from each rank and the
    IDs it received of each feature, and, with ``weights``, the IDs' weights;
    then the route-start and route-continue pipeline boundaries.
    """
    feature_count = len(num_embeddings)
    local_size = len(ranks)
    batch_size = lengths.shape[0] // feature_count
    if local_size > 1:
        # Citrine C3: build the static block sizes directly on their device.
        block_sizes = torch.tensor(
            (
                [row_wise_block_rows(rows, local_size) for rows in num_embeddings]
                if buckets is None
                else [0] * feature_count
            ),
            dtype=indices.dtype,
            device=indices.device,
        )
        total_num_blocks = (
            None
            if buckets is None
            else torch.tensor(buckets, dtype=indices.dtype, device=indices.device)
        )
        # Like TorchRec's pooled input distribution, pooled bags need no
        # unbucketize permutation.
        lengths, indices, weights, _, _ = (
            torch.ops.fbgemm.block_bucketize_sparse_features(
                lengths,
                indices,
                bucketize_pos=False,
                sequence=False,
                block_sizes=block_sizes,
                my_size=local_size,
                weights=weights,
                max_B=batch_size,
                total_num_blocks=total_num_blocks,
                keep_orig_idx=buckets is not None,
            )
        )
    # Bucket `b` goes to rank `ranks.start + b`, every bucket with all bags.
    if buckets is None:
        ids_per_rank = lengths.view(local_size, feature_count * batch_size).sum(dim=1)
        counts = torch.stack(
            (ids_per_rank.new_full((local_size,), batch_size), ids_per_rank), dim=1
        )
    else:
        ids_per_feature = lengths.view(local_size, feature_count, batch_size).sum(dim=2)
        counts = torch.cat(
            (ids_per_feature.new_full((local_size, 1), batch_size), ids_per_feature),
            dim=1,
        )
    send_counts = torch.nn.functional.pad(
        counts,
        (0, 0, ranks.start, world_size - ranks.stop),
    )
    (
        received_bags,
        ids_sent_cpu,
        bags_received_cpu,
        ids_received_cpu,
        feature_ids_received_cpu,
    ) = _exchange_routing_counts(
        send_counts, group_name, per_feature=buckets is not None
    )
    ids_sent = ids_sent_cpu.tolist()
    ids_received = ids_received_cpu.tolist()
    lengths_received = [bags * feature_count for bags in bags_received_cpu.tolist()]
    declare_split_invariants(lengths_received)
    pending_lengths = torch.ops._c10d_functional.all_to_all_single(
        lengths,
        lengths_received,
        [
            batch_size * feature_count if peer in ranks else 0
            for peer in range(world_size)
        ],
        group_name,
    )
    declare_split_invariants(ids_sent, indices.shape[0])
    declare_split_invariants(ids_received)
    pending_indices = torch.ops._c10d_functional.all_to_all_single(
        indices, ids_received, ids_sent, group_name
    )
    pending_weights = (
        None
        if weights is None
        else torch.ops._c10d_functional.all_to_all_single(
            weights, ids_received, ids_sent, group_name
        )
    )
    received_lengths = torch.ops._c10d_functional.wait_tensor(pending_lengths)
    received_indices = torch.ops._c10d_functional.wait_tensor(pending_indices)
    received_weights = (
        None
        if pending_weights is None
        else torch.ops._c10d_functional.wait_tensor(pending_weights)
    )
    local_lengths, local_indices, local_weights = (
        torch.ops.recir.pooled_sources_to_features(
            received_lengths,
            received_indices,
            received_bags,
            bags_received_cpu,
            feature_count,
            local_size,
            received_weights,
        )
    )
    local_offsets = torch.cat((local_lengths.new_zeros((1,)), local_lengths)).cumsum(
        dim=0
    )
    routed: tuple[torch.Tensor | None, ...] = (
        local_indices,
        local_offsets,
        bags_received_cpu,
        feature_ids_received_cpu,
    )
    start_boundary: tuple[torch.Tensor, ...] = (
        pending_lengths,
        indices,
        ids_sent_cpu,
        bags_received_cpu,
        ids_received_cpu,
    )
    if feature_ids_received_cpu is not None:
        start_boundary += (feature_ids_received_cpu,)
    continue_boundary: tuple[torch.Tensor, ...] = (pending_indices, received_lengths)
    if weights is not None and pending_weights is not None:
        routed += (local_weights,)
        start_boundary += (weights,)
        continue_boundary += (pending_weights,)
    return routed, start_boundary, continue_boundary


def _received_feature_counts(
    local_indices: torch.Tensor, feature_ids_received: torch.Tensor
) -> list[int]:
    """Each feature's count of the feature-major IDs that
    ``route_row_block_pooled_indices`` returns, from its host counts."""
    counts = feature_ids_received.tolist()
    declare_split_invariants(counts, local_indices.shape[0])
    return counts


def return_row_block_pooled_embeddings(
    local_embeddings: torch.Tensor,
    lengths: torch.Tensor,
    received_bags: torch.Tensor,
    *,
    feature_count: int,
    ranks: range,
    intra_group_name: str | None,
    cross_group_name: str | None,
    world_size: int,
    rank: int,
) -> torch.Tensor:
    """Return a pooled group's partial bag sums to their sources, summed.

    ``local_embeddings`` holds this rank's partial sums, one row per received
    bag in (source local rank, source node) order. With several ranks per
    node, an all-to-all within the node and a sum leave each rank the bags of
    the sources with its local rank; with several nodes, an all-to-all across
    nodes then returns each source its bags from the group's node. Row-wise
    groups need only the first stage and table-wise groups only the second.
    Every rank runs the same stages: on a node without the group, they
    exchange nothing.

    ``lengths`` are the lengths of the bags this rank routed, as
    ``route_row_block_pooled_indices`` takes them; they give its batch size.
    ``received_bags``, on the host, counts the bags this rank received from
    each rank, as ``route_row_block_pooled_indices`` returns them.
    """
    local_size = len(ranks)
    node_count = world_size // local_size
    local_rank = rank % local_size
    batch_size = lengths.shape[0] // feature_count
    width = local_embeddings.shape[1]
    bags_received = received_bags.tolist()
    partials = local_embeddings
    if local_size > 1:
        rows = _rows_by_local_rank(bags_received, local_size)
        # With one node, a rank's rows are its own batch.
        own_rows = batch_size if node_count == 1 else rows[local_rank]
        send_splits = [count * width for count in rows]
        declare_split_invariants(send_splits, partials.numel())
        receive_splits = [own_rows * width] * local_size
        declare_split_invariants(receive_splits)
        exchanged = torch.ops._c10d_functional.wait_tensor(
            torch.ops._c10d_functional.all_to_all_single(
                partials.reshape(-1), receive_splits, send_splits, intra_group_name
            )
        )
        partials = exchanged.view(local_size, own_rows, width).sum(dim=0)
    if node_count == 1:
        return partials
    group_node = ranks.start // local_size
    send_splits = [bags * width for bags in bags_received[local_rank::local_size]]
    declare_split_invariants(send_splits, partials.numel())
    returned = torch.ops._c10d_functional.wait_tensor(
        torch.ops._c10d_functional.all_to_all_single(
            partials.reshape(-1),
            [
                batch_size * width if node == group_node else 0
                for node in range(node_count)
            ],
            send_splits,
            cross_group_name,
        )
    )
    return returned.view(batch_size, width)


def route_row_block_pooled_gradients(
    gradients: torch.Tensor,
    local_embeddings: torch.Tensor,
    received_bags: torch.Tensor,
    *,
    ranks: range,
    intra_group_name: str | None,
    cross_group_name: str | None,
    world_size: int,
    rank: int,
) -> torch.Tensor:
    """Send each source's output gradients to every rank that pooled its bags,
    mirroring ``return_row_block_pooled_embeddings``: across nodes to the
    group's node, then replicated to every rank of that node. Returns the
    gradients of ``local_embeddings``, this rank's partial sums."""
    local_size = len(ranks)
    node_count = world_size // local_size
    local_rank = rank % local_size
    width = gradients.shape[1]
    bags_received = received_bags.tolist()
    if node_count > 1:
        group_node = ranks.start // local_size
        receive_splits = [
            bags * width for bags in bags_received[local_rank::local_size]
        ]
        declare_split_invariants(
            receive_splits, local_embeddings.numel() if local_size == 1 else None
        )
        gradients = torch.ops._c10d_functional.wait_tensor(
            torch.ops._c10d_functional.all_to_all_single(
                gradients.contiguous().view(-1),
                receive_splits,
                [
                    gradients.numel() if node == group_node else 0
                    for node in range(node_count)
                ],
                cross_group_name,
            )
        ).view(-1, width)
    if local_size > 1:
        replicated = gradients.unsqueeze(0).expand(local_size, -1, -1).contiguous()
        receive_splits = [
            count * width for count in _rows_by_local_rank(bags_received, local_size)
        ]
        declare_split_invariants(receive_splits, local_embeddings.numel())
        gradients = torch.ops._c10d_functional.wait_tensor(
            torch.ops._c10d_functional.all_to_all_single(
                replicated.view(-1),
                receive_splits,
                [gradients.numel()] * local_size,
                intra_group_name,
            )
        )
    return gradients.reshape(local_embeddings.shape)


def _lengths_from_offsets(offsets: torch.Tensor) -> torch.Tensor:
    return offsets[1:] - offsets[:-1]


def return_row_wise_embeddings_grouped(
    local_embeddings: torch.Tensor,
    unbucketize_permute: torch.Tensor,
    feature_major_lengths: torch.Tensor,
    cpu_splits: torch.Tensor,
    group_name: str,
    world_size: int,
) -> torch.Tensor:
    """Return one grouped TBE output and restore original feature order."""
    input_splits, output_splits = split_lists(cpu_splits, world_size)
    declare_split_invariants(input_splits, unbucketize_permute.shape[0])
    declare_split_invariants(output_splits, local_embeddings.shape[0])
    embedding_dim = local_embeddings.shape[1]
    feature_count = feature_major_lengths.shape[0] // world_size
    feature_to_source_recat = (
        torch.arange(
            world_size * feature_count,
            dtype=torch.int32,
            device=local_embeddings.device,
        )
        .reshape(feature_count, world_size)
        .permute(1, 0)
        .reshape(-1)
    )
    _, source_major_embeddings = torch.ops.recir.permute_sparse_data_2d(
        feature_to_source_recat,
        feature_major_lengths * embedding_dim,
        local_embeddings.reshape(-1),
    )
    returned = torch.ops._c10d_functional.all_to_all_single(
        source_major_embeddings,
        [size * embedding_dim for size in input_splits],
        [size * embedding_dim for size in output_splits],
        group_name,
    )
    returned = torch.ops._c10d_functional.wait_tensor(returned)
    return returned.reshape(-1, embedding_dim)[unbucketize_permute]


def route_row_wise_gradients_grouped(
    gradients: torch.Tensor,
    bucketize_permute: torch.Tensor,
    receive_recat: torch.Tensor,
    received_lengths: torch.Tensor,
    cpu_splits: torch.Tensor,
    reverse_indices: torch.Tensor | None = None,
    *,
    group_name: str,
    world_size: int,
) -> torch.Tensor:
    """Route packed feature gradients using grouped forward metadata."""
    input_splits, output_splits = split_lists(cpu_splits, world_size)
    embedding_dim = gradients.shape[1]
    if reverse_indices is not None:
        unique_gradients = gradients.new_zeros(
            (bucketize_permute.shape[0], embedding_dim)
        )
        gradients = torch.index_add(
            unique_gradients,
            0,
            reverse_indices,
            gradients,
        )
    declare_split_invariants(input_splits, gradients.shape[0])
    received = torch.ops._c10d_functional.all_to_all_single(
        gradients[bucketize_permute].reshape(-1),
        [size * embedding_dim for size in output_splits],
        [size * embedding_dim for size in input_splits],
        group_name,
    )
    received = torch.ops._c10d_functional.wait_tensor(received)
    _, feature_major_gradients = torch.ops.recir.permute_sparse_data_2d(
        receive_recat,
        received_lengths * embedding_dim,
        received,
    )
    return feature_major_gradients.reshape(-1, embedding_dim)


# Cached by the world process group so train and eval share subgroups and c10d's
# weak references stay alive for the group's lifetime without leaking across
# `destroy_process_group`.
_NODE_PROCESS_GROUPS: weakref.WeakKeyDictionary[
    ProcessGroup, dict[int, tuple[ProcessGroup, ProcessGroup]]
] = weakref.WeakKeyDictionary()


def _table_row_wise_group_names(
    mesh: DeviceMesh,
    process_group: ProcessGroup | None,
    local_size: int,
    fallback_group_name: str,
) -> tuple[str, str]:
    """Names of this rank's intra-node and cross-node process groups, creating
    and caching them on the world process group when distributed is active."""
    if not dist.is_initialized():
        return f"{fallback_group_name}_intra", f"{fallback_group_name}_cross"
    world_pg = process_group if process_group is not None else mesh.get_group()
    if not isinstance(world_pg, ProcessGroup):
        return f"{fallback_group_name}_intra", f"{fallback_group_name}_cross"
    world_ranks = dist.get_process_group_ranks(world_pg)
    if world_ranks != list(range(dist.get_world_size())):
        raise NotImplementedError(
            "Table-row-wise TBE subgroups require the embedding process group "
            f"to span all world ranks in order; got ranks {world_ranks} for "
            f"world size {dist.get_world_size()}."
        )
    cached = _NODE_PROCESS_GROUPS.setdefault(world_pg, {})
    if local_size not in cached:
        world_size = mesh.size()
        intra, _ = dist.new_subgroups_by_enumeration(
            [
                list(range(start, start + local_size))
                for start in range(0, world_size, local_size)
            ],
            group_desc="recir_twrw_intra",
        )
        cross, _ = dist.new_subgroups_by_enumeration(
            [
                list(range(local_rank, world_size, local_size))
                for local_rank in range(local_size)
            ],
            group_desc="recir_twrw_cross",
        )
        if not isinstance(intra, ProcessGroup) or not isinstance(cross, ProcessGroup):
            raise RuntimeError("Every rank must join a table-row-wise process group.")
        cached[local_size] = (intra, cross)
    intra, cross = cached[local_size]
    return funcol._resolve_group_name(intra), funcol._resolve_group_name(cross)
