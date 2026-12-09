# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""TBE-backed sharded sparse embedding transform.

The inner rewrite replaces compatible ``aten.embedding`` and
``aten._embedding_bag`` sites with grouped, rank-local FBGEMM TBE calls. The
outer rewrite keeps routing as ordinary functional collective nodes around the
opaque native TBE operators.

Every pooled table splits its rows over a range of ranks: all of them for
row-wise, the ranks of one node for table-row-wise, its owner for table-wise.
One router serves every pooled group, at its own lookup. Ranks outside a
group's range run the same routing and a lookup of no bags, so every rank
issues the same collectives.
"""

from __future__ import annotations

import operator
import weakref
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import accumulate
from typing import Any, cast, Literal

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.fx as fx
import torch.nn as nn
from functorch import make_fx
from recir.distributed.sharding_plan import (
    EmbeddingCacheParams,
    EmbeddingShardingPlan,
    EmbeddingShardingType,
    row_block,
    row_wise_block_rows,
)
from recir.embedding.tbe.local import (
    DEFAULT_CACHE_ALGORITHM,
    DEFAULT_CACHE_LOAD_FACTOR,
    keep_table_parameter_in_sync,
    LocalTBEGroup,
    LocalTBETable,
    nobag_tbe_offsets,
)
from recir.embedding.tbe.ops import get_permute_2d_sparse_data_op
from recir.ops.fake.managed_collision import (
    localize_mpzch_table,
    LocalMPZCHTable,
    mpzch_table_fqns,
)
from recir.pipeline import mark_pipeline_region
from recir.pipeline_strategies import PipelineRegion
from recir.region_transforms.base import RegionTransform
from recir.region_transforms.sparse_collectives import (
    declare_split_invariants,
    materialize_splits,
    split_lists,
)
from recir.region_transforms.sparse_embedding import (
    _embedding_bag_mode,
    _is_mpzch_remap,
)
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.distributed import ProcessGroup
from torch.distributed.tensor import DeviceMesh
from torch.utils import _pytree as pytree
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


_TBE_ROOT_NAME: str = "_recir_tbe_sparse_groups"
_PoolingMode = Literal["none", "sum", "mean"]
_WEIGHT_PASSTHROUGH_OPS: tuple[object, ...] = (
    torch.ops.aten._to_copy.default,
    torch.ops.aten.clone.default,
    torch.ops.aten.detach.default,
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
)


def _schema_argument(node: fx.Node, name: str) -> tuple[int, torch.Argument]:
    """The position and schema of argument ``name`` of the op ``node`` calls."""
    target = node.target
    if not isinstance(target, torch._ops.OpOverload):
        raise TypeError(f"Node {node.name} calls {target}, which has no schema.")
    for position, argument in enumerate(target._schema.arguments):
        if argument.name == name:
            return position, argument
    raise ValueError(f"Op {target.name()} has no argument {name!r}.")


def _node_argument(node: fx.Node, name: str) -> object:
    """Argument ``name`` of ``node``'s op call: positional, keyword or, when
    the call omits it, the schema's default."""
    position, argument = _schema_argument(node, name)
    if position < len(node.args):
        return node.args[position]
    if name in node.kwargs:
        return node.kwargs[name]
    return argument.default_value if argument.has_default_value() else None


def _set_node_argument(node: fx.Node, name: str, value: fx.node.Argument) -> None:
    """Set argument ``name`` of ``node``'s op call where the call passes it."""
    position, _ = _schema_argument(node, name)
    if position < len(node.args):
        node.update_arg(position, value)
    else:
        node.update_kwarg(name, value)


def _resolve_weight_placeholder(
    weight_arg: object,
    weight_placeholders: Collection[fx.Node],
) -> fx.Node | None:
    node = weight_arg
    while isinstance(node, fx.Node) and node.op == "call_function":
        if node.target not in _WEIGHT_PASSTHROUGH_OPS and not getattr(
            node.target, "_recir_preserved_autograd_leaf", False
        ):
            break
        node = node.args[0]
    if not isinstance(node, fx.Node) or node not in weight_placeholders:
        return None
    if node is not weight_arg:
        arg_val = (
            weight_arg.meta.get("val") if isinstance(weight_arg, fx.Node) else None
        )
        root_val = node.meta.get("val")
        if arg_val is None or root_val is None or arg_val.shape != root_val.shape:
            return None
    return node


@dataclass(frozen=True)
class _OptimizerSettings:
    learning_rate: float
    eps: float
    stochastic_rounding: bool
    learning_rate_tensor: torch.Tensor | None


@dataclass(frozen=True)
class _TableState:
    fqn: str
    parameter: nn.Parameter
    location: str
    optimizer: torch.optim.Optimizer | None
    optimizer_group: dict[str, Any] | None
    optimizer_state: dict[str, Any] | None
    settings: _OptimizerSettings


@dataclass(frozen=True)
class _FeatureSite:
    fqn: str
    global_rows: int
    embedding_dim: int


@dataclass(frozen=True)
class _LookupSite:
    output: fx.Node
    indices: fx.Node
    fqn: str
    offsets: fx.Node | None = None
    pooling: _PoolingMode = "none"
    # A weighted pooled lookup's per-ID weights.
    weights: fx.Node | None = None


@dataclass(frozen=True)
class _CompiledGroup:
    sites: tuple[_FeatureSite, ...]
    device: torch.device
    hash_size_cumsum: tuple[int, ...]
    hash_size_offset: tuple[int, ...]
    is_pooled: bool
    # The ranks holding the group's rows, each a `row_block` of every table.
    ranks: range
    # For a group of MPZCH tables, each feature's bucket count.
    mpzch_buckets: tuple[int, ...] | None = None


def _as_float(value: object, name: str) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"TBE {name} tensor must contain one value.")
        # This runs once during compilation, not in the training loop.
        return float(value.detach().to(device="cpu").item())
    return float(value)  # pyre-ignore[6]


def route_row_wise_indices_grouped(
    *route_inputs: torch.Tensor,
    feature_count: int,
    num_embeddings: tuple[int, ...],
    group_name: str,
    world_size: int,
    use_index_dedup: bool,
    segments_per_feature: int,
) -> tuple[
    tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]
]:
    """Route a TBE feature group with one counts and one indices all-to-all."""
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
    segment_offsets = nobag_tbe_offsets(feature_lengths, segments_per_feature)
    packed_lengths = segment_offsets[1:] - segment_offsets[:-1]
    packed_indices = torch.cat(
        tuple(indices.reshape(-1) for indices in feature_indices)
    )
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
    else:
        reverse_indices = torch.arange(
            packed_indices.shape[0],
            dtype=torch.int64,
            device=packed_indices.device,
        )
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

    segments_per_rank = feature_count * segments_per_feature
    pending_received_lengths = torch.ops._c10d_functional.all_to_all_single(
        bucketized_lengths,
        [segments_per_rank] * world_size,
        [segments_per_rank] * world_size,
        group_name,
    )
    received_lengths = torch.ops._c10d_functional.wait_tensor(
        pending_received_lengths
    ).reshape(world_size * feature_count, segments_per_feature)
    input_splits = bucketized_lengths.reshape(world_size, -1).sum(dim=1)
    output_splits = received_lengths.reshape(world_size, -1).sum(dim=1)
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
        (
            bucketized_lengths,
            pending_received_lengths,
            bucketized_indices,
            bucketize_permute,
            unbucketize_permute,
            reverse_indices,
        ),
        (
            pending_received_indices,
            received_lengths,
            cpu_splits,
        ),
    )


def _dependency_closure(
    outputs: Sequence[fx.Node], candidates: set[fx.Node]
) -> set[fx.Node]:
    closure: set[fx.Node] = set()
    pending = list(outputs)
    while pending:
        node = pending.pop()
        if node in closure or node not in candidates:
            continue
        closure.add(node)
        pending.extend(node.all_input_nodes)
    return closure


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
    source_to_feature = torch.ops.recir.pooled_source_to_feature_permute(
        received_lengths, received_bags, feature_count, local_size
    ).to(torch.int32)
    local_lengths, local_indices = torch.ops.recir.permute_sparse_data_1d(
        source_to_feature, received_lengths, received_indices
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
        _, local_weights = torch.ops.recir.permute_sparse_data_1d(
            source_to_feature,
            received_lengths,
            torch.ops._c10d_functional.wait_tensor(pending_weights),
        )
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


def _tensor_value(node: fx.Node) -> torch.Tensor:
    value = node.meta.get("val")
    if not isinstance(value, torch.Tensor):
        raise RuntimeError(f"Expected node {node.name} to carry tensor metadata.")
    return value


def _mean_from_pooled_sum(
    pooled: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    lengths = offsets[1:] - offsets[:-1]
    divisor = lengths.clamp_min(1).to(pooled.dtype).unsqueeze(1)
    return pooled / divisor


def _pooled_lookup_site(
    node: fx.Node,
    fqn: str,
) -> _LookupSite:
    indices = _node_argument(node, "indices")
    offsets = _node_argument(node, "offsets")
    if not isinstance(indices, fx.Node) or len(indices.meta["val"].shape) != 1:
        raise ValueError("TBE sparse transform requires one-dimensional IDs.")
    if not isinstance(offsets, fx.Node) or len(offsets.meta["val"].shape) != 1:
        raise ValueError("TBE pooled transform requires one-dimensional offsets.")
    mode = _embedding_bag_mode(node, allow_weights=True)
    weights = _node_argument(node, "per_sample_weights")
    if weights is not None and not isinstance(weights, fx.Node):
        raise ValueError("TBE weighted lookups need per-sample weights tensors.")
    outputs = [
        user
        for user in node.users
        if user.op == "call_function"
        and user.target == operator.getitem
        and user.args[1] == 0
    ]
    if len(outputs) != 1 or len(node.users) != 1:
        raise NotImplementedError(
            "TBE pooled transform only supports the embedding_bag output tensor."
        )
    return _LookupSite(
        outputs[0],
        indices,
        fqn,
        offsets,
        "sum" if mode == 0 else "mean",
        weights,
    )


def _bag_source(offsets: fx.Node) -> fx.Node:
    """The KJT split whose per-key offsets ``offsets`` is, else ``offsets``
    itself: pooled lookups share a TBE group only when they pool one KJT, as
    DMP builds one TBE per sharded EBC and never merges EBCs."""
    split = offsets.args[0] if offsets.target is operator.getitem else None
    if isinstance(split, fx.Node) and isinstance(split.target, torch._ops.OpOverload):
        if split.target.name() == "recir_torchrec::kjt_split_per_feature_with_offsets":
            return split
    return offsets


def _mpzch_remap(ids: fx.Node) -> fx.Node | None:
    """``ids`` if a ``recir::mpzch_remap`` call returns them."""
    return ids if _is_mpzch_remap(ids) else None


def _site_lookup(site: _LookupSite) -> fx.Node:
    """The lookup node of ``site``: its output, or the pooled lookup whose
    output it is."""
    output = site.output
    return (
        cast(fx.Node, output.args[0]) if output.target is operator.getitem else output
    )


def _site_remaps(sites: Sequence[_LookupSite]) -> list[fx.Node] | None:
    """The remap of each lookup's IDs if the lookups are of MPZCH tables, which
    read the remaps' rows and nothing else does."""
    remaps = [_mpzch_remap(site.indices) for site in sites]
    if remaps[0] is None:
        return None
    for site, remap in zip(sites, remaps, strict=True):
        if remap is None:
            raise RuntimeError("A TBE group mixed MPZCH and other lookups.")
        if remap.users.keys() - {_site_lookup(site)}:
            raise NotImplementedError(
                f"RecIR's TBE group remaps the IDs of MPZCH table {site.fqn!r}, so "
                "nothing but its lookup may read its remap."
            )
    return cast(list[fx.Node], remaps)


def _raise_on_split_tables(groups: Iterable[Sequence[_LookupSite]]) -> None:
    """Raise unless all lookups of each table share one TBE group: every group
    would train its own copy of the table's rows."""
    group_of: dict[str, int] = {}
    split: set[str] = set()
    for index, sites in enumerate(groups):
        for site in sites:
            if group_of.setdefault(site.fqn, index) != index:
                split.add(site.fqn)
    if split:
        raise NotImplementedError(
            f"Lookups of TBE tables {sorted(split)} need separate TBE groups, for "
            "example for two calls of one EBC, and each group would train its "
            "own copy of a table."
        )


def _lookup_site_from_node(
    node: fx.Node,
    weight_nodes: dict[fx.Node, str],
) -> _LookupSite | None:
    if node.op != "call_function":
        return None
    if node.target == torch.ops.aten.embedding.default:
        root = _resolve_weight_placeholder(_node_argument(node, "weight"), weight_nodes)
        indices = _node_argument(node, "indices")
        if root is None:
            return None
        if not isinstance(indices, fx.Node) or len(indices.meta["val"].shape) != 1:
            raise ValueError("TBE sparse transform requires one-dimensional IDs.")
        return _LookupSite(node, indices, weight_nodes[root])
    if node.target != torch.ops.aten._embedding_bag.default:
        return None

    root = _resolve_weight_placeholder(_node_argument(node, "weight"), weight_nodes)
    if root is None:
        return None
    return _pooled_lookup_site(node, weight_nodes[root])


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
    reverse_indices: torch.Tensor,
    receive_recat: torch.Tensor,
    received_lengths: torch.Tensor,
    cpu_splits: torch.Tensor,
    group_name: str,
    world_size: int,
    use_index_dedup: bool,
) -> torch.Tensor:
    """Route packed feature gradients using grouped forward metadata."""
    input_splits, output_splits = split_lists(cpu_splits, world_size)
    embedding_dim = gradients.shape[1]
    if use_index_dedup:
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


def _inline_before(
    gm: fx.GraphModule,
    target: fx.Node,
    function: Any,
    input_nodes: Sequence[fx.Node],
) -> tuple[Any, set[fx.Node]]:
    """Trace ``function`` on the values of ``input_nodes`` and copy the trace
    into ``gm`` before ``target``, taking ``input_nodes`` as inputs. Returns
    the copy's outputs and its nodes.

    Fake values trace in their graph's fake mode, so sizes that the trace
    creates, such as split sizes read from the host, are symbols of the
    graph's shape environment. A graph without fake values traces in a new
    one, whose symbols the copy does not bind.
    """
    values = [_tensor_value(node) for node in input_nodes]
    in_graph_env = detect_fake_mode(values) is not None
    traced = make_fx(function, tracing_mode="symbolic")(*values)
    get_attrs = [node for node in traced.graph.nodes if node.op == "get_attr"]
    if get_attrs:
        inlined_name = "_recir_inlined"
        suffix = 0
        while hasattr(gm, inlined_name):
            suffix += 1
            inlined_name = f"_recir_inlined_{suffix}"
        gm.add_module(inlined_name, traced)
        for node in get_attrs:
            node.target = f"{inlined_name}.{cast(str, node.target)}"
    placeholders = [node for node in traced.graph.nodes if node.op == "placeholder"]
    val_map = dict(zip(placeholders, input_nodes))
    existing = set(gm.graph.nodes)
    with gm.graph.inserting_before(target):
        output = gm.graph.graph_copy(traced.graph, val_map=val_map)
    new_nodes = set(gm.graph.nodes) - existing
    if not in_graph_env:
        for node in new_nodes:
            node.meta.pop("unbacked_bindings", None)
    return output, new_nodes


def _refresh_value(node: fx.Node) -> None:
    """Recompute the fake value of ``node``, and of the items that its users
    take from it, after its inputs changed. Real values stay as they are:
    running the op would run it."""
    args, kwargs = fx.node.map_aggregate(
        (node.args, node.kwargs),
        lambda arg: arg.meta["val"] if isinstance(arg, fx.Node) else arg,
    )
    fake_mode = detect_fake_mode(pytree.tree_leaves((args, kwargs)))
    if fake_mode is None:
        return
    with fake_mode:
        value = cast(Callable[..., Any], node.target)(*args, **kwargs)
    node.meta["val"] = value
    for user in node.users:
        if user.target is operator.getitem:
            user.meta["val"] = value[cast(int, user.args[1])]


def _lookup_dependencies(sites: Sequence[_LookupSite]) -> set[fx.Node]:
    relevant: set[fx.Node] = set()
    pending = [site.indices for site in sites]
    pending.extend(site.offsets for site in sites if site.offsets is not None)
    pending.extend(site.weights for site in sites if site.weights is not None)
    while pending:
        node = pending.pop()
        if node in relevant:
            continue
        relevant.add(node)
        pending.extend(node.all_input_nodes)
    return relevant


def _rewrite_relevant_kjt_permutations(
    gm: fx.GraphModule,
    sites: Sequence[_LookupSite],
) -> None:
    relevant = _lookup_dependencies(sites)
    permutation_op = get_permute_2d_sparse_data_op()

    for node in tuple(gm.graph.nodes):
        if (
            node not in relevant
            or node.op != "call_function"
            or node.target != torch.ops.fbgemm.permute_2D_sparse_data.default
        ):
            continue
        lengths_2d = _node_argument(node, "lengths")
        if not (
            isinstance(lengths_2d, fx.Node)
            and lengths_2d.op == "call_function"
            and lengths_2d.target == torch.ops.aten.view.default
            and isinstance(lengths_2d.args[0], fx.Node)
        ):
            continue
        lengths_value = lengths_2d.meta.get("val")
        if not isinstance(lengths_value, torch.Tensor) or lengths_value.dim() != 2:
            continue
        feature_count = int(lengths_value.shape[0])
        flat_lengths = cast(fx.Node, lengths_2d.args[0])
        permutation = _node_argument(node, "permute")
        if not isinstance(permutation, fx.Node):
            continue
        values = _node_argument(node, "values")
        if not isinstance(values, fx.Node):
            continue
        with gm.graph.inserting_before(node):
            replacement = gm.graph.call_function(
                permutation_op,
                args=cast(
                    tuple[Any, ...],
                    (
                        permutation,
                        flat_lengths,
                        values,
                        feature_count,
                        _node_argument(node, "weights"),
                    ),
                ),
            )
        replacement.meta = dict(node.meta)
        node.replace_all_uses_with(replacement)
        gm.graph.erase_node(node)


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


class TBESparseEmbeddingTransform(RegionTransform):
    """Use grouped local TBE while retaining sparse collectives in the graph.

    Supports unpooled, SUM/MEAN pooled and weighted SUM pooled one-dimensional
    feature ID tensors with Exact RowWiseAdagrad and no weight decay. Compatible
    lookup sites are grouped by placement, pooling shape, weighting, dtype,
    device, embedding dimension, storage location, and optimizer settings, and
    pooled sites also by the KJT they look up, as DMP builds one TBE per sharded
    EBC.

    Pooled table-row-wise tables split their rows over the ranks of one node,
    as the plan's ``table_row_wise_group_size`` defines nodes; the transform
    creates and caches this rank's intra-node and cross-node subgroups on
    demand.

    The MPZCH tables of one MC-EBC patched by ``patch_mc_ebc_for_tracing``
    share one group, which takes their raw IDs, routed to the owners of their
    buckets, and remaps them before its lookup.
    """

    def __init__(
        self,
        embedding_param_fqns: set[str],
        mesh: DeviceMesh,
        mod: nn.Module | None = None,
        *,
        process_group: ProcessGroup | None = None,
        embedding_plan: EmbeddingShardingPlan | None = None,
        num_embeddings_map: dict[str, int] | None = None,
        learning_rate: float = 0.1,
        eps: float = 1.0e-8,
        stochastic_rounding: bool = True,
        segments_per_feature: int = 128,
        use_index_dedup: bool = True,
        forward_root_fqn: str | None = None,
    ) -> None:
        """``forward_root_fqn``: the called module whose forward is re-traced
        and rewritten (it must own every TBE table; ``""`` is the root module).
        Defaults to the deepest such module.

        ``num_embeddings_map`` gives each table's global row count and defaults
        to the tables of ``mod``, the pre-shard module."""
        if segments_per_feature <= 0:
            raise ValueError("TBE segments per feature must be positive.")
        self.embedding_param_fqns = embedding_param_fqns
        self._source_fqns = set(embedding_param_fqns)
        self.mesh = mesh
        self.world_size = mesh.size()
        if process_group is not None and process_group.size() != self.world_size:
            raise ValueError(
                "TBE process group size must match the embedding device mesh size."
            )
        self.group_name = funcol._resolve_group_name(
            process_group if process_group is not None else (mesh, 0)
        )
        self.mod = mod
        self.embedding_plan = embedding_plan
        self.num_embeddings_map = num_embeddings_map or (
            {fqn: int(mod.get_parameter(fqn).shape[0]) for fqn in self._source_fqns}
            if mod is not None
            else {}
        )
        self.default_settings = _OptimizerSettings(
            learning_rate, eps, stochastic_rounding, None
        )
        self._table_states: dict[str, _TableState] = {}
        self._optimizers: tuple[torch.optim.Optimizer, ...] = ()
        self._compiled_groups: list[_CompiledGroup] = []
        self._requested_forward_root_fqn: str | None = forward_root_fqn
        self._forward_root_fqn: str | None = None
        self._segments_per_feature: int = segments_per_feature
        self._use_index_dedup: bool = use_index_dedup
        self._mpzch: dict[str, LocalMPZCHTable] = {}
        for fqn in self._source_fqns:
            self._row_ranks(fqn)
        self._intra_group_name: str | None = None
        self._cross_group_name: str | None = None
        local_size = (
            None if embedding_plan is None else embedding_plan.table_row_wise_group_size
        )
        if local_size is not None:
            self._intra_group_name, self._cross_group_name = (
                _table_row_wise_group_names(
                    mesh, process_group, local_size, self.group_name
                )
            )

    def _sharding_type(self, fqn: str) -> EmbeddingShardingType:
        if self.embedding_plan is None:
            return EmbeddingShardingType.ROW_WISE
        sharding_type = self.embedding_plan.sharding_map.get(fqn)
        if sharding_type is None:
            raise ValueError(
                f"Embedding sharding plan does not classify parameter {fqn!r}."
            )
        return sharding_type

    def _row_ranks(self, fqn: str) -> range:
        self._sharding_type(fqn)
        if self.embedding_plan is None:
            return range(self.world_size)
        return self.embedding_plan.row_ranks(fqn, self.world_size)

    def _stage_group_names(self, local_size: int) -> tuple[str | None, str | None]:
        """The process groups of a pooled group's two return stages: within
        its node, and across nodes."""
        if local_size == self.world_size:
            return self.group_name, None
        if local_size == 1:
            return None, self.group_name
        return self._intra_group_name, self._cross_group_name

    def _embedding_location(self, fqn: str) -> str:
        if self.embedding_plan is None:
            return "HBM"
        return self.embedding_plan.location_map.get(fqn, "HBM")

    def _cache_params(self, fqn: str) -> EmbeddingCacheParams:
        """``fqn``'s effective cache settings, normalizing unset fields to
        FBGEMM's defaults so equivalent tables share a group."""
        if self._embedding_location(fqn) != "UVM_CACHING":
            return EmbeddingCacheParams()
        params = (
            EmbeddingCacheParams()
            if self.embedding_plan is None
            else self.embedding_plan.cache_params_map.get(fqn, EmbeddingCacheParams())
        )
        return EmbeddingCacheParams(
            load_factor=(
                DEFAULT_CACHE_LOAD_FACTOR
                if params.load_factor is None
                else params.load_factor
            ),
            algorithm=(
                DEFAULT_CACHE_ALGORITHM
                if params.algorithm is None
                else params.algorithm
            ),
        )

    def _rank(self) -> int:
        coordinate = self.mesh.get_coordinate()
        if coordinate is None:
            raise RuntimeError("Current rank is not part of the TBE device mesh.")
        return coordinate[0]

    def select_forward_root_fqns(
        self,
        called_modules: OrderedDict[
            str, tuple[nn.Module, tuple[Any, ...], dict[str, Any]]
        ],
    ) -> set[str]:
        candidates = [
            fqn
            for fqn in called_modules
            if not fqn
            or all(
                source == fqn or source.startswith(f"{fqn}.")
                for source in self._source_fqns
            )
        ]
        if not candidates:
            raise RuntimeError("No called module owns all TBE embedding parameters.")
        requested = self._requested_forward_root_fqn
        if requested is not None:
            if requested not in candidates:
                raise ValueError(
                    f"TBE forward root {requested!r} is not a called module that "
                    f"owns all TBE embedding parameters; candidates: {candidates}"
                )
            self._forward_root_fqn = requested
        else:
            self._forward_root_fqn = max(candidates, key=lambda fqn: fqn.count("."))
        return {self._forward_root_fqn}

    def transform_inputs(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        for value in (*args, *kwargs.values()):
            if isinstance(value, KeyedJaggedTensor):
                value.lengths()
                value.offsets()
        return args, kwargs

    def prepare_after_shard(
        self,
        module: nn.Module,
        optimizers: Sequence[torch.optim.Optimizer],
    ) -> None:
        self.mod = module
        self._optimizers = tuple(optimizers)
        self._table_states = {
            fqn: self._capture_table_state(module, fqn) for fqn in self._source_fqns
        }
        self._localize_mpzch_modules(module)

    def _localize_mpzch_modules(self, module: nn.Module) -> None:
        """Rebuild each MPZCH module for this rank's row block of its table."""
        for fqn in mpzch_table_fqns(module):
            if (
                fqn not in self._table_states
                or self._sharding_type(fqn) is not EmbeddingShardingType.ROW_WISE
            ):
                raise NotImplementedError(
                    f"MPZCH table {fqn!r} must be a TBE table row-wise over every "
                    "rank: its rows and its remap state shard together by bucket."
                )
            start, rows = row_block(
                self.num_embeddings_map[fqn], self._row_ranks(fqn), self._rank()
            )
            self._mpzch[fqn] = localize_mpzch_table(
                module,
                fqn,
                range(start, start + rows),
                self._table_states[fqn].parameter.device,
                self.world_size,
            )

    def _optimizer_entry(
        self,
        fqn: str,
        parameter: nn.Parameter,
    ) -> tuple[torch.optim.Optimizer, dict[str, Any]] | None:
        found = [
            (optimizer, group)
            for optimizer in self._optimizers
            for group in optimizer.param_groups
            if any(candidate is parameter for candidate in group["params"])
        ]
        if len(found) > 1:
            raise ValueError(f"TBE embedding parameter {fqn!r} has multiple owners.")
        return found[0] if found else None

    def _capture_table_state(self, module: nn.Module, fqn: str) -> _TableState:
        parameter = module.get_parameter(fqn)
        if parameter.dim() != 2:
            raise ValueError(f"TBE embedding parameter {fqn!r} must be 2-D.")
        # A shard's own row count cannot give the table's: shards may be uneven
        # or empty.
        if fqn not in self.num_embeddings_map:
            raise ValueError(
                f"TBE table {fqn!r} needs its global row count: pass the pre-shard "
                "module or num_embeddings_map."
            )
        global_rows = self.num_embeddings_map[fqn]
        rank = self._rank()
        local_rows = int(parameter.shape[0])
        expected_local_rows = row_block(global_rows, self._row_ranks(fqn), rank)[1]
        if local_rows != expected_local_rows:
            raise NotImplementedError(
                "TBE sparse routing received an unexpected local table shape; "
                f"{fqn!r} has global_rows={global_rows}, "
                f"local_rows={local_rows}, expected_local_rows={expected_local_rows}, "
                f"rank={rank}, world_size={self.world_size}."
            )
        optimizer_entry = self._optimizer_entry(fqn, parameter)
        if optimizer_entry is None:
            return _TableState(
                fqn,
                parameter,
                self._embedding_location(fqn),
                None,
                None,
                None,
                self.default_settings,
            )
        optimizer, group = optimizer_entry
        if not type(optimizer).__name__.endswith("RowWiseAdagrad"):
            raise TypeError(
                f"TBE embedding parameter {fqn!r} must use RowWiseAdagrad; "
                f"got {type(optimizer).__name__}."
            )
        weight_decay = _as_float(group.get("weight_decay", 0.0), "weight_decay")
        if weight_decay != 0.0:
            raise NotImplementedError(
                "TBE transform does not yet migrate weight decay."
            )
        lr_value = group.get("lr", self.default_settings.learning_rate)
        lr_tensor = lr_value if isinstance(lr_value, torch.Tensor) else None
        settings = _OptimizerSettings(
            _as_float(lr_value, "learning_rate"),
            _as_float(group.get("eps", self.default_settings.eps), "eps"),
            bool(group.get("stochastic_rounding", True)),
            lr_tensor,
        )
        state = optimizer.state.get(parameter)
        return _TableState(
            fqn,
            parameter,
            self._embedding_location(fqn),
            optimizer,
            group,
            state if isinstance(state, dict) else None,
            settings,
        )

    def transform_graph(
        self,
        gm: fx.GraphModule,
        called_modules: OrderedDict[
            str, tuple[nn.Module, tuple[Any, ...], dict[str, Any]]
        ],
    ) -> None:
        if not self._source_fqns:
            return
        if self.mod is None or not self._table_states:
            raise RuntimeError("prepare_after_shard must run before transform_graph.")
        if self._forward_root_fqn is None:
            raise RuntimeError("TBE forward root was not selected before tracing.")
        gm.graph.eliminate_dead_code()
        root_module = called_modules[self._forward_root_fqn][0]
        relative_fqns = [
            fqn for fqn, _ in root_module.named_parameters(remove_duplicate=False)
        ]
        placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
        weight_nodes: dict[fx.Node, str] = {}
        for placeholder, relative_fqn in zip(placeholders, relative_fqns):
            full_fqn = (
                f"{self._forward_root_fqn}.{relative_fqn}"
                if self._forward_root_fqn
                else relative_fqn
            )
            if full_fqn in self._source_fqns:
                weight_nodes[placeholder] = full_fqn
        sites: list[_LookupSite] = []
        for node in gm.graph.nodes:
            site = _lookup_site_from_node(node, weight_nodes)
            if site is not None:
                sites.append(site)
        rewritten_fqns = {site.fqn for site in sites}
        missing_fqns = self._source_fqns - rewritten_fqns
        if missing_fqns:
            raise RuntimeError(
                "TBE sparse transform did not find lookup sites for sharded "
                f"embedding parameters: {sorted(missing_fqns)}"
            )
        _rewrite_relevant_kjt_permutations(gm, sites)
        self._rewrite_compatible_groups(gm, sites)
        gm.graph.eliminate_dead_code()
        gm.graph.lint()
        gm.recompile()

    def _rewrite_compatible_groups(
        self,
        gm: fx.GraphModule,
        sites: Sequence[_LookupSite],
    ) -> None:
        grouped: dict[tuple[object, ...], list[_LookupSite]] = {}
        # By the KJT split of an MC-EBC call, the keys of its MPZCH lookups.
        mpzch_keys: dict[object, set[tuple[object, ...]]] = {}
        for site in sites:
            state = self._table_states[site.fqn]
            parameter = state.parameter
            sharding_type = self._sharding_type(site.fqn)
            bag_source = None if site.offsets is None else _bag_source(site.offsets)
            is_mpzch = _mpzch_remap(site.indices) is not None
            key = (
                is_mpzch,
                sharding_type,
                self._row_ranks(site.fqn),
                site.pooling
                if sharding_type == EmbeddingShardingType.TABLE_WISE
                else site.pooling != "none",
                bag_source,
                site.weights is not None,
                parameter.device,
                parameter.dtype,
                int(parameter.shape[1]),
                state.location,
                # FBGEMM caches a group's tables together.
                self._cache_params(site.fqn),
                state.settings.learning_rate,
                state.settings.eps,
                state.settings.stochastic_rounding,
                id(state.settings.learning_rate_tensor),
            )
            grouped.setdefault(key, []).append(site)
            if is_mpzch:
                mpzch_keys.setdefault(bag_source, set()).add(key)
        _raise_on_split_tables(grouped.values())
        for keys in mpzch_keys.values():
            if len(keys) > 1:
                tables = sorted(site.fqn for key in keys for site in grouped[key])
                # Each group would reset its own tables' rows before its own
                # lookup, out of DMP's table order.
                raise NotImplementedError(
                    f"MPZCH tables {tables} of one MC-EBC must share one TBE group: "
                    "they need equal dimensions, dtypes, storage locations, cache "
                    "settings and optimizer settings."
                )
        module = self.mod
        if module is None:
            raise RuntimeError("prepare_after_shard must set the source module.")
        if hasattr(module, _TBE_ROOT_NAME):
            raise RuntimeError(f"Module already owns {_TBE_ROOT_NAME!r}.")
        owner = nn.ModuleDict()
        module.add_module(_TBE_ROOT_NAME, owner)
        for group_index, group_sites in enumerate(grouped.values()):
            table_order = tuple(dict.fromkeys(site.fqn for site in group_sites))
            ordered_sites = tuple(
                site
                for table_fqn in table_order
                for site in group_sites
                if site.fqn == table_fqn
            )
            self._rewrite_group(gm, owner, group_index, ordered_sites)

    def _rewrite_group(
        self,
        gm: fx.GraphModule,
        owner: nn.ModuleDict,
        group_index: int,
        sites: Sequence[_LookupSite],
    ) -> None:
        is_pooled = sites[0].pooling != "none"
        if any((site.pooling != "none") != is_pooled for site in sites):
            raise RuntimeError("TBE group mixed pooled and unpooled lookup sites.")
        sharding_type = self._sharding_type(sites[0].fqn)
        ranks = self._row_ranks(sites[0].fqn)
        if sharding_type != EmbeddingShardingType.ROW_WISE and not is_pooled:
            raise NotImplementedError(
                "Table-wise and table-row-wise TBE support pooled EBC lookups only."
            )
        # Only a table-wise owner pools whole bags; partial sums pool as SUM,
        # and the source divides.
        pooling_mode = sites[0].pooling
        if sharding_type != EmbeddingShardingType.TABLE_WISE and pooling_mode == "mean":
            pooling_mode = "sum"
        if any(
            self._sharding_type(site.fqn) != sharding_type
            or self._row_ranks(site.fqn) != ranks
            or (
                sharding_type == EmbeddingShardingType.TABLE_WISE
                and site.pooling != pooling_mode
            )
            for site in sites
        ):
            raise RuntimeError("TBE group mixed embedding placements or pooling modes.")
        table_fqns, local_tbe = self._create_local_tbe_group(sites, pooling_mode)
        owner_name = f"group_{group_index}"
        owner[owner_name] = local_tbe
        graph_name = f"_recir_tbe_group_{group_index}"
        gm.add_submodule(graph_name, local_tbe)
        self._migrate_group_state(table_fqns, local_tbe)
        insertion_target, grouped_output = self._insert_group_call(
            gm,
            graph_name,
            sites,
            is_pooled,
        )
        # The group remaps instead. Mutating state, the remaps would survive
        # dead code elimination.
        replaced_remaps = [
            (_site_lookup(site), remap)
            for site in sites
            if (remap := _mpzch_remap(site.indices)) is not None
        ]
        self._replace_group_outputs(
            gm,
            grouped_output,
            insertion_target,
            sites,
        )
        for lookup, remap in replaced_remaps:
            gm.graph.erase_node(lookup)
            gm.graph.erase_node(remap)
        self._compiled_groups.append(self._build_compiled_group(sites, local_tbe))

    def _create_local_tbe_group(
        self,
        sites: Sequence[_LookupSite],
        pooling_mode: _PoolingMode,
    ) -> tuple[tuple[str, ...], LocalTBEGroup]:
        is_pooled = pooling_mode != "none"
        table_fqns = tuple(dict.fromkeys(site.fqn for site in sites))
        table_index = {fqn: index for index, fqn in enumerate(table_fqns)}
        first_state = self._table_states[table_fqns[0]]
        # Grouping gives every table of a group the same cache settings.
        cache_params = self._cache_params(table_fqns[0])
        source_weights = tuple(self._tbe_source_weight(fqn) for fqn in table_fqns)
        tables = tuple(
            self._local_tbe_table(fqn, int(source_weight.shape[0]))
            for fqn, source_weight in zip(table_fqns, source_weights)
        )
        with unset_fake_temporarily():
            local_tbe = LocalTBEGroup(
                tables,
                tuple(table_index[site.fqn] for site in sites),
                device=first_state.parameter.device,
                weight_dtype=first_state.parameter.dtype,
                learning_rate=first_state.settings.learning_rate,
                learning_rate_tensor=first_state.settings.learning_rate_tensor,
                eps=first_state.settings.eps,
                stochastic_rounding=first_state.settings.stochastic_rounding,
                segments_per_feature=1 if is_pooled else self._segments_per_feature,
                pooling_mode=pooling_mode,
                cache_load_factor=cache_params.load_factor,
                cache_algorithm=cache_params.algorithm,
            )
            local_tbe.load_table_weights(source_weights)
        return table_fqns, local_tbe

    def _local_tbe_table(self, fqn: str, local_rows: int) -> LocalTBETable:
        state = self._table_states[fqn]
        mpzch = self._mpzch.get(fqn)
        return LocalTBETable(
            name=fqn,
            local_rows=local_rows,
            embedding_dim=int(state.parameter.shape[1]),
            location=state.location,
            init_fn=None if mpzch is None else mpzch.init_fn,
            remap=None if mpzch is None else mpzch.remap,
            buckets=None if mpzch is None else mpzch.buckets,
        )

    def _owns_table(self, fqn: str) -> bool:
        # Ranks outside a table's placement, and empty row blocks, hold no rows.
        return int(self._table_states[fqn].parameter.shape[0]) > 0

    def _tbe_source_weight(self, fqn: str) -> torch.Tensor:
        parameter = self._table_states[fqn].parameter
        if self._owns_table(fqn):
            return parameter
        return parameter.new_zeros((1, parameter.shape[1]))

    @staticmethod
    def _insert_group_call(
        gm: fx.GraphModule,
        graph_name: str,
        sites: Sequence[_LookupSite],
        is_pooled: bool,
    ) -> tuple[fx.Node, fx.Node]:
        node_positions = {node: index for index, node in enumerate(gm.graph.nodes)}
        insertion_target = min(
            sites, key=lambda site: node_positions[site.output]
        ).output
        if any(
            node_positions[node] >= node_positions[insertion_target]
            for site in sites
            for node in (site.indices, site.offsets, site.weights)
            if node is not None
        ):
            raise RuntimeError("TBE feature inputs must be available before the group.")
        if is_pooled and any(site.offsets is None for site in sites):
            raise RuntimeError("Pooled TBE lookup site is missing offsets.")
        indices = tuple(site.indices for site in sites)
        kwargs: dict[str, Any] = {}
        # Grouping keeps MPZCH and other lookups apart.
        if (remaps := _site_remaps(sites)) is not None:
            # The group takes each table's raw IDs and MPZCH state.
            indices = tuple(
                cast(fx.Node, _node_argument(remap, "values")) for remap in remaps
            )
            kwargs["identities"] = tuple(
                _node_argument(remap, "identities") for remap in remaps
            )
            kwargs["metadata"] = tuple(
                _node_argument(remap, "metadata") for remap in remaps
            )
        # Grouping keeps weighted and unweighted lookups apart.
        if sites[0].weights is not None:
            kwargs["weights"] = tuple(site.weights for site in sites)
        with gm.graph.inserting_before(insertion_target):
            if is_pooled:
                grouped_output = gm.graph.call_module(
                    graph_name,
                    args=(
                        indices,
                        tuple(cast(fx.Node, site.offsets) for site in sites),
                    ),
                    kwargs=kwargs,
                )
            else:
                grouped_output = gm.graph.call_module(
                    graph_name, args=(indices,), kwargs=kwargs
                )
        return insertion_target, grouped_output

    def _replace_group_outputs(
        self,
        gm: fx.GraphModule,
        grouped_output: fx.Node,
        insertion_target: fx.Node,
        sites: Sequence[_LookupSite],
    ) -> None:
        replacements: list[tuple[fx.Node, fx.Node]] = []
        for feature_index, site in enumerate(sites):
            output = self._replacement_output(
                gm,
                grouped_output,
                insertion_target,
                feature_index,
                site,
            )
            replacements.append((site.output, output))
        for original, replacement in replacements:
            original.replace_all_uses_with(replacement)
            gm.graph.erase_node(original)

    def _replacement_output(
        self,
        gm: fx.GraphModule,
        grouped_output: fx.Node,
        insertion_target: fx.Node,
        feature_index: int,
        site: _LookupSite,
    ) -> fx.Node:
        with gm.graph.inserting_before(insertion_target):
            output = gm.graph.call_function(
                operator.getitem, args=(grouped_output, feature_index)
            )
            output.meta = dict(site.output.meta)
        if (
            site.pooling == "mean"
            and self._sharding_type(site.fqn) != EmbeddingShardingType.TABLE_WISE
        ):
            offsets = cast(fx.Node, site.offsets)
            output, _ = _inline_before(
                gm, insertion_target, _mean_from_pooled_sum, (output, offsets)
            )
            output.meta = dict(site.output.meta)
        return output

    def _build_compiled_group(
        self, sites: Sequence[_LookupSite], group: LocalTBEGroup
    ) -> _CompiledGroup:
        return _CompiledGroup(
            sites=tuple(
                _FeatureSite(
                    site.fqn,
                    self.num_embeddings_map[site.fqn],
                    int(self._table_states[site.fqn].parameter.shape[1]),
                )
                for site in sites
            ),
            device=self._table_states[sites[0].fqn].parameter.device,
            hash_size_cumsum=self._dedup_hash_size_cumsum(sites),
            hash_size_offset=self._dedup_hash_size_offset(sites),
            is_pooled=group.pooling_mode != "none",
            ranks=self._row_ranks(sites[0].fqn),
            mpzch_buckets=group.mpzch_buckets,
        )

    def _dedup_hash_size_cumsum(
        self,
        sites: Sequence[_LookupSite],
    ) -> tuple[int, ...]:
        feature_hash_sizes: list[int] = []
        for table_fqn in dict.fromkeys(site.fqn for site in sites):
            table_feature_count = sum(site.fqn == table_fqn for site in sites)
            feature_hash_sizes.extend([0] * (table_feature_count - 1))
            feature_hash_sizes.append(self.num_embeddings_map[table_fqn])
        return (0, *accumulate(feature_hash_sizes))

    @staticmethod
    def _dedup_hash_size_offset(
        sites: Sequence[_LookupSite],
    ) -> tuple[int, ...]:
        feature_hash_size_lengths: list[int] = []
        for table_fqn in dict.fromkeys(site.fqn for site in sites):
            table_feature_count = sum(site.fqn == table_fqn for site in sites)
            feature_hash_size_lengths.append(table_feature_count)
            feature_hash_size_lengths.extend([0] * (table_feature_count - 1))
        return (0, *accumulate(feature_hash_size_lengths))

    def _checkpoint_optimizer_state(
        self,
        fqn: str,
        state: _TableState,
        tbe_states: Sequence[torch.Tensor],
    ) -> torch.Tensor | None:
        if not self._owns_table(fqn) or state.optimizer is None:
            return None
        if len(tbe_states) != 1:
            raise RuntimeError(
                f"TBE table {fqn!r} must expose one RowWiseAdagrad state."
            )
        checkpoint_state = tbe_states[0]
        source_sum = (
            state.optimizer_state.get("sum")
            if state.optimizer_state is not None
            else None
        )
        if isinstance(source_sum, torch.Tensor):
            reshaped_source = source_sum.reshape(checkpoint_state.shape)
            if reshaped_source.is_meta:
                # Primed meta Adagrad state represents zero initialization.
                checkpoint_state.zero_()
            else:
                checkpoint_state.copy_(reshaped_source)
        return checkpoint_state

    def _install_checkpoint_parameter(
        self,
        fqn: str,
        local_tbe: LocalTBEGroup,
        table_index: int,
    ) -> nn.Parameter | None:
        if not self._owns_table(fqn):
            return None
        parent, attribute = self._parameter_parent(fqn)
        checkpoint_parameter = nn.Parameter(
            local_tbe.split_embedding_weights()[table_index], requires_grad=False
        )
        setattr(parent, attribute, checkpoint_parameter)
        keep_table_parameter_in_sync(parent, attribute, local_tbe)
        return checkpoint_parameter

    @staticmethod
    def _replace_optimizer_parameter(
        state: _TableState,
        checkpoint_parameter: nn.Parameter | None,
        checkpoint_state: torch.Tensor | None,
    ) -> None:
        if state.optimizer is None or state.optimizer_group is None:
            return
        replacement_parameter = (
            checkpoint_parameter
            if checkpoint_parameter is not None
            else state.parameter
        )
        state.optimizer_group["params"] = [
            replacement_parameter if parameter is state.parameter else parameter
            for parameter in state.optimizer_group["params"]
            if parameter is not state.parameter or checkpoint_parameter is not None
        ]
        state.optimizer.state.pop(state.parameter, None)
        if checkpoint_parameter is not None and checkpoint_state is not None:
            state.optimizer.state[checkpoint_parameter] = {
                "sum": checkpoint_state.reshape(-1, 1)
            }

    @torch.no_grad()
    def _migrate_group_state(
        self,
        table_fqns: Sequence[str],
        local_tbe: LocalTBEGroup,
    ) -> None:
        tbe_states = local_tbe.split_optimizer_states()
        for table_index, fqn in enumerate(table_fqns):
            state = self._table_states[fqn]
            checkpoint_state = self._checkpoint_optimizer_state(
                fqn,
                state,
                tbe_states[table_index],
            )
            checkpoint_parameter = self._install_checkpoint_parameter(
                fqn, local_tbe, table_index
            )
            self._replace_optimizer_parameter(
                state,
                checkpoint_parameter,
                checkpoint_state,
            )
        module = self.mod
        if module is None:
            raise RuntimeError("prepare_after_shard must set the source module.")
        prefix = f"{_TBE_ROOT_NAME}."
        self.embedding_param_fqns.update(
            name for name, _ in module.named_parameters() if name.startswith(prefix)
        )

    def _parameter_parent(self, fqn: str) -> tuple[nn.Module, str]:
        assert self.mod is not None
        atoms = fqn.split(".")
        parent = self.mod
        for atom in atoms[:-1]:
            child = getattr(parent, atom)
            if not isinstance(child, nn.Module):
                raise TypeError(
                    f"Embedding parent {'.'.join(atoms[:-1])!r} is not a module."
                )
            parent = child
        return parent, atoms[-1]

    def finalize_compiled_graph(self, gm: fx.GraphModule) -> None:
        if self.world_size == 1 or not self._compiled_groups:
            return
        forwards = [
            node
            for node in gm.graph.nodes
            if node.op == "call_function"
            and node.target == torch.ops.recir.tbe_forward.default
        ]
        if len(forwards) != len(self._compiled_groups):
            raise RuntimeError(
                "TBE forward count changed between inner and outer traces: "
                f"expected {len(self._compiled_groups)}, found {len(forwards)}."
            )
        for group_index, (forward, group) in enumerate(
            zip(forwards, self._compiled_groups)
        ):
            self._route_group(gm, forward, group, group_index)
        gm.graph.lint()
        gm.recompile()

    @staticmethod
    def _tbe_forward_io(forward: fx.Node) -> tuple[fx.Node, fx.Node, fx.Node]:
        packed_indices = _node_argument(forward, "indices")
        packed_offsets = _node_argument(forward, "offsets")
        forward_output = next(
            (
                user
                for user in forward.users
                if user.op == "call_function"
                and user.target == operator.getitem
                and user.args[1] == 0
            ),
            None,
        )
        if forward_output is None:
            raise RuntimeError("Expected tensor output from recir::tbe_forward.")
        if not isinstance(packed_indices, fx.Node) or not isinstance(
            packed_offsets, fx.Node
        ):
            raise RuntimeError("Expected TBE indices and offsets nodes.")
        return packed_indices, packed_offsets, forward_output

    @staticmethod
    def _tbe_backward_and_gradient(
        gm: fx.GraphModule,
        forward: fx.Node,
    ) -> tuple[fx.Node, fx.Node]:
        backward = next(
            (
                node
                for node in gm.graph.nodes
                if node.op == "call_function"
                and node.target == torch.ops.recir.tbe_backward_update.default
                and _node_argument(node, "handle") == _node_argument(forward, "handle")
            ),
            None,
        )
        if backward is None:
            raise RuntimeError("Could not find fused TBE backward for forward group.")
        grad_output = _node_argument(backward, "grad_output")
        if not isinstance(grad_output, fx.Node):
            raise RuntimeError("TBE backward gradient must be an FX node.")
        return backward, grad_output

    def _route_group(
        self,
        gm: fx.GraphModule,
        forward: fx.Node,
        group: _CompiledGroup,
        group_index: int,
    ) -> None:
        if group.is_pooled:
            self._route_pooled_group(gm, forward, group)
            return
        packed_indices, packed_offsets, forward_output = self._tbe_forward_io(forward)
        if packed_indices.target != torch.ops.aten.cat.default:
            raise RuntimeError("Expected LocalTBEGroup to pack indices with aten.cat.")
        raw_features = packed_indices.args[0]
        if not isinstance(raw_features, (list, tuple)) or len(raw_features) != len(
            group.sites
        ):
            raise RuntimeError(
                "TBE packed feature count does not match transform metadata."
            )
        if any(not isinstance(raw, fx.Node) for raw in raw_features):
            raise RuntimeError("TBE feature indices must be FX nodes.")
        feature_nodes = tuple(cast(fx.Node, raw) for raw in raw_features)
        feature_count = len(group.sites)
        route_input_nodes = feature_nodes
        if self._use_index_dedup:
            # Citrine C3: materialize static metadata directly on its runtime device.
            hash_size_cumsum = torch.tensor(
                group.hash_size_cumsum,
                dtype=torch.int64,
                device=group.device,
            )
            hash_size_offset = torch.tensor(
                group.hash_size_offset,
                dtype=torch.int64,
                device=group.device,
            )
            hash_size_cumsum_name = f"_recir_dedup_hash_size_cumsum_{group_index}"
            hash_size_offset_name = f"_recir_dedup_hash_size_offset_{group_index}"
            gm.register_buffer(
                hash_size_cumsum_name,
                hash_size_cumsum,
                persistent=False,
            )
            gm.register_buffer(
                hash_size_offset_name,
                hash_size_offset,
                persistent=False,
            )
            with gm.graph.inserting_before(forward):
                hash_size_cumsum_node = gm.graph.get_attr(hash_size_cumsum_name)
                hash_size_offset_node = gm.graph.get_attr(hash_size_offset_name)
            hash_size_cumsum_node.meta["val"] = hash_size_cumsum
            hash_size_offset_node.meta["val"] = hash_size_offset
            route_input_nodes = (
                *route_input_nodes,
                hash_size_cumsum_node,
                hash_size_offset_node,
            )
        route_output, route_nodes = _inline_before(
            gm,
            forward,
            partial(
                route_row_wise_indices_grouped,
                feature_count=feature_count,
                num_embeddings=tuple(site.global_rows for site in group.sites),
                group_name=self.group_name,
                world_size=self.world_size,
                use_index_dedup=self._use_index_dedup,
                segments_per_feature=self._segments_per_feature,
            ),
            route_input_nodes,
        )
        output, start_boundary, continue_boundary = route_output
        start_nodes = _dependency_closure(start_boundary, route_nodes)
        continue_nodes = (
            _dependency_closure(continue_boundary, route_nodes) - start_nodes
        )
        graph_nodes = set(gm.graph.nodes)
        preprocess_nodes = {
            node
            for node in _dependency_closure(feature_nodes, graph_nodes - route_nodes)
            if node.op not in ("placeholder", "get_attr")
        }
        mark_pipeline_region(preprocess_nodes, PipelineRegion.PREPROCESS)
        mark_pipeline_region(start_nodes, PipelineRegion.ROUTE_START)
        mark_pipeline_region(continue_nodes, PipelineRegion.ROUTE_CONTINUE)
        (
            received_indices,
            offsets,
            bucketize_permute,
            unbucketize_permute,
            receive_recat,
            received_lengths,
            feature_major_lengths,
            cpu_splits,
            reverse_indices,
        ) = output

        lookup_nodes = self._replace_forward_inputs(
            gm,
            forward,
            packed_indices,
            packed_offsets,
            received_indices,
            offsets,
        )

        split_node = next(
            (
                user
                for user in forward_output.users
                if user.op == "call_function"
                and user.target == torch.ops.aten.split_with_sizes.default
            ),
            None,
        )
        if split_node is None:
            raise RuntimeError("Expected grouped TBE output to use split_with_sizes.")
        original_lengths: list[fx.Node] = []
        with gm.graph.inserting_before(split_node):
            for feature in feature_nodes:
                original_lengths.append(
                    gm.graph.call_function(
                        torch.ops.aten.sym_size.int, args=(feature, 0)
                    )
                )
        returned_output, returned_nodes = _inline_before(
            gm,
            split_node,
            partial(
                return_row_wise_embeddings_grouped,
                group_name=self.group_name,
                world_size=self.world_size,
            ),
            (
                forward_output,
                unbucketize_permute,
                feature_major_lengths,
                cpu_splits,
            ),
        )
        lookup_nodes.update(returned_nodes)
        if self._use_index_dedup:
            with gm.graph.inserting_before(split_node):
                returned_output = gm.graph.call_function(
                    torch.ops.aten.index_select.default,
                    args=(returned_output, 0, reverse_indices),
                )
            lookup_nodes.add(returned_output)
        split_node.args = (returned_output, original_lengths)
        lookup_nodes.add(split_node)
        mark_pipeline_region(lookup_nodes, PipelineRegion.EMBEDDING_LOOKUP)

        self._route_group_backward(
            gm,
            forward,
            group,
            bucketize_permute,
            reverse_indices,
            receive_recat,
            received_lengths,
            cpu_splits,
        )

    def _route_pooled_group(
        self,
        gm: fx.GraphModule,
        forward: fx.Node,
        group: _CompiledGroup,
    ) -> None:
        """Route a pooled group at its own lookup, the same way on every rank:
        a rank that holds none of the group's rows looks up, on its placeholder
        tables, the zero bags it receives. A group of MPZCH tables routes its
        raw IDs ahead of its remap instead, so that each rank remaps the IDs of
        its own buckets."""
        packed_indices, packed_offsets, forward_output = self._tbe_forward_io(forward)
        packed_weights = _node_argument(forward, "per_sample_weights")
        # An MPZCH group looks up the rows that its remap returns.
        entry_node, route_ids = forward, packed_indices
        if group.mpzch_buckets is not None:
            if (
                packed_indices.target
                is not torch.ops.recir.mpzch_prepare_lookup.default
            ):
                raise RuntimeError("Expected an MPZCH group to look up remapped rows.")
            entry_node, route_ids = (
                packed_indices,
                cast(fx.Node, _node_argument(packed_indices, "raw_indices")),
            )
        source_lengths, _ = _inline_before(
            gm, entry_node, _lengths_from_offsets, (packed_offsets,)
        )
        if not isinstance(source_lengths, fx.Node):
            raise RuntimeError("Expected pooled lengths to be an FX node.")
        # The unpooled dedup path reconstructs one output row per original ID.
        # Pooled routing must preserve per-bag membership instead, so it routes
        # every ID until a bag-aware reverse mapping is available.
        route_inputs = [route_ids, source_lengths]
        if isinstance(packed_weights, fx.Node):
            route_inputs.append(packed_weights)
        route_output, route_nodes = _inline_before(
            gm,
            entry_node,
            partial(
                route_row_block_pooled_indices,
                num_embeddings=tuple(site.global_rows for site in group.sites),
                ranks=group.ranks,
                group_name=self.group_name,
                world_size=self.world_size,
                buckets=group.mpzch_buckets,
            ),
            route_inputs,
        )
        output, start_boundary, continue_boundary = route_output
        start_nodes = _dependency_closure(start_boundary, route_nodes)
        continue_nodes = (
            _dependency_closure(continue_boundary, route_nodes) - start_nodes
        )
        graph_nodes = set(gm.graph.nodes)
        preprocess_nodes = {
            node
            for node in _dependency_closure(route_inputs, graph_nodes - route_nodes)
            if node.op not in ("placeholder", "get_attr")
        }
        mark_pipeline_region(preprocess_nodes, PipelineRegion.PREPROCESS)
        mark_pipeline_region(start_nodes, PipelineRegion.ROUTE_START)
        mark_pipeline_region(continue_nodes, PipelineRegion.ROUTE_CONTINUE)
        (
            received_indices,
            local_offsets,
            received_bags,
            feature_ids_received,
            *received_weights,
        ) = output
        if entry_node is forward:
            lookup_nodes = self._replace_forward_inputs(
                gm,
                forward,
                packed_indices,
                packed_offsets,
                received_indices,
                local_offsets,
                *received_weights,
            )
        else:
            if not isinstance(feature_ids_received, fx.Node):
                raise RuntimeError("Expected routed MPZCH feature counts node.")
            lookup_nodes = self._remap_received_ids(
                gm, entry_node, received_indices, feature_ids_received
            )
            lookup_nodes |= self._replace_forward_inputs(
                gm,
                forward,
                packed_indices,
                packed_offsets,
                packed_indices,
                local_offsets,
            )
        lookup_nodes.update(
            self._return_pooled_group_output(
                gm,
                forward_output,
                source_lengths,
                received_bags,
                group,
            )
        )
        # MPZCH remaps mutate state and reset evicted rows, so leave their
        # lookup nodes unassigned to stay in the final compute stage after the
        # previous batch's update rather than entering semi-sync's earlier
        # read-only lookup stage.
        if entry_node is forward:
            mark_pipeline_region(lookup_nodes, PipelineRegion.EMBEDDING_LOOKUP)
        self._route_pooled_group_backward(
            gm,
            forward,
            forward_output,
            received_bags,
            group,
        )

    def _remap_received_ids(
        self,
        gm: fx.GraphModule,
        remap: fx.Node,
        received_indices: fx.Node,
        feature_ids_received: fx.Node,
    ) -> set[fx.Node]:
        """Make an MPZCH group's ``remap`` take the raw IDs this rank received
        and each feature's count of them. Returns the nodes that run with the
        lookup, after the previous batch's update."""
        counts, count_nodes = _inline_before(
            gm,
            remap,
            _received_feature_counts,
            (received_indices, feature_ids_received),
        )
        _set_node_argument(remap, "raw_indices", received_indices)
        _set_node_argument(remap, "feature_id_counts", list(counts))
        _refresh_value(remap)
        return count_nodes | {remap}

    def _return_pooled_group_output(
        self,
        gm: fx.GraphModule,
        forward_output: fx.Node,
        source_lengths: fx.Node,
        received_bags: fx.Node,
        group: _CompiledGroup,
    ) -> set[fx.Node]:
        intra_group_name, cross_group_name = self._stage_group_names(len(group.ranks))
        node_positions = {node: index for index, node in enumerate(gm.graph.nodes)}
        first_output_user = min(
            forward_output.users,
            key=node_positions.__getitem__,
        )
        returned_output, new_nodes = _inline_before(
            gm,
            first_output_user,
            partial(
                return_row_block_pooled_embeddings,
                feature_count=len(group.sites),
                ranks=group.ranks,
                intra_group_name=intra_group_name,
                cross_group_name=cross_group_name,
                world_size=self.world_size,
                rank=self._rank(),
            ),
            (forward_output, source_lengths, received_bags),
        )
        if not isinstance(returned_output, fx.Node):
            raise RuntimeError("Expected pooled routing to return an FX node.")
        for user in tuple(forward_output.users):
            if user not in new_nodes:
                user.replace_input_with(forward_output, returned_output)
        return new_nodes

    @staticmethod
    def _replace_forward_inputs(
        gm: fx.GraphModule,
        forward: fx.Node,
        old_indices: fx.Node,
        old_offsets: fx.Node,
        new_indices: fx.Node,
        new_offsets: fx.Node,
        new_weights: fx.Node | None = None,
    ) -> set[fx.Node]:
        _set_node_argument(forward, "indices", new_indices)
        _set_node_argument(forward, "offsets", new_offsets)
        if new_weights is not None:
            _set_node_argument(forward, "per_sample_weights", new_weights)
        _refresh_value(forward)
        lookup_nodes = {forward}
        for node in tuple(gm.graph.nodes):
            if (
                node.op == "call_function"
                and node.target == torch.ops.fbgemm.bounds_check_indices.default
                and len(node.args) > 2
                and node.args[1] is old_indices
                and node.args[2] is old_offsets
            ):
                bounds_args = list(node.args)
                bounds_args[1] = new_indices
                bounds_args[2] = new_offsets
                node.args = tuple(bounds_args)
                forward.prepend(node)
                lookup_nodes.add(node)
        return lookup_nodes

    def _route_pooled_group_backward(
        self,
        gm: fx.GraphModule,
        forward: fx.Node,
        forward_output: fx.Node,
        received_bags: fx.Node,
        group: _CompiledGroup,
    ) -> None:
        backward, grad_output = self._tbe_backward_and_gradient(gm, forward)
        intra_group_name, cross_group_name = self._stage_group_names(len(group.ranks))
        routed_grad, _ = _inline_before(
            gm,
            backward,
            partial(
                route_row_block_pooled_gradients,
                ranks=group.ranks,
                intra_group_name=intra_group_name,
                cross_group_name=cross_group_name,
                world_size=self.world_size,
                rank=self._rank(),
            ),
            (grad_output, forward_output, received_bags),
        )
        _set_node_argument(backward, "grad_output", routed_grad)

    def _route_group_backward(
        self,
        gm: fx.GraphModule,
        forward: fx.Node,
        group: _CompiledGroup,
        bucketize_permute: fx.Node,
        reverse_indices: fx.Node,
        receive_recat: fx.Node,
        received_lengths: fx.Node,
        cpu_splits: fx.Node,
    ) -> None:
        backward, grad_output = self._tbe_backward_and_gradient(gm, forward)
        packed_grad, _ = _inline_before(
            gm,
            backward,
            partial(
                route_row_wise_gradients_grouped,
                group_name=self.group_name,
                world_size=self.world_size,
                use_index_dedup=self._use_index_dedup,
            ),
            (
                grad_output,
                bucketize_permute,
                reverse_indices,
                receive_recat,
                received_lengths,
                cpu_splits,
            ),
        )
        _set_node_argument(backward, "grad_output", packed_grad)
