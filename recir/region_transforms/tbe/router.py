# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Joint-graph FX routing injection for compiled TBE groups."""

from __future__ import annotations

import operator
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import accumulate
from typing import Any, cast

import torch
import torch.distributed._functional_collectives as funcol
import torch.fx as fx
from recir.embedding.tbe.local import LocalTBEGroup
from recir.pipeline import mark_pipeline_region
from recir.pipeline_strategies import PipelineRegion
from recir.region_transforms.tbe.collectives import (
    _lengths_from_offsets,
    _received_feature_counts,
    _table_row_wise_group_names,
    return_row_block_pooled_embeddings,
    return_row_wise_embeddings_grouped,
    route_row_block_pooled_gradients,
    route_row_block_pooled_indices,
    route_row_wise_gradients_grouped,
    route_row_wise_indices_grouped,
)
from recir.region_transforms.tbe.fx_utils import (
    _dependency_closure,
    _inline_before,
    _refresh_value,
)
from recir.utils.graph import node_argument, set_node_argument
from torch.distributed import ProcessGroup
from torch.distributed.tensor import DeviceMesh


@dataclass(frozen=True)
class _CompiledGroup:
    # Global table sizes in feature order, including shared tables once per use.
    num_embeddings: tuple[int, ...]
    device: torch.device
    dedup: tuple[tuple[int, ...], tuple[int, ...]] | None
    is_pooled: bool
    # The ranks holding the group's rows, each a `row_block` of every table.
    ranks: range
    # For a group of MPZCH tables, each feature's bucket count.
    mpzch_buckets: tuple[int, ...] | None = None

    @classmethod
    def from_tables(
        cls,
        group: LocalTBEGroup,
        rows: Sequence[int],
        ranks: range,
        device: torch.device,
        *,
        dedup: bool,
    ) -> _CompiledGroup:
        tables = group.feature_table_map
        pooled = group.pooling_mode != "none"
        hashes = None
        if dedup and not pooled:
            # Shared features use the same table base and end feature offset.
            bases = tuple(accumulate(rows, initial=0))
            counts = Counter(tables)
            ends = tuple(accumulate(counts[i] for i in range(len(rows))))
            hashes = (
                (*(bases[i] for i in tables), bases[-1]),
                (0, *(ends[i] for i in tables)),
            )
        return cls(
            tuple(rows[i] for i in tables),
            device,
            hashes,
            pooled,
            ranks,
            group.mpzch_buckets,
        )


def _inline_route(
    gm: fx.GraphModule,
    entry: fx.Node,
    route: Callable[..., object],
    inputs: Sequence[fx.Node],
) -> tuple[Any, ...]:
    (output, start_boundary, continue_boundary), route_nodes = _inline_before(
        gm, entry, route, inputs
    )
    start = _dependency_closure(start_boundary, route_nodes)
    preprocess = _dependency_closure(inputs, set(gm.graph.nodes) - route_nodes)
    mark_pipeline_region(
        {n for n in preprocess if n.op not in ("placeholder", "get_attr")},
        PipelineRegion.PREPROCESS,
    )
    mark_pipeline_region(start, PipelineRegion.ROUTE_START)
    mark_pipeline_region(
        _dependency_closure(continue_boundary, route_nodes) - start,
        PipelineRegion.ROUTE_CONTINUE,
    )
    return output


class TBEGroupRouter:
    """Route forward and backward in joint-graph execution order."""

    def __init__(
        self,
        mesh: DeviceMesh,
        process_group: ProcessGroup | None,
        segments_per_feature: int,
        local_size: int | None,
    ) -> None:
        self.world_size = mesh.size()
        if process_group is not None and process_group.size() != self.world_size:
            raise ValueError(
                "TBE process group size must match the embedding device mesh size."
            )
        self.group_name = funcol._resolve_group_name(
            process_group if process_group is not None else (mesh, 0)
        )
        self.node_groups = (
            None
            if local_size is None
            else _table_row_wise_group_names(
                mesh, process_group, local_size, self.group_name
            )
        )
        coordinate = mesh.get_coordinate()
        if coordinate is None:
            raise RuntimeError("Current rank is not part of the TBE device mesh.")
        self.rank = coordinate[0]
        self.segments_per_feature = segments_per_feature

    def _stage_group_names(self, local_size: int) -> tuple[str | None, str | None]:
        if local_size == self.world_size:
            return self.group_name, None
        if local_size == 1:
            return None, self.group_name
        assert self.node_groups is not None
        return self.node_groups

    @staticmethod
    def _tbe_forward_io(forward: fx.Node) -> tuple[fx.Node, fx.Node, fx.Node]:
        packed_indices = node_argument(forward, "indices")
        packed_offsets = node_argument(forward, "offsets")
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
        return (
            cast(fx.Node, packed_indices),
            cast(fx.Node, packed_offsets),
            forward_output,
        )

    @staticmethod
    def _grad_output(backward: fx.Node) -> fx.Node:
        return cast(fx.Node, node_argument(backward, "grad_output"))

    def route_group(
        self,
        gm: fx.GraphModule,
        forward: fx.Node,
        backward: fx.Node,
        group: _CompiledGroup,
        group_index: int,
    ) -> None:
        if group.is_pooled:
            self._route_pooled_group(gm, forward, backward, group)
        else:
            self._route_unpooled_group(gm, forward, backward, group, group_index)

    @staticmethod
    def _unpooled_inputs(
        gm: fx.GraphModule,
        forward: fx.Node,
        packed_indices: fx.Node,
        group: _CompiledGroup,
        group_index: int,
    ) -> list[fx.Node]:
        if packed_indices.target != torch.ops.aten.cat.default:
            raise RuntimeError("Expected LocalTBEGroup to pack indices with aten.cat.")
        raw_features = cast(Sequence[fx.Node], packed_indices.args[0])
        if len(raw_features) != len(group.num_embeddings):
            raise RuntimeError(
                "TBE packed feature count does not match transform metadata."
            )
        route_input_nodes = list(raw_features)
        if group.dedup is not None:
            for suffix, sizes in zip(("cumsum", "offset"), group.dedup, strict=True):
                # Citrine C3: materialize static metadata on its runtime device.
                tensor = torch.tensor(sizes, dtype=torch.int64, device=group.device)
                name = f"_recir_dedup_hash_size_{suffix}_{group_index}"
                gm.register_buffer(name, tensor, persistent=False)
                with gm.graph.inserting_before(forward):
                    node = gm.graph.get_attr(name)
                node.meta["val"] = tensor
                route_input_nodes.append(node)
        return route_input_nodes

    def _route_unpooled_group(
        self,
        gm: fx.GraphModule,
        forward: fx.Node,
        backward: fx.Node,
        group: _CompiledGroup,
        group_index: int,
    ) -> None:
        packed_indices, _, forward_output = self._tbe_forward_io(forward)
        route_input_nodes = self._unpooled_inputs(
            gm, forward, packed_indices, group, group_index
        )
        output = _inline_route(
            gm,
            forward,
            partial(
                route_row_wise_indices_grouped,
                num_embeddings=group.num_embeddings,
                group_name=self.group_name,
                world_size=self.world_size,
                segments_per_feature=self.segments_per_feature,
            ),
            route_input_nodes,
        )
        (
            received_indices,
            offsets,
            bucketize_permute,
            unbucketize_permute,
            receive_recat,
            received_lengths,
            feature_major_lengths,
            cpu_splits,
            *reverse,
        ) = output

        self._replace_forward_inputs(forward, received_indices, offsets)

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
        returned_output, lookup_nodes = _inline_before(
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
        if reverse:
            (reverse_indices,) = reverse
            with gm.graph.inserting_before(split_node):
                returned_output = gm.graph.call_function(
                    torch.ops.aten.index_select.default,
                    args=(returned_output, 0, reverse_indices),
                )
            _refresh_value(returned_output)
            lookup_nodes.add(returned_output)
        # Keep the original per-feature sizes and their symbolic metadata.
        split_node.replace_input_with(forward_output, returned_output)
        lookup_nodes.update((forward, split_node))
        mark_pipeline_region(lookup_nodes, PipelineRegion.EMBEDDING_LOOKUP)

        packed_grad, _ = _inline_before(
            gm,
            backward,
            partial(
                route_row_wise_gradients_grouped,
                group_name=self.group_name,
                world_size=self.world_size,
            ),
            (
                self._grad_output(backward),
                bucketize_permute,
                receive_recat,
                received_lengths,
                cpu_splits,
                *reverse,
            ),
        )
        set_node_argument(backward, "grad_output", packed_grad)

    def _route_pooled_group(
        self,
        gm: fx.GraphModule,
        forward: fx.Node,
        backward: fx.Node,
        group: _CompiledGroup,
    ) -> None:
        """Route a pooled group at its own lookup, the same way on every rank:
        a rank that holds none of the group's rows looks up, on its placeholder
        tables, the zero bags it receives. A group of MPZCH tables routes its
        raw IDs ahead of its remap instead, so that each rank remaps the IDs of
        its own buckets."""
        packed_indices, packed_offsets, forward_output = self._tbe_forward_io(forward)
        packed_weights = node_argument(forward, "per_sample_weights")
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
                cast(fx.Node, node_argument(packed_indices, "raw_indices")),
            )
        source_lengths, _ = _inline_before(
            gm, entry_node, _lengths_from_offsets, (packed_offsets,)
        )
        # The unpooled dedup path reconstructs one output row per original ID.
        # Pooled routing must preserve per-bag membership instead, so it routes
        # every ID until a bag-aware reverse mapping is available.
        route_inputs = [route_ids, source_lengths]
        if isinstance(packed_weights, fx.Node):
            route_inputs.append(packed_weights)
        output = _inline_route(
            gm,
            entry_node,
            partial(
                route_row_block_pooled_indices,
                num_embeddings=group.num_embeddings,
                ranks=group.ranks,
                group_name=self.group_name,
                world_size=self.world_size,
                buckets=group.mpzch_buckets,
            ),
            route_inputs,
        )
        (
            received_indices,
            local_offsets,
            received_bags,
            feature_ids_received,
            *received_weights,
        ) = output
        if entry_node is not forward:
            self._remap_received_ids(
                gm, entry_node, received_indices, feature_ids_received
            )
            received_indices = entry_node
        self._replace_forward_inputs(
            forward,
            received_indices,
            local_offsets,
            *received_weights,
        )
        lookup_nodes = self._return_pooled_group_output(
            gm, forward_output, source_lengths, received_bags, group
        )
        # MPZCH remaps mutate state and reset evicted rows, so leave their
        # lookup nodes unassigned to stay in the final compute stage after the
        # previous batch's update rather than entering semi-sync's earlier
        # read-only lookup stage.
        if entry_node is forward:
            lookup_nodes.add(forward)
            mark_pipeline_region(lookup_nodes, PipelineRegion.EMBEDDING_LOOKUP)
        self._route_pooled_group_backward(
            gm,
            backward,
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
    ) -> None:
        """Remap only the IDs routed to this rank, after its previous update."""
        counts, _ = _inline_before(
            gm,
            remap,
            _received_feature_counts,
            (received_indices, feature_ids_received),
        )
        set_node_argument(remap, "raw_indices", received_indices)
        set_node_argument(remap, "feature_id_counts", list(counts))
        _refresh_value(remap)

    def _return_pooled_group_output(
        self,
        gm: fx.GraphModule,
        forward_output: fx.Node,
        source_lengths: fx.Node,
        received_bags: fx.Node,
        group: _CompiledGroup,
    ) -> set[fx.Node]:
        intra_group_name, cross_group_name = self._stage_group_names(len(group.ranks))
        first_output_user = min(forward_output.users)
        returned_output, new_nodes = _inline_before(
            gm,
            first_output_user,
            partial(
                return_row_block_pooled_embeddings,
                feature_count=len(group.num_embeddings),
                ranks=group.ranks,
                intra_group_name=intra_group_name,
                cross_group_name=cross_group_name,
                world_size=self.world_size,
                rank=self.rank,
            ),
            (forward_output, source_lengths, received_bags),
        )
        for user in tuple(forward_output.users):
            if user not in new_nodes:
                user.replace_input_with(forward_output, returned_output)
        return new_nodes

    @staticmethod
    def _replace_forward_inputs(
        forward: fx.Node,
        new_indices: fx.Node,
        new_offsets: fx.Node,
        new_weights: fx.Node | None = None,
    ) -> None:
        set_node_argument(forward, "indices", new_indices)
        set_node_argument(forward, "offsets", new_offsets)
        if new_weights is not None:
            set_node_argument(forward, "per_sample_weights", new_weights)
        _refresh_value(forward)

    def _route_pooled_group_backward(
        self,
        gm: fx.GraphModule,
        backward: fx.Node,
        forward_output: fx.Node,
        received_bags: fx.Node,
        group: _CompiledGroup,
    ) -> None:
        grad_output = self._grad_output(backward)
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
                rank=self.rank,
            ),
            (grad_output, forward_output, received_bags),
        )
        set_node_argument(backward, "grad_output", routed_grad)
