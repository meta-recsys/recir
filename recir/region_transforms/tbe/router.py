# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Joint-graph FX routing injection for compiled TBE groups."""

from __future__ import annotations

import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import cast

import torch
import torch.fx as fx
from recir.pipeline import mark_pipeline_region
from recir.pipeline_strategies import PipelineRegion
from recir.region_transforms.tbe.collectives import (
    _lengths_from_offsets,
    _received_feature_counts,
    return_row_block_pooled_embeddings,
    return_row_wise_embeddings_grouped,
    route_row_block_pooled_gradients,
    route_row_block_pooled_indices,
    route_row_wise_gradients_grouped,
    route_row_wise_indices_grouped,
)
from recir.region_transforms.tbe.graph_rewrites import (
    _CompiledGroup,
    _inline_before,
    _refresh_value,
)
from recir.utils.graph import node_argument, set_node_argument


def _dependency_closure(
    outputs: Sequence[fx.Node], candidates: set[fx.Node]
) -> set[fx.Node]:
    """Return the transitive input closure of ``outputs`` within ``candidates``."""
    closure: set[fx.Node] = set()
    pending = list(outputs)
    while pending:
        node = pending.pop()
        if node in closure or node not in candidates:
            continue
        closure.add(node)
        pending.extend(node.all_input_nodes)
    return closure


@dataclass(frozen=True)
class TBEGroupRouter:
    """Rewrites compiled ``recir::tbe_forward`` / ``tbe_backward_update`` nodes
    in a multi-rank joint graph to route indices, weights, embeddings, and
    gradients around each rank-local TBE group."""

    world_size: int
    rank: int
    group_name: str
    segments_per_feature: int
    use_index_dedup: bool
    stage_group_names: Callable[[int], tuple[str | None, str | None]]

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
                and node_argument(node, "handle") == node_argument(forward, "handle")
            ),
            None,
        )
        if backward is None:
            raise RuntimeError("Could not find fused TBE backward for forward group.")
        grad_output = node_argument(backward, "grad_output")
        if not isinstance(grad_output, fx.Node):
            raise RuntimeError("TBE backward gradient must be an FX node.")
        return backward, grad_output

    def route_group(
        self,
        gm: fx.GraphModule,
        forward: fx.Node,
        group: _CompiledGroup,
        group_index: int,
        forward_only: bool,
    ) -> None:
        """Route ``group``'s lookup ``forward`` and, unless ``forward_only``,
        its gradients."""
        if group.is_pooled:
            self._route_pooled_group(gm, forward, group, forward_only)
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
        dedup = self.use_index_dedup and not group.already_deduped
        route_input_nodes = feature_nodes
        if dedup:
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
                use_index_dedup=dedup,
                segments_per_feature=self.segments_per_feature,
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
        if dedup:
            with gm.graph.inserting_before(split_node):
                returned_output = gm.graph.call_function(
                    torch.ops.aten.index_select.default,
                    args=(returned_output, 0, reverse_indices),
                )
            lookup_nodes.add(returned_output)
        split_node.args = (returned_output, original_lengths)
        lookup_nodes.add(split_node)
        mark_pipeline_region(lookup_nodes, PipelineRegion.EMBEDDING_LOOKUP)
        if forward_only:
            return
        self._route_group_backward(
            gm,
            forward,
            group,
            bucketize_permute,
            reverse_indices if dedup else None,
            receive_recat,
            received_lengths,
            cpu_splits,
        )

    def _route_pooled_group(
        self,
        gm: fx.GraphModule,
        forward: fx.Node,
        group: _CompiledGroup,
        forward_only: bool,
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
            # Both ops take the raw IDs and each feature's count of them.
            if packed_indices.target not in (
                torch.ops.recir.mpzch_prepare_lookup.default,
                torch.ops.recir.mpzch_lookup_group.default,
            ):
                raise RuntimeError("Expected an MPZCH group to look up remapped rows.")
            entry_node, route_ids = (
                packed_indices,
                cast(fx.Node, node_argument(packed_indices, "raw_indices")),
            )
        source_lengths = node_argument(forward, "lengths")
        if not isinstance(source_lengths, fx.Node):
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
        # Training MPZCH remaps mutate state and reset evicted rows, so leave
        # their lookup nodes unassigned to stay in the final compute stage after
        # the previous batch's update rather than entering semi-sync's earlier
        # read-only lookup stage. Read-only eval lookups (`mpzch_lookup_group`)
        # mutate no state and can join EMBEDDING_LOOKUP.
        if entry_node.target is not torch.ops.recir.mpzch_prepare_lookup.default:
            mark_pipeline_region(lookup_nodes, PipelineRegion.EMBEDDING_LOOKUP)
        if forward_only:
            return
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
        set_node_argument(remap, "raw_indices", received_indices)
        set_node_argument(remap, "feature_id_counts", list(counts))
        if node_argument(remap, "feature_lengths") is not None:
            set_node_argument(remap, "feature_lengths", None)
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
        intra_group_name, cross_group_name = self.stage_group_names(len(group.ranks))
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
                rank=self.rank,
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
        set_node_argument(forward, "indices", new_indices)
        set_node_argument(forward, "offsets", new_offsets)
        if node_argument(forward, "lengths") is not None:
            set_node_argument(forward, "lengths", None)
        if new_weights is not None:
            set_node_argument(forward, "per_sample_weights", new_weights)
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
        intra_group_name, cross_group_name = self.stage_group_names(len(group.ranks))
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

    def _route_group_backward(
        self,
        gm: fx.GraphModule,
        forward: fx.Node,
        group: _CompiledGroup,
        bucketize_permute: fx.Node,
        reverse_indices: fx.Node | None,
        receive_recat: fx.Node,
        received_lengths: fx.Node,
        cpu_splits: fx.Node,
    ) -> None:
        backward, grad_output = self._tbe_backward_and_gradient(gm, forward)
        inputs: tuple[fx.Node, ...] = (
            grad_output,
            bucketize_permute,
            receive_recat,
            received_lengths,
            cpu_splits,
        )
        if reverse_indices is not None:
            inputs = (*inputs, reverse_indices)
        packed_grad, _ = _inline_before(
            gm,
            backward,
            partial(
                route_row_wise_gradients_grouped,
                group_name=self.group_name,
                world_size=self.world_size,
            ),
            inputs,
        )
        set_node_argument(backward, "grad_output", packed_grad)
