# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Inference counterpart of :class:`LocalTBEGroup` for publishing a RecIR graph.

A traced training graph calls each TBE group through ``recir::tbe_forward``,
which finds the live training group by Python id and runs FBGEMM's training
TBE. :func:`replace_tbe_forward_with_inference` rewrites those calls into
``call_module`` nodes on :class:`InferenceTBEGroup`, which wraps FBGEMM's
inference TBE (``IntNBitTableBatchedEmbeddingBagsCodegen``, the kernel TorchRec's
quantized ``EmbeddingCollection`` uses) over whole tables, without optimizer state.
"""

from __future__ import annotations

import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from fbgemm_gpu import sparse_ops
from fbgemm_gpu.split_embedding_configs import SparseType
from fbgemm_gpu.split_table_batched_embeddings_ops_inference import (
    IntNBitTableBatchedEmbeddingBagsCodegen,
)
from fbgemm_gpu.tbe.config.embedding_config import EmbeddingLocation
from recir.embedding.tbe.implementation import _pooling_mode
from recir.embedding.tbe.ops import _get_tbe_group
from torch import fx, nn

INFERENCE_TBE_SPECS_META_KEY: str = "recir_inference_tbe_specs"


@dataclass(frozen=True)
class InferenceTBEGroupSpec:
    """What an inference group needs from its training group; table rows come
    from the whole tables it is built with."""

    table_names: tuple[str, ...]
    feature_table_map: tuple[int, ...]
    pooling_mode: str
    embedding_dim: int
    output_dtype: torch.dtype


def _quantize_table(
    table: torch.Tensor, weight_type: SparseType
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Convert a float table to IntNBit's per-table (weights, scale_bias) bytes,
    as TorchRec's ``quantize_state_dict`` does."""
    if weight_type == SparseType.FP32:
        return table.float().contiguous().view(torch.uint8), None
    if weight_type == SparseType.FP16:
        return table.half().contiguous().view(torch.uint8), None
    if weight_type in (SparseType.INT8, SparseType.INT4, SparseType.INT2):
        fused = torch.ops.fbgemm.FloatOrHalfToFusedNBitRowwiseQuantizedSBHalf(
            table.float().contiguous(), weight_type.bit_rate()
        )
        return fused[:, :-4], fused[:, -4:]
    raise ValueError(f"Unsupported inference TBE weight type: {weight_type}.")


_meta_lookup_library: torch.library.Library | None = None


def _meta_lookup(*args: Any, **kwargs: Any) -> torch.Tensor:
    # The weights are meta but the IDs are not; fbgemm's meta function wants
    # every tensor on one device.
    def to_meta(value: Any) -> Any:
        return value.to("meta") if isinstance(value, torch.Tensor) else value

    return sparse_ops.int_nbit_split_embedding_codegen_lookup_function_meta(
        *map(to_meta, args), **{key: to_meta(value) for key, value in kwargs.items()}
    )


def _register_meta_lookup() -> None:
    """Looking up meta weights with real IDs (TGIF's publish-time warmup) needs
    a meta kernel for the inference lookup that accepts mixed devices."""
    global _meta_lookup_library
    if _meta_lookup_library is None:
        _meta_lookup_library = torch.library.Library("fbgemm", "IMPL")
        _meta_lookup_library.impl(
            "int_nbit_split_embedding_codegen_lookup_function", _meta_lookup, "Meta"
        )


def tbe_table_name(table_fqn: str) -> str:
    """The table's name in an inference TBE: TGIF binds a TBE weight
    ``<tbe>.<i>.<table>.weight`` to its published weight by the trailing atoms,
    so the name must be a single atom."""
    return table_fqn.removesuffix(".weight").rpartition(".")[2]


class InferenceTBEGroup(nn.Module):
    """Inference lookup with ``LocalTBEGroup.forward_flat``'s inputs over the
    given table rows, starting at ``row_offsets`` in the whole tables. Meta
    tables give meta weights, for weights published separately."""

    def __init__(
        self,
        spec: InferenceTBEGroupSpec,
        tables: Sequence[torch.Tensor],
        device: torch.device,
        weight_types: Sequence[SparseType] = (),
        row_offsets: Sequence[int] = (),
    ) -> None:
        super().__init__()
        if len(tables) != len(spec.table_names):
            raise ValueError(
                f"Expected {len(spec.table_names)} tables, got {len(tables)}."
            )
        weight_types = weight_types or [SparseType.FP32] * len(tables)
        meta = all(table.is_meta for table in tables)
        self.table_names: tuple[str, ...] = spec.table_names
        self.row_offsets: tuple[int, ...] = tuple(row_offsets) or (0,) * len(tables)
        tbe = IntNBitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[
                (
                    tbe_table_name(name),
                    int(table.shape[0]),
                    spec.embedding_dim,
                    weight_type,
                    EmbeddingLocation.HOST
                    if device.type == "cpu"
                    else EmbeddingLocation.DEVICE,
                )
                for name, table, weight_type in zip(
                    spec.table_names, tables, weight_types
                )
            ],
            feature_table_map=list(spec.feature_table_map),
            pooling_mode=_pooling_mode(spec.pooling_mode),
            device=torch.device("meta") if meta else device,
            output_dtype=SparseType.from_dtype(spec.output_dtype),
            weight_lists=None
            if meta
            else [
                _quantize_table(table.to(device), weight_type)
                for table, weight_type in zip(tables, weight_types)
            ],
        )
        if meta:
            tbe.initialize_weights()
            _register_meta_lookup()
        # The tables come from training; keep the TBE's packed buffers out of
        # state_dict so state-dict copies (populate_dense_tensors) skip them.
        tbe._non_persistent_buffers_set.update(
            name for name, _ in tbe.named_buffers(recurse=False)
        )
        # TGIF reads a TBE's device from the last atom of its module path, as
        # TorchRec's quantized EmbeddingCollection names them: ``tbes.<index>``.
        self.tbes: nn.ModuleDict = nn.ModuleDict({str(device.index or 0): tbe})

    def forward(self, indices: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        lookups: list[torch.Tensor] = []
        for tbe in self.tbes.values():
            lookups.append(tbe(indices=indices, offsets=offsets))
        return lookups[0]


def replace_tbe_forward_with_inference(
    gm: fx.GraphModule, model: nn.Module, model_prefix: str
) -> dict[str, InferenceTBEGroupSpec]:
    """Replace each ``recir::tbe_forward`` in a forward-only graph with a
    ``call_module`` on the TBE group's path in ``model``.

    ``model`` must be the training module the graph was traced from, reachable
    in ``gm`` as ``model_prefix``. The graph calls the group's path with
    :class:`InferenceTBEGroup`'s inputs, so before running it, install the
    groups returned here (path -> spec) at those paths in the module serving
    as ``model_prefix``. Returns the specs, also stored in ``gm.meta``.
    """
    paths = {id(module): name for name, module in model.named_modules()}
    specs: dict[str, InferenceTBEGroupSpec] = {}
    for node in list(gm.graph.nodes):
        if node.op != "call_function" or node.target is not (
            torch.ops.recir.tbe_forward.default
        ):
            continue
        group = _get_tbe_group(node.args[0])
        path = paths.get(id(group))
        if path is None:
            raise RuntimeError("TBE group traced in the graph is not in the model.")
        specs[path] = InferenceTBEGroupSpec(
            table_names=group.table_names,
            feature_table_map=group.feature_table_map,
            pooling_mode=group.pooling_mode,
            embedding_dim=group.embedding_dim,
            output_dtype=group.output_dtype,
        )
        indices, offsets = node.args[5], node.args[6]
        with gm.graph.inserting_before(node):
            lookup = gm.graph.call_module(
                f"{model_prefix}.{path}", args=(indices, offsets)
            )
        for user in list(node.users):
            if user.target is not operator.getitem or user.args[1] not in (0, 1):
                raise RuntimeError(f"Unexpected tbe_forward user {user.format_node()}")
            if user.args[1] == 1 and user.users:
                raise RuntimeError(
                    "Inference graph still reads a TBE backward context."
                )
            if user.args[1] == 0:
                lookup.meta = dict(user.meta)
                user.replace_all_uses_with(lookup)
            gm.graph.erase_node(user)
        gm.graph.erase_node(node)
    gm.meta[INFERENCE_TBE_SPECS_META_KEY] = specs
    return specs


# Typed graph nodes for the steps TorchScript cannot type inline: the
# data-dependent split sizes and the Optional bucketize permutation.
@torch.fx.wrap
def _split_by_shard(
    indices: torch.Tensor, shard_lengths: torch.Tensor
) -> list[torch.Tensor]:
    sizes: list[int] = shard_lengths.sum(dim=1).tolist()
    return list(torch.split(indices, sizes))


@torch.fx.wrap
def _unbucketize(
    embeddings: list[torch.Tensor], unbucketize_permute: torch.Tensor | None
) -> torch.Tensor:
    assert unbucketize_permute is not None
    return torch.cat(embeddings).index_select(0, unbucketize_permute)


class RowWiseInferenceTBEGroup(nn.Module):
    """Row-wise sharded :class:`InferenceTBEGroup`, routed the way TorchRec's
    inference row-wise sharding routes (``InferRwSparseFeaturesDist`` and
    ``InferRwSequenceEmbeddingDist``): block-bucketize the IDs by shard, move each
    shard's IDs to its device, look them up, move the embeddings back, and undo
    the bucketize permutation. Device moves replace training's all-to-alls."""

    def __init__(
        self,
        spec: InferenceTBEGroupSpec,
        tables: Sequence[torch.Tensor],
        devices: Sequence[torch.device],
        output_device: torch.device,
        weight_types: Sequence[SparseType] = (),
    ) -> None:
        super().__init__()
        if spec.pooling_mode != "none":
            raise NotImplementedError(
                "Row-wise inference TBE supports unpooled lookups."
            )
        num_shards = len(devices)
        block_rows = [-(-int(table.shape[0]) // num_shards) for table in tables]
        if any(
            rows * (num_shards - 1) >= table.shape[0]
            for rows, table in zip(block_rows, tables)
        ):
            raise ValueError(f"Every table needs rows on all {num_shards} shards.")
        self.devices: tuple[torch.device, ...] = tuple(devices)
        self.output_device: torch.device = output_device
        self.register_buffer(
            "block_sizes",
            torch.tensor(
                [block_rows[table] for table in spec.feature_table_map],
                dtype=torch.int64,
                device=output_device,
            ),
            persistent=False,
        )
        self.shards: nn.ModuleList = nn.ModuleList(
            InferenceTBEGroup(
                spec,
                [
                    table[shard * rows : (shard + 1) * rows]
                    for table, rows in zip(tables, block_rows)
                ],
                device,
                weight_types,
                [shard * rows for rows in block_rows],
            )
            for shard, device in enumerate(devices)
        )

    def forward(self, indices: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        lengths = offsets[1:] - offsets[:-1]
        (
            bucketized_lengths,
            bucketized_indices,
            _bucketized_weights,
            _bucketized_positions,
            unbucketize_permute,
        ) = torch.ops.fbgemm.block_bucketize_sparse_features(
            lengths,
            indices,
            False,
            True,
            self.block_sizes,
            len(self.devices),
            None,
        )
        shard_lengths = bucketized_lengths.view(len(self.devices), -1)
        shard_indices = _split_by_shard(bucketized_indices, shard_lengths)
        embeddings = []
        for shard, (device, group) in enumerate(zip(self.devices, self.shards)):
            shard_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(
                shard_lengths[shard]
            )
            embeddings.append(
                group(shard_indices[shard].to(device), shard_offsets.to(device)).to(
                    self.output_device
                )
            )
        return _unbucketize(embeddings, unbucketize_permute)


def install_inference_tbe_groups(
    model: nn.Module,
    specs: dict[str, InferenceTBEGroupSpec],
    tables: dict[str, torch.Tensor],
    device: torch.device,
    weight_types: dict[str, SparseType] | None = None,
    shard_devices: Sequence[torch.device] = (),
) -> None:
    """Install an inference group at each spec's path in ``model``, built from
    whole tables keyed by training table FQN, stored as ``weight_types`` (by
    table FQN, default FP32): an :class:`InferenceTBEGroup`, or a
    :class:`RowWiseInferenceTBEGroup` over ``shard_devices`` if given."""
    for path, spec in specs.items():
        missing = [name for name in spec.table_names if name not in tables]
        if missing:
            raise RuntimeError(f"No whole table for {missing} (TBE group {path}).")
        group_tables = [tables[name] for name in spec.table_names]
        group_types = [
            (weight_types or {}).get(name, SparseType.FP32) for name in spec.table_names
        ]
        group: nn.Module = (
            RowWiseInferenceTBEGroup(
                spec, group_tables, shard_devices, device, group_types
            )
            if shard_devices
            else InferenceTBEGroup(spec, group_tables, device, group_types)
        )
        parent_path, _, name = path.rpartition(".")
        parent = model
        for atom in parent_path.split(".") if parent_path else ():
            if not hasattr(parent, atom):
                parent.add_module(atom, nn.ModuleDict())
            parent = getattr(parent, atom)
        parent.add_module(name, group)


class _ShardLookupTracer(fx.Tracer):
    def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
        return isinstance(m, InferenceTBEGroup) or super().is_leaf_module(
            m, module_qualified_name
        )


def inline_row_wise_inference_tbe_groups(gm: fx.GraphModule) -> int:
    """Inline each :class:`RowWiseInferenceTBEGroup` call in ``gm`` into its
    routing nodes (bucketize, device moves, per-shard lookups, unbucketize), the
    way training inlines its routing into the traced graph. Returns the number
    inlined."""
    inlined = 0
    for node in list(gm.graph.nodes):
        if node.op != "call_module":
            continue
        group = gm.get_submodule(node.target)
        if not isinstance(group, RowWiseInferenceTBEGroup):
            continue
        routing = _ShardLookupTracer().trace(group)
        placeholders = [n for n in routing.nodes if n.op == "placeholder"]
        env: dict[fx.Node, fx.Node] = dict(zip(placeholders, node.args))
        result: fx.Node | None = None
        with gm.graph.inserting_before(node):
            for routed in routing.nodes:
                if routed.op == "placeholder":
                    continue
                if routed.op == "output":
                    result = env[routed.args[0]]
                    continue
                copied = gm.graph.node_copy(routed, env.__getitem__)
                if copied.op in ("get_attr", "call_module"):
                    copied.target = f"{node.target}.{routed.target}"
                env[routed] = copied
        if result is None:
            raise RuntimeError(f"TBE shard routing for {node.target} has no output")
        result.meta = {**node.meta, **result.meta}
        node.replace_all_uses_with(result)
        gm.graph.erase_node(node)
        inlined += 1
    gm.graph.eliminate_dead_code()
    gm.recompile()
    return inlined
