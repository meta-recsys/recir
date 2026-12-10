# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Rank-local FBGEMM TBE ownership for ReCIR sparse embedding groups.

This module deliberately contains no distributed communication. Callers route
indices to the owning rank before invoking :class:`LocalTBEGroup` and route the
returned embeddings back afterward. This keeps communication in the ReCIR FX
graph while delegating local lookup, backward accumulation, and optimizer
update to FBGEMM TBE.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from fbgemm_gpu.split_embedding_configs import EmbOptimType, SparseType
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    SplitTableBatchedEmbeddingBagsCodegen,
)
from fbgemm_gpu.tbe.cache.cache_config import CacheAlgorithm
from fbgemm_gpu.tbe.config.embedding_config import (
    ComputeDevice,
    EmbeddingLocation,
    PoolingMode,
)
from recir.embedding.tbe.ops import (
    mpzch_lookup_group,
    mpzch_prepare_lookup,
    register_tbe_group,
    TBEFunction,
)

# Maps a table's raw IDs to its local rows given its MPZCH identities and TTL
# metadata, which it updates in place. Returns the rows and the local rows whose
# IDs it evicted. Without metadata, it maps them read-only and evicts nothing.
MPZCHRemap = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor | None],
    tuple[torch.Tensor, torch.Tensor | None],
]


@dataclass(frozen=True)
class LocalTBETable:
    """Static description of one rank-local table owned by a TBE group.

    ``init_fn`` initializes rows in place, as TorchRec's
    ``EmbeddingBagConfig.init_fn`` does, and may return them; only tables whose
    rows get reset need it. An MPZCH table also has ``remap`` and its MPZCH
    bucket count, ``buckets``.
    """

    name: str
    local_rows: int
    embedding_dim: int
    location: str = "HBM"
    init_fn: Callable[[torch.Tensor], torch.Tensor | None] | None = None
    remap: MPZCHRemap | None = None
    buckets: int | None = None


def _length_tensor(indices: torch.Tensor) -> torch.Tensor:
    return torch.scalar_tensor(
        indices.shape[0],
        dtype=torch.int64,
        device=indices.device,
    )


def balanced_segment_lengths(lengths: torch.Tensor, segments: int) -> torch.Tensor:
    """Split each of the 1-D ``lengths`` into ``segments`` balanced work items:
    a ``[len(lengths), segments]`` tensor of item lengths."""
    if lengths.dim() != 1:
        raise ValueError(
            f"balanced_segment_lengths requires 1-D lengths, got {lengths.dim()}-D."
        )
    if segments <= 0:
        raise ValueError(f"segments must be positive, got {segments}.")
    segment_boundaries = torch.arange(
        segments + 1,
        dtype=torch.int64,
        device=lengths.device,
    )
    boundaries = torch.div(
        lengths[:, None] * segment_boundaries,
        segments,
        rounding_mode="floor",
    )
    return boundaries[:, 1:] - boundaries[:, :-1]


def nobag_tbe_offsets(
    feature_lengths: torch.Tensor,
    segments_per_feature: int,
) -> torch.Tensor:
    """Split each feature's flat IDs into balanced no-bag TBE work items."""
    segment_lengths = balanced_segment_lengths(feature_lengths, segments_per_feature)
    return torch.cat(
        (feature_lengths.new_zeros((1,)), segment_lengths.reshape(-1))
    ).cumsum(dim=0)


def _embedding_location(location: str, device: torch.device) -> EmbeddingLocation:
    if device.type == "cpu":
        if location != "HBM":
            raise ValueError(
                f"CPU TBE only supports host storage; got location={location!r}."
            )
        return EmbeddingLocation.HOST
    if device.type != "cuda":
        raise ValueError(f"LocalTBEGroup only supports CPU or CUDA, got {device}.")
    locations = {
        "HBM": EmbeddingLocation.DEVICE,
        "UVM": EmbeddingLocation.MANAGED,
        "UVM_CACHING": EmbeddingLocation.MANAGED_CACHING,
    }
    try:
        return locations[location]
    except KeyError as error:
        raise ValueError(
            f"Unsupported TBE embedding location: {location!r}."
        ) from error


def _pooling_mode(pooling_mode: str) -> PoolingMode:
    if pooling_mode == "none":
        return PoolingMode.NONE
    if pooling_mode == "sum":
        return PoolingMode.SUM
    if pooling_mode == "mean":
        return PoolingMode.MEAN
    raise ValueError(
        "LocalTBEGroup pooling_mode must be 'none', 'sum', or 'mean', "
        f"got {pooling_mode!r}."
    )


def _validate_group(
    tables: Sequence[LocalTBETable],
    feature_table_map: Sequence[int],
    segments_per_feature: int,
) -> int:
    if segments_per_feature <= 0:
        raise ValueError("TBE segments per feature must be positive.")
    if not tables:
        raise ValueError("LocalTBEGroup requires at least one table.")
    if not feature_table_map:
        raise ValueError("LocalTBEGroup requires at least one feature.")
    if any(index < 0 or index >= len(tables) for index in feature_table_map):
        raise ValueError("feature_table_map contains an index outside the table list.")
    embedding_dims = {table.embedding_dim for table in tables}
    if len(embedding_dims) != 1:
        raise ValueError("Tables in one LocalTBEGroup must have the same dimension.")
    for table in tables:
        if table.local_rows <= 0:
            raise ValueError(f"Table {table.name!r} must have at least one local row.")
        if table.embedding_dim <= 0 or table.embedding_dim % 4 != 0:
            raise ValueError(
                f"Table {table.name!r} embedding_dim must be a positive "
                f"multiple of 4, got {table.embedding_dim}."
            )
    return next(iter(embedding_dims))


def _mpzch_remaps(
    tables: Sequence[LocalTBETable],
    feature_table_map: Sequence[int],
    pooling_mode: str,
) -> tuple[MPZCHRemap, ...]:
    """Each table's remap, if the group's tables are MPZCH tables; raises
    unless they all are or none is."""
    remaps = tuple(table.remap for table in tables if table.remap is not None)
    if not remaps:
        return ()
    if len(remaps) != len(tables) or any(
        table.init_fn is None or table.buckets is None for table in tables
    ):
        raise ValueError(
            "A group of MPZCH tables holds only MPZCH tables, each with an init_fn "
            "and a bucket count."
        )
    if pooling_mode == "none" or tuple(feature_table_map) != tuple(range(len(tables))):
        raise ValueError(
            "A group of MPZCH tables pools one feature per table, in table order."
        )
    return remaps


def _pack_weights(
    feature_indices: Sequence[torch.Tensor],
    weights: Sequence[torch.Tensor] | None,
) -> torch.Tensor | None:
    """Each feature's per-ID ``weights``, packed as its IDs are."""
    if weights is None:
        return None
    if len(weights) != len(feature_indices) or any(
        feature_weights.shape != ids.shape
        for feature_weights, ids in zip(weights, feature_indices)
    ):
        raise ValueError("Weighted local TBE needs one weight per ID of each feature.")
    return torch.cat(tuple(weights))


DEFAULT_CACHE_LOAD_FACTOR: float = 0.2
DEFAULT_CACHE_ALGORITHM: str = "LRU"


def _cache_algorithm(algorithm: CacheAlgorithm | str | None) -> CacheAlgorithm:
    """``algorithm``, by value or name; None is FBGEMM's default, LRU."""
    if algorithm is None:
        return CacheAlgorithm[DEFAULT_CACHE_ALGORITHM]
    if isinstance(algorithm, str):
        return CacheAlgorithm[algorithm]
    return algorithm


def _validate_pooled_offset_spans(
    feature_indices: Sequence[torch.Tensor],
    feature_offsets: Sequence[torch.Tensor],
) -> None:
    for offsets in feature_offsets:
        torch._check(
            offsets.shape[0] > 0,
            lambda: "Pooled local TBE offsets must contain an initial boundary.",
        )
    spans = torch.stack(
        tuple(
            (offsets[0] == 0) & (offsets[-1] == indices.shape[0])
            for indices, offsets in zip(feature_indices, feature_offsets)
        )
    )
    torch._assert_async(
        spans.all(),
        "Pooled local TBE offsets must start at zero and consume every feature ID.",
    )


class LocalTBEGroup(torch.nn.Module):
    """A grouped TBE containing rank-local table shards.

    The main interface accepts one routed ID tensor per feature. Unpooled groups
    return one embedding per ID. SUM groups also accept one offsets tensor per
    feature and return one embedding per bag, and may take one FP32 weight per
    ID. ``forward_flat`` exposes TBE's native packed ``indices`` and ``offsets``
    interface for lower-level callers. ``segments_per_feature`` controls only
    unpooled no-bag work subdivision.

    The module owns embedding weights and RowWiseAdagrad state. Its backward
    updates touched rows inside FBGEMM; callers must not put these weights in a
    separate ``torch.optim.Optimizer``. ``cache_load_factor`` and
    ``cache_algorithm``, a ``CacheAlgorithm`` or its name, set up the cache of
    its ``UVM_CACHING`` tables; None keeps FBGEMM's defaults, 0.2 and LRU.
    ``use_experimental_tbe`` selects FBGEMM's TBE v2 forward kernel on CUDA.

    A pooled group of MPZCH tables, each looked up by one feature in table
    order, takes raw IDs and remaps them to rows before its lookup.
    """

    def __init__(
        self,
        tables: Sequence[LocalTBETable],
        feature_table_map: Sequence[int],
        *,
        device: torch.device,
        weight_dtype: torch.dtype,
        output_dtype: torch.dtype | None = None,
        learning_rate: float,
        learning_rate_tensor: torch.Tensor | None = None,
        eps: float,
        stochastic_rounding: bool = True,
        segments_per_feature: int = 1,
        pooling_mode: str = "none",
        cache_load_factor: float | None = None,
        cache_algorithm: CacheAlgorithm | str | None = None,
        use_experimental_tbe: bool = False,
    ) -> None:
        super().__init__()
        resolved_pooling_mode = _pooling_mode(pooling_mode)
        if pooling_mode != "none" and segments_per_feature != 1:
            raise ValueError(
                "TBE segments_per_feature only applies to unpooled groups."
            )
        embedding_dim = _validate_group(
            tables,
            feature_table_map,
            segments_per_feature,
        )

        compute_device = (
            ComputeDevice.CPU if device.type == "cpu" else ComputeDevice.CUDA
        )
        resolved_output_dtype = output_dtype or weight_dtype
        self.embedding_dim: int = embedding_dim
        self.output_dtype: torch.dtype = resolved_output_dtype
        self.table_names: tuple[str, ...] = tuple(table.name for table in tables)
        self.feature_table_map: tuple[int, ...] = tuple(feature_table_map)
        # For each table that resets rows: its init_fn, and
        # `reset_embedding_weight_momentum`'s logical table, which FBGEMM
        # counts by feature, and buffer IDs.
        self._row_resets: dict[
            int,
            tuple[
                Callable[[torch.Tensor], torch.Tensor | None],
                torch.Tensor,
                torch.Tensor,
            ],
        ] = {
            index: (
                table.init_fn,
                torch.tensor(
                    [self.feature_table_map.index(index)],
                    dtype=torch.int32,
                    device=device,
                ),
                torch.tensor([0], dtype=torch.int32, device=device),
            )
            for index, table in enumerate(tables)
            if table.init_fn is not None
        }
        self._mpzch_remaps: tuple[MPZCHRemap, ...] = _mpzch_remaps(
            tables, self.feature_table_map, pooling_mode
        )
        # Each feature's MPZCH bucket count, by which routing sends its raw IDs
        # to the owners of their rows.
        self.mpzch_buckets: tuple[int, ...] | None = (
            tuple(
                buckets
                for table in self.feature_table_map
                if (buckets := tables[table].buckets) is not None
            )
            if self._mpzch_remaps
            else None
        )
        self.segments_per_feature: int = segments_per_feature
        self.pooling_mode: str = pooling_mode
        self.tbe: SplitTableBatchedEmbeddingBagsCodegen = (
            SplitTableBatchedEmbeddingBagsCodegen(
                embedding_specs=[
                    (
                        table.local_rows,
                        table.embedding_dim,
                        _embedding_location(table.location, device),
                        compute_device,
                    )
                    for table in tables
                ],
                feature_table_map=list(feature_table_map),
                pooling_mode=resolved_pooling_mode,
                weights_precision=SparseType.from_dtype(weight_dtype),
                output_dtype=SparseType.from_dtype(resolved_output_dtype),
                optimizer=EmbOptimType.EXACT_ROWWISE_ADAGRAD,
                learning_rate=learning_rate,
                eps=eps,
                stochastic_rounding=stochastic_rounding,
                cache_load_factor=(
                    DEFAULT_CACHE_LOAD_FACTOR
                    if cache_load_factor is None
                    else cache_load_factor
                ),
                cache_algorithm=_cache_algorithm(cache_algorithm),
                device=device,
                table_names=list(self.table_names),
                use_experimental_tbe=use_experimental_tbe,
            )
        )
        if learning_rate_tensor is not None:
            if learning_rate_tensor.device.type != "cpu":
                raise ValueError("TBE learning-rate tensor must be on CPU.")
            if learning_rate_tensor.dtype != torch.float32:
                raise ValueError("TBE learning-rate tensor must use torch.float32.")
            if learning_rate_tensor.dim() != 0:
                raise ValueError("TBE learning-rate tensor must be zero-dimensional.")
        runtime_learning_rate = (
            self.tbe.learning_rate_tensor
            if learning_rate_tensor is None
            else learning_rate_tensor
        )
        self.register_buffer(
            "_recir_learning_rate",
            runtime_learning_rate,
            persistent=False,
        )
        self.tbe.learning_rate_tensor = runtime_learning_rate
        self.register_buffer(
            "_recir_state_token",
            torch.zeros((), dtype=torch.int64, device=device),
            persistent=False,
        )
        self._recir_tbe_state_names: tuple[str, ...] = tuple(
            name for name, _ in self.tbe.named_parameters()
        ) + tuple(name for name, _ in self.tbe.named_buffers())
        self._recir_handle: int = register_tbe_group(self)
        self._cache_dirty: bool = False
        self._register_cache_state_dict_hooks()

    def _caches_rows(self) -> bool:
        return bool(self.tbe.get_buffer("lxu_cache_weights").numel())

    def _register_cache_state_dict_hooks(self) -> None:
        """Keep the group's UVM cache consistent even when ``state_dict`` or
        ``load_state_dict`` visits this group before or after table parameters."""
        reset_after_load: list[bool] = [False]

        def _flush(_module: torch.nn.Module, *_: object) -> None:
            if self._caches_rows():
                self.flush_cache()

        def _track_cache_load(
            _module: torch.nn.Module,
            state_dict: dict[str, object],
            prefix: str,
            *_: object,
        ) -> None:
            if not self._caches_rows():
                reset_after_load[0] = False
                return
            loaded_cache = False
            for buf_name, current in self.tbe.named_buffers():
                if not buf_name.startswith("lxu_cache_"):
                    continue
                key = f"{prefix}tbe.{buf_name}"
                if key not in state_dict:
                    continue
                loaded_cache = True
                incoming = state_dict[key]
                if (
                    isinstance(incoming, torch.Tensor)
                    and incoming.shape != current.shape
                ):
                    state_dict[key] = current
            reset_after_load[0] = loaded_cache

        def _reset_loaded_cache(
            _module: torch.nn.Module, _incompatible: object
        ) -> None:
            if reset_after_load[0]:
                reset_after_load[0] = False
                self.reset_cache_states()

        self.register_state_dict_pre_hook(_flush)
        self.register_load_state_dict_pre_hook(_track_cache_load)
        self.register_load_state_dict_post_hook(_reset_loaded_cache)

    def _pack_pooled_inputs(
        self,
        feature_indices: Sequence[torch.Tensor],
        feature_offsets: Sequence[torch.Tensor] | None,
        weights: Sequence[torch.Tensor] | None,
        packed_lengths: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if packed_lengths is not None:
            if feature_offsets is not None:
                raise ValueError(
                    "Pooled local TBE accepts either feature_offsets or packed_lengths, "
                    "not both."
                )
            if len(feature_indices) != 1 or feature_indices[0].dim() != 1:
                raise ValueError(
                    "Packed KJT local TBE expects a single 1-D values tensor."
                )
            if packed_lengths.dim() != 1:
                raise ValueError("Packed KJT lengths must be one-dimensional.")
            num_features = len(self.feature_table_map)
            torch._check(
                packed_lengths.shape[0] % num_features == 0,
                lambda: (
                    f"Packed KJT lengths must be divisible by feature count {num_features}."
                ),
            )
            flat_indices = feature_indices[0]
            flat_weights: torch.Tensor | None = None
            if weights is not None:
                if len(weights) != 1 or weights[0].dim() != 1:
                    raise ValueError(
                        "Packed KJT local TBE expects a single 1-D weights tensor."
                    )
                flat_weights = weights[0]
                if flat_weights.shape != flat_indices.shape:
                    raise ValueError(
                        "Packed KJT local TBE weights must match values shape."
                    )
            packed_offsets = torch.cat(
                (packed_lengths.new_zeros((1,)), packed_lengths)
            ).cumsum(dim=0)
            return flat_indices, packed_offsets, packed_lengths, flat_weights

        if feature_offsets is None:
            raise ValueError("Pooled local TBE requires per-feature offsets.")
        if len(feature_offsets) != len(feature_indices):
            raise ValueError(
                f"Expected {len(feature_indices)} feature offsets tensors, "
                f"got {len(feature_offsets)}."
            )
        if any(offsets.dim() != 1 for offsets in feature_offsets):
            raise ValueError("Local TBE feature offsets must be one-dimensional.")
        bag_count = feature_offsets[0].shape[0]
        if any(offsets.shape[0] != bag_count for offsets in feature_offsets[1:]):
            raise ValueError(
                "Pooled local TBE features must have the same number of bags."
            )
        _validate_pooled_offset_spans(feature_indices, feature_offsets)
        flat_weights = _pack_weights(feature_indices, weights)
        per_feature_lengths = torch.cat(
            tuple(offsets[1:] - offsets[:-1] for offsets in feature_offsets)
        )
        flat_indices = torch.cat(tuple(feature_indices))
        packed_offsets = torch.cat(
            (per_feature_lengths.new_zeros((1,)), per_feature_lengths)
        ).cumsum(dim=0)
        return flat_indices, packed_offsets, per_feature_lengths, flat_weights

    def forward(
        self,
        feature_indices: Sequence[torch.Tensor],
        feature_offsets: Sequence[torch.Tensor] | None = None,
        identities: Sequence[torch.Tensor] | None = None,
        metadata: Sequence[torch.Tensor] | None = None,
        weights: Sequence[torch.Tensor] | None = None,
        return_flat: bool = False,
        packed_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...] | torch.Tensor:
        """Pack per-feature or flat-KJT routed IDs into one grouped local lookup.

        Pooled callers provide either canonical ``include_last_offset=True``
        per-feature ``feature_offsets`` or a single flat KJT
        ``(values,)`` tensor paired with feature-major ``packed_lengths``.
        Weighted SUM callers also provide per-ID ``weights``, which scale the
        lookups and get no gradient.

        A group of MPZCH tables takes raw IDs and each table's MPZCH
        ``identities`` and TTL ``metadata``, which its remap updates. Without
        ``metadata``, it looks the IDs up read-only.
        """
        if packed_lengths is None and len(feature_indices) != len(
            self.feature_table_map
        ):
            raise ValueError(
                f"Expected {len(self.feature_table_map)} feature tensors, "
                f"got {len(feature_indices)}."
            )
        if any(indices.dim() != 1 for indices in feature_indices):
            raise ValueError("Local TBE feature indices must be one-dimensional.")
        if (identities is None) != (not self._mpzch_remaps) or (
            metadata is not None and identities is None
        ):
            raise ValueError(
                "A group takes MPZCH identities, and metadata to remap, if and only "
                "if its tables are MPZCH tables."
            )

        if self.pooling_mode in ("sum", "mean"):
            flat_indices, packed_offsets, lengths, flat_weights = (
                self._pack_pooled_inputs(
                    feature_indices, feature_offsets, weights, packed_lengths
                )
            )
            id_counts = (
                []
                if packed_lengths is not None
                else [indices.shape[0] for indices in feature_indices]
            )
            mpzch_lengths = lengths if packed_lengths is not None else None
            if identities is not None and metadata is not None:
                flat_indices = mpzch_prepare_lookup(
                    self._recir_handle,
                    flat_indices,
                    id_counts,
                    list(identities),
                    list(metadata),
                    self._recir_state_token,
                    self._tbe_state(),
                    mpzch_lengths,
                )
            elif identities is not None:
                flat_indices = mpzch_lookup_group(
                    self._recir_handle,
                    flat_indices,
                    id_counts,
                    list(identities),
                    mpzch_lengths,
                )
            flat_output = self.forward_flat(
                flat_indices, packed_offsets, flat_weights, lengths=lengths
            )
            if return_flat:
                return flat_output
            return tuple(torch.split(flat_output, self.embedding_dim, dim=1))

        if return_flat or packed_lengths is not None:
            raise ValueError(
                "return_flat and packed_lengths are supported for pooled TBE groups only."
            )
        if feature_offsets is not None or weights is not None:
            raise ValueError(
                "Unpooled local TBE does not accept feature offsets or weights."
            )
        feature_lengths = [indices.shape[0] for indices in feature_indices]
        flat_indices = torch.cat(tuple(feature_indices))
        offsets = nobag_tbe_offsets(
            torch.stack(tuple(_length_tensor(x) for x in feature_indices)),
            self.segments_per_feature,
        )
        flat_output = self.forward_flat(flat_indices, offsets)
        return tuple(torch.split(flat_output, feature_lengths, dim=0))

    def forward_flat(
        self,
        indices: torch.Tensor,
        offsets: torch.Tensor,
        per_sample_weights: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run a grouped local lookup with TBE-native flat inputs."""
        if per_sample_weights is not None:
            if self.pooling_mode != "sum" or per_sample_weights.dtype != torch.float32:
                # FBGEMM takes FP32 weights whatever the tables' dtype.
                raise ValueError(
                    "Local TBE per-sample weights must be FP32, with SUM pooling."
                )
            if per_sample_weights.shape != indices.shape:
                raise ValueError("Weighted local TBE needs one weight per ID.")
        return TBEFunction.apply(
            self._recir_handle,
            self._recir_state_token,
            self.tbe.placeholder_autograd_tensor,
            self._tbe_state(),
            self.get_buffer("_recir_learning_rate"),
            indices,
            offsets,
            self.pooling_mode != "none",
            per_sample_weights,
            lengths,
        )

    @torch.no_grad()
    def _remap_mpzch_impl(
        self,
        raw_indices: torch.Tensor,
        feature_id_counts: Sequence[int],
        identities: Sequence[torch.Tensor],
        metadata: Sequence[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """The kernel of ``recir::mpzch_prepare_lookup``, as DMP's MC-EBC runs
        it: remap every table's IDs, then reset every table's evicted rows.
        Without ``metadata``, ``recir::mpzch_lookup_group``'s: remap them
        read-only."""
        # FBGEMM routes an ID to the owner of its unsigned bucket, and MPZCH
        # probes the rows of its signed one: for a negative ID, rows of another
        # rank.
        torch._assert_async((raw_indices >= 0).all(), "MPZCH IDs must be non-negative.")
        rows, evicted = [], []
        for remap, ids, table_identities, table_metadata in zip(
            self._mpzch_remaps,
            torch.split(raw_indices, list(feature_id_counts)),
            identities,
            [None] * len(identities) if metadata is None else metadata,
            strict=True,
        ):
            table_rows, table_evicted = remap(ids, table_identities, table_metadata)
            rows.append(table_rows)
            evicted.append(table_evicted)
        for table_index, table_evicted in enumerate(evicted):
            if table_evicted is not None:
                self._reset_rows_impl(table_index, table_evicted)
        return torch.cat(rows)

    @torch.no_grad()
    def _reset_rows_impl(self, table_index: int, rows: torch.Tensor) -> None:
        """Reset local ``rows`` of table ``table_index`` as TorchRec resets the
        rows MPZCH evicts: zero their weights and Adagrad state, then write
        their table's ``init_fn`` values to the weights' backing storage. A
        ``UVM_CACHING`` table keeps the zeroed copy of a row its cache holds,
        so lookups of that row restart from zero, as in TorchRec."""
        # TorchRec skips the reset when nothing was evicted.
        if rows.numel() == 0:
            return
        init_fn, logical_table_ids, buffer_ids = self._row_resets[table_index]
        n = rows.numel()
        self.tbe.reset_embedding_weight_momentum(
            pruned_indices=rows,
            pruned_indices_offsets=torch.arange(
                0, 2 * n, n, dtype=torch.int64, device=rows.device
            ),
            logical_table_ids=logical_table_ids.to(rows.device),
            buffer_ids=buffer_ids.to(rows.device),
        )
        weight = self.tbe.split_embedding_weights()[table_index]
        reset = weight[rows]
        initialized = init_fn(reset)
        weight[rows] = reset if initialized is None else initialized
        self._cache_dirty = True

    def _tbe_state(self) -> list[torch.Tensor]:
        """The TBE's parameters and buffers, in ``_recir_tbe_state_names``
        order: the graph's ops take them as inputs."""
        state = dict(self.tbe.named_parameters()) | dict(self.tbe.named_buffers())
        return [state[name] for name in self._recir_tbe_state_names]

    def _forward_impl(
        self,
        indices: torch.Tensor,
        offsets: torch.Tensor,
        per_sample_weights: torch.Tensor | None,
    ) -> torch.Tensor:
        self._cache_dirty = True
        return self.tbe(
            indices=indices,
            offsets=offsets,
            per_sample_weights=per_sample_weights,
        )

    def mark_cache_dirty(self) -> None:
        """Record that cached rows may hold updates not yet flushed to storage."""
        self._cache_dirty = True

    def reset_cache_states(self) -> None:
        """Invalidate UVM cache lines without writing cached rows back."""
        if self._caches_rows():
            self.tbe.reset_cache_states()
        self._cache_dirty = False

    def flush_cache(self) -> None:
        """Write cached rows of UVM_CACHING tables back to backing storage once
        per cache-touching operation."""
        if not self._cache_dirty:
            return
        self.tbe.flush()
        self._cache_dirty = False

    @torch.no_grad()
    def load_table_weights(self, weights: Sequence[torch.Tensor]) -> None:
        """Copy existing local table shards into TBE-owned storage."""
        destinations = self.tbe.split_embedding_weights()
        if len(weights) != len(destinations):
            raise ValueError(
                f"Expected {len(destinations)} table weights, got {len(weights)}."
            )
        for name, source, destination in zip(self.table_names, weights, destinations):
            if source.shape != destination.shape:
                raise ValueError(
                    f"Table {name!r} shape mismatch: source={tuple(source.shape)}, "
                    f"TBE={tuple(destination.shape)}."
                )
            destination.copy_(
                source.to(device=destination.device, dtype=destination.dtype)
            )
        self.reset_cache_states()

    def split_embedding_weights(self) -> list[torch.Tensor]:
        """Return per-table views into TBE-owned embedding storage."""
        return self.tbe.split_embedding_weights()

    def split_optimizer_states(self) -> list[list[torch.Tensor]]:
        """Return per-table views into TBE-owned optimizer state."""
        return self.tbe.split_optimizer_states()

    def set_learning_rate(self, learning_rate: float) -> None:
        """Update the learning rate used by subsequent fused backward calls."""
        self.get_buffer("_recir_learning_rate").fill_(learning_rate)


def keep_table_parameter_in_sync(
    owner: torch.nn.Module, name: str, group: LocalTBEGroup
) -> None:
    """Keep the state dict of ``owner.<name>``, a parameter that views the
    storage of one of ``group``'s tables, consistent with the group's cache.
    The hooks run for ``state_dict`` and ``load_state_dict`` on ``owner`` and on
    any module above it.

    A UVM_CACHING group keeps updated rows in its cache until eviction, so
    ``state_dict`` writes them back first. A load whose state dict holds the
    parameter empties the group's cache without writing it back, as TorchRec's
    sharded modules do: DCP loads into the tensors ``state_dict`` returned
    before it calls ``load_state_dict``, and a write-back would undo that load.
    The cache holds the rows of every table in the group, so a raw partial load
    of one table also drops the other tables' cached rows. Call ``state_dict``
    or flush the group first if those rows matter.

    ``load_state_dict(assign=True)`` raises: it would replace the parameter.
    """
    caches_rows = group._caches_rows()

    def flush(_owner: torch.nn.Module, *_: object) -> None:
        group.flush_cache()

    def drop_loaded_rows(
        module: torch.nn.Module,
        state_dict: dict[str, object],
        prefix: str,
        local_metadata: dict[str, object],
        *_: object,
    ) -> None:
        if prefix + name not in state_dict:
            return
        if local_metadata.get("assign_to_params_buffers", False):
            raise RuntimeError(
                f"{type(module).__name__}.{name} views TBE table storage; "
                "load_state_dict(assign=True) would replace it. Load without "
                "assign."
            )
        if caches_rows:
            group.reset_cache_states()

    if caches_rows:
        owner.register_state_dict_pre_hook(flush)
    owner.register_load_state_dict_pre_hook(drop_loaded_rows)
