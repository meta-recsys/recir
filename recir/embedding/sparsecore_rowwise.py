# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""SparseCore lookup with exact row-wise Adagrad, for the tpu backend.

Each table lives in JAX TPU Embedding (JTE)'s SparseCore layout. Per step:

  forward:  each device looks up its unique ids, spread evenly over its
            SparseCores, and expands the result to every position.
  backward: each device sums its gradients per row into a fixed-size send buffer
            per owner (the slots come from the host), sends them to the rows'
            owners, and a SparseCore kernel applies row-wise Adagrad there.

Ids reach JTE in its sparse (COO) input form: JTE counts every dense entry,
weight 0 included, against max_ids_per_partition, so repeated ids and padding
would let one hot id overflow a partition. A sample with no entry costs nothing.

JTE ids are int32, so a table with more rows is split into contiguous-range
sub-tables; an id is looked up only in its own sub-table.

The tables and the momentum stay in SparseCore layout across steps: every program
donates them and returns them in the layout they arrived in.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import logging
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Collection,
    Deque,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.layout import Format
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from recir.embedding.sparsecore_custom_call import sc_matmul_fwd
from recir.embedding.sparsecore_host_process import HostInputProcess
from recir.embedding.uvm_server import cpu_set, host_rows, WindowConfig, WindowServer
from recir.embedding.uvm_window import (
    bucket,
    device_order,
    install_program,
    to_host_fp16,
)
from recir.lowering import companion as companion_lib
from recir.lowering.xla_lower import _single_device_array_to_numpy_uncached
from recir.ops.pallas.embeddings.activation_unstack import (
    fused_unstack_supported,
    summed_feature_activation,
)
from recir.ops.pallas.embeddings.sorted_segment_sum import (
    sorted_segment_sum,
    sorted_segment_sum_enabled,
)
from recir.ops.pallas.embeddings.sparsecore_rowwise_adagrad import (
    fp16_rounding_key,
    rowwise_adagrad_update,
)
from recir.ops.pallas.embeddings.stack_rows_dma import stack_rows, tile_rows

logger: logging.Logger = logging.getLogger(__name__)

# Leaves room for JTE's padding of every table to a multiple of 8 x #SparseCores.
# RECIR_SPARSECORE_SUB_TABLE_ROWS lowers it, to exercise sub-tables on small tables.
_SUB_TABLE_MAX_ROWS: int = 2**31 - 2**24
# SparseCore's per-tensor HBM limit; JTE stores every table in FP32.
_SPARSECORE_TENSOR_BYTES: int = 16 * 2**30
# libtpu's SparseCore gather is fastest for index counts that are a multiple of
# this: 0.66 ms for 653,312 random f32[256] rows on one v7x core, against 0.94 ms
# for 653,296 (a multiple of 16) and 1.94 ms for 653,304 (of 8 only).
_GATHER_BLOCK: int = 512
# Rows per block of `sorted_segment_sum`.
_SEGMENT_ROWS: int = 512
# Prefetched host inputs kept for lookups, at most.
_MAX_PREFETCHED: int = 32


def _jte() -> Tuple[Any, Any, Any, Any]:
    # jax_tpu_embedding is pip-only (the TPU runtime image), not in Buck third-party.
    # pyrefly: ignore[missing-import]
    from jax_tpu_embedding.sparsecore.lib.nn import (
        embedding as jte_embedding,
        embedding_spec as jte_spec,
        table_stacking as jte_stacking,
    )

    # pyrefly: ignore[missing-import]
    from jax_tpu_embedding.sparsecore.utils import utils as jte_utils

    return jte_embedding, jte_spec, jte_stacking, jte_utils


def _stacked_activations_own_inits(
    jte: Any, csr: Any, ev_w: Any, specs: Dict[str, Any], world: int
) -> Dict[str, jax.Array]:
    """``jte.tpu_sparse_dense_matmul(..., perform_unstacking=False)``, through
    ``sc_matmul_fwd`` with each stack's own zero activation buffer."""
    inputs = csr.sparse_dense_matmul_input
    out = {}
    for name, stacked in jte.get_stacked_table_specs(specs).items():
        table = ev_w[name].table
        row_pointers = inputs.lhs_row_pointers[name]
        batch = stacked.total_sample_count // world
        # Tied to this stack's input, so that XLA cannot merge two stacks' zero
        # buffers into one operand, which the SparseCore would copy.
        zero, _ = jax.lax.optimization_barrier(
            (jnp.zeros((), jnp.float32), row_pointers)
        )
        out[name] = sc_matmul_fwd(
            row_pointers,
            inputs.lhs_embedding_ids[name],
            inputs.lhs_sample_ids[name],
            inputs.lhs_gains[name],
            table,
            device_batch_size=batch,
            max_ids=stacked.max_ids_per_partition,
            max_unique_ids=stacked.max_unique_ids_per_partition,
            activation_init=jnp.broadcast_to(zero, (batch, table.shape[1])),
        )
    return out


def _summable_stacks(
    specs: Dict[str, Any], sub_of: Dict[str, List[str]]
) -> Dict[str, List[str]]:
    """Per table split into sub-tables: its first stack -> all its stacks, if
    every one of them lays out its activations as the first does (the same
    features at the same rows), so that the sum of the stacked activations is
    each feature's sum. Empty if any table's stacks differ."""
    groups: Dict[str, List[str]] = {}
    for names in sub_of.values():
        if len(names) < 2:
            continue
        stacks = [specs[n].table_spec.stacked_table_spec.stack_name for n in names]
        groups[stacks[0]] = stacks
    layout: Dict[str, Any] = {}
    for name, spec in specs.items():
        stacked = spec.table_spec.stacked_table_spec
        # The feature, as the part of its name before its stack.
        feature = name[: -len(stacked.stack_name) - 1]
        layout.setdefault(
            stacked.stack_name,
            (stacked.total_sample_count, stacked.stack_embedding_dim, set()),
        )[2].add((feature, spec.id_transformation.row_offset, tuple(spec.output_shape)))
    for stacks in groups.values():
        if any(layout[s] != layout[stacks[0]] for s in stacks[1:]):
            return {}
    return groups


def _sum_flat(parts: Sequence[jax.Array]) -> jax.Array:
    """``parts[0] + parts[1] + ...``, added as flat arrays.

    Stacked activations leave the SparseCore in a linear layout; unstacking relays
    them out to the TensorCore's tiled one. Flat, the add keeps the linear layout,
    so a table's sub-tables are relaid out once, after it; the barrier keeps XLA
    from moving the reshapes past the add.
    """
    flat = jax.lax.optimization_barrier(tuple(p.reshape(-1) for p in parts))
    total = flat[0]
    for p in flat[1:]:
        total = total + p
    return total.reshape(parts[0].shape)


def _unique_activations(
    jte: Any,
    csr: Any,
    ev_w: Any,
    specs: Dict[str, Any],
    sub_of: Dict[str, List[str]],
    sums: Dict[str, List[str]],
    world: int,
    num_sc: int,
) -> Dict[str, jax.Array]:
    """Each feature's looked-up rows: `_summed_activation` of its sub-tables'
    stacked activations.

    ``sums`` (from ``_summable_stacks``): add these stacks' activations first, so
    that each feature is read from its first sub-table only; every row is the
    same sum of the same values in the same order.
    """
    stacked = _stacked_activations_own_inits(jte, csr, ev_w, specs, world)
    for first, stacks in sums.items():
        stacked[first] = _sum_flat([stacked[s] for s in stacks])
    summed_away = {s for stacks in sums.values() for s in stacks[1:]}
    return {
        f: _summed_activation(
            stacked,
            [
                specs[s]
                for s in subs
                if specs[s].table_spec.stacked_table_spec.stack_name not in summed_away
            ],
            world,
            num_sc,
        )
        for f, subs in sub_of.items()
    }


@dataclass(frozen=True)
class SparseCoreTable:
    name: str
    num_embeddings: int
    embedding_dim: int
    feature_names: Tuple[str, ...]
    init_bound: float
    # Trained as FP16: weights hold FP16 values (stochastically rounded updates).
    fp16: bool = False


@dataclass(frozen=True)
class _SubTable:
    stack: str
    table: str
    start: int
    rows: int


@dataclass(frozen=True)
class _ExchangeInputs:
    """The backward's exchange layout, on device (see `_exchange_layout`)."""

    dest: Dict[str, jax.Array]
    send_rows: Dict[str, jax.Array]
    fill: float


@dataclass(frozen=True)
class _HostInputs:
    """A step's device inputs, built on the host from its ids."""

    csr: Any
    slots: Dict[str, jax.Array]
    # Finished after the forward's inputs: only the backward reads it.
    exchange: Future[_ExchangeInputs]
    stats: Any


@dataclass(frozen=True)
class _Bags:
    """A pooled feature's bags on device: each position's bag (``count`` for
    none) and, for a weighted feature, its weight."""

    count: int  # bags per device
    index: jax.Array
    weights: Optional[jax.Array]


def _pooling(bags: Mapping[str, _Bags]) -> Tuple[Tuple[str, int, bool], ...]:
    """The program key's part for the pooled features: (feature, bags per
    device, weighted)."""
    return tuple(sorted((f, b.count, b.weights is not None) for f, b in bags.items()))


def _bag_index(lengths: np.ndarray, local: int, positions: int) -> np.ndarray:
    """Each position's bag on its device ([local * positions]), from every bag's
    length in local-device order (the same number of bags per device); a
    position past its device's bags gets the bag count."""
    if lengths.size % local:
        raise ValueError(f"{lengths.size} bags do not split over {local} devices")
    per_device = lengths.reshape(local, -1).astype(np.int64)
    count = per_device.shape[1]
    out = np.full((local, positions), count, np.int32)
    for d in range(local):
        index = np.repeat(np.arange(count, dtype=np.int32), per_device[d])
        if index.size > positions:
            raise ValueError(
                f"device {d}'s bags hold {index.size} ids, more than its "
                f"{positions} positions"
            )
        out[d, : index.size] = index
    return out.reshape(-1)


def _pool_rows(
    rows: jax.Array, bag: jax.Array, weight: Optional[jax.Array], count: int
) -> jax.Array:
    """``rows`` times their weights, summed in f32 into ``count`` bags by each
    row's (nondecreasing) ``bag``; a row of bag ``count`` is dropped."""
    rows = rows.astype(jnp.float32)
    if weight is not None:
        rows = rows * weight[:, None]
    return jax.ops.segment_sum(
        rows, bag, num_segments=count + 1, indices_are_sorted=True
    )[:count]


def _fan_out(grad: jax.Array, bag: jax.Array, weight: Optional[jax.Array]) -> jax.Array:
    """`_pool_rows`' backward: each row's gradient from its bag's ``grad``."""
    zero = jnp.zeros((1, grad.shape[1]), grad.dtype)
    rows = _take_rows(jnp.concatenate([grad, zero]), bag)
    if weight is None:
        return rows
    return (rows.astype(jnp.float32) * weight[:, None]).astype(grad.dtype)


def _same_arrays(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray]) -> bool:
    """Whether ``a`` and ``b`` view the same memory, feature by feature."""
    return a.keys() == b.keys() and all(
        a[f].ctypes.data == b[f].ctypes.data
        and a[f].shape == b[f].shape
        and a[f].strides == b[f].strides
        and a[f].dtype == b[f].dtype
        for f in a
    )


# Enough ids to catch a rewritten buffer; the whole array would cost ~1 ms per
# million ids, on the very path the prefetch exists to keep clear.
_EDGE_IDS = 64


def _edge_ids(ids: Dict[str, np.ndarray]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    return {f: (v[:_EDGE_IDS].copy(), v[-_EDGE_IDS:].copy()) for f, v in ids.items()}


def _same_edge_ids(
    edges: Dict[str, Tuple[np.ndarray, np.ndarray]], ids: Dict[str, np.ndarray]
) -> bool:
    """Whether ``ids`` still holds what it held when it was prefetched.

    ``_same_arrays`` only says the memory is the same, so a producer that writes
    the next step's ids into the buffer it already handed over would be served a
    stale prefetch. Every producer allocates per step today; this keeps that from
    turning into silently wrong embeddings if one stops.
    """
    return all(
        np.array_equal(low, ids[f][:_EDGE_IDS])
        and np.array_equal(high, ids[f][-_EDGE_IDS:])
        for f, (low, high) in edges.items()
    )


def _preproc_lookahead() -> int:
    """How many steps ahead of the graph the preprocessing runs.

    The same ``RECIR_PREPROC_LOOKAHEAD`` that
    ``recir/fb/examples/fm_v3_common/dispatchers.py::preproc_lookahead`` sizes
    the preprocessing queue from; read here rather than imported, which would
    point this module at an example.
    """
    return max(1, int(os.environ.get("RECIR_PREPROC_LOOKAHEAD", "1")))


def _max_ids_by_table() -> Optional[Dict[str, int]]:
    """RECIR_SPARSECORE_MAX_IDS_PER_PARTITION_BY_TABLE (default unset): when set,
    every table's max ids per partition drops to its per-host id count, and each
    ``table=limit`` entry (comma-separated; may be empty) lowers that table
    further. None when unset."""
    value = os.environ.get("RECIR_SPARSECORE_MAX_IDS_PER_PARTITION_BY_TABLE")
    if value is None:
        return None
    limits: Dict[str, int] = {}
    for entry in filter(None, value.split(",")):
        table, sep, limit = entry.partition("=")
        if not sep or not limit.isdigit() or int(limit) < 1:
            raise ValueError(
                f"Invalid RECIR_SPARSECORE_MAX_IDS_PER_PARTITION_BY_TABLE entry: {entry!r}"
            )
        limits[table] = int(limit)
    return limits


def _round_up(x: int, m: int) -> int:
    return -(-x // m) * m


def _split_table(
    t: SparseCoreTable, max_rows: int, world: int, num_sc: int
) -> List[_SubTable]:
    """Contiguous id ranges of at most ``max_rows`` whose per-device piece, with
    JTE's padding to a multiple of 8 x #SparseCores, fits one SparseCore tensor."""
    device_rows = _SPARSECORE_TENSOR_BYTES // (4 * t.embedding_dim) - 8 * num_sc
    n_sub = -(-t.num_embeddings // min(max_rows, world * device_rows))
    rows = -(-t.num_embeddings // n_sub)
    return [
        _SubTable(
            stack=f"{t.name}@{k}",
            table=t.name,
            start=k * rows,
            rows=min(rows, t.num_embeddings - k * rows),
        )
        for k in range(n_sub)
    ]


def _zeros_f32(key: Any, shape: Any, dtype: Any = None) -> Any:
    return jnp.zeros(shape, jnp.float32)


def _int32(a: np.ndarray) -> np.ndarray:
    return a.astype(np.int32) if a.dtype == np.int64 else a


def _cumsum_mask(mask: np.ndarray) -> np.ndarray:
    """``np.cumsum`` of a bool mask. numpy accumulates a bool array holding the
    GIL, which stalls the trainer's other threads; an int64 one releases it."""
    return mask.astype(np.int64).cumsum()


def _take_rows(table: jax.Array, index: jax.Array) -> jax.Array:
    """``table[index]`` for a 1-D index. libtpu offloads a row gather to SparseCore
    only when the index count is a multiple of 8, and only in a program that does not
    also run a SparseCore lookup; otherwise the gather runs on the TensorCore, ~13x
    slower at a device's ~320k positions. Pad here, then slice."""
    n = index.shape[0]
    pad = -n % 8
    if not pad:
        return table[index]
    return table[jnp.pad(index, (0, pad))][:n]


def _stack_rows(parts: Sequence[jax.Array], fill: Any, tile: int = 8) -> jax.Array:
    """``parts`` concatenated along rows, each padded with ``fill`` to whole
    ``tile``-row tiles and the last one to a multiple of `_GATHER_BLOCK` rows in
    all. XLA concatenates at an unaligned row by shifting every row of the later
    parts. Zero-padded 2-D parts are stacked by `stack_rows`' DMAs instead: XLA's
    concat of large parts runs far below HBM bandwidth on TPU."""
    out, rows, total = [], [], 0
    for k, part in enumerate(parts):
        total += part.shape[0]
        if k < len(parts) - 1:
            pad = -total % tile
        else:
            pad = _round_up(max(total, 1), _GATHER_BLOCK) - total
        total += pad
        rows.append(part.shape[0] + pad)
        out.append(
            jnp.pad(
                part, ((0, pad),) + ((0, 0),) * (part.ndim - 1), constant_values=fill
            )
        )
    dtype = parts[0].dtype
    if (
        fill == 0
        and all(p.ndim == 2 for p in parts)
        and jnp.dtype(dtype).itemsize in (2, 4)
        and tile % tile_rows(dtype) == 0
    ):
        return stack_rows(parts, rows)
    return jnp.concatenate(out)


def _stable_argsort(keys: jax.Array) -> jax.Array:
    """``jnp.argsort(keys, stable=True)`` as int32, by an unstable sort on (key,
    position): the pairs are distinct, so the order is the same, and XLA's TPU
    sort of them takes ~16% less time than a stable sort of the keys."""
    return _sort_by_slot(keys)[1]


def _sort_by_slot(keys: jax.Array) -> Tuple[jax.Array, jax.Array]:
    """``(keys[order], order)`` for ``order = _stable_argsort(keys)``. The sort
    carries the keys along, so the sorted keys need no second gather."""
    positions = jnp.arange(keys.shape[0], dtype=jnp.int32)
    sorted_keys, order = jax.lax.sort((keys, positions), num_keys=2, is_stable=False)
    return sorted_keys, order


def _sort_pair(
    d1: jax.Array, d2: jax.Array, w1: int, w2: int
) -> Tuple[jax.Array, Tuple[jax.Array, jax.Array]]:
    """One stable sort by slot for two stacks over the same positions, where a
    position has a slot below ``w`` in at most one of them (the sub-tables of one
    table); ``w`` means none.

    Returns the positions in sorted order and each stack's segment ids for
    `sorted_segment_sum`: the first stack's positions, then the second's from a
    `_SEGMENT_ROWS` boundary, so that its sums read the same row blocks as for the
    stacks sorted apart, then the rest. Every other entry gets an id the sums
    drop: negative ahead of a stack's positions, at least its ``w`` after them.
    The length is ``d1``'s (a multiple of `_SEGMENT_ROWS`) plus `_SEGMENT_ROWS`.
    """
    n = d1.shape[0]
    none = w1 + w2 + 2
    keys = jnp.where(d1 < w1, d1, jnp.where(d2 < w2, w1 + 1 + d2, none))
    order = _stable_argsort(keys)
    first = jnp.sum(d1 < w1, dtype=jnp.int32)
    gap = (-first) % _SEGMENT_ROWS
    j = jnp.arange(n + _SEGMENT_ROWS, dtype=jnp.int32)
    # The gap and the tail read distinct positions: SparseCore serializes reads of
    # one row.
    src = jnp.where(j < first, j, j - gap)
    src = jnp.where(src < 0, src + n, jnp.where(src < n, src, src - n))
    rows = _take_rows(order, src)
    key = jnp.where(j < n + gap, _take_rows(keys, rows), none)
    in_gap = (j >= first) & (j < first + gap)
    return rows, (jnp.where(in_gap, w1, key), jnp.where(in_gap, -1, key - (w1 + 1)))


def _unique_inverse(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``np.unique(values, return_inverse=True)`` for non-negative integers, as
    one sort of (value, position) keys packed into int64 instead of an argsort
    and a gather: ~30% less CPU at a device's ~320k ids."""
    n = values.size
    bits = max((n - 1).bit_length(), 1)
    if (
        n == 0
        or values.dtype.kind not in "iu"
        or int(values.min()) < 0
        or int(values.max()) >> (63 - bits)
    ):
        return np.unique(values, return_inverse=True)
    keys = (values.astype(np.int64, copy=False) << bits) | np.arange(n, dtype=np.int64)
    keys.sort()
    sorted_values = keys >> bits
    first = np.empty(n, bool)
    first[0] = True
    np.not_equal(sorted_values[1:], sorted_values[:-1], out=first[1:])
    inverse = np.empty(n, np.int64)
    inverse[keys & ((1 << bits) - 1)] = _cumsum_mask(first) - 1
    return sorted_values[first].astype(values.dtype, copy=False), inverse


def _device_inputs(
    ids: np.ndarray,
    d: int,
    padded: int,
    num_sc: int,
    subs: Sequence[_SubTable],
    slots: np.ndarray,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
    """Device ``d``'s ids -> (per sub-table, its COO (samples, sub-table ids,
    each entry's index into the sorted unique ids); the sorted unique ids; each
    position's index into them).

    Fills row ``d`` of ``slots`` (each position's sample). Unique id k goes to sample
    (k % num_sc) * per_sc + k // num_sc, so the unique ids spread evenly over the
    device's SparseCores (JTE gives each SparseCore a contiguous per_sc samples)
    and samples come out increasing.
    """
    per_sc = padded // num_sc
    sorted_uniq, inv = _unique_inverse(ids)
    spread = [sorted_uniq[c::num_sc] for c in range(num_sc)]
    uniq = np.concatenate(spread)
    samples = np.concatenate(
        [np.arange(c * per_sc, c * per_sc + s.size) for c, s in enumerate(spread)]
    )
    if num_sc & (num_sc - 1) == 0:
        # Bit ops instead of int64 % and //, which take twice as long.
        slots[d] = (inv & (num_sc - 1)) * per_sc + (inv >> (num_sc.bit_length() - 1))
    else:
        slots[d] = (inv % num_sc) * per_sc + inv // num_sc
    order = np.concatenate(
        [np.arange(c, sorted_uniq.size, num_sc) for c in range(num_sc)]
    )
    out = []
    for sub in subs:
        inside = (uniq >= sub.start) & (uniq < sub.start + sub.rows)
        s, v = samples[inside], (uniq[inside] - sub.start).astype(np.int32)
        out.append((s + d * padded, v, order[inside]))
    return out, sorted_uniq, inv


def _exchange_layout(
    parts: Sequence[Tuple[np.ndarray, np.ndarray, _SubTable]],
    layout: Tuple[int, int, int],
    world: int,
    num_sc: int,
    cap: int,
) -> Tuple[np.ndarray, np.ndarray, float, List[np.ndarray]]:
    """One device's exchange layout for one stack: (each position's send-buffer
    slot, world * cap meaning none; the owner-local rows to send, [world, cap] with
    -1 padding; the fullest owner's fill of its cap; per feature, the slot of each
    of its sorted unique ids).

    ``parts``: per feature of the stack, in stack order, (sorted unique ids, each
    position's index into them, the stack's sub-table). Positions of one row,
    across features too, share a slot. Raises before building anything if a
    buffer would overflow.
    """
    shard_size, rotation, offset = layout
    shards, per_device = world * num_sc, shard_size * num_sc
    insides, cands = [], []
    for sorted_uniq, _, sub in parts:
        inside = (sorted_uniq >= sub.start) & (sorted_uniq < sub.start + sub.rows)
        insides.append(inside)
        cands.append(sorted_uniq[inside] - sub.start)
    ids = np.concatenate(cands)
    phys = ((ids % shards + rotation) % shards) * shard_size + ids // shards + offset
    rows, row_of = _unique_inverse(phys)
    owner = rows // per_device
    counts = np.bincount(owner, minlength=world)
    fill = float(counts.max(initial=0)) / cap
    if fill > 1.0:
        raise RuntimeError(
            f"[sparsecore] a device sends {int(counts.max())} unique rows to one owner, "
            f"more than the exchange buffer's {cap}; raise RECIR_SPARSECORE_EXCHANGE_CAP_SCALE"
        )
    # `_send_to_owners` sends an owner the first `counts[owner]` slots of its
    # block, so an owner's rows have to occupy a dense prefix of it. They do
    # because `rows` is ascending and so `owner` is non-decreasing; a layout
    # that ever assigns slots out of owner order would still send the right
    # count of rows, but the wrong ones.
    assert np.all(np.diff(owner) >= 0), "exchange rows are not grouped by owner"
    j = np.arange(rows.size) - (np.cumsum(counts) - counts)[owner]
    send_rows = np.full((world, cap), -1, np.int32)
    send_rows[owner, j] = rows % per_device
    slot_of_row = owner * cap + j
    dest = np.empty(sum(p[1].size for p in parts), np.int32)
    pos, cand = 0, 0
    slots_of_ids = []
    for (sorted_uniq, inv, _), inside, c in zip(parts, insides, cands):
        # Each unique id's slot, then one gather per position: cheaper than
        # composing the maps per position.
        slot_of_id = np.full(sorted_uniq.size, world * cap, np.int32)
        slot_of_id[inside] = slot_of_row[row_of[cand : cand + c.size]]
        dest[pos : pos + inv.size] = slot_of_id[inv]
        pos, cand = pos + inv.size, cand + c.size
        slots_of_ids.append(slot_of_id)
    return dest, send_rows, fill, slots_of_ids


def _coo_inputs(
    host_ids: Dict[str, np.ndarray],
    sizes: Dict[str, Tuple[int, int]],
    subs: Mapping[str, Sequence[_SubTable]],
    local: int,
    num_sc: int,
    pool: ThreadPoolExecutor,
) -> Tuple[
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
    Dict[str, List[Any]],
]:
    """JTE's COO input of ``host_ids`` (indices, values and dense shape per feature
    and sub-table), each position's slot, and each feature's `_device_inputs` per
    device. ``subs``: each feature's sub-tables."""
    indices: Dict[str, np.ndarray] = {}
    values: Dict[str, np.ndarray] = {}
    shapes: Dict[str, np.ndarray] = {}
    slots: Dict[str, np.ndarray] = {}
    per_device: Dict[str, List[Any]] = {}
    # Per-device work runs in worker threads writing into preallocated arrays.
    # Each stage is a single map over all (feature, device) jobs, so no thread
    # idles at a feature boundary.
    jobs = []
    for f, ids in host_ids.items():
        n, padded = sizes[f]
        ids = ids.astype(np.int64, copy=False).reshape(local, n)
        slots[f] = np.empty((local, n), np.int32)
        jobs += [(ids[d], d, padded, num_sc, subs[f], slots[f]) for d in range(local)]
    done = pool.map(_device_inputs, *zip(*jobs))
    for f in host_ids:
        padded = sizes[f][1]
        per_device[f] = [next(done) for _ in range(local)]
        slots[f] = slots[f].reshape(-1)
        for i, sub in enumerate(subs[f]):
            name = f"{f}@{sub.stack}"
            rows = [p[0][i][0] for p in per_device[f]]
            indices[name] = np.zeros((sum(r.size for r in rows), 2), np.int64)
            np.concatenate(rows, out=indices[name][:, 0])
            values[name] = np.concatenate([p[0][i][1] for p in per_device[f]])
            shapes[name] = np.array([local * padded, 1], np.int64)
    return indices, values, shapes, slots, per_device


def _exchange_jobs(
    per_device: Dict[str, List[Any]],
    exchange: Any,
    subs: Mapping[str, Sequence[_SubTable]],
    world: int,
    num_sc: int,
    local: int,
) -> List[Tuple[Any, ...]]:
    """`_exchange_layout`'s arguments per (stack, device), stack-major."""
    stack_features, caps, layout = exchange
    jobs = []
    for stack, features in stack_features.items():
        sub = {f: next(x for x in subs[f] if x.stack == stack) for f in features}
        jobs += [
            (
                [(per_device[f][d][1], per_device[f][d][2], sub[f]) for f in features],
                layout[stack],
                world,
                num_sc,
                caps[stack],
            )
            for d in range(local)
        ]
    return jobs


def _join_exchange(
    stacks: Sequence[str],
    layouts: Sequence[Tuple[np.ndarray, np.ndarray, float, List[np.ndarray]]],
    local: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], float]:
    """Each stack's per-device exchange layouts (stack-major) joined: each stack's
    slots and rows to send, and the fullest owner's fill."""
    dest, send_rows, fill = {}, {}, 0.0
    for i, stack in enumerate(stacks):
        out = layouts[i * local : (i + 1) * local]
        dest[stack] = np.concatenate([o[0] for o in out])
        send_rows[stack] = np.concatenate([o[1].reshape(-1) for o in out])
        fill = max(fill, max(o[2] for o in out))
    return dest, send_rows, fill


def _preprocess(
    jte_embedding: Any,
    indices: Dict[str, np.ndarray],
    values: Dict[str, np.ndarray],
    shapes: Dict[str, np.ndarray],
    specs: Any,
    local: int,
    world: int,
    num_sc: int,
) -> Tuple[Any, Any]:
    """JTE's CSR input of the COO input, as int32 arrays, and its stats."""
    csr, stats = jte_embedding.preprocess_sparse_dense_matmul_input_from_sparse_tensor(
        indices=indices,
        values=values,
        dense_shapes=shapes,
        feature_specs=specs,
        local_device_count=local,
        global_device_count=world,
        num_sc_per_device=num_sc,
        sharding_strategy="MOD",
        allow_id_dropping=False,
    )
    # JTE's inputs are int32; under JAX_ENABLE_X64 numpy integers default to int64.
    return jax.tree.map(lambda x: _int32(np.asarray(x)), csr), stats


def uvm_window_stacks(stacks: Sequence[str]) -> List[str]:
    """The stacks whose rows are in host memory with RECIR_UVM=window: those of
    the tables in RECIR_UVM_TABLES (comma-separated, default nonpooled_post_id)."""
    if os.environ.get("RECIR_UVM", "") != "window":
        return []
    tables = os.environ.get("RECIR_UVM_TABLES", "nonpooled_post_id").split(",")
    return [s for s in stacks if s.rsplit("@", 1)[0] in tables]


def uvm_ahead() -> int:
    """RECIR_UVM_AHEAD: steps between a window plan's request and its install. The
    window server holds the evicted rows of one install not yet written back, so
    only 1 and 2 are possible."""
    ahead = int(os.environ.get("RECIR_UVM_AHEAD", "1"))
    if ahead not in (1, 2):
        raise ValueError(
            f"RECIR_UVM_AHEAD={ahead}: window plans are 1 or 2 steps ahead"
        )
    return ahead


def uvm_rows(env: str, stack: str, default: int) -> int:
    """Rows per shard for ``stack`` from ``$env``: ``N`` for every table, or a
    comma-separated list of ``N`` and ``table:N`` overrides; a multiple of 8."""
    rows = default
    for part in os.environ.get(env, "").split(","):
        name, _, n = part.rpartition(":")
        if n and (not name or name == stack.rsplit("@", 1)[0]):
            rows = int(n)
    return _round_up(rows, 8)


def _request_ids(
    values: Dict[str, np.ndarray],
    per_device: Dict[str, List[Any]],
    layouts: Sequence[Tuple[np.ndarray, np.ndarray, float, List[np.ndarray]]],
    exchange: Any,
    subs: Mapping[str, Sequence[_SubTable]],
    window_stacks: Sequence[str],
    local: int,
    world: int,
    num_sc: int,
) -> None:
    """For window stacks, replace each COO id with ``(request + 1) * shards +
    shard``: JTE then partitions it as the id and its local id is one more than the
    row's index in the device's flat ``send_rows`` (owner * cap + j), which the
    lookup maps to the owner's window slot. (JTE pads with local id 0.)"""
    stack_features, caps, layout = exchange
    shards = world * num_sc
    stacks = list(stack_features)
    for stack in window_stacks:
        shard_size, rotation, offset = layout[stack]
        assert rotation == 0 and offset == 0, (stack, layout[stack])
        si = stacks.index(stack)
        for pi, f in enumerate(stack_features[stack]):
            i = next(k for k, x in enumerate(subs[f]) if x.stack == stack)
            parts = []
            for d in range(local):
                _, v, order = per_device[f][d][0][i]
                slot = layouts[si * local + d][3][pi][order]
                assert slot.size == 0 or int(slot.max()) < world * caps[stack]
                parts.append(
                    ((slot.astype(np.int64) + 1) * shards + v % shards).astype(np.int32)
                )
            name = f"{f}@{stack}"
            values[name] = np.concatenate(parts) if parts else values[name]
            assert (
                values[name].size == 0 or int(values[name].max()) < subs[f][i].rows
            ), f"[uvm] request ids of {name} exceed its {subs[f][i].rows} rows"


def host_arrays(
    host_ids: Dict[str, np.ndarray],
    sizes: Dict[str, Tuple[int, int]],
    subs: Mapping[str, Sequence[_SubTable]],
    specs: Any,
    exchange: Any,
    local: int,
    world: int,
    num_sc: int,
    window_stacks: Sequence[str],
    pool: ThreadPoolExecutor,
    jte_embedding: Any,
) -> Tuple[
    Any, Any, Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], float
]:
    """A step's host inputs as numpy arrays: (the CSR input, its stats, the
    slots, and the exchange's slots, rows to send and fill). The ids of
    ``window_stacks`` become request indices (`_request_ids`)."""
    indices, values, shapes, slots, per_device = _coo_inputs(
        host_ids, sizes, subs, local, num_sc, pool
    )
    layouts = [
        pool.submit(_exchange_layout, *job)
        for job in _exchange_jobs(per_device, exchange, subs, world, num_sc, local)
    ]
    if window_stacks:
        _request_ids(
            values,
            per_device,
            [f.result() for f in layouts],
            exchange,
            subs,
            window_stacks,
            local,
            world,
            num_sc,
        )
    csr, stats = _preprocess(
        jte_embedding, indices, values, shapes, specs, local, world, num_sc
    )
    dest, send_rows, fill = _join_exchange(
        list(exchange[0]), [f.result() for f in layouts], local
    )
    return csr, stats, slots, dest, send_rows, fill


def _summed_activation(
    stacked: Dict[str, jax.Array], specs: List[Any], world: int, num_sc: int
) -> jax.Array:
    """The sum of a feature's sub-table activations from the stacked lookup
    output, as JTE's unstacking and the sum compute it; with
    ``summed_feature_activation`` when it supports the shapes."""
    arrays = [stacked[s.table_spec.stacked_table_spec.stack_name] for s in specs]
    offsets = [s.id_transformation.row_offset // (world * num_sc) for s in specs]
    rows = specs[0].output_shape[0] // (world * num_sc)
    dim = specs[0].output_shape[-1]
    if all(s.output_shape == specs[0].output_shape for s in specs) and (
        fused_unstack_supported([a.shape for a in arrays], offsets, num_sc, rows, dim)
        and all(a.dtype == jnp.float32 for a in arrays)
    ):
        return summed_feature_activation(arrays, offsets, num_sc, rows)
    parts = [
        array.reshape(num_sc, -1, array.shape[1])[:, offset : offset + rows, :dim]
        for array, offset in zip(arrays, offsets)
    ]
    total = parts[0].reshape(num_sc * rows, dim)
    for part in parts[1:]:
        total = total + part.reshape(num_sc * rows, dim)
    return total


def _send_to_owners(
    send: jax.Array,
    send_rows: jax.Array,
    world: int,
    cap: int,
    axis: str,
    ragged: bool,
) -> jax.Array:
    """Each owner's [cap, dim] block of the send buffer, received as [world * cap,
    dim] in sender order. Ragged, only an owner's rows travel: they come first in
    its block (``send_rows`` is -1 after them), and the rest of the receiver's
    block is unspecified; the received rows of -1 are never read. Ragged, ``send`` may be
    [world * cap, dim / 128, 128] (`sorted_segment_sum`'s ``lane_tiles``); the
    result then has its shape."""
    if not ragged:
        return jax.lax.all_to_all(send.reshape(world, cap, -1), axis, 0, 0).reshape(
            world * cap, -1
        )
    sizes, recv_sizes = _owner_sizes(send_rows, world, cap, axis)
    me = jax.lax.axis_index(axis).astype(jnp.int32)
    return jax.lax.ragged_all_to_all(
        send,
        _unwritten_like(send),
        jnp.arange(world, dtype=jnp.int32) * cap,
        sizes,
        jnp.full((world,), me * cap, jnp.int32),
        recv_sizes,
        axis_name=axis,
    )


def _unwritten_like(x: jax.Array) -> jax.Array:
    """An array of ``x``'s shape and dtype whose contents are unspecified, for a
    buffer whose unwritten entries are never read: zeroing a ragged all-to-all's
    receive buffer is a full write of it. ``x`` is an operand only so that two
    such buffers are not merged into one."""

    def unwritten(x: jax.Array) -> jax.Array:
        return pl.pallas_call(
            lambda x_ref, out_ref: None,
            name="unwritten_buffer",
            out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        )(x)

    return jax.lax.platform_dependent(x, tpu=unwritten, default=jnp.zeros_like)


def _owner_sizes(
    send_rows: jax.Array, world: int, cap: int, axis: str
) -> Tuple[jax.Array, jax.Array]:
    """(the rows this device sends each owner, the rows each device sends it)."""
    sizes = jnp.sum(send_rows.reshape(world, cap) >= 0, axis=1, dtype=jnp.int32)
    return sizes, jax.lax.all_to_all(sizes.reshape(world, 1), axis, 0, 0).reshape(world)


def _keep_formats(tree: Any) -> Any:
    return jax.tree.map(lambda a: getattr(a, "format", None) or a.layout, tree)


def _block_ranges(
    sub: _SubTable, block: int, chunk: int, num_chunks: int, world: int
) -> np.ndarray:
    """[num_chunks, world, 3] int32: for chunk c of device e's id-order block, the
    sub-table ids it holds, [lo, hi), and the chunk row of id lo."""
    e = np.arange(world, dtype=np.int64)[None, :]
    c = np.arange(num_chunks, dtype=np.int64)[:, None]
    first = e * block + c * chunk
    last = np.minimum(first + chunk, (e + 1) * block)
    lo = np.clip(first - sub.start, 0, sub.rows)
    hi = np.clip(last - sub.start, 0, sub.rows)
    pos0 = np.where(lo < hi, lo + sub.start - first, 0)
    return np.stack([lo, hi, pos0], axis=-1).astype(np.int32)


def _progressions(
    lo: jax.Array, hi: jax.Array, residues: jax.Array, num_shards: int, cap: int
) -> Tuple[jax.Array, jax.Array]:
    """Sub-table ids u in [lo, hi) with u % num_shards == residue, ``cap`` per
    residue, and which of them exist. Broadcasts lo/hi against residues."""
    first = lo + jnp.mod(residues - lo, num_shards)
    u = first[..., None] + jnp.arange(cap, dtype=jnp.int32) * num_shards
    return u, u < hi[..., None]


class SparseCoreRowwiseTables:
    """Owns the SparseCore tables of one sparse arch and their per-step programs.

    Args:
        tables: the tables to place on SparseCore.
        mesh: the compiled step's GSPMD mesh; activations leave in, and gradients
            arrive in, its batch sharding, so no resharding happens across the
            graph break.
        axis: the mesh's batch axis name.
        eps: row-wise Adagrad epsilon.
        lr: returns the current sparse learning rate (the warmup schedule's value).
        max_ids_per_partition / max_unique_ids_per_partition: JTE's per-partition
            input limits.
        grad_scale: multiplies the gradients before the update, as the tpu
            backend's sparse optimizer's ``grad_scale`` does.
        weight_decay: row-wise Adagrad's L2 weight decay, on the rows with a
            nonzero gradient (FBGEMM ``EXACT_ROWWISE_ADAGRAD``); recir's ring-shift
            ``TensorLRRowWiseAdagrad`` decays every row.
    """

    def __init__(
        self,
        tables: Sequence[SparseCoreTable],
        mesh: Any,
        axis: str,
        eps: float,
        lr: Callable[[], float],
        max_ids_per_partition: int,
        max_unique_ids_per_partition: int,
        grad_scale: float = 1.0,
        weight_decay: float = 0.0,
    ) -> None:
        jte_embedding, jte_spec, jte_stacking, jte_utils = _jte()
        self._jte_embedding = jte_embedding
        self._jte_spec = jte_spec
        self._jte_stacking = jte_stacking
        self._mesh = mesh
        self._axis = axis
        self._eps = eps
        self._lr = lr
        self._grad_scale = grad_scale
        self._weight_decay = weight_decay
        self._limits = (max_ids_per_partition, max_unique_ids_per_partition)
        # Per stack, with RECIR_SPARSECORE_MAX_IDS_PER_PARTITION_BY_TABLE (see
        # `_table_limits`); stacks not in it use `_limits`.
        self._stack_limits: Dict[str, Tuple[int, int]] = {}
        self._exchange_fill: float = 0.0
        self._num_sc: int = jte_utils.num_sparsecores_per_device()
        self._world: int = mesh.size
        self._hosts: int = jax.process_count()
        self._local_devices: int = self._world // self._hosts
        self._tables: Dict[str, SparseCoreTable] = {t.name: t for t in tables}
        self._feature_table: Dict[str, str] = {
            f: t.name for t in tables for f in t.feature_names
        }
        self._subs: Dict[str, List[_SubTable]] = {}
        max_rows = min(
            _SUB_TABLE_MAX_ROWS,
            int(os.environ.get("RECIR_SPARSECORE_SUB_TABLE_ROWS", _SUB_TABLE_MAX_ROWS)),
        )
        for t in tables:
            self._subs[t.name] = _split_table(t, max_rows, self._world, self._num_sc)
        self._programs: Dict[Any, Any] = {}
        # Per sizes key: `_host_plan`.
        self._host_plans: Dict[Any, Any] = {}
        # Per program key: its backward's sort and exchange as one function.
        self._merged_bwd: Dict[Any, Any] = {}
        self._pending: Dict[int, jax.Array] = {}
        self._step_inputs: Any = None
        self._warned_host_grad: bool = False
        self._expected: Optional[set] = None
        self._bf16_features: set = set()
        self._logged_grad_type: bool = False
        # The zero gradient of a lookup output the loss does not use, per shape.
        self._zero_grads: Dict[Tuple[int, int], jax.Array] = {}
        self._lookups: int = 0
        self._rounding_counter: int = 0
        self._layout: Dict[str, Tuple[int, int, int]] = {}
        self._host_blocks: Dict[Tuple[str, str], np.ndarray] = {}
        self._pool = ThreadPoolExecutor(2 * self._local_devices)
        # Host inputs started by `prefetch`, with the ids they are built from and
        # the producer's step for them, if it said; `prefetch` runs on another
        # thread than `lookup`. Bounded by
        # `_preproc_lookahead`.
        self._prefetcher: Optional[ThreadPoolExecutor] = None
        self._prefetched: List[
            Tuple[
                Dict[str, np.ndarray],
                Dict[str, Tuple[np.ndarray, np.ndarray]],
                Future[_HostInputs],
                Optional[int],
            ]
        ] = []
        # The producer's first step without data, once it said (`end_prefetch`).
        self._prefetch_end: Optional[int] = None
        self._prefetch_lock = threading.Lock()
        # Collects the exchange layouts the pool builds for the backward.
        self._collector: Optional[ThreadPoolExecutor] = None
        # Prefetches build their host inputs in child processes: consecutive
        # steps go to different ones, which build them at once.
        self._host_process_enabled: bool = (
            os.environ.get("RECIR_SPARSECORE_HOST_PROCESS", "0") == "1"
        )
        self._host_process_count: int = max(
            1, int(os.environ.get("RECIR_SPARSECORE_HOST_PROCESSES", "1"))
        )
        self._host_processes: List[HostInputProcess] = []
        self._prefetches: int = 0
        # Signalled on each prefetch, and at the end of the data.
        self._prefetch_cond = threading.Condition(self._prefetch_lock)
        # Producer step minus lookup count, once a prefetched lookup told it.
        self._step_base: Optional[int] = None
        # `prefetch` builds programs too, for window stacks.
        self._program_lock = threading.RLock()
        self.ev_w: Dict[str, Any] = {}
        self.momentum: Dict[str, jax.Array] = {}
        # RECIR_SPARSECORE_OVERLAP_BWD=1: the subgraph that outputs the step's
        # gradients runs the update in its program (`overlap_companion`).
        self._overlap_bwd: bool = (
            os.environ.get("RECIR_SPARSECORE_OVERLAP_BWD", "0") == "1"
        )
        # Whether this step's update already ran that way.
        self._overlap_done: bool = False
        self._warned_split_gradients: bool = False
        # Window stacks (RECIR_UVM=window): their rows live in host memory, shared
        # with a planner process (`uvm_server`), and each step's lookups read an
        # HBM window that the step's install fills (`uvm_window`).
        self._uvm_stacks: List[str] = uvm_window_stacks(
            [sub.stack for subs in self._subs.values() for sub in subs]
        )
        # Per window stack: window rows per shard and install inputs' rows.
        self._uvm_wsc: Dict[str, int] = {}
        self._uvm_caps: Dict[str, int] = {}
        # Per (stack, local device), in that order: its window's config and the
        # host rows' memfd (until the server has them); host rows per stack.
        self._uvm_pairs: List[Tuple[str, int]] = []
        self._uvm_configs: List[WindowConfig] = []
        self._uvm_fds: List[int] = []
        self._uvm_hosts: Dict[str, List[np.ndarray]] = {}
        self._uvm_server: Optional[WindowServer] = None
        self._uvm_mesh: Optional[Mesh] = None
        # Per window stack: its table's (SparseCore) layout.
        self._uvm_layout: Dict[str, Any] = {}
        # Window plans by step, and the ids each is for.
        self._uvm_plans: Dict[int, Future[Any]] = {}
        self._uvm_req_ids: Dict[int, Dict[str, np.ndarray]] = {}
        # Per window stack, the last install's reply: each requested row's slot.
        self._uvm_replies: Dict[str, jax.Array] = {}
        # Per install not yet followed by a plan request: its evicted rows (on
        # device) and counts, per pair. Each request carries the oldest, whose
        # rows the window server then writes back.
        self._uvm_evicted: Deque[List[Tuple[jax.Array, int]]] = collections.deque()
        # Per window stack, the last install's evicted rows, per local device: the
        # next install reads the rows it fills again before their write-back.
        self._uvm_prev_out: Dict[str, List[jax.Array]] = {}
        # The step of the last install: the windows hold its plan's rows.
        self._uvm_installed = -1
        # Steps between a plan request and its install: with 2, the window server
        # plans step k + 2 while the devices run step k.
        self._uvm_ahead = int(os.environ.get("RECIR_UVM_AHEAD", "1"))
        self._uvm_wait = float(os.environ.get("RECIR_UVM_NEXT_TIMEOUT", "300"))
        self._uvm_requests: Dict[Tuple[int, ...], Any] = {}
        # CPUs for the io thread (RECIR_UVM_IO_CPUS, e.g. idle CPUs on the socket
        # of the threads it hands the GIL to).
        io_cpus = os.environ.get("RECIR_UVM_IO_CPUS")
        self._uvm_io_cpus: Optional[set[int]] = cpu_set(io_cpus) if io_cpus else None
        self._uvm_stats: Dict[str, float] = collections.defaultdict(float)
        # Transfers to and from the devices and the window server, one step at a
        # time.
        self._uvm_exec: Optional[ThreadPoolExecutor] = None
        if self._uvm_stacks:
            self._uvm_ahead = uvm_ahead()
            self._uvm_exec = ThreadPoolExecutor(1, thread_name_prefix="uvm-io")
            logger.info("[uvm] window stacks %s", self._uvm_stacks)

    @property
    def needs_prefetch(self) -> bool:
        """Whether lookups need their ids prefetched: window stacks plan each step's
        window from the ids of the steps ahead (RECIR_UVM=window)."""
        return bool(getattr(self, "_uvm_stacks", ()))

    @property
    def overlap_backward(self) -> bool:
        """Whether the update runs in the program that outputs the gradients."""
        return getattr(self, "_overlap_bwd", False)

    def _overlap_ran(self, tables: Tuple[Dict[str, Any], Dict[str, jax.Array]]) -> None:
        self.ev_w, self.momentum = tables
        self._overlap_done = True

    @property
    def feature_names(self) -> List[str]:
        return list(self._feature_table)

    def _table_limits(
        self, table: str, ids_per_host: int, overrides: Dict[str, int]
    ) -> Tuple[int, int]:
        """The table's (max ids, max unique ids) per partition under
        RECIR_SPARSECORE_MAX_IDS_PER_PARTITION_BY_TABLE.

        A partition never receives more ids in a step than one host's input holds
        for the table (plus the 8-id segment padding), so that bound cannot
        overflow; ``overrides[table]`` lowers a table's limits further. The
        SparseCore lookup buffers are sized by these limits.
        """
        ids = min(
            self._limits[0],
            overrides.get(table, self._limits[0]),
            _round_up(ids_per_host + 8, 8),
        )
        return ids, min(self._limits[1], ids)

    def _table_spec(
        self, sub: _SubTable, initializer: Any, rows: Optional[int] = None
    ) -> Any:
        t = self._tables[sub.table]
        limits = self._stack_limits.get(sub.stack, self._limits)
        return self._jte_spec.TableSpec(
            vocabulary_size=rows or sub.rows,
            embedding_dim=t.embedding_dim,
            initializer=initializer,
            optimizer=self._jte_spec.SGDOptimizerSpec(learning_rate=1.0),
            combiner="sum",
            name=sub.stack,
            max_ids_per_partition=limits[0],
            max_unique_ids_per_partition=limits[1],
        )

    def _feature_specs(
        self,
        global_sizes: Dict[str, int],
        initializers: Dict[str, Any],
        window: bool = False,
    ) -> Dict[str, Any]:
        """One JTE feature per (feature, sub-table); one stack per sub-table. With
        ``window``, window stacks have their HBM windows' rows (the lookup's specs)."""
        # Every position is one id in each of its table's stacks; each per-SparseCore
        # partition segment is padded to 8. JTE's default buffer is sized for
        # max_ids_per_partition in every partition, ~10x this at 128 devices.
        num_scs = self._world * self._num_sc
        per_device: Dict[str, int] = {}
        for f, n in global_sizes.items():
            t = self._feature_table[f]
            per_device[t] = per_device.get(t, 0) + n // self._world
        overrides = _max_ids_by_table()
        if overrides is not None:
            unknown = sorted(set(overrides) - set(self._tables))
            if unknown:
                raise ValueError(
                    f"RECIR_SPARSECORE_MAX_IDS_PER_PARTITION_BY_TABLE names no SparseCore table: {unknown}"
                )
            self._stack_limits = {
                sub.stack: self._table_limits(
                    sub.table,
                    per_device.get(sub.table, 0) * self._local_devices,
                    overrides,
                )
                for subs in self._subs.values()
                for sub in subs
            }
        table_specs = {
            sub.stack: self._table_spec(
                sub,
                initializers.get(sub.stack, _zeros_f32),
                num_scs * self._uvm_wsc[sub.stack]
                if window and sub.stack in self._uvm_wsc
                else None,
            )
            for subs in self._subs.values()
            for sub in subs
        }
        specs: Dict[str, Any] = {}
        for f, n in global_sizes.items():
            t = self._tables[self._feature_table[f]]
            for sub in self._subs[t.name]:
                specs[f"{f}@{sub.stack}"] = self._jte_spec.FeatureSpec(
                    name=f"{f}@{sub.stack}",
                    table_spec=table_specs[sub.stack],
                    input_shape=(n, 1),
                    output_shape=(n, t.embedding_dim),
                )
        for stack in table_specs:
            self._jte_stacking.stack_tables(
                specs,
                table_names=[stack],
                global_device_count=self._world,
                num_sc_per_device=self._num_sc,
                stack_name=stack,
            )
        # stack_tables does not carry the buffer size over from the TableSpec. The
        # SparseCore kernel needs at least max_ids_per_partition per SparseCore.
        compute_ceiling = self._jte_embedding.pybind_input_preprocessing.compute_theoretical_max_coo_buffer_size
        for subs in self._subs.values():
            for sub in subs:
                ts = table_specs[sub.stack]
                if ts.setting_in_stack is None:
                    continue
                max_ids = self._stack_limits.get(sub.stack, self._limits)[0]
                floor = _round_up(max_ids, 8) * self._num_sc
                ceiling = compute_ceiling(max_ids, self._world, self._num_sc)
                needed = per_device.get(sub.table, 0) + 8 * num_scs * self._num_sc
                ts.stacked_table_spec = dataclasses.replace(
                    ts.stacked_table_spec,
                    suggested_coo_buffer_size_per_device=min(
                        ceiling, max(floor, _round_up(needed, 8 * self._num_sc))
                    ),
                )
        return specs

    def initialize(
        self, global_sizes: Dict[str, int], host_weights: Dict[str, np.ndarray]
    ) -> None:
        """Create the tables and the momentum on device.

        W is uniform(-init_bound, init_bound) per table, or ``host_weights[table]``
        ([num_embeddings, D]) where given, so a run can start from the same weights
        as another backend.
        """

        # float32 regardless of the requested dtype: JTE requires it, and under
        # JAX_ENABLE_X64 initializers default to float64.
        def uniform(bound: float) -> Any:
            def init(key: Any, shape: Any, dtype: Any = None) -> Any:
                return jax.random.uniform(key, shape, jnp.float32, -bound, bound)

            return init

        multiple = self._num_sc * self._world
        global_sizes = {
            f: -(-n // multiple) * multiple for f, n in global_sizes.items()
        }
        w_init = {
            sub.stack: uniform(self._tables[sub.table].init_bound)
            for subs in self._subs.values()
            for sub in subs
        }
        rows_sharding = NamedSharding(self._mesh, P(self._axis, None))
        width = self._world * self._num_sc
        specs = self._feature_specs(global_sizes, w_init)
        stacks: Dict[str, List[Any]] = {}
        for tspec in jax.tree.leaves(self._jte_embedding.get_table_specs(specs)):
            stacks.setdefault(tspec.setting_in_stack.stack_name, []).append(tspec)
        # Per stack: (shard size, shard rotation, row offset in shard).
        self._layout = {
            s.table_spec.name: (
                s.table_spec.stacked_table_spec.stack_vocab_size // width,
                s.table_spec.setting_in_stack.shard_rotation,
                s.table_spec.setting_in_stack.row_offset_in_shard,
            )
            for s in specs.values()
        }
        rngs = jax.random.split(jax.random.PRNGKey(0), width * len(stacks))
        for i, (stack, ts) in enumerate(sorted(stacks.items())):
            self.ev_w[stack] = self._jte_embedding._init_stacked_embedding_table(
                rng=rngs[i * width : (i + 1) * width],
                stack_name=stack,
                table_specs=ts,
                global_sharding=rows_sharding,
                sharding_axis=self._axis,
                num_sparsecore_per_device=self._num_sc,
            )
        # XLA drops an f32 -> f16 -> f32 round trip (excess precision), so without
        # the barrier the initial weights keep their f32 values;
        # RECIR_SPARSECORE_FP16_INIT_EXACT=1 rounds them to FP16 as intended.
        barrier = (
            jax.lax.optimization_barrier
            if os.environ.get("RECIR_SPARSECORE_FP16_INIT_EXACT", "0") == "1"
            else (lambda x: x)
        )
        for subs in self._subs.values():
            for sub in subs:
                if self._tables[sub.table].fp16:
                    ev = self.ev_w[sub.stack]
                    self.ev_w[sub.stack] = jax.jit(
                        lambda v: v._replace(
                            table=barrier(v.table.astype(jnp.float16)).astype(
                                jnp.float32
                            )
                        ),
                        donate_argnums=0,
                        out_shardings=_keep_formats(ev),
                    )(ev)
        vec_sharding = NamedSharding(self._mesh, P(self._axis))
        self.momentum = {
            stack: jax.jit(
                lambda n=v.table.shape[0]: jnp.zeros((n,), jnp.float32),
                out_shardings=vec_sharding,
            )()
            for stack, v in self.ev_w.items()
        }
        for table, weights in host_weights.items():
            self._load_host_weights(table, weights, global_sizes)
        for stack in self._uvm_stacks:
            self._uvm_init_stack(stack)
        if self._uvm_configs:
            self._uvm_server = WindowServer(
                self._uvm_configs,
                self._uvm_fds,
                int(os.environ.get("RECIR_UVM_THREADS", "16")),
            )
            for fd in self._uvm_fds:
                os.close(fd)
            self._uvm_fds = []
        logger.info(
            "[sparsecore] tables=%s stacks=%s",
            {t: [(s.start, s.rows) for s in subs] for t, subs in self._subs.items()},
            {
                s: (list(v.table.shape), str(v.table.dtype))
                for s, v in self.ev_w.items()
            },
        )

    def _local_order(self) -> List[Any]:
        """This host's devices in local-device order (`_global`'s block order)."""
        sharding = NamedSharding(self._mesh, P(self._axis))
        start = {}
        for d, idx in sharding.addressable_devices_indices_map((self._world,)).items():
            assert idx is not None
            start[d] = idx[0].start or 0
        return sorted(start, key=start.__getitem__)

    def _uvm_init_stack(self, stack: str) -> None:
        """Copy each local device's rows of ``stack`` to host memory (packed FP16)
        and replace the table with an empty HBM window."""
        sub = next(x for subs in self._subs.values() for x in subs if x.stack == stack)
        assert self._tables[sub.table].fp16, f"[uvm] {stack}: host rows are FP16"
        shard_size, rotation, offset = self._layout[stack]
        assert rotation == 0 and offset == 0, (stack, self._layout[stack])
        table = self.ev_w[stack].table
        rows, dim = table.shape[0] // self._world, table.shape[1]
        w_sc = min(uvm_rows("RECIR_UVM_WINDOW_ROWS", stack, 262144), shard_size)
        # Install inputs of one size every step: a new size compiles the install
        # program again, and stalls every host while one host compiles.
        cap = uvm_rows(
            "RECIR_UVM_INSTALL_CAP", stack, max(8192, _round_up(w_sc // 4, 4096))
        )
        # Fills of rows the previous install evicted (plans two steps ahead): a few
        # percent of the fills.
        prev_cap = bucket(
            uvm_rows("RECIR_UVM_PREV_CAP", stack, max(1024, cap // 16)), 16
        )
        self._uvm_caps[stack] = cap
        t0 = time.perf_counter()
        shards = device_order(table, self._local_order())
        shared = [host_rows(rows, dim // 2) for _ in shards]
        with ThreadPoolExecutor(len(shards)) as pool:
            hosts = list(pool.map(to_host_fp16, shards, [a for _, a in shared]))
        group = self._uvm_stacks.index(stack)
        for d, (fd, _) in enumerate(shared):
            self._uvm_pairs.append((stack, d))
            self._uvm_configs.append(
                WindowConfig(
                    rows, self._num_sc, shard_size, w_sc, dim // 2, group, cap, prev_cap
                )
            )
            self._uvm_fds.append(fd)
        self._uvm_hosts[stack] = hosts
        self._uvm_wsc[stack] = w_sc
        # In the table's (SparseCore) layout: the lookup, the Adagrad kernel and the
        # installs then use it without relayouts.
        self._uvm_layout[stack] = table.format.layout
        del table, shards
        self.ev_w[stack] = self.ev_w[stack]._replace(
            table=jax.jit(
                lambda: jnp.zeros(
                    (self._world * self._num_sc * w_sc, dim), jnp.float32
                ),
                out_shardings=Format(
                    self._uvm_layout[stack],
                    NamedSharding(self._mesh, P(self._axis, None)),
                ),
            )()
        )
        logger.info(
            "[uvm] %s: %d rows/device to host memory (%.1f GB/host) in %.1f s; window %d rows/shard (%.2f GiB/device)",
            stack,
            rows,
            sum(h.nbytes for h in hosts) / 1e9,
            time.perf_counter() - t0,
            w_sc,
            self._num_sc * w_sc * dim * 4 / 2**30,
        )

    def _uvm_local_mesh(self) -> Mesh:
        """This host's devices, for the window installs."""
        if self._uvm_mesh is None:
            self._uvm_mesh = Mesh(np.array(self._local_order()), (self._axis,))
        return self._uvm_mesh

    def _uvm_request(
        self,
        step: int,
        inputs: _HostInputs,
        sizes: Dict[str, Tuple[int, int]],
        ids: Dict[str, np.ndarray],
    ) -> None:
        """Send step ``step``'s window-stack rows to their owners and plan the
        owners' windows on the io thread (`_uvm_plan`). ``ids``: the step's host
        ids, which its lookup checks."""
        self._uvm_req_ids[step] = ids
        caps = self._host_plan(sizes)[1][1]
        stacks = tuple(self._uvm_stacks)
        key = tuple(caps[s] for s in stacks)
        request = self._uvm_requests.get(key)
        if request is None:
            world, axis = self._world, self._axis

            def to_owners(rows: Dict[str, jax.Array]) -> Dict[str, jax.Array]:
                return {
                    s: jax.lax.all_to_all(
                        r.reshape(world, caps[s]), axis, 0, 0
                    ).reshape(-1)
                    for s, r in rows.items()
                }

            request = self._uvm_requests[key] = jax.jit(
                jax.shard_map(
                    to_owners,
                    mesh=self._mesh,
                    in_specs=P(axis),
                    out_specs=P(axis),
                    check_vma=False,
                )
            )
        send_rows = inputs.exchange.result().send_rows
        received = request({s: send_rows[s] for s in stacks})
        devices = self._local_order()
        recv = []
        for stack in stacks:
            received[stack].copy_to_host_async()
            recv += device_order(received[stack], devices)
        evicted = self._uvm_evicted.popleft() if self._uvm_evicted else None
        assert self._uvm_exec is not None
        self._uvm_plans[step] = self._uvm_exec.submit(
            self._uvm_plan, step, recv, evicted
        )

    def _uvm_plan(
        self,
        step: int,
        recv: List[jax.Array],
        evicted: Optional[List[Tuple[jax.Array, int]]],
    ) -> Dict[str, Any]:
        """IO thread: hand the window server the requests of ``step`` and the last
        install's evicted rows, per (stack, local device); put the install inputs
        it returns on their devices and the replies in a global array per stack."""
        assert self._uvm_server is not None
        if self._uvm_io_cpus and os.sched_getaffinity(0) != self._uvm_io_cpus:
            # Also after the trainer moves its threads at the end of the first step.
            os.sched_setaffinity(0, self._uvm_io_cpus)
        t0 = time.perf_counter()
        requests = [np.asarray(x) for x in recv]
        # Per (stack, local device), as the configs: each stack's own row width.
        written = (
            None
            if evicted is None
            else [
                np.asarray(x).reshape(-1, config.width)[:n]
                for (x, n), config in zip(evicted, self._uvm_configs)
            ]
        )
        t1 = time.perf_counter()
        staged, stats = self._uvm_server.plan(step, requests, written)
        t2 = time.perf_counter()
        devices = self._local_order()
        local = len(devices)
        sharding = NamedSharding(self._uvm_local_mesh(), P(self._axis))
        out = {}
        for k, stack in enumerate(self._uvm_stacks):
            mine = staged[k * local : (k + 1) * local]
            # One call: a single batched transfer rather than one per device.
            parts = jax.device_put([x.packed for x in mine], list(devices))
            packed = jax.make_array_from_single_device_arrays(
                (local * parts[0].shape[0],), sharding, parts
            )
            reply = self._global(np.concatenate([x.reply for x in mine]))
            width = self._uvm_configs[k * local].width
            shape = (mine[0].cap, mine[0].prev_cap, width)
            out[stack] = (packed, [x.evicts for x in mine], reply, shape)
        st = self._uvm_stats
        st["d2h_ms"] += 1e3 * (t1 - t0)
        st["server_ms"] += 1e3 * (t2 - t1)
        st["h2d_ms"] += 1e3 * (time.perf_counter() - t2)
        for name, v in stats.items():
            st[name] += v
        st["fills"] += sum(x.fills for x in staged)
        st["evicts"] += sum(x.evicts for x in staged)
        st["plans"] += 1
        return out

    def _uvm_install(self, step: int) -> None:
        """Apply step ``step``'s plan to the windows (after the previous backward's
        update, by the windows' data dependence); the next plan writes back the
        rows that leave them."""
        planned = self._uvm_plans.pop(step).result()
        self._uvm_installed = step
        devices = self._local_order()
        mesh = self._uvm_local_mesh()
        local_sharding = NamedSharding(mesh, P(self._axis, None))
        flat_sharding = NamedSharding(mesh, P(self._axis))
        windows, prev_out, tables = {}, {}, {}
        for stack in planned:
            table = self.ev_w[stack].table
            tables[stack] = (table.shape, table.sharding)
            shards = device_order(table, devices)
            windows[stack] = jax.make_array_from_single_device_arrays(
                (len(devices) * shards[0].shape[0],) + table.shape[1:],
                local_sharding,
                shards,
            )
            prev = self._uvm_prev(stack, devices)
            prev_out[stack] = jax.make_array_from_single_device_arrays(
                (len(devices) * prev[0].shape[0],), flat_sharding, prev
            )
            del table, shards
        new, out = install_program(
            mesh,
            self._axis,
            tuple(planned),
            tuple(self._uvm_layout[s] for s in planned),
            tuple(v[3] for v in planned.values()),
        )(windows, {s: v[0] for s, v in planned.items()}, prev_out)
        del windows
        evicted = []
        self._uvm_replies = {}
        for stack, (_, counts, reply, _) in planned.items():
            shape, sharding = tables[stack]
            self.ev_w[stack] = self.ev_w[stack]._replace(
                table=jax.make_array_from_single_device_arrays(
                    shape, sharding, device_order(new[stack], devices)
                )
            )
            if any(counts):
                out[stack].copy_to_host_async()
            outs = device_order(out[stack], devices)
            self._uvm_prev_out[stack] = outs
            evicted += list(zip(outs, counts))
            self._uvm_replies[stack] = reply
        self._uvm_evicted.append(evicted)

    def _uvm_prev(self, stack: str, devices: List[Any]) -> List[jax.Array]:
        """The last install's evicted rows of ``stack`` per device (zeros of the
        install size before the first)."""
        prev = self._uvm_prev_out.get(stack)
        if prev is None:
            config = self._uvm_configs[self._uvm_stacks.index(stack) * len(devices)]
            size = self._uvm_caps[stack] * config.width
            prev = [jax.device_put(np.zeros((size,), np.uint32), d) for d in devices]
        return prev

    def _uvm_check_ids(self, step: int, host_ids: Dict[str, np.ndarray]) -> None:
        """Step ``step``'s plan must be for this lookup's ids: a plan for another
        batch's ids gives slots that do not match its CSR."""
        planned = self._uvm_req_ids.pop(step)
        if _same_arrays(planned, host_ids):
            return
        if planned.keys() == host_ids.keys() and all(
            np.array_equal(planned[f], host_ids[f]) for f in planned
        ):
            return
        with self._prefetch_lock:
            steps = [e[3] for e in self._prefetched]
        raise RuntimeError(
            f"[uvm] lookup {step}: its window plan was made for another batch's ids "
            f"(prefetched steps {steps}, step base {self._step_base})"
        )

    def _uvm_next_inputs(
        self, offset: int
    ) -> Optional[
        Tuple[_HostInputs, Dict[str, Tuple[int, int]], Dict[str, np.ndarray]]
    ]:
        """The prefetched host inputs, sizes and ids of the step ``offset`` after the
        current one, once the producer has prefetched them; None when the data ends
        before that step. Every host must plan the same steps (their requests are
        collectives), so a step that does not come in RECIR_UVM_NEXT_TIMEOUT
        seconds is an error rather than skipped."""
        t0 = time.perf_counter()
        deadline = time.monotonic() + self._uvm_wait
        with self._prefetch_cond:
            while True:
                entry = self._uvm_entry(offset)
                if entry is not None:
                    break
                end = self._prefetch_end
                if end is not None and (
                    self._step_base is None
                    or self._lookups + offset + self._step_base >= end
                ):
                    return None
                left = deadline - time.monotonic()
                if left <= 0:
                    raise RuntimeError(
                        f"[uvm] no host inputs of the step {offset} after lookup "
                        f"{self._lookups} in {self._uvm_wait:.0f} s: window stacks "
                        "need the preprocessing pipeline running at least "
                        "RECIR_UVM_AHEAD steps ahead (RECIR_PREPROC_LOOKAHEAD)"
                    )
                self._prefetch_cond.wait(left)
        ids, _, future, _ = entry
        self._uvm_stats["next_producer_ms"] += 1e3 * (time.perf_counter() - t0)
        return future.result(), self._sizes(ids), ids

    def _uvm_entry(self, offset: int) -> Any:
        """The prefetch entry of the step ``offset`` after the current one: by its
        step when the producer reports steps, else by position. The caller holds
        the prefetch lock."""
        if self._step_base is not None:
            want = self._lookups + offset + self._step_base
            for entry in self._prefetched:
                if entry[3] == want:
                    return entry
            if any(e[3] is not None and e[3] > want for e in self._prefetched):
                raise RuntimeError(
                    f"[uvm] the producer skipped step {want}, whose plan lookup "
                    f"{self._lookups} needs: its queue was full (raise the "
                    "preprocessing pipeline's capacity), or the step's padding "
                    "bucket had no compiled graph yet, so it is preprocessed inline "
                    "(compile every bucket's graph before the lookahead starts)"
                )
            return None
        return self._prefetched[offset - 1] if len(self._prefetched) >= offset else None

    def _uvm_before_lookup(
        self,
        inputs: _HostInputs,
        sizes: Dict[str, Tuple[int, int]],
        host_ids: Dict[str, np.ndarray],
    ) -> Dict[str, jax.Array]:
        """Install this step's window plan, after requesting it and those of the
        next ``ahead - 1`` steps if they were not yet; returns its replies."""
        step = self._lookups
        t0 = time.perf_counter()
        for j in range(step, step + self._uvm_ahead):
            if j in self._uvm_plans:
                continue
            later = (
                (inputs, sizes, host_ids)
                if j == step
                else self._uvm_next_inputs(j - step)
            )
            if later is None:
                break
            self._uvm_request(j, *later)
        self._uvm_check_ids(step, host_ids)
        self._uvm_install(step)
        self._uvm_stats["install_wait_ms"] += 1e3 * (time.perf_counter() - t0)
        return self._uvm_replies

    def _uvm_after_lookup(self) -> None:
        """Request the plan of the step ``ahead`` after this one: after the
        forward, so that waiting for its inputs does not hold the forward back."""
        step = self._lookups
        st = self._uvm_stats
        t0 = time.perf_counter()
        following = self._uvm_next_inputs(self._uvm_ahead)
        t1 = time.perf_counter()
        if following is not None:
            self._uvm_request(step + self._uvm_ahead, *following)
        st["next_wait_ms"] += 1e3 * (t1 - t0)
        st["request_ms"] += 1e3 * (time.perf_counter() - t1)
        if step % 100 and step > 3:
            return
        n = max(1.0, st["plans"])
        logger.info(
            "[uvm] lookup %d: per step (mean over %d): install wait %.1f ms, next inputs wait %.1f ms (producer %.1f), request %.1f ms; io thread: d2h %.1f ms, server %.1f ms (write-back %.1f, plan %.1f, stage %.1f), h2d %.1f ms; rows/host: fills %.0f (%.0f from the previous install), evicts %.0f",
            step,
            int(st["plans"]),
            st["install_wait_ms"] / n,
            st["next_wait_ms"] / n,
            st["next_producer_ms"] / n,
            st["request_ms"] / n,
            st["d2h_ms"] / n,
            st["server_ms"] / n,
            st["server_write_back_ms"] / n,
            st["server_plan_ms"] / n,
            st["server_stage_ms"] / n,
            st["h2d_ms"] / n,
            st["fills"] / n,
            st["server_prev_fills"] / n,
            st["evicts"] / n,
        )
        self._uvm_stats = collections.defaultdict(float)

    def _load_host_weights(
        self, table: str, weights: np.ndarray, global_sizes: Dict[str, int]
    ) -> None:
        specs = self._feature_specs(global_sizes, {})
        for sub in self._subs[table]:
            ts = next(
                s.table_spec for s in specs.values() if s.table_spec.name == sub.stack
            )
            ids = np.arange(sub.rows, dtype=np.int64)
            phys = np.asarray(
                self._jte_stacking.compute_physical_row_ids(
                    self._world * self._num_sc,
                    ts.stacked_table_spec.stack_vocab_size,
                    ts.setting_in_stack.shard_rotation,
                    ts.setting_in_stack.row_offset_in_shard,
                    ids,
                )
            )
            values = np.asarray(weights[sub.start : sub.start + sub.rows], np.float32)
            if self._tables[table].fp16:
                values = values.astype(np.float16).astype(np.float32)
            ev = self.ev_w[sub.stack]
            fmt = _keep_formats(ev)
            self.ev_w[sub.stack] = jax.jit(
                lambda v, r, x: v._replace(table=v.table.at[r].set(x)),
                donate_argnums=0,
                out_shardings=fmt,
            )(ev, jnp.asarray(phys, jnp.int32), jnp.asarray(values))

    def _program(
        self,
        sizes: Dict[str, Tuple[int, int]],
        pooling: Tuple[Tuple[str, int, bool], ...] = (),
    ) -> Any:
        with self._program_lock:
            return self._build_program(sizes, pooling)

    def _host_plan(self, sizes: Dict[str, Tuple[int, int]]) -> Any:
        """(specs, (stack features, exchange caps, layout)) of ``sizes``'
        programs, whatever their pooling: what the host inputs need."""
        key = tuple(sorted(sizes.items()))
        plan = self._host_plans.get(key)
        if plan is not None:
            return plan
        with self._program_lock:
            if key not in self._host_plans:
                self._host_plans[key] = self._build_host_plan(sizes)
            return self._host_plans[key]

    def _build_host_plan(self, sizes: Dict[str, Tuple[int, int]]) -> Any:
        world, num_sc = self._world, self._num_sc
        global_sizes = {f: padded * world for f, (_, padded) in sizes.items()}
        specs = self._feature_specs(global_sizes, {})
        layout = {}
        for s in specs.values():
            ts = s.table_spec
            layout[ts.name] = (
                ts.stacked_table_spec.stack_vocab_size // (world * num_sc),
                ts.setting_in_stack.shard_rotation,
                ts.setting_in_stack.row_offset_in_shard,
            )
        sub_of = {f: [s for s in specs if s.startswith(f + "@")] for f in sizes}
        stack_features = {
            stack: [
                f
                for f, subs in sub_of.items()
                if any(specs[s].table_spec.name == stack for s in subs)
            ]
            for stack in sorted(self.ev_w)
        }
        # Unique rows a device sends one owner; a device's rows spread evenly
        # over owners, so twice the mean (every position unique) leaves room for
        # skew. RECIR_SPARSECORE_EXCHANGE_CAP_SCALE shrinks it toward the logged
        # max exchange fill; the host refuses a step that would overflow.
        scale = float(os.environ.get("RECIR_SPARSECORE_EXCHANGE_CAP_SCALE", "1"))
        caps = {
            stack: _round_up(
                int(
                    scale
                    * (
                        2 * sum(sizes[f][1] for f in stack_features[stack]) // world
                        + 1024
                    )
                ),
                128,
            )
            for stack in stack_features
        }
        return specs, (stack_features, caps, layout)

    def _build_program(  # noqa: C901
        self,
        sizes: Dict[str, Tuple[int, int]],
        pooling: Tuple[Tuple[str, int, bool], ...],
    ) -> Any:
        """``sizes``: per feature, (positions, positions padded to JTE's
        per-device multiple); ``pooling``: the pooled features (`_pooling`)."""
        key = (tuple(sorted(sizes.items())), pooling)
        if key in self._programs:
            return self._programs[key]
        global_sizes = {f: padded * self._world for f, (_, padded) in sizes.items()}
        specs, plan = self._host_plan(sizes)
        stack_features, caps, layout = plan
        # The lookup reads window stacks from their HBM windows.
        lookup_specs = (
            self._feature_specs(global_sizes, {}, window=True)
            if self._uvm_stacks
            else specs
        )
        mesh, axis, world, num_sc = self._mesh, self._axis, self._world, self._num_sc
        jte = self._jte_embedding
        kw = {
            "global_device_count": world,
            "sharding_strategy": "MOD",
            "num_sc_per_device": num_sc,
        }
        stacks = sorted(self.ev_w)
        sub_of = {f: [s for s in specs if s.startswith(f + "@")] for f in sizes}
        sums = _summable_stacks(lookup_specs, sub_of)
        logger.info("[sparsecore] stacks summed before unstacking: %s", sums)

        fused_unstack = os.environ.get("RECIR_SPARSECORE_FUSED_UNSTACK", "0") == "1"
        bag_counts = {f: count for f, count, _ in pooling}
        bf16_features = frozenset(self._bf16_features)

        def out_dtype(f: str) -> Any:
            return jnp.bfloat16 if f in bf16_features else jnp.float32

        def remap_local(
            ids: Dict[str, jax.Array], replies: Dict[str, jax.Array]
        ) -> Dict[str, jax.Array]:
            """Window stacks: each CSR id is a request index plus one
            (`_request_ids`); the owners' replies say which window slot holds it.
            Its own program, so that libtpu offloads the gather (see _take_rows)."""
            out = {}
            for stack, reply in replies.items():
                cap = caps[stack]
                n = world * cap
                back = jax.lax.all_to_all(
                    reply.reshape(world, cap), axis, 0, 0
                ).reshape(-1)
                e = ids[stack]
                valid = (e >= 1) & (e <= n)
                # Other ids (JTE pads with 0) read distinct entries: SparseCore
                # serializes reads of one entry.
                spread = jnp.arange(e.shape[0], dtype=jnp.int32) & (
                    (1 << (n.bit_length() - 1)) - 1
                )
                out[stack] = jnp.where(valid, back[jnp.where(valid, e - 1, spread)], e)
            return out

        def fwd_local(csr: Any, ev_w: Any) -> Dict[str, jax.Array]:
            if fused_unstack:
                unique = _unique_activations(
                    jte, csr, ev_w, lookup_specs, sub_of, sums, world, num_sc
                )
                return {f: a.astype(out_dtype(f)) for f, a in unique.items()}
            acts = jte.tpu_sparse_dense_matmul(
                csr, ev_w, feature_specs=lookup_specs, **kw
            )
            out: Dict[str, jax.Array] = {}
            for f, subs in sub_of.items():
                total = acts[subs[0]]
                for s in subs[1:]:
                    total = total + acts[s]
                out[f] = total.astype(out_dtype(f))
            return out

        def expand_local(
            unique: Dict[str, jax.Array],
            slots: Dict[str, jax.Array],
            bags: Dict[str, jax.Array],
            weights: Dict[str, jax.Array],
        ) -> Dict[str, jax.Array]:
            return {
                f: (
                    _pool_rows(
                        _take_rows(u, slots[f]),
                        bags[f],
                        weights.get(f),
                        bag_counts[f],
                    ).astype(u.dtype)
                    if f in bag_counts
                    else _take_rows(u, slots[f])
                )
                for f, u in unique.items()
            }

        batch = P(axis)
        lookup_unique = jax.jit(
            jax.shard_map(
                fwd_local,
                mesh=mesh,
                in_specs=(batch, batch),
                out_specs=batch,
                check_vma=False,
            )
        )
        # Its own program, so that libtpu offloads the gather (see _take_rows).
        expand = jax.jit(
            jax.shard_map(
                expand_local,
                mesh=mesh,
                in_specs=(batch, batch, batch, batch),
                out_specs=batch,
                check_vma=False,
            ),
            out_shardings=NamedSharding(mesh, P(axis, None)),
        )
        remap = jax.jit(
            jax.shard_map(
                remap_local,
                mesh=mesh,
                in_specs=(batch, batch),
                out_specs=batch,
                check_vma=False,
            )
        )

        def fwd(
            csr: Any,
            ev_w: Any,
            slots: Dict[str, jax.Array],
            bags: Dict[str, jax.Array],
            weights: Dict[str, jax.Array],
            replies: Optional[Dict[str, jax.Array]] = None,
        ) -> Dict[str, jax.Array]:
            """``bags`` / ``weights``: the pooled features' (`_Bags`);
            ``replies``: each window stack's install reply."""
            if replies:
                m = csr.sparse_dense_matmul_input
                ids = remap({s: m.lhs_embedding_ids[s] for s in replies}, replies)
                csr = csr.replace(
                    sparse_dense_matmul_input=m._replace(
                        lhs_embedding_ids={**m.lhs_embedding_ids, **ids}
                    )
                )
            return expand(lookup_unique(csr, ev_w), slots, bags, weights)

        # The transfer is bf16 when the ring-shift exchange is (the baseline's
        # setting); rows are summed before it and accumulated after it in f32.
        transfer = (
            jnp.bfloat16
            if os.environ.get("RECIR_RINGSHIFT_EXCHANGE_BF16", "0") == "1"
            else jnp.float32
        )
        ragged = os.environ.get("RECIR_SPARSECORE_RAGGED_EXCHANGE", "0") == "1"

        def exchange_update(
            stack: str,
            g: jax.Array,
            dest: jax.Array,
            send_rows: jax.Array,
            lr: jax.Array,
            table: jax.Array,
            mom: jax.Array,
            rounding_key: Optional[jax.Array],
            reply: Optional[jax.Array],
        ) -> Any:
            cap, dim = caps[stack], g.shape[1]
            if sorted_segment_sum_enabled():
                # Ragged, the sums come in the rows' transfer layout.
                send = sorted_segment_sum(
                    g,
                    dest,
                    world * cap,
                    scale=self._grad_scale,
                    out_dtype=transfer,
                    block_rows=_SEGMENT_ROWS,
                    lane_tiles=ragged and transfer == jnp.bfloat16 and dim % 128 == 0,
                )
            else:
                send = jnp.zeros((world * cap + 1, dim), jnp.float32)
                send = send.at[dest].add(
                    self._grad_scale * g.astype(jnp.float32), indices_are_sorted=True
                )
                send = send[:-1].astype(transfer)
            recv = _send_to_owners(send, send_rows, world, cap, axis, ragged)
            recv = recv.reshape(recv.shape[0], dim)
            recv_rows = jax.lax.all_to_all(
                send_rows.reshape(world, cap), axis, 0, 0
            ).reshape(-1)
            table_rows = None
            if reply is not None:
                # The window row of each received row: its shard's slot `reply`.
                shard_size, w_sc = layout[stack][0], self._uvm_wsc[stack]
                table_rows = jnp.where(
                    recv_rows >= 0, (recv_rows // shard_size) * w_sc + reply, -1
                )
            return rowwise_adagrad_update(
                recv_rows,
                recv.astype(jnp.float32),
                table,
                mom,
                lr,
                self._eps,
                rounding_key,
                table_rows=table_rows,
                weight_decay=self._weight_decay,
            )

        fp16_stacks = {
            sub.stack
            for subs in self._subs.values()
            for sub in subs
            if self._tables[sub.table].fp16
        }

        groups: Dict[Tuple[str, ...], List[str]] = {}
        for stack in stacks:
            groups.setdefault(tuple(stack_features[stack]), []).append(stack)
        # A pair sorted together shares one array of sorted gradients.
        grads_of = {stack: stack for stack in stacks}
        for group in groups.values():
            if len(group) == 2 and sorted_segment_sum_enabled():
                grads_of[group[1]] = group[0]

        def sort_local(
            grads: Dict[str, jax.Array],
            dest: Dict[str, jax.Array],
            bags: Dict[str, jax.Array],
            weights: Dict[str, jax.Array],
        ) -> Tuple[Dict[str, jax.Array], Dict[str, jax.Array]]:
            """Each stack's position gradients and send-buffer slots, ordered by
            slot. A sorted scatter-add takes half the time of an unsorted one, and
            the stable sort keeps the order in which rows sharing a slot are summed.
            The sub-tables of one table see the same positions, so with
            RECIR_SORTED_SEGMENT_SUM=1 a pair of them is sorted once (`_sort_pair`).
            A pooled feature's bag gradients first fan out to its positions."""
            grads = {
                f: _fan_out(g, bags[f], weights.get(f)) if f in bag_counts else g
                for f, g in grads.items()
            }
            sorted_grads, sorted_dest = {}, {}
            for features, group in groups.items():
                splits = np.cumsum([grads[f].shape[0] for f in features])[:-1]
                # bf16 gradients (the f32 lookup output cast to bf16 in the
                # model) stay bf16 until the segment sums, which add in f32.
                parts = [grads[f] for f in features]
                dtype = (
                    jnp.bfloat16
                    if all(p.dtype == jnp.bfloat16 for p in parts)
                    else jnp.float32
                )
                tile = 16 if dtype == jnp.bfloat16 else 8
                g = _stack_rows([p.astype(dtype) for p in parts], 0.0, tile)
                slots = {
                    s: _stack_rows(jnp.split(dest[s], splits), world * caps[s], tile)
                    for s in group
                }
                if len(group) == 2 and sorted_segment_sum_enabled():
                    a, b = group
                    rows, ids = _sort_pair(
                        slots[a], slots[b], world * caps[a], world * caps[b]
                    )
                    sorted_grads[a] = _take_rows(g, rows)
                    sorted_dest.update(zip(group, ids))
                    continue
                for s in group:
                    sorted_dest[s], order = _sort_by_slot(slots[s])
                    sorted_grads[s] = _take_rows(g, order)
            return sorted_grads, sorted_dest

        def exchange_local(
            sorted_grads: Dict[str, jax.Array],
            sorted_dest: Dict[str, jax.Array],
            send_rows: Dict[str, jax.Array],
            lr: jax.Array,
            counter: jax.Array,
            ev_w: Any,
            mom: Any,
            replies: Dict[str, jax.Array],
        ) -> Any:
            new_w, new_m = dict(ev_w), dict(mom)
            device = jax.lax.axis_index(axis).astype(jnp.int32)
            previous: Optional[str] = None
            for stream, stack in enumerate(stacks):
                rounding_key = (
                    fp16_rounding_key(counter, stream, device)
                    if stack in fp16_stacks
                    else None
                )
                # A stack's rows wait for the previous stack's SparseCore update,
                # which then runs while the TensorCore sums and sends this stack's
                # gradients. SparseCore runs its calls in issue order, and XLA
                # otherwise issues this stack's row gathers first, which wait for
                # its gradient all-to-all and hold up the previous update.
                rows = send_rows[stack]
                if previous is not None:
                    rows, w, m = jax.lax.optimization_barrier(
                        (rows, new_w[previous].table, new_m[previous])
                    )
                    new_w[previous] = new_w[previous]._replace(table=w)
                    new_m[previous] = m
                w, m = exchange_update(
                    stack,
                    sorted_grads[grads_of[stack]],
                    sorted_dest[stack],
                    rows,
                    lr,
                    ev_w[stack].table,
                    mom[stack],
                    rounding_key,
                    replies.get(stack),
                )
                new_w[stack], new_m[stack] = ev_w[stack]._replace(table=w), m
                previous = stack
            return new_w, new_m

        # Its own program, so that libtpu offloads the gather (see _take_rows).
        sort = jax.jit(
            jax.shard_map(
                sort_local,
                mesh=mesh,
                in_specs=(batch, batch, batch, batch),
                out_specs=batch,
                check_vma=False,
            )
        )
        exchange = jax.jit(
            jax.shard_map(
                exchange_local,
                mesh=mesh,
                in_specs=(batch, batch, batch, P(), P(), batch, batch, batch),
                out_specs=batch,
                check_vma=False,
            ),
            donate_argnums=(5, 6),
            out_shardings=_keep_formats((self.ev_w, self.momentum)),
        )

        def bwd(
            grads: Dict[str, jax.Array],
            dest: Dict[str, jax.Array],
            bags: Dict[str, jax.Array],
            weights: Dict[str, jax.Array],
            *rest: Any,
            replies: Optional[Dict[str, jax.Array]] = None,
        ) -> Any:
            """``replies``: each window stack's install reply."""
            return exchange(*sort(grads, dest, bags, weights), *rest, replies or {})

        # The sort and the exchange as one function, for `overlap_companion`:
        # libtpu still offloads the sort's gathers next to the exchange's
        # SparseCore kernels (it does not next to a lookup).
        self._merged_bwd[key] = jax.shard_map(
            lambda g, d, b, w, *r: exchange_local(*sort_local(g, d, b, w), *r),
            mesh=mesh,
            in_specs=(batch,) * 5 + (P(), P(), batch, batch, batch),
            out_specs=batch,
            check_vma=False,
        )

        self._programs[key] = (specs, fwd, bwd, plan)
        return self._programs[key]

    def _global(self, local: np.ndarray) -> jax.Array:
        """This host's per-device blocks (local-device order) -> a batch-sharded global array."""
        sharding = NamedSharding(self._mesh, P(self._axis) if local.ndim else P())
        shape = (local.shape[0] * self._hosts,) + local.shape[1:] if local.ndim else ()
        return jax.make_array_from_process_local_data(sharding, local, shape)

    def _sizes(self, host_ids: Dict[str, np.ndarray]) -> Dict[str, Tuple[int, int]]:
        # JTE splits each device's batch evenly over its SparseCores. With whole
        # 8-row tiles per SparseCore, XLA merges their activations without shifting
        # every row.
        sizes = {}
        for f, a in host_ids.items():
            n = a.size // self._local_devices
            sizes[f] = (n, _round_up(n, 8 * self._num_sc))
        return sizes

    def prefetch(
        self, host_ids: Dict[str, np.ndarray], step: Optional[int] = None
    ) -> None:
        """Start building ``lookup``'s host inputs for ``host_ids`` on a worker;
        the ``lookup`` of the same arrays then waits for them rather than
        building them itself. Does nothing for sizes no lookup has seen yet,
        unless there are window stacks, whose plans need every step's inputs
        early. ``step``: the producer's step for ``host_ids``, if it numbers them;
        its steps come in order.
        """
        sizes = self._sizes(host_ids)
        if (
            tuple(sorted(sizes.items())) not in self._host_plans
            and not self._uvm_stacks
        ):
            return
        specs, exchange = self._host_plan(sizes)
        with self._prefetch_lock:
            if self._prefetcher is None:
                self._prefetcher = ThreadPoolExecutor(
                    self._host_process_count if self._host_process_enabled else 1,
                    thread_name_prefix="sparsecore-prefetch",
                )
            build = self._host_inputs
            if self._host_process_enabled:
                if not self._host_processes:
                    self._host_processes = [
                        HostInputProcess() for _ in range(self._host_process_count)
                    ]
                process = self._host_processes[
                    self._prefetches % self._host_process_count
                ]
                build = functools.partial(self._remote_host_inputs, process)
            self._prefetches += 1
            future = self._prefetcher.submit(build, host_ids, sizes, specs, exchange)
            # An entry holds its ids, so their memory cannot be reused by other
            # ids while it can still match a lookup. Without steps, the entries
            # that can still match are the step being looked up and every step
            # the producer may run ahead of it, never fewer than the three this
            # has always kept. With steps, a lookup drops the entries up to its
            # own (`_take_prefetched`), so those left are the producer's
            # lookahead; the bound only guards against entries that never match.
            keep = max(2, _preproc_lookahead()) if step is None else _MAX_PREFETCHED - 1
            self._prefetched = [
                *self._prefetched[-keep:],
                (host_ids, _edge_ids(host_ids), future, step),
            ]
            self._prefetch_cond.notify_all()

    def end_prefetch(self, step: int) -> None:
        """The producer has no data for ``step`` and later steps: no ``prefetch``
        will come for them."""
        with self._prefetch_lock:
            if self._prefetch_end is None or step < self._prefetch_end:
                self._prefetch_end = step
            self._prefetch_cond.notify_all()

    def _take_prefetched(
        self, host_ids: Dict[str, np.ndarray]
    ) -> Tuple[Optional[_HostInputs], Optional[int]]:
        """``host_ids``' prefetched host inputs and the producer's step for them;
        None for either if not prefetched or not numbered."""
        with self._prefetch_lock:
            match = next(
                (
                    i
                    for i, (ids, edges, _, _) in enumerate(self._prefetched)
                    if _same_arrays(ids, host_ids) and _same_edge_ids(edges, host_ids)
                ),
                None,
            )
            if match is None:
                return None, None
            _, _, future, step = self._prefetched.pop(match)
            if step is not None:
                # Entries of this step or earlier ones can no longer match.
                self._prefetched = [
                    e for e in self._prefetched if e[3] is None or e[3] > step
                ]
        return future.result(), step

    def lookup(
        self,
        host_ids: Dict[str, np.ndarray],
        bags: Optional[Dict[str, np.ndarray]] = None,
        weights: Optional[Dict[str, np.ndarray]] = None,
    ) -> List[jax.Array]:
        """Forward. ``host_ids``: this host's ids per feature, flat in local-device order.

        Returns one batch-sharded [global positions, D] activation per feature, in
        ``host_ids`` order, and keeps what the backward needs. A feature in
        ``bags`` (each bag's length, flat in local-device order, as many bags per
        device) is pooled instead: [global bags, D] sums of its positions' rows,
        each times its ``weights`` entry (flat as ``host_ids``) where given.
        """
        if not self.ev_w:
            raise RuntimeError("SparseCoreRowwiseTables.initialize() must run first")
        sizes = self._sizes(host_ids)
        pooled = self._bags(sizes, bags or {}, weights or {})
        specs, fwd, _, exchange = self._program(sizes, _pooling(pooled))
        inputs, producer_step = self._take_prefetched(host_ids)
        if inputs is None:
            inputs = self._host_inputs(host_ids, sizes, specs, exchange)
        self._lookups += 1
        if producer_step is not None:
            self._step_base = producer_step - self._lookups
        if self._lookups <= 3 or self._lookups % 100 == 0:
            stats = inputs.stats
            logger.info(
                "[sparsecore] lookup %d: max ids / unique ids per partition %s (limit %s); max exchange fill %.3f",
                self._lookups,
                {
                    stack: (
                        int(np.max(stats.max_ids_per_partition[stack])),
                        int(np.max(stats.max_unique_ids_per_partition[stack])),
                    )
                    for stack in stats.max_ids_per_partition
                },
                {s: limits[0] for s, limits in self._stack_limits.items()}
                or self._limits[0],
                self._exchange_fill,
            )
        self._step_inputs = (sizes, inputs.exchange, pooled)
        self._pending = {}
        self._overlap_done = False
        index = {f: b.index for f, b in pooled.items()}
        weight = {f: b.weights for f, b in pooled.items() if b.weights is not None}
        if not self._uvm_stacks:
            acts = fwd(inputs.csr, self.ev_w, inputs.slots, index, weight)
            return [acts[f] for f in host_ids]
        replies = self._uvm_before_lookup(inputs, sizes, host_ids)
        acts = fwd(inputs.csr, self.ev_w, inputs.slots, index, weight, replies)
        self._uvm_after_lookup()
        return [acts[f] for f in host_ids]

    def _bags(
        self,
        sizes: Dict[str, Tuple[int, int]],
        bags: Dict[str, np.ndarray],
        weights: Dict[str, np.ndarray],
    ) -> Dict[str, _Bags]:
        if not set(weights) <= set(bags):
            raise ValueError(
                f"weights for unpooled features {set(weights) - set(bags)}"
            )
        out = {}
        for f, lengths in bags.items():
            index = _bag_index(lengths, self._local_devices, sizes[f][0])
            weight = weights.get(f)
            out[f] = _Bags(
                count=lengths.size // self._local_devices,
                index=self._global(index),
                weights=(
                    None
                    if weight is None
                    else self._global(weight.astype(np.float32, copy=False))
                ),
            )
        return out

    def _out_rows(
        self, f: str, sizes: Dict[str, Tuple[int, int]], pooled: Dict[str, _Bags]
    ) -> int:
        """Rows of feature ``f``'s global activation (and gradient)."""
        per_device = pooled[f].count if f in pooled else sizes[f][0]
        return per_device * self._world

    def _feature_subs(
        self, host_ids: Dict[str, np.ndarray]
    ) -> Dict[str, List[_SubTable]]:
        return {f: self._subs[self._feature_table[f]] for f in host_ids}

    def _host_inputs(
        self,
        host_ids: Dict[str, np.ndarray],
        sizes: Dict[str, Tuple[int, int]],
        specs: Any,
        exchange: Any,
    ) -> _HostInputs:
        """The CSR input, slots and exchange layout of ``host_ids``, on device."""
        local, world, num_sc = self._local_devices, self._world, self._num_sc
        subs = self._feature_subs(host_ids)
        # Per-device work runs in worker threads: the main thread shares the GIL
        # with the input pipeline's producer thread.
        indices, values, shapes, slots, per_device = _coo_inputs(
            host_ids, sizes, subs, local, num_sc, self._pool
        )
        # The exchange layout is the backward's: it is built while this thread
        # builds the forward's CSR input.
        layouts = [
            self._pool.submit(_exchange_layout, *job)
            for job in _exchange_jobs(per_device, exchange, subs, world, num_sc, local)
        ]
        with self._prefetch_lock:
            if self._collector is None:
                self._collector = ThreadPoolExecutor(
                    1, thread_name_prefix="sparsecore-exchange"
                )
            exchange_inputs = self._collector.submit(
                self._exchange_inputs, list(exchange[0]), layouts
            )
        if self._uvm_stacks:
            _request_ids(
                values,
                per_device,
                [f.result() for f in layouts],
                exchange,
                subs,
                self._uvm_stacks,
                local,
                world,
                num_sc,
            )
        csr, stats = _preprocess(
            self._jte_embedding, indices, values, shapes, specs, local, world, num_sc
        )
        return _HostInputs(
            csr=jax.tree.map(self._global, csr),
            slots={f: self._global(v) for f, v in slots.items()},
            exchange=exchange_inputs,
            stats=stats,
        )

    def _remote_host_inputs(
        self,
        process: HostInputProcess,
        host_ids: Dict[str, np.ndarray],
        sizes: Dict[str, Tuple[int, int]],
        specs: Any,
        exchange: Any,
    ) -> _HostInputs:
        """`_host_inputs`, its arrays built by the host-input process ``process``."""
        csr, stats, slots, dest, send_rows, fill = process.build(
            tuple(sorted(sizes.items())),
            lambda: (
                sizes,
                self._feature_subs(host_ids),
                specs,
                exchange,
                self._local_devices,
                self._world,
                self._num_sc,
                list(self._uvm_stacks),
                self._jte_embedding.__name__,
            ),
            host_ids,
        )
        exchange_inputs: Future[_ExchangeInputs] = Future()
        out = _HostInputs(
            csr=jax.tree.map(self._global, csr),
            slots={f: self._global(v) for f, v in slots.items()},
            exchange=exchange_inputs,
            stats=stats,
        )
        exchange_inputs.set_result(
            _ExchangeInputs(
                dest={s: self._global(v) for s, v in dest.items()},
                send_rows={s: self._global(v) for s, v in send_rows.items()},
                fill=fill,
            )
        )
        return out

    def _exchange_inputs(
        self,
        stacks: List[str],
        layouts: List[Future[Tuple[np.ndarray, np.ndarray, float, List[np.ndarray]]]],
    ) -> _ExchangeInputs:
        """Each stack's per-device exchange layouts (stack-major, as submitted),
        concatenated and put on device."""
        dest, send_rows, fill = _join_exchange(
            stacks, [f.result() for f in layouts], self._local_devices
        )
        return _ExchangeInputs(
            dest={s: self._global(v) for s, v in dest.items()},
            send_rows={s: self._global(v) for s, v in send_rows.items()},
            fill=fill,
        )

    def bf16_outputs(self, features: Sequence[str]) -> None:
        """The features whose lookup outputs are bf16: the model only uses them
        cast to bf16, so the lookup casts its f32 sums before expanding them to
        positions."""
        if set(features) != getattr(self, "_bf16_features", set()):
            self._bf16_features = set(features)
            self._programs.clear()
            logger.info(f"[sparsecore] bf16 lookup outputs: {sorted(features)}")

    def expect_gradients(self, indices: Sequence[int]) -> None:
        """The lookup outputs (``lookup`` order) the step delivers gradients for; an
        output the loss does not use gets none and counts as a zero gradient."""
        self._expected = set(indices)

    def backward(self, grad: Any, index: int) -> None:
        """Gradient of lookup output ``index``; updates once every expected gradient is in."""
        if self._step_inputs is None:
            raise RuntimeError("backward() without a preceding lookup()")
        self._pending[index] = grad
        expected = (
            self._expected
            if self._expected is not None
            else set(range(len(self._step_inputs[0])))
        )
        if not expected <= set(self._pending):
            return
        try:
            # The exchange layout is built on a pool thread, so its overflow
            # surfaces here rather than pre-flight; leaving the step's state
            # behind would fold the next step's gradients into this one's.
            if getattr(self, "_overlap_done", False):
                # The gradients' program already applied them (`overlap_companion`).
                self._overlap_done = False
            else:
                self._apply(self._pending)
        finally:
            self._pending = {}
            self._step_inputs = None

    def overlap_companion(
        self, grad_indices: Tuple[int, ...]
    ) -> Optional[companion_lib.Companion]:
        """This step's update as a companion of the program that outputs
        gradients ``grad_indices`` (`recir.lowering.companion`); None before a
        lookup, or if the step expects a gradient that program does not output
        (`backward` then applies the update). A lookup output without an
        expected gradient gets zeros, as in `_apply`."""
        if self._step_inputs is None or self._overlap_done:
            return None
        sizes, exchange_future, pooled = self._step_inputs
        expected = (
            self._expected if self._expected is not None else set(range(len(sizes)))
        )
        if not expected <= set(grad_indices):
            if not getattr(self, "_warned_split_gradients", False):
                logger.warning(
                    "[sparsecore] gradients %s are not all in one program (it"
                    " outputs %s); not overlapping the update",
                    sorted(expected),
                    list(grad_indices),
                )
                self._warned_split_gradients = True
            return None
        exchange = exchange_future.result()
        self._exchange_fill = max(self._exchange_fill, exchange.fill)
        merged = self._merged_bwd[(tuple(sorted(sizes.items())), _pooling(pooled))]
        shapes = [
            (
                f,
                self._out_rows(f, sizes, pooled),
                self._tables[self._feature_table[f]].embedding_dim,
            )
            for f in sizes
        ]

        def update(grads: Tuple[Any, ...], *args: Any) -> Any:
            given = dict(zip(grad_indices, grads))
            full = {
                f: given[i] if i in given else jnp.zeros((rows, dim), jnp.float32)
                for i, (f, rows, dim) in enumerate(shapes)
            }
            return merged(full, *args)

        lr = np.float32(self._lr())
        counter = np.int32(self._rounding_counter)
        self._rounding_counter = (self._rounding_counter + 1) % (2**31)
        replies = self._uvm_replies if self._uvm_stacks else {}
        return companion_lib.Companion(
            key=(
                "sparsecore-backward",
                id(self),
                tuple(sorted(sizes.items())),
                _pooling(pooled),
                grad_indices,
            ),
            fn=update,
            args=(
                exchange.dest,
                {f: b.index for f, b in pooled.items()},
                {f: b.weights for f, b in pooled.items() if b.weights is not None},
                exchange.send_rows,
                lr,
                counter,
                self.ev_w,
                self.momentum,
                replies or {},
            ),
            donate=(6, 7),
            out_shardings=_keep_formats((self.ev_w, self.momentum)),
            on_result=self._overlap_ran,
        )

    def _apply(self, pending: Dict[int, Any]) -> None:
        sizes, exchange_future, pooled = self._step_inputs
        exchange = exchange_future.result()
        self._exchange_fill = max(self._exchange_fill, exchange.fill)
        grads = {}
        for i, f in enumerate(sizes):
            grad = pending.get(i)
            if grad is None:
                shape = (
                    self._out_rows(f, sizes, pooled),
                    self._tables[self._feature_table[f]].embedding_dim,
                )
                grad = self._zero_grads.get(shape)
                if grad is None:
                    grad = self._zero_grads[shape] = jax.jit(
                        lambda shape=shape: jnp.zeros(shape, jnp.float32),
                        out_shardings=NamedSharding(self._mesh, P(self._axis, None)),
                    )()
            elif not isinstance(grad, jax.Array):
                # The compiled step's last train step returns torch tensors (host copies).
                if not self._warned_host_grad:
                    logger.warning(
                        "[sparsecore] gradient arrived as %s; copying it to device",
                        type(grad).__name__,
                    )
                    self._warned_host_grad = True
                grad = self._global(grad.detach().float().cpu().numpy())
            grads[f] = grad
        if not self._logged_grad_type:
            logger.info(
                "[sparsecore] gradients arrive as %s, sharded %s",
                sorted({type(g).__name__ for g in pending.values()}),
                sorted({str(getattr(g, "sharding", None)) for g in pending.values()}),
            )
            self._logged_grad_type = True
        _, _, bwd, _ = self._program(sizes, _pooling(pooled))
        # Host scalars: made with jnp, each would be a program on the default
        # device, queued behind the step, whose output the exchange on every other
        # device would wait for.
        lr = np.float32(self._lr())
        counter = np.int32(self._rounding_counter)
        self._rounding_counter = (self._rounding_counter + 1) % (2**31)
        self.ev_w, self.momentum = bwd(
            grads,
            exchange.dest,
            {f: b.index for f, b in pooled.items()},
            {f: b.weights for f, b in pooled.items() if b.weights is not None},
            exchange.send_rows,
            lr,
            counter,
            self.ev_w,
            self.momentum,
            replies=self._uvm_replies if self._uvm_stacks else None,
        )

    @property
    def rounding_counter(self) -> int:
        return self._rounding_counter

    @rounding_counter.setter
    def rounding_counter(self, value: int) -> None:
        self._rounding_counter = int(value) % (2**31)

    def block_rows(self, table: str) -> int:
        """Rows of each device's block of ``table`` in id order: the table padded to
        a multiple of the device count, split evenly in device order."""
        return _round_up(self._tables[table].num_embeddings, self._world) // self._world

    def _host_positions(self, sharding: NamedSharding, rows: int) -> List[int]:
        """This host's devices' positions in the mesh's batch order, ascending."""
        starts = []
        for idx in sharding.addressable_devices_indices_map(
            (self._world * rows,)
        ).values():
            assert idx is not None
            starts.append((idx[0].start or 0) // rows)
        positions = sorted(starts)
        assert positions == list(range(positions[0], positions[0] + len(positions)))
        return positions

    def _block_programs(
        self, stack: str, dim: int, chunk: int, out_dtype: Any
    ) -> Tuple[Any, Any]:
        """(export, import) for one stack: each moves one chunk of every device's
        id-order block between it and the stack's SparseCore layout. Export
        produces ``out_dtype``; import takes the dtype it is given."""
        key = ("block", stack, dim, chunk, np.dtype(out_dtype).name)
        if key in self._programs:
            return self._programs[key]
        owner_rows, assemble, receive = self._block_steps(stack, chunk)
        axis = self._axis

        def export_local(table: jax.Array, ranges: jax.Array) -> jax.Array:
            table = table.reshape(table.shape[0], -1)
            rows, ok = owner_rows(ranges)
            rows = jnp.clip(rows, 0, table.shape[0] - 1)
            send = jnp.where(ok[..., None], table[rows], 0).astype(out_dtype)
            return assemble(send, ranges)

        def import_local(
            table: jax.Array, block: jax.Array, ranges: jax.Array
        ) -> jax.Array:
            flat = table.reshape(table.shape[0], -1)
            recv, rows, ok = receive(block, ranges)
            rows = jnp.where(ok, rows, flat.shape[0]).reshape(-1)
            flat = flat.at[rows].set(
                recv.reshape(-1, flat.shape[1]).astype(flat.dtype), mode="drop"
            )
            return flat.reshape(table.shape)

        batch = P(axis)
        export = jax.jit(
            jax.shard_map(
                export_local,
                mesh=self._mesh,
                in_specs=(batch, P()),
                out_specs=batch,
                check_vma=False,
            )
        )
        import_ = jax.jit(
            jax.shard_map(
                import_local,
                mesh=self._mesh,
                in_specs=(batch, batch, P()),
                out_specs=batch,
                check_vma=False,
            ),
            donate_argnums=0,
            out_shardings=_keep_formats(
                self.momentum[stack] if dim == 1 else self.ev_w[stack].table
            ),
        )
        self._programs[key] = (export, import_)
        return self._programs[key]

    def _block_steps(self, stack: str, chunk: int) -> Tuple[Any, Any, Any]:
        """The per-device halves of moving one chunk of every device's id-order
        block between it and ``stack``'s SparseCore layout (for `shard_map`):

        - ``owner_rows(ranges)``: as a SparseCore owner, the local rows each block
          device's chunk needs, [world, num_sc, cap], and which exist;
        - ``assemble(send, ranges)``: all-to-all the owners' rows (in that order)
          and place them in my chunk;
        - ``receive(block, ranges)``: send my chunk's rows to their owners; as an
          owner, the rows received and their local rows (``owner_rows``')."""
        world, num_sc, axis = self._world, self._num_sc, self._axis
        shards = world * num_sc
        shard_size, rotation, offset = self._layout[stack]
        cap = -(-chunk // shards) + 1
        own = jnp.arange(num_sc, dtype=jnp.int32)
        every = jnp.arange(world, dtype=jnp.int32)[:, None] * num_sc + own

        def owner_rows(ranges: jax.Array) -> Tuple[jax.Array, jax.Array]:
            me = jax.lax.axis_index(axis).astype(jnp.int32)
            u, ok = _progressions(
                ranges[:, None, 0],
                ranges[:, None, 1],
                jnp.mod(me * num_sc + own - rotation, shards)[None, :],
                shards,
                cap,
            )
            return own[None, :, None] * shard_size + u // shards + offset, ok

        def block_positions(ranges: jax.Array) -> Tuple[jax.Array, jax.Array]:
            me = jax.lax.axis_index(axis).astype(jnp.int32)
            lo, hi, pos0 = ranges[me, 0], ranges[me, 1], ranges[me, 2]
            u, ok = _progressions(
                lo, hi, jnp.mod(every - rotation, shards), shards, cap
            )
            return pos0 + u - lo, ok

        def assemble(send: jax.Array, ranges: jax.Array) -> jax.Array:
            dim = send.shape[-1]
            recv = jax.lax.all_to_all(send, axis, 0, 0)
            pos, ok = block_positions(ranges)
            pos = jnp.where(ok, pos, chunk).reshape(-1)
            out = jnp.zeros((chunk + 1, dim), send.dtype)
            return out.at[pos].set(recv.reshape(-1, dim))[:chunk]

        def receive(
            block: jax.Array, ranges: jax.Array
        ) -> Tuple[jax.Array, jax.Array, jax.Array]:
            pos, ok = block_positions(ranges)
            send = jnp.where(ok[..., None], block[jnp.clip(pos, 0, chunk - 1)], 0)
            recv = jax.lax.all_to_all(send, axis, 0, 0)
            rows, ok = owner_rows(ranges)
            return recv, rows, ok

        return owner_rows, assemble, receive

    def _uvm_block_programs(self, stack: str, chunk: int) -> Tuple[Any, Any, Any]:
        """`_block_steps` as programs, for window stacks, whose rows are in host
        memory: (owner rows, assemble, receive)."""
        key = ("uvm-block", stack, chunk)
        if key not in self._programs:
            owner_rows, assemble, receive = self._block_steps(stack, chunk)
            batch = P(self._axis)

            def program(fn: Any, in_specs: Any) -> Any:
                return jax.jit(
                    jax.shard_map(
                        fn,
                        mesh=self._mesh,
                        in_specs=in_specs,
                        out_specs=batch,
                        check_vma=False,
                    )
                )

            self._programs[key] = (
                program(owner_rows, P()),
                program(assemble, (batch, P())),
                program(receive, (batch, P())),
            )
        return self._programs[key]

    def _uvm_call(self, fn: Callable[..., Any], *args: Any) -> Any:
        """``fn(*args)`` on the io thread, after the window plans it is running."""
        assert self._uvm_exec is not None
        return self._uvm_exec.submit(fn, *args).result()

    def _uvm_sync_host_rows(self, stacks: Collection[str]) -> None:
        """Write the latest value of every row of the window ``stacks`` to its host
        row; the windows and the plans made ahead stay as they are. The evicted
        rows still owed to host memory first, then the rows the windows hold as of
        the last install (the planners are ahead of it by the plans made since)."""
        server = self._uvm_server
        assert server is not None
        while self._uvm_evicted:
            evicted = self._uvm_evicted.popleft()
            # Per (stack, local device), as the configs: each stack's row width.
            written = [
                np.asarray(x).reshape(-1, config.width)[:n]
                for (x, n), config in zip(evicted, self._uvm_configs)
            ]
            self._uvm_call(server.flush, written)
        held = self._uvm_call(server.state, self._uvm_installed)
        devices = self._local_order()
        for (stack, d), rows in zip(self._uvm_pairs, held):
            keep = rows >= 0
            if stack not in stacks or not keep.any():
                continue
            window = to_host_fp16(device_order(self.ev_w[stack].table, devices)[d])
            self._uvm_hosts[stack][d][rows[keep]] = window[keep]

    def _uvm_export(self, sub: _SubTable, ranges: np.ndarray, chunk: int) -> jax.Array:
        """`export_table`'s chunk of window sub-table ``sub`` (FP16), from its host
        rows (`_uvm_sync_host_rows` first)."""
        owner_rows, assemble, _ = self._uvm_block_programs(sub.stack, chunk)
        r = jnp.asarray(ranges)
        rows, ok = owner_rows(r)
        devices = self._local_order()
        host = self._uvm_hosts[sub.stack]

        def gather(d: int) -> jax.Array:
            at = np.asarray(device_order(rows, devices)[d])
            exists = np.asarray(device_order(ok, devices)[d])
            values = host[d][np.where(exists, at, 0)]
            values[~exists] = 0
            return jax.device_put(values.view(np.float16), devices[d])

        with ThreadPoolExecutor(len(devices)) as pool:
            parts = list(pool.map(gather, range(len(devices))))
        send = jax.make_array_from_single_device_arrays(
            (self._world * parts[0].shape[0],) + parts[0].shape[1:],
            NamedSharding(self._mesh, P(self._axis)),
            parts,
        )
        return assemble(send, r)

    def _uvm_import(
        self, sub: _SubTable, block: jax.Array, ranges: np.ndarray, chunk: int
    ) -> None:
        """`import_table`'s chunk of window sub-table ``sub``: into its host rows."""
        _, _, receive = self._uvm_block_programs(sub.stack, chunk)
        recv, rows, ok = receive(block, jnp.asarray(ranges))
        devices = self._local_order()
        host = self._uvm_hosts[sub.stack]

        def scatter(d: int) -> None:
            exists = np.asarray(device_order(ok, devices)[d])
            at = np.asarray(device_order(rows, devices)[d])[exists]
            values = np.asarray(device_order(recv, devices)[d])[exists]
            host[d][at] = np.ascontiguousarray(values.astype(np.float16)).view(
                np.uint32
            )

        with ThreadPoolExecutor(len(devices)) as pool:
            list(pool.map(scatter, range(len(devices))))

    def _chunking(self, table: str) -> Tuple[int, int]:
        block = self.block_rows(table)
        chunk = min(
            block, int(os.environ.get("RECIR_SPARSECORE_CKPT_CHUNK_ROWS", 1 << 22))
        )
        return chunk, -(-block // chunk)

    def export_table(self, table: str, part: str) -> np.ndarray:
        """This host's id-order blocks of ``table``'s ``part`` ("weights", or
        "momentum" as one column): rows ``[first * block, (first + n) * block)``
        of the table padded to a multiple of the device count, for this host's n
        devices starting at mesh position ``first``. FP16 tables' weights come out
        as FP16; padding rows are zero."""
        t = self._tables[table]
        momentum = part == "momentum"
        dim = 1 if momentum else t.embedding_dim
        block = self.block_rows(table)
        chunk, num_chunks = self._chunking(table)
        sharding = NamedSharding(self._mesh, P(self._axis, None))
        positions = self._host_positions(sharding, chunk)
        dtype = np.dtype(np.float16 if t.fp16 and not momentum else np.float32)
        # Window stacks' weights come from their host rows (momentum stays in HBM).
        window = (
            set()
            if momentum
            else {s.stack for s in self._subs[table] if s.stack in self._uvm_stacks}
        )
        if window:
            self._uvm_sync_host_rows(window)
        # Allocated once and reused by every save, as the ring-shift tables'
        # host buffers are (tpu_checkpoint.HostStateBuffers).
        out = self._host_blocks.get((table, part))
        if out is None:
            out = np.empty((len(positions) * block, dim), dtype)
            self._host_blocks[(table, part)] = out
        started, copy_s = time.perf_counter(), 0.0
        for c in range(num_chunks):
            rows = min(chunk, block - c * chunk)
            parts = []
            for sub in self._subs[table]:
                ranges = _block_ranges(sub, block, chunk, num_chunks, self._world)[c]
                if sub.stack in window:
                    parts.append(self._uvm_export(sub, ranges, chunk))
                    continue
                export, _ = self._block_programs(sub.stack, dim, chunk, dtype)
                src = (
                    self.momentum[sub.stack] if momentum else self.ev_w[sub.stack].table
                )
                parts.append(export(src, jnp.asarray(ranges)))
            total = parts[0]
            for p in parts[1:]:
                total = total + p
            t0 = time.perf_counter()
            for shard in total.addressable_shards:
                start = (
                    (shard.index[0].start or 0) // chunk - positions[0]
                ) * block + c * chunk
                values = _single_device_array_to_numpy_uncached(shard.data)
                out[start : start + rows] = values[:rows]
            copy_s += time.perf_counter() - t0
        logger.info(
            "[sparsecore] export %s %s: %.1f GB in %.1fs (%.1fs copying to host)",
            table,
            part,
            out.nbytes / 1e9,
            time.perf_counter() - started,
            copy_s,
        )
        return out

    def import_table(self, table: str, part: str, values: np.ndarray) -> None:
        """Inverse of :meth:`export_table`: set ``table``'s ``part`` from this
        host's id-order blocks (any float dtype; FP16 values load exactly)."""
        t = self._tables[table]
        momentum = part == "momentum"
        dim = 1 if momentum else t.embedding_dim
        block = self.block_rows(table)
        chunk, num_chunks = self._chunking(table)
        sharding = NamedSharding(self._mesh, P(self._axis, None))
        n = len(self._host_positions(sharding, chunk))
        if values.shape != (n * block, dim):
            raise ValueError(
                f"[sparsecore] {table} {part}: got {values.shape}, this host's "
                f"blocks are {(n * block, dim)}"
            )
        window = (
            set()
            if momentum
            else {s.stack for s in self._subs[table] if s.stack in self._uvm_stacks}
        )
        if window and (self._uvm_plans or self._uvm_installed >= 0):
            raise RuntimeError(
                "[uvm] tables with host-memory rows load before their first lookup"
            )
        for c in range(num_chunks):
            rows = min(chunk, block - c * chunk)
            # A new buffer per chunk: the device array may alias it (it does on CPU)
            # while the previous chunk's import is still reading it.
            local = np.empty((n * chunk, dim), values.dtype)
            for p in range(n):
                local[p * chunk : p * chunk + rows] = values[
                    p * block + c * chunk : p * block + c * chunk + rows
                ]
            chunk_array = jax.make_array_from_process_local_data(
                sharding, local, (self._world * chunk, dim)
            )
            # The transfer reads `local` after the call returns, and the next
            # chunk overwrites it.
            chunk_array.block_until_ready()
            for sub in self._subs[table]:
                if sub.stack in window:
                    ranges = _block_ranges(sub, block, chunk, num_chunks, self._world)[
                        c
                    ]
                    self._uvm_import(sub, chunk_array, ranges, chunk)
                    continue
                _, import_ = self._block_programs(sub.stack, dim, chunk, values.dtype)
                ranges = jnp.asarray(
                    _block_ranges(sub, block, chunk, num_chunks, self._world)[c]
                )
                if momentum:
                    self.momentum[sub.stack] = import_(
                        self.momentum[sub.stack], chunk_array, ranges
                    )
                else:
                    ev = self.ev_w[sub.stack]
                    self.ev_w[sub.stack] = ev._replace(
                        table=import_(ev.table, chunk_array, ranges)
                    )
        if window:
            # The windows hold no row, and no eviction is owed: every row's value
            # is in the new host rows.
            assert self._uvm_server is not None
            self._uvm_call(self._uvm_server.reset)
            self._uvm_evicted.clear()
            self._uvm_prev_out.clear()
