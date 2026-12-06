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

import dataclasses
import logging
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P
from recir.lowering.xla_lower import _single_device_array_to_numpy_uncached
from recir.ops.pallas.embeddings.sparsecore_rowwise_adagrad import (
    fp16_rounding_key,
    round_fp16_nearest,
    rowwise_adagrad_update,
)

logger: logging.Logger = logging.getLogger(__name__)

# Leaves room for JTE's padding of every table to a multiple of 8 x #SparseCores.
# RECIR_SPARSECORE_SUB_TABLE_ROWS lowers it, to exercise sub-tables on small tables.
_SUB_TABLE_MAX_ROWS: int = 2**31 - 2**24
# SparseCore's per-tensor HBM limit; JTE stores every table in FP32.
_SPARSECORE_TENSOR_BYTES: int = 16 * 2**30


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
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
    """Device ``d``'s ids -> (per sub-table, its COO (samples, sub-table ids);
    the sorted unique ids; each position's index into them).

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
    out = []
    for sub in subs:
        inside = (uniq >= sub.start) & (uniq < sub.start + sub.rows)
        s, v = samples[inside], (uniq[inside] - sub.start).astype(np.int32)
        out.append((s + d * padded, v))
    return out, sorted_uniq, inv


def _exchange_layout(
    parts: Sequence[Tuple[np.ndarray, np.ndarray, int, _SubTable]],
    layout: Tuple[int, int, int],
    world: int,
    num_sc: int,
    cap: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """One device's exchange layout for one stack: (each position's send-buffer
    slot, world * cap meaning none; the owner-local rows to send, [world, cap] with
    -1 padding; the fullest owner's fill of its cap).

    ``parts``: per feature of the stack, in stack order, (sorted unique ids, each
    position's index into them, positions padded to JTE's per-device size, the
    stack's sub-table). Positions of one row, across features too, share a slot.
    Raises before building anything if a buffer would overflow.
    """
    shard_size, rotation, offset = layout
    shards, per_device = world * num_sc, shard_size * num_sc
    insides, cands = [], []
    for sorted_uniq, _, _, sub in parts:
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
    j = np.arange(rows.size) - (np.cumsum(counts) - counts)[owner]
    send_rows = np.full((world, cap), -1, np.int32)
    send_rows[owner, j] = rows % per_device
    slot_of_row = owner * cap + j
    dest = np.full(sum(p[2] for p in parts), world * cap, np.int32)
    pos, cand = 0, 0
    for (sorted_uniq, inv, padded, _), inside, c in zip(parts, insides, cands):
        # Each unique id's slot, then one gather per position: cheaper than
        # composing the maps per position.
        slot_of_id = np.full(sorted_uniq.size, world * cap, np.int32)
        slot_of_id[inside] = slot_of_row[row_of[cand : cand + c.size]]
        dest[pos : pos + inv.size] = slot_of_id[inv]
        pos, cand = pos + padded, cand + c.size
    return dest, send_rows, fill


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
        self._limits = (max_ids_per_partition, max_unique_ids_per_partition)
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
        self._pending: Dict[int, jax.Array] = {}
        self._step_inputs: Any = None
        self._warned_host_grad: bool = False
        self._expected: Optional[set] = None
        self._logged_grad_type: bool = False
        # The zero gradient of a lookup output the loss does not use, per shape.
        self._zero_grads: Dict[Tuple[int, int], jax.Array] = {}
        self._lookups: int = 0
        self._rounding_counter: int = 0
        self._layout: Dict[str, Tuple[int, int, int]] = {}
        self._host_blocks: Dict[Tuple[str, str], np.ndarray] = {}
        self._pool = ThreadPoolExecutor(2 * self._local_devices)
        # Host inputs started by `prefetch`, with the ids they are built from;
        # `prefetch` runs on another thread than `lookup`.
        self._prefetcher: Optional[ThreadPoolExecutor] = None
        self._prefetched: List[
            Tuple[
                Dict[str, np.ndarray],
                Dict[str, Tuple[np.ndarray, np.ndarray]],
                Future[_HostInputs],
            ]
        ] = []
        self._prefetch_lock = threading.Lock()
        # Collects the exchange layouts the pool builds for the backward.
        self._collector: Optional[ThreadPoolExecutor] = None
        self.ev_w: Dict[str, Any] = {}
        self.momentum: Dict[str, jax.Array] = {}

    @property
    def feature_names(self) -> List[str]:
        return list(self._feature_table)

    def _table_spec(self, sub: _SubTable, initializer: Any) -> Any:
        t = self._tables[sub.table]
        return self._jte_spec.TableSpec(
            vocabulary_size=sub.rows,
            embedding_dim=t.embedding_dim,
            initializer=initializer,
            optimizer=self._jte_spec.SGDOptimizerSpec(learning_rate=1.0),
            combiner="sum",
            name=sub.stack,
            max_ids_per_partition=self._limits[0],
            max_unique_ids_per_partition=self._limits[1],
        )

    def _feature_specs(
        self, global_sizes: Dict[str, int], initializers: Dict[str, Any]
    ) -> Dict[str, Any]:
        """One JTE feature per (feature, sub-table); one stack per sub-table."""
        # Every position is one id in each of its table's stacks; each per-SparseCore
        # partition segment is padded to 8. JTE's default buffer is sized for
        # max_ids_per_partition in every partition, ~10x this at 128 devices.
        num_scs = self._world * self._num_sc
        per_device: Dict[str, int] = {}
        for f, n in global_sizes.items():
            t = self._feature_table[f]
            per_device[t] = per_device.get(t, 0) + n // self._world
        table_specs = {
            sub.stack: self._table_spec(sub, initializers.get(sub.stack, _zeros_f32))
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
        floor = _round_up(self._limits[0], 8) * self._num_sc
        ceiling = self._jte_embedding.pybind_input_preprocessing.compute_theoretical_max_coo_buffer_size(
            self._limits[0], self._world, self._num_sc
        )
        for subs in self._subs.values():
            for sub in subs:
                ts = table_specs[sub.stack]
                if ts.setting_in_stack is None:
                    continue
                needed = per_device.get(sub.table, 0) + 8 * num_scs * self._num_sc
                ts.stacked_table_spec = dataclasses.replace(
                    ts.stacked_table_spec,
                    suggested_coo_buffer_size_per_device=min(
                        ceiling, max(floor, _round_up(needed, 8 * self._num_sc))
                    ),
                )
        return specs

    def initialize(
        self,
        global_sizes: Dict[str, int],
        host_weights: Dict[str, np.ndarray],
        seed: int = 0,
    ) -> None:
        """Create the tables and the momentum on device.

        W is uniform(-init_bound, init_bound) per table, drawn from ``seed``, or
        ``host_weights[table]`` ([num_embeddings, D]) where given, so a run can
        start from the same weights as another backend.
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
        rngs = jax.random.split(jax.random.PRNGKey(seed), width * len(stacks))
        for i, (stack, ts) in enumerate(sorted(stacks.items())):
            self.ev_w[stack] = self._jte_embedding._init_stacked_embedding_table(
                rng=rngs[i * width : (i + 1) * width],
                stack_name=stack,
                table_specs=ts,
                global_sharding=rows_sharding,
                sharding_axis=self._axis,
                num_sparsecore_per_device=self._num_sc,
            )
        for subs in self._subs.values():
            for sub in subs:
                if self._tables[sub.table].fp16:
                    ev = self.ev_w[sub.stack]
                    self.ev_w[sub.stack] = jax.jit(
                        lambda v: v._replace(table=round_fp16_nearest(v.table)),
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
        logger.info(
            "[sparsecore] tables=%s stacks=%s",
            {t: [(s.start, s.rows) for s in subs] for t, subs in self._subs.items()},
            {
                s: (list(v.table.shape), str(v.table.dtype))
                for s, v in self.ev_w.items()
            },
        )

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

    def _program(self, sizes: Dict[str, Tuple[int, int]]) -> Any:  # noqa: C901
        """``sizes``: per feature, (positions, positions padded to JTE's per-device multiple)."""
        key = tuple(sorted(sizes.items()))
        if key in self._programs:
            return self._programs[key]
        specs = self._feature_specs(
            {f: padded * self._world for f, (_, padded) in sizes.items()}, {}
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
        layout = {}
        for s in specs.values():
            ts = s.table_spec
            layout[ts.name] = (
                ts.stacked_table_spec.stack_vocab_size // (world * num_sc),
                ts.setting_in_stack.shard_rotation,
                ts.setting_in_stack.row_offset_in_shard,
            )

        def fwd_local(csr: Any, ev_w: Any) -> Dict[str, jax.Array]:
            acts = jte.tpu_sparse_dense_matmul(csr, ev_w, feature_specs=specs, **kw)
            out: Dict[str, jax.Array] = {}
            for f, subs in sub_of.items():
                total = acts[subs[0]]
                for s in subs[1:]:
                    total = total + acts[s]
                out[f] = total
            return out

        def expand_local(
            unique: Dict[str, jax.Array], slots: Dict[str, jax.Array]
        ) -> Dict[str, jax.Array]:
            return {f: _take_rows(u, slots[f]) for f, u in unique.items()}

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
                in_specs=(batch, batch),
                out_specs=batch,
                check_vma=False,
            ),
            out_shardings=NamedSharding(mesh, P(axis, None)),
        )

        def fwd(
            csr: Any, ev_w: Any, slots: Dict[str, jax.Array]
        ) -> Dict[str, jax.Array]:
            return expand(lookup_unique(csr, ev_w), slots)

        stack_features = {
            stack: [
                f
                for f, subs in sub_of.items()
                if any(specs[s].table_spec.name == stack for s in subs)
            ]
            for stack in stacks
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
            for stack in stacks
        }

        # The transfer is bf16 when the ring-shift exchange is (the baseline's
        # setting); rows are summed before it and accumulated after it in f32.
        transfer = (
            jnp.bfloat16
            if os.environ.get("RECIR_RINGSHIFT_EXCHANGE_BF16", "0") == "1"
            else jnp.float32
        )

        def exchange_update(
            stack: str,
            g: jax.Array,
            dest: jax.Array,
            send_rows: jax.Array,
            lr: jax.Array,
            table: jax.Array,
            mom: jax.Array,
            rounding_key: Optional[jax.Array],
        ) -> Any:
            cap, dim = caps[stack], g.shape[1]
            send = jnp.zeros((world * cap + 1, dim), jnp.float32)
            send = send.at[dest].add(g, indices_are_sorted=True)[:-1]
            recv = jax.lax.all_to_all(
                send.astype(transfer).reshape(world, cap, dim), axis, 0, 0
            )
            recv_rows = jax.lax.all_to_all(
                send_rows.reshape(world, cap), axis, 0, 0
            ).reshape(-1)
            return rowwise_adagrad_update(
                recv_rows,
                recv.reshape(-1, dim).astype(jnp.float32),
                table,
                mom,
                lr,
                self._eps,
                rounding_key,
            )

        fp16_stacks = {
            sub.stack
            for subs in self._subs.values()
            for sub in subs
            if self._tables[sub.table].fp16
        }

        def sort_local(
            grads: Dict[str, jax.Array], dest: Dict[str, jax.Array]
        ) -> Tuple[Dict[str, jax.Array], Dict[str, jax.Array]]:
            """Each stack's position gradients and send-buffer slots, ordered by
            slot. A sorted scatter-add takes half the time of an unsorted one, and
            the stable sort keeps the order in which rows sharing a slot are summed."""
            sorted_grads, sorted_dest = {}, {}
            for stack in stacks:
                g = jnp.concatenate(
                    [
                        jnp.pad(
                            grads[f].astype(jnp.float32),
                            ((0, sizes[f][1] - sizes[f][0]), (0, 0)),
                        )
                        for f in stack_features[stack]
                    ]
                )
                order = jnp.argsort(dest[stack], stable=True).astype(jnp.int32)
                sorted_grads[stack] = _take_rows(g, order)
                sorted_dest[stack] = dest[stack][order]
            return sorted_grads, sorted_dest

        def exchange_local(
            sorted_grads: Dict[str, jax.Array],
            sorted_dest: Dict[str, jax.Array],
            send_rows: Dict[str, jax.Array],
            lr: jax.Array,
            counter: jax.Array,
            ev_w: Any,
            mom: Any,
        ) -> Any:
            new_w, new_m = dict(ev_w), dict(mom)
            device = jax.lax.axis_index(axis).astype(jnp.int32)
            for stream, stack in enumerate(stacks):
                rounding_key = (
                    fp16_rounding_key(counter, stream, device)
                    if stack in fp16_stacks
                    else None
                )
                w, m = exchange_update(
                    stack,
                    self._grad_scale * sorted_grads[stack],
                    sorted_dest[stack],
                    send_rows[stack],
                    lr,
                    ev_w[stack].table,
                    mom[stack],
                    rounding_key,
                )
                new_w[stack], new_m[stack] = ev_w[stack]._replace(table=w), m
            return new_w, new_m

        # Its own program, so that libtpu offloads the gather (see _take_rows).
        sort = jax.jit(
            jax.shard_map(
                sort_local,
                mesh=mesh,
                in_specs=(batch, batch),
                out_specs=batch,
                check_vma=False,
            )
        )
        exchange = jax.jit(
            jax.shard_map(
                exchange_local,
                mesh=mesh,
                in_specs=(batch, batch, batch, P(), P(), batch, batch),
                out_specs=batch,
                check_vma=False,
            ),
            donate_argnums=(5, 6),
            out_shardings=_keep_formats((self.ev_w, self.momentum)),
        )

        def bwd(
            grads: Dict[str, jax.Array], dest: Dict[str, jax.Array], *rest: Any
        ) -> Any:
            return exchange(*sort(grads, dest), *rest)

        self._programs[key] = (specs, fwd, bwd, (stack_features, caps, layout))
        return self._programs[key]

    def _global(self, local: np.ndarray) -> jax.Array:
        """This host's per-device blocks (local-device order) -> a batch-sharded global array."""
        sharding = NamedSharding(self._mesh, P(self._axis) if local.ndim else P())
        shape = (local.shape[0] * self._hosts,) + local.shape[1:] if local.ndim else ()
        return jax.make_array_from_process_local_data(sharding, local, shape)

    def _sizes(self, host_ids: Dict[str, np.ndarray]) -> Dict[str, Tuple[int, int]]:
        # JTE splits each device's batch evenly over its SparseCores.
        sizes = {}
        for f, a in host_ids.items():
            n = a.size // self._local_devices
            sizes[f] = (n, -(-n // self._num_sc) * self._num_sc)
        return sizes

    def prefetch(self, host_ids: Dict[str, np.ndarray]) -> None:
        """Start building ``lookup``'s host inputs for ``host_ids`` on a worker;
        the ``lookup`` of the same arrays then waits for them rather than
        building them itself. Does nothing for sizes no lookup has seen yet.
        """
        sizes = self._sizes(host_ids)
        program = self._programs.get(tuple(sorted(sizes.items())))
        if program is None:
            return
        specs, _, _, exchange = program
        with self._prefetch_lock:
            if self._prefetcher is None:
                self._prefetcher = ThreadPoolExecutor(
                    1, thread_name_prefix="sparsecore-prefetch"
                )
            future = self._prefetcher.submit(
                self._host_inputs, host_ids, sizes, specs, exchange
            )
            # An entry holds its ids, so their memory cannot be reused by other
            # ids while it can still match a lookup. Two cover the step being
            # looked up and the next one.
            self._prefetched = [
                *self._prefetched[-1:],
                (host_ids, _edge_ids(host_ids), future),
            ]

    def _take_prefetched(
        self, host_ids: Dict[str, np.ndarray]
    ) -> Optional[_HostInputs]:
        with self._prefetch_lock:
            match = next(
                (
                    i
                    for i, (ids, edges, _) in enumerate(self._prefetched)
                    if _same_arrays(ids, host_ids) and _same_edge_ids(edges, host_ids)
                ),
                None,
            )
            if match is None:
                return None
            _, _, future = self._prefetched.pop(match)
        return future.result()

    def lookup(self, host_ids: Dict[str, np.ndarray]) -> List[jax.Array]:
        """Forward. ``host_ids``: this host's ids per feature, flat in local-device order.

        Returns one batch-sharded [global positions, D] activation per feature, in
        ``host_ids`` order, and keeps what the backward needs.
        """
        if not self.ev_w:
            raise RuntimeError("SparseCoreRowwiseTables.initialize() must run first")
        sizes = self._sizes(host_ids)
        specs, fwd, _, exchange = self._program(sizes)
        inputs = self._take_prefetched(host_ids)
        if inputs is None:
            inputs = self._host_inputs(host_ids, sizes, specs, exchange)
        self._lookups += 1
        if self._lookups <= 3 or self._lookups % 100 == 0:
            stats = inputs.stats
            logger.info(
                "[sparsecore] lookup %d: max ids / unique ids per partition %s (limit %d); max exchange fill %.3f",
                self._lookups,
                {
                    stack: (
                        int(np.max(stats.max_ids_per_partition[stack])),
                        int(np.max(stats.max_unique_ids_per_partition[stack])),
                    )
                    for stack in stats.max_ids_per_partition
                },
                self._limits[0],
                self._exchange_fill,
            )
        self._step_inputs = (sizes, inputs.exchange)
        self._pending = {}
        acts = fwd(inputs.csr, self.ev_w, inputs.slots)
        return [acts[f] for f in host_ids]

    def _host_inputs(
        self,
        host_ids: Dict[str, np.ndarray],
        sizes: Dict[str, Tuple[int, int]],
        specs: Any,
        exchange: Any,
    ) -> _HostInputs:
        """The CSR input, slots and exchange layout of ``host_ids``, on device."""
        indices: Dict[str, np.ndarray] = {}
        values: Dict[str, np.ndarray] = {}
        shapes: Dict[str, np.ndarray] = {}
        slots: Dict[str, np.ndarray] = {}
        per_device: Dict[str, List[Any]] = {}
        # Per-device work runs in worker threads writing into preallocated arrays:
        # the main thread shares the GIL with the input pipeline's producer thread.
        # Each stage is a single map over all (feature or stack, device) jobs, so
        # no thread idles at a feature boundary.
        local = self._local_devices
        jobs = []
        for f, ids in host_ids.items():
            n, padded = sizes[f]
            subs = self._subs[self._feature_table[f]]
            ids = ids.astype(np.int64, copy=False).reshape(local, n)
            slots[f] = np.empty((local, n), np.int32)
            jobs += [
                (ids[d], d, padded, self._num_sc, subs, slots[f]) for d in range(local)
            ]
        done = self._pool.map(_device_inputs, *zip(*jobs))
        for f in host_ids:
            padded = sizes[f][1]
            subs = self._subs[self._feature_table[f]]
            per_device[f] = [next(done) for _ in range(local)]
            slots[f] = slots[f].reshape(-1)
            for i, sub in enumerate(subs):
                name = f"{f}@{sub.stack}"
                rows = [p[0][i][0] for p in per_device[f]]
                indices[name] = np.zeros((sum(r.size for r in rows), 2), np.int64)
                np.concatenate(rows, out=indices[name][:, 0])
                values[name] = np.concatenate([p[0][i][1] for p in per_device[f]])
                shapes[name] = np.array([local * padded, 1], np.int64)
        stack_features, caps, layout = exchange
        jobs = []
        for stack, features in stack_features.items():
            sub = {
                f: next(
                    x for x in self._subs[self._feature_table[f]] if x.stack == stack
                )
                for f in features
            }
            jobs += [
                (
                    [
                        (per_device[f][d][1], per_device[f][d][2], sizes[f][1], sub[f])
                        for f in features
                    ],
                    layout[stack],
                    self._world,
                    self._num_sc,
                    caps[stack],
                )
                for d in range(local)
            ]
        # The exchange layout is the backward's: it is built while this thread
        # builds the forward's CSR input.
        layouts = [self._pool.submit(_exchange_layout, *job) for job in jobs]
        with self._prefetch_lock:
            if self._collector is None:
                self._collector = ThreadPoolExecutor(
                    1, thread_name_prefix="sparsecore-exchange"
                )
            exchange_inputs = self._collector.submit(
                self._exchange_inputs, list(stack_features), layouts
            )
        csr, stats = (
            self._jte_embedding.preprocess_sparse_dense_matmul_input_from_sparse_tensor(
                indices=indices,
                values=values,
                dense_shapes=shapes,
                feature_specs=specs,
                local_device_count=self._local_devices,
                global_device_count=self._world,
                num_sc_per_device=self._num_sc,
                sharding_strategy="MOD",
                allow_id_dropping=False,
            )
        )
        # JTE's inputs are int32; under JAX_ENABLE_X64 numpy integers default to int64.
        return _HostInputs(
            csr=jax.tree.map(lambda x: self._global(_int32(np.asarray(x))), csr),
            slots={f: self._global(v) for f, v in slots.items()},
            exchange=exchange_inputs,
            stats=stats,
        )

    def _exchange_inputs(
        self,
        stacks: List[str],
        layouts: List[Future[Tuple[np.ndarray, np.ndarray, float]]],
    ) -> _ExchangeInputs:
        """Each stack's per-device exchange layouts (stack-major, as submitted),
        concatenated and put on device."""
        local = self._local_devices
        dest, send_rows, fill = {}, {}, 0.0
        for i, stack in enumerate(stacks):
            out = [f.result() for f in layouts[i * local : (i + 1) * local]]
            dest[stack] = self._global(np.concatenate([o[0] for o in out]))
            send_rows[stack] = self._global(
                np.concatenate([o[1].reshape(-1) for o in out])
            )
            fill = max(fill, max(o[2] for o in out))
        return _ExchangeInputs(dest=dest, send_rows=send_rows, fill=fill)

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
            self._apply(self._pending)
        finally:
            self._pending = {}
            self._step_inputs = None

    def _apply(self, pending: Dict[int, Any]) -> None:
        sizes, exchange_future = self._step_inputs
        exchange = exchange_future.result()
        self._exchange_fill = max(self._exchange_fill, exchange.fill)
        grads = {}
        for i, (f, (n, _)) in enumerate(sizes.items()):
            grad = pending.get(i)
            if grad is None:
                shape = (
                    n * self._world,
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
        _, _, bwd, _ = self._program(sizes)
        lr = jnp.float32(self._lr())
        counter = jnp.int32(self._rounding_counter)
        self._rounding_counter = (self._rounding_counter + 1) % (2**31)
        self.ev_w, self.momentum = bwd(
            grads,
            exchange.dest,
            exchange.send_rows,
            lr,
            counter,
            self.ev_w,
            self.momentum,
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
        world, num_sc, axis = self._world, self._num_sc, self._axis
        shards = world * num_sc
        shard_size, rotation, offset = self._layout[stack]
        cap = -(-chunk // shards) + 1
        own = jnp.arange(num_sc, dtype=jnp.int32)
        every = jnp.arange(world, dtype=jnp.int32)[:, None] * num_sc + own

        def local_rows(u: jax.Array) -> jax.Array:
            return own[None, :, None] * shard_size + u // shards + offset

        def export_local(table: jax.Array, ranges: jax.Array) -> jax.Array:
            table = table.reshape(table.shape[0], -1)
            me = jax.lax.axis_index(axis).astype(jnp.int32)
            # As a SparseCore owner: the rows each block device's chunk needs.
            u, ok = _progressions(
                ranges[:, None, 0],
                ranges[:, None, 1],
                jnp.mod(me * num_sc + own - rotation, shards)[None, :],
                shards,
                cap,
            )
            rows = jnp.clip(local_rows(u), 0, table.shape[0] - 1)
            send = jnp.where(ok[..., None], table[rows], 0).astype(out_dtype)
            recv = jax.lax.all_to_all(send, axis, 0, 0)
            # As a block device: where each owner's rows land in my chunk.
            lo, hi, pos0 = ranges[me, 0], ranges[me, 1], ranges[me, 2]
            u, ok = _progressions(
                lo, hi, jnp.mod(every - rotation, shards), shards, cap
            )
            pos = jnp.where(ok, pos0 + u - lo, chunk).reshape(-1)
            out = jnp.zeros((chunk + 1, table.shape[1]), out_dtype)
            return out.at[pos].set(recv.reshape(-1, table.shape[1]))[:chunk]

        def import_local(
            table: jax.Array, block: jax.Array, ranges: jax.Array
        ) -> jax.Array:
            flat = table.reshape(table.shape[0], -1)
            me = jax.lax.axis_index(axis).astype(jnp.int32)
            # As a block device: my chunk's rows for each SparseCore owner.
            lo, hi, pos0 = ranges[me, 0], ranges[me, 1], ranges[me, 2]
            u, ok = _progressions(
                lo, hi, jnp.mod(every - rotation, shards), shards, cap
            )
            send = jnp.where(
                ok[..., None], block[jnp.clip(pos0 + u - lo, 0, chunk - 1)], 0
            )
            recv = jax.lax.all_to_all(send, axis, 0, 0)
            # As an owner: the local rows of what each block device sent.
            u, ok = _progressions(
                ranges[:, None, 0],
                ranges[:, None, 1],
                jnp.mod(me * num_sc + own - rotation, shards)[None, :],
                shards,
                cap,
            )
            rows = jnp.where(ok, local_rows(u), flat.shape[0]).reshape(-1)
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
                export, _ = self._block_programs(sub.stack, dim, chunk, dtype)
                ranges = _block_ranges(sub, block, chunk, num_chunks, self._world)[c]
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
            for sub in self._subs[table]:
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

    def reset_rows(self, table: str, ids: np.ndarray, weights: np.ndarray) -> None:
        """Set rows ``ids`` of ``table`` to ``weights`` ([len(ids), D]) and their
        momentum to 0, as TBE's ``reset_embedding_weight_momentum`` followed by a
        re-init does. FP16 tables store the weights rounded to FP16. Every process
        calls it with the same ``ids`` and ``weights``."""
        t = self._tables[table]
        ids = np.asarray(ids, np.int64)
        weights = np.asarray(weights, np.float32)
        if weights.shape != (ids.size, t.embedding_dim):
            raise ValueError(f"{table}: {weights.shape=} for {ids.size} ids")
        if ids.size and (ids.min() < 0 or ids.max() >= t.num_embeddings):
            raise ValueError(f"{table}: ids outside [0, {t.num_embeddings})")
        if t.fp16:
            weights = weights.astype(np.float16).astype(np.float32)
        shards = self._world * self._num_sc
        for sub in self._subs[table]:
            inside = (ids >= sub.start) & (ids < sub.start + sub.rows)
            if not inside.any():
                continue
            size, rotation, offset = self._layout[sub.stack]
            u = ids[inside] - sub.start
            phys = ((u % shards + rotation) % shards) * size + u // shards + offset
            # A power-of-two count bounds the compiles; padding rows index past
            # the table and are dropped.
            n = 1 << int(phys.size - 1).bit_length()
            rows = np.full(n, self.momentum[sub.stack].shape[0], np.int32)
            rows[: phys.size] = phys
            values = np.zeros((n, t.embedding_dim), np.float32)
            values[: phys.size] = weights[inside]
            self.ev_w[sub.stack], self.momentum[sub.stack] = self._reset_program(
                sub.stack
            )(
                self.ev_w[sub.stack],
                self.momentum[sub.stack],
                jnp.asarray(rows),
                jnp.asarray(values),
            )

    def _reset_program(self, stack: str) -> Any:
        key = ("reset", stack)
        if key not in self._programs:
            self._programs[key] = jax.jit(
                lambda ev, m, r, x: (
                    ev._replace(table=ev.table.at[r].set(x, mode="drop")),
                    m.at[r].set(0.0, mode="drop"),
                ),
                donate_argnums=(0, 1),
                out_shardings=(
                    _keep_formats(self.ev_w[stack]),
                    _keep_formats(self.momentum[stack]),
                ),
            )
        return self._programs[key]
