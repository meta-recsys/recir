# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Row-wise Adagrad on SparseCore, applied in place to a table's rows.

For gradient rows that may repeat, the kernel sums each row's gradients and
applies FBGEMM ``EXACT_ROWWISE_ADAGRAD`` with L2 weight decay ``wd``:

    g[r] += wd * w[r]
    momentum[r] += mean(g[r] ** 2)
    w[r] -= lr * g[r] / (sqrt(momentum[r]) + eps)

With ``wd`` > 0, a row whose summed gradient is all zero (e.g. the padding id's)
is left unchanged instead of decayed.

It reads and writes the table in whatever layout it arrives in, so it can run
directly on JAX TPU Embedding's SparseCore-layout tables.

For tables trained as FP16, the updated weights are stochastically rounded to
FP16 values (kept in FP32 storage), as `TensorLRRowWiseAdagrad` does for FP16
parameters and TBE does on GPU.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu, tpu_sc as plsc
from recir.ops.pallas.prefix_sums import int32_cumsum

_LANES = 16
# Bits of a packed position (`position_slots`); its slot goes above them.
_SLOT_SHIFT = 27


def _rsqrt(a: jax.Array) -> jax.Array:
    """1/sqrt(a) for a >= 0. The SparseCore vector subcore has no sqrt: bit-trick
    seed plus three Newton steps (about f32 precision). a == 0 gives a large finite
    value, so callers form sqrt(a) as a * _rsqrt(a), which is 0 there."""
    i = jax.lax.bitcast_convert_type(a, jnp.int32)
    i = jnp.int32(0x5F3759DF) - jax.lax.shift_right_logical(i, jnp.int32(1))
    y = jax.lax.bitcast_convert_type(i, jnp.float32)
    half_a = a * jnp.float32(0.5)
    for _ in range(3):
        y = y * (jnp.float32(1.5) - half_a * y * y)
    return y


def _hash32(x: jax.Array) -> jax.Array:
    """murmur3's 32-bit finalizer on int32 lanes (wrapping arithmetic)."""
    x = x ^ jax.lax.shift_right_logical(x, jnp.int32(16))
    x = x * jnp.int32(-2048144789)  # 0x85EBCA6B
    x = x ^ jax.lax.shift_right_logical(x, jnp.int32(13))
    x = x * jnp.int32(-1028477387)  # 0xC2B2AE35
    return x ^ jax.lax.shift_right_logical(x, jnp.int32(16))


def _stochastic_round_fp16(x: jax.Array, bits: jax.Array) -> jax.Array:
    """FP32 lanes rounded to one of the two adjacent FP16 values, up with probability
    equal to the distance from the lower one over their gap; the result stays FP32.

    ``bits`` are random int32 lanes. Beyond FP16's largest finite value the result is
    the ordinary FP16 conversion; NaN and infinities pass through.
    """
    i = jax.lax.bitcast_convert_type(x, jnp.int32)
    a = i & jnp.int32(0x7FFFFFFF)
    # FP16 normals keep 10 of FP32's 23 mantissa bits: add 13 random bits, truncate.
    normal = jax.lax.bitcast_convert_type(
        (i + jax.lax.shift_right_logical(bits, jnp.int32(19))) & jnp.int32(-0x2000),
        jnp.float32,
    )
    # FP16 subnormals (|x| < 2**-14) are multiples of 2**-24.
    t = jax.lax.bitcast_convert_type(a, jnp.float32) * jnp.float32(2**24)
    whole = t.astype(jnp.int32)
    u = jax.lax.shift_right_logical(bits, jnp.int32(8)).astype(
        jnp.float32
    ) * jnp.float32(2**-24)
    up = (u < t - whole.astype(jnp.float32)).astype(jnp.int32)
    sub = (whole + up).astype(jnp.float32) * jnp.float32(2**-24)
    y = jnp.where(a >= jnp.int32(0x38800000), normal, jnp.where(i < 0, -sub, sub))
    # Above 65504: 65520 and beyond convert to infinity, the rest to 65504.
    big = jnp.where(
        a >= jnp.int32(0x477FF000), jnp.float32(jnp.inf), jnp.float32(65504)
    )
    y = jnp.where(a > jnp.int32(0x477FE000), jnp.where(i < 0, -big, big), y)
    return jnp.where(a >= jnp.int32(0x7F800000), x, y)


def fp16_rounding_key(counter: jax.Array, stream: int, device: jax.Array) -> jax.Array:
    """The ``rounding_key`` of one table, step and device. Within a step, every
    (``stream`` < 128, ``device`` < 2**24) pair gets a distinct key."""
    return _hash32(
        _hash32(counter) ^ jax.lax.shift_left(jnp.int32(stream), jnp.int32(24)) ^ device
    )


def rowwise_adagrad_update(
    rows: jax.Array,
    grads: jax.Array,
    emb_tables: jax.Array,
    momentum: jax.Array,
    lr: jax.Array,
    eps: float,
    rounding_key: jax.Array | None = None,
    table_rows: jax.Array | None = None,
    weight_decay: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Row-wise Adagrad for gradient rows that may repeat; returns (emb, momentum).

    Args:
        rows: [N] int32 local table row of each gradient row; -1 entries are skipped.
        grads: [N, D] f32; each row's gradients are summed before the update.
        emb_tables: [V, D] f32; momentum: [V] f32; lr: f32 scalar.
        rounding_key: int32 scalar, unique per step and device; when given, updated
            weights are stochastically rounded to FP16 values (FP16-trained tables).
        table_rows: [N] int32, where each gradient row's weights are in ``emb_tables``
            when that is a window of the table: equal for equal ``rows``. ``rows``
            still index ``momentum`` and seed the rounding.
    """
    # Traced without x64: under JAX_ENABLE_X64 Python ints become int64
    # constants, which Mosaic will not compare or combine with the kernel's int32s.
    with jax.enable_x64(False):
        unique_rows, unique_table_rows, positions, slots, run_offsets = _row_runs(
            rows, table_rows
        )
        return _batched_rowwise_adagrad_update(
            unique_rows,
            unique_table_rows,
            positions,
            slots,
            run_offsets,
            grads,
            emb_tables,
            momentum,
            jnp.asarray(lr, jnp.float32),
            jnp.zeros((), jnp.int32)
            if rounding_key is None
            else rounding_key.astype(jnp.int32),
            eps,
            rounding_key is not None,
            weight_decay,
        )


def _row_runs(
    rows: jax.Array, table_rows: jax.Array | None = None
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sorted runs of equal rows: (row of each run or -1, its ``table_rows`` entry or
    -1 (the row when ``table_rows`` is None), position of each entry in run order,
    run index % 16 per entry, first entry of each run). -1 rows form no run."""
    n = rows.shape[0]
    key = jnp.where(rows >= 0, rows, jnp.iinfo(jnp.int32).max)
    # Unstable on (row, position) gives the stable order, faster.
    sorted_rows, positions = jax.lax.sort(
        (key, jnp.arange(n, dtype=jnp.int32)), num_keys=2, is_stable=False
    )
    num_valid = jnp.sum(rows >= 0, dtype=jnp.int32)
    starts = (jnp.arange(n, dtype=jnp.int32) < num_valid) & jnp.concatenate(
        (jnp.ones((1,), jnp.bool_), sorted_rows[1:] != sorted_rows[:-1])
    )
    run = int32_cumsum(starts.astype(jnp.int32)).astype(jnp.int32) - 1
    # Added once from each run's first entry onto the fill values: libtpu offloads
    # scatter-adds, not scatters, to SparseCore, and a gather by run would read
    # entry n - 1 for every run past the last, which SparseCore serializes.
    first = jnp.where(starts, run, n)
    run_offsets = (
        jnp.full((n,), n, jnp.int32)
        .at[first]
        .add(jnp.arange(n, dtype=jnp.int32) - n, mode="drop")
    )
    unique_rows = (
        jnp.full((n,), -1, jnp.int32).at[first].add(sorted_rows + 1, mode="drop")
    )
    unique_table_rows = (
        unique_rows
        if table_rows is None
        else jnp.full((n,), -1, jnp.int32)
        .at[first]
        .add(table_rows[positions] + 1, mode="drop")
    )
    run_offsets = jnp.minimum(
        jnp.concatenate((run_offsets, jnp.array([n], jnp.int32))), num_valid
    )
    return unique_rows, unique_table_rows, positions, run % 16, run_offsets


@functools.partial(jax.jit, static_argnames=["eps", "round_fp16", "weight_decay"])
def _batched_rowwise_adagrad_update(  # noqa: C901
    unique_rows: jax.Array,
    unique_table_rows: jax.Array,
    positions: jax.Array,
    slots: jax.Array,
    run_offsets: jax.Array,
    grad_out: jax.Array,
    emb_tables: jax.Array,
    momentum: jax.Array,
    lr: jax.Array,
    rounding_key: jax.Array,
    eps: float,
    round_fp16: bool,
    weight_decay: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Row-wise Adagrad on SparseCore over runs of equal rows, 16 runs per subcore iteration.

    Args:
        unique_rows: [R] table row of each run (runs sorted by row), -1 past the last run.
        positions: [N] grad_out row of each position, in run order.
        slots: [N] run index % 16 of each position, i.e. its row within a 16-run block.
        run_offsets: [R + 1] first position of each run; entries past the last run equal N.

    Rows of a block are gathered and scattered with one indexed copy each; SparseCore has
    no atomic HBM writes, so each row is owned by exactly one block.
    """
    L = _LANES
    emb_dim = emb_tables.shape[1]
    assert emb_dim % L == 0
    # A position and its slot share one int32 (`position_slots`): positions index
    # ``grad_out``'s rows and slots are below L.
    assert grad_out.shape[0] < 1 << _SLOT_SHIFT and L <= 1 << (31 - _SLOT_SHIFT)
    sc = pltpu.get_tpu_info().sparse_core  # pyrefly: ignore [missing-attribute]
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="c",
        subcore_axis_name="s",
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,  # pyrefly: ignore [unexpected-keyword]
    )
    num_subcores = sc.num_cores * sc.num_subcores
    n = positions.shape[0]
    blocks_per_subcore = max(1, -(-unique_rows.shape[0] // (L * num_subcores)))
    grid = (blocks_per_subcore, num_subcores)
    launched = blocks_per_subcore * num_subcores * L
    unique_rows = jnp.pad(
        unique_rows, (0, launched - unique_rows.shape[0]), constant_values=-1
    )
    unique_table_rows = jnp.pad(
        unique_table_rows,
        (0, launched - unique_table_rows.shape[0]),
        constant_values=-1,
    )
    run_offsets = jnp.pad(
        run_offsets, (0, launched + 2 * L - run_offsets.shape[0]), constant_values=n
    )
    positions = jnp.pad(positions, (0, 2 * L))
    slots = jnp.pad(slots, (0, 2 * L))
    # One copy per block for its run offsets, rows and table rows, and one per
    # chunk for its positions and slots: the kernel is bound by copy latency.
    blocks = launched // L
    r0s = jnp.arange(blocks, dtype=jnp.int32)[:, None] * L
    block_meta = jnp.concatenate(
        (
            run_offsets[r0s + jnp.arange(2 * L, dtype=jnp.int32)],
            unique_rows.reshape(blocks, L),
            unique_table_rows.reshape(blocks, L),
        ),
        axis=1,
    ).reshape(-1)
    # Elementwise, so XLA fuses it into the producers: an interleave of two
    # arrays would be relaid out.
    position_slots = positions | (slots << _SLOT_SHIFT)
    lr_lanes = jnp.full((L,), lr, jnp.float32)
    key_lanes = jnp.full((L,), rounding_key, jnp.int32)

    @pl.kernel(  # pyrefly: ignore [missing-attribute]
        out_type=(),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            use_tc_tiling_on_sc=False,  # pyrefly: ignore [unexpected-keyword]
            needs_layout_passes=False,  # pyrefly: ignore [unexpected-keyword]
        ),
        scratch_types=[
            pltpu.VMEM((L,), jnp.float32),  # learning rate
            pltpu.VMEM((L,), jnp.int32),  # rounding key
            pltpu.VMEM(
                (4 * L,), jnp.int32
            ),  # run offsets, rows, table rows of the block
            pltpu.VMEM((L,), jnp.int32),  # table rows of the block
            pltpu.VMEM((L,), jnp.int32),  # where the block's weights are in the table
            pltpu.VMEM((L,), jnp.int32),  # positions and slots of a chunk
            pltpu.VMEM((L,), jnp.int32),  # positions of a chunk
            pltpu.VMEM((L,), jnp.int32),  # slots of a chunk
            pltpu.VMEM((L, emb_dim), grad_out.dtype),  # gradients of a chunk
            pltpu.VMEM((L, emb_dim), jnp.float32),  # summed gradient per row
            pltpu.VMEM((L, emb_dim), emb_tables.dtype),  # table rows
            pltpu.VMEM((L,), momentum.dtype),  # momentum per row
        ],
        name="batched_rowwise_adagrad_sc",
        mesh=mesh,
    )
    def kernel(
        block_meta_hbm,
        position_slots_hbm,
        lr_hbm,
        key_hbm,
        grad_out_hbm,
        momentum_hbm,
        emb_tables_hbm,
        lr_vmem,
        key_vmem,
        offsets_vmem,
        rows_vmem,
        table_rows_vmem,
        position_slots_vmem,
        positions_vmem,
        slots_vmem,
        grad_vmem,
        acc_vmem,
        emb_vmem,
        momentum_vmem,
    ):
        pltpu.sync_copy(lr_hbm, lr_vmem)
        pltpu.sync_copy(key_hbm, key_vmem)

        @functools.partial(
            pltpu.emit_pipeline,
            grid=grid,
            core_axis_name=("c", "s"),
            dimension_semantics=(pltpu.ARBITRARY, pltpu.PARALLEL),
        )
        def _inner():
            lanes = jnp.arange(L, dtype=jnp.int32)
            block = pl.program_id(0) * num_subcores + pl.program_id(1)
            pltpu.sync_copy(
                block_meta_hbm.at[pl.ds(pl.multiple_of(block * 4 * L, 4 * L), 4 * L)],
                offsets_vmem,
            )
            start = plsc.load_gather(offsets_vmem, (jnp.zeros((L,), jnp.int32),))[0]
            end = plsc.load_gather(offsets_vmem, (jnp.full((L,), L, jnp.int32),))[0]

            @pl.when(start < end)
            def _block():
                rows_vmem[...] = plsc.load_gather(offsets_vmem, (2 * L + lanes,))
                table_rows_vmem[...] = plsc.load_gather(offsets_vmem, (3 * L + lanes,))
                rows = plsc.Indices(rows_vmem, ignored_value=-1)
                table_rows = plsc.Indices(table_rows_vmem, ignored_value=-1)
                pltpu.sync_copy(emb_tables_hbm.at[table_rows], emb_vmem)
                pltpu.sync_copy(momentum_hbm.at[rows], momentum_vmem)

                @pl.loop(0, L)
                def _zero(j):
                    @pl.loop(0, emb_dim, step=L)
                    def _zero_cols(c):
                        acc_vmem[j, pl.ds(c, L)] = jnp.zeros((L,), jnp.float32)

                aligned = pl.multiple_of((start // 8) * 8, 8)

                @pl.loop(0, (end - aligned + L - 1) // L)
                def _chunk(i):
                    cs = pl.multiple_of(aligned + i * L, 8)
                    pltpu.sync_copy(
                        position_slots_hbm.at[pl.ds(cs, L)], position_slots_vmem
                    )
                    packed = position_slots_vmem[...]
                    slots_vmem[...] = jax.lax.shift_right_logical(
                        packed, jnp.int32(_SLOT_SHIFT)
                    )
                    p = cs + lanes
                    positions_vmem[...] = jnp.where(
                        (p >= start) & (p < end),
                        packed & jnp.int32((1 << _SLOT_SHIFT) - 1),
                        -1,
                    )
                    pltpu.sync_copy(
                        grad_out_hbm.at[plsc.Indices(positions_vmem, ignored_value=-1)],
                        grad_vmem,
                    )

                    @pl.loop(0, L)
                    def _add(k):
                        @pl.when((cs + k >= start) & (cs + k < end))
                        def _():
                            j = plsc.load_gather(
                                slots_vmem, (jnp.full((L,), k, jnp.int32),)
                            )[0]

                            @pl.loop(0, emb_dim, step=L)
                            def _cols(c):
                                acc_vmem[j, pl.ds(c, L)] += grad_vmem[
                                    k, pl.ds(c, L)
                                ].astype(jnp.float32)

                touched = jnp.ones((L,), jnp.bool_)
                if weight_decay:
                    absolute = jnp.zeros((L,), jnp.float32)
                    for j in range(L):
                        a = jnp.float32(0)
                        for c in range(0, emb_dim, L):
                            g = acc_vmem[j, pl.ds(c, L)]
                            a += jnp.sum(jnp.abs(g))
                            acc_vmem[j, pl.ds(c, L)] = g + jnp.float32(
                                weight_decay
                            ) * emb_vmem[j, pl.ds(c, L)].astype(jnp.float32)
                        absolute = jnp.where(lanes == j, a, absolute)
                    # A NaN gradient counts as touched, so it still surfaces.
                    touched = jnp.logical_not(absolute == 0)
                sums = jnp.zeros((L,), jnp.float32)
                for j in range(L):
                    s = jnp.float32(0)
                    for c in range(0, emb_dim, L):
                        g = acc_vmem[j, pl.ds(c, L)]
                        s += jnp.sum(g * g)
                    sums = jnp.where(lanes == j, s, sums)
                new_m = momentum_vmem[...] + sums * (1.0 / emb_dim)
                step = lr_vmem[...] / (new_m * _rsqrt(new_m) + jnp.float32(eps))
                if weight_decay:
                    new_m = jnp.where(touched, new_m, momentum_vmem[...])
                    step = jnp.where(touched, step, 0.0)
                for j in range(L):
                    step_j = jnp.full(
                        (L,), jnp.sum(jnp.where(lanes == j, step, 0.0)), jnp.float32
                    )
                    # Random bits per (step and device, row, column). The row by a
                    # masked sum, as step_j: a gather of lane 0 by constant indices
                    # read another value of rows_vmem than its first lane.
                    row_j = jnp.full(
                        (L,),
                        jnp.sum(jnp.where(lanes == j, rows_vmem[...], 0)),
                        jnp.int32,
                    )
                    row_key = key_vmem[...] ^ _hash32(
                        row_j * jnp.int32(-1640531535)  # 0x9E3779B1
                    )

                    # pl.loop traces its body right away, so j, step_j and row_key
                    # are current.
                    @pl.loop(0, emb_dim, step=L)
                    def _update(c):
                        cols = pl.ds(c, L)
                        new = emb_vmem[j, cols] - step_j * acc_vmem[j, cols]  # noqa: B023
                        if round_fp16:
                            new = _stochastic_round_fp16(
                                new,
                                _hash32(row_key ^ (c + lanes)),  # noqa: B023
                            )
                        emb_vmem[j, cols] = new  # noqa: B023

                momentum_vmem[...] = new_m
                pltpu.sync_copy(emb_vmem, emb_tables_hbm.at[table_rows])
                pltpu.sync_copy(momentum_vmem, momentum_hbm.at[rows])

        _inner()

    weights_ref = jax.new_ref(emb_tables)
    momentum_ref = jax.new_ref(momentum)
    kernel(
        block_meta,
        position_slots,
        lr_lanes,
        key_lanes,
        grad_out,
        momentum_ref,
        weights_ref,
    )
    return weights_ref[...], momentum_ref[...]
