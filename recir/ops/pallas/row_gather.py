# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Row gathers from small f32 tables held in VMEM.

XLA gathers a row of a few-thousand-row table at ~4 ns per row whatever its
width (4.1 ms for RankFM's 982k packed-position rows of 512). Here the tables
sit in VMEM in their tiled order, so a row is one strided load of its lane
tiles at an address computed ahead of time. The rows of every table are added
in registers, in f32 and in the order given as XLA adds them, and stored into
the output tile with one strided store.
"""

import functools
from typing import Any, Sequence

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_BLOCK_ROWS = 2048
_UNROLL = 32
# The tables, kept whole in VMEM.
_MAX_TABLE_BYTES = 24 << 20


def gather_rows_sum(tables: Sequence[Any], ids: Sequence[Any]) -> Any:
    """``tables[0][ids[0]] + tables[1][ids[1]] + ...``, bit for bit.

    The tables are [S_k, D] f32 and the ids [N] integers; negative ids count
    from the end and the rest are clamped into range, as in ``table[ids]``.
    Other platforms the computation is lowered for, and tables too large for
    VMEM, use XLA gathers.
    """
    tables, ids = tuple(tables), tuple(ids)
    if not _fits(tables, ids):
        return _xla_rows_sum(tables, ids)
    return jax.lax.platform_dependent(
        *tables,
        *ids,
        tpu=lambda *a: _tpu_rows_sum(a[: len(tables)], a[len(tables) :]),
        default=lambda *a: _xla_rows_sum(a[: len(tables)], a[len(tables) :]),
    )


def masked_add_rows(
    values: Any, valid: Any, tables: Sequence[Any], ids: Sequence[Any]
) -> Any:
    """``where(valid, values + rows.astype(values.dtype), 0)`` for ``rows =
    gather_rows_sum(tables, ids)``, with -0.0 written as +0.0, bit for bit. The
    add is in f32 of the rounded rows and rounded again, as XLA computes it from
    the kernel's f32 rows. ``values`` is [N, D] and ``valid`` [N].
    """
    tables, ids = tuple(tables), tuple(ids)
    if not _fits(tables, ids) or values.shape != (ids[0].shape[0], tables[0].shape[1]):
        return _xla_masked_add(values, valid, _xla_rows_sum(tables, ids))
    k = len(tables)
    return jax.lax.platform_dependent(
        values,
        valid,
        *tables,
        *ids,
        tpu=lambda v, m, *a: _tpu_rows_sum(a[:k], a[k:], values=v, valid=m),
        default=lambda v, m, *a: _xla_masked_add(v, m, _xla_rows_sum(a[:k], a[k:])),
    )


def _xla_masked_add(values: Any, valid: Any, rows: Any) -> Any:
    out = jnp.where(valid[:, None], values + rows.astype(values.dtype), 0)
    return jnp.where(out == 0, jnp.zeros_like(out), out)


def _fits(tables: tuple[Any, ...], ids: tuple[Any, ...]) -> bool:
    d = tables[0].shape[1]
    table_bytes = sum(
        pl.cdiv(t.shape[0], 8) * 8 * pl.cdiv(d, 128) * 128 * 4 for t in tables
    )
    return (
        len(tables) == len(ids)
        and all(t.ndim == 2 and t.dtype == jnp.float32 for t in tables)
        and all(t.shape[1] == d for t in tables)
        and all(i.ndim == 1 and i.shape == ids[0].shape for i in ids)
        and ids[0].shape[0] > 0
        and table_bytes <= _MAX_TABLE_BYTES
    )


def _xla_rows_sum(tables: tuple[Any, ...], ids: tuple[Any, ...]) -> Any:
    total = tables[0][ids[0]]
    for table, index in zip(tables[1:], ids[1:]):
        total = total + table[index]
    return total


def _tiled(table: Any) -> Any:
    """[S, D] -> [S8 * C, 128] in the order of the (8, 128) tiles of the
    padded [S8, C * 128] table: row ``s`` lane tile ``c`` is row
    ``s // 8 * 8 * C + c * 8 + s % 8``."""
    s, d = table.shape
    c = pl.cdiv(d, 128)
    s8 = pl.cdiv(s, 8) * 8
    table = jnp.pad(table, ((0, s8 - s), (0, c * 128 - d)))
    return table.reshape(s8 // 8, 8, c, 128).transpose(0, 2, 1, 3).reshape(-1, 128)


def _gather_kernel(
    *refs: Any, k: int, c: int, d: int, block_rows: int, masked: bool
) -> None:
    addr_refs, table_refs = refs[:k], refs[k : 2 * k]
    values_ref: Any = None
    valid: Any = None
    out_ref, rows_ref = refs[-2:]

    def body(i: Any, carry: Any) -> Any:
        for u in range(_UNROLL):
            r = i * _UNROLL + u
            row = None
            for addr_ref, table_ref in zip(addr_refs, table_refs):
                part = table_ref[pl.ds(addr_ref[r], c, stride=8), :]
                row = part if row is None else row + part
            rows_ref[i * (_UNROLL // 8) + u // 8, pl.ds(u % 8, c, stride=8), :] = row
        return carry

    jax.lax.fori_loop(0, block_rows // _UNROLL, body, 0)
    if masked:
        values_ref, valid_ref = refs[2 * k : 2 * k + 2]
        # The mask comes lane-dense; a row's flag is needed along its lanes.
        flags = jnp.broadcast_to(valid_ref[...], (8, block_rows))
        valid = jnp.transpose(flags)[:, :1] != 0
    # Lane tile j of every row: 8-row slabs, the scratch's tile j of each group.
    for j in range(c):
        lanes = slice(j * 128, j * 128 + min(128, d - j * 128))
        part = rows_ref[:, 8 * j : 8 * j + 8, :].reshape(block_rows, 128)
        part = part[:, : lanes.stop - lanes.start]
        if masked:
            values = values_ref[:, lanes]
            embedding = part.astype(values.dtype).astype(jnp.float32)
            part = (values.astype(jnp.float32) + embedding).astype(values.dtype)
            part = jnp.where(valid, part, 0)
            part = jnp.where(part == 0, jnp.zeros_like(part), part)
        out_ref[:, lanes] = part


def _tpu_rows_sum(
    tables: tuple[Any, ...],
    ids: tuple[Any, ...],
    values: Any = None,
    valid: Any = None,
) -> Any:
    k = len(tables)
    n, d = ids[0].shape[0], tables[0].shape[1]
    c = pl.cdiv(d, 128)
    block_rows = min(_BLOCK_ROWS, pl.cdiv(n, 256) * 256)
    rows = pl.cdiv(n, block_rows) * block_rows
    addrs = []
    for table, index in zip(tables, ids):
        s = table.shape[0]
        index = index.astype(jnp.int32)
        index = jnp.clip(jnp.where(index < 0, index + s, index), 0, s - 1)
        index = jnp.pad(index, (0, rows - n))
        addrs.append((index >> 3) * (8 * c) + (index & 7))
    tiled = [_tiled(t) for t in tables]
    table_bytes = sum(t.size * 4 for t in tiled)
    # The gathered rows, the double-buffered output block and, when masked, the
    # double-buffered values.
    block_bytes = 5 * block_rows * c * 128 * 4
    masked = values is not None
    block = pl.BlockSpec((block_rows, d), lambda i: (i, 0))
    extra_specs, extra = [], []
    if masked:
        extra_specs = [block, pl.BlockSpec((1, block_rows), lambda i: (0, i))]
        flags = jnp.pad(valid.astype(jnp.int32), (0, rows - n)).reshape(1, rows)
        extra = [values, flags]
    with jax.enable_x64(False):
        return pl.pallas_call(
            functools.partial(
                _gather_kernel, k=k, c=c, d=d, block_rows=block_rows, masked=masked
            ),
            name="gather_rows_sum",
            out_shape=jax.ShapeDtypeStruct(
                (n, d), values.dtype if masked else jnp.float32
            ),
            grid=(rows // block_rows,),
            in_specs=[
                pl.BlockSpec((block_rows,), lambda i: (i,), memory_space=pltpu.SMEM)
            ]
            * k
            + [pl.BlockSpec(memory_space=pltpu.VMEM)] * k
            + extra_specs,
            out_specs=block,
            scratch_shapes=[pltpu.VMEM((block_rows // 8, 8 * c, 128), jnp.float32)],
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",),
                vmem_limit_bytes=table_bytes + block_bytes + (8 << 20),
            ),
        )(*addrs, *tiled, *extra)
