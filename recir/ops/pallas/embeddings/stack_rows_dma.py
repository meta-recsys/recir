# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Stack row blocks into one zero-padded buffer by DMAs staged through VMEM,
as whole (8, 128) 32-bit or (16, 128) 16-bit tiles with several in flight."""

import math
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# VMEM bytes of one piece, and pieces: up to _SLOTS - 1 reads in flight while
# the oldest piece is written out (8 MiB of VMEM in all).
_PIECE_BYTES = 2 << 20
_SLOTS = 4
# Lanes of a VMEM row.
_LANES = 128


def tile_rows(dtype: Any) -> int:
    """Rows of a ``dtype`` tile: 8 for 32-bit values, 16 for 16-bit ones."""
    return 32 // jnp.dtype(dtype).itemsize


def _copy_rows(
    source: Any,
    source_row: int,
    out: Any,
    destination_row: int,
    count: int,
    pieces: Any,
    reads: Any,
    writes: Any,
    tile: int,
) -> None:
    """Rows ``source_row:+count`` of ``source`` to ``destination_row`` of
    ``out``, in pieces of ``pieces.shape[1]`` rows through the ``pieces`` slots,
    and waits for all of them. All rows are multiples of ``tile``."""
    piece = pieces.shape[1]
    full, rest = divmod(count, piece)

    def read(i: Any, slot: Any) -> Any:
        row = pl.multiple_of(jnp.int32(source_row) + i * jnp.int32(piece), tile)
        return pltpu.make_async_copy(
            source.at[pl.ds(row, piece)], pieces.at[slot], reads.at[slot]
        )

    def write(i: Any, slot: Any) -> Any:
        row = pl.multiple_of(jnp.int32(destination_row) + i * jnp.int32(piece), tile)
        return pltpu.make_async_copy(
            pieces.at[slot], out.at[pl.ds(row, piece)], writes.at[slot]
        )

    def slot_of(i: Any) -> Any:
        return jax.lax.rem(i, jnp.int32(_SLOTS))

    for i in range(min(_SLOTS - 1, full)):
        read(jnp.int32(i), jnp.int32(i)).start()

    def step(i: Any, carry: Any) -> Any:
        read(i, slot_of(i)).wait()
        write(i, slot_of(i)).start()
        ahead = i + jnp.int32(_SLOTS - 1)

        @pl.when(ahead < jnp.int32(full))
        def _() -> None:
            # The slot of read ``ahead`` held piece i - 1.
            @pl.when(i >= jnp.int32(1))
            def _() -> None:
                write(i - 1, slot_of(i - 1)).wait()

            read(ahead, slot_of(ahead)).start()

        return carry

    if full:
        jax.lax.fori_loop(jnp.int32(0), jnp.int32(full), step, jnp.int32(0))
    # The loop waited for writes up to full - _SLOTS.
    for i in range(max(0, full - _SLOTS), full):
        write(jnp.int32(i), jnp.int32(i % _SLOTS)).wait()
    if rest:
        first = jnp.int32(0)
        tail = pieces.at[first, pl.ds(first, rest)]
        row = jnp.int32(full * piece)
        copy_in = pltpu.make_async_copy(
            source.at[pl.ds(jnp.int32(source_row) + row, rest)], tail, reads.at[first]
        )
        copy_in.start()
        copy_in.wait()
        copy_out = pltpu.make_async_copy(
            tail,
            out.at[pl.ds(jnp.int32(destination_row) + row, rest)],
            writes.at[first],
        )
        copy_out.start()
        copy_out.wait()


def _reject_unsupported_blocks(
    blocks: Sequence[jax.Array], rows: Sequence[int]
) -> None:
    if not blocks:
        raise ValueError("stack_rows needs at least one block")
    dtype, width = blocks[0].dtype, blocks[0].shape[1]
    if jnp.dtype(dtype).itemsize not in (2, 4):
        raise ValueError(f"stack_rows takes 16- or 32-bit blocks, got {dtype}")
    tile = tile_rows(dtype)
    for b, r in zip(blocks, rows, strict=True):
        if b.ndim != 2 or b.dtype != dtype or b.shape[1] != width:
            raise ValueError(
                f"stack_rows blocks must all be [n, {width}] {dtype}, got "
                f"{b.shape} {b.dtype}"
            )
        if r % tile or r < b.shape[0]:
            raise ValueError(
                f"block of {b.shape[0]} rows padded to {r}: need a multiple of "
                f"{tile} that is >= the rows"
            )


def stack_rows(blocks: Sequence[jax.Array], rows: Sequence[int]) -> jax.Array:
    """``jnp.concatenate([jnp.pad(b, ((0, r - len(b)), (0, 0))) for b, r in
    zip(blocks, rows)])`` for 2-D blocks of one 16- or 32-bit dtype and width,
    every ``r`` a multiple of `tile_rows` and at least its block's rows.

    Each block's whole tiles are copied by DMA through VMEM. Its last partial
    tile and the zero rows after it are built by XLA (fewer than
    ``tile + r - len(b)`` rows per block) and copied from there, so every DMA
    moves whole tiles at tile offsets.
    """
    _reject_unsupported_blocks(blocks, rows)
    dtype, width = blocks[0].dtype, blocks[0].shape[1]
    tile = tile_rows(dtype)

    # (source operand, source row, destination row, rows) per copy. The
    # operands are the blocks with whole tiles, then the stacked tails.
    copies: list[tuple[int, int, int, int]] = []
    sources: list[jax.Array] = []
    tails, tail_copies = [], []
    offset = tail_offset = 0
    for b, r in zip(blocks, rows):
        n = b.shape[0]
        whole = n // tile * tile
        if whole:
            copies.append((len(sources), 0, offset, whole))
            sources.append(b)
        if r > whole:
            tails.append(jnp.pad(b[whole:], ((0, r - n), (0, 0))))
            tail_copies.append((tail_offset, offset + whole, r - whole))
            tail_offset += r - whole
        offset += r
    if tails:
        copies += [(len(sources), *copy) for copy in tail_copies]
        sources.append(jnp.concatenate(tails))
    if not copies:
        return jnp.zeros((offset, width), dtype)

    # Rows per piece: _PIECE_BYTES of VMEM, whose rows take whole lanes, and
    # no more than the largest copy needs.
    row_bytes = math.ceil(width / _LANES) * _LANES * jnp.dtype(dtype).itemsize
    piece = max(tile, _PIECE_BYTES // row_bytes // tile * tile)
    piece = min(piece, max(count for *_, count in copies))

    def kernel(*refs: Any) -> None:
        *inputs, out, pieces, reads, writes = refs
        for operand, source, destination, count in copies:
            _copy_rows(
                inputs[operand],
                source,
                out,
                destination,
                count,
                pieces,
                reads,
                writes,
                tile,
            )

    return pl.pallas_call(
        kernel,
        name="stack_rows_dma",
        out_shape=jax.ShapeDtypeStruct((offset, width), dtype),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * len(sources),
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=[
            pltpu.VMEM((_SLOTS, piece, width), dtype),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
            pltpu.SemaphoreType.DMA((_SLOTS,)),
        ],
    )(*sources)
