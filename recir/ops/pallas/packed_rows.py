# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Row windows of packed (jagged) 2-D ``[rows, cols]`` HBM arrays and the
hand-written DMA pipeline the packed-input Pallas kernels run them through.

A 2-D array's rows are tiled in groups of ``ALIGNMENT_ROWS``, so every DMA
window starts and ends on a group boundary, and Mosaic only proves VMEM row
slices at multiples of it.
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

ALIGNMENT_ROWS = 8


def in_32bit_index_mode(fn: Any) -> Any:
    """Trace the pallas kernels with 32-bit integer defaults.

    Scoped rather than global, so callers that need ``JAX_ENABLE_X64=1``
    elsewhere keep it.
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        previous = jax.config.values["jax_enable_x64"]
        if not previous:
            return fn(*args, **kwargs)
        jax.config.update("jax_enable_x64", False)
        try:
            return fn(*args, **kwargs)
        finally:
            jax.config.update("jax_enable_x64", previous)

    return wrapper


def tile_rows(rows: int) -> int:
    """The rows of a 2-D HBM array's buffer: its (8, 128) tiles are whole, so DMA
    windows may run up to here. A window ending in a partial final tile would
    drop the rows in it."""
    return rows + (-rows) % ALIGNMENT_ROWS


def round_up_bits(rows):
    """``rows`` rounded up to whole 8-row groups (bit operations)."""
    return jnp.bitwise_and(rows + ALIGNMENT_ROWS - 1, -ALIGNMENT_ROWS)


def window(start_ref, size_ref, index):
    """The ``pl.ds`` of a precomputed DMA window (8-row aligned): the pipelines'
    index maps, evaluated several times per step, are then two SMEM loads."""
    return pl.ds(pl.multiple_of(start_ref[index], ALIGNMENT_ROWS), size_ref[index])


# A step's pipeline flags (``pipeline_flags``): per input window ``w``, bit
# ``3 w`` (the step's window is new) and bits ``3 w + 1``-``3 w + 2`` (its
# stage); per output window ``o``, from bit ``_FLAG_OUT + 3 o``, whether it is
# new, its stage and whether the step is its last.
_MAX_INPUT_WINDOWS = 3
_FLAG_OUT = 3 * _MAX_INPUT_WINDOWS


def _out_shift(output: int, field: int) -> int:
    return _FLAG_OUT + 3 * output + field


def pipeline_flags(input_windows, output_windows, count, stages: int):
    """Per step, the decisions ``pltpu.emit_pipeline`` makes from the DMA
    windows (``count`` steps): which windows are new, which stage holds each
    (inputs have ``stages``, outputs 2), and whether the step is an output
    window's last. A window is ``(start, rows)`` arrays per step, or ``(start,
    rows, key)``: a step whose key differs from the previous step's starts a new
    window even at the same rows."""
    assert len(input_windows) <= _MAX_INPUT_WINDOWS, len(input_windows)
    assert _out_shift(len(output_windows), 0) <= 31, len(output_windows)
    step = jnp.arange(output_windows[0][0].shape[0], dtype=jnp.int32)

    def new(*fields):
        changed = step == 0
        for field in fields:
            changed = changed | (field != jnp.roll(field, 1))
        return changed

    def stage(is_new, count: int):
        return (jnp.cumsum(is_new.astype(jnp.int32)) - 1) % count

    flags = jnp.zeros_like(step)
    for index, fields in enumerate(input_windows):
        is_new = new(*fields)
        flags |= jnp.left_shift(is_new.astype(jnp.int32), 3 * index)
        flags |= jnp.left_shift(stage(is_new, stages), 3 * index + 1)
    for index, fields in enumerate(output_windows):
        out_new = new(*fields)
        out_last = jnp.roll(out_new, -1) | (step == count[0] - 1)
        flags |= jnp.left_shift(out_new.astype(jnp.int32), _out_shift(index, 0))
        flags |= jnp.left_shift(stage(out_new, 2), _out_shift(index, 1))
        flags |= jnp.left_shift(out_last.astype(jnp.int32), _out_shift(index, 2))
    return flags.astype(jnp.int32)


def window_pipeline(  # noqa: C901
    body, num_steps, flags_ref, input_windows, output_windows, *, stages: int
) -> None:
    """``pltpu.emit_pipeline`` over ``num_steps`` steps with BoundedSlice row
    windows, its decisions precomputed (``pipeline_flags``), so that a step's
    bookkeeping is a few SMEM loads. ``input_windows`` holds per window ``(start
    ref, rows ref, operands)``, an operand being ``(hbm ref, stage buffers
    [stages, rows, cols], DMA semaphores [stages])``; ``output_windows`` the
    same per output window, with 2 stages. A step fetches the inputs of the
    step ``stages - 1`` ahead whose window is new, waits for its own, runs
    ``body(step, inputs, outputs)`` on the stages (per window, a tuple of its
    operands' stage refs), and at an output window's last step writes it; the
    next window's first step waits for the write before the stage is reused."""
    assert 2 <= stages <= 4, stages  # the flags hold 2 bits per stage index

    def _stage(flags, shift: int, mask: int):
        return jnp.bitwise_and(jnp.right_shift(flags, shift), mask)

    def _bit(flags, shift: int):
        return jnp.bitwise_and(flags, 1 << shift) != 0

    def _input_copy(index, flags, input_window: int, operand):
        start_ref, rows_ref, _ = input_windows[input_window]
        hbm_ref, buffers, semaphores = operand
        rows = pl.multiple_of(rows_ref[index], ALIGNMENT_ROWS)
        stage = _stage(flags, 3 * input_window + 1, 3)
        return pltpu.make_async_copy(
            hbm_ref.at[pl.ds(pl.multiple_of(start_ref[index], ALIGNMENT_ROWS), rows)],
            buffers.at[stage, pl.ds(0, rows)],
            semaphores.at[stage],
        )

    def _output_copy(index, flags, output_window: int, operand):
        start_ref, rows_ref, _ = output_windows[output_window]
        hbm_ref, buffers, semaphores = operand
        rows = pl.multiple_of(rows_ref[index], ALIGNMENT_ROWS)
        stage = _stage(flags, _out_shift(output_window, 1), 1)
        return pltpu.make_async_copy(
            buffers.at[stage, pl.ds(0, rows)],
            hbm_ref.at[pl.ds(pl.multiple_of(start_ref[index], ALIGNMENT_ROWS), rows)],
            semaphores.at[stage],
        )

    def _inputs(index, flags, action: str) -> None:
        for input_window, (_, _, operands) in enumerate(input_windows):

            @pl.when(_bit(flags, 3 * input_window))
            def _copy(input_window=input_window, operands=operands) -> None:
                for operand in operands:
                    copy = _input_copy(index, flags, input_window, operand)
                    copy.start() if action == "start" else copy.wait()

    def _fetch(index) -> None:
        _inputs(index, flags_ref[index], "start")

    def _step(step, carry):
        flags = flags_ref[step]
        ahead = step + stages - 1
        pl.when(ahead < num_steps)(functools.partial(_fetch, ahead))
        _inputs(step, flags, "wait")
        body(
            step,
            tuple(
                tuple(
                    operand[1].at[_stage(flags, 3 * input_window + 1, 3)]
                    for operand in operands
                )
                for input_window, (_, _, operands) in enumerate(input_windows)
            ),
            tuple(
                tuple(
                    operand[1].at[_stage(flags, _out_shift(output_window, 1), 1)]
                    for operand in operands
                )
                for output_window, (_, _, operands) in enumerate(output_windows)
            ),
        )
        for output_window, (_, _, operands) in enumerate(output_windows):

            @pl.when(_bit(flags, _out_shift(output_window, 2)))
            def _write(output_window=output_window, operands=operands) -> None:
                for operand in operands:
                    _output_copy(step, flags, output_window, operand).start()

            @pl.when(_bit(flags, _out_shift(output_window, 0)) & (step > 0))
            def _wait_previous(output_window=output_window, operands=operands) -> None:
                previous = step - 1
                previous_flags = flags_ref[previous]
                for operand in operands:
                    _output_copy(
                        previous, previous_flags, output_window, operand
                    ).wait()

        return carry

    @pl.when(num_steps > 0)
    def _run() -> None:
        for index in range(stages - 1):
            pl.when(index < num_steps)(functools.partial(_fetch, index))
        jax.lax.fori_loop(0, num_steps, _step, 0)
        last = num_steps - 1
        last_flags = flags_ref[last]
        for output_window, (_, _, operands) in enumerate(output_windows):
            for operand in operands:
                _output_copy(last, last_flags, output_window, operand).wait()
