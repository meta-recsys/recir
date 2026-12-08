# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Row gathers and scatters on SparseCore, for tables in SparseCore's linear
layout (as JTE keeps them). XLA's own row gather and scatter on such a table run
on the TensorCore and need a relayout of the whole table; these move 16 rows per
indexed copy on every vector subcore."""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu, tpu_sc as plsc

_LANES = 16


def _copy_rows(index: jax.Array, src: jax.Array, dst: jax.Ref, gather: bool) -> None:
    """``dst[i] = src[index[i]]`` (gather) or ``dst[index[i]] = src[i]`` for the
    rows of ``index`` that are not -1, into the ref ``dst``."""
    L = _LANES
    n, dim = index.shape[0], src.shape[1]
    assert n % L == 0, n
    sc = pltpu.get_tpu_info().sparse_core  # pyrefly: ignore [missing-attribute]
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="c",
        subcore_axis_name="s",
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,  # pyrefly: ignore [unexpected-keyword]
    )
    num_subcores = sc.num_cores * sc.num_subcores
    blocks = n // L
    grid = (-(-blocks // num_subcores), num_subcores)

    @pl.kernel(  # pyrefly: ignore [missing-attribute]
        out_type=(),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            use_tc_tiling_on_sc=False,  # pyrefly: ignore [unexpected-keyword]
            needs_layout_passes=False,  # pyrefly: ignore [unexpected-keyword]
        ),
        scratch_types=[
            pltpu.VMEM((L,), jnp.int32),
            pltpu.VMEM((L, dim), src.dtype),
        ],
        name="sc_gather_rows" if gather else "sc_scatter_rows",
        mesh=mesh,
    )
    def kernel(index_hbm, src_hbm, dst_hbm, index_vmem, rows_vmem):
        @functools.partial(
            pltpu.emit_pipeline,
            grid=grid,
            core_axis_name=("c", "s"),
            dimension_semantics=(pltpu.ARBITRARY, pltpu.PARALLEL),
        )
        def _inner():
            block = pl.program_id(0) * num_subcores + pl.program_id(1)

            @pl.when(block < blocks)
            def _():
                r0 = pl.multiple_of(block * L, L)
                pltpu.sync_copy(index_hbm.at[pl.ds(r0, L)], index_vmem)
                rows = plsc.Indices(index_vmem, ignored_value=-1)
                if gather:
                    pltpu.sync_copy(src_hbm.at[rows], rows_vmem)
                    pltpu.sync_copy(rows_vmem, dst_hbm.at[pl.ds(r0, L)])
                else:
                    pltpu.sync_copy(src_hbm.at[pl.ds(r0, L)], rows_vmem)
                    pltpu.sync_copy(rows_vmem, dst_hbm.at[rows])

        _inner()

    kernel(index, src, dst)


def gather_rows(table: jax.Array, index: jax.Array) -> jax.Array:
    """``table[index]``; rows where ``index`` is -1 are unspecified. ``index`` [N]
    int32, N a multiple of 16."""
    with jax.enable_x64(False):
        out = jax.new_ref(jnp.empty((index.shape[0], table.shape[1]), table.dtype))
        _copy_rows(index, table, out, gather=True)
        return out[...]


def scatter_rows(table: jax.Array, index: jax.Array, rows: jax.Array) -> jax.Array:
    """``table`` with ``table[index[i]] = rows[i]`` where ``index[i]`` is not -1;
    indices are unique."""
    with jax.enable_x64(False):
        ref = jax.new_ref(table)
        _copy_rows(index, rows, ref, gather=False)
        return ref[...]
