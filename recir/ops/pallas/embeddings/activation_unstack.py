# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""A feature's SparseCore activations, unstacked and summed over sub-tables.

JAX TPU Embedding's lookup writes each stacked table's activations row-major,
[num_sc * b, D] per device: each SparseCore's b rows hold its share of every
feature in the stack. Unstacking takes a feature's rows from each SparseCore's
share; a feature looked up in several sub-tables (in different stacks) then
sums them. XLA re-tiles each whole stacked array to (8, 128) tiles first
(0.7 ms per [653328, 256] f32 array on tpu7x) and then slices and adds.

Read as [num_sc * b * D / 128, 128] lane rows, which (8, 128) tiles store
row-major too, the stacked arrays need no re-tiling: the kernel loads each
output row's D / 128 lane rows with strided loads and adds the sub-tables in
order, the same f32 adds as the unstack-then-sum.
"""

import functools
from typing import Any, Sequence

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_BLOCK_ROWS = 2048
_LANES = 128


def fused_unstack_supported(
    stacked_shapes: Sequence[tuple[int, ...]],
    row_offsets: Sequence[int],
    num_sc: int,
    rows: int,
    dim: int,
) -> bool:
    """Whether ``summed_feature_activation`` handles these operands: f32
    stacked arrays of the feature's width in whole lanes, and 8-row aligned
    shares and offsets."""
    return (
        dim % _LANES == 0
        and rows > 0
        and rows % 8 == 0
        and all(len(s) == 2 and s[1] == dim for s in stacked_shapes)
        and all(s[0] % (8 * num_sc) == 0 for s in stacked_shapes)
        and all(o % 8 == 0 for o in row_offsets)
    )


def _kernel(*refs: Any, lanes: int, rows: int, aliased: bool) -> None:
    out_ref = refs[-1]
    in_refs = refs[: -2 if aliased else -1]
    total = None
    for ref in in_refs:
        parts = [ref[pl.ds(i, rows, stride=lanes), :] for i in range(lanes)]
        x = jnp.concatenate(parts, axis=1) if lanes > 1 else parts[0]
        total = x if total is None else total + x
    out_ref[...] = total


def summed_feature_activation(
    stacked: Sequence[Any],
    row_offsets: Sequence[int],
    num_sc: int,
    rows: int,
    *,
    block_rows: int = _BLOCK_ROWS,
    interpret: bool = False,
) -> Any:
    """``sum_i stacked[i].reshape(num_sc, -1, D)[:, row_offsets[i]:][:, :rows]``
    as [num_sc * rows, D] f32, summed in the order given.

    ``stacked[i]`` is a [num_sc * b_i, D] f32 stacked activation and
    ``row_offsets[i]`` the feature's first row in each SparseCore's b_i rows;
    see ``fused_unstack_supported``.
    """
    dim = stacked[0].shape[1]
    lanes = dim // _LANES
    shares = [x.shape[0] // num_sc for x in stacked]
    lane_rows = [x.reshape(-1, _LANES) for x in stacked]
    block_rows = min(block_rows, rows)
    full, rest = divmod(rows, block_rows)

    def call(block: int, first: int, steps: int, out: Any = None) -> Any:
        in_specs = [
            pl.BlockSpec(
                (pl.Element(block * lanes), pl.Element(_LANES)),
                lambda s, r, share=share, offset=offset: (
                    pl.multiple_of((s * share + offset + first + r * block) * lanes, 8),
                    jnp.int32(0),
                ),
            )
            for share, offset in zip(shares, row_offsets)
        ]
        operands = list(lane_rows)
        aliases = {}
        if out is not None:
            aliases = {len(operands): 0}
            in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
            operands.append(out)
        return pl.pallas_call(
            functools.partial(
                _kernel, lanes=lanes, rows=block, aliased=out is not None
            ),
            name="summed_feature_activation",
            out_shape=jax.ShapeDtypeStruct((num_sc * rows, dim), jnp.float32),
            grid=(num_sc, steps),
            in_specs=in_specs,
            out_specs=pl.BlockSpec(
                (pl.Element(block), pl.Element(dim)),
                lambda s, r: (
                    pl.multiple_of(s * rows + first + r * block, 8),
                    jnp.int32(0),
                ),
            ),
            input_output_aliases=aliases,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel")
            ),
            interpret=interpret,
        )(*operands)

    with jax.enable_x64(False):
        out = call(block_rows, 0, full)
        # The rows past the last whole block: a second call writes them in place.
        if rest:
            out = call(rest, full * block_rows, 1, out)
    return out
