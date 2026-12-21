# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Packed jagged concat/split for the DLRMv3 step on TPU.

With ``HammerKernel.PYTORCH``, generative-recommenders' ``concat_2D_jagged`` and
``split_2D_jagged`` pad both sides to ``[B, max_len]``, interleave them and
convert back to jagged (``jagged_to_padded_dense`` + ``dense_to_jagged``). On
TPU that is a gather over ~4x the real tokens (half of a token-budget block's
rows are empty dummy rows, padded anyway) plus a per-sequence block copy.
While the step is traced, :func:`recir_jagged_ops` rebinds them to recir's
packed ops (``torch.ops.recir.concat_2d_jagged`` / ``split_2d_jagged``), which
index only real tokens and run sample-sharded: each device's block is whole
sequences, as DLRMv3's token-budget batches guarantee.
"""

import contextlib
from collections.abc import Iterator
from typing import Optional, Tuple

import generative_recommenders.ops.jagged_tensors as gr_jagged_tensors
import recir.ops.jagged_ops  # noqa: F401 -- registers torch.ops.recir.*_2d_jagged
import torch


def _offsets(
    offsets: Optional[torch.Tensor],
    max_len: Optional[int],
    other: Optional[torch.Tensor],
) -> torch.Tensor:
    """``offsets``, or those of a dense side: ``max_len`` per row."""
    if offsets is not None:
        return offsets
    assert max_len is not None and other is not None
    return max_len * torch.arange(
        other.shape[0], device=other.device, dtype=other.dtype
    )


def concat_2D_jagged(
    values_left: torch.Tensor,
    values_right: torch.Tensor,
    max_len_left: Optional[int],
    max_len_right: Optional[int],
    offsets_left: Optional[torch.Tensor],
    offsets_right: Optional[torch.Tensor],
) -> torch.Tensor:
    """``pytorch_concat_2D_jagged`` as ``torch.ops.recir.concat_2d_jagged``."""
    return torch.ops.recir.concat_2d_jagged(
        values_left,
        _offsets(offsets_left, max_len_left, offsets_right),
        values_right,
        _offsets(offsets_right, max_len_right, offsets_left),
    )


def split_2D_jagged(
    max_seq_len: int,
    values: torch.Tensor,
    max_len_left: Optional[int],
    max_len_right: Optional[int],
    offsets_left: Optional[torch.Tensor],
    offsets_right: Optional[torch.Tensor],
    total_len_left: Optional[int] = None,
    total_len_right: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``pytorch_split_2D_jagged`` as ``torch.ops.recir.split_2d_jagged``, which
    needs both totals statically; with neither known it keeps GR's version."""
    if total_len_left is None and total_len_right is None:
        return _ORIGINAL_SPLIT(
            max_seq_len,
            values,
            max_len_left,
            max_len_right,
            offsets_left,
            offsets_right,
            total_len_left,
            total_len_right,
        )
    total = int(values.shape[0])
    if total_len_left is None:
        assert total_len_right is not None
        total_len_left = total - total_len_right
    if total_len_right is None:
        total_len_right = total - total_len_left
    return torch.ops.recir.split_2d_jagged(
        values,
        _offsets(offsets_left, max_len_left, offsets_right),
        _offsets(offsets_right, max_len_right, offsets_left),
        total_len_left,
        total_len_right,
    )


_ORIGINAL_SPLIT = gr_jagged_tensors.pytorch_split_2D_jagged


@contextlib.contextmanager
def recir_jagged_ops() -> Iterator[None]:
    """Trace GR's jagged concat/split as recir's packed ops inside the block."""
    concat = gr_jagged_tensors.pytorch_concat_2D_jagged
    split = gr_jagged_tensors.pytorch_split_2D_jagged
    gr_jagged_tensors.pytorch_concat_2D_jagged = concat_2D_jagged
    gr_jagged_tensors.pytorch_split_2D_jagged = split_2D_jagged
    try:
        yield
    finally:
        gr_jagged_tensors.pytorch_concat_2D_jagged = concat
        gr_jagged_tensors.pytorch_split_2D_jagged = split
