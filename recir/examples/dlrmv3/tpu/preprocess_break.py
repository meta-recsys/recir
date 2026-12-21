# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Per-host merged KJT for the TPU sparse arch, built in a preprocessing graph break.

``DlrmHSTU.preprocess`` concatenates the UIH and candidate KJTs into the merged
KJT the embedding collection receives. Traced in-graph, that is one global
array, feature-major over every chip's rows, and on more than one host each
host's slice of it holds other features and other hosts' rows. The TPU sparse
arch's input break (``TPUSparseArchDispatcher``) reads its input as this host's
ids, feature-major over its own rows: what RankFM's preprocessor graph break
produces. :class:`PreprocessBreakDispatcher` does the same for DLRMv3: the merged
values and lengths are built eagerly on each host from its own blocks of the
step's batch, and the embedding collection gets those.
"""

import itertools
import logging
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
from recir.examples.dlrmv3.common.model import (
    DlrmV3TrainModule,
    EMBEDDING_COLLECTION_FQN,
)
from recir.ops.eager_dispatch import (
    install_graph_break_dispatch,
    mark_input,
    mark_output_with_bwd,
)
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

logger: logging.Logger = logging.getLogger(__name__)

PREFIX = "recir.dlrmv3.preprocess_break"


class PreprocessBreakDispatcher:
    """Dispatcher (``install_eager`` / ``install_graph``) that makes the
    embedding collection's merged ids and lengths a graph-break output built
    on each host from its own ``(uih_seq, uih_lengths, ctx, cand)`` blocks."""

    def __init__(self, num_ranks: int) -> None:
        self._num_ranks = num_ranks
        self._module: Optional[DlrmV3TrainModule] = None
        # The marked merged (values, lengths) while a step is being traced.
        self._merged: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def install_eager(self, model: nn.Module) -> None:
        if not isinstance(model, DlrmV3TrainModule):
            raise TypeError(f"expected a DlrmV3TrainModule, got {type(model).__name__}")
        if self._module is not None:
            return
        self._module = model
        forward = model.forward
        collection = model.get_submodule(EMBEDDING_COLLECTION_FQN)
        lookup = collection.forward

        def traced_forward(
            uih_seq: torch.Tensor,
            uih_lengths: torch.Tensor,
            ctx: torch.Tensor,
            cand: torch.Tensor,
            cand_weight: torch.Tensor,
        ) -> Any:
            inputs: List[torch.Tensor] = [
                mark_input(t, PREFIX, i)
                for i, t in enumerate((uih_seq, uih_lengths, ctx, cand))
            ]
            values, lengths = model.merged_sparse_inputs(*inputs)
            self._merged = (
                mark_output_with_bwd(values, PREFIX, 0, deps=inputs),
                mark_output_with_bwd(lengths, PREFIX, 1, deps=inputs),
            )
            try:
                return forward(uih_seq, uih_lengths, ctx, cand, cand_weight)
            finally:
                self._merged = None

        def collection_forward(features: KeyedJaggedTensor) -> Any:
            if self._merged is None:
                return lookup(features)
            values, lengths = self._merged
            # Python ints from GR's length_per_key: torchrec derives missing
            # offsets from the lengths data, which tracing cannot read.
            length_per_key = list(features.length_per_key())
            offset_per_key = [0, *itertools.accumulate(length_per_key)]
            return lookup(
                KeyedJaggedTensor(
                    keys=features.keys(),
                    values=values,
                    lengths=lengths,
                    length_per_key=length_per_key,
                    offset_per_key=offset_per_key,
                )
            )

        # pyrefly: ignore [bad-assignment]
        model.forward = traced_forward
        # pyrefly: ignore [bad-assignment]
        collection.forward = collection_forward

    def install_graph(
        self, gm: torch.fx.GraphModule, flat_state: List[torch.Tensor]
    ) -> Tuple[torch.fx.GraphModule, List[torch.Tensor]]:
        dispatch_id = install_graph_break_dispatch(
            gm,
            PREFIX,
            self._eager,
            num_state_tensors=len(flat_state),
            num_ranks=self._num_ranks,
            register_backward=False,
        )
        logger.info("[dlrmv3] per-host preprocessing break: dispatch %s", dispatch_id)
        return gm, flat_state

    def _eager(
        self,
        uih_seq: torch.Tensor,
        uih_lengths: torch.Tensor,
        ctx: torch.Tensor,
        cand: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self._module is not None, "install_eager() did not run"
        return self._module.merged_sparse_inputs(uih_seq, uih_lengths, ctx, cand)
