# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""DLRMv3 bindings for the ``recir.embedding`` TPU embedding backends.

The backends are model-agnostic; this module supplies where DLRMv3 keeps its
embeddings (``DlrmHSTU._embedding_collection``) and the static per-feature
sizes that the token-budget layout makes known up front.

  tpu       (default) tables are parameters inside the GSPMD program, row-wise
            sharded over all chips (ring-shift lookup) and trained by a second
            optimizer compiled into the same graph. ``sparsecore_tables``
            moves tables onto the TPUs' SparseCores instead: looked up and
            trained (row-wise Adagrad) there, by a device-resident graph break
            around the compiled step.
  cpu       torchrec DMP on host CPU over gloo with an eager graph-break lookup
            and FBGEMM-fused sparse optimizer; for debugging without TPUs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from recir.embedding import factory
from recir.embedding.backend import (
    EmbeddingBackend,
    TableOptimizer,
    TablePlan,
    TableSharding,
)
from recir.embedding.cpu import CPUEmbeddingBackend, CPUSparseArchDispatcher
from recir.embedding.tpu import TPUEmbeddingBackend, TPUSparseArchDispatcher
from recir.examples.dlrmv3.common.model import (
    DlrmV3TrainModule,
    EMBEDDING_COLLECTION_FQN,
)
from recir.examples.dlrmv3.tpu.preprocess_break import PreprocessBreakDispatcher
from torchrec.modules.embedding_configs import EmbeddingConfig

SPARSE_ARCH_OVERRIDE_ID: int = 1
BACKENDS: Tuple[str, ...] = ("tpu", "cpu")


@dataclass(frozen=True)
class BatchGeometry:
    """One token-budget block per local chip, ``real_rows`` real rows each."""

    real_rows: int
    local_chips: int
    num_ranks: int


def build_embedding_backend(
    name: str,
    tables: Dict[str, EmbeddingConfig],
    *,
    on_device_init: bool = True,
    sparsecore_tables: str = "",
) -> EmbeddingBackend:
    if name not in BACKENDS:
        raise ValueError(f"unknown embedding backend {name!r}; use one of {BACKENDS}")
    return factory.build_embedding_backend(
        name,
        embedding_collection_fqn=EMBEDDING_COLLECTION_FQN,
        table_plans={
            t: TablePlan(
                sharding=TableSharding.ROWWISE, optimizer=TableOptimizer.SPARSE
            )
            for t in tables
        },
        on_device_init=on_device_init,
        sparsecore_tables=sparsecore_tables,
    )


def prepare_backend(
    backend: EmbeddingBackend, module: DlrmV3TrainModule, geom: BatchGeometry
) -> None:
    """Hand the backend the static per-feature sizes it needs before setup()."""
    if isinstance(backend, TPUEmbeddingBackend):
        backend.set_feature_seqlens(module.layout.feature_totals(geom.real_rows))


def make_dispatchers(
    backend: EmbeddingBackend, module: DlrmV3TrainModule, geom: BatchGeometry
) -> List[Any]:
    """Tracing dispatchers: for the TPU backend, the per-host preprocessing break
    (``PreprocessBreakDispatcher``) and the sparse arch's; for the CPU backend,
    the sparse arch's."""
    keys, cached = module.sparse_io_shapes(geom.real_rows, geom.local_chips)
    if isinstance(backend, TPUEmbeddingBackend):
        # The preprocessing break first: the sparse arch's input break reads
        # per-host merged ids, which an in-graph concat isn't on >1 host.
        return [
            PreprocessBreakDispatcher(num_ranks=geom.num_ranks),
            TPUSparseArchDispatcher(
                input_kjt_keys=keys,
                override_id=SPARSE_ARCH_OVERRIDE_ID,
                num_ranks=geom.num_ranks,
                feature_seqlens=module.layout.feature_totals(geom.real_rows),
            ),
        ]
    if isinstance(backend, CPUEmbeddingBackend):
        return [
            CPUSparseArchDispatcher(
                cached_output=cached,
                input_kjt_keys=keys,
                embedding_collection_fqn=EMBEDDING_COLLECTION_FQN,
                override_id=SPARSE_ARCH_OVERRIDE_ID,
            )
        ]
    raise TypeError(f"unsupported backend {type(backend).__name__}")
