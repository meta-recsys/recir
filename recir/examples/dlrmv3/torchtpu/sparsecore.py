# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""DLRMv3's embedding tables on the TPU SparseCores, with torchrec's SparseCore
modules (``torchrec.experimental.torch_tpu``).

``SparseCoreFusedEmbeddingCollection`` keeps every table mod-sharded over all
SparseCores of the job and applies row-wise Adagrad to it there, during
backward; ``SparseCoreInputPreprocessor`` turns a step's ids into the
SparseCores' CSR input on the host. Both exist only in the TorchTPU image
(fbcode's package, backported, and the C++ extension that
``rankfm_mvai/scripts/torchrec_sc_ext`` builds), not in Buck, so they are
imported on first use.

All features of a table share its rows, so each table is looked up as ONE
unpooled feature, named after the table: the ids of its features concatenated
(the track table: UIH tokens, then candidates), one id per position. torchrec
pads every feature to ``batch_size * max_seq_len`` positions; with
``batch_size`` the batch's rows and ``max_seq_len`` the table's ids per row,
rounded up, that is under one row of padding. The token-budget layout fixes
every count, so the shapes are static.

The ids of the batch's dummy rows (all 0 from the collate) are replaced by
``0, 1, 2, ...`` before preprocessing: mod sharding sends every id 0 to one
SparseCore, overflowing its ``max_ids_per_partition``. Dummy rows carry zero
loss weight, so the rows they read get zero gradient either way.
"""

import dataclasses
import importlib
import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from generative_recommenders.modules.dlrm_hstu import SequenceEmbedding
from recir.examples.dlrmv3.common.model import FeatureLayout
from torchrec.modules.embedding_configs import EmbeddingConfig
from torchrec.optim.rowwise_adagrad import RowWiseAdagrad
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

logger: logging.Logger = logging.getLogger(__name__)


def feature_ids_per_step(layout: FeatureLayout, real_rows: int) -> dict[str, int]:
    """Ids per step of every sparse feature, as ``DlrmV3TrainModule._kjts``
    lays them out."""
    rows = layout.rows(real_rows)
    counts = {
        k: rows * n for k, n in zip(layout.contextual_keys, layout.contextual_lens)
    }
    counts.update({k: layout.tokens(real_rows) for k in layout.seq_keys})
    counts.update({k: rows * layout.num_candidates for k in layout.cand_keys})
    return counts


def dummy_ids_per_step(
    layout: FeatureLayout, real_rows: int, uih_lengths: torch.Tensor
) -> dict[str, int]:
    """The trailing ids of every sparse feature that belong to the dummy rows
    of a one-block batch (``uih_lengths``: every row's UIH length)."""
    d = layout.dummy_rows(real_rows)
    counts = {k: d * n for k, n in zip(layout.contextual_keys, layout.contextual_lens)}
    dummy_tokens = int(uih_lengths[real_rows:].sum())
    counts.update({k: dummy_tokens for k in layout.seq_keys})
    counts.update({k: d * layout.num_candidates for k in layout.cand_keys})
    return counts


def spread_tail(ids: torch.Tensor, n: int, num_embeddings: int) -> torch.Tensor:
    """``ids`` with its last ``n`` replaced by ``0, 1, 2, ...`` (mod the
    table's rows), which mod sharding spreads evenly over the SparseCores."""
    if n == 0:
        return ids
    out = ids.clone()
    out[ids.numel() - n :] = torch.arange(n, dtype=ids.dtype) % num_embeddings
    return out


def merge_table_ids(
    table_features: Mapping[str, Sequence[str]],
    features: Mapping[str, torch.Tensor],
    rows: int,
) -> KeyedJaggedTensor:
    """One KJT key per table, its features' ids concatenated in table order.

    The SparseCore lookup takes one id per position whatever the lengths say,
    so each key's ids are put in its first row.
    """
    values, lengths, per_key = [], [], []
    for names in table_features.values():
        ids = torch.cat([features[n] for n in names])
        values.append(ids)
        row_lengths = torch.zeros(rows, dtype=torch.int32)
        row_lengths[0] = ids.numel()
        lengths.append(row_lengths)
        per_key.append(ids.numel())
    return KeyedJaggedTensor(
        keys=list(table_features),
        values=torch.cat(values),
        lengths=torch.cat(lengths),
        length_per_key=per_key,
    )


def split_table_activations(
    table_features: Mapping[str, Sequence[str]],
    activations: Mapping[str, torch.Tensor],
    feature_ids: Mapping[str, int],
    lengths: Mapping[str, torch.Tensor],
) -> dict[str, SequenceEmbedding]:
    """Each feature's rows of its table's activations, with its lengths."""
    out = {}
    for table, names in table_features.items():
        parts = activations[table].split([feature_ids[n] for n in names])
        for name, emb in zip(names, parts):
            out[name] = SequenceEmbedding(lengths=lengths[name], embedding=emb)
    return out


def _torchrec_tpu(module: str) -> Any:
    """A module of ``torchrec.experimental.torch_tpu``, only in the TorchTPU
    image (see the module docstring)."""
    return importlib.import_module(f"torchrec.experimental.torch_tpu.{module}")


class SparseCoreTables:
    """The tables of one process's slice of the job, and its host-side input
    preprocessor."""

    def __init__(
        self,
        tables: Mapping[str, EmbeddingConfig],
        feature_ids: Mapping[str, int],
        rows: int,
        world: int,
        lr: float,
        eps: float,
        max_ids_per_partition: int,
        max_unique_ids_per_partition: int,
    ) -> None:
        embedding_configs = _torchrec_tpu("modules.embedding_configs")
        fused = _torchrec_tpu("modules.fused_embedding_modules")
        input_preprocessing = _torchrec_tpu("datasets.input_preprocessing")
        num_sc = _torchrec_tpu("modules.utils").get_num_sc_per_device()
        self.table_features: dict[str, list[str]] = {
            name: list(t.feature_names) for name, t in tables.items()
        }
        self.feature_ids: dict[str, int] = dict(feature_ids)
        self.feature_rows: dict[str, int] = {
            f: t.num_embeddings for t in tables.values() for f in t.feature_names
        }
        self.rows = rows
        sc_tables = [
            embedding_configs.SparseCoreEmbeddingConfig(
                config=dataclasses.replace(t, feature_names=[name]),
                max_seq_len=math.ceil(
                    sum(self.feature_ids[f] for f in t.feature_names) / rows
                ),
                max_ids_per_partition=max_ids_per_partition,
                max_unique_ids_per_partition=max_unique_ids_per_partition,
            )
            for name, t in tables.items()
        ]
        self.collection: torch.nn.Module = fused.SparseCoreFusedEmbeddingCollection(
            tables=sc_tables,
            optimizer_type=RowWiseAdagrad,
            optimizer_kwargs={"lr": lr, "eps": eps},
            batch_size=rows,
            global_device_count=world,
            num_sc_per_device=num_sc,
            # torch-tpu 0.3.0's activation unstack op fails to compile outside
            # the SparseCore lookup's graph ("SparseCore layout not allowed");
            # the plain view/transpose path needs no relayout.
            use_custom_embedding_formatting=False,
        )
        self.preprocessor: Any = input_preprocessing.SparseCoreInputPreprocessor(
            tables=sc_tables,
            batch_size=rows,
            global_device_count=world,
            num_sc_per_device=num_sc,
        )
        logger.info(
            "SparseCore tables: %d SparseCores per device x %d devices, %s",
            num_sc,
            world,
            {t.name: (t.num_embeddings, t.max_seq_len) for t in sc_tables},
        )

    def preprocess(
        self, features: Mapping[str, torch.Tensor], dummy_ids: Mapping[str, int]
    ) -> Any:
        """The SparseCore input for one step's ids (host tensors per feature),
        the last ``dummy_ids[k]`` of feature ``k`` being dummy-row ids."""
        spread = {
            k: spread_tail(features[k], dummy_ids[k], n)
            for k, n in self.feature_rows.items()
        }
        return self.preprocessor(
            merge_table_ids(self.table_features, spread, self.rows)
        )

    def lookup(
        self, sc_input: Any, lengths: Mapping[str, torch.Tensor]
    ) -> dict[str, SequenceEmbedding]:
        """Embeddings of every feature; backward updates the tables in place."""
        out = self.collection(sc_input)
        return split_table_activations(
            self.table_features,
            {t: jt.values() for t, jt in out.items()},
            self.feature_ids,
            lengths,
        )

    def stats(self) -> dict[str, Any]:
        """Per table, the partition fill and dropped ids of the last
        preprocessed step."""
        return self.preprocessor.last_stats.table_stats
