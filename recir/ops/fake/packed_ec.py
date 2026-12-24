# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Traceable TorchRec ``EmbeddingCollection`` forward with packed outputs.

TorchRec's sharded EC with ``use_index_dedup`` and ``use_packed_jagged_tensor``
looks up each unique ID once and returns packed JaggedTensors: the unique rows,
in the sharder's ``output_dtype``, plus, per feature, the reverse indices of its
IDs into them. Consumers either read the packed rows (``packed_values()`` and
``reverse_indices()``) or call ``materialize()``. ``patch_ec_for_packed_tracing``
gives an unsharded EC the same output, so RecIR traces the model on the unique
rows it trains on.

A traced input KJT must carry its per-key sizes (``length_per_key``): each
feature's reverse indices are split by them, so they keep the sizes of the
caller's IDs.
"""

from __future__ import annotations

import logging
import types
from collections.abc import Callable, Sequence
from functools import partial
from typing import cast

import torch
import torch.nn as nn
from recir.embedding.tbe.ops import dedup_sparse_features
from recir.ops.fake.kjt import _TRACEABLE_PATCHED
from torch._subclasses.fake_tensor import is_fake
from torchrec.modules.embedding_modules import EmbeddingCollection
from torchrec.sparse.jagged_tensor import JaggedTensor, KeyedJaggedTensor

logger: logging.Logger = logging.getLogger(__name__)

_PACKED_PATCHED: str = "_recir_packed_patched"


def packed_output_dtype(collection: EmbeddingCollection) -> torch.dtype | None:
    """Return the packed dtype only while the original RecIR forward is bound."""
    forward = collection.forward
    if type(forward) is not types.MethodType or forward.__self__ is not collection:
        return None
    fn = forward.__func__
    if (
        type(fn) is not partial
        or fn.func is not _packed_ec_forward
        or fn.args
        or fn.keywords.keys() != {"output_dtype"}
    ):
        return None
    dtype = fn.keywords["output_dtype"]
    return dtype if isinstance(dtype, torch.dtype) else None


def _packed_ec_forward(
    collection: EmbeddingCollection,
    features: KeyedJaggedTensor,
    *,
    output_dtype: torch.dtype,
    lookup: Callable[[list[torch.Tensor]], Sequence[torch.Tensor]] | None = None,
) -> dict[str, JaggedTensor]:
    """``lookup`` maps unique IDs to uncast rows in table registration order."""
    # Without per-key sizes, each feature's IDs, and so its reverse indices, get
    # sizes untied from the input's.
    if is_fake(features.values()) and features._length_per_key is None:
        raise ValueError(
            "A traced packed EC needs its input KJT's per-key sizes (`length_per_key`)."
        )
    jt_dict = features.to_dict()
    tables = []
    unique_ids = []
    embeddings = collection.embeddings.values()
    # Every table is deduplicated before the first lookup: the TBE transform
    # groups the tables' lookups and needs all of a group's IDs before its first.
    for table_index, embedding in enumerate(embeddings):
        jts = [jt_dict[name] for name in collection._feature_names[table_index]]
        ids = torch.cat([jt.values() for jt in jts])
        rows = cast(nn.Embedding, embedding).num_embeddings
        # One feature spanning the table: hash sizes [0, rows], offsets [0, 1].
        # Built with ops rather than constants, so the traced step holds no state
        # beyond the model's. The IDs keep their rows, which FBGEMM's dedup
        # kernels parallelize over, as in TorchRec's sharded EC. The op is called
        # by its Python name so that Lazy Imports loads the module registering it.
        _, unique, reverse = dedup_sparse_features(
            torch.cat([jt.lengths() for jt in jts]),
            ids,
            torch.arange(0, 2 * rows, rows, device=ids.device),
            torch.arange(2, device=ids.device),
        )
        # Split by the KJT's own per-key sizes, so each feature's reverse indices
        # keep the size symbol its IDs have.
        reverse_per_feature = reverse.split([jt.values().shape[0] for jt in jts])
        unique_ids.append(unique)
        tables.append((jts, reverse_per_feature))
    results = (
        lookup(unique_ids)
        if lookup is not None
        else (embedding(ids) for embedding, ids in zip(embeddings, unique_ids))
    )
    out: dict[str, JaggedTensor] = {}
    for names, (jts, reverse_per_feature), result in zip(
        collection._embedding_names_by_table, tables, results, strict=True
    ):
        packed = result.to(output_dtype)
        for name, jt, reverse in zip(names, jts, reverse_per_feature):
            out[name] = JaggedTensor.from_packed_values(
                packed,
                reverse,
                lengths=jt.lengths(),
                weights=jt.values() if collection._need_indices else None,
            )
    return out


def patch_ec_for_packed_tracing(model: nn.Module, output_dtype: torch.dtype) -> int:
    """Make each ``EmbeddingCollection`` in ``model`` return packed
    JaggedTensors, one packed buffer per table in ``output_dtype``: pass the
    output dtype of the TBE config that TorchRec's EC sharder would take.

    ``recir::dedup_sparse_features`` deduplicates each table's IDs; its fake
    kernel gives the unique count an unbacked size. A traced input KJT must carry
    its per-key sizes to split the reverse indices.

    The packed forward replaces a ``patch_ec_for_tracing`` forward and is kept
    by a later ``patch_ec_for_tracing``; a collection is packed at most once.
    Returns the number of collections patched.
    """
    forward = partial(_packed_ec_forward, output_dtype=output_dtype)
    patched = 0
    for fqn, module in model.named_modules():
        if not isinstance(module, EmbeddingCollection) or getattr(
            module, _PACKED_PATCHED, False
        ):
            continue
        module.forward = types.MethodType(forward, module)
        setattr(module, _PACKED_PATCHED, True)
        setattr(module, _TRACEABLE_PATCHED, True)
        patched += 1
        logger.info("Patched %s at %s for packed tracing", type(module).__name__, fqn)
    return patched
