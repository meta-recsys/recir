# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import unittest
from unittest.mock import MagicMock

import torch
import torch.nn as nn
from recir.api import _make_hybrid_sparse_transform
from recir.distributed.parallel_mode import HybridParallel
from recir.distributed.sharding_plan import EmbeddingShardingPlan, EmbeddingShardingType
from recir.region_transforms import RegionTransform, SparseEmbeddingTransform
from torch.distributed.tensor import DeviceMesh


class SparseTransformLifecycleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = nn.ModuleDict({"embedding": nn.Embedding(4, 2)})
        self.opt = torch.optim.SGD(self.model.parameters(), lr=0.1, foreach=True)
        self.mode = HybridParallel(
            embedding_plan=EmbeddingShardingPlan(
                sharding_map={"embedding.weight": EmbeddingShardingType.ROW_WISE}
            )
        )
        mesh = MagicMock(spec=DeviceMesh)
        mesh.size.return_value = 2
        mesh._dim_group_names = ["fake_test_group"]
        self.mode._mesh = mesh

    def test_factory_is_only_used_for_training(self) -> None:
        fqns = {"embedding.weight"}
        default = _make_hybrid_sparse_transform(self.mode, fqns, self.model, [self.opt])
        self.assertIsInstance(default, SparseEmbeddingTransform)
        factory = MagicMock(return_value=RegionTransform())
        self.mode.sparse_transform_factory = factory
        train = _make_hybrid_sparse_transform(self.mode, fqns, self.model, [self.opt])
        evaluation = _make_hybrid_sparse_transform(self.mode, fqns, self.model, [])
        self.assertIs(train, factory.return_value)
        self.assertIsInstance(evaluation, SparseEmbeddingTransform)
        factory.assert_called_once_with(fqns, self.mode.mesh, self.model)

    def test_sparse_transform_factory_rejects_wrong_type(self) -> None:
        self.mode.sparse_transform_factory = lambda *_: object()
        with self.assertRaisesRegex(TypeError, "must return a RegionTransform"):
            _make_hybrid_sparse_transform(
                self.mode, {"embedding.weight"}, self.model, [self.opt]
            )
