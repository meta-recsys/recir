# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest

from recir.examples.dlrmv3.common.config import DLRMv3TrainConfig
from recir.utils.meta_tensor_init import table_init_bounds
from torchrec.distributed.embedding_types import OptimType
from torchrec.optim.clipping import GradientClipping


class EmbeddingTablesTest(unittest.TestCase):
    def test_resized_tables_init_for_their_own_row_count(self) -> None:
        tables = DLRMv3TrainConfig(hash_size=1000).embedding_tables()
        bound = math.sqrt(1.0 / 1000)
        for name, config in tables.items():
            self.assertEqual(config.num_embeddings, 1000, name)
            low, high = table_init_bounds(config)
            self.assertAlmostEqual(low, -bound, msg=name)
            self.assertAlmostEqual(high, bound, msg=name)


class RecipeTest(unittest.TestCase):
    def test_adamw_recipe_with_warmup(self) -> None:
        cfg = DLRMv3TrainConfig(recipe="adamw", warmup_steps=170)
        dense = cfg.dense_optimizer()
        self.assertEqual(dense.optim_type, OptimType.ADAMW)
        self.assertEqual((dense.lr, dense.beta1, dense.beta2), (4e-4, 0.9, 0.998))
        self.assertEqual(dense.weight_decay, 1e-4)
        self.assertEqual(dense.gradient_clipping, GradientClipping.VALUE)
        self.assertEqual(dense.max_gradient, 1.0)
        sparse = cfg.sparse_optimizer()
        self.assertEqual(sparse.optim_type, OptimType.ROWWISE_ADAGRAD)
        self.assertEqual((sparse.lr, sparse.eps), (0.02, 1e-3))
        for opt in (dense, sparse):
            (stage,) = opt.lr_warmup_schedule
            self.assertEqual((stage.max_iters, stage.value), (170, 0.1))

    def test_default_recipe_is_unchanged(self) -> None:
        dense = DLRMv3TrainConfig().dense_optimizer()
        self.assertEqual(dense.optim_type, OptimType.ADAM)
        self.assertEqual(dense.lr, 1e-3)
        self.assertEqual(dense.gradient_clipping, GradientClipping.NONE)
        self.assertEqual(dense.lr_warmup_schedule, [])
        sparse = DLRMv3TrainConfig().sparse_optimizer()
        self.assertEqual((sparse.lr, sparse.eps), (1e-3, 1e-8))

    def test_invalid_recipe_options_raise(self) -> None:
        with self.assertRaises(ValueError):
            DLRMv3TrainConfig(recipe="adam")
        with self.assertRaises(ValueError):
            DLRMv3TrainConfig(warmup_steps=10, warmup_iters=10)
