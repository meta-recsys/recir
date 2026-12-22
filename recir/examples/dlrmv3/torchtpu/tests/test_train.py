# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The recir TorchTPU trainer's dense-model options, run eagerly on CPU."""

import copy
import dataclasses
import unittest

import torch
from generative_recommenders.common import HammerKernel
from generative_recommenders.modules.stu import STULayer
from recir.examples.dlrmv3.common.data import (
    make_dataset,
    make_train_eval_loaders,
    TokenBudgetBatch,
    TokenBudgetCollate,
)
from recir.examples.dlrmv3.torchtpu import train
from recir.training.compile import LR_ITER_BUFFER
from torchrec.modules.embedding_modules import EmbeddingCollection

SMALL = [
    "--dataset",
    "debug",
    "--embedding_dim",
    "64",
    "--num_layers",
    "2",
    "--hash_size",
    "1000",
    "--uih_len",
    "64",
    "--batch_size",
    "4",
    "--num_workers",
    "0",
]


class TrainModuleTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.cfg, self.args = train._parse(SMALL)
        hstu = self.cfg.hstu_config()
        tables = self.cfg.embedding_tables()
        layout = self.cfg.layout(hstu)
        self.module = train.DLRMv3TorchTPUTrainModule(
            hstu, tables, layout, kernel=HammerKernel.PYTORCH
        )
        # DlrmHSTU builds its tables on the meta device.
        meta_ec = self.module.model._embedding_collection
        self.module.model._embedding_collection = EmbeddingCollection(
            tables=meta_ec.embedding_configs(), device=torch.device("cpu")
        )
        dataset = make_dataset(
            self.cfg.dataset, self.cfg.data_root, hstu, tables, layout
        )
        train_dl, _ = make_train_eval_loaders(
            dataset,
            TokenBudgetCollate(layout, hstu, self.cfg.batch_size, 1),
            self.cfg.batch_size,
            self.cfg.train_split,
            0,
            1,
            0,
            self.cfg.seed,
            pin_memory=False,
        )
        self.batch: TokenBudgetBatch = next(iter(train_dl))

    def _recomputed(self, step: int) -> train.DLRMv3TorchTPUTrainModule:
        module = copy.deepcopy(self.module)
        transform = train.recompute_stu_layers(module, rank=1, world=2)
        module.register_buffer(LR_ITER_BUFFER, torch.tensor(step))
        for fqn in transform.submodule_fqns:
            self.assertIsInstance(module.get_submodule(fqn), STULayer)
        self.assertEqual(len(transform.submodule_fqns), 2)
        return module

    def test_recomputed_layers_match_without_dropout(self) -> None:
        recomputed = self._recomputed(step=0)
        self.module.eval()
        recomputed.eval()
        with torch.no_grad():
            expected, _ = self.module(*self.batch.flat())
            actual, _ = recomputed(*self.batch.flat())
        torch.testing.assert_close(actual, expected)

    def test_recomputed_dropout_is_keyed_on_the_step(self) -> None:
        first = self._recomputed(step=3)
        again = self._recomputed(step=3)
        # Dropout outside the HSTU layers still draws from the global RNG.
        torch.manual_seed(1)
        expected, _ = first(*self.batch.flat())
        torch.manual_seed(1)
        actual, _ = again(*self.batch.flat())
        torch.testing.assert_close(actual, expected)

    def test_bf16_trunk_trains(self) -> None:
        self.module._bf16_trunk = True
        losses, _ = self.module(*self.batch.flat())
        self.assertTrue(torch.isfinite(losses).all())
        losses.sum().backward()
        grads = [p.grad for p in self.module.parameters() if p.grad is not None]
        self.assertTrue(grads)

    def test_aligned_layout_rows_are_a_multiple(self) -> None:
        layout = self.module.layout
        aligned = train._AlignedFeatureLayout(
            **dataclasses.asdict(layout), row_multiple=4
        )
        for real_rows in (1, 3, 4, 7):
            self.assertEqual(aligned.rows(real_rows) % 4, 0, real_rows)
            self.assertGreaterEqual(aligned.rows(real_rows), layout.rows(real_rows))

    def test_sparsecore_kjt_drops_dummy_rows(self) -> None:
        real_rows = self.cfg.batch_size
        total_rows = int(self.batch.uih_lengths.shape[0])
        self.assertGreater(total_rows, real_rows)

        self.module._real_rows = real_rows
        kjt = train._sc_kjt_for_batch(self.batch, self.module)
        self.module._real_rows = None
        full = train._sc_kjt_for_batch(self.batch, self.module)

        self.assertEqual(kjt.stride(), real_rows)
        self.assertEqual(full.stride(), total_rows)
        self.assertEqual(kjt.keys(), full.keys())

    def test_options_parse(self) -> None:
        _, args = train._parse(
            SMALL
            + [
                "--sparse_backend",
                "sparsecore",
                "--attention_backend",
                "pallas",
                "--activation_checkpointing",
                "1",
                "--window",
                "40,240",
            ]
        )
        self.assertEqual(args.sparse_backend, "sparsecore")
        self.assertEqual(args.dense_dtype, "bf16")
        with self.assertRaises(ValueError):
            train._parse(SMALL + ["--window", "240,40"])
        with self.assertRaises(NotImplementedError):
            train._parse(SMALL + ["--eval_every", "10"])
