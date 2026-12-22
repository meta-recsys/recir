# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The vanilla TorchTPU trainer's step, run eagerly on CPU in one process."""

import os
import tempfile
import types
import unittest
from typing import Any
from unittest import mock

import generative_recommenders.ops.hstu_attention as gr_hstu_attention
import generative_recommenders.ops.pytorch.pt_jagged_tensors as gr_jagged
import torch
import torch.distributed as dist
from recir.examples.dlrmv3.common.data import TokenBudgetBatch
from recir.examples.dlrmv3.torchtpu import (
    attention,
    sparsecore,
    tpu_kernels,
    vanilla_train,
)
from recir.examples.dlrmv3.torchtpu.tests.pallas_cpu import cpu_ops
from torch.utils._python_dispatch import TorchDispatchMode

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
    "--dense_dtype",
    "fp32",
    "--compile",
    "0",
    "--compile_optimizer",
    "0",
]


class _RecordOps(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.ops: set[str] = set()

    def __torch_dispatch__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        self.ops.add(func._schema.name)
        return func(*args, **(kwargs or {}))


def _tables(dmp: torch.nn.Module) -> torch.Tensor:
    return torch.cat(
        [t.local_tensor().flatten().clone() for t in dmp.state_dict().values()]
    )


class _GatherTables:
    """``SparseCoreTables`` whose lookup gathers rows of the given (unsharded)
    tables: the step's SparseCore branch without SparseCores."""

    def __init__(
        self,
        weights: dict[str, torch.Tensor],
        table_features: dict[str, list[str]],
        feature_ids: dict[str, int],
        rows: int,
    ) -> None:
        self.weights = weights
        self.table_features = table_features
        self.feature_ids = feature_ids
        self.rows = rows
        self.dummy_ids: dict[str, int] = {}

    def preprocess(
        self, features: dict[str, torch.Tensor], dummy_ids: dict[str, int]
    ) -> Any:
        self.dummy_ids = dummy_ids
        kjt = sparsecore.merge_table_ids(self.table_features, features, self.rows)
        # Moved "to the device" as the merged KJT itself.
        return types.SimpleNamespace(to=lambda *a, **k: kjt)

    def lookup(self, sc_input: Any, lengths: dict[str, torch.Tensor]) -> dict[str, Any]:
        activations = {
            t: torch.nn.functional.embedding(jt.values(), self.weights[t])
            for t, jt in sc_input.to_dict().items()
        }
        return sparsecore.split_table_activations(
            self.table_features, activations, self.feature_ids, lengths
        )


class VanillaTPUStepTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls._env = mock.patch.dict(os.environ, {"LOCAL_WORLD_SIZE": "1"})
        cls._env.start()
        dist.init_process_group(
            "gloo",
            init_method=f"file://{cls._tmp.name}/store",
            rank=0,
            world_size=1,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        dist.destroy_process_group()
        cls._env.stop()
        cls._tmp.cleanup()

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.cfg, self.args = vanilla_train.parse_args(SMALL)
        cpu = torch.device("cpu")
        self.module = vanilla_train.build_module(self.cfg, self.args, cpu)
        self.step = vanilla_train.VanillaTPUStep(
            self.module, cpu, 1, self.args, self.cfg
        )
        train_dl, _ = vanilla_train.make_loaders(self.cfg, self.module, 1, 0)
        self.batch: TokenBudgetBatch = next(iter(train_dl))

    def test_split_step_matches_full_forward(self) -> None:
        torch.manual_seed(1)
        split, _, _, _ = self.step._dense_forward(*self.step._lookup(self.batch))
        torch.manual_seed(1)

        full, _ = self.module(*self.batch.flat())

        torch.testing.assert_close(split, full)

    @mock.patch.dict(os.environ, {"RECIR_HSTU_BLOCK": "32"})
    def test_pallas_attention_matches_pytorch(self) -> None:
        torch.manual_seed(1)
        expected, _, _, _ = self.step._dense_forward(*self.step._lookup(self.batch))
        pallas = attention.make_hstu_mha(cpu_ops(), interpret=True)

        with mock.patch.object(gr_hstu_attention, "pytorch_hstu_mha", pallas):
            torch.manual_seed(1)
            actual, _, _, _ = self.step._dense_forward(*self.step._lookup(self.batch))

        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

    def test_train_step_updates_dense_weights_and_tables(self) -> None:
        dense_before = [p.detach().clone() for p in self.step.dense_params]
        tables_before = _tables(self.module.model._embedding_collection)

        losses = self.step.train_step(self.batch)

        self.assertTrue(bool(torch.isfinite(losses).all()))
        changed = [
            not torch.equal(b, p) for b, p in zip(dense_before, self.step.dense_params)
        ]
        self.assertTrue(any(changed))
        self.assertFalse(
            torch.equal(tables_before, _tables(self.module.model._embedding_collection))
        )

    def test_activation_checkpointing_trains(self) -> None:
        cfg, args = vanilla_train.parse_args(
            SMALL + ["--activation_checkpointing", "1"]
        )
        step = vanilla_train.VanillaTPUStep(
            self.module, torch.device("cpu"), 1, args, cfg
        )
        dense_before = [p.detach().clone() for p in step.dense_params]

        losses = step.train_step(self.batch)

        self.assertTrue(bool(torch.isfinite(losses).all()))
        self.assertTrue(
            any(not torch.equal(b, p) for b, p in zip(dense_before, step.dense_params))
        )
        assert step.dropout_seed is not None
        self.assertEqual(int(step.dropout_seed), 1)

    def test_dense_program_needs_only_registered_fbgemm_ops(self) -> None:
        with torch.no_grad():
            seq_emb, *rest = self.step._lookup(self.batch)
        seq_emb = {
            k: v._replace(embedding=v.embedding.detach().requires_grad_())
            for k, v in seq_emb.items()
        }

        with (
            mock.patch.object(
                gr_jagged,
                "_concat_2D_jagged_jagged",
                tpu_kernels.concat_2D_jagged_jagged,
            ),
            mock.patch.object(
                gr_jagged,
                "_split_2D_jagged_jagged",
                tpu_kernels.split_2D_jagged_jagged,
            ),
            _RecordOps() as recorded,
        ):
            losses, _, _, _ = self.step._dense_forward(seq_emb, *rest)
            losses.sum().backward()

        # profiler:: ops are GR's record_function markers, which Dynamo drops.
        custom = {
            op
            for op in recorded.ops
            if not op.startswith(("aten::", "prim::", "profiler::"))
        }
        tpu_kernels.register("PrivateUse1")
        missing = {
            op
            for op in custom
            if not torch._C._dispatch_has_computed_kernel_for_dispatch_key(
                op, "PrivateUse1"
            )
        }
        self.assertIn("fbgemm::jagged_to_padded_dense_forward", custom)
        self.assertIn("recir::concat_2d_jagged", custom)
        self.assertEqual(missing, set(), f"no TPU kernel for {missing}")

    def test_lookup_hides_tpu_check_from_torchrec(self) -> None:
        def internal_only() -> bool:
            raise RuntimeError("is_available is internal to TorchTPU")

        fake_tpu = types.SimpleNamespace(is_available=internal_only)
        seen: list[bool] = []
        preprocess = self.module.model.preprocess

        def recording_preprocess(*args: Any, **kwargs: Any) -> Any:
            seen.append(fake_tpu.is_available())
            return preprocess(*args, **kwargs)

        with (
            mock.patch.object(torch, "tpu", fake_tpu, create=True),
            mock.patch.object(self.module.model, "preprocess", recording_preprocess),
        ):
            self.step._lookup(self.batch)

        self.assertEqual(seen, [False])
        self.assertIs(fake_tpu.is_available, internal_only)

    def _kjts(self) -> tuple[Any, Any]:
        b = self.batch
        return self.module._kjts(b.uih_seq, b.uih_lengths, b.ctx, b.cand)

    def test_feature_ids_per_step_match_the_batch(self) -> None:
        uih, cand = self._kjts()

        counts = sparsecore.feature_ids_per_step(
            self.module.layout, self.cfg.batch_size
        )

        self.assertEqual(
            counts,
            {
                **dict(zip(uih.keys(), uih.length_per_key())),
                **dict(zip(cand.keys(), cand.length_per_key())),
            },
        )

    def test_dummy_ids_are_the_zero_filled_tail(self) -> None:
        uih, cand = self._kjts()
        real = self.cfg.batch_size

        dummy = sparsecore.dummy_ids_per_step(
            self.module.layout, real, self.batch.uih_lengths
        )

        for kjt in (uih, cand):
            for k, jt in kjt.to_dict().items():
                values = jt.values()
                self.assertFalse(values[values.numel() - dummy[k] :].any(), k)
        tokens = self.module.layout.tokens(real)
        real_tokens = int(self.batch.uih_lengths[:real].sum())
        for k in self.module.layout.seq_keys:
            self.assertEqual(dummy[k], tokens - real_tokens)

    def test_lengths_only_keeps_payload_and_lengths(self) -> None:
        model = self.module.model
        layout = self.module.layout
        kw = {
            "max_uih_len": layout.uih_len,
            "max_num_candidates": layout.num_candidates,
        }
        host = model.preprocess(*self._kjts(), **kw)

        with mock.patch.object(
            model, "_embedding_collection", vanilla_train.LengthsOnly()
        ):
            lengths_only = model.preprocess(*self._kjts(), **kw)

        torch.testing.assert_close(lengths_only[1:], host[1:])
        self.assertEqual(lengths_only[0].keys(), host[0].keys())
        for k, e in lengths_only[0].items():
            torch.testing.assert_close(e.lengths, host[0][k].lengths)
            self.assertEqual(e.embedding.numel(), 0)

    def test_sparsecore_branch_matches_host_lookup(self) -> None:
        with torch.no_grad():
            expected = self.step._lookup(self.batch)
        ec = self.module.model._embedding_collection
        weights = {
            k.split(".")[-2]: t.local_tensor() for k, t in ec.state_dict().items()
        }
        tables = self.cfg.embedding_tables()

        gather = _GatherTables(
            weights,
            {name: list(t.feature_names) for name, t in tables.items()},
            sparsecore.feature_ids_per_step(self.module.layout, self.cfg.batch_size),
            self.module.layout.rows(self.cfg.batch_size),
        )
        self.step.sparse = gather  # pyrefly: ignore[bad-assignment]
        with (
            torch.no_grad(),
            mock.patch.object(
                self.module.model, "_embedding_collection", vanilla_train.LengthsOnly()
            ),
        ):
            actual = self.step._lookup(self.batch)

        torch.testing.assert_close(actual[1:], expected[1:])
        self.assertEqual(actual[0].keys(), expected[0].keys())
        for k, e in actual[0].items():
            torch.testing.assert_close(e, expected[0][k])
        self.assertEqual(
            gather.dummy_ids,
            sparsecore.dummy_ids_per_step(
                self.module.layout, self.cfg.batch_size, self.batch.uih_lengths
            ),
        )

    def test_unsupported_options_raise(self) -> None:
        with self.assertRaises(NotImplementedError):
            vanilla_train.parse_args(SMALL + ["--warmup_iters", "10"])
