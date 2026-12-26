# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from typing import Any

import generative_recommenders.ops.jagged_tensors as gr_jagged_tensors
import jax.numpy as jnp
import numpy as np
import torch
from generative_recommenders.common import HammerKernel, set_dev_mode
from generative_recommenders.ops.pytorch.pt_jagged_tensors import (
    pytorch_concat_2D_jagged,
    pytorch_split_2D_jagged,
)
from generative_recommenders.ops.pytorch.pt_position import (
    pytorch_add_timestamp_positional_embeddings,
)
from recir.examples.dlrmv3.common.config import DLRMv3TrainConfig
from recir.examples.dlrmv3.common.data import make_dataset, TokenBudgetCollate
from recir.examples.dlrmv3.common.model import DlrmV3TrainModule
from recir.examples.dlrmv3.tpu.jagged import (
    _padded_rows_jax,
    _position_indices_jax,
    _register_position_op,
    add_timestamp_positional_embeddings,
    concat_2D_jagged,
    recir_jagged_ops,
    split_2D_jagged,
)
from torch.fx.experimental.proxy_tensor import make_fx


def _offsets(lengths: list[int]) -> torch.Tensor:
    return torch.ops.fbgemm.asynchronous_complete_cumsum(torch.tensor(lengths))


class OpsTest(unittest.TestCase):
    def test_concat_matches_gr(self) -> None:
        torch.manual_seed(0)
        left, right = [3, 0, 5, 2], [1, 2, 0, 3]
        values_left = torch.randn(sum(left), 4)
        values_right = torch.randn(sum(right), 4)
        args = (values_left, values_right, 5, 3, _offsets(left), _offsets(right))
        torch.testing.assert_close(
            concat_2D_jagged(*args), pytorch_concat_2D_jagged(*args)
        )

    def test_concat_dense_left_matches_gr(self) -> None:
        torch.manual_seed(0)
        right = [1, 2, 0, 3]
        values_left = torch.randn(4 * 2, 1)
        values_right = torch.randn(sum(right), 1)
        args = (values_left, values_right, 2, 3, None, _offsets(right))
        torch.testing.assert_close(
            concat_2D_jagged(*args), pytorch_concat_2D_jagged(*args)
        )

    def test_split_matches_gr(self) -> None:
        torch.manual_seed(0)
        left, right = [3, 0, 5, 2], [1, 2, 0, 3]
        values = torch.randn(sum(left) + sum(right), 4)
        args = (8, values, 5, 3, _offsets(left), _offsets(right), sum(left), None)
        for got, want in zip(split_2D_jagged(*args), pytorch_split_2D_jagged(*args)):
            torch.testing.assert_close(got, want)


def _position_inputs() -> dict[str, Any]:
    torch.manual_seed(0)
    lengths = torch.tensor([6, 0, 9, 1, 4])
    num_targets = torch.tensor([2, 0, 3, 1, 0])
    offsets = _offsets(lengths.tolist())
    n = int(lengths.sum())
    return {
        "seq_embeddings": torch.randn(n, 8, requires_grad=True),
        "seq_offsets": offsets,
        "pos_embeddings": torch.randn(12, 8, requires_grad=True),
        "ts_embeddings": torch.randn(20, 8, requires_grad=True),
        "timestamps": torch.randint(0, 50_000, (n,)),
        "max_seq_len": 9,
        "max_contextual_seq_len": 1,
        "seq_lengths": lengths,
        "num_targets": num_targets,
        "interleave_targets": False,
        "time_bucket_fn": "sqrt",
    }


class PositionTest(unittest.TestCase):
    def test_matches_gr(self) -> None:
        _register_position_op()
        # Without num_targets GR's padded positions index its table out of
        # range, so only the targets form is compared.
        for time_bucket_fn in ("sqrt", "log"):
            inputs = _position_inputs()
            inputs["time_bucket_fn"] = time_bucket_fn
            tensors = [
                inputs[k] for k in ("seq_embeddings", "pos_embeddings", "ts_embeddings")
            ]
            got = add_timestamp_positional_embeddings(**inputs)
            got_grads = torch.autograd.grad(got.square().sum(), tensors)
            want = pytorch_add_timestamp_positional_embeddings(**inputs)
            want_grads = torch.autograd.grad(want.square().sum(), tensors)
            torch.testing.assert_close(got, want, rtol=0, atol=0)
            for g, w in zip(got_grads, want_grads):
                torch.testing.assert_close(g, w, rtol=0, atol=0)

    def test_lowering_matches_eager(self) -> None:
        _register_position_op()
        inputs = _position_inputs()
        offsets, num_targets, timestamps = (
            inputs["seq_offsets"],
            inputs["num_targets"],
            inputs["timestamps"],
        )
        for log_buckets in (False, True):
            want = torch.ops.dlrmv3.position_indices(
                offsets, num_targets, timestamps, 1, 12, 7, log_buckets
            )
            got = _position_indices_jax(
                jnp.asarray(offsets.numpy()),
                jnp.asarray(num_targets.numpy()),
                jnp.asarray(timestamps.numpy()),
                1,
                12,
                7,
                log_buckets,
            )
            for g, w in zip(got, want):
                np.testing.assert_array_equal(np.asarray(g), w.numpy())


class PaddedRowsTest(unittest.TestCase):
    def test_lowering_matches_eager(self) -> None:
        _register_position_op()
        torch.manual_seed(0)
        lengths = [3, 0, 5, 2]
        values = torch.randn(sum(lengths), 4)
        offsets = _offsets(lengths)
        want = torch.ops.dlrmv3.padded_rows(values, offsets, 6)
        got = _padded_rows_jax(
            jnp.asarray(values.numpy()), jnp.asarray(offsets.numpy()), 6
        )
        np.testing.assert_array_equal(np.asarray(got), want.numpy())


class ModelTest(unittest.TestCase):
    def test_step_matches_gr(self) -> None:
        torch.manual_seed(0)
        set_dev_mode(True)
        cfg = DLRMv3TrainConfig(
            dataset="debug",
            dense_dtype="fp32",
            uih_len=16,
            num_candidates=3,
            embedding_dim=16,
            num_layers=2,
            hash_size=1000,
        )
        hstu = cfg.hstu_config()
        tables = cfg.embedding_tables()
        layout = cfg.layout(hstu)
        module = DlrmV3TrainModule(hstu, tables, layout, kernel=HammerKernel.PYTORCH)
        module.model._embedding_collection.to_empty(device=torch.device("cpu"))
        for weight in module.model._embedding_collection.parameters():
            torch.nn.init.uniform_(weight, -0.01, 0.01)
        dataset = make_dataset(cfg.dataset, cfg.data_root, hstu, tables, layout)
        collate = TokenBudgetCollate(layout, hstu, real_rows=3, num_blocks=2)
        batch = collate([dataset[i] for i in range(6)])

        def step() -> tuple[torch.Tensor, dict[str, Any]]:
            module.zero_grad()
            torch.manual_seed(1)
            loss, _ = module(*batch.flat())
            loss.sum().backward()
            grads = {
                n: p.grad.clone()
                for n, p in module.named_parameters()
                if p.grad is not None
            }
            return loss.detach(), grads

        with recir_jagged_ops(positions=True):
            graph = make_fx(lambda *xs: module(*xs)[0].sum())(*batch.flat())
        targets = [n.target for n in graph.graph.nodes]
        self.assertGreater(targets.count(torch.ops.recir.concat_2d_jagged.default), 0)
        self.assertGreater(targets.count(torch.ops.recir.split_2d_jagged.default), 0)
        self.assertGreater(targets.count(torch.ops.dlrmv3.position_indices.default), 0)

        want_loss, want_grads = step()
        with recir_jagged_ops(positions=True):
            got_loss, got_grads = step()
        self.assertIs(
            gr_jagged_tensors.pytorch_concat_2D_jagged, pytorch_concat_2D_jagged
        )
        torch.testing.assert_close(got_loss, want_loss)
        for name, grad in want_grads.items():
            torch.testing.assert_close(got_grads[name], grad, msg=name)
