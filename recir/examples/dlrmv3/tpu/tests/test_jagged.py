# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from typing import Any

import generative_recommenders.ops.jagged_tensors as gr_jagged_tensors
import torch
from generative_recommenders.common import HammerKernel, set_dev_mode
from generative_recommenders.ops.pytorch.pt_jagged_tensors import (
    pytorch_concat_2D_jagged,
    pytorch_split_2D_jagged,
)
from recir.examples.dlrmv3.common.config import DLRMv3TrainConfig
from recir.examples.dlrmv3.common.data import make_dataset, TokenBudgetCollate
from recir.examples.dlrmv3.common.model import DlrmV3TrainModule
from recir.examples.dlrmv3.tpu.jagged import (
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

        with recir_jagged_ops():
            graph = make_fx(lambda *xs: module(*xs)[0].sum())(*batch.flat())
        targets = [n.target for n in graph.graph.nodes]
        self.assertGreater(targets.count(torch.ops.recir.concat_2d_jagged.default), 0)
        self.assertGreater(targets.count(torch.ops.recir.split_2d_jagged.default), 0)

        want_loss, want_grads = step()
        with recir_jagged_ops():
            got_loss, got_grads = step()
        self.assertIs(
            gr_jagged_tensors.pytorch_concat_2D_jagged, pytorch_concat_2D_jagged
        )
        torch.testing.assert_close(got_loss, want_loss)
        for name, grad in want_grads.items():
            torch.testing.assert_close(got_grads[name], grad, msg=name)
