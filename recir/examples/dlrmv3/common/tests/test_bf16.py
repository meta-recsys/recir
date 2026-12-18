# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from typing import List

import torch
from generative_recommenders.common import HammerKernel, set_dev_mode
from recir.examples.dlrmv3.common.config import DLRMv3TrainConfig
from recir.examples.dlrmv3.common.data import make_dataset, TokenBudgetCollate
from recir.examples.dlrmv3.common.model import DlrmV3TrainModule
from torch.fx.experimental.proxy_tensor import make_fx

_MATMULS = {
    torch.ops.aten.mm.default,
    torch.ops.aten.addmm.default,
    torch.ops.aten.bmm.default,
}


def _traced_matmul_dtypes(dense_dtype: str) -> List[torch.dtype]:
    """Output dtypes of the matmuls in a CPU trace of the forward, as the TPU
    trainer traces it."""
    torch.manual_seed(0)
    set_dev_mode(True)
    cfg = DLRMv3TrainConfig(
        dataset="debug",
        dense_dtype=dense_dtype,
        uih_len=8,
        num_candidates=2,
        embedding_dim=16,
        num_layers=1,
        hash_size=1000,
    )
    hstu = cfg.hstu_config()
    tables = cfg.embedding_tables()
    layout = cfg.layout(hstu)
    module = DlrmV3TrainModule(
        hstu,
        tables,
        layout,
        kernel=HammerKernel.PYTORCH,
        bf16_training=cfg.bf16_training,
    )
    # DlrmHSTU builds its tables on meta; the trainers' embedding backends
    # replace them.
    tables_module = module.model._embedding_collection
    tables_module.to_empty(device=torch.device("cpu"))
    for weight in tables_module.parameters():
        torch.nn.init.uniform_(weight, -0.01, 0.01)
    dataset = make_dataset(cfg.dataset, cfg.data_root, hstu, tables, layout)
    batch = TokenBudgetCollate(layout, hstu, real_rows=2)([dataset[0], dataset[1]])

    def loss(*inputs: torch.Tensor) -> torch.Tensor:
        return module(*inputs)[0].sum()

    gm = make_fx(loss)(*batch.flat())
    return [
        n.meta["val"].dtype
        for n in gm.graph.nodes
        if n.op == "call_function" and n.target in _MATMULS
    ]


class Bf16Test(unittest.TestCase):
    def test_bf16_casts_the_trunk_matmuls_only(self) -> None:
        dtypes = _traced_matmul_dtypes("bf16")
        self.assertIn(torch.bfloat16, dtypes)
        # The prediction heads stay outside the autocast region, as on GPU.
        self.assertIn(torch.float32, dtypes)

    def test_fp32_has_no_bf16_matmuls(self) -> None:
        dtypes = _traced_matmul_dtypes("fp32")
        self.assertTrue(dtypes)
        self.assertNotIn(torch.bfloat16, dtypes)


class ArchPresetTest(unittest.TestCase):
    def test_rankfm_preset_fills_unset_flags(self) -> None:
        cfg = DLRMv3TrainConfig(arch="rankfm")
        hstu = cfg.hstu_config()
        self.assertEqual(hstu.hstu_attn_num_layers, 14)
        self.assertEqual(hstu.hstu_embedding_table_dim, 256)
        self.assertEqual(hstu.hstu_transducer_embedding_dim, 512)
        self.assertEqual(cfg.resolved_uih_len(hstu), 768)
        for table in cfg.embedding_tables().values():
            self.assertEqual(table.embedding_dim, 256)

    def test_explicit_flags_win(self) -> None:
        cfg = DLRMv3TrainConfig(arch="rankfm", num_layers=2, uih_len=128)
        self.assertEqual(cfg.hstu_config().hstu_attn_num_layers, 2)
        self.assertEqual(cfg.uih_len, 128)
        self.assertEqual(cfg.embedding_dim, 256)

    def test_unknown_values_raise(self) -> None:
        with self.assertRaises(ValueError):
            DLRMv3TrainConfig(arch="nope")
        with self.assertRaises(ValueError):
            DLRMv3TrainConfig(dense_dtype="fp16")
