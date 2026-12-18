# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Per-host merged KJT for the TPU sparse arch's input break."""

import unittest
from typing import Any, List, Tuple

import torch
from generative_recommenders.common import HammerKernel, set_dev_mode
from recir.embedding.tpu import _slice_per_feature
from recir.examples.dlrmv3.common.config import DLRMv3TrainConfig
from recir.examples.dlrmv3.common.data import make_dataset, TokenBudgetCollate
from recir.examples.dlrmv3.common.model import DlrmV3TrainModule
from recir.examples.dlrmv3.tpu.preprocess_break import PreprocessBreakDispatcher

_REAL_ROWS = 3
_BLOCKS = 4  # 2 hosts x 2 chips


def _setup() -> Tuple[DlrmV3TrainModule, Any]:
    torch.manual_seed(0)
    set_dev_mode(True)
    cfg = DLRMv3TrainConfig(
        dataset="debug",
        dense_dtype="fp32",
        uih_len=16,
        num_candidates=3,
        embedding_dim=16,
        num_layers=1,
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
    collate = TokenBudgetCollate(layout, hstu, real_rows=_REAL_ROWS, num_blocks=1)
    blocks = [
        collate([dataset[b * _REAL_ROWS + i] for i in range(_REAL_ROWS)])
        for b in range(_BLOCKS)
    ]
    return module, blocks


def _cat(blocks: Any) -> Tuple[torch.Tensor, ...]:
    return tuple(torch.cat(t) for t in zip(*(b.flat() for b in blocks)))


def _block_ids(module: DlrmV3TrainModule, block: Any) -> List[torch.Tensor]:
    """One block's ids per key (its merged ids sliced as a single chip's)."""
    values, lengths = module.merged_sparse_inputs(*block.flat()[:4])
    ids_2d, _ = _slice_per_feature(
        values,
        lengths,
        module.layout.kjt_keys,
        module.layout.feature_totals(_REAL_ROWS),
    )
    return [ids[0] for ids in ids_2d]


class PreprocessBreakTest(unittest.TestCase):
    def test_per_host_merged_ids_slice_into_each_chips_block(self) -> None:
        module, blocks = _setup()
        keys = module.layout.kjt_keys
        seqlens = module.layout.feature_totals(_REAL_ROWS)
        per_block = [_block_ids(module, b) for b in blocks]
        hosts = (blocks[:2], blocks[2:])
        for h, host_blocks in enumerate(hosts):
            values, lengths = module.merged_sparse_inputs(*_cat(host_blocks)[:4])
            ids_2d, _ = _slice_per_feature(values, lengths, keys, seqlens)
            for i in range(len(keys)):
                for c in range(2):
                    torch.testing.assert_close(
                        ids_2d[i][c], per_block[2 * h + c][i], rtol=0, atol=0
                    )

    def test_global_concat_split_by_host_mis_slices(self) -> None:
        # What the sparse arch's break got before: an even per-host split of
        # the global, feature-major merged ids.
        module, blocks = _setup()
        keys = module.layout.kjt_keys
        seqlens = module.layout.feature_totals(_REAL_ROWS)
        values, lengths = module.merged_sparse_inputs(*_cat(blocks)[:4])
        host1 = values[values.shape[0] // 2 :]
        ids_2d, _ = _slice_per_feature(
            host1, lengths[lengths.shape[0] // 2 :], keys, seqlens
        )
        expected = _block_ids(module, blocks[2])[0]
        self.assertFalse(torch.equal(ids_2d[0][0], expected))

    def test_installed_dispatcher_keeps_the_eager_forward(self) -> None:
        module, blocks = _setup()
        batch = _cat(blocks[:2])
        module.eval()
        with torch.no_grad():
            torch.manual_seed(1)
            expected, _ = module(*batch)
            PreprocessBreakDispatcher(num_ranks=1).install_eager(module)
            torch.manual_seed(1)
            actual, _ = module(*batch)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
