# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""UVM_CACHING groups, which need CUDA: cached rows and the module state dict."""

import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
from parameterized import parameterized
from recir.embedding.tbe.local import (
    keep_table_parameter_in_sync,
    LocalTBEGroup,
    LocalTBETable,
)

_ROWS = 1000
_DIM = 8


def _group(location: str) -> LocalTBEGroup:
    with patch(
        "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled", return_value=False
    ):
        group = LocalTBEGroup(
            tables=(
                LocalTBETable("table_0", _ROWS, _DIM, location),
                LocalTBETable("table_1", _ROWS, _DIM, location),
            ),
            feature_table_map=(0, 1),
            device=torch.device("cuda"),
            weight_dtype=torch.float32,
            learning_rate=0.1,
            eps=1.0e-8,
            stochastic_rounding=False,
            segments_per_feature=1,
            pooling_mode="none",
        )
    initial = torch.arange(_ROWS * _DIM, dtype=torch.float32).reshape(_ROWS, _DIM)
    group.load_table_weights((initial / initial.numel(), -initial / initial.numel()))
    return group


class _Holder(nn.Module):
    """Holds one table as a parameter viewing TBE storage, as the RecIR TBE
    transform installs each table in its own parent module."""

    def __init__(self, group: LocalTBEGroup, table: int) -> None:
        super().__init__()
        weight = group.split_embedding_weights()[table]
        self.weight = nn.Parameter(weight, requires_grad=False)
        keep_table_parameter_in_sync(self, "weight", group, table)


class _Model(nn.Module):
    def __init__(self, group: LocalTBEGroup) -> None:
        super().__init__()
        self.groups = nn.ModuleDict({"0": group})
        self.table_0 = _Holder(group, 0)
        self.table_1 = _Holder(group, 1)


# State dict calls go to the model or straight to table_0's holder.
_ENTRIES = [("model",), ("holder",)]


@unittest.skipIf(not torch.cuda.is_available(), "UVM_CACHING needs CUDA")
class CachedRowsTest(unittest.TestCase):
    def setUp(self) -> None:
        # Few distinct rows: the cache keeps every row looked up.
        self.indices = torch.tensor([3, 7, 7, 500, 2, 900], device="cuda")
        self.offsets = torch.tensor([0, 4, 6], device="cuda")
        self.group = _group("UVM_CACHING")
        self.model = _Model(self.group)
        self.reference = _group("HBM")
        for group in (self.group, self.reference):
            group.forward_flat(self.indices, self.offsets).sum().backward()

    def _entry(self, entry: str) -> tuple[nn.Module, str]:
        """The module the test calls and table_0's key in its state dict."""
        if entry == "model":
            return self.model, "table_0.weight"
        return self.model.table_0, "weight"

    @parameterized.expand(_ENTRIES)
    def test_state_dict_holds_trained_rows(self, entry: str) -> None:
        module, key = self._entry(entry)

        state = module.state_dict()

        expected_0, expected_1 = self.reference.split_embedding_weights()
        torch.testing.assert_close(state[key], expected_0)
        if entry == "model":
            torch.testing.assert_close(state["table_1.weight"], expected_1)

    @parameterized.expand(_ENTRIES)
    def test_lookups_read_loaded_rows(self, entry: str) -> None:
        module, key = self._entry(entry)
        loaded = torch.full((_ROWS, _DIM), 2.0, device="cuda")

        module.load_state_dict({key: loaded}, strict=False)

        output = self.group.forward_flat(self.indices, self.offsets)
        torch.testing.assert_close(output[:4], loaded[self.indices[:4]])
        # table_1, which another module holds and the load leaves out, keeps
        # its trained rows.
        expected = self.reference.forward_flat(self.indices, self.offsets)
        torch.testing.assert_close(output[4:], expected[4:])

    @parameterized.expand(_ENTRIES)
    def test_lookups_read_rows_loaded_into_state_dict_views(self, entry: str) -> None:
        module, key = self._entry(entry)
        # DCP loads into the tensors `state_dict` returns, then passes them to
        # `load_state_dict`.
        state = module.state_dict()
        state[key].fill_(2.0)

        module.load_state_dict(state)

        output = self.group.forward_flat(self.indices, self.offsets)
        torch.testing.assert_close(
            output[:4], torch.full((4, _DIM), 2.0, device="cuda")
        )
        expected = self.reference.forward_flat(self.indices, self.offsets)
        torch.testing.assert_close(output[4:], expected[4:])
