# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""TBE group behavior that needs CUDA: FBGEMM resets rows, and UVM_CACHING
tables cache rows, only there."""

import unittest
from collections.abc import Callable
from functools import partial
from typing import Any, cast
from unittest.mock import patch

import torch
import torch.nn as nn
from fbgemm_gpu.tbe.cache.cache_config import CacheAlgorithm
from parameterized import parameterized
from recir.embedding.tbe.local import (
    keep_table_parameter_in_sync,
    LocalTBEGroup,
    LocalTBETable,
)

_ROWS = 16
_DIM = 8
_INIT = partial(torch.nn.init.uniform_, a=-1.0, b=1.0)


def _init_in_place(rows: torch.Tensor) -> None:
    """An ``init_fn`` that returns nothing."""
    _INIT(rows)


@unittest.skipIf(not torch.cuda.is_available(), "TBE row resets need CUDA")
class ResetRowsTest(unittest.TestCase):
    def test_resets_rows_of_one_table(self) -> None:
        for name, feature_table_map, init_fn in (
            ("table_order", (0, 1), _INIT),
            # FBGEMM finds a table's rows and optimizer state by feature.
            ("features_reversed", (1, 0), _INIT),
            ("init_fn_returns_none", (0, 1), _init_in_place),
        ):
            with self.subTest(name):
                self._check_reset(feature_table_map, init_fn)

    def _check_reset(
        self,
        feature_table_map: tuple[int, ...],
        init_fn: Callable[[torch.Tensor], torch.Tensor | None],
    ) -> None:
        device = torch.device("cuda")
        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled", return_value=False
        ):
            group = LocalTBEGroup(
                tables=(
                    LocalTBETable("table_0", _ROWS, _DIM),
                    LocalTBETable("table_1", _ROWS, _DIM, init_fn=init_fn),
                ),
                feature_table_map=feature_table_map,
                device=device,
                weight_dtype=torch.float32,
                learning_rate=0.1,
                eps=1.0e-8,
                stochastic_rounding=False,
            )
        initial = torch.arange(_ROWS * _DIM, dtype=torch.float32).reshape(_ROWS, _DIM)
        group.load_table_weights(
            (initial / initial.numel(), -initial / initial.numel())
        )
        # Trains row 3 of table_0 and rows 2 and 7 of table_1.
        trained = ([3], [2, 7, 7])
        ids = [trained[table] for table in feature_table_map]
        group.forward_flat(
            torch.tensor(ids[0] + ids[1], device=device),
            torch.tensor([0, len(ids[0]), len(ids[0]) + len(ids[1])], device=device),
        ).sum().backward()
        weights = [weight.clone() for weight in group.split_embedding_weights()]
        sums = [states[0].clone() for states in group.split_optimizer_states()]
        # Row 2 of table_1 has trained, and row 11 has not.
        rows = torch.tensor([2, 11], device=device)
        self.assertGreater(float(sums[1][2]), 0.0)

        torch.manual_seed(0)
        group._reset_rows_impl(1, rows)
        torch.manual_seed(0)
        weights[1][rows] = _INIT(torch.empty(2, _DIM, device=device))
        sums[1][rows] = 0

        for actual, expected in zip(group.split_embedding_weights(), weights):
            torch.testing.assert_close(actual, expected)
        for states, expected in zip(group.split_optimizer_states(), sums):
            torch.testing.assert_close(states[0], expected)

    def test_resets_cached_and_uncached_rows_as_torchrec_does(self) -> None:
        """Resets table_1's row 2, which training caches, and its row 11,
        which it does not."""
        indices = torch.tensor([3, 7, 7, 500, 2, 900], device="cuda")
        offsets = torch.tensor([0, 4, 6], device="cuda")
        rows = torch.tensor([2, 11], device="cuda")
        group, twin = (_cached_group("UVM_CACHING") for _ in range(2))
        for trained in (group, twin):
            trained.forward_flat(indices, offsets).sum().backward()

        torch.manual_seed(0)
        group._reset_rows_impl(1, rows)
        # TorchRec's sharded MC-EBC resets evicted rows this way.
        torch.manual_seed(0)
        twin.tbe.reset_embedding_weight_momentum(
            pruned_indices=rows,
            pruned_indices_offsets=torch.tensor([0, 2], device="cuda"),
            logical_table_ids=torch.tensor([1], dtype=torch.int, device="cuda"),
            buffer_ids=torch.tensor([0], dtype=torch.int, device="cuda"),
        )
        twin_weight = twin.tbe.split_embedding_weights()[1]
        twin_weight[rows] = _INIT(twin_weight[rows])

        # The cached row restarts from its zeroed cache copy, the other from
        # `init_fn`'s values in the backing storage.
        torch.manual_seed(0)
        initial = _INIT(torch.empty(2, _DIM, device="cuda"))
        restarted = group.forward_flat(rows, torch.tensor([0, 0, 2], device="cuda"))
        torch.testing.assert_close(restarted[0], torch.zeros(_DIM, device="cuda"))
        torch.testing.assert_close(restarted[1], initial[1])
        twin.forward_flat(rows, torch.tensor([0, 0, 2], device="cuda"))
        for actual, expected in zip(
            _flushed_weights(group), _flushed_weights(twin), strict=True
        ):
            torch.testing.assert_close(actual, expected)
        for actual, expected in zip(_sums(group), _sums(twin), strict=True):
            torch.testing.assert_close(actual, expected)


_CACHED_ROWS = 1000


def _cached_group(location: str, **cache_settings: Any) -> LocalTBEGroup:
    """Two tables of ``_CACHED_ROWS`` rows, the second with an ``init_fn``."""
    with patch(
        "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled", return_value=False
    ):
        group = LocalTBEGroup(
            tables=(
                LocalTBETable("table_0", _CACHED_ROWS, _DIM, location),
                LocalTBETable("table_1", _CACHED_ROWS, _DIM, location, init_fn=_INIT),
            ),
            feature_table_map=(0, 1),
            device=torch.device("cuda"),
            weight_dtype=torch.float32,
            learning_rate=0.1,
            eps=1.0e-8,
            stochastic_rounding=False,
            segments_per_feature=1,
            pooling_mode="none",
            **cache_settings,
        )
    initial = torch.arange(_CACHED_ROWS * _DIM, dtype=torch.float32).reshape(
        _CACHED_ROWS, _DIM
    )
    group.load_table_weights((initial / initial.numel(), -initial / initial.numel()))
    return group


def _flushed_weights(group: LocalTBEGroup) -> list[torch.Tensor]:
    group.tbe.flush()
    return [weight.clone() for weight in group.split_embedding_weights()]


def _sums(group: LocalTBEGroup) -> list[torch.Tensor]:
    return [states[0].clone() for states in group.split_optimizer_states()]


@unittest.skipIf(not torch.cuda.is_available(), "UVM_CACHING needs CUDA")
class CacheSettingsTest(unittest.TestCase):
    def test_cache_holds_its_load_factor_of_the_rows_with_its_algorithm(
        self,
    ) -> None:
        default_tbe = _cached_group("UVM_CACHING").tbe
        default_rows = cast(torch.Tensor, default_tbe.lxu_cache_weights).shape[0]
        self.assertGreaterEqual(default_rows, int(2 * _CACHED_ROWS * 0.2))
        self.assertEqual(default_tbe.cache_algorithm, CacheAlgorithm.LRU)

        for cache_algorithm in (CacheAlgorithm.LFU, "LFU"):
            with self.subTest(cache_algorithm=cache_algorithm):
                tbe = _cached_group(
                    "UVM_CACHING",
                    cache_load_factor=0.5,
                    cache_algorithm=cache_algorithm,
                ).tbe
                cache_rows = cast(torch.Tensor, tbe.lxu_cache_weights).shape[0]
                self.assertGreater(cache_rows, default_rows)
                self.assertGreaterEqual(cache_rows, int(2 * _CACHED_ROWS * 0.5))
                self.assertEqual(tbe.cache_algorithm, CacheAlgorithm.LFU)


class _Holder(nn.Module):
    """Holds one table as a parameter viewing TBE storage, as the RecIR TBE
    transform installs each table in its own parent module."""

    def __init__(self, group: LocalTBEGroup, table: int) -> None:
        super().__init__()
        weight = group.split_embedding_weights()[table]
        self.weight = nn.Parameter(weight, requires_grad=False)
        keep_table_parameter_in_sync(self, "weight", group)


class _HolderModel(nn.Module):
    def __init__(self, group: LocalTBEGroup) -> None:
        super().__init__()
        self.groups = nn.ModuleDict({"0": group})
        self.table_0 = _Holder(group, 0)
        self.table_1 = _Holder(group, 1)
        self.dense = nn.Linear(_DIM, _DIM, device="cuda")


@unittest.skipIf(not torch.cuda.is_available(), "UVM_CACHING needs CUDA")
class CachedRowsStateDictTest(unittest.TestCase):
    """State dict calls on the model, or straight on table_0's holder."""

    def setUp(self) -> None:
        # Few distinct rows: the cache keeps every row looked up.
        self.indices = torch.tensor([3, 7, 7, 500, 2, 900], device="cuda")
        self.offsets = torch.tensor([0, 4, 6], device="cuda")
        self.group = _cached_group("UVM_CACHING")
        self.model = _HolderModel(self.group)
        self.reference = _cached_group("HBM")
        for group in (self.group, self.reference):
            group.forward_flat(self.indices, self.offsets).sum().backward()

    def _entry(self, entry: str) -> tuple[nn.Module, str]:
        """The module the test calls and table_0's key in its state dict."""
        if entry == "model":
            return self.model, "table_0.weight"
        return self.model.table_0, "weight"

    @parameterized.expand([("model",), ("holder",)])
    def test_state_dict_holds_trained_rows(self, entry: str) -> None:
        module, key = self._entry(entry)

        state = module.state_dict()

        expected_0, expected_1 = self.reference.split_embedding_weights()
        torch.testing.assert_close(state[key], expected_0)
        if entry == "model":
            torch.testing.assert_close(state["table_1.weight"], expected_1)

    @parameterized.expand([("model",), ("holder",)])
    def test_lookups_read_loaded_rows(self, entry: str) -> None:
        module, key = self._entry(entry)
        loaded = torch.full((_CACHED_ROWS, _DIM), 2.0, device="cuda")
        stored_1 = self.group.split_embedding_weights()[1].clone()

        module.load_state_dict({key: loaded}, strict=False)

        output = self.group.forward_flat(self.indices, self.offsets)
        torch.testing.assert_close(output[:4], loaded[self.indices[:4]])
        # The load clears the group's whole cache, so table_1, which it leaves
        # out, loses the trained rows its cache held and reads its storage.
        torch.testing.assert_close(output[4:], stored_1[self.indices[4:]])
        expected = self.reference.forward_flat(self.indices, self.offsets)
        self.assertFalse(torch.allclose(output[4:], expected[4:]))

    def test_state_dict_before_a_partial_load_keeps_other_tables_rows(self) -> None:
        loaded = torch.full((_CACHED_ROWS, _DIM), 2.0, device="cuda")

        self.model.state_dict()
        self.model.load_state_dict({"table_0.weight": loaded}, strict=False)

        output = self.group.forward_flat(self.indices, self.offsets)
        expected = self.reference.forward_flat(self.indices, self.offsets)
        torch.testing.assert_close(output[4:], expected[4:])

    @parameterized.expand([("model",), ("holder",)])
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

    def test_assigning_load_raises(self) -> None:
        state = self.model.state_dict()

        with self.assertRaisesRegex(RuntimeError, "assign=True"):
            self.model.load_state_dict(state, assign=True)

    def test_assigning_load_of_other_parameters_succeeds(self) -> None:
        new_dense = torch.ones_like(self.model.dense.weight)

        self.model.load_state_dict(
            {"dense.weight": new_dense}, strict=False, assign=True
        )

        self.assertEqual(self.model.dense.weight.data_ptr(), new_dense.data_ptr())
        torch.testing.assert_close(self.model.dense.weight, new_dense)
        output = self.group.forward_flat(self.indices, self.offsets)
        expected = self.reference.forward_flat(self.indices, self.offsets)
        torch.testing.assert_close(output, expected)

    def test_state_dict_flushes_shared_group_cache_once(self) -> None:
        expected_0, expected_1 = self.reference.split_embedding_weights()
        with patch.object(
            self.group.tbe, "flush", wraps=self.group.tbe.flush
        ) as flush_spy:
            state = self.model.state_dict()
            self.assertEqual(flush_spy.call_count, 1)
            # A second read before any further lookup/update skips flushing.
            self.model.state_dict()
            self.assertEqual(flush_spy.call_count, 1)

        torch.testing.assert_close(state["table_0.weight"], expected_0)
        torch.testing.assert_close(state["table_1.weight"], expected_1)

    def test_full_load_resets_cache_when_groups_registered_after_tables(self) -> None:
        """Matches real transform order where `_recir_tbe_sparse_groups` is added
        after the table modules, so `load_state_dict` visits `group.tbe` last."""

        class _GroupsLastModel(nn.Module):
            def __init__(self, group: LocalTBEGroup) -> None:
                super().__init__()
                self.table_0 = _Holder(group, 0)
                self.table_1 = _Holder(group, 1)
                self.groups = nn.ModuleDict({"0": group})

        model = _GroupsLastModel(self.group)
        state = model.state_dict()
        state["table_0.weight"].fill_(2.0)

        model.load_state_dict(state)

        output = self.group.forward_flat(self.indices, self.offsets)
        torch.testing.assert_close(
            output[:4], torch.full((4, _DIM), 2.0, device="cuda")
        )
        expected = self.reference.forward_flat(self.indices, self.offsets)
        torch.testing.assert_close(output[4:], expected[4:])
