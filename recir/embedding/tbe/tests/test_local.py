# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import unittest
from functools import partial
from unittest.mock import patch

import torch
import torch.nn as nn
from recir.embedding.tbe.local import (
    keep_table_parameter_in_sync,
    LocalTBEGroup,
    LocalTBETable,
)
from recir.embedding.tbe.ops import select_kjt_keys

_INIT = partial(torch.nn.init.uniform_, a=-1.0, b=1.0)


class LocalTBEGroupTest(unittest.TestCase):
    def _make_group(
        self,
        learning_rate_tensor: torch.Tensor | None = None,
        segments_per_feature: int = 1,
        pooling_mode: str = "none",
        use_experimental_tbe: bool = False,
    ) -> LocalTBEGroup:
        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            group = LocalTBEGroup(
                tables=(
                    LocalTBETable("table_0", local_rows=8, embedding_dim=4),
                    LocalTBETable("table_1", local_rows=6, embedding_dim=4),
                ),
                feature_table_map=(0, 1),
                device=torch.device("cpu"),
                weight_dtype=torch.float32,
                learning_rate=0.1,
                learning_rate_tensor=learning_rate_tensor,
                eps=1.0e-8,
                stochastic_rounding=False,
                segments_per_feature=segments_per_feature,
                pooling_mode=pooling_mode,
                use_experimental_tbe=use_experimental_tbe,
            )
        group.load_table_weights(
            (
                torch.arange(32, dtype=torch.float32).reshape(8, 4),
                torch.arange(24, dtype=torch.float32).reshape(6, 4) + 100,
            )
        )
        return group

    def test_group_selects_fbgemm_tbe_v2_forward_on_request(self) -> None:
        self.assertFalse(self._make_group(pooling_mode="sum").tbe.is_experimental)
        self.assertTrue(
            self._make_group(
                pooling_mode="sum", use_experimental_tbe=True
            ).tbe.is_experimental
        )

    def test_unpooled_forward_matches_local_embedding(self) -> None:
        group = self._make_group()
        indices = torch.tensor([1, 3, 0, 2, 5], dtype=torch.int64)
        offsets = torch.tensor([0, 2, 5], dtype=torch.int64)

        actual = group.forward_flat(indices, offsets)
        table_0, table_1 = group.split_embedding_weights()
        expected = torch.cat((table_0[indices[:2]], table_1[indices[2:]]), dim=0)

        torch.testing.assert_close(actual, expected)

    def test_backward_updates_only_touched_rows(self) -> None:
        group = self._make_group()
        before = [weight.clone() for weight in group.split_embedding_weights()]
        indices = torch.tensor([1, 1, 3, 2], dtype=torch.int64)
        offsets = torch.tensor([0, 3, 4], dtype=torch.int64)

        group.forward_flat(indices, offsets).sum().backward()

        after = group.split_embedding_weights()
        self.assertFalse(torch.equal(before[0][1], after[0][1]))
        self.assertFalse(torch.equal(before[0][3], after[0][3]))
        self.assertFalse(torch.equal(before[1][2], after[1][2]))
        torch.testing.assert_close(before[0][0], after[0][0])
        torch.testing.assert_close(before[1][0], after[1][0])

    def test_features_share_one_grouped_tbe_call(self) -> None:
        group = self._make_group(segments_per_feature=4)
        table_0_indices = torch.tensor([1, 3], dtype=torch.int64)
        table_1_indices = torch.tensor([0, 2, 5], dtype=torch.int64)

        actual_0, actual_1 = group((table_0_indices, table_1_indices))
        table_0, table_1 = group.split_embedding_weights()

        torch.testing.assert_close(actual_0, table_0[table_0_indices])
        torch.testing.assert_close(actual_1, table_1[table_1_indices])

    def test_pooled_sum_preserves_empty_bags_and_updates_touched_rows(self) -> None:
        group = self._make_group(pooling_mode="sum")
        table_0_indices = torch.tensor([1, 3, 2], dtype=torch.int64)
        table_1_indices = torch.tensor([0, 2], dtype=torch.int64)
        table_0_offsets = torch.tensor([0, 2, 2, 3], dtype=torch.int64)
        table_1_offsets = torch.tensor([0, 0, 1, 2], dtype=torch.int64)

        actual_0, actual_1 = group(
            (table_0_indices, table_1_indices),
            (table_0_offsets, table_1_offsets),
        )
        table_0, table_1 = group.split_embedding_weights()
        expected_0 = torch.nn.functional.embedding_bag(
            table_0_indices,
            table_0,
            table_0_offsets,
            mode="sum",
            include_last_offset=True,
        )
        expected_1 = torch.nn.functional.embedding_bag(
            table_1_indices,
            table_1,
            table_1_offsets,
            mode="sum",
            include_last_offset=True,
        )

        torch.testing.assert_close(actual_0, expected_0)
        torch.testing.assert_close(actual_1, expected_1)
        before = [weight.clone() for weight in group.split_embedding_weights()]

        (actual_0.sum() + actual_1.sum()).backward()

        after = group.split_embedding_weights()
        self.assertFalse(torch.equal(before[0][1], after[0][1]))
        self.assertFalse(torch.equal(before[1][2], after[1][2]))
        torch.testing.assert_close(before[0][0], after[0][0])
        torch.testing.assert_close(before[1][1], after[1][1])

    def test_pooled_mean_preserves_empty_bags(self) -> None:
        group = self._make_group(pooling_mode="mean")
        feature_indices = (
            torch.tensor([1, 3, 2], dtype=torch.int64),
            torch.tensor([0, 2], dtype=torch.int64),
        )
        feature_offsets = (
            torch.tensor([0, 2, 2, 3], dtype=torch.int64),
            torch.tensor([0, 0, 1, 2], dtype=torch.int64),
        )

        actual = group(feature_indices, feature_offsets)
        weights = group.split_embedding_weights()
        expected = tuple(
            torch.nn.functional.embedding_bag(
                indices,
                weight,
                offsets,
                mode="mean",
                include_last_offset=True,
            )
            for indices, offsets, weight in zip(
                feature_indices,
                feature_offsets,
                weights,
            )
        )

        torch.testing.assert_close(actual, expected)

    def _make_weighted_group(
        self, weight_dtype: torch.dtype, pooling_mode: str = "sum"
    ) -> LocalTBEGroup:
        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            group = LocalTBEGroup(
                tables=(
                    LocalTBETable("table_0", local_rows=8, embedding_dim=4),
                    LocalTBETable("table_1", local_rows=6, embedding_dim=4),
                ),
                feature_table_map=(0, 1),
                device=torch.device("cpu"),
                weight_dtype=weight_dtype,
                output_dtype=torch.float32,
                learning_rate=0.1,
                eps=1.0e-8,
                stochastic_rounding=False,
                pooling_mode=pooling_mode,
            )
        group.load_table_weights(
            (
                torch.arange(32, dtype=torch.float32).reshape(8, 4) / 32,
                torch.arange(24, dtype=torch.float32).reshape(6, 4) / 24 - 0.5,
            )
        )
        return group

    def test_pooled_weighted_sum_scales_rows_and_their_updates(self) -> None:
        indices = (
            torch.tensor([1, 3, 1], dtype=torch.int64),
            torch.tensor([0, 5], dtype=torch.int64),
        )
        offsets = (
            torch.tensor([0, 2, 2, 3], dtype=torch.int64),
            torch.tensor([0, 0, 1, 2], dtype=torch.int64),
        )
        # Not exact in FP16: FP16 tables pooled with FP16-rounded weights would
        # miss the FP32 sums by more than the tolerance.
        weights = (torch.tensor([0.3, 1.7, -1.1]), torch.tensor([3.3, 0.2]))
        upstream = torch.tensor(
            [[1.0, -2.0, 0.5, 3.0], [0.0, 1.0, 1.0, 1.0], [2.0, 0.5, -1.0, 1.0]]
        )
        for weight_dtype in (torch.float32, torch.float16):
            with self.subTest(weight_dtype=weight_dtype):
                group = self._make_weighted_group(weight_dtype)
                tables = [table.float() for table in group.split_embedding_weights()]

                outputs = group(indices, offsets, weights=weights)

                expected_rows = []
                for table, ids, bags, scales, output in zip(
                    tables, indices, offsets, weights, outputs, strict=True
                ):
                    bag_ids = torch.repeat_interleave(
                        torch.arange(bags.numel() - 1), bags.diff()
                    )
                    expected = torch.zeros(bags.numel() - 1, 4).index_add(
                        0, bag_ids, table[ids] * scales.unsqueeze(1)
                    )
                    torch.testing.assert_close(
                        output, expected, atol=1.0e-6, rtol=1.0e-6
                    )
                    # Exact row-wise Adagrad from zero state, one step.
                    gradient = torch.zeros_like(table).index_add(
                        0, ids, scales.unsqueeze(1) * upstream[bag_ids]
                    )
                    momentum = gradient.pow(2).mean(dim=1, keepdim=True)
                    expected_rows.append(
                        table - 0.1 * gradient / (momentum.sqrt() + 1.0e-8)
                    )
                if weight_dtype != torch.float32:
                    continue
                torch.stack(
                    [(output * upstream).sum() for output in outputs]
                ).sum().backward()
                for actual, expected in zip(
                    group.split_embedding_weights(), expected_rows, strict=True
                ):
                    torch.testing.assert_close(actual, expected)

    def test_pooled_weights_must_not_require_grad(self) -> None:
        group = self._make_weighted_group(torch.float32)

        with self.assertRaisesRegex(NotImplementedError, "must not require grad"):
            group(
                (torch.tensor([1]), torch.tensor([3])),
                (torch.tensor([0, 1]), torch.tensor([0, 1])),
                weights=(
                    torch.tensor([1.0], requires_grad=True),
                    torch.tensor([1.0], requires_grad=True),
                ),
            )

    def test_pooled_weights_must_match_feature_ids(self) -> None:
        group = self._make_weighted_group(torch.float32)
        # Each but the first has as many weights in all as the features' IDs.
        for weights in (
            (torch.tensor([1.0]), torch.tensor([1.0])),
            (torch.tensor([1.0]), torch.tensor([1.0, 1.0])),
            (torch.tensor([1.0, 1.0, 1.0]),),
        ):
            with (
                self.subTest(weights=[w.numel() for w in weights]),
                self.assertRaisesRegex(ValueError, "one weight per ID"),
            ):
                group(
                    (torch.tensor([1, 2]), torch.tensor([3])),
                    (torch.tensor([0, 2]), torch.tensor([0, 1])),
                    weights=weights,
                )

    def test_pooled_weights_must_be_fp32_with_sum_pooling(self) -> None:
        ids = (torch.tensor([1]), torch.tensor([3]))
        offsets = (torch.tensor([0, 1]), torch.tensor([0, 1]))
        for pooling_mode, dtype in (("sum", torch.float16), ("mean", torch.float32)):
            with self.subTest(pooling_mode=pooling_mode, dtype=dtype):
                group = self._make_weighted_group(torch.float32, pooling_mode)
                weights = (torch.ones(1, dtype=dtype), torch.ones(1, dtype=dtype))

                with self.assertRaisesRegex(ValueError, "FP32, with SUM pooling"):
                    group(ids, offsets, weights=weights)

    def test_pooled_features_can_share_one_table(self) -> None:
        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            group = LocalTBEGroup(
                tables=(LocalTBETable("shared", local_rows=8, embedding_dim=4),),
                feature_table_map=(0, 0),
                device=torch.device("cpu"),
                weight_dtype=torch.float32,
                learning_rate=0.1,
                eps=1.0e-8,
                stochastic_rounding=False,
                pooling_mode="sum",
            )
        weight = torch.arange(32, dtype=torch.float32).reshape(8, 4)
        group.load_table_weights((weight,))
        feature_indices = (
            torch.tensor([1, 2], dtype=torch.int64),
            torch.tensor([1, 3], dtype=torch.int64),
        )
        feature_offsets = (
            torch.tensor([0, 1, 2], dtype=torch.int64),
            torch.tensor([0, 1, 2], dtype=torch.int64),
        )

        actual = group(feature_indices, feature_offsets)

        for output, indices in zip(actual, feature_indices):
            torch.testing.assert_close(output, weight[indices])
        before = group.split_embedding_weights()[0].clone()
        torch.stack([output.sum() for output in actual]).sum().backward()
        after = group.split_embedding_weights()[0]
        for touched_row in (1, 2, 3):
            self.assertFalse(torch.equal(after[touched_row], before[touched_row]))
        torch.testing.assert_close(after[0], before[0])

    def test_pooled_group_requires_offsets(self) -> None:
        group = self._make_group(pooling_mode="sum")

        with self.assertRaisesRegex(ValueError, "requires per-feature offsets"):
            group((torch.tensor([1]), torch.tensor([2])))

    def test_pooled_group_requires_offsets_to_span_each_feature(self) -> None:
        group = self._make_group(pooling_mode="sum")
        feature_indices = (
            torch.tensor([1, 2], dtype=torch.int64),
            torch.tensor([2, 3], dtype=torch.int64),
        )
        valid_offsets = torch.tensor([0, 1, 2], dtype=torch.int64)
        cases = (
            (torch.tensor([1, 2, 2]), "start at zero"),
            (torch.tensor([0, 1, 1]), "consume every feature ID"),
        )

        for invalid_offsets, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(RuntimeError, message):
                    group(
                        feature_indices,
                        (invalid_offsets, valid_offsets),
                    )

    def test_pooled_group_rejects_unpooled_segmentation(self) -> None:
        with self.assertRaisesRegex(ValueError, "only applies to unpooled"):
            self._make_group(segments_per_feature=2, pooling_mode="sum")

    def test_pooled_group_requires_equal_bag_counts(self) -> None:
        group = self._make_group(pooling_mode="sum")

        with self.assertRaisesRegex(ValueError, "same number of bags"):
            group(
                (torch.tensor([1]), torch.tensor([2])),
                (
                    torch.tensor([0, 1, 1]),
                    torch.tensor([0, 1, 1, 1]),
                ),
            )

    def test_runtime_learning_rate_controls_fused_update(self) -> None:
        learning_rate = torch.tensor(0.1, dtype=torch.float32)
        dynamic_group = self._make_group(learning_rate)
        constant_group = self._make_group()
        indices = torch.tensor([1, 2], dtype=torch.int64)
        offsets = torch.tensor([0, 1, 2], dtype=torch.int64)

        dynamic_group.forward_flat(indices, offsets).sum().backward()
        constant_group.forward_flat(indices, offsets).sum().backward()
        dynamic_before = [
            weight.clone() for weight in dynamic_group.split_embedding_weights()
        ]
        constant_before = [
            weight.clone() for weight in constant_group.split_embedding_weights()
        ]

        learning_rate.fill_(0.2)
        dynamic_group.forward_flat(indices, offsets).sum().backward()
        constant_group.forward_flat(indices, offsets).sum().backward()

        dynamic_after = dynamic_group.split_embedding_weights()
        constant_after = constant_group.split_embedding_weights()
        torch.testing.assert_close(
            dynamic_before[0][1] - dynamic_after[0][1],
            2 * (constant_before[0][1] - constant_after[0][1]),
        )
        torch.testing.assert_close(
            dynamic_before[1][2] - dynamic_after[1][2],
            2 * (constant_before[1][2] - constant_after[1][2]),
        )


def _remap_unused(
    ids: torch.Tensor, identities: torch.Tensor, metadata: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    raise AssertionError("The group's op traces without remapping.")


def _mpzch_table(name: str, rows: int) -> LocalTBETable:
    return LocalTBETable(name, rows, 4, init_fn=_INIT, remap=_remap_unused, buckets=2)


def _mpzch_group(
    tables: tuple[LocalTBETable, ...], feature_table_map: tuple[int, ...] = (0, 1)
) -> LocalTBEGroup:
    with patch(
        "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled", return_value=False
    ):
        return LocalTBEGroup(
            tables=tables,
            feature_table_map=feature_table_map,
            device=torch.device("cpu"),
            weight_dtype=torch.float32,
            learning_rate=0.1,
            eps=1.0e-8,
            stochastic_rounding=False,
            pooling_mode="sum",
        )


class MPZCHGroupTest(unittest.TestCase):
    def test_mpzch_groups_need_one_mpzch_table_per_feature(self) -> None:
        plain = LocalTBETable("plain", 8, 4)
        for name, tables, feature_table_map in (
            ("holds only MPZCH tables", (_mpzch_table("t0", 8), plain), (0, 1)),
            (
                "and a bucket count",
                (
                    _mpzch_table("t0", 8),
                    LocalTBETable("t1", 8, 4, init_fn=_INIT, remap=_remap_unused),
                ),
                (0, 1),
            ),
            (
                "one feature per table",
                (_mpzch_table("t0", 8), _mpzch_table("t1", 8)),
                (1, 0),
            ),
        ):
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, name):
                    _mpzch_group(tables, feature_table_map)


class CacheStateDictHookOrderTest(unittest.TestCase):
    def test_load_resets_cache_after_tbe_buffers_when_groups_last(self) -> None:
        group = _mpzch_group((_mpzch_table("t0", 8),), feature_table_map=(0,))

        class _Holder(nn.Module):
            def __init__(self, g: LocalTBEGroup) -> None:
                super().__init__()
                self.weight = nn.Parameter(
                    g.split_embedding_weights()[0], requires_grad=False
                )
                keep_table_parameter_in_sync(self, "weight", g)

        class _Model(nn.Module):
            def __init__(self, g: LocalTBEGroup) -> None:
                super().__init__()
                self.table = _Holder(g)
                self.dense = nn.Linear(4, 4)
                self.groups = nn.ModuleDict({"0": g})

        with patch.object(group, "_caches_rows", return_value=True):
            model = _Model(group)
            events: list[str] = []
            with (
                patch.object(
                    group.tbe, "flush", side_effect=lambda: events.append("flush")
                ),
                patch.object(
                    group.tbe,
                    "reset_cache_states",
                    side_effect=lambda: events.append("reset"),
                ),
            ):
                group.mark_cache_dirty()
                state = model.state_dict()
                # Flushes once despite both group and holder hooks.
                self.assertEqual(events, ["flush"])

                # Partial load of dense weights does not reset the cache.
                events.clear()
                model.load_state_dict(
                    {"dense.weight": torch.zeros_like(model.dense.weight)},
                    strict=False,
                )
                self.assertEqual(events, [])

                # Full load resets on holder AND again after group.tbe loads its
                # cache buffers so stale cache lines cannot overwrite the reset.
                events.clear()
                model.load_state_dict(state)
                self.assertGreaterEqual(len(events), 2)
                self.assertEqual(events[-1], "reset")

                # Loading a checkpoint saved under a different cache_load_factor
                # (different lxu_cache_* shape) succeeds and resets the cache.
                events.clear()
                resized = dict(state)
                for key in list(resized):
                    if ".tbe.lxu_cache_" in key:
                        resized[key] = torch.zeros((999, 1), dtype=resized[key].dtype)
                model.load_state_dict(resized)
                self.assertEqual(events[-1], "reset")


class FlatKJTLocalTBEGroupTest(unittest.TestCase):
    def test_select_kjt_keys_subset_reordered_and_repeated(self) -> None:
        # 3 features, stride=2
        lengths = torch.tensor([2, 0, 1, 1, 0, 2], dtype=torch.int64)
        values = torch.tensor([10, 11, 20, 21, 30, 31], dtype=torch.int64)
        weights = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=torch.float32)

        # Subset + reordered: [2, 0]
        sel_l, sel_v, sel_w = select_kjt_keys([2, 0], lengths, values, 3, weights)
        torch.testing.assert_close(sel_l, torch.tensor([0, 2, 2, 0], dtype=torch.int64))
        torch.testing.assert_close(
            sel_v, torch.tensor([30, 31, 10, 11], dtype=torch.int64)
        )
        assert sel_w is not None
        torch.testing.assert_close(
            sel_w, torch.tensor([5.0, 6.0, 1.0, 2.0], dtype=torch.float32)
        )

        # Repeated key (shared feature across two tables): [1, 1]
        rep_l, rep_v, rep_w = select_kjt_keys([1, 1], lengths, values, 3, None)
        self.assertIsNone(rep_w)
        torch.testing.assert_close(rep_l, torch.tensor([1, 1, 1, 1], dtype=torch.int64))
        torch.testing.assert_close(
            rep_v, torch.tensor([20, 21, 20, 21], dtype=torch.int64)
        )

        # Zero stride returns empty tensors cleanly
        empty_l, empty_v, empty_w = select_kjt_keys(
            [0], torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int64), 2
        )
        self.assertEqual(empty_l.numel(), 0)
        self.assertEqual(empty_v.numel(), 0)
        self.assertIsNone(empty_w)

    def test_packed_lengths_matches_per_feature_plain_and_mpzch(self) -> None:
        torch.manual_seed(7)
        per_feat_group = LocalTBEGroupTest()._make_group(pooling_mode="sum")
        packed_group = LocalTBEGroupTest()._make_group(pooling_mode="sum")
        init_weights = (torch.randn(8, 4), torch.randn(6, 4))
        per_feat_group.load_table_weights(init_weights)
        packed_group.load_table_weights(init_weights)

        f0_ids = torch.tensor([1, 2, 3], dtype=torch.int64)
        f1_ids = torch.tensor([4, 5], dtype=torch.int64)
        f0_off = torch.tensor([0, 2, 3], dtype=torch.int64)
        f1_off = torch.tensor([0, 0, 2], dtype=torch.int64)
        f0_w = torch.tensor([0.5, 1.5, 2.0], dtype=torch.float32)
        f1_w = torch.tensor([0.25, 0.75], dtype=torch.float32)

        ref = per_feat_group(
            (f0_ids, f1_ids),
            (f0_off, f1_off),
            weights=(f0_w, f1_w),
            return_flat=True,
        )
        flat_ids = torch.cat((f0_ids, f1_ids))
        packed_lengths = torch.tensor([2, 1, 0, 2], dtype=torch.int64)
        flat_w = torch.cat((f0_w, f1_w))
        got = packed_group(
            (flat_ids,),
            weights=(flat_w,),
            packed_lengths=packed_lengths,
            return_flat=True,
        )
        assert isinstance(ref, torch.Tensor) and isinstance(got, torch.Tensor)
        torch.testing.assert_close(got, ref)

        grad = torch.randn_like(ref)
        ref.backward(grad)
        got.backward(grad)
        for r_w, g_w in zip(
            per_feat_group.split_embedding_weights(),
            packed_group.split_embedding_weights(),
        ):
            torch.testing.assert_close(g_w, r_w)

        # MPZCH group with packed_lengths (training remap + eval read-only lookup)
        def _det_remap(
            ids: torch.Tensor,
            identities: torch.Tensor,
            metadata: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            del identities, metadata
            return ids % 8, None

        mpzch_tables = (
            LocalTBETable("t0", 8, 4, init_fn=_INIT, remap=_det_remap, buckets=2),
            LocalTBETable("t1", 8, 4, init_fn=_INIT, remap=_det_remap, buckets=2),
        )
        mpzch_ref = _mpzch_group(mpzch_tables, feature_table_map=(0, 1))
        mpzch_packed = _mpzch_group(mpzch_tables, feature_table_map=(0, 1))
        mpzch_weights = (torch.randn(8, 4), torch.randn(8, 4))
        mpzch_ref.load_table_weights(mpzch_weights)
        mpzch_packed.load_table_weights(mpzch_weights)
        id0 = torch.full((8, 1), -1, dtype=torch.int64)
        id1 = torch.full((8, 1), -1, dtype=torch.int64)
        meta0 = torch.zeros((8, 1), dtype=torch.int64)
        meta1 = torch.zeros((8, 1), dtype=torch.int64)
        out_ref = mpzch_ref(
            (f0_ids, f1_ids),
            (f0_off, f1_off),
            identities=(id0.clone(), id1.clone()),
            metadata=(meta0.clone(), meta1.clone()),
            return_flat=True,
        )
        id0_p, id1_p = id0.clone(), id1.clone()
        meta0_p, meta1_p = meta0.clone(), meta1.clone()
        out_packed = mpzch_packed(
            (flat_ids,),
            identities=(id0_p, id1_p),
            metadata=(meta0_p, meta1_p),
            packed_lengths=packed_lengths,
            return_flat=True,
        )
        assert isinstance(out_ref, torch.Tensor) and isinstance(
            out_packed, torch.Tensor
        )
        torch.testing.assert_close(out_packed, out_ref)
        # Read-only lookup (metadata=None) also accepts packed_lengths
        out_eval = mpzch_packed(
            (flat_ids,),
            identities=(id0_p, id1_p),
            packed_lengths=packed_lengths,
            return_flat=True,
        )
        assert isinstance(out_eval, torch.Tensor)
        torch.testing.assert_close(out_eval, out_packed)
