# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from copy import deepcopy
from typing import cast
from unittest.mock import MagicMock

import torch
import torch.fx as fx
import torch.nn as nn
from functorch import make_fx
from recir.distributed.sharding_plan import (
    EmbeddingCacheParams,
    EmbeddingShardingPlan,
    EmbeddingShardingType,
)
from recir.embedding.tbe.local import LocalTBEGroup
from recir.lowering.partial_lower import _InductorModule, partial_lower
from recir.ops.fake.kjt import patch_ebc_for_tracing
from recir.ops.fake.managed_collision import patch_mc_ebc_for_tracing
from recir.pipeline import build_pipeline, PipelinedGraphModule, SteadyStateGraphModule
from recir.pipeline_strategies import (
    embedding_steady_state_pipeline_config,
    sdd_pipeline_config,
    semi_sync_pipeline_config,
)
from recir.region_transforms.tbe_sparse_embedding import TBESparseEmbeddingTransform
from torch.distributed import ProcessGroup
from torch.distributed.tensor import DeviceMesh
from torchrec.modules.embedding_configs import (
    EmbeddingBagConfig,
    EmbeddingConfig,
    PoolingType,
)
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    EmbeddingCollection,
)
from torchrec.modules.hash_mc_evictions import (
    HashZchEvictionConfig,
    HashZchEvictionPolicyName,
)
from torchrec.modules.hash_mc_modules import HashZchManagedCollisionModule
from torchrec.modules.mc_embedding_modules import (
    ManagedCollisionEmbeddingBagCollection,
    ManagedCollisionEmbeddingCollection,
)
from torchrec.modules.mc_modules import (
    ManagedCollisionCollection,
    ManagedCollisionModule,
)
from torchrec.optim.rowwise_adagrad import RowWiseAdagrad
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


_EC_FQNS: tuple[str, str] = ("embeddings.table_0.weight", "embeddings.table_1.weight")


def _ec(rows_0: int = 8, *, shared: bool = False) -> EmbeddingCollection:
    return EmbeddingCollection(
        tables=[
            EmbeddingConfig(
                name=f"table_{i}",
                embedding_dim=4,
                num_embeddings=rows,
                feature_names=["f0", "shared"] if shared and i == 0 else [f"f{i}"],
            )
            for i, rows in enumerate((rows_0, 6))
        ],
        need_indices=True,
    )


def _ebc(
    rows: tuple[int, int] = (8, 6), dims: tuple[int, int] = (4, 4)
) -> EmbeddingBagCollection:
    return EmbeddingBagCollection(
        tables=[
            EmbeddingBagConfig(
                name=f"table_{i}",
                embedding_dim=dims[i],
                num_embeddings=rows[i],
                feature_names=[f"f{i}"],
                pooling=pooling,
            )
            for i, pooling in enumerate((PoolingType.SUM, PoolingType.MEAN))
        ]
    )


def _mock_mesh(world_size: int, rank: int = 0) -> DeviceMesh:
    mesh = MagicMock(spec=DeviceMesh)
    mesh.ndim = 1
    mesh.shape = (world_size,)
    mesh.device_type = "cpu"
    mesh.mesh = torch.arange(world_size)
    mesh._flatten.return_value = mesh
    mesh.size.return_value = world_size
    mesh.get_coordinate.return_value = [rank]
    mesh._dim_group_names = ["fake_tbe_sparse_test_group"]
    return mesh


_Capture = tuple[TBESparseEmbeddingTransform, Callable[[fx.GraphModule], None]]


@contextmanager
def _capture(
    model: nn.Module,
    world_size: int = 1,
    *,
    rank: int = 0,
    optimizer: RowWiseAdagrad | None = None,
    num_embeddings_map: dict[str, int] | None = None,
    embedding_plan: EmbeddingShardingPlan | None = None,
    process_group: ProcessGroup | None = None,
    use_index_dedup: bool = False,
) -> Iterator[_Capture]:
    weights = {n: p for n, p in model.named_parameters() if n.endswith(".weight")}
    transform = TBESparseEmbeddingTransform(
        set(weights),
        _mock_mesh(world_size, rank),
        model,
        num_embeddings_map=num_embeddings_map,
        embedding_plan=embedding_plan,
        process_group=process_group,
        segments_per_feature=4,
        use_index_dedup=use_index_dedup,
    )
    if optimizer is None:
        optimizer = RowWiseAdagrad(weights.values(), lr=0.1, eps=1.0e-8)
    with transform.prepare_after_shard(model, [optimizer]) as validate:
        yield transform, validate


def _tbe_groups(model: nn.Module) -> list[LocalTBEGroup]:
    return [module for module in model.modules() if isinstance(module, LocalTBEGroup)]


def _routed_step(
    scope: AbstractContextManager[_Capture],
    forward: Callable[..., tuple[torch.Tensor, ...]],
    *inputs: torch.Tensor,
) -> fx.GraphModule:
    def train_step(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        outputs = forward(*args)
        torch.stack([output.sum() for output in outputs]).sum().backward()
        return tuple(output.detach() for output in outputs)

    with scope as (transform, validate):
        joint = make_fx(train_step, tracing_mode="fake", _allow_non_fake_inputs=True)(
            *inputs
        )
        validate(joint)
    transform.finalize_compiled_graph(joint)
    return joint


def _routed_ec_step(process_group: ProcessGroup) -> fx.GraphModule:
    ec = _ec()
    scope = _capture(
        ec,
        world_size=2,
        process_group=process_group,
        num_embeddings_map=dict(zip(_EC_FQNS, (15, 11))),
    )

    def forward(
        values: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        features = KeyedJaggedTensor(keys=["f0", "f1"], values=values, lengths=lengths)
        return tuple(jt.values() for jt in ec(features).values())

    return _routed_step(
        scope, forward, torch.tensor([1, 1, 0, 2, 2]), torch.tensor([1, 1, 2, 1])
    )


class TBESparseEmbeddingTransformTest(unittest.TestCase):
    def test_permute_sparse_data_2d_preserves_inner_segments(self) -> None:
        lengths = torch.tensor([[1, 2], [2, 0]], dtype=torch.int64)
        values = torch.tensor([10, 11, 12, 20, 21], dtype=torch.int64)
        permutation = torch.tensor([1, 0], dtype=torch.int32)

        actual_lengths, actual_values = torch.ops.recir.permute_sparse_data_2d(
            permutation, lengths, values
        )

        torch.testing.assert_close(
            actual_lengths,
            torch.tensor([[2, 0], [1, 2]], dtype=torch.int64),
        )
        torch.testing.assert_close(actual_values, torch.tensor([20, 21, 10, 11, 12]))

    def test_rejects_bare_embedding(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "TorchRec"):
            TBESparseEmbeddingTransform({"weight"}, _mock_mesh(1), nn.Embedding(8, 4))

    def test_unpooled_requires_row_wise_sharding(self) -> None:
        plan = EmbeddingShardingPlan(
            sharding_map=dict.fromkeys(_EC_FQNS, EmbeddingShardingType.TABLE_WISE),
            table_wise_rank_map=dict.fromkeys(_EC_FQNS, 0),
        )
        with self.assertRaisesRegex(NotImplementedError, "row-wise"):
            TBESparseEmbeddingTransform(
                set(_EC_FQNS), _mock_mesh(2), _ec(), embedding_plan=plan
            )

    def test_requires_each_table_global_row_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "needs its global row count"):
            TBESparseEmbeddingTransform(
                set(_EC_FQNS),
                _mock_mesh(2),
                _ec(),
                num_embeddings_map={_EC_FQNS[0]: 16},
            )

    def test_migrates_only_the_post_shard_optimizer(self) -> None:
        ec = _ec()
        original = list(ec.parameters())
        before = RowWiseAdagrad(original)
        transform = TBESparseEmbeddingTransform(set(_EC_FQNS), _mock_mesh(2), ec)
        transform.validate_optimizers([before])
        for table in ec.embeddings.values():
            table.weight = nn.Parameter(table.get_parameter("weight").chunk(2)[0])
        after = RowWiseAdagrad(ec.parameters(), initial_accumulator_value=2.5)
        with transform.prepare_after_shard(ec, [after]):
            (group,) = _tbe_groups(ec)
        self.assertEqual(list(before.state), original)
        for name, (accumulator,) in zip(
            group.table_names, group.split_optimizer_states(), strict=True
        ):
            view = ec.get_parameter(name)
            self.assertEqual(
                after.state[view]["sum"].data_ptr(), accumulator.data_ptr()
            )
            torch.testing.assert_close(accumulator, torch.full_like(accumulator, 2.5))

    def test_requires_one_optimizer_owner_per_table(self) -> None:
        ec = _ec()
        transform = TBESparseEmbeddingTransform(set(_EC_FQNS), _mock_mesh(1), ec)
        first = RowWiseAdagrad([ec.get_parameter(_EC_FQNS[0])])
        with self.assertRaisesRegex(ValueError, "no optimizer owner"):
            transform.validate_optimizers([first])
        with self.assertRaisesRegex(ValueError, "multiple owners"):
            transform.validate_optimizers([first, RowWiseAdagrad(ec.parameters())])

    def test_row_wise_empty_local_shard_holds_no_trainable_rows(self) -> None:
        # TorchRec places 1 row on 2 ranks as 1,0; rank 1 owns no rows.
        ec = _ec()
        table = cast(nn.Embedding, ec.embeddings["table_0"])
        table.weight = nn.Parameter(table.weight[:0])
        opt = RowWiseAdagrad(ec.parameters())
        with _capture(
            ec,
            world_size=2,
            rank=1,
            num_embeddings_map=dict(zip(_EC_FQNS, (1, 12))),
            optimizer=opt,
        ):
            outputs = ec(
                KeyedJaggedTensor(
                    keys=["f0", "f1"],
                    values=torch.tensor([5]),
                    lengths=torch.tensor([0, 1]),
                )
            )
        empty, owned = (ec.get_parameter(fqn) for fqn in _EC_FQNS)
        self.assertEqual(empty.shape, (0, 4))
        self.assertEqual(outputs["f0"].values().shape, (0, 4))
        torch.testing.assert_close(outputs["f1"].values(), owned[5:])
        self.assertEqual(set(opt.param_groups[0]["params"]), {owned})
        self.assertEqual(set(opt.state), {owned})
        self.assertEqual(opt.state[owned]["sum"].shape, (6, 1))

    def test_reuses_optimizer_learning_rate_tensor(self) -> None:
        ec = _ec()
        opt = RowWiseAdagrad(ec.parameters())
        learning_rate = torch.tensor(0.1)
        opt.param_groups[0]["lr"] = learning_rate
        with _capture(ec, optimizer=opt):
            (group,) = _tbe_groups(ec)
            self.assertIs(group.get_buffer("_recir_learning_rate"), learning_rate)

    def test_rejects_invalid_optimizer_inputs_before_sharding(self) -> None:
        ec = _ec()
        for option, value, error, message in (
            ("lr", torch.ones(1), ValueError, "zero-dimensional"),
            ("lr", torch.tensor(0.1, dtype=torch.float64), ValueError, "float32"),
            ("lr", torch.empty((), device="meta"), ValueError, "CPU"),
            ("eps", torch.tensor(0.1), ValueError, "eps"),
            ("lr_decay", 0.1, NotImplementedError, "lr_decay"),
            ("maximize", True, NotImplementedError, "maximize"),
        ):
            opt = RowWiseAdagrad(ec.parameters())
            opt.param_groups[0][option] = value
            transform = TBESparseEmbeddingTransform(set(_EC_FQNS), _mock_mesh(1), ec)
            with (
                self.subTest(option=option, message=message),
                self.assertRaisesRegex(error, message),
            ):
                transform.validate_optimizers([opt])

    def test_rejects_nonzero_meta_accumulator_before_sharding(self) -> None:
        ec = _ec().to("meta")
        opt = RowWiseAdagrad(ec.parameters(), initial_accumulator_value=2.5)
        transform = TBESparseEmbeddingTransform(set(_EC_FQNS), _mock_mesh(2), ec)
        with self.assertRaisesRegex(NotImplementedError, "initial_accumulator_value"):
            transform.validate_optimizers([opt])

    def test_initializes_meta_optimizer_state(self) -> None:
        ec = _ec()
        opt = RowWiseAdagrad(ec.parameters())
        for state in opt.state.values():
            state["sum"] = state["sum"].to("meta")
        with _capture(ec, optimizer=opt):
            (group,) = _tbe_groups(ec)
            states = group.split_optimizer_states()
            self.assertEqual(len(states), 2)
            for (accumulator,) in states:
                torch.testing.assert_close(accumulator, torch.zeros_like(accumulator))

    def test_checkpoint_views_preserve_materialized_optimizer_state(self) -> None:
        ec = _ec()
        originals = dict(ec.named_parameters())
        opt = RowWiseAdagrad(
            reversed(list(originals.values())), initial_accumulator_value=2.5
        )
        with _capture(ec, optimizer=opt):
            (group,) = _tbe_groups(ec)
            self.assertEqual(group.table_names, _EC_FQNS)
        views = [ec.get_parameter(fqn) for fqn in _EC_FQNS]
        self.assertEqual(opt.param_groups[0]["params"], views[::-1])
        self.assertEqual(set(opt.state), set(views))
        for original, view, weight, (accumulator,) in zip(
            originals.values(),
            views,
            group.split_embedding_weights(),
            group.split_optimizer_states(),
            strict=True,
        ):
            self.assertIsNot(view, original)
            self.assertFalse(view.requires_grad)
            torch.testing.assert_close(view, original)
            self.assertEqual(view.data_ptr(), weight.data_ptr())
            torch.testing.assert_close(accumulator, torch.full_like(accumulator, 2.5))
            opt.state[view]["sum"].fill_(4.0)
            torch.testing.assert_close(accumulator, torch.full_like(accumulator, 4.0))
        serialized = opt.state_dict()
        self.assertEqual(len(serialized["state"]), 2)
        self.assertEqual(len(serialized["param_groups"][0]["params"]), 2)
        restored = RowWiseAdagrad(reversed(list(originals.values())))
        restored.load_state_dict(serialized)
        for original in originals.values():
            torch.testing.assert_close(
                restored.state[original]["step"], torch.tensor(0.0)
            )
            torch.testing.assert_close(
                restored.state[original]["sum"], torch.full((original.shape[0], 1), 4.0)
            )

    def test_groups_local_lookups_and_updates_both_tables(self) -> None:
        ec = _ec()
        before = [p.detach().clone() for p in ec.parameters()]
        features = KeyedJaggedTensor(
            keys=["f0", "f1"],
            values=torch.tensor([1, 3, 0, 2, 5]),
            lengths=torch.tensor([1, 1, 0, 3]),
        )
        with _capture(ec):
            outputs = ec(features)
            (outputs["f0"].values().sum() + outputs["f1"].values().sum()).backward()

        (group,) = _tbe_groups(ec)
        self.assertEqual(group.table_names, _EC_FQNS)
        self.assertEqual(list(outputs), features.keys())
        torch.testing.assert_close(
            features.offsets_or_none(), torch.tensor([0, 1, 2, 2, 5])
        )
        for key, fqn, weight in zip(features.keys(), _EC_FQNS, before, strict=True):
            ids = features[key].values()
            torch.testing.assert_close(outputs[key].values(), weight[ids])
            torch.testing.assert_close(outputs[key].lengths(), features[key].lengths())
            torch.testing.assert_close(outputs[key].weights(), ids)
            weight[ids] -= 0.1
            torch.testing.assert_close(ec.get_parameter(fqn), weight)

    def test_unpooled_graph_accepts_changed_feature_lengths(self) -> None:
        ec = _ec()

        def forward(
            values: torch.Tensor, lengths: torch.Tensor
        ) -> tuple[torch.Tensor, ...]:
            inputs = KeyedJaggedTensor(
                keys=["f0", "f1"], values=values, lengths=lengths
            )
            return tuple(
                tensor
                for jt in ec(inputs).values()
                for tensor in (jt.values(), jt.lengths(), jt.weights())
            )

        with _capture(ec):
            gm = make_fx(forward, tracing_mode="symbolic", _allow_non_fake_inputs=True)(
                torch.tensor([1, 3, 0, 2, 5]), torch.tensor([1, 1, 0, 3])
            )
        targets = [node.target for node in gm.graph.nodes]
        self.assertNotIn(torch.ops.aten.embedding.default, targets)
        self.assertEqual(targets.count(torch.ops.recir.tbe_forward.default), 1)
        values = torch.tensor([1, 1, 3, 4, 2, 5])
        lengths = torch.tensor([2, 0, 3, 0, 1, 0])
        torch.testing.assert_close(gm(values, lengths), forward(values, lengths))

    def test_mixed_half_tables_pool_before_rounding(self) -> None:
        ebc = _ebc().half()
        sharded, replica = ebc.parameters()
        with torch.no_grad():
            for weight in (sharded, replica):
                weight[0].fill_(2048)
                weight[1].fill_(1)
        optimizer = RowWiseAdagrad([sharded])
        transform = TBESparseEmbeddingTransform(
            {"embedding_bags.table_0.weight"}, _mock_mesh(1), ebc
        )
        features = KeyedJaggedTensor(
            keys=["f0", "f1"],
            values=torch.tensor([0, 1, 0, 1]),
            lengths=torch.tensor([2, 0, 2, 0]),
        )
        with transform.prepare_after_shard(ebc, [optimizer]):
            out = ebc(features).values()
            out.sum().backward()
        torch.testing.assert_close(out[0], torch.tensor([2049.0] * 4 + [1024.5] * 4))
        torch.testing.assert_close(out[1], torch.zeros(8))
        self.assertIs(ebc.embedding_bags["table_1"].weight, replica)
        assert replica.grad is not None
        torch.testing.assert_close(replica.grad[:2], torch.full_like(replica[:2], 0.5))

    def test_lowered_ebc_preserves_mixed_dims_and_empty_features(self) -> None:
        ebc = _ebc(dims=(4, 8))
        patch_ebc_for_tracing(ebc)

        def forward(values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
            features = KeyedJaggedTensor(
                keys=["unused", "f0", "f1"], values=values, lengths=lengths
            )
            pooled = ebc(features.permute([1, 2])).values()
            dense = lengths.view(3, -1)[0].float().unsqueeze(1)
            return torch.cat((pooled, dense), dim=1)

        values = torch.tensor([4, 5, 1, 3, 2, 0, 2])
        lengths = torch.tensor([1, 0, 1, 2, 0, 1, 0, 1, 1])
        with _capture(ebc):
            gm = make_fx(forward, tracing_mode="symbolic", _allow_non_fake_inputs=True)(
                values, lengths
            )
        for placeholder in gm.graph.find_nodes(op="placeholder"):
            placeholder.meta["is_batch_input"] = True
            placeholder.meta["batch_dim"] = 0
        lowered = partial_lower(
            gm,
            node_predicate=lambda node: node.op == "call_function",
            subgraph_predicate=lambda _nodes: True,
        )
        lowered_targets = {
            node.target
            for module in lowered.modules()
            if isinstance(module, _InductorModule)
            for node in module.gm.graph.nodes
        }
        self.assertIn(
            torch.ops.recir_torchrec.kjt_split_per_feature_with_offsets.default,
            lowered_targets,
        )
        self.assertIn(torch.ops.fbgemm.permute_2D_sparse_data.default, lowered_targets)
        self.assertIn(torch.ops.recir.tbe_forward.default, lowered_targets)
        for ids, bags in (
            (values, lengths),
            (torch.tensor([1, 2, 3, 4]), torch.tensor([0, 0, 0, 0, 2, 2])),
            (torch.empty(0, dtype=torch.int64), torch.zeros(6, dtype=torch.int64)),
        ):
            torch.testing.assert_close(lowered(ids, bags), forward(ids, bags))

    def test_grouped_shared_table_preserves_interleaved_replica_order(self) -> None:
        ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name="a",
                    num_embeddings=8,
                    embedding_dim=4,
                    feature_names=["x", "y"],
                ),
                EmbeddingBagConfig(name="replica", num_embeddings=8, embedding_dim=4),
                EmbeddingBagConfig(
                    name="b",
                    num_embeddings=8,
                    embedding_dim=4,
                    pooling=PoolingType.MEAN,
                ),
            ]
        )
        reference = deepcopy(ebc)
        opt = RowWiseAdagrad(ebc.parameters(), lr=0.1, eps=1e-8)
        ref_opt = RowWiseAdagrad(reference.parameters(), lr=0.1, eps=1e-8)
        sharded = {f"embedding_bags.{name}.weight" for name in ("a", "b")}
        transform = TBESparseEmbeddingTransform(sharded, _mock_mesh(1), ebc)
        features = KeyedJaggedTensor(
            keys=["b", "y", "replica", "x"],
            values=torch.tensor([0, 1, 2, 3, 4, 2, 5]),
            offsets=torch.tensor([0, 2, 2, 3, 4, 5, 5, 6, 7]),
        )
        expected = reference(deepcopy(features))
        expected.values().square().sum().backward()
        ref_opt.step()
        with transform.prepare_after_shard(ebc, [opt]):
            actual = ebc(features=features)
            actual.values().square().sum().backward()
            opt.step()
        (group,) = _tbe_groups(ebc)
        self.assertEqual(group.feature_table_map, (0, 0, 1))
        self.assertEqual(actual.keys(), expected.keys())
        self.assertEqual(actual.length_per_key(), expected.length_per_key())
        torch.testing.assert_close(actual.values(), expected.values())
        for name, param in reference.named_parameters():
            weight = ebc.get_parameter(name)
            torch.testing.assert_close(weight, param)
            torch.testing.assert_close(
                opt.state[weight]["sum"], ref_opt.state[param]["sum"]
            )

    def test_rejects_non_chunk_shard(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "expected_local_rows=7"):
            with _capture(
                _ec(rows_0=6),
                world_size=2,
                rank=1,
                num_embeddings_map=dict(zip(_EC_FQNS, (15, 12))),
            ):
                self.fail("Expected a non-chunk shard error")

    def _check_pipeline_stages(self, joint: fx.GraphModule, *, pooled: bool) -> None:
        all_to_all = torch.ops._c10d_functional.all_to_all_single.default
        sdd = build_pipeline(joint, sdd_pipeline_config())
        self.assertIsInstance(sdd, PipelinedGraphModule)
        stages = sdd.stage_graph_modules()
        self.assertEqual(len(stages), 3)
        if not pooled:
            for stage in stages[:2]:
                targets = [n.target for n in stage.graph.nodes]
                self.assertEqual(targets.count(all_to_all), 1)
            self.assertIn(
                torch.ops.aten._to_copy.default,
                [n.target for n in stages[1].graph.nodes],
            )

        semi_sync = build_pipeline(joint, semi_sync_pipeline_config(start_batch=0))
        self.assertIsInstance(semi_sync, PipelinedGraphModule)
        stages = semi_sync.stage_graph_modules()
        self.assertEqual(len(stages), 4)
        stage_targets = [
            [node.target for node in stage.graph.nodes] for stage in stages
        ]
        self.assertIn(all_to_all, stage_targets[0])
        self.assertIn(all_to_all, stage_targets[1])
        if not pooled:
            self.assertIn(all_to_all, stage_targets[2])
        self.assertIn(torch.ops.recir.tbe_forward.default, stage_targets[2])
        self.assertIn(torch.ops.recir.tbe_backward_update.default, stage_targets[3])

    def test_pooled_pipeline_uses_native_pooling_for_table_wise_only(self) -> None:
        for table_wise in (False, True):
            with self.subTest(table_wise=table_wise):
                ebc = _ebc(rows=(8, 6) if table_wise else (4, 3))
                joint = self._pooled_step(ebc, table_wise)
                self.assertCountEqual(
                    [group.pooling_mode for group in _tbe_groups(ebc)],
                    ["sum", "mean"] if table_wise else ["sum"],
                )
                self._check_pipeline_stages(joint, pooled=True)

    def _pooled_step(
        self, ebc: EmbeddingBagCollection, table_wise: bool
    ) -> fx.GraphModule:
        fqns = [name for name, _ in ebc.named_parameters()]
        plan = None
        if table_wise:
            plan = EmbeddingShardingPlan(
                sharding_map=dict.fromkeys(fqns, EmbeddingShardingType.TABLE_WISE),
                table_wise_rank_map=dict.fromkeys(fqns, 0),
            )
        scope = _capture(
            ebc,
            world_size=2,
            embedding_plan=plan,
            num_embeddings_map=dict(zip(fqns, (8, 6))),
        )

        def forward(values: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor]:
            features = KeyedJaggedTensor(
                keys=["f0", "f1"], values=values, lengths=lengths
            )
            return (ebc(features).values(),)

        return _routed_step(
            scope, forward, torch.tensor([1, 2]), torch.tensor([1, 0, 0, 1])
        )

    def test_unpooled_routing_keeps_collectives_and_fused_tbe(self) -> None:
        process_group = MagicMock(spec=ProcessGroup)
        process_group.size.return_value = 2
        process_group.group_name = "separate_tbe_test_group"
        joint = _routed_ec_step(process_group=process_group)
        self._check_feature_segments(joint)
        (forward,) = joint.graph.find_nodes(
            op="call_function", target=torch.ops.recir.tbe_forward.default
        )
        offsets = forward.args[6]
        assert isinstance(offsets, fx.Node)
        self.assertEqual(offsets.meta["val"].shape, (17,))
        all_to_all = torch.ops._c10d_functional.all_to_all_single.default
        collectives = joint.graph.find_nodes(op="call_function", target=all_to_all)
        self.assertEqual(len(collectives), 4)
        self.assertTrue(all(n.args[3] == process_group.group_name for n in collectives))

        steady = build_pipeline(joint, embedding_steady_state_pipeline_config())
        self.assertIsInstance(steady, SteadyStateGraphModule)
        (pending_indices,) = [
            node
            for node in collectives
            for user in node.users
            if user.target == torch.ops._c10d_functional.wait_tensor.default
            and steady._node_stages[node] == 0
            and steady._node_stages[user] == 1
        ]
        self.assertIn(pending_indices, steady._live_after[0])
        self.assertIn(pending_indices.args[0], steady._live_after[0])
        self.assertEqual(steady._node_stages[forward], 1)
        self._check_pipeline_stages(joint, pooled=False)

    def _check_feature_segments(self, joint: fx.GraphModule) -> None:
        (bucketize,) = joint.graph.find_nodes(
            op="call_function", target=torch.ops.recir.bucketize_sparse_features.default
        )
        block_sizes = bucketize.args[2]
        assert isinstance(block_sizes, fx.Node)
        self.assertEqual(block_sizes.target, torch.ops.aten.stack.default)
        parts = block_sizes.args[0]
        assert isinstance(parts, (list, tuple))
        self.assertEqual([cast(fx.Node, part).args[2] for part in parts], [8, 6])
        packed_lengths = bucketize.args[0]
        assert isinstance(packed_lengths, fx.Node)
        self.assertEqual(packed_lengths.meta["val"].shape, (8,))
        permutes = joint.graph.find_nodes(
            op="call_function", target=torch.ops.recir.permute_sparse_data_2d.default
        )
        self.assertEqual(len(permutes), 3)
        for node in permutes:
            lengths = node.args[1]
            assert isinstance(lengths, fx.Node)
            self.assertEqual(len(lengths.meta["val"].shape), 2)
            self.assertEqual(lengths.meta["val"].shape[1], 4)

    def test_deduplicates_before_routing(self) -> None:
        ec = _ec(shared=True)
        scope = _capture(
            ec,
            world_size=2,
            num_embeddings_map=dict(zip(_EC_FQNS, (16, 12))),
            use_index_dedup=True,
        )

        def forward(
            ids: torch.Tensor, lengths: torch.Tensor
        ) -> tuple[torch.Tensor, ...]:
            kjt = KeyedJaggedTensor(
                keys=["shared", "f1", "f0"], values=ids, lengths=lengths
            )
            return tuple(jt.values() for jt in ec(kjt).values())

        joint = _routed_step(
            scope,
            forward,
            torch.tensor([1, 1, 0, 2, 2]),
            torch.tensor([1, 1, 0, 1, 1, 1]),
        )
        (dedup,) = joint.graph.find_nodes(
            op="call_function", target=torch.ops.recir.dedup_sparse_features.default
        )
        for metadata, expected in zip(
            dedup.args[2:], ([0, 0, 16, 28], [0, 2, 2, 3]), strict=True
        ):
            assert isinstance(metadata, fx.Node)
            self.assertEqual(metadata.op, "get_attr")
            torch.testing.assert_close(
                joint.get_buffer(str(metadata.target)), torch.tensor(expected)
            )
        (select,) = joint.graph.find_nodes(
            op="call_function", target=torch.ops.aten.index_select.default
        )
        (split,) = select.users
        self.assertEqual(split.target, torch.ops.aten.split_with_sizes.default)
        self.assertIsInstance(select.meta["val"], torch.Tensor)
        for size, part in zip(split.args[1], split.meta["val"], strict=True):
            self.assertIsInstance(size.meta["val"], torch.SymInt)
            self.assertEqual(size.meta["val"], part.shape[0])
        reverse_indices = select.args[2]
        assert isinstance(reverse_indices, fx.Node)
        self.assertEqual(reverse_indices.target, torch.ops.aten.view.default)
        targets = [str(node.target) for node in joint.graph.nodes]
        self.assertEqual(sum("aten.index_add" in target for target in targets), 1)
        self.assertEqual(
            sum("_c10d_functional.all_to_all_single" in target for target in targets),
            4,
        )


def _mpzch_ebc(
    dims: Sequence[int] = (4,), mpzch_device: str = "cpu"
) -> ManagedCollisionEmbeddingBagCollection:
    """An MC-EBC of MPZCH tables `t{index}` of 16 rows in four buckets
    and dimension ``dims[index]``, each looked up by the feature of its name.
    Its MPZCH modules are built on ``mpzch_device``."""
    tables = [
        EmbeddingBagConfig(
            name=f"t{index}",
            embedding_dim=dim,
            num_embeddings=16,
            feature_names=[f"t{index}"],
        )
        for index, dim in enumerate(dims)
    ]
    modules: dict[str, ManagedCollisionModule] = {
        table.name: HashZchManagedCollisionModule(
            zch_size=16,
            device=torch.device(mpzch_device),
            total_num_buckets=4,
            eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
            eviction_config=HashZchEvictionConfig(
                features=table.feature_names, single_ttl=1
            ),
        )
        for table in tables
    }
    return ManagedCollisionEmbeddingBagCollection(
        EmbeddingBagCollection(tables=tables, device=torch.device("cpu")),
        ManagedCollisionCollection(modules, tables),
    )


def _mpzch_module(
    mc_ebc: ManagedCollisionEmbeddingBagCollection, table: str
) -> HashZchManagedCollisionModule:
    modules = mc_ebc._managed_collision_collection._managed_collision_modules
    return cast(HashZchManagedCollisionModule, modules[table])


def _routed_mc_ebc_step(
    model: ManagedCollisionEmbeddingBagCollection,
    world_size: int = 1,
    embedding_plan: EmbeddingShardingPlan | None = None,
) -> fx.GraphModule:
    patch_mc_ebc_for_tracing(model)
    fqns = {fqn for fqn, _ in model.named_parameters() if fqn.endswith(".weight")}
    for fqn in fqns:
        bag = cast(nn.EmbeddingBag, model.get_submodule(fqn.removesuffix(".weight")))
        bag.weight = nn.Parameter(bag.weight.detach()[: 16 // world_size])
    scope = _capture(
        model,
        world_size,
        embedding_plan=embedding_plan,
        num_embeddings_map=dict.fromkeys(fqns, 16),
    )
    keys = model._managed_collision_collection._feature_names

    def forward(values: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor]:
        features = KeyedJaggedTensor(keys=keys, values=values, lengths=lengths)
        return (model(features)[0].values(),)

    count = 2 * len(keys)
    return _routed_step(
        scope, forward, torch.arange(count), torch.ones(count, dtype=torch.int64)
    )


class MPZCHTransformTest(unittest.TestCase):
    def test_rejects_custom_or_unplanned_managed_tables(self) -> None:
        class CustomEBC(EmbeddingBagCollection):
            pass

        mc = _mpzch_ebc()
        mc._embedding_module = CustomEBC(
            tables=mc._embedding_bag_collection.embedding_bag_configs()
        )
        model = nn.ModuleDict({"plain": _ec(), "managed": mc})
        sharded = {f"plain.{name}" for name in _EC_FQNS}
        with self.assertRaisesRegex(NotImplementedError, "standard TorchRec EBC"):
            TBESparseEmbeddingTransform(sharded, _mock_mesh(2), model)
        model["managed"] = _mpzch_ebc()
        patch_mc_ebc_for_tracing(model)
        with self.assertRaisesRegex(
            NotImplementedError, "must be a TBE table row-wise"
        ):
            TBESparseEmbeddingTransform(sharded, _mock_mesh(2), model)

    def test_unpooled_managed_table_is_not_an_ordinary_ec(self) -> None:
        config = EmbeddingConfig(
            name="t0", num_embeddings=16, embedding_dim=4, feature_names=["t0"]
        )
        managed = ManagedCollisionCollection(
            {"t0": _mpzch_module(_mpzch_ebc(), "t0")}, [config]
        )
        model = ManagedCollisionEmbeddingCollection(
            EmbeddingCollection(tables=[config]), managed
        )
        with self.assertRaisesRegex(NotImplementedError, "unpooled"):
            TBESparseEmbeddingTransform(
                {"_embedding_module.embeddings.t0.weight"}, _mock_mesh(2), model
            )

    def test_managed_state_alias_is_rejected_before_rebinding(self) -> None:
        for field in ("_hash_zch_identities", "_hash_zch_metadata"):
            mc = _mpzch_ebc()
            patch_mc_ebc_for_tracing(mc)
            mc.register_buffer("alias", getattr(_mpzch_module(mc, "t0"), field))
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(NotImplementedError, "aliased"),
            ):
                with _capture(mc):
                    self.fail("Expected a managed alias error")

    def test_failed_capture_restores_managed_modules(self) -> None:
        model = _mpzch_ebc((4, 4))
        patch_mc_ebc_for_tracing(model)
        old = _mpzch_module(model, "t0")
        forward = model.forward
        weights = {n: p for n, p in model.named_parameters() if n.endswith(".weight")}
        opt = RowWiseAdagrad(weights.values(), lr=0.1)
        with self.assertRaisesRegex(RuntimeError, "joint trace failed"):
            with _capture(model, optimizer=opt):
                self.assertIsNot(_mpzch_module(model, "t0"), old)
                raise RuntimeError("joint trace failed")
        self.assertIs(_mpzch_module(model, "t0"), old)
        self.assertIs(model.forward, forward)
        self.assertFalse(hasattr(model, "_recir_tbe_sparse_groups"))
        for name, weight in weights.items():
            self.assertIs(model.get_parameter(name), weight)
        self.assertEqual(set(opt.param_groups[0]["params"]), set(weights.values()))
        self.assertEqual(set(opt.state), set(weights.values()))

    def test_managed_tables_require_row_wise_bucket_sharding(self) -> None:
        fqn = "_embedding_module.embedding_bags.t0.weight"
        plan = EmbeddingShardingPlan(
            sharding_map={fqn: EmbeddingShardingType.TABLE_WISE},
            table_wise_rank_map={fqn: 0},
        )
        with self.assertRaisesRegex(NotImplementedError, "row-wise over every rank"):
            _routed_mc_ebc_step(_mpzch_ebc(), embedding_plan=plan)
        # Four buckets cannot split over eight ranks.
        with self.assertRaisesRegex(NotImplementedError, "that 8 ranks divide"):
            _routed_mc_ebc_step(_mpzch_ebc(), world_size=8)
        mc = _mpzch_ebc()
        _mpzch_module(mc, "t0")._input_hash_size = 1 << 20
        with self.assertRaisesRegex(NotImplementedError, "needs input_hash_size=0"):
            _routed_mc_ebc_step(mc, world_size=2)

    def test_eviction_requires_a_row_initializer(self) -> None:
        mc = _mpzch_ebc()
        mc._embedding_bag_collection.embedding_bag_configs()[0].init_fn = None
        with self.assertRaisesRegex(ValueError, "needs an init_fn"):
            _routed_mc_ebc_step(mc)

    def test_managed_tables_share_a_cache(self) -> None:
        fqns = [f"_embedding_module.embedding_bags.t{i}.weight" for i in range(2)]
        for factor, error, reason in (
            (0.5, NotImplementedError, "must share one TBE group"),
            # The default matches an omitted load factor; only storage is unsupported.
            (0.2, ValueError, "CPU TBE only supports host storage"),
        ):
            plan = EmbeddingShardingPlan(
                sharding_map=dict.fromkeys(fqns, EmbeddingShardingType.ROW_WISE),
                location_map=dict.fromkeys(fqns, "UVM_CACHING"),
                cache_params_map={fqns[0]: EmbeddingCacheParams(load_factor=factor)},
            )
            with self.subTest(factor=factor), self.assertRaisesRegex(error, reason):
                _routed_mc_ebc_step(_mpzch_ebc((4, 4)), embedding_plan=plan)

    def test_capture_starts_mpzch_modules_built_on_meta_empty(self) -> None:
        mc_ebc = _mpzch_ebc(mpzch_device="meta")
        patch_mc_ebc_for_tracing(mc_ebc)
        fqn = "_embedding_module.embedding_bags.t0.weight"
        bag = cast(nn.EmbeddingBag, mc_ebc.get_submodule(fqn.removesuffix(".weight")))
        bag.weight = nn.Parameter(bag.weight.detach()[8:])
        with _capture(mc_ebc, world_size=2, rank=1, num_embeddings_map={fqn: 16}):
            local = _mpzch_module(mc_ebc, "t0")

        # Rank 1's block, at its local size and empty, as in DMP.
        self.assertIs(_mpzch_module(mc_ebc, "t0"), local)
        for buffer in (
            HashZchManagedCollisionModule.IDENTITY_BUFFER,
            HashZchManagedCollisionModule.METADATA_BUFFER,
        ):
            state = getattr(local, buffer)
            self.assertEqual((state.device.type, tuple(state.shape)), ("cpu", (8, 1)))
            self.assertTrue(bool((state == -1).all()), buffer)

    def test_pipelines_remap_after_the_previous_update(self) -> None:
        joint = _routed_mc_ebc_step(_mpzch_ebc((4, 4)), world_size=2)

        # SDD keeps remap in the final stage with the update.
        sdd = build_pipeline(joint, sdd_pipeline_config())
        self.assertIsInstance(sdd, PipelinedGraphModule)
        last_stage = cast(PipelinedGraphModule, sdd).stage_graph_modules()[-1]
        targets = [node.target for node in last_stage.graph.nodes]
        self.assertIn(torch.ops.recir.mpzch_prepare_lookup.default, targets)
        self.assertIn(torch.ops.recir.tbe_backward_update.default, targets)
        # Pure-MPZCH graphs mark no read-only lookup stage for semi-sync.
        with self.assertRaisesRegex(ValueError, "requires marked regions"):
            build_pipeline(joint, semi_sync_pipeline_config(start_batch=0))

        # Mixed models run plain lookups in semi-sync's lookup stage while
        # keeping MPZCH remap and lookup in the final compute stage.
        mixed = _mpzch_ebc((4, 4))
        del mixed._managed_collision_collection._managed_collision_modules["t1"]
        mixed_joint = _routed_mc_ebc_step(mixed, world_size=2)
        semi_sync = build_pipeline(
            mixed_joint, semi_sync_pipeline_config(start_batch=0)
        )
        self.assertIsInstance(semi_sync, PipelinedGraphModule)
        stages = cast(PipelinedGraphModule, semi_sync).stage_graph_modules()
        self.assertEqual(len(stages), 4)
        lookup = [node.target for node in stages[2].graph.nodes]
        compute = [node.target for node in stages[3].graph.nodes]
        self.assertNotIn(torch.ops.recir.mpzch_prepare_lookup.default, lookup)
        self.assertEqual(lookup.count(torch.ops.recir.tbe_forward.default), 1)
        self.assertEqual(compute.count(torch.ops.recir.mpzch_prepare_lookup.default), 1)
        self.assertEqual(compute.count(torch.ops.recir.tbe_forward.default), 1)
        self.assertIn(torch.ops.recir.tbe_backward_update.default, compute)
