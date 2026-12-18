# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import gc
import operator
import unittest
import weakref
from collections import OrderedDict
from collections.abc import Callable, Sequence
from copy import deepcopy
from typing import Any, cast
from unittest.mock import MagicMock, patch

import recir.embedding.tbe.ops as tbe_ops
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from functorch import make_fx
from recir.distributed.sharding_plan import (
    EmbeddingCacheParams,
    EmbeddingShardingPlan,
    EmbeddingShardingType,
)
from recir.embedding.tbe.local import LocalTBEGroup
from recir.embedding.tbe.ops import dedup_sparse_features
from recir.lowering.partial_lower import _InductorModule, partial_lower
from recir.ops.fake.kjt import patch_ebc_for_tracing
from recir.ops.fake.managed_collision import patch_mc_ebc_for_tracing
from recir.pipeline import build_pipeline, PipelinedGraphModule, SteadyStateGraphModule
from recir.pipeline_strategies import (
    embedding_steady_state_pipeline_config,
    sdd_pipeline_config,
    semi_sync_pipeline_config,
)
from recir.region_transforms.core import (
    _GRAD_ENABLED_META,
    _insert_grad_mode_transitions,
    _record_grad_mode,
)
from recir.region_transforms.sparse_embedding import SparseEmbeddingTransform
from recir.region_transforms.tbe.graph_rewrites import (
    _fused_unpooled_output_dtype,
    _LookupSite,
)
from recir.region_transforms.tbe_sparse_embedding import TBESparseEmbeddingTransform
from recir.utils.compile import _backed_size_oblivious, _symbolic_shape_tracing
from recir.utils.graph import node_argument, pure_dtype_cast_target
from torch._dynamo.source import LocalSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.distributed import ProcessGroup
from torch.distributed.tensor import DeviceMesh
from torch.fx.experimental.symbolic_shapes import (
    DimDynamic,
    ShapeEnv,
    StatelessSymbolicContext,
)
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
from torchrec.modules.mc_embedding_modules import ManagedCollisionEmbeddingBagCollection
from torchrec.modules.mc_modules import (
    ManagedCollisionCollection,
    ManagedCollisionModule,
)
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


class _TwoTableModel(nn.Module):
    def __init__(self, rows_0: int = 8, rows_1: int = 6) -> None:
        super().__init__()
        self.table_0 = nn.Embedding(rows_0, 4)
        self.table_1 = nn.Embedding(rows_1, 4)


class _OneTableBagModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.table = nn.Embedding(8, 4)


class _BagConsumersModel(nn.Module):
    """One bare pooled lookup, which an FP16 op reads directly and a
    conversion to FP32 reads too."""

    def __init__(self) -> None:
        super().__init__()
        self.table = nn.Embedding(8, 4)

    def forward(
        self, ids: torch.Tensor, offsets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = torch.nn.functional.embedding_bag(
            ids, self.table.weight, offsets, mode="sum", include_last_offset=True
        )
        return pooled * 2, pooled.float()


class _SharedTableBagModel(nn.Module):
    """One table looked up by two EBC calls on separate KJTs or, with
    ``two_features``, by one call for two features of one KJT."""

    def __init__(self, two_features: bool) -> None:
        super().__init__()
        self.two_features = two_features
        self.ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name="table",
                    embedding_dim=4,
                    num_embeddings=16,
                    feature_names=["f0", "f1"] if two_features else ["f0"],
                    pooling=PoolingType.SUM,
                )
            ],
            device=torch.device("cpu"),
        )

    def forward(
        self,
        values_0: torch.Tensor,
        lengths_0: torch.Tensor,
        values_1: torch.Tensor,
        lengths_1: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        if self.two_features:
            features = KeyedJaggedTensor(
                keys=["f0", "f1"],
                values=torch.cat((values_0, values_1)),
                lengths=torch.cat((lengths_0, lengths_1)),
            )
            return (self.ebc(features).values(),)
        return tuple(
            self.ebc(
                KeyedJaggedTensor(keys=["f0"], values=values, lengths=lengths)
            ).values()
            for values, lengths in ((values_0, lengths_0), (values_1, lengths_1))
        )


class _TestRowWiseAdagrad(torch.optim.Optimizer):
    def __init__(
        self, parameters: list[nn.Parameter], learning_rate: torch.Tensor
    ) -> None:
        super().__init__(
            parameters,
            {
                "lr": learning_rate,
                "eps": 1.0e-8,
                "weight_decay": 0.0,
                "stochastic_rounding": False,
            },
        )

    def step(self, closure: Any = None) -> Any:
        del closure
        return None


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


def _dynamic_fake_inputs(
    prefix: str,
    parameters: tuple[torch.Tensor, ...],
    inputs: tuple[torch.Tensor, ...],
) -> tuple[FakeTensorMode, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    fake_mode = FakeTensorMode(allow_non_fake_inputs=True, shape_env=ShapeEnv())
    fake_parameters = tuple(fake_mode.from_tensor(value) for value in parameters)
    fake_inputs = tuple(
        fake_mode.from_tensor(
            value,
            static_shapes=False,
            source=LocalSource(f"{prefix}_{index}"),
            symbolic_context=StatelessSymbolicContext(
                dynamic_sizes=[DimDynamic.DYNAMIC]
                + [DimDynamic.STATIC] * (value.ndim - 1)
            ),
        )
        for index, value in enumerate(inputs)
    )
    return fake_mode, fake_parameters, fake_inputs


def _embedding_graph(model: _TwoTableModel) -> fx.GraphModule:
    graph = fx.Graph()
    weight_0 = graph.placeholder("weight_0")
    weight_0.meta["val"] = model.table_0.weight
    weight_0.meta["fqn"] = "table_0.weight"
    weight_1 = graph.placeholder("weight_1")
    weight_1.meta["val"] = model.table_1.weight
    weight_1.meta["fqn"] = "table_1.weight"
    indices_0 = graph.placeholder("indices_0")
    indices_0.meta["val"] = torch.tensor([1, 3], dtype=torch.int64)
    indices_1 = graph.placeholder("indices_1")
    indices_1.meta["val"] = torch.tensor([0, 2, 5], dtype=torch.int64)
    output_0 = graph.call_function(
        torch.ops.aten.embedding.default, args=(weight_0, indices_0)
    )
    output_0.meta["val"] = torch.randn(2, 4)
    output_1 = graph.call_function(
        torch.ops.aten.embedding.default, args=(weight_1, indices_1)
    )
    output_1.meta["val"] = torch.randn(3, 4)
    graph.output((output_0, output_1))
    return fx.GraphModule(model, graph)


def _packed_ec_graph(model: _TwoTableModel, dtype: torch.dtype) -> fx.GraphModule:
    """Lookups of both tables as a packed EC traces them: of the unique IDs of a
    `recir::dedup_sparse_features`, with the rows cast to ``dtype``."""
    rows = (model.table_0.num_embeddings, model.table_1.num_embeddings)

    def forward(
        weight_0: torch.Tensor,
        weight_1: torch.Tensor,
        indices_0: torch.Tensor,
        indices_1: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        # Every dedup comes before the group's first lookup.
        unique = [
            dedup_sparse_features(
                torch.scalar_tensor(ids.shape[0], dtype=torch.int64).reshape(1),
                ids,
                torch.tensor([0, table_rows]),
                torch.tensor([0, 1]),
            )[1]
            for ids, table_rows in zip((indices_0, indices_1), rows)
        ]
        return tuple(
            torch.ops.aten.embedding.default(weight, ids).to(dtype)
            for weight, ids in zip((weight_0, weight_1), unique)
        )

    return make_fx(forward, tracing_mode="symbolic")(
        model.table_0.weight,
        model.table_1.weight,
        torch.tensor([1, 3], dtype=torch.int64),
        torch.tensor([0, 2, 5], dtype=torch.int64),
    )


def _keyword_embedding_bag_graph(model: _OneTableBagModel) -> fx.GraphModule:
    graph = fx.Graph()
    weight = graph.placeholder("weight")
    weight.meta["val"] = model.table.weight
    weight.meta["fqn"] = "table.weight"
    indices = graph.placeholder("indices")
    indices.meta["val"] = torch.tensor([1, 3], dtype=torch.int64)
    offsets = graph.placeholder("offsets")
    offsets.meta["val"] = torch.tensor([0, 1, 2], dtype=torch.int64)
    embedding_bag = graph.call_function(
        torch.ops.aten._embedding_bag.default,
        kwargs={
            "weight": weight,
            "indices": indices,
            "offsets": offsets,
            "include_last_offset": True,
        },
    )
    output = graph.call_function(operator.getitem, args=(embedding_bag, 0))
    output.meta["val"] = torch.randn(2, 4)
    graph.output(output)
    return fx.GraphModule(model, graph)


def _two_bag_graph(model: _TwoTableModel, shared_offsets: bool) -> fx.GraphModule:
    """Bare `_embedding_bag` lookups of both tables, on one offsets input or,
    without ``shared_offsets``, on one each."""
    graph = fx.Graph()
    weights = []
    for name in ("table_0", "table_1"):
        weight = graph.placeholder(f"{name}_weight")
        weight.meta["val"] = model.get_submodule(name).weight
        weight.meta["fqn"] = f"{name}.weight"
        weights.append(weight)
    inputs = []
    for name in ("indices_0", "offsets_0", "indices_1", "offsets_1"):
        node = graph.placeholder(name)
        node.meta["val"] = torch.tensor(
            [1, 3] if name.startswith("indices") else [0, 1, 2], dtype=torch.int64
        )
        inputs.append(node)
    indices_0, offsets_0, indices_1, offsets_1 = inputs
    outputs = []
    for weight, indices, offsets in (
        (weights[0], indices_0, offsets_0),
        (weights[1], indices_1, offsets_0 if shared_offsets else offsets_1),
    ):
        embedding_bag = graph.call_function(
            torch.ops.aten._embedding_bag.default,
            args=(weight, indices, offsets),
            kwargs={"include_last_offset": True},
        )
        output = graph.call_function(operator.getitem, args=(embedding_bag, 0))
        output.meta["val"] = torch.randn(2, 4)
        outputs.append(output)
    graph.output(tuple(outputs))
    return fx.GraphModule(model, graph)


def _apply_tbe_transform(
    model: nn.Module,
    gm: fx.GraphModule,
    fqns: set[str],
    *,
    world_size: int = 1,
    **kwargs: Any,
) -> TBESparseEmbeddingTransform:
    """Apply the TBE transform to ``gm``, a trace of ``model``, on rank 0 of
    ``world_size``."""
    transform = TBESparseEmbeddingTransform(
        fqns, _mock_mesh(world_size), model, stochastic_rounding=False, **kwargs
    )
    transform.prepare_after_shard(model, ())
    called: OrderedDict[str, tuple[nn.Module, tuple[Any, ...], dict[str, Any]]] = (
        OrderedDict({"": (model, (), {})})
    )
    transform.select_forward_root_fqns(called)
    with patch(
        "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled", return_value=False
    ):
        transform.transform_graph(gm, called)
    return transform


def _tbe_groups(gm: fx.GraphModule) -> list[LocalTBEGroup]:
    return [module for module in gm.modules() if isinstance(module, LocalTBEGroup)]


class TBESparseEmbeddingTransformTest(unittest.TestCase):
    def test_recir_tbe_ops_have_meta_kernels(self) -> None:
        for op_name in (
            "bucketize_sparse_features",
            "dedup_sparse_features",
            "permute_2d_sparse_data",
            "permute_sparse_data_2d",
            "pooled_sources_to_features",
            "tbe_forward",
            "tbe_backward_update",
        ):
            table = torch._C._dispatch_dump_table(f"recir::{op_name}")
            self.assertIn("Meta:", table, table)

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

    def test_permute_2d_sparse_data_derives_stride_from_lengths(self) -> None:
        lengths = torch.tensor([1, 0, 2, 1, 0, 2], dtype=torch.int64)
        values = torch.tensor([10, 20, 21, 30, 40, 41], dtype=torch.int64)

        output_lengths, output_values, output_weights = (
            torch.ops.recir.permute_2d_sparse_data(
                torch.tensor([2, 0], dtype=torch.int32),
                lengths,
                values,
                3,
            )
        )

        torch.testing.assert_close(
            output_lengths,
            torch.tensor([0, 2, 1, 0], dtype=torch.int64),
        )
        torch.testing.assert_close(
            output_values,
            torch.tensor([40, 41, 10], dtype=torch.int64),
        )
        self.assertIsNone(output_weights)

    def test_permute_2d_sparse_data_rejects_uneven_feature_strides(self) -> None:
        args = (
            torch.tensor([0], dtype=torch.int32),
            torch.ones(5, dtype=torch.int64),
            torch.ones(5, dtype=torch.int64),
            3,
        )
        with self.assertRaisesRegex(ValueError, "same stride"):
            torch.ops.recir.permute_2d_sparse_data(*args)

        with FakeTensorMode(allow_non_fake_inputs=True, shape_env=ShapeEnv()):
            with self.assertRaisesRegex(ValueError, "same stride"):
                torch.ops.recir.permute_2d_sparse_data(*args)

    def test_permute_2d_sparse_data_requires_flat_lengths(self) -> None:
        args = (
            torch.tensor([0], dtype=torch.int32),
            torch.ones((1, 2), dtype=torch.int64),
            torch.ones(2, dtype=torch.int64),
            1,
        )
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            torch.ops.recir.permute_2d_sparse_data(*args)

        with FakeTensorMode(allow_non_fake_inputs=True):
            with self.assertRaisesRegex(ValueError, "one-dimensional"):
                torch.ops.recir.permute_2d_sparse_data(*args)

    def test_permute_2d_sparse_data_rejects_empty_feature_set(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            torch.ops.recir.permute_2d_sparse_data(
                torch.empty(0, dtype=torch.int32),
                torch.empty(0, dtype=torch.int64),
                torch.empty(0, dtype=torch.int64),
                0,
            )

    def test_pooled_sources_to_features_handles_uniform_uneven_and_empty_batches(
        self,
    ) -> None:
        # 4 ranks on 2 nodes of 2: (local_rank, node) source order is [0, 2, 1, 3].
        # Uniform batch B=1, 2 features -> 2D static row permute path.
        lengths = torch.tensor([1, 0, 2, 1, 0, 1, 1, 2], dtype=torch.int64)
        values = torch.tensor([10, 20, 21, 30, 40, 50, 60, 61], dtype=torch.int64)
        weights = values.float() * 0.5
        bags_uniform = torch.tensor([1, 1, 1, 1], dtype=torch.int64)
        out_len, out_val, out_w = torch.ops.recir.pooled_sources_to_features(
            lengths,
            values,
            bags_uniform,
            bags_uniform,
            2,
            2,
            weights,
        )
        # Feature 0 from sources [0, 2, 1, 3], then Feature 1 from [0, 2, 1, 3].
        torch.testing.assert_close(
            out_len, torch.tensor([1, 0, 2, 1, 0, 1, 1, 2], dtype=torch.int64)
        )
        torch.testing.assert_close(
            out_val,
            torch.tensor([10, 20, 21, 50, 40, 30, 60, 61], dtype=torch.int64),
        )
        assert out_w is not None
        torch.testing.assert_close(out_w, out_val.float() * 0.5)

        # Uneven batch [2, 1], 2 features, 1 node -> per-bag 1D permute path.
        uneven_len = torch.tensor([1, 0, 2, 1, 1, 0], dtype=torch.int64)
        uneven_val = torch.tensor([10, 20, 21, 30, 40], dtype=torch.int64)
        bags_uneven = torch.tensor([2, 1], dtype=torch.int64)
        u_len, u_val, u_w = torch.ops.recir.pooled_sources_to_features(
            uneven_len,
            uneven_val,
            bags_uneven,
            bags_uneven,
            2,
            2,
        )
        torch.testing.assert_close(
            u_len, torch.tensor([1, 0, 1, 2, 1, 0], dtype=torch.int64)
        )
        torch.testing.assert_close(
            u_val, torch.tensor([10, 40, 20, 21, 30], dtype=torch.int64)
        )
        self.assertIsNone(u_w)

        # Empty non-owner ranks return empty tensors without error.
        bags_empty = torch.zeros(4, dtype=torch.int64)
        e_len, e_val, e_w = torch.ops.recir.pooled_sources_to_features(
            torch.empty(0, dtype=torch.int64),
            torch.empty(0, dtype=torch.int64),
            bags_empty,
            bags_empty,
            2,
            2,
            torch.empty(0, dtype=torch.float32),
        )
        self.assertEqual((e_len.numel(), e_val.numel()), (0, 0))
        assert e_w is not None
        self.assertEqual(e_w.numel(), 0)

    def test_pooled_permutation_rejects_invalid_local_size(self) -> None:
        zeros = torch.zeros(4, dtype=torch.int64)
        for bad_local_size in (0, -1, 3):
            with self.assertRaisesRegex(ValueError, "local_size"):
                torch.ops.recir.pooled_sources_to_features(
                    torch.empty(0, dtype=torch.int64),
                    torch.empty(0, dtype=torch.int64),
                    zeros,
                    zeros,
                    2,
                    bad_local_size,
                )

    def test_pooled_sources_to_features_uniform_2d_multi_bag_stride(self) -> None:
        # 2 sources (1 node of 2), 2 features, B=2 bags/source (stride=2 > 1).
        # Source 0: f0=[1, 0], f1=[0, 2]; Source 1: f0=[2, 1], f1=[1, 0].
        lengths = torch.tensor([1, 0, 0, 2, 2, 1, 1, 0], dtype=torch.int64)
        values = torch.tensor([10, 20, 21, 30, 31, 40, 50], dtype=torch.int64)
        bags = torch.tensor([2, 2], dtype=torch.int64)
        out_len, out_val, out_w = torch.ops.recir.pooled_sources_to_features(
            lengths, values, bags, bags, 2, 2
        )
        # Feature 0: s0=[1, 0], s1=[2, 1]; Feature 1: s0=[0, 2], s1=[1, 0].
        torch.testing.assert_close(
            out_len, torch.tensor([1, 0, 2, 1, 0, 2, 1, 0], dtype=torch.int64)
        )
        torch.testing.assert_close(
            out_val,
            torch.tensor([10, 30, 31, 40, 20, 21, 50], dtype=torch.int64),
        )
        self.assertIsNone(out_w)

    def _transform(
        self,
        world_size: int,
        *,
        rank: int = 0,
        model: _TwoTableModel | None = None,
        num_embeddings_map: dict[str, int] | None = None,
        use_index_dedup: bool = False,
        process_group: ProcessGroup | None = None,
        learning_rate_tensor: torch.Tensor | None = None,
        meta_optimizer_state: bool = False,
        optimizer_state_value: float | None = None,
        embedding_plan: EmbeddingShardingPlan | None = None,
    ) -> tuple[TBESparseEmbeddingTransform, _TwoTableModel, fx.GraphModule]:
        if model is None:
            model = _TwoTableModel()
        gm = _embedding_graph(model)
        optimizers: tuple[torch.optim.Optimizer, ...] = ()
        if learning_rate_tensor is not None:
            optimizers = (
                _TestRowWiseAdagrad(
                    list(model.parameters()),
                    learning_rate_tensor,
                ),
            )
        if meta_optimizer_state:
            if not optimizers:
                raise ValueError("Meta optimizer state requires an optimizer.")
            optimizer = optimizers[0]
            for parameter in model.parameters():
                optimizer.state[parameter]["sum"] = torch.empty(
                    (parameter.shape[0], 1),
                    dtype=torch.float32,
                    device="meta",
                )
        if optimizer_state_value is not None:
            if not optimizers:
                raise ValueError("Optimizer state requires an optimizer.")
            optimizer = optimizers[0]
            for parameter in model.parameters():
                optimizer.state[parameter]["sum"] = torch.full(
                    (parameter.shape[0], 1),
                    optimizer_state_value,
                    dtype=torch.float32,
                    device=parameter.device,
                )
        transform = TBESparseEmbeddingTransform(
            {"table_0.weight", "table_1.weight"},
            _mock_mesh(world_size, rank),
            model,
            process_group=process_group,
            embedding_plan=embedding_plan,
            num_embeddings_map=num_embeddings_map
            or {
                "table_0.weight": 8 * world_size,
                "table_1.weight": 6 * world_size,
            },
            stochastic_rounding=False,
            segments_per_feature=4,
            use_index_dedup=use_index_dedup,
        )
        transform.prepare_after_shard(model, optimizers)
        called: OrderedDict[str, tuple[nn.Module, tuple[Any, ...], dict[str, Any]]] = (
            OrderedDict({"": (model, (torch.tensor([1]), torch.tensor([2])), {})})
        )
        transform.select_forward_root_fqns(called)
        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            transform.transform_graph(gm, called)
        return transform, model, gm

    def test_table_wise_rejects_unpooled_lookup(self) -> None:
        plan = EmbeddingShardingPlan(
            sharding_map={
                "table_0.weight": EmbeddingShardingType.TABLE_WISE,
                "table_1.weight": EmbeddingShardingType.TABLE_WISE,
            },
            table_wise_rank_map={
                "table_0.weight": 0,
                "table_1.weight": 0,
            },
        )

        with self.assertRaisesRegex(NotImplementedError, "pooled EBC"):
            self._transform(world_size=1, embedding_plan=plan)

    def test_plan_must_classify_each_embedding_weight(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not classify"):
            TBESparseEmbeddingTransform(
                {"table.weight"},
                _mock_mesh(1),
                embedding_plan=EmbeddingShardingPlan(),
            )

    def test_embedding_plan_supplies_storage_location(self) -> None:
        plan = EmbeddingShardingPlan(
            sharding_map={
                "table_0.weight": EmbeddingShardingType.ROW_WISE,
                "table_1.weight": EmbeddingShardingType.ROW_WISE,
            },
            location_map={"table_0.weight": "UVM"},
        )

        with self.assertRaisesRegex(ValueError, "CPU TBE only supports host storage"):
            self._transform(world_size=1, embedding_plan=plan)

    def test_table_row_wise_rejects_unpooled_lookup(self) -> None:
        plan = EmbeddingShardingPlan(
            sharding_map={
                "table_0.weight": EmbeddingShardingType.TABLE_ROW_WISE,
                "table_1.weight": EmbeddingShardingType.TABLE_ROW_WISE,
            },
            table_row_wise_group_map={"table_0.weight": 0, "table_1.weight": 0},
            table_row_wise_group_size=2,
        )
        with self.assertRaisesRegex(NotImplementedError, "pooled EBC"):
            self._transform(
                world_size=4,
                embedding_plan=plan,
                num_embeddings_map={"table_0.weight": 16, "table_1.weight": 12},
            )

    def test_requires_each_table_global_row_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "needs its global row count"):
            TBESparseEmbeddingTransform(
                {"table_0.weight", "table_1.weight"},
                _mock_mesh(2),
                num_embeddings_map={"table_0.weight": 16},
            ).prepare_after_shard(_TwoTableModel(), ())

    def test_row_wise_empty_local_shard_holds_no_trainable_rows(self) -> None:
        # TorchRec places 1 row on 2 ranks as 1,0; rank 1 owns no rows.
        transform, model, _gm = self._transform(
            world_size=2,
            rank=1,
            model=_TwoTableModel(rows_0=0),
            num_embeddings_map={
                "table_0.weight": 1,
                "table_1.weight": 12,
            },
            learning_rate_tensor=torch.tensor(0.1, dtype=torch.float32),
        )

        self.assertEqual(model.table_0.weight.shape, torch.Size((0, 4)))
        optimizer = transform._optimizers[0]
        optimizer_parameters = optimizer.param_groups[0]["params"]
        self.assertFalse(any(p is model.table_0.weight for p in optimizer_parameters))
        self.assertNotIn(model.table_0.weight, optimizer.state)
        self.assertTrue(any(p is model.table_1.weight for p in optimizer_parameters))
        self.assertEqual(optimizer.state[model.table_1.weight]["sum"].shape[0], 6)

    def _pooled_transform(
        self,
        world_size: int,
        *,
        table_wise: bool = False,
        rank: int = 0,
    ) -> tuple[
        TBESparseEmbeddingTransform,
        fx.GraphModule,
        tuple[torch.Tensor, ...],
        torch.Tensor,
        torch.Tensor,
    ]:
        ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name="table_0",
                    embedding_dim=4,
                    num_embeddings=8 if table_wise else 8 // world_size,
                    feature_names=["feature_0"],
                    pooling=PoolingType.SUM,
                ),
                EmbeddingBagConfig(
                    name="table_1",
                    embedding_dim=4,
                    num_embeddings=6 if table_wise else 6 // world_size,
                    feature_names=["feature_1"],
                    pooling=PoolingType.MEAN,
                ),
            ],
            device=torch.device("cpu"),
        )
        patch_ebc_for_tracing(ebc)
        if table_wise and rank != 0:
            # Rank 0 owns both tables.
            for embedding_bag in ebc.embedding_bags.values():
                table = cast(nn.EmbeddingBag, embedding_bag)
                table.weight = nn.Parameter(table.weight[:0])
        parameter_items = tuple(ebc.named_parameters())
        parameter_fqns = tuple(name for name, _ in parameter_items)
        parameters = tuple(parameter for _, parameter in parameter_items)
        embedding_plan = (
            EmbeddingShardingPlan(
                sharding_map={
                    fqn: EmbeddingShardingType.TABLE_WISE for fqn in parameter_fqns
                },
                table_wise_rank_map=dict.fromkeys(parameter_fqns, 0),
            )
            if table_wise
            else None
        )
        values = torch.tensor([1, 2], dtype=torch.int64)
        lengths = torch.tensor([1, 0, 0, 1], dtype=torch.int64)

        def forward(
            weight_0: torch.Tensor,
            weight_1: torch.Tensor,
            input_values: torch.Tensor,
            input_lengths: torch.Tensor,
        ) -> torch.Tensor:
            features = KeyedJaggedTensor(
                keys=["feature_0", "feature_1"],
                values=input_values,
                lengths=input_lengths,
            )
            return torch.func.functional_call(
                ebc,
                dict(zip(parameter_fqns, (weight_0, weight_1))),
                (features,),
            ).values()

        gm = make_fx(
            forward,
            tracing_mode="fake",
            _allow_non_fake_inputs=True,
        )(*parameters, values, lengths)
        transform = TBESparseEmbeddingTransform(
            set(parameter_fqns),
            _mock_mesh(world_size, rank),
            ebc,
            embedding_plan=embedding_plan,
            num_embeddings_map={
                parameter_fqns[0]: 8,
                parameter_fqns[1]: 6,
            },
            stochastic_rounding=False,
        )
        transform.prepare_after_shard(ebc, ())
        called: OrderedDict[str, tuple[nn.Module, tuple[Any, ...], dict[str, Any]]] = (
            OrderedDict({"": (ebc, (), {})})
        )
        transform.select_forward_root_fqns(called)
        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            transform.transform_graph(gm, called)
        return transform, gm, parameters, values, lengths

    def test_inner_transform_reuses_optimizer_learning_rate_tensor(self) -> None:
        learning_rate = torch.tensor(0.1, dtype=torch.float32, device="cpu")

        _transform, _model, gm = self._transform(
            world_size=1,
            learning_rate_tensor=learning_rate,
        )

        group = gm.get_submodule("_recir_tbe_group_0")
        self.assertIs(group.get_buffer("_recir_learning_rate"), learning_rate)

    def test_inner_transform_initializes_meta_optimizer_state(self) -> None:
        _transform, _model, gm = self._transform(
            world_size=1,
            learning_rate_tensor=torch.tensor(0.1, dtype=torch.float32),
            meta_optimizer_state=True,
        )

        group: Any = gm.get_submodule("_recir_tbe_group_0")
        optimizer_states = group.split_optimizer_states()
        self.assertEqual(len(optimizer_states), 2)
        for table_states in optimizer_states:
            self.assertEqual(len(table_states), 1)
            torch.testing.assert_close(
                table_states[0],
                torch.zeros_like(table_states[0]),
            )

    def test_inner_transform_preserves_materialized_optimizer_state(self) -> None:
        transform, model, gm = self._transform(
            world_size=1,
            learning_rate_tensor=torch.tensor(0.1, dtype=torch.float32),
            optimizer_state_value=2.5,
        )

        group: Any = gm.get_submodule("_recir_tbe_group_0")
        for table_states in group.split_optimizer_states():
            self.assertEqual(len(table_states), 1)
            torch.testing.assert_close(
                table_states[0],
                torch.full_like(table_states[0], 2.5),
            )

        optimizer = transform._optimizers[0]
        parameters = (model.table_0.weight, model.table_1.weight)
        for parameter, table_states in zip(parameters, group.split_optimizer_states()):
            self.assertTrue(
                any(
                    parameter is optimizer_parameter
                    for optimizer_parameter in optimizer.param_groups[0]["params"]
                )
            )
            checkpoint_state = optimizer.state[parameter]["sum"]
            checkpoint_state.fill_(4.0)
            torch.testing.assert_close(
                table_states[0],
                torch.full_like(table_states[0], 4.0),
            )
        serialized = optimizer.state_dict()
        self.assertEqual(len(serialized["state"]), 2)
        self.assertEqual(len(serialized["param_groups"][0]["params"]), 2)

    def test_transform_inputs_materializes_kjt_offsets(self) -> None:
        transform = TBESparseEmbeddingTransform(set(), _mock_mesh(1))
        features = KeyedJaggedTensor(
            keys=["feature"],
            values=torch.tensor([1, 2], dtype=torch.int64),
            lengths=torch.tensor([1, 1], dtype=torch.int64),
            stride=2,
        )

        args, kwargs = transform.transform_inputs((features,), {})

        self.assertIs(args[0], features)
        self.assertEqual(kwargs, {})
        torch.testing.assert_close(
            features.offsets(), torch.tensor([0, 1, 2], dtype=torch.int64)
        )

    def test_dedup_hash_metadata_covers_shared_table_features(self) -> None:
        transform = TBESparseEmbeddingTransform(
            {"table_0.weight", "table_1.weight"},
            _mock_mesh(2),
            num_embeddings_map={"table_0.weight": 16, "table_1.weight": 12},
        )
        node = fx.Graph().placeholder("feature")
        sites = (
            _LookupSite(node, node, "table_0.weight"),
            _LookupSite(node, node, "table_0.weight"),
            _LookupSite(node, node, "table_1.weight"),
        )

        self.assertEqual(
            transform._dedup_hash_size_cumsum(sites),
            (0, 0, 16, 28),
        )
        self.assertEqual(
            transform._dedup_hash_size_offset(sites),
            (0, 2, 2, 3),
        )

    def test_inner_transform_groups_local_lookups(self) -> None:
        _transform, model, gm = self._transform(world_size=1)

        embedding_nodes = [
            node
            for node in gm.graph.nodes
            if node.op == "call_function"
            and node.target == torch.ops.aten.embedding.default
        ]
        grouped_calls = [node for node in gm.graph.nodes if node.op == "call_module"]
        self.assertEqual(embedding_nodes, [])
        self.assertEqual(len(grouped_calls), 1)
        indices_0 = torch.tensor([1, 3], dtype=torch.int64)
        indices_1 = torch.tensor([0, 2, 5], dtype=torch.int64)
        actual_0, actual_1 = gm(
            model.table_0.weight,
            model.table_1.weight,
            indices_0,
            indices_1,
        )
        torch.testing.assert_close(actual_0, model.table_0.weight[indices_0])
        torch.testing.assert_close(actual_1, model.table_1.weight[indices_1])

        weight_0_before = model.table_0.weight.detach().clone()
        weight_1_before = model.table_1.weight.detach().clone()
        (actual_0.sum() + actual_1.sum()).backward()
        self.assertFalse(torch.equal(model.table_0.weight, weight_0_before))
        self.assertFalse(torch.equal(model.table_1.weight, weight_1_before))

    def test_pooled_transform_accepts_keyword_embedding_bag_arguments(self) -> None:
        model = _OneTableBagModel()
        gm = _keyword_embedding_bag_graph(model)
        transform = TBESparseEmbeddingTransform(
            {"table.weight"},
            _mock_mesh(1),
            model,
            stochastic_rounding=False,
            segments_per_feature=4,
        )
        transform.prepare_after_shard(model, ())
        called: OrderedDict[str, tuple[nn.Module, tuple[Any, ...], dict[str, Any]]] = (
            OrderedDict({"": (model, (), {})})
        )
        transform.select_forward_root_fqns(called)

        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            transform.transform_graph(gm, called)

        indices = torch.tensor([1, 3], dtype=torch.int64)
        offsets = torch.tensor([0, 1, 2], dtype=torch.int64)
        actual = gm(model.table.weight, indices, offsets)
        expected = torch.nn.functional.embedding_bag(
            indices,
            model.table.weight,
            offsets,
            mode="sum",
            include_last_offset=True,
        )
        torch.testing.assert_close(actual, expected)

    def test_unpooled_transform_accepts_changed_feature_lengths(self) -> None:
        _transform, model, gm = self._transform(world_size=1)

        indices_0 = torch.tensor([1, 1, 3, 4, 2], dtype=torch.int64)
        indices_1 = torch.tensor([5], dtype=torch.int64)
        actual_0, actual_1 = gm(
            model.table_0.weight,
            model.table_1.weight,
            indices_0,
            indices_1,
        )

        torch.testing.assert_close(actual_0, model.table_0.weight[indices_0])
        torch.testing.assert_close(actual_1, model.table_1.weight[indices_1])

    def test_patched_ebc_preserves_mixed_dims_and_empty_feature_after_tbe_rewrite(
        self,
    ) -> None:
        ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name="table_0",
                    embedding_dim=4,
                    num_embeddings=8,
                    feature_names=["feature_0"],
                    pooling=PoolingType.SUM,
                ),
                EmbeddingBagConfig(
                    name="table_1",
                    embedding_dim=8,
                    num_embeddings=6,
                    feature_names=["feature_1"],
                    pooling=PoolingType.MEAN,
                ),
            ],
            device=torch.device("cpu"),
        )
        patch_ebc_for_tracing(ebc)
        parameter_items = tuple(ebc.named_parameters())
        parameter_fqns = tuple(name for name, _ in parameter_items)
        parameters = tuple(parameter for _, parameter in parameter_items)
        values = torch.tensor([4, 5, 1, 3, 2, 0, 2], dtype=torch.int64)
        lengths = torch.tensor([1, 0, 1, 2, 0, 1, 0, 1, 1], dtype=torch.int64)

        def forward(
            weight_0: torch.Tensor,
            weight_1: torch.Tensor,
            input_values: torch.Tensor,
            input_lengths: torch.Tensor,
        ) -> torch.Tensor:
            features = KeyedJaggedTensor(
                keys=["unused", "feature_0", "feature_1"],
                values=input_values,
                lengths=input_lengths,
            )
            pooled = torch.func.functional_call(
                ebc,
                dict(zip(parameter_fqns, (weight_0, weight_1))),
                (features.permute([1, 2]),),
            ).values()
            dense = input_lengths.view(3, -1)[0].to(weight_0.dtype).unsqueeze(1)
            return torch.cat((pooled, dense), dim=1)

        weight_0, weight_1 = parameters
        expected = forward(weight_0, weight_1, values, lengths)
        fake_mode, fake_parameters, fake_inputs = _dynamic_fake_inputs(
            "pooled_tbe_input", parameters, (values, lengths)
        )
        with fake_mode:
            gm = make_fx(
                forward,
                tracing_mode="fake",
                _allow_non_fake_inputs=False,
            )(*fake_parameters, *fake_inputs)
        transform = TBESparseEmbeddingTransform(
            set(parameter_fqns),
            _mock_mesh(1),
            ebc,
            num_embeddings_map={
                fqn: 8 if index == 0 else 6 for index, fqn in enumerate(parameter_fqns)
            },
            stochastic_rounding=False,
        )
        transform.prepare_after_shard(ebc, ())
        called: OrderedDict[str, tuple[nn.Module, tuple[Any, ...], dict[str, Any]]] = (
            OrderedDict({"": (ebc, (), {})})
        )
        transform.select_forward_root_fqns(called)

        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            transform.transform_graph(gm, called)
            with fake_mode:
                transformed = make_fx(
                    gm,
                    tracing_mode="fake",
                    _allow_non_fake_inputs=False,
                )(*fake_parameters, *fake_inputs)
        placeholders = [
            node for node in transformed.graph.nodes if node.op == "placeholder"
        ]
        for placeholder in placeholders[:2]:
            placeholder.meta["is_batch_input"] = False
        for placeholder in placeholders[2:]:
            placeholder.meta["is_batch_input"] = True
            placeholder.meta["batch_dim"] = 0
        lowered = partial_lower(
            transformed,
            node_predicate=lambda node: node.op == "call_function",
            subgraph_predicate=lambda _nodes: True,
        )
        transformed_targets = {
            node.target
            for node in transformed.graph.nodes
            if node.op == "call_function"
        }
        self.assertNotIn(
            torch.ops.recir_torchrec.kjt_split_per_feature_with_offsets.default,
            transformed_targets,
        )
        self.assertIn(
            torch.ops.recir.permute_2d_sparse_data.default,
            transformed_targets,
        )
        self.assertIn(
            torch.ops.recir.select_kjt_keys.default,
            transformed_targets,
        )
        self.assertNotIn(
            torch.ops.fbgemm.permute_2D_sparse_data.default,
            transformed_targets,
        )
        actual = lowered(weight_0, weight_1, values, lengths)

        torch.testing.assert_close(actual, expected)

        resized_values = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        resized_lengths = torch.tensor([0, 0, 0, 0, 2, 2], dtype=torch.int64)
        torch.testing.assert_close(
            lowered(weight_0, weight_1, resized_values, resized_lengths),
            forward(weight_0, weight_1, resized_values, resized_lengths),
        )

        empty_values = torch.empty(0, dtype=torch.int64)
        empty_lengths = torch.zeros(6, dtype=torch.int64)
        torch.testing.assert_close(
            lowered(weight_0, weight_1, empty_values, empty_lengths),
            forward(weight_0, weight_1, empty_values, empty_lengths),
        )

    def test_pooled_outer_transform_builds_pipeline_stages(self) -> None:
        transform, gm, parameters, values, lengths = self._pooled_transform(
            world_size=2
        )

        def train_step(
            weight_0: torch.Tensor,
            weight_1: torch.Tensor,
            input_values: torch.Tensor,
            input_lengths: torch.Tensor,
        ) -> torch.Tensor:
            output = gm(weight_0, weight_1, input_values, input_lengths)
            output.sum().backward()
            return output.detach()

        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            joint = make_fx(
                train_step,
                tracing_mode="fake",
                _allow_non_fake_inputs=True,
            )(*parameters, values, lengths)
        transform.finalize_compiled_graph(joint)
        self.assertEqual(
            joint.graph.find_nodes(
                op="call_function", target=torch.ops.higher_order.cond
            ),
            [],
        )

        sdd = build_pipeline(joint, sdd_pipeline_config())
        self.assertIsInstance(sdd, PipelinedGraphModule)
        self.assertEqual(len(sdd.stage_graph_modules()), 3)

        semi_sync = build_pipeline(
            joint,
            semi_sync_pipeline_config(start_batch=0),
        )
        self.assertIsInstance(semi_sync, PipelinedGraphModule)
        stages = semi_sync.stage_graph_modules()
        self.assertEqual(len(stages), 4)
        stage_targets = [
            [node.target for node in stage.graph.nodes] for stage in stages
        ]
        all_to_all = torch.ops._c10d_functional.all_to_all_single.default
        self.assertIn(all_to_all, stage_targets[0])
        self.assertIn(all_to_all, stage_targets[1])
        self.assertIn(torch.ops.recir.tbe_forward.default, stage_targets[2])
        self.assertIn(torch.ops.recir.tbe_backward_update.default, stage_targets[3])

    def test_table_wise_pooled_transform_uses_native_pooling_and_pipeline(
        self,
    ) -> None:
        transform, gm, parameters, values, lengths = self._pooled_transform(
            world_size=2,
            table_wise=True,
        )
        local_groups = [
            module for module in gm.modules() if isinstance(module, LocalTBEGroup)
        ]
        self.assertCountEqual(
            [group.pooling_mode for group in local_groups],
            ["sum", "mean"],
        )

        def train_step(
            weight_0: torch.Tensor,
            weight_1: torch.Tensor,
            input_values: torch.Tensor,
            input_lengths: torch.Tensor,
        ) -> torch.Tensor:
            output = gm(weight_0, weight_1, input_values, input_lengths)
            output.sum().backward()
            return output.detach()

        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            joint = make_fx(
                train_step,
                tracing_mode="fake",
                _allow_non_fake_inputs=True,
            )(*parameters, values, lengths)
        transform.finalize_compiled_graph(joint)

        sdd = build_pipeline(joint, sdd_pipeline_config())
        self.assertIsInstance(sdd, PipelinedGraphModule)
        self.assertEqual(len(sdd.stage_graph_modules()), 3)
        semi_sync = build_pipeline(
            joint,
            semi_sync_pipeline_config(start_batch=0),
        )
        self.assertIsInstance(semi_sync, PipelinedGraphModule)
        stages = semi_sync.stage_graph_modules()
        self.assertEqual(len(stages), 4)
        stage_targets = [
            [node.target for node in stage.graph.nodes] for stage in stages
        ]
        self.assertIn(
            torch.ops._c10d_functional.all_to_all_single.default,
            stage_targets[0],
        )
        self.assertIn(
            torch.ops._c10d_functional.all_to_all_single.default,
            stage_targets[1],
        )
        self.assertIn(torch.ops.recir.tbe_forward.default, stage_targets[2])
        self.assertIn(torch.ops.recir.tbe_backward_update.default, stage_targets[3])

    def _transform_bag_model(
        self, model: nn.Module, inputs: tuple[torch.Tensor, ...]
    ) -> tuple[fx.GraphModule, tuple[torch.Tensor, ...]]:
        """Trace ``model`` on ``inputs`` and apply the TBE transform on one rank;
        return the graph and the parameters it takes before ``inputs``."""
        patch_ebc_for_tracing(model)
        fqns = tuple(name for name, _ in model.named_parameters())
        weights = tuple(parameter for _, parameter in model.named_parameters())

        def forward(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return torch.func.functional_call(
                model, dict(zip(fqns, args[: len(fqns)])), args[len(fqns) :]
            )

        gm = make_fx(forward, tracing_mode="symbolic")(*weights, *inputs)
        _apply_tbe_transform(model, gm, set(fqns))
        return gm, weights

    def test_fp16_lookup_read_directly_is_cast_back_to_fp16(self) -> None:
        model = _BagConsumersModel().to(torch.float16)
        reference = deepcopy(model).float()
        inputs = (torch.tensor([1, 2, 3]), torch.tensor([0, 2, 3]))

        gm, weights = self._transform_bag_model(model, inputs)

        doubled, converted = gm(*weights, *inputs)
        expected_doubled, expected_converted = reference(*inputs)
        self.assertEqual(doubled.dtype, torch.float16)
        torch.testing.assert_close(
            doubled.float(), expected_doubled, atol=2e-3, rtol=2e-3
        )
        torch.testing.assert_close(converted, expected_converted, atol=1e-5, rtol=1e-5)

    def test_table_of_two_features_of_one_kjt_trains_as_one_table(self) -> None:
        torch.manual_seed(0)
        model = _SharedTableBagModel(two_features=True)
        reference = deepcopy(model)
        # Row 3 appears in both features; training must accumulate gradients
        # from both features into the same table weights.
        inputs = (
            torch.tensor([1, 2, 3]),
            torch.tensor([2, 1]),
            torch.tensor([3, 4, 5]),
            torch.tensor([3, 0]),
        )
        gm, weights = self._transform_bag_model(model, inputs)

        output = gm(*weights, *inputs)[0]
        output.sum().backward()
        ref_output = reference(*inputs)[0]
        ref_output.sum().backward()
        ref_weight = reference.get_parameter("ebc.embedding_bags.table.weight")
        assert ref_weight.grad is not None
        row_sq = (ref_weight.grad**2).mean(dim=1, keepdim=True)
        expected_weight = ref_weight.detach() - 0.1 * ref_weight.grad / (
            row_sq.sqrt() + 1.0e-8
        )

        torch.testing.assert_close(output.detach(), ref_output.detach())
        torch.testing.assert_close(
            model.get_parameter("ebc.embedding_bags.table.weight").detach(),
            expected_weight,
            atol=1e-5,
            rtol=1e-5,
        )
        # Single pooled group covers the EBC output directly: no output slice/cat.
        self.assertEqual(
            [
                node
                for node in gm.graph.find_nodes(
                    op="call_function", target=torch.ops.aten.cat.default
                )
                if len(node.args) >= 2 and node.args[1] in (1, -1)
            ],
            [],
        )
        self.assertEqual(
            gm.graph.find_nodes(op="call_function", target=torch.ops.aten.slice.Tensor),
            [],
        )

    def test_pooled_cat_collapse_preserves_dense_3d_and_strided_cats(self) -> None:
        class _ModelWithDenseCats(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.ebc = EmbeddingBagCollection(
                    tables=[
                        EmbeddingBagConfig(
                            name="t0",
                            embedding_dim=4,
                            num_embeddings=8,
                            feature_names=["f0", "f1"],
                            pooling=PoolingType.SUM,
                        )
                    ],
                    device=torch.device("cpu"),
                )

            def forward(
                self,
                values: torch.Tensor,
                lengths: torch.Tensor,
                x3d: torch.Tensor,
                x2d: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                pooled = self.ebc(
                    KeyedJaggedTensor(keys=["f0", "f1"], values=values, lengths=lengths)
                ).values()
                # 3D dim=-1 cat on dim-1 slices, and strided dim-1 slices.
                cat_3d = torch.cat((x3d[:, 0:2], x3d[:, 2:4]), dim=-1)
                cat_strided = torch.cat((x2d[:, 0:4:2], x2d[:, 4:8:2]), dim=1)
                return pooled, cat_3d, cat_strided

        torch.manual_seed(0)
        model = _ModelWithDenseCats()
        inputs = (
            torch.tensor([1, 2, 3, 4], dtype=torch.int64),
            torch.tensor([1, 1, 1, 1], dtype=torch.int64),
            torch.randn(2, 4, 3),
            torch.randn(2, 8),
        )
        expected = model(*inputs)
        gm, weights = self._transform_bag_model(model, inputs)
        actual = gm(*weights, *inputs)
        for act, exp in zip(actual, expected, strict=True):
            self.assertEqual(act.shape, exp.shape)
            torch.testing.assert_close(act, exp)

    def test_ebc_called_on_two_kjts_is_refused(self) -> None:
        # Each call's group would train its own copy of the table.
        model = _SharedTableBagModel(two_features=False)
        inputs = (
            torch.tensor([1, 2, 3]),
            torch.tensor([2, 1]),
            torch.tensor([4, 5, 6]),
            torch.tensor([1, 1, 1]),
        )
        with self.assertRaisesRegex(NotImplementedError, "need separate TBE groups"):
            self._transform_bag_model(model, inputs)

    def test_bare_pooled_lookups_with_shared_or_own_offsets(self) -> None:
        for shared_offsets in (True, False):
            with self.subTest(shared_offsets=shared_offsets):
                self._check_bare_pooled_lookups(shared_offsets)

    def test_transform_drops_each_shard_once_its_group_holds_the_rows(self) -> None:
        """Replacing a table shard with a view of TBE storage must release the
        original shard immediately so setup memory does not double."""
        ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name="table",
                    embedding_dim=4,
                    num_embeddings=8,
                    feature_names=["feature"],
                    pooling=PoolingType.SUM,
                )
            ],
            device=torch.device("cpu"),
        )
        patch_ebc_for_tracing(ebc)
        ((fqn, shard),) = ebc.named_parameters()
        dropped = weakref.ref(shard)

        def forward(*inputs: torch.Tensor) -> torch.Tensor:
            features = KeyedJaggedTensor(
                keys=["feature"], values=inputs[1], lengths=inputs[2]
            )
            return torch.func.functional_call(
                ebc, {fqn: inputs[0]}, (features,)
            ).values()

        gm = make_fx(forward, tracing_mode="fake", _allow_non_fake_inputs=True)(
            shard, torch.tensor([1, 2]), torch.tensor([1, 1])
        )
        del shard
        _apply_tbe_transform(ebc, gm, {fqn}, num_embeddings_map={fqn: 8})
        gc.collect()

        self.assertIsNone(dropped())

    def _check_bare_pooled_lookups(self, shared_offsets: bool) -> None:
        model = _TwoTableModel()
        gm = _two_bag_graph(model, shared_offsets)

        _apply_tbe_transform(
            model,
            gm,
            {"table_0.weight", "table_1.weight"},
            num_embeddings_map={"table_0.weight": 8, "table_1.weight": 6},
        )

        indices = (torch.tensor([1, 3, 7]), torch.tensor([0, 5, 2]))
        offsets = (torch.tensor([0, 2, 3]), torch.tensor([0, 1, 3]))
        actual = gm(
            model.table_0.weight,
            model.table_1.weight,
            indices[0],
            offsets[0],
            indices[1],
            offsets[0] if shared_offsets else offsets[1],
        )
        for output, table, table_indices, table_offsets in zip(
            actual,
            (model.table_0.weight, model.table_1.weight),
            indices,
            (offsets[0], offsets[0] if shared_offsets else offsets[1]),
        ):
            torch.testing.assert_close(
                output,
                torch.nn.functional.embedding_bag(
                    table_indices,
                    table,
                    table_offsets,
                    mode="sum",
                    include_last_offset=True,
                ),
            )

    def test_inner_transform_accepts_short_final_shard(self) -> None:
        local_model = _TwoTableModel(rows_0=7)
        _transform, model, gm = self._transform(
            world_size=2,
            rank=1,
            model=local_model,
            num_embeddings_map={
                "table_0.weight": 15,
                "table_1.weight": 12,
            },
        )
        indices_0 = torch.tensor([0, 6], dtype=torch.int64)
        indices_1 = torch.tensor([0, 5], dtype=torch.int64)

        actual_0, actual_1 = gm(
            model.table_0.weight,
            model.table_1.weight,
            indices_0,
            indices_1,
        )

        torch.testing.assert_close(actual_0, model.table_0.weight[indices_0])
        torch.testing.assert_close(actual_1, model.table_1.weight[indices_1])

    def test_inner_transform_rejects_non_chunk_shard(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "expected_local_rows=7"):
            self._transform(
                world_size=2,
                rank=1,
                model=_TwoTableModel(rows_0=6),
                num_embeddings_map={
                    "table_0.weight": 15,
                    "table_1.weight": 12,
                },
            )

    def test_outer_transform_keeps_collectives_and_fused_tbe(self) -> None:
        process_group = MagicMock(spec=ProcessGroup)
        process_group.size.return_value = 2
        process_group.group_name = "separate_tbe_test_group"
        transform, model, gm = self._transform(
            world_size=2,
            num_embeddings_map={
                "table_0.weight": 15,
                "table_1.weight": 11,
            },
            process_group=process_group,
        )

        def train_step(
            indices_0: torch.Tensor,
            indices_1: torch.Tensor,
        ) -> torch.Tensor:
            output_0, output_1 = gm(
                model.table_0.weight,
                model.table_1.weight,
                indices_0,
                indices_1,
            )
            output = output_0.sum() + output_1.sum()
            output.backward()
            return output.detach()

        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            joint = make_fx(
                train_step,
                tracing_mode="fake",
                _allow_non_fake_inputs=True,
            )(
                torch.tensor([1, 3], dtype=torch.int64),
                torch.tensor([0, 2, 5], dtype=torch.int64),
            )
        transform.finalize_compiled_graph(joint)
        targets = [str(node.target) for node in joint.graph.nodes]
        forward_nodes = [
            node
            for node in joint.graph.nodes
            if node.target == torch.ops.recir.tbe_forward.default
        ]
        self.assertEqual(len(forward_nodes), 1)
        offsets = forward_nodes[0].args[6]
        if not isinstance(offsets, fx.Node):
            raise AssertionError(f"Expected FX offsets node, got {type(offsets)}.")
        # 2 features * 2 ranks * received_segments(4, 2) + 1 = 9
        self.assertEqual(offsets.meta["val"].shape, (9,))
        self.assertEqual(
            sum("recir.tbe_backward_update" in target for target in targets),
            1,
        )
        all_to_all_nodes = [
            node
            for node in joint.graph.nodes
            if node.target == torch.ops._c10d_functional.all_to_all_single.default
        ]
        self.assertEqual(len(all_to_all_nodes), 4)
        self.assertTrue(
            all(node.args[3] == process_group.group_name for node in all_to_all_nodes)
        )

        steady = build_pipeline(joint, embedding_steady_state_pipeline_config())
        self.assertIsInstance(steady, SteadyStateGraphModule)
        crossing_collectives = [
            (node, user)
            for node in all_to_all_nodes
            for user in node.users
            if user.target == torch.ops._c10d_functional.wait_tensor.default
            and steady._node_stages[node] == 0
            and steady._node_stages[user] == 1
        ]
        self.assertEqual(len(crossing_collectives), 1)
        pending_indices, _ = crossing_collectives[0]
        bucketized_indices = pending_indices.args[0]
        if not isinstance(bucketized_indices, fx.Node):
            raise AssertionError(
                f"Expected FX collective input, got {type(bucketized_indices)}."
            )
        self.assertIn(pending_indices, steady._live_after[0])
        self.assertIn(bucketized_indices, steady._live_after[0])
        self.assertEqual(steady._node_stages[forward_nodes[0]], 1)

        pipeline = build_pipeline(joint, sdd_pipeline_config())
        self.assertIsInstance(pipeline, PipelinedGraphModule)
        stages = pipeline.stage_graph_modules()
        self.assertEqual(len(stages), 3)
        stage_targets = [
            [str(node.target) for node in stage.graph.nodes] for stage in stages
        ]
        self.assertEqual(
            sum(
                "_c10d_functional.all_to_all_single" in target
                for target in stage_targets[0]
            ),
            1,
        )
        self.assertEqual(
            sum(
                "_c10d_functional.all_to_all_single" in target
                for target in stage_targets[1]
            ),
            1,
        )
        self.assertTrue(any("aten._to_copy" in target for target in stage_targets[1]))

        del stage_targets, stages, pipeline
        semi_sync = build_pipeline(
            joint,
            semi_sync_pipeline_config(start_batch=0),
        )
        self.assertIsInstance(semi_sync, PipelinedGraphModule)
        semi_sync_stages = semi_sync.stage_graph_modules()
        self.assertEqual(len(semi_sync_stages), 4)
        self.assertTrue(
            any(
                node.target == torch.ops.recir.tbe_forward.default
                for node in semi_sync_stages[2].graph.nodes
            )
        )
        self.assertTrue(
            any(
                node.target == torch.ops._c10d_functional.all_to_all_single.default
                for node in semi_sync_stages[2].graph.nodes
            )
        )
        self.assertTrue(
            any(
                node.target == torch.ops.recir.tbe_backward_update.default
                for node in semi_sync_stages[3].graph.nodes
            )
        )

        bucketize_nodes = [
            node
            for node in joint.graph.nodes
            if node.target == torch.ops.recir.bucketize_sparse_features.default
        ]
        self.assertEqual(len(bucketize_nodes), 1)
        block_sizes = bucketize_nodes[0].args[2]
        if not isinstance(block_sizes, fx.Node):
            raise AssertionError(
                f"Expected FX block-sizes node, got {type(block_sizes)}."
            )
        self.assertEqual(block_sizes.target, torch.ops.aten.stack.default)
        block_size_parts = block_sizes.args[0]
        if not isinstance(block_size_parts, (list, tuple)):
            raise AssertionError("Expected one block size per routed feature.")
        block_size_values: list[Any] = []
        for part in block_size_parts:
            if not isinstance(part, fx.Node):
                raise AssertionError(f"Expected FX block-size node, got {type(part)}.")
            block_size_values.append(part.args[2])
        self.assertEqual(tuple(block_size_values), (8, 6))
        packed_lengths = bucketize_nodes[0].args[0]
        if not isinstance(packed_lengths, fx.Node):
            raise AssertionError(
                f"Expected FX packed-lengths node, got {type(packed_lengths)}."
            )
        self.assertEqual(packed_lengths.meta["val"].shape, (8,))
        permute_nodes = [
            node
            for node in joint.graph.nodes
            if node.target == torch.ops.recir.permute_sparse_data_2d.default
        ]
        self.assertEqual(len(permute_nodes), 3)
        for node in permute_nodes:
            lengths = node.args[1]
            if not isinstance(lengths, fx.Node):
                raise AssertionError(f"Expected FX lengths node, got {type(lengths)}.")
            self.assertEqual(len(lengths.meta["val"].shape), 2)
            self.assertEqual(lengths.meta["val"].shape[1], 2)
        self.assertFalse(any("aten.argsort" in target for target in targets))
        self.assertFalse(
            any("embedding_dense_backward" in target for target in targets)
        )

    def test_outer_transform_deduplicates_before_routing(self) -> None:
        transform, model, gm = self._transform(world_size=2, use_index_dedup=True)

        def train_step(
            indices_0: torch.Tensor,
            indices_1: torch.Tensor,
        ) -> torch.Tensor:
            output_0, output_1 = gm(
                model.table_0.weight,
                model.table_1.weight,
                indices_0,
                indices_1,
            )
            output = output_0.sum() + output_1.sum()
            output.backward()
            return output.detach()

        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            joint = make_fx(
                train_step,
                tracing_mode="fake",
                _allow_non_fake_inputs=True,
            )(
                torch.tensor([1, 1], dtype=torch.int64),
                torch.tensor([0, 2, 2], dtype=torch.int64),
            )
        transform.finalize_compiled_graph(joint)

        targets = [str(node.target) for node in joint.graph.nodes]
        self.assertEqual(
            sum("recir.dedup_sparse_features" in target for target in targets), 1
        )
        dedup_node = next(
            node
            for node in joint.graph.nodes
            if node.target == torch.ops.recir.dedup_sparse_features.default
        )
        for metadata_node in dedup_node.args[2:]:
            if not isinstance(metadata_node, fx.Node):
                raise AssertionError(
                    f"Expected FX hash metadata node, got {type(metadata_node)}."
                )
            self.assertEqual(metadata_node.op, "get_attr")
        index_select_nodes = [
            node
            for node in joint.graph.nodes
            if node.target == torch.ops.aten.index_select.default
        ]
        self.assertEqual(len(index_select_nodes), 1)
        reverse_indices = index_select_nodes[0].args[2]
        if not isinstance(reverse_indices, fx.Node):
            raise AssertionError(
                f"Expected FX reverse-indices node, got {type(reverse_indices)}."
            )
        self.assertEqual(reverse_indices.target, torch.ops.aten.view.default)
        self.assertEqual(sum("aten.index_add" in target for target in targets), 1)
        self.assertEqual(
            sum("_c10d_functional.all_to_all_single" in target for target in targets),
            4,
        )


def _mpzch_ebc(
    prefix: str, dims: Sequence[int], mpzch_device: str = "cpu"
) -> ManagedCollisionEmbeddingBagCollection:
    """An MC-EBC of MPZCH tables `{prefix}{index}` of 16 rows in four buckets
    and dimension ``dims[index]``, each looked up by the feature of its name.
    Its MPZCH modules are built on ``mpzch_device``."""
    tables = [
        EmbeddingBagConfig(
            name=f"{prefix}{index}",
            embedding_dim=dim,
            num_embeddings=16,
            feature_names=[f"{prefix}{index}"],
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


class _MCEBCModel(nn.Module):
    """Calls MC-EBC ``calls[i]`` on the ``i``-th pair of values and lengths."""

    def __init__(
        self,
        mc_ebcs: Sequence[ManagedCollisionEmbeddingBagCollection],
        calls: Sequence[int],
    ) -> None:
        super().__init__()
        self.mc_ebcs = nn.ModuleList(mc_ebcs)
        self.calls: tuple[int, ...] = tuple(calls)

    def _keys(self, call: int) -> list[str]:
        mc_ebc = cast(ManagedCollisionEmbeddingBagCollection, self.mc_ebcs[call])
        return mc_ebc._managed_collision_collection._feature_names

    def example_inputs(self) -> tuple[torch.Tensor, ...]:
        """Two rows per call, each with one ID per feature."""
        inputs: list[torch.Tensor] = []
        for call in self.calls:
            count = 2 * len(self._keys(call))
            inputs += [torch.arange(count), torch.ones(count, dtype=torch.int64)]
        return tuple(inputs)

    def forward(self, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(
            self.mc_ebcs[call](
                KeyedJaggedTensor(keys=self._keys(call), values=values, lengths=lengths)
            )[0].values()
            for call, values, lengths in zip(
                self.calls, tensors[::2], tensors[1::2], strict=True
            )
        )


def _trace_mc_ebc_model(
    model: _MCEBCModel,
) -> tuple[fx.GraphModule, tuple[torch.Tensor, ...]]:
    """Patch ``model``'s MC-EBCs and trace it with its state as graph inputs.
    Returns the trace and the inputs it was traced on."""
    patch_mc_ebc_for_tracing(model)
    state = {**dict(model.named_parameters()), **dict(model.named_buffers())}

    def forward(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        values = dict(zip(state, tensors[: len(state)]))
        return torch.func.functional_call(model, values, tensors[len(state) :])

    inputs = (*state.values(), *model.example_inputs())
    return make_fx(forward, tracing_mode="symbolic")(*inputs), inputs


def _transform_mc_ebc_model(
    model: _MCEBCModel,
    world_size: int = 1,
    embedding_plan: EmbeddingShardingPlan | None = None,
) -> tuple[TBESparseEmbeddingTransform, fx.GraphModule, tuple[torch.Tensor, ...]]:
    """Prepare the TBE transform for rank 0 of ``model``, then trace ``model``
    and transform the trace, as compiling does. Returns the transform, the
    trace and the inputs it was traced on."""
    fqns = {fqn for fqn, _ in model.named_parameters() if fqn.endswith(".weight")}
    for fqn in fqns:
        bag = cast(nn.EmbeddingBag, model.get_submodule(fqn.removesuffix(".weight")))
        bag.weight = nn.Parameter(bag.weight.detach()[: 16 // world_size])
    transform = TBESparseEmbeddingTransform(
        fqns,
        _mock_mesh(world_size),
        embedding_plan=embedding_plan,
        num_embeddings_map=dict.fromkeys(fqns, 16),
        stochastic_rounding=False,
    )
    return transform, *_prepare_and_transform(model, transform)


def _prepare_and_transform(
    model: _MCEBCModel, transform: TBESparseEmbeddingTransform
) -> tuple[fx.GraphModule, tuple[torch.Tensor, ...]]:
    """Prepare ``transform`` for ``model``, then trace ``model`` and transform
    the trace. Returns the trace and the inputs it was traced on."""
    transform.prepare_after_shard(model, ())
    gm, inputs = _trace_mc_ebc_model(model)
    called: OrderedDict[str, tuple[nn.Module, tuple[Any, ...], dict[str, Any]]] = (
        OrderedDict({"": (model, model.example_inputs(), {})})
    )
    transform.select_forward_root_fqns(called)
    with patch(
        "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled", return_value=False
    ):
        transform.transform_graph(gm, called)
    return gm, inputs


def _bound_mc_ebc_eval_step(
    model: _MCEBCModel, world_size: int
) -> tuple[fx.GraphModule, fx.GraphModule]:
    """Transform a training trace of ``model`` on rank 0 of ``world_size``,
    then an eval trace of it as a graph without optimizers, which binds the
    training groups. Returns the training trace and the eval step through
    the eval trace, routed by its transform."""
    fqns = {fqn for fqn, _ in model.named_parameters() if fqn.endswith(".weight")}
    _, train_gm, _ = _transform_mc_ebc_model(model, world_size)
    model.eval()
    transform = TBESparseEmbeddingTransform(
        fqns,
        _mock_mesh(world_size),
        num_embeddings_map=dict.fromkeys(fqns, 16),
        stochastic_rounding=False,
    )
    gm, inputs = _prepare_and_transform(model, transform)

    def eval_step(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        with torch.no_grad():
            return gm(*args)

    with patch(
        "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled", return_value=False
    ):
        joint = make_fx(eval_step, tracing_mode="fake", _allow_non_fake_inputs=True)(
            *inputs
        )
    transform.finalize_compiled_graph(joint)
    return train_gm, joint


def _routed_mc_ebc_step(model: _MCEBCModel, world_size: int) -> fx.GraphModule:
    """A training step through ``model``'s transformed trace on rank 0 of
    ``world_size``, routed by the TBE transform."""
    transform, gm, inputs = _transform_mc_ebc_model(model, world_size)

    def train_step(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        outputs = gm(*args)
        torch.stack([output.sum() for output in outputs]).sum().backward()
        return tuple(output.detach() for output in outputs)

    with patch(
        "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled", return_value=False
    ):
        joint = make_fx(train_step, tracing_mode="fake", _allow_non_fake_inputs=True)(
            *inputs
        )
    transform.finalize_compiled_graph(joint)
    return joint


def _refused_mpzch_setups() -> list[tuple[str, type[Exception], Callable[[], object]]]:
    """Setups the TBE transform refuses: the error each raises, and a call that
    transforms one."""

    def table_wise() -> object:
        fqn = "mc_ebcs.0._embedding_module.embedding_bags.t0.weight"
        plan = EmbeddingShardingPlan(
            sharding_map={fqn: EmbeddingShardingType.TABLE_WISE},
            table_wise_rank_map={fqn: 0},
        )
        return _transform_mc_ebc_model(
            _MCEBCModel([_mpzch_ebc("t", (4,))], calls=(0,)), embedding_plan=plan
        )

    def without_init_fn() -> object:
        mc_ebc = _mpzch_ebc("t", (4,))
        ebc = cast(EmbeddingBagCollection, mc_ebc._embedding_module)
        ebc.embedding_bag_configs()[0].init_fn = None
        return _transform_mc_ebc_model(_MCEBCModel([mc_ebc], calls=(0,)))

    def different_cache_settings() -> object:
        fqns = [
            f"mc_ebcs.0._embedding_module.embedding_bags.t{table}.weight"
            for table in range(2)
        ]
        plan = EmbeddingShardingPlan(
            sharding_map=dict.fromkeys(fqns, EmbeddingShardingType.ROW_WISE),
            location_map=dict.fromkeys(fqns, "UVM_CACHING"),
            cache_params_map={fqns[0]: EmbeddingCacheParams(load_factor=0.5)},
        )
        return _transform_mc_ebc_model(
            _MCEBCModel([_mpzch_ebc("t", (4, 4))], calls=(0,)), embedding_plan=plan
        )

    def with_input_hash_size() -> object:
        mc_ebc = _mpzch_ebc("t", (4,))
        _mpzch_module(mc_ebc, "t0")._input_hash_size = 1 << 20
        return _transform_mc_ebc_model(_MCEBCModel([mc_ebc], calls=(0,)), world_size=2)

    return [
        # Each call's group would train its own copy of the tables.
        (
            "need separate TBE groups",
            NotImplementedError,
            lambda: _transform_mc_ebc_model(
                _MCEBCModel([_mpzch_ebc("t", (4, 4))], calls=(0, 0))
            ),
        ),
        (
            "must share one TBE group",
            NotImplementedError,
            lambda: _transform_mc_ebc_model(
                _MCEBCModel([_mpzch_ebc("t", (4, 8))], calls=(0,))
            ),
        ),
        # FBGEMM caches a group's tables together.
        ("must share one TBE group", NotImplementedError, different_cache_settings),
        (
            "must be a TBE table row-wise over every rank",
            NotImplementedError,
            table_wise,
        ),
        ("needs an init_fn", ValueError, without_init_fn),
        # Eight ranks hold two rows each, but four buckets do not split over them.
        (
            "that 8 ranks divide",
            NotImplementedError,
            lambda: _transform_mc_ebc_model(
                _MCEBCModel([_mpzch_ebc("t", (4,))], calls=(0,)), world_size=8
            ),
        ),
        ("needs input_hash_size=0", NotImplementedError, with_input_hash_size),
    ]


class OutputDtypeFusionTest(unittest.TestCase):
    def test_packed_ec_rows_and_gradients_travel_in_the_casts_dtype(self) -> None:
        # FBGEMM writes BF16 rows only on CUDA, where the DMP parity test checks
        # their values. On rank 0 of 2, each rank holds 8 and 6 rows of each
        # table.
        model = _TwoTableModel().half()
        gm = _packed_ec_graph(model, torch.bfloat16)
        transform = _apply_tbe_transform(
            model,
            gm,
            {"table_0.weight", "table_1.weight"},
            world_size=2,
            num_embeddings_map={"table_0.weight": 16, "table_1.weight": 12},
        )

        def train_step(*args: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            rows_0, rows_1 = gm(*args)
            (rows_0.float().sum() + rows_1.float().sum()).backward()
            return rows_0.detach(), rows_1.detach()

        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            joint = make_fx(
                train_step, tracing_mode="symbolic", _allow_non_fake_inputs=True
            )(
                model.table_0.weight,
                model.table_1.weight,
                torch.tensor([1, 3], dtype=torch.int64),
                torch.tensor([0, 2, 5], dtype=torch.int64),
            )
        transform.finalize_compiled_graph(joint)

        outputs = cast(tuple[fx.Node, ...], joint.graph.output_node().args[0])
        self.assertEqual(
            [output.meta["val"].dtype for output in outputs], [torch.bfloat16] * 2
        )
        self.assertEqual(
            [
                node
                for node in joint.graph.find_nodes(
                    op="call_function", target=torch.ops.aten._to_copy.default
                )
                if node.kwargs.get("dtype") == torch.float16
            ],
            [],
        )
        exchanged = [
            value.dtype
            for exchange in joint.graph.find_nodes(
                op="call_function",
                target=torch.ops._c10d_functional.all_to_all_single.default,
            )
            if isinstance(value := exchange.args[0].meta.get("val"), torch.Tensor)
            and value.is_floating_point()
        ]
        self.assertEqual(exchanged, [torch.bfloat16] * 2)
        # Packed EC IDs are already deduplicated per table, so routing must not
        # run a second dedup / index_select / index_add even with
        # `use_index_dedup=True`.
        self.assertEqual(
            len(
                joint.graph.find_nodes(
                    op="call_function",
                    target=torch.ops.recir.dedup_sparse_features.default,
                )
            ),
            2,
        )
        self.assertEqual(
            joint.graph.find_nodes(
                op="call_function", target=torch.ops.aten.index_select.default
            ),
            [],
        )
        self.assertEqual(
            joint.graph.find_nodes(
                op="call_function", target=torch.ops.aten.index_add.default
            ),
            [],
        )

    def test_unpooled_narrowing_cast_fuses_without_dedup_op(self) -> None:
        # Generic cast fusion applies to any unpooled lookup (no packed-EC op
        # required) when all consumers cast to the same non-widening dtype.
        model = _TwoTableModel()

        def forward(
            w0: torch.Tensor,
            w1: torch.Tensor,
            idx0: torch.Tensor,
            idx1: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            emb0 = torch.ops.aten.embedding.default(w0, idx0)
            emb1 = torch.ops.aten.embedding.default(w1, idx1)
            return (
                emb0.to(torch.bfloat16),
                emb0.to(torch.bfloat16),
                emb1.to(torch.bfloat16),
            )

        gm = make_fx(forward, tracing_mode="symbolic")(
            model.table_0.weight,
            model.table_1.weight,
            torch.tensor([1, 3], dtype=torch.int64),
            torch.tensor([0, 2, 5], dtype=torch.int64),
        )
        _apply_tbe_transform(
            model,
            gm,
            {"table_0.weight", "table_1.weight"},
            world_size=2,
            num_embeddings_map={"table_0.weight": 16, "table_1.weight": 12},
        )
        tbe_groups = list(
            cast(
                nn.ModuleDict, model.get_submodule("_recir_tbe_sparse_groups")
            ).values()
        )
        self.assertEqual(len(tbe_groups), 1)
        self.assertEqual(
            cast(LocalTBEGroup, tbe_groups[0]).output_dtype, torch.bfloat16
        )
        self.assertEqual(
            [
                node
                for node in gm.graph.nodes
                if pure_dtype_cast_target(node) == torch.bfloat16
            ],
            [],
        )

    def test_native_ec_fp16_lookup_keeps_fp16_rows(self) -> None:
        # Widening FP16 -> FP32 is not fused into unpooled TBE so AllToAll
        # traffic stays FP16 instead of doubling.
        ec = EmbeddingCollection(
            tables=[
                EmbeddingConfig(
                    name="t0", embedding_dim=4, num_embeddings=8, feature_names=["f0"]
                )
            ],
            device=torch.device("cpu"),
        ).half()
        names = [name for name, _ in ec.named_parameters()]

        def forward(*args: torch.Tensor) -> torch.Tensor:
            values, lengths = args[len(names) :]
            features = KeyedJaggedTensor(
                keys=["f0"], values=values, lengths=lengths, length_per_key=[3]
            )
            weights = dict(zip(names, args[: len(names)]))
            return torch.func.functional_call(ec, weights, (features,))["f0"].values()

        gm = make_fx(forward, tracing_mode="fake", _allow_non_fake_inputs=True)(
            *ec.parameters(), torch.tensor([1, 2, 3]), torch.tensor([2, 1])
        )
        transform = _apply_tbe_transform(
            ec,
            gm,
            set(names),
            world_size=2,
            num_embeddings_map={names[0]: 16},
        )

        def train_step(*args: torch.Tensor) -> torch.Tensor:
            out = gm(*args)
            out.sum().backward()
            return out.detach()

        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            joint = make_fx(
                train_step, tracing_mode="symbolic", _allow_non_fake_inputs=True
            )(
                *(ec.get_parameter(name) for name in names),
                torch.tensor([1, 2, 3]),
                torch.tensor([2, 1]),
            )
        transform.finalize_compiled_graph(joint)

        output = cast(fx.Node, joint.graph.output_node().args[0])
        self.assertEqual(output.meta["val"].dtype, torch.float32)
        exchanged = [
            value.dtype
            for exchange in joint.graph.find_nodes(
                op="call_function",
                target=torch.ops._c10d_functional.all_to_all_single.default,
            )
            if isinstance(value := exchange.args[0].meta.get("val"), torch.Tensor)
            and value.is_floating_point()
        ]
        self.assertEqual(exchanged, [torch.float16] * 2)

    def test_fused_unpooled_output_dtype_edge_cases(self) -> None:
        graph = fx.Graph()
        idx = graph.placeholder("idx")

        # Equal-width FP16 -> BF16 fuses.
        out_bf16 = graph.placeholder("out_bf16")
        out_bf16.meta["val"] = torch.empty((2, 4), dtype=torch.float16)
        graph.call_function(
            torch.ops.prims.convert_element_type.default,
            args=(out_bf16, torch.bfloat16),
        )
        self.assertEqual(
            _fused_unpooled_output_dtype(
                _LookupSite(output=out_bf16, indices=idx, fqn="t0")
            ),
            torch.bfloat16,
        )

        # Unsupported FP64 does not fuse.
        out_fp64 = graph.placeholder("out_fp64")
        out_fp64.meta["val"] = torch.empty((2, 4), dtype=torch.float32)
        graph.call_function(
            torch.ops.aten._to_copy.default,
            args=(out_fp64,),
            kwargs={"dtype": torch.float64},
        )
        self.assertIsNone(
            _fused_unpooled_output_dtype(
                _LookupSite(output=out_fp64, indices=idx, fqn="t0")
            )
        )

        # Widening FP16 -> FP32 does not auto-fuse.
        out_widen = graph.placeholder("out_widen")
        out_widen.meta["val"] = torch.empty((2, 4), dtype=torch.float16)
        graph.call_function(
            torch.ops.aten._to_copy.default,
            args=(out_widen,),
            kwargs={"dtype": torch.float32},
        )
        self.assertIsNone(
            _fused_unpooled_output_dtype(
                _LookupSite(output=out_widen, indices=idx, fqn="t0")
            )
        )

        # Multiple casts where one is mutated in place are not fused.
        out_multi = graph.placeholder("out_multi")
        out_multi.meta["val"] = torch.empty((2, 4), dtype=torch.float32)
        c0 = graph.call_function(
            torch.ops.aten._to_copy.default,
            args=(out_multi,),
            kwargs={"dtype": torch.bfloat16},
        )
        graph.call_function(torch.ops.aten.add_.Tensor, args=(c0, 1))
        graph.call_function(
            torch.ops.aten._to_copy.default,
            args=(out_multi,),
            kwargs={"dtype": torch.bfloat16},
        )
        self.assertIsNone(
            _fused_unpooled_output_dtype(
                _LookupSite(output=out_multi, indices=idx, fqn="t0")
            )
        )

    def test_mutated_original_lookup_preserves_cast_ordering(self) -> None:
        # When `original` itself is mutated in place before a `.float()` user,
        # cast folding must not bypass the mutation onto the unmutated TBE
        # output.
        class _MutatedBagModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.table = nn.Embedding(8, 4)

            def forward(self, ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
                pooled = torch.nn.functional.embedding_bag(
                    ids,
                    self.table.weight,
                    offsets,
                    mode="sum",
                    include_last_offset=True,
                )
                pooled.mul_(2.0)
                return pooled.float()

        model = _MutatedBagModel().to(torch.float16)
        reference = deepcopy(model).float()
        inputs = (torch.tensor([1, 2, 3]), torch.tensor([0, 2, 3]))
        gm = make_fx(
            lambda w, i, o: torch.func.functional_call(
                model, {"table.weight": w}, (i, o)
            ),
            tracing_mode="symbolic",
        )(model.table.weight, *inputs)
        _apply_tbe_transform(model, gm, {"table.weight"})
        actual = gm(model.table.weight, *inputs)
        expected = reference(*inputs)
        torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)


def _bag_inputs(
    model: _TwoTableModel, tables: Sequence[str], offsets_count: int = 1
) -> tuple[torch.Tensor, ...]:
    """Inputs of a `_bag_graph`: two bags per lookup, of IDs in every table."""
    return (
        model.table_0.weight,
        model.table_1.weight,
        *(torch.tensor([1, 3, 5, 0]) for _ in tables),
        *(torch.tensor([0, 1, 4]) for _ in range(offsets_count)),
    )


def _bag_graph(
    model: _TwoTableModel,
    tables: Sequence[str],
    *,
    shared_offsets: bool = True,
    forward_only: bool = False,
) -> fx.GraphModule:
    """SUM ``F.embedding_bag`` lookups of ``tables`` in order, taking both
    tables, then each lookup's IDs, then one offsets input or, without
    ``shared_offsets``, one per lookup. ``forward_only`` traces without grad,
    which takes `_embedding_bag_forward_only`."""
    offsets_count = 1 if shared_offsets else len(tables)

    def forward(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        weights = {"table_0": args[0], "table_1": args[1]}
        ids = args[2 : 2 + len(tables)]
        offsets = args[2 + len(tables) :]
        return tuple(
            F.embedding_bag(
                table_ids,
                weights[table],
                offsets[index % offsets_count],
                mode="sum",
                include_last_offset=True,
            )
            for index, (table, table_ids) in enumerate(zip(tables, ids))
        )

    with torch.set_grad_enabled(not forward_only):
        return make_fx(forward, tracing_mode="fake", _allow_non_fake_inputs=True)(
            *_bag_inputs(model, tables, offsets_count)
        )


def _bind(model: nn.Module, gm: fx.GraphModule) -> TBESparseEmbeddingTransform:
    """The TBE transform of a graph without optimizers, prepared after the
    training graph's: it looks ``gm``'s tables up through the training groups."""
    return _apply_tbe_transform(model, gm, {"table_0.weight", "table_1.weight"})


class ForwardOnlyBindingTest(unittest.TestCase):
    def _trained_model(
        self,
    ) -> tuple[_TwoTableModel, fx.GraphModule, TBESparseEmbeddingTransform]:
        """A model whose two tables share one pooled training group."""
        model = _TwoTableModel()
        gm = _bag_graph(model, ("table_0", "table_1"))
        transform = _apply_tbe_transform(
            model, gm, {"table_0.weight", "table_1.weight"}
        )
        return model, gm, transform

    def test_forward_only_graph_looks_up_through_the_training_group(self) -> None:
        model, train_gm, _training = self._trained_model()
        # Lookups in another order than training's, traced without grad.
        tables = ("table_1", "table_0")
        gm = _bag_graph(model, tables, forward_only=True)
        transform = _bind(model, gm)

        def eval_step(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
            with torch.no_grad():
                return gm(*args)

        inputs = _bag_inputs(model, tables)
        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            joint = make_fx(
                eval_step, tracing_mode="fake", _allow_non_fake_inputs=True
            )(*inputs)
        transform.finalize_compiled_graph(joint)

        before = tuple(out.clone() for out in joint(*inputs))
        # Train one step on the training graph; bound eval must observe the
        # updated TBE weights rather than an initial copy, and retain no
        # autograd contexts.
        train_outputs = train_gm(*_bag_inputs(model, ("table_0", "table_1")))
        torch.stack(train_outputs).sum().backward()

        contexts = len(tbe_ops._TBE_CONTEXTS)
        after = joint(*inputs)
        self.assertEqual(len(tbe_ops._TBE_CONTEXTS), contexts)
        weights = {
            "table_0": model.table_0.weight.detach(),
            "table_1": model.table_1.weight.detach(),
        }
        for table, prev, output in zip(tables, before, after):
            self.assertFalse(torch.allclose(output, prev), table)
            torch.testing.assert_close(
                output,
                F.embedding_bag(
                    inputs[2],
                    weights[table],
                    inputs[4],
                    mode="sum",
                    include_last_offset=True,
                ),
            )

    def test_lookups_of_part_of_a_group_are_refused(self) -> None:
        model, _train_gm, _training = self._trained_model()
        gm = _bag_graph(model, ("table_0",), forward_only=True)

        with self.assertRaisesRegex(RuntimeError, "all or none"):
            _bind(model, gm)

    def test_more_lookups_than_training_are_refused(self) -> None:
        model, _train_gm, _training = self._trained_model()
        gm = _bag_graph(model, ("table_0", "table_1", "table_0"), forward_only=True)

        with self.assertRaisesRegex(RuntimeError, "more often"):
            _bind(model, gm)

    def test_lookups_with_differing_bag_counts_are_refused(self) -> None:
        model, _train_gm, _training = self._trained_model()
        gm = _bag_graph(
            model, ("table_0", "table_1"), shared_offsets=False, forward_only=True
        )

        with self.assertRaisesRegex(RuntimeError, "differing bag counts"):
            _bind(model, gm)

    def test_rows_in_another_dtype_than_the_group_writes_are_refused(self) -> None:
        model = _TwoTableModel().half()
        _apply_tbe_transform(
            model,
            _packed_ec_graph(model, torch.bfloat16),
            {"table_0.weight", "table_1.weight"},
        )
        # The tables' FP16 rows, not the BF16 rows the training group writes.
        gm = make_fx(
            lambda w0, w1, i0, i1: (F.embedding(i0, w0), F.embedding(i1, w1)),
            tracing_mode="fake",
            _allow_non_fake_inputs=True,
        )(
            model.table_0.weight,
            model.table_1.weight,
            torch.tensor([1, 3]),
            torch.tensor([0, 2, 5]),
        )

        with self.assertRaisesRegex(RuntimeError, "output dtype"):
            _bind(model, gm)

    def test_tbe_backward_in_a_graph_without_optimizers_is_refused(self) -> None:
        model, _train_gm, _training = self._trained_model()
        tables = ("table_0", "table_1")
        gm = _bag_graph(model, tables)
        transform = _bind(model, gm)

        def train_step(*args: torch.Tensor) -> None:
            torch.stack(gm(*args)).sum().backward()

        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            joint = make_fx(
                train_step, tracing_mode="fake", _allow_non_fake_inputs=True
            )(*_bag_inputs(model, tables))
        with self.assertRaisesRegex(NotImplementedError, "TBE backward"):
            transform.finalize_compiled_graph(joint)

    def test_finalize_sets_keep_context_per_handle_when_one_group_is_detached(
        self,
    ) -> None:
        class _TwoDimModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.table_0 = nn.Embedding(8, 4)
                self.table_1 = nn.Embedding(8, 8)

        model = _TwoDimModel()

        def forward(
            w0: torch.Tensor,
            w1: torch.Tensor,
            idx: torch.Tensor,
            off: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out0 = F.embedding_bag(idx, w0, off, mode="sum", include_last_offset=True)
            out1 = F.embedding_bag(idx, w1, off, mode="sum", include_last_offset=True)
            return out0, out1

        idx = torch.tensor([0, 1], dtype=torch.int64)
        off = torch.tensor([0, 2], dtype=torch.int64)
        gm = make_fx(forward, tracing_mode="fake", _allow_non_fake_inputs=True)(
            model.table_0.weight, model.table_1.weight, idx, off
        )
        transform = _apply_tbe_transform(
            model, gm, {"table_0.weight", "table_1.weight"}, world_size=1
        )
        self.assertEqual(len(transform._compiled_groups), 2)

        def mixed_step(
            w0: torch.Tensor,
            w1: torch.Tensor,
            i: torch.Tensor,
            o: torch.Tensor,
        ) -> torch.Tensor:
            out0, out1 = gm(w0, w1, i, o)
            # Only out0 participates in backward; out1 is detached.
            out0.sum().backward()
            return out0.detach().sum() + out1.detach().sum()

        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            joint = make_fx(
                mixed_step, tracing_mode="fake", _allow_non_fake_inputs=True
            )(model.table_0.weight, model.table_1.weight, idx, off)
        transform.finalize_compiled_graph(joint)

        forwards = joint.graph.find_nodes(
            op="call_function", target=torch.ops.recir.tbe_forward.default
        )
        self.assertEqual(len(forwards), 2)
        keep_by_handle = {
            node_argument(fwd, "handle"): node_argument(fwd, "keep_context")
            for fwd in forwards
        }
        h0, h1 = (g.handle for g in transform._compiled_groups)
        self.assertTrue(keep_by_handle[h0])
        self.assertFalse(keep_by_handle[h1])


class MPZCHTransformTest(unittest.TestCase):
    def test_mpzch_and_plain_tables_of_one_mc_ebc_do_not_share_a_group(self) -> None:
        # Two MPZCH tables with differing dims are refused, while one MPZCH
        # table and one plain table in the same MC-EBC transform independently.
        mc_ebc = _mpzch_ebc("t", (4, 8))
        del mc_ebc._managed_collision_collection._managed_collision_modules["t1"]

        joint = _routed_mc_ebc_step(_MCEBCModel([mc_ebc], calls=(0,)), world_size=2)

        # Only the MPZCH table goes through `mpzch_prepare_lookup`; the plain
        # table has its own lookup.
        self.assertEqual(
            len(
                joint.graph.find_nodes(
                    op="call_function",
                    target=torch.ops.recir.mpzch_prepare_lookup.default,
                )
            ),
            1,
        )
        self.assertEqual(
            len(
                joint.graph.find_nodes(
                    op="call_function", target=torch.ops.recir.tbe_forward.default
                )
            ),
            2,
        )

    def test_unsupported_mpzch_setups_are_refused(self) -> None:
        for error, exception, transform in _refused_mpzch_setups():
            with self.subTest(error=error):
                with self.assertRaisesRegex(exception, error):
                    transform()

    def test_explicit_default_cache_params_share_group_with_omitted(self) -> None:
        # Table 0 declares FBGEMM's default 0.2 load factor explicitly while
        # table 1 omits cache settings; they must group together rather than
        # failing MPZCH grouping.
        fqns = [
            f"mc_ebcs.0._embedding_module.embedding_bags.t{table}.weight"
            for table in range(2)
        ]
        plan = EmbeddingShardingPlan(
            sharding_map=dict.fromkeys(fqns, EmbeddingShardingType.ROW_WISE),
            location_map=dict.fromkeys(fqns, "UVM_CACHING"),
            cache_params_map={fqns[0]: EmbeddingCacheParams(load_factor=0.2)},
        )
        with self.assertRaisesRegex(ValueError, "CPU TBE only supports host storage"):
            _transform_mc_ebc_model(
                _MCEBCModel([_mpzch_ebc("t", (4, 4))], calls=(0,)),
                embedding_plan=plan,
            )

    def test_prepare_starts_mpzch_modules_built_on_meta_empty(self) -> None:
        mc_ebc = _mpzch_ebc("t", (4,), mpzch_device="meta")
        fqn = "_embedding_module.embedding_bags.t0.weight"
        bag = cast(nn.EmbeddingBag, mc_ebc.get_submodule(fqn.removesuffix(".weight")))
        bag.weight = nn.Parameter(bag.weight.detach()[8:])
        transform = TBESparseEmbeddingTransform(
            {fqn}, _mock_mesh(2, rank=1), num_embeddings_map={fqn: 16}
        )

        transform.prepare_after_shard(mc_ebc, ())

        # Rank 1's block, at its local size and empty, as in DMP.
        local = _mpzch_module(mc_ebc, "t0")
        for buffer in (
            HashZchManagedCollisionModule.IDENTITY_BUFFER,
            HashZchManagedCollisionModule.METADATA_BUFFER,
        ):
            state = getattr(local, buffer)
            self.assertEqual((state.device.type, tuple(state.shape)), ("cpu", (8, 1)))
            self.assertTrue(bool((state == -1).all()), buffer)

    def test_pipelines_remap_after_the_previous_update(self) -> None:
        joint = _routed_mc_ebc_step(
            _MCEBCModel([_mpzch_ebc("t", (4, 4))], calls=(0,)), world_size=2
        )

        # SDD keeps remap in the final stage with the update.
        sdd = build_pipeline(joint, sdd_pipeline_config())
        self.assertIsInstance(sdd, PipelinedGraphModule)
        last_stage = cast(PipelinedGraphModule, sdd).stage_graph_modules()[-1]
        self.assertTrue(
            last_stage.graph.find_nodes(
                op="call_function",
                target=torch.ops.recir.mpzch_prepare_lookup.default,
            )
        )
        self.assertTrue(
            last_stage.graph.find_nodes(
                op="call_function", target=torch.ops.recir.tbe_backward_update.default
            )
        )
        # Pure-MPZCH graphs mark no read-only lookup stage for semi-sync.
        with self.assertRaisesRegex(ValueError, "requires marked regions"):
            build_pipeline(joint, semi_sync_pipeline_config(start_batch=0))

        # Mixed models run plain lookups in semi-sync's lookup stage while
        # keeping MPZCH remap and lookup in the final compute stage.
        mixed = _mpzch_ebc("t", (4, 8))
        del mixed._managed_collision_collection._managed_collision_modules["t1"]
        mixed_joint = _routed_mc_ebc_step(
            _MCEBCModel([mixed], calls=(0,)), world_size=2
        )
        semi_sync = build_pipeline(
            mixed_joint, semi_sync_pipeline_config(start_batch=0)
        )
        self.assertIsInstance(semi_sync, PipelinedGraphModule)
        stages = cast(PipelinedGraphModule, semi_sync).stage_graph_modules()
        self.assertEqual(len(stages), 4)
        self.assertFalse(
            stages[2].graph.find_nodes(
                op="call_function",
                target=torch.ops.recir.mpzch_prepare_lookup.default,
            )
        )
        self.assertEqual(
            len(
                stages[2].graph.find_nodes(
                    op="call_function", target=torch.ops.recir.tbe_forward.default
                )
            ),
            1,
        )
        self.assertTrue(
            stages[3].graph.find_nodes(
                op="call_function",
                target=torch.ops.recir.mpzch_prepare_lookup.default,
            )
        )
        self.assertTrue(
            stages[3].graph.find_nodes(
                op="call_function", target=torch.ops.recir.tbe_backward_update.default
            )
        )

    def test_lowering_leaves_read_only_remaps_eager(self) -> None:
        gm, _ = _trace_mc_ebc_model(
            _MCEBCModel([_mpzch_ebc("t", (4, 4))], calls=(0,)).eval()
        )
        _, joint = _bound_mc_ebc_eval_step(
            _MCEBCModel([_mpzch_ebc("t", (4, 4))], calls=(0,)), world_size=2
        )

        for graph, target in (
            (gm, torch.ops.recir.mpzch_kjt_lookup.default),
            (joint, torch.ops.recir.mpzch_lookup_group.default),
        ):
            lowered = partial_lower(
                graph,
                node_predicate=lambda node: node.op == "call_function",
                subgraph_predicate=lambda _nodes: True,
            )
            self.assertTrue(
                lowered.graph.find_nodes(op="call_function", target=target),
                target,
            )
            lowered_targets = {
                node.target
                for module in lowered.modules()
                if isinstance(module, _InductorModule)
                for node in module.gm.graph.nodes
            }
            self.assertNotIn(target, lowered_targets)

    def test_bound_graph_refuses_remaps_unlike_training(self) -> None:
        def plain_in_training() -> _MCEBCModel:
            # Training looks `t1` up without a remap; eval remaps it.
            mc_ebc = _mpzch_ebc("t", (4, 4))
            modules = mc_ebc._managed_collision_collection._managed_collision_modules
            t1 = modules.pop("t1")
            model = _MCEBCModel([mc_ebc], calls=(0,))
            _transform_mc_ebc_model(model)
            modules["t1"] = t1
            return model.eval()

        def plain_in_eval() -> _MCEBCModel:
            # Training remaps both tables; eval looks them up without remaps.
            model = _MCEBCModel([_mpzch_ebc("t", (4, 4))], calls=(0,))
            _transform_mc_ebc_model(model)
            mc_ebc = cast(ManagedCollisionEmbeddingBagCollection, model.mc_ebcs[0])
            mc_ebc._managed_collision_collection._managed_collision_modules.clear()
            return model.eval()

        for error, trained in (
            ("through MPZCH remaps, unlike the training graph", plain_in_training),
            ("without MPZCH remaps, unlike the training graph", plain_in_eval),
        ):
            with self.subTest(error=error):
                model = trained()
                fqns = {
                    fqn
                    for fqn, _ in model.named_parameters()
                    if fqn.startswith("mc_ebcs.") and fqn.endswith(".weight")
                }
                transform = TBESparseEmbeddingTransform(
                    fqns,
                    _mock_mesh(1),
                    num_embeddings_map=dict.fromkeys(fqns, 16),
                    stochastic_rounding=False,
                )

                with self.assertRaisesRegex(RuntimeError, error):
                    _prepare_and_transform(model, transform)

    def test_bound_graph_refuses_training_mode_remaps(self) -> None:
        model = _MCEBCModel([_mpzch_ebc("t", (4, 4))], calls=(0,))
        fqns = {fqn for fqn, _ in model.named_parameters() if fqn.endswith(".weight")}
        _transform_mc_ebc_model(model)
        transform = TBESparseEmbeddingTransform(
            fqns,
            _mock_mesh(1),
            num_embeddings_map=dict.fromkeys(fqns, 16),
            stochastic_rounding=False,
        )

        with self.assertRaisesRegex(RuntimeError, "in training mode"):
            _prepare_and_transform(model, transform)


class FlatKJTDirectConsumptionTest(unittest.TestCase):
    def test_full_key_ebc_uses_direct_flat_kjt_and_explicit_tbe_lengths(self) -> None:
        torch.manual_seed(11)
        ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name="t0",
                    embedding_dim=4,
                    num_embeddings=10,
                    feature_names=["f0"],
                    pooling=PoolingType.SUM,
                ),
                EmbeddingBagConfig(
                    name="t1",
                    embedding_dim=4,
                    num_embeddings=12,
                    feature_names=["f1"],
                    pooling=PoolingType.SUM,
                ),
            ],
            device=torch.device("cpu"),
        )
        reference = deepcopy(ebc)
        patch_ebc_for_tracing(ebc)
        parameter_items = list(ebc.named_parameters())
        parameter_fqns = [name for name, _ in parameter_items]
        parameters = tuple(p for _, p in parameter_items)
        values = torch.tensor([1, 3, 2, 4, 5], dtype=torch.int64)
        lengths = torch.tensor([2, 0, 1, 1, 1, 0], dtype=torch.int64)

        def forward(
            w0: torch.Tensor,
            w1: torch.Tensor,
            vals: torch.Tensor,
            lens: torch.Tensor,
        ) -> torch.Tensor:
            kjt = KeyedJaggedTensor(keys=["f0", "f1"], values=vals, lengths=lens)
            return torch.func.functional_call(
                ebc, dict(zip(parameter_fqns, (w0, w1))), (kjt,)
            ).values()

        expected = reference(
            KeyedJaggedTensor(keys=["f0", "f1"], values=values, lengths=lengths)
        ).values()
        fake_mode, fake_params, fake_inputs = _dynamic_fake_inputs(
            "flat_kjt_full", parameters, (values, lengths)
        )
        with fake_mode:
            gm = make_fx(forward, tracing_mode="fake", _allow_non_fake_inputs=False)(
                *fake_params, *fake_inputs
            )
        transform = TBESparseEmbeddingTransform(
            set(parameter_fqns),
            _mock_mesh(1),
            ebc,
            num_embeddings_map={parameter_fqns[0]: 10, parameter_fqns[1]: 12},
            stochastic_rounding=False,
        )
        transform.prepare_after_shard(ebc, ())
        called: OrderedDict[str, tuple[nn.Module, tuple[Any, ...], dict[str, Any]]] = (
            OrderedDict({"": (ebc, (), {})})
        )
        transform.select_forward_root_fqns(called)
        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            transform.transform_graph(gm, called)
            with fake_mode:
                outer = make_fx(gm, tracing_mode="fake", _allow_non_fake_inputs=False)(
                    *fake_params, *fake_inputs
                )

        targets = {n.target for n in outer.graph.nodes if n.op == "call_function"}
        self.assertNotIn(
            torch.ops.recir_torchrec.kjt_split_per_feature_with_offsets.default, targets
        )
        self.assertNotIn(torch.ops.recir.select_kjt_keys.default, targets)
        tbe_fwds = outer.graph.find_nodes(
            op="call_function", target=torch.ops.recir.tbe_forward.default
        )
        self.assertEqual(len(tbe_fwds), 1)
        self.assertIsInstance(node_argument(tbe_fwds[0], "lengths"), fx.Node)
        torch.testing.assert_close(outer(*parameters, values, lengths), expected)

    def test_mixed_data_parallel_and_tbe_keeps_dp_table_as_kjt_slice_op(self) -> None:
        torch.manual_seed(19)
        ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name="dp_table",
                    embedding_dim=4,
                    num_embeddings=8,
                    feature_names=["f_dp"],
                    pooling=PoolingType.SUM,
                ),
                EmbeddingBagConfig(
                    name="tbe_table",
                    embedding_dim=4,
                    num_embeddings=10,
                    feature_names=["f_tbe"],
                    pooling=PoolingType.SUM,
                ),
            ],
            device=torch.device("cpu"),
        )
        reference = deepcopy(ebc)
        patch_ebc_for_tracing(ebc)
        parameter_items = list(ebc.named_parameters())
        parameter_fqns = [name for name, _ in parameter_items]
        parameters = tuple(p for _, p in parameter_items)
        values = torch.tensor([0, 2, 1, 5, 7], dtype=torch.int64)
        lengths = torch.tensor([1, 1, 2, 1], dtype=torch.int64)

        def forward(
            w_dp: torch.Tensor,
            w_tbe: torch.Tensor,
            vals: torch.Tensor,
            lens: torch.Tensor,
        ) -> torch.Tensor:
            kjt = KeyedJaggedTensor(keys=["f_dp", "f_tbe"], values=vals, lengths=lens)
            return torch.func.functional_call(
                ebc, dict(zip(parameter_fqns, (w_dp, w_tbe))), (kjt,)
            ).values()

        expected = reference(
            KeyedJaggedTensor(keys=["f_dp", "f_tbe"], values=values, lengths=lengths)
        ).values()
        fake_mode, fake_params, fake_inputs = _dynamic_fake_inputs(
            "mixed_dp_tbe", parameters, (values, lengths)
        )
        with fake_mode:
            gm = make_fx(forward, tracing_mode="fake", _allow_non_fake_inputs=False)(
                *fake_params, *fake_inputs
            )
        tbe_fqn = parameter_fqns[1]
        transform = TBESparseEmbeddingTransform(
            {tbe_fqn},
            _mock_mesh(1),
            ebc,
            num_embeddings_map={tbe_fqn: 10},
            stochastic_rounding=False,
        )
        transform.prepare_after_shard(ebc, ())
        called: OrderedDict[str, tuple[nn.Module, tuple[Any, ...], dict[str, Any]]] = (
            OrderedDict({"": (ebc, (), {})})
        )
        transform.select_forward_root_fqns(called)
        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            transform.transform_graph(gm, called)

        targets = {n.target for n in gm.graph.nodes if n.op == "call_function"}
        self.assertNotIn(
            torch.ops.recir_torchrec.kjt_split_per_feature_with_offsets.default, targets
        )
        self.assertIn(torch.ops.recir_torchrec.kjt_slice_embedding_bag.default, targets)
        self.assertIn(torch.ops.recir.select_kjt_keys.default, targets)
        torch.testing.assert_close(gm(*parameters, values, lengths), expected)

    def test_shared_feature_ebc_selects_repeated_key_and_matches_eager(self) -> None:
        torch.manual_seed(23)
        ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name="t0",
                    embedding_dim=4,
                    num_embeddings=10,
                    feature_names=["f_shared"],
                    pooling=PoolingType.SUM,
                ),
                EmbeddingBagConfig(
                    name="t1",
                    embedding_dim=4,
                    num_embeddings=10,
                    feature_names=["f_shared"],
                    pooling=PoolingType.SUM,
                ),
            ],
            device=torch.device("cpu"),
        )
        reference = deepcopy(ebc)
        patch_ebc_for_tracing(ebc)
        parameter_items = list(ebc.named_parameters())
        parameter_fqns = [name for name, _ in parameter_items]
        parameters = tuple(p for _, p in parameter_items)
        values = torch.tensor([1, 4, 2], dtype=torch.int64)
        lengths = torch.tensor([2, 1], dtype=torch.int64)

        def forward(
            w0: torch.Tensor,
            w1: torch.Tensor,
            vals: torch.Tensor,
            lens: torch.Tensor,
        ) -> torch.Tensor:
            kjt = KeyedJaggedTensor(keys=["f_shared"], values=vals, lengths=lens)
            return torch.func.functional_call(
                ebc, dict(zip(parameter_fqns, (w0, w1))), (kjt,)
            ).values()

        expected = reference(
            KeyedJaggedTensor(keys=["f_shared"], values=values, lengths=lengths)
        ).values()
        fake_mode, fake_params, fake_inputs = _dynamic_fake_inputs(
            "shared_feat", parameters, (values, lengths)
        )
        with fake_mode:
            gm = make_fx(forward, tracing_mode="fake", _allow_non_fake_inputs=False)(
                *fake_params, *fake_inputs
            )
        transform = TBESparseEmbeddingTransform(
            set(parameter_fqns),
            _mock_mesh(1),
            ebc,
            num_embeddings_map={parameter_fqns[0]: 10, parameter_fqns[1]: 10},
            stochastic_rounding=False,
        )
        transform.prepare_after_shard(ebc, ())
        called: OrderedDict[str, tuple[nn.Module, tuple[Any, ...], dict[str, Any]]] = (
            OrderedDict({"": (ebc, (), {})})
        )
        transform.select_forward_root_fqns(called)
        with patch(
            "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
            return_value=False,
        ):
            transform.transform_graph(gm, called)

        self.assertIn(
            torch.ops.recir.select_kjt_keys.default,
            {n.target for n in gm.graph.nodes if n.op == "call_function"},
        )
        torch.testing.assert_close(gm(*parameters, values, lengths), expected)

    def test_mc_ebc_uses_flat_kjt_without_split_op(self) -> None:
        model = _MCEBCModel([_mpzch_ebc("t", (4, 4))], calls=(0,))
        gm, _ = _trace_mc_ebc_model(model)
        traced_targets = {n.target for n in gm.graph.nodes if n.op == "call_function"}
        self.assertNotIn(
            torch.ops.recir_torchrec.kjt_split_per_feature_with_offsets.default,
            traced_targets,
        )
        self.assertIn(torch.ops.recir.mpzch_kjt_remap.default, traced_targets)
        # All MPZCH remaps must precede every embedding_bag lookup so non-placeholder
        # state nodes (e.g. HDP DTensor wrappers) precede the grouped TBE call.
        nodes = list(gm.graph.nodes)
        last_remap_pos = max(
            i
            for i, n in enumerate(nodes)
            if n.target is torch.ops.recir.mpzch_kjt_remap.default
        )
        first_bag_pos = min(
            i
            for i, n in enumerate(nodes)
            if n.target is torch.ops.aten._embedding_bag.default
        )
        self.assertLess(last_remap_pos, first_bag_pos)

        _, transformed, _ = _transform_mc_ebc_model(
            _MCEBCModel([_mpzch_ebc("t", (4, 4))], calls=(0,))
        )
        tbe_calls = [n for n in transformed.graph.nodes if n.op == "call_module"]
        self.assertEqual(len(tbe_calls), 1)
        self.assertIn("packed_lengths", tbe_calls[0].kwargs)

    def test_sparse_embedding_transform_lowers_owned_kjt_slice_on_demand(self) -> None:
        torch.manual_seed(29)
        ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name="dp_table",
                    embedding_dim=4,
                    num_embeddings=8,
                    feature_names=["f_dp"],
                    pooling=PoolingType.SUM,
                ),
                EmbeddingBagConfig(
                    name="rw_table",
                    embedding_dim=4,
                    num_embeddings=8,
                    feature_names=["f_rw"],
                    pooling=PoolingType.SUM,
                ),
            ],
            device=torch.device("cpu"),
        )
        patch_ebc_for_tracing(ebc)
        parameter_items = list(ebc.named_parameters())
        parameter_fqns = [name for name, _ in parameter_items]
        parameters = tuple(p for _, p in parameter_items)
        values = torch.tensor([0, 2, 1, 5], dtype=torch.int64)
        lengths = torch.tensor([1, 1, 1, 1], dtype=torch.int64)

        def forward(
            w_dp: torch.Tensor,
            w_rw: torch.Tensor,
            vals: torch.Tensor,
            lens: torch.Tensor,
        ) -> torch.Tensor:
            kjt = KeyedJaggedTensor(keys=["f_dp", "f_rw"], values=vals, lengths=lens)
            return torch.func.functional_call(
                ebc, dict(zip(parameter_fqns, (w_dp, w_rw))), (kjt,)
            ).values()

        fake_mode, fake_params, fake_inputs = _dynamic_fake_inputs(
            "sparse_lower", parameters, (values, lengths)
        )
        with fake_mode:
            gm = make_fx(forward, tracing_mode="fake", _allow_non_fake_inputs=False)(
                *fake_params, *fake_inputs
            )
        placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
        for ph, fqn in zip(placeholders[:2], parameter_fqns):
            ph.meta["fqn"] = fqn

        sparse_transform = SparseEmbeddingTransform(
            {parameter_fqns[1]}, _mock_mesh(2), ebc
        )
        sparse_transform.transform_graph(gm, OrderedDict({"": (ebc, (), {})}))

        targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
        self.assertEqual(
            targets.count(torch.ops.recir_torchrec.kjt_slice_embedding_bag.default), 1
        )
        self.assertEqual(targets.count(torch.ops.aten._embedding_bag.default), 1)
        self.assertEqual(
            targets.count(
                torch.ops.recir_torchrec.kjt_split_per_feature_with_offsets.default
            ),
            1,
        )
        torch.testing.assert_close(
            gm(parameters[0], parameters[1], values, lengths),
            forward(parameters[0], parameters[1], values, lengths),
        )

    def test_finalize_compiled_graph_keeps_zero_length_kjt_values_unguarded(
        self,
    ) -> None:
        # Mirrors a weighted single-table EBC whose whole-KJT values flow
        # directly into TBE routing during finalize_compiled_graph (after outer
        # _symbolic_shape_tracing has exited). Without _backed_size_oblivious()
        # in _inline_before / _refresh_value, is_contiguous() adds a `>= 2`
        # guard on values' symbolic length, rejecting 0-ID and 1-ID batches.
        ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name="score_tbl",
                    embedding_dim=4,
                    num_embeddings=16,
                    feature_names=["f0"],
                )
            ],
            is_weighted=True,
        )
        patch_ebc_for_tracing(ebc)
        fqn = "embedding_bags.score_tbl.weight"
        plan = EmbeddingShardingPlan(
            sharding_map={fqn: EmbeddingShardingType.ROW_WISE},
        )
        mesh = _mock_mesh(2, rank=0)
        transform = TBESparseEmbeddingTransform(
            {fqn},
            mesh,
            embedding_plan=plan,
            num_embeddings_map={fqn: 32},
            forward_root_fqn="",
        )
        transform.prepare_after_shard(ebc, ())

        values = torch.tensor([1, 3, 5, 7], dtype=torch.int64)
        lengths = torch.tensor([2, 2], dtype=torch.int64)
        weights = torch.tensor([0.5, 1.0, 0.25, 0.75], dtype=torch.float32)
        with _backed_size_oblivious():
            fake_mode, (fake_w,), (fake_vals, fake_lens, fake_wts) = (
                _dynamic_fake_inputs(
                    "score_kjt",
                    (ebc.get_parameter(fqn),),
                    (values, lengths, weights),
                )
            )
        shape_env = fake_mode.shape_env
        assert shape_env is not None

        def forward_with_kjt(
            table_w: torch.Tensor,
            vals: torch.Tensor,
            lens: torch.Tensor,
            wts: torch.Tensor,
        ) -> torch.Tensor:
            with torch.nn.utils.stateless._reparametrize_module(ebc, {fqn: table_w}):
                kjt = KeyedJaggedTensor(
                    keys=["f0"],
                    values=vals,
                    lengths=lens,
                    weights=wts,
                    stride=lens.shape[0],
                )
                return ebc(kjt).values()

        with fake_mode, _symbolic_shape_tracing(fake_mode):
            gm = make_fx(
                forward_with_kjt, tracing_mode="fake", _allow_non_fake_inputs=True
            )(fake_w, fake_vals, fake_lens, fake_wts)
        called: OrderedDict[str, tuple[nn.Module, tuple[Any, ...], dict[str, Any]]] = (
            OrderedDict({"": (ebc, (), {})})
        )
        transform.select_forward_root_fqns(called)
        transform.transform_graph(gm, called)
        gm.recompile()

        def step(
            vals: torch.Tensor, lens: torch.Tensor, wts: torch.Tensor
        ) -> torch.Tensor:
            out = gm(ebc.get_parameter(fqn), vals, lens, wts)
            loss = out.sum()
            loss.backward()
            return loss.detach()

        with (
            patch(
                "fbgemm_gpu.config.feature_list.FeatureGate.is_enabled",
                return_value=False,
            ),
            fake_mode,
            _symbolic_shape_tracing(fake_mode),
        ):
            joint = make_fx(step, tracing_mode="fake", _allow_non_fake_inputs=True)(
                fake_vals, fake_lens, fake_wts
            )

        # finalize_compiled_graph runs OUTSIDE _symbolic_shape_tracing, as in
        # production compilation.
        transform.finalize_compiled_graph(joint)

        vals_sym = next(
            iter(cast(torch.SymInt, fake_vals.shape[0]).node.expr.free_symbols)
        )
        lens_sym = next(
            iter(cast(torch.SymInt, fake_lens.shape[0]).node.expr.free_symbols)
        )
        wts_sym = next(
            iter(cast(torch.SymInt, fake_wts.shape[0]).node.expr.free_symbols)
        )
        vals_range = shape_env.var_to_range[cast(Any, vals_sym)]
        self.assertEqual(
            vals_range.lower,
            0,
            f"finalize_compiled_graph narrowed {vals_sym} range to {vals_range}",
        )
        for test_vals in (0, 1):
            subs = {vals_sym: test_vals, wts_sym: test_vals, lens_sym: 2}
            for guard in shape_env.guards:
                expr = guard.expr
                if expr.free_symbols <= set(subs):
                    self.assertNotEqual(
                        expr.subs(list(subs.items())),
                        False,
                        f"Guard {expr} rejects values length {test_vals}",
                    )

    def test_tbe_lookup_after_no_grad_propagates_grad_enabled_meta(self) -> None:
        model = _OneTableBagModel()
        inputs = (torch.tensor([1, 2, 3]), torch.tensor([0, 2, 3]))

        def forward(
            weight: torch.Tensor, ids: torch.Tensor, offsets: torch.Tensor
        ) -> torch.Tensor:
            with torch.no_grad():
                ids_prep = ids + 0
            return torch.nn.functional.embedding_bag(
                ids_prep, weight, offsets, mode="sum", include_last_offset=True
            )

        with _record_grad_mode():
            gm = make_fx(forward, tracing_mode="fake", _allow_non_fake_inputs=True)(
                model.table.weight, *inputs
            )
        _apply_tbe_transform(model, gm, {"table.weight"})
        _insert_grad_mode_transitions(gm)
        gm.recompile()

        group_calls = [n for n in gm.graph.nodes if n.op == "call_module"]
        self.assertEqual(len(group_calls), 1)
        self.assertTrue(group_calls[0].meta.get(_GRAD_ENABLED_META))
        # Ensure `_set_grad_enabled` re-enables grad before the TBE group call.
        nodes = list(gm.graph.nodes)
        call_idx = nodes.index(group_calls[0])
        switches_before = [
            n
            for n in nodes[:call_idx]
            if n.op == "call_function" and n.target is torch._C._set_grad_enabled
        ]
        self.assertGreaterEqual(len(switches_before), 2)
        self.assertIsNot(switches_before[-1].args[0], False)
