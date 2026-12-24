# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import tempfile
import unittest
from collections.abc import Callable
from copy import deepcopy
from datetime import timedelta
from functools import partial
from unittest.mock import patch

import recir
import torch
import torch.distributed as dist
from parameterized import parameterized
from recir.compiler import tracing
from recir.ops.fake.kjt import patch_ebc_for_tracing, patch_ec_for_tracing
from recir.region_transforms import core
from recir.region_transforms.recompute import RecomputeTransform
from recir.region_transforms.tbe_sparse_embedding import TBESparseEmbeddingTransform
from recir.tests.test_utils import _NoopBackend
from recir.training.compile import (
    compile_hdp_step,
    RecirCompileSpec,
    RecirMode,
    TBESparseConfig,
)
from tensordict import TensorDict
from torch import nn
from torch.distributed.tensor import DeviceMesh
from torch.testing._internal.distributed.fake_pg import FakeStore
from torchrec.modules.embedding_configs import (
    EmbeddingBagConfig,
    EmbeddingConfig,
    PoolingType,
)
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    EmbeddingCollection,
)
from torchrec.optim.rowwise_adagrad import RowWiseAdagrad
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


class _Model(nn.Module):
    def __init__(self, *, weighted: bool = False, mixed: bool = False) -> None:
        super().__init__()
        tables = [EmbeddingConfig(name="history", embedding_dim=4, num_embeddings=16)]
        if mixed:
            tables.insert(
                0,
                EmbeddingConfig(
                    name="replica",
                    feature_names=["right"],
                    embedding_dim=4,
                    num_embeddings=16,
                ),
            )
        self.ec = EmbeddingCollection(
            tables=tables,
            need_indices=True,
        )
        self.ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name="shared",
                    embedding_dim=4,
                    num_embeddings=16,
                    feature_names=["left", "right"],
                    pooling=PoolingType.SUM,
                ),
                EmbeddingBagConfig(
                    name="avg",
                    embedding_dim=4,
                    num_embeddings=16,
                    pooling=PoolingType.SUM if weighted else PoolingType.MEAN,
                ),
            ],
            is_weighted=weighted,
        )
        self.extra_use: str | None = None

    def forward(
        self, values: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.extra_use == "permute":
            order = torch.tensor([2, 3, 0, 1], dtype=torch.int32, device=values.device)
            permuted, values, _ = torch.ops.fbgemm.permute_2D_sparse_data(
                order, lengths.view(4, -1), values, None, None
            )
            lengths = permuted.flatten()
        features = KeyedJaggedTensor(
            keys=["right", "history", "avg", "left"],
            values=values,
            lengths=lengths,
            weights=values.float() / 10 if self.ebc.is_weighted() else None,
        )
        # Neither invocation order nor KJT order matches registration order.
        pooled = self.ebc(features).values()
        if self.extra_use == "known_counts":
            # Like DLRMv3, the producer already knows the exact token budget.
            n = values.shape[0]
            features = KeyedJaggedTensor(
                keys=["history", "other"],
                values=torch.cat((values, values[:2])),
                lengths=torch.stack(
                    (torch.ones_like(lengths[:1]) * n, torch.ones_like(lengths[:1]) * 2)
                ).flatten(),
                length_per_key=[n, 2],
            )
        sequence = self.ec(features)
        if "right" in sequence:
            pooled = pooled + sequence["right"].values().sum()
        history = sequence["history"]
        if (
            self.extra_use == "known_counts"
            and history.values().shape[0] != values.shape[0]
        ):
            raise ValueError("EC lost the producer's token count")
        if self.extra_use == "repeat":
            pooled = pooled + self.ebc(features).values()
        elif self.extra_use == "direct_read":
            pooled = pooled + self.ec.embeddings["history"](values).sum()
        return pooled, history.values(), history.lengths(), history.weights()


class _TrainModule(nn.Module):
    def __init__(self, sparse: _Model) -> None:
        super().__init__()
        self.sparse = sparse
        self.dense = nn.Linear(12, 1)

    def forward(
        self, values: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        features = KeyedJaggedTensor(
            keys=["right", "history", "avg", "left"], values=values, lengths=lengths
        )
        pooled = self.sparse.ebc(features).values()
        history = self.sparse.ec(features)["history"].values()
        loss = self.dense(pooled).square().sum() + history.square().sum()
        return loss, {"pooled": pooled, "history": history}


def _step(
    model: _Model,
    optimizer: RowWiseAdagrad,
    values: torch.Tensor,
    lengths: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    optimizer.zero_grad()
    pooled, history, sizes, ids = model(values, lengths)
    (pooled.square().sum() + history.square().sum()).backward()
    optimizer.step()
    return pooled.detach(), history.detach(), sizes, ids


_REPLICATED = frozenset(
    {"ec.embeddings.replica.weight", "ebc.embedding_bags.avg.weight"}
)


def _compile(
    model: _Model, explicit_backend: bool, replicated: frozenset[str] = frozenset()
) -> Callable[..., tuple[torch.Tensor, ...]]:
    plan = recir.EmbeddingShardingPlan(
        sharding_map={
            name: recir.EmbeddingShardingType.ROW_WISE
            for name, _ in model.named_parameters()
            if name not in replicated
        }
    )
    mode = recir.HybridParallel(
        dense_style="replicate",
        embedding_plan=plan,
        sparse_transform_factory=partial(
            TBESparseEmbeddingTransform,
            embedding_plan=plan,
            stochastic_rounding=False,
            use_index_dedup=False,  # FBGEMM's dedup kernel is CUDA only.
        ),
    )
    mode._mesh = DeviceMesh("cpu", list(range(dist.get_world_size())))
    return recir.compile(
        parallel_mode=mode, backend=_NoopBackend() if explicit_backend else None
    )(_step)


def _check_distributed(
    rank: int,
    path: str,
    batches: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    mixed: bool,
) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{path}/store",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        torch.manual_seed(0)
        model = _Model(mixed=mixed)
        reference = deepcopy(model)
        opt = RowWiseAdagrad(model.parameters(), lr=0.1, eps=1e-8)
        ref_opt = RowWiseAdagrad(reference.parameters(), lr=0.1, eps=1e-8)
        replicated = _REPLICATED if mixed else frozenset()
        step = _compile(model, True, replicated)
        empty = tuple(t[:0] for t in batches[0])
        for pair in (batches, batches[::-1], (empty, batches[1])):
            actual = step(model, opt, *pair[rank])
            ref_opt.zero_grad()
            expected = [reference(*batch) for batch in pair]
            torch.testing.assert_close(actual, expected[rank])
            torch.stack(
                [x.square().sum() for result in expected for x in result[:2]]
            ).sum().backward()
            # Replicated parameters average rank gradients. TBE sums them.
            for name in replicated:
                grad = reference.get_parameter(name).grad
                assert grad is not None
                grad.div_(2)
            ref_opt.step()
            for name, weight in reference.named_parameters():
                trained = model.get_parameter(name)
                if trained.requires_grad != (name in replicated):
                    raise AssertionError(f"Unexpected optimizer ownership: {name}")
                acc = ref_opt.state[weight]["sum"]
                expected_weight = (
                    weight if name in replicated else weight.chunk(2)[rank]
                )
                expected_acc = acc if name in replicated else acc.chunk(2)[rank]
                torch.testing.assert_close(trained, expected_weight, msg=name)
                torch.testing.assert_close(
                    opt.state[trained]["sum"], expected_acc, msg=name
                )
    finally:
        dist.destroy_process_group()


class TBESingleTraceTest(unittest.TestCase):
    def setUp(self) -> None:
        dist.init_process_group(backend="fake", store=FakeStore(), rank=0, world_size=1)
        self.addCleanup(dist.destroy_process_group)
        torch.manual_seed(0)
        self.model = _Model()
        self.optimizer = RowWiseAdagrad(self.model.parameters(), lr=0.1, eps=1e-8)
        self.batches = (
            (
                torch.tensor([1, 2, 3, 4, 5, 6, 7, 1, 9, 10]),
                torch.tensor([0, 2, 1, 2, 2, 0, 2, 1]),
            ),
            (
                torch.tensor([2, 8, 11, 4, 5, 12, 13, 6, 7, 14, 1, 9]),
                torch.tensor([1, 2, 0, 0, 1, 3, 0, 2, 1, 1, 0, 1]),
            ),
        )

    def _assert_sparse_state(
        self,
        model: _Model,
        opt: RowWiseAdagrad,
        reference: _Model,
        ref_opt: RowWiseAdagrad,
    ) -> None:
        for name, expected in reference.named_parameters():
            weight = model.get_parameter(name)
            torch.testing.assert_close(weight, expected, msg=name)
            torch.testing.assert_close(
                opt.state[weight]["sum"], ref_opt.state[expected]["sum"], msg=name
            )

    @parameterized.expand(
        [("default",), ("replicated",), ("recompute",), ("regather",), ("combined",)]
    )
    def test_only_dense_transforms_trace_a_forward(self, case: str) -> None:
        model = _TrainModule(self.model)
        reference = deepcopy(model)
        ref_optimizer = RowWiseAdagrad(reference.sparse.parameters(), lr=0.1, eps=1e-8)
        ref_dense = torch.optim.SGD(reference.dense.parameters(), lr=0.1, foreach=True)
        patch_ec_for_tracing(model)
        patch_ebc_for_tracing(model)
        forward = self.model.ec.forward
        plan = recir.EmbeddingShardingPlan(
            sharding_map={
                f"sparse.{name}": recir.EmbeddingShardingType.ROW_WISE
                for name, _ in self.model.named_parameters()
            }
        )
        spec = RecirCompileSpec(
            mode=RecirMode.HDP_GPU,
            device=torch.device("cpu"),
            embedding_plan=recir.EmbeddingShardingPlan()
            if case == "replicated"
            else plan,
            use_legacy_compile=case in ("default", "recompute"),
            tbe_sparse_config=TBESparseConfig(),
            dense_style="fully_shard"
            if case in ("regather", "combined")
            else "replicate",
            region_transforms=[RecomputeTransform({"dense"})]
            if case in ("recompute", "combined")
            else [],
        )
        # Citrine C2: multi-tensor SGD for the dense parameters.
        dense = torch.optim.SGD(model.dense.parameters(), lr=0.1, foreach=True)
        with (
            patch.object(
                tracing,
                "_discover_called_modules",
                wraps=tracing._discover_called_modules,
            ) as discover,
            patch.object(core, "make_fx", wraps=core.make_fx) as inner,
            patch.object(tracing, "make_fx", wraps=tracing.make_fx) as outer,
            patch(
                "recir.training.compile.InductorBackend", return_value=_NoopBackend()
            ),
        ):
            step = compile_hdp_step(
                model,
                dense,
                self.optimizer,
                self.batches[0],
                spec,
                flatten_batch=lambda batch, global_loss_denom: batch,
            )
            for batch in self.batches:
                actual = step(model, dense, self.optimizer, *batch)
                ref_optimizer.zero_grad()
                ref_dense.zero_grad()
                expected = reference(*batch)
                torch.testing.assert_close(actual, expected)
                expected[0].backward()
                ref_optimizer.step()
                ref_dense.step()
                self._assert_sparse_state(
                    self.model, self.optimizer, reference.sparse, ref_optimizer
                )
        needs_forward = case in ("recompute", "regather", "combined")
        self.assertEqual(discover.call_count, int(needs_forward))
        self.assertEqual(inner.call_count, int(needs_forward))
        self.assertEqual(
            hasattr(model, "_recir_tbe_sparse_groups"), case != "replicated"
        )
        outer.assert_called_once()
        self.assertIs(self.model.ec.forward, forward)

    def test_collection_adapters_accept_tensordict(self) -> None:
        # Construct nested tensors outside FX, as a batch producer would.
        features = TensorDict()
        for i, key in enumerate(("right", "history", "avg", "left")):
            features[key] = torch.nested.nested_tensor_from_jagged(
                torch.tensor([i, i + 1]), offsets=torch.tensor([0, 2, 2])
            )
        pooled = self.model.ebc(features).values()
        history = self.model.ec(features)["history"].values()
        transform = TBESparseEmbeddingTransform(
            set(dict(self.model.named_parameters())), DeviceMesh("cpu", [0]), self.model
        )
        with transform.prepare_after_shard(self.model, [self.optimizer]):
            torch.testing.assert_close(self.model.ebc(features).values(), pooled)
            torch.testing.assert_close(
                self.model.ec(features)["history"].values(), history
            )

    def test_checkpoint_cannot_replay_a_stateful_lookup(self) -> None:
        model = _TrainModule(self.model)
        patch_ec_for_tracing(model)
        patch_ebc_for_tracing(model)
        plan = recir.EmbeddingShardingPlan(
            sharding_map={
                f"sparse.{name}": recir.EmbeddingShardingType.ROW_WISE
                for name, _ in self.model.named_parameters()
            }
        )
        spec = RecirCompileSpec(
            mode=RecirMode.HDP_GPU,
            device=torch.device("cpu"),
            embedding_plan=plan,
            use_legacy_compile=True,
            tbe_sparse_config=TBESparseConfig(),
            region_transforms=[RecomputeTransform({"sparse.ebc"})],
        )
        dense = torch.optim.SGD(model.dense.parameters(), lr=0.1, foreach=True)
        with self.assertRaisesRegex(NotImplementedError, "one .*tbe_forward"):
            compile_hdp_step(
                model,
                dense,
                self.optimizer,
                self.batches[0],
                spec,
                flatten_batch=lambda batch, global_loss_denom: batch,
            )
        self.assertFalse(hasattr(model, "_recir_tbe_sparse_groups"))
        self.assertEqual(
            set(self.optimizer.param_groups[0]["params"]), set(self.model.parameters())
        )

    def test_rejects_unsupported_optimizer_before_sharding(self) -> None:
        self.optimizer.param_groups[0]["weight_decay"] = 0.1
        with (
            patch.object(recir.HybridParallel, "shard_params") as shard,
            self.assertRaisesRegex(NotImplementedError, "weight_decay"),
        ):
            _compile(self.model, True)(self.model, self.optimizer, *self.batches[0])
        shard.assert_not_called()

    @parameterized.expand([("custom",), ("wrapped",), ("hook",), ("tied",)])
    def test_rejects_unsupported_tables_before_sharding(self, case: str) -> None:
        tables = self.model.ec.embeddings
        if case == "custom":
            original = self.model.ec.forward
            self.model.ec.forward = lambda features: original(features)
        elif case == "wrapped":
            tables["history"] = nn.Sequential(tables["history"])
        elif case == "tied":
            self.model.alias = tables["history"]
        else:
            tables["history"].register_forward_hook(lambda *args: None)
        params = dict(self.model.named_parameters())
        with (
            patch.object(recir.HybridParallel, "shard_params") as shard,
            self.assertRaisesRegex(NotImplementedError, "custom|Nonstandard|tied"),
        ):
            _compile(self.model, True)(self.model, self.optimizer, *self.batches[0])
        shard.assert_not_called()
        self.assertEqual(params, dict(self.model.named_parameters()))
        self.assertFalse(hasattr(self.model, "_recir_tbe_sparse_groups"))

    @parameterized.expand([("sharded", False), ("mixed", True)])
    def test_route_in_call_order_across_uneven_ranks(
        self, _name: str, mixed: bool
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(
                _check_distributed, args=(directory, self.batches, mixed), nprocs=2
            )

    @parameterized.expand([("unpatched",), ("permute",), ("known_counts",)])
    def test_producer_sizes_match_eager(self, case: str) -> None:
        self.model.extra_use = case
        reference = deepcopy(self.model)
        optimizer = RowWiseAdagrad(reference.parameters(), lr=0.1, eps=1e-8)
        step = _compile(self.model, True)
        for batch in self.batches:
            actual = step(self.model, self.optimizer, *batch)
            expected = _step(reference, optimizer, *batch)
            torch.testing.assert_close(actual, expected)
            self._assert_sparse_state(self.model, self.optimizer, reference, optimizer)
        self.assertTrue(hasattr(self.model, "_recir_tbe_sparse_groups"))
        self.assertNotIn("forward", vars(self.model.ec))
        self.assertNotIn("forward", vars(self.model.ebc))

    @parameterized.expand([("repeat", "repeated"), ("direct_read", "Unclaimed read")])
    def test_rejects_extra_uses_and_restores_model(
        self, extra_use: str, message: str
    ) -> None:
        self.model.extra_use = extra_use
        step = _compile(self.model, True)
        with self.assertRaisesRegex(NotImplementedError, message):
            step(self.model, self.optimizer, *self.batches[0])
        self.assertFalse(hasattr(self.model, "_recir_tbe_sparse_groups"))
        self.assertNotIn("forward", vars(self.model.ec))
        self.assertNotIn("forward", vars(self.model.ebc))
        parameters = set(self.model.parameters())
        self.assertEqual(set(self.optimizer.param_groups[0]["params"]), parameters)
        self.assertEqual(set(self.optimizer.state), parameters)
