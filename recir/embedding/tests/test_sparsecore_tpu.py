# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The SPARSECORE placement's graph wiring, against plain torch.

Traces a train step through TPUSparseArch (one SPARSECORE table with two
features, one REPLICATED table), installs the dispatches with the real
TPUSparseArchDispatcher, runs the graph eagerly and after
``partial_lower_xla``, and compares loss, dense params and the SparseCore table
after one step with the same model in plain torch (row-wise Adagrad on the
SparseCore table, SGD on everything else). The SparseCore tables are a numpy
stand-in that keeps the real gradient collection
(``SparseCoreRowwiseTables.backward``).
"""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import unittest
from types import SimpleNamespace
from typing import Any, cast, Dict, List, Mapping, Tuple
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import torch
import torch.nn as nn
import torch.utils._pytree as pytree
from functorch import make_fx
from jax.sharding import NamedSharding, PartitionSpec as P
from recir.backends.types import BackendType
from recir.compiler.tracing import _rematerialize_optimizer
from recir.embedding.backend import (
    ComputeKernel,
    SparseUpdatePlacement,
    TableOptimizer,
    TablePlan,
    TableSharding,
)
from recir.embedding.sparsecore_break import _expect_gradients
from recir.embedding.sparsecore_rowwise import _bag_index, SparseCoreRowwiseTables
from recir.embedding.tpu import (
    TPUEmbeddingBackend,
    TPUSparseArch,
    TPUSparseArchDispatcher,
)
from recir.lowering import companion as companion_lib
from recir.lowering.xla_lower import _gspmd_mesh, _XLAModule, partial_lower_xla
from recir.training.optim import warmup_lr
from recir.utils.compile import _enable_compile
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn.utils import stateless
from torchrec.modules.embedding_configs import (
    DataType,
    EmbeddingBagConfig,
    EmbeddingConfig,
    PoolingType,
)
from torchrec.modules.embedding_modules import EmbeddingCollection
from torchrec.optim.warmup import WarmupPolicy, WarmupStage
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

_LR, _EPS, _WD, _D, _CHIPS = 0.05, 0.001, 1e-8, 4, 8
_KEYS = ["f0", "f1", "f2"]
_SEQ = {"f0": 3, "f1": 2, "f2": 1}
_SPARSECORE_PLAN = TablePlan(
    TableSharding.ROWWISE, TableOptimizer.SPARSE, ComputeKernel.SPARSECORE
)


class _NumpySparseCore(SparseCoreRowwiseTables):
    """Row-wise Adagrad in numpy; ``backward`` is the real gradient collection."""

    def __init__(
        self, weights: Dict[str, np.ndarray], feature_table: Dict[str, str]
    ) -> None:
        self.w = {t: w.astype(np.float64) for t, w in weights.items()}
        self.m = {t: np.zeros(w.shape[0]) for t, w in weights.items()}
        self._feature_table = feature_table
        self._pending, self._step_inputs, self._expected = {}, None, None
        self.applied: List[List[int]] = []
        self.grad_types: set = set()
        self.grad_replicated: set = set()
        self.jax_sharding: Any = None
        self._host_ids: Dict[str, np.ndarray] = {}
        # Per pooled feature: each position's global bag, -1 for none.
        self._bag_of: Dict[str, np.ndarray] = {}
        self._bf16_features: set = set()
        self._programs: Dict[Any, Any] = {}
        self._overlap_done = False

    def lookup(
        self,
        host_ids: Dict[str, np.ndarray],
        bags: Any = None,
        weights: Any = None,
    ) -> List[Any]:
        self._step_inputs = ({f: (a.size, a.size) for f, a in host_ids.items()},)
        self._host_ids = host_ids
        self._pending = {}
        rows = []
        for f, a in host_ids.items():
            r = self.w[self._feature_table[f]][a]
            if f in (bags or {}):
                count = bags[f].size // _CHIPS
                local = _bag_index(bags[f], _CHIPS, a.size // _CHIPS).reshape(
                    _CHIPS, -1
                )
                bag_of = np.where(
                    local < count, local + count * np.arange(_CHIPS)[:, None], -1
                ).reshape(-1)
                self._bag_of[f] = bag_of
                pooled = np.zeros((bags[f].size, r.shape[1]))
                np.add.at(pooled, bag_of[bag_of >= 0], r[bag_of >= 0])
                r = pooled
            rows.append(r.astype(np.float32))
        if self.jax_sharding is None:
            return [torch.from_numpy(r) for r in rows]
        return [
            jax.device_put(r, self.jax_sharding).astype(
                jnp.bfloat16 if f in self._bf16_features else jnp.float32
            )
            for f, r in zip(host_ids, rows)
        ]

    def _apply(self, pending: Dict[int, Any]) -> None:
        self.applied.append(sorted(pending))
        self.grad_types |= {type(g).__name__ for g in pending.values()}
        self.grad_replicated |= {
            bool(getattr(g, "is_fully_replicated", False)) for g in pending.values()
        }
        for t, w in self.w.items():
            g = np.zeros_like(w)
            for i, (f, ids) in enumerate(self._host_ids.items()):
                if self._feature_table[f] == t and i in pending:
                    grad = np.asarray(pending[i], np.float64)
                    if f in self._bag_of:
                        bag_of = self._bag_of[f]
                        ids, grad = ids[bag_of >= 0], grad[bag_of[bag_of >= 0]]
                    np.add.at(g, ids, grad)
            rows = np.flatnonzero(np.any(g != 0, axis=1))
            self.m[t][rows] += np.mean(g[rows] ** 2, axis=1)
            w[rows] -= _LR * g[rows] / (np.sqrt(self.m[t][rows])[:, None] + _EPS)


class _OverlapSparseCore(_NumpySparseCore):
    """Hands the program that outputs its gradients a companion that returns
    them, and applies them from its result."""

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self._overlap_bwd = True
        self.companion_ran = False

    def overlap_companion(self, grad_indices: Tuple[int, ...]) -> Any:
        if self._step_inputs is None or self._overlap_done:
            return None
        self._overlap_done = True

        def on_result(grads: Any) -> None:
            self.companion_ran = True
            _NumpySparseCore._apply(self, dict(zip(grad_indices, grads)))
            self.applied.pop()  # Only the dispatch's own applies count.

        return companion_lib.Companion(
            key=("test-overlap", grad_indices),
            fn=lambda grads: tuple(g * 1 for g in grads),
            args=(),
            donate=(),
            out_shardings=None,
            on_result=on_result,
        )


class _Wrapper(nn.Module):
    def __init__(
        self, arch: TPUSparseArch, used: List[str], bf16: bool = False
    ) -> None:
        super().__init__()
        self.arch, self.lin, self.used = arch, nn.Linear(_D, _CHIPS), used
        self.bf16 = bf16

    def forward(self, values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        out = self.arch(KeyedJaggedTensor(keys=_KEYS, values=values, lengths=lengths))
        acts = [out[k].values() for k in self.used]
        if self.bf16:
            acts = [a.to(torch.bfloat16).float() for a in acts]
        return torch.stack(
            [self.lin(a).sum() * (i + 1) for i, a in enumerate(acts)]
        ).sum()


def _trace(
    wrapper: nn.Module,
    opt: torch.optim.Optimizer,
    values: torch.Tensor,
    lengths: torch.Tensor,
) -> Tuple[Any, List[Any]]:
    fake = FakeTensorMode()
    params = dict(wrapper.named_parameters(remove_duplicate=False))
    buffers = dict(wrapper.named_buffers(remove_duplicate=False))

    def fn(params, buffers, states, values, lengths):
        with (
            stateless._reparametrize_module(wrapper, {**params, **buffers}),
            _rematerialize_optimizer(opt, states, params),
        ):
            loss = wrapper(values, lengths)
            loss.backward()
            opt.step()
            return loss, params, buffers, states

    with fake, _enable_compile():
        gm = make_fx(fn, tracing_mode="fake")(
            params, buffers, {}, fake.from_tensor(values), fake.from_tensor(lengths)
        )
    return gm, pytree.tree_leaves([params, buffers, {}])


def _trace_forward(
    wrapper: nn.Module, values: torch.Tensor, lengths: torch.Tensor
) -> Tuple[Any, List[Any]]:
    """A forward-only graph, like the eval step compiled with the train step."""
    fake = FakeTensorMode()
    params = dict(wrapper.named_parameters(remove_duplicate=False))
    buffers = dict(wrapper.named_buffers(remove_duplicate=False))

    def fn(params, buffers, states, values, lengths):
        with (
            stateless._reparametrize_module(wrapper, {**params, **buffers}),
            torch.no_grad(),
        ):
            return wrapper(values, lengths), params, buffers, states

    with fake, _enable_compile():
        gm = make_fx(fn, tracing_mode="fake")(
            params, buffers, {}, fake.from_tensor(values), fake.from_tensor(lengths)
        )
    return gm, pytree.tree_leaves([params, buffers, {}])


def _run(
    used: List[str],
    lower: bool,
    bf16: bool = False,
    overlap: bool = False,
    with_eval: bool = False,
    pooled: bool = False,
) -> Dict[str, Any]:
    """``pooled``: "big" is sum-pooled, two bags per chip."""
    torch.manual_seed(0)
    tables = [
        (EmbeddingBagConfig if pooled else EmbeddingConfig)(
            num_embeddings=50,
            embedding_dim=_D,
            name="big",
            feature_names=["f0", "f1"],
            data_type=DataType.FP32,
        ),
        EmbeddingConfig(
            num_embeddings=16,
            embedding_dim=_D,
            name="rep",
            feature_names=["f2"],
            data_type=DataType.FP32,
        ),
    ]
    plans = {
        "big": _SPARSECORE_PLAN,
        "rep": TablePlan(TableSharding.REPLICATED, TableOptimizer.DENSE),
    }
    arch = TPUSparseArch(
        tables, _SEQ, world_size=_CHIPS, table_plans=plans, on_device_init=False
    )
    w0 = arch._sparsecore_host_weights["big"][:50].numpy().copy()
    sparsecore = (_OverlapSparseCore if overlap else _NumpySparseCore)(
        {"big": w0}, {"f0": "big", "f1": "big"}
    )
    arch.sparsecore = sparsecore
    wrapper = _Wrapper(arch, used, bf16)
    ref = {n: p.detach().clone() for n, p in wrapper.named_parameters()}
    # Citrine C2: foreach=True for the multi-tensor optimizer step
    opt = torch.optim.SGD(wrapper.parameters(), lr=_LR, foreach=True)
    rng = np.random.RandomState(1)
    ids = {
        "f0": rng.randint(0, 50, _CHIPS * 3),
        "f1": rng.randint(0, 50, _CHIPS * 2),
        "f2": rng.randint(0, 16, _CHIPS),
    }
    ids["f1"][0] = ids["f0"][0]  # one row shared by both features
    values = torch.from_numpy(np.concatenate([ids[k] for k in _KEYS])).long()
    lengths = torch.tensor([3] * _CHIPS + [2] * _CHIPS + [1] * _CHIPS)
    bag_lengths: Dict[str, np.ndarray] = {}
    if pooled:
        # Each chip's bags hold at most its positions; the rest are padding.
        bag_lengths = {
            "f0": np.array([[2, 1], [0, 3], [1, 1], [0, 0]] * 2),
            "f1": np.array([[1, 1], [2, 0], [0, 1], [1, 0]] * 2),
            "f2": np.array([[1, 0]] * _CHIPS),
        }
        lengths = torch.from_numpy(
            np.concatenate([bag_lengths[k].reshape(-1) for k in _KEYS])
        )
    dispatcher = TPUSparseArchDispatcher(
        input_kjt_keys=_KEYS, override_id=1, num_ranks=1, feature_seqlens=_SEQ
    )
    dispatcher.install_eager(wrapper)
    gm, flat_state = _trace(wrapper, opt, values, lengths)
    gm, _ = dispatcher.install_graph(gm, flat_state)
    if with_eval:
        eval_gm, eval_state = _trace_forward(wrapper, values, lengths)
        dispatcher.install_graph(eval_gm, eval_state)
    if lower:
        mesh, axis, _ = _gspmd_mesh(jax.devices(), len(jax.devices()))
        sparsecore.jax_sharding = NamedSharding(mesh, P(axis, None))
        gm.meta["gspmd_fsdp_axis_size"] = len(jax.devices())
        gm = partial_lower_xla(gm, backend_type=BackendType.XLA_GSPMD)
        for m in gm.modules():
            if isinstance(m, _XLAModule):
                m.keep_jax_output = True
    with torch.no_grad():
        loss, new_params, _, _ = gm(
            dict(wrapper.named_parameters()),
            dict(wrapper.named_buffers()),
            {},
            values,
            lengths,
        )
    new_params = {
        n: v if isinstance(v, torch.Tensor) else torch.from_numpy(np.asarray(v))
        for n, v in new_params.items()
    }

    big = torch.tensor(w0, dtype=torch.float64, requires_grad=True)
    p = {n: t.double().requires_grad_() for n, t in ref.items()}
    acts = {
        "f0": big[torch.from_numpy(ids["f0"])],
        "f1": big[torch.from_numpy(ids["f1"])],
        "f2": p["arch._dp_tables.rep"][torch.from_numpy(ids["f2"])],
    }
    if pooled:
        for k in ("f0", "f1"):
            per_chip = acts[k].reshape(_CHIPS, _SEQ[k], _D)
            acts[k] = torch.stack(
                [
                    per_chip[c, start : start + n].sum(0)
                    for c, chip in enumerate(bag_lengths[k])
                    for start, n in zip((0, chip[0]), chip)
                ]
            )
    if bf16:
        acts = {k: a.to(torch.bfloat16).double() for k, a in acts.items()}
    ref_loss = torch.stack(
        [
            (acts[k] @ p["lin.weight"].T + p["lin.bias"]).sum() * (i + 1)
            for i, k in enumerate(used)
        ]
    ).sum()
    ref_loss.backward()
    assert big.grad is not None
    g = big.grad.numpy()
    ref_params = {n: t if t.grad is None else t - _LR * t.grad for n, t in p.items()}
    rows = np.flatnonzero(np.any(g != 0, axis=1))
    m = np.zeros(50)
    m[rows] += np.mean(g[rows] ** 2, axis=1)
    ref_big = w0.astype(np.float64)
    ref_big[rows] -= _LR * g[rows] / (np.sqrt(m[rows])[:, None] + _EPS)
    return {
        "loss_err": abs(float(np.asarray(loss)) - float(ref_loss)),
        "dense_err": max(
            float((new_params[n].double() - ref_params[n]).abs().max()) for n in p
        ),
        "table_err": float(np.abs(sparsecore.w["big"] - ref_big).max()),
        "applied": sparsecore.applied,
        "grad_types": sparsecore.grad_types,
        "grad_replicated": sparsecore.grad_replicated,
        "bf16_features": sparsecore._bf16_features,
        "companion_ran": getattr(sparsecore, "companion_ran", None),
    }


class SparseCoreInGraphTest(unittest.TestCase):
    def _check(self, out: Dict[str, Any], applied: List[List[int]]) -> None:
        self.assertLess(out["loss_err"], 1e-4)
        self.assertLess(out["dense_err"], 1e-5)
        self.assertLess(out["table_err"], 1e-6)
        self.assertEqual(applied, out["applied"])

    def test_lowered_bf16_cast_moves_into_the_lookup(self) -> None:
        # The model only uses the SparseCore activations cast to bf16, so the
        # lookup returns them as bf16; the rep table's activation stays f32.
        out = _run(["f0", "f1", "f2"], lower=True, bf16=True)
        self._check(out, [[0, 1]])
        self.assertEqual(out["bf16_features"], {"f0", "f1"})

    def test_eager_step_matches_torch(self) -> None:
        self._check(_run(["f0", "f1", "f2"], lower=False), [[0, 1]])

    def test_forward_only_graph_keeps_the_expected_gradients(self) -> None:
        self._check(_run(["f0", "f1", "f2"], lower=False, with_eval=True), [[0, 1]])

    def test_eager_unused_feature_counts_as_zero_gradient(self) -> None:
        self._check(_run(["f0", "f2"], lower=False), [[0]])

    def test_lowered_step_matches_torch_and_keeps_gradients_on_device(self) -> None:
        out = _run(["f0", "f1", "f2"], lower=True)
        self._check(out, [[0, 1]])
        self.assertEqual({"ArrayImpl"}, out["grad_types"])
        self.assertEqual({False}, out["grad_replicated"])

    def test_lowered_overlap_runs_the_update_in_the_gradients_program(self) -> None:
        out = _run(["f0", "f1", "f2"], lower=True, overlap=True)
        # The dispatch then skips the update: `applied` stays empty.
        self._check(out, [])
        self.assertTrue(out["companion_ran"])

    def test_lowered_unused_feature_counts_as_zero_gradient(self) -> None:
        out = _run(["f0", "f2"], lower=True)
        self._check(out, [[0]])
        self.assertEqual({"ArrayImpl"}, out["grad_types"])

    def test_fp16_table_keeps_fp16_values(self) -> None:
        arch = TPUSparseArch(
            [
                EmbeddingConfig(
                    num_embeddings=50,
                    embedding_dim=_D,
                    name="big",
                    feature_names=["f0"],
                    data_type=DataType.FP16,
                )
            ],
            {"f0": 3},
            world_size=_CHIPS,
            table_plans={"big": _SPARSECORE_PLAN},
            on_device_init=False,
        )

        self.assertTrue(arch._sparsecore_tables[0].fp16)
        self.assertEqual(torch.float16, arch._sparsecore_host_weights["big"].dtype)

    def test_sparsecore_plan_needs_rowwise_and_the_sparse_optimizer(self) -> None:
        for sharding, optimizer in (
            (TableSharding.REPLICATED, TableOptimizer.SPARSE),
            (TableSharding.ROWWISE, TableOptimizer.DENSE),
        ):
            with self.subTest(sharding=sharding, optimizer=optimizer):
                with self.assertRaises(ValueError):
                    TablePlan(sharding, optimizer, ComputeKernel.SPARSECORE)

    def test_eager_pooled_step_matches_torch(self) -> None:
        self._check(_run(["f0", "f1", "f2"], lower=False, pooled=True), [[0, 1]])

    def test_lowered_pooled_step_matches_torch(self) -> None:
        self._check(_run(["f0", "f1", "f2"], lower=True, pooled=True), [[0, 1]])

    def test_mean_pooled_table_cannot_use_sparsecore(self) -> None:
        with self.assertRaisesRegex(ValueError, "pool by sum only"):
            TPUSparseArch(
                [
                    EmbeddingBagConfig(
                        num_embeddings=50,
                        embedding_dim=_D,
                        name="big",
                        feature_names=["f0"],
                        pooling=PoolingType.MEAN,
                    )
                ],
                {"f0": 3},
                world_size=_CHIPS,
                table_plans={"big": _SPARSECORE_PLAN},
                on_device_init=False,
            )

    @staticmethod
    def _setup_all_on_sparsecore(
        schedule: Any, grad_scale: float = 1.0
    ) -> Tuple[nn.Module, Any, Mapping[str, Any]]:
        tables = [
            EmbeddingConfig(
                num_embeddings=50,
                embedding_dim=_D,
                name="big",
                feature_names=["f0"],
                data_type=DataType.FP32,
            )
        ]
        model = nn.Module()
        model.collection = EmbeddingCollection(tables=tables)

        def builder(*args: Any) -> Any:
            raise AssertionError("no table is left for the sparse optimizer")

        backend = TPUEmbeddingBackend(
            "collection",
            builder,
            {"big": TablePlan(TableSharding.ROWWISE, TableOptimizer.SPARSE)},
            on_device_init=False,
            sparsecore_tables="all",
        )
        backend.set_feature_seqlens({"f0": 3})
        backend.set_sparse_grad_scale(grad_scale)
        with mock.patch.object(TPUSparseArch, "init_sparsecore") as init:
            setup = backend.setup(
                model,
                tables,
                # pyrefly: ignore[bad-argument-type]
                SimpleNamespace(
                    lr=_LR, eps=_EPS, weight_decay=_WD, lr_warmup_schedule=schedule
                ),
                torch.device("cpu"),
                _CHIPS,
            )
        return model, setup.sparse_runtime, init.call_args.kwargs

    def test_all_sparse_tables_on_sparsecore_need_no_sparse_optimizer(self) -> None:
        model, runtime, _ = self._setup_all_on_sparsecore(None)

        self.assertEqual(SparseUpdatePlacement.BACKEND_FUSED, runtime.placement)
        self.assertIsNone(runtime.optimizer)
        self.assertIs(model.get_buffer("_lr_sparse_buffer"), runtime.lr_buffer)

    def test_sparsecore_trains_with_the_sparse_grad_scale(self) -> None:
        _, _, init_kwargs = self._setup_all_on_sparsecore(None, grad_scale=0.5)

        self.assertEqual(0.5, init_kwargs["grad_scale"])

    def test_sparsecore_trains_with_the_sparse_weight_decay(self) -> None:
        _, _, init_kwargs = self._setup_all_on_sparsecore(None)

        self.assertEqual(_WD, init_kwargs["weight_decay"])

    def test_sparsecore_lr_follows_the_warmup_from_the_restored_iteration(
        self,
    ) -> None:
        schedule = [WarmupStage(policy=WarmupPolicy.LINEAR, max_iters=10, value=0.1)]
        model, _, init_kwargs = self._setup_all_on_sparsecore(schedule)
        lr = init_kwargs["lr"]
        cfg = SimpleNamespace(lr=_LR, lr_warmup_schedule=schedule)
        model.register_buffer("_lr_iter_buffer", torch.tensor(5), persistent=False)

        rates = [lr(), lr()]
        model.get_buffer("_lr_iter_buffer").fill_(100)
        rates.append(lr())

        # pyrefly: ignore[bad-argument-type]
        expected = [warmup_lr(cfg, i) for i in (5, 6, 7)]
        for got, want in zip(rates, expected):
            self.assertAlmostEqual(want, got)

    def test_all_selects_unpooled_rowwise_tables_on_the_sparse_optimizer(
        self,
    ) -> None:
        rowwise_sparse = TablePlan(TableSharding.ROWWISE, TableOptimizer.SPARSE)
        tables = [
            EmbeddingConfig(
                num_embeddings=50, embedding_dim=_D, name="a", feature_names=["fa"]
            ),
            EmbeddingConfig(
                num_embeddings=50, embedding_dim=_D, name="b", feature_names=["fb"]
            ),
            EmbeddingConfig(
                num_embeddings=16, embedding_dim=_D, name="rep", feature_names=["fr"]
            ),
            EmbeddingBagConfig(
                num_embeddings=50, embedding_dim=_D, name="pooled", feature_names=["fp"]
            ),
        ]
        plans = {
            "a": rowwise_sparse,
            "b": rowwise_sparse,
            "rep": TablePlan(TableSharding.REPLICATED, TableOptimizer.DENSE),
            "pooled": rowwise_sparse,
        }
        backend = TPUEmbeddingBackend(
            "collection",
            mock.Mock(),
            plans,
            on_device_init=False,
            sparsecore_tables="all",
        )

        backend._plan_sparsecore(tables)

        self.assertEqual(
            {
                "a": _SPARSECORE_PLAN,
                "b": _SPARSECORE_PLAN,
                "rep": plans["rep"],
                "pooled": rowwise_sparse,
            },
            backend._table_plans,
        )


class _StubSparseCore:
    def __init__(self) -> None:
        self.imported: Dict[str, np.ndarray] = {}

    def export_table(self, table: str, part: str) -> np.ndarray:
        return np.full((56, _D), 0.5, np.float32)

    def import_table(self, table: str, part: str, values: np.ndarray) -> None:
        self.imported[f"{table}/{part}"] = values


class SparseCoreCheckpointFormatTest(unittest.TestCase):
    _TABLES = [
        EmbeddingConfig(
            num_embeddings=50, embedding_dim=_D, name="a", feature_names=["fa"]
        ),
        EmbeddingConfig(
            num_embeddings=16, embedding_dim=_D, name="rep", feature_names=["fr"]
        ),
        EmbeddingConfig(
            num_embeddings=50, embedding_dim=_D, name="big", feature_names=["fb"]
        ),
        EmbeddingConfig(
            num_embeddings=50, embedding_dim=_D, name="c", feature_names=["fc"]
        ),
    ]

    def _arch(self, big: ComputeKernel) -> TPUSparseArch:
        rowwise = TablePlan(TableSharding.ROWWISE, TableOptimizer.SPARSE)
        plans = {
            "a": rowwise,
            "rep": TablePlan(TableSharding.REPLICATED, TableOptimizer.DENSE),
            "big": TablePlan(TableSharding.ROWWISE, TableOptimizer.SPARSE, big),
            "c": rowwise,
        }
        return TPUSparseArch(
            self._TABLES,
            {"fa": 1, "fr": 1, "fb": 1, "fc": 1},
            world_size=_CHIPS,
            table_plans=plans,
            on_device_init=False,
        )

    def test_optimizer_order_is_the_order_without_sparsecore(self) -> None:
        sparsecore = self._arch(ComputeKernel.SPARSECORE)
        ringshift = self._arch(ComputeKernel.RINGSHIFT)
        rowwise = TablePlan(TableSharding.ROWWISE, TableOptimizer.SPARSE)
        backend = TPUEmbeddingBackend(
            "x",
            mock.Mock(),
            {
                "a": rowwise,
                "rep": TablePlan(TableSharding.REPLICATED, TableOptimizer.DENSE),
                "big": rowwise,
                "c": rowwise,
            },
        )

        order = [
            name.split(".")[-1]
            for name in backend.embedding_named_parameters(ringshift)
        ]

        self.assertEqual(order, sparsecore.sparse_optimizer_order)
        self.assertEqual(["a", "big", "c"], order)

    def test_state_dict_saves_sparsecore_tables_as_rowwise_ones(self) -> None:
        arch = self._arch(ComputeKernel.SPARSECORE)
        stub = _StubSparseCore()
        arch.sparsecore = stub  # pyrefly: ignore[bad-assignment]

        state = arch.state_dict()

        self.assertIn("_sharded_tables.big", state)
        self.assertNotIn("_sparsecore_grad_anchor", state)
        self.assertEqual(
            set(self._arch(ComputeKernel.RINGSHIFT).state_dict()), set(state)
        )
        state["_sharded_tables.big"] = torch.full((56, _D), 2.0)
        arch.load_state_dict(state)
        np.testing.assert_array_equal(
            stub.imported["big/weights"], np.full((56, _D), 2.0)
        )

    def test_anchor_is_in_no_optimizer(self) -> None:
        arch = self._arch(ComputeKernel.SPARSECORE)
        backend = TPUEmbeddingBackend("x", mock.Mock(), {})
        backend._table_plans = {
            "a": TablePlan(TableSharding.ROWWISE, TableOptimizer.SPARSE),
            "rep": TablePlan(TableSharding.REPLICATED, TableOptimizer.DENSE),
            "big": _SPARSECORE_PLAN,
            "c": TablePlan(TableSharding.ROWWISE, TableOptimizer.SPARSE),
        }

        names = set(backend.dense_named_parameters(arch)) | set(
            backend.embedding_named_parameters(arch)
        )

        self.assertNotIn("_sparsecore_grad_anchor", names)


class PrefetchLookupsTest(unittest.TestCase):
    """Window stacks (RECIR_UVM=window) plan from prefetched ids: lookup ids that
    come from the graph are refused when the dispatch is installed, not after a
    timeout at the first lookup."""

    def test_window_stacks_refuse_lookup_ids_from_the_graph(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "RECIR_UVM=window"):
            TPUSparseArchDispatcher._prefetch_lookups(
                torch.fx.GraphModule(nn.Module(), torch.fx.Graph()),
                None,
                cast(Any, SimpleNamespace(needs_prefetch=True)),
                lambda *_: {},
            )

    def test_other_tables_accept_lookup_ids_from_the_graph(self) -> None:
        self.assertIsNone(
            TPUSparseArchDispatcher._prefetch_lookups(
                torch.fx.GraphModule(nn.Module(), torch.fx.Graph()),
                None,
                cast(Any, SimpleNamespace(needs_prefetch=False)),
                lambda *_: {},
            )
        )


def _break_graph(prefix: str, outputs: int, grads: List[int]) -> torch.fx.GraphModule:
    """A graph with break ``prefix``'s output markers and the backward markers
    of ``grads``."""
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    for i in range(outputs):
        graph.call_function(
            torch.ops.recir.mark_boundary.default, args=(x, f"{prefix}::output::{i}")
        )
    for i in grads:
        graph.call_function(
            torch.ops.recir.mark_boundary.default, args=(x, f"{prefix}::bwd::{i}")
        )
    graph.output(x)
    return torch.fx.GraphModule(nn.Module(), graph)


class ExpectGradientsTest(unittest.TestCase):
    def test_expects_the_outputs_with_a_backward_and_names_the_rest(self) -> None:
        sparsecore = mock.Mock()
        with self.assertLogs("recir.embedding.sparsecore_break", "WARNING") as logs:
            _expect_gradients(
                _break_graph("sc", 3, [2, 0]), "sc", sparsecore, ["a", "b", "c"]
            )
        sparsecore.expect_gradients.assert_called_once_with([0, 2])
        self.assertIn("['b']", logs.output[0])

    def test_a_graph_without_the_backward_keeps_the_expectation(self) -> None:
        sparsecore = mock.Mock()
        _expect_gradients(_break_graph("sc", 2, []), "sc", sparsecore, ["a", "b"])
        sparsecore.expect_gradients.assert_not_called()
