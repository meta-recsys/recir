# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Train a toy model with two MPZCH tables in one MC-EBC through RecIR's TBE
path and through TorchRec DMP, on one GPU and on two, and compare.

Both legs start from the same weights and MPZCH state and train on the same
rank-local batches under the same frozen wall clock. Each step looks up each
of its IDs once over all ranks and gives every bucket at most one ID: CUDA
remaps race for a bucket's slots, so two IDs in one bucket could take each
other's slot in one leg and not the other. Eval remaps read-only, so its batch
may hold any IDs.

The legacy compile path compiles no eval step, so a RecIR leg that evaluates
compiles its training and eval steps together with a backend that runs the
compiled graphs as they are.
"""

import copy
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, cast
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from fbgemm_gpu.split_embedding_configs import EmbOptimType, SparseType
from fbgemm_gpu.tbe.cache.cache_config import CacheAlgorithm
from recir.backends.base import Backend
from recir.compiler.runtime import COMPILED_OBJECT_KEY
from recir.distributed.parallel_mode import HybridParallel
from recir.ops.fake.managed_collision import patch_mc_ebc_for_tracing
from recir.tests.tbe_test_utils import tbe_sparse_transform_factory
from recir.training.compile import (
    build_default_pg_mesh,
    compile_hdp_step,
    compile_step,
    recir_train_step,
    RecirCompileSpec,
    RecirMode,
    TBESparseConfig,
)
from recir.training.embedding_plan import build_embedding_plan
from recir.training.optim import TensorLRRowWiseAdagrad
from torch.distributed._shard.sharded_tensor import ShardedTensor
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torchrec.distributed.comm_ops import get_gradient_division, set_gradient_division
from torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
from torchrec.distributed.mc_embeddingbag import (
    ManagedCollisionEmbeddingBagCollectionSharder,
)
from torchrec.distributed.mc_modules import ManagedCollisionCollectionSharder
from torchrec.distributed.model_parallel import DistributedModelParallel
from torchrec.distributed.planner import EmbeddingShardingPlanner, Topology
from torchrec.distributed.planner.types import ParameterConstraints
from torchrec.distributed.test_utils.test_sharding import copy_state_dict
from torchrec.distributed.types import (
    CacheParams,
    ModuleSharder,
    ShardingEnv,
    ShardingPlan,
    ShardingType,
)
from torchrec.modules import hash_mc_evictions
from torchrec.modules.embedding_configs import EmbeddingBagConfig
from torchrec.modules.embedding_modules import EmbeddingBagCollection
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
from torchrec.optim.optimizers import in_backward_optimizer_filter
from torchrec.sparse.jagged_tensor import JaggedTensor, KeyedJaggedTensor

# (name, rows, buckets): four slots per bucket.
_TABLES: tuple[tuple[str, int, int], ...] = (("table_0", 64, 16), ("table_1", 32, 8))
_FEATURES: list[str] = [f"feature_{index}" for index in range(len(_TABLES))]
# Its remap draws random numbers between `table_0`'s remap and reset, as in DMP.
_OPT_IN_TABLE: str = "table_1"
_DIM: int = 8
_TTL_HOURS: int = 2
_HOUR: int = 500_000
# Four steps fill every slot of `table_0`, one ID per bucket at a time; the
# last, past their TTL, replaces one ID in every bucket.
_EVICTING_HOURS: tuple[int, ...] = (_HOUR,) * 4 + (_HOUR + _TTL_HOURS + 1,)
_MPZCH_STATE: tuple[str, ...] = ("_hash_zch_identities", "_hash_zch_metadata")
_SPARSE_LR: float = 0.1
_DENSE_LR: float = 0.05
_EPS: float = 1.0e-8
# A cache too small for every row a run trains, so that some evicted rows are
# cached and some are not.
_CACHE_PARAMS: CacheParams = CacheParams(load_factor=0.5, algorithm=CacheAlgorithm.LRU)

# (values, lengths, labels)
_Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class _Location(Enum):
    HBM = "HBM"
    UVM_CACHING = "UVM_CACHING"


@dataclass(frozen=True)
class _PlanTable:
    """The table fields RecIR's embedding planner reads."""

    num_embeddings: int
    embedding_dim: int
    sharding: ShardingType = ShardingType.ROW_WISE
    location: _Location = _Location.HBM


class _ToyModel(nn.Module):
    """MPZCH tables pooled into a linear head with a BCE loss. The MPZCH
    modules are built on ``mpzch_device``, by default ``device``."""

    def __init__(
        self, device: torch.device, mpzch_device: torch.device | None = None
    ) -> None:
        super().__init__()
        tables = [
            EmbeddingBagConfig(
                name=name,
                embedding_dim=_DIM,
                num_embeddings=rows,
                feature_names=[feature],
            )
            for (name, rows, _), feature in zip(_TABLES, _FEATURES, strict=True)
        ]
        modules: dict[str, ManagedCollisionModule] = {
            name: HashZchManagedCollisionModule(
                zch_size=rows,
                device=mpzch_device or device,
                total_num_buckets=buckets,
                max_probe=rows // buckets,
                eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
                eviction_config=HashZchEvictionConfig(
                    features=[feature], single_ttl=_TTL_HOURS
                ),
                opt_in_prob=50 if name == _OPT_IN_TABLE else -1,
                percent_reserved_slots=25 if name == _OPT_IN_TABLE else 0,
            )
            for (name, rows, buckets), feature in zip(_TABLES, _FEATURES, strict=True)
        }
        self.mc_ebc = ManagedCollisionEmbeddingBagCollection(
            EmbeddingBagCollection(tables=tables, device=device),
            ManagedCollisionCollection(modules, tables),
        )
        self.head = nn.Linear(_DIM * len(_TABLES), 1, device=device)

    def forward(
        self, values: torch.Tensor, lengths: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        rows = labels.size(0)
        torch._check(lengths.size(0) == len(_FEATURES) * rows)
        features = KeyedJaggedTensor(
            keys=_FEATURES, values=values, lengths=lengths, stride=rows
        )
        pooled, _ = self.mc_ebc(features)
        logits = self.head(pooled.values()).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="sum")
        return loss.unsqueeze(0), {}


def _step_ids(step: int) -> list[torch.Tensor]:
    """The new IDs of step ``step`` for each table, one per bucket."""
    generator = torch.Generator().manual_seed(100 + step)
    return [
        torch.arange(buckets)
        + buckets * torch.randint(2**40, (buckets,), generator=generator)
        for _, _, buckets in _TABLES
    ]


def _batches(steps: int, device: torch.device) -> list[_Batch]:
    """Each step's batch on this rank, of ``2 + rank + step`` rows: the ranks
    split the step's IDs, each in a random bag."""
    rank, world_size = dist.get_rank(), dist.get_world_size()
    batches = []
    for step in range(steps):
        generator = torch.Generator().manual_seed(1000 * rank + step)
        rows = 2 + rank + step
        values, lengths = [], []
        for ids in _step_ids(step):
            share = ids[rank::world_size]
            bags = torch.randint(rows, (share.numel(),), generator=generator)
            values.append(share[bags.argsort()])
            lengths.append(torch.bincount(bags, minlength=rows))
        labels = torch.randint(2, (rows,), generator=generator).float()
        batches.append(
            (
                torch.cat(values).to(device),
                torch.cat(lengths).to(device),
                labels.to(device),
            )
        )
    return batches


def _joined(first: _Batch, second: _Batch) -> _Batch:
    """One batch of ``first``'s rows, then ``second``'s."""
    features = []
    for values, lengths, labels in (first, second):
        feature_lengths = lengths.view(len(_FEATURES), labels.numel())
        features.append(
            (values.split(feature_lengths.sum(dim=1).tolist()), feature_lengths)
        )
    (first_values, first_lengths), (second_values, second_lengths) = features
    return (
        torch.cat(
            [
                values
                for pair in zip(first_values, second_values, strict=True)
                for values in pair
            ]
        ),
        torch.cat((first_lengths, second_lengths), dim=1).flatten(),
        torch.cat((first[2], second[2])),
    )


def _eval_step(model: nn.Module, *batch: torch.Tensor) -> torch.Tensor:
    """``batch``'s loss in eval mode, which remaps MPZCH IDs read-only."""
    model.eval()
    try:
        with torch.no_grad():
            return model(*batch)[0]
    finally:
        model.train()


class _EagerBackend(Backend):
    """Runs the compiled FX graphs as they are."""

    def dispatch(self, gm: fx.GraphModule) -> nn.Module:
        return gm


class _Clock:
    """The eviction module's wall clock, at a settable hour."""

    def __init__(self) -> None:
        self.hour: int = _HOUR

    def time(self) -> float:
        return self.hour * 3600.0


@dataclass
class _Run:
    # Per step, the loss.
    losses: list[torch.Tensor]
    # The trained parameters and buffers by the model's FQNs.
    state: dict[str, torch.Tensor]
    # Row-wise Adagrad's sum by `{table weight FQN}.sum`, after the first step
    # and after the last.
    first_step_sums: dict[str, torch.Tensor]
    sums: dict[str, torch.Tensor]
    # This rank's MPZCH state after sharding, before the first step.
    initial_mpzch: dict[str, torch.Tensor]
    # The eval batch's loss after training, if evaluated.
    eval_loss: torch.Tensor | None = None


def _table_fqn(name: str) -> str:
    return f"mc_ebc._embedding_module.embedding_bags.{name}.weight"


def _mpzch_fqn(name: str, buffer: str) -> str:
    return f"mc_ebc._managed_collision_collection._managed_collision_modules.{name}.{buffer}"


def _mpzch_state_fqns() -> list[str]:
    return [
        _mpzch_fqn(name, buffer) for name, _, _ in _TABLES for buffer in _MPZCH_STATE
    ]


def _train_recir(
    model: _ToyModel,
    batches: Sequence[_Batch],
    hours: Sequence[int],
    device: torch.device,
    sharding_plan: ShardingPlan,
    location: _Location,
    eval_batch: _Batch | None = None,
) -> _Run:
    """Train ``model`` through RecIR's TBE path on the legacy compile path,
    without Inductor, with DMP's ``sharding_plan`` and its cache settings. With
    ``eval_batch``, compile an eval step with the training step and evaluate it
    an hour after training."""
    patch_mc_ebc_for_tracing(model)
    world_size = dist.get_world_size()
    plan = build_embedding_plan(
        model,
        {name for name, _, _ in _TABLES},
        world_size=world_size,
        embedding_tables={
            name: _PlanTable(num_embeddings=rows, embedding_dim=_DIM, location=location)
            for name, rows, _ in _TABLES
        },
        sharding_plan=sharding_plan,
    )
    sparse_opt = TensorLRRowWiseAdagrad(
        [model.get_parameter(fqn) for fqn in plan.param_fqns],
        lr_tensor=torch.tensor(_SPARSE_LR),
        eps=_EPS,
        weight_decay=0.0,
        stochastic_rounding=False,
    )
    dense_opt = torch.optim.SGD(
        [
            parameter
            for fqn, parameter in model.named_parameters()
            if parameter.requires_grad and fqn not in plan.param_fqns
        ],
        lr=_DENSE_LR,
        foreach=True,
    )
    clock = _Clock()
    eval_runner = None
    with patch.object(hash_mc_evictions, "time", clock):
        if eval_batch is None:
            runner = compile_hdp_step(
                model,
                dense_opt,
                sparse_opt,
                batches[0],
                RecirCompileSpec(
                    mode=RecirMode.HDP_GPU,
                    device=device,
                    world_size=world_size,
                    rank=dist.get_rank(),
                    embedding_plan=plan,
                    use_legacy_compile=True,
                    tbe_sparse_config=TBESparseConfig(),
                ),
                flatten_batch=lambda batch, global_loss_denom: batch,
            )
        else:
            parallel_mode = HybridParallel(
                dense_style="replicate",
                embedding_plan=plan,
                sparse_transform_factory=tbe_sparse_transform_factory(plan),
            )
            parallel_mode._mesh = build_default_pg_mesh(
                device.type, world_size, dist.get_rank()
            )
            runner, eval_runner = compile_step(
                recir_train_step,
                model,
                (dense_opt, sparse_opt),
                batches[0],
                parallel_mode=parallel_mode,
                backend=_EagerBackend(),
                global_loss_denom=False,
                flatten_batch=lambda batch, global_loss_denom: batch,
                eval_step_fn=_eval_step,
            )
        compiled = runner.__dict__[COMPILED_OBJECT_KEY]
        initial_state = _recir_state(compiled)[0]
        initial_mpzch = {
            name: initial_state[name].clone() for name in _mpzch_state_fqns()
        }
        losses, first_step_sums = [], {}
        torch.manual_seed(7)
        for batch, hour in zip(batches, hours, strict=True):
            clock.hour = hour
            losses.append(runner(model, dense_opt, sparse_opt, *batch)[0])
            if not first_step_sums:
                first_step_sums = {
                    name: tensor.clone()
                    for name, tensor in _recir_state(compiled)[1].items()
                }
        eval_loss = None
        if eval_runner is not None:
            trained = _model_state(compiled, model)
            clock.hour = hours[-1] + 1
            eval_loss = eval_runner(model, *cast(_Batch, eval_batch))
            # Eval reads the state that training left and changes none of it.
            for name, tensor in _model_state(compiled, model).items():
                if not torch.equal(tensor, trained[name]):
                    raise AssertionError(f"Eval changed {name}.")
    state, sums = _trained_state(compiled, model)
    return _Run(losses, state, first_step_sums, sums, initial_mpzch, eval_loss)


def _trained_state(
    compiled: Any, model: _ToyModel
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """``_recir_state``, with each table's rows from the model's state dict,
    which writes the rows a UVM_CACHING cache holds back first, as DMP's
    does."""
    state, sums = _recir_state(compiled)
    model_state = model.state_dict()
    tables = {_table_fqn(name): model_state[_table_fqn(name)] for name, _, _ in _TABLES}
    return state | tables, sums


def _model_state(compiled: Any, model: _ToyModel) -> dict[str, torch.Tensor]:
    """A copy of the model's state, tables and MPZCH state included, and of
    row-wise Adagrad's sums. The TBE group's own state also counts lookups, as
    DMP's TBE does, in eval too."""
    state, sums = _trained_state(compiled, model)
    return {
        name: tensor.clone()
        for name, tensor in (state | sums).items()
        if not name.startswith("_recir_tbe")
    }


def _recir_state(
    compiled: Any,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """The compiled step's state and row-wise Adagrad sums by FQN. State FQNs
    are pytree paths into [params_and_buffers, optimizer_states]."""
    state, sums = {}, {}
    for path, tensor in zip(
        compiled.state_manager.state_fqns, compiled.flat_state, strict=True
    ):
        if match := re.fullmatch(r"\[0\]\['(.+)'\]", path):
            state[match.group(1)] = tensor
        elif match := re.fullmatch(r"\[1\]\['(.+)'\]\['sum'\]", path):
            sums[f"{match.group(1)}.sum"] = tensor
    return state, sums


def _dmp_sharders() -> list[ModuleSharder[nn.Module]]:
    fused_params = {
        "optimizer": EmbOptimType.EXACT_ROWWISE_ADAGRAD,
        "learning_rate": _SPARSE_LR,
        "eps": _EPS,
        "stochastic_rounding": False,
        "output_dtype": SparseType.FP32,
    }
    return [
        cast(
            ModuleSharder[nn.Module],
            ManagedCollisionEmbeddingBagCollectionSharder(
                EmbeddingBagCollectionSharder(fused_params=fused_params),
                ManagedCollisionCollectionSharder(),
            ),
        )
    ]


def _dmp_plan(model: _ToyModel, location: _Location) -> ShardingPlan:
    """DMP's plan: the MPZCH tables row-wise, with the fused kernel of their
    ``location``."""
    pg = dist.GroupMember.WORLD
    assert pg is not None
    world_size = dist.get_world_size()
    cached = location == _Location.UVM_CACHING
    kernel = (
        EmbeddingComputeKernel.FUSED_UVM_CACHING
        if cached
        else EmbeddingComputeKernel.FUSED
    )
    planner = EmbeddingShardingPlanner(
        topology=Topology(
            world_size=world_size, local_world_size=world_size, compute_device="cuda"
        ),
        constraints={
            name: ParameterConstraints(
                sharding_types=[ShardingType.ROW_WISE.value],
                compute_kernels=[kernel.value],
                cache_params=_CACHE_PARAMS if cached else None,
            )
            for name, _, _ in _TABLES
        },
    )
    return planner.collective_plan(model, _dmp_sharders(), pg)


def _train_dmp(
    model: _ToyModel,
    batches: Sequence[_Batch],
    hours: Sequence[int],
    device: torch.device,
    sharding_plan: ShardingPlan,
    eval_batch: _Batch | None = None,
) -> _Run:
    """Train ``model`` with TorchRec DMP on ``sharding_plan``, with fused
    row-wise Adagrad and sparse gradients summed over ranks. Then evaluate
    ``eval_batch``, if given, an hour after training."""
    initial_state = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }
    pg = dist.GroupMember.WORLD
    assert pg is not None
    dmp = DistributedModelParallel(
        model,
        env=ShardingEnv.from_process_group(pg),
        plan=sharding_plan,
        sharders=_dmp_sharders(),
        device=device,
    )
    # DMP rebuilds MPZCH modules built on `meta` with empty state.
    copy_state_dict(
        dmp.state_dict(),
        initial_state,
        exclude_predfix=[
            name for name, value in initial_state.items() if value.is_meta
        ],
    )
    initial_mpzch = {
        name: _dmp_state(dmp)[name].clone() for name in _mpzch_state_fqns()
    }
    dense_opt = torch.optim.SGD(
        [
            parameter
            for _, parameter in in_backward_optimizer_filter(dmp.named_parameters())
            if parameter.requires_grad
        ],
        lr=_DENSE_LR,
        foreach=True,
    )
    clock = _Clock()
    losses, first_step_sums = [], {}
    gradient_division = get_gradient_division()
    set_gradient_division(False)
    torch.manual_seed(7)
    try:
        with patch.object(hash_mc_evictions, "time", clock):
            for batch, hour in zip(batches, hours, strict=True):
                clock.hour = hour
                dense_opt.zero_grad()
                loss, _ = dmp(*batch)
                loss.sum().backward()
                dense_opt.step()
                losses.append(loss.detach())
                if not first_step_sums:
                    first_step_sums = {
                        name: sum_.clone() for name, sum_ in _dmp_sums(dmp).items()
                    }
            eval_loss = None
            if eval_batch is not None:
                clock.hour = hours[-1] + 1
                eval_loss = _eval_step(dmp, *eval_batch)
    finally:
        set_gradient_division(gradient_division)
    return _Run(
        losses,
        _dmp_state(dmp),
        first_step_sums,
        _dmp_sums(dmp),
        initial_mpzch,
        eval_loss,
    )


def _dmp_state(dmp: DistributedModelParallel) -> dict[str, torch.Tensor]:
    """DMP's parameters and buffers by the model's FQNs, this rank's shards."""
    return {
        name: _local(value)
        for name, value in dmp.state_dict().items()
        if isinstance(value, (torch.Tensor, ShardedTensor))
    }


def _local(value: torch.Tensor | ShardedTensor) -> torch.Tensor:
    return value.local_shards()[0].tensor if isinstance(value, ShardedTensor) else value


def _dmp_sums(dmp: DistributedModelParallel) -> dict[str, torch.Tensor]:
    """Row-wise Adagrad sums by `{table weight FQN}.sum`: fused TBE state is
    keyed `{table}.momentum1`."""
    return {
        f"{fqn}.sum": _local(value)
        for fqn, state in dmp.fused_optimizer.state_dict()["state"].items()
        for name, value in state.items()
        if name.endswith(".momentum1")
    }


def _prefill(model: _ToyModel, step: int) -> None:
    """Store step ``step``'s IDs, one per bucket, in the unsharded MPZCH modules
    an hour before training, as eager steps before compiling would."""
    modules = model.mc_ebc._managed_collision_collection._managed_collision_modules
    clock = _Clock()
    clock.hour = _HOUR - 1
    with patch.object(hash_mc_evictions, "time", clock):
        for (name, _, _), ids in zip(_TABLES, _step_ids(step), strict=True):
            values = ids.to(model.head.weight.device)
            cast(ManagedCollisionModule, modules[name]).remap(
                {name: JaggedTensor(values=values, lengths=torch.ones_like(values))}
            )


def _check_parity(
    test: DTensorTestBase,
    *,
    mpzch_on_meta: bool = False,
    prefill: bool = False,
    check_eval: bool = False,
    location: _Location = _Location.HBM,
) -> None:
    """Train five steps that make every bucket of `table_0` evict an ID; with
    ``prefill``, three steps without evictions from MPZCH state that each rank
    filled with other IDs. With ``mpzch_on_meta``, the MPZCH modules are built
    on `meta`, and each leg creates each rank's state empty, at its local
    size. ``check_eval`` then evaluates the last batch's
    IDs, stored, and new ones in both legs. The tables are stored in
    ``location``."""
    device = torch.device(f"cuda:{test.rank}")
    torch.manual_seed(0)
    model = _ToyModel(
        device, mpzch_device=torch.device("meta") if mpzch_on_meta else None
    )
    if prefill:
        # Each rank's row block of the state comes from its own copy, in both
        # legs, as its rows do.
        _prefill(model, test.rank)
    state_names = {
        name for name, _ in model.named_parameters(remove_duplicate=False)
    } | {name for name, _ in model.named_buffers(remove_duplicate=False)}
    reference = copy.deepcopy(model)
    hours = (_HOUR,) * 3 if prefill else _EVICTING_HOURS
    batches = _batches(len(hours), device)
    eval_batch = None
    if check_eval:
        eval_batch = _joined(batches[-1], _batches(len(hours) + 1, device)[-1])

    sharding_plan = _dmp_plan(reference, location)
    expected = _train_dmp(reference, batches, hours, device, sharding_plan, eval_batch)
    run = _train_recir(
        model, batches, hours, device, sharding_plan, location, eval_batch
    )

    # Both legs shard the same MPZCH state; a prefilled one keeps its IDs.
    for name in _mpzch_state_fqns():
        initial, expected_initial = (
            run.initial_mpzch[name],
            expected.initial_mpzch[name],
        )
        test.assertTrue(torch.equal(initial, expected_initial), name)
        if prefill and name.endswith("_hash_zch_identities"):
            test.assertTrue((initial >= 0).any(), name)
    # Besides the model's state, the compiled step holds its TBE group's.
    test.assertEqual(
        {name for name in run.state if not name.startswith("_recir_tbe")},
        state_names,
    )
    for step, (loss, expected_loss) in enumerate(
        zip(run.losses, expected.losses, strict=True)
    ):
        torch.testing.assert_close(loss, expected_loss, msg=f"step {step} loss")
    if check_eval:
        torch.testing.assert_close(run.eval_loss, expected.eval_loss, msg="eval loss")
    for sums, expected_sums in (
        (run.first_step_sums, expected.first_step_sums),
        (run.sums, expected.sums),
    ):
        test.assertEqual(set(sums), set(expected_sums))
        for name, sum_ in sums.items():
            torch.testing.assert_close(
                sum_.flatten(), expected_sums[name].flatten(), msg=name
            )
    for name, rows, buckets in _TABLES:
        torch.testing.assert_close(
            run.state[_table_fqn(name)], expected.state[_table_fqn(name)], msg=name
        )
        for buffer in _MPZCH_STATE:
            fqn = _mpzch_fqn(name, buffer)
            test.assertTrue(torch.equal(run.state[fqn], expected.state[fqn]), fqn)
        # Each stored ID sits in a slot of its bucket, `ID % buckets`, which
        # this rank owns.
        identities = run.state[_mpzch_fqn(name, "_hash_zch_identities")].flatten()
        slots = rows // buckets
        slot_buckets = (
            test.rank * (identities.numel() // slots)
            + torch.arange(identities.numel(), device=identities.device) // slots
        )
        stored = identities >= 0
        test.assertTrue(bool(stored.any()), name)
        test.assertTrue(
            torch.equal((identities % buckets)[stored], slot_buckets[stored]), name
        )
    if not prefill:
        # Every bucket of `table_0` on this rank took one ID in the last step,
        # evicting an expired one. IDs that do not opt in take no slot of
        # `table_1`.
        name, rows, buckets = _TABLES[0]
        metadata = run.state[_mpzch_fqn(name, "_hash_zch_metadata")]
        refreshed = int((metadata == _EVICTING_HOURS[-1] + _TTL_HOURS).sum())
        test.assertEqual(refreshed, metadata.numel() // (rows // buckets))


class MPZCHDMPParityOneGPUTest(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 1

    @skip_if_lt_x_gpu(1)
    @with_comms
    def test_evicted_rows_restart_as_in_dmp(self) -> None:
        _check_parity(self)

    @skip_if_lt_x_gpu(1)
    @with_comms
    def test_evicted_cached_rows_restart_as_in_dmp(self) -> None:
        _check_parity(self, location=_Location.UVM_CACHING)

    @skip_if_lt_x_gpu(1)
    @with_comms
    def test_eval_remaps_read_only_as_dmp(self) -> None:
        _check_parity(self, check_eval=True)

    @skip_if_lt_x_gpu(1)
    @with_comms
    def test_eval_of_cached_tables_remaps_read_only_as_dmp(self) -> None:
        _check_parity(self, check_eval=True, location=_Location.UVM_CACHING)


class MPZCHDMPParityTwoGPUTest(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 2

    @skip_if_lt_x_gpu(2)
    @with_comms
    def test_modules_built_on_meta_evict_as_in_dmp(self) -> None:
        _check_parity(self, mpzch_on_meta=True)

    @skip_if_lt_x_gpu(2)
    @with_comms
    def test_evicted_cached_rows_restart_as_in_dmp(self) -> None:
        _check_parity(self, location=_Location.UVM_CACHING)

    @skip_if_lt_x_gpu(2)
    @with_comms
    def test_prefilled_state_of_each_rank_trains_as_dmp(self) -> None:
        # A rank that started from rank 0's identities would fail.
        _check_parity(self, prefill=True)

    @skip_if_lt_x_gpu(2)
    @with_comms
    def test_eval_remaps_read_only_as_dmp(self) -> None:
        _check_parity(self, check_eval=True)

    @skip_if_lt_x_gpu(2)
    @with_comms
    def test_eval_of_cached_tables_remaps_read_only_as_dmp(self) -> None:
        _check_parity(self, check_eval=True, location=_Location.UVM_CACHING)
