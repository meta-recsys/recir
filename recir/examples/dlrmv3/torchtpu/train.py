# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""DLRMv3 training on TorchTPU with recir (DataParallel + TorchTPUBackend).

One process per TPU device, as on GPU: each process runs the compiled recir
step on its own device and dense gradients are averaged with collectives in
the step. The embedding tables, chosen with ``--sparse_backend``:

* ``host`` (the default): torchrec on the host CPUs (``recir.embedding`` cpu
  backend, row-wise sharded over the processes with gloo) behind a graph break;
* ``sparsecore``: on the TPU SparseCores, with torchrec's SparseCore modules
  (``recir.embedding.torchtpu_sparsecore``). The lookup and the row-wise
  Adagrad update are in the compiled step; only the ids are preprocessed on the
  host, on a prefetch thread.

The dense model takes the vanilla TorchTPU trainer's (``vanilla_train.py``)
options, so the two train the same model: ``--dense_dtype bf16`` (the default)
runs the trunk under TorchTPU bf16 autocast, ``--attention_backend pallas``
swaps in recir's packed Pallas HSTU kernels (``attention.py``) and
``--activation_checkpointing 1`` recomputes each HSTU layer in backward with
recir's ``RecomputeTransform``, its dropout keyed on the in-graph step counter;
with it, ``--fused_hstu 1`` runs each layer's input projection and output
prologue as recir's fused Pallas kernels (``fused_hstu.py``).
``--profile_steps N`` records steps ``--profile_from`` + 1 to ``--profile_from`` + N
with TorchTPU's profiler, an XPlane per rank under ``--profile_dir``.

    python -m recir.examples.dlrmv3.torchtpu.train --dataset debug --num_train_batches 10

Started without torchrun, the module relaunches itself under torchrun with
``--nproc_per_node`` processes (default 8: every device of a v7x host). Logs
``epoch E step N loss X (Y ms/step)`` every ``--log_every`` steps and the mean
step time over ``--window A,B``.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import functools
import importlib
import itertools
import logging
import os
import sys
import time
from typing import Any, Dict, Generator, Iterable, List, Optional, Sequence, Tuple

# TorchTPU's launch environment has to be set before its runtime loads, so torch
# must not autoload it.
if __name__ == "__main__" and os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") != "0":
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    os.execvpe(sys.orig_argv[0], sys.orig_argv, os.environ)

# JAX is imported for the gr op bootstrap but must leave the TPU to TorchTPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.utils._pytree as pytree
from generative_recommenders.common import HammerKernel, set_dev_mode
from generative_recommenders.dlrm_v3.utils import MetricsLogger
from generative_recommenders.modules.stu import STULayer, STUStack
from recir.backends.torchtpu import TorchTPUBackend
from recir.distributed.parallel_mode import DataParallel
from recir.embedding.backend import EmbeddingBackend
from recir.embedding.cpu import CPUSparseArchDispatcher
from recir.examples.dlrmv3.common.config import DLRMv3TrainConfig, parse_config
from recir.examples.dlrmv3.common.data import (
    make_dataset,
    make_train_eval_loaders,
    TokenBudgetBatch,
    TokenBudgetCollate,
)
from recir.examples.dlrmv3.common.metrics import (
    log_metrics,
    make_metrics,
    update_metrics,
)
from recir.examples.dlrmv3.common.model import (
    DlrmV3TrainModule,
    EMBEDDING_COLLECTION_FQN,
    FeatureLayout,
)
from recir.examples.dlrmv3.common.steps import eval_step, flatten_batch
from recir.examples.dlrmv3.torchtpu import attention, fused_hstu, recompute, tpu_kernels
from recir.examples.dlrmv3.torchtpu.vanilla_train import make_profiler
from recir.examples.dlrmv3.tpu.embedding_backends import (
    build_embedding_backend,
    SPARSE_ARCH_OVERRIDE_ID,
)
from recir.region_transforms.recompute import RecomputeTransform
from recir.training import (  # tpu_runtime also registers gr/fbgemm ops
    torchtpu_runtime,
    tpu_runtime,
)
from recir.training.compile import (
    build_default_pg_mesh,
    compile_step,
    LR_ITER_BUFFER,
    recir_train_step,
)
from recir.training.compiled_module import RecirCompiledModuleBase
from recir.training.optim import prime_optimizer_state
from recir.training.setup import setup_dense_optimizer_and_warmup
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

logger: logging.Logger = logging.getLogger(__name__)

_MODULE = "recir.examples.dlrmv3.torchtpu.train"
_STU_LAYERS_FQN = "model._hstu_transducer._stu_module._stu_layers"

StepResult = Tuple[torch.Tensor, Dict[str, torch.Tensor]]


@functools.cache
def _sc() -> Any:
    """recir's SparseCore collection (``recir.embedding.torchtpu_sparsecore``)
    and torchrec's SparseCore modules (``torchrec.experimental.torch_tpu``),
    which are not in Buck: imported on first use, so ``--sparse_backend host``
    runs without them."""
    return argparse.Namespace(
        embeddings=importlib.import_module("recir.embedding.torchtpu_sparsecore"),
        dataloader=importlib.import_module(
            "torchrec.experimental.torch_tpu.datasets.dataloader"
        ),
        utils=importlib.import_module("torchrec.experimental.torch_tpu.modules.utils"),
    )


@dataclasses.dataclass(frozen=True)
class _AlignedFeatureLayout(FeatureLayout):
    """A layout whose batch rows are a multiple of ``row_multiple``: torchrec's
    SparseCore preprocessing splits a device's rows evenly over its SparseCores."""

    row_multiple: int = 1

    def dummy_rows(self, real_rows: int) -> int:
        base = super().dummy_rows(real_rows)
        rem = (real_rows + base) % self.row_multiple
        return base + (self.row_multiple - rem) % self.row_multiple


def _sc_kjt_for_batch(
    batch: TokenBudgetBatch, module: DLRMv3TorchTPUTrainModule
) -> KeyedJaggedTensor:
    """The batch's ids as one CPU KJT for SparseCore preprocessing, without the
    token-budget dummy rows."""
    real_rows = module._real_rows
    total_rows = int(batch.uih_lengths.shape[0])
    if (
        real_rows is not None
        and 0 < real_rows < total_rows
        and total_rows == module.layout.rows(real_rows)
    ):
        real_lens = batch.uih_lengths[:real_rows]
        real_tokens = int(real_lens.sum().item())
        uih, cand = module._kjts(
            batch.uih_seq[:real_tokens],
            real_lens,
            batch.ctx[:real_rows],
            batch.cand[:real_rows],
        )
        return KeyedJaggedTensor.concat([uih, cand])
    return KeyedJaggedTensor.concat(
        list(module._kjts(batch.uih_seq, batch.uih_lengths, batch.ctx, batch.cand))
    )


def _preprocess_sc_batch(
    batch: TokenBudgetBatch, module: DLRMv3TorchTPUTrainModule, sc_ec: Any
) -> Any:
    """A CPU batch with its ids preprocessed for the SparseCores, as torchrec's
    ``SparseCoreBatch``."""
    sc_inputs = sc_ec.preprocessor(_sc_kjt_for_batch(batch, module))
    for t in sc_inputs.table_tensors.values():
        t.lengths = {}
    return _sc().dataloader.SparseCoreBatch(
        dense_features=batch, sparse_features=sc_inputs, labels=None
    )


def _sync_torchrec_metrics(
    metrics: MetricsLogger,
    mode: str,
    losses: Optional[torch.Tensor],
    task_names: List[str],
) -> Dict[str, float]:
    """Sync and compute torchrec's metrics without torchmetrics' frozen-dataclass
    wrap, and log them to TensorBoard."""
    computed: Dict[str, float] = {}
    for metric in metrics.all_metrics[mode]:
        with metric.sync_context(
            dist_sync_fn=metric.dist_sync_fn,
            should_sync=metric._to_sync,
            should_unsync=metric._should_unsync,
        ):
            reports = (
                metric.local_compute()
                if (metric._my_rank == 0 or metric._compute_on_all_ranks)
                else []
            )
            for report in reports:
                vals = report.value.detach().cpu().clone()
                for i, task_name in enumerate(metrics.task_names):
                    key = f"metric/{report.metric_prefix}{report.name}/{task_name}"
                    computed[key] = float(vals[i].item())
    if metrics.tb_logger is not None:
        step = metrics.global_step[mode]
        for k, v in computed.items():
            metrics.tb_logger.add_scalar(f"{mode}/{k}", v, global_step=step)
        if losses is not None:
            for i, name in enumerate(task_names):
                metrics.tb_logger.add_scalar(
                    f"{mode}/losses/{name}",
                    float(losses[i].detach().cpu().item()),
                    global_step=step,
                )
    return computed


def _sc_prefetch(
    loader: Iterable[TokenBudgetBatch],
    module: DLRMv3TorchTPUTrainModule,
    sc_ec: Any,
    device: torch.device,
    max_steps: Optional[int],
) -> Generator[Any, None, None]:
    """``loader``'s batches with their ids preprocessed on a background thread
    (torchrec's ``PrefetchDataLoader``), as ``SparseCoreBatch``es on ``device``."""
    tuples = ((b, None, _sc_kjt_for_batch(b, module)) for b in loader)
    dataloader = _sc().dataloader
    with dataloader.PrefetchDataLoader(
        tuples, sc_ec.preprocessor, device, max_steps=max_steps, queue_size=3
    ) as prefetched:
        for dense, _, sc_inputs in prefetched:
            yield dataloader.SparseCoreBatch(
                dense_features=dense, sparse_features=sc_inputs, labels=None
            )


class DLRMv3TorchTPUTrainModule(DlrmV3TrainModule):
    """``DlrmV3TrainModule`` with its trunk under TorchTPU bf16 autocast
    (``DlrmHSTU``'s own autocast is CUDA-only). Under ``--sparse_backend
    sparsecore`` the step's SparseCore CSR tensors follow the batch tensors and
    are bound to the SparseCore collection for the forward."""

    def __init__(
        self,
        *args: Any,
        real_rows: Optional[int] = None,
        bf16_trunk: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        # Rows without the token-budget dummy rows; read by `_sc_kjt_for_batch`.
        self._real_rows = real_rows
        self._bf16_trunk = bf16_trunk

    def forward(
        self,
        uih_seq: torch.Tensor,
        uih_lengths: torch.Tensor,
        ctx: torch.Tensor,
        cand: torch.Tensor,
        cand_weight: torch.Tensor,
        *sc_tensors: torch.Tensor,
    ) -> StepResult:
        with contextlib.ExitStack() as stack:
            if sc_tensors:
                sc_ec: Any = self.get_submodule(EMBEDDING_COLLECTION_FQN)
                stack.enter_context(sc_ec.bind_step_inputs(sc_tensors))
            stack.enter_context(
                torch.autocast(
                    uih_seq.device.type,
                    dtype=torch.bfloat16,
                    enabled=self._bf16_trunk,
                )
            )
            return super().forward(uih_seq, uih_lengths, ctx, cand, cand_weight)


def _keyed_dropout_layer_forward(
    layer: STULayer,
    salt: int,
    owner: nn.Module,
    world: int,
    *args: Any,
    **kwargs: Any,
) -> torch.Tensor:
    # Read at call time: tracing swaps the module's buffers for graph inputs.
    step = getattr(owner, LR_ITER_BUFFER).to(torch.int32)
    seed = step * world + owner.get_buffer("dropout_rank")
    return recompute.train_forward(layer, salt, seed, *args, **kwargs)


def recompute_stu_layers(
    module: DlrmV3TrainModule, rank: int, world: int
) -> RecomputeTransform:
    """Recompute every HSTU layer of ``module`` in backward.

    A recomputed ``F.dropout`` would draw a new mask, so each layer's output
    dropout is keyed instead (``recompute.keyed_dropout``) on (step, rank,
    layer): the step is the warmup counter the compiled step advances
    (``LR_ITER_BUFFER``), the rank a per-process buffer, so every rank traces
    the same graph.
    """
    stack = module.model._hstu_transducer._stu_module
    if not isinstance(stack, STUStack):
        raise TypeError(f"expected an STUStack, got {type(stack).__name__}")
    module.register_buffer(
        "dropout_rank", torch.tensor(rank, dtype=torch.int32), persistent=False
    )
    fqns = set()
    for salt, layer in enumerate(stack._stu_layers):
        if not isinstance(layer, STULayer):
            raise TypeError(f"expected an STULayer, got {type(layer).__name__}")
        layer.forward = functools.partial(
            _keyed_dropout_layer_forward, layer, salt, module, world
        )
        fqns.add(f"{_STU_LAYERS_FQN}.{salt}")
    return RecomputeTransform(fqns)


def _place_dense(model: nn.Module, device: torch.device, host_prefix: str) -> None:
    """Move every parameter and buffer outside ``host_prefix`` to ``device``.

    A TorchTPU tensor cannot be swapped into a CPU parameter (``param.data =``),
    so each parameter is replaced by a new one; ``moved`` keeps shared
    parameters shared.
    """
    moved: Dict[int, nn.Parameter] = {}
    for name, module in model.named_modules():
        if name == host_prefix or name.startswith(host_prefix + "."):
            continue
        for key, param in list(module._parameters.items()):
            if param is None:
                continue
            if id(param) not in moved:
                moved[id(param)] = nn.Parameter(
                    param.detach().to(device), requires_grad=param.requires_grad
                )
            module._parameters[key] = moved[id(param)]
        for key, buf in list(module._buffers.items()):
            if buf is not None:
                module._buffers[key] = buf.to(device)


class HostTablesStep(RecirCompiledModuleBase):
    """The compiled step with the tables in torchrec on the host CPUs."""

    def __init__(
        self,
        model: nn.Module,
        dense_opt: torch.optim.Optimizer,
        dispatchers: List[Any],
        parallel_mode: DataParallel,
        trace_batch: TokenBudgetBatch,
        region_transforms: Sequence[Any],
        fused_opt: Any,
        sparse_lr_buffer: Optional[torch.Tensor],
    ) -> None:
        super().__init__()
        self._model = model
        self._dense_opt = dense_opt
        self._dispatchers = dispatchers
        self._parallel_mode = parallel_mode
        self._trace_batch = trace_batch
        self._region_transforms = region_transforms
        self._fused_opt = fused_opt
        self._sparse_lr_buffer = sparse_lr_buffer

    def _build_compiled_step(self, first_batch: Any) -> Any:
        return compile_step(
            recir_train_step,
            self._model,
            (self._dense_opt,),
            self._trace_batch,
            parallel_mode=self._parallel_mode,
            backend=TorchTPUBackend(),
            dispatchers=self._dispatchers,
            region_transforms=self._region_transforms,
            flatten_batch=flatten_batch,
        )

    def _run_step(self, compiled_step: Any, batch: TokenBudgetBatch) -> StepResult:
        self._push_sparse_lr()
        result = compiled_step(self._model, self._dense_opt, *batch.flat())
        return pytree.tree_map_only(torch.Tensor, lambda t: t.detach().cpu(), result)

    def _push_sparse_lr(self) -> None:
        """Send the current sparse LR into the host tables' fused optimizer."""
        if self._fused_opt is None or self._sparse_lr_buffer is None:
            return
        lr = float(self._sparse_lr_buffer.item())
        for group in self._fused_opt.param_groups:
            group["lr"] = lr
        self._fused_opt.zero_grad()


class SparseCoreStep:
    """The compiled train and eval steps with the tables on the SparseCores."""

    def __init__(
        self,
        module: nn.Module,
        dense_opt: torch.optim.Optimizer,
        sc_module: Any,
        runners: Tuple[Any, Any],
        device: torch.device,
    ) -> None:
        self.module = module
        self.dense_opt = dense_opt
        self.sc_module = sc_module
        self._train_runner, self._eval_runner = runners
        self.device = device

    def _flat(self, batch: Any) -> Tuple[torch.Tensor, ...]:
        dense: Any = batch.dense_features
        if dense.uih_seq.device != self.device:
            batch = batch.to(self.device)
        dense = batch.dense_features
        return (
            *dense.flat(),
            *self.sc_module.flatten_preprocessed(batch.sparse_features),
        )

    def __call__(self, batch: Any) -> StepResult:
        return self._train_runner(self.module, self.dense_opt, *self._flat(batch))

    def evaluate(self, batch: Any) -> Dict[str, torch.Tensor]:
        _, named = self._eval_runner(self.module, *self._flat(batch))
        return named


class TorchTPUTrainer:
    def __init__(
        self,
        cfg: DLRMv3TrainConfig,
        args: argparse.Namespace,
        rank: int,
        world: int,
        device: torch.device,
    ) -> None:
        self.cfg = cfg
        self.rank = rank
        self.world = world
        self.device = device
        self.sparsecore = args.sparse_backend == "sparsecore"
        self.hstu = cfg.hstu_config()
        self.tables = cfg.embedding_tables()
        self.layout: FeatureLayout = cfg.layout(self.hstu)
        if self.sparsecore:
            # Brings up the TPU runtime, whose device properties give the count.
            torch.zeros(1, device=device)
            num_sc = _sc().utils.get_num_sc_per_device()
            if num_sc <= 0:
                raise ValueError(
                    "No SparseCores detected; set NUM_SC_PER_DEVICE or run on TPU"
                )
            # torchrec's SparseCore preprocessing splits rows evenly over them.
            self.layout = _AlignedFeatureLayout(
                **dataclasses.asdict(self.layout), row_multiple=num_sc
            )
        self.task_names: List[str] = [t.task_name for t in self.hstu.multitask_configs]
        set_dev_mode(True)
        torch.manual_seed(cfg.seed)
        self.module = DLRMv3TorchTPUTrainModule(
            self.hstu,
            self.tables,
            self.layout,
            kernel=HammerKernel.PYTORCH,
            bf16_training=cfg.bf16_training,
            real_rows=cfg.batch_size,
            bf16_trunk=cfg.bf16_training,
        )
        self.region_transforms: List[RecomputeTransform] = (
            [recompute_stu_layers(self.module, rank, world)]
            if args.activation_checkpointing
            else []
        )

    def _parallel_mode(self) -> DataParallel:
        # DlrmV3TrainModule normalizes its losses per row, so each process's
        # gradient is a local mean and the processes' gradients are averaged
        # ("sum" loss reduction -> "avg" gradient reduction).
        mode = DataParallel(
            "replicate",
            loss_reduction="sum",
            num_ranks=self.world,
            num_processes=self.world,
            device_type=self.device.type,
        )
        if self.sparsecore:
            # The SparseCore step's collectives run on TorchTPU's process group.
            mesh = build_default_pg_mesh(self.device.type, self.world, self.rank)
            mode._device_mesh = mesh
            mode._process_mesh = mesh
        return mode

    def build_host(self, trace_batch: TokenBudgetBatch) -> HostTablesStep:
        """Tables in torchrec on the host CPUs, behind a graph break."""
        backend: EmbeddingBackend = build_embedding_backend("cpu", self.tables)
        setup = backend.setup(
            self.module,
            list(self.tables.values()),
            self.cfg.sparse_optimizer(),
            torch.device("cpu"),
            self.world,
        )
        assert isinstance(setup.model, DlrmV3TrainModule)
        model = setup.model
        _place_dense(model, self.device, EMBEDDING_COLLECTION_FQN)
        sparse_rt = setup.sparse_runtime
        # The warmup schedule runs in the graph; HostTablesStep copies the
        # sparse LR it computes into the host tables' fused optimizer.
        sparse_lr_buffer = (
            torch.zeros((), dtype=torch.float32, device=self.device)
            if sparse_rt.fused_optimizer is not None
            else None
        )
        # Placement replaced the dense parameters; the optimizer takes the new ones.
        placed = dict(model.named_parameters())
        dense_opt, _ = setup_dense_optimizer_and_warmup(
            model,
            [placed[name] for name in setup.dense_named_parameters],
            self.cfg.dense_optimizer(),
            self.device,
            sparse_cfg=sparse_rt.config if sparse_lr_buffer is not None else None,
            sparse_lr_buffer=sparse_lr_buffer,
        )
        keys, cached = model.sparse_io_shapes(self.cfg.batch_size)
        dispatchers = [
            CPUSparseArchDispatcher(
                cached_output=cached,
                input_kjt_keys=keys,
                embedding_collection_fqn=EMBEDDING_COLLECTION_FQN,
                override_id=SPARSE_ARCH_OVERRIDE_ID,
                trace_device=self.device,
            )
        ]
        model.train()
        return HostTablesStep(
            model,
            dense_opt,
            dispatchers,
            self._parallel_mode(),
            trace_batch.to(self.device),
            self.region_transforms,
            sparse_rt.fused_optimizer,
            sparse_lr_buffer,
        )

    def build_sparsecore(
        self,
        trace_batch: TokenBudgetBatch,
        calibration_batches: Sequence[TokenBudgetBatch],
    ) -> SparseCoreStep:
        """Tables on the SparseCores, looked up and updated in the step."""
        sparse_cfg = self.cfg.sparse_optimizer()
        sc_mod = _sc().embeddings.install_sparsecore_embeddings(
            self.module,
            EMBEDDING_COLLECTION_FQN,
            list(self.tables.values()),
            sparse_cfg,
            rows=self.layout.rows(self.cfg.batch_size),
            feature_totals=self.layout.feature_totals(self.cfg.batch_size),
            world_size=self.world,
            device=self.device,
            # torch-tpu 0.3.0's activation unstack leaves the activations in a
            # SparseCore layout the dense program cannot take ("SparseCore
            # layout not allowed"); the plain view/transpose path needs no
            # relayout.
            use_custom_embedding_formatting=False,
        )
        sc_mod.update_preprocessing_parameters(
            [
                _sc_kjt_for_batch(b, self.module)
                for b in (trace_batch, *calibration_batches)
            ]
        )
        if self.rank == 0:
            logger.info(
                "calibrated SparseCore capacities (max_ids, max_unique): %s",
                {
                    s.stack_name: (
                        s.max_ids_per_partition,
                        s.max_unique_ids_per_partition,
                    )
                    for s in sc_mod.sc_ec.stacked_configs
                },
            )
        dense_params = [
            p
            for name, p in self.module.named_parameters()
            if not name.startswith(f"{EMBEDDING_COLLECTION_FQN}.")
        ]
        dense_opt, _ = setup_dense_optimizer_and_warmup(
            self.module,
            dense_params,
            self.cfg.dense_optimizer(),
            self.device,
            sparse_cfg=sparse_cfg,
            sparse_lr_buffer=sc_mod.lr_buffer,
        )
        self.module.train()
        prime_optimizer_state(dense_opt)
        sc_trace = _preprocess_sc_batch(trace_batch, self.module, sc_mod).to(
            self.device
        )
        os.environ.setdefault("TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS", "0")
        runners = compile_step(
            recir_train_step,
            self.module,
            (dense_opt,),
            sc_trace,
            parallel_mode=self._parallel_mode(),
            backend=TorchTPUBackend(),
            region_transforms=self.region_transforms,
            global_loss_denom=False,
            flatten_batch=lambda b, *, global_loss_denom=False: (
                *b.dense_features.flat(),
                *sc_mod.flatten_preprocessed(b.sparse_features),
            ),
            eval_step_fn=eval_step,
        )
        step = SparseCoreStep(self.module, dense_opt, sc_mod, runners, self.device)
        # The first call compiles; it trains on the trace batch.
        step(sc_trace)
        return step


def _sync_metrics_on_tpu(metrics: MetricsLogger) -> None:
    """All-gather metric states on TorchTPU when there is no gloo group."""
    if not dist.is_initialized() or str(dist.get_backend()) not in (
        "tpu",
        "tpu_dist",
    ):
        return

    def sync(r: torch.Tensor, group: Optional[Any] = None) -> List[torch.Tensor]:
        g = torch.get_device_module("tpu").ops.all_gather_dim(
            r.to("tpu").unsqueeze(0), 0, group
        )
        return list(g.to(r.device).unbind(0))

    for mode_metrics in metrics.all_metrics.values():
        for m in mode_metrics:
            m.dist_sync_fn = sync


def _log_metrics(
    trainer: TorchTPUTrainer,
    metrics: MetricsLogger,
    mode: str,
    losses: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Sync and compute ``mode``'s metrics (and log them to TensorBoard)."""
    if trainer.sparsecore:
        return _sync_torchrec_metrics(metrics, mode, losses, trainer.task_names)
    results = log_metrics(metrics, mode, losses, trainer.task_names)
    return {k: float(v) for k, v in results.items()}


class StepLog:
    """``epoch E step N loss X (Y ms/step)`` with train metrics every
    ``log_every`` steps, and the mean step time over ``window`` (steps A,B)."""

    def __init__(
        self,
        trainer: TorchTPUTrainer,
        metrics: MetricsLogger,
        window: str,
    ) -> None:
        self.trainer = trainer
        self.metrics = metrics
        self.stamps: Dict[int, Optional[float]] = dict.fromkeys(
            int(x) for x in window.split(",")
        )
        self.t_last: float = time.perf_counter()

    def after(self, step: int, epoch: int, result: StepResult) -> None:
        cfg, rank = self.trainer.cfg, self.trainer.rank
        if step in self.stamps:
            torch.accelerator.synchronize()
            self.stamps[step] = time.perf_counter()
        if step % cfg.log_every != 0:
            return
        losses, named = result
        cpu_losses = losses.detach().cpu()
        cpu_named = {k: v.detach().cpu() for k, v in named.items()}
        layout = self.trainer.layout
        update_metrics(self.metrics, cpu_named, layout.num_candidates, "train")
        logged = _log_metrics(self.trainer, self.metrics, "train", cpu_losses)
        now = time.perf_counter()
        if rank == 0:
            logger.info(
                "epoch %d step %d loss %.5f (%.1f ms/step) metrics=%s",
                epoch,
                step,
                float(cpu_losses.sum()),
                1000.0 * (now - self.t_last) / cfg.log_every,
                {k: round(v, 4) for k, v in logged.items()},
            )
        self.t_last = now

    def log_window(self) -> None:
        (lo, t_lo), (hi, t_hi) = sorted(self.stamps.items())
        if self.trainer.rank != 0 or t_lo is None or t_hi is None:
            return
        ms = 1000.0 * (t_hi - t_lo) / (hi - lo)
        rows = self.trainer.cfg.batch_size * self.trainer.world
        logger.info(
            "window steps %d-%d: %.2f ms/step, %.0f real rows/s",
            lo,
            hi,
            ms,
            rows * 1000.0 / ms,
        )


def _evaluate(
    step_fn: SparseCoreStep,
    trainer: TorchTPUTrainer,
    loader: Iterable[TokenBudgetBatch],
    metrics: MetricsLogger,
) -> None:
    num_batches = trainer.cfg.num_eval_batches
    metrics.reset(mode="eval")
    prefetch = _sc_prefetch(
        loader, trainer.module, step_fn.sc_module, trainer.device, num_batches
    )
    for i, batch in enumerate(prefetch):
        named = {k: v.cpu() for k, v in step_fn.evaluate(batch).items()}
        update_metrics(metrics, named, trainer.layout.num_candidates, "eval")
        if num_batches is not None and i + 1 >= num_batches:
            break
    results = _log_metrics(trainer, metrics, "eval")
    if trainer.rank == 0:
        ne = {k: round(v, 4) for k, v in results.items() if "_ne/" in k}
        logger.info("eval: %s", ne)


def _train_batches(
    trainer: TorchTPUTrainer,
    step_fn: HostTablesStep | SparseCoreStep,
    train_dl: Any,
    epoch: int,
    remaining: Optional[int],
) -> Iterable[Any]:
    """One epoch of batches in the form ``step_fn`` takes."""
    train_dl.sampler.set_epoch(epoch)
    if isinstance(step_fn, SparseCoreStep):
        return _sc_prefetch(
            train_dl, trainer.module, step_fn.sc_module, trainer.device, remaining
        )
    return (batch.to(trainer.device) for batch in train_dl)


def train(
    trainer: TorchTPUTrainer,
    step_fn: HostTablesStep | SparseCoreStep,
    train_dl: Any,
    eval_dl: Any,
    metrics: MetricsLogger,
    args: argparse.Namespace,
) -> None:
    cfg = trainer.cfg
    log = StepLog(trainer, metrics, args.window)
    profiling = contextlib.ExitStack()
    profile_end = args.profile_from + args.profile_steps
    step = 0
    for epoch in itertools.count():
        if epoch >= cfg.num_epochs and cfg.num_train_batches is None:
            break
        remaining = (
            None if cfg.num_train_batches is None else cfg.num_train_batches - step
        )
        for batch in _train_batches(trainer, step_fn, train_dl, epoch, remaining):
            if args.profile_steps and step == args.profile_from:
                profiling.enter_context(make_profiler(args, trainer.rank))
            result = step_fn(batch)
            step += 1
            if args.profile_steps and step == profile_end:
                torch.accelerator.synchronize()
                profiling.close()
                logger.info(
                    "[rank %d] profiled steps %d-%d",
                    trainer.rank,
                    args.profile_from + 1,
                    step,
                )
            log.after(step, epoch, result)
            if (
                isinstance(step_fn, SparseCoreStep)
                and cfg.eval_every
                and step % cfg.eval_every == 0
            ):
                _evaluate(step_fn, trainer, eval_dl, metrics)
            if cfg.num_train_batches is not None and step >= cfg.num_train_batches:
                log.log_window()
                return
    log.log_window()


def _parse(
    argv: Optional[Sequence[str]],
) -> Tuple[DLRMv3TrainConfig, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--nproc_per_node", type=int, default=8)
    parser.add_argument(
        "--sparse_backend",
        choices=["host", "sparsecore"],
        default="host",
        help="sparsecore: torchrec's SparseCore modules (torchtpu_sparsecore.py)",
    )
    parser.add_argument(
        "--attention_backend",
        choices=["pytorch", "pallas"],
        default="pytorch",
        help="pallas: recir's packed Pallas HSTU kernels (see attention.py)",
    )
    parser.add_argument(
        "--activation_checkpointing",
        type=int,
        default=0,
        help="1: recompute each HSTU layer in backward",
    )
    parser.add_argument(
        "--fused_hstu",
        type=int,
        default=0,
        help="1: recir's fused Pallas HSTU layer input and output kernels (see "
        "fused_hstu.py); needs --activation_checkpointing 1",
    )
    parser.add_argument(
        "--sc_calibration_batches",
        type=int,
        default=8,
        help="train batches the SparseCore partition capacities are calibrated "
        "on; a later batch past them aborts preprocessing",
    )
    parser.add_argument("--window", default="300,500", help="timed steps A,B")
    parser.add_argument("--profile_steps", type=int, default=0, help="0: no profiling")
    parser.add_argument("--profile_from", type=int, default=200)
    parser.add_argument("--profile_dir", default="/tmp/tt_profile")
    cfg, args = parse_config(argv, parser)
    lo, hi = (int(x) for x in args.window.split(","))
    if not 0 < lo < hi:
        raise ValueError(f"--window needs 0 < A < B, got {args.window}")
    if args.fused_hstu and not args.activation_checkpointing:
        raise ValueError("--fused_hstu 1 needs --activation_checkpointing 1")
    if cfg.ckpt_dir or cfg.resume_from:
        raise NotImplementedError("checkpointing is not wired up for TorchTPU yet")
    if cfg.eval_every and args.sparse_backend != "sparsecore":
        raise NotImplementedError("evaluation needs --sparse_backend sparsecore")
    return cfg, args


def _calibration_batches(
    cfg: DLRMv3TrainConfig,
    args: argparse.Namespace,
    train_dl: Any,
    eval_dl: Any,
) -> List[TokenBudgetBatch]:
    """Batches past the trace batch that SparseCore capacities are sized on."""
    if args.sparse_backend != "sparsecore":
        return []
    batches = list(
        itertools.islice(iter(train_dl), 1, max(1, args.sc_calibration_batches))
    )
    if cfg.eval_every and len(eval_dl) > 0:
        num_eval = cfg.num_eval_batches or min(len(eval_dl), 8)
        batches.extend(itertools.islice(iter(eval_dl), num_eval))
    return batches


def main(argv: Optional[Sequence[str]] = None) -> None:
    tpu_runtime.setup_logging()
    cli = list(sys.argv[1:] if argv is None else argv)
    cfg, args = _parse(cli)
    if not torchtpu_runtime.under_torchrun():
        torchtpu_runtime.relaunch_under_torchrun(_MODULE, cli, args.nproc_per_node)
        return
    torchtpu_runtime.load_runtime()
    # TorchTPU kernels for the fbgemm ops GR's PyTorch kernels call, and fp32
    # LayerNorm under bf16 autocast, as CUDA autocast does.
    tpu_kernels.register()
    if args.attention_backend == "pallas":
        attention.install()
    if args.fused_hstu:
        fused_hstu.install()
    dist.init_process_group("cpu:gloo,tpu:tpu")
    rank, world = dist.get_rank(), dist.get_world_size()
    # Metric all-gathers run on gloo; keep barrier off the TPU.
    tpu_runtime.force_cpu_barrier()
    device = torch.device("tpu")
    trainer = TorchTPUTrainer(cfg, args, rank, world, device)

    dataset = make_dataset(
        cfg.dataset, cfg.data_root, trainer.hstu, trainer.tables, trainer.layout
    )
    collate = TokenBudgetCollate(trainer.layout, trainer.hstu, cfg.batch_size, 1)
    train_dl, eval_dl = make_train_eval_loaders(
        dataset,
        collate,
        cfg.batch_size,
        cfg.train_split,
        cfg.num_workers,
        world,
        rank,
        cfg.seed,
        pin_memory=False,
    )
    t0 = time.perf_counter()
    trace_batch: TokenBudgetBatch = next(iter(train_dl))
    step_fn: HostTablesStep | SparseCoreStep
    if trainer.sparsecore:
        step_fn = trainer.build_sparsecore(
            trace_batch, _calibration_batches(cfg, args, train_dl, eval_dl)
        )
    else:
        step_fn = trainer.build_host(trace_batch)
        step_fn._get_or_build_compiled_step(trace_batch)
    torch.accelerator.synchronize()
    logger.info(
        "[rank %d] train step compiled in %.1fs", rank, time.perf_counter() - t0
    )
    metrics = make_metrics(
        trainer.hstu,
        trainer.layout.rows(cfg.batch_size) * trainer.layout.num_candidates,
        torch.device("cpu"),
        rank,
        cfg.tb_dir if rank == 0 else "",
    )
    _sync_metrics_on_tpu(metrics)
    train(trainer, step_fn, train_dl, eval_dl, metrics, args)
    if metrics.tb_logger is not None:
        metrics.tb_logger.flush()
    torch.accelerator.synchronize()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
