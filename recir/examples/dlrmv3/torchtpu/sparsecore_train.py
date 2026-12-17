# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""DLRMv3 training on TorchTPU with recir and SparseCore embeddings.

    python -m recir.examples.dlrmv3.torchtpu.sparsecore_train --dataset debug --num_train_batches 10

Started without torchrun, the module relaunches itself under torchrun with
``--nproc_per_node`` processes (default 8: every device of a v7x host).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import functools
import logging
import os
import sys
import time
from typing import (
    Any,
    Callable,
    Dict,
    Generator,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
)

# TorchTPU's launch environment has to be set before its runtime loads, so torch
# must not autoload it.
if __name__ == "__main__" and os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") != "0":
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    os.execvpe(sys.orig_argv[0], sys.orig_argv, os.environ)

# JAX is imported for the gr op bootstrap but must leave the TPU to TorchTPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import generative_recommenders.ops.hstu_attention as gr_hstu_attention
import jax
import torch
import torch.distributed as dist
from generative_recommenders.common import HammerKernel, set_dev_mode
from generative_recommenders.dlrm_v3.utils import MetricsLogger
from generative_recommenders.modules.stu import STULayer, STUStack
from recir.backends.torchtpu import TorchTPUBackend
from recir.distributed.parallel_mode import DataParallel
from recir.embedding.torchtpu_sparsecore import (
    TorchTPUSparseCoreBackedEC,
    install_sparsecore_embeddings,
)
from recir.examples.dlrmv3.common import model as dlrmv3_model
from recir.examples.dlrmv3.common.config import DLRMv3TrainConfig, parse_config
from recir.examples.dlrmv3.common.data import (
    TokenBudgetBatch,
    TokenBudgetCollate,
    make_dataset,
    make_train_eval_loaders,
)
from recir.examples.dlrmv3.common.metrics import (
    make_metrics,
    update_metrics,
)
from recir.examples.dlrmv3.common.model import DlrmV3TrainModule, FeatureLayout
from recir.examples.dlrmv3.common.steps import eval_step
from recir.examples.dlrmv3.torchtpu import (
    attention as tpu_attention,
    recompute as tpu_recompute,
)
from recir.training import (  # tpu_runtime also registers gr/fbgemm ops
    torchtpu_runtime,
    tpu_runtime,
)
from recir.training.compile import (
    build_default_pg_mesh,
    compile_step,
    current_world_rank,
    recir_train_step,
)
from recir.training.optim import prime_optimizer_state
from recir.training.setup import setup_dense_optimizer_and_warmup
from torch.distributed.tensor import DeviceMesh
from torchrec.experimental.torch_tpu.datasets.dataloader import (
    PrefetchDataLoader,
    SparseCoreBatch,
)
from torchrec.experimental.torch_tpu.modules import utils as sc_utils
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

logger: logging.Logger = logging.getLogger(__name__)

_MODULE = "recir.examples.dlrmv3.torchtpu.sparsecore_train"
_PALLAS_HSTU_MHA: Optional[Callable[..., torch.Tensor]] = None


@contextlib.contextmanager
def _use_attention_backend(backend: str) -> Generator[None, None, None]:
    """Route ``hstu_mha``'s PyTorch path to packed Pallas kernels when requested."""
    if backend != "pallas":
        yield
        return
    global _PALLAS_HSTU_MHA
    if _PALLAS_HSTU_MHA is None:
        jax.config.update("jax_platforms", "cpu")
        ops = tpu_attention.make_ops(
            torch.get_device_module("tpu").pallas.jax_op, "dlrmv3_tpu"
        )
        _PALLAS_HSTU_MHA = tpu_attention.make_hstu_mha(ops)
    prev = gr_hstu_attention.pytorch_hstu_mha
    gr_hstu_attention.pytorch_hstu_mha = _PALLAS_HSTU_MHA
    try:
        yield
    finally:
        gr_hstu_attention.pytorch_hstu_mha = prev


@contextlib.contextmanager
def _remap_cuda_autocast_to_tpu(enabled: bool) -> Generator[None, None, None]:
    """Redirect hardcoded torch.autocast('cuda', ...) calls to TPU autocast."""
    if not enabled:
        yield
        return
    orig_autocast = torch.autocast

    def _tpu_autocast(device_type: str, *args: Any, **kwargs: Any) -> Any:
        if device_type == "cuda":
            device_type = "tpu"
        return orig_autocast(device_type, *args, **kwargs)

    torch.autocast = _tpu_autocast  # type: ignore[assignment]
    try:
        yield
    finally:
        torch.autocast = orig_autocast  # type: ignore[assignment]


@dataclasses.dataclass(frozen=True)
class _AlignedFeatureLayout(FeatureLayout):
    row_multiple: int = 1

    def dummy_rows(self, real_rows: int) -> int:
        base = super().dummy_rows(real_rows)
        rem = (real_rows + base) % self.row_multiple
        return base + (self.row_multiple - rem) % self.row_multiple


class _DlrmV3SparseCoreModule(DlrmV3TrainModule):
    """DlrmV3TrainModule binding trailing SparseCore CSR tensors in forward."""

    def __init__(
        self,
        *args: Any,
        real_rows: Optional[int] = None,
        activation_checkpointing: bool = False,
        rank: int = 0,
        world: int = 1,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._real_rows = real_rows
        self._activation_checkpointing = activation_checkpointing
        self._world = world
        if activation_checkpointing:
            self.register_buffer(
                "_dropout_seed",
                torch.full((), rank, dtype=torch.int32),
                persistent=False,
            )
            self._install_activation_checkpointing()

    def _install_activation_checkpointing(self) -> None:
        stack = self.model._hstu_transducer._stu_module
        if not isinstance(stack, STUStack):
            raise TypeError(f"expected an STUStack, got {type(stack).__name__}")
        module = self
        for salt, layer in enumerate(stack._stu_layers):
            if not isinstance(layer, STULayer):
                raise TypeError(
                    f"expected an STULayer, got {type(layer).__name__}"
                )
            if layer._fp8_addmm_fwd:
                raise NotImplementedError("fp8 HSTU layers are not supported")

            def _ckpt_forward(
                x: torch.Tensor,
                x_lengths: torch.Tensor,
                x_offsets: torch.Tensor,
                max_seq_len: int,
                num_targets: torch.Tensor,
                max_kv_caching_len: int = 0,
                kv_caching_lengths: Optional[torch.Tensor] = None,
                _layer: STULayer = layer,
                _salt: int = salt,
            ) -> torch.Tensor:
                if not torch.is_grad_enabled():
                    return tpu_recompute._train_forward(
                        _layer,
                        _salt,
                        module._dropout_seed,
                        x,
                        x_lengths,
                        x_offsets,
                        max_seq_len,
                        num_targets,
                        max_kv_caching_len,
                        kv_caching_lengths,
                    )
                # recir traces make_fx under _enable_compile() (is_compiling=True),
                # which disables eager recompute in use_reentrant=False; reentrant
                # CheckpointFunction always recomputes in backward.
                return torch.utils.checkpoint.checkpoint(
                    functools.partial(
                        tpu_recompute._train_forward, _layer, _salt
                    ),
                    module._dropout_seed,
                    x,
                    x_lengths,
                    x_offsets,
                    max_seq_len,
                    num_targets,
                    max_kv_caching_len,
                    kv_caching_lengths,
                    use_reentrant=True,
                    preserve_rng_state=False,
                )

            layer.forward = _ckpt_forward

    def forward(
        self,
        uih_seq: torch.Tensor,
        uih_lengths: torch.Tensor,
        ctx: torch.Tensor,
        cand: torch.Tensor,
        cand_weight: torch.Tensor,
        *sc_tensors: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self._activation_checkpointing and self.training:
            self._dropout_seed.add_(self._world)
        use_tpu_amp = (
            bool(getattr(self.model, "_bf16_training", False))
            and uih_seq.device.type == "tpu"
            and torch.amp.is_autocast_available("tpu")
        )
        sc_ec: Any = self.get_submodule(dlrmv3_model.EMBEDDING_COLLECTION_FQN)
        with (
            sc_ec.bind_step_inputs(sc_tensors),
            _remap_cuda_autocast_to_tpu(use_tpu_amp),
        ):
            return super().forward(
                uih_seq, uih_lengths, ctx, cand, cand_weight
            )


def _sc_kjt_for_batch(
    batch: TokenBudgetBatch, module: DlrmV3TrainModule
) -> KeyedJaggedTensor:
    """Build CPU KJT for SparseCore, excluding trailing zero-padded dummy rows."""
    real_rows = getattr(module, "_real_rows", None)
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
        list(
            module._kjts(
                batch.uih_seq, batch.uih_lengths, batch.ctx, batch.cand
            )
        )
    )


def preprocess_sc_batch(
    batch: TokenBudgetBatch,
    module: DlrmV3TrainModule,
    sc_ec: TorchTPUSparseCoreBackedEC,
) -> SparseCoreBatch:
    """Preprocess a CPU TokenBudgetBatch into a SparseCoreBatch."""
    kjt = _sc_kjt_for_batch(batch, module)
    sc_inputs = sc_ec.preprocessor(kjt)
    for t in sc_inputs.table_tensors.values():
        t.lengths = {}
    return SparseCoreBatch(
        dense_features=batch,
        sparse_features=sc_inputs,
        labels=None,
    )


def log_torchtpu_metrics(
    metrics: MetricsLogger,
    mode: str,
    losses: Optional[torch.Tensor] = None,
    task_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Sync and compute TorchRec metrics without torchmetrics' frozen-dataclass wrap."""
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
        if losses is not None and task_names is not None:
            for i, name in enumerate(task_names):
                metrics.tb_logger.add_scalar(
                    f"{mode}/losses/{name}",
                    float(losses[i].detach().cpu().item()),
                    global_step=step,
                )
    return computed


class DLRMv3PrefetchLoader:
    """Background CPU SparseCore preprocessing via torchrec's PrefetchDataLoader."""

    def __init__(
        self,
        dataloader: Iterable[TokenBudgetBatch],
        module: DlrmV3TrainModule,
        sc_ec: TorchTPUSparseCoreBackedEC,
        device: torch.device,
        max_steps: Optional[int] = None,
        queue_size: int = 3,
    ) -> None:
        self._dataloader = dataloader
        self._module = module
        self._sc_ec = sc_ec
        self._device = device
        self._max_steps = max_steps
        self._queue_size = queue_size

    def __iter__(self) -> Generator[SparseCoreBatch, None, None]:
        tuples = (
            (b, None, _sc_kjt_for_batch(b, self._module))
            for b in self._dataloader
        )
        with PrefetchDataLoader(
            tuples,
            self._sc_ec.preprocessor,
            self._device,
            max_steps=self._max_steps,
            queue_size=self._queue_size,
        ) as loader:
            for dense, _, sc_inputs in loader:
                yield SparseCoreBatch(
                    dense_features=dense,
                    sparse_features=sc_inputs,
                    labels=None,
                )


class DLRMv3TPUTrainer:
    """Builds and compiles DlrmV3TrainModule with SparseCore embeddings."""

    def __init__(
        self,
        cfg: DLRMv3TrainConfig,
        rank: int = 0,
        world: int = 1,
        *,
        bf16_training: bool = False,
        attention_backend: str = "pytorch",
        activation_checkpointing: bool = False,
    ) -> None:
        num_sc = sc_utils.get_num_sc_per_device()
        if num_sc <= 0:
            raise ValueError(
                "No SparseCores detected; set NUM_SC_PER_DEVICE or run on TPU"
            )
        self.cfg = cfg
        self.rank = rank
        self.world = world
        self.bf16_training = bf16_training
        self.attention_backend = attention_backend
        self.activation_checkpointing = activation_checkpointing
        self.device = torch.device("tpu")
        self.hstu = cfg.hstu_config()
        self.tables = cfg.embedding_tables()
        self.layout: FeatureLayout = _AlignedFeatureLayout(
            **dataclasses.asdict(cfg.layout(self.hstu)),
            row_multiple=num_sc,
        )
        self.task_names = [t.task_name for t in self.hstu.multitask_configs]
        set_dev_mode(True)
        torch.manual_seed(cfg.seed)
        self.module = _DlrmV3SparseCoreModule(
            self.hstu,
            self.tables,
            self.layout,
            kernel=HammerKernel.PYTORCH,
            bf16_training=bf16_training,
            real_rows=cfg.batch_size,
            activation_checkpointing=activation_checkpointing,
            rank=rank,
            world=world,
        )
        self.sc_module: Optional[TorchTPUSparseCoreBackedEC] = None
        self.dense_opt: Optional[torch.optim.Optimizer] = None
        self._trace_batch: Optional[Any] = None
        self._train_runner: Any = None
        self._eval_runner: Any = None

    def compile(
        self,
        raw_trace_batch: TokenBudgetBatch,
        *,
        extra_calibration_batches: Sequence[TokenBudgetBatch] = (),
    ) -> Any:
        """Install SparseCore tables, move dense state to TPU, and compile steps."""
        fqn = dlrmv3_model.EMBEDDING_COLLECTION_FQN
        sparse_cfg = self.cfg.sparse_optimizer()
        sc_mod = install_sparsecore_embeddings(
            self.module,
            fqn,
            list(self.tables.values()),
            sparse_cfg,
            rows=self.layout.rows(self.cfg.batch_size),
            feature_totals=self.layout.feature_totals(self.cfg.batch_size),
            world_size=self.world,
            device=self.device,
        )
        self.sc_module = sc_mod
        cal_kjts = [
            _sc_kjt_for_batch(b, self.module)
            for b in (raw_trace_batch, *extra_calibration_batches)
        ]
        sc_mod.update_preprocessing_parameters(cal_kjts)
        if self.rank == 0:
            sc_caps = {
                s.stack_name: (
                    s.max_ids_per_partition,
                    s.max_unique_ids_per_partition,
                )
                for s in sc_mod.sc_ec.stacked_configs
            }
            sc_mult = {
                s.stack_name: getattr(s, "total_sample_count_multiplier", None)
                for s in sc_mod.sc_ec.stacked_configs
            }
            logger.info(
                "[DLRMv3-TorchTPU] calibrated SparseCore capacities "
                "(max_ids, max_unique): %s; sample_count_multiplier=%s",
                sc_caps,
                sc_mult,
            )
        dense_params = [
            p
            for name, p in self.module.named_parameters()
            if not name.startswith(f"{fqn}.")
        ]
        self.dense_opt, _ = setup_dense_optimizer_and_warmup(
            self.module,
            dense_params,
            self.cfg.dense_optimizer(),
            self.device,
            sparse_cfg=sparse_cfg,
            sparse_lr_buffer=sc_mod.lr_buffer,
        )
        self.module.train()
        prime_optimizer_state(self.dense_opt)
        self._trace_batch = preprocess_sc_batch(
            raw_trace_batch, self.module, sc_mod
        ).to(self.device)
        os.environ.setdefault(
            "TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS", "0"
        )
        mesh = (
            build_default_pg_mesh(self.device.type, self.world, self.rank)
            if self.world > 1 and dist.is_initialized()
            else DeviceMesh(
                self.device.type,
                torch.arange(1),
                _init_backend=False,
                _rank=0,
            )
        )
        dp_mode = DataParallel(
            "replicate",
            num_ranks=self.world,
            num_processes=self.world,
            device_type=self.device.type,
        )
        dp_mode._device_mesh = mesh
        dp_mode._process_mesh = mesh
        with _use_attention_backend(self.attention_backend):
            self._train_runner, self._eval_runner = compile_step(
                recir_train_step,
                self.module,
                (self.dense_opt,),
                self._trace_batch,
                parallel_mode=dp_mode,
                backend=TorchTPUBackend(),
                global_loss_denom=False,
                flatten_batch=lambda b, *, global_loss_denom=False: (
                    *b.dense_features.flat(),
                    *sc_mod.flatten_preprocessed(b.sparse_features),
                ),
                eval_step_fn=eval_step,
            )
        return self._train_runner

    def __call__(
        self, batch: Any
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        assert (
            self._train_runner is not None
            and self.dense_opt is not None
            and self.sc_module is not None
        )
        dense: Any = batch.dense_features
        dev_batch = (
            batch
            if dense.uih_seq.device == self.device
            else batch.to(self.device)
        )
        dev_dense: Any = dev_batch.dense_features
        return self._train_runner(
            self.module,
            self.dense_opt,
            *dev_dense.flat(),
            *self.sc_module.flatten_preprocessed(dev_batch.sparse_features),
        )

    def evaluate(self, batch: Any) -> Dict[str, torch.Tensor]:
        assert self._eval_runner is not None and self.sc_module is not None
        dense: Any = batch.dense_features
        dev_batch = (
            batch
            if dense.uih_seq.device == self.device
            else batch.to(self.device)
        )
        dev_dense: Any = dev_batch.dense_features
        _, named = self._eval_runner(
            self.module,
            *dev_dense.flat(),
            *self.sc_module.flatten_preprocessed(dev_batch.sparse_features),
        )
        return named


def _evaluate(
    trainer: DLRMv3TPUTrainer,
    loader: Iterable[TokenBudgetBatch],
    metrics: MetricsLogger,
    num_batches: Optional[int],
) -> Dict[str, float]:
    """Run compiled evaluation batches and sync metrics across TPU ranks."""
    assert trainer.sc_module is not None
    metrics.reset(mode="eval")
    prefetch = DLRMv3PrefetchLoader(
        loader,
        trainer.module,
        trainer.sc_module,
        trainer.device,
        max_steps=num_batches,
    )
    for i, batch in enumerate(prefetch):
        named = trainer.evaluate(batch)
        cpu_named = {k: v.to("cpu") for k, v in named.items()}
        update_metrics(metrics, cpu_named, trainer.layout.num_candidates, "eval")
        if num_batches is not None and i + 1 >= num_batches:
            break
    return log_torchtpu_metrics(metrics, "eval")


def run(
    cfg: DLRMv3TrainConfig,
    *,
    step_hook: Optional[Callable[[int, int], None]] = None,
    bf16_training: bool = True,
    attention_backend: str = "pytorch",
    activation_checkpointing: bool = False,
    window: str = "",
) -> None:
    """Run end-to-end DLRMv3 compilation, training, and evaluation on TPU."""
    if not dist.is_initialized() and "RANK" in os.environ:
        dist.init_process_group(backend="tpu")
    world, rank = current_world_rank()
    _ = torch.zeros(1, device="tpu")
    trainer = DLRMv3TPUTrainer(
        cfg,
        rank=rank,
        world=world,
        bf16_training=bf16_training,
        attention_backend=attention_backend,
        activation_checkpointing=activation_checkpointing,
    )
    dataset = make_dataset(
        cfg.dataset, cfg.data_root, trainer.hstu, trainer.tables, trainer.layout
    )
    collate = TokenBudgetCollate(trainer.layout, trainer.hstu, cfg.batch_size, 1)
    train_dl, eval_dl = make_train_eval_loaders(
        dataset,
        collate,
        cfg.batch_size,
        cfg.train_split,
        0,
        world,
        rank,
        cfg.seed,
        pin_memory=False,
    )
    t0 = time.perf_counter()
    raw_trace_batch = next(iter(train_dl))
    eval_cal_batches: List[TokenBudgetBatch] = []
    if cfg.eval_every and len(eval_dl) > 0:
        max_eval_cal = cfg.num_eval_batches or min(len(eval_dl), 8)
        for i, eb in enumerate(eval_dl):
            eval_cal_batches.append(eb)
            if i + 1 >= max_eval_cal:
                break
    trainer.compile(
        raw_trace_batch, extra_calibration_batches=eval_cal_batches
    )
    assert trainer._trace_batch is not None and trainer.sc_module is not None
    _ = trainer(trainer._trace_batch)
    torch.accelerator.synchronize()
    logger.info(
        "[Rank %d/%d] compiled + warmed up DLRMv3 train step in %.2fs",
        rank,
        world,
        time.perf_counter() - t0,
    )
    torch.manual_seed(cfg.seed)
    metrics = make_metrics(
        trainer.hstu,
        trainer.layout.rows(cfg.batch_size) * trainer.layout.num_candidates,
        torch.device("cpu"),
        rank,
        cfg.tb_dir if rank == 0 else "",
    )
    if dist.is_initialized() and str(dist.get_backend()) in ("tpu", "tpu_dist"):

        def _sync_tpu_metric(
            r: torch.Tensor, group: Optional[Any] = None
        ) -> List[torch.Tensor]:
            g = getattr(torch, "tpu").ops.all_gather_dim(
                r.to("tpu").unsqueeze(0), 0, group
            )
            return list(g.to(r.device).unbind(0))

        for mode_metrics in metrics.all_metrics.values():
            for m in mode_metrics:
                m.dist_sync_fn = _sync_tpu_metric

    step = 0
    batches_per_epoch = max(1, len(train_dl))
    num_epochs = cfg.num_epochs
    if cfg.num_train_batches is not None:
        req = (cfg.num_train_batches + batches_per_epoch - 1) // batches_per_epoch
        num_epochs = max(num_epochs, req)
    total_steps = cfg.num_train_batches or (num_epochs * batches_per_epoch)
    t_last = time.perf_counter()
    last_logged_step = 0
    win_lo, win_hi = (
        tuple(int(x) for x in window.split(",")) if window else (-1, -1)
    )
    window_stamps: Dict[int, float] = {}
    done = False
    for epoch in range(num_epochs):
        train_dl.sampler.set_epoch(epoch)  # pyrefly: ignore[missing-attribute]
        prefetch = DLRMv3PrefetchLoader(
            train_dl,
            trainer.module,
            trainer.sc_module,
            trainer.device,
            max_steps=(
                max(0, cfg.num_train_batches - step)
                if cfg.num_train_batches is not None
                else None
            ),
        )
        for batch in prefetch:
            if step_hook is not None:
                step_hook(step, total_steps)
            losses, named = trainer(batch)
            step += 1
            if step in (win_lo, win_hi):
                torch.accelerator.synchronize()
                window_stamps[step] = time.perf_counter()
            if step % cfg.log_every == 0 or step == total_steps:
                cpu_losses = losses.detach().to("cpu")
                cpu_named = {k: v.detach().to("cpu") for k, v in named.items()}
                update_metrics(
                    metrics, cpu_named, trainer.layout.num_candidates, "train"
                )
                logged = log_torchtpu_metrics(
                    metrics, "train", cpu_losses, trainer.task_names
                )
                now = time.perf_counter()
                delta_steps = max(1, step - last_logged_step)
                if rank == 0:
                    logger.info(
                        "[DLRMv3-TorchTPU] epoch %d step %d/%d loss=%.5f "
                        "(%.2f ms/step) metrics=%s",
                        epoch,
                        step,
                        total_steps,
                        float(cpu_losses.sum()),
                        1000.0 * (now - t_last) / delta_steps,
                        {k: round(float(v), 4) for k, v in logged.items()},
                    )
                t_last = now
                last_logged_step = step
            if cfg.eval_every and step % cfg.eval_every == 0 and len(eval_dl) > 0:
                eval_metrics = _evaluate(
                    trainer, eval_dl, metrics, cfg.num_eval_batches
                )
                if rank == 0:
                    logger.info(
                        "[DLRMv3-TorchTPU] eval step %d/%d metrics=%s",
                        step,
                        total_steps,
                        {k: round(float(v), 4) for k, v in eval_metrics.items()},
                    )
            done = (
                cfg.num_train_batches is not None and step >= cfg.num_train_batches
            )
            if done:
                break
        if done:
            break
    if (
        rank == 0
        and win_lo in window_stamps
        and win_hi in window_stamps
        and win_hi > win_lo
    ):
        win_ms = (
            1000.0
            * (window_stamps[win_hi] - window_stamps[win_lo])
            / (win_hi - win_lo)
        )
        logger.info(
            "window steps %d-%d: %.2f ms/step, %.0f real rows/s",
            win_lo,
            win_hi,
            win_ms,
            cfg.batch_size * world * 1000.0 / win_ms,
        )
    if step_hook is not None:
        step_hook(step, total_steps)
    if metrics.tb_logger is not None:
        metrics.tb_logger.flush()
    torch.accelerator.synchronize()
    if dist.is_initialized():
        dist.destroy_process_group()


def _parse(
    argv: Optional[Sequence[str]],
) -> Tuple[DLRMv3TrainConfig, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--nproc_per_node", type=int, default=8)
    parser.add_argument(
        "--dense_dtype", choices=("bf16", "fp32"), default="bf16"
    )
    parser.add_argument(
        "--sparse_backend", choices=("sparsecore",), default="sparsecore"
    )
    parser.add_argument(
        "--attention_backend", choices=("pytorch", "pallas"), default="pytorch"
    )
    parser.add_argument("--activation_checkpointing", type=int, default=0)
    parser.add_argument("--window", default="")
    parser.add_argument("--profile_from", type=int, default=0)
    parser.add_argument("--profile_steps", type=int, default=0)
    return parse_config(argv, parser)


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    step_hook: Optional[Callable[[int, int], None]] = None,
) -> None:
    tpu_runtime.setup_logging()
    cli = list(sys.argv[1:] if argv is None else argv)
    cfg, args = _parse(cli)
    if not torchtpu_runtime.under_torchrun() and "RANK" not in os.environ:
        torchtpu_runtime.relaunch_under_torchrun(
            _MODULE, cli, args.nproc_per_node
        )
        return
    if not dist.is_initialized() and torchtpu_runtime.under_torchrun():
        torchtpu_runtime.load_runtime()
        dist.init_process_group("cpu:gloo,tpu:tpu")
        tpu_runtime.force_cpu_barrier()
    run(
        cfg,
        step_hook=step_hook,
        bf16_training=(args.dense_dtype == "bf16"),
        attention_backend=args.attention_backend,
        activation_checkpointing=bool(args.activation_checkpointing),
        window=args.window,
    )


if __name__ == "__main__":
    main()
