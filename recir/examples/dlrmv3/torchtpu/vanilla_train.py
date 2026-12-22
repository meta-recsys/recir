# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""DLRMv3 training on TorchTPU with plain PyTorch + torchrec (no recir).

The TorchTPU baseline that recir's trainers compare against. One process per
TorchTPU device (8 per v7x host), each running:

* the embedding lookup, with RowWiseAdagrad fused into backward, either on the
  host CPUs (``--sparse_backend host``): torchrec ``DistributedModelParallel``
  over gloo, ``.to(device)`` carrying the lookups to the device and their
  gradients back; or on the TPU SparseCores (``--sparse_backend sparsecore``):
  torchrec's SparseCore modules, with only the ids preprocessed on the host
  (see ``sparsecore.py``);
* the rest of ``DlrmHSTU`` (``main_forward`` and the losses) as one
  ``torch.compile(backend="tpu")`` program, forward and backward, under bf16
  autocast; generative-recommenders' PyTorch kernels run, their fbgemm ops on
  the ATen kernels of ``tpu_kernels`` (``--attention_backend pallas`` swaps
  the dense HSTU attention for RankFM's Pallas kernels, see ``attention.py``);
* one all-reduce of the dense gradients on TorchTPU's process group, then dense
  Adam (compiled with ``--compile_optimizer 1``).

The model, tables and optimizer settings come from ``common/config.py``, as for
the torchax and recir TorchTPU trainers (``--num_layers 14 --embedding_dim 256
--uih_len 768`` is their ``--arch rankfm``); batches are the token-budget
layout of ``common/data.py``, so every step has the same shapes and the
program compiles once. Started without torchrun, the module relaunches itself
under torchrun with ``--nproc_per_node`` processes::

    python -m recir.examples.dlrmv3.torchtpu.vanilla_train --dataset debug \\
        --uih_len 1024 --batch_size 16 --num_train_batches 200 --num_workers 0

Logs ``epoch E step N loss X (Y ms/step)`` every ``--log_every`` steps, the
recir trainers' format, and the mean step time over ``--window A,B``.
``--num_eval_batches N`` reports per-task NE on N eval batches per device
after training. ``--profile_steps N`` records steps ``--profile_from`` + 1 to
``--profile_from`` + N with TorchTPU's profiler (an XPlane per rank).
"""

import argparse
import contextlib
import importlib
import itertools
import logging
import os
import sys
import time
from collections.abc import Iterator, Sequence
from typing import Any

# TorchTPU's launch environment has to be set before its runtime loads, so torch
# must not autoload it.
if __name__ == "__main__" and os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") != "0":
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    os.execvpe(sys.orig_argv[0], sys.orig_argv, os.environ)

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.utils._pytree as pytree
from generative_recommenders.common import HammerKernel
from generative_recommenders.modules.dlrm_hstu import DlrmHSTU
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
from recir.examples.dlrmv3.common.model import DlrmV3TrainModule
from recir.examples.dlrmv3.torchtpu import (
    attention,
    fused_hstu,
    recompute,
    sparsecore,
    tpu_kernels,
)
from recir.training import torchtpu_runtime
from torch.distributed.optim import (
    _apply_optimizer_in_backward as apply_optimizer_in_backward,
)
from torch.utils.data import DataLoader
from torchrec.distributed.model_parallel import DistributedModelParallel
from torchrec.distributed.planner import EmbeddingShardingPlanner, Topology
from torchrec.distributed.planner.types import ParameterConstraints
from torchrec.distributed.sharding_plan import get_default_sharders
from torchrec.distributed.types import ShardingEnv, ShardingType
from torchrec.optim.rowwise_adagrad import RowWiseAdagrad
from torchrec.sparse.jagged_tensor import JaggedTensor, KeyedJaggedTensor

logger: logging.Logger = logging.getLogger(__name__)

_MODULE = "recir.examples.dlrmv3.torchtpu.vanilla_train"


def shard_tables(
    model: DlrmHSTU, cfg: DLRMv3TrainConfig, world: int, local_world: int
) -> DistributedModelParallel:
    """Replace ``model``'s (meta) EmbeddingCollection by a torchrec DMP of it
    on the host CPUs, row-wise sharded (table-wise for tables with fewer rows
    than processes), with RowWiseAdagrad fused into backward."""
    ec = model._embedding_collection
    for param in ec.parameters():
        apply_optimizer_in_backward(
            RowWiseAdagrad,
            [param],
            {
                "lr": cfg.sparse_lr,
                "eps": cfg.eps,
                "beta1": cfg.dense_betas[0],
                "beta2": cfg.dense_betas[1],
                "weight_decay": 0.0,
            },
        )
    constraints = {
        table.name: ParameterConstraints(
            sharding_types=[
                ShardingType.ROW_WISE.value
                if table.num_embeddings >= world
                else ShardingType.TABLE_WISE.value
            ]
        )
        for table in ec.embedding_configs()
    }
    planner = EmbeddingShardingPlanner(
        topology=Topology(
            world_size=world, local_world_size=local_world, compute_device="cpu"
        ),
        constraints=constraints,
    )
    pg = dist.GroupMember.WORLD
    assert pg is not None
    sharders: list[Any] = get_default_sharders()
    plan = planner.collective_plan(ec, sharders, pg)
    dmp = DistributedModelParallel(
        module=ec,
        env=ShardingEnv.from_process_group(pg),
        device=torch.device("cpu"),
        plan=plan,
        sharders=sharders,
        init_data_parallel=False,
    )
    model.register_module("_embedding_collection", dmp)
    return dmp


def broadcast_from_rank0(params: Sequence[torch.Tensor]) -> None:
    flat = torch._utils._flatten_dense_tensors([p.detach() for p in params])
    dist.broadcast(flat, src=0)
    with torch.no_grad():
        for p, t in zip(params, torch._utils._unflatten_dense_tensors(flat, params)):
            p.copy_(t)


def allreduce_mean(grads: Sequence[torch.Tensor], world: int) -> None:
    """Average ``grads`` over the processes with one all-reduce."""
    flat = torch._utils._flatten_dense_tensors(list(grads))
    dist.all_reduce(flat)
    flat.div_(world)
    torch._foreach_copy_(
        list(grads), list(torch._utils._unflatten_dense_tensors(flat, grads))
    )


@contextlib.contextmanager
def host_collectives_skip_tpu_check() -> Iterator[None]:
    """TEMP WORKAROUND: make ``torch.tpu.is_available()`` return False.

    torchrec 1.9's KJT all-to-all calls it, and torch-tpu 0.2.0 raises when
    anything but torch or torch_tpu does. The tables live on the host, so the
    TPU path that check selects is wrong for this lookup anyway. torchrec 1.10
    asks ``torch.accelerator`` instead.
    """
    tpu = getattr(torch, "tpu", None)
    if tpu is None:
        yield
        return
    is_available = tpu.is_available
    tpu.is_available = lambda: False
    try:
        yield
    finally:
        tpu.is_available = is_available


class LengthsOnly(nn.Module):
    """``DlrmHSTU``'s EmbeddingCollection under ``--sparse_backend
    sparsecore``: ``preprocess`` then still builds the payload features and the
    per-feature lengths on the host, with empty embeddings that the SparseCore
    lookup replaces."""

    def forward(self, features: KeyedJaggedTensor) -> dict[str, JaggedTensor]:
        return {
            k: JaggedTensor(values=torch.empty(0), lengths=jt.lengths())
            for k, jt in features.to_dict().items()
        }


class VanillaTPUStep:
    """The train and eval steps of one process: the embedding lookup, then the
    compiled device program for the rest of ``DlrmHSTU``."""

    def __init__(
        self,
        module: DlrmV3TrainModule,
        device: torch.device,
        world: int,
        args: argparse.Namespace,
        cfg: DLRMv3TrainConfig,
    ) -> None:
        self.module = module
        self.device = device
        self.world = world
        self.real_rows: int = cfg.batch_size
        self.bf16 = cfg.bf16_training
        # Keys the dropout of checkpointed HSTU layers; advanced every step,
        # distinct per rank.
        self.dropout_seed: torch.Tensor | None = None
        if args.activation_checkpointing:
            self.dropout_seed = torch.full(
                (), dist.get_rank(), dtype=torch.int32, device=device
            )
            recompute.checkpoint_layers(
                module.model._hstu_transducer._stu_module, self.dropout_seed
            )
        self.sparse: sparsecore.SparseCoreTables | None = None
        if args.sparse_backend == "sparsecore":
            layout = module.layout
            self.sparse = sparsecore.SparseCoreTables(
                cfg.embedding_tables(),
                sparsecore.feature_ids_per_step(layout, cfg.batch_size),
                rows=layout.rows(cfg.batch_size),
                world=world,
                lr=cfg.sparse_lr,
                eps=cfg.eps,
                max_ids_per_partition=args.sc_max_ids_per_partition,
                max_unique_ids_per_partition=args.sc_max_unique_ids_per_partition,
            )
        self.task_names: list[str] = [
            t.task_name for t in module.model._hstu_configs.multitask_configs
        ]
        self.dense_params: list[nn.Parameter] = [
            p
            for n, p in module.named_parameters()
            if not n.startswith("model._embedding_collection.")
        ]
        self.optimizer = torch.optim.Adam(
            self.dense_params,
            lr=cfg.dense_lr,
            betas=(cfg.dense_betas[0], cfg.dense_betas[1]),
            eps=cfg.eps,
            weight_decay=0.0,
            # Citrine C2: foreach=True for multi-tensor execution
            foreach=True,
            capturable=bool(args.compile_optimizer),
        )
        self._dense = (
            torch.compile(self._dense_forward, backend="tpu", dynamic=False)
            if args.compile
            else self._dense_forward
        )
        self._opt_step = (
            torch.compile(self.optimizer.step, backend="tpu")
            if args.compile_optimizer
            else self.optimizer.step
        )

    def _lookup(self, batch: TokenBudgetBatch) -> tuple[Any, ...]:
        """The inputs of ``_dense_forward`` on the device: ``DlrmHSTU.preprocess``
        on the host (the payload features and, under ``--sparse_backend host``,
        the embedding lookup with its gloo all-to-all), then, under
        ``sparsecore``, the SparseCore lookup of the host-preprocessed ids."""
        layout = self.module.layout
        uih, cand = self.module._kjts(
            batch.uih_seq, batch.uih_lengths, batch.ctx, batch.cand
        )
        with host_collectives_skip_tpu_check():
            seq_emb, payload, _, uih_lengths, _, num_cand = (
                self.module.model.preprocess(
                    uih,
                    cand,
                    max_uih_len=layout.uih_len,
                    max_num_candidates=layout.num_candidates,
                )
            )
        sc_input = None
        if self.sparse is not None:
            sc_input = self.sparse.preprocess(
                {
                    k: jt.values()
                    for kjt in (uih, cand)
                    for k, jt in kjt.to_dict().items()
                },
                sparsecore.dummy_ids_per_step(
                    layout, self.real_rows, batch.uih_lengths
                ),
            ).to(self.device, non_blocking=True)
        host = (seq_emb, payload, uih_lengths, num_cand, batch.cand_weight)
        dev = pytree.tree_map_only(
            torch.Tensor, lambda t: t.to(self.device, non_blocking=True), host
        )
        if self.sparse is not None:
            lengths = {k: e.lengths for k, e in dev[0].items()}
            dev = (self.sparse.lookup(sc_input, lengths), *dev[1:])
        return dev

    def _dense_forward(
        self,
        seq_emb: dict[str, Any],
        payload: dict[str, torch.Tensor],
        uih_lengths: torch.Tensor,
        num_cand: torch.Tensor,
        cand_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        layout = self.module.layout
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            _, _, aux, preds, labels, weights = self.module.model.main_forward(
                seq_embeddings=seq_emb,
                payload_features=payload,
                max_uih_len=layout.uih_len,
                uih_seq_lengths=uih_lengths,
                max_num_candidates=layout.num_candidates,
                num_candidates=num_cand,
                candidate_weights=cand_weight.reshape(-1),
            )
        assert preds is not None and labels is not None and weights is not None
        losses = (
            torch.stack([aux[name] for name in self.task_names])
            if aux
            else preds.new_zeros(len(self.task_names))
        )
        return losses, preds, labels, weights

    def train_step(self, batch: TokenBudgetBatch) -> torch.Tensor:
        """One training step; returns the per-task losses on the device."""
        if self.dropout_seed is not None:
            self.dropout_seed.add_(self.world)
        losses, _, _, _ = self._dense(*self._lookup(batch))
        losses.sum().backward()
        grads = [p.grad for p in self.dense_params if p.grad is not None]
        allreduce_mean(grads, self.world)
        self._opt_step()
        self.optimizer.zero_grad(set_to_none=True)
        return losses.detach()

    def eval_step(self, batch: TokenBudgetBatch) -> dict[str, torch.Tensor]:
        """Predictions, labels and weights of one batch, on the host."""
        self.module.eval()
        try:
            with torch.no_grad():
                _, preds, labels, weights = self._dense(*self._lookup(batch))
        finally:
            self.module.train()
        named = {"prediction": preds, "label": labels, "weight": weights}
        return {k: v.cpu() for k, v in named.items()}


def build_module(
    cfg: DLRMv3TrainConfig, args: argparse.Namespace, device: torch.device
) -> DlrmV3TrainModule:
    """The dense model on ``device``, identical on every process, and, under
    ``--sparse_backend host``, its tables sharded on the host CPUs
    (``sparsecore`` tables live in ``VanillaTPUStep``)."""
    hstu = cfg.hstu_config()
    module = DlrmV3TrainModule(
        hstu,
        cfg.embedding_tables(),
        cfg.layout(hstu),
        kernel=HammerKernel.PYTORCH,
        bf16_training=cfg.bf16_training,
    )
    ec = module.model._embedding_collection
    sparse = sum(p.numel() for p in ec.parameters())
    dense = sum(p.numel() for p in module.parameters()) - sparse
    del module.model._embedding_collection
    module.to(device)
    broadcast_from_rank0(list(module.parameters()))
    if args.sparse_backend == "host":
        module.model._embedding_collection = ec
        shard_tables(
            module.model,
            cfg,
            dist.get_world_size(),
            int(os.environ["LOCAL_WORLD_SIZE"]),
        )
    else:
        module.model.register_module("_embedding_collection", LengthsOnly())
    if dist.get_rank() == 0:
        layout = module.layout
        logger.info(
            "model: %d layers, table dim %d, uih_len %d, %d candidates, "
            "bf16 trunk %s; %d dense / %d sparse params",
            hstu.hstu_attn_num_layers,
            hstu.hstu_embedding_table_dim,
            layout.uih_len,
            layout.num_candidates,
            cfg.bf16_training,
            dense,
            sparse,
        )
    module.train()
    return module


def make_loaders(
    cfg: DLRMv3TrainConfig, module: DlrmV3TrainModule, world: int, rank: int
) -> tuple[DataLoader, DataLoader]:
    """Train and eval loaders of token-budget batches for this process."""
    hstu = module.model._hstu_configs
    dataset = make_dataset(
        cfg.dataset, cfg.data_root, hstu, cfg.embedding_tables(), module.layout
    )
    return make_train_eval_loaders(
        dataset,
        TokenBudgetCollate(module.layout, hstu, cfg.batch_size),
        cfg.batch_size,
        cfg.train_split,
        cfg.num_workers,
        world,
        rank,
        cfg.seed,
        # TPU hosts have no CUDA to pin for.
        pin_memory=False,
    )


def make_profiler(
    args: argparse.Namespace, rank: int
) -> contextlib.AbstractContextManager[None]:
    """TorchTPU's own profiler: host and device tracing, written on exit to
    ``<profile_dir>/plugins/profile/<time>/<host>_<rank>.xplane.pb``.
    ``torch.profiler.profile`` with ``TpuProfilerConfig(run_dir=...)`` writes
    nothing in torch-tpu 0.3.0."""
    os.makedirs(args.profile_dir, exist_ok=True)
    profiler = importlib.import_module("torch_tpu._internal.profiler")
    return profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.TPU],
        on_trace_ready=profiler.xprof_trace_handler(
            args.profile_dir, worker_rank=str(rank)
        ),
    )


class StepClock:
    """Step-time logs: every ``log_every`` steps, the first step (compiles
    included) and the window ``lo``-``hi``. Syncs the device only there."""

    def __init__(
        self, log_every: int, window: str, rows_per_step: int, rank: int
    ) -> None:
        self.log_every = log_every
        self.lo, self.hi = (int(x) for x in window.split(","))
        self.rows_per_step = rows_per_step
        self.rank = rank
        self.stamps: dict[int, float] = {}
        self.t_last: float = time.perf_counter()
        self.t_first: float = self.t_last

    def after(self, step: int, epoch: int, losses: torch.Tensor) -> None:
        timed = step == 1 or step in (self.lo, self.hi) or step % self.log_every == 0
        if not timed:
            return
        torch.accelerator.synchronize()
        now = time.perf_counter()
        if step in (self.lo, self.hi):
            self.stamps[step] = now
        if step == 1 and self.rank == 0:
            logger.info("first step (compiles included) in %.1f s", now - self.t_first)
        if step % self.log_every == 0 and self.rank == 0:
            logger.info(
                "epoch %d step %d loss %.5f (%.1f ms/step)",
                epoch,
                step,
                # Citrine C6: read only at log steps, after a sync
                float(losses.sum()),
                1000.0 * (now - self.t_last) / self.log_every,
            )
        if step == 1 or step % self.log_every == 0:
            self.t_last = now

    def log_window(self) -> None:
        if self.rank != 0 or self.lo not in self.stamps or self.hi not in self.stamps:
            return
        ms = (
            1000.0 * (self.stamps[self.hi] - self.stamps[self.lo]) / (self.hi - self.lo)
        )
        logger.info(
            "window steps %d-%d: %.2f ms/step, %.0f real rows/s",
            self.lo,
            self.hi,
            ms,
            self.rows_per_step * 1000.0 / ms,
        )


def train(
    step_fn: VanillaTPUStep,
    loader: DataLoader,
    cfg: DLRMv3TrainConfig,
    args: argparse.Namespace,
    rank: int,
) -> None:
    clock = StepClock(cfg.log_every, args.window, cfg.batch_size * step_fn.world, rank)
    profiling = contextlib.ExitStack()
    prof_end = args.profile_from + args.profile_steps
    step = 0
    for epoch in itertools.count():
        loader.sampler.set_epoch(epoch)  # pyrefly: ignore[missing-attribute]
        for batch in loader:
            if args.profile_steps and step == args.profile_from:
                profiling.enter_context(make_profiler(args, rank))
            losses = step_fn.train_step(batch)
            step += 1
            if args.profile_steps and step == prof_end:
                torch.accelerator.synchronize()
                profiling.close()
                logger.info(
                    "[rank %d] profiled steps %d-%d", rank, args.profile_from + 1, step
                )
            clock.after(step, epoch, losses)
            if step_fn.sparse is not None and rank == 0 and step % cfg.log_every == 0:
                logger.info("SparseCore inputs: %s", step_fn.sparse.stats())
            if cfg.num_train_batches is not None and step >= cfg.num_train_batches:
                clock.log_window()
                return


def evaluate(
    step_fn: VanillaTPUStep,
    loader: DataLoader,
    cfg: DLRMv3TrainConfig,
    rank: int,
) -> None:
    hstu = step_fn.module.model._hstu_configs
    layout = step_fn.module.layout
    metrics = make_metrics(
        hstu,
        layout.rows(cfg.batch_size) * layout.num_candidates,
        torch.device("cpu"),
        rank,
        "",
    )
    metrics.reset(mode="eval")
    num_batches = cfg.num_eval_batches or 0
    for batch in itertools.islice(loader, num_batches):
        update_metrics(metrics, step_fn.eval_step(batch), layout.num_candidates, "eval")
    results = log_metrics(metrics, "eval")
    if rank == 0:
        ne = {k: round(float(v), 4) for k, v in results.items() if "_ne/" in k}
        logger.info("eval over %d batches/device: %s", num_batches, ne)


def parse_args(
    argv: Sequence[str] | None,
) -> tuple[DLRMv3TrainConfig, argparse.Namespace]:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--nproc_per_node", type=int, default=8)
    p.add_argument("--compile", type=int, default=1, help="0: eager TorchTPU")
    p.add_argument("--compile_optimizer", type=int, default=1)
    p.add_argument(
        "--attention_backend",
        choices=["pytorch", "pallas"],
        default="pytorch",
        help="pallas: RankFM's packed Pallas HSTU kernels (see attention.py)",
    )
    p.add_argument(
        "--activation_checkpointing",
        type=int,
        default=0,
        help="1: recompute each HSTU layer in backward (see recompute.py)",
    )
    p.add_argument(
        "--fused_hstu",
        type=int,
        default=0,
        help="1: recir's fused Pallas HSTU layer input and output kernels (see "
        "fused_hstu.py); needs --activation_checkpointing 1",
    )
    p.add_argument(
        "--sparse_backend",
        choices=["host", "sparsecore"],
        default="host",
        help="sparsecore: torchrec's SparseCore modules (see sparsecore.py)",
    )
    # recir's SparseCore default (RECIR_SPARSECORE_MAX_IDS_PER_PARTITION); the
    # logged stats give each step's fill. Overflowing aborts preprocessing.
    p.add_argument("--sc_max_ids_per_partition", type=int, default=12288)
    p.add_argument("--sc_max_unique_ids_per_partition", type=int, default=12288)
    p.add_argument("--window", default="300,500", help="timed steps A,B")
    p.add_argument("--profile_steps", type=int, default=0, help="0: no profiling")
    p.add_argument("--profile_from", type=int, default=200)
    p.add_argument("--profile_dir", default="/tmp/tt_profile")
    cfg, args = parse_config(argv, p)
    if args.fused_hstu and not args.activation_checkpointing:
        raise ValueError("--fused_hstu 1 needs --activation_checkpointing 1")
    if cfg.ckpt_dir or cfg.resume_from or cfg.eval_every or cfg.warmup_iters:
        raise NotImplementedError(
            "checkpoints, periodic eval and LR warmup are not supported here"
        )
    return cfg, args


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    cli = list(sys.argv[1:] if argv is None else argv)
    cfg, args = parse_args(cli)
    if not torchtpu_runtime.under_torchrun():
        torchtpu_runtime.relaunch_under_torchrun(_MODULE, cli, args.nproc_per_node)
        return
    torchtpu_runtime.load_runtime()
    tpu_kernels.register()
    if args.attention_backend == "pallas":
        attention.install()
    if args.fused_hstu:
        fused_hstu.install()
    dist.init_process_group("cpu:gloo,tpu:tpu")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device("tpu")
    torch.manual_seed(cfg.seed)
    module = build_module(cfg, args, device)
    # Per-rank seeds from here: the random `debug` dataset samples from the
    # global RNG, so a shared seed would give every rank the same batches.
    torch.manual_seed(cfg.seed + rank)
    step_fn = VanillaTPUStep(module, device, world, args, cfg)
    train_dl, eval_dl = make_loaders(cfg, module, world, rank)
    train(step_fn, train_dl, cfg, args, rank)
    if cfg.num_eval_batches:
        evaluate(step_fn, eval_dl, cfg, rank)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
