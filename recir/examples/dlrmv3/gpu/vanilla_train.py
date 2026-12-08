# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""DLRMv3 training on GPUs with plain PyTorch + torchrec (no recir).

The baseline that recir's trainers compare against: eager ``DlrmHSTU`` with
generative-recommenders' default Triton kernels, torchrec
``DistributedModelParallel`` with RowWiseAdagrad fused into backward, dense
Adam, and jagged batches from GR's ``collate_fn``. One process per GPU::

    torchrun --nproc_per_node=8 -m recir.examples.dlrmv3.gpu.vanilla_train \\
        --dataset debug --uih_len 1024 --batch_size 16 --num_train_batches 200

Each row keeps its ``--uih_len`` most recent history events, as recir's
``TokenBudgetCollate`` does, but batches stay jagged (no padding). Logs
``epoch E step N loss X (Y ms/step)`` like the recir trainers.

``--dataset yambda-<scale> --data_root <dir containing processed/>`` reads
recir's Yambda conversion (``common/yambda.py``, which needs no other recir
code) with its time split; other datasets come from GR's ``get_dataset``.
``--num_eval_batches N`` reports per-task NE on N eval batches after training.

``--num_layers`` and ``--embedding_dim`` resize the dataset's model as the recir
trainers' flags do (``--num_layers 14 --embedding_dim 256 --uih_len 768`` is
their ``--arch rankfm``). ``--dense_dtype bf16`` (default) keeps ``DlrmHSTU``'s
bf16 autocast of the HSTU trunk; ``fp32`` turns it off.

``--profile_steps N`` records training steps ``--profile_from`` + 1 to
``--profile_from`` + N with ``torch.profiler``: every rank writes
``trace_rank<R>.json.gz`` (Chrome/Perfetto) to ``--profile_dir``, by default
``$MVAI_PROFILER_DIR/$MVAI_JOB_NAME`` on mvai-cloud, and rank 0 logs the top
ops by GPU time.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import logging
import os
import time
from typing import Any, Dict, List, Sequence, Tuple
from unittest import mock

import gin
import torch
import torch.distributed as dist
from generative_recommenders.dlrm_v3.configs import (
    get_embedding_table_config,
    get_hstu_configs,
)
from generative_recommenders.dlrm_v3.datasets.dataset import collate_fn, Samples
from generative_recommenders.dlrm_v3.train import utils as gr_train_utils
from generative_recommenders.dlrm_v3.train.utils import (
    HammerToTorchDataset,
    make_optimizer_and_shard,
)
from generative_recommenders.dlrm_v3.utils import get_dataset, MetricsLogger
from generative_recommenders.modules.dlrm_hstu import DlrmHSTU, DlrmHSTUConfig
from recir.examples.dlrmv3.common import yambda
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from torchrec.distributed.planner import Topology
from torchrec.modules.embedding_configs import DataType, EmbeddingConfig
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

logger: logging.Logger = logging.getLogger(__name__)

Sample = Tuple[KeyedJaggedTensor, KeyedJaggedTensor]

# Optimizer settings of GR's gin/debug.gin, shared by the recir trainers.
_OPTIMIZER_GIN = """
dense_optimizer_factory_and_class.optimizer_name = "Adam"
dense_optimizer_factory_and_class.learning_rate = 0.001
dense_optimizer_factory_and_class.betas = (0.95, 0.999)
dense_optimizer_factory_and_class.eps = 1e-8
dense_optimizer_factory_and_class.weight_decay = 0
dense_optimizer_factory_and_class.momentum = 0
sparse_optimizer_factory_and_class.optimizer_name = "RowWiseAdagrad"
sparse_optimizer_factory_and_class.learning_rate = 0.001
sparse_optimizer_factory_and_class.betas = (0.95, 0.999)
sparse_optimizer_factory_and_class.eps = 1e-8
sparse_optimizer_factory_and_class.weight_decay = 0
sparse_optimizer_factory_and_class.momentum = 0
"""


def truncate_history(kjt: KeyedJaggedTensor, max_len: int) -> KeyedJaggedTensor:
    """Keep the ``max_len`` most recent (last) values of every feature."""
    lengths = kjt.lengths().tolist()
    if max(lengths, default=0) <= max_len:
        return kjt
    kept = [v[-max_len:] for v in torch.split(kjt.values(), lengths)]
    return KeyedJaggedTensor(
        keys=kjt.keys(),
        values=torch.cat(kept),
        lengths=torch.tensor([v.numel() for v in kept], dtype=torch.int64),
    )


class TruncatingCollate:
    """GR's ``collate_fn`` after capping each row's history at ``uih_len``."""

    def __init__(self, uih_len: int) -> None:
        self.uih_len = uih_len

    def __call__(self, samples: Sequence[Sample]) -> Samples:
        return collate_fn([(truncate_history(u, self.uih_len), c) for u, c in samples])


def make_loader(
    args: argparse.Namespace,
    dataset: HammerToTorchDataset,
    indices: range,
    world_size: int,
    rank: int,
    shuffle: bool = True,
) -> DataLoader:
    subset = Subset(dataset, indices)
    return DataLoader(
        subset,
        batch_size=args.batch_size,
        sampler=DistributedSampler(
            subset,
            num_replicas=world_size,
            rank=rank,
            shuffle=shuffle,
            seed=args.seed,
            drop_last=True,
        ),
        collate_fn=TruncatingCollate(args.uih_len),
        drop_last=True,
        num_workers=args.num_workers,
        # Citrine C0: pin_memory=True for efficient CPU-to-GPU transfer
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )


def hstu_config(args: argparse.Namespace) -> DlrmHSTUConfig:
    if yambda.is_yambda(args.dataset):
        hstu = yambda.hstu_config()
    else:
        hstu = get_hstu_configs(args.dataset)
    if args.num_layers:
        hstu.hstu_attn_num_layers = args.num_layers
    if args.embedding_dim:
        hstu.hstu_embedding_table_dim = args.embedding_dim
    return hstu


def build_data(
    args: argparse.Namespace,
) -> Tuple[DlrmHSTUConfig, Dict[str, EmbeddingConfig], HammerToTorchDataset, int]:
    """HSTU config, fp32 tables (like the recir trainers; the GR and Yambda
    configs declare fp16), the dataset and its number of training samples."""

    def fp32(tables: Dict[str, EmbeddingConfig]) -> Dict[str, EmbeddingConfig]:
        return {
            name: dataclasses.replace(
                t,
                embedding_dim=args.embedding_dim or t.embedding_dim,
                data_type=DataType.FP32,
                init_fn=None,
            )
            for name, t in tables.items()
        }

    hstu = hstu_config(args)
    if yambda.is_yambda(args.dataset):
        tables = fp32(
            yambda.embedding_tables(yambda.read_meta(args.data_root, args.dataset))
        )
        data = yambda.YambdaDataset(
            yambda.data_dir(args.data_root, args.dataset),
            tables,
            num_candidates=hstu.max_num_candidates,
            max_uih_len=args.uih_len,
        )
        # YambdaDataset follows GR's Dataset protocol without subclassing it.
        # pyrefly: ignore[bad-argument-type]
        return hstu, tables, HammerToTorchDataset(data), data.num_train_samples
    tables = fp32(get_embedding_table_config(args.dataset))
    cls, kwargs = get_dataset(name=args.dataset, new_path_prefix=args.data_root)
    data = cls(hstu_config=hstu, is_inference=False, embedding_config=tables, **kwargs)
    n_train = round(args.train_split * data.get_item_count())
    return hstu, tables, HammerToTorchDataset(data), n_train


def param_counts(model: DlrmHSTU) -> Tuple[int, int]:
    """Dense and sparse (embedding table) parameter counts."""
    sparse = sum(p.numel() for p in model._embedding_collection.parameters())
    return sum(p.numel() for p in model.parameters()) - sparse, sparse


def shard(
    model: DlrmHSTU, device: torch.device, world_size: int
) -> Tuple[torch.nn.Module, torch.optim.Optimizer]:
    """GR's ``make_optimizer_and_shard``, planned for ``LOCAL_WORLD_SIZE`` GPUs
    per host. Its ``Topology`` puts every rank on one host, so with more than
    one host rank r's shards are placed on ``cuda:r``."""
    local_world_size = int(os.environ["LOCAL_WORLD_SIZE"])

    def topology(**kwargs: Any) -> Topology:
        kwargs["local_world_size"] = local_world_size
        return Topology(**kwargs)

    with mock.patch.object(gr_train_utils, "Topology", topology):
        return make_optimizer_and_shard(model, device, world_size)


def profile_dir(args: argparse.Namespace) -> str:
    if args.profile_dir:
        return args.profile_dir
    return os.path.join(
        os.environ.get("MVAI_PROFILER_DIR", "profiler_traces"),
        os.environ.get("MVAI_JOB_NAME", "local"),
    )


def save_profile(
    args: argparse.Namespace, prof: torch.profiler.profile, rank: int
) -> None:
    out = profile_dir(args)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"trace_rank{rank}.json.gz")
    prof.export_chrome_trace(path)
    if rank == 0:
        logger.info(
            "profiled steps %d-%d, traces in %s; top ops by GPU time:\n%s",
            args.profile_from + 1,
            args.profile_from + args.profile_steps,
            out,
            prof.key_averages().table(
                sort_by="self_device_time_total", row_limit=40, max_name_column_width=80
            ),
        )


def train(
    args: argparse.Namespace,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: DataLoader,
    device: torch.device,
    rank: int,
) -> None:
    model.train()
    step = 0
    prof = torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    )
    t_last = time.perf_counter()
    for epoch in itertools.count():
        loader.sampler.set_epoch(epoch)  # pyrefly: ignore[missing-attribute]
        for sample in loader:
            if args.profile_steps and step == args.profile_from:
                prof.start()
            sample.to(device)
            optimizer.zero_grad()
            _, _, aux_losses, _, _, _ = model(
                sample.uih_features_kjt, sample.candidates_features_kjt
            )
            loss = torch.stack(list(aux_losses.values())).sum()
            loss.backward()
            optimizer.step()
            step += 1
            if args.profile_steps and step == args.profile_from + args.profile_steps:
                torch.cuda.synchronize(device)
                prof.stop()
                save_profile(args, prof, rank)
            if step % args.log_every == 0:
                torch.cuda.synchronize(device)
                now = time.perf_counter()
                if rank == 0:
                    logger.info(
                        "epoch %d step %d loss %.5f (%.1f ms/step)",
                        epoch,
                        step,
                        loss.item(),
                        1000.0 * (now - t_last) / args.log_every,
                    )
                t_last = now
            if step >= args.num_train_batches:
                return


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    metrics: MetricsLogger,
    num_batches: int,
    device: torch.device,
) -> Dict[str, float]:
    """Metrics over the first ``num_batches`` eval batches of every rank."""
    model.eval()
    metrics.reset(mode="eval")
    with torch.no_grad():
        for sample in itertools.islice(loader, num_batches):
            sample.to(device)
            cands = sample.candidates_features_kjt
            _, _, _, preds, labels, weights = model(sample.uih_features_kjt, cands)
            metrics.update(
                mode="eval",
                predictions=preds,
                labels=labels,
                weights=weights,
                num_candidates=cands.lengths().view(len(cands.keys()), -1)[0],
            )
    model.train()
    return metrics.compute(mode="eval")


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="debug")
    p.add_argument("--data_root", default="")
    p.add_argument("--uih_len", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=16, help="rows per GPU")
    p.add_argument("--num_train_batches", type=int, default=200)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--num_eval_batches", type=int, default=0, help="per GPU")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--train_split", type=float, default=0.75)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_layers", type=int, default=0, help="0: dataset config")
    p.add_argument("--embedding_dim", type=int, default=0, help="0: dataset config")
    p.add_argument("--dense_dtype", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--profile_steps", type=int, default=0, help="0: no profiling")
    p.add_argument("--profile_from", type=int, default=100)
    p.add_argument("--profile_dir", default="")
    return p.parse_args(argv)


def main(argv: List[str] | None = None) -> None:
    # FBGEMM's import-time `logging.warning` already gave the root logger a
    # WARNING-level handler.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    args = parse_args(argv)
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    # The random `debug` dataset samples from the global RNG (and so do the
    # loader workers' seeds): per-rank seeds keep ranks from training on the
    # same batches. DDP broadcasts rank 0's dense weights at wrap time.
    torch.manual_seed(args.seed + rank)
    gin.parse_config(_OPTIMIZER_GIN)

    hstu, tables, dataset, n_train = build_data(args)
    model = DlrmHSTU(
        hstu_configs=hstu,
        embedding_tables=tables,
        is_inference=False,
        bf16_training=args.dense_dtype == "bf16",
    )
    if rank == 0:
        dense, sparse = param_counts(model)
        logger.info(
            "model: %d layers, table dim %d, uih_len %d, %d candidates, "
            "bf16 trunk %s; %d dense / %d sparse params",
            hstu.hstu_attn_num_layers,
            hstu.hstu_embedding_table_dim,
            args.uih_len,
            hstu.max_num_candidates,
            model._bf16_training,
            dense,
            sparse,
        )
    model, optimizer = shard(model, device, world_size)

    n = dataset.dataset.get_item_count()
    loader = make_loader(args, dataset, range(n_train), world_size, rank)
    if rank == 0:
        logger.info(
            "dataset %s: %d train / %d eval samples; %d rows/step over %d GPUs",
            args.dataset,
            n_train,
            n - n_train,
            args.batch_size * world_size,
            world_size,
        )
    train(args, model, optimizer, loader, device, rank)
    peak = torch.tensor(torch.cuda.max_memory_allocated(device), device=device)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    if rank == 0:
        logger.info("peak GPU memory allocated: %.1f GiB", peak.item() / 2**30)
    if args.num_eval_batches > 0:
        eval_loader = make_loader(
            args, dataset, range(n_train, n), world_size, rank, shuffle=False
        )
        metrics = MetricsLogger(
            multitask_configs=hstu.multitask_configs,
            batch_size=args.batch_size * hstu.max_num_candidates,
            window_size=1000,
            device=device,
            rank=rank,
        )
        results = evaluate(model, eval_loader, metrics, args.num_eval_batches, device)
        if rank == 0:
            ne = {k: round(float(v), 4) for k, v in results.items() if "_ne/" in k}
            logger.info("eval over %d batches/GPU: %s", args.num_eval_batches, ne)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
