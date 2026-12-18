# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Command-line configuration shared by the DLRMv3 GPU and TPU trainers.

Replaces the generative-recommenders gin files: the model architecture comes
from ``generative_recommenders.dlrm_v3.configs`` keyed by ``--dataset``, and
every training knob is a flag.
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from generative_recommenders.dlrm_v3.configs import (
    get_embedding_table_config,
    get_hstu_configs,
)
from generative_recommenders.modules.dlrm_hstu import DlrmHSTUConfig
from recir.examples.dlrmv3.common import yambda
from recir.examples.dlrmv3.common.model import FeatureLayout
from torchrec.distributed.embedding_types import OptimType
from torchrec.modules.embedding_configs import DataType, EmbeddingConfig
from torchrec.optim.clipping import GradientClipping
from torchrec.optim.warmup import WarmupPolicy, WarmupStage


@dataclass
class OptimizerConfig:
    """One optimizer's settings (a ``recir.training.optim.OptimConfig``)."""

    optim_type: OptimType
    lr: float
    eps: float = 1e-8
    beta1: float = 0.9
    beta2: float = 0.999
    weight_decay: float = 0.0
    gradient_clipping: GradientClipping = GradientClipping.NONE
    max_gradient: float = 1.0
    lr_warmup_schedule: List[WarmupStage] = field(default_factory=list)


@dataclass
class OptimizerGroup:
    default: OptimizerConfig


@dataclass
class OptimizerConfigs:
    """Dense + sparse settings (a ``recir.training.setup.RecOptimizerConfig``)."""

    dense: OptimizerGroup
    sparse: OptimizerGroup


# Shapes applied by ``--arch`` to the flags left at 0.
ARCH_PRESETS: Dict[str, Dict[str, int]] = {
    "dlrmv3": {},
    # RankFM (xsurface): the same 512-wide STU layers (4 heads, 128/128 attention
    # dims), 14 of them like its 3 + 11, 256-wide tables projected to 512, and a
    # history that gives full causal attention its ~150 GFLOP per row (fwd+bwd).
    "rankfm": {"num_layers": 14, "embedding_dim": 256, "uih_len": 768},
}

# RankFM's production optimizers
# (`model_v5_hstu_standalone_cint_datafm_fm_xsurface_config._optimizer_config`),
# selected by ``--recipe rankfm`` in place of the ``dense_*``/``sparse_*`` flags.
# RankFM warms both up and then holds the LR constant (no decay).
RANKFM_DENSE_OPTIMIZER: Dict[str, Any] = {
    "optim_type": OptimType.ADAMW,
    "lr": 4e-4,
    "eps": 1e-5,
    "beta1": 0.9,
    "beta2": 0.998,
    "weight_decay": 1e-4,
    "gradient_clipping": GradientClipping.VALUE,
    "max_gradient": 1.0,
}
RANKFM_SPARSE_OPTIMIZER: Dict[str, Any] = {
    "optim_type": OptimType.ROWWISE_ADAGRAD,
    "lr": 0.02,
    "eps": 1e-3,
}
# The LR at the first step of ``--warmup_steps``, as a fraction of the base LR
# (RankFM's warmup value).
WARMUP_START = 0.1


@dataclass
class DLRMv3TrainConfig:
    dataset: str = "debug"
    data_root: str = ""
    # Max UIH events per row (most recent kept) and candidates per row; 0 means
    # "derive from the dataset's HSTU config". ``uih_budget`` is the average UIH
    # tokens per real row each block reserves (default ``uih_len``: nothing is
    # ever trimmed); smaller budgets need fewer dummy rows. See FeatureLayout.
    uih_len: int = 0
    num_candidates: int = 0
    uih_budget: int = 0
    batch_size: int = 16
    num_workers: int = 2
    train_split: float = 0.75
    num_epochs: int = 1
    num_train_batches: Optional[int] = None
    num_eval_batches: Optional[int] = None
    eval_every: int = 0
    log_every: int = 10
    dense_optim: str = "adam"
    dense_lr: float = 1e-3
    dense_betas: List[float] = field(default_factory=lambda: [0.95, 0.999])
    sparse_optim: str = "rowwise_adagrad"
    sparse_lr: float = 1e-3
    eps: float = 1e-8
    warmup_iters: int = 0
    # "gr" builds the optimizers from the dense_*/sparse_* flags; "rankfm" uses
    # RANKFM_DENSE_OPTIMIZER and RANKFM_SPARSE_OPTIMIZER. ``warmup_steps`` ramps
    # both LRs linearly from WARMUP_START to 1x, then holds; 0 means no ramp.
    recipe: str = "gr"
    warmup_steps: int = 0
    ckpt_dir: str = ""
    ckpt_every: int = 0
    resume_from: str = ""
    tb_dir: str = ""
    seed: int = 0
    # Small-scale overrides for smoke tests (0 keeps the dataset config).
    embedding_dim: int = 0
    num_layers: int = 0
    hash_size: int = 0
    # Model shape preset (ARCH_PRESETS); explicit flags win.
    arch: str = "dlrmv3"
    # bf16 autocasts the HSTU trunk (activations and matmuls) and keeps fp32
    # weights, as the GPU trainer does; fp32 runs the whole model in fp32.
    dense_dtype: str = "bf16"

    def __post_init__(self) -> None:
        if self.arch not in ARCH_PRESETS:
            raise ValueError(f"--arch must be one of {sorted(ARCH_PRESETS)}")
        if self.dense_dtype not in ("bf16", "fp32"):
            raise ValueError("--dense_dtype must be bf16 or fp32")
        if self.recipe not in ("gr", "rankfm"):
            raise ValueError("--recipe must be gr or rankfm")
        for name, value in ARCH_PRESETS[self.arch].items():
            if not getattr(self, name):
                setattr(self, name, value)

    @property
    def bf16_training(self) -> bool:
        return self.dense_dtype == "bf16"

    def hstu_config(self) -> DlrmHSTUConfig:
        if yambda.is_yambda(self.dataset):
            cfg = yambda.hstu_config()
        else:
            cfg = get_hstu_configs(self.dataset)
        if self.embedding_dim:
            cfg.hstu_embedding_table_dim = self.embedding_dim
        if self.num_layers:
            cfg.hstu_attn_num_layers = self.num_layers
        return cfg

    def embedding_tables(self) -> Dict[str, EmbeddingConfig]:
        if yambda.is_yambda(self.dataset):
            base = yambda.embedding_tables(
                yambda.read_meta(self.data_root, self.dataset)
            )
        else:
            base = get_embedding_table_config(self.dataset)
        # Tables train in fp32, like the dense model consuming their lookups
        # (the dataset configs declare fp16, an inference storage choice).
        # init_fn=None: the dataset configs' init_fn is torchrec's default
        # uniform, bounded for their own row count; the resized table gets its own.
        return {
            name: dataclasses.replace(
                t,
                embedding_dim=self.embedding_dim or t.embedding_dim,
                num_embeddings=self.hash_size or t.num_embeddings,
                data_type=DataType.FP32,
                init_fn=None,
            )
            for name, t in base.items()
        }

    def resolved_uih_len(self, hstu: DlrmHSTUConfig) -> int:
        if self.uih_len:
            return self.uih_len
        contextual = sum(dict(hstu.contextual_feature_to_max_length or {}).values())
        return hstu.max_seq_len - hstu.max_num_candidates - contextual

    def resolved_num_candidates(self, hstu: DlrmHSTUConfig) -> int:
        return self.num_candidates or hstu.max_num_candidates

    def layout(self, hstu: DlrmHSTUConfig) -> FeatureLayout:
        return FeatureLayout.from_config(
            hstu,
            self.resolved_uih_len(hstu),
            self.resolved_num_candidates(hstu),
            self.uih_budget,
        )

    def _warmup(self) -> List[WarmupStage]:
        if self.warmup_steps and self.warmup_iters:
            raise ValueError("pass --warmup_steps or --warmup_iters, not both")
        if self.warmup_steps:
            return [
                WarmupStage(
                    policy=WarmupPolicy.LINEAR,
                    max_iters=self.warmup_steps,
                    value=WARMUP_START,
                )
            ]
        if not self.warmup_iters:
            return []
        return [
            # Start at 1/warmup_iters of the base LR, not 0: the tensor-LR Adam
            # (capturable=True) divides by the LR, so a zero LR gives NaN.
            WarmupStage(
                policy=WarmupPolicy.LINEAR,
                max_iters=self.warmup_iters,
                value=1.0 / self.warmup_iters,
            )
        ]

    def dense_optimizer(self) -> OptimizerConfig:
        if self.recipe == "rankfm":
            return OptimizerConfig(
                **RANKFM_DENSE_OPTIMIZER, lr_warmup_schedule=self._warmup()
            )
        return OptimizerConfig(
            optim_type=OptimType[self.dense_optim.upper()],
            lr=self.dense_lr,
            eps=self.eps,
            beta1=self.dense_betas[0],
            beta2=self.dense_betas[1],
            lr_warmup_schedule=self._warmup(),
        )

    def sparse_optimizer(self) -> OptimizerConfig:
        if self.recipe == "rankfm":
            return OptimizerConfig(
                **RANKFM_SPARSE_OPTIMIZER, lr_warmup_schedule=self._warmup()
            )
        return OptimizerConfig(
            optim_type=OptimType[self.sparse_optim.upper()],
            lr=self.sparse_lr,
            eps=self.eps,
            lr_warmup_schedule=self._warmup(),
        )

    def optimizer_configs(self) -> OptimizerConfigs:
        return OptimizerConfigs(
            dense=OptimizerGroup(self.dense_optimizer()),
            sparse=OptimizerGroup(self.sparse_optimizer()),
        )


def add_config_args(parser: argparse.ArgumentParser) -> None:
    for f in dataclasses.fields(DLRMv3TrainConfig):
        default = (
            f.default_factory()
            if f.default_factory is not dataclasses.MISSING
            else f.default
        )
        flag = f"--{f.name}"
        if isinstance(default, list):
            parser.add_argument(flag, type=float, nargs="+", default=default)
        elif default is None:
            parser.add_argument(flag, type=int, default=None)
        else:
            parser.add_argument(flag, type=type(default), default=default)


def config_from_args(args: argparse.Namespace) -> DLRMv3TrainConfig:
    names = {f.name for f in dataclasses.fields(DLRMv3TrainConfig)}
    return DLRMv3TrainConfig(**{k: v for k, v in vars(args).items() if k in names})


def parse_config(
    argv: Optional[Sequence[str]] = None,
    extra: Optional[argparse.ArgumentParser] = None,
) -> tuple[DLRMv3TrainConfig, argparse.Namespace]:
    parser = extra or argparse.ArgumentParser()
    add_config_args(parser)
    args = parser.parse_args(argv)
    return config_from_args(args), args
