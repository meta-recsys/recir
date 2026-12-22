# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The Pallas attention and fused HSTU layer ops on CPU, for tests.

``torch.tpu.pallas.jax_op`` needs torch_tpu, so ``_cpu_jax_op`` stands in for
it: a CPU custom op that runs the same JAX function on numpy copies. Run the
kernels with ``interpret=True``.
"""

import functools
from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np
import torch
import torch.utils._pytree as pytree
from recir.examples.dlrmv3.torchtpu import attention, fused_hstu

_TAIL = "Tensor seq_offsets, Tensor num_targets, float alpha, int max_seq_len, int num_heads, bool interpret"
_POSTPROC_TAIL = (
    "Tensor attn, Tensor u, Tensor weight, Tensor bias, Tensor out_weight,"
    " Tensor key, float eps, float keep_prob, bool interpret"
)
_SCHEMAS = {
    "hstu_attention_fwd": f"(Tensor q, Tensor k, Tensor v, {_TAIL}) -> Tensor",
    "hstu_attention_bwd": (
        f"(Tensor grad_out, Tensor q, Tensor k, Tensor v, {_TAIL})"
        " -> (Tensor, Tensor, Tensor)"
    ),
    "hstu_preprocess_fwd": (
        "(Tensor x, Tensor ln_weight, Tensor ln_bias, Tensor weight, Tensor bias,"
        " float eps, int[] widths, bool interpret) -> (Tensor, Tensor, Tensor, Tensor)"
    ),
    "hstu_preprocess_bwd": (
        "(Tensor du, Tensor dv, Tensor dq, Tensor dk, Tensor x, Tensor ln_weight,"
        " Tensor ln_bias, Tensor weight, float eps, bool interpret)"
        " -> (Tensor, Tensor, Tensor, Tensor, Tensor)"
    ),
    "hstu_postproc_fwd": f"(Tensor res, {_POSTPROC_TAIL}) -> Tensor",
    "hstu_postproc_bwd": (
        f"(Tensor grad, {_POSTPROC_TAIL}) -> (Tensor, Tensor, Tensor, Tensor, Tensor)"
    ),
}


def _cpu_jax_op(name: str, fn: Callable[..., Any]) -> Any:
    def impl(*args: Any) -> Any:
        out = fn(
            *(
                jnp.asarray(a.numpy()) if isinstance(a, torch.Tensor) else a
                for a in args
            )
        )
        return pytree.tree_map(lambda x: torch.from_numpy(np.array(x)), out)

    schema = _SCHEMAS[name.split("::")[1]]
    return torch.library.custom_op(name, impl, mutates_args=(), schema=schema)


@functools.cache
def cpu_ops() -> attention.HstuOps:
    return attention.make_ops(_cpu_jax_op, "dlrmv3_tpu_test")


@functools.cache
def cpu_fused_ops() -> fused_hstu.FusedOps:
    return fused_hstu.make_ops(_cpu_jax_op, "dlrmv3_tpu_test")
