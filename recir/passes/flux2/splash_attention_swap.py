# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Replace host-traced DiT attention with the TorchAX Splash op."""

from __future__ import annotations

import operator
from importlib import import_module
from typing import cast

import torch
from recir.ops.pallas.splash_attention import DEFAULT_BLOCK_KV, DEFAULT_BLOCK_Q

# @dep=//recir/ops:splash_attention_op
# @dep=//recir/torchax:torchax

__all__ = ["swap_sdpa_for_splash"]

_TARGET = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default
_DIT_HEAD_DIM: int = 128


def swap_sdpa_for_splash(
    gm: torch.fx.GraphModule, *, shard_mode: str = "none"
) -> torch.fx.GraphModule:
    """Replace eligible CPU flash SDPA nodes in a graph and return that graph.

    For example, a bf16 Q/K/V of shape [1, 4, 512, 128] (batch, heads,
    sequence, head dimension) can become one Splash node when its SDPA uses
    default options and only the attention output is consumed.

    Pass ``shard_mode`` by keyword: compilation.py supplies flat state to passes
    that declare a second positional parameter. The mode supplies a GSPMD layout;
    jsplash_attention.py independently decides whether to wrap the kernel.
    """
    supported_shard_modes = _register_splash_attention_and_get_shard_modes()
    if shard_mode not in supported_shard_modes:
        raise ValueError(
            f"unknown shard_mode {shard_mode!r}; expected one of "
            f"{sorted(supported_shard_modes)}"
        )

    graph = gm.graph
    swapped = 0

    for node in list(graph.nodes):
        if node.op != "call_function" or node.target is not _TARGET:
            continue
        if not _has_supported_splash_inputs(node) or not _has_default_sdpa_options(
            node
        ):
            continue
        outputs = _get_replaceable_attention_outputs(node)
        if not outputs:
            continue

        q, k, v = node.args[:3]
        with graph.inserting_after(node):
            splash = graph.call_function(
                torch.ops.recir.splash_attention.default, args=(q, k, v, shard_mode)
            )
        splash.meta = outputs[0].meta.copy()
        for output in outputs:
            output.replace_all_uses_with(splash)
        for user in list(node.users):
            graph.erase_node(user)
        graph.erase_node(node)
        swapped += 1

    assert swapped > 0, f"splash_attention_swap found no eligible {_TARGET} nodes"
    graph.lint()
    gm.recompile()
    return gm


def _register_splash_attention_and_get_shard_modes() -> frozenset[str]:
    """Load the Torch schema and lowering, then read the schema's mode choices.

    For example, a graph can request ``head`` only after the pass reads the
    accepted modes from splash_attention_op.py. Python caches both imports.
    """
    schema_module = import_module("recir.ops.splash_attention_op")
    import_module("recir.torchax.ops.jsplash_attention")
    return schema_module.SHARD_MODES


def _has_supported_splash_inputs(node: torch.fx.Node) -> bool:
    """Check for the DiT-shaped Q/K/V this pass supports."""
    qkv_nodes = node.args[:3]
    if len(qkv_nodes) != 3 or not all(
        isinstance(arg, torch.fx.Node) for arg in qkv_nodes
    ):
        return False
    q, k, v = [cast(torch.fx.Node, arg).meta.get("val") for arg in qkv_nodes]
    if not isinstance(q, torch.Tensor) or q.ndim != 4:
        return False
    _, heads, seq, head_dim = q.shape
    return (
        heads > 1
        and head_dim == _DIT_HEAD_DIM
        and seq > 0
        and seq % DEFAULT_BLOCK_Q == 0
        and seq % DEFAULT_BLOCK_KV == 0
        and q.dtype == torch.bfloat16
        and all(
            isinstance(tensor, torch.Tensor)
            and tensor.shape == q.shape
            and tensor.dtype == q.dtype
            for tensor in (k, v)
        )
    )


def _has_default_sdpa_options(node: torch.fx.Node) -> bool:
    """Allow only unmasked, noncausal SDPA with no dropout or custom scale."""
    # The CPU flash SDPA schema puts dropout and causality after Q/K/V;
    # mask and scale are keyword-only. Normalize either spelling of defaults.
    for index, (name, default) in enumerate(
        (("dropout_p", 0.0), ("is_causal", False)), 3
    ):
        value = (
            node.args[index]
            if len(node.args) > index
            else node.kwargs.get(name, default)
        )
        if value != default:
            return False
    return node.kwargs.get("attn_mask") is None and node.kwargs.get("scale") is None


def _get_replaceable_attention_outputs(node: torch.fx.Node) -> list[torch.fx.Node]:
    """Collect reads of the first tuple element, or reject a live auxiliary read."""
    outputs = []
    for user in node.users:
        if (
            user.op != "call_function"
            or user.target is not operator.getitem
            or len(user.args) != 2
        ):
            return []
        index = user.args[1]
        if index == 0:
            outputs.append(user)
        elif index != 1 or user.users:
            return []
    return outputs
