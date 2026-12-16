# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""FX pass: insert recir::shard_tp markers to tensor-parallel the DiT across chiplets.

Used via ``backend.optimize_passes`` (after trace, before lowering), like the Splash
swap pass. It inserts ``recir::shard_tp(x, dim)`` markers -- identity in eager, but
``jax.lax.with_sharding_constraint`` on the TPU lowering -- at the two points where
the fused DiT weights must be column-split so GSPMD partitions the matmuls (and
inserts the matching all-reduce) with the model untouched:

  (a) Attention inputs. The q/k/v feeding attention are marked sharded on the HEAD
      axis. GSPMD propagates that back through the transpose/unbind/view to
      column-split the fused QKV projection (each chiplet computes its head-half of
      q/k/v). Match either host SDPA or its Splash replacement. The lowering
      handles the kernel's layout; this pass constrains its inputs.

  (b) The SiLU-gated MLP. In ``silu(x1) * x2`` (the fork's SiLUActivation, where
      x1/x2 are the two halves of the fused up-projection), x1 and x2 are marked
      sharded on their last (hidden) axis. GSPMD column-splits the up-projection and
      row-splits the down-projection. Marking the two halves -- not the fused
      up-projection output -- is required: a contiguous split of the [gate|up] axis
      would put gate and up on different chiplets and break the elementwise gate.

Matching is on graph structure + tensor metadata (multi-head attention; silu*mul),
not module names, so the pass lives in shared recir code. When attention marking
is enabled, the pass requires an attention match independently of any MLP matches. The premise (one constraint -> GSPMD column/row split + all-reduce, for
both plain and fused weights) is validated in
``recir/tests/xla/test_tp_gspmd_premise.py``.

API map:
  insert_tensor_parallel_markers(gm, *, mark_attention) -> gm   the pass; the only entry point.
"""

from __future__ import annotations

from importlib import import_module

import torch

# @dep=//recir/ops:shard_tp_op
# @dep=//recir/ops:splash_attention_op
# @dep=//recir/torchax:torchax

__all__ = ["insert_tensor_parallel_markers", "shard_tp_insert"]

# The node F.scaled_dot_product_attention becomes on the recir host-trace path
# (device_type="cpu") -- the same node the Splash swap pass matches.
_SDPA_TARGET = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default
_SILU = torch.ops.aten.silu.default
_MUL = torch.ops.aten.mul.Tensor

# Klein9B DiT attention: 32 heads, head_dim 128. The VAE attention is 1 head, so
# heads>1 & head_dim==128 exclude it (mirrors the Splash swap pass).
_DIT_HEAD_DIM = 128


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def insert_tensor_parallel_markers(
    gm: torch.fx.GraphModule, *, mark_attention: bool = True
) -> torch.fx.GraphModule:
    """Mark DiT attention heads and gated-MLP inputs for tensor parallelism.

    For example, Q/K/V with shape [1, 4, 512, 128] (batch, heads, sequence,
    head dimension) are marked on axis 1 for either SDPA or Splash. Pass
    ``mark_attention=False`` to mark only the gated-MLP hidden axis.
    """
    _register_tensor_parallel_ops(mark_attention=mark_attention)
    attention_targets = (
        (_SDPA_TARGET, torch.ops.recir.splash_attention.default)
        if mark_attention
        else ()
    )
    graph = gm.graph
    attention_markers = 0
    mlp_markers = 0

    for node in list(graph.nodes):
        if node.op != "call_function":
            continue

        # (a) Attention: mark q/k/v on the head axis (dim 1 of [B, H, L, D]).
        if (
            mark_attention
            and node.target in attention_targets
            and _has_dit_attention_shape(node)
        ):
            marked_inputs: set[torch.fx.Node] = set()
            for qkv in node.args[:3]:
                if isinstance(qkv, torch.fx.Node) and qkv not in marked_inputs:
                    marked_inputs.add(qkv)
                    _insert_sharding_marker_on_edge(
                        graph, qkv, node, 1
                    )  # q/k/v's user is the attention
                    attention_markers += 1
            continue

        # (b) SiLU-gated MLP: mark both halves on the last (hidden) axis.
        gate = _match_silu_gate_operands(node)
        if gate is not None:
            silu_node, x2 = gate
            x1 = silu_node.args[0]
            if not isinstance(x1, torch.fx.Node):
                continue
            s1, s2 = _get_tensor_shape(x1), _get_tensor_shape(x2)
            if s1 is None or s1 != s2 or len(s1) < 2:
                continue
            last = len(s1) - 1
            _insert_sharding_marker_on_edge(
                graph, x1, silu_node, last
            )  # x1's user is the silu
            _insert_sharding_marker_on_edge(
                graph, x2, node, last
            )  # x2's user is the mul
            mlp_markers += 2

    if mark_attention:
        assert attention_markers > 0, (
            "insert_tensor_parallel_markers matched no DiT attention inputs"
        )
    else:
        assert mlp_markers > 0, (
            "insert_tensor_parallel_markers matched no SiLU-gated MLP inputs"
        )

    graph.lint()
    gm.recompile()
    return gm


# Preserve the name used by the standalone MLP-only TP app wiring.
shard_tp_insert = insert_tensor_parallel_markers


# ---------------------------------------------------------------------------
# Internal helpers (depth-first, in call order from insert_tensor_parallel_markers)
# ---------------------------------------------------------------------------


def _register_tensor_parallel_ops(*, mark_attention: bool) -> None:
    """Load the marker schema before its lowering on first pass use.

    For example, an MLP-only graph needs the marker but not the Splash schema.
    Python caches the imports for subsequent graphs.
    """
    import_module("recir.ops.shard_tp_op")
    import_module("recir.torchax.ops.jshard_tp")
    if mark_attention:
        import_module("recir.ops.splash_attention_op")


def _has_dit_attention_shape(node: torch.fx.Node) -> bool:
    shape = _get_tensor_shape(node.args[0]) if node.args else None
    if shape is None or len(shape) != 4:
        return False
    _, heads, _seq, head_dim = shape
    return heads > 1 and head_dim == _DIT_HEAD_DIM


def _get_tensor_shape(node: object) -> tuple[int, ...] | None:
    if not isinstance(node, torch.fx.Node):
        return None
    val = node.meta.get("val")
    if val is None or not hasattr(val, "shape"):
        return None
    return tuple(int(d) for d in val.shape)


def _insert_sharding_marker_on_edge(
    graph: torch.fx.Graph,
    node_to_shard: torch.fx.Node,
    node_user: torch.fx.Node,
    dim: int,
) -> None:
    # Splice shard_tp(node_to_shard, dim) into the single edge
    # node_to_shard -> node_user.
    #
    # Only that one user is rewired. Any OTHER user of node_to_shard keeps reading
    # the unconstrained value, so GSPMD stays free to choose its own best layout
    # there rather than inheriting this one. The backward effect is unaffected
    # either way: the marker itself reads node_to_shard, so the constraint still
    # propagates to its producer (the fused weight).
    with graph.inserting_before(node_user):
        marked = graph.call_function(
            torch.ops.recir.shard_tp.default, args=(node_to_shard, dim)
        )
    marked.meta["val"] = node_to_shard.meta.get("val")
    node_user.replace_input_with(node_to_shard, marked)


def _match_silu_gate_operands(
    node: torch.fx.Node,
) -> tuple[torch.fx.Node, torch.fx.Node] | None:
    """If node is ``silu(x1) * x2`` return (silu_node, x2), else None."""
    if node.op != "call_function" or node.target is not _MUL:
        return None
    a, b = node.args[0], node.args[1]
    if not isinstance(a, torch.fx.Node) or not isinstance(b, torch.fx.Node):
        return None
    if a.target is _SILU:
        return a, b
    if b.target is _SILU:
        return b, a
    return None
