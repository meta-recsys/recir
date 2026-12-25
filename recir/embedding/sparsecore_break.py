# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""The SparseCore lookup and update as a device-resident graph break.

A model whose embedding module trains some tables with ``SparseCoreRowwiseTables``
plants zero stand-ins for their activations at trace time (``plant_stand_ins``),
and its dispatcher replaces them in each traced graph with the host lookup and the
device update (``install_dispatch``). What stays with the model is where the
break's inputs come from and how its lookup reads host ids from them.
``TPUSparseArch`` (recir/embedding/tpu.py) is one such model.
"""

import logging
import os
from typing import Any, Callable, List, Optional, Sequence, Tuple

import torch
from recir.embedding.sparsecore_rowwise import SparseCoreRowwiseTables
from recir.lowering import companion as companion_lib
from recir.lowering.xla_lower import _get_global_devices, _gspmd_mesh
from recir.ops.eager_dispatch import (
    backward_indices,
    install_graph_break_dispatch,
    mark_input,
    mark_output_with_device_bwd,
)

logger: logging.Logger = logging.getLogger(__name__)

GRAD_ANCHOR: str = "_sparsecore_grad_anchor"


def global_mesh() -> Tuple[Any, str]:
    """The compiled step's GSPMD mesh over every device and its batch axis, which
    the SparseCore tables are sharded over."""
    devices = _get_global_devices()
    mesh, axis, hybrid = _gspmd_mesh(devices, len(devices))
    assert not hybrid, "SparseCore tables need a one-axis mesh"
    return mesh, axis


def max_ids_per_partition() -> int:
    """JTE's per-partition id limit: RECIR_SPARSECORE_MAX_IDS_PER_PARTITION
    (default 12288). It sizes the lookup's SparseCore buffers; per table,
    RECIR_SPARSECORE_MAX_IDS_PER_PARTITION_BY_TABLE lowers it."""
    return int(os.environ.get("RECIR_SPARSECORE_MAX_IDS_PER_PARTITION", "12288"))


def add_grad_anchor(module: torch.nn.Module) -> None:
    """Gives ``module``'s stand-ins a gradient path, so their backward markers are
    traced: a zero parameter that gets a zero gradient. It stays out of the state
    dict, so the checkpoint matches one without SparseCore tables; keep it out of
    the optimizers too."""
    module.register_parameter(GRAD_ANCHOR, torch.nn.Parameter(torch.zeros(())))
    module._register_state_dict_hook(_drop_anchor)
    module.register_load_state_dict_post_hook(_anchor_not_missing)


def _drop_anchor(
    module: torch.nn.Module, state_dict: Any, prefix: str, local_metadata: Any
) -> None:
    state_dict.pop(prefix + GRAD_ANCHOR, None)


def _anchor_not_missing(module: torch.nn.Module, incompatible: Any) -> None:
    for key in [k for k in incompatible.missing_keys if k.endswith(GRAD_ANCHOR)]:
        incompatible.missing_keys.remove(key)


def plant_stand_ins(
    anchor: torch.Tensor,
    prefix: str,
    inputs: Sequence[torch.Tensor],
    shapes: Sequence[Tuple[int, int]],
) -> List[torch.Tensor]:
    """Zero float32 stand-ins of ``shapes``, marked as the outputs (and backward
    inputs) of the break ``prefix`` whose inputs are ``inputs``. ``anchor``: the
    grad anchor (``add_grad_anchor``), or a sum of several."""
    marked = [mark_input(x, prefix, i) for i, x in enumerate(inputs)]
    tie = anchor * 0
    for x in marked:
        tie = tie + x.to(torch.float32).sum() * 0
    return [
        mark_output_with_device_bwd(
            marked[0].new_zeros(shape, dtype=torch.float32) + tie,
            prefix,
            i,
            deps=marked,
        )
        for i, shape in enumerate(shapes)
    ]


def bf16_gradients(gm: torch.fx.GraphModule, bwd_prefix: str) -> None:
    """Hand the SparseCore backward a bf16 gradient where the traced one is a bf16
    gradient cast up to f32: the model casts the f32 lookup output to bf16, so
    autograd casts that cast's gradient back. The exchange sums in f32, so the
    update is the same, and the gradients are written, stacked and sorted at half
    the bytes."""
    casts = (
        torch.ops.aten._to_copy.default,
        torch.ops.prims.convert_element_type.default,
    )
    for marker in list(gm.graph.nodes):
        if not (
            marker.op == "call_function"
            and marker.target is torch.ops.recir.mark_boundary.default
            and isinstance(marker.args[1], str)
            and marker.args[1].startswith(bwd_prefix)
        ):
            continue
        cast = marker.args[0]
        if not (
            isinstance(cast, torch.fx.Node)
            and cast.op == "call_function"
            and cast.target in casts
            and len(cast.users) == 1
        ):
            continue
        source = cast.args[0]
        out_val, in_val = cast.meta.get("val"), getattr(source, "meta", {}).get("val")
        if not (
            isinstance(out_val, torch.Tensor)
            and isinstance(in_val, torch.Tensor)
            and out_val.dtype == torch.float32
            and in_val.dtype == torch.bfloat16
            and out_val.shape == in_val.shape
        ):
            continue
        marker.replace_input_with(cast, source)
        marker.meta["val"] = in_val
        marker.meta.pop("tensor_meta", None)
        gm.graph.erase_node(cast)
    gm.recompile()


def bf16_activations(gm: torch.fx.GraphModule, out_prefix: str) -> List[int]:
    """Cast a SparseCore lookup output to bf16 before its graph-break marker where
    the model's only use of it is that cast (through sharding annotations), so the
    lookup returns bf16 rows: they are expanded to positions and passed on at half
    the bytes, with the same values. Returns the outputs' indices."""
    casts = (
        torch.ops.aten._to_copy.default,
        torch.ops.prims.convert_element_type.default,
    )
    indices = []
    for marker in list(gm.graph.nodes):
        if not (
            marker.op == "call_function"
            and marker.target is torch.ops.recir.mark_boundary.default
            and isinstance(marker.args[1], str)
            and marker.args[1].startswith(out_prefix)
        ):
            continue
        chain, node = [], marker
        while len(node.users) == 1:
            user = next(iter(node.users))
            if user.target is not torch.ops.recir.shard_batch0.default:
                break
            chain.append(user)
            node = user
        cast = next(iter(node.users)) if len(node.users) == 1 else None
        if not (
            cast is not None
            and cast.op == "call_function"
            and cast.target in casts
            and cast.args[0] is node
        ):
            continue
        out_val, in_val = cast.meta.get("val"), node.meta.get("val")
        if not (
            isinstance(out_val, torch.Tensor)
            and isinstance(in_val, torch.Tensor)
            and out_val.dtype == torch.bfloat16
            and in_val.dtype == torch.float32
            and out_val.shape == in_val.shape
        ):
            continue
        with gm.graph.inserting_before(marker):
            early = gm.graph.call_function(
                cast.target, (marker.args[0], *cast.args[1:]), dict(cast.kwargs)
            )
        early.meta = dict(cast.meta)
        cast.replace_all_uses_with(node)
        gm.graph.erase_node(cast)
        marker.replace_input_with(marker.args[0], early)
        for n in [marker, *chain]:
            n.meta["val"] = n.meta["val"].to(torch.bfloat16)
            n.meta.pop("tensor_meta", None)
        indices.append(int(marker.args[1][len(out_prefix) :]))
    gm.recompile()
    return sorted(indices)


def _expect_gradients(
    gm: torch.fx.GraphModule,
    prefix: str,
    sparsecore: SparseCoreRowwiseTables,
    names: Sequence[str],
) -> None:
    """Tells ``sparsecore`` which stand-ins (``names``, in output order) of
    ``gm``'s break ``prefix`` get a gradient. A graph without the break's
    backward (eval) leaves the train graphs' expectation as it is."""
    grads = backward_indices(gm, prefix)
    if not grads:
        return
    if len(grads) < len(names):
        logger.warning(
            "[sparsecore] features without a gradient (unused by the loss): %s",
            [n for i, n in enumerate(names) if i not in grads],
        )
    sparsecore.expect_gradients(grads)


def install_dispatch(
    gm: torch.fx.GraphModule,
    prefix: str,
    sparsecore: SparseCoreRowwiseTables,
    fwd_fn: Callable[..., List[Any]],
    names: Sequence[str],
    *,
    num_state_tensors: int,
    num_ranks: int,
) -> Optional[int]:
    """Replaces the break ``prefix`` in ``gm`` with ``fwd_fn`` (the break's inputs
    -> ``sparsecore.lookup``'s outputs, ``names`` in order) and ``sparsecore``'s
    update; returns the dispatch id (None without the break)."""
    _expect_gradients(gm, prefix, sparsecore, names)
    dispatch_id = install_graph_break_dispatch(
        gm,
        prefix,
        fwd_fn,
        num_state_tensors=num_state_tensors,
        num_ranks=num_ranks,
        bwd_fn=sparsecore.backward,
        device_resident=True,
        overlap_backward=sparsecore.overlap_backward,
    )
    if sparsecore.overlap_backward and dispatch_id is not None:
        companion_lib.register(dispatch_id, sparsecore.overlap_companion)
    return dispatch_id
