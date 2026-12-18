# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-ignore-all-errors

"""FakeTensor (Meta dispatch) registration for TorchRec KJT operations.

TorchRec ``EmbeddingCollection.forward`` and
``EmbeddingBagCollection.forward`` call ``KJT.to_dict()``, which routes through
``length_per_key()`` -> ``_safe_tolist()`` -> ``tensor.tolist()``. That call is
data-dependent and breaks ``make_fx(tracing_mode="fake")`` with
``DataDependentOutputException: aten._local_scalar_dense.default``.

Strategy:
  1. Register a custom op ``recir_torchrec::kjt_split_per_feature`` whose
     real impl computes per-key index tensors after one batched D2H of the split
     boundaries, and whose fake (Meta) kernel emits
     fresh ``SymInt``-sized output tensors via ``new_dynamic_size()``.
     EBC uses a companion variant that also returns per-feature offsets and
     optional weights. Fixed-stride offset sizes stay shape-derived.
  2. Replace collection forwards with versions that call the custom op for the
     KJT split, then call ``nn.Embedding`` or ``embedding_bag`` per feature.
     These lookup nodes remain visible in the traced graph so HybridParallel
     can shard them row-wise.

Usage:
    from recir.ops.fake.kjt import patch_ebc_for_tracing, patch_ec_for_tracing
    patch_ec_for_tracing(model)
    patch_ebc_for_tracing(model)
    # Now make_fx(tracing_mode="fake") can trace supported collection paths.

EBC contract:
  * Every feature has the same stride within one invocation, while that shared
    stride may change between invocations.
  * Forward and parameter backward are traceable for unweighted and weighted
    inputs. Eager gradients to per-sample weights are preserved.
  * Variable-stride inputs and inverse-index reconstruction are not supported.
"""

import logging
import types
from collections.abc import Callable
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    EmbeddingCollection,
    process_pooled_embeddings,
    reorder_inverse_indices,
)
from torchrec.sparse.jagged_tensor import (
    _cuda_to_cpu_safe,
    JaggedTensor,
    KeyedJaggedTensor,
    KeyedTensor,
)
from torchrec.sparse.tensor_dict import maybe_td_to_kjt

logger: logging.Logger = logging.getLogger(__name__)

# Set on a collection whose forward a tracing patch replaced; patches skip it.
_TRACEABLE_PATCHED: str = "_recir_patched"

_op_registered: bool = False


def _register_kjt_split_op() -> None:
    """Register ``recir_torchrec::kjt_split_per_feature`` (idempotent)."""
    global _op_registered
    if _op_registered:
        return
    _op_registered = True

    @torch.library.custom_op("recir_torchrec::kjt_split_per_feature", mutates_args=())
    def kjt_split_per_feature(
        values: torch.Tensor,
        offsets: torch.Tensor,
        stride: int,
        num_keys: int,
    ) -> List[torch.Tensor]:
        """Real impl: split a flat KJT values tensor into per-key index tensors.

        ``offsets`` is the cumsum of lengths; slicing with stride yields per-key
        offsets: ``per_key_offsets[k] = offsets[k * stride]``.  Per-key value
        range is ``values[per_key_offsets[k]:per_key_offsets[k+1]]``.
        """
        # The graph may carry the stride captured during training. Derive the
        # runtime value from the actual offsets so serving requests with a
        # different batch size split correctly.
        runtime_stride = (offsets.numel() - 1) // num_keys
        per_key_offsets = offsets[::runtime_stride]
        # Citrine C6: batch the data-dependent boundaries into one D2H sync.
        host_offsets: List[int] = (
            _cuda_to_cpu_safe(per_key_offsets).tolist()
            if per_key_offsets.is_cuda
            else per_key_offsets.tolist()
        )
        out: List[torch.Tensor] = []
        for k in range(num_keys):
            start = host_offsets[k]
            end = host_offsets[k + 1]
            # Clone instead of slice-view: ``custom_op`` forbids any
            # output from aliasing an input.
            out.append(values[start:end].clone())
        return out

    @kjt_split_per_feature.register_fake
    def _(
        values: torch.Tensor,
        offsets: torch.Tensor,
        stride: int,
        num_keys: int,
    ) -> List[torch.Tensor]:
        """Fake kernel: emit one SymInt-sized output per key.

        Each per-feature length is data-dependent on ``lengths``, so we
        allocate a fresh dynamic-size symbol per output via
        ``torch.library.get_ctx().new_dynamic_size()``.  We then call
        ``torch._check_is_size`` on each symbol so PyTorch knows it
        represents a non-negative size, which lets downstream
        ``guard_size_oblivious`` predicates (e.g. ``s > 0`` inside
        ``switch_to_contiguous_if_needed``) evaluate optimistically
        instead of failing the strict ``torch._check`` default.
        Downstream ``aten.embedding`` propagates the symbol through
        the lookup.
        """
        ctx = torch.library.get_ctx()
        out: List[torch.Tensor] = []
        for _ in range(num_keys):
            sz = ctx.new_dynamic_size()
            torch._check_is_size(sz)
            out.append(values.new_empty(sz))
        return out

    @torch.library.custom_op("recir_torchrec::kjt_lengths_per_feature", mutates_args=())
    def kjt_lengths_per_feature(
        offsets: torch.Tensor,
        num_keys: int,
    ) -> List[torch.Tensor]:
        """Split KJT lengths per feature using the runtime request stride."""
        runtime_stride = (offsets.numel() - 1) // num_keys
        flat_lengths = offsets[1:] - offsets[:-1]
        return [
            flat_lengths[k * runtime_stride : (k + 1) * runtime_stride].clone()
            for k in range(num_keys)
        ]

    @kjt_lengths_per_feature.register_fake
    def _(
        offsets: torch.Tensor,
        num_keys: int,
    ) -> List[torch.Tensor]:
        # Mirror the real impl's stride instead of minting an unbacked size: a
        # fresh symbol gets equated to the batch symbol downstream, and that
        # assert can land in a lowered subgraph that does not bind the batch.
        runtime_stride = (offsets.shape[0] - 1) // num_keys
        return [offsets.new_empty(runtime_stride) for _ in range(num_keys)]

    split_bags = torch.library.custom_op(
        "recir_torchrec::kjt_split_per_feature_with_offsets", mutates_args=()
    )(_kjt_split_per_feature_with_offsets_impl)
    split_bags.register_fake(_kjt_split_per_feature_with_offsets_fake)
    split_bags.register_autograd(
        _split_backward,
        setup_context=_setup_split_context,
    )

    slice_eb = torch.library.custom_op(
        "recir_torchrec::kjt_slice_embedding_bag", mutates_args=()
    )(_kjt_slice_embedding_bag_impl)
    slice_eb.register_fake(_kjt_slice_embedding_bag_fake)
    slice_eb_bwd = torch.library.custom_op(
        "recir_torchrec::kjt_slice_embedding_bag_backward",
        mutates_args=(),
        schema=(
            "(Tensor grad_out, Tensor weight, Tensor values, "
            "Tensor lengths, int key_index, int num_keys, int mode, "
            "Tensor? per_sample_weights, bool needs_sample_weight_grad) "
            "-> (Tensor, Tensor?)"
        ),
    )(_kjt_slice_embedding_bag_backward_impl)
    slice_eb_bwd.register_fake(_kjt_slice_embedding_bag_backward_fake)
    slice_eb.register_autograd(
        _kjt_slice_embedding_bag_autograd_bwd,
        setup_context=_setup_kjt_slice_eb_context,
    )


def _validate_kjt_slice_eb_args(
    lengths: torch.Tensor,
    key_index: int,
    num_keys: int,
    mode: int,
    values: torch.Tensor,
    per_sample_weights: Optional[torch.Tensor],
) -> None:
    if mode not in (0, 1):
        raise ValueError(
            f"kjt_slice_embedding_bag supports sum(0) or mean(1), got {mode}"
        )
    if num_keys <= 0 or not (0 <= key_index < num_keys):
        raise ValueError(f"Invalid key_index={key_index} for num_keys={num_keys}")
    if lengths.dim() != 1:
        raise ValueError(
            f"kjt_slice_embedding_bag requires 1-D lengths, got {lengths.dim()}-D"
        )
    if per_sample_weights is not None and mode != 0:
        raise ValueError(
            "kjt_slice_embedding_bag supports per_sample_weights with sum(0) mode only"
        )
    if per_sample_weights is not None and per_sample_weights.shape != values.shape:
        raise ValueError(
            "kjt_slice_embedding_bag per_sample_weights must match values shape"
        )


def _slice_key(
    values: torch.Tensor,
    lengths: torch.Tensor,
    key_index: int,
    num_keys: int,
    per_sample_weights: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], int, int]:
    """Slice one feature's values, local offsets, and optional weights from a
    flat KJT for the non-TBE fallback path (TBE consumes flat KJTs directly)."""
    stride = lengths.shape[0] // num_keys
    global_offsets = torch.cat((lengths.new_zeros((1,)), lengths)).cumsum(dim=0)
    base_bag = key_index * stride
    # Citrine C6: fallback non-TBE slice; sharded GPU training lowers to FBGEMM TBE.
    bounds = global_offsets.index_select(
        0,
        torch.tensor(
            [base_bag, base_bag + stride], dtype=torch.int64, device=lengths.device
        ),
    )
    start, end = (int(v) for v in bounds.to("cpu").tolist())
    local_offsets = global_offsets[base_bag : base_bag + stride + 1] - start
    local_weights = (
        per_sample_weights[start:end].float()
        if per_sample_weights is not None
        else None
    )
    return values[start:end], local_offsets, local_weights, start, end


def _kjt_slice_embedding_bag_impl(
    weight: torch.Tensor,
    values: torch.Tensor,
    lengths: torch.Tensor,
    key_index: int,
    num_keys: int,
    mode: int,
    per_sample_weights: Optional[torch.Tensor],
) -> torch.Tensor:
    _validate_kjt_slice_eb_args(
        lengths, key_index, num_keys, mode, values, per_sample_weights
    )
    if lengths.shape[0] % num_keys != 0:
        raise ValueError(
            "kjt_slice_embedding_bag lengths must be divisible by num_keys"
        )
    stride = lengths.shape[0] // num_keys
    dim = weight.shape[1]
    if stride == 0 or dim == 0:
        return weight.new_empty((stride, dim))

    local_values, local_offsets, local_weights, _, _ = _slice_key(
        values, lengths, key_index, num_keys, per_sample_weights
    )
    return F.embedding_bag(
        local_values,
        weight.float(),
        local_offsets,
        mode="sum" if mode == 0 else "mean",
        per_sample_weights=local_weights,
        include_last_offset=True,
    ).to(weight.dtype)


def _kjt_slice_embedding_bag_fake(
    weight: torch.Tensor,
    values: torch.Tensor,
    lengths: torch.Tensor,
    key_index: int,
    num_keys: int,
    mode: int,
    per_sample_weights: Optional[torch.Tensor],
) -> torch.Tensor:
    _validate_kjt_slice_eb_args(
        lengths, key_index, num_keys, mode, values, per_sample_weights
    )
    torch._check(
        lengths.shape[0] % num_keys == 0,
        lambda: "kjt_slice_embedding_bag lengths must be divisible by num_keys",
    )
    return weight.new_empty((lengths.shape[0] // num_keys, weight.shape[1]))


def _kjt_slice_embedding_bag_backward_impl(
    grad_out: torch.Tensor,
    weight: torch.Tensor,
    values: torch.Tensor,
    lengths: torch.Tensor,
    key_index: int,
    num_keys: int,
    mode: int,
    per_sample_weights: Optional[torch.Tensor],
    needs_sample_weight_grad: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    stride = lengths.shape[0] // num_keys
    dim = weight.shape[1]
    need_sw = bool(needs_sample_weight_grad and per_sample_weights is not None)
    grad_sw = (
        torch.zeros_like(per_sample_weights)
        if need_sw and per_sample_weights is not None
        else None
    )
    if stride == 0 or dim == 0:
        return torch.zeros_like(weight), grad_sw

    local_values, local_offsets, local_weights, start, end = _slice_key(
        values, lengths, key_index, num_keys, per_sample_weights
    )
    w_fp32 = weight.float()
    g_fp32 = grad_out.float()
    _, offset2bag, bag_size, max_indices = torch.ops.aten._embedding_bag.default(
        w_fp32, local_values, local_offsets, False, mode, False, local_weights, True
    )
    grad_w = torch.ops.aten._embedding_bag_backward(
        g_fp32,
        local_values,
        local_offsets,
        offset2bag,
        bag_size,
        max_indices,
        weight.shape[0],
        False,
        mode,
        False,
        local_weights,
    )
    if grad_sw is not None:
        grad_sw[start:end] = torch.ops.aten._embedding_bag_per_sample_weights_backward(
            g_fp32, w_fp32, local_values, local_offsets, offset2bag, mode
        ).to(grad_sw.dtype)
    return grad_w.to(weight.dtype), grad_sw


def _kjt_slice_embedding_bag_backward_fake(
    grad_out: torch.Tensor,
    weight: torch.Tensor,
    values: torch.Tensor,
    lengths: torch.Tensor,
    key_index: int,
    num_keys: int,
    mode: int,
    per_sample_weights: Optional[torch.Tensor],
    needs_sample_weight_grad: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    del grad_out, values, lengths, key_index, num_keys, mode
    grad_sw = (
        torch.empty_like(per_sample_weights)
        if needs_sample_weight_grad and per_sample_weights is not None
        else None
    )
    return torch.empty_like(weight), grad_sw


def _setup_kjt_slice_eb_context(
    ctx: Any,
    inputs: Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
        int,
        int,
        Optional[torch.Tensor],
    ],
    output: torch.Tensor,
) -> None:
    del output
    weight, values, lengths, key_index, num_keys, mode, per_sample_weights = inputs
    ctx.save_for_backward(weight, values, lengths, per_sample_weights)
    ctx.key_index = key_index
    ctx.num_keys = num_keys
    ctx.mode = mode


def _kjt_slice_embedding_bag_autograd_bwd(
    ctx: Any,
    grad_out: torch.Tensor,
) -> Tuple[
    Optional[torch.Tensor],
    None,
    None,
    None,
    None,
    None,
    Optional[torch.Tensor],
]:
    weight, values, lengths, per_sample_weights = ctx.saved_tensors
    needs_w = ctx.needs_input_grad[0]
    needs_sw = bool(
        len(ctx.needs_input_grad) > 6
        and ctx.needs_input_grad[6]
        and per_sample_weights is not None
    )
    if not needs_w and not needs_sw:
        return None, None, None, None, None, None, None
    with torch.no_grad():
        grad_w, grad_sw = torch.ops.recir_torchrec.kjt_slice_embedding_bag_backward(
            grad_out,
            weight,
            values,
            lengths,
            ctx.key_index,
            ctx.num_keys,
            ctx.mode,
            per_sample_weights,
            needs_sw,
        )
    return (
        grad_w if needs_w else None,
        None,
        None,
        None,
        None,
        None,
        grad_sw if needs_sw else None,
    )


class _KJTSliceEmbeddingBagFunction(torch.autograd.Function):
    """Autograd wrapper with ``setup_context`` so ``torch.func.grad`` can
    differentiate through ``kjt_slice_embedding_bag``."""

    @staticmethod
    def forward(
        weight: torch.Tensor,
        values: torch.Tensor,
        lengths: torch.Tensor,
        key_index: int,
        num_keys: int,
        mode: int,
        per_sample_weights: Optional[torch.Tensor],
    ) -> torch.Tensor:
        return torch.ops.recir_torchrec.kjt_slice_embedding_bag(
            weight, values, lengths, key_index, num_keys, mode, per_sample_weights
        )

    setup_context = staticmethod(_setup_kjt_slice_eb_context)
    backward = staticmethod(_kjt_slice_embedding_bag_autograd_bwd)


def kjt_slice_embedding_bag(
    weight: torch.Tensor,
    values: torch.Tensor,
    lengths: torch.Tensor,
    key_index: int,
    num_keys: int,
    mode: int,
    per_sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Traceable pooled embedding lookup of feature ``key_index`` directly from
    a flat KJT's ``(values, lengths, per_sample_weights)``."""
    _register_kjt_split_op()
    if torch._C._functorch.peek_interpreter_stack() is not None:
        return _KJTSliceEmbeddingBagFunction.apply(
            weight, values, lengths, key_index, num_keys, mode, per_sample_weights
        )
    return torch.ops.recir_torchrec.kjt_slice_embedding_bag(
        weight, values, lengths, key_index, num_keys, mode, per_sample_weights
    )


def _stride_per_key(lengths: torch.Tensor, num_keys: int) -> List[int]:
    total_bags = lengths.numel()
    if total_bags % num_keys != 0:
        raise ValueError("KJT lengths must contain the same stride for every key")
    return [total_bags // num_keys] * num_keys


def _kjt_split_per_feature_with_offsets_impl(
    values: torch.Tensor,
    lengths: torch.Tensor,
    weights: Optional[torch.Tensor],
    num_keys: int,
) -> List[torch.Tensor]:
    if num_keys <= 0:
        raise ValueError("KJT key count must be positive")
    if weights is not None and weights.numel() != values.numel():
        raise ValueError("KJT weights must contain one value per ID")

    stride_per_key = _stride_per_key(lengths, num_keys)
    per_key_lengths = torch.split(lengths, stride_per_key)
    value_count_tensor = lengths.reshape(num_keys, stride_per_key[0]).sum(dim=1)
    # Citrine C6: batch the data-dependent value counts into one D2H sync.
    value_counts: List[int] = (
        _cuda_to_cpu_safe(value_count_tensor).tolist()
        if value_count_tensor.is_cuda
        else value_count_tensor.tolist()
    )
    per_key_values = [part.clone() for part in torch.split(values, value_counts)]
    per_key_offsets = [
        torch.cat((key_lengths.new_zeros((1,)), key_lengths)).cumsum(dim=0)
        for key_lengths in per_key_lengths
    ]
    per_key_weights = (
        [part.clone() for part in torch.split(weights, value_counts)]
        if weights is not None
        else []
    )
    return [*per_key_values, *per_key_offsets, *per_key_weights]


def _kjt_split_per_feature_with_offsets_fake(
    values: torch.Tensor,
    lengths: torch.Tensor,
    weights: Optional[torch.Tensor],
    num_keys: int,
) -> List[torch.Tensor]:
    if num_keys <= 0:
        raise ValueError("KJT key count must be positive")
    ctx = torch.library.get_ctx()
    value_sizes = [ctx.new_dynamic_size() for _ in range(num_keys)]
    for size in value_sizes:
        torch._check_is_size(size)
    offset_sizes = [lengths.numel() // num_keys + 1] * num_keys
    outputs = [values.new_empty(size) for size in value_sizes]
    outputs.extend(lengths.new_empty(size) for size in offset_sizes)
    if weights is not None:
        outputs.extend(weights.new_empty(size) for size in value_sizes)
    return outputs


def _setup_split_context(
    ctx: Any,
    inputs: tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        int,
    ],
    output: List[torch.Tensor],
) -> None:
    del output
    _, _, weights, num_keys = inputs
    ctx.num_keys = num_keys
    ctx.has_weights = weights is not None


def _split_backward(
    ctx: Any,
    grad_outputs: List[torch.Tensor],
) -> tuple[None, None, Optional[torch.Tensor], None]:
    grad_weights = torch.cat(grad_outputs[-ctx.num_keys :]) if ctx.has_weights else None
    return None, None, grad_weights, None


def _traceable_ec_forward(
    self: EmbeddingCollection,
    features: KeyedJaggedTensor,
) -> Dict[str, JaggedTensor]:
    """Replacement for ``EmbeddingCollection.forward`` that avoids ``to_dict``.

    Mirrors the original's iteration order and output contract:
    table-major over ``self.embeddings``, per-table iterating over
    ``_feature_names[i]`` and ``_embedding_names_by_table[i]`` in lockstep.
    Output dict is keyed by ``embedding_name`` (same as the original).

    KJT split goes through ``recir_torchrec::kjt_split_per_feature`` (with
    a SymInt fake kernel); per-feature ``nn.Embedding`` calls produce
    ``aten.embedding`` nodes visible to the tracer.
    """
    assert not features.variable_stride_per_key(), (
        "variable_stride_per_key KJTs are not supported by the traceable EC forward"
    )
    keys: List[str] = features.keys()
    num_keys: int = len(keys)
    flat_lengths: torch.Tensor = features.lengths()
    # Derive stride from a traced tensor dimension. KJT.stride() is a Python
    # integer and make_fx would otherwise bake the training batch size into the
    # inference graph, making a graph captured at batch N fail at serving batch 1.
    stride = flat_lengths.size(0) // num_keys

    per_key_indices: List[torch.Tensor] = (
        torch.ops.recir_torchrec.kjt_split_per_feature(
            features.values(),
            features.offsets(),
            stride,
            num_keys,
        )
    )
    per_key_lengths: List[torch.Tensor] = (
        torch.ops.recir_torchrec.kjt_lengths_per_feature(
            features.offsets(),
            num_keys,
        )
    )

    key_to_idx: Dict[str, int] = {k: i for i, k in enumerate(keys)}

    out: Dict[str, JaggedTensor] = {}
    for table_idx, emb_module in enumerate(self.embeddings.values()):
        feature_names: List[str] = self._feature_names[table_idx]
        embedding_names: List[str] = self._embedding_names_by_table[table_idx]
        for j, emb_name in enumerate(embedding_names):
            feat_name = feature_names[j]
            kjt_idx = key_to_idx[feat_name]
            indices = per_key_indices[kjt_idx]
            lookup = emb_module(indices)
            feat_lengths = per_key_lengths[kjt_idx]
            out[emb_name] = JaggedTensor(values=lookup, lengths=feat_lengths)
    return out


# Per key: its IDs, its bag offsets and, for a weighted collection, its weights.
_Bags = Dict[str, tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]


def _split_bags(features: KeyedJaggedTensor, weighted: bool) -> _Bags:
    """Split a fixed-stride KJT without inverse indices into each key's bags."""
    features = maybe_td_to_kjt(features, None)
    if features.variable_stride_per_key():
        raise NotImplementedError(
            "RecIR EBC tracing requires a fixed-stride KeyedJaggedTensor."
        )
    if features.inverse_indices_or_none() is not None:
        raise NotImplementedError(
            "RecIR EBC tracing does not support inverse-index reconstruction."
        )
    keys: List[str] = features.keys()
    weights = features.weights() if weighted else None
    split_outputs: List[torch.Tensor] = (
        torch.ops.recir_torchrec.kjt_split_per_feature_with_offsets(
            features.values(),
            features.lengths(),
            weights,
            len(keys),
        )
    )
    per_key_indices = split_outputs[: len(keys)]
    per_key_offsets = split_outputs[len(keys) : 2 * len(keys)]
    per_key_weights = split_outputs[2 * len(keys) :]
    return {
        key: (
            per_key_indices[index],
            per_key_offsets[index],
            per_key_weights[index] if weighted else None,
        )
        for index, key in enumerate(keys)
    }


def _pool_bags(ebc: EmbeddingBagCollection, bags: _Bags) -> KeyedTensor:
    """Look up and pool the bags of each of ``ebc``'s features, as its forward
    does."""
    flat_feature_names = [name for names in ebc._feature_names for name in names]
    # `_split_bags` rejects KJTs with inverse indices.
    inverse_indices = reorder_inverse_indices(
        inverse_indices=None,
        feature_names=flat_feature_names,
    )
    pooled_embeddings: List[torch.Tensor] = []
    for table_index, embedding_bag in enumerate(ebc.embedding_bags.values()):
        for feature_name in ebc._feature_names[table_index]:
            indices, offsets, weights = bags[feature_name]
            pooled_embeddings.append(
                embedding_bag(
                    input=indices,
                    offsets=offsets,
                    per_sample_weights=weights,
                ).float()
            )

    return KeyedTensor(
        keys=ebc._embedding_names,
        values=process_pooled_embeddings(
            pooled_embeddings=pooled_embeddings,
            inverse_indices=inverse_indices,
        ),
        length_per_key=ebc._lengths_per_embedding,
    )


def _traceable_ebc_forward(
    self: EmbeddingBagCollection,
    features: KeyedJaggedTensor,
) -> KeyedTensor:
    """Mirror native EBC forward with only KJT decomposition replaced."""
    return _pool_bags(self, _split_bags(features, self._is_weighted))


def _patch_collection_for_tracing(
    model: nn.Module,
    collection_type: type[nn.Module],
    forward: Callable[..., object],
) -> int:
    patched = 0
    for fqn, mod in model.named_modules():
        if not isinstance(mod, collection_type):
            continue
        if getattr(mod, _TRACEABLE_PATCHED, False):
            continue
        mod.forward = types.MethodType(forward, mod)
        setattr(mod, _TRACEABLE_PATCHED, True)
        patched += 1
        logger.info("Patched %s at %s for tracing", type(mod).__name__, fqn)
    return patched


def patch_ec_for_tracing(model: nn.Module) -> int:
    """Replace TorchRec EC forwards with the FakeTensor-traceable variant.

    Registers the KJT-split custom op (idempotent), then walks the module
    tree and monkey-patches each ``EmbeddingCollection`` forward. Caches
    per-instance metadata so re-invocation is a no-op.

    Returns the number of EC instances patched.
    """
    _register_kjt_split_op()
    return _patch_collection_for_tracing(
        model,
        EmbeddingCollection,
        _traceable_ec_forward,
    )


def patch_ebc_for_tracing(model: nn.Module) -> int:
    """Replace TorchRec EBC forwards with the KJT-split traceable variant."""
    _register_kjt_split_op()
    return _patch_collection_for_tracing(
        model,
        EmbeddingBagCollection,
        _traceable_ebc_forward,
    )
