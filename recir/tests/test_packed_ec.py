# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for recir.ops.fake.packed_ec. The fake trace runs anywhere; the real
deduplication kernel runs only on CUDA."""

import copy
import unittest
from typing import cast

import torch
import torch.fx as fx
from functorch import make_fx
from recir.ops.fake.kjt import patch_ec_for_tracing
from recir.ops.fake.packed_ec import patch_ec_for_packed_tracing
from torchrec.modules.embedding_configs import EmbeddingConfig
from torchrec.modules.embedding_modules import EmbeddingCollection
from torchrec.sparse.jagged_tensor import JaggedTensor, KeyedJaggedTensor

_KEYS: list[str] = ["f0", "f1", "f2", "f3"]


def _ec(device: torch.device) -> EmbeddingCollection:
    return EmbeddingCollection(
        tables=[
            EmbeddingConfig(
                name="table_a",
                embedding_dim=8,
                num_embeddings=64,
                feature_names=["f0", "f1", "f2"],
            ),
            EmbeddingConfig(
                name="table_b",
                embedding_dim=8,
                num_embeddings=16,
                feature_names=["f3"],
            ),
        ],
        device=device,
    )


def _per_key(
    per_key_ids: list[list[int]], stride: int, device: torch.device
) -> tuple[torch.Tensor, ...]:
    """Each key's IDs, all in its first row, then the KJT lengths."""
    lengths = []
    for ids in per_key_ids:
        lengths += [len(ids)] + [0] * (stride - 1)
    return (
        *(torch.tensor(ids, dtype=torch.int64, device=device) for ids in per_key_ids),
        torch.tensor(lengths, dtype=torch.int64, device=device),
    )


def _kjt(*per_key: torch.Tensor) -> KeyedJaggedTensor:
    """The KJT of ``_per_key``'s tensors, carrying explicit per-key sizes."""
    *values, lengths = per_key
    return KeyedJaggedTensor(
        keys=_KEYS,
        values=torch.cat(values),
        lengths=lengths,
        length_per_key=[value.shape[0] for value in values],
    )


def _packed(out: dict[str, JaggedTensor]) -> tuple[torch.Tensor, ...]:
    return tuple(
        tensor
        for key in _KEYS
        for tensor in (out[key].packed_values(), out[key].reverse_indices())
    )


# f0 repeats one ID, f1's IDs are unique, f2 has none, and f0 and f1 share one.
_IDS: list[list[int]] = [[5, 5, 5, 5], [1, 2, 3, 5], [], [7, 0, 7]]
# Distinct sizes above 1, so each key's size is its own symbol in a trace.
_TRACE_IDS: list[list[int]] = [[1, 2], [3, 4, 5], [6, 7, 8, 9], [1, 2, 3, 4, 5]]


class PackedEcTraceTest(unittest.TestCase):
    def test_trace_needs_the_input_per_key_sizes(self) -> None:
        ec = _ec(torch.device("cpu"))
        patch_ec_for_packed_tracing(ec, torch.bfloat16)

        def forward(*per_key: torch.Tensor) -> tuple[torch.Tensor, ...]:
            *values, lengths = per_key
            features = KeyedJaggedTensor(
                keys=_KEYS, values=torch.cat(values), lengths=lengths
            )
            return _packed(ec(features))

        with self.assertRaisesRegex(ValueError, "length_per_key"):
            make_fx(forward, tracing_mode="symbolic", _allow_non_fake_inputs=True)(
                *_per_key(_TRACE_IDS, 6, torch.device("cpu"))
            )

    def test_packed_patch_wins_over_the_traceable_patch(self) -> None:
        traceable_first, packed_first = (
            _ec(torch.device("cpu")),
            _ec(torch.device("cpu")),
        )
        self.assertEqual(patch_ec_for_tracing(traceable_first), 1)
        self.assertEqual(
            patch_ec_for_packed_tracing(traceable_first, torch.bfloat16), 1
        )
        self.assertEqual(patch_ec_for_packed_tracing(packed_first, torch.bfloat16), 1)
        self.assertEqual(patch_ec_for_tracing(packed_first), 0)

        for ec in (traceable_first, packed_first):
            self.assertEqual(patch_ec_for_packed_tracing(ec, torch.bfloat16), 0)
            # Only the packed forward returns packed rows, in its dtype.
            gm = make_fx(
                lambda *args, ec=ec: _packed(ec(_kjt(*args))),
                tracing_mode="symbolic",
                _allow_non_fake_inputs=True,
            )(*_per_key(_TRACE_IDS, 6, torch.device("cpu")))
            outputs = cast(tuple[fx.Node, ...], gm.graph.output_node().args[0])
            self.assertEqual(
                [rows.meta["val"].dtype for rows in outputs[::2]],
                [torch.bfloat16] * len(_KEYS),
            )

    def test_rejects_inverse_indices(self) -> None:
        ec = _ec(torch.device("cpu"))
        patch_ec_for_packed_tracing(ec, torch.float32)
        features = KeyedJaggedTensor(
            keys=_KEYS,
            values=torch.tensor([1, 2, 3, 4], dtype=torch.int64),
            lengths=torch.ones(len(_KEYS), dtype=torch.int64),
            inverse_indices=(["k"], torch.tensor([[0]], dtype=torch.int64)),
        )
        with self.assertRaisesRegex(NotImplementedError, "inverse_indices"):
            ec(features)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class PackedEcCudaTest(unittest.TestCase):
    def test_materialized_outputs_and_gradients_match_native(self) -> None:
        torch.manual_seed(0)
        device = torch.device("cuda")
        native = _ec(device)
        packed = copy.deepcopy(native)
        patch_ec_for_packed_tracing(packed, torch.float32)
        inputs = _per_key(_IDS, 2, device)

        expected = native(_kjt(*inputs))
        actual = packed(_kjt(*inputs))

        # table_a's unique IDs 1, 2, 3, 5.
        self.assertEqual(actual["f0"].packed_values().shape[0], 4)
        self.assertIs(actual["f0"].packed_values(), actual["f2"].packed_values())
        materialized = {key: actual[key].materialize() for key in _KEYS}
        for key in _KEYS:
            torch.testing.assert_close(
                materialized[key].values(), expected[key].values(), rtol=0, atol=0
            )
            torch.testing.assert_close(
                materialized[key].lengths(), expected[key].lengths()
            )
        weights = torch.randn(len(_KEYS), 8, device=device)
        for outputs in (expected, materialized):
            torch.stack(
                [
                    (outputs[key].values() * weights[index]).sum()
                    for index, key in enumerate(_KEYS)
                ]
            ).sum().backward()
        for name, parameter in packed.named_parameters():
            torch.testing.assert_close(parameter.grad, native.get_parameter(name).grad)

    def test_trace_runs_batches_of_other_sizes(self) -> None:
        device = torch.device("cuda")
        ec = _ec(device)
        patch_ec_for_packed_tracing(ec, torch.float32)

        def forward(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return _packed(ec(_kjt(*args)))

        gm = make_fx(forward, tracing_mode="symbolic", _allow_non_fake_inputs=True)(
            *_per_key(_TRACE_IDS, 6, device)
        )
        for ids, stride in ((_IDS, 2), ([[9] * 7, [], [9, 10], [3]], 3)):
            inputs = _per_key(ids, stride, device)
            for actual, expected in zip(gm(*inputs), forward(*inputs)):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
