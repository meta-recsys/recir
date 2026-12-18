# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import os

import torch
import torch.fx as fx
from recir.utils.graph import (
    dump_graphs_to_files,
    node_argument,
    pure_dtype_cast_target,
    set_node_argument,
)
from torch.testing._internal.common_utils import run_tests  # noqa: TCH001
from torch.testing._internal.distributed._tensor.common_dtensor import DTensorTestBase


class GraphUtilsTest(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 1

    def test_dump_graphs(self) -> None:
        class FakeGraph:
            def __init__(self, postfix: int) -> None:
                self.graph = f"fake graph str {postfix}"

            def __str__(self) -> str:
                return self.graph

        fake_graph1 = {"fake_graph1": FakeGraph(1)}
        folder = dump_graphs_to_files(fake_graph1)  # pyre-ignore[6]
        fake_graph2 = {"fake_graph2": FakeGraph(1)}
        new_folder = dump_graphs_to_files(fake_graph2, folder)  # pyre-ignore[6]
        self.assertEqual(folder, new_folder)

        for i in (1, 2):
            path = os.path.join(folder, f"fake_graph{i}.graph")
            self.assertTrue(os.path.exists(path))
            with open(path) as fp:
                fake_graph = fake_graph1 if i == 1 else fake_graph2
                self.assertEqual(fp.readline(), fake_graph[f"fake_graph{i}"].graph)
            os.remove(path)

        os.rmdir(folder)

    def test_node_argument_reads_positional_kwarg_and_default(self) -> None:
        graph = fx.Graph()
        weight = graph.placeholder("weight")
        indices = graph.placeholder("indices")
        node = graph.call_function(
            torch.ops.aten.embedding.default,
            args=(weight, indices),
            kwargs={"scale_grad_by_freq": True},
        )
        self.assertIs(node_argument(node, "weight"), weight)
        self.assertIs(node_argument(node, "indices"), indices)
        self.assertEqual(node_argument(node, "padding_idx"), -1)
        self.assertTrue(node_argument(node, "scale_grad_by_freq"))
        self.assertFalse(node_argument(node, "sparse"))

    def test_set_node_argument_updates_positional_and_kwarg_slots(self) -> None:
        graph = fx.Graph()
        weight = graph.placeholder("weight")
        indices = graph.placeholder("indices")
        new_indices = graph.placeholder("new_indices")
        node = graph.call_function(
            torch.ops.aten.embedding.default,
            args=(weight, indices),
            kwargs={"scale_grad_by_freq": False},
        )
        set_node_argument(node, "indices", new_indices)
        set_node_argument(node, "scale_grad_by_freq", True)
        set_node_argument(node, "sparse", True)
        self.assertIs(node_argument(node, "indices"), new_indices)
        self.assertTrue(node_argument(node, "scale_grad_by_freq"))
        self.assertTrue(node_argument(node, "sparse"))

    def test_pure_dtype_cast_target(self) -> None:
        graph = fx.Graph()
        x = graph.placeholder("x")
        pure_to_copy = graph.call_function(
            torch.ops.aten._to_copy.default, args=(x,), kwargs={"dtype": torch.float32}
        )
        explicit_none_to_copy = graph.call_function(
            torch.ops.aten._to_copy.default,
            args=(x,),
            kwargs={"dtype": torch.bfloat16, "device": None, "layout": None},
        )
        device_transfer = graph.call_function(
            torch.ops.aten._to_copy.default,
            args=(x,),
            kwargs={"dtype": torch.float32, "device": torch.device("cpu")},
        )
        convert_bf16 = graph.call_function(
            torch.ops.prims.convert_element_type.default, args=(x, torch.bfloat16)
        )
        self.assertEqual(pure_dtype_cast_target(pure_to_copy), torch.float32)
        self.assertEqual(pure_dtype_cast_target(explicit_none_to_copy), torch.bfloat16)
        self.assertIsNone(pure_dtype_cast_target(device_transfer))
        self.assertEqual(pure_dtype_cast_target(convert_bf16), torch.bfloat16)


if __name__ == "__main__":
    if False:
        run_tests()
