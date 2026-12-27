# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""``create_subgraph_module`` tests output membership with a set.

The body loop used to test ``node in outputs`` against the output list, one
list scan per body node: O(len(body) * len(outputs)), tens of seconds per
capture for a train step with ~1e5 body nodes and thousands of state outputs.
``torch.fx.Node`` compares by identity, so a set gives the same answers. These
tests check the subgraph is the one the list-based loop built: same code, same
nodes, and the parent's meta shared exactly by the outputs' copies.
"""

import unittest
from typing import List, Tuple

import torch
from recir.lowering.lowering_utils import create_subgraph_module


def _list_based(
    inputs: List[torch.fx.Node],
    body: List[torch.fx.Node],
    outputs: List[torch.fx.Node],
) -> torch.fx.GraphModule:
    """The previous implementation (``node in outputs`` on the list)."""
    subgraph = torch.fx.Graph()
    node_to_subgraph_node = {}
    for idx, inp in enumerate(inputs):
        subgraph_inp = subgraph.placeholder(name=f"arg_{idx}")
        subgraph_inp.meta = inp.meta
        node_to_subgraph_node[inp] = subgraph_inp
    for node in body:
        subgraph_node = subgraph.node_copy(
            node, arg_transform=lambda x: node_to_subgraph_node[x]
        )
        if node in outputs:
            subgraph_node.meta = node.meta
        node_to_subgraph_node[node] = subgraph_node
    subgraph.output(result=tuple(node_to_subgraph_node[x] for x in outputs))
    subgraph.eliminate_dead_code()
    subgraph.lint()
    return torch.fx.GraphModule(root={}, graph=subgraph)


class _Chain(torch.nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        values = [x, y]
        for index in range(40):
            values.append(torch.tanh(values[-1] * (index + 1)) + values[-2])
        return tuple(values[2::3])


def _parts() -> Tuple[List[torch.fx.Node], ...]:
    gm = torch.fx.symbolic_trace(_Chain())
    inputs = [node for node in gm.graph.nodes if node.op == "placeholder"]
    body = [node for node in gm.graph.nodes if node.op == "call_function"]
    for index, node in enumerate(body):
        node.meta["tag"] = index
    return inputs, body, body[1::4]


class CreateSubgraphModuleTest(unittest.TestCase):
    def test_same_subgraph_as_list_membership(self) -> None:
        inputs, body, outputs = _parts()
        ours = create_subgraph_module(inputs, body, outputs)
        theirs = _list_based(inputs, body, outputs)
        self.assertEqual(ours.code, theirs.code)
        pairs = list(zip(ours.graph.nodes, theirs.graph.nodes))
        self.assertEqual(len(pairs), len(list(theirs.graph.nodes)))
        for a, b in pairs:
            self.assertEqual(
                (a.op, a.name, str(a.target)), (b.op, b.name, str(b.target))
            )
            self.assertEqual(a.meta.get("tag"), b.meta.get("tag"))
        x, y = torch.randn(3), torch.randn(3)
        for a, b in zip(ours(x, y), theirs(x, y)):
            self.assertTrue(torch.equal(a, b))

    def test_only_outputs_share_the_parent_meta(self) -> None:
        inputs, body, outputs = _parts()
        sub = create_subgraph_module(inputs, body, outputs)
        copies = {node.name: node for node in sub.graph.nodes}
        output_set = set(outputs)
        checked = 0
        for node in body:
            copy = copies.get(node.name)
            if copy is None:  # dead past the last output
                continue
            self.assertEqual(copy.meta is node.meta, node in output_set, node.name)
            checked += 1
        self.assertGreater(checked, len(outputs))


if __name__ == "__main__":
    unittest.main()
