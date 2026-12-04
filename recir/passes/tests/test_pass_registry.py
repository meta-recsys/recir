# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import os
import unittest
from unittest import mock

from recir.passes import pass_registry
from recir.passes.jagged_queries import fuse_jagged_queries
from recir.passes.pass_registry import graph_passes_from_env, resolve_graph_passes


def _named_pass(_gm: object) -> None:
    pass


def _custom_pass(_gm: object) -> None:
    pass


class GraphPassesTest(unittest.TestCase):
    def test_names_resolve_to_registered_passes_and_callables_pass_through(
        self,
    ) -> None:
        with mock.patch.object(
            pass_registry, "named_graph_passes", return_value={"named": _named_pass}
        ):
            self.assertEqual(
                (_named_pass, _custom_pass),
                resolve_graph_passes(["named", _custom_pass]),
            )

    def test_unknown_name_lists_the_registered_passes(self) -> None:
        with mock.patch.object(
            pass_registry, "named_graph_passes", return_value={"named": _named_pass}
        ):
            with self.assertRaisesRegex(
                ValueError, "'missing'.*registered passes: named"
            ):
                resolve_graph_passes(["missing"])

    def test_env_names_are_comma_separated(self) -> None:
        for value, expected in (
            ("", ()),
            ("a", ("a",)),
            (" a, b ,,", ("a", "b")),
        ):
            with (
                self.subTest(value=value),
                mock.patch.dict(os.environ, {"RECIR_GRAPH_PASSES": value}),
            ):
                self.assertEqual(expected, graph_passes_from_env())

    def test_unset_env_selects_no_passes(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual((), graph_passes_from_env())

    def test_fuse_jagged_queries_is_registered(self) -> None:
        self.assertEqual(
            (fuse_jagged_queries,), resolve_graph_passes(["fuse_jagged_queries"])
        )
