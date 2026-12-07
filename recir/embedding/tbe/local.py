# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Public rank-local TBE API."""

from recir.embedding.tbe.implementation import (
    keep_table_parameter_in_sync,
    LocalTBEGroup,
    LocalTBETable,
    nobag_tbe_offsets,
)


__all__ = [
    "keep_table_parameter_in_sync",
    "LocalTBEGroup",
    "LocalTBETable",
    "nobag_tbe_offsets",
]
