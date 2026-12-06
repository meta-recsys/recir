# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from recir.training.compile import _check_lr_buffers
from torch import nn


def _model() -> nn.Module:
    m = nn.Linear(2, 1)
    m.register_buffer("lr", torch.tensor(0.1))
    return m


class LrBufferCheckTest(unittest.TestCase):
    def test_buffer_or_float_lr_passes(self) -> None:
        m = _model()
        _check_lr_buffers(m, [torch.optim.SGD(m.parameters(), lr=m.lr)])
        _check_lr_buffers(m, [torch.optim.SGD(m.parameters(), lr=0.1)])

    def test_tensor_lr_that_is_not_a_buffer_raises(self) -> None:
        m = _model()
        opt = torch.optim.SGD(m.parameters(), lr=m.lr)
        # What a state_dict round trip leaves in place of the buffer.
        opt.param_groups[0]["lr"] = m.lr.clone()
        with self.assertRaisesRegex(ValueError, "optimizer 0 group 0: lr is a tensor"):
            _check_lr_buffers(m, [opt])
