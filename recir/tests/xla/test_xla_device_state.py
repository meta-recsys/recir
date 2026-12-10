# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import copy
import unittest
from unittest import mock

import jax
import numpy as np
import torch
from jax.sharding import Mesh, NamedSharding, PartitionSpec, SingleDeviceSharding
from recir.api import compile as recir_compile
from recir.backends import XLAGSPMDBackend, XLAShardMapBackend
from recir.backends.types import BackendType
from recir.distributed.parallel_mode import DataParallel, GSPMDParallel
from recir.lowering.xla_device_state import XLADeviceStateManager
from recir.lowering.xla_lower import _XLAModule
from torch import fx, nn


class _InferenceMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            *(nn.Sequential(nn.Linear(8, 8), nn.ReLU()) for _ in range(6))
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class XLADeviceStateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.assertGreater(jax.device_count(), 1)

    def test_standalone_plain_inference_reuses_frozen_weights_and_refreshes_mutation(
        self,
    ) -> None:
        model = _InferenceMLP().eval().requires_grad_(False)
        # Four rows of eight input features.
        features = torch.ones(4, 8)
        first_weight = next(model.parameters())

        @recir_compile(
            parallel_mode=DataParallel(
                "replicate",
                num_ranks=1,
                num_processes=1,
                device_type="cpu",
                backend=BackendType.XLA_SHARD_MAP,
            ),
            backend=XLAShardMapBackend(),
        )
        def infer(module: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
            return module(inputs)

        with mock.patch.object(
            _XLAModule, "_t2j_safe", wraps=_XLAModule._t2j_safe
        ) as convert:
            torch.testing.assert_close(infer(model, features), model(features))
            compiled = infer.__dict__["_compiled_obj"]
            manager = compiled.state_manager
            self.assertIsInstance(manager, XLADeviceStateManager)
            self.assertTrue(compiled.gm.meta["is_forward_only"])
            host_state = manager.device_state
            assert host_state is not None
            self.assertTrue(
                all(isinstance(value, torch.Tensor) for value in host_state)
            )
            first_conversions = sum(
                call.args[0] is first_weight for call in convert.call_args_list
            )
            self.assertEqual(first_conversions, 1)
            self.assertTrue(manager._state_input_cache)
            self.assertTrue(
                all(
                    isinstance(entry[4].sharding, SingleDeviceSharding)
                    for entry in manager._state_input_cache.values()
                )
            )

            torch.testing.assert_close(infer(model, features * 2), model(features * 2))
            self.assertEqual(
                sum(call.args[0] is first_weight for call in convert.call_args_list), 1
            )
            first_weight.add_(0.25)
            torch.testing.assert_close(infer(model, features), model(features))
            self.assertEqual(
                sum(call.args[0] is first_weight for call in convert.call_args_list), 2
            )
            # Replacing the storage can change the data pointer without a
            # version bump. RecIR must refresh that copy as well.
            first_weight.data = first_weight.detach().clone() * 0.5
            torch.testing.assert_close(infer(model, features), model(features))
            self.assertEqual(
                sum(call.args[0] is first_weight for call in convert.call_args_list), 3
            )
            manager.invalidate_device_state()
            self.assertFalse(manager._state_input_cache)
            torch.testing.assert_close(infer(model, features), model(features))
            self.assertEqual(
                sum(call.args[0] is first_weight for call in convert.call_args_list), 4
            )

    def test_shard_map_reuses_frozen_weights_without_donating_the_cached_copy(
        self,
    ) -> None:
        island_graph = fx.Graph()
        weight = island_graph.placeholder("weight")
        weight.meta["is_frozen_parameter"] = True
        features = island_graph.placeholder("features")
        features.meta["is_batch_input"] = True
        result = island_graph.call_function(
            torch.ops.aten.add.Tensor, args=(weight, features)
        )
        # The weight has one feature row; the island sees one feature row per rank.
        result.meta["val"] = torch.empty(1, 4)
        island_graph.output((result,))
        island = _XLAModule(fx.GraphModule(nn.Module(), island_graph))
        island.device_output_indices = {0}
        island.safe_donate_indices = {0}
        island._should_cache_frozen_inference_inputs = True
        island.keep_jax_output = True
        state = torch.ones(1, 4)
        batch = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        mesh = Mesh(jax.devices(), ("torch_dist",))

        with mock.patch.object(
            island, "_to_sharded_jax", wraps=island._to_sharded_jax
        ) as convert:
            output = island(state, batch)[0]
            np.testing.assert_array_equal(np.asarray(output), batch.numpy() + 1)
            cache_entry = next(iter(island._state_input_cache.values()))
            self.assertEqual(
                cache_entry[4].sharding, NamedSharding(mesh, PartitionSpec())
            )
            self.assertFalse(cache_entry[4].is_deleted())
            output_again = island(state, batch * 2)[0]
            np.testing.assert_array_equal(
                np.asarray(output_again), (batch * 2).numpy() + 1
            )
            self.assertEqual(
                sum(call.args[0] is state for call in convert.call_args_list), 1
            )
            self.assertIs(
                next(iter(island._state_input_cache.values()))[4], cache_entry[4]
            )

    def test_plain_inference_refreshes_buffer_mutated_through_storage_alias(
        self,
    ) -> None:
        model = _InferenceMLP().eval().requires_grad_(False)
        # Four rows of eight features, with one broadcast offset per feature.
        features = torch.ones(4, 8)
        buffer_storage = torch.zeros(8, 2)
        host_offset = buffer_storage[:, 0]
        model.register_buffer("offset", host_offset)
        first_weight = next(model.parameters())

        @recir_compile(
            parallel_mode=DataParallel(
                "replicate",
                num_ranks=1,
                num_processes=1,
                device_type="cpu",
                backend=BackendType.XLA_SHARD_MAP,
            ),
            backend=XLAShardMapBackend(),
        )
        def infer(module: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
            return module(inputs) + module.get_buffer("offset")

        local_devices = jax.local_devices()[:1]
        with (
            mock.patch.object(jax, "device_count", return_value=1),
            mock.patch(
                "recir.lowering.xla_lower._get_global_devices",
                return_value=local_devices,
            ),
            mock.patch(
                "recir.lowering.xla_lower._get_local_devices",
                return_value=local_devices,
            ),
            mock.patch.object(
                _XLAModule, "_t2j_safe", wraps=_XLAModule._t2j_safe
            ) as convert,
        ):
            torch.testing.assert_close(
                infer(model, features), model(features) + host_offset
            )
            conversions_after_warmup = len(convert.call_args_list)

            # A detached storage alias can change values without bumping the
            # version counter on the registered buffer.
            initial_version = host_offset._version
            buffer_storage.data[:, 0].add_(2)
            self.assertEqual(host_offset._version, initial_version)
            for _ in range(2):
                torch.testing.assert_close(
                    infer(model, features), model(features) + host_offset
                )

        compiled = infer.__dict__["_compiled_obj"]
        manager = compiled.state_manager
        self.assertIs(manager.device_state[-1], host_offset)
        repeated_conversions = convert.call_args_list[conversions_after_warmup:]
        self.assertEqual(
            sum(call.args[0] is host_offset for call in repeated_conversions), 2
        )
        self.assertEqual(
            sum(call.args[0] is first_weight for call in convert.call_args_list), 1
        )
        self.assertFalse(
            any(
                entry[0]() is host_offset
                for entry in manager._state_input_cache.values()
            )
        )

    def test_plain_eval_without_freezing_refreshes_mutable_weights(self) -> None:
        model = _InferenceMLP().eval()
        weight = next(model.parameters())
        self.assertTrue(weight.requires_grad)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(0.1)
        # An 8-by-8 linear weight with transposed strides requires a copy even
        # on CPU. CPU storage sharing must not hide stale device state.
        weight.data = weight.detach().clone().transpose(0, 1)
        features = torch.ones(4, 8)

        @recir_compile(
            parallel_mode=DataParallel(
                "replicate",
                num_ranks=1,
                num_processes=1,
                device_type="cpu",
                backend=BackendType.XLA_SHARD_MAP,
            ),
            backend=XLAShardMapBackend(),
        )
        def infer(module: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
            return module(inputs)

        local_devices = jax.local_devices()[:1]
        with (
            mock.patch.object(jax, "device_count", return_value=1),
            mock.patch(
                "recir.lowering.xla_lower._get_global_devices",
                return_value=local_devices,
            ),
            mock.patch(
                "recir.lowering.xla_lower._get_local_devices",
                return_value=local_devices,
            ),
            mock.patch.object(
                _XLAModule, "_t2j_safe", wraps=_XLAModule._t2j_safe
            ) as convert,
        ):
            torch.testing.assert_close(infer(model, features), model(features))
            warmup_calls = len(convert.call_args_list)

            with torch.no_grad():
                weight.add_(0.25)
            torch.testing.assert_close(infer(model, features), model(features))

            version, data_pointer = weight._version, weight.data_ptr()
            weight.data.add_(0.5)
            self.assertEqual(
                (weight._version, weight.data_ptr()), (version, data_pointer)
            )
            torch.testing.assert_close(infer(model, features), model(features))

        compiled = infer.__dict__["_compiled_obj"]
        manager = compiled.state_manager
        self.assertIs(manager.device_state[0], weight)
        self.assertFalse(manager._state_input_cache)
        self.assertEqual(
            sum(
                call.args[0] is weight for call in convert.call_args_list[warmup_calls:]
            ),
            2,
        )

    def test_all_torch_forward_keeps_host_weights_on_a_single_device_host(self) -> None:
        model = nn.Linear(8, 8).eval().requires_grad_(False)
        features = torch.ones(4, 8)

        @recir_compile(
            parallel_mode=DataParallel(
                "replicate",
                num_ranks=1,
                num_processes=1,
                device_type="cpu",
                backend=BackendType.XLA_SHARD_MAP,
            ),
            backend=XLAShardMapBackend(),
        )
        def infer(module: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
            return module(inputs)

        with mock.patch.object(jax, "device_count", return_value=1):
            for _ in range(2):
                torch.testing.assert_close(infer(model, features), model(features))
                compiled = infer.__dict__["_compiled_obj"]
                self.assertFalse(
                    any(isinstance(m, _XLAModule) for m in compiled.gm.modules())
                )
                self.assertTrue(
                    all(
                        isinstance(value, torch.Tensor)
                        for value in compiled.state_manager.device_state
                    )
                )

    def test_preserves_first_training_input_placement_for_one_and_multiple_devices(
        self,
    ) -> None:
        graph = fx.Graph()
        weight = graph.placeholder("weight")
        graph.output(weight)
        gm = fx.GraphModule(nn.Module(), graph)
        host_weight = torch.ones(4, 4)
        for device_count in (1, 2):
            with self.subTest(device_count=device_count):
                manager = XLADeviceStateManager()
                with mock.patch.object(jax, "device_count", return_value=device_count):
                    inputs = manager.prepare_inputs(
                        gm, [host_weight], [], last_train_step=False
                    )
                if device_count == 1:
                    self.assertIsInstance(inputs[0].sharding, SingleDeviceSharding)
                else:
                    self.assertIs(inputs[0], host_weight)
                    self.assertIsNone(manager.device_state)

    def test_gspmd_training_retains_and_mirrors_updated_weights(self) -> None:
        model = _InferenceMLP()
        reference = copy.deepcopy(model)
        # Citrine C2: Use foreach for both optimizers.
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, foreach=True)
        reference_optimizer = torch.optim.SGD(
            reference.parameters(), lr=0.01, foreach=True
        )
        # Eight rows of features divided evenly across two devices.
        features = torch.ones(8, 8)
        original_weight = next(model.parameters()).detach().clone()

        @recir_compile(
            parallel_mode=GSPMDParallel(
                "replicate", loss_reduction="sum", num_ranks=2, num_processes=1
            ),
            backend=XLAGSPMDBackend(),
        )
        def train(
            module: nn.Module, opt: torch.optim.Optimizer, batch: torch.Tensor
        ) -> torch.Tensor:
            opt.zero_grad()
            loss = module(batch).sum()
            loss.backward()
            opt.step()
            return loss

        for is_final_step in (False, False, True):
            reference_optimizer.zero_grad()
            expected = reference(features).sum()
            # GSPMD averages parameter gradients across replicas.
            (expected / 2).backward()
            reference_optimizer.step()
            actual = train(model, optimizer, features, last_train_step=is_final_step)
            torch.testing.assert_close(actual, expected)
            compiled = train.__dict__["_compiled_obj"]
            self.assertFalse(compiled.gm.meta["is_forward_only"])
            if not is_final_step:
                self.assertIsInstance(compiled.state_manager.device_state[0], jax.Array)
                torch.testing.assert_close(next(model.parameters()), original_weight)
            else:
                self.assertIsNone(compiled.state_manager.device_state)
        for parameter, expected_parameter in zip(
            model.parameters(), reference.parameters(), strict=True
        ):
            torch.testing.assert_close(parameter, expected_parameter)

    def test_optimizer_scalar_leaves_preserve_later_tensor_and_batch_positions(
        self,
    ) -> None:
        model = _InferenceMLP()
        # Citrine C2: Use the foreach optimizer configuration.
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, foreach=True)
        state = optimizer.state[next(model.parameters())]
        state["counter"] = 1000
        state["optional"] = None
        # Eight batch rows and one state offset per output feature.
        state["offset"] = torch.ones(8)
        batch = torch.ones(8, 8)

        @recir_compile(
            parallel_mode=GSPMDParallel("replicate", num_ranks=2, num_processes=1),
            backend=XLAGSPMDBackend(),
        )
        def infer_with_optimizer_state(
            module: nn.Module, opt: torch.optim.Optimizer, features: torch.Tensor
        ) -> torch.Tensor:
            return module(features) + opt.state[next(module.parameters())]["offset"]

        for _ in range(2):
            torch.testing.assert_close(
                infer_with_optimizer_state(model, optimizer, batch), model(batch) + 1
            )
            compiled = infer_with_optimizer_state.__dict__["_compiled_obj"]
            self.assertFalse(compiled.gm.meta["is_forward_only"])
            self.assertEqual(compiled.flat_state[-3:-1], [1000, None])
            self.assertEqual(compiled.state_manager.device_state[-3:-1], [1000, None])
            self.assertIs(compiled.state_manager.device_state[-1], state["offset"])
