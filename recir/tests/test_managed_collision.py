# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import copy
import types
import unittest
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import cast
from unittest.mock import patch

import torch
from recir.ops.fake.managed_collision import (
    localize_mpzch_table,
    mpzch_lookup,
    mpzch_remap,
    patch_mc_ebc_for_tracing,
    remap_rows,
)
from torchrec.modules import hash_mc_evictions
from torchrec.modules.embedding_configs import EmbeddingBagConfig
from torchrec.modules.embedding_modules import EmbeddingBagCollection
from torchrec.modules.hash_mc_evictions import (
    HashZchEvictionConfig,
    HashZchEvictionPolicyName,
)
from torchrec.modules.hash_mc_modules import HashZchManagedCollisionModule
from torchrec.modules.mc_embedding_modules import ManagedCollisionEmbeddingBagCollection
from torchrec.modules.mc_modules import (
    LRU_EvictionPolicy,
    ManagedCollisionCollection,
    ManagedCollisionModule,
    MCHManagedCollisionModule,
)
from torchrec.sparse.jagged_tensor import JaggedTensor, KeyedJaggedTensor

_TABLE: str = "table"
_ROWS: int = 64
_BUCKETS: int = 16
_ROWS_PER_BUCKET: int = _ROWS // _BUCKETS
_TTL_HOURS: int = 2
_HOUR: int = 500_000


def _clock(hour: int) -> AbstractContextManager[object]:
    """Freeze the eviction module's wall clock at ``hour``."""
    return patch.object(
        hash_mc_evictions, "time", types.SimpleNamespace(time=lambda: hour * 3600.0)
    )


def _rank_module(device: torch.device, opt_in: bool) -> HashZchManagedCollisionModule:
    """The second of two ranks' MPZCH modules: rows and buckets [32, 64)."""
    table = HashZchManagedCollisionModule(
        zch_size=_ROWS,
        device=device,
        total_num_buckets=_BUCKETS,
        max_probe=_ROWS_PER_BUCKET,
        eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
        eviction_config=HashZchEvictionConfig(features=[], single_ttl=_TTL_HOURS),
        opt_in_prob=50 if opt_in else -1,
        percent_reserved_slots=25 if opt_in else 0,
    )
    return table.rebuild_with_output_id_range((_ROWS // 2, _ROWS), device=device)


def _rank_ids(count_per_bucket: int, device: torch.device) -> torch.Tensor:
    """IDs whose buckets the second rank owns, ``count_per_bucket`` per bucket,
    the first ones near the top of the int64 range."""
    buckets = torch.arange(_BUCKETS // 2, _BUCKETS).repeat(count_per_bucket)
    multiples = torch.arange(buckets.numel()).flip(0)
    top = (2**63 - 1) // _BUCKETS * _BUCKETS
    return (top - multiples * _BUCKETS + buckets).to(device)


def _remap_rows(
    module: HashZchManagedCollisionModule, values: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``remap_rows`` on the module's own state."""
    return remap_rows(
        module,
        _TABLE,
        values,
        module._hash_zch_identities,
        cast(torch.Tensor, module._hash_zch_metadata),
    )


def _module_remap(
    module: HashZchManagedCollisionModule, values: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """TorchRec's own remap and evict, in local rows."""
    lengths = torch.tensor([values.numel()], device=values.device)
    rows = module.remap({_TABLE: JaggedTensor(values, lengths=lengths)})[_TABLE]
    evicted = module.evict()
    start = _ROWS // 2
    if evicted is None:
        return rows.values() - start, values.new_empty(0)
    return rows.values() - start, evicted - start


# FBGEMM's CPU kernel only remaps read-only, so training remaps run on CUDA.
# There, the threads of one remap race for a bucket's slots, so which slot an ID
# takes depends on thread timing when two of its IDs share a bucket. Remaps that
# both legs of a comparison run give a bucket at most one ID.
class MPZCHRemapTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires a GPU")
    def test_remap_through_a_module_in_eval_mode_remaps_as_in_training(
        self,
    ) -> None:
        device = torch.device("cuda")
        module = _rank_module(device, opt_in=False)
        with _clock(_HOUR):
            _module_remap(module, _rank_ids(_ROWS_PER_BUCKET, device))
        reference = copy.deepcopy(module)
        module.eval()
        # An ID per bucket, after every slot filled and expired.
        values = _rank_ids(_ROWS_PER_BUCKET + 1, device)[: _BUCKETS // 2]
        with _clock(_HOUR + _TTL_HOURS + 1):
            rows, evicted = _remap_rows(module, values)
            expected_rows, expected_evicted = _module_remap(reference, values)

        torch.testing.assert_close(rows, expected_rows)
        torch.testing.assert_close(evicted, expected_evicted)
        # Each ID took the slot of the expired ID it evicted.
        torch.testing.assert_close(evicted, rows.sort().values)
        self.assertTrue(
            torch.equal(module._hash_zch_identities, reference._hash_zch_identities)
        )
        self.assertFalse(module.training)

    @unittest.skipUnless(torch.cuda.is_available(), "requires a GPU")
    def test_lookup_reads_like_eval_mode_and_changes_nothing(self) -> None:
        # FBGEMM's CPU kernel takes no TTL scores, which TorchRec's eval remap
        # computes too, so this runs on CUDA.
        device = torch.device("cuda")
        module = _rank_module(device, opt_in=False)
        stored = _rank_ids(1, device)
        with _clock(_HOUR):
            stored_rows = mpzch_remap(module, _TABLE, stored)
        reference = copy.deepcopy(module).eval()
        identities = module._hash_zch_identities.clone()
        metadata = cast(torch.Tensor, module._hash_zch_metadata).clone()
        # New IDs in the stored IDs' buckets, looked up an hour later, through a
        # module in training mode.
        values = torch.cat((stored, _rank_ids(2, device)[: _BUCKETS // 2]))
        with _clock(_HOUR + 1):
            rows = mpzch_lookup(module, _TABLE, values)
            expected_rows, _ = _module_remap(reference, values)

        torch.testing.assert_close(rows, expected_rows)
        torch.testing.assert_close(rows[: stored.numel()], stored_rows)
        self.assertTrue(torch.equal(module._hash_zch_identities, identities))
        self.assertTrue(
            torch.equal(cast(torch.Tensor, module._hash_zch_metadata), metadata)
        )
        self.assertTrue(module.training)

    def test_negative_ids_are_refused(self) -> None:
        module = _rank_module(torch.device("cpu"), opt_in=False)
        values = _rank_ids(1, torch.device("cpu"))
        values[0] = -1

        with self.assertRaisesRegex(RuntimeError, "must be non-negative"):
            mpzch_remap(module, _TABLE, values)


def _mc_ebc(device: torch.device) -> ManagedCollisionEmbeddingBagCollection:
    """Two MPZCH tables of four buckets each."""
    tables = [
        EmbeddingBagConfig(
            name=f"table_{index}",
            embedding_dim=4,
            num_embeddings=rows,
            feature_names=[f"feature_{index}"],
        )
        for index, rows in enumerate((32, 16))
    ]
    modules: dict[str, ManagedCollisionModule] = {
        table.name: HashZchManagedCollisionModule(
            zch_size=table.num_embeddings,
            device=device,
            total_num_buckets=4,
            eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
            eviction_config=HashZchEvictionConfig(
                features=table.feature_names, single_ttl=_TTL_HOURS
            ),
        )
        for table in tables
    }
    return ManagedCollisionEmbeddingBagCollection(
        EmbeddingBagCollection(tables=tables, device=device),
        ManagedCollisionCollection(modules, tables),
    )


def _mpzch_modules(
    mc_ebc: ManagedCollisionEmbeddingBagCollection,
) -> dict[str, HashZchManagedCollisionModule]:
    modules = mc_ebc._managed_collision_collection._managed_collision_modules
    return {
        table: cast(HashZchManagedCollisionModule, module)
        for table, module in modules.items()
    }


# Out of table order, with a key no table reads. Two rows; each table's IDs
# fall in distinct buckets.
_KEYS: list[str] = ["feature_1", "other", "feature_0"]
_VALUES: list[int] = [5, 2, 7, 9, 9, 3, 8, 2**62 + 1, 10, 7]
_LENGTHS: list[int] = [2, 1, 1, 2, 2, 2]


def _unsupported_setups() -> list[
    tuple[str, Callable[[ManagedCollisionEmbeddingBagCollection], None]]
]:
    """Setups ``patch_mc_ebc_for_tracing`` refuses: the error each raises, and
    how it changes an MC-EBC."""

    def setter(
        name: str, value: object
    ) -> Callable[[ManagedCollisionEmbeddingBagCollection], None]:
        return lambda mc_ebc: setattr(_mpzch_modules(mc_ebc)["table_1"], name, value)

    def replace_module(mc_ebc: ManagedCollisionEmbeddingBagCollection) -> None:
        mc_ebc._managed_collision_collection._managed_collision_modules["table_1"] = (
            MCHManagedCollisionModule(
                zch_size=16,
                device=torch.device("cpu"),
                eviction_policy=LRU_EvictionPolicy(),
                eviction_interval=1,
            )
        )

    return [
        ("uses MCHManagedCollisionModule", replace_module),
        (
            "remapped features",
            lambda mc_ebc: setattr(mc_ebc, "_return_remapped_features", True),
        ),
        (
            "weighted",
            lambda mc_ebc: setattr(mc_ebc._embedding_module, "_is_weighted", True),
        ),
        ("'table_1' with no eviction policy", setter("_hash_zch_metadata", None)),
        ("'table_1' with disable_fallback", setter("_disable_fallback", True)),
        (
            "per-feature TTLs",
            setter(
                "_eviction_policy_name",
                HashZchEvictionPolicyName.PER_FEATURE_TTL_EVICTION,
            ),
        ),
        (
            "runtime metadata",
            setter("_hash_zch_runtime_meta", torch.zeros(16, 1, dtype=torch.int64)),
        ),
        ("per-feature lookups", setter("_enable_per_feature_lookups", True)),
        (
            "multiple features per table",
            lambda mc_ebc: mc_ebc._managed_collision_collection._table_to_features[
                "table_1"
            ].append("extra_feature"),
        ),
    ]


class PatchedMCEBCTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires a GPU")
    def test_matches_torchrec_forward_in_training_and_eval(self) -> None:
        device = torch.device("cuda")
        mc_ebc = _mc_ebc(device)
        reference = copy.deepcopy(mc_ebc)
        self.assertEqual(patch_mc_ebc_for_tracing(mc_ebc), 1)
        features = KeyedJaggedTensor(
            keys=_KEYS,
            values=torch.tensor(_VALUES, device=device),
            lengths=torch.tensor(_LENGTHS, device=device),
        )
        # Eval looks up the IDs that training stored, and others, an hour later.
        eval_features = KeyedJaggedTensor(
            keys=_KEYS,
            values=torch.tensor(_VALUES, device=device) + 4,
            lengths=torch.tensor(_LENGTHS, device=device),
        )
        for training, hour, batch in (
            (True, _HOUR, features),
            (False, _HOUR + 1, features),
            (False, _HOUR + 1, eval_features),
        ):
            mc_ebc.train(training)
            reference.train(training)
            with self.subTest(training=training, hour=hour), _clock(hour):
                pooled, remapped = mc_ebc(batch)
                expected, _ = reference(batch)

                self.assertIsNone(remapped)
                self.assertEqual(pooled.keys(), expected.keys())
                torch.testing.assert_close(pooled.values(), expected.values())
                torch.testing.assert_close(
                    dict(mc_ebc.named_buffers()), dict(reference.named_buffers())
                )
                torch.testing.assert_close(
                    dict(mc_ebc.named_parameters()),
                    dict(reference.named_parameters()),
                )

    def test_unsupported_setups_are_refused(self) -> None:
        for error, change in _unsupported_setups():
            with self.subTest(error=error):
                mc_ebc = _mc_ebc(torch.device("cpu"))
                change(mc_ebc)
                with self.assertRaisesRegex(NotImplementedError, error):
                    patch_mc_ebc_for_tracing(mc_ebc)

    def test_localize_rejects_mismatched_output_size(self) -> None:
        mc_ebc = _mc_ebc(torch.device("cpu"))
        ebc = cast(EmbeddingBagCollection, mc_ebc._embedding_module)
        ebc.embedding_bag_configs()[0].num_embeddings = 999
        with self.assertRaisesRegex(ValueError, "collision output_size"):
            localize_mpzch_table(
                mc_ebc,
                "_embedding_module.embedding_bags.table_0.weight",
                range(0, 16),
                torch.device("cpu"),
                world_size=1,
            )
