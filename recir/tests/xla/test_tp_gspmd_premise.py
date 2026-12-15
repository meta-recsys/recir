# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Spike: does a single in-graph ``with_sharding_constraint`` drive GSPMD tensor
parallelism across the chiplets?

This is the load-bearing premise of M9 (TP=2): the plan is an FX pass that inserts
a ``recir::shard_tp`` marker (lowering to ``jax.lax.with_sharding_constraint``) on
an activation, and then relies on GSPMD's SPMD partitioner to (a) column-split the
producing weight, (b) row-split the consuming weight, and (c) insert the matching
all-reduce -- with the model and the weights delivered replicated. RecIR has no
tensor-parallel path of its own (only dim-0 FSDP), so this must come from GSPMD.

We validate that premise at the pure-JAX level (no recir), spoofing 2 CPU devices,
on a minimal two-matmul block:

    h = x @ w_in                              # [B, H]  (H = column-parallel dim)
    h = with_sharding_constraint(h, P(None, "torch_dist"))   # <-- the only marker
    h = gelu(h)
    y = h @ w_out                             # [B, D]  (contract over sharded H)

Everything (x, w_in, w_out) enters replicated; only ``h`` is annotated. If GSPMD
partitions from that one constraint, the compiled HLO carries a cross-device
collective (all-reduce, from the H-contraction in the second matmul) and the result
still equals the single-device reference.
"""

import os

# Spoof 2 JAX CPU devices before importing jax (mirrors test_xla_lower_sharding.py).
os.environ["JAX_PLATFORMS"] = "cpu"
_existing_xla_flags: str = os.environ.get("XLA_FLAGS", "")
if "xla_force_host_platform_device_count" not in _existing_xla_flags:
    os.environ["XLA_FLAGS"] = (
        _existing_xla_flags + " --xla_force_host_platform_device_count=2"
    ).strip()

import unittest

import jax  # @manual
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

_AXIS = "torch_dist"
_B, _D, _H = 4, 64, 128  # H divisible by the 2 spoofed devices


def _mesh() -> Mesh:
    return Mesh(np.array(jax.devices()), axis_names=(_AXIS,))


def _block(x, w_in, w_out, *, mesh, shard: bool):
    h = x @ w_in
    if shard:
        # The sole TP marker: shard the hidden activation across the chiplets.
        h = jax.lax.with_sharding_constraint(h, NamedSharding(mesh, P(None, _AXIS)))
    h = jax.nn.gelu(h)
    return h @ w_out


class TpGspmdPremiseTest(unittest.TestCase):
    def setUp(self) -> None:
        self.assertGreater(
            jax.device_count(), 1, "spike requires >=2 spoofed CPU devices"
        )
        self.mesh: Mesh = _mesh()
        self.repl: NamedSharding = NamedSharding(self.mesh, P())
        key = jax.random.PRNGKey(0)
        k1, k2, k3 = jax.random.split(key, 3)
        self.x = jax.random.normal(k1, (_B, _D), jnp.float32)
        self.w_in = jax.random.normal(k2, (_D, _H), jnp.float32) * 0.1
        self.w_out = jax.random.normal(k3, (_H, _D), jnp.float32) * 0.1

    def _compiled(self, shard: bool):
        fn = jax.jit(
            lambda x, wi, wo: _block(x, wi, wo, mesh=self.mesh, shard=shard),
            in_shardings=(self.repl, self.repl, self.repl),
            out_shardings=self.repl,
        )
        return fn.lower(self.x, self.w_in, self.w_out).compile()

    def test_marker_makes_gspmd_insert_a_collective(self) -> None:
        # The whole premise: one constraint -> GSPMD partitions the two matmuls and
        # inserts the cross-device all-reduce for the H-contraction.
        hlo = self._compiled(shard=True).as_text()
        assert hlo is not None, "Expected compiled HLO text"
        hlo = hlo.lower()
        self.assertIn(
            "all-reduce",
            hlo,
            "GSPMD did not insert a collective from the sharding constraint -- the "
            "marker did not drive tensor parallelism (it likely just replicated).",
        )

    def test_no_marker_has_no_collective(self) -> None:
        # Control: without the constraint the same graph compiles collective-free
        # (fully replicated), so the all-reduce above is attributable to the marker.
        hlo = self._compiled(shard=False).as_text()
        assert hlo is not None, "Expected compiled HLO text"
        hlo = hlo.lower()
        self.assertNotIn("all-reduce", hlo)

    def test_partitioned_result_matches_single_device(self) -> None:
        # TP must be semantically transparent: the sharded compute equals the
        # replicated reference.
        ref = np.asarray(
            jax.device_get(
                _block(self.x, self.w_in, self.w_out, mesh=self.mesh, shard=False)
            )
        )
        out = np.asarray(
            jax.device_get(self._compiled(shard=True)(self.x, self.w_in, self.w_out))
        )
        np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)


# --- Fused-weight variant: the SingleStreamBlock case (24 of 32 blocks) ---
# linear1 is ONE Linear producing [qkv (3*D) | mlp (2*M)] concatenated on the
# feature axis; linear2 is ONE Linear consuming [attn (D) | mlp_act (M)]. TP must
# column-split the single fused up-weight when two DIFFERENT output slices are each
# marked sharded, and row-split the single fused down-weight. The two-matmul case
# above does not cover this fusion.

_M = 96  # per-slice mlp width stand-in; 3*_D and 2*_M both divisible by 2 devices


def _fused_block(x, w1, w2, *, mesh, shard: bool):
    h = x @ w1  # [B, 3*D + 2*M]  (fused column-parallel up-projection)
    qkv, mlp = jnp.split(h, [3 * _D], axis=-1)  # [B, 3D], [B, 2M]
    if shard:
        # Two separate constraints on two slices of the SAME fused output.
        qkv = jax.lax.with_sharding_constraint(qkv, NamedSharding(mesh, P(None, _AXIS)))
        mlp = jax.lax.with_sharding_constraint(mlp, NamedSharding(mesh, P(None, _AXIS)))
    act = jnp.concatenate([jax.nn.gelu(qkv), jax.nn.gelu(mlp)], axis=-1)  # [B, 3D+2M]
    return act @ w2  # [B, D]  (fused row-parallel down-projection -> all-reduce)


class FusedTpGspmdPremiseTest(unittest.TestCase):
    def setUp(self) -> None:
        self.assertGreater(jax.device_count(), 1)
        self.mesh: Mesh = _mesh()
        self.repl: NamedSharding = NamedSharding(self.mesh, P())
        key = jax.random.PRNGKey(1)
        k1, k2, k3 = jax.random.split(key, 3)
        self.x = jax.random.normal(k1, (_B, _D), jnp.float32)
        self.w1 = jax.random.normal(k2, (_D, 3 * _D + 2 * _M), jnp.float32) * 0.1
        self.w2 = jax.random.normal(k3, (3 * _D + 2 * _M, _D), jnp.float32) * 0.1

    def _compiled(self, shard: bool):
        fn = jax.jit(
            lambda x, w1, w2: _fused_block(x, w1, w2, mesh=self.mesh, shard=shard),
            in_shardings=(self.repl, self.repl, self.repl),
            out_shardings=self.repl,
        )
        return fn.lower(self.x, self.w1, self.w2).compile()

    def test_fused_weight_partitions_from_sliced_constraints(self) -> None:
        # Marking two slices of one fused output sharded -> GSPMD column-splits the
        # single fused up-weight and row-splits the fused down-weight (all-reduce).
        hlo = self._compiled(shard=True).as_text()
        assert hlo is not None, "Expected compiled HLO text"
        hlo = hlo.lower()
        self.assertIn("all-reduce", hlo)

    def test_fused_result_matches_single_device(self) -> None:
        ref = np.asarray(
            jax.device_get(
                _fused_block(self.x, self.w1, self.w2, mesh=self.mesh, shard=False)
            )
        )
        out = np.asarray(
            jax.device_get(self._compiled(shard=True)(self.x, self.w1, self.w2))
        )
        np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)


# --- Slice vs reshape: which way of reaching the marked axis stays collective-free? ---
# Both the gated MLP and fused attention mark slices of ONE fused up-projection, and
# both need the same striped weight ownership. They differ only in the op between the
# marker and the matmul:
#
#   MLP        up -> split (SLICE)                        -> mark the flat feature axis
#   attention  up -> view(B, 3, H, Dh) + unbind (RESHAPE) -> mark the HEAD axis (a
#                                                            middle factor of that axis)
#
# Both express the SAME partition (each device owns the first half of every part's
# features), so any difference in emitted collectives is attributable to slice vs
# reshape alone. That is the open question behind M9's MLP-first cut: attention TP
# regressed with a large all-to-all count, and we never isolated whether the reshape
# is the cause.

_PARTS = 3  # q|k|v (attention) / the fused parts of the up-projection
_HEADS = 8  # sharded across the 2 spoofed devices
_HEAD_DIM = 16
_PART_WIDTH = _HEADS * _HEAD_DIM  # flat feature width of one part
_FUSED = _PARTS * _PART_WIDTH  # the fused up-projection's output width


def _slice_marked(x, w1, w2, *, mesh, shard: bool):
    # MLP shape: reach the marked axis by SLICING the fused output.
    h = x @ w1  # [B, _FUSED]
    parts = list(jnp.split(h, _PARTS, axis=-1))  # _PARTS x [B, _PART_WIDTH]
    if shard:
        parts = [
            jax.lax.with_sharding_constraint(p, NamedSharding(mesh, P(None, _AXIS)))
            for p in parts
        ]
    act = jnp.concatenate([jax.nn.gelu(p) for p in parts], axis=-1)
    return act @ w2


def _reshape_marked(x, w1, w2, *, mesh, shard: bool):
    # Attention shape: reach the marked axis by RESHAPING the fused output into
    # (parts, heads, head_dim) and marking heads -- a middle factor of the flat axis.
    h = x @ w1  # [B, _FUSED]
    h = h.reshape(_B, _PARTS, _HEADS, _HEAD_DIM)
    parts = list(jnp.unstack(h, axis=1))  # _PARTS x [B, _HEADS, _HEAD_DIM]
    if shard:
        parts = [
            jax.lax.with_sharding_constraint(
                p, NamedSharding(mesh, P(None, _AXIS, None))
            )
            for p in parts
        ]
    act = jnp.concatenate(
        [jax.nn.gelu(p).reshape(_B, _PART_WIDTH) for p in parts], axis=-1
    )
    return act @ w2


class SliceVsReshapeTpTest(unittest.TestCase):
    def setUp(self) -> None:
        self.assertGreater(jax.device_count(), 1)
        self.mesh: Mesh = _mesh()
        self.repl: NamedSharding = NamedSharding(self.mesh, P())
        k1, k2, k3 = jax.random.split(jax.random.PRNGKey(2), 3)
        self.x = jax.random.normal(k1, (_B, _D), jnp.float32)
        self.w1 = jax.random.normal(k2, (_D, _FUSED), jnp.float32) * 0.1
        self.w2 = jax.random.normal(k3, (_FUSED, _D), jnp.float32) * 0.1

    def _hlo(self, fn, shard: bool) -> str:
        compiled = jax.jit(
            lambda x, w1, w2: fn(x, w1, w2, mesh=self.mesh, shard=shard),
            in_shardings=(self.repl, self.repl, self.repl),
            out_shardings=self.repl,
        ).lower(self.x, self.w1, self.w2)
        hlo = compiled.compile().as_text()
        assert hlo is not None, "Expected compiled HLO text"
        return hlo.lower()

    def _counts(self, fn) -> dict[str, int]:
        hlo = self._hlo(fn, shard=True)
        return {op: hlo.count(op) for op in ("all-reduce", "all-to-all", "all-gather")}

    def test_both_variants_are_numerically_correct(self) -> None:
        # Whatever the compiler emits, both must equal the replicated reference --
        # so any collective difference is a cost difference, not a correctness one.
        for fn in (_slice_marked, _reshape_marked):
            ref = jax.device_get(
                fn(self.x, self.w1, self.w2, mesh=self.mesh, shard=False)
            )
            out = jax.device_get(
                jax.jit(
                    lambda x, w1, w2, fn=fn: fn(x, w1, w2, mesh=self.mesh, shard=True),
                    in_shardings=(self.repl, self.repl, self.repl),
                    out_shardings=self.repl,
                )(self.x, self.w1, self.w2)
            )
            np.testing.assert_allclose(
                np.asarray(out), np.asarray(ref), rtol=1e-5, atol=1e-5
            )

    def test_striping_a_fused_output_costs_an_all_to_all(self) -> None:
        # MEASURED: marking slices of a fused up-projection is NOT movement-free. The
        # partition each device needs is a set of disjoint stripes of the fused output
        # axis, but a matmul can only hand out one contiguous even split -- so GSPMD
        # produces the contiguous split and shuffles it into the striped one.
        #
        # This is why the shipped MLP-first TP still has headroom: it wins -36% while
        # paying this reshuffle. De-fusing the weight (or reordering its columns so the
        # stripes become contiguous) would remove it.
        counts = self._counts(_slice_marked)
        self.assertGreater(counts["all-reduce"], 0, f"no collective at all: {counts}")
        self.assertGreater(
            counts["all-to-all"],
            0,
            f"expected the fused-output reshuffle to show up: {counts}",
        )

    def test_reshape_costs_exactly_what_slice_costs(self) -> None:
        # The discriminator, and it comes out NEGATIVE: reaching the marked axis via a
        # (parts, heads, head_dim) reshape emits the SAME collectives as reaching it via
        # a slice. So the fused-QKV `view` is not what makes attention TP expensive --
        # the fusion is, and both paths pay it equally. The attention regression must be
        # explained by cost/benefit (its collective is bigger, its compute saving
        # smaller) or by the Splash shard_map, not by the reshape.
        self.assertEqual(self._counts(_reshape_marked), self._counts(_slice_marked))
