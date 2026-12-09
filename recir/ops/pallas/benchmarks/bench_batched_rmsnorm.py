# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Per-head RMSNorm ([rows, H, D] x, [H, D] weight) on one TPU device: the XLA
lowering vs the Pallas kernels, against the HBM copy-bandwidth ceiling.

Run on a TPU host (defaults: CoScaling's per-device shapes):
  python3 -m recir.ops.pallas.benchmarks.bench_batched_rmsnorm

Device time per call is (a 51-iteration on-device loop - a 1-iteration loop)
/ 50, so dispatch is excluded; each iteration feeds the output back in.
Inputs:
  xla_3d    [rows, H, D] parameter, which XLA lays out rows-minor;
  xla_flat  [rows, H * D] row-major (a Linear's output), viewed as heads;
  pallas    the same row-major input through the kernels.
Ceiling: the op's minimal bytes (fwd x, y, rstd; bwd x, dy, dx, rstd) at the
bandwidth of a lane-dense copy (fwd) / axpy (bwd) of as many elements.
"""

import argparse
import itertools
import time
from typing import Any, Callable

import jax
import jax.numpy as jnp
from recir.ops.pallas import batched_rmsnorm as kernel
from recir.torchax.ops import jrmsnorm

# CPU runs the kernels interpreted, as a smoke test of this script only.
_INTERPRET: bool = jax.default_backend() == "cpu"
_ITERS = 51


def _wall(fn: Callable[..., Any], *args: Any, reps: int = 7) -> float:
    jax.block_until_ready(fn(*args))
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        jax.block_until_ready(fn(*args))
        times.append(time.perf_counter() - start)
    return sorted(times)[len(times) // 2]


def _device_us(make: Callable[[int], Any], *args: Any) -> float:
    one = _wall(jax.jit(make(1)), *args)
    many = _wall(jax.jit(make(_ITERS)), *args)
    return (many - one) / (_ITERS - 1) * 1e6


def _pallas_fwd(x: Any, w: Any, eps: float, silu: bool) -> Any:
    rows, h, d = x.shape
    y, rstd = kernel.rmsnorm_fwd(
        x.reshape(rows, h * d), w, eps, silu, interpret=_INTERPRET
    )
    return y.reshape(x.shape), rstd


def _pallas_bwd(g: Any, x: Any, w: Any, rstd: Any, silu: bool) -> Any:
    rows, h, d = x.shape
    dx, dw = kernel.rmsnorm_backward(
        g.reshape(rows, h * d), x.reshape(rows, h * d), w, rstd, silu, _INTERPRET
    )
    return dx.reshape(x.shape), dw


def _loops(
    fwd: Callable[..., Any], bwd: Callable[..., Any], shape: Any, flat: bool, silu: bool
) -> tuple[Any, Any]:
    eps = 1e-5 if silu else 1e-6

    def as3d(a: Any) -> Any:
        return a.reshape(shape) if flat else a

    def back(a: Any, like: Any) -> Any:
        return a.reshape(like.shape)

    def fwd_make(n: int) -> Any:
        def run(x: Any, w: Any) -> Any:
            def body(_: Any, c: Any) -> Any:
                y, rstd = fwd(as3d(c[0]), w, eps, silu)
                return back(y, c[0]), c[1] + rstd[0, 0]

            return jax.lax.fori_loop(0, n, body, (x, jnp.float32(0)))

        return run

    def bwd_make(n: int) -> Any:
        def run(g: Any, x: Any, w: Any, rstd: Any) -> Any:
            def body(_: Any, c: Any) -> Any:
                dx, dw = bwd(as3d(c[0]), as3d(x), w, rstd, silu)
                return back(dx, c[0]), c[1] + dw

            return jax.lax.fori_loop(0, n, body, (g, jnp.zeros_like(w)))

        return run

    return fwd_make, bwd_make


def _ceiling_gbps(elems: int, dtype: Any) -> tuple[float, float]:
    n = -(-elems // 1024)
    a, b = jnp.ones((n, 1024), dtype), jnp.ones((n, 1024), dtype)
    c = jnp.asarray(1.0001, dtype)

    def copy(k: int) -> Any:
        return lambda a, c: jax.lax.fori_loop(0, k, lambda _, v: v * c, a)

    def axpy(k: int) -> Any:
        return lambda a, b, c: jax.lax.fori_loop(0, k, lambda _, v: v * c + b, a)

    isz = jnp.dtype(dtype).itemsize
    copy_us = _device_us(copy, a, c)
    axpy_us = _device_us(axpy, a, b, c)
    return 2 * a.size * isz / copy_us / 1e3, 3 * a.size * isz / axpy_us / 1e3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shapes", nargs="+", default=["3220,32,192", "3220,33,192", "489762,4,32"]
    )
    args, _ = parser.parse_known_args()
    print(f"device={jax.devices()[0].device_kind}", flush=True)
    print(
        "rows,H,D,dtype,silu,input,fwd_us,bwd_us,fwd_ceiling_us,bwd_ceiling_us",
        flush=True,
    )
    for spec, dtype, silu in itertools.product(
        args.shapes, (jnp.bfloat16, jnp.float32), (False, True)
    ):
        shape = tuple(int(v) for v in spec.split(","))
        rows, h, d = shape
        elems = rows * h * d
        isz = jnp.dtype(dtype).itemsize
        copy_bw, axpy_bw = _ceiling_gbps(elems, dtype)
        fwd_ceiling = (2 * elems * isz + 4 * rows * h) / copy_bw / 1e3
        bwd_ceiling = (3 * elems * isz + 4 * rows * h) / axpy_bw / 1e3
        kx, kg, kw = jax.random.split(jax.random.PRNGKey(0), 3)
        x = jax.random.normal(kx, shape, dtype) * 3
        g = jax.random.normal(kg, shape, dtype)
        w = 1 + 0.1 * jax.random.normal(kw, (h, d), jnp.float32)
        eps = 1e-5 if silu else 1e-6
        rstd = jrmsnorm.xla_rmsnorm_fwd(x, w, eps, silu)[1]
        runs: list[tuple[str, bool, Callable[..., Any], Callable[..., Any]]] = [
            ("xla_3d", False, jrmsnorm.xla_rmsnorm_fwd, jrmsnorm.xla_rmsnorm_backward),
            ("xla_flat", True, jrmsnorm.xla_rmsnorm_fwd, jrmsnorm.xla_rmsnorm_backward),
        ]
        if kernel.supported(h, d, dtype):
            runs.append(("pallas", True, _pallas_fwd, _pallas_bwd))
        for name, flat, fwd, bwd in runs:
            fwd_make, bwd_make = _loops(fwd, bwd, shape, flat, silu)
            xin, gin = (x.reshape(rows, -1), g.reshape(rows, -1)) if flat else (x, g)
            fwd_us = _device_us(fwd_make, xin, w)
            bwd_us = _device_us(bwd_make, gin, xin, w, rstd)
            print(
                f"{rows},{h},{d},{jnp.dtype(dtype).name},{int(silu)},{name},"
                f"{fwd_us:.1f},{bwd_us:.1f},{fwd_ceiling:.1f},{bwd_ceiling:.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
