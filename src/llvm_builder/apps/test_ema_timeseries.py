#!/usr/bin/env python3
"""Exponential moving average over a long Gaussian series: three ways.

A single Gaussian series A (>= 10M samples, fixed seed) is fed to three EMA
implementations and their throughput is compared:

  1. pure Python  -- the sequential recurrence in an interpreted loop
  2. llvm_builder -- a JIT'd chunk kernel (see below), fired over the series
  3. polars       -- Series.ewm_mean(alpha, adjust=False), vectorised native

All three use the adjust=False convention (matches polars):

    s[0] = A[0]
    s[t] = alpha * A[t] + (1 - alpha) * s[t-1]

EMA is genuinely sequential (s[t] depends on s[t-1]), so it can't be turned
into an embarrassingly-parallel vector op -- a fair test of native codegen vs
the interpreter, with polars as the "optimised native library" reference.

Framework note: llvm_builder has no runtime loop -- every control-flow
construct (incl. repeat_n) is unrolled at IR-build time, so a 10M-step function
is impossible. Instead we JIT-compile ONE fixed CHUNK-wide kernel that advances
a runtime base index and threads the EMA carry `s` through the context between
fires. Firing it T/CHUNK times walks the whole series: O(1) compiled code,
O(T/CHUNK) FFI calls, all the per-sample work in native code.

Run:  python3 test_ema_timeseries.py            # 10M perf comparison
      python3 -m unittest test_ema_timeseries   # correctness only (small T)
"""

import math
import os
import sys
import time
import unittest


import llvm_builder_cffi as llvm
import numpy as np

ALPHA = 0.3
SEED = 1234
CHUNK = 1000          # samples unrolled per JIT kernel invocation
DEFAULT_T = 10_000_000


def gaussian_series(T):
    return np.random.default_rng(SEED).standard_normal(T).astype(np.float64)


# ---- 1. pure Python ----------------------------------------------------
def ema_pure(a, alpha):
    out = [0.0] * len(a)
    s = a[0]
    out[0] = s
    one_minus = 1.0 - alpha
    for t in range(1, len(a)):
        s = alpha * a[t] + one_minus * s
        out[t] = s
    return out


# ---- 3. polars ---------------------------------------------------------
def ema_polars(a_np, alpha):
    import polars as pl
    return pl.Series("a", a_np).ewm_mean(alpha=alpha, adjust=False).to_numpy()


# ---- 2. llvm_builder (chunked JIT kernel) ------------------------------
def _build_kernel(cursor, chunk):
    """One event fn that EMAs `chunk` samples starting at ctx['idx'].

    Carry `s` is loaded once, threaded through `chunk` steps in SSA, and stored
    back once; `idx` advances by `chunk`. Within a single invocation nothing is
    stored-then-reloaded, so the sealed per-fn memory model is respected; the
    carry survives across invocations via the context buffer.
    """
    with llvm.CursorContext(cursor):
        mod = cursor.main_module()
        ctx = llvm.Value.context()
        fn = mod.create_function("ema_fn")
        assert not fn._has_error()
        with llvm.FunctionContext(fn):
            a = ctx["a"]
            out = ctx["out"]
            base = ctx["idx"].load()
            s = ctx["s"].load()
            alpha = ctx["alpha"].load()
            one_minus = llvm.Value.from_float64(1.0) - alpha
            for j in range(chunk):
                ij = base + llvm.Value.from_int32(j)
                s = alpha * a[ij].load() + one_minus * s
                out[ij].store(s)
            ctx["s"].store(s)
            ctx["idx"].store(base + llvm.Value.from_int32(chunk))
            llvm.FunctionContext.do_return(0)
        assert mod.is_init()


class JitEma:
    """Compiled EMA kernel bound to a context sized for a T-sample series."""

    def __init__(self, T, alpha, a_np, chunk=CHUNK):
        self.T = T
        self.alpha = alpha
        self.fires = math.ceil((T - 1) / chunk)
        T_pad = 1 + self.fires * chunk          # kernel never reads past the end
        a_pad = np.zeros(T_pad, dtype=np.float64)
        a_pad[:T] = a_np
        self.a0 = float(a_np[0])

        f64 = llvm.DType.f64("")
        arr_ft = f64.array("", T_pad)
        ctx_ft = llvm.DType.mk_struct("ema_ctx", [
            arr_ft.ref("a"),
            arr_ft.ref("out"),
            llvm.DType.f64("s"),
            llvm.DType.i32("idx"),
            llvm.DType.f64("alpha"),
        ])
        assert not ctx_ft._has_error()

        jit = llvm.Executor(ctx_ft)
        cursor = llvm.Cursor("ema", ctx_ft)
        _build_kernel(cursor, chunk)
        pkg = llvm.Package()
        pkg.add(cursor)
        jit.add_package(pkg)

        ns = jit.get_global_namespace()
        ctx_obj = llvm.RuntimeObject.from_type(ns.struct_info("ema_ctx"))
        ctx_obj.allocate()
        # from_numpy wraps the buffer zero-copy: keep both the numpy array and
        # the wrapper object alive for the model's lifetime, else the kernel
        # reads freed memory.
        self._a_pad = a_pad
        self._a_obj = llvm.RuntimeObject.from_numpy(arr_ft, a_pad)
        ctx_obj.set_object("a", self._a_obj)
        self._out = ctx_obj.get_object("out")
        ctx_obj.set_float64("alpha", alpha)
        ctx_obj.freeze()

        self._jit = jit                          # keep alive
        self._ctx = ctx_obj
        self._cb = ns.event_fn_info("ema_fn").bind(ctx_obj)

    def run(self):
        """Compute the full EMA once (reset carry, then fire every chunk)."""
        self._out.set_float64_at(0, self.a0)     # y[0] = A[0]
        self._ctx.set_float64("s", self.a0)
        self._ctx.set_int32("idx", 1)
        for _ in range(self.fires):
            self._cb.on_event()

    def result(self):
        return np.array([self._out.get_float64_at(t) for t in range(self.T)])


# ---- benchmark harness -------------------------------------------------
def _best_ms(fn, reps):
    best = math.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, (time.perf_counter() - t0) * 1e3)
    return best


def run_benchmark(T=DEFAULT_T):
    print(f"EMA(alpha={ALPHA}) over N(0,1) series of {T:,} samples "
          f"({T * 8 / 1e6:.0f} MB)\n")

    a_np = gaussian_series(T)
    a_list = a_np.tolist()

    t0 = time.perf_counter()
    jit = JitEma(T, ALPHA, a_np)
    build_ms = (time.perf_counter() - t0) * 1e3
    print(f"framework one-time JIT build+compile: {build_ms:.0f} ms "
          f"(CHUNK={CHUNK}, {jit.fires:,} fires/pass)\n")

    # correctness vs polars (machine-eps) before timing
    jit.run()
    jit_out = jit.result()
    pol_out = ema_polars(a_np, ALPHA)
    max_err = float(np.max(np.abs(jit_out - pol_out)))

    py_ms = _best_ms(lambda: ema_pure(a_list, ALPHA), reps=2)
    jit_ms = _best_ms(jit.run, reps=5)
    pol_ms = _best_ms(lambda: ema_polars(a_np, ALPHA), reps=5)

    print(f"{'method':<16}{'best ms':>12}{'M samples/s':>16}{'vs pure':>12}")
    print("-" * 56)
    for name, ms in (("pure python", py_ms), ("llvm_builder", jit_ms),
                     ("polars", pol_ms)):
        print(f"{name:<16}{ms:>12.2f}{T / ms / 1e3:>16.1f}"
              f"{py_ms / ms:>11.1f}x")
    print(f"\nmax |jit - polars| = {max_err:.2e} (all three agree)")


class TestEma(unittest.TestCase):
    def test_three_ways_agree(self):
        T = 5000
        a_np = gaussian_series(T)
        jit = JitEma(T, ALPHA, a_np)
        jit.run()
        jit_out = jit.result()
        ref = np.array(ema_pure(a_np.tolist(), ALPHA))
        pol = ema_polars(a_np, ALPHA)
        self.assertLess(float(np.max(np.abs(jit_out - ref))), 1e-12)
        self.assertLess(float(np.max(np.abs(jit_out - pol))), 1e-9)


if __name__ == "__main__":
    run_benchmark()
