#!/usr/bin/env python3
"""Batch demo 1/6: exponential moving average (1st-order recurrence).

    s[0] = A[0];  s[t] = alpha*A[t] + (1-alpha)*s[t-1]

Reference implementation of the shared build/run pattern, expanded inline (no
`ChunkedJit` base class): the class below declares its own ctx struct, builds a
CHUNK-wide kernel, and carries the running average `s` between fires. Run
directly to sweep input sizes; `python3 -m unittest ema_demo` for the check.
"""
import math
import unittest


import numpy as np
import polars as pl
import llvm_builder_cffi as llvm
from llvm_builder.bench_util import CHUNK, gaussian_padded, run_sweep

ALPHA = 0.3


class EmaJit:
    """CHUNK-wide EMA kernel over an N-sample series, built and run inline."""

    def __init__(self, N, a_np):
        self.N = N
        chunk = CHUNK
        start = 1                        # y[0] = A[0] is seeded on the host
        self.fires = math.ceil((N - start) / chunk)
        T_pad = start + self.fires * chunk

        # from_numpy needs a length EXACTLY equal to the array DType: grow with
        # zeros if short, or take a contiguous (already-zero-tailed) view if long.
        if a_np.shape[0] < T_pad:
            padded = np.zeros(T_pad, dtype=np.float64)
            padded[:a_np.shape[0]] = a_np
            a_np = padded
        elif a_np.shape[0] > T_pad:
            a_np = a_np[:T_pad]
        self._a_pad = a_np               # keep alive (zero-copy wrap)
        self.a0 = float(a_np[0])

        # -- context struct: input, output, index, carry `s`, constant alpha --
        f64 = llvm.DType.f64("")
        arr_ft = f64.array("", T_pad)
        ctx_ft = llvm.DType.mk_struct("ctx", [
            arr_ft.ref("a"), arr_ft.ref("out"), llvm.DType.i32("idx"),
            llvm.DType.f64("s"), llvm.DType.f64("alpha"),
        ])
        assert not ctx_ft._has_error()

        # -- build the kernel --
        jit = llvm.Executor(ctx_ft)
        cursor = llvm.Cursor("demo", ctx_ft)
        with llvm.CursorContext(cursor):
            mod = cursor.main_module()
            fn = mod.create_function("run_fn")
            with llvm.FunctionContext(fn):
                ctx = llvm.Value.context()
                out = ctx["out"]
                a = ctx["a"]
                base = ctx["idx"].load()
                s = ctx["s"].load()                  # load carry once
                alpha = ctx["alpha"].load()
                one_minus = llvm.Value.from_float64(1.0) - alpha
                for j in range(chunk):
                    ij = base + llvm.Value.from_int32(j)
                    s = alpha * a[ij].load() + one_minus * s
                    out[ij].store(s)
                ctx["s"].store(s)                    # store carry back once
                ctx["idx"].store(base + llvm.Value.from_int32(chunk))
                llvm.FunctionContext.do_return(0)
            assert mod.is_init()
        pkg = llvm.Package()
        pkg.add(cursor)
        jit.add_package(pkg)

        # -- runtime object: wire the input array, grab the output handle --
        ns = jit.get_global_namespace()
        ctx_obj = llvm.RuntimeObject.from_type(ns.struct_info("ctx"))
        ctx_obj.allocate()
        self._a_obj = llvm.RuntimeObject.from_numpy(arr_ft, a_np)
        ctx_obj.set_object("a", self._a_obj)
        self._out = ctx_obj.get_object("out")
        self._jit = jit
        self._ctx = ctx_obj

        # -- configure: constant params written once, pre-freeze --
        ctx_obj.set_float64("alpha", ALPHA)
        self._out.set_float64_at(0, self.a0)         # y[0] = A[0], never by kernel
        ctx_obj.freeze()
        self._cb = ns.event_fn_info("run_fn").bind(ctx_obj)

    def run(self):
        # seed per-run state on the frozen context, then fire every chunk
        self._ctx.set_int32("idx", 1)
        self._ctx.set_float64("s", self.a0)
        for _ in range(self.fires):
            self._cb.on_event()

    def result(self):
        out = self._out
        return np.array([out.get_float64_at(t) for t in range(self.N)])


def ema_pure(a, alpha=ALPHA):
    out = [0.0] * len(a)
    s = a[0]
    out[0] = s
    om = 1.0 - alpha
    for t in range(1, len(a)):
        s = alpha * a[t] + om * s
        out[t] = s
    return out


def ema_polars(a_np, alpha=ALPHA):
    return pl.Series("a", a_np).ewm_mean(alpha=alpha, adjust=False).to_numpy()


class TestEma(unittest.TestCase):
    def test_agree(self):
        N = 5000
        a = gaussian_padded(N, N)
        jit = EmaJit(N, a)
        jit.run()
        j = jit.result()
        self.assertLess(np.max(np.abs(j - np.array(ema_pure(a[:N].tolist())))), 1e-12)
        self.assertLess(np.max(np.abs(j - ema_polars(a[:N]))), 1e-9)


if __name__ == "__main__":
    run_sweep("EMA -- exponential moving average (1st-order recurrence)",
              "s[t] = 0.3*A[t] + 0.7*s[t-1]",
              lambda N, a: EmaJit(N, a), ema_pure, ema_polars, tol=1e-9)
