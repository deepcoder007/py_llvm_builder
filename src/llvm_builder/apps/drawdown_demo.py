#!/usr/bin/env python3
"""Batch demo: running high-water-mark drawdown (prefix-max scan).

    aa[t] = abs(A[t])
    hw[t] = max(hw[t-1], aa[t])       # running peak, hw[-1] = 0
    dd[t] = (hw[t] - aa[t]) / hw[t]   # drawdown from peak, in [0, 1)

Output is dd; hw is an internal single carry. The build/run lifecycle is
expanded inline (no `ChunkedJit` base class). Run directly to sweep input sizes;
`python3 -m unittest drawdown_demo` for the correctness check.
"""
import math
import unittest


import numpy as np
import polars as pl
import llvm_builder_cffi as llvm
from llvm_builder.bench_util import CHUNK, gaussian_padded, run_sweep


class DrawdownJit:
    """CHUNK-wide high-water-mark drawdown scan, built and run inline."""

    def __init__(self, N, a_np):
        self.N = N
        chunk = CHUNK
        self.fires = math.ceil(N / chunk)
        T_pad = self.fires * chunk

        if a_np.shape[0] < T_pad:
            padded = np.zeros(T_pad, dtype=np.float64)
            padded[:a_np.shape[0]] = a_np
            a_np = padded
        elif a_np.shape[0] > T_pad:
            a_np = a_np[:T_pad]
        self._a_pad = a_np               # keep alive (zero-copy wrap)

        f64 = llvm.DType.f64("")
        arr_ft = f64.array("", T_pad)
        ctx_ft = llvm.DType.mk_struct("ctx", [
            arr_ft.ref("a"), arr_ft.ref("out"), llvm.DType.i32("idx"),
            llvm.DType.f64("hw"),
        ])
        assert not ctx_ft._has_error()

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
                hw = ctx["hw"].load()           # load carry once
                for j in range(chunk):
                    ij = base + llvm.Value.from_int32(j)
                    aa = a[ij].load().abs()
                    hw = hw.max(aa)             # running max
                    dd = (hw - aa) / hw
                    out[ij].store(dd)
                ctx["hw"].store(hw)             # store carry back once
                ctx["idx"].store(base + llvm.Value.from_int32(chunk))
                llvm.FunctionContext.do_return(0)
            assert mod.is_init()
        pkg = llvm.Package()
        pkg.add(cursor)
        jit.add_package(pkg)

        ns = jit.get_global_namespace()
        ctx_obj = llvm.RuntimeObject.from_type(ns.struct_info("ctx"))
        ctx_obj.allocate()
        self._a_obj = llvm.RuntimeObject.from_numpy(arr_ft, a_np)
        ctx_obj.set_object("a", self._a_obj)
        self._out = ctx_obj.get_object("out")
        self._jit = jit
        self._ctx = ctx_obj
        ctx_obj.freeze()
        self._cb = ns.event_fn_info("run_fn").bind(ctx_obj)

    def run(self):
        self._ctx.set_int32("idx", 0)
        self._ctx.set_float64("hw", 0.0)
        for _ in range(self.fires):
            self._cb.on_event()

    def result(self):
        out = self._out
        return np.array([out.get_float64_at(t) for t in range(self.N)])


def dd_pure(a):
    out = [0.0] * len(a)
    hw = 0.0
    for t in range(len(a)):
        aa = abs(a[t])
        hw = max(hw, aa)
        out[t] = (hw - aa) / hw
    return out


def dd_polars(a_np):
    aa = pl.Series("a", a_np).abs()
    hw = aa.cum_max()
    dd = (hw - aa) / hw
    return dd.to_numpy()


class TestDrawdown(unittest.TestCase):
    def test_agree(self):
        N = 5000
        a = gaussian_padded(N, N)
        jit = DrawdownJit(N, a)
        jit.run()
        j = jit.result()
        self.assertLess(np.max(np.abs(j - np.array(dd_pure(a[:N].tolist())))), 1e-12)
        self.assertLess(np.max(np.abs(j - dd_polars(a[:N]))), 1e-12)


if __name__ == "__main__":
    run_sweep("High-water-mark drawdown (prefix-max scan)",
              "dd[t] = (cummax(|A|)[t] - |A[t]|)/cummax(|A|)[t]",
              lambda N, a: DrawdownJit(N, a), dd_pure, dd_polars, tol=1e-12)
