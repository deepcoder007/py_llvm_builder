#!/usr/bin/env python3
"""Batch demo 2/6: GELU activation (tanh approximation, stateless elementwise).

    c = sqrt(2/pi)
    gelu(x) = 0.5*x*(1 + tanh(c*(x + 0.044715*x^3)))

The "embarrassingly parallel elementwise" type -- a stateless map, no carry. The
build/run lifecycle is expanded inline (no `ChunkedJit` base class). Run directly
to sweep input sizes; `python3 -m unittest gelu_demo` for the check.
"""
import math
import unittest


import numpy as np
import polars as pl
import llvm_builder_cffi as llvm
from llvm_builder.bench_util import CHUNK, gaussian_padded, run_sweep

C = 0.7978845608028654   # sqrt(2/pi)
K = 0.044715


class GeluJit:
    """CHUNK-wide stateless GELU map, built and run inline."""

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
                c = llvm.Value.from_float64(C)
                k = llvm.Value.from_float64(K)
                half = llvm.Value.from_float64(0.5)
                one = llvm.Value.from_float64(1.0)
                for j in range(chunk):
                    ij = base + llvm.Value.from_int32(j)
                    x = a[ij].load()
                    x3 = x * x * x
                    inner = c * (x + k * x3)
                    g = half * x * (one + inner.tanh())
                    out[ij].store(g)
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
        for _ in range(self.fires):
            self._cb.on_event()

    def result(self):
        out = self._out
        return np.array([out.get_float64_at(t) for t in range(self.N)])


def gelu_pure(a):
    return [0.5 * x * (1.0 + math.tanh(C * (x + K * x * x * x))) for x in a]


def gelu_polars(a_np):
    s = pl.Series("a", a_np)
    return (0.5 * s * (1 + (C * (s + K * s ** 3)).tanh())).to_numpy()


class TestGelu(unittest.TestCase):
    def test_agree(self):
        N = 5000
        a = gaussian_padded(N, N)
        jit = GeluJit(N, a)
        jit.run()
        j = jit.result()
        self.assertLess(np.max(np.abs(j - np.array(gelu_pure(a[:N].tolist())))), 1e-9)
        self.assertLess(np.max(np.abs(j - gelu_polars(a[:N]))), 1e-9)


if __name__ == "__main__":
    run_sweep("GELU activation (element-wise transcendental, stateless)",
              "0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))",
              lambda N, a: GeluJit(N, a), gelu_pure, gelu_polars, tol=1e-9)
