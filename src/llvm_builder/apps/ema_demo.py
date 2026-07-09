#!/usr/bin/env python3
"""Batch demo 1/6: exponential moving average (1st-order recurrence).

    s[0] = A[0];  s[t] = alpha*A[t] + (1-alpha)*s[t-1]

Reference implementation of the shared harness pattern. Run directly to sweep
input sizes; `python3 -m unittest ema_demo` for the correctness check.
"""
import os
import sys
import unittest


import numpy as np
import polars as pl
import llvm_builder_cffi as llvm
from llvm_builder.bench_util import ChunkedJit, gaussian_padded, run_sweep

ALPHA = 0.3


class EmaJit(ChunkedJit):
    def extra_fields(self):
        return [llvm.DType.f64("s"), llvm.DType.f64("alpha")]

    def start_index(self):
        return 1                       # y[0] = A[0] is seeded on the host

    def configure(self, ctx):
        ctx.set_float64("alpha", ALPHA)
        self._outs[0].set_float64_at(0, self.a0)   # written once, never by kernel

    def seed(self):
        self._ctx.set_int32("idx", 1)
        self._ctx.set_float64("s", self.a0)

    def emit(self, ctx, outs, base, chunk):
        out = outs[0]
        a = ctx["a"]
        s = ctx["s"].load()
        alpha = ctx["alpha"].load()
        one_minus = llvm.Value.from_float64(1.0) - alpha
        for j in range(chunk):
            ij = base + llvm.Value.from_int32(j)
            s = alpha * a[ij].load() + one_minus * s
            out[ij].store(s)
        ctx["s"].store(s)
        ctx["idx"].store(base + llvm.Value.from_int32(chunk))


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
