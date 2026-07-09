#!/usr/bin/env python3
"""Batch demo: running high-water-mark drawdown (prefix-max scan).

    aa[t] = abs(A[t])
    hw[t] = max(hw[t-1], aa[t])       # running peak, hw[-1] = 0
    dd[t] = (hw[t] - aa[t]) / hw[t]   # drawdown from peak, in [0, 1)

Output is dd; hw is an internal single carry. Run directly to sweep input
sizes; `python3 -m unittest drawdown_demo` for the correctness check.
"""
import os
import sys
import unittest


import numpy as np
import polars as pl
import llvm_builder_cffi as llvm
from llvm_builder.bench_util import ChunkedJit, gaussian_padded, run_sweep


class DrawdownJit(ChunkedJit):
    def extra_fields(self):
        return [llvm.DType.f64("hw")]

    def n_outputs(self):
        return 1

    def start_index(self):
        return 0

    def seed(self):
        self._ctx.set_int32("idx", 0)
        self._ctx.set_float64("hw", 0.0)

    def emit(self, ctx, outs, base, chunk):
        out = outs[0]
        a = ctx["a"]
        hw = ctx["hw"].load()
        for j in range(chunk):
            ij = base + llvm.Value.from_int32(j)
            aa = a[ij].load().abs()
            hw = hw.max(aa)
            dd = (hw - aa) / hw
            out[ij].store(dd)
        ctx["hw"].store(hw)
        ctx["idx"].store(base + llvm.Value.from_int32(chunk))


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
