#!/usr/bin/env python3
"""Batch demo: rolling z-score over a trailing window (sliding-window reduction).

    mean[t] = mean(A[t-W+1 .. t])
    var[t]  = mean(A^2 over window) - mean[t]^2      (population, ddof=0)
    z[t]    = (A[t] - mean[t]) / sqrt(var[t])

Only t >= W-1 is defined (a full window). The kernel carries a running sum and
running sum-of-squares of the trailing window, sliding by adding A[t] and, once
the window is full, subtracting A[t-W]. Run directly to sweep input sizes;
`python3 -m unittest rolling_z_demo` for the correctness check.
"""
import os
import sys
import unittest


import numpy as np
import polars as pl
import llvm_builder_cffi as llvm
from llvm_builder.bench_util import ChunkedJit, gaussian_padded, run_sweep

W = 64


class RollZJit(ChunkedJit):
    def extra_fields(self):
        return [llvm.DType.f64("rsum"), llvm.DType.f64("rsq")]

    def start_index(self):
        return 0

    def seed(self):
        self._ctx.set_int32("idx", 0)
        self._ctx.set_float64("rsum", 0.0)
        self._ctx.set_float64("rsq", 0.0)

    def emit(self, ctx, outs, base, chunk):
        out = outs[0]
        a = ctx["a"]
        rsum = ctx["rsum"].load()
        rsq = ctx["rsq"].load()
        winv = llvm.Value.from_float64(1.0 / W)
        zero_i = llvm.Value.from_int32(0)
        Wv = llvm.Value.from_int32(W)
        zero_f = llvm.Value.from_float64(0.0)
        for j in range(chunk):
            ij = base + llvm.Value.from_int32(j)
            x = a[ij].load()
            rsum = rsum + x
            rsq = rsq + x * x
            rem_idx = (ij - Wv).max(zero_i)          # clamp so read is in-bounds
            rem = a[rem_idx].load()
            full = (ij >= Wv)                         # bool Value
            rsum = rsum - full.cond(rem, zero_f)      # branchless subtract
            rsq = rsq - full.cond(rem * rem, zero_f)
            mean = rsum * winv
            var = rsq * winv - mean * mean
            z = (x - mean) / var.sqrt()
            out[ij].store(z)
        ctx["rsum"].store(rsum)
        ctx["rsq"].store(rsq)
        ctx["idx"].store(base + llvm.Value.from_int32(chunk))


def rollz_pure(a):
    n = len(a)
    out = [0.0] * n
    rsum = 0.0
    rsq = 0.0
    for t in range(n):
        x = a[t]
        rsum += x
        rsq += x * x
        if t >= W:
            rem = a[t - W]
            rsum -= rem
            rsq -= rem * rem
        if t >= W - 1:
            mean = rsum / W
            var = rsq / W - mean * mean
            out[t] = (x - mean) / var**0.5
    return out


def rollz_polars(a_np):
    s = pl.Series("a", a_np)
    mean = s.rolling_mean(window_size=W, min_periods=W)
    std = s.rolling_std(window_size=W, ddof=0, min_periods=W)
    z = ((s - mean) / std).to_numpy()
    return z


class TestRollZ(unittest.TestCase):
    def test_agree(self):
        N = 5000
        a = gaussian_padded(N, N + ChunkedJit.CHUNK + 8)
        jit = RollZJit(N, a)
        jit.run()
        j = jit.result()
        sl = slice(W - 1, N)
        pure = np.array(rollz_pure(a[:N].tolist()))
        pol = np.asarray(rollz_polars(a[:N]))
        self.assertLess(np.max(np.abs(j[sl] - pure[sl])), 1e-8)
        self.assertLess(np.max(np.abs(j[sl] - pol[sl])), 1e-8)


if __name__ == "__main__":
    run_sweep("Rolling z-score (W=64 sliding-window reduction)",
              "z[t]=(A[t]-mean_W[t])/std_W[t]",
              lambda N, a: RollZJit(N, a), rollz_pure, rollz_polars,
              tol=1e-8, valid=lambda N: slice(W - 1, N))
