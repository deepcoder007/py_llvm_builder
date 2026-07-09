#!/usr/bin/env python3
"""Batch demo: 2nd-order IIR (biquad) low-pass filter, Direct Form I.

    y[t] = b0*x[t] + b1*x[t-1] + b2*x[t-2] - a1*y[t-1] - a2*y[t-2]

A multi-state recurrence carrying four values (x[t-1], x[t-2], y[t-1], y[t-2]).
Coefficients come from a 2nd-order Butterworth low-pass (scipy.signal.butter).
Run directly to sweep input sizes; `python3 -m unittest biquad_demo` for the
correctness check.
"""
import os
import sys
import unittest


import numpy as np
import scipy.signal as ss
import llvm_builder_cffi as llvm
from llvm_builder.bench_util import ChunkedJit, gaussian_padded, run_sweep

B, A = ss.butter(2, 0.1)
b0, b1, b2 = float(B[0]), float(B[1]), float(B[2])
a1, a2 = float(A[1]), float(A[2])


class BiquadJit(ChunkedJit):
    def extra_fields(self):
        return [llvm.DType.f64("x1"), llvm.DType.f64("x2"),
                llvm.DType.f64("y1"), llvm.DType.f64("y2")]

    def start_index(self):
        return 0

    def seed(self):
        self._ctx.set_int32("idx", 0)
        self._ctx.set_float64("x1", 0.0)
        self._ctx.set_float64("x2", 0.0)
        self._ctx.set_float64("y1", 0.0)
        self._ctx.set_float64("y2", 0.0)

    def emit(self, ctx, outs, base, chunk):
        out = outs[0]
        a = ctx["a"]
        x1 = ctx["x1"].load()
        x2 = ctx["x2"].load()
        y1 = ctx["y1"].load()
        y2 = ctx["y2"].load()
        cb0 = llvm.Value.from_float64(b0)
        cb1 = llvm.Value.from_float64(b1)
        cb2 = llvm.Value.from_float64(b2)
        ca1 = llvm.Value.from_float64(a1)
        ca2 = llvm.Value.from_float64(a2)
        for j in range(chunk):
            ij = base + llvm.Value.from_int32(j)
            x = a[ij].load()
            y = cb0 * x + cb1 * x1 + cb2 * x2 - ca1 * y1 - ca2 * y2
            out[ij].store(y)
            x2 = x1
            x1 = x
            y2 = y1
            y1 = y
        ctx["x1"].store(x1)
        ctx["x2"].store(x2)
        ctx["y1"].store(y1)
        ctx["y2"].store(y2)
        ctx["idx"].store(base + llvm.Value.from_int32(chunk))


def biquad_pure(a):
    out = [0.0] * len(a)
    x1 = x2 = y1 = y2 = 0.0
    for t in range(len(a)):
        x = a[t]
        y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        out[t] = y
        x2 = x1
        x1 = x
        y2 = y1
        y1 = y
    return out


def biquad_scipy(a_np):
    return ss.lfilter(B, A, a_np)


class TestBiquad(unittest.TestCase):
    def test_agree(self):
        N = 5000
        a = gaussian_padded(N, N)
        jit = BiquadJit(N, a)
        jit.run()
        j = jit.result()
        ref = biquad_scipy(a[:N])
        pure = np.array(biquad_pure(a[:N].tolist()))
        self.assertLess(np.max(np.abs(j - ref)), 1e-8)
        self.assertLess(np.max(np.abs(j - pure)), 1e-8)


if __name__ == "__main__":
    print("NOTE: polars has no IIR primitive; the 'polars' column is "
          "scipy.signal.lfilter (standard native DSP reference).")
    run_sweep("Biquad IIR low-pass filter (2nd-order recurrence, 4 states)",
              "y[t]=b0 x[t]+b1 x[t-1]+b2 x[t-2]-a1 y[t-1]-a2 y[t-2]",
              lambda N, a: BiquadJit(N, a), biquad_pure, biquad_scipy,
              tol=1e-8)
