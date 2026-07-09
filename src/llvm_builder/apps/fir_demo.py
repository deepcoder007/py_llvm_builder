#!/usr/bin/env python3
"""Batch demo 3/6: K-tap FIR filter / weighted moving average (stencil).

    h = Hann window of length K, normalized to sum 1
    y[t] = sum_{k=0}^{K-1} h[k] * x[t-k]     (defined for t >= K-1)

The "sliding-window stencil / convolution" type -- no carry; each output reads
K past inputs directly. Run directly to sweep input sizes;
`python3 -m unittest fir_demo` for the correctness check.
"""
import os
import sys
import unittest


import numpy as np
import polars as pl  # noqa: F401  (kept for parity with the other demos)
import llvm_builder_cffi as llvm
from llvm_builder.bench_util import ChunkedJit, gaussian_padded, run_sweep

K = 16
_h = np.hanning(K)
h = (_h / _h.sum()).tolist()   # module-level python list of K floats


class FirJit(ChunkedJit):
    def extra_fields(self):
        return []

    def n_outputs(self):
        return 1

    def start_index(self):
        return 0

    def seed(self):
        self._ctx.set_int32("idx", 0)

    def emit(self, ctx, outs, base, chunk):
        out = outs[0]
        a = ctx["a"]
        zero_i = llvm.Value.from_int32(0)
        for j in range(chunk):
            ij = base + llvm.Value.from_int32(j)
            acc = None
            for k in range(K):
                idx = (ij - llvm.Value.from_int32(k)).max(zero_i)   # clamp >= 0
                term = llvm.Value.from_float64(h[k]) * a[idx].load()
                acc = term if acc is None else acc + term
            out[ij].store(acc)
        ctx["idx"].store(base + llvm.Value.from_int32(chunk))


def fir_pure(a):
    N = len(a)
    out = [0.0] * N
    for t in range(K - 1, N):
        out[t] = sum(h[k] * a[t - k] for k in range(K))
    return out


def fir_native(a_np):
    # FIR = correlation with h. polars rolling_sum(weights=h[::-1]) gives the
    # same values as np.convolve on the valid region [K-1:], but np.convolve is
    # the exact, version-stable reference so we use it directly.
    return np.convolve(a_np, h, mode="full")[:len(a_np)]


class TestFir(unittest.TestCase):
    def test_agree(self):
        N = 5000
        a = gaussian_padded(N, N)
        jit = FirJit(N, a)
        jit.run()
        j = jit.result()
        sl = slice(K - 1, N)
        pure = np.array(fir_pure(a[:N].tolist()))
        native = fir_native(a[:N])
        self.assertLess(np.max(np.abs(j[sl] - pure[sl])), 1e-9)
        self.assertLess(np.max(np.abs(j[sl] - native[sl])), 1e-9)


if __name__ == "__main__":
    print("note: polars rolling weights == FIR; using np.convolve for exactness")
    run_sweep("FIR / weighted moving average (K=16 stencil convolution)",
              "y[t]=sum_k h[k]*x[t-k]",
              lambda N, a: FirJit(N, a), fir_pure, fir_native,
              tol=1e-9, valid=lambda N: slice(K - 1, N))
