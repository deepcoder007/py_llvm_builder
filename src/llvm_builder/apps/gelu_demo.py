#!/usr/bin/env python3
"""Batch demo 2/6: GELU activation (tanh approximation, stateless elementwise).

    c = sqrt(2/pi)
    gelu(x) = 0.5*x*(1 + tanh(c*(x + 0.044715*x^3)))

The "embarrassingly parallel elementwise" type -- a stateless map, no carry.
Run directly to sweep input sizes; `python3 -m unittest gelu_demo` for the check.
"""
import os
import sys
import unittest


import math

import numpy as np
import polars as pl
import llvm_builder_cffi as llvm
from llvm_builder.bench_util import ChunkedJit, gaussian_padded, run_sweep

C = 0.7978845608028654   # sqrt(2/pi)
K = 0.044715


class GeluJit(ChunkedJit):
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
