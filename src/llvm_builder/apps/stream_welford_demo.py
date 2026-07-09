#!/usr/bin/env python3
"""Streaming demo 2/3: online (expanding) variance over a real-time feed.

Running population variance of every sample seen so far, updated per sample:
    n += 1;  sum += x;  sumsq += x*x
    var[t] = sumsq/n - (sum/n)**2

The framework carries (n, sum, sumsq) across micro-batches. polars has no
cross-batch expanding variance, so its per-batch result restarts at each seam.
"""
import os
import sys


import numpy as np
import polars as pl
import llvm_builder_cffi as llvm
from llvm_builder.stream_util import StreamingJit, run_stream_bench


class VarStream(StreamingJit):
    def extra_fields(self):
        return [llvm.DType.f64("n"), llvm.DType.f64("sm"), llvm.DType.f64("sq")]

    def configure(self, ctx):
        for f in ("n", "sm", "sq"):
            ctx.set_float64(f, 0.0)

    def emit(self, ctx, out, a, chunk):
        n = ctx["n"].load()
        sm = ctx["sm"].load()
        sq = ctx["sq"].load()
        one = llvm.Value.from_float64(1.0)
        for j in range(chunk):
            x = a[llvm.Value.from_int32(j)].load()
            n = n + one
            sm = sm + x
            sq = sq + x * x
            mean = sm / n
            var = sq / n - mean * mean
            out[llvm.Value.from_int32(j)].store(var)
        ctx["n"].store(n)
        ctx["sm"].store(sm)
        ctx["sq"].store(sq)


def var_pure_stream(batches):
    out = []
    n = sm = sq = 0.0
    for b in batches:
        for x in b:
            n += 1.0
            sm += x
            sq += x * x
            mean = sm / n
            out.append(sq / n - mean * mean)
    return np.array(out)


def var_polars_stream(batches):
    # Per-batch expanding variance; restarts each batch (cannot carry n/sum).
    res = []
    for b in batches:
        s = pl.Series("a", b)
        idx = pl.Series(np.arange(1, b.shape[0] + 1, dtype=np.float64))
        mean = s.cum_sum() / idx
        var = (s * s).cum_sum() / idx - mean * mean
        res.append(var.to_numpy())
    return np.concatenate(res)


if __name__ == "__main__":
    run_stream_bench(
        "Online (expanding) variance",
        "var[t] = sumsq/n - (sum/n)^2  over all samples so far",
        lambda: VarStream(),
        var_pure_stream,
        var_polars_stream,
        tol=1e-9,
        note="polars per-batch expanding-var restarts n at each seam.")
