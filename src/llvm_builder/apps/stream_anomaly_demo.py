#!/usr/bin/env python3
"""Streaming demo 3/3: real-time anomaly z-score over a live feed.

Per sample, maintain an EMA of the level and an EMA of squared deviation, then
emit a robust z-score (how many running-sigmas the sample is from the running
mean) -- the core of an online anomaly detector:

    dev  = x - mu
    mu   = mu + alpha*dev
    var  = (1-alpha)*(var + alpha*dev*dev)     # incremental EMA variance
    z    = dev / sqrt(var + 1e-12)

The framework carries (mu, var) across micro-batches. polars restarts per batch.
"""
import os
import sys


import numpy as np
import polars as pl
import llvm_builder_cffi as llvm
from llvm_builder.stream_util import StreamingJit, run_stream_bench

ALPHA = 0.05


class AnomalyStream(StreamingJit):
    def extra_fields(self):
        return [llvm.DType.f64("mu"), llvm.DType.f64("var"),
                llvm.DType.f64("alpha")]

    def configure(self, ctx):
        ctx.set_float64("mu", 0.0)
        ctx.set_float64("var", 1.0)          # avoid div-by-0 at the start
        ctx.set_float64("alpha", ALPHA)

    def emit(self, ctx, out, a, chunk):
        mu = ctx["mu"].load()
        var = ctx["var"].load()
        alpha = ctx["alpha"].load()
        om = llvm.Value.from_float64(1.0) - alpha
        eps = llvm.Value.from_float64(1e-12)
        for j in range(chunk):
            x = a[llvm.Value.from_int32(j)].load()
            dev = x - mu
            mu = mu + alpha * dev
            var = om * (var + alpha * dev * dev)
            z = dev / (var + eps).sqrt()
            out[llvm.Value.from_int32(j)].store(z)
        ctx["mu"].store(mu)
        ctx["var"].store(var)


def anomaly_pure_stream(batches, alpha=ALPHA):
    out = []
    mu, var, om = 0.0, 1.0, 1.0 - alpha
    for b in batches:
        for x in b:
            dev = x - mu
            mu = mu + alpha * dev
            var = om * (var + alpha * dev * dev)
            out.append(dev / (var + 1e-12) ** 0.5)
    return np.array(out)


def anomaly_polars_stream(batches, alpha=ALPHA):
    # Batch engine: per-batch, state resets each seam -> disagrees.
    res = []
    for b in batches:
        s = pl.Series("a", b)
        mu = s.ewm_mean(alpha=alpha, adjust=False)
        dev = s - mu.shift(1).fill_null(0.0)
        var = (dev * dev).ewm_mean(alpha=alpha, adjust=False)
        z = dev / (var + 1e-12).sqrt()
        res.append(z.to_numpy())
    return np.concatenate(res)


if __name__ == "__main__":
    run_stream_bench(
        "Real-time anomaly z-score (EMA mean/var)",
        "z[t] = (x[t]-mu[t]) / sqrt(ema-var[t])",
        lambda: AnomalyStream(),
        anomaly_pure_stream,
        anomaly_polars_stream,
        tol=1e-9,
        note="polars ewm restarts per batch; running mu/var cannot carry over.")
