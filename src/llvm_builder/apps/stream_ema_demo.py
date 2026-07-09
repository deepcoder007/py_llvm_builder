#!/usr/bin/env python3
"""Streaming demo 1/3: online EMA smoother over a real-time feed.

Zero-initialised exponential moving average, updated one sample at a time as it
arrives:  s[t] = alpha*x[t] + (1-alpha)*s[t-1],  s[-1] = 0.

The framework carries `s` in its context across micro-batches (its native event
model). polars, a batch engine, restarts ewm_mean each batch, so its result is
wrong at every batch seam -- demonstrated, not hidden.
"""
import os
import sys


import numpy as np
import polars as pl
import llvm_builder_cffi as llvm
from llvm_builder.stream_util import StreamingJit, realtime_batches, run_stream_bench, B

ALPHA = 0.2


class EmaStream(StreamingJit):
    def extra_fields(self):
        return [llvm.DType.f64("s"), llvm.DType.f64("alpha")]

    def configure(self, ctx):
        ctx.set_float64("alpha", ALPHA)
        ctx.set_float64("s", 0.0)          # zero-init, persists across ticks

    def emit(self, ctx, out, a, chunk):
        s = ctx["s"].load()
        alpha = ctx["alpha"].load()
        om = llvm.Value.from_float64(1.0) - alpha
        for j in range(chunk):
            x = a[llvm.Value.from_int32(j)].load()
            s = alpha * x + om * s
            out[llvm.Value.from_int32(j)].store(s)
        ctx["s"].store(s)


def ema_pure_stream(batches, alpha=ALPHA):
    out = []
    s = 0.0
    om = 1.0 - alpha
    for b in batches:
        for x in b:
            s = alpha * x + om * s
            out.append(s)
    return np.array(out)


def ema_polars_stream(batches, alpha=ALPHA):
    # Batch engine: ewm restarts each batch -> wrong across seams (the point).
    return np.concatenate([pl.Series("a", b).ewm_mean(alpha=alpha, adjust=False).to_numpy()
                           for b in batches])


if __name__ == "__main__":
    run_stream_bench(
        "Online EMA smoother",
        "s[t] = 0.2*x[t] + 0.8*s[t-1]",
        lambda: EmaStream(),
        ema_pure_stream,
        ema_polars_stream,
        note="polars ewm restarts per batch; it cannot carry the EMA state.")
