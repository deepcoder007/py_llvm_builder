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
The B-wide streaming kernel is expanded inline (no `StreamingJit` base class).
"""
import numpy as np
import polars as pl
import llvm_builder_cffi as llvm
from llvm_builder.stream_util import run_stream_bench, B

ALPHA = 0.05


class AnomalyStream:
    """A B-wide anomaly-z-score kernel carrying (mu, var), built/run inline."""

    def __init__(self):
        width = B
        self._win = np.zeros(width, dtype=np.float64)   # input window (kept alive)
        self._out = np.zeros(width, dtype=np.float64)   # output window (kept alive)

        f64 = llvm.DType.f64("")
        arr_ft = f64.array("", width)
        ctx_ft = llvm.DType.mk_struct("sctx", [
            arr_ft.ref("a"), arr_ft.ref("out"), llvm.DType.i32("idx"),
            llvm.DType.f64("mu"), llvm.DType.f64("var"), llvm.DType.f64("alpha"),
        ])

        jit = llvm.Executor(ctx_ft)
        cursor = llvm.Cursor("stream", ctx_ft)
        with llvm.CursorContext(cursor):
            mod = cursor.main_module()
            fn = mod.create_function("tick_fn")
            with llvm.FunctionContext(fn):
                ctx = llvm.Value.context()
                out = ctx["out"]
                a = ctx["a"]
                mu = ctx["mu"].load()           # load the 2 carries once
                var = ctx["var"].load()
                alpha = ctx["alpha"].load()
                om = llvm.Value.from_float64(1.0) - alpha
                eps = llvm.Value.from_float64(1e-12)
                for j in range(width):
                    x = a[llvm.Value.from_int32(j)].load()
                    dev = x - mu
                    mu = mu + alpha * dev
                    var = om * (var + alpha * dev * dev)
                    z = dev / (var + eps).sqrt()
                    out[llvm.Value.from_int32(j)].store(z)
                ctx["mu"].store(mu)             # store the 2 carries back once
                ctx["var"].store(var)
                llvm.FunctionContext.do_return(0)
            assert mod.is_init()
        pkg = llvm.Package()
        pkg.add(cursor)
        jit.add_package(pkg)

        ns = jit.get_global_namespace()
        ctx_obj = llvm.RuntimeObject.from_type(ns.struct_info("sctx"))
        ctx_obj.allocate()
        self._a_obj = llvm.RuntimeObject.from_numpy(arr_ft, self._win)
        self._o_obj = llvm.RuntimeObject.from_numpy(arr_ft, self._out)
        ctx_obj.set_object("a", self._a_obj)
        ctx_obj.set_object("out", self._o_obj)
        self._jit = jit
        self._ctx = ctx_obj
        # constant param + initial carries, written once pre-freeze
        ctx_obj.set_float64("mu", 0.0)
        ctx_obj.set_float64("var", 1.0)         # avoid div-by-0 at the start
        ctx_obj.set_float64("alpha", ALPHA)
        ctx_obj.freeze()
        self._cb = ns.event_fn_info("tick_fn").bind(ctx_obj)

    def tick(self, batch):
        k = batch.shape[0]
        self._win[:k] = batch
        self._ctx.set_int32("idx", 0)
        self._cb.on_event()
        return self._out[:k]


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
