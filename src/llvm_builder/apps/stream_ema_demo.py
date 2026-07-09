#!/usr/bin/env python3
"""Streaming demo 1/3: online EMA smoother over a real-time feed.

Zero-initialised exponential moving average, updated one sample at a time as it
arrives:  s[t] = alpha*x[t] + (1-alpha)*s[t-1],  s[-1] = 0.

The framework carries `s` in its context across micro-batches (its native event
model). polars, a batch engine, restarts ewm_mean each batch, so its result is
wrong at every batch seam -- demonstrated, not hidden. The B-wide streaming
kernel is expanded inline (no `StreamingJit` base class).
"""
import numpy as np
import polars as pl
import llvm_builder_cffi as llvm
from llvm_builder.stream_util import run_stream_bench, B

ALPHA = 0.2


class EmaStream:
    """A B-wide online-EMA kernel over a refillable window, built and run inline.

    The input/output are B-sized numpy windows (kept alive, zero-copy); `idx` is
    reset to 0 each tick (the window always starts at 0) while `s` persists.
    """

    def __init__(self):
        width = B
        self._win = np.zeros(width, dtype=np.float64)   # input window (kept alive)
        self._out = np.zeros(width, dtype=np.float64)   # output window (kept alive)

        f64 = llvm.DType.f64("")
        arr_ft = f64.array("", width)
        ctx_ft = llvm.DType.mk_struct("sctx", [
            arr_ft.ref("a"), arr_ft.ref("out"), llvm.DType.i32("idx"),
            llvm.DType.f64("s"), llvm.DType.f64("alpha"),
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
                s = ctx["s"].load()             # load carry once
                alpha = ctx["alpha"].load()
                om = llvm.Value.from_float64(1.0) - alpha
                for j in range(width):
                    x = a[llvm.Value.from_int32(j)].load()
                    s = alpha * x + om * s
                    out[llvm.Value.from_int32(j)].store(s)
                ctx["s"].store(s)               # store carry back once (persists)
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
        # constant param + initial carry, written once pre-freeze
        ctx_obj.set_float64("alpha", ALPHA)
        ctx_obj.set_float64("s", 0.0)           # zero-init, persists across ticks
        ctx_obj.freeze()
        self._cb = ns.event_fn_info("tick_fn").bind(ctx_obj)

    def tick(self, batch):
        """Process one micro-batch; return a view of its outputs."""
        k = batch.shape[0]
        self._win[:k] = batch
        self._ctx.set_int32("idx", 0)
        self._cb.on_event()
        return self._out[:k]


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
