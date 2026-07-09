#!/usr/bin/env python3
"""Streaming demo 2/3: online (expanding) variance over a real-time feed.

Running population variance of every sample seen so far, updated per sample:
    n += 1;  sum += x;  sumsq += x*x
    var[t] = sumsq/n - (sum/n)**2

The framework carries (n, sum, sumsq) across micro-batches. polars has no
cross-batch expanding variance, so its per-batch result restarts at each seam.
The B-wide streaming kernel is expanded inline (no `StreamingJit` base class).
"""
import numpy as np
import polars as pl
import llvm_builder_cffi as llvm
from llvm_builder.stream_util import run_stream_bench, B


class VarStream:
    """A B-wide online-variance kernel carrying (n, sm, sq), built/run inline."""

    def __init__(self):
        width = B
        self._win = np.zeros(width, dtype=np.float64)   # input window (kept alive)
        self._out = np.zeros(width, dtype=np.float64)   # output window (kept alive)

        f64 = llvm.DType.f64("")
        arr_ft = f64.array("", width)
        ctx_ft = llvm.DType.mk_struct("sctx", [
            arr_ft.ref("a"), arr_ft.ref("out"), llvm.DType.i32("idx"),
            llvm.DType.f64("n"), llvm.DType.f64("sm"), llvm.DType.f64("sq"),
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
                n = ctx["n"].load()             # load the 3 carries once
                sm = ctx["sm"].load()
                sq = ctx["sq"].load()
                one = llvm.Value.from_float64(1.0)
                for j in range(width):
                    x = a[llvm.Value.from_int32(j)].load()
                    n = n + one
                    sm = sm + x
                    sq = sq + x * x
                    mean = sm / n
                    var = sq / n - mean * mean
                    out[llvm.Value.from_int32(j)].store(var)
                ctx["n"].store(n)               # store the 3 carries back once
                ctx["sm"].store(sm)
                ctx["sq"].store(sq)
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
        for name in ("n", "sm", "sq"):          # initial carries, pre-freeze
            ctx_obj.set_float64(name, 0.0)
        ctx_obj.freeze()
        self._cb = ns.event_fn_info("tick_fn").bind(ctx_obj)

    def tick(self, batch):
        k = batch.shape[0]
        self._win[:k] = batch
        self._ctx.set_int32("idx", 0)
        self._cb.on_event()
        return self._out[:k]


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
