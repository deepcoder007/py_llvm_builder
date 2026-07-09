#!/usr/bin/env python3
"""Shared harness for the streaming / real-time llvm_builder demos.

A live feed delivers samples in micro-batches. Each demo maintains running
state and emits an output sample per input sample. Three implementations:

  * llvm_builder -- a fixed CHUNK-wide kernel whose input/output windows are
    zero-copy numpy buffers; per tick we memcpy the batch into the input
    window, fire ONCE, and read the output window. State (EMA carry, Welford
    accumulators, ...) lives in the context and persists across ticks. This is
    the framework's native event model.
  * pure Python -- a per-sample online update (the textbook streaming algo).
  * polars -- a batch engine. It has no notion of state carried across
    independent batches, so a streaming EMA/variance computed batch-by-batch
    is WRONG at the seams. We run polars per-batch (the only way to "stream"
    it) and report that it does not match -- that is the finding, not a bug.

The framework kernel is identical to the batch demos'; only the driver differs
(a refilled B-window per tick vs one big array).
"""

import time

import numpy as np

import llvm_builder_cffi as llvm

SEED = 1234
B = 1024                    # micro-batch size (window width == kernel width)


def realtime_batches(N, batch=B, seed=SEED):
    """Yield Gaussian micro-batches, simulating a live feed of N samples."""
    rng = np.random.default_rng(seed)
    n = 0
    while n < N:
        k = min(batch, N - n)
        yield rng.standard_normal(k).astype(np.float64)
        n += k


class StreamingJit:
    """A B-wide kernel over a refillable window, carrying state across ticks.

    Subclass and implement `extra_fields`, `configure`, `emit` -- same contract
    as bench_util.ChunkedJit but the input/output are B-sized numpy windows,
    and `idx` is reset to 0 each tick (the window always starts at 0) while the
    carries persist.
    """

    WIDTH = B

    def extra_fields(self):
        return []

    def configure(self, ctx):
        """Set constant params + initial carries before freeze."""

    def emit(self, ctx, out, a, chunk):
        raise NotImplementedError

    def __init__(self):
        width = self.WIDTH
        self._win = np.zeros(width, dtype=np.float64)   # input window (kept alive)
        self._out = np.zeros(width, dtype=np.float64)   # output window (kept alive)

        f64 = llvm.DType.f64("")
        arr_ft = f64.array("", width)
        fields = [arr_ft.ref("a"), arr_ft.ref("out"), llvm.DType.i32("idx")]
        fields += self.extra_fields()
        ctx_ft = llvm.DType.mk_struct("sctx", fields)

        jit = llvm.Executor(ctx_ft)
        cursor = llvm.Cursor("stream", ctx_ft)
        with llvm.CursorContext(cursor):
            mod = cursor.main_module()
            fn = mod.create_function("tick_fn")
            with llvm.FunctionContext(fn):
                ctx = llvm.Value.context()
                self.emit(ctx, ctx["out"], ctx["a"], width)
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
        self.configure(ctx_obj)
        ctx_obj.freeze()
        self._cb = ns.event_fn_info("tick_fn").bind(ctx_obj)

    def tick(self, batch):
        """Process one micro-batch; return a view of its outputs."""
        k = batch.shape[0]
        self._win[:k] = batch
        self._ctx.set_int32("idx", 0)
        self._cb.on_event()
        return self._out[:k]


def run_stream_bench(name, formula, make_jit, pure_stream, polars_stream,
                     *, N=20_000_000, batch=B, note=None, tol=1e-9):
    """Benchmark a streaming computation three ways over N live samples.

    make_jit() -> StreamingJit ; pure_stream(iter_of_batches) -> np.array ;
    polars_stream(iter_of_batches) -> np.array (or None if not expressible).
    Correctness is checked on a small prefix; throughput on the full stream.
    """
    print(f"\n{'=' * 74}\n{name}  (streaming, live feed)\n  {formula}\n{'=' * 74}")
    if note:
        print(f"  note: {note}")
    print(f"  N = {N:,} samples, micro-batch = {batch}\n")

    # --- correctness on a short prefix ---
    Nc = 50_000
    jit = make_jit()
    got = np.concatenate([jit.tick(b).copy()
                          for b in realtime_batches(Nc, batch)])
    ref = np.asarray(pure_stream(realtime_batches(Nc, batch)))
    jit_err = float(np.max(np.abs(got - ref)))
    line = f"  correctness (N={Nc:,}):  |jit - pure| = {jit_err:.2e}"
    pol = polars_stream(realtime_batches(Nc, batch)) if polars_stream else None
    if pol is not None:
        pol_err = float(np.max(np.abs(np.asarray(pol) - ref)))
        line += f"   |polars(batched) - pure| = {pol_err:.2e}"
    print(line + ("   ok" if jit_err <= tol else "   JIT BAD"))
    if pol is not None and pol_err > tol:
        print("  --> polars batched result DISAGREES: a batch engine cannot "
              "carry streaming state across batches.")

    # --- throughput on the full stream ---
    def time_stream(consume):
        t0 = time.perf_counter()
        consume()
        return (time.perf_counter() - t0) * 1e3

    jit = make_jit()

    def run_jit():
        for b in realtime_batches(N, batch):
            jit.tick(b)

    def run_pure():
        _ = pure_stream(realtime_batches(N, batch))

    def run_pol():
        _ = polars_stream(realtime_batches(N, batch))

    jit_ms = time_stream(run_jit)
    pure_ms = time_stream(run_pure)
    pol_ms = time_stream(run_pol) if polars_stream else None

    def rate(ms):
        return f"{N / ms / 1e3:>10.1f} M/s" if ms else "        -   "
    print(f"\n  {'impl':<16}{'total ms':>12}{'throughput':>16}{'vs pure':>10}")
    print("  " + "-" * 52)
    for nm, ms in (("pure python", pure_ms), ("llvm_builder", jit_ms),
                   ("polars/batch", pol_ms)):
        sp = f"{pure_ms/ms:>7.1f}x" if ms else "     -  "
        print(f"  {nm:<16}{(f'{ms:>10.1f}' if ms else '     -'):>12}"
              f"{rate(ms):>16}{sp:>10}")
