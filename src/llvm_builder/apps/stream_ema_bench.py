#!/usr/bin/env python3
"""Large-scale streaming EMA benchmark: framework vs pure-python vs numba.

Online EMA smoother  s[t] = alpha*x[t] + (1-alpha)*s[t-1],  s[-1] = 0,
run over a 10GB+ Gaussian stream that is generated on the fly in B-wide
micro-batches (never materialised whole -- the box only has ~15GB RAM).

Four implementations, each in its most-optimised form:

  * framework   -- a B-wide JIT kernel carrying BOTH the EMA state `s` and an
                   output-sum accumulator `acc` in its context. The reduction
                   lives inside the JIT (read back once via get_float64), so
                   there is zero per-tick numpy work. Runs the FULL stream.
  * pure eager  -- textbook Python loop that MATERIALISES the whole output list
                   then reduces. Cannot scale (a full 10GB output list needs
                   ~40GB), so it is measured on a capped prefix and its O(N)
                   time extrapolated to the full stream.
  * pure lazy   -- a generator pipeline (batch-flatten -> EMA generator -> fold),
                   O(1) memory. Same per-sample Python cost, so also capped +
                   extrapolated, but it WOULD run the full stream in O(1) memory.
  * numba       -- an @njit per-batch kernel (no fastmath, to keep the reduction
                   bit-consistent with the others). Runs the FULL stream.

Why subprocesses:  the framework links its own libLLVM and numba links its own
(llvmlite). Both in one process crash. So each implementation runs in its own
worker process; they never share an address space. Consistency is preserved
because every worker regenerates the identical stream from SEED.

Every version reduces to (sum-of-outputs, final s, count). The driver checks
all four agree on a fixed prefix before reporting throughput.

Usage:  stream_ema_bench.py [GB]                 # driver, default 10 GB
        stream_ema_bench.py --worker IMPL N      # one impl in its own process
"""
import functools
import subprocess
import sys
import time

print = functools.partial(print, flush=True)

SEED = 1234
B = 1024                            # micro-batch width (matches stream_util)
ALPHA = 0.2
BYTES_PER = 8                       # float64
PURE_CAP = 20_000_000              # pure-Python prefix (then extrapolate)
NC = (5_000_000 // B) * B          # consistency prefix (multiple of B)


def realtime_batches(N, batch=B, seed=SEED):
    """Yield Gaussian micro-batches -- a live feed of N samples, on the fly.

    Kept local (not imported from stream_util) so the numba / pure workers
    never import the framework, whose import loads a second libLLVM.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    n = 0
    while n < N:
        k = min(batch, N - n)
        yield rng.standard_normal(k).astype(np.float64)
        n += k


# ==========================================================================
# workers -- each runs in its own process; heavy deps imported lazily inside
# ==========================================================================
def w_framework(N):
    import numpy as np
    import llvm_builder_cffi as llvm

    # A B-wide streaming EMA kernel that ALSO carries an output-sum accumulator
    # `acc`, so the reduction lives inside the JIT. Built inline (no
    # `StreamingJit` base class): the input/output are B-sized numpy windows,
    # `idx` is reset to 0 each tick, and (s, acc) persist across ticks.
    width = B
    win = np.zeros(width, dtype=np.float64)       # input window (kept alive)
    out_win = np.zeros(width, dtype=np.float64)   # output window (kept alive)

    f64 = llvm.DType.f64("")
    arr_ft = f64.array("", width)
    ctx_ft = llvm.DType.mk_struct("sctx", [
        arr_ft.ref("a"), arr_ft.ref("out"), llvm.DType.i32("idx"),
        llvm.DType.f64("s"), llvm.DType.f64("alpha"), llvm.DType.f64("acc"),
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
            s = ctx["s"].load()                   # load carries once
            alpha = ctx["alpha"].load()
            acc = ctx["acc"].load()
            om = llvm.Value.from_float64(1.0) - alpha
            for j in range(width):
                x = a[llvm.Value.from_int32(j)].load()
                s = alpha * x + om * s
                out[llvm.Value.from_int32(j)].store(s)
                acc = acc + s
            ctx["s"].store(s)                     # store carries back once
            ctx["acc"].store(acc)
            llvm.FunctionContext.do_return(0)
        assert mod.is_init()
    pkg = llvm.Package()
    pkg.add(cursor)
    jit.add_package(pkg)

    ns = jit.get_global_namespace()
    ctx_obj = llvm.RuntimeObject.from_type(ns.struct_info("sctx"))
    ctx_obj.allocate()
    a_obj = llvm.RuntimeObject.from_numpy(arr_ft, win)      # keep alive
    o_obj = llvm.RuntimeObject.from_numpy(arr_ft, out_win)  # keep alive
    ctx_obj.set_object("a", a_obj)
    ctx_obj.set_object("out", o_obj)
    ctx_obj.set_float64("alpha", ALPHA)
    ctx_obj.set_float64("s", 0.0)
    ctx_obj.set_float64("acc", 0.0)
    ctx_obj.freeze()
    cb = ns.event_fn_info("tick_fn").bind(ctx_obj)          # build excluded from timing

    n = 0
    t0 = time.perf_counter()
    for b in realtime_batches(N):
        k = b.shape[0]
        win[:k] = b
        ctx_obj.set_int32("idx", 0)
        cb.on_event()
        n += k
    ms = (time.perf_counter() - t0) * 1e3
    return ctx_obj.get_float64("acc"), ctx_obj.get_float64("s"), n, ms


def w_numba(N):
    import numpy as np
    from numba import njit

    @njit(cache=True, fastmath=False)
    def ema_batch(b, s, om, alpha):
        acc = 0.0
        for i in range(b.shape[0]):
            s = alpha * b[i] + om * s
            acc += s
        return acc, s

    ema_batch(np.zeros(B), 0.0, 1.0 - ALPHA, ALPHA)   # warm up: compile now
    s = 0.0
    om = 1.0 - ALPHA
    acc = 0.0
    n = 0
    t0 = time.perf_counter()
    for b in realtime_batches(N):
        a, s = ema_batch(b, s, om, ALPHA)
        acc += a
        n += b.shape[0]
    ms = (time.perf_counter() - t0) * 1e3
    return acc, s, n, ms


def w_pure_eager(N):
    out = []
    push = out.append
    s = 0.0
    om = 1.0 - ALPHA
    t0 = time.perf_counter()
    for b in realtime_batches(N):
        for x in b.tolist():           # tolist() once/batch: fastest py iteration
            s = ALPHA * x + om * s
            push(s)
    acc = sum(out)
    ms = (time.perf_counter() - t0) * 1e3
    return acc, s, len(out), ms


def _ema_gen(samples, alpha):
    s = 0.0
    om = 1.0 - alpha
    for x in samples:
        s = alpha * x + om * s
        yield s


def w_pure_lazy(N):
    t0 = time.perf_counter()
    samples = (x for b in realtime_batches(N) for x in b.tolist())
    acc = 0.0
    s = 0.0
    n = 0
    for s in _ema_gen(samples, ALPHA):
        acc += s
        n += 1
    ms = (time.perf_counter() - t0) * 1e3
    return acc, s, n, ms


def w_gen(N):
    n = 0
    t0 = time.perf_counter()
    for b in realtime_batches(N):
        n += b.shape[0]
    ms = (time.perf_counter() - t0) * 1e3
    return 0.0, 0.0, n, ms


WORKERS = {
    "framework": w_framework, "numba": w_numba, "pure_eager": w_pure_eager,
    "pure_lazy": w_pure_lazy, "gen": w_gen,
}


# ==========================================================================
# driver
# ==========================================================================
def run_worker(impl, N):
    """Spawn one worker process; return (acc, s, n, ms) or None on failure."""
    p = subprocess.run(
        [sys.executable, "-u", __file__, "--worker", impl, str(N)],
        capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            _, acc, s, n, ms = line.split()
            return float(acc), float(s), int(n), float(ms)
    print(f"    {impl}: worker FAILED (rc={p.returncode})")
    tail = (p.stderr.strip().splitlines() or ["<no stderr>"])[-3:]
    for ln in tail:
        print(f"      {ln}")
    return None


def check_consistency():
    print(f"  consistency check on a {NC:,}-sample prefix (all four agree?):")
    res = {impl: run_worker(impl, NC)
           for impl in ("pure_lazy", "pure_eager", "framework", "numba")}
    if any(v is None for v in res.values()):
        return False
    ref_acc, ref_s, ref_n, _ = res["pure_lazy"]     # reference
    ok = True
    for impl in ("pure_lazy", "pure_eager", "framework", "numba"):
        acc, s, n, _ = res[impl]
        d_acc = abs(acc - ref_acc) / max(abs(ref_acc), 1.0)
        d_s = abs(s - ref_s)
        good = (n == ref_n) and d_acc <= 1e-6 and d_s <= 1e-9
        ok = ok and good
        print(f"    {impl:<12} sum={acc:+.6e}  final_s={s:+.9f}  n={n:,}"
              f"   d_sum={d_acc:.1e} d_s={d_s:.1e}  {'ok' if good else 'MISMATCH'}")
    print(f"  --> {'all versions agree' if ok else 'DISAGREEMENT (see above)'}\n")
    return ok


def main():
    gb = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    N = (int(gb * (1 << 30) / BYTES_PER) // B) * B      # exact multiple of B
    gb_actual = N * BYTES_PER / (1 << 30)
    pure_cap = min(PURE_CAP, N)

    print(f"\n{'=' * 74}")
    print(f"Streaming EMA benchmark  s[t] = {ALPHA}*x[t] + {round(1 - ALPHA, 2)}*s[t-1]")
    print(f"{'=' * 74}")
    print(f"  stream: {N:,} float64 samples = {gb_actual:.2f} GB, "
          f"micro-batch = {B} (generated on the fly)")
    print(f"  each impl runs in its own process (framework/numba LLVMs can't "
          f"share one)")
    print(f"  pure-python capped at {pure_cap:,} samples then extrapolated "
          f"(EMA is exactly O(N))\n")

    if not check_consistency():
        print("  refusing to report throughput: versions disagree or a worker died.")
        return 1

    print("  throughput (full stream, each in a fresh process):")
    gen = run_worker("gen", N)
    fw = run_worker("framework", N)
    nb = run_worker("numba", N)
    pe = run_worker("pure_eager", pure_cap)
    pl = run_worker("pure_lazy", pure_cap)
    if any(v is None for v in (gen, fw, nb, pe, pl)):
        print("  a throughput worker died; see above.")
        return 1

    scale = N / pure_cap
    pe_full = pe[3] * scale
    pl_full = pl[3] * scale
    base = pl_full                                       # slowest -> baseline

    def rate(ms):
        return N / (ms / 1e3) / 1e6                      # M samples/s

    print(f"\n  {'impl':<16}{'full-stream ms':>16}{'M samp/s':>12}"
          f"{'vs pure-lazy':>14}")
    print("  " + "-" * 60)
    rows = [
        ("pure lazy", pl_full, True, "extrapolated"),
        ("pure eager", pe_full, True, "extrapolated, ~40GB list if full"),
        ("numba", nb[3], False, "full stream"),
        ("framework", fw[3], False, "full stream"),
        ("gen only (rng)", gen[3], False, "numpy baseline"),
    ]
    for name, ms, extrap, note in rows:
        sp = f"{base / ms:>8.1f}x" if ms else "     -  "
        tag = "*" if extrap else " "
        print(f"  {name:<16}{ms:>14.0f}{tag} {rate(ms):>11.1f}{sp:>14}   {note}")
    print(f"\n  * extrapolated from the {pure_cap:,}-sample prefix (linear in N).")
    print(f"  framework result: sum={fw[0]:+.6e} final_s={fw[1]:+.9f}")
    print(f"  numba     result: sum={nb[0]:+.6e} final_s={nb[1]:+.9f}")
    print(f"  generation of {gb_actual:.1f}GB alone took {gen[3] / 1e3:.1f}s; "
          f"subtract it to isolate numba/framework kernel cost.\n")
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--worker":
        impl, N = sys.argv[2], int(sys.argv[3])
        acc, s, n, ms = WORKERS[impl](N)
        print(f"RESULT {acc!r} {s!r} {n} {ms!r}")
    else:
        sys.exit(main())
