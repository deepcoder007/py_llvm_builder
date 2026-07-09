#!/usr/bin/env python3
"""Shared harness for the llvm_builder compute demos.

Each demo provides three implementations of the same computation -- pure
Python, llvm_builder (a chunked JIT kernel), and polars -- and this module
runs them across a range of input sizes, checks they agree, and prints a
throughput table.

Design facts shared by every demo (learned the hard way in the EMA demo):

  * llvm_builder has NO runtime loop; every construct (incl. repeat_n) unrolls
    at IR-build time. So large arrays are processed by a fixed CHUNK-wide
    kernel fired ceil(N/CHUNK) times, carrying state through the context
    between fires.
  * RuntimeObject.from_numpy WRAPS the numpy buffer zero-copy: keep the numpy
    array AND the wrapper object alive for the model's lifetime.
  * Scalar set_*/set_*_at on a FROZEN context write the buffer and are seen by
    the next fire's entry-snapshot load -- that's how per-rep state is reset.
  * Within one fire, load each carry once, thread it through the CHUNK steps in
    SSA, and store it back once (the per-fn memory is sealed).

Each demo expands this whole build/run lifecycle INLINE (there is no shared
`ChunkedJit` base class): it declares its own ctx struct fields, builds the
CHUNK-wide kernel, and provides `run()` / `result()`. This module keeps only the
shared pieces the demos still call: the input generator `gaussian_padded`, the
size-sweep driver `run_sweep`, and the `CHUNK` / sizing constants.
"""

import gc
import math
import time

import numpy as np

SEED = 1234
CHUNK = 1024  # samples unrolled per kernel invocation (fixed across sizes)

# Input sizes swept, ~100 up toward "as big as RAM allows".
SWEEP_SIZES = [100, 1_000, 10_000, 100_000, 1_000_000,
               10_000_000, 100_000_000, 300_000_000, 625_000_000]
PURE_MAX_N = 3_000_000    # pure Python is too slow/heavy above this


def mem_available_bytes():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return 8 * 1024**3


# Working-set budget: leave headroom so we never swap (swap would time the
# disk, not the compute).
RAM_BUDGET = int(mem_available_bytes() * 0.75)


def gaussian_padded(N, T_pad, seed=SEED):
    """One float64 array of length T_pad: N Gaussian samples then zeros.

    Single allocation (no second padded copy) so the input costs exactly one
    array even at hundreds of millions of samples.
    """
    a = np.zeros(T_pad, dtype=np.float64)
    a[:N] = np.random.default_rng(seed).standard_normal(N)
    return a


def best_ms(fn, reps):
    best = math.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, (time.perf_counter() - t0) * 1e3)
    return best


def _fmt_ms(ms):
    return "     skip" if ms is None else f"{ms:>9.2f}"


def run_sweep(name, formula, make_jit, pure_fn, polars_fn, *,
              tol=1e-9, valid=None, working_arrays=2,
              pure_max_n=PURE_MAX_N, sizes=SWEEP_SIZES, jit_reps=5,
              polars_reps=5, pure_reps=2):
    """Sweep input sizes; verify agreement; print throughput.

    make_jit(N, a_np) -> jit (with .run()/.result()) ; pure_fn(list) -> seq ;
    polars_fn(np) -> np.
    `valid(N)` returns a slice of indices where all three are defined (windowed
    demos); default is the whole range.
    """
    print(f"\n{'=' * 78}\n{name}\n  {formula}\n{'=' * 78}")
    print(f"RAM budget {RAM_BUDGET/1e9:.1f} GB (avail), CHUNK={CHUNK}, "
          f"pure-python capped at N={pure_max_n:,}\n")
    hdr = (f"{'N':>13}{'data':>9}{'pure ms':>10}{'jit ms':>10}"
           f"{'polars ms':>11}{'jit/pure':>10}{'jit/polars':>12}{'ok':>5}")
    print(hdr)
    print("-" * len(hdr))

    for N in sizes:
        need = working_arrays * N * 8
        if need > RAM_BUDGET:
            print(f"{N:>13,}{N*8/1e9:>8.1f}G   -- skipped: needs "
                  f"~{need/1e9:.1f} GB working set > {RAM_BUDGET/1e9:.1f} GB --")
            continue

        # Generate already padded (random in [:N], zeros after) so the kernel
        # wraps it directly instead of making a second full-size copy.
        a_np = gaussian_padded(N, N + CHUNK + 8)
        sl = valid(N) if valid else slice(0, N)

        jit = make_jit(N, a_np)
        jit.run()
        ok = True
        if N <= 10_000_000:            # hold jit_out + polars ref only when small
            jit_out = np.asarray(jit.result())
            pol_ref = np.asarray(polars_fn(a_np[:N]))
            ok = float(np.max(np.abs(jit_out[sl] - pol_ref[sl]))) <= tol
            del jit_out, pol_ref

        jit_ms = best_ms(jit.run, jit_reps)
        del jit                        # free the JIT output before polars
        gc.collect()

        pol_ms = best_ms(lambda: polars_fn(a_np[:N]), polars_reps)
        if N <= pure_max_n:
            a_list = a_np[:N].tolist()
            pure_ms = best_ms(lambda: pure_fn(a_list), pure_reps)
            del a_list
        else:
            pure_ms = None

        sp_pure = f"{pure_ms/jit_ms:>8.1f}x" if pure_ms else "     -  "
        sp_pol = f"{pol_ms/jit_ms:>9.2f}x"
        print(f"{N:>13,}{N*8/1e9:>8.2f}G{_fmt_ms(pure_ms)}{jit_ms:>10.2f}"
              f"{pol_ms:>11.2f}{sp_pure:>10}{sp_pol:>12}"
              f"{'  ok' if ok else ' BAD':>5}")

        del a_np
        gc.collect()
