#!/usr/bin/env python3
"""Benchmark: llvm_builder framework JIT vs numba @njit, over the 6 batch apps.

Each app's exact math is implemented two ways -- the framework kernel (reused
from llvm_builder.apps.*), and a numba @njit kernel written to match it. For
every input size we time the compute-only hot loop (build/compile excluded, best
of several reps) and report M samples/s and the numba/framework ratio.

Framework and numba each link their own libLLVM and crash if imported into the
same process, so every measurement runs in its own worker subprocess. Workers
regenerate the identical input from SEED and print a checksum the driver uses to
confirm the two implementations agree before reporting throughput.

Usage:  bench_numba.py                         # driver
        bench_numba.py --worker IMPL KERNEL N   # one measurement in a subprocess
"""
import functools
import math
import subprocess
import sys
import time

import numpy as np

print = functools.partial(print, flush=True)

SEED = 1234
CHUNK = 1024
KERNELS = ["gelu", "ema", "drawdown", "biquad", "fir", "rollz"]
KERNEL_LABEL = {
    "gelu": "GELU (stateless elementwise, tanh)",
    "ema": "EMA (1st-order recurrence)",
    "drawdown": "Drawdown (prefix-max scan)",
    "biquad": "Biquad IIR (2nd-order, 4 states)",
    "fir": "FIR K=16 (sliding stencil)",
    "rollz": "Rolling z-score W=64 (window reduction)",
}
SIZES = [100_000, 1_000_000, 10_000_000, 100_000_000, 300_000_000]

ALPHA = 0.3              # ema
C = 0.7978845608028654   # gelu sqrt(2/pi)
KC = 0.044715            # gelu
W = 64                   # rollz window
FIR_K = 16               # fir taps


def make_input(N):
    a = np.zeros(N + CHUNK + 8, dtype=np.float64)
    a[:N] = np.random.default_rng(SEED).standard_normal(N)
    return a


def reps_for(N):
    if N <= 1_000_000:
        return 5
    if N <= 10_000_000:
        return 4
    if N <= 100_000_000:
        return 3
    return 2


def best_ms(fn, reps):
    best = math.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, (time.perf_counter() - t0) * 1e3)
    return best


def checksum(kernel, out, N):
    """A stable reduction over the defined region (skip warm-up windows)."""
    lo = {"fir": FIR_K - 1, "rollz": W - 1}.get(kernel, 0)
    return float(np.sum(out[lo:N]))


# ======================================================================
# framework worker -- reuse the shipped app kernels unchanged
# ======================================================================
def fw_worker(kernel, N):
    a = make_input(N)
    if kernel == "gelu":
        from llvm_builder.apps.gelu_demo import GeluJit as J
    elif kernel == "ema":
        from llvm_builder.apps.ema_demo import EmaJit as J
    elif kernel == "drawdown":
        from llvm_builder.apps.drawdown_demo import DrawdownJit as J
    elif kernel == "biquad":
        from llvm_builder.apps.biquad_demo import BiquadJit as J
    elif kernel == "fir":
        from llvm_builder.apps.fir_demo import FirJit as J
    elif kernel == "rollz":
        from llvm_builder.apps.rolling_z_demo import RollZJit as J
    jit = J(N, a)                 # BUILD: excluded from timing
    jit.run()                     # warm
    ms = best_ms(jit.run, reps_for(N))
    out = np.asarray(jit.result())
    return ms, checksum(kernel, out, N)


# ======================================================================
# numba worker -- @njit kernels matching each app's math
# ======================================================================
def nb_worker(kernel, N):
    from numba import njit
    a = make_input(N)
    out = np.zeros_like(a)

    @njit(cache=False, fastmath=False)
    def gelu(a, out, N):
        for t in range(N):
            x = a[t]
            out[t] = 0.5 * x * (1.0 + math.tanh(C * (x + KC * x * x * x)))

    @njit(cache=False, fastmath=False)
    def ema(a, out, N, alpha):
        om = 1.0 - alpha
        s = a[0]
        out[0] = s
        for t in range(1, N):
            s = alpha * a[t] + om * s
            out[t] = s

    @njit(cache=False, fastmath=False)
    def drawdown(a, out, N):
        hw = 0.0
        for t in range(N):
            aa = abs(a[t])
            if aa > hw:
                hw = aa
            out[t] = (hw - aa) / hw

    @njit(cache=False, fastmath=False)
    def biquad(a, out, N, b0, b1, b2, a1, a2):
        x1 = x2 = y1 = y2 = 0.0
        for t in range(N):
            x = a[t]
            y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            out[t] = y
            x2 = x1
            x1 = x
            y2 = y1
            y1 = y

    @njit(cache=False, fastmath=False)
    def fir(a, out, N, h):
        K = h.shape[0]
        for t in range(N):
            acc = 0.0
            for k in range(K):
                idx = t - k
                if idx < 0:
                    idx = 0
                acc += h[k] * a[idx]
            out[t] = acc

    @njit(cache=False, fastmath=False)
    def rollz(a, out, N, Wv):
        rsum = 0.0
        rsq = 0.0
        for t in range(N):
            x = a[t]
            rsum += x
            rsq += x * x
            if t >= Wv:
                rem = a[t - Wv]
                rsum -= rem
                rsq -= rem * rem
            mean = rsum / Wv
            var = rsq / Wv - mean * mean
            out[t] = (x - mean) / math.sqrt(var)

    if kernel == "gelu":
        fn = lambda: gelu(a, out, N)
    elif kernel == "ema":
        fn = lambda: ema(a, out, N, ALPHA)
    elif kernel == "drawdown":
        fn = lambda: drawdown(a, out, N)
    elif kernel == "biquad":
        import scipy.signal as ss
        B, A = ss.butter(2, 0.1)
        b0, b1, b2 = float(B[0]), float(B[1]), float(B[2])
        a1, a2 = float(A[1]), float(A[2])
        fn = lambda: biquad(a, out, N, b0, b1, b2, a1, a2)
    elif kernel == "fir":
        _h = np.hanning(FIR_K)
        h = (_h / _h.sum())
        fn = lambda: fir(a, out, N, h)
    elif kernel == "rollz":
        fn = lambda: rollz(a, out, N, W)

    fn()                          # COMPILE + warm: excluded from timing
    ms = best_ms(fn, reps_for(N))
    return ms, checksum(kernel, out, N)


# ======================================================================
# driver
# ======================================================================
def run_worker(impl, kernel, N):
    p = subprocess.run(
        [sys.executable, "-u", __file__, "--worker", impl, kernel, str(N)],
        capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            _, ms, chk = line.split()
            return float(ms), float(chk)
    tail = (p.stderr.strip().splitlines() or ["<no stderr>"])[-4:]
    print(f"    {impl}/{kernel} N={N}: worker FAILED (rc={p.returncode})")
    for ln in tail:
        print(f"      {ln}")
    return None


def main():
    print(f"\n{'#' * 78}")
    print("llvm_builder framework JIT  vs  numba @njit   (compute-only, "
          "best-of-N reps)")
    print("build/compile time excluded; each measurement in its own process")
    print(f"{'#' * 78}")

    for kernel in KERNELS:
        print(f"\n{'=' * 78}\n{KERNEL_LABEL[kernel]}\n{'=' * 78}")
        hdr = (f"{'N':>13}{'fw ms':>11}{'numba ms':>11}"
               f"{'fw M/s':>11}{'nb M/s':>11}{'numba/fw':>11}{'agree':>8}")
        print(hdr)
        print("-" * len(hdr))
        for N in SIZES:
            fw = run_worker("fw", kernel, N)
            nb = run_worker("nb", kernel, N)
            if fw is None or nb is None:
                continue
            fw_ms, fw_chk = fw
            nb_ms, nb_chk = nb
            denom = max(abs(fw_chk), 1.0)
            agree = abs(fw_chk - nb_chk) / denom <= 1e-9
            fw_rate = N / (fw_ms / 1e3) / 1e6
            nb_rate = N / (nb_ms / 1e3) / 1e6
            ratio = nb_ms / fw_ms
            print(f"{N:>13,}{fw_ms:>11.2f}{nb_ms:>11.2f}"
                  f"{fw_rate:>11.1f}{nb_rate:>11.1f}{ratio:>10.2f}x"
                  f"{'  ok' if agree else ' BAD':>8}")
    print("\nratio > 1  => framework faster ; ratio < 1 => numba faster\n")
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "--worker":
        impl, kernel, N = sys.argv[2], sys.argv[3], int(sys.argv[4])
        ms, chk = (fw_worker if impl == "fw" else nb_worker)(kernel, N)
        print(f"RESULT {ms!r} {chk!r}")
    else:
        sys.exit(main())
