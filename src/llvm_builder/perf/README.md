# `perf/` — framework vs Numba benchmarks

Benchmarks the `llvm_builder` framework JIT against equivalent
[Numba](https://numba.pydata.org/) `@njit` kernels, across the six batch demo
apps.

## What it does

`bench_numba.py` implements each app's math two ways:

- the **framework kernel**, reused unchanged from `llvm_builder.apps.*`
  (`GeluJit`, `EmaJit`, `DrawdownJit`, `BiquadJit`, `FirJit`, `RollZJit`);
- a **Numba `@njit` kernel** written to match it bit-for-bit.

For every input size it times the compute-only hot loop (best of several reps,
**build/compile time excluded**), verifies the two implementations agree via a
checksum, and prints `M samples/s` and the `numba/framework` ratio.

Each measurement runs in **its own subprocess**: the framework links its own
libLLVM and Numba links llvmlite's, and importing both into one process crashes.
Workers regenerate the identical input from `SEED`, so results stay consistent.

## Requirements

You need one environment that has **both** the `llvm_builder_cffi` wheel and
`numba` (plus `scipy` for the biquad coefficients). They only ever import in
separate subprocesses, so co-installing them is safe.

```bash
pip install numba scipy            # into the env that already has llvm_builder_cffi
```

## Running

```bash
export PYTHONPATH=src              # so the workers can import llvm_builder.apps
python src/llvm_builder/perf/bench_numba.py           # full sweep, all 6 kernels

# one measurement in isolation:
python src/llvm_builder/perf/bench_numba.py --worker fw ema 1000000
python src/llvm_builder/perf/bench_numba.py --worker nb ema 1000000
```

Sizes and rep counts are set near the top of the script (`SIZES`, `reps_for`).
The largest sizes (300 M) allocate ~5 GB per worker; on a small-RAM box run the
top sizes one worker at a time.

## Results (captured 2026-07-09, 12-core box, single-threaded, `fastmath=False`)

Ratio = `numba_ms / framework_ms`; **`<1` means Numba is faster**. All outputs
matched bit-for-bit (checksums agree to 1e-9).

| Kernel (type) | 100 K | 1 M | 10 M | 100 M | 300 M |
|---|---|---|---|---|---|
| GELU (stateless elementwise) | 0.54× | 0.80× | 0.80× | 0.80× | 0.78× |
| EMA (1st-order recurrence) | 0.32× | 0.30× | 0.31× | 0.30× | 0.33× |
| Drawdown (prefix-max scan) | 0.59× | 0.55× | 0.55× | 0.65× | 0.53× |
| Biquad IIR (2nd-order, 4 states) | 0.28× | 0.28× | 0.27× | 0.27× | 0.28× |
| FIR K=16 (sliding stencil) | 0.19× | 0.15× | 0.16× | 0.13× | — |
| Rolling z-score W=64 | 0.63× | 0.60× | 0.43× | 0.62× | — |

Throughput at N = 100 M (M samples/s):

| Kernel | framework | numba | numba speedup |
|---|---|---|---|
| GELU | 52 | 65 | 1.25× |
| EMA | 206 | 676 | 3.3× |
| Drawdown | 448 | 692 | 1.5× |
| Biquad | 131 | 491 | 3.75× |
| FIR K=16 | 21 | 154 | 7.4× |
| Rolling-z | 115 | 187 | 1.6× |

**Takeaway.** On single-threaded CPU batch compute, Numba was faster on every
kernel at every size (~1.25× to ~7×), mainly because the framework has no runtime
loop — it fires a 1024-wide kernel `ceil(N/1024)` times through a Python-bound
`on_event()`, and hands LLVM a fully-unrolled straight-line block that vectorizes
less well than Numba's natural loop. The framework's differentiators are
elsewhere: serializable compiled models ("remote JIT"), the streaming/stateful
harness, and the PyTorch-lowering frontend.
