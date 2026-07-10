# `perf/` — performance benchmarks

Two benchmarks for the `llvm_builder` framework JIT:

- **`bench_numba.py`** — framework batch kernels vs equivalent
  [Numba](https://numba.pydata.org/) `@njit` kernels (documented first, below).
- **`bench_hash_map.py`** — the JIT hash map's three operations
  (`insert`/`get`/`delete`), **unrolled vs early-exit**, swept across
  capacities. See the [hash-map section](#bench_hash_mappy--jit-hash-map-ops) at
  the bottom.

---

# `bench_numba.py` — framework vs Numba

Benchmarks the framework JIT against equivalent Numba `@njit` kernels, across
the six batch demo apps.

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

---

# `bench_hash_map.py` — JIT hash-map ops

Benchmarks the three compiled operations of the JIT hash map — `insert`, `get`,
`delete` — for **both** implementations, across a capacity sweep, doing each
operation on a large randomized workload (≥ 10M ops by default) that covers
every case: hits, misses, collisions / probe chains, updates, tombstone reuse,
full tables, and negative keys.

## The two implementations

| Version | Source | Probe | Per-op cost |
|---|---|---|---|
| **unrolled** | `apps.test_hash_map.HashMap` | fully unrolled, branchless — touches all CAP slots every op | **O(CAP)**, independent of load |
| **early-exit** | `apps.test_hash_map_early_exit.HashMapEarlyExit` | `get`/`delete` use short-circuit return (`do_return_if`) to stop at the first match/empty | **O(probe length)** ≈ O(1) for lookups |

The early-exit map applies to **lookups only** (`get`, `delete`). `insert` is
left as the inherited unrolled O(CAP) version: choosing an insertion slot needs
a state-carrying probe (first tombstone / chain-ending empty), and combining a
deep carried value with a per-slot `do_return_if` (which splits the function
into CAP basic blocks) makes the framework re-evaluate that carry across blocks,
i.e. **O(CAP²)**. That asymmetry — early exit helps reads, not inserts — is
itself a finding.

Every `(version, capacity)` cell runs in **its own subprocess**: the JIT symbol
table is process-global and every map defines `hm_get`/`hm_insert`/`hm_delete`,
so building several maps in one process collides (and can crash).

## Running

```bash
# full sweep (default caps 10,100,200,500,1000; N = 10,000,000 ops per op):
python src/llvm_builder/perf/bench_hash_map.py

# customise:
python src/llvm_builder/perf/bench_hash_map.py --caps 10,100,200,500,1000 --n 10000000 --load 0.7

# one cell in isolation (internal worker mode):
python src/llvm_builder/perf/bench_hash_map.py --worker early_exit 1000 10000000 0.7 20260710
```

> **Binding requirement.** The early-exit map needs `do_return_if`
> (the *short-circuit return* feature). Install the `llvm_builder_cffi` wheel
> that includes it — the older vendored wheel predates the feature.

## Results (captured 2026-07-10, N = 10,000,000 ops per op, load 0.7, Debug build)

Absolute ns/op are conservative — this is a **Debug** binding and a fixed
FFI/dispatch cost per call dominates at small CAP — but the unrolled-vs-early
comparison is apples-to-apples (identical Python path). Speedup = `unrolled /
early`; **> 1 means early-exit is faster**.

**GET** (ns/op):

| capacity | unrolled | early-exit | speedup |
|---:|---:|---:|:--:|
| 10   |  3506 | 3544 | 0.99× |
| 100  |  4401 | 3901 | 1.13× |
| 200  |  5452 | 3962 | 1.38× |
| 500  |  7726 | 4524 | 1.71× |
| 1000 | 12451 | 5446 | **2.29×** |

**DELETE** (ns/op):

| capacity | unrolled | early-exit | speedup |
|---:|---:|---:|:--:|
| 10   |  3590 | 3535 | 1.02× |
| 100  |  4686 | 3970 | 1.18× |
| 200  |  5540 | 3949 | 1.40× |
| 500  |  8658 | 4628 | 1.87× |
| 1000 | 14507 | 5600 | **2.59×** |

**INSERT** (ns/op) — early-exit inherits the unrolled path, so ~parity:

| capacity | unrolled | early-exit | speedup |
|---:|---:|---:|:--:|
| 10   |  5537 |  5463 | 1.01× |
| 100  |  5948 |  6220 | 0.96× |
| 200  |  6990 |  6894 | 1.01× |
| 500  | 10685 | 10474 | 1.02× |
| 1000 | 17821 | 18635 | 0.96× |

**Build time** (one-time JIT compile of all 3 functions, ms):

| capacity | unrolled | early-exit | ratio |
|---:|---:|---:|:--:|
| 10   |  205 |  143 | 0.7× |
| 100  |  199 |  184 | 0.9× |
| 200  |  479 |  355 | 0.7× |
| 500  | 2021 | 1459 | 0.7× |
| 1000 | 8495 | 5793 | 0.7× |

**Takeaway.** For **GET** and **DELETE** the early-exit speedup widens with
capacity — from ~1× at CAP=10 to **2.29× (get)** and **2.59× (delete)** at
CAP=1000 — because unrolled cost grows O(CAP) (it always scans all slots) while
early-exit stays flat at ~5 µs (probe length is load-bounded, not
capacity-bounded). **INSERT** is ~parity: it can't cheaply early-exit (see
above), so both are O(CAP). Build time is comparable — actually a bit lower for
early-exit, since its `get`/`delete` bodies emit less per slot than the unrolled
branchless probe. The crossover where early-exit starts winning is around
CAP≈100; below that the fixed per-call FFI cost hides the difference.
