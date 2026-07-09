# 6. Streaming Kernels with `StreamingJit`

Batch kernels (Chapter 5) process one big array. But many real problems arrive
as a **live feed**: samples trickle in a few at a time, and you must emit a
result per sample *as it arrives*, keeping running state forever. That's what
`StreamingJit` is for.

```python
from llvm_builder.stream_util import (
    StreamingJit, realtime_batches, run_stream_bench, B,
)
```

## How it differs from batch

The kernel body is **identical** to a batch kernel — same `emit`, same carry
pattern. Only the driver changes:

| | Batch (`ChunkedJit`) | Streaming (`StreamingJit`) |
|---|---|---|
| Input | one big array, wrapped once | a small fixed window (`B=1024`), **refilled** each tick |
| Firing | `ceil(N/CHUNK)` fires over the whole array | **one** fire per incoming micro-batch |
| `idx` | advances across the array | reset to `0` every tick (window always starts at 0) |
| State (carries) | persists across chunks | persists across **ticks**, forever |
| Output | full array read at the end | a window read after each tick |

The mental model: a single 1024-wide kernel sits waiting. Each tick you copy the
incoming batch into its input window, fire once, and read its output window. The
running state (EMA value, variance accumulators, …) lives in the context and
survives across every tick.

## The contract

Subclass `StreamingJit` and override:

| Method | Purpose |
|--------|---------|
| `emit(self, ctx, out, a, chunk)` | **Required.** The per-element body — same as batch, but you get the input window `a` and output window `out` directly. |
| `extra_fields(self)` | Carried-state and constant scalar fields (list of `DType`). |
| `configure(self, ctx)` | Set constant params **and initial carries** before freeze. |

Provided for you:

| Method | What it does |
|--------|--------------|
| `__init__(self)` | Builds the `B`-wide kernel and its input/output windows. |
| `tick(self, batch)` | Copies `batch` into the window, fires once, returns a view of that tick's outputs. |

Note there's **no `idx` advance** in a streaming `emit` — the window always
starts at 0, and `tick` resets `idx` for you. You just process indices `0..chunk`.

## A complete example: online EMA over a live feed

```python
ALPHA = 0.2

class EmaStream(StreamingJit):
    def extra_fields(self):
        return [llvm.DType.f64("s"), llvm.DType.f64("alpha")]

    def configure(self, ctx):
        ctx.set_float64("alpha", ALPHA)
        ctx.set_float64("s", 0.0)          # initial state; persists across ticks

    def emit(self, ctx, out, a, chunk):
        s = ctx["s"].load()                # load carry once
        alpha = ctx["alpha"].load()
        om = llvm.Value.from_float64(1.0) - alpha
        for j in range(chunk):
            x = a[llvm.Value.from_int32(j)].load()
            s = alpha * x + om * s
            out[llvm.Value.from_int32(j)].store(s)
        ctx["s"].store(s)                  # store carry back once
```

Driving it over a feed:

```python
stream = EmaStream()
for batch in realtime_batches(N=1_000_000):   # yields numpy micro-batches
    smoothed = stream.tick(batch)             # process this batch, get outputs
    # ... use `smoothed` (a view of len(batch) results) ...
```

`realtime_batches(N, batch=B)` is a helper that simulates a live feed by yielding
Gaussian micro-batches until `N` samples have been delivered.

## Why streaming state matters (and where batch engines fail)

This is the headline finding the streaming demos demonstrate. A batch engine like
polars has **no concept of state carried across independent batches**. If you feed
it one micro-batch at a time, its `ewm_mean` (or rolling variance, …) restarts
from scratch at every batch boundary — so the result is **wrong at every seam**.

`StreamingJit` carries the true state across ticks, so its output is identical to
the textbook one-sample-at-a-time algorithm — but at native speed. The
`run_stream_bench` harness makes this explicit:

```python
run_stream_bench(
    "Online EMA smoother",
    "s[t] = 0.2*x[t] + 0.8*s[t-1]",
    lambda: EmaStream(),
    ema_pure_stream,        # correct per-sample reference
    ema_polars_stream,      # batch engine restarted per batch -> disagrees
    note="polars ewm restarts per batch; it cannot carry the EMA state.",
)
```

It checks correctness on a short prefix (reporting that polars **disagrees** —
that's the point, not a bug), then benchmarks throughput on the full stream.

## The three streaming demos

| Demo | Computes | Carried state |
|------|----------|---------------|
| `stream_ema_demo` | Online EMA smoother | one value `s` |
| `stream_welford_demo` | Online (expanding) variance via Welford's algorithm | count, mean, M2 |
| `stream_anomaly_demo` | Real-time anomaly z-score | running mean & variance |

`stream_welford_demo` is worth studying if you need numerically-stable running
statistics — it carries several accumulators and shows that the same carry
pattern scales to richer state.

## Batch or streaming — which do I want?

- **Batch (`ChunkedJit`)** — you have all the data up front (a file, a column, a
  captured signal) and want maximum throughput over it.
- **Streaming (`StreamingJit`)** — data arrives continuously and you must emit
  results with low latency while maintaining state indefinitely.

The kernel math is the same in both; pick the driver that matches how your data
arrives.

---

Previous: [← 5. Batch Kernels](05-batch-kernels.md) · Next: **[7. Advanced Features →](07-advanced-features.md)**
