# 5. Batch Kernels with `ChunkedJit`

This is where the framework becomes genuinely productive. `ChunkedJit` captures
all the build/run boilerplate from Chapter 3 so that, to write a fast kernel over
a giant array, **you only fill in the per-element math.**

```python
from llvm_builder.bench_util import ChunkedJit, gaussian_padded, run_sweep
```

## The idea: a fixed-width kernel, fired many times

Recall the golden rule: there are no runtime loops, so you can't unroll a million
steps. Instead `ChunkedJit`:

1. builds a kernel that processes a fixed **CHUNK** of elements (1024 by
   default),
2. fires it `ceil(N / CHUNK)` times to cover the whole array,
3. **carries state** (a running average, filter history, …) in the context
   struct between fires, so the chunks stitch together seamlessly.

The input and output arrays are wrapped from NumPy (zero-copy), so the compiled
code reads and writes your arrays directly.

## The contract: what you override

Subclass `ChunkedJit` and provide some of these. Only `emit` is required.

| Method | Purpose | Default |
|--------|---------|---------|
| `emit(self, ctx, outs, base, chunk)` | **Required.** Emit the unrolled per-element body for one chunk. | — |
| `extra_fields(self)` | Extra scalar context fields beyond `a`/`out*`/`idx` — your carried state and constant params, as a list of `DType`. | `[]` |
| `n_outputs(self)` | How many output arrays (`out0`, `out1`, …). | `1` |
| `configure(self, ctx)` | Set constant parameters on the context **before** freeze. | no-op |
| `seed(self)` | Reset per-run state on the (frozen) context before firing. | resets `idx` |
| `start_index(self)` | First index to process (use `1` if you seed element 0 on the host). | `0` |

And you get these for free:

| Method | What it does |
|--------|--------------|
| `__init__(self, N, a_np)` | Builds and compiles everything for an `N`-length input array `a_np`. |
| `run(self)` | Seeds state, then fires the kernel `ceil(N/CHUNK)` times. |
| `result(self, k=0)` | Returns output array `k` as a NumPy array of length `N`. |

### Understanding `emit`

```python
def emit(self, ctx, outs, base, chunk):
    ...
```

- `ctx` — the context `Value` (Chapter 4). Read inputs with `ctx["a"]`, read
  your carried scalars with `ctx["s"].load()`, write them back with
  `ctx["s"].store(...)`.
- `outs` — the list of output-array `Value`s. Usually you use `outs[0]`.
- `base` — a **runtime** `Value` (int32): the index where this chunk starts.
  This is read from `ctx["idx"]` for you.
- `chunk` — a **Python int**: how many elements to emit (the CHUNK width). You
  loop `for j in range(chunk)` at build time.

Two responsibilities in every `emit`:

1. For each `j` in `range(chunk)`, compute element `base + j` and store it.
2. **Advance the index**: `ctx["idx"].store(base + llvm.Value.from_int32(chunk))`
   so the next fire starts where this one ended.

The index arithmetic pattern you'll use constantly:

```python
ij = base + llvm.Value.from_int32(j)   # runtime index of element j in this chunk
x = ctx["a"][ij].load()                # read input at that index
outs[0][ij].store(result)              # write output at that index
```

## Five patterns, five real demos

The framework ships one demo per computational "shape." Study these — your own
kernel is almost certainly a variation of one.

### Pattern 1 — Element-wise map (no state): `gelu_demo`

The simplest shape: `y[t] = f(x[t])`, each output depends only on its own input.
No carried state, no `extra_fields`.

```python
class GeluJit(ChunkedJit):
    def emit(self, ctx, outs, base, chunk):
        out, a = outs[0], ctx["a"]
        c    = llvm.Value.from_float64(0.7978845608028654)  # sqrt(2/pi)
        k    = llvm.Value.from_float64(0.044715)
        half = llvm.Value.from_float64(0.5)
        one  = llvm.Value.from_float64(1.0)
        for j in range(chunk):
            ij = base + llvm.Value.from_int32(j)
            x = a[ij].load()
            x3 = x * x * x
            g = half * x * (one + (c * (x + k * x3)).tanh())
            out[ij].store(g)
        ctx["idx"].store(base + llvm.Value.from_int32(chunk))   # advance
```

Notice how the transcendental `tanh` is just a method on the value, and constants
are hoisted out of the loop so they're built once.

### Pattern 2 — First-order recurrence (one carry): `ema_demo`

Now each output depends on the **previous** output: `s[t] = α·x[t] + (1−α)·s[t−1]`.
The running value `s` is carried between chunks via an `extra_field`.

```python
ALPHA = 0.3

class EmaJit(ChunkedJit):
    def extra_fields(self):
        return [llvm.DType.f64("s"), llvm.DType.f64("alpha")]  # carry + constant

    def start_index(self):
        return 1                       # element 0 is seeded on the host

    def configure(self, ctx):          # runs once, before freeze
        ctx.set_float64("alpha", ALPHA)
        self._outs[0].set_float64_at(0, self.a0)   # y[0] = x[0]

    def seed(self):                    # runs before each full run()
        self._ctx.set_int32("idx", 1)
        self._ctx.set_float64("s", self.a0)

    def emit(self, ctx, outs, base, chunk):
        out, a = outs[0], ctx["a"]
        s = ctx["s"].load()                     # load the carry ONCE
        alpha = ctx["alpha"].load()
        one_minus = llvm.Value.from_float64(1.0) - alpha
        for j in range(chunk):
            ij = base + llvm.Value.from_int32(j)
            s = alpha * a[ij].load() + one_minus * s   # thread s through in SSA
            out[ij].store(s)
        ctx["s"].store(s)                       # store the carry back ONCE
        ctx["idx"].store(base + llvm.Value.from_int32(chunk))
```

> ### 🔑 The carry pattern
>
> Load each carried value **once** at the top of `emit`, thread it through the
> `chunk` steps as an ordinary Python variable (`s = ... s ...`), and store it
> **once** at the bottom. Inside one fire, don't repeatedly load/store the carry
> — just chain the values. This is the single most important idiom for stateful
> kernels.

`self.a0` (the first input value) and `self._ctx` / `self._outs` are provided by
the base class for exactly this kind of seeding.

### Pattern 3 — Multi-state recurrence: `biquad_demo`

A 2nd-order IIR filter carries **four** values (`x[t-1]`, `x[t-2]`, `y[t-1]`,
`y[t-2]`). Same pattern as EMA, just more carries — one `extra_field` and one
load/store pair each:

```python
def extra_fields(self):
    return [llvm.DType.f64(n) for n in ("x1", "x2", "y1", "y2")]

def emit(self, ctx, outs, base, chunk):
    out, a = outs[0], ctx["a"]
    x1, x2 = ctx["x1"].load(), ctx["x2"].load()
    y1, y2 = ctx["y1"].load(), ctx["y2"].load()
    # ... constants cb0, cb1, ... hoisted here ...
    for j in range(chunk):
        ij = base + llvm.Value.from_int32(j)
        x = a[ij].load()
        y = cb0*x + cb1*x1 + cb2*x2 - ca1*y1 - ca2*y2
        out[ij].store(y)
        x2, x1 = x1, x                 # shift the history — plain Python tuples!
        y2, y1 = y1, y
    for name, val in (("x1", x1), ("x2", x2), ("y1", y1), ("y2", y2)):
        ctx[name].store(val)
    ctx["idx"].store(base + llvm.Value.from_int32(chunk))
```

The delightful part: shifting the filter history is just Python tuple unpacking
at build time. Each `y` becomes a distinct value in the compiled program.

### Pattern 4 — Sliding-window stencil: `fir_demo`

An FIR filter reads `K` **past** inputs for each output — no carry, but it looks
backward. Because inputs live in the shared array, you just index backward, and
clamp the index so you never read before element 0:

```python
K = 16
# h = list of K filter coefficients

def emit(self, ctx, outs, base, chunk):
    out, a = outs[0], ctx["a"]
    zero_i = llvm.Value.from_int32(0)
    for j in range(chunk):
        ij = base + llvm.Value.from_int32(j)
        acc = None
        for k in range(K):
            idx = (ij - llvm.Value.from_int32(k)).max(zero_i)   # clamp >= 0
            term = llvm.Value.from_float64(h[k]) * a[idx].load()
            acc = term if acc is None else acc + term
        out[ij].store(acc)
    ctx["idx"].store(base + llvm.Value.from_int32(chunk))
```

`.max(zero_i)` on an index value clamps it — a clean way to handle the boundary.

### Pattern 5 — Prefix scan: `drawdown_demo`

A running maximum (high-water mark) is a one-carry scan using `.max()`:

```python
def extra_fields(self):
    return [llvm.DType.f64("hw")]      # the running peak

def emit(self, ctx, outs, base, chunk):
    out, a = outs[0], ctx["a"]
    hw = ctx["hw"].load()
    for j in range(chunk):
        ij = base + llvm.Value.from_int32(j)
        aa = a[ij].load().abs()
        hw = hw.max(aa)                # running max, carried
        out[ij].store((hw - aa) / hw)
    ctx["hw"].store(hw)
    ctx["idx"].store(base + llvm.Value.from_int32(chunk))
```

## Running your kernel

Minimal usage:

```python
import numpy as np
data = np.random.standard_normal(1_000_000)
jit = EmaJit(len(data), data)          # build + compile
jit.run()                               # fire across all chunks
result = jit.result()                   # NumPy array of length N
```

### The `run_sweep` benchmark harness

Every demo ends with `run_sweep`, which sweeps a range of input sizes, checks
the JIT against a reference implementation, and prints a throughput table:

```python
run_sweep(
    "EMA -- exponential moving average",
    "s[t] = 0.3*A[t] + 0.7*s[t-1]",      # a formula string for the header
    lambda N, a: EmaJit(N, a),            # make_jit(N, a_np) -> ChunkedJit
    ema_pure,                             # pure_fn(list) -> reference sequence
    ema_polars,                           # polars_fn(np) -> reference array
    tol=1e-9,                             # agreement tolerance
)
```

Useful keyword options: `valid=lambda N: slice(K-1, N)` when the first few
outputs are undefined (windowed demos), `working_arrays=N` to size the RAM
budget, and the `*_reps` counts for timing. It automatically skips sizes that
would exceed your available RAM, and caps the (slow) pure-Python reference at a
few million elements.

## Correctness first

Each demo also ships a tiny `unittest` that checks the compiled kernel against
NumPy/polars/scipy on a small array:

```python
class TestEma(unittest.TestCase):
    def test_agree(self):
        N = 5000
        a = gaussian_padded(N, N)
        jit = EmaJit(N, a); jit.run()
        self.assertLess(np.max(np.abs(jit.result() - ema_polars(a[:N]))), 1e-9)
```

Always write one of these when you build a kernel — it's the fastest way to catch
an off-by-one in your indexing or a missed carry store.

---

Previous: [← 4. Core Concepts](04-core-concepts.md) · Next: **[6. Streaming Kernels →](06-streaming-kernels.md)**
