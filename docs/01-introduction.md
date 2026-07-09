# 1. Introduction

## What problem does this solve?

Python is wonderful, but its `for` loops are slow. When you loop over a few
million numbers doing arithmetic one element at a time, Python spends most of its
time on bookkeeping (checking types, boxing numbers, walking the interpreter)
rather than on the actual math.

The usual escape hatches are:

- **NumPy / polars** — very fast, but only if your calculation fits their
  built-in "whole array at once" operations. As soon as each result depends on
  the *previous* result (a running average, a filter, a cumulative peak), those
  vectorised libraries either can't express it or fall back to a slow path.
- **Writing C/C++** — fast, but now you need a compiler toolchain, a build
  system, and a language you may not know.

**llvm_builder gives you a third option:** you write the calculation in Python,
using ordinary-looking Python objects and operators, and the framework compiles
it — at runtime, in memory — into a native machine-code function. You get C-like
speed while staying entirely in Python.

The name comes from **LLVM**, the industrial compiler technology that does the
heavy lifting under the hood. You never touch LLVM directly; the framework wraps
it behind a friendly Python API.

## A few words you'll see a lot

Don't worry, these are simpler than they sound:

- **JIT** ("Just-In-Time compilation") — compiling code *while your program is
  running*, instead of ahead of time. When we say "the JIT," we mean the
  compiled version of your kernel.
- **Kernel** — the small function you write that does the actual math on each
  element. Think of it as "the body of the loop."
- **IR** ("Intermediate Representation") — the low-level description of your
  calculation that the framework builds up as you call its methods. You are, in
  effect, *describing* a program, and the framework compiles that description.
  You rarely need to think about IR directly.
- **Native code** — real CPU instructions, the same kind a C compiler produces.
  This is what makes it fast.

## The one big idea: you describe, then you run

This is the single most important thing to understand, and everything else
follows from it.

When you write a normal Python function, calling it *executes* it immediately.
With `llvm_builder`, it works in **two separate phases**:

### Phase 1 — Build (you describe the calculation)

You write Python code that looks like math:

```python
s = alpha * a[ij].load() + one_minus * s
out[ij].store(s)
```

But this code does **not** compute anything yet. Instead, each operation
*records a step* into the program being built. `alpha * a[ij].load()` doesn't
multiply two numbers — it records "multiply these two values." You are drawing a
blueprint, not pouring concrete.

### Phase 2 — Run (the compiled function executes)

Once the blueprint is complete, the framework compiles it to native code. Now
you feed in real NumPy arrays and *call* the compiled function. **This** is when
the actual multiplications and additions happen — at full CPU speed, with no
Python involved per element.

So a `for j in range(chunk)` loop in your build code is not a loop that runs a
million times at runtime. It's a loop that runs `chunk` times *while building*,
laying down `chunk` copies of the math steps back-to-back. This is called
**unrolling**, and it's a defining feature of the framework.

> ### 🔑 The framework has no runtime loop
>
> Every construct you write is flattened ("unrolled") into a straight sequence
> of steps at build time. There is no `while` or `for` inside the compiled
> function. This is why we process big arrays in fixed-size **chunks** (say 1024
> elements) and fire the compiled kernel `ceil(N / 1024)` times, carrying state
> between fires. The helper classes in [Batch Kernels](05-batch-kernels.md) and
> [Streaming Kernels](06-streaming-kernels.md) handle all of this bookkeeping
> for you — you just fill in the per-element math.

## When should I reach for this?

`llvm_builder` shines when **each output depends on earlier results** and the
data is large. Classic examples (all shipped as demos):

- Exponential moving averages and other running smoothers
- IIR/FIR filters (signal processing)
- Cumulative maximum / drawdown / prefix scans
- Rolling statistics (z-scores, variance) over long series
- Real-time streaming updates where state must carry across batches

If your calculation is a simple element-wise map (`y = f(x)` with no history),
NumPy or polars is probably already fast enough — though the framework handles
those too, and can fuse many operations into one pass.

## How the pieces fit together

There are two layers, and this documentation covers both:

1. **The native binding — `llvm_builder_cffi`** (imported as `llvm` throughout
   these docs). This is the compiler engine: `DType`, `Value`, `Cursor`,
   `Executor`, `RuntimeObject`, and the math functions. It's shipped as a
   prebuilt wheel, so **no C++ toolchain is needed** to install or use it.

2. **This Python library — `llvm_builder`.** A thin, pure-Python layer on top,
   with:
   - `ChunkedJit` — a ready-made harness for batch processing big arrays.
   - `StreamingJit` — a ready-made harness for real-time streaming.
   - A folder of runnable demo apps (`ema_demo`, `biquad_demo`, …).
   - The `llvm-builder` command-line tool to list and run those demos.

Most of the time you'll subclass `ChunkedJit` or `StreamingJit` and only write
the per-element math. The full low-level API is there when you need it (see
[Core Concepts](04-core-concepts.md) and [Advanced Features](07-advanced-features.md)).

---

Previous: [← Home](README.md) · Next: **[2. Installation →](02-installation.md)**
