# llvm_builder Documentation

Welcome! This is the complete guide to **llvm_builder** — a way to write small,
number-crunching functions in plain Python and have them compiled to native
machine code that runs at C-like speed.

You do **not** need to know C or C++ to use this. If you can write a Python
loop, you can write an `llvm_builder` kernel. This documentation explains every
concept from scratch, in Python terms, and never assumes systems-programming
background.

## What is this, in one sentence?

You describe a calculation using Python objects (values, arrays, `+`, `*`,
`.max()`, `.tanh()`, …), and the framework turns that description into a fast
compiled function you can call over huge NumPy arrays — often **tens to hundreds
of times faster** than the same loop in pure Python.

## Read in this order

| # | Page | What you'll learn |
|---|------|-------------------|
| 1 | [Introduction](01-introduction.md) | What the framework is, when to use it, and the one big idea behind it |
| 2 | [Installation](02-installation.md) | Get everything installed and run your first demo in a few minutes |
| 3 | [Getting Started](03-getting-started.md) | Build, compile, and run your very first kernel step by step |
| 4 | [Core Concepts](04-core-concepts.md) | The vocabulary: DType, Value, Cursor, Executor, RuntimeObject, and the build→run lifecycle |
| 5 | [Batch Kernels](05-batch-kernels.md) | Process big arrays with the `ChunkedJit` helper — five real recipe patterns |
| 6 | [Streaming Kernels](06-streaming-kernels.md) | Real-time, one-batch-at-a-time processing with `StreamingJit` |
| 7 | [Advanced Features](07-advanced-features.md) | Conditionals, multiple functions, structs & matrices, and the PyTorch frontend |
| 8 | [API Reference](08-api-reference.md) | A compact lookup table of the classes and methods you'll actually use |
| 9 | [Troubleshooting](09-troubleshooting.md) | Common mistakes and the rules that keep kernels correct |

## The 30-second taste

```python
import numpy as np
import llvm_builder_cffi as llvm
from llvm_builder.bench_util import ChunkedJit

# An exponential moving average: s[t] = 0.3*x[t] + 0.7*s[t-1]
class EmaJit(ChunkedJit):
    def extra_fields(self):
        return [llvm.DType.f64("s")]        # one carried number: the running average

    def seed(self):
        self._ctx.set_int32("idx", 0)
        self._ctx.set_float64("s", 0.0)     # reset before each run

    def emit(self, ctx, outs, base, chunk):
        out = outs[0]
        a = ctx["a"]
        s = ctx["s"].load()
        for j in range(chunk):
            ij = base + llvm.Value.from_int32(j)
            s = llvm.Value.from_float64(0.3) * a[ij].load() + llvm.Value.from_float64(0.7) * s
            out[ij].store(s)
        ctx["s"].store(s)
        ctx["idx"].store(base + llvm.Value.from_int32(chunk))

data = np.random.standard_normal(1_000_000)
jit = EmaJit(len(data), data)
jit.run()
print(jit.result()[:5])
```

That's a compiled, native-speed EMA over a million samples. The rest of these
pages explain exactly what each line does and how to write your own.

---

Next: **[1. Introduction →](01-introduction.md)**
