# 9. Troubleshooting & Rules of Thumb

A field guide to the mistakes that actually happen, and the handful of rules that
keep kernels correct. When something misbehaves, start here.

## The golden rules (memorize these)

1. **There is no runtime loop.** Every `for` you write in build code *unrolls* at
   build time. Big data → fixed-width kernel fired many times (`ChunkedJit` /
   `StreamingJit`), never one giant unrolled loop.

2. **`from_numpy` shares the buffer — keep it alive.** The kernel reads/writes the
   NumPy array's memory directly. Store both the array and its wrapper on an
   object (`self.foo = ...`) so neither is garbage-collected while the kernel
   lives.

3. **Load a carry once, store it once, per fire.** Inside `emit`, `load()` each
   carried scalar at the top, thread it through the chunk as a plain Python
   variable, and `store()` it at the bottom. Don't reload it mid-loop.

4. **Advance `idx` in batch kernels.** A `ChunkedJit.emit` must end with
   `ctx["idx"].store(base + llvm.Value.from_int32(chunk))`, or every fire
   reprocesses the same chunk. (Streaming kernels don't — `tick` resets `idx`.)

5. **Freeze before firing; set scalars to reset.** Call `ctx_obj.freeze()` once.
   After that you can still `set_int32`/`set_float64` scalar fields between fires
   (that's how state resets), but you can't change the layout.

## Common symptoms and fixes

### "My output is all zeros / unchanged"
- You forgot to **advance `idx`**, so only the first chunk's slot ever gets
  written — or the kernel never fired. Check `emit` ends by storing `idx`, and
  that you called `jit.run()` (batch) or `stream.tick(...)` (streaming).
- You stored into a local `Value` but never into the **output array**. Make sure
  the last step is `out[ij].store(...)`.

### "Results are wrong only at chunk boundaries (every 1024 samples)"
- A carry isn't being persisted. You either didn't `store()` it back at the end of
  `emit`, or you re-`load()`ed it mid-chunk and lost the threaded value. Follow
  rule 3 exactly.

### "Results are wrong at the very start (first few samples)"
- An off-by-one in seeding. If your recurrence needs element 0 pre-filled (like
  EMA), set `start_index()` to 1, write `out[0]` in `configure`, and seed the
  carry in `seed()`.

### "Segfault / crash / garbage numbers after a while"
- Almost always rule 2: a NumPy array or its `from_numpy` wrapper was
  garbage-collected. Hold references to them for the kernel's whole lifetime.

### "`ModuleNotFoundError: llvm_builder_cffi`"
- The native wheel isn't installed. See [Installation](02-installation.md) —
  install `vendor/llvm_builder_cffi-*.whl` into your active virtualenv.

### "`No module named 'polars'` (or scipy / torch / numba)"
- A demo needs an optional extra you didn't install. Run
  `pip install -e ".[all]"` (or the specific extra).

### "Something built but `add_package` / a call reports an error"
- Check error state early and read the message:
  ```python
  assert not pkg._has_error(), pkg._error_log()
  assert not jit._has_error(), jit._error_log()
  ```
  Sprinkle these after building types, adding packages, and decoding. They turn a
  vague later crash into a precise message at the real cause.

### "Duplicate symbol" when loading several packages in one process
- The JIT symbol table is **process-global**. Two live `Executor`s that both
  define a function with the same name (e.g. `compute`) collide. Load one at a
  time and release each before the next — see how `remote_runner` frees each
  Executor (via `remote_util.free_executor`) between models.

## Performance tips

- **Don't rebuild the kernel per run.** Building/compiling is the expensive part;
  a `ChunkedJit`/`StreamingJit` instance compiles once in `__init__` and can be
  `run()`/`tick()`ed many times. Reuse it.
- **Hoist constants out of the `for j` loop** in `emit` (build them once), as the
  demos do. It keeps the emitted program smaller.
- **Pick the right shape.** A pure element-wise map may already be fast in NumPy;
  the framework wins biggest on *stateful* recurrences and filters NumPy/polars
  can't vectorize.
- **CHUNK size** (default 1024) trades build size against per-fire overhead. The
  default is a good balance; only tune it if profiling says so.

## How to verify a new kernel

Do this every time you write one — it catches almost all bugs in seconds:

```python
import numpy as np
N = 5000
a = gaussian_padded(N, N)          # or np.random.standard_normal(N)
jit = MyJit(N, a); jit.run()
got = jit.result()
want = np.array(my_pure_python_reference(a[:N].tolist()))
assert np.max(np.abs(got - want)) < 1e-9, "kernel disagrees with reference!"
print("ok")
```

Write the slow, obviously-correct pure-Python version first, then make the JIT
match it. Every shipped demo does exactly this in its `unittest`.

## Where to look next

- The **demo apps** under `src/llvm_builder/apps/` are the best worked examples —
  each is short and self-checking. Start from the one whose *shape* matches your
  problem (see the pattern table in [Batch Kernels](05-batch-kernels.md)).
- Run `llvm-builder list` to see them all with one-line descriptions.
- The harness sources `bench_util.py`, `stream_util.py`, and `remote_util.py`
  show the full low-level lifecycle if you want to build without the base classes.

---

Previous: [← 8. API Reference](08-api-reference.md) · Back to **[Home](README.md)**
