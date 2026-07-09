# 3. Getting Started — Your First Kernel

In this chapter you'll build, compile, and run a complete kernel **by hand**,
using the low-level API directly. It's the "hello world" of the framework:
*multiply every element of an array by 2*.

In real projects you'll usually use the `ChunkedJit` helper (next chapter),
which hides most of this boilerplate. But doing it manually once makes
everything that follows click into place. Read this chapter slowly — every line
is explained.

## The plan

Remember the two phases from the [Introduction](01-introduction.md):

1. **Build** — describe the calculation, then compile it.
2. **Run** — hand it real data and fire it.

We'll also need somewhere for the data to live. The framework groups all inputs,
outputs, and state into a single **context struct** — think of it as a small C
struct, or a plain Python object with fixed, typed fields. Our context will have:

- `a` — the input array,
- `out` — the output array,
- `idx` — a scalar counter (not strictly needed here, but every real kernel uses
  one, so we include it to build the habit).

## The full program

Here it is start to finish. Save it as `hello_kernel.py` and run it.

```python
import numpy as np
import llvm_builder_cffi as llvm

N = 8   # tiny, so we can print the whole thing

# ---------------------------------------------------------------------------
# BUILD PHASE
# ---------------------------------------------------------------------------

# 1. Describe the data types.
#    f64 = a 64-bit float (Python's float). The "" is just an unused name here.
f64 = llvm.DType.f64("")
arr_ft = f64.array("", N)              # an array of N float64 values

# 2. Describe the context struct: two arrays + one integer counter.
#    Arrays live inside a struct "by reference" (.ref), scalars go in directly.
ctx_ft = llvm.DType.mk_struct("ctx", [
    arr_ft.ref("a"),                   # input array
    arr_ft.ref("out"),                 # output array
    llvm.DType.i32("idx"),             # 32-bit int counter
])

# 3. Create the executor (the JIT engine) and a cursor (where we draw the IR).
jit = llvm.Executor(ctx_ft)
cursor = llvm.Cursor("demo", ctx_ft)

# 4. Build the function body.
with llvm.CursorContext(cursor):
    mod = cursor.main_module()
    fn = mod.create_function("run_fn")
    with llvm.FunctionContext(fn):
        ctx = llvm.Value.context()     # a handle to "the context struct"
        a = ctx["a"]                   # the input array field
        out = ctx["out"]               # the output array field

        # This Python loop runs at BUILD time. It lays down 8 copies of the
        # "load, multiply, store" steps — it does not loop at runtime.
        for j in range(N):
            ij = llvm.Value.from_int32(j)              # a constant index
            doubled = a[ij].load() * llvm.Value.from_float64(2.0)
            out[ij].store(doubled)

        llvm.FunctionContext.do_return(0)   # every function must return
    assert mod.is_init()

# 5. Bundle the built code into a package and hand it to the JIT to compile.
pkg = llvm.Package()
pkg.add(cursor)
jit.add_package(pkg)

# ---------------------------------------------------------------------------
# RUN PHASE
# ---------------------------------------------------------------------------

# 6. Make the actual memory for the context, based on its type.
ns = jit.get_global_namespace()
ctx_obj = llvm.RuntimeObject.from_type(ns.struct_info("ctx"))
ctx_obj.allocate()

# 7. Wire up the input array. from_numpy WRAPS the numpy buffer (zero-copy),
#    so we must keep both `data` and `a_obj` alive as long as we use the kernel.
data = np.arange(N, dtype=np.float64)          # [0, 1, 2, ..., 7]
a_obj = llvm.RuntimeObject.from_numpy(arr_ft, data)
ctx_obj.set_object("a", a_obj)

# The output array was allocated as part of the context; grab a handle to it.
out_obj = ctx_obj.get_object("out")

# 8. Freeze the context (locks its layout) and bind the function to it.
ctx_obj.freeze()
run = ns.event_fn_info("run_fn").bind(ctx_obj)

# 9. Fire the compiled function. THIS is where the math actually happens.
run.on_event()

# 10. Read the results back out.
result = [out_obj.get_float64_at(t) for t in range(N)]
print("in :", data.tolist())
print("out:", result)
```

Running it prints:

```
in : [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
out: [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]
```

You just wrote, compiled, and ran a native-code function — no C, no build step,
no separate compiler.

## What each piece means

Here's the mental map. The [Core Concepts](04-core-concepts.md) chapter goes
deeper on each.

| Piece | Plain-English role |
|-------|--------------------|
| `DType` | A **type description** — "float64", "array of 8 float64", "a struct with these fields". You build these in the build phase to describe your data's shape. |
| `mk_struct` | Bundles several typed fields into one **context struct** type. |
| `Executor` | The **JIT engine**. It compiles your package and later hands you the runnable function. |
| `Cursor` + `CursorContext` | The **drawing surface** for your program, and a `with` block that makes it "current" so build calls go to the right place. |
| `Module` / `create_function` | A **container** and the **function** you're defining inside it. |
| `FunctionContext` | A `with` block that makes one function "current" while you emit its body. Ends with `do_return`. |
| `Value` | A **value in the calculation** — the result of a load, a constant, a sum. Operators like `*` and methods like `.load()` build new Values. Nothing is computed yet. |
| `Value.context()` | A handle to the context struct *inside the function*, so you can read/write its fields. |
| `Package` | The **compiled bundle**; `jit.add_package` registers and compiles it. |
| `Namespace` (`get_global_namespace`) | A **lookup table** into the compiled code — find the struct type and the function by name. |
| `RuntimeObject` | The **actual memory**: the real bytes of your context, arrays, and scalars at run time. |
| `from_numpy` | Wraps a NumPy array as a `RuntimeObject`, **sharing** its buffer (no copy). |
| `.freeze()` | Locks the context layout so it can be run. After this you can still change scalar values, but not the structure. |
| `.bind(...).on_event()` | Attach the compiled function to a specific context and **fire** it. |
| `get_float64_at(i)` | Read element `i` of a runtime array back into Python. |

## The two rules to remember

Two things trip up newcomers. Keep them in mind and you'll avoid 90% of bugs:

1. **The build-time loop is not a run-time loop.** `for j in range(N)` unrolls
   `N` copies of the body into the program. That's fine for small `N`, but you
   can't unroll a million steps — hence the *chunked* approach in the next
   chapter, where a fixed-size kernel is fired many times.

2. **`from_numpy` shares the buffer; keep the array alive.** The kernel reads and
   writes the NumPy array's memory directly. If Python garbage-collects the
   array (or the wrapper `RuntimeObject`), the kernel is pointing at freed
   memory. Store them on an object (as the harness does with `self._a_pad`,
   `self._a_obj`) so they live as long as the kernel does.

## Now let the harness do the boilerplate

Steps 1–8 above are nearly identical for every kernel. The `ChunkedJit` helper
captures all of it, so you only write step 4's *inner math*. That's the next
chapter — and it's where things get productive.

---

Previous: [← 2. Installation](02-installation.md) · Next: **[4. Core Concepts →](04-core-concepts.md)**
