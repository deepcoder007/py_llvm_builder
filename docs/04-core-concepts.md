# 4. Core Concepts

This chapter is your reference for the vocabulary. You met most of these in the
[Getting Started](03-getting-started.md) walkthrough; here we explain each one
properly, in Python terms. Skim it now, come back to it later.

Everything below lives in the native binding, imported as:

```python
import llvm_builder_cffi as llvm
```

## The lifecycle at a glance

Every program follows the same arc. Keep this picture in mind:

```
        BUILD PHASE                          RUN PHASE
  ┌─────────────────────┐            ┌──────────────────────────┐
  │ DType   describe     │           │ RuntimeObject  real bytes │
  │ Cursor  draw the IR  │  compile  │ from_numpy     wrap arrays│
  │ Module/Function      │  ───────► │ freeze         lock it    │
  │ Value   the math     │           │ bind + on_event  FIRE     │
  │ Package bundle it    │           │ get_*_at       read back  │
  └─────────────────────┘            └──────────────────────────┘
```

## DType — describing data shapes

A `DType` is a **type description**. You build them during the build phase to
tell the framework the shape of your data. They compute nothing; they're
blueprints.

### Scalars

```python
llvm.DType.f64("x")     # 64-bit float  (Python float)
llvm.DType.f32("x")     # 32-bit float
llvm.DType.i32("x")     # 32-bit signed int
llvm.DType.i64("x")     # 64-bit signed int
llvm.DType.i8("x")      # 8-bit int; also i16
llvm.DType.u8("x")      # unsigned variants: u8/u16/u32/u64
llvm.DType.bool("x")    # boolean
```

The string argument is a **field name**. When the type stands alone (not a
struct field) the name is unused, so you'll often see `""`.

### Arrays and references

```python
f64 = llvm.DType.f64("")
arr = f64.array("data", 1024)   # a fixed-size array of 1024 float64
ptr = arr.ref("data")           # a reference (pointer) to that array
```

Two rules of thumb:

- **Array sizes are fixed at build time.** `f64.array("", 1024)` is "exactly
  1024 float64s" — the size is part of the type.
- **Big things go into a struct by reference** (`.ref(name)`), scalars go in
  directly. That's why the context struct holds `arr.ref("a")` for arrays but
  `llvm.DType.i32("idx")` for the counter.

### Structs

A struct bundles named fields into one type — this is your **context struct**:

```python
ctx_ft = llvm.DType.mk_struct("ctx", [
    arr.ref("a"),               # an input array
    arr.ref("out"),             # an output array
    llvm.DType.i32("idx"),      # a scalar counter
    llvm.DType.f64("s"),        # a scalar carried state
])
```

Useful `DType` methods when inspecting a type: `num_fields()`, `field(i)` (the
i-th field, whose `.name()` gives its name), `is_struct()`, `is_array()`,
`num_elements()`, `name()`.

## The build context managers

Building IR happens inside two nested `with` blocks. They make a cursor and a
function "current" so your build calls know where to go.

```python
cursor = llvm.Cursor("demo", ctx_ft)     # a drawing surface, tied to a ctx type
with llvm.CursorContext(cursor):         # "this cursor is current"
    mod = cursor.main_module()           # the module to add functions to
    fn = mod.create_function("run_fn")   # declare a function
    with llvm.FunctionContext(fn):       # "we're now writing run_fn's body"
        ctx = llvm.Value.context()       # handle to the context, inside the fn
        # ... emit the body here ...
        llvm.FunctionContext.do_return(0)   # every function must return
    assert mod.is_init()                 # sanity check: module is complete
```

- **`Cursor`** — where the program is drawn. Created with a name and the context
  struct type it will operate on.
- **`CursorContext(cursor)`** — a `with` block making that cursor active.
- **`Module`** — a container of functions. `cursor.main_module()` gives you the
  default one.
- **`create_function(name)`** — declares a function you're about to fill in.
- **`FunctionContext(fn)`** — a `with` block; inside it, build calls append to
  `fn`'s body. Always finish with `FunctionContext.do_return(0)`.
- **`Value.context()`** — inside a function, returns a `Value` that represents
  "the context struct passed to this function," so you can read and write its
  fields.

## Value — the heart of it

A `Value` represents **a value in the computation being built**. Crucially,
operating on `Value`s *records steps*; it does not compute.

### Getting values

```python
ctx = llvm.Value.context()
a = ctx["a"]                 # the field named "a" (an array Value)
idx = ctx["idx"].load()      # load the scalar field "idx" into a Value
x = a[idx].load()            # index the array, then load that element
```

- `ctx["name"]` — access a field by name. For a **scalar** field you then
  `.load()` it to read or `.store(v)` to write. For an **array** field you index
  it first: `a[i]` gives an element, then `.load()` / `.store(v)`.
- Indices are themselves `Value`s. Use a runtime value (`ctx["idx"].load()`) or
  a constant (`llvm.Value.from_int32(3)`).

### Constants

Wrap Python numbers as `Value`s with the `from_*` constructors:

```python
llvm.Value.from_float64(0.3)
llvm.Value.from_int32(1)
llvm.Value.from_float32(2.0)
llvm.Value.from_int64(10)      # also from_int8/16, from_uint8/16/32/64, from_bool
```

In many places a plain Python number is automatically lifted to a `Value` when
combined with an existing `Value` (e.g. `x * 2.0`), but being explicit with
`from_float64` is always safe and clear.

### Arithmetic and comparison

`Value` overloads Python's operators, so the math reads naturally:

```python
y = a * x + b            # +, -, *, /
z = (x - m) / sd
cond = x.gt(y)           # comparisons return a boolean Value:
                         # gt, lt, ge, le, eq, ne
```

### Math functions

Every `Value` has the transcendental and rounding functions as methods:

```python
x.tanh()   x.exp()   x.log()   x.sqrt()   x.sin()   x.cos()
x.abs()    x.floor() x.ceil()  x.round()  x.pow(y)  x.min(y)  x.max(y)
x.clamp(lo, hi)                      # keep x within [lo, hi]
```

The same functions exist as free functions too (`llvm.tanh(x)`,
`llvm.sqrt(x)`, …) if you prefer that style. See the
[API Reference](08-api-reference.md) for the full list.

### Reading and writing

- `field.load()` → a `Value` holding the current contents.
- `field.store(value)` → records "write this value into that location."

## Executor, Package, Namespace — compiling

- **`Package`** — the bundle of built code. `pkg.add(cursor)` puts your cursor's
  work into it.
- **`Executor`** — the JIT engine. Create it with the context type
  (`llvm.Executor(ctx_ft)`), then `jit.add_package(pkg)` compiles and registers
  the package.
- **`Namespace`** — your lookup table into the compiled code:
  ```python
  ns = jit.get_global_namespace()
  struct_def = ns.struct_info("ctx")        # the runtime struct type
  fn_info    = ns.event_fn_info("run_fn")   # the runnable function
  ```

## RuntimeObject — the real memory

While `DType` *describes* data, a `RuntimeObject` *is* the data — the actual
bytes at run time.

```python
ctx_obj = llvm.RuntimeObject.from_type(struct_def)   # make memory for the ctx
ctx_obj.allocate()                                   # allocate its buffers
```

### Wiring arrays (zero-copy)

```python
data = np.zeros(1024, dtype=np.float64)
a_obj = llvm.RuntimeObject.from_numpy(arr_ft, data)  # WRAPS data's buffer
ctx_obj.set_object("a", a_obj)                        # plug it into the struct
out_obj = ctx_obj.get_object("out")                   # handle to an output array
```

> ⚠️ `from_numpy` **shares** the NumPy buffer — no copy is made. You must keep
> both the NumPy array and the wrapper `RuntimeObject` alive for as long as the
> kernel runs, or it will read/write freed memory. (The harness stores them on
> `self` precisely for this reason.)

### Reading and writing scalars and elements

```python
ctx_obj.set_int32("idx", 0)          # set a scalar field
ctx_obj.set_float64("s", 0.0)
ctx_obj.get_float64("s")             # read a scalar field

out_obj.get_float64_at(t)            # read element t of a runtime array
out_obj.set_float64_at(0, 3.14)      # write element t
```

There's a `get_/set_<type>` and `get_/set_<type>_at` for every scalar type
(`int32`, `float64`, `uint8`, …).

### Freeze

```python
ctx_obj.freeze()
```

`freeze()` locks the context's **layout** so it can be run. After freezing you
can still change scalar *values* (`set_int32`, `set_float64`, …) — that's exactly
how a kernel resets its state between fires — but you cannot change the
structure.

## Firing the function

```python
run = ns.event_fn_info("run_fn").bind(ctx_obj)   # attach fn to this context
run.on_event()                                    # FIRE — the math runs now
```

`bind(ctx_obj)` connects the compiled function to a specific context's memory;
`on_event()` executes it. Fire it as many times as you like; between fires you
can update scalar fields (e.g. advance an index or reset a carry).

## The "no runtime loop" consequence, restated

Because there is no loop inside the compiled function, a real kernel is a
**fixed-width** body (say 1024 elements) that you **fire repeatedly**, carrying
state in the context between fires. Writing that bookkeeping by hand every time
would be tedious — so the next two chapters hand it to you as `ChunkedJit` and
`StreamingJit`.

---

Previous: [← 3. Getting Started](03-getting-started.md) · Next: **[5. Batch Kernels →](05-batch-kernels.md)**
