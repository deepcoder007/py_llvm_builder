# 7. Advanced Features

Once you're comfortable with kernels, these are the tools that unlock bigger
programs: conditionals, multiple cooperating functions, structured/matrix data,
serializing compiled models to run elsewhere ("remote JIT"), and importing a
PyTorch model.

## Conditionals — choosing values without `if`

Remember there's no runtime control flow inside a kernel — so you can't write a
Python `if` that runs per element. Instead you compute **both** possibilities and
**select** between them with a boolean value.

```python
cond = x.gt(llvm.Value.from_float64(0.0))   # a boolean Value: gt/lt/ge/le/eq/ne
y = llvm.select(cond, x, -x)                 # cond ? x : (-x)  ->  abs(x)
```

`llvm.select(cond, then_value, else_value)` is the ternary `cond ? a : b`. Either
branch may be a plain Python literal — it's lifted to the other branch's type.

For the common min/max/clamp cases there are direct methods (cleaner than a
select):

```python
x.min(y)          # smaller of the two
x.max(y)          # larger of the two
x.clamp(lo, hi)   # keep x within [lo, hi]
```

Example — a ReLU-with-ceiling activation, entirely branch-free:

```python
def emit(self, ctx, outs, base, chunk):
    out, a = outs[0], ctx["a"]
    zero = llvm.Value.from_float64(0.0)
    six  = llvm.Value.from_float64(6.0)
    for j in range(chunk):
        ij = base + llvm.Value.from_int32(j)
        out[ij].store(a[ij].load().clamp(zero, six))   # ReLU6
    ctx["idx"].store(base + llvm.Value.from_int32(chunk))
```

## The math toolbox

Every `Value` carries the standard math library as methods (and each also exists
as a free function like `llvm.sqrt(x)`):

| Category | Functions |
|----------|-----------|
| Powers/roots | `sqrt`, `pow(y)`, `exp`, `log` |
| Trig | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh` |
| Rounding | `floor`, `ceil`, `round`, `trunc` |
| Sign/abs | `abs`, `sign`, `copysign(y)` |
| Special | `erf`, `erfc`, `lgamma`, `tgamma` |
| Predicates | `is_nan`, `is_finite`, `is_null` |
| Min/max | `min(y)`, `max(y)`, `clamp(lo, hi)` |
| Bitwise (ints) | `bit_and`, `bit_or`, `bit_xor`, `bit_not`, `shl`, `shr` |

Casting between numeric types:

```python
xi = x.cast(llvm.DType.i32(""))    # float -> int
xf = i.cast(llvm.DType.f64(""))    # int -> float
```

## Multiple functions and structured data

Real programs have more than one function and richer data than flat arrays. The
`test_hello` app builds a matrix-multiply out of three cooperating functions over
a struct of 2-D arrays — a good study in the low-level API.

### Nested array types (a matrix)

Build up a 2-D type by nesting `array` and `ref`:

```python
i32     = llvm.DType.i32("")
row     = i32.array("", n)        # a row: n int32
row_ptr = row.ref("")            # a reference to a row
mat     = row_ptr.array("", n)    # n rows -> an n x n matrix

ctx_ft = llvm.DType.mk_struct("matmul_ctx", [
    mat.ref("mat1"), mat.ref("mat2"), mat.ref("mat3"),
    llvm.DType.i32("i"), llvm.DType.i32("j"),
])
```

Indexing is chained: `mat1v[i_val][k].load()` reads row `i`, column `k`.

### Several functions that call each other

Create multiple functions in the module, each in its own `FunctionContext`, and
call one from another with `call_fn()`:

```python
with llvm.CursorContext(cursor):
    mod = cursor.main_module()
    col_fn = mod.create_function("matmul_row_col")   # inner: one output cell
    row_fn = mod.create_function("matmul_row")       # middle: one output row
    fn     = mod.create_function("matmul_fn")        # outer: whole matrix

    with llvm.FunctionContext(col_fn):
        ...                                           # compute mat3[i][j]
        llvm.FunctionContext.do_return(0)

    with llvm.FunctionContext(row_fn):
        for j in range(n):
            ctx["j"].store(llvm.Value.from_int32(j))
            col_fn.call_fn()                          # call the inner function
        llvm.FunctionContext.do_return(0)

    with llvm.FunctionContext(fn):
        for i in range(n):
            ctx["i"].store(llvm.Value.from_int32(i))
            row_fn.call_fn()
        llvm.FunctionContext.do_return(0)
```

The loop counters `i` and `j` are context fields; each function stores into them
and the callee reads them. This composition — outer loops storing indices, inner
functions reading them — is how you express nested computation without runtime
loops.

### Filling structured runtime data from NumPy

Wrap 2-D NumPy arrays and plug them into the struct's fields:

```python
a_np = (np.indices((n, n))[0] * n + np.indices((n, n))[1] + 1).astype(np.int32)
mat1 = llvm.RuntimeObject.from_numpy(mat_ft, a_np)
ctx_obj.set_object("mat1", mat1)
```

Read results back element-by-element via nested `get_object_at` / `get_int32_at`:

```python
row_i = mat3.get_object_at(i)
value = row_i.get_int32_at(j)
```

## Remote JIT — compile here, run there

A compiled `Package` isn't tied to the process that built it. You can
**serialize** it to bytes, ship those bytes anywhere, and **reconstruct and run**
them in a completely separate process — even one that has never seen your build
code. This is the "remote JIT" workflow, demonstrated by the `remote` and
`remote_runner` apps.

### The two apps

```bash
llvm-builder run remote           # BUILD models, write them to remote.pkg
llvm-builder run remote_runner    # LOAD remote.pkg, JIT-compile, run its tests
llvm-builder run remote_runner --bench   # ...and benchmark each model
```

- **`remote`** (the producer) builds three tiny integer models — `a+b`, `a*b`,
  `a*b+c` — and encodes each compiled package, plus a batch of unit-test cases,
  into a single binary file. **Nothing is JIT-compiled here**; building and
  serializing a package is pure.
- **`remote_runner`** (the consumer) reads that file, loads each package into a
  fresh `Executor` (which JIT-compiles it), runs every test case, and reports
  pass/fail. It reconstructs the data types *from the file alone* — it never
  imports the producer's model definitions.

(If you run `remote_runner` before `remote`, it will produce the file for you
first, so the demo works out of the box.)

### The serialization API

Serialization uses a simple streaming protocol:

- a **sink** is a callable `sink(chunk: bytes) -> bool` that consumes bytes;
- a **source** is a callable `source(n: int) -> bytes | None` that produces
  exactly `n` bytes (or `None` at end-of-stream).

Both packages and runtime objects encode/decode through these:

```python
# --- producer side ---
buf = bytearray()
sink = lambda chunk: (buf.extend(chunk), True)[1]

pkg.encode(sink)                    # serialize a compiled Package
obj.encode(sink)                    # serialize a RuntimeObject (its live values)

# --- consumer side (maybe another process/machine) ---
pos = 0
def source(n):
    global pos
    chunk = bytes(buf[pos:pos + n]); pos += n
    return chunk if len(chunk) == n else None

restored_pkg = llvm.Package.decode(source)
jit = llvm.Executor(ctx_type)       # ctx_type recoverable from a decoded object
jit.add_package(restored_pkg)       # JIT-compiles the package that was built elsewhere
restored_obj = llvm.RuntimeObject.decode(source)   # carries its own type + values
```

`encode`/`decode` are self-delimiting, so you can concatenate many packages and
objects into one stream and read them back in order — which is exactly how
`remote.pkg` stores three models with twelve test cases each. The shared helpers
for this (byte framing, model definitions, file sink/source) live in
`llvm_builder.remote_util`.

> **Why this is powerful.** You can compile a numeric model once, store it, and
> distribute it to worker processes or other machines that JIT and run it without
> your source code — a lightweight way to ship fast, self-contained compute.

### Self-test

`remote_runner` carries an in-memory round-trip test (build → encode → decode →
JIT → run, no file):

```bash
python -m unittest llvm_builder.apps.remote_runner
```

## Importing a PyTorch model — `torch_frontend`

If you have PyTorch installed (`pip install -e ".[torch]"`), the binding can lower
a small PyTorch model into JIT-compiled IR — forward pass, autograd-derived
backward pass, and an SGD training step — all running inside the framework and
matching PyTorch numerically.

```python
import torch.nn as nn
from llvm_builder_cffi import torch_frontend as tf

model = nn.Sequential(
    nn.Linear(3, 6), nn.Tanh(),
    nn.Linear(6, 2), nn.Sigmoid(),
).double()

lm = tf.from_torch(model)            # trace forward + backward, lower to IR
y = lm.forward(x)                    # JIT forward pass  (matches model(x))
grads = lm.backward(target)          # gradients (match autograd)
loss = lm.train_step(x, target, lr)  # one SGD step (tracks torch step-for-step)
```

The smooth activations (`Tanh`, `Sigmoid`) are lowered onto the framework's `exp`
and `tanh` primitives. Run the full demo with:

```bash
llvm-builder run torch_frontend
```

This is the highest-level entry point — a glimpse of how the low-level pieces in
this chapter compose into a real compiler frontend.

---

Previous: [← 6. Streaming Kernels](06-streaming-kernels.md) · Next: **[8. API Reference →](08-api-reference.md)**
