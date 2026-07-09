# 8. API Reference

A compact lookup for the classes and methods you'll actually use. This is not
exhaustive — it's the working subset that covers the demos and your own kernels.
Everything is under `import llvm_builder_cffi as llvm`.

## Harness classes (this library)

```python
from llvm_builder.bench_util  import ChunkedJit, gaussian_padded, run_sweep
from llvm_builder.stream_util import StreamingJit, realtime_batches, run_stream_bench, B
from llvm_builder.remote_util import MODELS, build_package, MemStream   # remote-JIT helpers
```

### `ChunkedJit` (subclass it)

| Member | Signature | Notes |
|--------|-----------|-------|
| `emit` | `(self, ctx, outs, base, chunk)` | **Override.** Per-chunk body. Must advance `ctx["idx"]`. |
| `extra_fields` | `(self) -> list[DType]` | Carried state + constant params. |
| `n_outputs` | `(self) -> int` | Number of output arrays. Default 1. |
| `configure` | `(self, ctx)` | Set constants before freeze. |
| `seed` | `(self)` | Reset state before each `run()`. |
| `start_index` | `(self) -> int` | First index processed. Default 0. |
| `__init__` | `(self, N, a_np)` | Build + compile. |
| `run` | `(self)` | Seed, then fire all chunks. |
| `result` | `(self, k=0) -> np.ndarray` | Output array `k`, length `N`. |
| `CHUNK` | class attr = 1024 | Kernel width. |

### `StreamingJit` (subclass it)

| Member | Signature | Notes |
|--------|-----------|-------|
| `emit` | `(self, ctx, out, a, chunk)` | **Override.** Per-tick body. No `idx` advance. |
| `extra_fields` | `(self) -> list[DType]` | Carried state + constants. |
| `configure` | `(self, ctx)` | Set constants + initial carries before freeze. |
| `tick` | `(self, batch) -> np.ndarray` | Process one micro-batch; returns its outputs. |
| `WIDTH` | class attr = 1024 (`B`) | Window width. |

## `DType` — type descriptions

| Call | Meaning |
|------|---------|
| `DType.f64(name)` / `f32` / `f16` | Float scalar types |
| `DType.i8/i16/i32/i64(name)` | Signed int scalar types |
| `DType.u8/u16/u32/u64(name)` | Unsigned int scalar types |
| `DType.bool(name)` | Boolean |
| `DType.mk_struct(name, [fields])` | Struct from a list of field DTypes |
| `t.array(name, length)` | Fixed-size array of `t` |
| `t.ref(name)` | Reference (pointer) to `t` |
| `t.name()` | The type's name |
| `t.num_fields()` / `t.field(i)` | Struct introspection (`field(i).name()`) |
| `t.is_struct()` / `is_array()` / `is_float()` / `is_integer()` | Predicates |
| `t.num_elements()` | Array length |

## `Value` — values in the computation

### Construction & access
| Call | Meaning |
|------|---------|
| `Value.context()` | Handle to the function's context struct |
| `Value.from_float64(x)` / `from_float32` / `from_float16` | Float constants |
| `Value.from_int32(x)` / `from_int8/16/64` | Signed int constants |
| `Value.from_uint8/16/32/64(x)` | Unsigned int constants |
| `Value.from_bool(x)` | Boolean constant |
| `v["field"]` | Access a struct field |
| `v[index]` | Index an array (index is a `Value`) |
| `v.load()` / `v.store(x)` | Read / write a location |

### Operators & comparisons
| | |
|---|---|
| `+ - * /` | Arithmetic (operator overloads) |
| `.gt .lt .ge .le .eq .ne(y)` | Comparisons → boolean `Value` |
| `llvm.select(cond, a, b)` | Ternary `cond ? a : b` |

### Math (methods; also free functions `llvm.<fn>(v)`)
```
sqrt pow exp log
sin cos tan asin acos atan sinh cosh tanh
floor ceil round trunc  abs sign copysign
erf erfc lgamma tgamma
is_nan is_finite is_null
min max clamp
bit_and bit_or bit_xor bit_not shl shr
cast(dtype)
```

### Function calls (multi-function programs)
| Call | Meaning |
|------|---------|
| `fn.call_fn()` | Call another function (built in the same module) |

## Build plumbing

| Class / call | Meaning |
|--------------|---------|
| `Cursor(name, ctx_type)` | A build surface tied to a context type |
| `CursorContext(cursor)` | `with` block making a cursor current |
| `cursor.main_module()` | The module to add functions to |
| `Module.create_function(name)` | Declare a function |
| `Module.is_init()` | True when the module is complete |
| `FunctionContext(fn)` | `with` block for building a function body |
| `FunctionContext.do_return(code)` | Return from the current function |
| `Package()` / `pkg.add(cursor)` | Bundle built code |
| `pkg.encode(sink)` / `Package.decode(source)` | Serialize / deserialize a package |

## Execution plumbing

| Class / call | Meaning |
|--------------|---------|
| `Executor(ctx_type)` | The JIT engine |
| `jit.add_package(pkg)` | Compile & register a package |
| `jit.get_global_namespace()` | Get the symbol lookup table |
| `ns.struct_info(name)` | Look up a struct type |
| `ns.event_fn_info(name)` | Look up a runnable function |
| `fn_info.bind(ctx_obj)` | Attach the function to a context |
| `bound.on_event()` | **Fire** the compiled function |

## `RuntimeObject` — real memory

| Call | Meaning |
|------|---------|
| `RuntimeObject.from_type(t)` | Allocate memory for type `t` |
| `.allocate()` | Allocate nested buffers |
| `RuntimeObject.from_numpy(arr_type, np_array)` | Wrap a NumPy buffer (zero-copy) |
| `.set_object(name, obj)` / `.get_object(name)` | Set / get a nested object field |
| `.get_object_at(i)` | Get the i-th nested object (arrays of refs) |
| `.set_<t>(name, v)` / `.get_<t>(name)` | Scalar field access (`int32`, `float64`, …) |
| `.set_<t>_at(i, v)` / `.get_<t>_at(i)` | Array element access |
| `.freeze()` / `.is_frozen()` | Lock layout / check |
| `.type()` | The object's `DType` |
| `.encode(sink)` / `RuntimeObject.decode(source)` | Serialize / deserialize |

Scalar `<t>` suffixes: `int8 int16 int32 int64`, `uint8 uint16 uint32 uint64`,
`float16 float32 float64`, `bool`.

## Serialization protocol (remote JIT)

| Concept | Contract |
|---------|----------|
| **sink** | `callable(chunk: bytes) -> bool` — consume bytes, return success |
| **source** | `callable(n: int) -> bytes \| None` — return exactly `n` bytes, or `None` at EOF |

`encode`/`decode` on `Package` and `RuntimeObject` are self-delimiting: multiple
can be concatenated into one stream and read back in order.

## Error checking

Most wrappers expose an error-state check used liberally in the demos:

```python
assert not obj._has_error(), obj._error_log()
```

Use it after building types, adding packages, or decoding to catch problems early
with a readable message.

---

Previous: [← 7. Advanced Features](07-advanced-features.md) · Next: **[9. Troubleshooting →](09-troubleshooting.md)**
