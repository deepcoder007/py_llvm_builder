#!/usr/bin/env python3
"""Shared helpers for the *remote JIT* demo (``remote`` + ``remote_runner``).

This pair of apps shows off the framework's **serialize / deserialize** feature:
one program builds compute models and writes them to a file; a *separate*
program (potentially on another machine) reads that file, JIT-compiles the
models it never built, and runs them. The file is the only thing shared -- no
source code, no shared memory.

Concretely:

  * ``remote``        -- builds three tiny integer models (a+b, a*b, a*b+c),
                         encodes each compiled ``Package`` plus a batch of
                         unit-test cases into ``remote.pkg``.
  * ``remote_runner`` -- decodes ``remote.pkg``, loads each package into a fresh
                         ``Executor``, runs every test case, and (optionally)
                         benchmarks the JIT-compiled functions.

This module holds what the two apps share: the on-disk byte format helpers, the
model definitions, and the "build a package" / "reconstruct from a stream"
plumbing. It is a straight Python port of the C++ ``dummy`` / ``dummy_runner``
example apps, with the name *dummy* renamed to *remote* throughout.

The serialization protocol (mirrors the native binding's C++ API):

  * a **sink** is a callable ``sink(chunk: bytes) -> bool`` that appends bytes;
  * a **source** is a callable ``source(n: int) -> bytes | None`` returning
    exactly ``n`` bytes, or ``None`` to signal end-of-stream / truncation.

``Package.encode(sink)`` / ``Package.decode(source)`` and the matching
``RuntimeObject.encode`` / ``RuntimeObject.decode`` are self-delimiting: each
reads exactly the bytes it wrote, so several of them can be concatenated back to
back in one stream with no length prefixes.
"""
from __future__ import annotations

import gc

import llvm_builder_cffi as llvm

# 32-bit little-endian magic identifying our file format ("MDL1").
MAGIC = 0x314C444D


# ---------------------------------------------------------------------------
# Byte-stream helpers: small fixed-width fields around the binding's codecs.
# ---------------------------------------------------------------------------
def put_u32(sink, value: int) -> None:
    """Write a 32-bit unsigned int, little-endian, through ``sink``."""
    v = value & 0xFFFFFFFF
    sink(bytes((v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF, (v >> 24) & 0xFF)))


def put_str(sink, text: str) -> None:
    """Write a length-prefixed UTF-8 string through ``sink``."""
    data = text.encode("utf-8")
    put_u32(sink, len(data))
    if data:
        sink(data)


def get_u32(source):
    """Read a 32-bit little-endian unsigned int, or ``None`` at end-of-stream."""
    b = source(4)
    if b is None or len(b) != 4:
        return None
    return b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24)


def get_str(source):
    """Read a length-prefixed UTF-8 string, or ``None`` at end-of-stream."""
    n = get_u32(source)
    if n is None:
        return None
    if n == 0:
        return ""
    b = source(n)
    if b is None or len(b) != n:
        return None
    return b.decode("utf-8")


def file_sink(fileobj):
    """A sink that writes each chunk to an open binary file object."""
    def _write(chunk: bytes) -> bool:
        fileobj.write(chunk)
        return True
    return _write


def file_source(fileobj):
    """A source that reads exactly ``n`` bytes from an open binary file object.

    Returns ``None`` on a short read so ``decode`` can detect truncation.
    """
    def _read(n: int):
        data = fileobj.read(n)
        return data if len(data) == n else None
    return _read


class MemStream:
    """An in-memory byte buffer exposing a matching ``sink`` and ``source``.

    Handy for a same-process round-trip (used by ``remote_runner``'s self-test).
    """

    def __init__(self, data: bytes = b""):
        self.buf = bytearray(data)
        self.pos = 0

    def sink(self):
        def _write(chunk: bytes) -> bool:
            self.buf.extend(chunk)
            return True
        return _write

    def source(self):
        def _read(n: int):
            if self.pos + n > len(self.buf):
                return None
            out = bytes(self.buf[self.pos:self.pos + n])
            self.pos += n
            return out
        return _read


def free_executor(jit) -> None:
    """Deterministically release an Executor's native handle.

    The JIT symbol table is process-global, so two live Executors that both
    define a function named ``compute`` would collide. ``remote_runner`` loads
    one model at a time and frees its Executor before the next -- mirroring the
    scope-based lifetime of the C++ runner.
    """
    h = getattr(jit, "_h", None)
    if h and h != llvm.ffi.NULL and jit._FREE is not None:
        jit._FREE(h)
        jit._release()
    gc.collect()


# ---------------------------------------------------------------------------
# Type + package construction.
# ---------------------------------------------------------------------------
def make_ctx(name: str, field_names):
    """A struct DType whose every field is a 32-bit int (i32)."""
    return llvm.DType.mk_struct(name, [llvm.DType.i32(f) for f in field_names])


def struct_field_names(dtype):
    """List the field names of a struct DType, in declaration order."""
    return [dtype.field(i).name() for i in range(dtype.num_fields())]


def build_package(model_name: str, ctx, emit):
    """Build (but do NOT JIT) a one-function package for ``model_name``.

    The single function is called ``compute``; ``emit(ctx_value)`` fills in its
    body (typically storing an expression into the ``result`` field). No
    ``Executor`` is created here -- building a package is pure; compilation
    happens later, in whichever process loads the package.
    """
    cursor = llvm.Cursor(model_name, ctx)
    with llvm.CursorContext(cursor):
        mod = cursor.main_module()
        fn = mod.create_function("compute")
        with llvm.FunctionContext(fn):
            emit(llvm.Value.context())
            llvm.FunctionContext.do_return(0)
        assert mod.is_init(), f"module for {model_name!r} failed to initialise"
    pkg = llvm.Package()
    assert pkg.add(cursor), f"failed to add cursor for {model_name!r}"
    assert not pkg._has_error(), f"package error for {model_name!r}"
    return pkg


# ---------------------------------------------------------------------------
# The models. Each is a small integer computation over an i32 context struct.
# ---------------------------------------------------------------------------
class RemoteModel:
    """One named integer model: its context layout, its compute body, its tests.

    ``inputs``  -- the names of the input fields, e.g. ``("a", "b")``.
    ``emit``    -- fills ``compute``'s body: ``lambda c: c["result"].store(...)``.
    ``ref``     -- the plain-Python reference, ``ref(*input_values) -> int``,
                   used to fill each case's ``expected`` value.
    ``cases``   -- a list of input-value tuples (aligned with ``inputs``).
    """

    def __init__(self, key, inputs, formula, emit, ref, cases):
        self.key = key
        self.name = f"{key}_model"
        self.inputs = tuple(inputs)
        self.formula = formula
        self.emit = emit
        self.ref = ref
        self.cases = list(cases)
        self.field_names = (*self.inputs, "expected", "result")
        self.ctx = make_ctx(f"{key}_ctx", self.field_names)

    def make_case_object(self, case_values):
        """A freshly-populated RuntimeObject for one test case."""
        obj = llvm.RuntimeObject.from_type(self.ctx)
        obj.allocate()
        for field, value in zip(self.inputs, case_values):
            obj.set_int32(field, value)
        obj.set_int32("expected", self.ref(*case_values))
        assert not obj._has_error(), f"case object error for {self.name!r}"
        return obj


MODELS = [
    RemoteModel(
        "add", ("a", "b"), "result = a + b",
        lambda c: c["result"].store(c["a"].load() + c["b"].load()),
        lambda a, b: a + b,
        [(0, 0), (1, 2), (3, 4), (-5, 9), (10, 20), (100, -1),
         (7, 7), (123, 456), (-50, -50), (32000, 767), (2, -3), (-1000, 1000)],
    ),
    RemoteModel(
        "mul", ("a", "b"), "result = a * b",
        lambda c: c["result"].store(c["a"].load() * c["b"].load()),
        lambda a, b: a * b,
        [(0, 5), (1, 1), (2, 3), (-4, 6), (7, 7), (10, 10),
         (-12, -12), (100, 100), (25, 4), (-9, 11), (1000, 1000), (13, -13)],
    ),
    RemoteModel(
        "poly", ("a", "b", "c"), "result = a * b + c",
        lambda c: c["result"].store(c["a"].load() * c["b"].load() + c["c"].load()),
        lambda a, b, c: a * b + c,
        [(1, 2, 3), (0, 0, 0), (5, 5, 5), (-2, 3, 4), (10, 10, 1), (7, -3, 2),
         (100, 2, -50), (-4, -4, 16), (9, 9, 9), (3, 3, -9), (50, 20, 7), (-1, -1, 1)],
    ),
]


DEFAULT_PACKAGE_PATH = "remote.pkg"
