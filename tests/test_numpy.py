#!/usr/bin/env python3
"""
NumPy <-> RuntimeObject interop demos for the llvm_builder cffi binding.

Two main bridges exist in the binding:

  1. `RuntimeObject.from_numpy(t, arr)`
       Wraps a numpy ndarray of any dimensionality. A 1-D array maps to
       a flat `array<scalar, N>` DType; an n-D array maps to a nested
       jagged layout `array<ref<array<...>>, N_0>` whose nesting matches
       `arr.ndim`. Zero-copy: writes through the RuntimeObject (or a
       JIT'd kernel) are visible in the original numpy array immediately.
       Writability is taken from `arr.flags.writeable` — a read-only
       numpy array produces a non-writable RuntimeObject and `set_*`
       calls on it are refused with a JIT warning.

  2. `NdArray.zeros(shape, dtype)`  + `NdArray.to_numpy()`
       NdArray is a flat 1-D RuntimeObject of length `prod(shape)` that
       additionally implements the DLPack v0.8/v1.0 protocol (producer
       and consumer). `to_numpy()` returns a zero-copy numpy view of any
       shape, and `NdArray.from_numpy(arr)` / `from_dlpack(producer)`
       lets any DLPack-compatible tensor (numpy >=1.23, torch, jax) flow
       in.

Each test method below is a self-contained example of one pattern,
ending with an assertion that the bridge actually shares memory or
matches expected values. The final two tests wire numpy buffers into a
small JIT kernel that doubles a vector, demonstrating an end-to-end
round-trip via both bridges.

Run unittest (alongside the rest of the suite):
    python3 -m unittest discover lang/python/tests

Show a narrated demo of the most useful patterns:
    python3 lang/python/tests/test_numpy.py demo
"""

import sys
import unittest

import llvm_builder_cffi as llvm
import numpy as np


# ---------------------------------------------------- shared JIT kernels --

def _build_matmul_flat_jit(n):
    """JIT a NxN matmul where each matrix is laid out as a FLAT 1-D
    `array<i32, n*n>` (the kernel addresses cell (i, j) via index
    arithmetic mat[i*n + j]). Sibling to test_matmul.py's jagged
    `array<ref<array<i32, n>>, n>` layout. Returns
    (jit, ctx_def, matmul_fn, mat_ft)."""
    i32 = llvm.DType.i32
    mat_ft = i32().array(n * n)

    @llvm.struct_type
    class matmul_flat_ctx:
        mat1: mat_ft.ref
        mat2: mat_ft.ref
        mat3: mat_ft.ref
        i:    llvm.DType.i32

    jit = llvm.Executor(matmul_flat_ctx)
    cursor = llvm.Cursor("matmul_flat", matmul_flat_ctx)

    @llvm.cursor_module(jit, cursor)
    def _build():
        @llvm.module_fn(jit)
        def matmul_row(ctx):
            mat1v = ctx.field("mat1")
            mat2v = ctx.field("mat2")
            mat3v = ctx.field("mat3")
            i_val = ctx.field("i").load()
            n_val = llvm.Value.from_int32(n)
            i_off = i_val * n_val
            for j in range(n):
                llvm.FunctionContext.fence(f"col_{j}")
                dot = (mat1v.entry(i_off + llvm.Value.from_int32(0)).load()
                       * mat2v.entry(llvm.Value.from_int32(0 * n + j)).load())
                for k in range(1, n):
                    dot = dot + (
                        mat1v.entry(i_off + llvm.Value.from_int32(k)).load()
                        * mat2v.entry(llvm.Value.from_int32(k * n + j)).load()
                    )
                mat3v.entry(i_off + llvm.Value.from_int32(j)).store(dot)

        @llvm.module_fn(jit)
        def matmul_fn(ctx):
            i_field = ctx.field("i")
            for i in range(n):
                i_field.store(llvm.Value.from_int32(i))
                matmul_row.call_fn()

    ns = jit.get_global_namespace()
    return (jit, ns.struct_info("matmul_flat_ctx"),
            ns.event_fn_info("matmul_fn"), mat_ft)


def _build_double_jit(n):
    """Build a JIT with ctx { in: ref<i32[n]>, out: ref<i32[n]> } and a
    function `double_fn` that writes out[i] = 2 * in[i] for every i.
    Returns (jit, ctx_def, double_fn, in_arr_t)."""
    i32 = llvm.DType.i32
    arr_ft = i32().array(n)

    @llvm.struct_type
    class vec_ctx:
        in_arr:  arr_ft.ref
        out_arr: arr_ft.ref

    jit = llvm.Executor(vec_ctx)
    cursor = llvm.Cursor("vec_double", vec_ctx)

    @llvm.cursor_module(jit, cursor)
    def _build():
        @llvm.module_fn(jit)
        def double_fn(ctx):
            in_arr = ctx["in_arr"]
            out_arr = ctx["out_arr"]
            two = llvm.Value.from_int32(2)
            for i in range(n):
                out_arr.entry(i).store(in_arr.entry(i).load() * two)

    ns = jit.get_global_namespace()
    return (
        jit,
        ns.struct_info("vec_ctx"),
        ns.event_fn_info("double_fn"),
        arr_ft,
    )


# ---------------------------------------------------------------- tests --

class TestNumpyInterop(unittest.TestCase):
    def tearDown(self):
        llvm.ErrorContext.clear()

    # ---- 1-D bridge: RuntimeObject.from_numpy ---------------------------
    def test_1d_from_numpy_is_zero_copy_writable(self):
        # Writable numpy -> writable RuntimeObject; binding writes land in
        # the original numpy memory.
        arr_t = llvm.DType.i32().array(5, "vec")
        np_arr = np.array([10, 20, 30, 40, 50], dtype=np.int32)
        obj = llvm.RuntimeObject.from_numpy(arr_t, np_arr)
        self.assertTrue(obj.is_writable())

        for i in range(5):
            self.assertEqual(obj.get_int32_at(i), int(np_arr[i]))

        obj.set_int32_at(2, 999)
        self.assertEqual(np_arr[2], 999)
        np_arr[0] = -7
        self.assertEqual(obj.get_int32_at(0), -7)

    def test_1d_from_numpy_readonly_blocks_writes(self):
        # Read-only numpy -> non-writable RuntimeObject; binding writes
        # are refused and the underlying numpy memory is untouched.
        arr_t = llvm.DType.i32().array(5, "vec")
        np_arr = np.array([10, 20, 30, 40, 50], dtype=np.int32)
        np_arr.flags.writeable = False
        obj = llvm.RuntimeObject.from_numpy(arr_t, np_arr)
        self.assertFalse(obj.is_writable())

        for i in range(5):
            self.assertEqual(obj.get_int32_at(i), int(np_arr[i]))

        # Attempted writes are silently refused (warning pushed onto the
        # global error context); buffer remains untouched.
        obj.set_int32_at(2, 999)
        self.assertEqual(np_arr.tolist(), [10, 20, 30, 40, 50])

    def test_1d_from_numpy_auto_detects_readonly(self):
        # The binding no longer accepts an explicit writable kwarg —
        # writability is taken from arr.flags.writeable.
        arr_t = llvm.DType.i32().array(5, "vec")
        np_arr = np.array([10, 20, 30, 40, 50], dtype=np.int32)
        np_arr.flags.writeable = False
        obj = llvm.RuntimeObject.from_numpy(arr_t, np_arr)
        self.assertFalse(obj.is_writable())

    def test_1d_from_numpy_dtype_mismatch_rejected(self):
        # The binding refuses to coerce; numpy dtype must match the IR
        # DType exactly.
        arr_t = llvm.DType.i32().array(4, "vec")
        wrong = np.array([1, 2, 3, 4], dtype=np.int64)
        with self.assertRaises(ValueError):
            llvm.RuntimeObject.from_numpy(arr_t, wrong)

    # ---- 2-D bridge: RuntimeObject.from_numpy (jagged) ------------------
    def test_2d_from_numpy_jagged_layout(self):
        row_t = llvm.DType.i32().array(3)
        mat_t = row_t.ref().array(2)
        np_mat = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)

        mat_obj = llvm.RuntimeObject.from_numpy(mat_t, np_mat)

        # Reads through the binding observe the original numpy values.
        for i in range(2):
            row = mat_obj.get_object_at(i)
            for j in range(3):
                self.assertEqual(row.get_int32_at(j), int(np_mat[i, j]))

        # Writes through the binding propagate back into the numpy array.
        mat_obj.get_object_at(0).set_int32_at(2, 99)
        self.assertEqual(np_mat[0, 2], 99)

    # ---- NdArray (DLPack producer) --------------------------------------
    def test_ndarray_zeros_to_numpy_is_view(self):
        nd = llvm.NdArray.zeros((3, 4), llvm.DType.i32())
        self.assertEqual(nd.shape, (3, 4))
        self.assertEqual(nd.ndim, 2)
        self.assertEqual(nd.size, 12)
        self.assertEqual(nd.nbytes, 12 * 4)

        view = nd.to_numpy()
        self.assertEqual(view.shape, (3, 4))
        self.assertEqual(view.dtype, np.int32)
        # Writes through numpy land in the NdArray buffer; reading the
        # view again sees them.
        view[1, 2] = 42
        self.assertEqual(nd.to_numpy()[1, 2], 42)

    def test_ndarray_zeros_default_value(self):
        nd = llvm.NdArray.zeros((5,), llvm.DType.f64())
        self.assertTrue(np.all(nd.to_numpy() == 0.0))

    # ---- NdArray (DLPack consumer) --------------------------------------
    def test_ndarray_from_numpy_is_zero_copy(self):
        src = np.array([1, 2, 3, 4, 5], dtype=np.int32)
        nd = llvm.NdArray.from_numpy(src)
        self.assertEqual(nd.shape, (5,))
        self.assertEqual(nd.dtype.name(), llvm.DType.i32().name())

        # NdArray and numpy share the same memory:
        nd.to_numpy()[0] = 99
        self.assertEqual(src[0], 99)
        src[4] = -1
        self.assertEqual(nd.to_numpy()[4], -1)

    def test_ndarray_rejects_non_contiguous(self):
        # NdArray's wrap path uses lb_object_wrap, which needs a flat
        # contiguous buffer. Slices that stride the source are rejected.
        src = np.arange(12, dtype=np.int32).reshape(3, 4)
        nc = src[:, ::2]                            # not C-contiguous
        with self.assertRaises((ValueError, BufferError)):
            llvm.NdArray.from_dlpack(nc)

    # ---- end-to-end: numpy buffers feed a JIT kernel --------------------
    def test_jit_round_trip_via_from_numpy(self):
        # Hand raw numpy ndarrays to the JIT through `from_numpy` (the
        # buffer-protocol bridge), run a 'double' kernel, and read the
        # output back through the same numpy view.
        n = 8
        jit, ctx_def, double_fn, arr_ft = _build_double_jit(n)

        in_np  = np.arange(n, dtype=np.int32)
        out_np = np.zeros(n, dtype=np.int32)
        in_obj  = llvm.RuntimeObject.from_numpy(arr_ft, in_np)
        out_obj = llvm.RuntimeObject.from_numpy(arr_ft, out_np)

        ctx_obj = llvm.RuntimeObject.from_type(ctx_def)
        ctx_obj.allocate()
        ctx_obj.set_object("in_arr",  in_obj)
        ctx_obj.set_object("out_arr", out_obj)
        ctx_obj.freeze()

        double_fn.bind(ctx_obj).on_event()
        np.testing.assert_array_equal(out_np, in_np * 2)

    def test_jit_round_trip_via_ndarray_dlpack(self):
        # Same kernel, but inputs/outputs are NdArray-backed and we
        # interact with them through their DLPack-derived numpy views.
        n = 8
        jit, ctx_def, double_fn, arr_ft = _build_double_jit(n)
        i32 = llvm.DType.i32()

        in_nd  = llvm.NdArray.zeros((n,), i32)
        out_nd = llvm.NdArray.zeros((n,), i32)
        in_nd.to_numpy()[:] = np.arange(n, dtype=np.int32)

        ctx_obj = llvm.RuntimeObject.from_type(ctx_def)
        ctx_obj.allocate()
        ctx_obj.set_object("in_arr",  in_nd.runtime_object())
        ctx_obj.set_object("out_arr", out_nd.runtime_object())
        ctx_obj.freeze()

        double_fn.bind(ctx_obj).on_event()
        np.testing.assert_array_equal(
            out_nd.to_numpy(), np.arange(n, dtype=np.int32) * 2)

    def test_jit_matmul_via_ndarray_flat_layout(self):
        # End-to-end NxN matmul where each matrix is laid out FLAT
        # (`array<i32, n*n>`) instead of the jagged
        # `array<ref<array<i32, n>>, n>` layout exercised by
        # test_matmul.py. The JIT kernel computes cell (i, j) via index
        # arithmetic mat[i*n + j]. Inputs and outputs are NdArray-backed
        # and read/written through DLPack-derived 2-D numpy views.
        n = 5
        i32 = llvm.DType.i32()
        jit, ctx_def, matmul_fn, _mat_ft = _build_matmul_flat_jit(n)

        mat1_nd = llvm.NdArray.zeros((n, n), i32)
        mat2_nd = llvm.NdArray.zeros((n, n), i32)
        mat3_nd = llvm.NdArray.zeros((n, n), i32)

        ii, jj = np.indices((n, n), dtype=np.int32)
        mat1_nd.to_numpy()[:] = ii * n + jj + 1
        mat2_nd.to_numpy()[:] = (ii + 1) * (jj + 1)

        ctx_obj = llvm.RuntimeObject.from_type(ctx_def)
        ctx_obj.allocate()
        ctx_obj.set_object("mat1", mat1_nd.runtime_object())
        ctx_obj.set_object("mat2", mat2_nd.runtime_object())
        ctx_obj.set_object("mat3", mat3_nd.runtime_object())
        ctx_obj.set_int32("i", 0)
        ctx_obj.freeze()

        self.assertEqual(matmul_fn.bind(ctx_obj).on_event(), 0)

        expected = mat1_nd.to_numpy() @ mat2_nd.to_numpy()
        np.testing.assert_array_equal(mat3_nd.to_numpy(), expected)


# --------------------------------------------- buffer-protocol tests --

class TestFromBufferMemoryview(unittest.TestCase):
    """Verify RuntimeObject.from_buffer(...) shares memory with the source
    object regardless of which buffer-protocol-implementing Python type
    is used. Each test mutates the wrapped buffer through the
    RuntimeObject and asserts the change is visible in the original
    Python object (zero-copy)."""

    def tearDown(self):
        llvm.ErrorContext.clear()

    def _i32x5(self):
        return llvm.DType.i32().array(5, "vec")

    def test_bytearray_is_writable_and_zero_copy(self):
        t = self._i32x5()
        ba = bytearray(20)
        obj = llvm.RuntimeObject.from_buffer(t, ba)
        self.assertTrue(obj.is_writable())
        obj.set_int32_at(0, 0x11223344)
        # Little-endian on x86_64 — just check the touched bytes.
        self.assertEqual(bytes(ba[0:4]), b"\x44\x33\x22\x11")

    def test_bytes_is_readonly_and_refuses_writes(self):
        t = self._i32x5()
        b = bytes(20)
        obj = llvm.RuntimeObject.from_buffer(t, b)
        self.assertFalse(obj.is_writable())
        obj.set_int32_at(0, 42)  # silently refused, warning pushed
        self.assertEqual(b, bytes(20))
        self.assertTrue(llvm.ErrorContext.has_error())

    def test_memoryview_of_bytearray_zero_copy(self):
        t = self._i32x5()
        ba = bytearray(20)
        mv = memoryview(ba)
        obj = llvm.RuntimeObject.from_buffer(t, mv)
        self.assertTrue(obj.is_writable())
        obj.set_int32_at(2, 7)
        # Mutation visible both through the memoryview and the underlying
        # bytearray (single shared backing store).
        self.assertEqual(int.from_bytes(ba[8:12], "little"), 7)
        self.assertEqual(int.from_bytes(bytes(mv[8:12]), "little"), 7)

    def test_memoryview_of_bytes_is_readonly(self):
        t = self._i32x5()
        mv = memoryview(bytes(20))
        obj = llvm.RuntimeObject.from_buffer(t, mv)
        self.assertFalse(obj.is_writable())

    def test_sliced_memoryview_zero_copy_at_offset(self):
        # Wrap a 20-byte sub-slice from the middle of a 40-byte bytearray;
        # writes should land at the right offset and leave the rest alone.
        t = self._i32x5()
        ba = bytearray(40)
        mv = memoryview(ba)[8:28]
        obj = llvm.RuntimeObject.from_buffer(t, mv)
        obj.set_int32_at(0, 0x12345678)
        self.assertEqual(int.from_bytes(ba[8:12], "little"), 0x12345678)
        self.assertEqual(bytes(ba[0:8]), bytes(8))   # untouched
        self.assertEqual(bytes(ba[28:40]), bytes(12))  # untouched

    def test_array_array_int32_zero_copy(self):
        import array
        t = self._i32x5()
        a = array.array('i', [10, 20, 30, 40, 50])
        # 'i' is C int — usually 4 bytes on Linux/macOS but verify before
        # asserting so the test fails cleanly on non-32-bit-int platforms.
        self.assertEqual(a.itemsize, 4)
        obj = llvm.RuntimeObject.from_buffer(t, a)
        self.assertTrue(obj.is_writable())
        for i, v in enumerate([10, 20, 30, 40, 50]):
            self.assertEqual(obj.get_int32_at(i), v)
        obj.set_int32_at(2, 999)
        self.assertEqual(a[2], 999)

    def test_array_array_float64_zero_copy(self):
        import array
        t = llvm.DType.f64().array(4, "vec")
        a = array.array('d', [1.5, 2.5, 3.5, 4.5])
        obj = llvm.RuntimeObject.from_buffer(t, a)
        self.assertTrue(obj.is_writable())
        for i, v in enumerate([1.5, 2.5, 3.5, 4.5]):
            self.assertEqual(obj.get_float64_at(i), v)
        obj.set_float64_at(1, -7.25)
        self.assertEqual(a[1], -7.25)

    def test_ctypes_int32_array_zero_copy(self):
        import ctypes
        t = self._i32x5()
        buf = (ctypes.c_int32 * 5)(10, 20, 30, 40, 50)
        obj = llvm.RuntimeObject.from_buffer(t, buf)
        self.assertTrue(obj.is_writable())
        for i, v in enumerate([10, 20, 30, 40, 50]):
            self.assertEqual(obj.get_int32_at(i), v)
        obj.set_int32_at(0, 7777)
        self.assertEqual(buf[0], 7777)

    def test_mmap_anonymous_zero_copy(self):
        import mmap
        t = self._i32x5()
        mm = mmap.mmap(-1, 20)
        try:
            obj = llvm.RuntimeObject.from_buffer(t, mm)
            self.assertTrue(obj.is_writable())
            obj.set_int32_at(0, 0x7EADBABE)
            self.assertEqual(int.from_bytes(mm[0:4], "little"), 0x7EADBABE)
            del obj  # release the PyBuffer view before closing mmap
        finally:
            mm.close()

    def test_numpy_via_from_buffer(self):
        # numpy ndarrays implement the buffer protocol — exercise the
        # generic from_buffer path (separate from the typed from_numpy
        # path) and verify zero-copy still holds.
        t = self._i32x5()
        arr = np.array([10, 20, 30, 40, 50], dtype=np.int32)
        obj = llvm.RuntimeObject.from_buffer(t, arr)
        self.assertTrue(obj.is_writable())
        obj.set_int32_at(3, 999)
        self.assertEqual(arr[3], 999)

    def test_buffer_too_small_raises(self):
        t = self._i32x5()  # needs 20 bytes
        with self.assertRaises(ValueError):
            llvm.RuntimeObject.from_buffer(t, bytearray(10))

    def test_writable_true_on_readonly_raises(self):
        t = self._i32x5()
        with self.assertRaises(ValueError):
            llvm.RuntimeObject.from_buffer(t, bytes(20), writable=True)

    def test_jit_round_trip_via_memoryview(self):
        # End-to-end: bytearray-backed memoryviews flow into a JIT kernel
        # (out[i] = 2 * in[i]); both the input fill and the output read
        # go through `memoryview.cast('i')` typed views, while the
        # RuntimeObject wraps the raw byte memoryview directly.
        n = 8
        _jit, ctx_def, double_fn, arr_ft = _build_double_jit(n)

        in_ba  = bytearray(n * 4)
        out_ba = bytearray(n * 4)
        in_mv  = memoryview(in_ba)
        out_mv = memoryview(out_ba)

        # Initialize the input through a typed cast view, then release it
        # so the underlying bytearray is free to be re-exported.
        in_i32 = in_mv.cast('i')
        for i in range(n):
            in_i32[i] = i
        in_i32.release()

        in_obj  = llvm.RuntimeObject.from_buffer(arr_ft, in_mv)
        out_obj = llvm.RuntimeObject.from_buffer(arr_ft, out_mv)
        self.assertTrue(in_obj.is_writable())
        self.assertTrue(out_obj.is_writable())

        ctx_obj = llvm.RuntimeObject.from_type(ctx_def)
        ctx_obj.allocate()
        ctx_obj.set_object("in_arr",  in_obj)
        ctx_obj.set_object("out_arr", out_obj)
        ctx_obj.freeze()

        self.assertEqual(double_fn.bind(ctx_obj).on_event(), 0)

        # Read the output through a second cast view; observe that the
        # JIT wrote 2*i into the bytearray we never touched directly.
        out_i32 = out_mv.cast('i')
        for i in range(n):
            self.assertEqual(out_i32[i], 2 * i)
        out_i32.release()


# ---------------------------------------------------------------- demo --

def run_demo():
    """Print a narrated walkthrough of the most useful patterns."""
    print("--- 1-D zero-copy ---")
    arr = np.array([10, 20, 30], dtype=np.int32)
    t = llvm.DType.i32().array(3)
    obj = llvm.RuntimeObject.from_numpy(t, arr)
    print(f"  numpy:           {arr}")
    obj.set_int32_at(1, 222)
    print(f"  after set_int32_at(1, 222) -> numpy:  {arr}")

    print("\n--- NdArray.zeros + to_numpy ---")
    nd = llvm.NdArray.zeros((2, 3), llvm.DType.f64())
    v = nd.to_numpy()
    v[:] = [[1.5, 2.5, 3.5], [4.5, 5.5, 6.5]]
    print(f"  shape={nd.shape} dtype={nd.dtype.name()!r} nbytes={nd.nbytes}")
    print(f"  view:\n{v}")

    print("\n--- JIT kernel: out[i] = 2 * in[i] via NdArray + DLPack ---")
    n = 6
    jit, ctx_def, double_fn, arr_ft = _build_double_jit(n)
    i32 = llvm.DType.i32()
    in_nd  = llvm.NdArray.zeros((n,), i32)
    out_nd = llvm.NdArray.zeros((n,), i32)
    in_nd.to_numpy()[:] = np.arange(n, dtype=np.int32) + 10
    ctx_obj = llvm.RuntimeObject.from_type(ctx_def)
    ctx_obj.allocate()
    ctx_obj.set_object("in_arr",  in_nd.runtime_object())
    ctx_obj.set_object("out_arr", out_nd.runtime_object())
    ctx_obj.freeze()
    double_fn.bind(ctx_obj).on_event()
    print(f"  in : {in_nd.to_numpy()}")
    print(f"  out: {out_nd.to_numpy()}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        run_demo()
    else:
        unittest.main()
