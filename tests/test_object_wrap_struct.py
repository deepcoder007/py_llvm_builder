"""Port of `src/unit_tests/test_object_wrap_struct.x.cpp`.

Zero-copy struct wrapping: RuntimeObject.wrap_buffer over an external byte
buffer for a struct-typed context. Proves that (a) writes through the wrapped
object land directly in the external buffer, and (b) a JIT event function reads
inputs from and writes its result back into that same buffer -- no copy. Also
checks that wrapping a struct with a non-scalar (fn-ref) field is rejected.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm

ffi = llvm.ffi


class WrapStructTest(unittest.TestCase):
    def test_zero_copy_run(self):
        llvm.ErrorContext.clear()  # shed any error state left by earlier tests
        ctx_type = llvm.DType.mk_struct("wrap_ctx", [
            llvm.DType.i32("a"),
            llvm.DType.i32("b"),
            llvm.DType.i32("result"),
        ])
        self.assertFalse(ctx_type._has_error())

        jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor("wrap_add", ctx_type)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def compute(ctx):
                ctx["result"].store(ctx["a"].load() + ctx["b"].load())

        self.assertFalse(llvm.ErrorContext.has_error())

        ns = jit.get_global_namespace()
        compute_fn = ns.event_fn_info("compute")
        self.assertFalse(compute_fn._has_error())
        ct = ns.struct_info("wrap_ctx")

        # External buffer that plays the role of shared memory.
        buf = ffi.new("uint8_t[128]")
        base = ffi.cast("char*", buf)
        sz = ct.field_size()
        self.assertGreaterEqual(128, sz)

        off_a = ct.field_offset(0)
        off_b = ct.field_offset(1)
        off_result = ct.field_offset(2)

        def raw_i32(off):
            return ffi.cast("int32_t*", base + off)[0]

        obj = llvm.RuntimeObject.wrap_buffer(ct, buf, 128, True)
        self.assertFalse(obj._has_error())

        obj.set_int32("a", 17)
        obj.set_int32("b", 25)

        # (a) The wrapped write must land directly in the external buffer.
        self.assertEqual(raw_i32(off_a), 17)
        self.assertEqual(raw_i32(off_b), 25)

        self.assertTrue(obj.freeze())
        self.assertFalse(obj._has_error())
        compute_fn.bind(obj).on_event()

        # (b) The JIT wrote `result` straight into the external buffer.
        self.assertEqual(raw_i32(off_result), 42)
        self.assertEqual(obj.get_int32("result"), 42)

        # A second run over fresh inputs, same buffer -- still zero-copy.
        obj2 = llvm.RuntimeObject.wrap_buffer(ct, buf, 128, True)
        obj2.set_int32("a", -100)
        obj2.set_int32("b", 8)
        obj2.freeze()
        compute_fn.bind(obj2).on_event()
        self.assertEqual(raw_i32(off_result), -92)

    def test_rejects_non_scalar_fields(self):
        llvm.ErrorContext.clear()
        # A struct with a fn-pointer (ref) field cannot be backed by one flat
        # buffer.
        ctx_type = llvm.DType.mk_struct("wrap_bad_ctx", [
            llvm.DType.i32("x"),
            llvm.DType.fn().ref("cb"),
        ])
        self.assertFalse(ctx_type._has_error())

        buf = ffi.new("uint8_t[128]")
        obj = llvm.RuntimeObject.wrap_buffer(ctx_type, buf, 128, True)
        self.assertTrue(obj._has_error())


if __name__ == "__main__":
    unittest.main()
