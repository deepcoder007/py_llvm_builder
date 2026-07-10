"""Partial port of src/unit_tests/test_api_object.x.cpp.

The C++ test covers null() factories, type identity/equality, nesting, and
codec (to_spec/from_spec) for every API object. Python exposes a subset:
- DType identity and equality across i32/u32/array/ref/struct nesting
- LoadedPackage (added in Phase A) tracking validity

`null()` static factories and the `to_spec`/`from_spec` codec are not
surfaced by the cffi binding today; those C++ cases are out of scope for
this port.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm


class TestApiObject(unittest.TestCase):

    def test_context_type_identity(self):
        i32_a = llvm.DType.i32("int_natural")
        i32_b = llvm.DType.i32("int_natural")
        u32_c = llvm.DType.u32("int_natural")
        self.assertEqual(i32_a, i32_b)
        self.assertNotEqual(i32_a, u32_c)

    def test_context_type_array_ref_nesting(self):
        i32 = llvm.DType.i32("int_natural")
        u32 = llvm.DType.u32("int_natural")
        N = 5

        arr5_a = i32.array(N, "int_arr")
        arr5_b = i32.array(N, "int_arr")
        arr6   = i32.array(N + 1, "int_arr")
        arr5_u = u32.array(N, "int_arr")
        self.assertEqual(arr5_a, arr5_b)
        self.assertNotEqual(arr5_a, arr6)
        self.assertNotEqual(arr5_a, arr5_u)

        arr_ptr_a = arr5_a.ref("int_arr_ptr")
        arr_ptr_b = i32.array(N, "int_arr").ref("int_arr_ptr")
        arr_ptr_u = u32.array(N, "int_arr").ref("int_arr_ptr")
        self.assertEqual(arr_ptr_a, arr_ptr_b)
        self.assertNotEqual(arr_ptr_a, arr_ptr_u)

        depth2_a = arr_ptr_a.ref("int_arr_ptr2")
        depth2_b = arr_ptr_a.ref("int_arr_ptr2")
        depth3   = depth2_a.ref("int_arr_ptr3")
        self.assertEqual(depth2_a, depth2_b)
        self.assertNotEqual(depth2_a, depth3)

    def test_context_type_struct_field_order(self):
        i32 = llvm.DType.i32("int_natural")
        mat = i32.array(5, "inner_arr").ref("inner_arr_ptr")
        struct_a = llvm.DType.mk_struct(
            "mat_add_ctx", [
                llvm.DType.i32("i"),
                mat.ref("mat1"),
                mat.ref("mat2"),
            ])
        struct_b = llvm.DType.mk_struct(
            "mat_add_ctx", [
                llvm.DType.i32("i"),
                mat.ref("mat1"),
                mat.ref("mat2"),
            ])
        struct_reorder = llvm.DType.mk_struct(
            "mat_add_ctx", [
                mat.ref("mat1"),
                llvm.DType.i32("i"),
                mat.ref("mat2"),
            ])
        self.assertEqual(struct_a, struct_b)
        self.assertNotEqual(struct_a, struct_reorder)

    def test_loaded_package_construction_rejects_external(self):
        # Mirrors the spirit of basic_null_test for LoadedPackage: the
        # wrapper must refuse construction without an Executor handle.
        with self.assertRaises(ValueError):
            llvm.LoadedPackage()


if __name__ == "__main__":
    unittest.main()
