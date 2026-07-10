"""Port of `src/unit_tests/test_llvm_object_model.x.cpp`."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm


class TestObjectModel(unittest.TestCase):
    def test_complex_struct_definitions(self):
        @llvm.struct_type("test_struct")
        class test_ft:
            _f: llvm.field_group(llvm.DType.i32(f"field_{i}") for i in range(1, 6))

        @llvm.struct_type("inner_struct_2")
        class inner2_ft:
            _f: llvm.field_group(llvm.DType.i32(f"field_{i}") for i in range(1, 7))
            field_7: test_ft.ref
            field_8: llvm.DType.i32

        @llvm.struct_type("outer_struct")
        class outer_ft:
            inner_field_1: llvm.DType.i32
            inner_field_2: llvm.DType.i32
            inner_field_3: test_ft.ref
            inner_field_4: llvm.DType.i32
            inner_field_5: llvm.DType.i32
            inner_field_6: inner2_ft.ref
            inner_field_7: llvm.DType.i32
            inner_field_8: llvm.DType.i32
            inner_field_9: inner2_ft.ref
            inner_field_10: llvm.DType.i32
            inner_field_11: inner2_ft.ref

        @llvm.struct_type("big_struct_args")
        class ctx_type:
            arg_struct_type: test_ft.ref
            arg_inner_struct: inner2_ft.ref
            arg_outer_struct: outer_ft.ref

        jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor("struct_def_tests", ctx_type)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def big_struct_test_fn(ctx):
                arg1a = ctx["arg_struct_type"]
                arg1b = ctx["arg_inner_struct"]
                arg2 = ctx["arg_outer_struct"]
                arg2["inner_field_4"].store(arg2["inner_field_1"].load())
                arg2["inner_field_5"].store(arg2["inner_field_2"].load())
                f7 = arg1b["field_7"]
                for name in ("field_1", "field_2", "field_3", "field_4", "field_5"):
                    f7.field(name).store(arg1a.field(name).load())
                f3 = arg2["inner_field_3"]
                for name in ("field_1", "field_2", "field_3", "field_4", "field_5"):
                    f3.field(name).store(arg1a.field(name).load())
                f6 = arg2["inner_field_6"]
                for name in ("field_1", "field_2", "field_3", "field_4",
                             "field_5", "field_6", "field_8"):
                    f6.field(name).store(arg1b.field(name).load())
                f9 = arg2["inner_field_9"]
                f11 = arg2["inner_field_11"]
                for name in ("field_1", "field_2", "field_3", "field_4",
                             "field_5", "field_6", "field_8"):
                    f11.field(name).store(f9.field(name).load())

        ns = jit.get_global_namespace()
        big_struct_args = ns.struct_info("big_struct_args")
        outer_struct = ns.struct_info("outer_struct")
        inner_struct = ns.struct_info("inner_struct_2")
        test_struct = ns.struct_info("test_struct")
        test_fn = ns.event_fn_info("big_struct_test_fn")
        self.assertEqual(big_struct_args.num_fields(), 3)
        self.assertEqual(outer_struct.num_fields(), 11)
        self.assertEqual(inner_struct.num_fields(), 8)
        self.assertEqual(test_struct.num_fields(), 5)
        for i in range(3):
            obj = llvm.RuntimeObject.from_type(big_struct_args)
            obj.allocate()
            inner_obj = obj.get_object("arg_inner_struct")
            outer_obj = obj.get_object("arg_outer_struct")
            ts_obj = obj.get_object("arg_struct_type")
            ts_obj.set_int32("field_1", i)
            ts_obj.set_int32("field_2", i + 1)
            ts_obj.set_int32("field_3", i + 2)
            ts_obj.set_int32("field_4", i + 3)
            ts_obj.set_int32("field_5", i + 4)
            inner_obj.set_int32("field_1", i + 5)
            inner_obj.set_int32("field_2", i + 6)
            inner_obj.set_int32("field_3", i + 7)
            inner_obj.set_int32("field_4", i + 8)
            inner_obj.set_int32("field_5", i + 9)
            inner_obj.set_int32("field_6", i + 10)
            inner_obj.set_int32("field_8", i + 12)
            f9 = outer_obj.get_object("inner_field_9")
            f9.set_int32("field_1", i + 105)
            f9.set_int32("field_2", i + 106)
            f9.set_int32("field_3", i + 107)
            f9.set_int32("field_4", i + 108)
            f9.set_int32("field_5", i + 109)
            f9.set_int32("field_6", i + 1010)
            f9.set_int32("field_8", i + 1012)
            outer_obj.set_int32("inner_field_1", i + 1111)
            outer_obj.set_int32("inner_field_2", i + 1112)
            obj.freeze()
            test_fn.bind(obj).on_event()
            f7 = inner_obj.get_object("field_7")
            for k in range(1, 6):
                self.assertEqual(f7.get_int32(f"field_{k}"), i + (k - 1))
            self.assertEqual(outer_obj.get_int32("inner_field_4"), i + 1111)
            self.assertEqual(outer_obj.get_int32("inner_field_5"), i + 1112)
            f3 = outer_obj.get_object("inner_field_3")
            for k in range(1, 6):
                self.assertEqual(f3.get_int32(f"field_{k}"), i + (k - 1))
            f6 = outer_obj.get_object("inner_field_6")
            for k, off in [(1, 5), (2, 6), (3, 7), (4, 8), (5, 9), (6, 10), (8, 12)]:
                self.assertEqual(f6.get_int32(f"field_{k}"), i + off)
            f11 = outer_obj.get_object("inner_field_11")
            for k, off in [(1, 105), (2, 106), (3, 107), (4, 108), (5, 109),
                           (6, 1010), (8, 1012)]:
                self.assertEqual(f11.get_int32(f"field_{k}"), i + off)
        ts = ns.struct_info("test_struct")
        for name, off in [("field_1", 0), ("field_2", 4), ("field_3", 8),
                          ("field_4", 12), ("field_5", 16)]:
            self.assertEqual(ts.field_offset(ts.field_index(name)), off)
        self.assertEqual(ts.field_index("field_6"), 0xFFFFFFFF)
        is_ = ns.struct_info("inner_struct_2")
        for name, off in [("field_1", 0), ("field_2", 4), ("field_3", 8),
                          ("field_4", 12), ("field_5", 16), ("field_6", 20),
                          ("field_7", 24), ("field_8", 32)]:
            self.assertEqual(is_.field_offset(is_.field_index(name)), off)
        self.assertEqual(is_.field_index("field_9"), 0xFFFFFFFF)
        os_ = ns.struct_info("outer_struct")
        self.assertEqual(os_.field_size(), 64)
        for name, off in [("inner_field_1", 0), ("inner_field_2", 4),
                          ("inner_field_3", 8), ("inner_field_4", 16),
                          ("inner_field_5", 20), ("inner_field_6", 24),
                          ("inner_field_7", 32), ("inner_field_8", 36),
                          ("inner_field_9", 40), ("inner_field_10", 48),
                          ("inner_field_11", 56)]:
            self.assertEqual(os_.field_offset(os_.field_index(name)), off)
        self.assertEqual(os_.field_index("inner_field_12"), 0xFFFFFFFF)

    def test_complex_struct_definitions_v2(self):
        int32_ft = llvm.DType.i32("elem")
        arr7_ft = int32_ft.array(7, "arr")

        @llvm.struct_type("inner_struct_v2")
        class inner_v2_ft:
            field_1: llvm.DType.f64
            field_2: llvm.DType.i32
            field_3: arr7_ft.ref
            field_3a: llvm.DType.i32
            field_4: arr7_ft.ref
            field_5: arr7_ft.ref
            field_6: arr7_ft.ref
            field_7: llvm.DType.f64
            field_8: llvm.DType.i32
            field_9: llvm.DType.f64

        @llvm.struct_type("inner_copy_args_v2")
        class ctx_type:
            arg1: inner_v2_ft.ref

        jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor("struct_type_test_v2", ctx_type)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def test_inner_field_copy(ctx):
                arg1 = ctx["arg1"]
                field_1 = arg1["field_1"]
                field_2 = arg1["field_2"]
                field_3 = arg1["field_3"]
                field_4 = arg1["field_4"]
                field_5 = arg1["field_5"]
                field_7 = arg1["field_7"]
                field_8 = arg1["field_8"]
                arg1["field_3a"].store(field_2.load())
                for i in range(5):
                    field_5[i].store(field_3[i].load())
                field_5[2].store(field_2.load())
                field_7.store(field_1.load())
                field_8.store(field_4[3].load())

        ns = jit.get_global_namespace()
        inner = ns.struct_info("inner_struct_v2")
        for name, off in [("field_1", 0), ("field_2", 8), ("field_3", 16),
                          ("field_3a", 24), ("field_4", 32), ("field_5", 40),
                          ("field_6", 48), ("field_7", 56), ("field_8", 64),
                          ("field_9", 72)]:
            self.assertEqual(inner.field_offset(inner.field_index(name)), off, name)
        self.assertEqual(inner.field_index("field_10"), 0xFFFFFFFF)

        inner_def = ns.struct_info("inner_struct_v2")
        inner_copy_args_def = ns.struct_info("inner_copy_args_v2")
        fn = ns.event_fn_info("test_inner_field_copy")
        inner_obj = llvm.RuntimeObject.from_type(inner_def)
        f3_arr = llvm.RuntimeObject.from_type(llvm.DType.i32().array(7))
        f4_arr = llvm.RuntimeObject.from_type(llvm.DType.i32().array(7))
        f5_arr = llvm.RuntimeObject.from_type(llvm.DType.i32().array(7))
        f6_arr = llvm.RuntimeObject.from_type(llvm.DType.i32().array(7))
        for i in range(7):
            f3_arr.set_int32_at(i, 10000 + i)
            f4_arr.set_int32_at(i, 20000 + i)
            f6_arr.set_int32_at(i, 30000 + i)
        inner_obj.set_float64("field_1", 109.109)
        inner_obj.set_int32("field_2", 10101)
        inner_obj.set_object("field_3", f3_arr)
        inner_obj.set_object("field_4", f4_arr)
        inner_obj.set_object("field_5", f5_arr)
        inner_obj.set_object("field_6", f6_arr)
        args_obj = llvm.RuntimeObject.from_type(inner_copy_args_def)
        args_obj.set_object("arg1", inner_obj)
        args_obj.freeze()
        fn.bind(args_obj).on_event()
        self.assertEqual(f5_arr.get_int32_at(0), 10000)
        self.assertEqual(f5_arr.get_int32_at(1), 10001)
        self.assertEqual(f5_arr.get_int32_at(2), 10101)
        self.assertEqual(f5_arr.get_int32_at(3), 10003)
        self.assertEqual(f5_arr.get_int32_at(4), 10004)
        self.assertEqual(f5_arr.get_int32_at(5), 0)
        self.assertEqual(f5_arr.get_int32_at(6), 0)
        self.assertEqual(inner_obj.get_int32("field_3a"), 10101)
        self.assertEqual(inner_obj.get_float64("field_7"), 109.109)
        self.assertEqual(inner_obj.get_int32("field_8"), 20003)

        # Second outer executor
        inner_struct_ptr_ft = inner_v2_ft.ref()
        inner_struct_ptr_arr7_ft = inner_struct_ptr_ft.array(7)

        @llvm.struct_type("test_struct_v2")
        class test_struct_ft:
            int_field_1: llvm.DType.i32
            int_field_2: llvm.DType.i32
            int_arr_field_1: arr7_ft.ref
            int_arr_field_2: arr7_ft.ref
            struct_field_1: inner_v2_ft.ref
            struct_field_2: inner_v2_ft.ref
            struct_arr_field_1: inner_struct_ptr_arr7_ft.ref
            struct_arr_field_2: inner_struct_ptr_arr7_ft.ref
            struct_field_3: inner_v2_ft.ref
            struct_field_5: inner_v2_ft.ref
            struct_field_6: inner_v2_ft.ref
            struct_field_4: inner_v2_ft.ref
            struct_field_7: inner_v2_ft.ref
            int_field_3: llvm.DType.i32
            int_field_4: llvm.DType.i32
            int_field_5: llvm.DType.i32

        @llvm.struct_type("outer_copy_args_v2")
        class outer_ctx_type:
            arg1: test_struct_ft.ref

        jit2 = llvm.Executor(outer_ctx_type)
        cursor2 = llvm.Cursor("struct_type_test_v2_outer", outer_ctx_type)

        @llvm.cursor_module(jit2, cursor2)
        def _build_outer():
            @llvm.module_fn(jit2)
            def test_outer_field_copy(outer_ctx):
                arg1 = outer_ctx["arg1"]

                def copy_inner_st(v1, v2):
                    for name in ("field_1", "field_2", "field_3a", "field_7",
                                 "field_8", "field_9"):
                        v2.field(name).store(v1.field(name).load())
                    for name in ("field_3", "field_5"):
                        dst_ptr = v2.field(name)
                        src_ptr = v1.field(name)
                        for i in range(7):
                            dst_ptr[i].store(src_ptr[i].load())

                sf1 = arg1["struct_field_1"]
                sf2 = arg1["struct_field_2"]
                copy_inner_st(sf1, arg1["struct_field_3"])
                copy_inner_st(sf2, arg1["struct_field_4"])
                arr1 = arg1["struct_arr_field_1"]
                for idx in (0, 2, 4, 6):
                    copy_inner_st(sf1, arr1[idx])
                for idx in (1, 3, 5):
                    copy_inner_st(sf2, arr1[idx])
                arr2 = arg1["struct_arr_field_2"]
                for idx in (0, 2, 4, 6):
                    copy_inner_st(sf2, arr2[idx])
                for idx in (1, 3, 5):
                    copy_inner_st(sf1, arr2[idx])
                copy_inner_st(sf1, arg1["struct_field_5"])
                copy_inner_st(sf2, arg1["struct_field_6"])
                copy_inner_st(sf1, arg1["struct_field_7"])

        ns2 = jit2.get_global_namespace()
        ts = ns2.struct_info("test_struct_v2")
        self.assertEqual(ts.field_size(), 112)
        self.assertEqual(ts.num_fields(), 16)
        for name, off in [
            ("int_field_1", 0), ("int_field_2", 4), ("int_arr_field_1", 8),
            ("int_arr_field_2", 16), ("struct_field_1", 24),
            ("struct_field_2", 32), ("struct_arr_field_1", 40),
            ("struct_arr_field_2", 48), ("struct_field_3", 56),
            ("struct_field_5", 64), ("struct_field_6", 72),
            ("struct_field_4", 80), ("struct_field_7", 88),
            ("int_field_3", 96), ("int_field_4", 100), ("int_field_5", 104),
        ]:
            self.assertEqual(ts.field_offset(ts.field_index(name)), off, name)

        inner_def = ns2.struct_info("inner_struct_v2")
        test_def = ns2.struct_info("test_struct_v2")
        outer_args_def = ns2.struct_info("outer_copy_args_v2")
        fn = ns2.event_fn_info("test_outer_field_copy")

        def new_inner():
            o = llvm.RuntimeObject.from_type(inner_def)
            o.allocate()
            return o

        def compare_st(s1, s2):
            for v in ("field_1", "field_7", "field_9"):
                self.assertEqual(s1.get_float64(v), s2.get_float64(v), v)
            for v in ("field_2", "field_3a", "field_8"):
                self.assertEqual(s1.get_int32(v), s2.get_int32(v), v)
            s1f3 = s1.get_object("field_3")
            s1f5 = s1.get_object("field_5")
            s2f3 = s2.get_object("field_3")
            s2f5 = s2.get_object("field_5")
            for k in range(7):
                self.assertEqual(s1f3.get_int32_at(k), s2f3.get_int32_at(k))
                self.assertEqual(s1f5.get_int32_at(k), s2f5.get_int32_at(k))

        for i in range(100):
            struct_obj = llvm.RuntimeObject.from_type(test_def)
            struct_obj.allocate()

            sf1 = new_inner()
            sf1.set_int32("field_2", i + 1)
            sf1.set_int32("field_3a", i + 9)
            sf1.set_int32("field_8", i + 49)
            f3 = llvm.RuntimeObject.from_type(llvm.DType.i32().array(7))
            f4 = llvm.RuntimeObject.from_type(llvm.DType.i32().array(7))
            f5 = llvm.RuntimeObject.from_type(llvm.DType.i32().array(7))
            f6 = llvm.RuntimeObject.from_type(llvm.DType.i32().array(7))
            for j in range(7):
                f3.set_int32_at(j, i + 2 + j)
                f4.set_int32_at(j, i + 12 + j)
                f5.set_int32_at(j, i + 22 + j)
                f6.set_int32_at(j, i + 32 + j)
            sf1.set_object("field_3", f3)
            sf1.set_object("field_4", f4)
            sf1.set_object("field_5", f5)
            sf1.set_object("field_6", f6)
            struct_obj.set_object("struct_field_1", sf1)

            sf2 = new_inner()
            sf2.set_int32("field_2", 100 * i + 1)
            sf2.set_int32("field_3a", 100 * i + 900)
            sf2.set_int32("field_8", 100 * i + 4900)
            f3 = llvm.RuntimeObject.from_type(llvm.DType.i32().array(7))
            f4 = llvm.RuntimeObject.from_type(llvm.DType.i32().array(7))
            f5 = llvm.RuntimeObject.from_type(llvm.DType.i32().array(7))
            f6 = llvm.RuntimeObject.from_type(llvm.DType.i32().array(7))
            for j in range(7):
                f3.set_int32_at(j, i + 200 + j)
                f4.set_int32_at(j, i + 1200 + j)
                f5.set_int32_at(j, i + 2200 + j)
                f6.set_int32_at(j, i + 3200 + j)
            sf2.set_object("field_3", f3)
            sf2.set_object("field_4", f4)
            sf2.set_object("field_5", f5)
            sf2.set_object("field_6", f6)
            struct_obj.set_object("struct_field_2", sf2)

            sf3 = new_inner()
            sf3.freeze()
            self.assertTrue(sf3.is_frozen())
            struct_obj.set_object("struct_field_3", sf3)
            struct_obj.set_object("struct_field_4", new_inner())
            sf5 = new_inner()
            struct_obj.set_object("struct_field_5", sf5)
            sf6 = new_inner()
            struct_obj.set_object("struct_field_6", sf6)
            sf7 = new_inner()
            struct_obj.set_object("struct_field_7", sf7)

            arr1 = llvm.RuntimeObject.from_type(inner_def.ref().array(7))
            arr2 = llvm.RuntimeObject.from_type(inner_def.ref().array(7))
            for j in range(7):
                arr1.set_object_at(j, new_inner())
                arr2.set_object_at(j, new_inner())
            struct_obj.set_object("struct_arr_field_1", arr1)
            struct_obj.set_object("struct_arr_field_2", arr2)

            args = llvm.RuntimeObject.from_type(outer_args_def)
            args.set_object("arg1", struct_obj)
            args.freeze()
            fn.bind(args).on_event()

            sf4 = struct_obj.get_object("struct_field_4")
            compare_st(sf3, sf1)
            compare_st(sf4, sf2)
            compare_st(sf5, sf1)
            compare_st(sf6, sf2)
            compare_st(sf7, sf1)
            for idx in (0, 2, 4, 6):
                compare_st(arr1.get_object_at(idx), sf1)
            for idx in (1, 3, 5):
                compare_st(arr1.get_object_at(idx), sf2)
            for idx in (0, 2, 4, 6):
                compare_st(arr2.get_object_at(idx), sf2)
            for idx in (1, 3, 5):
                compare_st(arr2.get_object_at(idx), sf1)


    def test_mk_struct_caches_identical_calls(self):
        # Port of LLVM_CODEGEN_OBJECT.mk_struct_caches_identical_calls.
        # Two structurally-identical mk_struct calls must produce equal
        # DTypes (covered by the c_shim's lb_dtype_eq).
        a = llvm.DType.mk_struct("widget", [
            llvm.DType.i32("x"),
            llvm.DType.f64("y"),
        ])
        b = llvm.DType.mk_struct("widget", [
            llvm.DType.i32("x"),
            llvm.DType.f64("y"),
        ])
        self.assertEqual(a, b)

    def test_mk_struct_same_name_distinct_fields_not_cached(self):
        # Port of LLVM_CODEGEN_OBJECT.mk_struct_same_name_distinct_fields_not_cached.
        # Same struct name + different field types must NOT collide.
        a = llvm.DType.mk_struct("clashing", [
            llvm.DType.i32("x"),
            llvm.DType.i32("y"),
        ])
        b = llvm.DType.mk_struct("clashing", [
            llvm.DType.i32("x"),
            llvm.DType.f64("y"),
        ])
        self.assertNotEqual(a, b)


    def test_multi_cursor_def(self):
        ARRAY_SIZE = 10
        OUTER_ITERS = 10

        @llvm.struct_type("record_mcd")
        class record_ft:
            a: llvm.DType.f64
            b: llvm.DType.f64
            c: llvm.DType.f64
            sum: llvm.DType.f64
            product: llvm.DType.f64
            pair_sum_ab: llvm.DType.f64
            pair_sum_bc: llvm.DType.f64
            pair_sum_ac: llvm.DType.f64
            pair_prod_ab: llvm.DType.f64
            pair_prod_bc: llvm.DType.f64
            pair_prod_ac: llvm.DType.f64

        record_ptr = record_ft.ref()
        records_arr = record_ptr.array(ARRAY_SIZE, "records_arr")
        fn_ft = llvm.DType.fn()

        @llvm.struct_type("args_mcd")
        class ctx_type:
            records: records_arr.ref
            idx: llvm.DType.i32
            iter_fn_ptr: fn_ft.ref

        jit = llvm.Executor(ctx_type)

        cursor_iter = llvm.Cursor("dummy_iter_mcd", ctx_type)

        @llvm.cursor_module(jit, cursor_iter, finalize=False)
        def _build_iter(mod):
            iter_fn = mod.create_function("compute_fn_iter_mcd")
            with llvm.FunctionContext(iter_fn):
                c = llvm.Value.context()
                records = c["records"]
                idx = c["idx"].load()
                rec = records[idx]
                a = rec["a"].load()
                b = rec["b"].load()
                cc = rec["c"].load()
                rec["sum"].store(a + b + cc)
                rec["product"].store(a * b * cc)
                rec["pair_sum_ab"].store(a + b)
                rec["pair_sum_bc"].store(b + cc)
                rec["pair_sum_ac"].store(a + cc)
                rec["pair_prod_ab"].store(a * b)
                rec["pair_prod_bc"].store(b * cc)
                rec["pair_prod_ac"].store(a * cc)
                new_idx = idx - llvm.Value.from_int32(1)
                c["idx"].store(new_idx)
                iter_fn.lazy_call_fn(new_idx.gt(llvm.Value.from_int32(-1)))
                llvm.FunctionContext.do_return(0)
            iter_fn.verify()

        pkg_iter = llvm.Package(ctx_type)
        pkg_iter.add(cursor_iter)
        h1 = jit.add_package_tracked(pkg_iter)
        self.assertTrue(h1.is_valid())

        cursor_compute = llvm.Cursor("dummy_compute_mcd", ctx_type)

        @llvm.cursor_module(jit, cursor_compute, finalize=False)
        def _build_compute():
            @llvm.module_fn(jit)
            def compute_fn_mcd(ctx):
                ctx["idx"].store(llvm.Value.from_int32(ARRAY_SIZE - 1))
                ctx["iter_fn_ptr"].call_fn()

        pkg_compute = llvm.Package(ctx_type)
        pkg_compute.add(cursor_compute)
        h2 = jit.add_package_tracked(pkg_compute)
        self.assertTrue(h2.is_valid())

        ns = jit.get_global_namespace()
        args_struct = ns.struct_info("args_mcd")
        compute_fn = ns.event_fn_info("compute_fn_mcd")
        compute_fn_iter = ns.event_fn_info("compute_fn_iter_mcd")
        self.assertFalse(args_struct._has_error())
        self.assertFalse(compute_fn._has_error())
        self.assertFalse(compute_fn_iter._has_error())

        def iter_proxy(rt_obj):
            return compute_fn_iter.bind(rt_obj).on_event()

        def sample(outer, k):
            base = float(outer) + 0.1 * float(k)
            return (1.0 + 0.5 * base, -2.0 + 0.25 * base, 3.0 - 0.1 * base)

        for it in range(OUTER_ITERS):
            args = llvm.RuntimeObject.from_type(args_struct)
            args.allocate()
            recs = args.get_object("records")
            self.assertEqual(recs.num_elements(), ARRAY_SIZE)
            inputs = []
            for k in range(ARRAY_SIZE):
                t = sample(it, k)
                inputs.append(t)
                rec = recs.get_object_at(k)
                rec.set_float64("a", t[0])
                rec.set_float64("b", t[1])
                rec.set_float64("c", t[2])
                for fname in ("sum", "product", "pair_sum_ab", "pair_sum_bc",
                              "pair_sum_ac", "pair_prod_ab", "pair_prod_bc",
                              "pair_prod_ac"):
                    rec.set_float64(fname, 0.0)
            args.set_fn("iter_fn_ptr", iter_proxy)
            args.freeze()

            compute_fn.bind(args).on_event()
            for k in range(ARRAY_SIZE):
                a, b, cc = inputs[k]
                rec = recs.get_object_at(k)
                self.assertAlmostEqual(rec.get_float64("sum"), a + b + cc)
                self.assertAlmostEqual(rec.get_float64("product"), a * b * cc)
                self.assertAlmostEqual(rec.get_float64("pair_sum_ab"), a + b)
                self.assertAlmostEqual(rec.get_float64("pair_sum_bc"), b + cc)
                self.assertAlmostEqual(rec.get_float64("pair_sum_ac"), a + cc)
                self.assertAlmostEqual(rec.get_float64("pair_prod_ab"), a * b)
                self.assertAlmostEqual(rec.get_float64("pair_prod_bc"), b * cc)
                self.assertAlmostEqual(rec.get_float64("pair_prod_ac"), a * cc)

    def test_raw_host_object_callback(self):
        ARRAY_SIZE = 10
        OUTER_ITERS = 10

        @llvm.struct_type("record_raw")
        class record_ft:
            a: llvm.DType.f64
            b: llvm.DType.f64
            c: llvm.DType.f64
            sum: llvm.DType.f64
            product: llvm.DType.f64
            pair_sum_ab: llvm.DType.f64
            pair_sum_bc: llvm.DType.f64
            pair_sum_ac: llvm.DType.f64
            pair_prod_ab: llvm.DType.f64
            pair_prod_bc: llvm.DType.f64
            pair_prod_ac: llvm.DType.f64

        record_ptr = record_ft.ref()
        records_arr = record_ptr.array(ARRAY_SIZE, "records_arr")
        fn_ft = llvm.DType.fn()

        @llvm.struct_type("args_raw")
        class ctx_type:
            records: records_arr.ref
            idx: llvm.DType.i32
            iter_fn_ptr: fn_ft.ref

        jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor("dummy_compute_raw", ctx_type)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def compute_fn_raw(ctx):
                ctx["idx"].store(llvm.Value.from_int32(ARRAY_SIZE - 1))
                ctx["iter_fn_ptr"].call_fn()

        ns = jit.get_global_namespace()
        args_struct = ns.struct_info("args_raw")
        compute_fn = ns.event_fn_info("compute_fn_raw")

        def raw_iter_callback(rt_obj):
            idx = rt_obj.get_int32("idx")
            records = rt_obj.get_object("records")
            rec = records.get_object_at(idx)
            a = rec.get_float64("a")
            b = rec.get_float64("b")
            c = rec.get_float64("c")
            rec.set_float64("sum", a + b + c)
            rec.set_float64("product", a * b * c)
            rec.set_float64("pair_sum_ab", a + b)
            rec.set_float64("pair_sum_bc", b + c)
            rec.set_float64("pair_sum_ac", a + c)
            rec.set_float64("pair_prod_ab", a * b)
            rec.set_float64("pair_prod_bc", b * c)
            rec.set_float64("pair_prod_ac", a * c)
            nxt = idx - 1
            rt_obj.set_int32("idx", nxt)
            if nxt > -1:
                return raw_iter_callback(rt_obj)
            return 0

        def sample(outer, k):
            base = float(outer) + 0.1 * float(k)
            return (1.0 + 0.5 * base, -2.0 + 0.25 * base, 3.0 - 0.1 * base)

        for it in range(OUTER_ITERS):
            args = llvm.RuntimeObject.from_type(args_struct)
            args.allocate()
            recs = args.get_object("records")
            self.assertEqual(recs.num_elements(), ARRAY_SIZE)
            inputs = []
            for k in range(ARRAY_SIZE):
                t = sample(it, k)
                inputs.append(t)
                rec = recs.get_object_at(k)
                rec.set_float64("a", t[0])
                rec.set_float64("b", t[1])
                rec.set_float64("c", t[2])
                for fname in ("sum", "product", "pair_sum_ab", "pair_sum_bc",
                              "pair_sum_ac", "pair_prod_ab", "pair_prod_bc",
                              "pair_prod_ac"):
                    rec.set_float64(fname, 0.0)
            args.set_fn("iter_fn_ptr", raw_iter_callback)
            args.freeze()

            compute_fn.bind(args).on_event()
            for k in range(ARRAY_SIZE):
                a, b, cc = inputs[k]
                rec = recs.get_object_at(k)
                self.assertAlmostEqual(rec.get_float64("sum"), a + b + cc)
                self.assertAlmostEqual(rec.get_float64("product"), a * b * cc)
                self.assertAlmostEqual(rec.get_float64("pair_sum_ab"), a + b)
                self.assertAlmostEqual(rec.get_float64("pair_sum_bc"), b + cc)
                self.assertAlmostEqual(rec.get_float64("pair_sum_ac"), a + cc)
                self.assertAlmostEqual(rec.get_float64("pair_prod_ab"), a * b)
                self.assertAlmostEqual(rec.get_float64("pair_prod_bc"), b * cc)
                self.assertAlmostEqual(rec.get_float64("pair_prod_ac"), a * cc)

    def test_struct_type_field_group(self):
        # field_group splices a generator-produced run of fields into a
        # @struct_type, at the position of its placeholder annotation.
        @llvm.struct_type("fg_struct")
        class fg_struct:
            header: llvm.DType.i32
            _cells: llvm.field_group(
                llvm.DType.i32(f"field_{i}") for i in range(1, 6))
            footer: llvm.DType.i32

        self.assertEqual(fg_struct.num_fields(), 7)
        expected = {"header": 0, "field_1": 1, "field_2": 2, "field_3": 3,
                    "field_4": 4, "field_5": 5, "footer": 6}
        for name, idx in expected.items():
            self.assertEqual(fg_struct.field_index(name), idx)
            self.assertEqual(fg_struct.field_offset(idx), idx * 4)

        # (name, factory) pair form, via a zero-arg callable producer.
        @llvm.struct_type("fg_pairs")
        class fg_pairs:
            _rows: llvm.field_group(
                lambda: [(f"row_{i}", llvm.DType.f64) for i in range(3)])

        self.assertEqual(fg_pairs.num_fields(), 3)
        for i in range(3):
            self.assertEqual(fg_pairs.field_index(f"row_{i}"), i)
            self.assertEqual(fg_pairs.field_offset(i), i * 8)


if __name__ == "__main__":
    unittest.main()
