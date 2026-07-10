"""Port of `src/unit_tests/test_llvm_jit_api.x.cpp` (9 tests)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm


def _test_callback_fn(_rt_obj):
    return 42


MAT_SIZE = 5


def _inner_struct_ft():
    @llvm.struct_type("inner_struct")
    class _S:
        field_1: llvm.DType.i32
        field_2: llvm.DType.i32
        field_3: llvm.DType.i32
        field_4: llvm.DType.i32
        field_5: llvm.DType.bool
    return _S


def _outer_struct_for_inner(inner_ft, extra_arr_fields=None):
    fields = [llvm.DType.i32(f"inner_field_{i}") for i in range(1, 6)]
    fields.append(inner_ft.ref("inner_field_6"))
    fields.append(llvm.DType.i32("inner_field_7"))
    fields.append(llvm.DType.i32("inner_field_8"))
    fields.append(inner_ft.ref("inner_field_9"))
    fields.append(llvm.DType.i32("inner_field_10"))
    if extra_arr_fields is not None:
        for n, t in extra_arr_fields:
            fields.append(t.ref(n))
    return llvm.DType.mk_struct("outer_struct", fields)


class TestJitApi(unittest.TestCase):
    def test_hello_api(self):
        @llvm.struct_type
        class args:
            field_1: llvm.DType.i32
            field_2: llvm.DType.i32
            field_3: llvm.DType.i32
            field_4: llvm.DType.i32
            field_5: llvm.DType.bool

        jit = llvm.Executor(args)
        cursor = llvm.Cursor("jit_api_v1", args)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def test_fn(ctx):
                ctx["field_3"].store(ctx["field_1"].load())
                ctx["field_4"].store(ctx["field_2"].load())
                ctx["field_5"].store(llvm.Value.from_bool(True))

        ns = jit.get_global_namespace()
        args = ns.struct_info("args")
        test_fn = ns.event_fn_info("test_fn")
        self.assertEqual(args.num_fields(), 5)
        for i in range(10):
            obj = llvm.RuntimeObject.from_type(args)
            obj.set_int32("field_1", i)
            obj.set_int32("field_2", i + 1)
            obj.set_int32("field_3", i + 2)
            obj.set_int32("field_4", i + 3)
            obj.freeze()
            test_fn.bind(obj).on_event()
            self.assertEqual(obj.get_int32("field_1"), i)
            self.assertEqual(obj.get_int32("field_2"), i + 1)
            self.assertEqual(obj.get_int32("field_3"), i)
            self.assertEqual(obj.get_int32("field_4"), i + 1)

    def _inner_struct_body(self, ctx, has_arrays):
        arg_inner = ctx["arg_inner"]
        arg_outer = ctx["arg_outer"]
        inner_f6 = arg_outer["inner_field_6"]
        for fname in ("field_1", "field_2", "field_3", "field_4"):
            inner_f6.field(fname).store(arg_inner.field(fname).load())
            arg_outer.field(f"inner_{fname}").store(arg_inner.field(fname).load())
        inner_f6["field_5"].store(llvm.Value.from_bool(True))
        arg_inner["field_3"].store(arg_inner["field_1"].load())
        arg_inner["field_4"].store(arg_inner["field_2"].load())
        inner_f9 = arg_outer["inner_field_9"]
        for fname in ("field_1", "field_2", "field_3", "field_4"):
            inner_f9.field(fname).store(arg_inner.field(fname).load())
        if has_arrays:
            inner_f11 = arg_outer["inner_field_11"]
            inner_f12 = arg_outer["inner_field_12"]
            for i in range(5):
                inner_f12[i].store(inner_f11[i].load())
        inner_f9["field_5"].store(llvm.Value.from_bool(True))
        arg_inner["field_5"].store(llvm.Value.from_bool(True))

    def test_inner_struct(self):
        inner_ft = _inner_struct_ft()
        outer_ft = _outer_struct_for_inner(inner_ft)

        @llvm.struct_type
        class args:
            arg_inner: inner_ft.ref
            arg_outer: outer_ft.ref

        jit = llvm.Executor(args)
        cursor = llvm.Cursor("jit_api_v2", args)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def test_fn(ctx):
                self._inner_struct_body(ctx, has_arrays=False)

        ns = jit.get_global_namespace()
        args = ns.struct_info("args")
        outer = ns.struct_info("outer_struct")
        inner = ns.struct_info("inner_struct")
        test_fn = ns.event_fn_info("test_fn")
        self.assertEqual(args.num_fields(), 2)
        self.assertEqual(outer.num_fields(), 10)
        self.assertEqual(inner.num_fields(), 5)
        for i in range(10):
            inner_obj = llvm.RuntimeObject.from_type(inner)
            inner_obj_pre = llvm.RuntimeObject.from_type(inner)
            outer_obj = llvm.RuntimeObject.from_type(outer)
            args_obj = llvm.RuntimeObject.from_type(args)
            for o in (inner_obj, inner_obj_pre):
                o.set_int32("field_1", i)
                o.set_int32("field_2", i + 1)
                o.set_int32("field_3", i + 2)
                o.set_int32("field_4", i + 3)
                o.freeze()
            outer_obj.allocate()
            f6 = outer_obj.get_object("inner_field_6")
            f9 = outer_obj.get_object("inner_field_9")
            outer_obj.freeze()
            args_obj.set_object("arg_inner", inner_obj)
            args_obj.set_object("arg_outer", outer_obj)
            args_obj.freeze()
            test_fn.bind(args_obj).on_event()
            self.assertEqual(inner_obj.get_int32("field_1"),
                             inner_obj.get_int32("field_3"))
            self.assertEqual(inner_obj.get_int32("field_2"),
                             inner_obj.get_int32("field_4"))
            for fname in ("field_1", "field_2", "field_3", "field_4"):
                self.assertEqual(inner_obj_pre.get_int32(fname), f6.get_int32(fname))
                self.assertEqual(inner_obj_pre.get_int32(fname), f9.get_int32(fname))
            self.assertTrue(inner_obj.get_bool("field_5"))

    def test_array_basic_1d(self):
        inner_ft = _inner_struct_ft()
        int32_ft = llvm.DType.i32("elem")
        arr5_ft = int32_ft.array(5, "arr")
        outer_ft = _outer_struct_for_inner(inner_ft, extra_arr_fields=[
            ("inner_field_11", arr5_ft), ("inner_field_12", arr5_ft),
        ])

        @llvm.struct_type
        class args:
            arg_inner: inner_ft.ref
            arg_outer: outer_ft.ref

        jit = llvm.Executor(args)
        cursor = llvm.Cursor("jit_api_v3", args)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def big_struct_test_fn(ctx):
                self._inner_struct_body(ctx, has_arrays=True)

        ns = jit.get_global_namespace()
        args = ns.struct_info("args")
        outer = ns.struct_info("outer_struct")
        inner = ns.struct_info("inner_struct")
        test_fn = ns.event_fn_info("big_struct_test_fn")
        self.assertEqual(args.num_fields(), 2)
        self.assertEqual(outer.num_fields(), 12)
        self.assertEqual(inner.num_fields(), 5)
        for i in range(30):
            inner_obj = llvm.RuntimeObject.from_type(inner)
            inner_obj_pre = llvm.RuntimeObject.from_type(inner)
            outer_obj = llvm.RuntimeObject.from_type(outer)
            args_obj = llvm.RuntimeObject.from_type(args)
            for o in (inner_obj, inner_obj_pre):
                o.set_int32("field_1", i)
                o.set_int32("field_2", i + 1)
                o.set_int32("field_3", i + 2)
                o.set_int32("field_4", i + 3)
                o.freeze()
            outer_obj.allocate()
            f6 = outer_obj.get_object("inner_field_6")
            f9 = outer_obj.get_object("inner_field_9")
            f11 = outer_obj.get_object("inner_field_11")
            for k in range(5):
                f11.set_int32_at(k, k * 10)
            outer_obj.freeze()
            args_obj.set_object("arg_inner", inner_obj)
            args_obj.set_object("arg_outer", outer_obj)
            args_obj.freeze()
            test_fn.bind(args_obj).on_event()
            self.assertEqual(inner_obj.get_int32("field_1"),
                             inner_obj.get_int32("field_3"))
            self.assertEqual(inner_obj.get_int32("field_2"),
                             inner_obj.get_int32("field_4"))
            for fname in ("field_1", "field_2", "field_3", "field_4"):
                self.assertEqual(inner_obj_pre.get_int32(fname), f6.get_int32(fname))
                self.assertEqual(inner_obj_pre.get_int32(fname), f9.get_int32(fname))
            self.assertTrue(inner_obj.get_bool("field_5"))

    def test_full_test(self):
        int32_ft = llvm.DType.i32("elem")
        arr5_ft = int32_ft.array(5, "arr")
        arr5_ptr_ft = arr5_ft.ref("arr_ptr")
        arr2d_ft = arr5_ptr_ft.array(5, "arr2d")

        @llvm.struct_type
        class outer_struct:
            inner_field_1: llvm.DType.i32
            inner_field_2: arr5_ft.ref
            inner_field_3: arr2d_ft.ref

        jit = llvm.Executor(outer_struct)
        cursor = llvm.Cursor("jit_api_2D_arr", outer_struct)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def test_fn(arg_outer):
                f2 = arg_outer["inner_field_2"]
                f3 = arg_outer["inner_field_3"]
                for i in range(5):
                    src = f3[1][i].load()
                    f2[i].store(src)
                    f3[3][i].store(src)

        ns = jit.get_global_namespace()
        outer = ns.struct_info("outer_struct")
        test_fn = ns.event_fn_info("test_fn")
        self.assertEqual(outer.num_fields(), 3)
        for _i in range(100):
            obj = llvm.RuntimeObject.from_type(outer)
            obj.allocate()
            field_2 = obj.get_object("inner_field_2")
            field_3 = obj.get_object("inner_field_3")
            for i in range(5):
                arr = field_3.get_object_at(i)
                for j in range(5):
                    arr.set_int32_at(j, i * j * 10)
            field_3.freeze()
            obj.freeze()
            test_fn.bind(obj).on_event()
            src_arr = field_3.get_object_at(1)
            dst_arr = field_3.get_object_at(3)
            for k in range(5):
                self.assertEqual(src_arr.get_int32_at(k), field_2.get_int32_at(k))
                self.assertEqual(src_arr.get_int32_at(k), dst_arr.get_int32_at(k))

    def test_fn_pointer(self):
        fn_ft = llvm.DType.fn()

        @llvm.struct_type
        class fn_ptr_args:
            fn_ptr_field: fn_ft.ref
            result: llvm.DType.i32

        jit = llvm.Executor(fn_ptr_args)
        cursor = llvm.Cursor("jit_api_fn_ptr", fn_ptr_args)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def call_fn_ptr(ctx):
                fn_ptr_val = ctx["fn_ptr_field"]
                call_result = fn_ptr_val.call_fn()
                ctx["result"].store(call_result)

        ns = jit.get_global_namespace()
        args_def = ns.struct_info("fn_ptr_args")
        call_fn_ptr = ns.event_fn_info("call_fn_ptr")
        self.assertEqual(args_def.num_fields(), 2)
        fn_field = args_def.field(args_def.field_index("fn_ptr_field"))
        self.assertTrue(fn_field.is_ref())
        self.assertTrue(fn_field.inner_type().is_fn())
        for _i in range(10):
            obj = llvm.RuntimeObject.from_type(args_def)
            obj.set_fn("fn_ptr_field", _test_callback_fn)
            obj.set_int32("result", 0)
            obj.freeze()
            call_fn_ptr.bind(obj).on_event()
            self.assertEqual(obj.get_int32("result"), 42)

    def test_fn_pointer_python_callback(self):
        import gc

        fn_ft = llvm.DType.fn()

        @llvm.struct_type
        class py_cb_args:
            in_val:  llvm.DType.i32
            out_val: llvm.DType.i32
            cb:      fn_ft.ref

        jit = llvm.Executor(py_cb_args)
        cursor = llvm.Cursor("py_cb_test", py_cb_args)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def dispatch_fn(ctx):
                ctx["cb"].call_fn()

        ns = jit.get_global_namespace()
        args_def = ns.struct_info("py_cb_args")
        dispatch_fn = ns.event_fn_info("dispatch_fn")

        self.assertEqual(args_def.field_offset(args_def.field_index("in_val")),  0)
        self.assertEqual(args_def.field_offset(args_def.field_index("out_val")), 4)

        def _build_obj(in_val: int) -> "llvm.RuntimeObject":
            def py_handler(rt_obj: "llvm.RuntimeObject") -> int:
                x = rt_obj.get_int32("in_val")
                rt_obj.set_int32("out_val", x * 3 + 7)
                return 0

            o = llvm.RuntimeObject.from_type(args_def)
            o.set_int32("in_val", in_val)
            o.set_int32("out_val", 0)
            o.set_fn("cb", py_handler)
            return o

        for x in [0, 1, 11, -3, 100]:
            obj = _build_obj(x)
            # Force GC to make sure nothing other than the
            # _fn_callbacks pin is keeping the callback alive.
            gc.collect()
            obj.freeze()
            self.assertEqual(0, dispatch_fn.bind(obj).on_event())
            self.assertEqual(obj.get_int32("out_val"), x * 3 + 7)

    def test_api_pointer_indirection(self):
        i32_type = llvm.DType.i32("int_natural")
        int_arr_type = i32_type.array(MAT_SIZE, "int_arr")
        int_arr_ptr_type = int_arr_type.ref("int_arr_ptr")
        int_arr_ptr2_type = int_arr_ptr_type.ref("int_arr_ptr2")
        int_arr_ptr3_type = int_arr_ptr2_type.ref("int_arr_ptr3")
        shallow_arr_type = int_arr_type.ref("indirect").ref("shallow")
        @llvm.struct_type("l2_config")
        class config_l2_ft:
            field_1: llvm.DType.i32
            shallow: int_arr_type.ref("indirect").ref
            field_2: llvm.DType.i32
            deep_fake: shallow_arr_type.ref
            field_3: llvm.DType.i32
            deep_real: shallow_arr_type.ref
            field_4: llvm.DType.i32

        @llvm.struct_type("config")
        class config_type:
            field_1: llvm.DType.i32
            field_2: llvm.DType.i32
            ptr_1d: int_arr_type.ref
            ptr_2d: int_arr_ptr_type.ref
            ptr_3d: int_arr_ptr2_type.ref
            ptr_4d: int_arr_ptr3_type.ref
            config_l2: config_l2_ft.ref
        ctx_obj = llvm.RuntimeObject.from_type(config_type)

        int_arr = llvm.RuntimeObject.from_type(int_arr_type)
        int_arr.set_int32_at(0, 1)
        int_arr.set_int32_at(1, 12)
        int_arr.set_int32_at(2, 123)
        int_arr.set_int32_at(3, 1234)
        int_arr.set_int32_at(4, 12345)
        ctx_obj.set_object("ptr_1d", int_arr)

        int_ptr_arr = llvm.RuntimeObject.from_type(int_arr_ptr_type)
        int_arr_b = llvm.RuntimeObject.from_type(int_arr_type)
        int_arr_b.set_int32_at(0, 2)
        int_arr_b.set_int32_at(1, 23)
        int_arr_b.set_int32_at(2, 234)
        int_arr_b.set_int32_at(3, 2345)
        int_arr_b.set_int32_at(4, 23456)
        int_ptr_arr.assign(int_arr_b)
        int_ptr_arr.freeze()
        ctx_obj.set_object("ptr_2d", int_ptr_arr)

        int_ptr2_arr = llvm.RuntimeObject.from_type(int_arr_ptr2_type)
        int_arr_c = llvm.RuntimeObject.from_type(int_arr_type)
        int_arr_c.set_int32_at(0, 12)
        int_arr_c.set_int32_at(1, 123)
        int_arr_c.set_int32_at(2, 1234)
        int_arr_c.set_int32_at(3, 12345)
        int_arr_c.set_int32_at(4, 123456)
        int_ptr_arr_2 = llvm.RuntimeObject.from_type(int_arr_ptr2_type.inner_type())
        int_ptr_arr_2.assign(int_arr_c)
        int_ptr2_arr.assign(int_ptr_arr_2)
        int_ptr2_arr.freeze()
        ctx_obj.set_object("ptr_3d", int_ptr2_arr)

        int_ptr3_arr = llvm.RuntimeObject.from_type(int_arr_ptr3_type)
        int_arr_d = llvm.RuntimeObject.from_type(int_arr_type)
        int_arr_d.set_int32_at(0, 312)
        int_arr_d.set_int32_at(1, 3123)
        int_arr_d.set_int32_at(2, 31234)
        int_arr_d.set_int32_at(3, 312345)
        int_arr_d.set_int32_at(4, 3123456)
        int_ptr_arr_3 = llvm.RuntimeObject.from_type(
            int_arr_ptr3_type.inner_type().inner_type())
        int_ptr_arr_3.assign(int_arr_d)
        int_ptr2_arr_3 = llvm.RuntimeObject.from_type(int_arr_ptr3_type.inner_type())
        int_ptr2_arr_3.assign(int_ptr_arr_3)
        int_ptr3_arr.assign(int_ptr2_arr_3)
        int_ptr3_arr.freeze()
        ctx_obj.set_object("ptr_4d", int_ptr3_arr)

        l2 = llvm.RuntimeObject.from_type(config_l2_ft)
        l2.set_int32("field_1", 321)
        l2.set_int32("field_2", 321321)
        l2.set_int32("field_3", 333333)
        l2.set_int32("field_4", 222222)

        int_arr_e = llvm.RuntimeObject.from_type(int_arr_type)
        int_arr_e.set_int32_at(0, 9)
        int_arr_e.set_int32_at(1, 99)
        int_arr_e.set_int32_at(2, 999)
        int_arr_e.set_int32_at(3, 9999)
        int_arr_e.set_int32_at(4, 99999)
        ptr1 = llvm.RuntimeObject.from_type(int_arr_type.ref("ptr"))
        ptr1.assign(int_arr_e)
        ptr2 = llvm.RuntimeObject.from_type(ptr1.type().ref("ptr"))
        ptr2.assign(ptr1)
        l2.set_object("shallow", ptr1)
        l2.set_object("deep_fake", ptr2)

        int_arr_f = llvm.RuntimeObject.from_type(int_arr_type)
        int_arr_f.set_int32_at(0, 8)
        int_arr_f.set_int32_at(1, 88)
        int_arr_f.set_int32_at(2, 888)
        int_arr_f.set_int32_at(3, 8888)
        int_arr_f.set_int32_at(4, 88888)
        ptr1b = llvm.RuntimeObject.from_type(int_arr_type.ref("ptr"))
        ptr1b.assign(int_arr_f)
        ptr2b = llvm.RuntimeObject.from_type(ptr1b.type().ref("ptr"))
        ptr2b.assign(ptr1b)
        l2.set_object("deep_real", ptr2b)
        l2.freeze()
        ctx_obj.set_object("config_l2", l2)
        ctx_obj.freeze()

        got = ctx_obj.get_object("ptr_1d")
        for i, v in enumerate([1, 12, 123, 1234, 12345]):
            self.assertEqual(got.get_int32_at(i), v)
        got = ctx_obj.get_object("ptr_2d").deref()
        for i, v in enumerate([2, 23, 234, 2345, 23456]):
            self.assertEqual(got.get_int32_at(i), v)
        got = ctx_obj.get_object("ptr_3d").deref().deref()
        for i, v in enumerate([12, 123, 1234, 12345, 123456]):
            self.assertEqual(got.get_int32_at(i), v)
        ctx_obj.get_object("ptr_4d").deref().deref().deref()

        l2_got = ctx_obj.get_object("config_l2")
        self.assertEqual(l2_got.get_int32("field_1"), 321)
        self.assertEqual(l2_got.get_int32("field_2"), 321321)
        self.assertEqual(l2_got.get_int32("field_3"), 333333)
        self.assertEqual(l2_got.get_int32("field_4"), 222222)
        arr_s = l2_got.get_object("shallow").deref()
        for i, v in enumerate([9, 99, 999, 9999, 99999]):
            self.assertEqual(arr_s.get_int32_at(i), v)
        arr_df = l2_got.get_object("deep_fake").deref().deref()
        for i, v in enumerate([9, 99, 999, 9999, 99999]):
            self.assertEqual(arr_df.get_int32_at(i), v)
        arr_dr = l2_got.get_object("deep_real").deref().deref()
        for i, v in enumerate([8, 88, 888, 8888, 88888]):
            self.assertEqual(arr_dr.get_int32_at(i), v)
        self.assertTrue(ctx_obj.is_frozen())

    def test_simple_object_allocation(self):
        i32_type = llvm.DType.i32("int_natural")
        int_arr_type = i32_type.array(MAT_SIZE, "int_arr")
        @llvm.struct_type("config")
        class config_type:
            field_1: llvm.DType.i32
            field_2: llvm.DType.i32
            field_3: llvm.DType.i32
            field_4: llvm.DType.i32

        @llvm.struct_type("mat_add_ctx_layout")
        class ctx_type:
            config1: config_type.ref
            arr1: int_arr_type.ref
            arr2: int_arr_type.ref
            arr3: int_arr_type.ref
            config2: config_type.ref
        ctx_obj = llvm.RuntimeObject.from_type(ctx_type)
        arr1 = llvm.RuntimeObject.from_type(int_arr_type)
        arr1.set_int32_at(0, 10)
        arr1.set_int32_at(1, 100)
        arr1.set_int32_at(2, 1000)
        ctx_obj.set_object("arr1", arr1)
        ctx_obj.set_object("arr2", arr1)
        ctx_obj.set_object("arr3", arr1)
        config1 = llvm.RuntimeObject.from_type(config_type)
        config2 = llvm.RuntimeObject.from_type(config_type)
        for i in range(1, 5):
            config1.set_int32(f"field_{i}", i * 10)
            config2.set_int32(f"field_{i}", i * 1000)
        ctx_obj.set_object("config1", config1)
        ctx_obj.set_object("config2", config2)
        ctx_obj.freeze()
        for arr in (ctx_obj.get_object("arr1"), ctx_obj.get_object("arr2"),
                    ctx_obj.get_object("arr3")):
            self.assertEqual(arr.get_int32_at(0), 10)
            self.assertEqual(arr.get_int32_at(1), 100)
            self.assertEqual(arr.get_int32_at(2), 1000)
        c1 = ctx_obj.get_object("config1")
        c2 = ctx_obj.get_object("config2")
        for i in range(1, 5):
            self.assertEqual(c1.get_int32(f"field_{i}"), i * 10)
            self.assertEqual(c2.get_int32(f"field_{i}"), i * 1000)

    def test_recursive_object_allocation(self):
        i32_type = llvm.DType.i32("int_natural")
        int_arr_type = i32_type.array(MAT_SIZE, "int_arr")
        int_2d_arr_type = int_arr_type.ref().array(MAT_SIZE, "2d")
        @llvm.struct_type("config")
        class config_type:
            field_1: llvm.DType.i32
            field_2: llvm.DType.i32
            field_3: llvm.DType.i32
            field_4: llvm.DType.i32

        @llvm.struct_type("mat_add_ctx_layout")
        class ctx_type:
            config1: config_type.ref
            arr1: int_arr_type.ref
            arr2: int_arr_type.ref
            arr3: int_2d_arr_type.ref
            arr4: int_2d_arr_type.ref
            config2: config_type.ref("indirect").ref
        ctx_obj = llvm.RuntimeObject.from_type(ctx_type)
        ctx_obj.allocate()
        ctx_obj.freeze()
        arr1 = ctx_obj.get_object("arr1")
        arr1.set_int32_at(0, 10)
        arr1.set_int32_at(1, 100)
        arr1.set_int32_at(2, 1000)
        c1 = ctx_obj.get_object("config1")
        c2 = ctx_obj.get_object("config2").deref()
        for i in range(1, 5):
            c1.set_int32(f"field_{i}", i * 10)
            c2.set_int32(f"field_{i}", i * 1000)
        for i in range(MAT_SIZE):
            ctx_obj.get_object("arr1").set_int32_at(i, 5 * i)
            ctx_obj.get_object("arr2").set_int32_at(i, 6 * i)
            ctx_obj.get_object("arr3").get_object_at(i).set_int32_at(i, 7 * i)
            ctx_obj.get_object("arr4").get_object_at(i).set_int32_at(i, 8 * i)
        a1 = ctx_obj.get_object("arr1")
        a2 = ctx_obj.get_object("arr2")
        for i in range(MAT_SIZE):
            self.assertEqual(a1.get_int32_at(i), 5 * i)
            self.assertEqual(a2.get_int32_at(i), 6 * i)
        a3 = ctx_obj.get_object("arr3")
        self.assertEqual(a3.get_object_at(1).get_int32_at(1), 7)
        self.assertEqual(a3.get_object_at(2).get_int32_at(2), 14)
        self.assertEqual(a3.get_object_at(3).get_int32_at(3), 21)
        self.assertEqual(a3.get_object_at(4).get_int32_at(4), 28)
        a4 = ctx_obj.get_object("arr4")
        self.assertEqual(a4.get_object_at(1).get_int32_at(1), 8)
        self.assertEqual(a4.get_object_at(2).get_int32_at(2), 16)
        self.assertEqual(a4.get_object_at(3).get_int32_at(3), 24)
        self.assertEqual(a4.get_object_at(4).get_int32_at(4), 32)

    def test_complex_object_allocation(self):
        i32_type = llvm.DType.i32("int_natural")
        row_type = i32_type.array(MAT_SIZE, "int_arr")
        row_ptr_type = row_type.ref("int_arr_ptr")
        matrix_type = row_ptr_type.array(MAT_SIZE, "matrix_type")
        @llvm.struct_type("mat_add_ctx_layout")
        class ctx_type:
            mat1: matrix_type.ref
            mat2: matrix_type.ref
            mat3: matrix_type.ref
        ctx_obj = llvm.RuntimeObject.from_type(ctx_type)
        mat1 = llvm.RuntimeObject.from_type(matrix_type)
        for r in range(MAT_SIZE):
            row = llvm.RuntimeObject.from_type(row_type)
            for c in range(MAT_SIZE):
                row.set_int32_at(c, r * MAT_SIZE + c + 1)
            mat1.set_object_at(r, row)
        ctx_obj.set_object("mat1", mat1)
        ctx_obj.set_object("mat2", mat1)
        ctx_obj.set_object("mat3", mat1)
        ctx_obj.freeze()
        self.assertTrue(ctx_obj.is_frozen())
        for r in range(MAT_SIZE):
            row = mat1.get_object_at(r)
            for c in range(MAT_SIZE):
                self.assertEqual(row.get_int32_at(c), r * MAT_SIZE + c + 1)


if __name__ == "__main__":
    unittest.main()
