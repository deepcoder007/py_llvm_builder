"""Port of `src/unit_tests/test_llvm_codegen.x.cpp` (11 portable tests)."""

import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm


def _sample_fn_callback(_rt_obj):
    return 0


_EARLY = 7
_LATE = 9


def _make_do_return_if_leaf(mod, name, value):
    """Body: early-return EARLY when `flag != 0`, else bump `side`, return LATE.

    Passing a plain int for `value` exercises the i32 dispatch of do_return_if,
    a Value exercises the Value dispatch.
    """
    fn = mod.create_function(name)
    with llvm.FunctionContext(fn):
        c = llvm.Value.context()
        cond = c["flag"].load().ne(llvm.Value.from_int32(0))
        llvm.FunctionContext.do_return_if(cond, value)
        c["side"].store(c["side"].load() + llvm.Value.from_int32(1))
        llvm.FunctionContext.do_return(_LATE)
    return fn


class TestCodegen(unittest.TestCase):
    def test_basic_test(self):
        @llvm.struct_type
        class args3:
            arg1: llvm.DType.i32
            arg2: llvm.DType.i32
            arg3: llvm.DType.i32

        jit = llvm.Executor(args3)
        cursor = llvm.Cursor("basic_test", args3)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def sample_fn_name(ctx):
                arg1 = ctx["arg1"].load()
                arg2 = ctx["arg2"].load()
                c1 = llvm.Value.from_int32(101)
                c2 = llvm.Value.from_int32(999)
                res = arg1 + arg2
                res2 = res + c1
                res3 = res2 + c2
                res4 = res2 + ctx["arg3"].load()
                return res3 + res4

        ns = jit.get_global_namespace()
        sample_fn = ns.event_fn_info("sample_fn_name")
        for i in range(10):
            obj = llvm.RuntimeObject.from_type(args3)
            obj.set_int32("arg1", i)
            obj.set_int32("arg2", i + 1)
            obj.set_int32("arg3", i + 2)
            obj.freeze()
            res = i + (i + 1)
            res2 = res + 101
            res3 = res2 + 999
            res4 = res2 + (i + 2)
            res5 = res3 + res4
            self.assertEqual(sample_fn.bind(obj).on_event(), res5)

    def _gen_lexical_fn(self, jit, fn_name, version):
        def fn(ctx):
            arg1 = ctx["arg1"].load()
            arg2 = ctx["arg2"].load()
            arg3 = ctx["arg3"].load()
            arg1.push("arg_in")
            llvm.FunctionContext.push_var_context()
            arg2.push("arg_in")
            llvm.FunctionContext.push_var_context()
            arg3.push("arg_in")
            llvm.FunctionContext.push_var_context()
            if version == 0:
                llvm.FunctionContext.do_return(
                    llvm.FunctionContext.pop("arg_in"))
            llvm.FunctionContext.pop_var_context()
            if version == 1:
                llvm.FunctionContext.do_return(
                    llvm.FunctionContext.pop("arg_in"))
            llvm.FunctionContext.pop_var_context()
            if version == 2:
                llvm.FunctionContext.do_return(
                    llvm.FunctionContext.pop("arg_in"))
            llvm.FunctionContext.pop_var_context()
            if version == 3:
                llvm.FunctionContext.do_return(
                    llvm.FunctionContext.pop("arg_in"))
        fn.__name__ = fn_name
        llvm.module_fn(jit, auto_return=False)(fn)

    def test_lexical_context(self):
        @llvm.struct_type
        class lexical_args:
            arg1: llvm.DType.i32
            arg2: llvm.DType.i32
            arg3: llvm.DType.i32

        jit = llvm.Executor(lexical_args)
        cursor = llvm.Cursor("lexical_ctx", lexical_args)

        @llvm.cursor_module(jit, cursor)
        def _build():
            self._gen_lexical_fn(jit, "fn1", 0)
            self._gen_lexical_fn(jit, "fn2", 1)
            self._gen_lexical_fn(jit, "fn3", 2)
            self._gen_lexical_fn(jit, "fn4", 3)

        ns = jit.get_global_namespace()
        fn1 = ns.event_fn_info("fn1")
        fn2 = ns.event_fn_info("fn2")
        fn3 = ns.event_fn_info("fn3")
        fn4 = ns.event_fn_info("fn4")
        for i in range(10):
            obj = llvm.RuntimeObject.from_type(lexical_args)
            obj.set_int32("arg1", i)
            obj.set_int32("arg2", i + 1)
            obj.set_int32("arg3", i + 2)
            obj.freeze()
            self.assertEqual(fn1.bind(obj).on_event(), i + 2)
            self.assertEqual(fn2.bind(obj).on_event(), i + 2)
            self.assertEqual(fn3.bind(obj).on_event(), i + 1)
            self.assertEqual(fn4.bind(obj).on_event(), i)

    def test_struct_type_test(self):
        @llvm.struct_type("test_struct")
        class struct_ft:
            _f: llvm.field_group(llvm.DType.i32(f"field_{i}") for i in range(1, 6))

        @llvm.struct_type
        class struct_test_args:
            arg1: llvm.DType.i32
            arg2: llvm.DType.i32
            arg3: llvm.DType.i32
            arg4: llvm.DType.i32
            arg5: struct_ft.ref

        jit = llvm.Executor(struct_test_args)
        cursor = llvm.Cursor("struct_type_test", struct_test_args)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def struct_fn(ctx):
                arg1 = ctx["arg1"].load()
                arg2 = ctx["arg2"].load()
                arg3 = ctx["arg3"].load()
                arg4 = ctx["arg4"].load()
                arg5 = ctx["arg5"]
                arg5["field_1"].store(arg1)
                arg5["field_2"].store(arg2)
                arg5["field_3"].store(arg3)
                arg5["field_4"].store(arg4)
                return arg5["field_2"].load()

        ns = jit.get_global_namespace()
        ts = ns.struct_info("test_struct")
        args_struct = ns.struct_info("struct_test_args")
        struct_fn = ns.event_fn_info("struct_fn")
        self.assertEqual(ts.field_size(), 20)
        for name, off in [("field_1", 0), ("field_2", 4), ("field_3", 8),
                          ("field_4", 12), ("field_5", 16)]:
            self.assertEqual(ts.field_offset(ts.field_index(name)), off)
        self.assertEqual(ts.num_fields(), 5)
        for i in range(10):
            obj = llvm.RuntimeObject.from_type(args_struct)
            obj.allocate()
            test_obj = obj.get_object("arg5")
            obj.set_int32("arg1", i)
            obj.set_int32("arg2", i + 2)
            obj.set_int32("arg3", i + 4)
            obj.set_int32("arg4", i + 6)
            obj.freeze()
            result = struct_fn.bind(obj).on_event()
            self.assertEqual(test_obj.get_int32("field_1"), i)
            self.assertEqual(test_obj.get_int32("field_2"), i + 2)
            self.assertEqual(test_obj.get_int32("field_3"), i + 4)
            self.assertEqual(test_obj.get_int32("field_4"), i + 6)
            self.assertEqual(result, 0)

    def test_multi_type(self):
        @llvm.struct_type
        class multi_type_struct:
            int_arg1: llvm.DType.i32
            int_arg2: llvm.DType.i32
            int16_arg1: llvm.DType.i16
            int16_arg2: llvm.DType.i16
            int64_arg1: llvm.DType.i64
            int64_arg2: llvm.DType.i64
            uint_arg1: llvm.DType.u32
            uint_arg2: llvm.DType.u32
            uint16_arg1: llvm.DType.u16
            uint16_arg2: llvm.DType.u16
            uint64_arg1: llvm.DType.u64
            uint64_arg2: llvm.DType.u64
            float32_arg1: llvm.DType.f32
            float32_arg2: llvm.DType.f32
            float64_arg1: llvm.DType.f64
            float64_arg2: llvm.DType.f64

        @llvm.struct_type
        class multi_type_args:
            arg1: llvm.DType.i32
            arg1_neg: llvm.DType.i32
            arg2: llvm.DType.u32
            arg3: llvm.DType.f32
            arg4: llvm.DType.f64
            output: multi_type_struct.ref

        jit = llvm.Executor(multi_type_args)
        cursor = llvm.Cursor("multi_type", multi_type_args)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def basic_multi_type_test(ctx):
                arg1 = ctx["arg1"].load()
                arg1_neg = ctx["arg1_neg"].load()
                arg2 = ctx["arg2"].load()
                arg3 = ctx["arg3"].load()
                arg4 = ctx["arg4"].load()
                arg5 = ctx["output"]
                arg5["int_arg1"].store(arg1)
                arg5["uint_arg1"].store(arg2)
                arg5["float32_arg1"].store(arg3)
                arg5["float64_arg1"].store(arg4)
                arg5["int16_arg1"].store(arg1.cast(llvm.DType.i16()))
                arg5["int64_arg1"].store(arg1.cast(llvm.DType.i64()))
                arg5["int16_arg2"].store(arg1_neg.cast(llvm.DType.i16()))
                arg5["int64_arg2"].store(arg1_neg.cast(llvm.DType.i64()))
                arg5["uint16_arg2"].store(arg1_neg.cast(llvm.DType.u16()))
                arg5["uint64_arg2"].store(arg1_neg.cast(llvm.DType.u64()))
                arg5["float32_arg2"].store(arg4.cast(llvm.DType.f32()))
                arg5["float64_arg2"].store(arg3.cast(llvm.DType.f64()))

        ns = jit.get_global_namespace()
        args_struct = ns.struct_info("multi_type_args")
        multi_fn = ns.event_fn_info("basic_multi_type_test")

        for i in range(10):
            obj = llvm.RuntimeObject.from_type(args_struct)
            obj.allocate()
            out = obj.get_object("output")
            obj.set_int32("arg1", i)
            obj.set_int32("arg1_neg", -i)
            obj.set_uint32("arg2", (i + 2) & 0xFFFFFFFF)
            obj.set_float32("arg3", float(i + 4))
            obj.set_float64("arg4", float(i + 6))
            obj.freeze()
            multi_fn.bind(obj).on_event()
            self.assertEqual(out.get_int32("int_arg1"), i)
            self.assertEqual(out.get_uint32("uint_arg1"), (i + 2) & 0xFFFFFFFF)
            self.assertEqual(out.get_float32("float32_arg1"), float(i + 4))
            self.assertEqual(out.get_float64("float64_arg1"), float(i + 6))
            self.assertEqual(out.get_int16("int16_arg1"), i)
            self.assertEqual(out.get_int64("int64_arg1"), i)
            neg = -i
            # neg is in [-9, 0] for i in [0, 10), all fit in i16/i64 without truncation.
            self.assertEqual(out.get_int16("int16_arg2"), neg)
            self.assertEqual(out.get_int64("int64_arg2"), neg)
            self.assertEqual(out.get_uint16("uint16_arg2"), neg & 0xFFFF)
            self.assertEqual(out.get_uint64("uint64_arg2"), neg & 0xFFFFFFFF)
            self.assertEqual(out.get_float32("float32_arg2"),
                             struct.unpack("f", struct.pack("f", float(i + 6)))[0])
            self.assertEqual(out.get_float64("float64_arg2"),
                             struct.unpack("f", struct.pack("f", float(i + 4)))[0])

    def _arr_struct(self, name, arr_ft):
        @llvm.struct_type(name)
        class _S:
            a: llvm.DType.i32
            b: arr_ft.ref
            idx: llvm.DType.i32
            arr: arr_ft.ref
            value: llvm.DType.i32
        return _S

    def test_array_type_test(self):
        int32_ft = llvm.DType.i32("elem")
        arr_ft = int32_ft.array(5, "arr")
        ctx_type = self._arr_struct("arr_load_args", arr_ft)
        assign_ft = self._arr_struct("arr_assign_args", arr_ft)
        jit = llvm.Executor(ctx_type)
        cursor1 = llvm.Cursor("array_type_test", ctx_type)
        cursor2 = llvm.Cursor("array_type_test_assign", assign_ft)

        @llvm.cursor_module(jit, cursor1, finalize=False)
        def _build1():
            @llvm.module_fn(jit)
            def array_idx_load(ctx):
                arg_a = ctx["a"].load()
                arg_b = ctx["b"]
                return arg_b[arg_a].load()

            @llvm.module_fn(jit)
            def array_idx_load_lazy(ctx):
                arg_a = ctx["a"].load()
                arg_b = ctx["b"]
                entry_ptr = arg_b[arg_a]
                return entry_ptr.load()

        @llvm.cursor_module(jit, cursor2, finalize=False)
        def _build2():
            @llvm.module_fn(jit)
            def array_idx_assign(ctx):
                arg_idx = ctx["idx"].load()
                arg_arr = ctx["arr"]
                arg_value = ctx["value"].load()
                arg_arr[arg_idx].store(arg_value)

            @llvm.module_fn(jit)
            def array_idx_assign_lazy(ctx):
                arg_idx = ctx["idx"].load()
                arg_arr = ctx["arr"]
                arg_value = ctx["value"].load()
                target_ptr = arg_arr[arg_idx]
                target_ptr.store(arg_value)

        pkg = llvm.Package(ctx_type)
        pkg.add(cursor1)
        pkg.add(cursor2)
        jit.add_package(pkg)
        ns = jit.get_global_namespace()
        load_fn = ns.event_fn_info("array_idx_load")
        load_lazy_fn = ns.event_fn_info("array_idx_load_lazy")
        assign_fn = ns.event_fn_info("array_idx_assign")
        assign_lazy_fn = ns.event_fn_info("array_idx_assign_lazy")

        for assign_fn_obj in (assign_fn, assign_lazy_fn):
            arr_obj = llvm.RuntimeObject.from_type(llvm.DType.i32().array(5))
            for i in range(5):
                args = llvm.RuntimeObject.from_type(ctx_type)
                args.set_int32("idx", i)
                args.set_object("arr", arr_obj)
                args.set_int32("value", i * 100)
                args.allocate()
                args.freeze()
                assign_fn_obj.bind(args).on_event()
            for i in range(5):
                self.assertEqual(arr_obj.get_int32_at(i), i * 100)

        for load_fn_obj in (load_fn, load_lazy_fn):
            arr_obj = llvm.RuntimeObject.from_type(llvm.DType.i32().array(5))
            for i in range(5):
                arr_obj.set_int32_at(i, (i + 1) * 10)
            for i in range(5):
                args = llvm.RuntimeObject.from_type(ctx_type)
                args.set_int32("a", i)
                args.set_object("b", arr_obj)
                args.allocate()
                args.freeze()
                self.assertEqual(load_fn_obj.bind(args).on_event(), arr_obj.get_int32_at(i))

    def _vec_struct(self, name, vec_ft):
        @llvm.struct_type(name)
        class _S:
            a: llvm.DType.i32
            b: vec_ft.ref
            idx: llvm.DType.i32
            vec: vec_ft.ref
            value: llvm.DType.i32
        return _S

    def test_array_vec_type_test(self):
        int32_ft = llvm.DType.i32("elem")
        vec_ft = int32_ft.vector(5, "arr")
        ctx_type = self._vec_struct("vec_args", vec_ft)
        assign_ft = self._vec_struct("vec_args2", vec_ft)
        jit = llvm.Executor(ctx_type)
        cursor3 = llvm.Cursor("test_vec_load", ctx_type)
        cursor4 = llvm.Cursor("test_vec_assign", assign_ft)

        @llvm.cursor_module(jit, cursor3, finalize=False)
        def _build3():
            @llvm.module_fn(jit)
            def vector_idx_load(ctx):
                arg_a = ctx["a"].load()
                arg_b = ctx["b"].load()
                return arg_b.load_vector_entry(arg_a)

        @llvm.cursor_module(jit, cursor4, finalize=False)
        def _build4():
            @llvm.module_fn(jit)
            def vector_idx_assign(ctx):
                arg_idx = ctx["idx"].load()
                arg_vec_ptr = ctx["vec"]
                arg_vec = arg_vec_ptr.load()
                arg_value = ctx["value"].load()
                final_vec = arg_vec.store_vector_entry(arg_idx, arg_value)
                arg_vec_ptr.store(final_vec)

        pkg = llvm.Package(ctx_type)
        pkg.add(cursor3)
        pkg.add(cursor4)
        jit.add_package(pkg)
        ns = jit.get_global_namespace()
        load_fn = ns.event_fn_info("vector_idx_load")
        assign_fn = ns.event_fn_info("vector_idx_assign")

        vec_obj = llvm.RuntimeObject.from_type(llvm.DType.i32().vector(5))
        for i in range(5):
            vec_obj.set_int32_at(i, (i + 1) * 10)
        for i in range(5):
            args = llvm.RuntimeObject.from_type(ctx_type)
            args.set_int32("a", i)
            args.set_object("b", vec_obj)
            args.allocate()
            args.freeze()
            self.assertEqual(load_fn.bind(args).on_event(), vec_obj.get_int32_at(i))

        vec_obj = llvm.RuntimeObject.from_type(llvm.DType.i32().vector(5))
        for i in range(5):
            args = llvm.RuntimeObject.from_type(ctx_type)
            args.set_int32("idx", i)
            args.set_object("vec", vec_obj)
            args.set_int32("value", i * 100)
            args.allocate()
            args.freeze()
            assign_fn.bind(args).on_event()
        for i in range(5):
            self.assertEqual(vec_obj.get_int32_at(i), i * 100)

    def test_vector_type_test(self):
        int32_ft = llvm.DType.i32("elem")
        vec5_ft = int32_ft.vector(5, "vec")

        def mk_struct(name):
            @llvm.struct_type(name)
            class _S:
                arg1: vec5_ft.ref
                arg2: vec5_ft.ref
                arg3: vec5_ft.ref
                v: llvm.DType.i32
            return _S
        ctx_type = mk_struct("vec_add_args")
        vec_set_ft = mk_struct("vec_set_args")
        vec_load_ft = mk_struct("vec_load_args")
        jit = llvm.Executor(ctx_type)
        c1 = llvm.Cursor("vector_type_test", ctx_type)
        c2 = llvm.Cursor("vector_type_test_set", vec_set_ft)
        c3 = llvm.Cursor("vector_type_test_load", vec_load_ft)

        @llvm.cursor_module(jit, c1, finalize=False)
        def _b1():
            @llvm.module_fn(jit)
            def sample_vec_add_op(ctx):
                a1 = ctx["arg1"].load()
                a2 = ctx["arg2"].load()
                a3 = ctx["arg3"]
                s = a1 + a2
                s2 = s + s
                a3.store(s2)

        @llvm.cursor_module(jit, c2, finalize=False)
        def _b2():
            @llvm.module_fn(jit)
            def set_vector_value_idx1(ctx):
                a1_ptr = ctx["arg1"]
                a1 = a1_ptr.load()
                v = ctx["v"].load()
                new_a1 = a1.store_vector_entry(1, v)
                a1_ptr.store(new_a1)

        @llvm.cursor_module(jit, c3, finalize=False)
        def _b3():
            @llvm.module_fn(jit)
            def load_vector_value_idx1(ctx):
                a1 = ctx["arg1"].load()
                return a1.load_vector_entry(1)

        pkg = llvm.Package(ctx_type)
        pkg.add(c1)
        pkg.add(c2)
        pkg.add(c3)
        jit.add_package(pkg)
        ns = jit.get_global_namespace()
        vec_add_struct = ns.struct_info("vec_add_args")
        vec_set_struct = ns.struct_info("vec_set_args")
        vec_load_struct = ns.struct_info("vec_load_args")
        vec_add_fn = ns.event_fn_info("sample_vec_add_op")
        vec_set_fn = ns.event_fn_info("set_vector_value_idx1")
        vec_load_fn = ns.event_fn_info("load_vector_value_idx1")

        for i in range(10):
            args = llvm.RuntimeObject.from_type(vec_add_struct)
            args.allocate()
            args.freeze()
            a1 = args.get_object("arg1")
            a2 = args.get_object("arg2")
            a3 = args.get_object("arg3")
            for j in range(5):
                a1.set_int32_at(j, i + j)
                a2.set_int32_at(j, i + j + 6)
                a3.set_int32_at(j, 0)
            vec_add_fn.bind(args).on_event()
            for j in range(5):
                self.assertEqual(a3.get_int32_at(j), 4 * (i + j) + 12)
        for i in range(10):
            arr = llvm.RuntimeObject.from_type(llvm.DType.i32().vector(5))
            for j in range(5):
                arr.set_int32_at(j, 0)
            args = llvm.RuntimeObject.from_type(vec_set_struct)
            args.set_object("arg1", arr)
            args.set_int32("v", i * 10)
            args.allocate()
            args.freeze()
            vec_set_fn.bind(args).on_event()
            self.assertEqual(arr.get_int32_at(1), i * 10)
        for i in range(10):
            arr = llvm.RuntimeObject.from_type(llvm.DType.i32().vector(5))
            for j in range(5):
                arr.set_int32_at(j, i * 100 + j)
            args = llvm.RuntimeObject.from_type(vec_load_struct)
            args.set_object("arg1", arr)
            args.allocate()
            args.freeze()
            self.assertEqual(vec_load_fn.bind(args).on_event(), i * 100 + 1)

    def test_multi_module(self):
        @llvm.struct_type("multi_args")
        class ctx_type:
            arg1: llvm.DType.i32
            arg2: llvm.DType.i32
            arg3: llvm.DType.i32
            res5: llvm.DType.i32
            res6: llvm.DType.i32

        jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor("module", ctx_type)
        with llvm.CursorContext(cursor):
            module_a = cursor.gen_module()
            fn2 = module_a.create_function("fn2")
            fn2_local = module_a.create_function("fn2_local")
            with llvm.FunctionContext(fn2):
                ctx = llvm.Value.context()
                arg = ctx["res5"].load()
                res = arg + arg
                llvm.FunctionContext.do_return(res)
            with llvm.FunctionContext(fn2_local):
                ctx = llvm.Value.context()
                arg = ctx["res6"].load()
                res = arg + arg
                llvm.FunctionContext.do_return(res)
            self.assertTrue(module_a.is_init())
            module_b = cursor.gen_module()
            fn2.declare_fn(module_b)
            fn2_local_ext = module_b.create_function("fn2_local", is_external=True)
            fn = module_b.create_function("fn1")
            with llvm.FunctionContext(fn):
                ctx = llvm.Value.context()
                arg1 = ctx["arg1"].load()
                arg2 = ctx["arg2"].load()
                c1 = llvm.Value.from_int32(101)
                c2 = llvm.Value.from_int32(999)
                res = arg1 + arg2
                res2 = res + c1
                res3 = res2 + c2
                res4 = res2 + ctx["arg3"].load()
                res5 = res3 + res4
                ctx["res5"].store(res5)
                res6 = fn2.call_fn()
                ctx["res6"].store(res6)
                res7 = fn2_local_ext.call_fn()
                llvm.FunctionContext.do_return(res7)
            self.assertTrue(module_b.is_init())
            pkg = llvm.Package(ctx_type)
            pkg.add(cursor)
            jit.add_package(pkg)
        ns = jit.get_global_namespace()
        fn1_fn = ns.event_fn_info("fn1")
        golden = [2410, 2420, 2430, 2440, 2450, 2460, 2470, 2480, 2490, 2500]
        for i in range(10):
            obj = llvm.RuntimeObject.from_type(ctx_type)
            obj.set_int32("arg1", i)
            obj.set_int32("arg2", i + 1)
            obj.set_int32("arg3", i + 2)
            obj.freeze()
            self.assertEqual(fn1_fn.bind(obj).on_event(), golden[i] * 2)

    def test_resilient_api(self):
        @llvm.struct_type
        class resilient_args:
            arg1: llvm.DType.i32
            arg2: llvm.DType.i32
            arg3: llvm.DType.i32

        jit = llvm.Executor(resilient_args)
        cursor = llvm.Cursor("lexical_ctx", resilient_args)

        @llvm.cursor_module(jit, cursor)
        def _build():
            self._gen_lexical_fn(jit, "fn1", 0)
            self._gen_lexical_fn(jit, "fn2", 1)
            self._gen_lexical_fn(jit, "fn3", 2)
            self._gen_lexical_fn(jit, "fn4", 3)

        ns = jit.get_global_namespace()
        fn1 = ns.event_fn_info("fn1")
        fn2 = ns.event_fn_info("fn2")
        fn3 = ns.event_fn_info("fn3")
        fn4 = ns.event_fn_info("fn4")
        for i in range(10):
            obj = llvm.RuntimeObject.from_type(resilient_args)
            obj.set_int32("arg1", i)
            obj.set_int32("arg2", i + 1)
            obj.set_int32("arg3", i + 2)
            obj.freeze()
            self.assertEqual(fn1.bind(obj).on_event(), i + 2)
            self.assertEqual(fn2.bind(obj).on_event(), i + 2)
            self.assertEqual(fn3.bind(obj).on_event(), i + 1)
            self.assertEqual(fn4.bind(obj).on_event(), i)

    def test_lazy_store_test(self):
        fn_ft = llvm.DType.fn()

        @llvm.struct_type
        class ctx:
            arg1: llvm.DType.i32
            arg2: llvm.DType.i32
            sum:  llvm.DType.i32
            sum_triple: llvm.DType.i32
            sum_quad: llvm.DType.i32
            is_triple: llvm.DType.bool
            is_quad:   llvm.DType.bool
            fn_ptr: fn_ft.ref

        ex = llvm.Executor(ctx)
        cursor = llvm.Cursor("lazy_store", ctx)

        @llvm.cursor_module(ex, cursor)
        def _build():
            @llvm.module_fn(ex)
            def sum_arg(ctx):
                sum_ptr = ctx["sum"]
                ctx["fn_ptr"].call_fn()
                s = ctx["arg1"].load() + ctx["arg2"].load()
                ds = s + s
                triple = ds + s
                quad = ds + ds
                is_triple = ctx["is_triple"].load()
                is_quad = ctx["is_quad"].load()
                sum_ptr.store(s)
                ctx["sum_triple"].lazy_store(is_triple, triple)
                ctx["sum_quad"].lazy_store(is_quad, quad)
                ctx["fn_ptr"].call_fn()

        ns = ex.get_global_namespace()
        event_fn = ns.event_fn_info("sum_arg")
        for i in range(20):
            obj = llvm.RuntimeObject.from_type(ctx)
            obj.set_fn("fn_ptr", _sample_fn_callback)
            obj.set_int32("arg1", 10)
            obj.set_int32("arg2", 20)
            is_t = (i % 3) != 0
            is_q = (i % 4) != 0
            obj.set_bool("is_triple", is_t)
            obj.set_bool("is_quad", is_q)
            r = event_fn.bind(obj).on_event()
            self.assertEqual(r, 0)
            self.assertEqual(obj.get_int32("sum_triple"), 90 if is_t else 0)
            self.assertEqual(obj.get_int32("sum_quad"), 120 if is_q else 0)

    def test_section_boundry_test(self):
        @llvm.struct_type("ctx")
        class ctx_type:
            arg1: llvm.DType.i32
            arg2: llvm.DType.i32
            sum: llvm.DType.i32
            sum_triple: llvm.DType.i32
            sum_quad: llvm.DType.i32
            is_triple: llvm.DType.bool
            is_quad: llvm.DType.bool

        cursor = llvm.Cursor("lazy_store", ctx_type)
        with llvm.CursorContext(cursor):
            module = cursor.main_module()
            fn_sum = module.create_function("sum_arg")
            with llvm.FunctionContext(fn_sum):
                ctx = llvm.Value.context()
                sum_ptr = ctx["sum"]
                s = ctx["arg1"].load() + ctx["arg2"].load()
                ds = s + s
                triple = ds + s
                quad = ds + ds
                is_triple = ctx["is_triple"].load()
                is_quad = ctx["is_quad"].load()
                sum_ptr.store(s)
                ctx["sum_triple"].lazy_store(is_triple, triple)
                ctx["sum_quad"].lazy_store(is_quad, quad)
            with llvm.FunctionContext(fn_sum):
                llvm.FunctionContext.fence("fence")
                llvm.FunctionContext.fence("fence")
                llvm.FunctionContext.do_return(0)
        pkg = llvm.Package(ctx_type)
        pkg.add(cursor)
        ex = llvm.Executor(ctx_type)
        ex.add_package(pkg)
        ns = ex.get_global_namespace()
        event_fn = ns.event_fn_info("sum_arg")
        for i in range(20):
            obj = llvm.RuntimeObject.from_type(ctx_type)
            obj.set_int32("arg1", 10)
            obj.set_int32("arg2", 20)
            is_t = (i % 3) != 0
            is_q = (i % 4) != 0
            obj.set_bool("is_triple", is_t)
            obj.set_bool("is_quad", is_q)
            r = event_fn.bind(obj).on_event()
            self.assertEqual(r, 0)
            self.assertEqual(obj.get_int32("sum_triple"), 90 if is_t else 0)
            self.assertEqual(obj.get_int32("sum_quad"), 120 if is_q else 0)


    def test_type_test(self):
        @llvm.struct_type("type_test_ctx")
        class cursor_ft:
            _dummy: llvm.DType.i32

        cursor = llvm.Cursor("type_test", cursor_ft)
        with llvm.CursorContext(cursor):
            int32_a = llvm.DType.i32()
            int32_b = llvm.DType.i32()
            arr3_a = int32_a.array(3)
            arr3_b = int32_b.array(3)
            arr5_a = int32_a.array(5)
            self.assertEqual(arr3_a, arr3_b)
            self.assertNotEqual(arr3_a, arr5_a)

            vec3_a = int32_a.vector(3)
            vec3_b = int32_b.vector(3)
            vec5_a = int32_a.vector(5)
            self.assertEqual(vec3_a, vec3_b)
            self.assertNotEqual(vec3_a, vec5_a)

            @llvm.struct_type("struct_padding")
            class padding:
                field_1: llvm.DType.i32
                field_3: llvm.DType.i32().vector(5).ref
                field_2: llvm.DType.i32
                field_5: llvm.DType.i32().vector(5).ref
            self.assertEqual(padding.num_fields(), 4)
            self.assertEqual(padding.field_offset(0), 0)
            self.assertEqual(padding.field(0).field_size(), 4)
            self.assertEqual(padding.field_offset(1), 8)
            self.assertEqual(padding.field(1).inner_type().field_size(), 20)
            self.assertEqual(padding.field_offset(2), 16)
            self.assertEqual(padding.field(2).field_size(), 4)
            self.assertEqual(padding.field_offset(3), 24)
            self.assertEqual(padding.field(3).inner_type().field_size(), 20)

    def test_struct_array_type_test(self):
        @llvm.struct_type("sat_ctx")
        class cursor_ft:
            _dummy: llvm.DType.i32

        cursor = llvm.Cursor("type_test", cursor_ft)
        with llvm.CursorContext(cursor):
            int32_t = llvm.DType.i32()
            self.assertTrue(int32_t.is_integer())
            self.assertFalse(int32_t.is_ref())

            int32_ptr = int32_t.ref()
            self.assertTrue(int32_ptr.is_ref())

            arr3 = int32_t.array(3)
            self.assertTrue(arr3.is_array())
            self.assertFalse(arr3.is_ref())
            arr3_ptr = arr3.ref()
            self.assertTrue(arr3_ptr.is_ref())

            vec3 = int32_t.vector(3)
            self.assertTrue(vec3.is_vector())
            self.assertFalse(vec3.is_ref())
            vec3_ptr = vec3.ref()
            self.assertTrue(vec3_ptr.is_ref())

            @llvm.struct_type("struct_padding")
            class outer:
                field_1: llvm.DType.i32
                field_2: arr3.ref
                field_3: vec3.ref
            self.assertFalse(outer.is_ref())
            self.assertTrue(outer.is_struct())
            outer_ptr = outer.ref()
            self.assertTrue(outer_ptr.is_ref())

            struct_arr3 = outer_ptr.array(3)
            self.assertTrue(struct_arr3.is_array())
            struct_arr3_ptr = struct_arr3.ref()
            self.assertTrue(struct_arr3_ptr.is_ref())

    def test_inner_fn_module_test(self):
        @llvm.struct_type
        class ctx:
            arg1: llvm.DType.i32
            arg2: llvm.DType.i32
            sum: llvm.DType.i32
            sum_triple: llvm.DType.i32
            sum_quad: llvm.DType.i32
            is_triple: llvm.DType.bool
            is_quad: llvm.DType.bool

        cursor = llvm.Cursor("inner_fn_module", ctx)
        with llvm.CursorContext(cursor):
            cur_ctx = llvm.Value.context()
            self.assertFalse(cur_ctx._has_error())
            mod1 = cursor.gen_module()
            mod2 = cursor.gen_module()

            fn_sum = mod1.create_function("sum_arg")
            with llvm.FunctionContext(fn_sum):
                c2 = llvm.Value.context()
                sum_ptr = c2["sum"]
                s = c2["arg1"].load() + c2["arg2"].load()
                ds = s + s
                triple = ds + s
                quad = ds + ds
                is_triple = c2["is_triple"].load()
                is_quad = c2["is_quad"].load()
                sum_ptr.store(s)
                fn_inner = mod2.create_function("fn_inner")
                with llvm.FunctionContext(fn_inner):
                    c3 = llvm.Value.context()
                    c3["sum_triple"].lazy_store(is_triple, triple)
                    c3["sum_quad"].lazy_store(is_quad, quad)
                    llvm.FunctionContext.do_return(0)
                self.assertTrue(fn_inner.is_closed())
                fn_inner.call_fn()
                self.assertFalse(fn_sum.is_closed())
                llvm.FunctionContext.do_return(0)
                self.assertTrue(fn_sum.is_closed())
            with llvm.FunctionContext(fn_sum):
                llvm.FunctionContext.fence("fence")
                llvm.FunctionContext.fence("fence")
                self.assertFalse(fn_sum.is_closed())
                llvm.FunctionContext.do_return(0)
                self.assertTrue(fn_sum.is_closed())

        pkg = llvm.Package(ctx)
        self.assertTrue(cursor.is_closed())
        pkg.add(cursor)
        executor = llvm.Executor(ctx)
        executor.add_package(pkg)
        ns = executor.get_global_namespace()
        self.assertFalse(ns._has_error())
        event_fn = ns.event_fn_info("sum_arg")
        self.assertFalse(event_fn._has_error())

        missing = ns.event_fn_info("sum_arg_test")
        self.assertTrue(missing._has_error())
        llvm.ErrorContext.clear()

        for i in range(30):
            obj = llvm.RuntimeObject.from_type(ctx)
            obj.set_int32("arg1", 10)
            obj.set_int32("arg2", 20)
            is_t = bool(i % 3)
            is_q = bool(i % 4)
            obj.set_bool("is_triple", is_t)
            obj.set_bool("is_quad", is_q)
            result = event_fn.bind(obj).on_event()
            self.assertEqual(result, 0)
            self.assertEqual(obj.get_int32("sum_triple"), 90 if is_t else 0)
            self.assertEqual(obj.get_int32("sum_quad"), 120 if is_q else 0)

    def test_recursive_lazy_fn_call(self):
        ARRAY_SIZE = 5
        OUTER_ITERS = 3

        @llvm.struct_type("record_lazy")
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
        records_arr = record_ptr.array(ARRAY_SIZE, "records_arr_lazy")

        @llvm.struct_type("args_lazy")
        class ctx_type:
            records: records_arr.ref
            idx: llvm.DType.i32

        jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor("recursive_lazy_fn_call", ctx_type)

        @llvm.cursor_module(jit, cursor)
        def _build(mod):
            iter_fn = mod.create_function("compute_fn_iter")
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

            @llvm.module_fn(jit)
            def compute_fn(ctx):
                idx = llvm.Value.from_int32(ARRAY_SIZE - 1)
                ctx["idx"].store(idx)
                iter_fn.lazy_call_fn(idx.gt(llvm.Value.from_int32(0)))

        ns = jit.get_global_namespace()
        args_struct = ns.struct_info("args_lazy")
        compute_fn = ns.event_fn_info("compute_fn")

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
            args.set_int32("idx", 0)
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

    def test_fibonacci_recursive(self):
        @llvm.struct_type("fib_ctx")
        class ctx_type:
            n: llvm.DType.i32
            a: llvm.DType.i32
            b: llvm.DType.i32

        jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor("fibonacci_recursive", ctx_type)

        @llvm.cursor_module(jit, cursor)
        def _build(mod):
            iter_fn = mod.create_function("fib_iter")
            with llvm.FunctionContext(iter_fn):
                c = llvm.Value.context()
                a_old = c["a"].load()
                b_old = c["b"].load()
                new_b = a_old + b_old
                c["a"].store(b_old)
                c["b"].store(new_b)
                n_new = c["n"].load() - llvm.Value.from_int32(1)
                c["n"].store(n_new)
                iter_fn.lazy_call_fn(n_new.gt(llvm.Value.from_int32(0)))
                llvm.FunctionContext.do_return(0)
            iter_fn.verify()

            @llvm.module_fn(jit)
            def fib_fn(ctx):
                ctx["a"].store(llvm.Value.from_int32(0))
                ctx["b"].store(llvm.Value.from_int32(1))
                iter_fn.lazy_call_fn(ctx["n"].load().gt(llvm.Value.from_int32(0)))

        ns = jit.get_global_namespace()
        jit_fib = ns.event_fn_info("fib_fn")

        def ref_fib(n):
            return n if n < 2 else ref_fib(n - 1) + ref_fib(n - 2)

        for n in (0, 1, 2, 3, 5, 8, 10, 15, 20):
            obj = llvm.RuntimeObject.from_type(ctx_type)
            obj.set_int32("n", n)
            obj.set_int32("a", 0)
            obj.set_int32("b", 0)
            obj.freeze()
            self.assertEqual(jit_fib.bind(obj).on_event(), 0)
            self.assertEqual(obj.get_int32("a"), ref_fib(n))
            self.assertEqual(obj.get_int32("n"), 0)

    def test_grammar_sugar(self):
        # Exercises the grammar conveniences: cursor-from-name, bare
        # @module_fn (jit from context), Python-literal coercion in Value
        # ops/store/comparisons, Value.i32 alias, and RuntimeObject subscript.
        @llvm.struct_type("sugar_ctx")
        class ctx_type:
            arg1: llvm.DType.i32
            arg2: llvm.DType.i32
            out: llvm.DType.i32
            big: llvm.DType.i32
            flag: llvm.DType.bool

        jit = llvm.Executor(ctx_type)

        @llvm.cursor_module(jit, "sugar")
        def _build():
            @llvm.module_fn
            def sugar_fn(ctx):
                s = ctx["arg1"].load() + ctx["arg2"].load()
                ctx["out"].store(s * 2 - 1)            # literal in binops
                ctx["big"].store(100 + s)              # reflected literal
                ctx["flag"].store(s > 5)               # literal comparison
                return llvm.Value.i32(0)               # alias factory

        ns = jit.get_global_namespace()
        fn = ns.event_fn_info("sugar_fn")
        for a, b in [(1, 2), (3, 3), (4, 5)]:
            obj = llvm.RuntimeObject.from_type(ctx_type)
            obj["arg1"] = a                            # subscript set
            obj["arg2"] = b
            obj.freeze()
            self.assertEqual(fn.bind(obj).on_event(), 0)
            s = a + b
            self.assertEqual(obj["out"], s * 2 - 1)    # subscript get
            self.assertEqual(obj["big"], 100 + s)
            self.assertEqual(obj["flag"], s > 5)

    def test_do_return_if(self):
        # do_return_if(cond, value): if cond is true, return value and skip the
        # rest of the body; else fall through. Verify both the returned code and
        # whether the post-conditional side-effect ran, for int and Value payloads.
        ctx_type = llvm.DType.mk_struct("dri_args", [
            llvm.DType.i32("flag"),
            llvm.DType.i32("side"),
        ])
        jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor("do_return_if", ctx_type)

        @llvm.cursor_module(jit, cursor)
        def _build(mod):
            fns = [
                _make_do_return_if_leaf(mod, "D_int", _EARLY),
                _make_do_return_if_leaf(mod, "D_val", llvm.Value.from_int32(_EARLY)),
            ]
            for fn in fns:
                self.assertFalse(fn._has_error())
                fn.verify()

        ns = jit.get_global_namespace()

        for fn_name in ("D_int", "D_val"):
            fn = ns.event_fn_info(fn_name)
            self.assertFalse(fn._has_error())
            # flag set: cond true, early return EARLY, fallthrough side-effect skipped.
            obj = llvm.RuntimeObject.from_type(ctx_type)
            obj["flag"] = 1
            obj["side"] = 0
            obj.freeze()
            self.assertEqual(fn.bind(obj).on_event(), _EARLY)
            self.assertEqual(obj["side"], 0)
            # flag clear: cond false, fall through, side-effect runs, return LATE.
            obj = llvm.RuntimeObject.from_type(ctx_type)
            obj["flag"] = 0
            obj["side"] = 0
            obj.freeze()
            self.assertEqual(fn.bind(obj).on_event(), _LATE)
            self.assertEqual(obj["side"], 1)


if __name__ == "__main__":
    unittest.main()
