"""Port of `src/unit_tests/test_llvm_symbol_semantics.x.cpp`."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm


def _callback_fn(_rt_obj):
    return 42


def _code_fn_body():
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
    arg4_ptr = ctx["arg4"]
    arg5_ptr = ctx["arg5"]
    res5.push("res5")
    (res5 + res5).push("test_var")
    arg4_ptr.store(res5)
    arg5_ptr.store(res5)
    arg4_ptr.store(res5)
    arg5_ptr.store(res5)


class TestSymbolSemantics(unittest.TestCase):
    def test_basic_graph_test(self):
        @llvm.struct_type("context")
        class ctx_type:
            _args: llvm.field_group(llvm.DType.i32(f"arg{i}") for i in range(1, 10))

        jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor("basic_graph_test", ctx_type)

        @llvm.cursor_module(jit, cursor, finalize=False)
        def module():
            @llvm.module_fn(jit)
            def sample_fn_name(ctx):
                llvm.FunctionContext.mk_named_stack_var("test_var", llvm.DType.i32(),
                                            llvm.Value.from_int32(0))
                llvm.FunctionContext.mk_named_stack_var("res5", llvm.DType.i32(),
                                            llvm.Value.from_int32(0))
                _code_fn_body()
                llvm.FunctionContext.fence("another_section")
                arg4 = ctx["arg4"]
                arg5 = ctx["arg5"]
                arg6 = ctx["arg6"]
                res5 = llvm.FunctionContext.pop("res5")
                arg4.store(res5)
                arg5.store(llvm.FunctionContext.pop("test_var"))
                arg6.store(res5)
                return res5

        pkg = llvm.Package(ctx_type)
        pkg.add(cursor)
        cursor.cleanup()
        jit.add_package(pkg)
        self.assertFalse(module.is_init())
        ns = jit.get_global_namespace()
        args_struct = ns.struct_info("context")
        sample_fn = ns.event_fn_info("sample_fn_name")
        for i in range(10):
            obj = llvm.RuntimeObject.from_type(args_struct)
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
            self.assertEqual(obj.get_int32("arg4"), res5)
            self.assertEqual(obj.get_int32("arg5"), res5 * 2)
            self.assertEqual(obj.get_int32("arg6"), res5)

    def test_lazy_load_logic(self):
        fn_ft = llvm.DType.fn()

        @llvm.struct_type("context")
        class ctx_type:
            fn_ptr_field: fn_ft.ref
            result: llvm.DType.i32
            _args: llvm.field_group(llvm.DType.i32(f"arg{i}") for i in range(1, 6))

        jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor("lazy_load_logic", ctx_type)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def double_arg(ctx):
                for name in ("arg1", "arg2", "arg3", "arg4"):
                    v = ctx.field(name).load()
                    ctx.field(name).store(v + v)
                for _ in range(5):
                    arg5 = ctx["arg5"].load()
                    ctx["arg5"].store(arg5 + arg5)
                    ctx["arg5"].store(arg5 + arg5 + arg5)
                    ctx["arg5"].store(arg5 + arg5)
                    ctx["arg5"].store(arg5 + arg5 + arg5)

            @llvm.module_fn(jit)
            def double_arg_section(ctx):
                for i in range(5):
                    llvm.FunctionContext.fence(f"section_{i}")
                    # Each section must observe the previous section's stores, so
                    # these are current-value reads (lazy_load), not entry snapshots.
                    for name in ("arg1", "arg2", "arg3", "arg4"):
                        v = ctx.field(name).lazy_load()
                        ctx.field(name).store(v + v)
                    arg5 = ctx["arg5"].lazy_load()
                    ctx["arg5"].store(arg5 + arg5)
                    ctx["arg5"].store(arg5 + arg5 + arg5)
                    ctx["arg5"].store(arg5 + arg5)
                    ctx["arg5"].store(arg5 + arg5 + arg5)

        ns = jit.get_global_namespace()
        args_def = ns.struct_info("context")
        double_arg = ns.event_fn_info("double_arg")
        double_arg_section = ns.event_fn_info("double_arg_section")
        self.assertEqual(args_def.num_fields(), 7)
        fn_field = args_def.field(args_def.field_index("fn_ptr_field"))
        self.assertTrue(fn_field.is_ref())
        self.assertTrue(fn_field.inner_type().is_fn())
        for i in range(10):
            obj = llvm.RuntimeObject.from_type(args_def)
            obj.set_fn("fn_ptr_field", _callback_fn)
            obj.set_int32("result", 0)
            obj.set_int32("arg1", i + 1)
            obj.set_int32("arg2", i + 2)
            obj.set_int32("arg3", i + 3)
            obj.set_int32("arg4", i + 4)
            obj.set_int32("arg5", i + 5)
            obj.freeze()
            double_arg.bind(obj).on_event()
            self.assertEqual(obj.get_int32("arg1"), 2 * (i + 1))
            self.assertEqual(obj.get_int32("arg2"), 2 * (i + 2))
            self.assertEqual(obj.get_int32("arg3"), 2 * (i + 3))
            self.assertEqual(obj.get_int32("arg4"), 2 * (i + 4))
            self.assertEqual(obj.get_int32("arg5"), 3 * (i + 5))
            self.assertEqual(obj.get_int32("result"), 0)
        for i in range(10):
            obj = llvm.RuntimeObject.from_type(args_def)
            obj.set_fn("fn_ptr_field", _callback_fn)
            obj.set_int32("result", 0)
            obj.set_int32("arg1", i + 1)
            obj.set_int32("arg2", i + 2)
            obj.set_int32("arg3", i + 3)
            obj.set_int32("arg4", i + 4)
            obj.set_int32("arg5", i + 5)
            obj.freeze()
            double_arg_section.bind(obj).on_event()
            self.assertEqual(obj.get_int32("arg1"), 32 * (i + 1))
            self.assertEqual(obj.get_int32("arg2"), 32 * (i + 2))
            self.assertEqual(obj.get_int32("arg3"), 32 * (i + 3))
            self.assertEqual(obj.get_int32("arg4"), 32 * (i + 4))
            self.assertEqual(obj.get_int32("arg5"), 60466176 * (i + 5))
            self.assertEqual(obj.get_int32("result"), 0)

    def test_value_sink_ordering_logic(self):
        fn_ft = llvm.DType.fn()

        @llvm.struct_type("context")
        class ctx_type:
            fn_ptr_field: fn_ft.ref
            result: llvm.DType.i32
            _args: llvm.field_group(llvm.DType.i32(f"arg{i}") for i in range(1, 6))

        jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor("value_sink_ordering_logic", ctx_type)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def double_arg(ctx):
                for name in ("arg1", "arg2", "arg3", "arg4"):
                    v = ctx.field(name).load()
                    ctx.field(name).store(v + v)
                arg5 = ctx["arg5"].load()
                ctx["arg5"].store(arg5 + arg5)
                ctx["arg5"].store(arg5 + arg5 + arg5)
                ctx["arg5"].store(arg5 + arg5)
                ctx["arg5"].store(arg5 + arg5 + arg5)

            @llvm.module_fn(jit)
            def call_fn_ptr(ctx):
                a4 = ctx["arg4"].load()
                ctx["arg4"].store(a4 + llvm.Value.from_int32(1000))
                c1 = double_arg.call_fn()
                c2 = double_arg.call_fn()
                _c3 = double_arg.call_fn()
                ctx["arg3"].store(c1 + c2)
                ctx["arg3"].store(c1 + c2)
                ctx["arg3"].store(c1 + c2)
                fn_ptr_val = ctx["fn_ptr_field"]
                cr1 = fn_ptr_val.call_fn()
                _cr2 = fn_ptr_val.call_fn()
                ctx["result"].store(cr1)
                ctx["arg2"].store(llvm.Value.from_int32(100))
                for _ in range(10):
                    a1 = ctx["arg1"].load()
                    a2 = ctx["arg2"].load()
                    ctx["arg2"].store(a1 + a2)

        ns = jit.get_global_namespace()
        args_def = ns.struct_info("context")
        call_fn_ptr = ns.event_fn_info("call_fn_ptr")
        for i in range(5):
            obj = llvm.RuntimeObject.from_type(args_def)
            obj.set_fn("fn_ptr_field", _callback_fn)
            obj.set_int32("result", 0)
            obj.set_int32("arg1", i + 1)
            obj.set_int32("arg2", i + 2)
            obj.set_int32("arg3", i + 3)
            obj.set_int32("arg4", i + 4)
            obj.set_int32("arg5", i + 5)
            obj.freeze()
            pre_a1 = obj.get_int32("arg1")
            pre_a2 = obj.get_int32("arg2")
            pre_a4 = obj.get_int32("arg4")
            pre_a5 = obj.get_int32("arg5")
            s = pre_a1 + pre_a2
            call_fn_ptr.bind(obj).on_event()
            self.assertEqual(obj.get_int32("arg1"), 8 * pre_a1)
            self.assertEqual(obj.get_int32("arg2"), s)
            self.assertEqual(obj.get_int32("arg3"), 0)
            self.assertEqual(obj.get_int32("arg4"), 8 * (pre_a4 + 1000))
            self.assertEqual(obj.get_int32("arg5"), 27 * pre_a5)
            self.assertEqual(obj.get_int32("result"), 42)

    def test_hierarchical_def(self):
        int32_ft = llvm.DType.i32("elem")
        arr5_ft = int32_ft.array(5, "arr")
        names = ["arg1", "arg2", "arg1_fn_bkp", "arg2_fn_bkp",
                 "arg1_bkp_pre", "arg2_bkp_pre", "arg1_bkp_post", "arg2_bkp_post",
                 "arg1_bkp_section_post", "arg2_bkp_section_post", "arr_idx"]

        @llvm.struct_type("context")
        class ctx_type:
            _scalars: llvm.field_group(llvm.DType.i32(n) for n in names)
            arg_arr1: arr5_ft.ref
            arg_arr2: arr5_ft.ref
        jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor("hierarchical_def", ctx_type)
        with llvm.CursorContext(cursor):
            ctx = llvm.Value.context()
            arr_idx = ctx["arr_idx"].load()
            arg1_ptr = ctx["arg1"]
            arg2_ptr = ctx["arg2"]
            arg1_fn_bkp_ptr = ctx["arg1_fn_bkp"]
            arg2_fn_bkp_ptr = ctx["arg2_fn_bkp"]
            arg1_bkp_pre_ptr = ctx["arg1_bkp_pre"]
            arg2_bkp_pre_ptr = ctx["arg2_bkp_pre"]
            arg1_bkp_post_ptr = ctx["arg1_bkp_post"]
            arg2_bkp_post_ptr = ctx["arg2_bkp_post"]
            arg1_bkp_section_post_ptr = ctx["arg1_bkp_section_post"]
            arg2_bkp_section_post_ptr = ctx["arg2_bkp_section_post"]
            arg_arr1_ptr = ctx["arg_arr1"]
            arg_arr2_ptr = ctx["arg_arr2"]
            arg1 = arg1_ptr.load()
            arg2 = arg2_ptr.load()
            _arg2_cast = arg2.cast(llvm.DType.i32().ref())

            module = cursor.main_module()
            on_event_fn = module.create_function("on_big_event")
            fibo_fn = module.create_function("fibonacci_calc")
            arr_copy_fn = module.create_function("arr_copy_fn")
            llvm.FunctionContext.set_fn(on_event_fn)
            with llvm.FunctionContext(fibo_fn):
                arg1_ptr.store(arg2)
                arg2_ptr.store(arg1 + arg2)
                arg1_fn_bkp_ptr.store(arg1)
                arg2_fn_bkp_ptr.store(arg2)
                llvm.FunctionContext.do_return(0)
            with llvm.FunctionContext(arr_copy_fn):
                arg_arr2_ptr[arr_idx].store(
                    arg_arr1_ptr[arr_idx].load())
                llvm.FunctionContext.do_return(0)
            arg1_bkp_pre_ptr.store(arg1)
            arg2_bkp_pre_ptr.store(arg2)
            fibo_fn.call_fn()
            arr_copy_fn.call_fn()
            arg1_bkp_post_ptr.store(arg1)
            arg2_bkp_post_ptr.store(arg2)
            llvm.FunctionContext.fence("section_break")
            arg1_bkp_section_post_ptr.store(arg1_ptr.lazy_load())
            arg2_bkp_section_post_ptr.store(arg2_ptr.lazy_load())
            llvm.FunctionContext.do_return(arg1_ptr.lazy_load())
            module.get_function("on_big_event").verify()
        pkg = llvm.Package(ctx_type)
        pkg.add(cursor)
        jit.add_package(pkg)
        ns = jit.get_global_namespace()
        args_struct = ns.struct_info("context")
        sample_fn = ns.event_fn_info("on_big_event")
        obj = llvm.RuntimeObject.from_type(args_struct)
        arr1 = llvm.RuntimeObject.from_type(llvm.DType.i32().array(5))
        arr2 = llvm.RuntimeObject.from_type(llvm.DType.i32().array(5))
        obj.set_object("arg_arr1", arr1)
        obj.set_object("arg_arr2", arr2)
        self.assertTrue(obj.freeze())
        obj.set_int32("arg1", 1)
        obj.set_int32("arg2", 1)
        for i in range(30):
            a1_prev = obj.get_int32("arg1")
            a2_prev = obj.get_int32("arg2")
            obj.set_int32("arg1_fn_bkp", i + 2)
            obj.set_int32("arr_idx", i % 5)
            for j in range(5):
                arr1.set_int32_at(j, i * 10 + 1)
                arr2.set_int32_at(j, -1)
            new_value = a1_prev + a2_prev
            r = sample_fn.bind(obj).on_event()
            self.assertEqual(obj.get_int32("arg1"), a2_prev)
            self.assertEqual(obj.get_int32("arg2"), new_value)
            self.assertEqual(obj.get_int32("arg1_fn_bkp"), a1_prev)
            self.assertEqual(obj.get_int32("arg2_fn_bkp"), a2_prev)
            self.assertEqual(obj.get_int32("arg1_bkp_pre"), a1_prev)
            self.assertEqual(obj.get_int32("arg2_bkp_pre"), a2_prev)
            self.assertEqual(obj.get_int32("arg1_bkp_post"), a1_prev)
            self.assertEqual(obj.get_int32("arg2_bkp_post"), a2_prev)
            self.assertEqual(obj.get_int32("arg1_bkp_section_post"),
                             obj.get_int32("arg1"))
            self.assertEqual(obj.get_int32("arg2_bkp_section_post"),
                             obj.get_int32("arg2"))
            self.assertEqual(arr1.get_int32_at(i % 5), arr2.get_int32_at(i % 5))
            self.assertEqual(r, obj.get_int32("arg1"))


if __name__ == "__main__":
    unittest.main()
