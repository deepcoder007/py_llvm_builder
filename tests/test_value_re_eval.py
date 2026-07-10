#!/usr/bin/env python3

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm


class ValueReEvalTest(unittest.TestCase):
    def test_replace_unary(self):
        @llvm.struct_type
        class ru_ctx:
            a: llvm.DType.f64

        jit = llvm.Executor(ru_ctx)
        cursor = llvm.Cursor("ru", ru_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def ru_fn(ctx):
                a = ctx["a"].load()
                expr = a.floor()
                vmap = llvm.ValueMap()
                vmap.add(a.floor(), a.ceil())
                rebuilt = expr.re_eval(vmap)
                # rebuilt is ceil(a), no longer floor(a).
                self.assertTrue(rebuilt.same(a.ceil()))
                self.assertFalse(rebuilt.same(a.floor()))
                # Original untouched (new-tree semantics).
                self.assertTrue(expr.same(a.floor()))

    def test_replace_binary(self):
        @llvm.struct_type
        class rb_ctx:
            a: llvm.DType.f64
            b: llvm.DType.f64

        jit = llvm.Executor(rb_ctx)
        cursor = llvm.Cursor("rb", rb_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def rb_fn(ctx):
                a = ctx["a"].load()
                b = ctx["b"].load()
                expr = a + b
                vmap = llvm.ValueMap()
                vmap.add(a + b, a * b)
                rebuilt = expr.re_eval(vmap)
                # rebuilt is a * b, no longer a + b.
                self.assertTrue(rebuilt.same(a * b))
                self.assertFalse(rebuilt.same(a + b))
                # Original untouched.
                self.assertTrue(expr.same(a + b))

    def test_leaf_substitute(self):
        @llvm.struct_type
        class lt_ctx:
            x: llvm.DType.f64
            y: llvm.DType.f64
            z: llvm.DType.f64

        jit = llvm.Executor(lt_ctx)
        cursor = llvm.Cursor("lt", lt_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def lt_fn(ctx):
                x = ctx["x"].load()
                y = ctx["y"].load()
                z = ctx["z"].load()
                expr = x + y
                vmap = llvm.ValueMap()
                vmap.add(x, z)
                rebuilt = expr.re_eval(vmap)
                # rebuilt is z + y, not x + y.
                self.assertTrue(rebuilt.same(z + y))
                self.assertFalse(rebuilt.same(x + y))

    # --- Substitute a loaded value over a nested path: a[0].b -> a[1].c.d. ----
    def test_load_substitute_path(self):
        cd_t = llvm.DType.mk_struct("cd_t",
                                    [llvm.DType.f64("d")])
        elem_t = llvm.DType.mk_struct("elem_t",
                                      [llvm.DType.f64("b"),
                                       cd_t.ref("c")])
        a_arr = elem_t.ref().array(2, "a")
        ctx_t = llvm.DType.mk_struct("lp_ctx",
                                     [a_arr.ref("a")])

        jit = llvm.Executor(ctx_t)
        cursor = llvm.Cursor("lp", ctx_t)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def lp_fn(ctx):
                pa = ctx["a"][0]["b"].load()
                pb = ctx["a"][1]["c"]["d"].load()
                self.assertTrue(pa.equals_type(pb))
                expr = pa.floor()
                vmap = llvm.ValueMap()
                vmap.add(pa, pb)
                rebuilt = expr.re_eval(vmap)
                # Now reads a[1].c.d, no longer a[0].b.
                self.assertTrue(rebuilt.same(pb.floor()))
                self.assertFalse(rebuilt.same(pa.floor()))

    def test_replace_binary_jit(self):
        @llvm.struct_type
        class rbj_ctx:
            a: llvm.DType.f64
            b: llvm.DType.f64
            o_orig: llvm.DType.f64
            o_sub: llvm.DType.f64

        jit = llvm.Executor(rbj_ctx)
        cursor = llvm.Cursor("rbj", rbj_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def rbj_fn(ctx):
                a = ctx["a"].load()
                b = ctx["b"].load()
                expr = a + b
                vmap = llvm.ValueMap()
                vmap.add(a + b, a * b)
                rebuilt = expr.re_eval(vmap)
                ctx["o_orig"].store(expr)
                ctx["o_sub"].store(rebuilt)

        ns = jit.get_global_namespace()
        args = ns.struct_info("rbj_ctx")
        fn = ns.event_fn_info("rbj_fn")
        obj = llvm.RuntimeObject.from_type(args)
        obj.allocate()
        obj.set_float64("a", 3.0)
        obj.set_float64("b", 4.0)
        obj.freeze()
        fn.bind(obj).on_event()
        self.assertAlmostEqual(obj.get_float64("o_orig"), 7.0)   # a + b
        self.assertAlmostEqual(obj.get_float64("o_sub"), 12.0)   # a * b

    # --- End-to-end JIT: substituting the loaded value (x -> y). -------------
    def test_load_substitute_jit(self):
        @llvm.struct_type
        class lsj_ctx:
            x: llvm.DType.f64
            y: llvm.DType.f64
            o_orig: llvm.DType.f64
            o_sub: llvm.DType.f64

        jit = llvm.Executor(lsj_ctx)
        cursor = llvm.Cursor("lsj", lsj_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def lsj_fn(ctx):
                px = ctx["x"].load()
                py = ctx["y"].load()
                expr = px.floor()
                vmap = llvm.ValueMap()
                vmap.add(px, py)
                rebuilt = expr.re_eval(vmap)
                ctx["o_orig"].store(expr)
                ctx["o_sub"].store(rebuilt)

        ns = jit.get_global_namespace()
        args = ns.struct_info("lsj_ctx")
        fn = ns.event_fn_info("lsj_fn")
        obj = llvm.RuntimeObject.from_type(args)
        obj.allocate()
        obj.set_float64("x", 3.7)
        obj.set_float64("y", 9.2)
        obj.freeze()
        fn.bind(obj).on_event()
        self.assertAlmostEqual(obj.get_float64("o_orig"), 3.0)   # floor(x)
        self.assertAlmostEqual(obj.get_float64("o_sub"), 9.0)    # floor(y)

    def test_complex_substitution(self):
        @llvm.struct_type
        class re_ctx:
            a: llvm.DType.i64
            b: llvm.DType.i64
            x: llvm.DType.i64
            y: llvm.DType.i64
            z: llvm.DType.i64
            sum: llvm.DType.i64
            sum_reval: llvm.DType.i64
            sum_reval_2: llvm.DType.i64
            sum_reval_3: llvm.DType.i64

        jit = llvm.Executor(re_ctx)
        cursor = llvm.Cursor("complex_re_eval", re_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def re_eval_fn(ctx):
                a = ctx["a"].load()
                b = ctx["b"].load()
                x = ctx["x"].load()
                y = ctx["y"].load()
                z = ctx["z"].load()

                cache2 = x + y + z
                total = (a + b) + cache2

                ctx["z"].store(x + y)
                ctx["sum"].store(total)

                m1 = llvm.ValueMap()
                m1.add(cache2, llvm.Value.from_int64(10000))
                ctx["sum_reval"].store(total.re_eval(m1))

                m2 = llvm.ValueMap()
                m2.add(a + b, llvm.Value.from_int64(10000))
                m2.add(b + x, llvm.Value.from_int64(200000))
                m2.add(x + y, llvm.Value.from_int64(3000000))
                m2.add(y + z, llvm.Value.from_int64(40000000))
                ctx["sum_reval_2"].store(total.re_eval(m2))

                m3 = llvm.ValueMap()
                m3.add(a, llvm.Value.from_int64(0))
                ctx["sum_reval_3"].store(total.re_eval(m3))

        ns = jit.get_global_namespace()
        args = ns.struct_info("re_ctx")
        fn = ns.event_fn_info("re_eval_fn")
        o = llvm.RuntimeObject.from_type(args)
        o.set_int64("a", 10)
        o.set_int64("b", 20)
        o.set_int64("x", 30)
        o.set_int64("y", 40)
        o.set_int64("z", 50)
        o.freeze()
        fn.bind(o).on_event()
        self.assertEqual(o.get_int64("z"), 70)              # x + y
        self.assertEqual(o.get_int64("sum"), 150)           # (a+b)+(x+y+z)
        self.assertEqual(o.get_int64("sum_reval"), 10030)   # (a+b)+10000
        self.assertEqual(o.get_int64("sum_reval_2"), 3010050)
        self.assertEqual(o.get_int64("sum_reval_3"), 140)   # a baked to 0


class ValueVisitorTest(unittest.TestCase):
    def test_walks_node_then_parents(self):
        @llvm.struct_type
        class vw_ctx:
            dummy: llvm.DType.f64

        jit = llvm.Executor(vw_ctx)
        cursor = llvm.Cursor("vw", vw_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def vw_fn(ctx):
                c1 = llvm.Value.from_int32(1)
                c2 = llvm.Value.from_int32(2)
                s = c1 + c2

                seen_is_root = []
                s.visit(lambda v: seen_is_root.append(v.same(s)))
                # Node first, then its parents (3 nodes total): s, c1, c2.
                self.assertEqual(len(seen_is_root), 3)
                self.assertTrue(seen_is_root[0])    # root visited first
                self.assertFalse(seen_is_root[1])
                self.assertFalse(seen_is_root[2])

    def test_dedups_shared_parents(self):
        @llvm.struct_type
        class vd_ctx:
            dummy: llvm.DType.f64

        jit = llvm.Executor(vd_ctx)
        cursor = llvm.Cursor("vd", vd_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def vd_fn(ctx):
                x = llvm.Value.from_int32(5)
                r = x + x   # both operands are the same node

                seen = []
                r.visit(lambda v: seen.append(1))
                # The shared operand is visited once: r and x => 2 nodes.
                self.assertEqual(len(seen), 2)


class ValueJitReEvalTest(unittest.TestCase):
    def test_bakes_scalar_loads(self):
        @llvm.struct_type
        class jre_ctx:
            a: llvm.DType.f64
            b: llvm.DType.f64
            out_live: llvm.DType.f64
            out_baked: llvm.DType.f64

        jit = llvm.Executor(jre_ctx)
        cursor = llvm.Cursor("jre", jre_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def jre_fn(ctx):
                a = ctx["a"].load()
                b = ctx["b"].load()
                expr = a + b

                # Build-time object with a=3, b=4 -> bake those loads into constants.
                spec = llvm.RuntimeObject.from_type(jre_ctx)
                spec.allocate()
                spec.set_float64("a", 3.0)
                spec.set_float64("b", 4.0)

                baked = expr.jit_re_eval(spec)
                # baked == const(3) + const(4); original untouched.
                self.assertTrue(baked.same(llvm.Value.from_float64(3.0) + llvm.Value.from_float64(4.0)))
                self.assertFalse(baked.same(expr))

                ctx["out_live"].store(expr)     # live a + b
                ctx["out_baked"].store(baked)   # frozen 3 + 4 == 7

        ns = jit.get_global_namespace()
        args = ns.struct_info("jre_ctx")
        fn = ns.event_fn_info("jre_fn")
        # Run with DIFFERENT args: baked output stays frozen, live one tracks input.
        obj = llvm.RuntimeObject.from_type(args)
        obj.allocate()
        obj.set_float64("a", 99.0)
        obj.set_float64("b", 99.0)
        obj.freeze()
        fn.bind(obj).on_event()
        self.assertAlmostEqual(obj.get_float64("out_live"), 198.0)   # a + b at runtime
        self.assertAlmostEqual(obj.get_float64("out_baked"), 7.0)    # frozen 3 + 4

    def test_gates_on_unset_ref(self):
        inner_t = llvm.DType.mk_struct("jre_inner", [llvm.DType.f64("v")])
        ctx_t = llvm.DType.mk_struct("jre2_ctx", [inner_t.ref("s"), llvm.DType.f64("out")])

        jit = llvm.Executor(ctx_t)
        cursor = llvm.Cursor("jit_re_eval_gate", ctx_t)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def jre2_fn(ctx):
                pv = ctx["s"]["v"].load()

                spec_unset = llvm.RuntimeObject.from_type(ctx_t)
                kept = pv.jit_re_eval(spec_unset)
                self.assertTrue(kept.same(pv))

                spec_set = llvm.RuntimeObject.from_type(ctx_t)
                s_obj = llvm.RuntimeObject.from_type(inner_t)
                s_obj.set_float64("v", 5.0)
                spec_set.set_object("s", s_obj)
                baked = pv.jit_re_eval(spec_set)
                self.assertTrue(baked.same(llvm.Value.from_float64(5.0)))
                self.assertFalse(baked.same(pv))

                ctx["out"].store(pv)

    def test_partial_precompute_many_vars(self):
        N_VARS = 12
        slot_t = llvm.DType.mk_struct("jre_slot", [llvm.DType.f64("v")])
        fields = [slot_t.ref("g{}".format(i)) for i in range(N_VARS)]
        fields.append(llvm.DType.f64("out_live"))
        fields += [llvm.DType.f64("out_bake{}".format(n)) for n in range(1, 5)]
        ctx_t = llvm.DType.mk_struct("jre_big_ctx", fields)

        coeff = [0.7 + 0.05 * i for i in range(N_VARS)]
        build_vals = [2.0 + 0.30 * i for i in range(N_VARS)]
        run_vals = [0.5 + 0.10 * i for i in range(N_VARS)]

        def oracle(x):
            acc = 1.0
            for i in range(N_VARS):
                acc = acc * coeff[i] + x[i]
                acc = acc + x[i] * x[i] * 0.25
                acc = acc - x[i] * 0.5
            return acc

        jit = llvm.Executor(ctx_t)
        cursor = llvm.Cursor("jit_re_eval_big", ctx_t)
        keep = []  # keep build-time slot objects alive

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def jre_big_fn(ctx):
                v = [ctx["g{}".format(i)]["v"].load() for i in range(N_VARS)]
                # Big arithmetic graph over all 12 variables.
                acc = llvm.Value.from_float64(1.0)
                for i in range(N_VARS):
                    acc = acc * llvm.Value.from_float64(coeff[i]) + v[i]
                    acc = acc + v[i] * v[i] * llvm.Value.from_float64(0.25)
                    acc = acc - v[i] * llvm.Value.from_float64(0.5)
                expr = acc

                load_kind = v[0].kind()   # derive LOAD kind from a known load

                def node_kinds(val):
                    ks = []
                    val.visit(lambda x: ks.append(x.kind()))
                    return ks

                all_kinds = node_kinds(expr)
                self.assertGreater(len(all_kinds), 100)   # >100 instructions
                self.assertEqual(sum(1 for k in all_kinds if k == load_kind),
                                 2 * N_VARS)               # ref-deref + scalar load per var

                out_names = ["out_bake1", "out_bake2", "out_bake3", "out_bake4"]
                prev_loads = 2 * N_VARS
                for n in range(1, 5):
                    spec = llvm.RuntimeObject.from_type(ctx_t)   # no allocate -> g* refs unset
                    for i in range(n):
                        slot = llvm.RuntimeObject.from_type(slot_t)
                        slot.set_float64("v", build_vals[i])
                        spec.set_object("g{}".format(i), slot)
                        keep.append(slot)
                    keep.append(spec)
                    baked = expr.jit_re_eval(spec)
                    baked_loads = sum(1 for k in node_kinds(baked) if k == load_kind)
                    self.assertEqual(baked_loads, 2 * (N_VARS - n))   # n vars baked
                    self.assertLess(baked_loads, prev_loads)
                    prev_loads = baked_loads
                    ctx[out_names[n - 1]].store(baked)
                ctx["out_live"].store(expr)

        ns = jit.get_global_namespace()
        args = ns.struct_info("jre_big_ctx")
        fn = ns.event_fn_info("jre_big_fn")

        o = llvm.RuntimeObject.from_type(args)
        run_slots = []
        for i in range(N_VARS):
            slot = llvm.RuntimeObject.from_type(slot_t)
            slot.set_float64("v", run_vals[i])
            o.set_object("g{}".format(i), slot)
            run_slots.append(slot)
        o.freeze()
        fn.bind(o).on_event()

        def approx(got, exp):
            return abs(got - exp) <= 1e-9 * (1.0 + abs(exp))

        self.assertTrue(approx(o.get_float64("out_live"), oracle(run_vals)))
        bake_names = ["out_bake1", "out_bake2", "out_bake3", "out_bake4"]
        for n in range(1, 5):
            mix = [build_vals[i] if i < n else run_vals[i] for i in range(N_VARS)]
            self.assertTrue(approx(o.get_float64(bake_names[n - 1]), oracle(mix)))


if __name__ == "__main__":
    unittest.main()
