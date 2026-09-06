#!/usr/bin/env python3
# Vectorization test: build a <4 x f32> from scalar lanes, map it, and read the
# lanes back. Exercises vec_from_value + splat + element-wise vector compare,
# plus the horizontal-reduction / permute / fma batch on top.

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm


class VectorizeTest(unittest.TestCase):
    def test_vec_from_value_map_and_compare(self):
        @llvm.struct_type
        class vec_ctx:
            in0: llvm.DType.f32
            in1: llvm.DType.f32
            in2: llvm.DType.f32
            in3: llvm.DType.f32
            out0: llvm.DType.f32
            out1: llvm.DType.f32
            out2: llvm.DType.f32
            out3: llvm.DType.f32
            lt0: llvm.DType.i32
            lt1: llvm.DType.i32
            lt2: llvm.DType.i32
            lt3: llvm.DType.i32

        jit = llvm.Executor(vec_ctx)
        cursor = llvm.Cursor("vec", vec_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def vec_fn(ctx):
                lanes = [ctx[f"in{i}"].load() for i in range(4)]
                v = llvm.Value.vec_from_value(lanes)
                assert v.type().is_vector()
                two = llvm.Value.from_float32(2.0).splat(4)
                one = llvm.Value.from_float32(1.0).splat(4)
                mapped = v * two + one
                for i in range(4):
                    ctx[f"out{i}"].store(mapped.load_vector_entry(i))
                lt = v.lt(llvm.Value.from_float32(2.0).splat(4))
                for i in range(4):
                    bit = lt.load_vector_entry(i).cast(llvm.DType.i32())
                    ctx[f"lt{i}"].store(bit)

        ns = jit.get_global_namespace()
        args = ns.struct_info("vec_ctx")
        fn = ns.event_fn_info("vec_fn")

        rows = [
            (0.0, 1.0, 2.0, 3.0),
            (-1.5, 10.0, 0.25, -100.0),
            (2.0, 2.0, 2.0, 2.0),
        ]
        for row in rows:
            obj = llvm.RuntimeObject.from_type(args)
            obj.allocate()
            for i in range(4):
                obj.set_float32(f"in{i}", row[i])
            obj.freeze()
            fn.bind(obj).on_event()

            for i in range(4):
                self.assertAlmostEqual(
                    obj.get_float32(f"out{i}"), row[i] * 2.0 + 1.0, places=5)
                self.assertEqual(
                    obj.get_int32(f"lt{i}"), 1 if row[i] < 2.0 else 0)

    def test_reductions_shuffle_and_fma(self):
        @llvm.struct_type
        class red_ctx:
            in0: llvm.DType.f32
            in1: llvm.DType.f32
            in2: llvm.DType.f32
            in3: llvm.DType.f32
            sel0: llvm.DType.f32
            sel1: llvm.DType.f32
            sel2: llvm.DType.f32
            sel3: llvm.DType.f32
            rsum: llvm.DType.f32
            rprod: llvm.DType.f32
            rmin: llvm.DType.f32
            rmax: llvm.DType.f32
            m_any: llvm.DType.i32
            m_all: llvm.DType.i32
            m_none: llvm.DType.i32
            nb0: llvm.DType.f32
            nrm0: llvm.DType.f32
            iot3: llvm.DType.f32
            sqv2: llvm.DType.f32
            fmas: llvm.DType.f32
            shf0: llvm.DType.f32
            blc: llvm.DType.f32
            ci2: llvm.DType.i32

        jit = llvm.Executor(red_ctx)
        cursor = llvm.Cursor("red", red_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def red_fn(ctx):
                lanes = [ctx[f"in{i}"].load() for i in range(4)]
                v = llvm.Value.vec_from_value(lanes)

                # vector select: (in[i] < 2) ? in[i] : 2 == min(in[i], 2).
                lt = v.lt(llvm.Value.from_float32(2.0).splat(4))
                sel = lt.cond(v, llvm.Value.from_float32(2.0).splat(4))
                assert sel.type().is_vector()
                for i in range(4):
                    ctx[f"sel{i}"].store(sel.load_vector_entry(i))

                # horizontal reductions -> scalar.
                rsum = v.reduce_add()
                assert rsum.type().is_scalar()
                ctx["rsum"].store(rsum)
                ctx["rprod"].store(v.reduce_mul())
                ctx["rmin"].store(v.reduce_min())
                ctx["rmax"].store(v.reduce_max())

                i32 = llvm.DType.i32()
                # mask reductions over lt -> scalar bool -> i32.
                ctx["m_any"].store(lt.any().cast(i32))
                ctx["m_all"].store(lt.all().cast(i32))
                ctx["m_none"].store(lt.none().cast(i32))

                # reduce_add_broadcast lane 0 == sum; normalize lane 0 == in0/sum.
                ctx["nb0"].store(v.reduce_add_broadcast().load_vector_entry(0))
                ctx["nrm0"].store(v.normalize().load_vector_entry(0))

                # iota(f32, 4) lane 3 == 3.0.
                iot = llvm.Value.iota(llvm.DType.f32(), 4)
                ctx["iot3"].store(iot.load_vector_entry(3))

                # element-wise vector sqrt; lane 2.
                sqv = v.sqrt()
                assert sqv.type().is_vector()
                ctx["sqv2"].store(sqv.load_vector_entry(2))

                # scalar fma: in0 * in1 + in2.
                ctx["fmas"].store(lanes[0].fma(lanes[1], lanes[2]))

                # shuffle reverse lane 0 == in3; broadcast_lane(2) lane 0 == in2.
                ctx["shf0"].store(v.shuffle([3, 2, 1, 0]).load_vector_entry(0))
                ctx["blc"].store(v.broadcast_lane(2).load_vector_entry(0))

                # element-wise vector cast <4 x f32> -> <4 x i32> (truncate); lane 2.
                vi = v.cast(i32.vector(4))
                ctx["ci2"].store(vi.load_vector_entry(2))

        ns = jit.get_global_namespace()
        args = ns.struct_info("red_ctx")
        fn = ns.event_fn_info("red_fn")

        rows = [
            (0.0, 1.0, 2.0, 3.0),
            (-1.5, 10.0, 0.25, -100.0),
            (2.0, 2.0, 2.0, 2.0),
        ]
        for row in rows:
            obj = llvm.RuntimeObject.from_type(args)
            obj.allocate()
            for i in range(4):
                obj.set_float32(f"in{i}", row[i])
            obj.freeze()
            fn.bind(obj).on_event()

            for i in range(4):
                want_sel = row[i] if row[i] < 2.0 else 2.0
                self.assertAlmostEqual(obj.get_float32(f"sel{i}"), want_sel, places=5)

            want_sum = sum(row)
            want_prod = math.prod(row)
            self.assertAlmostEqual(obj.get_float32("rsum"), want_sum, places=4)
            self.assertAlmostEqual(obj.get_float32("rprod"), want_prod, places=4)
            self.assertAlmostEqual(obj.get_float32("rmin"), min(row), places=5)
            self.assertAlmostEqual(obj.get_float32("rmax"), max(row), places=5)

            want_any = 1 if any(x < 2.0 for x in row) else 0
            want_all = 1 if all(x < 2.0 for x in row) else 0
            self.assertEqual(obj.get_int32("m_any"), want_any)
            self.assertEqual(obj.get_int32("m_all"), want_all)
            self.assertEqual(obj.get_int32("m_none"), 0 if want_any else 1)

            self.assertAlmostEqual(obj.get_float32("nb0"), want_sum, places=4)
            self.assertAlmostEqual(obj.get_float32("nrm0"), row[0] / want_sum, places=5)
            self.assertAlmostEqual(obj.get_float32("iot3"), 3.0, places=5)
            self.assertAlmostEqual(obj.get_float32("sqv2"), math.sqrt(row[2]), places=5)
            self.assertAlmostEqual(
                obj.get_float32("fmas"), row[0] * row[1] + row[2], places=4)
            self.assertAlmostEqual(obj.get_float32("shf0"), row[3], places=5)
            self.assertAlmostEqual(obj.get_float32("blc"), row[2], places=5)
            self.assertEqual(obj.get_int32("ci2"), int(row[2]))


    def test_bitwise_reductions(self):
        @llvm.struct_type
        class bits_ctx:
            in0: llvm.DType.i32
            in1: llvm.DType.i32
            in2: llvm.DType.i32
            in3: llvm.DType.i32
            ror: llvm.DType.i32
            rand: llvm.DType.i32
            m_or: llvm.DType.i32
            m_and: llvm.DType.i32
            m_any: llvm.DType.i32
            m_all: llvm.DType.i32
            m_none: llvm.DType.i32

        jit = llvm.Executor(bits_ctx)
        cursor = llvm.Cursor("bits", bits_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def bits_fn(ctx):
                i32 = llvm.DType.i32()
                lanes = [ctx[f"in{i}"].load() for i in range(4)]
                v = llvm.Value.vec_from_value(lanes)

                # bitwise reductions over an integer vector -> scalar.
                ror = v.reduce_or()
                assert ror.type().is_scalar()
                ctx["ror"].store(ror)
                ctx["rand"].store(v.reduce_and())

                # over a <4 x bool> mask, reduce_or == any and reduce_and == all.
                mask = v.gt(llvm.Value.from_int32(0).splat(4))
                ctx["m_or"].store(mask.reduce_or().cast(i32))
                ctx["m_and"].store(mask.reduce_and().cast(i32))
                ctx["m_any"].store(mask.any().cast(i32))
                ctx["m_all"].store(mask.all().cast(i32))
                ctx["m_none"].store(mask.reduce_or().bit_not().cast(i32))

        ns = jit.get_global_namespace()
        args = ns.struct_info("bits_ctx")
        fn = ns.event_fn_info("bits_fn")

        rows = [
            (1, 2, 4, 8),
            (7, 3, 15, 11),
            (0, 0, 0, 0),
            (5, 0, 5, 5),
        ]
        for row in rows:
            obj = llvm.RuntimeObject.from_type(args)
            obj.allocate()
            for i in range(4):
                obj.set_int32(f"in{i}", row[i])
            obj.freeze()
            fn.bind(obj).on_event()

            want_or = 0
            want_and = -1
            for x in row:
                want_or |= x
                want_and &= x
            self.assertEqual(obj.get_int32("ror"), want_or)
            self.assertEqual(obj.get_int32("rand"), want_and)

            want_any = 1 if any(x > 0 for x in row) else 0
            want_all = 1 if all(x > 0 for x in row) else 0
            self.assertEqual(obj.get_int32("m_or"), want_any)
            self.assertEqual(obj.get_int32("m_and"), want_all)
            self.assertEqual(obj.get_int32("m_any"), want_any)
            self.assertEqual(obj.get_int32("m_all"), want_all)
            self.assertEqual(obj.get_int32("m_none"), 0 if want_any else 1)


    def test_prefix_sum(self):
        @llvm.struct_type
        class scan_ctx:
            in0: llvm.DType.f32
            in1: llvm.DType.f32
            in2: llvm.DType.f32
            in3: llvm.DType.f32
            ps0: llvm.DType.f32
            ps1: llvm.DType.f32
            ps2: llvm.DType.f32
            ps3: llvm.DType.f32

        jit = llvm.Executor(scan_ctx)
        cursor = llvm.Cursor("scan", scan_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def scan_fn(ctx):
                lanes = [ctx[f"in{i}"].load() for i in range(4)]
                v = llvm.Value.vec_from_value(lanes)
                ps = v.prefix_sum()
                assert ps.type().is_vector()
                for i in range(4):
                    ctx[f"ps{i}"].store(ps.load_vector_entry(i))

        ns = jit.get_global_namespace()
        args = ns.struct_info("scan_ctx")
        fn = ns.event_fn_info("scan_fn")

        rows = [
            (0.0, 1.0, 2.0, 3.0),
            (-1.5, 10.0, 0.25, -100.0),
            (2.0, 2.0, 2.0, 2.0),
        ]
        for row in rows:
            obj = llvm.RuntimeObject.from_type(args)
            obj.allocate()
            for i in range(4):
                obj.set_float32(f"in{i}", row[i])
            obj.freeze()
            fn.bind(obj).on_event()

            acc = 0.0
            for i in range(4):
                acc += row[i]
                self.assertAlmostEqual(obj.get_float32(f"ps{i}"), acc, places=4)

    def test_masked_load_store(self):
        VW = 4
        arr_ref = llvm.DType.f32("e").array(VW).ref("arr")
        mout_ref = llvm.DType.f32("e").array(VW).ref("mout")
        lds = [llvm.DType.f32(f"ld{i}") for i in range(VW)]
        masked_ctx = llvm.DType.mk_struct("py_masked_ctx", [arr_ref, mout_ref, *lds])

        jit = llvm.Executor(masked_ctx)
        cursor = llvm.Cursor("py_masked", masked_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def masked_fn(ctx):
                iota = llvm.Value.iota(llvm.DType.i32(), VW)
                mask = iota.lt(llvm.Value.from_int32(2))          # {T,T,F,F}
                passthru = llvm.Value.from_float32(-1.0).splat(VW)
                loaded = ctx["arr"].masked_load(mask, passthru)
                assert loaded.type().is_vector()
                for i in range(VW):
                    ctx[f"ld{i}"].store(loaded.load_vector_entry(i))

                storeval = llvm.Value.vec_from_value(
                    [llvm.Value.from_float32(x) for x in (10.0, 20.0, 30.0, 40.0)])
                ctx["mout"].masked_store(storeval, mask)

        ns = jit.get_global_namespace()
        args = ns.struct_info("py_masked_ctx")
        fn = ns.event_fn_info("masked_fn")

        arr_in = [5.0, 6.0, 7.0, 8.0]
        obj = llvm.RuntimeObject.from_type(args)
        obj.allocate()

        f32_arr = llvm.DType.f32().array(VW)
        arr_obj = llvm.RuntimeObject.from_type(f32_arr)
        for i in range(VW):
            arr_obj.set_float32_at(i, arr_in[i])
        obj.set_object("arr", arr_obj)
        mout_obj = llvm.RuntimeObject.from_type(f32_arr)
        for i in range(VW):
            mout_obj.set_float32_at(i, 0.0)
        obj.set_object("mout", mout_obj)

        obj.freeze()
        fn.bind(obj).on_event()

        for i in range(VW):
            want = arr_in[i] if i < 2 else -1.0
            self.assertAlmostEqual(obj.get_float32(f"ld{i}"), want, places=5)

        mout_after = obj.get_object("mout")
        want_store = [10.0, 20.0, 0.0, 0.0]
        for i in range(VW):
            self.assertAlmostEqual(mout_after.get_float32_at(i), want_store[i], places=5)

    def test_vector_slice_load_store(self):
        VW = 4
        arr_ref = llvm.DType.f32("e").array(VW).ref("arr")
        sout_ref = llvm.DType.f32("e").array(VW).ref("sout")
        lds = [llvm.DType.f32(f"ld{i}") for i in range(VW)]
        slice_ctx = llvm.DType.mk_struct("py_slice_ctx", [arr_ref, sout_ref, *lds])

        jit = llvm.Executor(slice_ctx)
        cursor = llvm.Cursor("py_slice", slice_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def slice_fn(ctx):
                off = llvm.Value.from_int32(0)
                loaded = ctx["arr"].load_vector_slice(off, VW)
                assert loaded.type().is_vector()
                for i in range(VW):
                    ctx[f"ld{i}"].store(loaded.load_vector_entry(i))
                ctx["sout"].store_vector_slice(off, loaded)

        ns = jit.get_global_namespace()
        args = ns.struct_info("py_slice_ctx")
        fn = ns.event_fn_info("slice_fn")

        arr_in = [5.0, 6.0, 7.0, 8.0]
        obj = llvm.RuntimeObject.from_type(args)
        obj.allocate()

        f32_arr = llvm.DType.f32().array(VW)
        arr_obj = llvm.RuntimeObject.from_type(f32_arr)
        for i in range(VW):
            arr_obj.set_float32_at(i, arr_in[i])
        obj.set_object("arr", arr_obj)
        sout_obj = llvm.RuntimeObject.from_type(f32_arr)
        for i in range(VW):
            sout_obj.set_float32_at(i, 0.0)
        obj.set_object("sout", sout_obj)

        obj.freeze()
        fn.bind(obj).on_event()

        for i in range(VW):
            self.assertAlmostEqual(obj.get_float32(f"ld{i}"), arr_in[i], places=5)

        sout_after = obj.get_object("sout")
        for i in range(VW):
            self.assertAlmostEqual(sout_after.get_float32_at(i), arr_in[i], places=5)

    def test_gather_scatter(self):
        VW = 4
        arr_ref = llvm.DType.f32("e").array(VW).ref("arr")
        gout_ref = llvm.DType.f32("e").array(VW).ref("gout")
        gls = [llvm.DType.f32(f"gl{i}") for i in range(VW)]
        gs_ctx = llvm.DType.mk_struct("py_gs_ctx", [arr_ref, gout_ref, *gls])

        jit = llvm.Executor(gs_ctx)
        cursor = llvm.Cursor("py_gs", gs_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def gs_fn(ctx):
                iota = llvm.Value.iota(llvm.DType.i32(), VW)
                mask = iota.lt(llvm.Value.from_int32(2))          # {T,T,F,F}
                passthru = llvm.Value.from_float32(-1.0).splat(VW)
                index = llvm.Value.vec_from_value(
                    [llvm.Value.from_int32(x) for x in (3, 2, 1, 0)])
                gathered = ctx["arr"].gather(index, mask, passthru)
                assert gathered.type().is_vector()
                for i in range(VW):
                    ctx[f"gl{i}"].store(gathered.load_vector_entry(i))

                scatterval = llvm.Value.vec_from_value(
                    [llvm.Value.from_float32(x) for x in (10.0, 20.0, 30.0, 40.0)])
                ctx["gout"].scatter(index, scatterval, mask)

        ns = jit.get_global_namespace()
        args = ns.struct_info("py_gs_ctx")
        fn = ns.event_fn_info("gs_fn")

        arr_in = [5.0, 6.0, 7.0, 8.0]
        obj = llvm.RuntimeObject.from_type(args)
        obj.allocate()

        f32_arr = llvm.DType.f32().array(VW)
        arr_obj = llvm.RuntimeObject.from_type(f32_arr)
        for i in range(VW):
            arr_obj.set_float32_at(i, arr_in[i])
        obj.set_object("arr", arr_obj)
        gout_obj = llvm.RuntimeObject.from_type(f32_arr)
        for i in range(VW):
            gout_obj.set_float32_at(i, 0.0)
        obj.set_object("gout", gout_obj)

        obj.freeze()
        fn.bind(obj).on_event()

        want_gather = [8.0, 7.0, -1.0, -1.0]
        for i in range(VW):
            self.assertAlmostEqual(obj.get_float32(f"gl{i}"), want_gather[i], places=5)

        gout_after = obj.get_object("gout")
        want_scatter = [0.0, 0.0, 20.0, 10.0]
        for i in range(VW):
            self.assertAlmostEqual(gout_after.get_float32_at(i), want_scatter[i], places=5)


if __name__ == "__main__":
    unittest.main()
