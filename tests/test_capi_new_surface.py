"""Python port of `lang/c/tests/test_capi_new_surface.c`.

Covers the C ABI surface newly lifted out of the C++ core plus the pre-existing
binding gaps closed alongside it:

  - Value.vectorize            (lb_value_vectorize + LbVectorizeFn)
  - Value.events               (lb_value_events)
  - DType.is_superset_of       (lb_dtype_is_superset_of)
  - Cursor.rebuild_context     (lb_cursor_rebuild_context)
  - CursorContext.has_value    (lb_cursor_context_has_value)
  - RuntimeObject.contains / .is_borrowed
  - Tensor graph walk          (op / name / num_args / arg / perm / scalar_*)
  - collect_inputs             (lb_tensor_collect_inputs + accessors)
  - TensorModel.output_shape   (lb_tensor_model_output_shape)
  - Function.parent_module     (lb_function_parent_module)
  - Function.has_layout_error  (lb_function_has_layout_error)
  - FunctionContext.heap_seed  (lb_function_context_heap_seed)
  - Package.context_type       (lb_package_context_type)
  - __eq__ on the seven handle types that used to fall back to identity
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm
from llvm_builder_cffi import tensor_frontend as tf
from llvm_builder_cffi.tensor_lower import (
    Tensor,
    TensorOp,
    TensorScalarKind,
    collect_inputs,
)


class DTypeSupersetTest(unittest.TestCase):
    def test_is_superset_of(self):
        a = llvm.DType.i32("a")
        b = llvm.DType.f32("b")
        wide = llvm.DType.mk_struct("ctx", [a, b])
        narrow = llvm.DType.mk_struct("ctx", [a])

        # A struct carrying {a, b} satisfies a request for {a}, not the reverse.
        self.assertTrue(wide.is_superset_of(narrow))
        self.assertFalse(narrow.is_superset_of(wide))
        # Reflexive.
        self.assertTrue(wide.is_superset_of(wide))

        # Distinct from lossless-convertibility, which is about scalar widening.
        i32 = llvm.DType.i32()
        i64 = llvm.DType.i64()
        self.assertTrue(i32.is_lossless_convertible_to(i64))
        self.assertFalse(i64.is_superset_of(i32))


class ObjectPredicatesTest(unittest.TestCase):
    def _ctx(self):
        return llvm.DType.mk_struct(
            "obj_ctx", [llvm.DType.i32("x"), llvm.DType.f64("y")])

    def test_contains_on_owning_object(self):
        ctx = self._ctx()
        owned = llvm.RuntimeObject.from_type(ctx)
        self.assertFalse(owned._has_error())
        owned.allocate()

        self.assertTrue(owned.contains("x"))
        self.assertTrue(owned.contains("y"))
        self.assertFalse(owned.contains("not_a_field"))
        self.assertFalse(owned.contains(""))
        # `in` is the same predicate.
        self.assertIn("x", owned)
        self.assertNotIn("not_a_field", owned)
        # It owns its storage.
        self.assertFalse(owned.is_borrowed())

    def test_is_borrowed_on_wrapping_object(self):
        ctx = self._ctx()
        field_bytes = ctx.field_size()
        self.assertGreater(field_bytes, 0)
        # Caller-owned buffer; anchor it for the object's lifetime.
        buf = llvm.ffi.new("unsigned char[]", field_bytes)
        borrowed = llvm.RuntimeObject.wrap_buffer(
            ctx, llvm.ffi.cast("void *", buf), field_bytes, True)
        self.assertFalse(borrowed._has_error())

        self.assertTrue(borrowed.is_borrowed())
        self.assertTrue(borrowed.contains("x"))
        self.assertFalse(borrowed.contains("nope"))
        del borrowed

    def test_contains_on_non_struct(self):
        arr = llvm.DType.i32().array(4, "arr")
        obj = llvm.RuntimeObject.from_type(arr)
        obj.allocate()
        self.assertFalse(obj.contains("x"))


class CursorRebuildContextTest(unittest.TestCase):
    def test_rebuild_context(self):
        a = llvm.DType.i32("a")
        b = llvm.DType.f32("b")
        old_ctx = llvm.DType.mk_struct("rc_ctx", [a])
        new_ctx = llvm.DType.mk_struct("rc_ctx", [a, b])

        cursor = llvm.Cursor("rc_cursor", old_ctx)
        self.assertFalse(cursor._has_error())

        rebuilt = cursor.rebuild_context(new_ctx)
        self.assertFalse(rebuilt._has_error())

        # Cursor.context() hands back a REF to the struct, so unwrap one level
        # before counting fields.
        got = rebuilt.context()
        self.assertTrue(got.is_ref())
        self.assertTrue(got.inner_type().is_struct())
        self.assertEqual(got.inner_type().num_fields(), 2)

        # The source cursor is untouched.
        self.assertEqual(cursor.context().inner_type().num_fields(), 1)

    def test_non_struct_context_is_refused(self):
        old_ctx = llvm.DType.mk_struct("rc_ctx2", [llvm.DType.i32("a")])
        cursor = llvm.Cursor("rc_cursor2", old_ctx)
        bad = cursor.rebuild_context(llvm.DType.i32())
        self.assertTrue(bad._has_error())
        self.assertTrue(bad._error_log())


def _ev_ctx(a_events, b_events):
    """The same four-field struct every time; only the tags on `a` and `b`
    differ. An untagged field means the global event set, and the empty set is
    not a legal tag at all."""
    assert not llvm.ErrorContext.has_error()
    assert llvm.DType.i32("probe").events([])._has_error()
    llvm.ErrorContext.clear()

    a = llvm.DType.i32("a")
    b = llvm.DType.i32("b")
    if a_events:
        a = a.events(a_events)
    if b_events:
        b = b.events(b_events)
    t = llvm.DType.mk_struct("ev_rc_ctx", [
        a, b, llvm.DType.i32("out_a"), llvm.DType.i32("out_b")])
    assert not t._has_error()
    assert t.field_by_name("a").num_events() == len(a_events)
    assert t.field_by_name("b").num_events() == len(b_events)
    assert t.field_by_name("out_a").num_events() == 0
    assert t.field_by_name("out_b").num_events() == 0
    return t


def _event_names(field):
    return [field.event_name(i) for i in range(field.num_events())]


def _build_two_publishes(ctx_t, fn_name, scope_to_ev1):
    """One function publishing both outputs. Scoped to ev1 or global; the
    per-field event tags on the context decide which stores survive."""
    cursor = llvm.Cursor("ev_rc_mod", ctx_t)
    with llvm.CursorContext(cursor):
        mod = cursor.main_module()
        fn = (mod.create_function(fn_name, event=llvm.Event.from_name("ev1"))
              if scope_to_ev1 else mod.create_function(fn_name))
        assert not fn._has_error()
        assert fn.event().is_global() != scope_to_ev1
        with llvm.FunctionContext(fn):
            assert llvm.FunctionContext.event().is_global() != scope_to_ev1
            ctx = llvm.Value.context()
            a = ctx["a"].load()
            b = ctx["b"].load()
            assert not a.events().is_null()
            assert not b.events().is_null()
            ctx["out_a"].store(a + llvm.Value.from_int32(1))
            ctx["out_b"].store(b + llvm.Value.from_int32(2))
            llvm.FunctionContext.do_return(0)
    return cursor


def _cursor_ir(cursor):
    with llvm.CursorContext(cursor):
        ir = cursor.main_module().get_ir()
    assert ir
    return ir


def _cursor_fn_event(cursor, fn_name):
    with llvm.CursorContext(cursor):
        return cursor.main_module().get_function(fn_name).event()


def _jit_named(cursor, ctx_t, jit, fn_name):
    with llvm.CursorContext(cursor):
        assert jit.process_module_fn(cursor.main_module().get_function(fn_name))
        pkg = llvm.Package(ctx_t)
        assert pkg.add(cursor)
        jit.add_package(pkg)
    return jit.get_global_namespace().event_fn_info(fn_name)


def _run_two(fn, ctx_t, a, b):
    obj = llvm.RuntimeObject.from_type(ctx_t)
    obj.allocate()
    obj.set_int32("a", a)
    obj.set_int32("b", b)
    obj.set_int32("out_a", -1)
    obj.set_int32("out_b", -1)
    obj.freeze()
    assert obj.get_int32("out_a") == -1
    assert obj.get_int32("out_b") == -1
    fn.bind(obj).on_event()
    return obj.get_int32("out_a"), obj.get_int32("out_b")


class RebuildContextFieldEventsTest(unittest.TestCase):
    """Port of the two field-event cases in
    `src/unit_tests/test_rebuild_context.x.cpp`.

    `rebuild_context` re-runs the build log against a new context layout, so the
    per-field event tags are re-read and the event filter is applied afresh. The
    function's OWN event is a property of the function and is carried over
    untouched."""

    def _assert_same_shape_different_events(self, lhs, rhs):
        self.assertEqual(lhs.name(), rhs.name())
        self.assertEqual(lhs.num_fields(), rhs.num_fields())
        for i in range(lhs.num_fields()):
            self.assertEqual(lhs.field(i).name(), rhs.field(i).name())
            self.assertEqual(lhs.field(i).scalar_id(), rhs.field(i).scalar_id())
        self.assertNotEqual(_event_names(lhs.field_by_name("a")),
                            _event_names(rhs.field_by_name("a")))
        self.assertNotEqual(_event_names(lhs.field_by_name("b")),
                            _event_names(rhs.field_by_name("b")))

    def test_field_events_swapped_refilters_on_rebuild(self):
        llvm.ErrorContext.clear()

        ctx1 = _ev_ctx(["ev1"], ["ev2"])
        self.assertEqual(ctx1.field_by_name("a").event_name(0), "ev1")
        self.assertEqual(ctx1.field_by_name("b").event_name(0), "ev2")

        # Scoped to ev1, so only the `a`-tagged store survives the filter.
        cur1 = _build_two_publishes(ctx1, "on_ev1", True)
        self.assertFalse(cur1._has_error())
        self.assertEqual(_cursor_ir(cur1).count("store i32"), 1)

        ctx2 = _ev_ctx(["ev2"], ["ev1"])
        self.assertEqual(ctx2.field_by_name("a").event_name(0), "ev2")
        self.assertEqual(ctx2.field_by_name("b").event_name(0), "ev1")
        self._assert_same_shape_different_events(ctx1, ctx2)

        # Same shape, tags swapped. The rebuild re-reads them, so the one store
        # that used to survive no longer does and nothing takes its place.
        cur2 = cur1.rebuild_context(ctx2)
        self.assertFalse(cur2._has_error())
        self.assertEqual(_cursor_fn_event(cur2, "on_ev1"),
                         _cursor_fn_event(cur1, "on_ev1"))
        self.assertFalse(_cursor_fn_event(cur2, "on_ev1").is_global())
        self.assertEqual(_cursor_ir(cur2).count("store i32"), 0)

        jit1 = llvm.Executor(ctx1)
        jit2 = llvm.Executor(ctx2)
        fn1 = _jit_named(cur1, ctx1, jit1, "on_ev1")
        fn2 = _jit_named(cur2, ctx2, jit2, "on_ev1")
        self.assertFalse(fn1._has_error())
        self.assertFalse(fn2._has_error())

        for i in range(8):
            out_a1, out_b1 = _run_two(fn1, ctx1, i, i * 10)
            out_a2, out_b2 = _run_two(fn2, ctx2, i, i * 10)
            self.assertEqual(out_a1, i + 1)
            self.assertEqual(out_b1, -1)
            self.assertEqual(out_a2, -1)
            self.assertEqual(out_b2, -1)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_narrowing_field_events_on_rebuild_drops_nothing(self):
        llvm.ErrorContext.clear()

        ctx1 = _ev_ctx([], [])
        self.assertEqual(ctx1.field_by_name("a").num_events(), 0)
        self.assertEqual(ctx1.field_by_name("b").num_events(), 0)

        # A global function over untagged fields: nothing is filtered.
        cur1 = _build_two_publishes(ctx1, "on_any", False)
        self.assertFalse(cur1._has_error())
        self.assertEqual(_cursor_ir(cur1).count("store i32"), 2)

        ctx2 = _ev_ctx(["ev1"], ["ev2"])
        self._assert_same_shape_different_events(ctx1, ctx2)

        # Narrowing the FIELDS under a GLOBAL function drops nothing: the global
        # event set covers every field event.
        cur2 = cur1.rebuild_context(ctx2)
        self.assertFalse(cur2._has_error())
        self.assertEqual(_cursor_ir(cur2).count("store i32"), 2)

        jit1 = llvm.Executor(ctx1)
        jit2 = llvm.Executor(ctx2)
        fn1 = _jit_named(cur1, ctx1, jit1, "on_any")
        fn2 = _jit_named(cur2, ctx2, jit2, "on_any")
        self.assertFalse(fn1._has_error())
        self.assertFalse(fn2._has_error())

        for i in range(8):
            out_a1, out_b1 = _run_two(fn1, ctx1, i, i * 10)
            out_a2, out_b2 = _run_two(fn2, ctx2, i, i * 10)
            self.assertEqual(out_a1, i + 1)
            self.assertEqual(out_b1, i * 10 + 2)
            self.assertEqual(out_a2, out_a1)
            self.assertEqual(out_b2, out_b1)
        self.assertFalse(llvm.ErrorContext.has_error())


class CursorContextTlsTest(unittest.TestCase):
    def test_has_value_tracks_the_c_slot(self):
        ctx = llvm.DType.mk_struct("tls_ctx", [llvm.DType.i32("a")])
        cursor = llvm.Cursor("tls_cursor", ctx)

        self.assertFalse(llvm.CursorContext.has_value())
        with llvm.CursorContext(cursor) as cc:
            self.assertTrue(llvm.CursorContext.has_value())
            self.assertTrue(cc.is_active())
        self.assertFalse(llvm.CursorContext.has_value())
        self.assertFalse(cc.is_active())

        # Exiting twice must not clear a slot someone else installed.
        cc._clear()
        with llvm.CursorContext(cursor):
            cc._clear()
            self.assertTrue(llvm.CursorContext.has_value())


class DTypeEventsTest(unittest.TestCase):
    def test_events_round_trip(self):
        d = llvm.DType.i32("f").events(["ev1", "ev2"])
        self.assertEqual(d.num_events(), 2)
        self.assertEqual([d.event_name(i) for i in range(2)], ["ev1", "ev2"])
        self.assertEqual(d.name(), "f")
        # Out of range is the empty string, not an error.
        self.assertEqual(d.event_name(2), "")

    def test_duplicates_are_deduped_in_first_seen_order(self):
        d = llvm.DType.i32("f").events(["b", "a", "b"])
        self.assertEqual(d.num_events(), 2)
        self.assertEqual([d.event_name(i) for i in range(2)], ["b", "a"])

    def test_receiver_is_not_mutated(self):
        base = llvm.DType.i32("f")
        tagged = base.events(["ev1"])
        self.assertEqual(tagged.num_events(), 1)
        self.assertEqual(base.num_events(), 0)

    def test_untagged_field_is_global(self):
        self.assertEqual(llvm.DType.i32("f").num_events(), 0)

    def test_composes_with_as_private(self):
        d = llvm.DType.i32("f").as_private().events(["ev1"])
        self.assertTrue(d.is_private())
        self.assertEqual(d.num_events(), 1)
        d2 = llvm.DType.i32("f").events(["ev1"]).as_private()
        self.assertTrue(d2.is_private())
        self.assertEqual(d2.num_events(), 1)

    def test_illegal_field_type_is_errored(self):
        self.assertTrue(llvm.DType.i32("a").array(4).events(["x"])._has_error())
        self.assertTrue(
            llvm.DType.mk_struct("ev_bad", [llvm.DType.i32("a")])
            .events(["x"])._has_error())
        self.assertTrue(llvm.DType.i32("a").events([])._has_error())


class ValueEventsTest(unittest.TestCase):
    def test_events_of_a_gated_field(self):
        ctx_type = llvm.DType.mk_struct(
            "ev_ctx",
            [llvm.DType.i32("gated").events(["ev_one"]), llvm.DType.i32("plain")])
        cursor = llvm.Cursor("ev_cursor", ctx_type)

        with llvm.CursorContext(cursor):
            # The events came off the field type; the cursor reads them in its
            # constructor. Assert is_global() rather than `not contains(...)`:
            # a global set contains every event, so the negative form is vacuous.
            gated_fe = cursor.field_event("gated")
            self.assertFalse(gated_fe.is_global())
            self.assertEqual(gated_fe.count(), 1)
            self.assertEqual(gated_fe.at(0).name(), "ev_one")
            self.assertTrue(cursor.field_event("plain").is_global())

            mod = cursor.main_module()
            fn = mod.create_function("ev_fn")
            with llvm.FunctionContext(fn):
                try:
                    c = llvm.Value.context()
                    gated_events = c["gated"].events()
                    plain_events = c["plain"].events()
                    self.assertIsInstance(gated_events, llvm.EventSet)
                    # Count, not contains(): lb_event_set_contains answers True
                    # against an empty set, so it cannot tell the two apart.
                    self.assertEqual(gated_events.count(), 1)
                    self.assertEqual(gated_events.at(0).name(), "ev_one")
                    self.assertEqual(plain_events.count(), 0)
                    # The gating survives a load of the field.
                    self.assertEqual(c["gated"].load().events().count(), 1)
                finally:
                    # Function::Impl::~Impl asserts is_closed(); leaving the
                    # function open on a failed assert aborts the process.
                    llvm.FunctionContext.do_return(0)


class PointerEventSetTest(unittest.TestCase):
    """The three pointer factories take a trailing optional event set; the
    default (None) means the global set, which is what every old call site
    wants."""

    def test_default_slot_is_global_and_an_explicit_set_narrows_it(self):
        ctx_type = llvm.DType.mk_struct(
            "slot_ctx", [llvm.DType.i64("a"), llvm.DType.heap("scratch", 4096)])
        cursor = llvm.Cursor("slot_cursor", ctx_type)

        with llvm.CursorContext(cursor):
            # Events are interned per cursor, so build them inside the context;
            # Event.from_name() outside one yields an errored (global) event.
            ev = llvm.Event.from_name("slot_ev")
            es = llvm.EventSet()
            es.add_event(ev)

            mod = cursor.main_module()
            fn = mod.create_function("slot_fn")
            with llvm.FunctionContext(fn):
                try:
                    plain = llvm.Value.mk_stack_var(llvm.DType.i64())
                    narrow = llvm.Value.mk_stack_var(llvm.DType.i64(), es)
                    self.assertTrue(plain.events().is_global())
                    self.assertEqual(plain.events().count(), 0)
                    self.assertFalse(narrow.events().is_global())
                    self.assertEqual(narrow.events().count(), 1)
                    self.assertEqual(narrow.events().at(0).name(), "slot_ev")

                    # The narrowing survives a read back out of the slot, while
                    # the default slot stays global.
                    plain.store(llvm.Value.from_int64(1))
                    narrow.store(llvm.Value.from_int64(2))
                    self.assertEqual(plain.load().events().count(), 0)
                    self.assertEqual(narrow.load().events().count(), 1)

                    # Same trailing argument on both heap factories; `es` sits
                    # after `name` because this binding keeps the type first.
                    anon = llvm.Value.mk_local_heap_var(llvm.DType.i64(), es=es)
                    named = llvm.Value.mk_global_heap_var(
                        llvm.DType.i64(), "shared", es)
                    self.assertEqual(anon.events().count(), 1)
                    self.assertEqual(named.events().count(), 1)
                    self.assertTrue(
                        llvm.Value.mk_local_heap_var(
                            llvm.DType.i64()).events().is_global())
                finally:
                    # Function::Impl::~Impl asserts is_closed(); leaving the
                    # function open on a failed assert aborts the process.
                    llvm.FunctionContext.do_return(0)


class ValueVectorizeTest(unittest.TestCase):
    def test_vectorize_maps_every_lane(self):
        @llvm.struct_type
        class vz_ctx:
            in0: llvm.DType.f32
            in1: llvm.DType.f32
            in2: llvm.DType.f32
            in3: llvm.DType.f32
            out0: llvm.DType.f32
            out1: llvm.DType.f32
            out2: llvm.DType.f32
            out3: llvm.DType.f32

        calls = []

        jit = llvm.Executor(vz_ctx)
        cursor = llvm.Cursor("vz", vz_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def vz_fn(ctx):
                lanes = [ctx[f"in{i}"].load() for i in range(4)]
                vec = llvm.Value.vec_from_value(lanes)
                self.assertTrue(vec.type().is_vector())

                def kernel(lane):
                    calls.append(lane.type().num_elements())
                    return lane * llvm.Value.from_float32(2.0).splat(4)

                mapped = vec.vectorize(kernel)
                self.assertFalse(mapped._has_error())
                self.assertTrue(mapped.type().is_vector())
                self.assertEqual(mapped.type().num_elements(), 4)
                for i in range(4):
                    ctx[f"out{i}"].store(mapped.load_vector_entry(i))

        # The kernel sees the whole vector, exactly once.
        self.assertEqual(calls, [4])

        ns = jit.get_global_namespace()
        args = ns.struct_info("vz_ctx")
        fn = ns.event_fn_info("vz_fn")
        row = (0.5, -1.5, 10.0, 3.25)
        obj = llvm.RuntimeObject.from_type(args)
        obj.allocate()
        for i in range(4):
            obj.set_float32(f"in{i}", row[i])
        obj.freeze()
        fn.bind(obj).on_event()
        for i in range(4):
            self.assertAlmostEqual(obj.get_float32(f"out{i}"), row[i] * 2.0,
                                   places=5)

    def _in_function(self, body):
        """Run `body(ctx_value)` inside a throwaway cursor + open function."""
        ctx_type = llvm.DType.mk_struct(
            "vzerr_ctx", [llvm.DType.f32("in0"), llvm.DType.f32("in1")])
        cursor = llvm.Cursor("vzerr", ctx_type)
        with llvm.CursorContext(cursor):
            mod = cursor.main_module()
            fn = mod.create_function("vzerr_fn")
            with llvm.FunctionContext(fn):
                try:
                    body(llvm.Value.context())
                finally:
                    # Function::Impl::~Impl asserts is_closed(); do_return is
                    # what satisfies it.
                    llvm.FunctionContext.do_return(0)

    def test_scalar_input_is_an_error_value(self):
        def body(c):
            scalar = c["in0"].load()
            self.assertFalse(scalar.type().is_vector())
            out = scalar.vectorize(lambda lane: lane)
            self.assertTrue(out._has_error())

        self._in_function(body)

    def test_kernel_returning_a_non_value_is_an_error_value(self):
        def body(c):
            vec = llvm.Value.vec_from_value([c["in0"].load(), c["in1"].load()])
            out = vec.vectorize(lambda lane: None)
            self.assertTrue(out._has_error())

        self._in_function(body)

    def test_kernel_exception_is_re_raised(self):
        class Boom(Exception):
            pass

        def body(c):
            vec = llvm.Value.vec_from_value([c["in0"].load(), c["in1"].load()])

            def kernel(lane):
                raise Boom("from the lane kernel")

            with self.assertRaises(Boom):
                vec.vectorize(kernel)

        self._in_function(body)


class TensorGraphIntrospectionTest(unittest.TestCase):
    def test_op_name_and_args(self):
        x = Tensor.input("x", (2, 3), dtype=tf.DType.F32)
        y = Tensor.input("y", (2, 3), dtype=tf.DType.F32)
        total = x + y
        act = total.relu()

        self.assertIs(x.op, TensorOp.INPUT)
        self.assertIs(total.op, TensorOp.ADD)
        self.assertIs(act.op, TensorOp.RELU)
        self.assertEqual(x.name, "x")
        self.assertEqual(y.name, "y")
        self.assertEqual(total.name, "")

        self.assertEqual(x.num_args(), 0)
        self.assertEqual(total.num_args(), 2)
        self.assertEqual(act.num_args(), 1)

        # lb_tensor_id is node identity, so walking back reaches what we built.
        a0, a1 = total.args()
        self.assertEqual(a0.id(), x.id())
        self.assertEqual(a1.id(), y.id())
        self.assertEqual(act.arg(0).id(), total.id())
        with self.assertRaises(IndexError):
            total.arg(2)

    def test_perm(self):
        x = Tensor.input("x", (2, 3), dtype=tf.DType.F32)
        tr = x.transpose((1, 0))
        self.assertEqual(tr.perm(), (1, 0))
        # An add carries no permutation.
        self.assertEqual((x + x).perm(), ())

    def test_scalar_constants(self):
        cf = Tensor.const(2.5, tf.DType.F32)
        ci = Tensor.const(-7, tf.DType.I32)
        cu = Tensor.const(9, tf.DType.U32)

        self.assertIs(cf.op, TensorOp.CONSTANT)
        self.assertIs(cf.scalar_kind(), TensorScalarKind.F64)
        self.assertIs(ci.scalar_kind(), TensorScalarKind.I64)
        self.assertIs(cu.scalar_kind(), TensorScalarKind.U64)

        self.assertEqual(cf.scalar_f64(), 2.5)
        self.assertEqual(ci.scalar_i64(), -7)
        self.assertEqual(cu.scalar_u64(), 9)
        self.assertEqual(cf.scalar(), 2.5)
        self.assertEqual(ci.scalar(), -7)
        self.assertEqual(cu.scalar(), 9)

        # Reading the wrong arm yields 0 rather than reinterpreting the bits.
        self.assertEqual(cf.scalar_i64(), 0)
        self.assertEqual(ci.scalar_f64(), 0.0)

        with self.assertRaises(ValueError):
            (cf + cf).scalar()


class TensorCollectInputsTest(unittest.TestCase):
    def test_collect_inputs_dedups_by_name(self):
        x = Tensor.input("x", (4, 5), dtype=tf.DType.F32)
        y = Tensor.input("y", (4, 5), dtype=tf.DType.F32)
        # x used twice: inputs are de-duplicated by name.
        mix = (x + x) + y

        ins = collect_inputs(mix)
        self.assertEqual(len(ins), 2)

        seen = {}
        for name, shape, dtype in ins:
            seen[name] = (shape, dtype)
        self.assertEqual(sorted(seen), ["x", "y"])
        for name in ("x", "y"):
            self.assertEqual(seen[name][0], (4, 5))
            self.assertIs(seen[name][1], tf.DType.F32)

        # Positional accessors agree with iteration.
        self.assertEqual(ins.name(0), ins[0][0])
        self.assertEqual(ins.shape(0), (4, 5))
        self.assertIs(ins.dtype(0), tf.DType.F32)

        with self.assertRaises(IndexError):
            ins.name(99)

    def test_collect_inputs_over_several_roots(self):
        x = Tensor.input("x", (3,), dtype=tf.DType.F32)
        y = Tensor.input("y", (3,), dtype=tf.DType.F32)
        z = Tensor.input("z", (3,), dtype=tf.DType.F32)
        ins = collect_inputs([x + y, y + z])
        self.assertEqual(sorted(n for n, _, _ in ins), ["x", "y", "z"])

    def test_collect_inputs_of_a_constant_graph(self):
        ins = collect_inputs(Tensor.const(1.0) + Tensor.const(2.0))
        self.assertEqual(len(ins), 0)
        self.assertEqual(list(ins), [])


class TensorModelOutputShapeTest(unittest.TestCase):
    def test_output_shape(self):
        x = Tensor.input("x", (3, 4), dtype=tf.DType.F32)
        model = tf.create({"out": x.relu()})

        self.assertEqual(model.output_shape("out"), (3, 4))
        # Consistent with the element count already exposed.
        self.assertEqual(model.output_size("out"), 12)
        # An unknown name reports empty instead of aborting.
        self.assertEqual(model.output_shape("nope"), ())


class FunctionParentModuleTest(unittest.TestCase):
    def test_parent_module(self):
        ctx_type = llvm.DType.mk_struct("pm_ctx", [llvm.DType.i32("a")])
        cursor = llvm.Cursor("pm_cursor", ctx_type)
        with llvm.CursorContext(cursor):
            mod = cursor.main_module()
            fn = mod.create_function("pm_fn")
            with llvm.FunctionContext(fn):
                llvm.FunctionContext.do_return(0)
            parent = fn.parent_module()
            self.assertFalse(parent._has_error())
            self.assertEqual(parent, mod)
            self.assertEqual(parent.name(), mod.name())


class HandleEqualityTest(unittest.TestCase):
    """The seven handle types that used to fall back to identity comparison."""

    def test_cursor_module_function_package(self):
        ctx_type = llvm.DType.mk_struct("eq_ctx", [llvm.DType.i32("a")])
        cursor = llvm.Cursor("eq_cursor", ctx_type)
        other_cursor = llvm.Cursor("eq_cursor_other", ctx_type)
        self.assertEqual(cursor, cursor)
        self.assertNotEqual(cursor, other_cursor)
        self.assertNotEqual(cursor, "not a cursor")

        with llvm.CursorContext(cursor):
            mod = cursor.main_module()
            gen = cursor.gen_module()
            self.assertEqual(mod, cursor.main_module())
            self.assertNotEqual(mod, gen)

            fn = mod.create_function("eq_fn")
            with llvm.FunctionContext(fn):
                llvm.FunctionContext.do_return(0)
            self.assertEqual(fn, mod.get_function("eq_fn"))
            self.assertNotEqual(fn, "not a function")

        pkg = llvm.Package(ctx_type)
        other_pkg = llvm.Package(ctx_type)
        # Package equality is reflexive and identity-based, matching Cursor and
        # EventFn. (The core's operator== used to return true only when BOTH
        # sides were errored, so `pkg.eq(pkg)` was false; fixed in
        # src/llvm/jit.cpp.)
        self.assertEqual(pkg, pkg)
        self.assertNotEqual(pkg, other_pkg)
        self.assertTrue(pkg.eq(pkg))
        self.assertFalse(pkg.eq(other_pkg))
        errored_a = llvm.Package(_ptr=llvm.lib.lb_package_null(b"boom"))
        errored_b = llvm.Package(_ptr=llvm.lib.lb_package_null(b"boom"))
        self.assertTrue(errored_a.eq(errored_b))

    def test_object_namespace_event_fn(self):
        ctx_type = llvm.DType.mk_struct("eqo_ctx", [llvm.DType.i32("a")])
        o1 = llvm.RuntimeObject.from_type(ctx_type)
        o1.allocate()
        o2 = llvm.RuntimeObject.from_type(ctx_type)
        o2.allocate()
        self.assertEqual(o1, o1)
        self.assertNotEqual(o1, o2)
        self.assertNotEqual(o1, 7)

        jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor("eqo_cursor", ctx_type)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def eqo_fn(ctx):
                ctx["a"].store(llvm.Value.from_int32(1))

        ns = jit.get_global_namespace()
        self.assertEqual(ns, jit.get_global_namespace())
        self.assertNotEqual(ns, "not a namespace")

        fn = ns.event_fn_info("eqo_fn")
        self.assertEqual(fn, ns.event_fn_info("eqo_fn"))
        self.assertNotEqual(fn, "not an event fn")


class FunctionLayoutErrorTest(unittest.TestCase):
    def test_normally_built_function_has_no_layout_error(self):
        ctx_type = llvm.DType.mk_struct("le_ctx", [llvm.DType.i32("a")])
        cursor = llvm.Cursor("le_cursor", ctx_type)
        with llvm.CursorContext(cursor):
            mod = cursor.main_module()
            fn = mod.create_function("le_fn")
            with llvm.FunctionContext(fn):
                llvm.FunctionContext.do_return(0)
            self.assertFalse(fn.has_layout_error())
            fn.verify()
            self.assertFalse(fn.has_layout_error())
            self.assertFalse(fn._has_error())


class HeapSeedReadbackTest(unittest.TestCase):
    def tearDown(self):
        llvm.clear_heap_seed()

    def test_seed_round_trips_and_clears(self):
        llvm.clear_heap_seed()
        self.assertIsNone(llvm.FunctionContext.heap_seed())
        llvm.FunctionContext.set_heap_seed(12345)
        self.assertEqual(llvm.FunctionContext.heap_seed(), 12345)
        llvm.FunctionContext.clear_heap_seed()
        self.assertIsNone(llvm.FunctionContext.heap_seed())

    def test_module_level_wrappers_agree(self):
        llvm.set_heap_seed(777)
        self.assertEqual(llvm.heap_seed(), 777)
        self.assertIn("heap_seed", llvm.__all__)
        llvm.clear_heap_seed()
        self.assertIsNone(llvm.heap_seed())


class PackageContextTypeTest(unittest.TestCase):
    def test_context_type_round_trips(self):
        ctx_type = llvm.DType.mk_struct(
            "pkg_ctx", [llvm.DType.i32("a"), llvm.DType.f32("b")])
        pkg = llvm.Package(ctx_type)
        got = pkg.context_type()
        self.assertFalse(got._has_error())
        self.assertEqual(got.name(), ctx_type.name())
        self.assertEqual(got.encode(), ctx_type.encode())
        self.assertEqual(got.num_fields(), ctx_type.num_fields())
        # The handle is owned by the caller: dropping it must not disturb the
        # package, which still answers with a fresh handle.
        del got
        again = pkg.context_type()
        self.assertEqual(again.encode(), ctx_type.encode())


class PackageExportsTest(unittest.TestCase):
    def test_runtime_event_callback_is_exported(self):
        self.assertIn("RuntimeEventCallback", llvm.__all__)
        self.assertIs(llvm.RuntimeEventCallback,
                      sys.modules["llvm_builder_cffi.executor"].RuntimeEventCallback)


if __name__ == "__main__":
    unittest.main()
