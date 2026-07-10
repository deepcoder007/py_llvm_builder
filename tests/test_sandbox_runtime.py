"""Runtime-sandbox tests: dynamic array index is clamped into bounds."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm
from llvm_builder_cffi import SandboxPolicy, bench


def _build_indexed_write(bounds_check):
    """A kernel that does arr[i] = val, compiled with the given bounds policy.

    Returns (namespace, ctx_obj, array_obj) with the array pre-zeroed.
    """
    i32 = llvm.DType.i32
    arr_ref = i32().array(4).ref

    @llvm.struct_type
    class bc_ctx:
        arr: arr_ref
        i: i32
        val: i32

    jit = llvm.Executor(bc_ctx)
    cursor = llvm.Cursor("bc", bc_ctx)
    cursor.set_sandbox_policy(
        SandboxPolicy(allow_dynamic_index=True, bounds_check=bounds_check))

    @llvm.cursor_module(jit, cursor)
    def _build():
        @llvm.module_fn(jit)
        def write_fn(c):
            c["arr"].entry(c["i"].load()).store(c["val"].load())
            return llvm.Value.from_int32(0)

    ns = jit.get_global_namespace()
    obj = llvm.RuntimeObject.from_type(bc_ctx)
    obj.allocate()
    arr = obj.get_object("arr")
    for k in range(4):
        arr.set_int32_at(k, 0)
    return ns, obj, arr


def _run(ns, obj, arr, i, val=42):
    obj.set_int32("i", i)
    obj.set_int32("val", val)
    obj.freeze()
    ns.event_fn_info("write_fn").bind(obj).on_event()
    return [arr.get_int32_at(k) for k in range(4)]


class TestRuntimeBounds(unittest.TestCase):

    def test_in_range_index_unaffected(self):
        ns, obj, arr = _build_indexed_write(bounds_check=True)
        self.assertEqual(_run(ns, obj, arr, 1), [0, 42, 0, 0])

    def test_oob_index_clamped_to_last(self):
        ns, obj, arr = _build_indexed_write(bounds_check=True)
        # index 100 into a length-4 array clamps to the last valid element (3),
        # so no memory outside the array is written.
        self.assertEqual(_run(ns, obj, arr, 100), [0, 0, 0, 42])

    def test_negative_index_clamped_to_first(self):
        ns, obj, arr = _build_indexed_write(bounds_check=True)
        self.assertEqual(_run(ns, obj, arr, -1), [42, 0, 0, 0])

    def test_bounds_overhead_measured(self):
        # The Phase-A harness measures the clamp's per-call overhead. Both must
        # produce timings; we don't assert a magnitude (machine-dependent).
        def make(bounds):
            def build():
                ns, obj, arr = _build_indexed_write(bounds_check=bounds)
                obj.set_int32("i", 2)
                obj.set_int32("val", 7)
                obj.freeze()
                return ns.event_fn_info("write_fn").bind(obj).on_event
            return build

        off = bench.run_bench("index_no_bounds", make(False), reps=20, warmup=3)
        on = bench.run_bench("index_bounds", make(True), reps=20, warmup=3)
        self.assertGreaterEqual(off.run_ms, 0.0)
        self.assertGreaterEqual(on.run_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
