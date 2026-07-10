"""Integration test for lb_tensor_model_context / lb_tensor_emit_forward.

Runs a tensor graph ``y = relu(x @ w + b)`` as a reusable kernel emitted into a
generated module, then consumes its outputs from a second module inside the
SAME cursor: the app reads the kernel's ``y`` ref-array field (after a fence,
via lazy_load so it sees the post-call values, not pre-call zeros) and reduces
it into an extra ``score`` field.
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm
from llvm_builder_cffi import tensor_frontend as tf
from llvm_builder_cffi.tensor_lower import Tensor, emit_forward


class TestEmitForward(unittest.TestCase):

    def test_relu_matmul_forward_in_cursor(self):
        x = Tensor.input("x", (2, 3))
        w = Tensor.input("w", (3, 4))
        b = Tensor.input("b", (4,))
        relu_graph = (x @ w + b).relu()

        model = tf.create({"y": relu_graph}).compile()
        ctx = model.context("app_ctx_io").extend_struct(
            "app_ctx", [llvm.DType.f64().array(1).ref("score")])

        jit = llvm.Executor(ctx)
        cursor = llvm.Cursor("app_cursor", ctx)
        with llvm.CursorContext(cursor):
            kernel_mod = cursor.gen_module()
            tfn = emit_forward(kernel_mod, "tensor_fwd", {"y": relu_graph})

            app_mod = cursor.gen_module()
            tfn.declare_fn(app_mod)
            entry = app_mod.create_function("app_main")
            with llvm.FunctionContext(entry):
                tfn.call_fn()
                llvm.FunctionContext.fence("after_kernel")
                ctx_val = llvm.Value.context()
                acc = llvm.Value.from_float64(0.0)
                for i in range(8):
                    acc = acc + ctx_val["y"][i].lazy_load()
                ctx_val["score"][0].store(acc)
                llvm.FunctionContext.do_return(0)

            pkg = llvm.Package(ctx)
            pkg.add(cursor)
            jit.add_package(pkg)

        ns = jit.get_global_namespace()
        struct_def = ns.struct_info("app_ctx")
        app_main = ns.event_fn_info("app_main")

        obj = llvm.RuntimeObject.from_type(struct_def)

        x_np = np.array([1, 2, 3, 4, 5, 6], dtype=np.float64)
        w_np = np.array([-1, 2, -3, 4, 5, -6, 7, -8, 9, 10, -11, 12],
                        dtype=np.float64)
        b_np = np.array([1, -1, 1, -1], dtype=np.float64)
        for arr in (x_np, w_np, b_np):
            arr.setflags(write=False)

        for name, arr in (("x", x_np), ("w", w_np), ("b", b_np)):
            inner = struct_def.field_by_name(name).inner_type()
            obj.set_object(name, llvm.RuntimeObject.from_numpy(inner, arr))

        obj.allocate()   # links the still-null y and score refs
        obj.freeze()

        app_main.bind(obj).on_event()

        y_out = obj.get_object("y")
        y_vals = [y_out.get_float64_at(i) for i in range(8)]
        score = obj.get_object("score").get_float64_at(0)
        print(f"\n[emit_forward] y     = {y_vals}")
        print(f"[emit_forward] score = {score}")

        self.assertEqual(y_vals, [37, 19, 0, 23, 76, 37, 0, 47])
        self.assertEqual(score, 239.0)


if __name__ == "__main__":
    unittest.main()
