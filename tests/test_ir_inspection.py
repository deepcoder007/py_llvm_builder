"""Tests for the Module IR-inspection harness (get_ir / annotated / asm / stats)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm


def _build_add_module():
    """A one-function module: out = a + b. Returned un-finalized so the module
    is still inspectable (adding it to the Executor would move it out)."""

    @llvm.struct_type
    class insp_ctx:
        a: llvm.DType.i32
        b: llvm.DType.i32
        out: llvm.DType.i32

    jit = llvm.Executor(insp_ctx)
    cursor = llvm.Cursor("insp", insp_ctx)

    @llvm.cursor_module(jit, cursor, finalize=False)
    def _build():
        @llvm.module_fn(jit)
        def add_fn(ctx):
            ctx["out"].store(ctx["a"].load() + ctx["b"].load())
            return llvm.Value.from_int32(0)

    return _build, jit, cursor  # _build is the Module returned by the decorator


class TestIrInspection(unittest.TestCase):

    def test_get_ir_contains_function(self):
        mod, _, _ = _build_add_module()
        ir = mod.get_ir()
        self.assertTrue(ir)
        self.assertIn("add_fn", ir)
        self.assertIn("add", ir)

    def test_annotated_ir_has_field_path_comments(self):
        mod, _, _ = _build_add_module()
        ann = mod.get_ir_annotated()
        # load/store instructions carry a "; context.<field>" source comment.
        self.assertIn("; context.out", ann)
        self.assertIn("; context.a", ann)

    def test_instruction_stats_histogram(self):
        mod, _, _ = _build_add_module()
        stats = mod.instruction_stats()
        self.assertEqual(stats["functions"], 1)
        self.assertGreater(stats["instructions"], 0)
        self.assertGreater(stats["blocks"], 0)
        # add=1, load=2, store=1 for out = a + b
        self.assertEqual(stats["opcodes"].get("add"), 1)
        self.assertEqual(stats["opcodes"].get("load"), 2)
        self.assertEqual(stats["opcodes"].get("store"), 1)
        # totals are internally consistent with the histogram.
        self.assertEqual(stats["instructions"], sum(stats["opcodes"].values()))

    def test_get_asm_nonempty_and_nondestructive(self):
        mod, _, _ = _build_add_module()
        asm = mod.get_asm()
        self.assertTrue(asm)
        self.assertIn("add_fn", asm)
        # asm clones internally: the module must still yield IR afterwards.
        self.assertIn("add_fn", mod.get_ir())

    def test_inspection_fails_after_jit_load(self):
        mod, jit, cursor = _build_add_module()
        pkg = llvm.Package(jit.context_type)
        pkg.add(cursor)
        jit.add_package(pkg)  # moves the llvm::Module out
        with self.assertRaises(RuntimeError):
            mod.get_ir()


if __name__ == "__main__":
    unittest.main()
