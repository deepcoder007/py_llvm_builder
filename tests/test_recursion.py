#!/usr/bin/env python3
"""Port of `src/unit_tests/test_llvm_recursion.x.cpp`.

Recursion built out of `Function.lazy_call_fn`: a conditional tail call back
into a function whose state lives in heap cells, because a stack slot dies with
the frame. Two rules drive every test here:

  * `load()` on a cell RE-READS it in place at each use, so a value that must
    survive a write to that same cell has to be parked in a stack slot written once;
  * a NAMED (global) heap cell is one cell shared by every function of the
    cursor, while a LOCAL heap cell is private to one FUNCTION -- not to one
    call, so every recursion depth addresses the same bytes.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm

MEMO_N = 32
TREE_N = 7
HEAP_BYTES = 2048

# Heap-cell placement is randomized per compilation. On an unlucky seed
# mk_global_heap_var hands back an ERRORED value while the global error context
# stays clean, every following builder op silently no-ops, and the function is
# left with an empty body that still verifies. Pinned so the named-cell half of
# test_local_heap_vars_are_private_per_function is reproducible.
PRIV_HEAP_SEED = 0xC0FFEE


def i64c(v):
    return llvm.Value.from_int64(v)


def ref_fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def ref_fact(n):
    r = 1
    for i in range(2, n + 1):
        r *= i
    return r


def ref_gcd(a, b):
    while b != 0:
        a, b = b, a % b
    return a


def ref_collatz(n):
    assert n >= 1
    steps = 0
    while n > 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        steps += 1
    return steps


def recur_ctx(name):
    t = llvm.DType.mk_struct(name, [
        llvm.DType.i64("n"),
        llvm.DType.i64("m"),
        llvm.DType.i64("result"),
        llvm.DType.i64().array(TREE_N, "vals").ref("tree"),
        llvm.DType.heap("scratch", HEAP_BYTES),
    ])
    assert not t._has_error()
    assert t.field_by_name("scratch").is_heap()
    return t


def jit_cursor(ctx_type, cursor_name, build, fn_names):
    """Build one cursor holding every model, verify each function, and load it
    into a fresh Executor. `build(mod)` does the emitting."""
    jit = llvm.Executor(ctx_type)
    cursor = llvm.Cursor(cursor_name, ctx_type)
    with llvm.CursorContext(cursor):
        mod = cursor.main_module()
        build(mod)
        for name in fn_names:
            mod.get_function(name).verify()
        assert mod.is_init()
        pkg = llvm.Package(ctx_type)
        pkg.add(cursor)
        cursor.cleanup()
        jit.add_package(pkg)
    assert not jit._has_error()
    return jit


class RecursionTest(unittest.TestCase):

    def _fresh_obj(self, ctx_struct, n=0, m=0):
        obj = llvm.RuntimeObject.from_type(ctx_struct)
        obj.allocate()
        obj.set_int64("n", n)
        obj.set_int64("m", m)
        obj.set_int64("result", -1)
        obj.freeze()
        return obj

    def test_self_recursive_fib_gcd_factorial(self):
        """Self-recursive tail calls carrying their state in NAMED heap cells,
        so the callee sees what the caller left behind."""
        llvm.ErrorContext.clear()
        ctx_type = recur_ctx("recur_basic_ctx")

        def build(mod):
            # fib: (a, b) <- (b, a + b), n times. `t` snapshots b before the
            # write to b, which the re-read would otherwise pick up corrupted.
            fib_seed = mod.create_function("fib_seed")
            fib_iter = mod.create_function("fib_iter")
            with llvm.FunctionContext(fib_iter):
                ctx = llvm.Value.context()
                a = llvm.Value.mk_global_heap_var(llvm.DType.i64(), "fib_a")
                b = llvm.Value.mk_global_heap_var(llvm.DType.i64(), "fib_b")
                k = llvm.Value.mk_global_heap_var(llvm.DType.i64(), "fib_k")
                t = llvm.Value.mk_stack_var(llvm.DType.i64())
                t.store(b.load())
                b.store(a.load() + b.load())
                a.store(t.load())
                ctx["result"].store(a.load())
                k.store(k.load() - i64c(1))
                fib_iter.lazy_call_fn(k.load().gt(i64c(0)))
                llvm.FunctionContext.do_return(0)
            with llvm.FunctionContext(fib_seed):
                ctx = llvm.Value.context()
                llvm.Value.mk_global_heap_var(llvm.DType.i64(), "fib_a").store(i64c(0))
                llvm.Value.mk_global_heap_var(llvm.DType.i64(), "fib_b").store(i64c(1))
                n = ctx["n"].load()
                llvm.Value.mk_global_heap_var(llvm.DType.i64(), "fib_k").store(n)
                ctx["result"].store(i64c(0))
                fib_iter.lazy_call_fn(n.gt(i64c(0)))
                llvm.FunctionContext.do_return(0)

            # factorial: acc *= k, k down to 1.
            fact_seed = mod.create_function("fact_seed")
            fact_iter = mod.create_function("fact_iter")
            with llvm.FunctionContext(fact_iter):
                ctx = llvm.Value.context()
                acc = llvm.Value.mk_global_heap_var(llvm.DType.i64(), "fact_acc")
                k = llvm.Value.mk_global_heap_var(llvm.DType.i64(), "fact_k")
                acc.store(acc.load() * k.load())
                ctx["result"].store(acc.load())
                k.store(k.load() - i64c(1))
                fact_iter.lazy_call_fn(k.load().gt(i64c(1)))
                llvm.FunctionContext.do_return(0)
            with llvm.FunctionContext(fact_seed):
                ctx = llvm.Value.context()
                llvm.Value.mk_global_heap_var(llvm.DType.i64(), "fact_acc").store(i64c(1))
                n = ctx["n"].load()
                llvm.Value.mk_global_heap_var(llvm.DType.i64(), "fact_k").store(n)
                ctx["result"].store(i64c(1))
                fact_iter.lazy_call_fn(n.gt(i64c(1)))
                llvm.FunctionContext.do_return(0)

            # gcd: euclid, (x, y) <- (y, x % y).
            gcd_seed = mod.create_function("gcd_seed")
            gcd_iter = mod.create_function("gcd_iter")
            with llvm.FunctionContext(gcd_iter):
                ctx = llvm.Value.context()
                x = llvm.Value.mk_global_heap_var(llvm.DType.i64(), "gcd_x")
                y = llvm.Value.mk_global_heap_var(llvm.DType.i64(), "gcd_y")
                t = llvm.Value.mk_stack_var(llvm.DType.i64())
                t.store(y.load())
                y.store(x.load() % y.load())
                x.store(t.load())
                ctx["result"].store(x.load())
                gcd_iter.lazy_call_fn(y.load().gt(i64c(0)))
                llvm.FunctionContext.do_return(0)
            with llvm.FunctionContext(gcd_seed):
                ctx = llvm.Value.context()
                a = ctx["n"].load()
                b = ctx["m"].load()
                llvm.Value.mk_global_heap_var(llvm.DType.i64(), "gcd_x").store(a)
                llvm.Value.mk_global_heap_var(llvm.DType.i64(), "gcd_y").store(b)
                ctx["result"].store(a)
                gcd_iter.lazy_call_fn(b.gt(i64c(0)))
                llvm.FunctionContext.do_return(0)

        names = ["fib_seed", "fib_iter", "fact_seed", "fact_iter",
                 "gcd_seed", "gcd_iter"]
        jit = jit_cursor(ctx_type, "recur_basic_cur", build, names)
        ns = jit.get_global_namespace()
        ctx_struct = ns.struct_info("recur_basic_ctx")

        def run(name, n, m):
            obj = self._fresh_obj(ctx_struct, n, m)
            ns.event_fn_info(name).bind(obj).on_event()
            return obj.get_int64("result")

        for n in range(0, 21):
            self.assertEqual(run("fib_seed", n, 0), ref_fib(n))
            self.assertEqual(run("fact_seed", n, 0), ref_fact(n))
        for a, b in ((0, 0), (12, 18), (48, 18), (270, 192), (17, 5), (1071, 462)):
            self.assertEqual(run("gcd_seed", a, b), ref_gcd(a, b))
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_heap_array_memo_and_streaming_state(self):
        """A heap ARRAY filled by a loop and indexed at run time, plus the thing
        a stack slot cannot do: state that outlives the return, so one bound
        object yields the next Fibonacci number per on_event()."""
        llvm.ErrorContext.clear()
        ctx_type = recur_ctx("recur_memo_ctx")

        def build(mod):
            fib_memo = mod.create_function("fib_memo")
            with llvm.FunctionContext(fib_memo):
                ctx = llvm.Value.context()
                memo = llvm.Value.mk_global_heap_var(
                    llvm.DType.i64().array(MEMO_N), "fib_memo_tbl")
                self.assertFalse(memo._has_error())
                memo[0].store(i64c(0))
                memo[1].store(i64c(1))
                i = llvm.FunctionContext.loop_begin_range(i64c(2), i64c(MEMO_N))
                memo[i].store(memo[i - i64c(2)].load()
                              + memo[i - i64c(1)].load())
                llvm.FunctionContext.loop_end()
                ctx["result"].store(memo[ctx["n"].load()].load())
                llvm.FunctionContext.do_return(0)

            stream_init = mod.create_function("stream_init")
            with llvm.FunctionContext(stream_init):
                llvm.Value.mk_global_heap_var(llvm.DType.i64(), "stream_a").store(i64c(0))
                llvm.Value.mk_global_heap_var(llvm.DType.i64(), "stream_b").store(i64c(1))
                llvm.FunctionContext.do_return(0)

            stream_next = mod.create_function("stream_next")
            with llvm.FunctionContext(stream_next):
                ctx = llvm.Value.context()
                a = llvm.Value.mk_global_heap_var(llvm.DType.i64(), "stream_a")
                b = llvm.Value.mk_global_heap_var(llvm.DType.i64(), "stream_b")
                ctx["result"].store(a.load())
                t = llvm.Value.mk_stack_var(llvm.DType.i64())
                t.store(b.load())
                b.store(a.load() + b.load())
                a.store(t.load())
                llvm.FunctionContext.do_return(0)

        jit = jit_cursor(ctx_type, "recur_memo_cur", build,
                         ["fib_memo", "stream_init", "stream_next"])
        ns = jit.get_global_namespace()
        ctx_struct = ns.struct_info("recur_memo_ctx")

        for n in range(MEMO_N):
            obj = self._fresh_obj(ctx_struct, n, 0)
            ns.event_fn_info("fib_memo").bind(obj).on_event()
            self.assertEqual(obj.get_int64("result"), ref_fib(n))

        # One object, many events: the heap pair survives each return.
        obj = self._fresh_obj(ctx_struct, 0, 0)
        ns.event_fn_info("stream_init").bind(obj).on_event()
        cb = ns.event_fn_info("stream_next").bind(obj)
        for i in range(20):
            cb.on_event()
            self.assertEqual(obj.get_int64("result"), ref_fib(i))
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_mutual_recursion_parity(self):
        """Two functions calling each other. Neither can see the other's stack,
        so the counter has to be a shared NAMED cell -- a local cell would be a
        different cell in each of them."""
        llvm.ErrorContext.clear()
        ctx_type = recur_ctx("recur_par_ctx")

        def build(mod):
            par_seed = mod.create_function("par_seed")
            par_even = mod.create_function("par_even")
            par_odd = mod.create_function("par_odd")

            # Both arms have the same shape: claim the answer, step the counter,
            # hand off to the other one while the counter has not gone negative.
            def arm(self_fn, other_fn, answer):
                with llvm.FunctionContext(self_fn):
                    ctx = llvm.Value.context()
                    n = llvm.Value.mk_global_heap_var(llvm.DType.i64(), "par_n")
                    ctx["result"].store(i64c(answer))
                    n.store(n.load() - i64c(1))
                    other_fn.lazy_call_fn(n.load().ge(i64c(0)))
                    llvm.FunctionContext.do_return(0)

            arm(par_even, par_odd, 1)
            arm(par_odd, par_even, 0)
            with llvm.FunctionContext(par_seed):
                ctx = llvm.Value.context()
                n0 = ctx["n"].load()
                llvm.Value.mk_global_heap_var(llvm.DType.i64(), "par_n").store(n0)
                ctx["result"].store(i64c(-1))
                par_even.lazy_call_fn(n0.ge(i64c(0)))
                llvm.FunctionContext.do_return(0)

        jit = jit_cursor(ctx_type, "recur_par_cur", build,
                         ["par_seed", "par_even", "par_odd"])
        ns = jit.get_global_namespace()
        ctx_struct = ns.struct_info("recur_par_ctx")
        for n in range(0, 13):
            obj = self._fresh_obj(ctx_struct, n, 0)
            ns.event_fn_info("par_seed").bind(obj).on_event()
            self.assertEqual(obj.get_int64("result"), 1 if n % 2 == 0 else 0)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_branching_recursion_collatz(self):
        """The next state is chosen per step -- n/2 or 3n+1 -- so the body
        carries a select and the recursion depth is data-dependent."""
        llvm.ErrorContext.clear()
        ctx_type = recur_ctx("recur_col_ctx")

        def build(mod):
            col_seed = mod.create_function("col_seed")
            col_step = mod.create_function("col_step")
            with llvm.FunctionContext(col_step):
                ctx = llvm.Value.context()
                n = llvm.Value.mk_global_heap_var(llvm.DType.i64(), "col_n")
                steps = llvm.Value.mk_global_heap_var(llvm.DType.i64(), "col_steps")
                # Both arms read the cell before it is written, so no snapshot
                # slot is needed -- the store consumes the whole select first.
                cur = n.load()
                is_even = (cur % i64c(2)).eq(i64c(0))
                n.store(is_even.cond(cur / i64c(2), cur * i64c(3) + i64c(1)))
                steps.store(steps.load() + i64c(1))
                ctx["result"].store(steps.load())
                col_step.lazy_call_fn(n.load().gt(i64c(1)))
                llvm.FunctionContext.do_return(0)
            with llvm.FunctionContext(col_seed):
                ctx = llvm.Value.context()
                n0 = ctx["n"].load()
                llvm.Value.mk_global_heap_var(llvm.DType.i64(), "col_n").store(n0)
                llvm.Value.mk_global_heap_var(llvm.DType.i64(), "col_steps").store(i64c(0))
                ctx["result"].store(i64c(0))
                col_step.lazy_call_fn(n0.gt(i64c(1)))
                llvm.FunctionContext.do_return(0)

        jit = jit_cursor(ctx_type, "recur_col_cur", build, ["col_seed", "col_step"])
        ns = jit.get_global_namespace()
        ctx_struct = ns.struct_info("recur_col_ctx")
        for n in (1, 2, 3, 6, 7, 9, 27):
            obj = self._fresh_obj(ctx_struct, n, 0)
            ns.event_fn_info("col_seed").bind(obj).on_event()
            self.assertEqual(obj.get_int64("result"), ref_collatz(n))
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_non_tail_recursion_via_explicit_heap_stack(self):
        """A tree walk is not a tail call, and lazy_call_fn cannot express it,
        because a named heap cell is ONE cell shared by every depth. So the
        frame stack becomes explicit: a heap ARRAY plus a heap stack pointer.
        The tree is the complete 7-node array tree (children of i at 2i+1,
        2i+2) and the walk sums every node it pops."""
        llvm.ErrorContext.clear()
        ctx_type = recur_ctx("recur_dfs_ctx")

        def build(mod):
            dfs_seed = mod.create_function("dfs_seed")
            dfs_step = mod.create_function("dfs_step")
            with llvm.FunctionContext(dfs_step):
                ctx = llvm.Value.context()
                stack = llvm.Value.mk_global_heap_var(
                    llvm.DType.i64().array(TREE_N), "dfs_stack")
                sp = llvm.Value.mk_global_heap_var(llvm.DType.i64(), "dfs_sp")
                acc = llvm.Value.mk_global_heap_var(llvm.DType.i64(), "dfs_acc")
                self.assertFalse(stack._has_error())

                # Pop. `idx` must be snapshotted: the pushes below write the very
                # slot it was read from, and re-reading it there would be dirty.
                top = sp.load() - i64c(1)
                idx = llvm.Value.mk_stack_var(llvm.DType.i64())
                idx.store(stack[top].load())

                acc.store(acc.load() + ctx["tree"][idx.load()].lazy_load())
                ctx["result"].store(acc.load())

                # Push each child that exists, advancing the stack pointer only
                # for the ones actually written.
                left = idx.load() * i64c(2) + i64c(1)
                left_ok = left.lt(i64c(TREE_N))
                stack[top].lazy_store(left_ok, left)
                sp1 = llvm.Value.mk_stack_var(llvm.DType.i64())
                sp1.store(left_ok.cond(top + i64c(1), top))

                right = idx.load() * i64c(2) + i64c(2)
                right_ok = right.lt(i64c(TREE_N))
                stack[sp1.load()].lazy_store(right_ok, right)
                sp.store(right_ok.cond(sp1.load() + i64c(1), sp1.load()))

                dfs_step.lazy_call_fn(sp.load().gt(i64c(0)))
                llvm.FunctionContext.do_return(0)
            with llvm.FunctionContext(dfs_seed):
                ctx = llvm.Value.context()
                stack = llvm.Value.mk_global_heap_var(
                    llvm.DType.i64().array(TREE_N), "dfs_stack")
                stack[0].store(i64c(0))                     # push the root
                llvm.Value.mk_global_heap_var(llvm.DType.i64(), "dfs_sp").store(i64c(1))
                llvm.Value.mk_global_heap_var(llvm.DType.i64(), "dfs_acc").store(i64c(0))
                ctx["result"].store(i64c(0))
                dfs_step.lazy_call_fn(i64c(1).gt(i64c(0)))
                llvm.FunctionContext.do_return(0)

        jit = jit_cursor(ctx_type, "recur_dfs_cur", build, ["dfs_seed", "dfs_step"])
        ns = jit.get_global_namespace()
        ctx_struct = ns.struct_info("recur_dfs_ctx")

        # Every node is visited exactly once, so the walk totals the whole tree.
        rows = (
            [1, 2, 3, 4, 5, 6, 7],
            [10, 0, 0, 0, 0, 0, 0],
            [-3, 5, -7, 11, 0, 2, -1],
        )
        for row in rows:
            obj = llvm.RuntimeObject.from_type(ctx_struct)
            obj.allocate()
            tree = obj.get_object("tree")
            for i, v in enumerate(row):
                tree.set_int64_at(i, v)
            obj.set_int64("n", 0)
            obj.set_int64("m", 0)
            obj.set_int64("result", -1)
            obj.freeze()
            ns.event_fn_info("dfs_seed").bind(obj).on_event()
            self.assertEqual(obj.get_int64("result"), sum(row))
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_local_heap_var_is_one_cell_across_recursion_depths(self):
        """A LOCAL heap cell is private to the FUNCTION, not to the call, so
        every recursive entry addresses the same bytes -- it behaves like a
        static the recursion accumulates into. If each depth got its own cell
        the answer would be 1, the last step's contribution alone."""
        llvm.ErrorContext.clear()
        ctx_type = recur_ctx("recur_privsum_ctx")

        def build(mod):
            fn = mod.create_function("privsum_fn")
            with llvm.FunctionContext(fn):
                ctx = llvm.Value.context()
                acc = llvm.Value.mk_local_heap_var(llvm.DType.i64())
                self.assertFalse(acc._has_error())

                # Outermost entry only: the host sets n == m, and n is
                # decremented below, so this is false at every deeper level.
                is_first = ctx["n"].lazy_load().eq(ctx["m"].lazy_load())
                acc.lazy_store(is_first, i64c(0))

                acc.store(acc.load() + ctx["n"].lazy_load())
                ctx["n"].store(ctx["n"].lazy_load() - i64c(1))
                ctx["result"].store(acc.load())
                fn.lazy_call_fn(ctx["n"].lazy_load().gt(i64c(0)))
                llvm.FunctionContext.do_return(0)

        jit = jit_cursor(ctx_type, "recur_privsum_cur", build, ["privsum_fn"])
        ns = jit.get_global_namespace()
        ctx_struct = ns.struct_info("recur_privsum_ctx")
        for n in range(1, 13):
            # m is the untouched copy of n: it marks entry 0.
            obj = self._fresh_obj(ctx_struct, n, n)
            ns.event_fn_info("privsum_fn").bind(obj).on_event()
            # One shared cell across all n entries, so the series accumulates.
            self.assertEqual(obj.get_int64("result"), (n * (n + 1)) // 2)
            self.assertTrue(obj.get_int64("result") != 1 or n == 1)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_local_heap_vars_are_private_per_function(self):
        """The other half of the same rule: a callee cannot see its caller's
        local cell even though both asked for "a local i64", while a NAMED cell
        does cross the call. The private case is checked without assuming the
        blob starts zeroed -- priv_b runs alone first to learn its own cell's
        value, then again via priv_a, and must have stepped by exactly one."""
        llvm.ErrorContext.clear()
        llvm.FunctionContext.set_heap_seed(PRIV_HEAP_SEED)
        self.addCleanup(llvm.FunctionContext.clear_heap_seed)
        ctx_type = recur_ctx("recur_priv_ctx")
        cells = []

        def build(mod):
            priv_a = mod.create_function("priv_a")
            priv_b = mod.create_function("priv_b")
            glob_a = mod.create_function("glob_a")
            glob_b = mod.create_function("glob_b")

            # priv_b steps ITS OWN local cell and reports it.
            with llvm.FunctionContext(priv_b):
                ctx = llvm.Value.context()
                cell = llvm.Value.mk_local_heap_var(llvm.DType.i64())
                cells.append(cell)
                cell.store(cell.load() + i64c(1))
                ctx["result"].store(cell.load())
                llvm.FunctionContext.do_return(0)
            # priv_a writes a loud value into ITS OWN local cell, then calls priv_b.
            with llvm.FunctionContext(priv_a):
                ctx = llvm.Value.context()
                cell = llvm.Value.mk_local_heap_var(llvm.DType.i64())
                cells.append(cell)
                cell.store(i64c(999))
                ctx["result"].store(cell.load())
                priv_b.lazy_call_fn(i64c(1).gt(i64c(0)))
                llvm.FunctionContext.do_return(0)
            # The same shape over a NAMED cell, which both functions do share.
            with llvm.FunctionContext(glob_b):
                ctx = llvm.Value.context()
                cell = llvm.Value.mk_global_heap_var(llvm.DType.i64(), "priv_shared")
                cells.append(cell)
                ctx["result"].store(cell.load() + i64c(1))
                llvm.FunctionContext.do_return(0)
            with llvm.FunctionContext(glob_a):
                ctx = llvm.Value.context()
                cell = llvm.Value.mk_global_heap_var(llvm.DType.i64(), "priv_shared")
                cells.append(cell)
                cell.store(i64c(999))
                ctx["result"].store(cell.load())
                glob_b.lazy_call_fn(i64c(1).gt(i64c(0)))
                llvm.FunctionContext.do_return(0)

        jit = jit_cursor(ctx_type, "recur_priv_cur", build,
                         ["priv_a", "priv_b", "glob_a", "glob_b"])
        # On a bad heap seed the cell comes back ERRORED with the global error
        # context still clean, so every later builder op no-ops silently.
        self.assertEqual(len(cells), 4)
        for cell in cells:
            self.assertFalse(cell._has_error())
        ns = jit.get_global_namespace()
        ctx_struct = ns.struct_info("recur_priv_ctx")
        # One object throughout: heap cells persist across events, which is what
        # makes the two priv_b readings comparable.
        obj = self._fresh_obj(ctx_struct, 0, 0)

        ns.event_fn_info("priv_b").bind(obj).on_event()
        b_alone = obj.get_int64("result")

        ns.event_fn_info("priv_a").bind(obj).on_event()
        b_via_a = obj.get_int64("result")

        # priv_b stepped its own cell again and never saw priv_a's 999.
        self.assertEqual(b_via_a, b_alone + 1)
        self.assertNotEqual(b_via_a, 1000)

        # The named cell does cross the call, from the same shape of code.
        ns.event_fn_info("glob_a").bind(obj).on_event()
        self.assertEqual(obj.get_int64("result"), 1000)
        self.assertFalse(llvm.ErrorContext.has_error())


if __name__ == "__main__":
    unittest.main()
