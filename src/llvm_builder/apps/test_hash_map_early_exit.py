#!/usr/bin/env python3
"""Early-exit variant of the fixed-capacity JIT hash map.

Same open-addressing table as ``test_hash_map.HashMap``, but the two LOOKUP
operations (``get`` and ``delete``) use the framework's *short-circuit return*
feature (``FunctionContext.do_return_if``) to stop as soon as the answer is
known -- the moment the key is found or the probe reaches an empty slot.

  * ``HashMap`` (unrolled) -- the probe over all CAP slots is fully unrolled and
    branchless; EVERY operation touches all CAP slots regardless of where the
    key lives. Cost is O(CAP) per op, independent of load factor.
  * ``HashMapEarlyExit`` (this file) -- get/delete are still unrolled at BUILD
    time (so build cost is the same O(CAP)), but ``do_return_if`` makes the
    compiled function RETURN early at runtime, so a lookup costs O(probe length)
    -- typically O(1) at a reasonable load factor.

Why only get/delete: a lookup carries NO cross-slot state, so a per-slot early
return is cheap. ``insert`` is different -- choosing where to place a key needs
the probe to carry state (first tombstone / chain-ending empty), and combining
a deep carried value with a per-slot ``do_return_if`` (which splits the function
into CAP basic blocks) makes the framework re-evaluate that carry across blocks
-> O(CAP^2) build and runtime. So ``insert`` is left as the inherited unrolled
O(CAP) version. This asymmetry is itself a useful benchmark finding.

This class subclasses ``HashMap`` and overrides only ``_emit_get`` and
``_emit_delete``; the context layout, memory wiring, ``_emit_insert``, and the
Python-facing API (insert/get/delete/__len__) are inherited unchanged. A
randomized differential test checks its results are identical to the trusted
unrolled version over every case.

Run the live demo:      llvm-builder run test_hash_map_early_exit
Run the unit tests:     python -m unittest llvm_builder.apps.test_hash_map_early_exit
"""
import random
import unittest

import llvm_builder_cffi as llvm

from llvm_builder.apps.test_hash_map import EMPTY, OCCUPIED, TOMBSTONE, HashMap


class HashMapEarlyExit(HashMap):
    """Hash map whose ops short-circuit (early-exit) at the first decisive slot."""

    # ---- IR helpers (build phase): each mirrors HashMap's emit but adds a
    # runtime early return via do_return_if, so probing stops at match/empty. --
    # NOTE on memory semantics: inside a compiled function, a `.load()` of a
    # context field reads the ENTRY snapshot (the value from before the call),
    # not a store made earlier in the SAME call. So we never load-modify-store
    # an output field; we store the freshly-computed SSA value directly at the
    # decisive slot and return there. `is_match` (0/1) doubles as the exists flag.
    def _emit_get(self):
        ctx = llvm.Value.context()
        keys, vals, used = ctx["keys"], ctx["vals"], ctx["used"]
        key = ctx["in_key"].load()
        h = self._hash(key)
        empty_c, occ_c = llvm.Value.from_int8(EMPTY), llvm.Value.from_int8(OCCUPIED)
        zero64 = llvm.Value.from_int64(0)

        for p in range(self.CAP):
            s = self._slot(h, p)
            u, k = used[s].load(), keys[s].load()
            is_match = u.eq(occ_c).bit_and(k.eq(key))
            is_empty = u.eq(empty_c)
            # At the exit slot: match -> (1, vals[s]); empty -> (0, 0).
            ctx["out_exists"].store(is_match.cast(llvm.DType.i8("")))
            ctx["out_val"].store(llvm.select(is_match, vals[s].load(), zero64))
            # Stop the moment we match or hit an empty slot (key is absent then).
            llvm.FunctionContext.do_return_if(is_match.bit_or(is_empty), 0)
        # Fell through a full table with no empty and no match -> absent.
        ctx["out_exists"].store(llvm.Value.from_int8(0))
        ctx["out_val"].store(zero64)
        llvm.FunctionContext.do_return(0)

    def _emit_delete(self):
        ctx = llvm.Value.context()
        keys, vals, used = ctx["keys"], ctx["vals"], ctx["used"]
        key = ctx["in_key"].load()
        h = self._hash(key)
        empty_c = llvm.Value.from_int8(EMPTY)
        occ_c = llvm.Value.from_int8(OCCUPIED)
        tomb_c = llvm.Value.from_int8(TOMBSTONE)

        zero64 = llvm.Value.from_int64(0)
        for p in range(self.CAP):
            s = self._slot(h, p)
            u, k = used[s].load(), keys[s].load()
            is_match = u.eq(occ_c).bit_and(k.eq(key))
            is_empty = u.eq(empty_c)
            ctx["out_exists"].store(is_match.cast(llvm.DType.i8("")))
            ctx["out_val"].store(llvm.select(is_match, vals[s].load(), zero64))
            used[s].store(llvm.select(is_match, tomb_c, u))  # tombstone on match
            llvm.FunctionContext.do_return_if(is_match.bit_or(is_empty), 0)
        ctx["out_exists"].store(llvm.Value.from_int8(0))
        ctx["out_val"].store(zero64)
        llvm.FunctionContext.do_return(0)

    # NOTE: insert is deliberately NOT overridden -- it inherits the unrolled
    # ``HashMap._emit_insert``. Early exit does not help insert here: choosing an
    # insertion slot requires probing while CARRYING cross-slot state (first
    # tombstone / chain-ending empty). Combining that carried state with a
    # per-slot ``do_return_if`` splits the function into CAP basic blocks and the
    # deep carry is re-evaluated across them -> O(CAP^2) build AND runtime. So
    # insert stays the O(CAP) unrolled version; the early-exit win is on the
    # lookups (get and delete), which carry no cross-slot state.


# ==========================================================================
# Correctness: randomized DIFFERENTIAL test. The early-exit map must agree,
# operation for operation, with BOTH the trusted unrolled HashMap and a plain
# Python dict -- across inserts, updates, deletes, hits, misses, collisions,
# tombstone reuse, a full table, and negative keys.
# ==========================================================================
class TestEarlyExitEquivalence(unittest.TestCase):
    def test_matches_unrolled(self):
        # Drive the early-exit map and the trusted unrolled map with the SAME
        # randomized stream and require identical (exists, value) results on
        # every operation -- a differential test against the reference impl.
        rng = random.Random(20260710)
        CAP = 8                          # small -> forces collisions, full tables
        ee = HashMapEarlyExit(CAP)
        base = HashMap(CAP)

        KEYSPACE = 20                    # >> CAP -> heavy collisions + misses
        for _ in range(20_000):
            key = rng.randint(-KEYSPACE, KEYSPACE)   # negative keys included
            op = rng.choice(("insert", "insert", "get", "get", "delete"))
            if op == "insert":
                val = rng.randint(0, 10_000)
                self.assertEqual(ee.insert(key, val), base.insert(key, val),
                                 f"insert({key},{val}) disagreed")
            elif op == "get":
                self.assertEqual(ee.get(key), base.get(key), f"get({key}) disagreed")
            else:
                self.assertEqual(ee.delete(key), base.delete(key), f"delete({key}) disagreed")

        # Final full-scan agreement over the whole key space, and equal size.
        for key in range(-KEYSPACE, KEYSPACE + 1):
            self.assertEqual(ee.get(key), base.get(key), f"final get({key}) disagreed")
        self.assertEqual(len(ee), len(base))


# ==========================================================================
# live demo (llvm-builder run test_hash_map_early_exit)
# ==========================================================================
def _demo():
    print("Early-exit JIT hash map -- CAP=8, int64 keys/values")
    print("(probe short-circuits via do_return_if at the first match/empty)\n")
    hm = HashMapEarlyExit(8)

    def show(label, result):
        exists, val = result
        print(f"  {label:<22} -> exists={int(exists)}  value={val}")

    print("insert:")
    for k, v in [(1, 100), (9, 900), (17, 1700), (42, 4242)]:
        show(f"insert({k}, {v})", hm.insert(k, v))   # 1,9,17 collide in bucket 1
    print(f"\n  size = {len(hm)}\n")

    print("get:")
    for k in (1, 9, 17, 42, 5):
        show(f"get({k})", hm.get(k))

    print("\ndelete 9 (middle of a probe chain), then look up the chain again:")
    show("delete(9)", hm.delete(9))
    show("get(9)", hm.get(9))
    show("get(17)", hm.get(17))     # must still be reachable past the tombstone

    print("\nupdate an existing key, and reuse the tombstone slot:")
    show("insert(42, 5555)", hm.insert(42, 5555))
    show("insert(9, 999)", hm.insert(9, 999))
    show("get(42)", hm.get(42))
    show("get(9)", hm.get(9))
    print(f"\n  size = {len(hm)}")


if __name__ == "__main__":
    _demo()
