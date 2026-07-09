#!/usr/bin/env python3
"""Fixed-capacity open-addressing hash map, built entirely in JIT-compiled IR.

This demonstrates a *stateful data structure* -- not a numeric kernel -- living
in pre-allocated memory and mutated by compiled functions:

  * The table is three fixed-size arrays allocated once (`keys`, `vals`, and a
    per-slot `used` state: 0=empty, 1=occupied, 2=tombstone). Nothing is
    allocated per operation.
  * Three compiled functions share that one context struct:
        hm_insert(key, val)   -- add or update
        hm_delete(key)        -- remove (leaves a tombstone)
        hm_get(key)           -- look up
  * Collisions use linear probing. The framework has NO runtime loops, so the
    probe over all CAP slots is fully UNROLLED at build time and every per-slot
    decision is branchless (`select` / boolean ops) -- there is not a single
    runtime `if` or `for` inside the compiled code.

Every operation returns two output fields on the context:
    out_exists : i8   -- the "does the key exist?" flag, as a SEPARATE field
    out_val    : i64  -- the associated value (get/delete), or the value stored
The flag's meaning per op:
    get     -> 1 if the key was found (out_val is its value)
    delete  -> 1 if the key was present and has now been removed (out_val = old)
    insert  -> 1 if the key already existed and was UPDATED, 0 if newly inserted

Run the live demo:      llvm-builder run test_hash_map
Run the unit tests:     python -m unittest llvm_builder.apps.test_hash_map
"""
import unittest

import numpy as np
import llvm_builder_cffi as llvm

EMPTY, OCCUPIED, TOMBSTONE = 0, 1, 2


class HashMap:
    """A JIT-compiled fixed-capacity hash map over int64 keys and values."""

    def __init__(self, capacity=16):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.CAP = capacity
        self._build()

    # ---- IR helpers (build phase) ----------------------------------------
    def _hash(self, key):
        cap = llvm.Value.from_int64(self.CAP)
        return (key % cap + cap) % cap        # normalized into [0, CAP)

    def _slot(self, h, p):
        """Physical slot for probe step p: (h + p) mod CAP -- a runtime i64."""
        return (h + llvm.Value.from_int64(p)) % llvm.Value.from_int64(self.CAP)

    def _emit_get(self):
        ctx = llvm.Value.context()
        keys, vals, used = ctx["keys"], ctx["vals"], ctx["used"]
        key = ctx["in_key"].load()
        h = self._hash(key)
        empty_c, occ_c = llvm.Value.from_int8(EMPTY), llvm.Value.from_int8(OCCUPIED)

        found = llvm.Value.from_bool(False)
        fval = llvm.Value.from_int64(0)
        stop = llvm.Value.from_bool(False)
        for p in range(self.CAP):
            s = self._slot(h, p)
            u, k = used[s].load(), keys[s].load()
            is_empty, is_occ = u.eq(empty_c), u.eq(occ_c)
            active = stop.bit_not()
            match = is_occ.bit_and(k.eq(key)).bit_and(active)
            found = found.bit_or(match)
            fval = llvm.select(match, vals[s].load(), fval)
            stop = stop.bit_or(match).bit_or(is_empty.bit_and(active))

        ctx["out_exists"].store(found.cast(llvm.DType.i8("")))
        ctx["out_val"].store(fval)
        llvm.FunctionContext.do_return(0)

    def _emit_insert(self):
        ctx = llvm.Value.context()
        keys, vals, used = ctx["keys"], ctx["vals"], ctx["used"]
        key, val = ctx["in_key"].load(), ctx["in_val"].load()
        h = self._hash(key)
        empty_c = llvm.Value.from_int8(EMPTY)
        occ_c = llvm.Value.from_int8(OCCUPIED)
        tomb_c = llvm.Value.from_int8(TOMBSTONE)

        # Pass 1 -- probe the chain (stops at the first empty) and record:
        #   the slot of the key if already present, the first tombstone seen,
        #   and the empty slot that ends the chain.
        stop = llvm.Value.from_bool(False)
        matched = llvm.Value.from_bool(False)
        matched_slot = llvm.Value.from_int64(0)
        has_tomb = llvm.Value.from_bool(False)
        tomb_slot = llvm.Value.from_int64(0)
        has_empty = llvm.Value.from_bool(False)
        empty_slot = llvm.Value.from_int64(0)
        for p in range(self.CAP):
            s = self._slot(h, p)
            u, k = used[s].load(), keys[s].load()
            is_empty, is_occ, is_tomb = u.eq(empty_c), u.eq(occ_c), u.eq(tomb_c)
            active = stop.bit_not()
            match = is_occ.bit_and(k.eq(key)).bit_and(active)
            matched = matched.bit_or(match)
            matched_slot = llvm.select(match, s, matched_slot)
            first_tomb = is_tomb.bit_and(active).bit_and(has_tomb.bit_not())
            has_tomb = has_tomb.bit_or(first_tomb)
            tomb_slot = llvm.select(first_tomb, s, tomb_slot)
            hit_empty = is_empty.bit_and(active)
            has_empty = has_empty.bit_or(hit_empty)
            empty_slot = llvm.select(hit_empty, s, empty_slot)
            stop = stop.bit_or(match).bit_or(hit_empty)

        # Target: update in place if present, else reuse first tombstone, else
        # append at the chain-ending empty slot. `can` is false only if the key
        # is absent and the whole table is full (no tombstone, no empty).
        target = llvm.select(matched, matched_slot,
                             llvm.select(has_tomb, tomb_slot, empty_slot))
        can = matched.bit_or(has_tomb).bit_or(has_empty)

        # Pass 2 -- write (key, val, OCCUPIED) into exactly the target slot.
        for p in range(self.CAP):
            s = self._slot(h, p)
            write = can.bit_and(s.eq(target))
            keys[s].store(llvm.select(write, key, keys[s].load()))
            vals[s].store(llvm.select(write, val, vals[s].load()))
            used[s].store(llvm.select(write, occ_c, used[s].load()))

        ctx["out_exists"].store(matched.cast(llvm.DType.i8("")))
        ctx["out_val"].store(val)
        llvm.FunctionContext.do_return(0)

    def _emit_delete(self):
        ctx = llvm.Value.context()
        keys, vals, used = ctx["keys"], ctx["vals"], ctx["used"]
        key = ctx["in_key"].load()
        h = self._hash(key)
        empty_c = llvm.Value.from_int8(EMPTY)
        occ_c = llvm.Value.from_int8(OCCUPIED)
        tomb_c = llvm.Value.from_int8(TOMBSTONE)

        stop = llvm.Value.from_bool(False)
        matched = llvm.Value.from_bool(False)
        matched_slot = llvm.Value.from_int64(0)
        fval = llvm.Value.from_int64(0)
        for p in range(self.CAP):
            s = self._slot(h, p)
            u, k = used[s].load(), keys[s].load()
            is_empty, is_occ = u.eq(empty_c), u.eq(occ_c)
            active = stop.bit_not()
            match = is_occ.bit_and(k.eq(key)).bit_and(active)
            matched = matched.bit_or(match)
            matched_slot = llvm.select(match, s, matched_slot)
            fval = llvm.select(match, vals[s].load(), fval)
            stop = stop.bit_or(match).bit_or(is_empty.bit_and(active))

        for p in range(self.CAP):
            s = self._slot(h, p)
            drop = matched.bit_and(s.eq(matched_slot))
            used[s].store(llvm.select(drop, tomb_c, used[s].load()))

        ctx["out_exists"].store(matched.cast(llvm.DType.i8("")))
        ctx["out_val"].store(fval)
        llvm.FunctionContext.do_return(0)

    # ---- build + wire runtime memory -------------------------------------
    def _build(self):
        CAP = self.CAP
        i64, i8 = llvm.DType.i64(""), llvm.DType.i8("")
        keys_ft = i64.array("keys", CAP)
        vals_ft = i64.array("vals", CAP)
        used_ft = i8.array("used", CAP)
        ctx_ft = llvm.DType.mk_struct("hashmap_ctx", [
            keys_ft.ref("keys"), vals_ft.ref("vals"), used_ft.ref("used"),
            llvm.DType.i64("in_key"), llvm.DType.i64("in_val"),
            llvm.DType.i64("out_val"), llvm.DType.i8("out_exists"),
        ])
        assert not ctx_ft._has_error()

        jit = llvm.Executor(ctx_ft)
        cursor = llvm.Cursor("hashmap", ctx_ft)
        with llvm.CursorContext(cursor):
            mod = cursor.main_module()
            get_fn = mod.create_function("hm_get")
            ins_fn = mod.create_function("hm_insert")
            del_fn = mod.create_function("hm_delete")
            with llvm.FunctionContext(get_fn):
                self._emit_get()
            with llvm.FunctionContext(ins_fn):
                self._emit_insert()
            with llvm.FunctionContext(del_fn):
                self._emit_delete()
            assert mod.is_init()
        pkg = llvm.Package()
        pkg.add(cursor)
        jit.add_package(pkg)

        ns = jit.get_global_namespace()
        ctx_obj = llvm.RuntimeObject.from_type(ns.struct_info("hashmap_ctx"))
        ctx_obj.allocate()

        # Pre-allocated backing store (zero-copy wrapped, kept alive on self).
        self._keys_np = np.zeros(CAP, dtype=np.int64)
        self._vals_np = np.zeros(CAP, dtype=np.int64)
        self._used_np = np.zeros(CAP, dtype=np.int8)        # all EMPTY
        self._keys_obj = llvm.RuntimeObject.from_numpy(keys_ft, self._keys_np)
        self._vals_obj = llvm.RuntimeObject.from_numpy(vals_ft, self._vals_np)
        self._used_obj = llvm.RuntimeObject.from_numpy(used_ft, self._used_np)
        ctx_obj.set_object("keys", self._keys_obj)
        ctx_obj.set_object("vals", self._vals_obj)
        ctx_obj.set_object("used", self._used_obj)
        ctx_obj.set_int64("in_key", 0)
        ctx_obj.set_int64("in_val", 0)
        ctx_obj.set_int64("out_val", 0)
        ctx_obj.set_int8("out_exists", 0)
        ctx_obj.freeze()

        self._jit = jit
        self._ctx = ctx_obj
        self._get = ns.event_fn_info("hm_get").bind(ctx_obj)
        self._ins = ns.event_fn_info("hm_insert").bind(ctx_obj)
        self._del = ns.event_fn_info("hm_delete").bind(ctx_obj)

    # ---- Python-facing API (run phase) -----------------------------------
    def insert(self, key, value):
        """Add or update key->value. Returns (existed, value_stored)."""
        self._ctx.set_int64("in_key", int(key))
        self._ctx.set_int64("in_val", int(value))
        self._ins.on_event()
        return bool(self._ctx.get_int8("out_exists")), self._ctx.get_int64("out_val")

    def get(self, key):
        """Look up key. Returns (exists, value) -- value is 0 when absent."""
        self._ctx.set_int64("in_key", int(key))
        self._get.on_event()
        return bool(self._ctx.get_int8("out_exists")), self._ctx.get_int64("out_val")

    def delete(self, key):
        """Remove key. Returns (existed, old_value)."""
        self._ctx.set_int64("in_key", int(key))
        self._del.on_event()
        return bool(self._ctx.get_int8("out_exists")), self._ctx.get_int64("out_val")

    def __len__(self):
        return int(np.count_nonzero(self._used_np == OCCUPIED))


# ==========================================================================
# JIT-runtime unit tests -- every assertion drives the compiled functions
# ==========================================================================
class TestHashMap(unittest.TestCase):
    def test_insert_then_get(self):
        hm = HashMap(16)
        existed, stored = hm.insert(42, 100)
        self.assertFalse(existed)            # brand-new key
        self.assertEqual(stored, 100)
        exists, val = hm.get(42)
        self.assertTrue(exists)              # the separate "exists" flag
        self.assertEqual(val, 100)

    def test_missing_key_flag_is_false(self):
        hm = HashMap(16)
        exists, val = hm.get(7)
        self.assertFalse(exists)
        self.assertEqual(val, 0)

    def test_update_existing_key(self):
        hm = HashMap(16)
        hm.insert(5, 1)
        existed, _ = hm.insert(5, 999)       # update, not a new slot
        self.assertTrue(existed)
        self.assertEqual(len(hm), 1)         # still one entry
        exists, val = hm.get(5)
        self.assertTrue(exists)
        self.assertEqual(val, 999)

    def test_delete(self):
        hm = HashMap(16)
        hm.insert(9, 77)
        existed, old = hm.delete(9)
        self.assertTrue(existed)
        self.assertEqual(old, 77)
        exists, _ = hm.get(9)
        self.assertFalse(exists)             # gone
        existed_again, _ = hm.delete(9)
        self.assertFalse(existed_again)      # deleting a missing key

    def test_collisions_and_tombstones(self):
        # CAP=8: keys 1, 9, 17 all hash to bucket 1 -> forces linear probing.
        hm = HashMap(8)
        for k, v in [(1, 10), (9, 90), (17, 170)]:
            self.assertFalse(hm.insert(k, v)[0])
        for k, v in [(1, 10), (9, 90), (17, 170)]:
            exists, val = hm.get(k)
            self.assertTrue(exists, f"key {k} should be present")
            self.assertEqual(val, v)

        # Delete the MIDDLE of the probe chain -> leaves a tombstone that the
        # probe for 17 must step over to still find it.
        self.assertTrue(hm.delete(9)[0])
        self.assertFalse(hm.get(9)[0])
        self.assertEqual(hm.get(17), (True, 170))
        self.assertEqual(hm.get(1), (True, 10))

        # Reinsert must reuse the tombstone slot, not create a duplicate.
        self.assertFalse(hm.insert(9, 91)[0])
        self.assertEqual(hm.get(9), (True, 91))
        self.assertEqual(len(hm), 3)

    def test_fill_to_capacity(self):
        CAP = 16
        hm = HashMap(CAP)
        for i in range(CAP):
            hm.insert(i, i * i)
        self.assertEqual(len(hm), CAP)
        for i in range(CAP):
            exists, val = hm.get(i)
            self.assertTrue(exists)
            self.assertEqual(val, i * i)
        # A key that isn't there, on a completely full table, is still absent.
        self.assertFalse(hm.get(CAP + 100)[0])

    def test_negative_keys(self):
        hm = HashMap(16)
        hm.insert(-7, 123)
        self.assertEqual(hm.get(-7), (True, 123))
        self.assertFalse(hm.get(7)[0])


# ==========================================================================
# live demo (llvm-builder run test_hash_map)
# ==========================================================================
def _demo():
    print("Fixed-capacity JIT hash map -- CAP=8, int64 keys/values\n")
    hm = HashMap(8)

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
    show("insert(42, 5555)", hm.insert(42, 5555))    # existed -> flag 1
    show("insert(9, 999)", hm.insert(9, 999))        # reuses tombstone -> flag 0
    show("get(42)", hm.get(42))
    show("get(9)", hm.get(9))
    print(f"\n  size = {len(hm)}")


if __name__ == "__main__":
    _demo()
