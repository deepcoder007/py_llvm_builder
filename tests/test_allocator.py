"""Port of `src/unit_tests/test_c_allocator.x.cpp`, plus the binding-specific
lifetime cases the spec calls out: a custom allocator built from Python
callables must keep its cffi trampolines alive for exactly as long as the
native side holds the ctx, which is until `destroy` runs and not until the
`Allocator` wrapper is collected.
"""

import gc
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm
from llvm_builder_cffi._ffi import ffi, lib


def _leaf_type():
    return llvm.DType.mk_struct(
        "py_alloc_leaf", [llvm.DType.i32("x"), llvm.DType.i32("y")])


def _outer_type(leaf):
    return llvm.DType.mk_struct(
        "py_alloc_outer", [llvm.DType.i32("head"), leaf.ref("child")])


def _data_address(obj) -> int:
    """The address of the object's own buffer, as a plain int."""
    return int(ffi.cast("uintptr_t", lib.lb_object_ref(obj._h)))


class _Recorder:
    """The simplest safe custom allocator: hand out aligned slices of cffi
    buffers and count everything the runtime asks for."""

    def __init__(self):
        self.blocks = {}
        self.requests = []
        self.frees = 0
        self.destroys = 0
        self.resets = 0
        self.reserves = 0

    def allocate(self, request):
        self.requests.append(request)
        # cffi only promises malloc alignment, so over-allocate and align up;
        # the raw buffer stays reachable through `blocks` until deallocate.
        raw = ffi.new("char[]", request.size + request.align)
        base = int(ffi.cast("uintptr_t", raw))
        addr = (base + request.align - 1) & ~(request.align - 1)
        self.blocks[addr] = raw
        return addr

    def deallocate(self, addr, size, align):
        self.frees += 1
        self.blocks.pop(addr, None)

    def destroy(self):
        self.destroys += 1

    def reset(self):
        self.resets += 1
        return True

    def reserve(self, nbytes):
        self.reserves += 1
        return True


class BlockAllocatorTest(unittest.TestCase):
    def test_block_allocator_backs_an_object(self):
        alloc = llvm.Allocator.block(64 * 1024, 1)
        self.assertFalse(alloc._has_error())
        self.assertEqual(alloc.name(), "block")

        t = _leaf_type()
        obj = llvm.RuntimeObject.from_type(t, alloc)
        self.assertFalse(obj._has_error())
        obj.allocate()
        obj.set_int32("x", 21)
        self.assertEqual(obj.get_int32("x"), 21)

        stats = alloc.stats()
        self.assertIsNotNone(stats)
        self.assertEqual(stats.num_blocks, 1)
        self.assertGreater(stats.bytes_in_use, 0)
        self.assertGreaterEqual(stats.bytes_reserved, stats.bytes_in_use)

        # The object reports the allocator it was built from.
        self.assertEqual(obj.allocator(), alloc)

    def test_block_allocator_with_mode(self):
        alloc = llvm.Allocator.block(64 * 1024, 1)
        t = _leaf_type()
        obj = llvm.RuntimeObject.from_type_with_mode(
            t, llvm.AddressMode.RELATIVE, alloc)
        self.assertFalse(obj._has_error())
        self.assertEqual(obj.address_mode(), llvm.AddressMode.RELATIVE)
        self.assertEqual(obj.allocator(), alloc)

    def test_no_allocator_means_default(self):
        t = _leaf_type()
        obj = llvm.RuntimeObject.from_type(t)
        self.assertFalse(obj._has_error())
        obj.set_int32("y", 8)
        self.assertEqual(obj.get_int32("y"), 8)
        self.assertEqual(obj.allocator(), llvm.Allocator.default())

    def test_default_allocator_reports_no_stats(self):
        # An allocator that tracks nothing says so; it does not invent zeros.
        self.assertIsNone(llvm.Allocator.default().stats())

    def test_object_allocator_handle_is_independent(self):
        alloc = llvm.Allocator.block(64 * 1024, 1)
        t = _leaf_type()
        obj = llvm.RuntimeObject.from_type(t, alloc)
        obj.allocate()
        # lb_object_allocator hands back a fresh handle; dropping it must not
        # disturb the object still allocating from it.
        for _ in range(4):
            handle = obj.allocator()
            self.assertEqual(handle, alloc)
            del handle
            gc.collect()
        obj.set_int32("x", 3)
        self.assertEqual(obj.get_int32("x"), 3)


class SubObjectInheritanceTest(unittest.TestCase):
    def test_child_inherits_parent_allocator(self):
        alloc = llvm.Allocator.block(64 * 1024, 1)
        leaf = _leaf_type()
        outer = _outer_type(leaf)

        obj = llvm.RuntimeObject.from_type(outer, alloc)
        self.assertFalse(obj._has_error())
        obj.allocate()

        child = obj.get_object("child")
        self.assertFalse(child._has_error())
        self.assertEqual(child.allocator(), alloc)
        self.assertEqual(child.allocator(), obj.allocator())

    def test_nested_ref_request_names_the_parent_buffer(self):
        rec = _Recorder()
        alloc = llvm.Allocator.custom(rec.allocate, rec.deallocate,
                                      destroy=rec.destroy, name="py-nested")
        leaf = _leaf_type()
        outer = _outer_type(leaf)

        obj = llvm.RuntimeObject.from_type(outer, alloc)
        self.assertFalse(obj._has_error())
        self.assertEqual(len(rec.requests), 1)
        self.assertEqual(rec.requests[0].purpose, llvm.AllocPurpose.ROOT)
        self.assertEqual(rec.requests[0].type_name, "py_alloc_outer")
        self.assertEqual(rec.requests[0].colocate_with, 0)

        parent_buffer = _data_address(obj)
        obj.allocate()
        self.assertEqual(len(rec.requests), 2)
        nested = rec.requests[1]
        self.assertEqual(nested.purpose, llvm.AllocPurpose.NESTED_REF)
        self.assertEqual(nested.type_name, "py_alloc_leaf")
        self.assertEqual(nested.colocate_with, parent_buffer)


class CustomAllocatorTest(unittest.TestCase):
    def test_custom_vtable_receives_requests(self):
        rec = _Recorder()
        alloc = llvm.Allocator.custom(rec.allocate, rec.deallocate,
                                      destroy=rec.destroy, name="py-test")
        self.assertFalse(alloc._has_error())
        self.assertEqual(alloc.name(), "py-test")

        t = _leaf_type()
        obj = llvm.RuntimeObject.from_type(t, alloc)
        self.assertFalse(obj._has_error())
        self.assertEqual(len(rec.requests), 1)
        request = rec.requests[0]
        self.assertGreater(request.size, 0)
        self.assertEqual(request.align, 128)
        self.assertEqual(request.align & (request.align - 1), 0)
        self.assertEqual(request.purpose, llvm.AllocPurpose.ROOT)
        self.assertEqual(request.type_name, "py_alloc_leaf")

    def test_allocator_outlives_a_dropped_handle(self):
        rec = _Recorder()
        alloc = llvm.Allocator.custom(rec.allocate, rec.deallocate,
                                      destroy=rec.destroy, name="py-outlives")
        leaf = _leaf_type()
        outer = _outer_type(leaf)
        obj = llvm.RuntimeObject.from_type(outer, alloc)
        obj.allocate()
        self.assertEqual(len(rec.requests), 2)

        # Dropping the wrapper releases one reference. The object still uses the
        # allocator, so nothing is destroyed and the Python callbacks behind it
        # must stay reachable.
        del alloc
        gc.collect()
        self.assertEqual(rec.destroys, 0)

        obj.set_int32("head", 5)
        self.assertEqual(obj.get_int32("head"), 5)
        child = obj.get_object("child")
        child.set_int32("x", 7)
        self.assertEqual(child.get_int32("x"), 7)
        self.assertEqual(rec.destroys, 0)

        # Only when the last object goes do the buffers come back and the
        # allocator get destroyed -- exactly once.
        del child
        del obj
        gc.collect()
        self.assertEqual(rec.frees, len(rec.requests))
        self.assertEqual(rec.blocks, {})
        self.assertEqual(rec.destroys, 1)

    def test_destroy_fires_once_without_any_object(self):
        rec = _Recorder()
        alloc = llvm.Allocator.custom(rec.allocate, rec.deallocate,
                                      destroy=rec.destroy, name="py-empty")
        del alloc
        gc.collect()
        self.assertEqual(rec.destroys, 1)
        # Building another custom allocator purges the retired state; the count
        # on the old recorder must not move.
        llvm.Allocator.custom(rec.allocate, rec.deallocate, name="py-empty-2")
        gc.collect()
        self.assertEqual(rec.destroys, 1)

    def test_wrap_does_not_allocate(self):
        rec = _Recorder()
        alloc = llvm.Allocator.custom(rec.allocate, rec.deallocate,
                                      destroy=rec.destroy, name="py-wrap")
        t = _leaf_type()
        buf = ffi.new("char[]", 256)
        obj = llvm.RuntimeObject.wrap_buffer(
            t, ffi.cast("void *", buf), 256, True, alloc)
        self.assertFalse(obj._has_error())
        self.assertEqual(rec.requests, [])
        obj.set_int32("x", 11)
        self.assertEqual(obj.get_int32("x"), 11)

        obj2 = llvm.RuntimeObject.wrap_buffer_with_mode(
            t, ffi.cast("void *", buf), 256, True,
            llvm.AddressMode.ABSOLUTE, alloc)
        self.assertFalse(obj2._has_error())
        self.assertEqual(rec.requests, [])

    def test_failing_allocate_is_an_error_object(self):
        calls = []

        def refuse(request):
            calls.append(request)
            return 0

        alloc = llvm.Allocator.custom(refuse, lambda p, s, a: None,
                                      name="py-refuse")
        self.assertFalse(alloc._has_error())
        obj = llvm.RuntimeObject.from_type(_leaf_type(), alloc)
        self.assertEqual(len(calls), 1)
        self.assertTrue(obj._has_error())

    def test_custom_reserve_and_reset_hooks(self):
        rec = _Recorder()
        alloc = llvm.Allocator.custom(rec.allocate, rec.deallocate,
                                      reserve=rec.reserve, reset=rec.reset,
                                      destroy=rec.destroy, name="py-hooks")
        self.assertTrue(alloc.reserve(4096))
        self.assertEqual(rec.reserves, 1)
        self.assertTrue(alloc.reset())
        self.assertEqual(rec.resets, 1)

    def test_omitted_hooks_report_false(self):
        rec = _Recorder()
        alloc = llvm.Allocator.custom(rec.allocate, rec.deallocate,
                                      destroy=rec.destroy, name="py-bare")
        self.assertFalse(alloc.reserve(4096))
        self.assertFalse(alloc.reset())
        self.assertEqual(rec.reserves, 0)
        self.assertEqual(rec.resets, 0)

    def test_custom_requires_allocate_and_deallocate(self):
        with self.assertRaises(TypeError):
            llvm.Allocator.custom(None, None)


class ArenaAllocatorTest(unittest.TestCase):
    def test_reset_refuses_while_an_object_is_live(self):
        arena = llvm.Allocator.arena(64 * 1024)
        obj = llvm.RuntimeObject.from_type(_leaf_type(), arena)
        self.assertFalse(obj._has_error())
        self.assertFalse(arena.reset())

    def test_reset_recycles_to_the_same_address(self):
        arena = llvm.Allocator.arena(64 * 1024)
        t = _leaf_type()

        first = llvm.RuntimeObject.from_type(t, arena)
        first.allocate()
        first.set_int32("x", 1)
        first_address = _data_address(first)

        del first
        gc.collect()
        self.assertTrue(arena.reset())

        second = llvm.RuntimeObject.from_type(t, arena)
        second.allocate()
        self.assertEqual(_data_address(second), first_address)
        second.set_int32("x", 2)
        self.assertEqual(second.get_int32("x"), 2)

    def test_reserve(self):
        arena = llvm.Allocator.arena(64 * 1024)
        self.assertTrue(arena.reserve(1024))


class NullAllocatorTest(unittest.TestCase):
    def test_null_allocator_carries_its_log(self):
        alloc = llvm.Allocator.null("no allocator here")
        self.assertTrue(alloc._has_error())
        self.assertEqual(alloc._error_log(), "no allocator here")

    def test_building_from_an_errored_allocator_trips_the_contract(self):
        # Every wrapper argument goes through the binding's debug contract
        # check, so an errored allocator is caught here rather than turning
        # into a quietly errored object further down.
        alloc = llvm.Allocator.null("no allocator here")
        with self.assertRaises(AssertionError):
            llvm.RuntimeObject.from_type(_leaf_type(), alloc)

    def test_c_layer_turns_an_errored_allocator_into_an_errored_object(self):
        # Same call with the contract check bypassed: the C layer never
        # crashes, it hands back an object in the error state.
        alloc = llvm.Allocator.null("no allocator here")
        t = _leaf_type()
        obj = llvm.RuntimeObject(_ptr=lib.lb_object_from_with_allocator(
            t._h, int(llvm.AddressMode.ABSOLUTE), alloc._h))
        self.assertTrue(obj._has_error())


class DecodeWithAllocatorTest(unittest.TestCase):
    def test_decode_lands_on_the_given_allocator(self):
        t = _leaf_type()
        src = llvm.RuntimeObject.from_type(t)
        src.set_int32("x", 41)
        src.set_int32("y", 42)

        chunks = []
        self.assertTrue(src.encode(lambda b: chunks.append(b) or True))
        blob = b"".join(chunks)

        cursor = [0]

        def read(n):
            out = blob[cursor[0]:cursor[0] + n]
            cursor[0] += len(out)
            return out

        alloc = llvm.Allocator.block(64 * 1024, 1)
        decoded = llvm.RuntimeObject.decode(read, alloc)
        self.assertFalse(decoded._has_error())
        self.assertEqual(decoded.get_int32("x"), 41)
        self.assertEqual(decoded.get_int32("y"), 42)
        self.assertEqual(decoded.allocator(), alloc)

        stats = alloc.stats()
        self.assertIsNotNone(stats)
        self.assertGreater(stats.bytes_in_use, 0)


class AllocPurposeTest(unittest.TestCase):
    def test_ordinals_match_the_c_enum(self):
        self.assertEqual(int(llvm.AllocPurpose.UNKNOWN), 0)
        self.assertEqual(int(llvm.AllocPurpose.ROOT), 1)
        self.assertEqual(int(llvm.AllocPurpose.NESTED_REF), 2)
        self.assertEqual(int(llvm.AllocPurpose.ARRAY_ELEMENT), 3)
        self.assertEqual(int(llvm.AllocPurpose.REF_TARGET), 4)
        self.assertEqual(int(llvm.AllocPurpose.DECODED), 5)
        self.assertEqual(int(llvm.AllocPurpose.VIEW_SNAPSHOT), 6)


class AllocHandleTest(unittest.TestCase):
    def test_handle_hands_back_usable_memory(self):
        alloc = llvm.Allocator.block(64 * 1024, 1)
        handle = alloc.allocate(200, 64)
        self.assertIsNotNone(handle)
        self.assertNotEqual(handle.ptr, 0)
        self.assertEqual(handle.ptr % 64, 0)
        # Rounded up to the alignment, so never less than what was asked for.
        self.assertGreaterEqual(handle.size, 200)
        self.assertEqual(handle.align, 64)
        self.assertEqual(handle.use_count, 1)

        # Writing through the borrowed pointer and reading it back is what
        # proves the buffer is real and at least `size` bytes wide.
        buf = ffi.buffer(ffi.cast("char *", handle.ptr), handle.size)
        buf[0:5] = b"abcde"
        buf[handle.size - 1:handle.size] = b"z"
        self.assertEqual(bytes(buf[0:5]), b"abcde")
        self.assertEqual(bytes(buf[handle.size - 1:handle.size]), b"z")

    def test_handle_reports_what_a_c_allocator_was_asked_for(self):
        # A custom allocator is terminal: the shim binds the request's own
        # size and align, with no rounding of its own on the way through.
        rec = _Recorder()
        alloc = llvm.Allocator.custom(rec.allocate, rec.deallocate,
                                      destroy=rec.destroy, name="py-handle-req")
        first = alloc.allocate(64, 64)
        self.assertEqual(len(rec.requests), 1)
        self.assertEqual(rec.requests[0].purpose, llvm.AllocPurpose.UNKNOWN)
        self.assertEqual(rec.requests[0].type_name, "")
        self.assertEqual(rec.requests[0].colocate_with, 0)

        leaf = _leaf_type()
        second = alloc.allocate(96, 32, t=leaf, colocate_with=first.ptr,
                                purpose=llvm.AllocPurpose.NESTED_REF)
        self.assertEqual(len(rec.requests), 2)
        nested = rec.requests[1]
        self.assertEqual(nested.size, 96)
        self.assertEqual(nested.align, 32)
        self.assertEqual(nested.type_name, "py_alloc_leaf")
        self.assertEqual(nested.colocate_with, first.ptr)
        self.assertEqual(nested.purpose, llvm.AllocPurpose.NESTED_REF)

        self.assertEqual(second.size, 96)
        self.assertEqual(second.align, 32)
        self.assertEqual(second.ptr % 32, 0)

    def test_last_copy_returns_the_memory(self):
        rec = _Recorder()
        alloc = llvm.Allocator.custom(rec.allocate, rec.deallocate,
                                      destroy=rec.destroy,
                                      name="py-handle-share")
        first = alloc.allocate(128, 128)
        self.assertEqual(len(rec.requests), 1)
        self.assertEqual(first.use_count, 1)

        second = first.retain()
        self.assertEqual(second.ptr, first.ptr)
        self.assertEqual(first.use_count, 2)
        self.assertEqual(second.use_count, 2)
        # A retain names the same buffer; it is not a second allocation.
        self.assertEqual(len(rec.requests), 1)

        second.release()
        self.assertEqual(first.use_count, 1)
        self.assertEqual(rec.frees, 0)
        # Releasing the same wrapper again is a no-op, not a second free.
        second.release()
        self.assertEqual(first.use_count, 1)
        self.assertEqual(rec.frees, 0)

        # Only the last handle standing hands the buffer back.
        first.release()
        self.assertEqual(rec.frees, 1)
        self.assertEqual(rec.blocks, {})

    def test_dropped_wrapper_releases_its_reference(self):
        rec = _Recorder()
        alloc = llvm.Allocator.custom(rec.allocate, rec.deallocate,
                                      destroy=rec.destroy, name="py-handle-gc")
        handle = alloc.allocate(64, 64)
        extra = handle.retain()
        self.assertEqual(handle.use_count, 2)

        # No explicit release: __del__ is the safety net for a handle that
        # escapes its `with` block.
        del extra
        gc.collect()
        self.assertEqual(handle.use_count, 1)
        self.assertEqual(rec.frees, 0)

        del handle
        gc.collect()
        self.assertEqual(rec.frees, 1)

    def test_with_block_releases_on_exit(self):
        rec = _Recorder()
        alloc = llvm.Allocator.custom(rec.allocate, rec.deallocate,
                                      destroy=rec.destroy,
                                      name="py-handle-with")
        with alloc.allocate(64, 64) as handle:
            self.assertEqual(handle.use_count, 1)
            self.assertEqual(rec.frees, 0)
        self.assertEqual(rec.frees, 1)
        # The wrapper is spent, so reading through it is a contract violation
        # rather than a read of freed memory.
        with self.assertRaises(AssertionError):
            handle.ptr

    def test_handle_keeps_its_allocator_alive(self):
        rec = _Recorder()
        alloc = llvm.Allocator.custom(rec.allocate, rec.deallocate,
                                      destroy=rec.destroy,
                                      name="py-handle-outlives")
        handle = alloc.allocate(256, 64)
        address = handle.ptr

        # The Allocator wrapper goes; the buffer must not, and the Python
        # callbacks behind the allocator have to stay reachable.
        del alloc
        gc.collect()
        self.assertEqual(rec.destroys, 0)
        self.assertEqual(rec.frees, 0)
        self.assertEqual(handle.ptr, address)

        buf = ffi.buffer(ffi.cast("char *", handle.ptr), handle.size)
        buf[0:4] = b"live"
        self.assertEqual(bytes(buf[0:4]), b"live")
        del buf

        # Dropping the last handle takes the allocator with it -- once.
        handle.release()
        self.assertEqual(rec.frees, 1)
        self.assertEqual(rec.blocks, {})
        self.assertEqual(rec.destroys, 1)


class AllocateFailureTest(unittest.TestCase):
    def test_failed_allocation_yields_no_handle(self):
        calls = []

        def refuse(request):
            calls.append(request)
            return 0

        alloc = llvm.Allocator.custom(refuse, lambda p, s, a: None,
                                      name="py-handle-refuse")
        # Not a handle wrapping null: there is nothing to release.
        self.assertIsNone(alloc.allocate(64, 64))
        self.assertEqual(len(calls), 1)

    def test_allocating_from_an_errored_allocator_trips_the_contract(self):
        alloc = llvm.Allocator.null("no allocator here")
        with self.assertRaises(AssertionError):
            alloc.allocate(64, 64)

    def test_c_layer_returns_no_handle_for_an_errored_allocator(self):
        # Same call with the contract check bypassed: the C layer never
        # crashes, it hands back a null handle.
        alloc = llvm.Allocator.null("no allocator here")
        req = ffi.new("LbAllocRequest *")
        req.size = 64
        req.align = 64
        self.assertEqual(lib.lb_allocator_allocate(alloc._h, req), ffi.NULL)

    def test_allocate_rejects_a_zero_size_or_a_ragged_alignment(self):
        alloc = llvm.Allocator.block(64 * 1024, 1)
        with self.assertRaises(AssertionError):
            alloc.allocate(0, 64)
        with self.assertRaises(AssertionError):
            alloc.allocate(64, 24)
        with self.assertRaises(AssertionError):
            alloc.allocate(64, 0)


if __name__ == "__main__":
    unittest.main()
