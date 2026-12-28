"""Check the decisions of the kernels before the CPU resolves deferred work."""

from __future__ import annotations

from array import array

import pytest

import gpu
from isa import create_isa
from isa.riscv.cuda_states import state_tables
from isa.x86_64.isa import _STACK_UNKNOWN_RBP, _StackFlags as F, _StackOp as Op


def test_required_scan_counts_only_work_in_this_compaction(gpu_backend: str) -> None:
    device = gpu.Device(None, b"\0" * 16, [gpu.Segment(0, 0, 16, 16)])
    with gpu.use_backend(gpu_backend, required=True):
        assert device.scan_pointers(0, 1, {0}) == [(0, 0)]
        with pytest.raises(gpu.BackendError, match="did not run"):
            with gpu.require_backend(gpu_backend):
                assert device.scan_pointers(0, 4, {-1, 1 << 64}) == []
                assert device.scan_a64_flow_candidates(1, 3, {4}) == []
                assert device.scan_thumb_flow_candidates(1, 1, {2}) == []
                assert device.decode_thumb(0, 0) == device.decode_a64(0, 0) == b""
        with gpu.require_backend(gpu_backend):
            # The first aligned parcel is in the batch, even with no matches.
            assert device.scan_thumb_flow_candidates(1, 2, {2}) == []


def test_closed_image_cannot_report_a_successful_scan(gpu_backend: str) -> None:
    device = gpu.Device(None, b"\0" * 8, [gpu.Segment(0, 0, 8, 8)])
    assert device.check_addresses(0, 1) == b"\x08"
    device.close()
    with pytest.raises(gpu.BackendError):
        device.check_addresses(0, 1)
    with pytest.raises(gpu.BackendError):
        with gpu.require_backend(gpu_backend):
            device.scan_pointers(0, 1, {0})


def test_closed_matcher_rejects_more_anchors(gpu_backend: str) -> None:
    matcher = gpu.OutlineMatcher(array("I", [2, 3, 4]), 1, 1)
    assert list(matcher.intersections(array("I", [0]), 1)) == [(0, 0, 1)]
    matcher.close()
    with pytest.raises(gpu.BackendError):
        list(matcher.intersections(array("I", [0]), 1))


def test_vulkan_runtime_teardown(gpu_backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if gpu_backend != "vulkan":
        pytest.skip("Vulkan owns the compute queue and pipeline lifetime")
    from gpu.vulkan import runtime

    # Isolate the temporary runtimes from any session-scoped ISA fixtures.
    monkeypatch.setattr(runtime, "_runtime", None)
    segments = [gpu.Segment(0, 0, 8, 8)]
    try:
        device = gpu.Device(None, bytes(8), segments)
        assert device.check_addresses(0, 1) == b"\x08"
        driver = runtime.library()
        driver.close()
        with pytest.raises(gpu.BackendError, match="runtime is closed"):
            device.check_addresses(0, 1)
        assert runtime.library() is not driver
        assert gpu.Device(None, bytes(8), segments).check_addresses(0, 1) == b"\x08"
    finally:
        runtime._shutdown()


def test_reference_scan_rejects_unsupported_width(gpu_backend: str) -> None:
    device = gpu.Device(None, b"\0" * 8, [gpu.Segment(0, 0, 8, 8)])
    assert device.scan_pointers(0, 1, {0}, pointer_size=4) == [(0, 0)]
    with pytest.raises(gpu.BackendError):
        device.scan_pointers(0, 1, {0}, pointer_size=2)


def test_state_parcels_require_alignment(gpu_backend: str) -> None:
    isa = create_isa("riscv64")
    tables, recipes = state_tables(isa.spec)
    device = gpu.Device(tables.blob, b"\x01\0" * 4, [gpu.Segment(0, 0, 8, 8)])
    assert len(device.riscv_states(0, 2, tables.root, isa.context, recipes, isa.xlen)) == 4
    with pytest.raises(gpu.BackendError):
        device.riscv_states(1, 2, tables.root, isa.context, recipes, isa.xlen)


def test_vulkan_range_limits(gpu_backend: str) -> None:
    if gpu_backend != "vulkan":
        pytest.skip("Vulkan range decoders")
    device = gpu.Device(None, bytes(8), [gpu.Segment(0, 0, 8, 8)])
    with pytest.raises(gpu.BackendError, match="did not run"):
        with gpu.require_backend("vulkan"):
            assert device.decode_a32(0, 0) == device.decode_riscv(0, 0, 4) == b""
            assert device.scan_a32_flow_candidates(1, 3, {4}) == []
    with pytest.raises(gpu.BackendError, match="word-aligned"):
        device.decode_a32(2, 1)
    with pytest.raises(gpu.BackendError, match="even start"):
        device.decode_riscv(1, 1, 4)
    with pytest.raises(gpu.BackendError, match="pointer"):
        device.decode_riscv(0, 1, 2)


def test_intersection_profit_and_mask_width(gpu_backend: str) -> None:
    # The anchor has 64 encodings, the second signature has an extra one.
    anchor = [(i << 8) + 1 for i in range(1, 65)]
    rows = array("I", [4, 68, 133, 135, *anchor, 1, *anchor, anchor[0], anchor[63]])
    hits = gpu.outline_intersections(rows, 3, array("I", [0]), 2)
    mask = (1 << 64) - 1
    assert sorted(hits) == [(0, 0, mask), (0, 1, mask)]
    hits = gpu.outline_intersections(rows, 3, array("I", [0]), 1)
    assert sorted(hits) == [(0, 0, mask), (0, 1, mask), (0, 2, (1 << 63) | 1)]


def test_link_reads_kills_and_iteration_limit(gpu_backend: str) -> None:
    # Block 0 sees a read through its left successor. Block 1 sees an
    # explicit kill on the left and a read on the right. The kill's exit
    # is live, while its predecessor cannot see past the kill.
    rows = array("i", [
        0, 0, 1, -1,  0, 0, 2, 3,  2, 0, 3, -1,  1, 0, -1, -1,  0, 0, 2, -1,
    ])
    offsets = array("i", [0, 5])
    expected = bytearray([1, 1, 1, 0, 0])
    for count in (63, 64):
        for i in range(count - 1):
            rows.extend((0, 0, i + 1, -1))
        rows.extend((0, 1, -1, -1))
        offsets.append(offsets[-1] + count)
        # One final round is needed to prove convergence.
        expected.extend([1 if count == 63 else 2] * count)
    assert gpu.riscv_link_liveness(rows, offsets) == expected


@pytest.mark.parametrize("width", [4, 8])
def test_stack_slot_paths_and_walk_limits(gpu_backend: str, width: int) -> None:
    rows = array("i")
    orders = array("i")
    sites = array("i")
    expected = {}

    def row(op=Op.KEEP, amount=0, base=0, disp=0, size=0, flags=0, left=-1, right=-1):
        return op, amount, base, disp, size, flags, left, right

    def case(name, verdict, *body, rsp=0, rbp=_STACK_UNKNOWN_RBP, order=()):
        # Instruction 0 is the outlined window. Supply an explicit terminal
        # row even after operations that should end the walk early.
        sites.extend((len(rows) // 8, 0, len(body) + 2, 0, 1, len(orders) if order else -1, rsp, rbp))
        orders.extend(order)
        for instruction in (row(), *body, row(flags=F.RETURN)):
            rows.extend(instruction)
        expected[name] = verdict

    def access(flags, disp=-width, size=width, base=1):
        return row(base=base, disp=disp, size=size, flags=flags)

    def branch(left, right=-1):
        return row(flags=F.HAS_SUCCESSORS, left=left, right=right)

    read = access(F.READS)
    write = access(F.WRITES)
    lower = row(Op.ADJUST, -width)
    ret = row(flags=F.RETURN)
    call = row(flags=F.CALL)
    case("adjacent", True, access(F.READS, -2 * width), access(F.READS, 0))
    case("one byte overlap", False, access(F.READS, -2 * width + 1))
    case("unknown access", False, access(0))
    case("read-modify-write", False, access(F.READS | F.WRITES))
    case("covering write", True, write, read)
    case("partial low write", False, access(F.WRITES, size=width - 1), read)
    case("partial high write", False, access(F.WRITES, -width + 1), read)
    case("reordered read first", False, write, read, order=(0, 2, 1, 3))
    case("unknown alias", False, row(flags=F.UNTRACKED))
    case("multiple accesses", None, row(flags=F.DEFER))
    case("unknown operation", False, row(Op.UNKNOWN))
    case("far return", False, row(flags=F.RETURN | F.FAR_RETURN))
    case("return pops slot", False, lower, ret)
    case("same depth call", True, call, read)
    case("changed depth call", False, lower, call)
    case("push kills", True, row(Op.PUSH, -width), read)
    case("pop reads", False, lower, row(Op.POP, width))
    case("pop frame reads", False, lower, row(Op.POP_FRAME, width))
    case("leave unknown", False, row(Op.LEAVE, width))
    case("leave reads", False, row(Op.LEAVE, width), rbp=-width)
    case("restore unknown", False, row(Op.RESTORE_STACK))
    case("known frame", True, row(Op.SET_FRAME), lower, row(Op.RESTORE_STACK), call)
    case("unknown base", False, access(F.READS, 0, base=2))
    case("frame cleared", False, row(Op.CLEAR_FRAME), access(F.READS, 0, base=2), rbp=0)
    case("frame points to slot", False, access(F.READS, 0, base=2), rbp=-width)
    case("access ends above INT32_MAX", False, access(F.READS, -1), rsp=2**31 - 2)
    case("slot starts below INT32_MIN", False, read, rsp=-(2**31) + 1)
    case("back edge", True, branch(0))
    case("changed depth back edge", False, lower, branch(0))
    case("unresolved edge", False, branch(-1))
    case("read on second path", False, branch(2, 3), write, read)
    case("same state cycle", True, branch(1))
    case("changing state cycle", None, row(Op.ADJUST, 1), branch(1))
    case("step limit", True, *([row()] * 255))
    case("over step limit", None, *([row()] * 256))
    for count in (15, 16):
        case(f"pending {count}", True if count == 15 else None,
             *(branch(i + 2, count + 1) for i in range(count)))

    actual = gpu.outline_stack_slots(rows, orders, sites, pointer_size=width)
    assert dict(zip(expected, actual, strict=True)) == expected
