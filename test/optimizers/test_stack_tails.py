"""Verify stack accesses execute with the original SP and link on every path."""

from __future__ import annotations

import pytest

from binary.raw import RawBinary, Region
from ir import Address, FreeSpace, Function, InstructionType
from isa import create_isa
from optimizers import outliner
from test.aarch64_toolchain import build, section
from test.e2e.outline_corpus import target_for
from test.isa.test_cortex_m3 import assemble as thumb
from test.powerpc_toolchain import assemble as powerpc
from uplifter import Uplifter


TARGETS = ("armv7a", "aarch64", "cortex_m3", "ppc32", "ppc64", "ppc64le")


def _require_separate_tail(monkeypatch, isa, start, end):
    """Model sites unable to reach each other but within reach of the spare range."""
    patch = isa.set_instruction_target

    def checked(item, target):
        if item.type is InstructionType.BRANCH and start <= target.value < end:
            raise ValueError("site outside branch range")
        return patch(item, target)

    monkeypatch.setattr(isa, "set_instruction_target", checked)


def _run_thumb_tail(data: bytes, base: int, start: int) -> tuple[int, int, int, int]:
    import unicorn
    from unicorn import arm_const as arm

    cpu = unicorn.Uc(unicorn.UC_ARCH_ARM, unicorn.UC_MODE_THUMB | unicorn.UC_MODE_MCLASS)
    cpu.mem_map(base, 4096)
    cpu.mem_write(base, data)
    stack, stop = base + 2048, base + 1024
    cpu.reg_write(arm.UC_ARM_REG_SP, stack)
    cpu.reg_write(arm.UC_ARM_REG_LR, stop | 1)
    cpu.emu_start(start | 1, stop, count=32)
    assert cpu.reg_read(arm.UC_ARM_REG_PC) == stop
    return (
        cpu.reg_read(arm.UC_ARM_REG_R0), int.from_bytes(cpu.mem_read(stack, 4), "little"),
        cpu.reg_read(arm.UC_ARM_REG_SP), cpu.reg_read(arm.UC_ARM_REG_LR),
    )


@pytest.mark.parametrize("adds,first,expected", [
    pytest.param(["123", "123", "4"], None, {(0, 1): 8}, id="divergent"),
    pytest.param(["123", "123", "124"], None, {(0, 1): 8}, id="equal-length"),
    pytest.param(["123", "", "123"], None, {(0, 2): 8}, id="shorter"),
    pytest.param(["5123", "78423"] * 2, None, {(0, 2): 12, (1, 3): 16}, id="siblings"),
    # The 24-byte root beats its 20-byte child, but loses to the two grandchildren.
    pytest.param(["5123", "78423"] * 2 + ["13", "43", "53", "63"], None,
                 {(0, 2): 12, (1, 3): 16}, id="grandchildren"),
    pytest.param(["123", "423"] * 2, None, {(0, 1, 2, 3): 20}, id="parent"),
    pytest.param(["1123", "423"] * 2, None, {(0, 1, 2, 3): 20}, id="tie"),
    pytest.param(["123"] * 3, 1, {(0, 1, 2): 12}, id="at-limit"),
    pytest.param(["123"] * 3, 2, {(0, 1): 8}, id="past-limit"),
])
def test_thumb_tail_subgroups(tmp_path, monkeypatch, adds, first, expected):
    # ADD.W r0, r0, #imm followed by STR r0, [sp] and BX lr.
    sites = [
        b"".join(bytes((0, 0xf1, int(i), 0)) for i in values) + bytes.fromhex("0090 7047")
        for values in adds
    ]
    original = bytes(128) + b"".join(sites)
    base = 0x400000
    path = tmp_path / "image"
    path.write_bytes(original)
    image = RawBinary(path, [Region(base, 0, len(original), 5)])
    up = Uplifter("cortex_m3", image)
    starts = []
    pc = base + 128
    for i, data in enumerate(sites):
        starts.append(pc)
        up.uplift_function(Function(str(i), -1, pc, len(data)), require_terminator=True)
        pc += len(data)
    _require_separate_tail(monkeypatch, up.isa, starts[0], pc)
    if first is not None:
        # Identical bytes can have different ISA-approved start positions.
        outline_tail = up.isa.outline_tail
        monkeypatch.setattr(up.isa, "outline_tail", lambda block: (
            (first, 3) if block.start_location.value == starts[-1] else outline_tail(block)
        ))
    space = [FreeSpace(Address.absolute(base), 128)]
    result = outliner.run_optimizer(image, up, up.isa, space)
    assert all(m.is_tail for m in result.selected_matches)
    assert {
        tuple(int(b.containing_function.name) for b in m.blocks): m.estimated_savings
        for m in result.selected_matches
    } == expected
    assert sum(s.size for s in space) - 128 == sum(expected.values())
    for i, start in enumerate(starts):
        if not any(i in group for group in expected):
            assert image.read(start, len(sites[i])) == sites[i]
        before = _run_thumb_tail(original, base, start)
        assert before[:2] == (sum(map(int, adds[i])),) * 2
        assert _run_thumb_tail(image.image_bytes(), base, start) == before


def _assemble(tmp_path, name, text):
    text = text.replace("; ", "\n")
    if name == "aarch64":
        return section(build(tmp_path, text, "site", "-c"))
    if name == "armv7a":
        return thumb(tmp_path, ".arm\n" + text, "cortex-a9")
    if name == "cortex_m3":
        return thumb(tmp_path, text)
    return powerpc(tmp_path, name, text)


@pytest.mark.parametrize("name,allowed,rejected", [
    ("armv7a", "str r8,[sp,#4092]; ldr r0,[sp]", "str lr,[sp]; ldr r1,[sp],#4; ldr r0,[r2]"),
    ("aarch64", "str x1,[sp,#32760]; ldr w0,[sp]", "ldr x30,[sp]; str x1,[sp,#8]!; ldr w1,[x0]"),
    ("cortex_m3", "str.w r8,[sp,#4092]; ldr r0,[sp]", "str.w lr,[sp]; ldr.w r1,[sp],#4; ldr r0,[r2]"),
    ("ppc32", "stw 3,32764(1); lwz 4,0(1)", "stwu 3,4(1); lwz 2,0(1); lwz 4,0(3)"),
    ("ppc64", "std 4,0(1); ld 5,8(1)", "ldu 4,8(1); ld 13,16(1); ldx 3,1,4"),
    ("ppc64le", "std 3,16(1); ld 6,0(1)", "stdu 3,16(1); ld 1,0(1); std 3,0(4)"),
])
def test_stack_operands_are_tail_only(tmp_path, name, allowed, rejected):
    data = _assemble(tmp_path, name, allowed + "; " + rejected)
    path = tmp_path / "image"
    path.write_bytes(data)
    image = RawBinary(path, [Region(0, 0, len(data), 5)])
    isa = create_isa(name)
    pc = 0
    for expected in (True, True, False, False, False):
        item = isa.disassemble(image, pc)
        assert isa.is_outlinable(item) is expected
        assert not isa.is_call_outlinable(item) and not isa.can_reorder_across(item)
        pc += item.length
    assert pc == len(data)


def test_larger_arithmetic_subset_beats_short_stack_tail(tmp_path):
    name = "ppc64le"
    t = target_for(name)
    ops = [t.add.format(i) for i in range(5, 14)]
    sites = [
        _assemble(tmp_path, name, "\n".join([
            t.save, *ops, t.add.format(i), t.stack, t.xor.format(3), t.restore, t.ret,
        ]))
        for i in range(1, 4)
    ]
    base = 0x400000
    path = tmp_path / "image"
    path.write_bytes(bytes(128) + b"".join(sites))
    image = RawBinary(path, [Region(base, 0, path.stat().st_size, 5)])
    up = Uplifter(name, image)
    for i, data in enumerate(sites):
        up.uplift_function(Function(str(i), -1, base + 128 + i * len(data), len(data)))
    result = outliner.run_optimizer(image, up, up.isa, [FreeSpace(Address.absolute(base), 128)])
    tail, = [m for m in result.matches if m.is_tail]
    match, = result.selected_matches
    assert tail.estimated_savings == 48
    assert match.is_subset and match.estimated_savings == 56


@pytest.mark.parametrize("name", TARGETS)
@pytest.mark.parametrize("case", ["shared", "offset", "live", "unreachable", "encoding"])
def test_stack_tail(tmp_path, name, case, monkeypatch):
    t = target_for(name)
    base = 0x400000
    prefix = _assemble(tmp_path, name, t.save)
    sites = []
    for index in range(3):
        access = t.stack
        if case == "offset":
            offset = {"aarch64": 16, "cortex_m3": 8, "armv7a": 8}.get(name, 24)
            access = access.replace(str(offset), str(offset + 4 * index))
        after = t.live[1] if case == "live" else ""
        body = [t.add.format(index + 1), t.add.format(7), access, t.add.format(7), after, t.restore, t.ret]
        sites.append(prefix + _assemble(tmp_path, name, "\n".join(body)))
    assert len(set(map(len, sites))) == 1
    original = bytes(128) + b"".join(sites)
    path = tmp_path / "image"
    path.write_bytes(original)
    image = RawBinary(path, [Region(base, 0, len(original), 5)])
    up = Uplifter(name, image)
    isa = up.isa
    starts = [base + 128 + i * len(sites[0]) for i in range(3)]
    for start, data in zip(starts, sites, strict=True):
        fn = Function(str(start), -1, start, len(data))
        up.uplift_function(fn, require_terminator=True)
        block, = fn.basic_blocks
        items = block.instructions
        pos = next(i for i, item in enumerate(items) if item.address == start + len(prefix)) + 1
        assert not isa.can_outline_region(fn, block, items, pos, 4)
        assert all(not isa.can_reorder_across(i) for i in items[pos + 1:pos + 3])
    _require_separate_tail(monkeypatch, isa, starts[0], base + len(original))
    if case == "encoding":
        can_encode = isa.can_encode
        load = items[pos + 2].original_data
        monkeypatch.setattr(isa, "can_encode", lambda i, addr: (
            not (i.original_data == load and addr != i.address) and can_encode(i, addr)
        ))
    space = [FreeSpace(Address.absolute(0x40000000 if case == "unreachable" else base), 128)]
    result = outliner.run_optimizer(image, up, isa, space)
    if case in ("live", "offset") and result.selected_matches:
        # A shorter ending can still be shared after the differing access or live use.
        match, = result.selected_matches
        shared, = result.extracted_instructions
        size = sum(i.length for i in shared.instructions)
        assert size <= starts[-1] + len(sites[-1]) - items[pos + (4 if case == "live" else 2)].address
        for start, data in zip(starts, sites, strict=True):
            assert image.read(start, len(data) - size) == data[:-size]
            assert image.read(shared.start_location.value, size) == data[-size:]
        return
    if case != "shared":
        assert not result.selected_matches
        assert image.image_bytes() == original
        return
    match, = result.selected_matches
    shared, = result.extracted_instructions
    offset = items[pos].address - starts[-1]
    tail = sites[0][offset:]
    assert image.read(shared.start_location.value, len(tail)) == tail
    assert all(isa.is_outlinable(i) for i in shared.instructions[:-1])
    assert match.estimated_savings == sum(s.size for s in space) - 128 == 2 * len(tail) - 12
    for start, data in zip(starts, sites, strict=True):
        assert image.read(start, offset) == data[:offset]
        branch = isa.disassemble(image, start + offset)
        assert branch.type is InstructionType.BRANCH and branch.flows_to == [shared.start_location]
        assert {s.name.lower() for s in branch.modifies}.isdisjoint({"lr", "x30", "sp", "r1"})
        assert Address.absolute(start + offset) in shared.instructions[0].flows_from
