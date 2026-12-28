"""A64 outline encoding, X30 liveness, and placement through the shared outliner."""

from __future__ import annotations

import pytest

from binary.raw import RawBinary, Region
from ir import Address, FreeSpace, Function, InstructionType
from isa import create_isa
from optimizers import outliner
from test.aarch64_toolchain import build, section
from test.isa.test_aarch64 import BASE, Image
from uplifter import Uplifter


BODY = """
    add x0,x0,#3
    eor x0,x0,#15
    lsl x0,x0,#2
    sub x0,x0,#7
    add x0,x0,#13
    lsr x0,x0,#1
    eor x0,x0,#3
    add x0,x0,#1
"""


@pytest.mark.parametrize("reachable", [True, False])
@pytest.mark.usefixtures("call_outlining")
def test_a64_outline_emits_calls_that_reach_a_shared_ret(tmp_path, reachable):
    site = section(build(tmp_path, f"stp x29,x30,[sp,#-16]!\n{BODY}\nldp x29,x30,[sp],#16\nret", "site"))
    content = bytes(0x80) + site * 3
    path = tmp_path / "image"
    path.write_bytes(content)
    image = RawBinary(path, [Region(BASE, 0, len(content), 5)])
    uplifter = Uplifter("aarch64", image)
    starts = [BASE + 0x80 + index * len(site) for index in range(3)]
    for index, start in enumerate(starts):
        uplifter.uplift_function(Function(f"site_{index}", start - BASE, start, len(site)))
    address = BASE if reachable else BASE + (1 << 28)
    result = outliner.run_optimizer(image, uplifter, uplifter.isa, [FreeSpace(Address.absolute(address), 0x80)])
    if not reachable:
        assert not result.selected_matches
        assert image.image_bytes() == content
        return
    shared, = result.extracted_instructions
    destination = shared.start_location.value
    assert image.read(destination, 36) == section(build(tmp_path, BODY + "\nret", "shared"))
    for start in starts:
        flow = uplifter.isa.decode_flows(image, start + 4)
        assert flow.type is InstructionType.CALL
        assert flow.length == 4
        assert flow.flows_to == (Address.absolute(destination), Address.absolute(start + 8))
        assert image.read(start + 8, 8) == site[-8:]
        assert uplifter.function_map[Address.absolute(start)].length == len(site)


@pytest.mark.parametrize(("suffix", "accepted"), [
    ("ret", False),
    ("ldp x29,x30,[sp],#16\nret", True),
    ("mov x30,x15\nret", True),
    ("bl .+0x10000\nldp x29,x30,[sp],#16\nret", True),
    ("bl .+4\nmov x0,x30\nldp x29,x30,[sp],#16\nret", False),
    ("bl .+8\nnop\nldp x29,x30,[sp],#16\nret", False),
    ("blr x30\nldp x29,x30,[sp],#16\nret", False),
    ("cbz x0,1f\nldp x29,x30,[sp],#16\nret\n1: ret", False),
    ("cbz x0,1f\nldp x29,x30,[sp],#16\nret\n1: mov x30,x16\nret", True),
    ("ldxr x1,[x4]\nstxr w2,x1,[x4]\nldp x29,x30,[sp],#16\nret", False),
    ("adr x2,.+4\nldp x29,x30,[sp],#16\nret", False),
    ("adr x2,.+11\nldp x29,x30,[sp],#16\nret", False),
    ("adr x2,.+12\nldp x29,x30,[sp],#16\nret", True),
    ("adr x2,.+128\nmov x0,x30\nldp x29,x30,[sp],#16\nret", False),
    ("adrp x2,#0\nldp x29,x30,[sp],#16\nret", False),
    ("ldr w2,.+4\nldp x29,x30,[sp],#16\nret", False),
    ("movz x2,#8\nmovk x2,#0x40,lsl #16\nldp x29,x30,[sp],#16\nret", False),
    ("b .+0x10000", False),
])
def test_a64_outline_requires_x30_dead_on_every_path(tmp_path, suffix, accepted):
    raw = section(build(tmp_path, f"stp x29,x30,[sp,#-16]!\n{BODY}\n{suffix}", "site"))
    uplifter = Uplifter("aarch64", Image(raw))
    function = Function("site", 0, BASE, len(raw))
    uplifter.uplift_function(function, require_terminator=True)
    block = function.basic_blocks[0]
    assert uplifter.isa.can_outline_region(function, block, block.instructions, 1, 8) is accepted
    ends = uplifter.isa.contiguous_outline_ends(block)
    assert [item.address in ends for item in block.instructions[1:9]] == [accepted] * 8


@pytest.mark.parametrize("source", [
    "mov x0,x30", "mov x30,x0", "add sp,sp,#16", "adr x0,.+4", "ldr x0,[sp]",
    "ldxr x1,[x2]", "fadd d0,d0,d1", "paciasp", "bti c", "dmb ish", "brk #0",
])
def test_a64_outline_rejects_unsafe_instructions(tmp_path, source):
    isa = create_isa("aarch64")
    instruction = isa.disassemble(Image(section(build(tmp_path, source, "unsafe"))), BASE)
    assert not isa.is_call_outlinable(instruction)
    assert isa.is_outlinable(instruction) == (source == "ldr x0,[sp]")
    assert not isa.can_reorder_across(instruction)


def test_a64_outline_call_limits_match_assembler(tmp_path):
    isa = create_isa("aarch64")
    source = 0x10000000
    placeholder = isa.make_call_instruction()
    assert isa.can_encode(placeholder, source)
    call = isa.relocate_instruction(placeholder, source)
    assert call.type is InstructionType.OUTLINE_RESULT_CALL
    assert call.length == isa.call_instruction_length() == isa.ret_instruction_length() == 4
    lower, upper = isa.outline_call_target_bounds(source, source)
    for target in (lower, upper):
        patched = isa.set_instruction_target(call, Address.absolute(target))
        expected = section(build(tmp_path, f"bl .{target - source:+d}", "limit"))
        assert patched.original_data == expected
        assert patched.type is InstructionType.OUTLINE_RESULT_CALL
        assert patched.flows_to == [Address.absolute(target), Address.absolute(source + 4)]
        assert not isa.can_encode(patched, source + (4 if target == lower else -4))
    for target in (lower - 4, upper + 4, upper - 2):
        with pytest.raises(ValueError, match="displacement|4-byte aligned"):
            isa.set_instruction_target(call, Address.absolute(target))
