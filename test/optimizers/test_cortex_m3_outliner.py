"""Thumb outline placement and LR safety through the shared outliner."""

from __future__ import annotations

import pytest

from ir import Address, FreeSpace, Function, InstructionType
from isa import create_isa
from optimizers import outliner
from test.isa.test_cortex_m3 import Image, assemble
from uplifter import Uplifter


BODY = """
    adds r0,#3
    lsls r0,r0,#1
    subs r0,#7
    movs r1,#9
    eors r0,r1
    adds r0,#13
    lsrs r0,r0,#1
    adds r0,#1
"""


class WritableImage(Image):
    def write(self, address: int, data: bytes) -> None:
        offset = address - self.base
        assert 0 <= offset <= len(self.data) - len(data)
        self.data[offset:offset + len(data)] = data


@pytest.mark.parametrize("reachable", [True, False])
@pytest.mark.usefixtures("call_outlining")
def test_thumb_shared_outline_has_fixed_calls_and_returns(tmp_path, reachable):
    site = assemble(tmp_path, f"push {{r4,lr}}\n{BODY}\npop {{r4,pc}}")
    image = WritableImage(bytearray(0x80) + bytearray(site * 3), 0x08000000)
    uplifter = Uplifter("cortex_m3", image)
    starts = [image.base + 0x80 + index * len(site) for index in range(3)]
    for index, address in enumerate(starts):
        function = Function(f"site_{index}", address - image.base, address, len(site))
        uplifter.uplift_function(function, require_terminator=True)
    before = bytes(image.data)
    space = [FreeSpace(Address.absolute(image.base if reachable else 0x0a000000), 0x80)]
    result = outliner.run_optimizer(image, uplifter, uplifter.isa, space)
    if not reachable:
        assert not result.selected_matches
        assert bytes(image.data) == before
        return
    shared, = result.extracted_instructions
    address = shared.start_location.value
    assert image.read(address, 18) == assemble(tmp_path, BODY + "\nbx lr")
    assert result.selected_matches
    for start in starts:
        flow = uplifter.isa.decode_flows(image, start + 2)
        assert flow.type is InstructionType.CALL
        assert flow.length == 4
        assert flow.flows_to == (Address.absolute(address), Address.absolute(start + 6))
        assert image.read(start + 6, 2) == site[-2:]
    assert all(uplifter.function_map[Address.absolute(start)].length == len(site) for start in starts)


@pytest.mark.parametrize(("source", "base", "accepted"), [
    ("movs r2,#0x81; movt r2,#0x0800", 0x08000080, True),  # Entry stays fixed.
    ("movs r2,#0x83; movt r2,#0x0800", 0x08000080, False),
    ("movs r2,#0x83; movt r2,#0x0801", 0x08000080, True),
    ("movs.w r2,#0x00830083; movt r2,#0x0800", 0x08000080, False),
    ("movs.w r2,#0x00830083", 0x00830080, False),
    ("movs.w r2,#0x00830083", 0x08000080, True),
])
def test_thumb_movs_interior_blocks_outlining(tmp_path, source, base, accepted):
    site = assemble(tmp_path, f"""
        push {{r4,lr}}
        {BODY}
        {source}
        pop {{r4,pc}}
    """)
    image = Image(site, base)
    up = Uplifter("cortex_m3", image)
    function = Function("site", 0, image.base, len(site))
    up.uplift_function(function, require_terminator=True)
    block, = function.basic_blocks
    assert up.isa.can_outline_region(function, block, block.instructions, 1, 8) is accepted
    assert up.isa.tail_context(function) is accepted


@pytest.mark.parametrize(("suffix", "accepted"), [
    ("bx lr", False),
    ("pop {r4,pc}", True),
    ("pop.w {r4,lr}\nbx lr", True),
    ("cmp r0,#0\nbeq 1f\npop {r4,pc}\n1: bx lr", False),
    ("cmp r0,#0\nbeq 1f\npop {r4,pc}\n1: mov lr,r4\nbx lr", True),
    ("cmp r0,#0\nit eq\nmoveq lr,r4\nbx lr", False),
    ("ldrex r2,[r3]\nstrex r1,r2,[r3]\npop {r4,pc}", False),
    ("dmb sy\npop {r4,pc}", False),
    ("adr r2,.+4\npop {r4,pc}", False),
    ("adr.w r2,.+5\npop {r4,pc}", False),
    ("adr.w r2,.+6\npop {r4,pc}", True),
    ("adr.w r2,.+128\nmov r0,lr\npop {r4,pc}", False),
    ("mov r2,pc\npop {r4,pc}", False),
    ("ldr r2,[pc,#0]\npop {r4,pc}", False),
    ("bl .+4\nmov r0,lr\npop {r4,pc}", False),
    ("bl .+6\nnop\npop {r4,pc}", False),
    ("blx lr\npop {r4,pc}", False),
    ("b.w .+4096", False),
])
def test_thumb_outline_proves_lr_dead_on_every_continuation(tmp_path, suffix, accepted):
    image = Image(assemble(tmp_path, f"push {{r4,lr}}\n{BODY}\n{suffix}"))
    uplifter = Uplifter("cortex_m3", image)
    function = Function("site", 0, image.base, len(image.data))
    uplifter.uplift_function(function, require_terminator=True)
    block = function.basic_blocks[0]
    assert uplifter.isa.can_outline_region(function, block, block.instructions, 1, 8) is accepted
    ends = uplifter.isa.contiguous_outline_ends(block)
    assert [item.address in ends for item in block.instructions[1:9]] == [accepted] * 8


@pytest.mark.parametrize("source", [
    "mov r0,lr", "mov lr,r0", "add sp,#4", "adr r2,.+4", "ldr r0,[sp]",
    "udiv r0,r1,r2", "yield", "ldrex r1,[r2]", "bkpt #0",
])
def test_thumb_outline_rejects_moves_with_observable_effects(tmp_path, source):
    image = Image(assemble(tmp_path, source))
    isa = create_isa("cortex_m3")
    instruction = isa.disassemble(image, image.base)
    assert not isa.is_call_outlinable(instruction)
    assert isa.is_outlinable(instruction) == (source in ("add sp,#4", "ldr r0,[sp]"))
    assert not isa.can_reorder_across(instruction)


def test_thumb_outline_call_patches_at_gnu_limits(tmp_path):
    isa = create_isa("cortex_m3")
    source = 0x08000000
    placeholder = isa.make_call_instruction()
    assert isa.can_encode(placeholder, source)
    call = isa.relocate_instruction(placeholder, source)
    assert call.type is InstructionType.OUTLINE_RESULT_CALL
    assert call.length == isa.call_instruction_length() == 4
    # BL T1 adds a signed 25-bit even displacement to PC + 4.
    lower, upper = source + 4 - (1 << 24), source + 4 + (1 << 24) - 2
    assert isa.outline_call_target_bounds(source, source) == (lower, upper)
    for target in (lower, upper):
        patched = isa.set_instruction_target(call, Address.absolute(target))
        assert patched.type is InstructionType.OUTLINE_RESULT_CALL
        assert patched.original_data == assemble(tmp_path, f"bl .{target - source:+d}")
        assert patched.length == call.length
        assert patched.flows_to == [Address.absolute(target), Address.absolute(source + 4)]
        assert not isa.can_encode(patched, source + (2 if target == lower else -2))
    for target in (lower - 2, upper + 2, upper - 1):
        with pytest.raises(ValueError, match="displacement|aligned"):
            isa.set_instruction_target(call, Address.absolute(target))


def test_subset_shorter_prefix_beats_wide_skip(tmp_path):
    # The ADR pins the suffix and prevents the final ADD from joining
    # the full match. Extending the prefix by two bytes widens all three skips.
    body = "\n".join(f"movw r3,#{i}" for i in range(513))
    site = assemble(tmp_path, f"""
        push {{r4,lr}}
        {body}
        adds r0,#1
        adds r0,#2
        adr.w r2,.+128
        adds r1,#7
        pop {{r4,pc}}
    """)
    image = WritableImage(bytearray(4096) + bytearray(site * 3), 0x08000000)
    up = Uplifter("cortex_m3", image)
    starts = [image.base + 4096 + i * len(site) for i in range(3)]
    for i, start in enumerate(starts):
        function = Function(str(i), start - image.base, start, len(site))
        up.uplift_function(function, require_terminator=True)
    space = [FreeSpace(Address.absolute(image.base), 4096)]
    result = outliner.run_optimizer(image, up, up.isa, space)
    match, = result.selected_matches
    assert match.is_subset and match.common_length == 2054 and match.block_count == 3
    assert match.estimated_savings == sum(s.size for s in space) - 4096 == 4088
    for start in starts:
        skip = up.isa.decode_flows(image, start + 6)
        assert skip.length == 2 and skip.flows_to == (Address.absolute(start + 2056),)
        assert image.read(start + 2056, len(site) - 2056) == site[2056:]
