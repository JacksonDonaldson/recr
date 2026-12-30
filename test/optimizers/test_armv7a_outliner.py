"""Check A32 register liveness and exception returns across shared code."""

from __future__ import annotations

from pathlib import Path

import pytest
from unicorn import Uc, UC_ARCH_ARM, UC_MODE_ARM
from unicorn.arm_const import (
    UC_ARM_REG_LR, UC_ARM_REG_PC, UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2, UC_ARM_REG_R3, UC_ARM_REG_SP,
)

from ir import Address, FreeSpace, Function, InstructionType
from optimizers import outliner
from test.isa.test_cortex_m3 import Image, assemble
from test.optimizers.test_cortex_m3_outliner import WritableImage
from uplifter import Uplifter


def _execute(image: WritableImage, start: int) -> int:
    cpu = Uc(UC_ARCH_ARM, UC_MODE_ARM)
    cpu.mem_map(0x1000, 0x4000)
    cpu.mem_write(image.base, bytes(image.data))
    for reg, value in ((UC_ARM_REG_R1, 0), (UC_ARM_REG_R2, 1), (UC_ARM_REG_R3, 4),
                       (UC_ARM_REG_SP, 0x4000), (UC_ARM_REG_LR, 0x2004)):
        cpu.reg_write(reg, value)
    cpu.emu_start(start, 0x2004, count=40)
    assert cpu.reg_read(UC_ARM_REG_PC) == 0x2004
    assert cpu.reg_read(UC_ARM_REG_SP) == 0x4000
    return cpu.reg_read(UC_ARM_REG_R0)


@pytest.mark.parametrize("count", ("r3", "lr"))
def test_a32_outlining_preserves_shift_amount(tmp_path: Path, count: str) -> None:
    """DDI 0406C.c A8.4.2, A8.8.25, A8.8.124. BL would overwrite Rs when it is LR."""
    sites = [assemble(tmp_path, f"""
        .arm
        push {{r4,lr}}
        orr r0,r1,r2,lsl {count}
        add r0,r0,#2
        add r0,r0,#3
        add r0,r0,#4
        add r0,r0,#5
        add r0,r0,#6
        add r0,r0,#{i}
        pop {{r4,pc}}
    """, "cortex-a15") for i in range(7, 10)]
    image = WritableImage(bytearray(0x80) + bytearray(b"".join(sites)), 0x1000)
    up = Uplifter("armv7a", image)
    starts = [image.base + 0x80 + i * len(sites[0]) for i in range(3)]
    for i, address in enumerate(starts):
        fn = Function(f"f{i}", address - image.base, address, len(sites[0]))
        up.uplift_function(fn, require_terminator=True)
    # 1 << (Rs & 255) = 16, followed by 20 and the per-site addend.
    expected = [43, 44, 45]
    assert [_execute(image, start) for start in starts] == expected
    space = [FreeSpace(Address.absolute(image.base), 0x80)]
    result = outliner.run_optimizer(image, up, up.isa, space)
    assert [_execute(image, start) for start in starts] == expected
    shared, = result.extracted_instructions
    # The safe suffix can be shared even when ORR must stay at its site.
    offset = 8 if count == "lr" else 4
    assert image.read(shared.start_location.value, 28 - offset) == sites[0][offset:28]
    for start, original in zip(starts, sites, strict=True):
        assert image.read(start, offset) == original[:offset]
        call = up.isa.decode_flows(image, start + offset)
        assert call.type is InstructionType.CALL
        assert call.flows_to == (shared.start_location, Address.absolute(start + offset + 4))


@pytest.mark.parametrize(("continuation", "safe"), [
    ("orr r0,r1,r2,lsl lr", False),
    ("orr r0,r1,r2,lsl r3", True),
    ("mov lr,r3; orr r0,r1,r2,lsl lr", True),
    ("dmb sy; mov lr,r3; orr r0,r1,r2,lsl lr", False),
    ("movne lr,r3; orr r0,r1,r2,lsl lr", False),
    ("popne {r4,pc}; orr r0,r1,r2,lsl lr", False),
])
def test_a32_continuation_needs_unconditional_lr_overwrite(
    tmp_path: Path, continuation: str, safe: bool,
) -> None:
    raw = assemble(tmp_path, f"""
        .arm
        push {{r4,lr}}
        add r1,r1,#1
        add r2,r2,#1
        {continuation}
        pop {{r4,pc}}
    """, "cortex-a15")
    up = Uplifter("armv7a", Image(raw))
    fn = Function("site", 0, 0x1000, len(raw))
    up.uplift_function(fn, require_terminator=True)
    block = fn.basic_blocks[0]
    assert up.isa.can_outline_region(fn, block, block.instructions, 1, 2) is safe
    assert (0x1008 in up.isa.contiguous_outline_ends(block)) is safe


@pytest.mark.parametrize("operation", ("b .+4", "subs pc,pc,#4", "subs pc,pc,pc,lsr #10"))
def test_a32_local_exception_return(tmp_path: Path, operation: str) -> None:
    """A local return to the next instruction is an explicit edge into the repeated body."""
    returning = operation.startswith("subs")
    raw = assemble(tmp_path, f"""
        .arm
        push {{r4,lr}}
        {operation}
        .rept 8
        add r0,r0,#1
        .endr
        pop {{r4,pc}}
    """, "cortex-a15")
    image = WritableImage(bytearray(128) + bytearray(raw * 3), 0x1000)
    up = Uplifter("armv7a", image)
    for i in range(3):
        start = image.base + 128 + i * len(raw)
        fn = Function(f"site{i}", start - image.base, start, len(raw))
        up.uplift_function(fn, require_terminator=True)
        first, second = fn.basic_blocks
        terminal = first.instructions[-1]
        assert up.isa.fallthrough_target(terminal) is None
        assert terminal.flows_to == [Address.absolute(start + 8)]
        assert second.instructions[0].flows_from == [Address.absolute(start + 4)]
        assert up.isa.tail_context(fn) != returning
    result = outliner.run_optimizer(image, up, up.isa, [FreeSpace(Address.absolute(image.base), 128)])
    assert bool(result.selected_matches) != returning
    if returning:
        assert image.read(image.base + 128, 3 * len(raw)) == raw * 3
