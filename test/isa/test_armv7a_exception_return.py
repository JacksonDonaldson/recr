"""Static A32 exception returns, DDI 0406C.c B9.3.20 and A2.3.2."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from capstone import CS_ARCH_ARM, CS_MODE_ARM, Cs
import pytest

from ir import Address, InstructionType
from isa import create_isa
from test.isa.armv7a_manual import encoded
from test.isa.armv7a_system import immediate_returns, register_returns
from test.isa.manual_cases import BASE, Image
from test.isa.test_arm_manual import assembled
from test.isa.test_arm_profiles import _assemble


@pytest.mark.parametrize("condition,targets", [
    (2, (0x100C,)), (3, (0x1008, 0x100A)), (8, (0x100C,)), (9, (0x1008, 0x100A, 0x100C)),
], ids=("cs", "cc", "hi", "ls"))
def test_predicated_return_carry(condition: int, targets: tuple[int, ...]) -> None:
    """ADCS PC,PC,#3 uses the incoming C before restoring ARM or Thumb state."""
    isa = create_isa("armv7a")
    pc = 0x1000
    image = Image((condition << 28 | 0x02BFF003).to_bytes(4, "little"), pc)
    item = isa.disassemble(image, pc)
    assert item.type is InstructionType.RET
    assert item.flows_to == list(map(Address.absolute, (*targets, pc + 4)))
    assert isa.decode_flows(image, pc).flows_to == tuple(item.flows_to)
    assert list(isa.iter_control_flow_references(image, pc, pc + 1, {0x1008, 0x100A, 0x100C})) == [
        (pc, address) for address in targets
    ]


@pytest.mark.parametrize("register", [False, True], ids=["A1", "A2"])
def test_static_return_references(tmp_path: Path, register: bool) -> None:
    """Both restored modes and both possible input carry values can affect the target."""
    isa = create_isa("armv7a")
    rows = list(register_returns() if register else immediate_returns())
    adjusted = [("B9.3.20", asm, replace(case, data=bytes.fromhex(case.relocation), relocation="="))
                for _, asm, case in rows if asm]
    assert len(list(assembled(tmp_path, isa.name, adjusted))) == (6 if register else 18)
    for label, _, case in rows:
        for move in ((0,) if case.relocation == "fixed" else (0, case.move)):
            data = case.data if move == 0 or case.relocation == "=" else bytes.fromhex(case.relocation)
            pc = BASE + move
            image = Image(data, pc)
            explicit = [BASE + int(t) for t in case.targets.split(",") if t not in ("+", "-")]
            targets = {pc + 4, *explicit, *(target + 1 for target in explicit)}
            assert list(isa.iter_control_flow_references(image, pc, pc + 1, targets)) == [
                (pc, target) for target in explicit
            ], label
            for match in explicit:
                assert list(isa.iter_control_flow_references(image, pc, pc + 1, {match})) == [
                    (pc, match)
                ], label
            assert not list(isa.iter_address_references(image, pc, pc + 1, targets)), label
            item = isa.disassemble(image, pc)
            assert not item.context_dependent and not isa.is_outlinable(item)
            assert not isa.is_tail_return(item) and not isa.is_tail_jump(item)
            with pytest.raises(ValueError):
                isa.set_instruction_target(item, Address.absolute(BASE))


@pytest.mark.parametrize("word,imm", [
    *((0x125FF000 | imm, imm) for imm in (1, 2, 4, 16)),
    (0x105FF021, 0),   # R1 LSR #32.
    (0x105FF92F, 16),  # PC LSR #18.
])
def test_subs_restores_saved_state(word: int, imm: int) -> None:
    """Exercise SUBS in supervisor mode with a saved ARM or Thumb User CPSR."""
    import unicorn
    from unicorn import arm_const as regs

    isa = create_isa("armv7a")
    raw = encoded(isa.name, word)
    item = isa.disassemble(Image(raw, BASE), BASE)
    for pc in (BASE, BASE + 32):
        assert isa.can_encode(item, pc)
        data = isa.relocate_instruction(item, pc).original_data
        for thumb in (False, True):
            saved = 0xA0000010 | thumb << 5
            for taken in (True, False):
                cpu = unicorn.Uc(unicorn.UC_ARCH_ARM, unicorn.UC_MODE_ARM)
                cpu.mem_map(BASE - 4096, 8192)
                cpu.mem_write(pc, data)
                status = 0x13 | int(not taken) << 30
                cpu.reg_write(regs.UC_ARM_REG_CPSR, status)
                cpu.reg_write(regs.UC_ARM_REG_SPSR, saved)
                cpu.reg_write(regs.UC_ARM_REG_R1, 0xFFFFFFFF)
                cpu.emu_start(pc, pc + 4, count=1)
                target = (BASE + 8 - imm) & (-2 if thumb else -4)
                assert cpu.reg_read(regs.UC_ARM_REG_PC) == (target if taken else pc + 4)
                assert cpu.reg_read(regs.UC_ARM_REG_CPSR) == (saved if taken else status)
                assert cpu.reg_read(regs.UC_ARM_REG_R1) == 0xFFFFFFFF


def test_rrxs_restores_saved_state() -> None:
    """RRX takes C from the old CPSR. The saved T bit chooses the alignment of the target."""
    import unicorn
    from unicorn import arm_const as regs

    isa = create_isa("armv7a")
    pc = BASE + 4
    data = encoded(isa.name, 0xE1B0F06F)
    item = isa.disassemble(Image(data, pc), pc)
    targets = []
    for carry in (0, 1):
        for thumb in (False, True):
            saved = 0x80000010 | (1 - carry) << 29 | thumb << 5
            cpu = unicorn.Uc(unicorn.UC_ARCH_ARM, unicorn.UC_MODE_ARM)
            cpu.mem_map(BASE, 4096)
            cpu.mem_map(0x200000 + (carry << 31), 4096)
            cpu.mem_write(pc, data)
            cpu.reg_write(regs.UC_ARM_REG_CPSR, 0x13 | carry << 29)
            cpu.reg_write(regs.UC_ARM_REG_SPSR, saved)
            cpu.emu_start(pc, pc + 4, count=1)
            target = (0x200006 | carry << 31) & (-2 if thumb else -4)
            assert cpu.reg_read(regs.UC_ARM_REG_PC) == target
            assert cpu.reg_read(regs.UC_ARM_REG_CPSR) == saved
            targets.append(Address.absolute(target))
    assert item.flows_to == targets


def test_exception_immediate_limits(tmp_path: Path) -> None:
    """Modified immediates are sparse. Both signs, wrapped PCs and unchanged masks are valid."""
    isa = create_isa("armv7a")
    raw = encoded(isa.name, 0xE29FF010)
    item = isa.disassemble(Image(raw, BASE), BASE)
    for magnitude in (1020, 1024, 0x80000020, 0xFF000000):
        for sign in (1, -1):
            pc = (BASE + 16 - sign * magnitude) % 2**32
            # Only 0xff000000 also permits a smaller additive inverse.
            delta = sign * (magnitude if magnitude != 0xFF000000 else -0x01000000)
            asm = ("adds" if delta > 0 else "subs") + f" pc,pc,#{abs(delta)}"
            assert isa.can_encode(item, pc) and isa.required_length(item, pc) == 4
            moved = isa.relocate_instruction(item, pc)
            assert moved.original_data == _assemble(tmp_path, isa.name, asm)
            assert moved.flows_to == [Address.absolute(BASE + 24)]
    start = 0xFFFFFFF0
    wrapped = isa.disassemble(Image(encoded(isa.name, 0xE29FF013), start), start)
    assert wrapped.flows_to == [Address.absolute(8), Address.absolute(10)]
    assert isa.can_encode(wrapped, 0)
    assert isa.relocate_instruction(wrapped, 0).original_data == encoded(isa.name, 0xE29FF003)
    adc = isa.disassemble(Image(_assemble(tmp_path, isa.name, "adcs pc,pc,#2048"), BASE), BASE)
    assert isa.can_encode(adc, BASE + 1024)
    moved = isa.relocate_instruction(adc, BASE + 1024)
    assert moved.original_data == _assemble(tmp_path, isa.name, "adcs pc,pc,#1024")
    assert moved.flows_to == adc.flows_to == [Address.absolute(BASE + 2056)]
    for word in (0xE21FF008, 0xE39FF020, 0xE3DFF008):  # AND, ORR and BIC retain their old result.
        raw = encoded(isa.name, word)
        mask = isa.disassemble(Image(raw, BASE), BASE)
        dest = BASE + (32 if word != 0xE3DFF008 else -8)
        assert isa.can_encode(mask, dest)
        assert isa.relocate_instruction(mask, dest).original_data == raw


def test_exception_return_carry_at_wrap() -> None:
    """A8.3.1. CS/HS and HI imply C, CC/LO excludes C, LS can have either carry."""
    isa = create_isa("armv7a")
    for cond in range(15):
        raw = encoded(isa.name, cond << 28 | 0x02BFF003)  # ADCS PC,PC,#3
        item = isa.disassemble(Image(raw, 0xFFFFFFF4), 0xFFFFFFF4)
        explicit = []
        if cond not in (2, 8):
            explicit.extend((0xFFFFFFFC, 0xFFFFFFFE))
        if cond != 3:
            explicit.append(0)
        for pc in (0xFFFFFFF4, 0xFFFFFFF0):
            assert isa.can_encode(item, pc)
            moved = isa.relocate_instruction(item, pc)
            targets = explicit + ([pc + 4] if cond != 14 else [])
            assert moved.flows_to == list(map(Address.absolute, targets))
            word = 0x02BFF003 if pc == item.address else 0x02BFF007
            assert moved.original_data == encoded(isa.name, cond << 28 | word)
            assert list(isa.iter_control_flow_references(
                Image(moved.original_data, pc), pc, pc + 1, {0, 0xFFFFFFFC, 0xFFFFFFFE, pc + 4},
            )) == [(pc, t) for t in explicit]


def test_ands_zero_return() -> None:
    """Any AND with a zero byte yields zero, regardless of rotate field or source register."""
    isa = create_isa("armv7a")
    for rn in range(16):
        for rotate in range(16):
            data = encoded(isa.name, 0xE210F000 | rn << 16 | rotate << 8)
            item = isa.disassemble(Image(data, BASE), BASE)
            assert item.flows_to == [Address.absolute(0)]
            assert isa.can_encode(item, BASE + 4)
            assert isa.relocate_instruction(item, BASE + 4).original_data == data


@pytest.mark.parametrize("word,move", [
    (0xE29FF010, 16 + 1028), (0xE29FF010, 16 - 1028),  # No rotated byte in either direction.
    (0xE29FF010, 2), (0xE29FF010, -BASE - 4), (0xE29FF010, 2**32 - BASE),
    (0xE23FF001, 1024), (0xE27FF004, 1024), (0xE2FFF004, 1024),  # Sparse modified immediate.
    (0xE2BFF001, 1024), (0xE2DFF001, -1024),  # The complement 1022 is not a rotated byte either.
    (0xE09FF001, 32), (0xE05FF0A1, 32),  # A2 still depends on an unknown shifted register.
])
def test_exception_return_rejections(word: int, move: int) -> None:
    isa = create_isa("armv7a")
    item = isa.disassemble(Image(encoded(isa.name, word), BASE), BASE)
    assert isa.can_encode(item, BASE) and not isa.can_encode(item, BASE + move)
    for operation in (isa.required_length, isa.relocate_instruction):
        with pytest.raises(ValueError):
            operation(item, BASE + move)


def test_static_return_invalid_and_dynamic() -> None:
    """DDI 0406C.c A5.2.3. Tests and compares have no Rd. MOV and MVN have no Rn."""
    isa = create_isa("armv7a")
    for word in (0xE31FF010, 0xE33FF010, 0xE35FF010, 0xE37FF010, 0xE3BFF010, 0xE3FFF010):
        image = Image(encoded(isa.name, word), BASE)
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(image, BASE)
        assert not list(isa.iter_control_flow_references(image, BASE, BASE + 1,
                                                         {16, 0xFFFFFFEC, 0xFFFFFFEE, BASE + 24}))
    for word in (0xE29EF010, 0xE25EF010, 0xE212F020, 0xE09FF001):
        raw = encoded(isa.name, word)
        item = isa.disassemble(Image(raw, BASE), BASE)
        assert item.type == InstructionType.RET and not item.flows_to
        assert isa.can_encode(item, BASE + 32) == (word != 0xE09FF001)
    for word in (0xF29FF010, 0xF25FF010, 0xE29F0010, 0xE29EF010):
        raw = encoded(isa.name, word)
        assert not list(isa.iter_control_flow_references(Image(raw, BASE), BASE, BASE + 1,
                                                         {BASE + 24, BASE - 8}))


@pytest.mark.parametrize("word", [0xE1B0F06F, 0xE1B0F06D], ids=["pc", "sp"])
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Capstone 6.0.0a11 flags legal B9.3.20 shifts")
def test_capstone_shifted_return(word: int) -> None:
    decoder = Cs(CS_ARCH_ARM, CS_MODE_ARM)
    decoder.detail = True
    insn = next(decoder.disasm(encoded("armv7a", word), BASE, 1))
    assert not insn.illegal


def test_return_operand_validation() -> None:
    """A5.2.1. Check reserved Rn, test opcodes, register-controlled shifts and the unconditional space."""
    isa = create_isa("armv7a")
    for word in (0xE1BFF00F, 0xE1F1F00F, 0xE1B1F06F, 0xE1F1F06F,
                 0xE11FF00F, 0xE13FF00F, 0xE15FF00F, 0xE17FF00F,
                 0xE1B0F011, 0xE1B0F11F, 0xE05FF111):
        image = Image(encoded(isa.name, word), BASE)
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(image, BASE)
        assert list(isa.decode_range(image, BASE, BASE + 1)) == [None]
        assert not list(isa.iter_control_flow_references(image, BASE, BASE + 1, {
            0, BASE + 8, 0x200004, 0x80200004, 0xFFBFFFF4, 0xFFBFFFF6, 0xFFDFFFFA,
        }))
    for word in (0xF1B0F00F, 0xF1B0F06F, 0xE1B0000F):
        image = Image(encoded(isa.name, word), BASE)
        assert not list(isa.iter_control_flow_references(image, BASE, BASE + 1, {BASE + 8, 0x200004}))
    # S=0 uses ALUWritePC. It is an ordinary branch to PC+8.
    image = Image(encoded(isa.name, 0xE1A0F00F), BASE)
    assert isa.disassemble(image, BASE).type is InstructionType.BRANCH
    assert list(isa.iter_control_flow_references(image, BASE, BASE + 1, {BASE + 8, 0x200004})) == [(BASE, BASE + 8)]


@pytest.mark.parametrize("start", [BASE, 0x81234564, 0xFFFFFFFC])
def test_return_shift_fields(start: int) -> None:
    """A8.4.2, B9.3.20 A2. Check every shift field, sign extension, rotate, carry and PC wrap."""
    isa = create_isa("armv7a")
    pc = (start + 8) % 2**32
    for amount in range(32):
        signed = pc if pc < 2**31 else pc - 2**32
        divisor = 2 ** (amount or 32)
        values = (
            (pc * 2**amount,),
            (pc // divisor,),
            (signed // divisor,),
            ((pc * (1 + 2**32) // 2**amount,) if amount else (pc // 2, pc // 2 + 2**31)),
        )
        for kind, outcomes in enumerate(values):
            for reg in (13, 15):
                word = 0xE1B0F000 | amount << 7 | kind << 5 | reg
                image = Image(encoded(isa.name, word), start)
                item = isa.disassemble(image, start)
                assert item.type is InstructionType.RET and item.flows_from == []
                assert {s.name for s in item.depends_on} == {"pc" if reg == 15 else "sp", "system", "xpsr"}
                assert {s.name for s in item.modifies} == {"pc", "system", "xpsr"}
                if reg == 13:
                    assert isa.can_encode(item, BASE + 4)
                    assert isa.relocate_instruction(item, BASE + 4).original_data == image.data
                    continue
                targets = dict.fromkeys((value % 2**32) & -step for value in outcomes for step in (4, 2))
                assert item.flows_to == list(map(Address.absolute, targets)), hex(word)
                assert list(isa.iter_control_flow_references(image, start, start + 1, set(targets))) == [
                    (start, dest) for dest in targets
                ]


def test_return_variable_operands() -> None:
    """Equal registers cancel only without a shift. ASR #32 is all ones exactly for a negative source."""
    isa = create_isa("armv7a")
    # EOR/SUB with ASR #32 give zero for both r1 = 0 and r1 = -1, but not for r1 = 1.
    for word in (0xE031F041, 0xE051F041, 0xE031F002, 0xE011F001, 0xE091F001, 0xE191F001,
                 0xE011F042, 0xE191F04F, 0xE1D1F04F, 0xE1B0F041, 0xE01FF021 | 28 << 7):
        image = Image(encoded(isa.name, word), BASE)
        item = isa.disassemble(image, BASE)
        assert item.type is InstructionType.RET and not item.flows_to, hex(word)
        assert not list(isa.iter_control_flow_references(
            image, BASE, BASE + 1, {0, 2, 4, 8, 0xFFFFFFFC, 0xFFFFFFFE},
        ))
    start = 0x80000000
    for word, expected in ((0xE191F04F, [0xFFFFFFFC, 0xFFFFFFFE]), (0xE1D1F04F, [0])):
        item = isa.disassemble(Image(encoded(isa.name, word), start), start)
        assert item.flows_to == list(map(Address.absolute, expected))
        assert isa.can_encode(item, start + 32)
        assert isa.relocate_instruction(item, start + 32).original_data == item.original_data


@pytest.mark.parametrize("source,moved", [
    ("movs pc,pc", "movs pc,#264"), ("mvns pc,pc", "mvns pc,#264"),
    ("adds pc,r1,pc", "adds pc,r1,#264"), ("adcsne pc,sp,pc", "adcsne pc,sp,#264"),
    ("subs pc,pc,r1,lsr #32", "subs pc,pc,#4"),
])
def test_register_return_fold(tmp_path: Path, source: str, moved: str) -> None:
    """A2 can use A1 when operand2 is known. Drop only the register replaced by the immediate."""
    isa = create_isa("armv7a")
    original = isa.disassemble(Image(_assemble(tmp_path, isa.name, source), 0x100), 0x100)
    assert isa.can_encode(original, 0x104) and isa.required_length(original, 0x104) == 4
    relocated = isa.relocate_instruction(original, 0x104)
    raw = _assemble(tmp_path, isa.name, moved)
    assert relocated.original_data == raw and relocated == isa.disassemble(Image(raw, 0x104), 0x104)
    dropped = "r1" if "lsr" in source else "pc"
    assert {r.name for r in relocated.depends_on} == {r.name for r in original.depends_on} - {dropped}
    assert relocated.modifies == original.modifies
    assert relocated.type == original.type == InstructionType.RET
    assert relocated.flows_to == ([Address.absolute(0x108)] if "ne " in source else original.flows_to)


@pytest.mark.parametrize("word,origin,move", [
    (0xE1B0F06F, 0x100, 4),   # RRXS C=0 could use #132, C=1 must still inject bit 31.
    (0xE0BFF06F, 0x100, 4),   # ADCS with RRX has the same constraint.
    (0xE1B0F12F, BASE, 4),    # LSR #2 at the new PC changes only bit 0, lost to alignment.
    (0xE01FF401, BASE, 256),  # AND with r1 LSL #8 can observe the new bit 8.
    (0xE091F12F, BASE, 256),  # ADD with PC LSR #2 needs 0x100002, not a rotated byte.
    (0xE091F00F, BASE, 4),    # ADD with unshifted PC. 0x400008 is not a rotated byte.
])
def test_return_operand_move_rejected(word: int, origin: int, move: int) -> None:
    isa = create_isa("armv7a")
    item = isa.disassemble(Image(encoded(isa.name, word), origin), origin)
    assert not isa.can_encode(item, origin + move)
    for operation in (isa.required_length, isa.relocate_instruction):
        with pytest.raises(ValueError):
            operation(item, origin + move)


@pytest.mark.parametrize("source,destination,move", [
    ("adds pc,pc,pc,lsr #1", "subs pc,pc,pc,lsr #2", BASE + 8),
    ("addsne pc,pc,#0", "subsne pc,pc,pc,lsr #1", BASE + 8),
    ("subs pc,pc,#0x140000", "subs pc,pc,pc,ror #17", 32),
    ("sbcs pc,pc,#0x140000", "sbcs pc,pc,pc,ror #17", 32),
])
def test_shifted_return_fixup(tmp_path: Path, source: str, destination: str, move: int) -> None:
    """A new PC can supply the required offset when no modified immediate suffices."""
    isa = create_isa("armv7a")
    original = isa.disassemble(Image(_assemble(tmp_path, isa.name, source), BASE), BASE)
    assert isa.can_encode(original, BASE + move)
    assert isa.required_length(original, BASE + move) == 4
    relocated = isa.relocate_instruction(original, BASE + move)
    assert relocated.original_data == _assemble(tmp_path, isa.name, destination)
    assert relocated.depends_on == original.depends_on and relocated.modifies == original.modifies
    assert relocated.type == original.type == InstructionType.RET
    assert relocated.flows_to[:1] == original.flows_to[:1]
    if "ne " in source:
        assert relocated.flows_to == [Address.absolute(BASE + 8), Address.absolute(BASE + move + 4)]
    else:
        assert relocated.flows_to == original.flows_to


@pytest.mark.parametrize("word,targets", [
    (0xE211F001, [0]),                          # ANDS PC,R1,#1
    (0xE1B0FFA1, [0]),                          # LSRS PC,R1,#31
    (0xE1F0FFA1, [0xFFFFFFFC, 0xFFFFFFFE]),    # MVNS PC,R1,LSR #31
    (0xE09FFFA1, [BASE + 8]),                  # ADDS PC,PC,R1,LSR #31
    (0xE05FF041, [BASE + 8]),                  # SUBS PC,PC,R1,ASR #32
    (0xE091F00F, []),                          # ADDS PC,R1,PC still depends on R1.
    (0xE291F001, []),                          # ADDS PC,R1,#1 wraps to zero at R1 = -1.
    (0xE05FFFA1, []),                          # Subtracting 0 or 1 can change the aligned target.
])
def test_return_independent_after_alignment(word: int, targets: list[int]) -> None:
    isa = create_isa("armv7a")
    image = Image(encoded(isa.name, word), BASE)
    item = isa.disassemble(image, BASE)
    assert item.flows_to == list(map(Address.absolute, targets))
    assert list(isa.iter_control_flow_references(
        image, BASE, BASE + 1, {BASE + 4, BASE + 8, BASE + 6, 0, 0xFFFFFFFC, 0xFFFFFFFE},
    )) == [(BASE, target) for target in targets]


def test_shifted_mask_register_fixup(tmp_path: Path) -> None:
    """Changing PC bit 31 can require zero-fill in place of sign extension, with the same input bits."""
    isa = create_isa("armv7a")
    source = _assemble(tmp_path, isa.name, "ands pc,pc,r1,asr #3")
    original = isa.disassemble(Image(source, BASE), BASE)
    assert not original.flows_to
    destination = BASE + 0x80000000
    assert isa.can_encode(original, destination) and isa.required_length(original, destination) == 4
    relocated = isa.relocate_instruction(original, destination)
    # LSR #1 produces the same values for 0, 0x55555555 and -1 but
    # would take output bit 3 from R1 bit 4 instead of R1 bit 6.
    assert relocated.original_data == _assemble(tmp_path, isa.name, "ands pc,pc,r1,lsr #3")
    assert relocated.depends_on == original.depends_on and relocated.modifies == original.modifies
    assert relocated.type == original.type == InstructionType.RET and not relocated.flows_to
    assert not isa.can_encode(original, destination - 8)  # Bit 3 of R1's shifted value would be lost.
