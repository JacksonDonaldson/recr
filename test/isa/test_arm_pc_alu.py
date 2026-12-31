"""A32 ALU and narrow Thumb PC reads from DDI 0406C.c A2.3.2 and A8.8."""

from __future__ import annotations

from collections.abc import Callable
from itertools import product
from pathlib import Path

from capstone import CS_ARCH_ARM, CS_MODE_ARM, Cs
import pytest
from unicorn import Uc, UC_ARCH_ARM, UC_MODE_ARM, UC_MODE_THUMB, arm_const

from ir import Address, Instruction, InstructionType as Kind
from isa import create_isa
from isa.cortex_m3.armv7a_alu import _flag_immediate, pc_alu, pc_copy_offset, register_alu
from isa.isa import ISA, DecodedFlow
from test.isa.manual_cases import Image, check_prefixes
from test.isa.test_arm_profiles import _assemble


_THUMB = ("cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33", "armv7a_thumb")


def _reject(isa: ISA, original: Instruction, site: int) -> None:
    assert isa.can_encode(original, original.address)
    assert not isa.can_encode(original, site)
    for encode in (isa.required_length, isa.relocate_instruction):
        with pytest.raises(ValueError):
            encode(original, site)


def _execute(pc: int, raw: bytes, status: int = 0, register: int = 0) -> tuple[int, int]:
    thumb = len(raw) == 2
    cpu = Uc(UC_ARCH_ARM, UC_MODE_THUMB if thumb else UC_MODE_ARM)
    cpu.mem_map(pc & ~4095, 4096)
    cpu.mem_write(pc, raw)
    cpu.reg_write(arm_const.UC_ARM_REG_CPSR, 0x10 | status | (int(thumb) << 5))
    cpu.reg_write(arm_const.UC_ARM_REG_R0, 0xBEEF)
    cpu.reg_write(arm_const.UC_ARM_REG_R1, register)
    cpu.emu_start(pc | thumb, pc + len(raw), count=1)
    return cpu.reg_read(arm_const.UC_ARM_REG_R0), cpu.reg_read(arm_const.UC_ARM_REG_CPSR) & 0xF0000000


@pytest.mark.parametrize("name,asm,raw,moved,expected,end,result", [
    ("armv7a", "mov r0,pc", "0f00a0e1", "add r0,pc,#4", "04008fe2", 0xFFC, 0x1008),
    ("armv7a", "mov r0,pc,lsl #1", "8f00a0e1", "add r0,pc,#4", "04008fe2", 0x2004, 0x2010),
    ("armv7a", "eor r0,pc,pc", "0f002fe0", "eor r0,pc,pc", "0f002fe0", 0xFFC, 0),
    *((name, "mov.n r0,pc", "7846", "adr.n r0,.+8", "01a0", 0xFFC, 0x1004) for name in _THUMB),
])
def test_direct_pc_input(
    tmp_path: Path, name: str, asm: str, raw: str, moved: str, expected: str, end: int, result: int,
) -> None:
    isa = create_isa(name)
    start = 0x1000
    data, fixup = bytes.fromhex(raw), bytes.fromhex(expected)
    assert _assemble(tmp_path, name, asm) == data
    assert _assemble(tmp_path, name, moved) == fixup
    check_prefixes(isa, asm, data)
    original = isa.disassemble(Image(data, start), start)
    assert isa.can_encode(original, end)
    for pc, code in ((start, data), (end, fixup)):
        assert isa.can_encode(original, pc)
        assert isa.required_length(original, pc) == len(data)
        item = isa.relocate_instruction(original, pc)
        image = Image(code, pc)
        assert item == isa.disassemble(image, pc)
        flow = DecodedFlow(pc, len(code), Kind.PC_RELATIVE, (Address.absolute(pc + len(code)),))
        assert isa.decode_flows(image, pc) == flow
        assert list(isa.decode_range(image, pc, pc + 1)) == [flow]
        assert list(isa.decode_control_flow_range(image, pc, pc + 1)) == [flow]
        assert item.type is Kind.PC_RELATIVE and item.flows_to == list(flow.flows_to)
        assert {s.name for s in item.depends_on} == {"pc"}
        assert {s.name for s in item.modifies} == {"r0"}
        assert not isa.is_outlinable(item) and not isa.can_reorder_across(item)
        for status in (0, 0xF0000000):
            assert _execute(pc, code, status) == (result, status)
        targets = {result, result + 2, result + 4}
        assert list(isa.iter_address_references(image, pc, pc + 1, targets)) == [(pc, result)]
        assert not list(isa.iter_literal_references(image, pc, pc + 1, targets))


@pytest.mark.parametrize("name", _THUMB)
@pytest.mark.parametrize("start", [0x1000, 0x1002, 0, 0xFFFFFFFC])
def test_thumb_pc_adr_range(name: str, start: int) -> None:
    """MOV T1 uses PC+4. ADR T1 adds 4*imm8 to Align(PC+4,4)."""
    isa = create_isa(name)
    result = (start + 4) % 2**32
    for rd in range(15):
        raw = (0x4678 | (rd & 8) << 4 | rd & 7).to_bytes(2, "little")
        image = Image(raw, start)
        item = isa.disassemble(image, start)
        assert list(isa.iter_address_references(image, start, start + 1, {result, result & ~3})) == [(start, result)]
        assert not isa.is_outlinable(item) and not isa.can_reorder_across(item)
        for delta in (-1024, -1022, -1020, -1018, -4, -2, 2, 4):
            site = (start + delta) % 2**32
            if rd >= 8 or start & 2 or not -1020 <= delta <= 2:
                _reject(isa, item, site)
            else:
                expected = bytes([-(delta // 4), 0xA0 | rd])
                assert isa.can_encode(item, site) and isa.required_length(item, site) == 2
                assert isa.relocate_instruction(item, site) == isa.disassemble(Image(expected, site), site)
        for site in (-2, start | 1, 1 << 32):
            _reject(isa, item, site)
    with pytest.raises(ValueError):
        isa.disassemble(Image(bytes.fromhex("ff46"), start), start)  # MOV PC,PC
    for code in ("ff46", "7046", "7844"):  # MOV PC,PC, MOV R0,LR and ADD R0,PC
        assert not list(isa.iter_address_references(Image(bytes.fromhex(code), start), start, start + 1, {result}))


@pytest.mark.parametrize("name", _THUMB)
def test_thumb_pc_it(name: str) -> None:
    isa = create_isa(name)
    image = Image(bytes.fromhex("08bf7846"), 0xFFE)
    items = [isa.disassemble(image, address) for address in (0xFFE, 0x1000)]
    assert isa.can_encode(items[1], 0xFFC)
    isa.apply_decode_context(items)
    assert items[1].context_dependent
    _reject(isa, items[1], 0xFFC)


@pytest.mark.parametrize("rd", ["r0", "r12", "sp", "lr"])
@pytest.mark.parametrize("start", [0x400000, 0, 0xFFFFFFFC])
def test_arm_pc_predicate_and_range(tmp_path: Path, rd: str, start: int) -> None:
    """Both directions of the rotated-byte ADD and SUB, including the first holes."""
    isa = create_isa("armv7a")
    original = _assemble(tmp_path, isa.name, f"movne {rd},pc")
    item = isa.disassemble(Image(original, start), start)
    assert {s.name for s in item.depends_on} == {"pc", "xpsr"}
    assert {s.name for s in item.modifies} == {rd}
    for op, sign in (("addne", -1), ("subne", 1)):
        for step in (4, 1020, 1024, 1040):
            site = (start + step * sign) % 2**32
            expected = _assemble(tmp_path, isa.name, f"{op} {rd},pc,#{step}")
            assert isa.can_encode(item, site) and isa.required_length(item, site) == 4
            assert isa.relocate_instruction(item, site) == isa.disassemble(Image(expected, site), site)
            if rd == "r0" and start == 0x400000:
                assert _execute(site, expected) == (start + 8, 0)
                assert _execute(site, expected, 1 << 30) == (0xBEEF, 1 << 30)
        if start == 0x400000:
            _reject(isa, item, (start + 1028 * sign) % 2**32)
    for site in (-4, start | 2, 1 << 32):
        _reject(isa, item, site)


@pytest.mark.parametrize("op", [
    "eor", "sub", "rsb", "sbc", "rsc", "bic", "eors", "subs", "rsbs", "sbcs", "rscs", "bics", "cmp", "teq",
])
def test_arm_pc_cancellation(tmp_path: Path, op: str) -> None:
    isa = create_isa("armv7a")
    compare = op in ("cmp", "teq")
    source = op + (" pc,pc" if compare else " r0,pc,pc")
    data = _assemble(tmp_path, isa.name, source)
    start, end = 0x1000, 0x80001000
    item = isa.disassemble(Image(data, start), start)
    assert item.type is Kind.PC_RELATIVE and isa.can_encode(item, end)
    assert isa.relocate_instruction(item, end) == isa.disassemble(Image(data, end), end)
    writes = {"xpsr"} if compare else {"r0", "xpsr"} if op.endswith("s") else {"r0"}
    assert {s.name for s in item.modifies} == writes
    for status in (0, 0xF0000000):
        assert _execute(start, data, status) == _execute(end, data, status)


@pytest.mark.parametrize("source,start,accepted,rejected", [
    ("movs r0,pc,lsl #30", 0x1004, 0x100C, 0x1000),
    ("movs r0,pc,lsr #4", 0x1000, 0x1004, 0xFFC),
    ("movs r0,pc,asr #4", 0x1000, 0x1004, 0xFFC),
    ("movs r0,pc,lsr #32", 0x80001000, 0x80001004, 0x1000),
    ("adds r0,pc,pc,ror #16", 0x40003FF8, 0x40043FF4, 0x7FFFFFF8),  # V
    ("adds r0,pc,pc,lsr #3", 0x1000, None, 0xE38E48E4),  # C alone changes.
    ("adds r0,pc,pc", 0x1000, None, 0x80001000),  # C
])
def test_arm_pc_shift_flags(
    tmp_path: Path, source: str, start: int, accepted: int | None, rejected: int,
) -> None:
    """Equal 32-bit results can differ in shifter carry, arithmetic carry or overflow."""
    isa = create_isa("armv7a")
    data = _assemble(tmp_path, isa.name, source)
    item = isa.disassemble(Image(data, start), start)
    _reject(isa, item, rejected)
    for status in (0, 0xF0000000):
        value, flags = _execute(start, data, status)
        other, changed = _execute(rejected, data, status)
        assert value == other and flags != changed
        if accepted is not None:
            assert isa.can_encode(item, accepted)
            assert isa.relocate_instruction(item, accepted).original_data == data
            assert _execute(accepted, data, status) == (value, flags)


@pytest.mark.parametrize("source,site,witness", [
    ("movs r0,pc", 0xFFC, 0), ("and r0,pc,r1", 0xFFC, 0xFFFFFFFF),
    ("orr r0,r1,pc", 0xFFC, 0), ("rrx r0,pc", 0x7F8, 0), ("adc r0,pc,pc", 0x77443300, 0),
])
def test_arm_pc_input_variation(tmp_path: Path, source: str, site: int, witness: int) -> None:
    isa = create_isa("armv7a")
    data = _assemble(tmp_path, isa.name, source)
    image = Image(data, 0x1000)
    item = isa.disassemble(image, image.base)
    _reject(isa, item, site)
    assert _execute(image.base, data, register=witness) != _execute(site, data, register=witness)
    if source.startswith("rrx"):
        targets = {0x804, 0x80000804}
        assert set(isa.iter_address_references(image, image.base, image.base + 1, targets)) == {
            (image.base, value) for value in targets
        }


@pytest.mark.parametrize("start,source,word,moved,expected", [
    (0x100, "addcc r0,r1,pc,rrx", 0x3081006F, "addcc r0,r1,#132", 0x32810084),
    (0x100, "rrxscc r0,pc", 0x31B0006F, "movscc r0,#132", 0x33B00084),
    (0xFC, "rrxscc r0,pc", 0x31B0006F, "movscc r0,#130", 0x33B00082),
    (0x3F8, "rrxscc r0,pc", 0x31B0006F, "movscc r0,#512", 0x33B00C02),
    (0x100, "tstcc r1,pc,rrx", 0x3111006F, "tstcc r1,#132", 0x33110084),
    (0x10, "addcs r0,r1,pc,rrx", 0x2081006F, "addcs r0,r1,#0x8000000c", 0x22810132),
    (0x10, "eorhi r0,r1,pc,rrx", 0x8021006F, "eorhi r0,r1,#0x8000000c", 0x82210132),
    (0x10, "adcshi r0,r1,pc,rrx", 0x80B1006F, "adcshi r0,r1,#0x8000000c", 0x82B10132),
    (0x10, "cmpcs r1,pc,rrx", 0x2151006F, "cmpcs r1,#0x8000000c", 0x23510132),
])
def test_arm_predicated_rrx(
    tmp_path: Path, start: int, source: str, word: int, moved: str, expected: int,
) -> None:
    """A2.2.1, A5.2.4 and A8.3. Predication fixes RRX input, while RRX outputs PC[0]."""
    isa = create_isa("armv7a")
    raw, fixup = word.to_bytes(4, "little"), expected.to_bytes(4, "little")
    assert _assemble(tmp_path, isa.name, source) == raw
    assert _assemble(tmp_path, isa.name, moved) == fixup
    item = isa.disassemble(Image(raw, start), start)
    assert item.type is Kind.PC_RELATIVE
    assert {"pc", "xpsr"} <= {s.name for s in item.depends_on}
    for site in (4, 0x1004):
        assert isa.can_encode(item, site) and isa.required_length(item, site) == 4
        result = isa.relocate_instruction(item, site)
        assert result == isa.disassemble(Image(fixup, site), site)
        assert {s.name for s in result.depends_on} == {s.name for s in item.depends_on} - {"pc"}
        assert result.modifies == item.modifies
        for nzcv, register in product(range(16), (0, 0x7FFFFFFF, 0xFFFFFFFF)):
            status = nzcv << 28
            assert _execute(start, raw, status, register) == _execute(site, fixup, status, register)


@pytest.mark.parametrize("condition", [cond for cond in range(15) if cond not in (2, 3, 8)])
def test_arm_predicated_rrx_variable_carry(condition: int) -> None:
    """Both shifted operands are encodable, but the condition can pass for either."""
    isa = create_isa("armv7a")
    start = 0x10
    raw = (condition << 28 | 0x0081006F).to_bytes(4, "little")  # ADD r0,r1,pc,RRX
    item = isa.disassemble(Image(raw, start), start)
    for site in (4, 0x1004):
        _reject(isa, item, site)
    results = {_execute(start, raw, nzcv << 28)[0] for nzcv in range(16)}
    assert results - {0xBEEF} == {12, 0x8000000C}


@pytest.mark.parametrize("source,wrong", [
    ("rrxscs r0,pc", "movscs r0,#0x8000000c"),
    ("eorshi r0,r1,pc,rrx", "eorshi r0,r1,#0x8000000c"),
    ("tstcs r1,pc,rrx", "tstcs r1,#0x8000000c"),
])
def test_arm_predicated_rrx_lost_carry(tmp_path: Path, source: str, wrong: str) -> None:
    """Rotating the immediate sets C=1. RRX of a word-aligned PC clears it."""
    isa = create_isa("armv7a")
    start = 0x10
    raw = _assemble(tmp_path, isa.name, source)
    invalid = _assemble(tmp_path, isa.name, wrong)
    item = isa.disassemble(Image(raw, start), start)
    for site in (4, 0x1004):
        _reject(isa, item, site)
        for nzcv in range(16):
            status = nzcv << 28
            taken = bool(nzcv & 2) and ("hi" not in source or not nzcv & 4)
            value, flags = _execute(start, raw, status)
            assert _execute(site, invalid, status) == (value, flags ^ (int(taken) << 29))


@pytest.mark.parametrize("condition", ["cc", "cs", "hi", "ls"])
def test_arm_predicated_ror_carry(tmp_path: Path, condition: str) -> None:
    """Changing RRX to ROR #1 drops carry-in. MOVS #130 can only forward it."""
    isa = create_isa("armv7a")
    start = 0xFC
    raw = _assemble(tmp_path, isa.name, f"rors{condition} r0,pc,#1")
    fixup = _assemble(tmp_path, isa.name, f"movs{condition} r0,#130")
    item = isa.disassemble(Image(raw, start), start)
    for site in (4, 0x1004):
        if condition == "cc":
            assert isa.can_encode(item, site)
            assert isa.relocate_instruction(item, site) == isa.disassemble(Image(fixup, site), site)
        else:
            _reject(isa, item, site)
        changed = {nzcv for nzcv in range(16)
                   if _execute(start, raw, nzcv << 28) != _execute(site, fixup, nzcv << 28)}
        assert changed == {"cc": set(), "cs": {2, 3, 6, 7, 10, 11, 14, 15},
                           "hi": {2, 3, 10, 11}, "ls": {6, 7, 14, 15}}[condition]


@pytest.mark.parametrize("condition,carries", [(2, (1,)), (3, (0,)), (8, (1,)), (9, (0, 1)), (14, (0, 1))])
def test_arm_immediate_carry_table(condition: int, carries: tuple[int, ...]) -> None:
    """Invert all 4,096 ARMExpandImm_C fields, retaining each alias's carry behavior."""
    encodings: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for field in range(4096):
        shift, byte = (field >> 8) * 2, field & 255
        value = ((byte | byte << 32) >> shift) & 0xFFFFFFFF
        outputs = tuple(value >> 31 if shift else c for c in carries)
        encodings.setdefault((value, outputs), []).append(field)
    values = {value for value, _ in encodings}
    assert len(values) == 3073
    for value, carry in product(values | {0x101, 0xFFFF, 0xFFFFFFFF}, (-1, 0, 1)):
        outputs = tuple(c if carry == -1 else carry for c in carries)
        expected = encodings.get((value, outputs), [None])
        assert _flag_immediate(condition << 28, value, carry) in expected, (hex(value), carry)


@pytest.mark.parametrize("source,start,site,replacement", [
    ("movscc r0,pc", 0xFF8, 0x2004, "movscc r0,#4096"),
    ("movscs r0,pc", 0x7FFFFFF8, 0x2004, "movscs r0,#0x80000000"),
    ("orrshi r0,pc,#0", 0x7FFFFFF8, 0x2004, "movshi r0,#0x80000000"),
    ("eorscc r0,pc,#8", 0x1000, 0x10F8, "eorscc r0,pc,#256"),
    ("eorscc r0,pc,#0x40000001", 0x40000FF8, 0x1078, "eorscc r0,pc,#129"),
    ("andscs r0,pc,#0x80000000", 0x1000, 0x80001000, "movscs r0,#0"),
    ("lsrscs r0,pc,#32", 0x80001000, 0x1000, "movscs r0,#0"),
    ("lsrshi r0,pc,#32", 0x80001000, 0x1000, "movshi r0,#0"),
])
def test_arm_predicated_immediate_carry(
    tmp_path: Path, source: str, start: int, site: int, replacement: str,
) -> None:
    """A5.2.4. Forwarding C and setting C to imm32[31] can be equivalent in either direction."""
    isa = create_isa("armv7a")
    raw = _assemble(tmp_path, isa.name, source)
    expected = _assemble(tmp_path, isa.name, replacement)
    item = isa.disassemble(Image(raw, start), start)
    assert isa.can_encode(item, site) and isa.required_length(item, site) == 4
    assert isa.relocate_instruction(item, site) == isa.disassemble(Image(expected, site), site)
    for nzcv in range(16):
        assert _execute(start, raw, nzcv << 28) == _execute(site, expected, nzcv << 28)
    # LS can execute with either carry-in. Z=1 and the opposite C
    # distinguish the original shifter from the proposed replacement.
    original_ls = raw[:3] + bytes([raw[3] & 15 | 0x90])
    moved_ls = expected[:3] + bytes([expected[3] & 15 | 0x90])
    _reject(isa, isa.disassemble(Image(original_ls, start), start), site)
    assert any(_execute(start, original_ls, status) != _execute(site, moved_ls, status)
               for status in (0x40000000, 0x60000000))


@pytest.mark.parametrize("source,start,moved", [
    ("mov r0,pc", 0x1000, "movw r0,#0x1008"),
    ("movne r0,pc", 0xFFF4, "movwne r0,#65532"),
    ("mov r0,pc,lsl #1", 0x1000, "movw r0,#0x2010"),
    ("eor r0,pc,pc,lsl #1", 0x1000, "movw r0,#0x3018"),
    ("add r0,pc,r1,lsr #32", 0x1000, "movw r0,#0x1008"),
    ("mov r0,pc", 0x12FFF8, "mov r0,#0x130000"),
    ("mvn r0,pc", 0x12FFF8, "mvn r0,#0x130000"),
    ("and r0,r1,pc", 0x12FFF8, "and r0,r1,#0x130000"),
    ("sub r0,pc,r1", 0x12FFF8, "rsb r0,r1,#0x130000"),
    ("rsbs r0,pc,r1", 0x12FFF8, "subs r0,r1,#0x130000"),
    ("sbc r0,pc,r1", 0x12FFF8, "rsc r0,r1,#0x130000"),
    ("adc r0,r1,pc,lsl #1", 0x12FFF8, "adc r0,r1,#0x260000"),
    ("cmp r1,pc", 0x12FFF8, "cmp r1,#0x130000"),
    ("tst pc,r1", 0xF4, "tst r1,#252"),
    ("movs r0,pc", 0xF4, "movs r0,#252"),
    ("movs r0,pc,lsl #1", 0x12FFF8, "movs r0,#0x260000"),
    ("movs r0,pc,lsl #30", 0x1000, "movs r0,#0,2"),
])
def test_arm_pc_immediate_operands(tmp_path: Path, source: str, start: int, moved: str) -> None:
    isa = create_isa("armv7a")
    site = 0x77443304
    raw = _assemble(tmp_path, isa.name, source)
    fixup = _assemble(tmp_path, isa.name, moved)
    item = isa.disassemble(Image(raw, start), start)
    assert isa.can_encode(item, site) and isa.required_length(item, site) == 4
    assert isa.relocate_instruction(item, site) == isa.disassemble(Image(fixup, site), site)
    for status in (0, 0xF0000000):
        for register in (0, 1, 0xFFFFFFFF, 0x80000004):
            assert _execute(start, raw, status, register) == _execute(site, fixup, status, register)


@pytest.mark.parametrize("source,value,replacement", [
    ("and r0,pc,#15", 8, "mov r0,#8"),
    ("eor r0,pc,#4", 0x100C, "movw r0,#0x100c"),
    ("sub r0,pc,#4", 0x1004, "movw r0,#0x1004"),
    ("rsb r0,pc,#0x2000", 0xFF8, "movw r0,#0xff8"),
    ("add r0,pc,#24", 0x1020, "movw r0,#0x1020"),
    ("orr r0,pc,#4", 0x100C, "movw r0,#0x100c"),
    ("orrne r0,pc,#5", 0x100D, "movwne r0,#0x100d"),
    ("bic r0,pc,#8", 0x1000, "mov r0,#0x1000"),
])
def test_arm_pc_modified_immediate(tmp_path: Path, source: str, value: int, replacement: str) -> None:
    """A5.2.3. These A1 forms take Rn=PC and do not change APSR."""
    isa = create_isa("armv7a")
    start, end = 0x1000, 0x77443304
    raw = _assemble(tmp_path, isa.name, source)
    image = Image(raw, start)
    item = isa.disassemble(image, start)
    assert isa.decode_flows(image, start).type is item.type is Kind.PC_RELATIVE
    reads = {"pc", "xpsr"} if "ne" in source else {"pc"}
    assert {s.name for s in item.depends_on} == reads and {s.name for s in item.modifies} == {"r0"}
    target = value & ~1
    assert list(isa.iter_address_references(image, start, start + 1, {target, target + 2})) == [(start, target)]
    assert not list(isa.iter_literal_references(image, start, start + 1, {target}))
    assert isa.can_encode(item, end) and isa.required_length(item, end) == 4
    expected = _assemble(tmp_path, isa.name, replacement)
    moved = isa.relocate_instruction(item, end)
    assert moved == isa.disassemble(Image(expected, end), end)
    assert {s.name for s in moved.depends_on} == reads - {"pc"}
    assert {s.name for s in moved.modifies} == {"r0"}
    for status in (0, 0xF0000000):
        result = 0xBEEF if "ne" in source and status else value
        assert _execute(start, raw, status) == _execute(end, expected, status) == (result, status)
    if source.startswith("orr"):
        assert isa.can_encode(item, start + 4)
        assert isa.relocate_instruction(item, start + 4).original_data == raw


@pytest.mark.parametrize("source,start,site,expected,zero,one", [
    ("rrx r0,pc", 0x1000, 0xFF0, "eor r0,pc,pc,rrx", 0x804, 0x80000804),
    ("adc r0,pc,#0", 0x400000, 0x1FFFFC, "adc r0,pc,pc", 0x400008, 0x400009),
])
def test_arm_shifted_carry_results(
    tmp_path: Path, source: str, start: int, site: int, expected: str, zero: int, one: int,
) -> None:
    """Recompute both results from the new PC even if no immediate can encode them."""
    isa = create_isa("armv7a")
    raw = _assemble(tmp_path, isa.name, source)
    fixup = _assemble(tmp_path, isa.name, expected)
    item = isa.disassemble(Image(raw, start), start)
    assert isa.can_encode(item, site) and isa.required_length(item, site) == 4
    moved = isa.relocate_instruction(item, site)
    assert moved == isa.disassemble(Image(fixup, site), site)
    for insn in (item, moved):
        assert {s.name for s in insn.depends_on} == {"pc", "xpsr"}
        assert {s.name for s in insn.modifies} == {"r0"}
        for carry, value in enumerate((zero, one)):
            flags = 0x90000000 | carry << 29
            assert _execute(insn.address, insn.original_data, flags) == (value, flags)


@pytest.mark.parametrize("condition,carry", [("cs", 1), ("cc", 0), ("hi", 1)])
@pytest.mark.parametrize("op,base", [("adc", 0x1008), ("sbc", 0x1007), ("rsc", 0xFF7)])
def test_arm_predicated_pc_immediate(tmp_path: Path, condition: str, carry: int, op: str, base: int) -> None:
    """The condition selects the only carry-in that can reach the operation."""
    isa = create_isa("armv7a")
    start, end = 0x1000, 0x234564
    operand = 0x2000 if op == "rsc" else 0
    raw = _assemble(tmp_path, isa.name, f"{op}{condition} r0,pc,#{operand}")
    image = Image(raw, start)
    item = isa.disassemble(image, start)
    assert isa.can_encode(item, end) and isa.required_length(item, end) == 4
    value = base + carry
    expected = _assemble(tmp_path, isa.name, f"movw{condition} r0,#{value}")
    assert isa.relocate_instruction(item, end) == isa.disassemble(Image(expected, end), end)
    targets = {base & ~1, (base + 1) & ~1}
    assert list(isa.iter_address_references(image, start, start + 1, targets)) == [(start, value & ~1)]
    for nzcv in range(16):
        status = nzcv << 28
        taken = (nzcv >> 1) & 1 == carry and (condition != "hi" or not nzcv & 4)
        result = (value if taken else 0xBEEF, status)
        assert _execute(start, raw, status) == _execute(end, expected, status) == result
    # LS may execute with either input carry, including when Z=1.
    both = _assemble(tmp_path, isa.name, f"{op}ls r0,pc,#{operand}")
    _reject(isa, isa.disassemble(Image(both, start), start), end)


@pytest.mark.parametrize("op,immediate,adjusted", [
    ("ands", 8, 8), ("eors", 8, 12), ("orrs", 4, 4), ("bics", 12, 12),
    ("adds", 8, 4), ("subs", 8, 12), ("rsbs", 8, 12),
    ("adcs", 8, 4), ("sbcs", 8, 12), ("rscs", 8, 12),
    ("tst", 8, 8), ("teq", 8, 12), ("cmp", 8, 12), ("cmn", 8, 4),
])
def test_arm_pc_immediate_flags(tmp_path: Path, op: str, immediate: int, adjusted: int) -> None:
    """All A5.2.3 forms with S=1 and a PC operand, including four flag-only compares."""
    isa = create_isa("armv7a")
    # Make the three rebased comparisons set Z. A copy would clear Z.
    start = {"teq": 0, "cmp": 0, "cmn": 0xFFFFFFF0}.get(op, 0x1000)
    end = start + 4
    compare = op in ("tst", "teq", "cmp", "cmn")
    prefix = op + (" pc,#" if compare else " r0,pc,#")
    raw = _assemble(tmp_path, isa.name, prefix + str(immediate))
    expected = _assemble(tmp_path, isa.name, prefix + str(adjusted))
    image = Image(raw, start)
    item = isa.disassemble(image, start)
    assert {s.name for s in item.depends_on} == {"pc", "xpsr"}
    writes = {"xpsr"} if compare else {"r0", "xpsr"}
    assert {s.name for s in item.modifies} == writes
    assert isa.can_encode(item, end) and isa.required_length(item, end) == 4
    assert isa.relocate_instruction(item, end) == isa.disassemble(Image(expected, end), end)
    for status in (0, 0xF0000000):
        assert _execute(start, raw, status) == _execute(end, expected, status)
    if compare:
        assert not list(isa.iter_address_references(image, start, start + 1, {0x1000, 0x1010, 8}))


@pytest.mark.parametrize("source,start,replacement,value", [
    ("ands r0,pc,#28", 0x1000, "movs r0,#8", 8),
    ("ands r0,pc,#0x80000000", 0x80001000, "movs r0,#0x80000000", 0x80000000),
    ("eors r0,pc,#8", 0x78, "movs r0,#136", 136),
    ("bics r0,pc,#64", 0x78, "movs r0,#128", 128),
    ("orrs r0,pc,#240", 0xFFFFFEF8, "mvns r0,#15", 0xFFFFFFF0),
])
def test_arm_pc_logical_flags_constant(
    tmp_path: Path, source: str, start: int, replacement: str, value: int,
) -> None:
    isa = create_isa("armv7a")
    end = 0x77443304
    raw = _assemble(tmp_path, isa.name, source)
    expected = _assemble(tmp_path, isa.name, replacement)
    item = isa.disassemble(Image(raw, start), start)
    assert isa.can_encode(item, end) and isa.required_length(item, end) == 4
    moved = isa.relocate_instruction(item, end)
    assert moved == isa.disassemble(Image(expected, end), end)
    assert {s.name for s in moved.depends_on} == {"xpsr"}
    assert {s.name for s in moved.modifies} == {"r0", "xpsr"}
    for status in (0, 0xF0000000):
        result, flags = _execute(start, raw, status)
        assert result == value
        assert _execute(end, expected, status) == (result, flags)


@pytest.mark.parametrize("op,start,end,wrong", [
    ("eors r0,pc,#8", 0x1000, 0x10F8, "eors r0,pc,#256"),  # Shifter carry.
    ("eors r0,pc,#0x80000000", 0x1000, 0x80001000, "eors r0,pc,#0,2"),
    ("ands r0,pc,#0x80000000", 0x1000, 0x80001000, "movs r0,#0,2"),
    ("orrs r0,pc,#4", 0x1000, 0x77443304, "movw r0,#0x100c"),
    ("adds r0,pc,#0x80000000", 0x7FFFFFF8, 0xFF8, "subs r0,pc,#0x1000"),  # Signed overflow.
    ("adds r0,pc,#0", 0x7FFFFFF8, 0x7FFFFFF4, "adds r0,pc,#4"),  # Signed overflow only.
    ("adds r0,pc,#0", 0xFFFFFFF8, 0xFFFFFFF4, "adds r0,pc,#4"),  # Arithmetic carry.
])
def test_arm_pc_immediate_unsafe_flags(tmp_path: Path, op: str, start: int, end: int, wrong: str) -> None:
    isa = create_isa("armv7a")
    raw = _assemble(tmp_path, isa.name, op)
    bad = _assemble(tmp_path, isa.name, wrong)
    _reject(isa, isa.disassemble(Image(raw, start), start), end)
    value, flags = _execute(start, raw, 0xF0000000)
    other, changed = _execute(end, bad, 0xF0000000)
    assert value == other and flags != changed


def test_arm_pc_immediate_field_aliases() -> None:
    """A5.2.3 op=10xx0 includes MOVW/MOVT and system words. MOV and MVN have no Rn."""
    for word in (0xE30F0004, 0xE34F0004, 0xE32F0004, 0xE36F0004, 0xE3AF0004, 0xE3EF0004,
                 0xE31F1004, 0xE35F1004, 0xF38F0004, 0xE3800004, 0xE78F0004, 0xE38FF004):
        assert not pc_alu(word)


@pytest.mark.parametrize("site,moved", [
    (0x2004, "adc r0,pc,#4"), (0x200C, "sbc r0,pc,#3"), (0xFFFFDFEC, "rsc r0,pc,#5"),
])
def test_arm_pc_carry_rebase(tmp_path: Path, site: int, moved: str) -> None:
    """ADC and the inverse SBC/RSC forms preserve two distinct input carry cases."""
    isa = create_isa("armv7a")
    start = 0x1000
    raw = _assemble(tmp_path, isa.name, "adc r0,pc,pc")
    expected = _assemble(tmp_path, isa.name, moved)
    original = isa.disassemble(Image(raw, start), start)
    assert isa.can_encode(original, site)
    item = isa.relocate_instruction(original, site)
    image = Image(expected, site)
    assert item == isa.disassemble(image, site)
    assert isa.can_encode(item, 0x2000)
    assert isa.relocate_instruction(item, 0x2000).original_data == _assemble(tmp_path, isa.name, "adc r0,pc,#8")
    assert list(isa.iter_address_references(image, site, site + 1, {0x2010, 0x2012})) == [(site, 0x2010)]
    for status in (0, 0xF0000000):
        assert _execute(start, raw, status) == _execute(site, expected, status)


@pytest.mark.parametrize("source,start", [
    ("mov r0,pc", 0xFFFC), ("movs r0,pc", 0xF8), ("bics r0,pc,r1", 0xF4),
    ("eors r0,pc,r1", 0xF8), ("cmp pc,r1", 0xF4), ("add r0,pc,r1,lsl #1", 0xF4),
    ("movs r0,pc,lsl #1", 0x8012FFF8), ("rrx r0,pc", 0xF8),
    ("adc r0,pc,pc", 0xF8), ("adc r0,pc,#4", 0xF8),
])
def test_arm_pc_immediate_rejection(tmp_path: Path, source: str, start: int) -> None:
    """Unencodable MOVW, lost shifter carry, or an operation without a swapped immediate."""
    isa = create_isa("armv7a")
    raw = _assemble(tmp_path, isa.name, source)
    _reject(isa, isa.disassemble(Image(raw, start), start), 0x77443300)


def test_arm_pc_arithmetic_flags_operand(tmp_path: Path) -> None:
    isa = create_isa("armv7a")
    raw = _assemble(tmp_path, isa.name, "adds r0,r1,pc,lsr #4")
    item = isa.disassemble(Image(raw, 0x1000), 0x1000)
    assert isa.can_encode(item, 0x1004)
    assert isa.relocate_instruction(item, 0x1004).original_data == raw
    raw = _assemble(tmp_path, isa.name, "adcs r0,pc,pc")
    item = isa.disassemble(Image(raw, 0x80001000), 0x80001000)
    _reject(isa, item, 0x2004)  # The proposed ADC #4 would drop the carry-out.


@pytest.mark.parametrize("rm", [13, 15])
def test_arm_immediate_shift_fields(rm: int) -> None:
    isa = create_isa("armv7a")
    for shift in range(128):
        data = (0xE1A00000 | shift << 5 | rm).to_bytes(4, "little")
        image = Image(data, 0x1000)
        item = isa.disassemble(image, image.base)
        reads = {"sp" if rm == 13 else "pc"} | ({"xpsr"} if shift == 3 else set())
        assert {s.name for s in item.depends_on} == reads
        assert {s.name for s in item.modifies} == {"r0"}
        assert isa.decode_flows(image, image.base).type is (Kind.ARITHMETIC if rm == 13 else Kind.PC_RELATIVE)
        if rm == 13:
            assert isa.can_encode(item, 0xFFC)
            assert isa.relocate_instruction(item, 0xFFC).original_data == data


def _alu_observer(
    pairs: list[tuple[int, int]], *, registers: tuple[int, ...] = (0xFFFFFFFF, 0x48476635),
) -> Callable[[int, bytes], list[tuple[int, int]]]:
    cpu = Uc(UC_ARCH_ARM, UC_MODE_ARM)
    # Unicorn can fetch the fallthrough even with a one-instruction limit.
    for page in {(pc + delta) & 0xFFFFF000 for pair in pairs for pc in pair for delta in (0, 4)}:
        cpu.mem_map(page, 4096)

    def observe(pc: int, raw: bytes) -> list[tuple[int, int]]:
        cpu.mem_write(pc, raw)
        cpu.ctl_remove_cache(pc, pc + 4)
        results = []
        for carry, reg in product((0, 1), registers):
            cpu.reg_write(arm_const.UC_ARM_REG_CPSR, 0x90000010 | carry << 29)
            cpu.reg_write(arm_const.UC_ARM_REG_R0, 0xDEADBEEF)
            cpu.reg_write(arm_const.UC_ARM_REG_R1, reg)
            cpu.emu_start(pc, (pc + 4) & 0xFFFFFFFF, count=1)
            results.append((cpu.reg_read(arm_const.UC_ARM_REG_R0), cpu.reg_read(arm_const.UC_ARM_REG_CPSR)))
        return results

    return observe


@pytest.mark.parametrize("opcode", range(16))
def test_arm_pc_shift_execution(opcode: int) -> None:
    """DDI 0406C.c A5.2.1. Check every shift field with PC on either side or both."""
    isa = create_isa("armv7a")
    pairs = [(0x1000, 0xFFC), (0x12FFF8, 0x77443304), (0x80001000, 0x1000), (0x1000, 0x1004)]
    observe = _alu_observer(pairs)
    flags = (1,) if opcode in (8, 9, 10, 11) else (0, 1)
    inputs = [(0, 15)] if opcode in (13, 15) else [(15, 15), (15, 1), (1, 15)]
    for s, (rn, rm), shift, (start, end) in product(flags, inputs, range(128), pairs):
        raw = (0xE0000000 | opcode << 21 | s << 20 | rn << 16 | shift << 5 | rm).to_bytes(4, "little")
        item = isa.disassemble(Image(raw, start), start)
        if isa.can_encode(item, end):
            moved = isa.relocate_instruction(item, end).original_data
            assert observe(start, raw) == observe(end, moved), (start, end, raw.hex(), moved.hex())


@pytest.mark.parametrize("op,start,conditions", [
    ("and", 0x1000, ("cc",)), ("bic", 0x1000, ("cs", "hi")),
    ("orr", 0x40001000, ("cs", "hi")), ("eor", 0x1000, ()),
])
def test_arm_rrx_copy(tmp_path: Path, op: str, start: int, conditions: tuple[str, ...]) -> None:
    """RRX shifts old bit 31 into bit 30 and replaces bit 31 with C."""
    isa = create_isa("armv7a")
    site = start + 0x80000000
    for cond in ("cc", "cs", "hi", "ls", ""):
        raw = _assemble(tmp_path, isa.name, f"{op}s{cond} r0,pc,pc,rrx")
        word = int.from_bytes(raw, "little")
        item = isa.disassemble(Image(raw, start), start)
        states = [nzcv << 28 for nzcv in range(16)]
        original = [_execute(start, raw, s) for s in states]
        same = [_execute(site, raw, s) for s in states] == original
        assert same == (cond in conditions)
        if same:
            assert isa.can_encode(item, site) and isa.required_length(item, site) == 4
            assert isa.relocate_instruction(item, site) == isa.disassemble(Image(raw, site), site)
            branch = _assemble(tmp_path, isa.name, f"{op}{cond} pc,pc,pc,rrx")
            transfer = isa.disassemble(Image(branch, start), start)
            assert isa.can_encode(transfer, site)
            assert isa.relocate_instruction(transfer, site) == isa.disassemble(Image(branch, site), site)
        else:
            _reject(isa, item, site)
        matches = [pc - start for pc in (site - 4, site, site + 4)
                   if [_execute(pc, raw, s) for s in states] == original]
        for first, last in ((site - 4, site + 4), (site + 4, site - 4)):
            expected = matches[0 if first < last else -1] if matches else None
            assert pc_copy_offset([(word, start)], first - start, last - start, 4) == expected


@pytest.mark.parametrize("opcode", [*range(13), 14])
def test_arm_pc_immediate_execution(opcode: int) -> None:
    """A5.2.3 and A5.2.4. Exercise every rotation with each immediate bit and mixed patterns."""
    isa = create_isa("armv7a")
    pairs = [(0x1000, 0x1004), (0x80001000, 0x1000), (0x1000, 0x77443304)]
    observe = _alu_observer(pairs)
    flags = (1,) if opcode in (8, 9, 10, 11) else (0, 1)
    patterns = (0, *(1 << bit for bit in range(8)), 0x55, 0xAA, 0xFF)
    for s, rot, byte, (start, end) in product(flags, range(16), patterns, pairs):
        word = 0xE20F0000 | opcode << 21 | s << 20 | rot << 8 | byte
        raw = word.to_bytes(4, "little")
        item = isa.disassemble(Image(raw, start), start)
        assert item.type is Kind.PC_RELATIVE
        if isa.can_encode(item, end):
            moved = isa.relocate_instruction(item, end).original_data
            assert observe(start, raw) == observe(end, moved), (start, end, raw.hex(), moved.hex())


def test_arm_reserved_shift_fields() -> None:
    isa = create_isa("armv7a")
    for word in (0xE1A0011F, 0xE1A00F11, 0xE1A1008F, 0xE1E1008F, 0xE11F100F, 0xE10F000F):
        assert not register_alu(word)
        image = Image(word.to_bytes(4, "little"), 0x1000)
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(image, image.base)
        assert list(isa.decode_range(image, image.base, image.base + 1)) == [None]
    assert not register_alu(0xF1A0008F)  # Same low bits in the unconditional encoding space.
    assert not pc_alu(0xF2AF0000) and not pc_alu(0xE1A0F00F)  # SIMD and a PC write.


@pytest.mark.parametrize("start,first,last,step", [
    (0x600000, 4, 44, 4), (0x600000, 0x3FFE0, 0x40020, 4), (0x600000, 0x3FFE0, 0x40020, 16),
    (0x7FFFFFF4, -16, 16, 4), (0xFFFFFFE4, -16, 24, 4),
])
def test_arm_pc_shift_search(start: int, first: int, last: int, step: int) -> None:
    """Compare the encoder and both search directions with execution at every word.

    When PC supplies both inputs the search must preserve all live outputs.
    TST, TEQ, CMP and CMN only expose the flags.
    """
    isa = create_isa("armv7a")
    candidates = range(first, last + step, step)
    observe = _alu_observer([(start, start + n) for n in candidates], registers=(0,))
    for opcode, shift in product((*range(13), 14), range(1, 128)):
        word = 0xE01F000F | opcode << 21 | shift << 5
        raw = word.to_bytes(4, "little")
        item = isa.disassemble(Image(raw, start), start)
        original = observe(start, raw)
        offsets = [n for n in candidates if observe(start + n, raw) == original]
        for n in candidates:
            if isa.can_encode(item, start + n):
                moved = isa.relocate_instruction(item, start + n).original_data
                assert (moved == raw) == (n in offsets)
                if moved != raw:
                    assert observe(start + n, moved) == original
            else:
                assert n not in offsets, (hex(word), n)
        assert pc_copy_offset([(word, start)], first, last, step) == (offsets[0] if offsets else None), hex(word)
        assert pc_copy_offset([(word, start)], last, first, step) == (offsets[-1] if offsets else None), hex(word)


@pytest.mark.parametrize("word", [0xE1A0008F, 0xE1A0008D], ids=["pc", "sp"])
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Capstone 6.0.0a11 rejects deprecated LSL operands")
def test_capstone_shifted_source(word: int) -> None:
    decoder = Cs(CS_ARCH_ARM, CS_MODE_ARM)
    decoder.detail = True
    insn = next(decoder.disasm(word.to_bytes(4, "little"), 0x1000, 1))
    assert not insn.illegal
