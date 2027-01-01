"""ARMv7 PC-based stores, return addresses and transfer operand constraints."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from capstone import CS_ARCH_ARM, CS_MODE_MCLASS, CS_MODE_THUMB, Cs, arm
import pytest

from ir import Address, InstructionType as Kind
from isa import create_isa
from isa.armv7a import _valid_a32_encoding
from isa.cortex_m3.isa import _valid_operands, _valid_single_transfer
from test.isa.arm_manual import effects
from test.isa.manual_cases import BASE, Expectation, Image, check_encoding
from test.isa.test_arm_profiles import _assemble


_THUMB = ("armv7a_thumb", "cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33")


def _rejected(name: str, raw: bytes) -> None:
    isa, image = create_isa(name), Image(raw, BASE)
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError):
            decode(image, BASE)
    assert list(isa.decode_range(image, BASE, BASE + 1)) == [None]


@pytest.mark.parametrize("name", _THUMB)
@pytest.mark.parametrize("op", (0xF840, 0xF850, 0xF800, 0xF810, 0xF820, 0xF830, 0xF910, 0xF930))
def test_thumb_single_writeback(name: str, op: int) -> None:
    """DDI 0406C.c A8.8.62–89, .203, .206, .216. W cannot update Rt."""
    isa = create_isa(name)
    # Positive and negative pre- and post-index, then negative offset without writeback.
    for address in (0xF04, 0xD04, 0xB04, 0x904, 0xC04):
        for base in (3, 4):
            raw = (op | base).to_bytes(2, "little") + (0x3000 | address).to_bytes(2, "little")
            if address & 0x100 and base == 3:
                _rejected(name, raw)
                continue
            registers = {f"r{base}"}
            reads, writes = (registers | {"mem"}, {"r3"}) if op & 16 else (registers | {"r3"}, {"mem"})
            if address & 0x100:
                writes.update(registers)
            case = Expectation(raw, Kind.ARITHMETIC, "+", "=", ",".join(sorted(reads)), ",".join(sorted(writes)))
            check_encoding(isa, raw.hex(), raw, case)


@pytest.mark.parametrize("name", _THUMB)
@pytest.mark.parametrize("raw", [
    "0df1010f",  # ADD.W PC,SP,#1 must still honor Capstone's illegal flag.
    "4df804dd", "5df804db",  # STR/LDR SP with SP writeback, including the POP alias.
    "e2e90123", "e3e90123",  # STRD overlapping Rt or Rt2.
    "cfe90112", "c3e901d1",  # STRD base PC or source SP.
    "ffe80123", "7fe80123", "d3e90122",  # LDRD with PC writeback or repeated destinations.
    "c3f804f0", "03f804df", "13f804ff",  # STR PC, STRB SP and LDRB PC.
    "33f804db", "13f904db", "33f904db",  # LDRH, LDRSB, LDRSH into SP.
    "8fed010b", "8fed010a",  # VSTR through PC is A32-only (A8.8.413).
])
def test_thumb_rejects_unpredictable_transfer(name: str, raw: str) -> None:
    _rejected(name, bytes.fromhex(raw))


def test_thumb_pair_operands() -> None:
    """A8.8.72–73, .210. Exercise overlaps even if Capstone rejects the word first."""
    r2, r3, r4 = arm.ARM_REG_R2, arm.ARM_REG_R3, arm.ARM_REG_R4
    for kind in (arm.ARM_INS_LDRD, arm.ARM_INS_STRD):
        for base in (r2, r3, r4, arm.ARM_REG_PC):
            for right in (r2, r3, arm.ARM_REG_SP, arm.ARM_REG_PC):
                for wb in (True, False):
                    address = SimpleNamespace(mem=SimpleNamespace(base=base))
                    operands = [SimpleNamespace(reg=r2), SimpleNamespace(reg=right), address]
                    insn = SimpleNamespace(id=kind, size=4, operands=operands, bytes=b"\0" * 4, writeback=wb)
                    valid = right == r3 if kind == arm.ARM_INS_LDRD else right in (r2, r3) and base != arm.ARM_REG_PC
                    if wb and base in (r2, right, arm.ARM_REG_PC):
                        valid = False
                    assert _valid_operands(insn, m_class=False) == valid


@pytest.mark.parametrize("name", _THUMB)
def test_thumb_pair_without_writeback(name: str) -> None:
    """A8.8.72, .210. A base may also be data. A store may repeat the same register."""
    for data, reads, writes in (
        ("c2e90122", "r2", "mem"), ("c3e90123", "r2,r3", "mem"), ("d3e90123", "mem,r3", "r2,r3"),
    ):
        raw = bytes.fromhex(data)
        check_encoding(create_isa(name), data, raw, Expectation(raw, Kind.ARITHMETIC, "+", "=", reads, writes))


@pytest.mark.parametrize("raw", ["6de90445", "ede90445"])
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Capstone 6.0.0a11 flags pre-indexed STRD through SP")
def test_capstone_thumb_strd_sp(raw: str) -> None:
    decoder = Cs(CS_ARCH_ARM, CS_MODE_THUMB | CS_MODE_MCLASS)
    decoder.detail = True
    insn = next(decoder.disasm(bytes.fromhex(raw), BASE, 1))
    assert not insn.illegal


@pytest.mark.parametrize("name", _THUMB)
def test_thumb_strd_sp_writeback(tmp_path: Path, name: str) -> None:
    """DDI 0406C.c A8.8.210 T1. SP is a valid base, including pre-indexed writeback."""
    isa = create_isa(name)
    for offset, encoding in ((-16, "6de90445"), (16, "ede90445"), (-1020, "6de9ff45"), (1020, "ede9ff45")):
        source = f"strd r4,r5,[sp,#{offset}]!"
        expected = Expectation(bytes.fromhex(encoding), Kind.ARITHMETIC, "+", "=", "r4,r5,sp", "mem,sp", move=2)
        check_encoding(isa, source, _assemble(tmp_path, name, source), expected, rejected=(BASE + 1,))

    for first in (0xE96D, 0xE9ED):
        prefix = first.to_bytes(2, "little")
        for pair in (0xD5, 0x4D, 0xF5, 0x4F):
            _rejected(name, prefix + bytes((4, pair)))
        raw = prefix + bytes.fromhex("0044")
        check_encoding(isa, raw.hex(), raw, Expectation(raw, Kind.ARITHMETIC, "+", "=", "r4,sp", "mem,sp"))


@pytest.mark.parametrize("name", _THUMB)
def test_thumb_bl_exposes_pc(tmp_path: Path, name: str) -> None:
    """A BL to its continuation can materialize the original PC using MOV Rd,LR."""
    isa = create_isa(name)
    profile = "thumb" if name == "armv7a_thumb" else name.removeprefix("cortex_")
    raw = _assemble(tmp_path, name, "bl .+4\nmov r0,lr")
    assert raw[:4] == bytes.fromhex("00f000f8")
    assert {s.name for s in isa.disassemble(Image(raw, BASE), BASE + 4).depends_on} == {"lr"}
    case = effects(profile, "bl .+4").expectation(raw[:4], None)
    assert case.relocation == "fixed"
    check_encoding(isa, "bl .+4", raw[:4], case)


@pytest.mark.parametrize("name", _THUMB)
@pytest.mark.parametrize("base", [BASE, 0xFFFFFFC0])
def test_thumb_bl_cannot_move_onto_its_continuation(name: str, base: int) -> None:
    """BL .+64 may move by 56 or 58 bytes. A 60-byte move changes it to BL .+4."""
    isa = create_isa(name)
    raw = bytes.fromhex("00f01ef8")
    item = isa.disassemble(Image(raw, base), base)
    target = Address.absolute((base + 64) & 0xFFFFFFFF)
    assert item.flows_to[0] == target
    assert not isa.can_encode(item, base + 60)
    for action in (isa.required_length, isa.relocate_instruction):
        with pytest.raises(ValueError, match="continuation"):
            action(item, base + 60)
    for delta, data in ((56, "00f002f8"), (58, "00f001f8")):
        pc = base + delta
        assert isa.can_encode(item, pc) and isa.required_length(item, pc) == 4
        moved = isa.relocate_instruction(item, pc)
        assert moved.original_data == bytes.fromhex(data)
        assert moved.flows_to == [target, Address.absolute(pc + 4)]
        assert moved == isa.disassemble(Image(moved.original_data, pc), pc)
    # The untargeted outlining placeholder also has a zero displacement.
    placeholder = replace(isa.make_call_instruction(), address=base)
    assert isa.can_encode(placeholder, base + 60)
    placed = isa.relocate_instruction(placeholder, base + 60)
    assert placed.type == Kind.OUTLINE_RESULT_CALL and not placed.flows_to
    destination = Address.absolute(base + 4)
    assert isa.set_instruction_target(placed, destination).flows_to[0] == destination


@pytest.mark.parametrize("op,reads,writes,limit", [
    ("str r0", "pc,r0", "mem", 4095), ("strne r1", "pc,r1,xpsr", "mem", 4095),
    ("strb r3", "pc,r3", "mem", 4095), ("strh r4", "pc,r4", "mem", 255),
    ("strd r2,r3", "pc,r2,r3", "mem", 255),
    ("vstr s1", "d0,fpscr,pc", "fpscr,mem", 1020),
    ("vstr d2", "d2,fpscr,pc", "fpscr,mem", 1020),
])
def test_a32_store_literal(
    tmp_path: Path, op: str, reads: str, writes: str, limit: int,
) -> None:
    """A8.8.204, .207, .210, .217 and .413. Preserve PC + 8 + signed offset."""
    isa = create_isa("armv7a")

    def assemble(offset: int) -> bytes:
        return _assemble(tmp_path, isa.name, f".fpu vfpv3-d16\n{op},[pc,#{offset}]")

    raw = assemble(8)
    check_encoding(isa, op, raw, Expectation(raw, Kind.PC_RELATIVE, "+", assemble(-24).hex(), reads, writes))
    for sign in (1, -1):
        # Move from the opposite sign across zero to both endpoints.
        initial = sign * (limit % 4 - 8)
        raw = assemble(initial)
        item = isa.disassemble(Image(raw, BASE), BASE)
        assert not isa.is_outlinable(item)
        destination = BASE + initial - sign * limit
        assert isa.can_encode(item, destination) and isa.required_length(item, destination) == 4
        moved = isa.relocate_instruction(item, destination)
        assert moved.original_data == assemble(sign * limit)
        assert isa.literal_span(moved) == isa.literal_span(item)
        for bad in (destination - 4 * sign, destination + 2):
            assert not isa.can_encode(item, bad)
            with pytest.raises(ValueError):
                isa.required_length(item, bad)
            with pytest.raises(ValueError):
                isa.relocate_instruction(item, bad)


@pytest.mark.parametrize("op,reads", [
    ("str pc,[pc,#8]", "pc"), ("str pc,[r2,#8]", "pc,r2"), ("str r0,[pc,r1]", "pc,r0,r1"),
])
def test_a32_store_pc_value_is_fixed(tmp_path: Path, op: str, reads: str) -> None:
    """A8.8.204–205. Updating a displacement cannot preserve PCStoreValue or a register offset."""
    raw = _assemble(tmp_path, "armv7a", op)
    case = Expectation(raw, Kind.PC_RELATIVE, "+", "fixed", reads, "mem",
                       "The stored value or a dynamic base depends on this PC.")
    check_encoding(create_isa("armv7a"), op, raw, case)


def test_strd_immediate_ending_in_f() -> None:
    """A8.8.210 A1. An imm4L of 15 is not a use of PC as the offset register."""
    isa = create_isa("armv7a")
    for opcode in (0xE1C420FF, 0xE1E420FF, 0xE0C420FF):
        raw = opcode.to_bytes(4, "little")
        writes = "mem" if opcode == 0xE1C420FF else "mem,r4"
        check_encoding(isa, hex(opcode), raw, Expectation(raw, Kind.ARITHMETIC, "+", "=", "r2,r3,r4", writes))
    # Odd Rt, Rt2 = PC, writeback to Rt, Rt2 or PC, and Rm = PC in the register form.
    for opcode in (0xE1C430FF, 0xE1C4E0FF, 0xE1E220FF, 0xE1E320FF, 0xE0CF20FF, 0xE18420FF):
        _rejected("armv7a", opcode.to_bytes(4, "little"))


@pytest.mark.parametrize("kind", [arm.ARM_INS_LDRD, arm.ARM_INS_STRD])
def test_a32_pair_address_modes(kind: int) -> None:
    """A8.8.72–74 and .210–211, including encodings filtered before operand validation."""
    load = kind == arm.ARM_INS_LDRD
    for address in (0, 0x200000, 0x1000000, 0x1200000):
        for offset in (0x40000F, 0xF, 0x2, 0x3, 0x104):  # imm4L = 15, Rm = PC, R2, R3, reserved high bits.
            for base in range(16):
                for first in range(16):
                    word = (0xE08000D0 if load else 0xE08000F0) | address | offset | base << 16 | first << 12
                    insn = SimpleNamespace(id=kind, bytes=word.to_bytes(4, "little"), illegal=False, update_flags=False)
                    valid = first in range(0, 14, 2) and address != 0x200000 and offset in (0x40000F, 2, 3)
                    if load and offset in (first, first + 1):
                        valid = False
                    if address != 0x1000000 and base in (first, first + 1, 15):
                        valid = False
                    assert _valid_a32_encoding(insn) == valid, hex(word)


@pytest.mark.parametrize("op", [
    0xE5900004, 0xE5800004, 0xE5D00004, 0xE5C00004,  # LDR, STR, LDRB, STRB.
    0xE1D000B4, 0xE1C000B4, 0xE1D000D4, 0xE1D000F4,  # LDRH, STRH, LDRSB, LDRSH.
    0xE1C000D4, 0xE1C000F4,  # LDRD, STRD.
])
def test_a32_invalid_transfer(op: int) -> None:
    """A8.8.63–92 and .204–220. Writeback excludes PC or any transferred register."""
    split = op >> 24 == 0xE1
    indexed = op ^ (0x400000 if split else 0x2000000)
    bad = [indexed | 0x3200F]  # A register offset cannot be PC.
    if split:
        bad.append(indexed | 0x42100)  # Bits 11:8 are reserved in the register form.
    for address in (op | 1 << 21, op ^ 1 << 24, op ^ 0x1200000):  # Pre, post and unprivileged.
        bad.extend([address | 0xF2000, address | 0x22000])
        if op in (0xE1C000D4, 0xE1C000F4):
            bad.extend([address | 0x32000, address | 0x4E000])  # Overlap Rt2 or include PC in the pair.
        elif op not in (0xE5800004, 0xE5900004) or op == 0xE5900004 and address == op ^ 0x1200000:
            bad.append(address | 0x4F000)
    for word in bad:
        _rejected("armv7a", word.to_bytes(4, "little"))


def test_a32_single_offset_fields() -> None:
    """A8.8.81–83. The low nibble may encode 15 for an immediate, never for Rm."""
    for opcode in (0xE19420B0, 0xE0B420B0, 0xE1D420B0, 0xE0F420B0):
        for value in range(256):
            word = opcode | (value & 0xF0) << 4 | (value & 15)
            kind = arm.ARM_INS_LDRH if word >> 24 == 0xE1 else arm.ARM_INS_LDRHT
            insn = SimpleNamespace(id=kind, bytes=word.to_bytes(4, "little"), writeback=kind == arm.ARM_INS_LDRHT)
            assert _valid_single_transfer(insn, False) == (bool(opcode & 0x400000) or value < 15), hex(word)


@pytest.mark.parametrize("original,moved,target,thumb", [
    (0xE28FF010, 0xE24FF010, 24, False), (0xE28FF011, 0xE24FF00F, 24, True),
    (0x128FF013, 0x124FF00D, 26, True), (0x124FF001, 0x124FF021, 6, True),
    (0x124FF010, 0x124FF030, -8, False), (0xE24FF004, 0xE24FF024, 4, False),
])
def test_a32_adr_to_pc(original: int, moved: int, target: int, thumb: bool) -> None:
    """A8.8.12 and A2.3.2. ADR to PC branches through ALUWritePC, including interworking."""
    import unicorn
    from unicorn import arm_const as regs

    isa = create_isa("armv7a")
    raw = original.to_bytes(4, "little")
    conditional = original >> 28 == 1
    targets = f"{target},+" if conditional else str(target)
    reads = "pc,xpsr" if conditional else "pc"
    case = Expectation(raw, Kind.BRANCH, targets, moved.to_bytes(4, "little").hex(), reads, "pc")
    check_encoding(isa, hex(original), raw, case)
    image = Image(raw, BASE)
    addresses = {BASE + delta for delta in (4, target, target + 1)}
    assert list(isa.iter_control_flow_references(image, BASE, BASE + 1, addresses)) == [
        (BASE, flow.value) for flow in case.flows(BASE)
    ]
    assert not list(isa.iter_address_references(image, BASE, BASE + 1, addresses))
    item = isa.disassemble(image, BASE)
    for site in (BASE, BASE + 32):
        assert isa.can_encode(item, site)
        data = isa.relocate_instruction(item, site).original_data
        cpu = unicorn.Uc(unicorn.UC_ARCH_ARM, unicorn.UC_MODE_ARM)
        cpu.mem_map(BASE - 4096, 8192)
        cpu.mem_write(site, data)
        for taken in ((False, True) if conditional else (True,)):
            cpu.reg_write(regs.UC_ARM_REG_CPSR, 0x10 | (int(not taken) << 30))
            cpu.emu_start(site, site + 4, count=1)
            assert cpu.reg_read(regs.UC_ARM_REG_PC) == (BASE + target if taken else site + 4)
            assert bool(cpu.reg_read(regs.UC_ARM_REG_CPSR) & 32) == (thumb and taken)


@pytest.mark.parametrize("thumb", [False, True])
def test_a32_adr_pc_wrap_and_retarget(thumb: bool) -> None:
    isa = create_isa("armv7a")
    start = 0xFFFFFFF0
    raw = (0xE28FF010 | thumb).to_bytes(4, "little")
    item = isa.disassemble(Image(raw, start), start)
    assert item.flows_to == [Address.absolute(8)]
    assert isa.can_encode(item, 0)
    moved = isa.relocate_instruction(item, 0)
    assert moved.original_data == (0xE28FF000 | thumb).to_bytes(4, "little")
    assert moved.flows_to == item.flows_to
    destination = Address.absolute(0x22 if thumb else 0x20)
    patched = isa.set_instruction_target(moved, destination)
    assert patched.flows_to == [destination]
    assert patched.original_data == (0xE28FF01B if thumb else 0xE28FF018).to_bytes(4, "little")
    for target in (Address.unknown_local(), Address.absolute(33), Address.absolute(0x100000000),
                   Address.absolute(0x200000C), Address.absolute(0x414 if thumb else 34)):
        with pytest.raises(ValueError):
            isa.set_instruction_target(moved, target)
    if not thumb:
        # A plain B reaches the gap in ADR immediates, preserving ARM state.
        branch = isa.set_instruction_target(moved, Address.absolute(0x414))
        assert branch.original_data == bytes.fromhex("030100ea")
    assert isa.can_encode(moved, 1036)
    literal = isa.relocate_instruction(moved, 1036)
    assert literal.original_data == (0xE3A0F008 | thumb).to_bytes(4, "little")
    assert literal.flows_to == moved.flows_to


def test_a32_adr_pc_alignment() -> None:
    """The alignment check uses the rotated value. Rd other than PC can hold an arbitrary value."""
    for word in (0xE28FF002, 0xE24FF002, 0x128FF108):  # ROR(8,2) == 2
        raw = word.to_bytes(4, "little")
        _rejected("armv7a", raw)
        assert not list(create_isa("armv7a").iter_control_flow_references(
            Image(raw, BASE), BASE, BASE + 1, {BASE + 4, BASE + 6, BASE + 10},
        ))
    for word, target in ((0xE28FF402, BASE + 8 + 0x02000000), (0xE28F0002, BASE + 4)):
        item = create_isa("armv7a").disassemble(Image(word.to_bytes(4, "little"), BASE), BASE)
        assert item.flows_to == [Address.absolute(target)]


@pytest.mark.parametrize("op,size", [
    ("strb r0", 1), ("strh r0", 2), ("str r0", 4), ("strd r0,r1", 8),
    ("vstr s1", 4), ("vstr d2", 8),
])
def test_store_execution(tmp_path: Path, op: str, size: int) -> None:
    """Execute both placements and compare every byte around the store target."""
    import unicorn
    from unicorn import arm_const as arm

    isa = create_isa("armv7a")
    start = 0x1000
    raw = _assemble(tmp_path, isa.name, f".fpu vfpv3-d16\n{op},[pc,#120]")
    item = isa.disassemble(Image(raw, start), start)
    payload = bytes.fromhex("1122334455667788")
    for destination in (start, start + 256):
        assert isa.can_encode(item, destination)
        moved = isa.relocate_instruction(item, destination)
        cpu = unicorn.Uc(unicorn.UC_ARCH_ARM, unicorn.UC_MODE_ARM)
        cpu.mem_map(start, 4096)
        cpu.mem_write(destination, moved.original_data)
        cpu.reg_write(arm.UC_ARM_REG_C1_C0_2, 0xF << 20)
        cpu.reg_write(arm.UC_ARM_REG_FPEXC, 1 << 30)
        cpu.reg_write(arm.UC_ARM_REG_R0, int.from_bytes(payload[:4], "little"))
        cpu.reg_write(arm.UC_ARM_REG_R1, int.from_bytes(payload[4:], "little"))
        cpu.reg_write(arm.UC_ARM_REG_S1, int.from_bytes(payload[:4], "little"))
        cpu.reg_write(arm.UC_ARM_REG_D2, int.from_bytes(payload, "little"))
        cpu.emu_start(destination, destination + 4, count=1)
        expected = b"\0" * 8 + payload[:size] + b"\0" * (16 - size)
        assert bytes(cpu.mem_read(start + 120, 24)) == expected
