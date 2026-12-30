"""Check ARMv7-A CP14 selectors, state and word addressing limits."""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from capstone import CS_ARCH_ARM, CS_MODE_ARM, CS_MODE_THUMB, Cs, arm
import pytest

from ir import InstructionType as Kind
from isa import create_isa
from isa.armv7a import literal_displacement_limit
from isa.cortex_m3.armv7a_cp14 import valid_cp14
from isa.cortex_m3.encoding import pc_data_displacement_range
from test.isa.armv7a_cp14 import cp14_forms, memory_forms, register_forms
from test.isa.armv7a_manual import PROFILES, encoded
from test.isa.manual_cases import BASE, Expectation, Image, check_encoding, check_placements
from test.isa.test_arm_manual import assembled
from test.isa.test_arm_profiles import _assemble


@pytest.mark.parametrize("profile", PROFILES)
def test_cp14_inventory(tmp_path: Path, profile: str) -> None:
    isa = create_isa(profile)
    rows = list(assembled(tmp_path, profile, cp14_forms(profile)))
    assert len({label.split()[0] for label, _ in rows}) == 112
    assert len({case.data for _, case in rows}) == len(rows)
    check_placements((case for _, case in rows), (227, 2, 0) if isa.thumb else (227, 4, 2))
    for label, case in rows:
        check_encoding(isa, label, case.data, case)
        item = isa.disassemble(Image(case.data, BASE), BASE)
        assert isa.accesses_system_state(item) and not isa.is_outlinable(item)
        if case.relocation not in ("=", "fixed"):
            op = "ldc" if "ldc " in label else "stc"
            disp = -44 if "#-12" in label else -20
            moved = _assemble(tmp_path, profile, f"{op} p14,c5,[pc,#{disp}]")
            assert moved.hex() == case.relocation


def test_cp14_conditions() -> None:
    """A32 predicates add a flag input while preserving access type and literal targets."""
    isa = create_isa("armv7a")
    for name, asm, case in cp14_forms("armv7a"):
        for cond in range(14):
            data = case.data[:3] + bytes([case.data[3] & 15 | cond << 4])
            reads = case.reads if "xpsr" in case.reads else case.reads + ",xpsr"
            relocation = case.relocation
            if relocation not in ("=", "fixed"):
                relocation = relocation[:6] + f"{cond:x}" + relocation[7:]
            predicated = replace(case, data=data, reads=reads, relocation=relocation)
            check_encoding(isa, f"{name} {asm} cond={cond}", data, predicated)


def _reject(profile: str, words: list[int]) -> None:
    isa = create_isa(profile)
    for word in words:
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(Image(encoded(profile, word), BASE), BASE)


@pytest.mark.parametrize("profile", PROFILES)
def test_cp14_selector_space(profile: str) -> None:
    """Check every register selector and direction before Capstone filtering."""
    valid = {case.data for _, _, case in register_forms(profile)}
    thumb = profile == "armv7a_thumb"
    for read in (False, True):
        for op1, crn, crm, op2 in product(range(8), range(16), range(16), range(8)):
            word = 0xEE002E10 | op1 << 21 | read << 20 | crn << 16 | op2 << 5 | crm
            raw = encoded(profile, word)
            insn = SimpleNamespace(id=arm.ARM_INS_MRC if read else arm.ARM_INS_MCR, bytes=raw)
            assert valid_cp14(insn, thumb) == (raw in valid), hex(word)
        for op, crm in product(range(16), repeat=2):
            word = 0xEC432E00 | read << 20 | op << 4 | crm
            raw = encoded(profile, word)
            insn = SimpleNamespace(id=arm.ARM_INS_MRRC if read else arm.ARM_INS_MCRR, bytes=raw)
            assert valid_cp14(insn, thumb) == (raw in valid), hex(word)


@pytest.mark.parametrize("profile", PROFILES)
def test_cp14_address_modes(profile: str) -> None:
    """Check every allocated P/U/W combination with the smallest and largest immediates."""
    isa = create_isa(profile)
    # A8.8.55–56 and .198. Valid P:U:W encodings with Rn = PC.
    modes = (4, 6) if isa.thumb else (2, 4, 6)
    for load, pc, mode, imm8 in product((False, True), (False, True), range(1, 8), (0, 255)):
        base = 15 if pc else 1
        word = 0xEC005E00 | (mode >> 1) << 23 | (mode & 1) << 21 | load << 20 | base << 16 | imm8
        if pc and (mode not in modes or isa.thumb and not load):
            _reject(profile, [word])
            continue
        image = Image(encoded(profile, word), BASE)
        item = isa.disassemble(image, BASE)
        assert isa.decode_flows(image, BASE).type == item.type == (Kind.PC_RELATIVE if pc else Kind.ARITHMETIC)
        rn = "pc" if pc else "r1"
        assert {s.name for s in item.depends_on} == {rn, "system"} | ({"mem"} if load else set())
        written = {"system"} | (set() if load else {"mem"}) | ({rn} if mode & 1 else set())
        assert {s.name for s in item.modifies} == written
        if pc:
            offset = {2: 0, 4: -4 * imm8, 6: 4 * imm8}[mode]
            target = BASE + (4 if isa.thumb else 8) + offset
            assert isa.literal_span(item) == (target, target + 4)
            assert isa.can_encode(item, BASE + 32) == (mode != 2 and abs(offset - 32) <= 1020)
            if isa.thumb:
                assert pc_data_displacement_range(int.from_bytes(image.data, "little"), 4) == (-1020, 1020)
            else:
                assert literal_displacement_limit(word) == (0 if mode == 2 else 1020)
        else:
            assert isa.can_encode(item, BASE + 32)
            assert isa.relocate_instruction(item, BASE + 32).original_data == image.data


@pytest.mark.parametrize("profile", PROFILES)
def test_cp14_register_directions(profile: str) -> None:
    isa = create_isa(profile)
    words = {case.data for _, _, case in register_forms(profile)}
    for raw in words:
        opposite = bytearray(raw)
        opposite[0 if isa.thumb else 2] ^= 16
        if bytes(opposite) not in words:
            for decode in (isa.disassemble, isa.decode_flows):
                with pytest.raises(ValueError):
                    decode(Image(bytes(opposite), BASE), BASE)


@pytest.mark.parametrize("profile", PROFILES)
def test_cp14_fields(profile: str) -> None:
    isa = create_isa(profile)
    _reject(profile, [
        0xEE10FE10, 0xEE10FE15, 0xEE00FE15, 0xEEF0FE10,  # PC or flags outside DBGDSCRint.
        0xEE102E12, 0xEE142E10, 0xEE172E90, 0xEE182E10,  # Reserved or implementation-specific.
        0xEE302E10, 0xEE502E10, 0xEED22E10, 0xEEF12E11,  # Trace, unallocated, invalid CRn or CRm.
        0xEE102D10, 0xEE102E00, 0xFE102E10, 0xFE002E15,  # CP13, CDP, MRC2 and MCR2.
        0xEC522E01, 0xEC5F2E01, 0xEC53FE01, 0xEC532E00, 0xEC532E11, 0xFC532E01,
        0xED916E00, 0xED915D00, 0xEDD15E00, 0xEDC15E00, 0xFD915E00, 0xFD815E00,
        0xEDBF5E00, 0xEDAF5E00, 0xEC3F5E00, 0xEC2F5E00,  # No PC writeback.
    ])
    for word, reads, writes in (
        (0xEE10DE10, "system", "sp"), (0xEE00DE15, "sp,system", "system"),
        (0xEC5D2E02, "system", "r2,sp"), (0xEC53DE01, "system", "r3,sp"),
    ):
        if isa.thumb:
            _reject(profile, [word])
        else:
            raw = encoded(profile, word)
            check_encoding(isa, hex(word), raw, Expectation(raw, Kind.ARITHMETIC, "+", "=", reads, writes))


def test_cp14_thumb_pc_forms() -> None:
    _reject("armv7a_thumb", [0xEC9F5E29, 0xEC8F5E29, 0xED8F5E03, 0xED0F5E03])


@pytest.mark.parametrize("profile", PROFILES)
def test_cp14_literals(profile: str) -> None:
    """A32 uses PC+8, T32 uses Align(PC+4,4). An option is never an offset."""
    isa = create_isa(profile)
    for _, asm, case in memory_forms(profile):
        if case.kind != Kind.PC_RELATIVE:
            continue
        offset = 0 if "{" in asm else -12 if "#-" in asm else 12
        for origin in (0, BASE, 0xFFFFFFF8):
            pc = origin + (2 if isa.thumb else 0)
            start = (origin + (4 if isa.thumb else 8) + offset) & 0xFFFFFFFF
            image = Image(case.data, pc)
            item = isa.disassemble(image, pc)
            assert item.type == isa.decode_flows(image, pc).type == Kind.PC_RELATIVE
            assert isa.literal_span(item) == (start, start + 4)
            for delta in (-2, 0, 2, 4, 40):
                at = (start + delta) & 0xFFFFFFFF
                want = [(pc, at)] if delta in (0, 2) else []
                assert list(isa.iter_literal_references(image, pc, pc + 1, {at})) == want
            if not offset:
                # A generic imm12 rewrite with these displacements would
                # still select CP14, silently changing the option and address.
                for delta in (0xE00, 0xE28):
                    dest = (pc - delta) & 0xFFFFFFFF
                    assert not isa.can_encode(item, dest)
                    with pytest.raises(ValueError):
                        isa.relocate_instruction(item, dest)
                    with pytest.raises(ValueError):
                        isa.required_length(item, dest)
                continue
            for disp, half in product((-1024, -1020, 0, 1020, 1024), (0, 2) if isa.thumb else (0,)):
                dest = (origin + offset - disp + half) & 0xFFFFFFFF
                assert isa.can_encode(item, dest) == (abs(disp) <= 1020)
                if abs(disp) > 1020:
                    with pytest.raises(ValueError):
                        isa.relocate_instruction(item, dest)
                    with pytest.raises(ValueError):
                        isa.required_length(item, dest)
                    continue
                moved = isa.relocate_instruction(item, dest)
                assert isa.required_length(item, dest) == 4
                opcode = 0xED1F5E00 if asm.startswith("ldc") else 0xED0F5E00
                assert moved.original_data == encoded(profile, opcode | (disp >= 0) << 23 | abs(disp) // 4)
                assert isa.literal_span(moved) == (start, start + 4)


@pytest.mark.parametrize("profile", ("cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33"))
def test_no_cp14_on_m_profiles(profile: str) -> None:
    isa = create_isa(profile)
    image = Image(encoded("armv7a_thumb", 0xED9F5E03), BASE)
    assert not list(isa.iter_address_references(image, BASE, BASE + 1, {BASE + 16}))
    for _, _, case in cp14_forms("armv7a_thumb"):
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(Image(case.data, BASE), BASE)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("word,writeback", [(0xEC925E29, False), (0xECA25E01, True)])
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Capstone 6a11 inverts LDC/STC P=0 writeback")
def test_stock_cp14_writeback(profile: str, word: int, writeback: bool) -> None:
    decoder = Cs(CS_ARCH_ARM, CS_MODE_ARM if profile == "armv7a" else CS_MODE_THUMB)
    decoder.detail = True
    insn = next(decoder.disasm(encoded(profile, word), BASE, 1))
    assert insn.writeback == writeback
    assert (arm.ARM_REG_R2 in insn.regs_access()[1]) == writeback
