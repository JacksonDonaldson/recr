"""ARM DDI 0406C.c A8.7, A8.8.98–99, .107–108 and B3.17.2 CP15 selectors."""

from __future__ import annotations

from itertools import product
from pathlib import Path
from types import SimpleNamespace

from capstone import arm
import pytest

from ir import InstructionType
from isa import create_isa
from isa.cortex_m3.armv7a_system import valid_cp15
from test.isa.armv7a_manual import PROFILES, cp15_forms, cp15_selectors, encoded
from test.isa.manual_cases import BASE, Expectation, Image, check_encoding, check_placements
from test.isa.test_arm_manual import assembled


@pytest.mark.parametrize("profile", PROFILES)
def test_cp15_selectors(tmp_path: Path, profile: str) -> None:
    isa = create_isa(profile)
    rows = list(assembled(tmp_path, profile, cp15_forms(profile)))
    assert len({label.split()[0] for label, _ in rows}) == 159
    assert len({case.data for _, case in rows}) == 241
    check_placements((case for _, case in rows), (195, 0, 46))
    for label, case in rows:
        check_encoding(isa, label, case.data, case)
        instruction = isa.disassemble(Image(case.data, BASE), BASE)
        assert isa.accesses_system_state(instruction) and not isa.is_outlinable(instruction)
        assert instruction.context_dependent == (case.relocation == "fixed")


@pytest.mark.parametrize("profile", PROFILES)
def test_dtlb_can_change_instruction_fetch(profile: str) -> None:
    """B4.2.2 Table B4-36. Even a DTLB operation can invalidate a shared translation."""
    isa = create_isa(profile)
    for cond in ((14,) if profile == "armv7a_thumb" else (1, 14)):
        for crn, operations in ((7, (1, 2)), (8, (0, 1, 2))):
            for opc2 in operations:
                # CRm == c6. Contrast data cache maintenance with data TLB invalidation.
                word = cond << 28 | 0x0E002F16 | crn << 16 | opc2 << 5
                raw = encoded(profile, word)
                reads = "mem,r2,system" + (",xpsr" if cond != 14 else "")
                reason = "The data TLB may be unified with the instruction TLB." if crn == 8 else ""
                case = Expectation(raw, InstructionType.ARITHMETIC, "+", "fixed" if reason else "=",
                                   reads, "mem,system", reason)
                check_encoding(isa, hex(word), raw, case)
        for opcode in (0x0E082F76, 0x0E182F16):  # DTLBIMVAA is absent and DTLBIALL is write-only.
            for decode in (isa.disassemble, isa.decode_flows):
                with pytest.raises(ValueError):
                    decode(Image(encoded(profile, cond << 28 | opcode), BASE), BASE)


@pytest.mark.parametrize("profile", PROFILES)
def test_scr_can_change_translation(profile: str) -> None:
    """DDI 0406C.c B1.5.1 and B3.3.3. SCR.NS selects a different translation regime."""
    isa = create_isa(profile)
    for cond in ((14,) if profile == "armv7a_thumb" else (1, 14)):
        for read in (True, False):
            for selector in (0, 1, 2):  # SCR, SDER and NSACR.
                word = cond << 28 | 0x0E012F11 | read << 20 | selector << 5
                raw = encoded(profile, word)
                reads = ("system" if read else "r2,system") + (",xpsr" if cond != 14 else "")
                reason = "Secure and Non-secure TTBRs can differ." if not read and selector == 0 else ""
                case = Expectation(raw, InstructionType.ARITHMETIC, "+", "fixed" if reason else "=",
                                   reads, "r2" if read else "system", reason)
                check_encoding(isa, hex(word), raw, case)


@pytest.mark.parametrize("profile", PROFILES)
def test_cp15_reserved_or_wrong_direction(profile: str) -> None:
    isa = create_isa(profile)
    for name, access, word, _ in cp15_selectors():
        if len(access) == 1:
            # Attempt the opposite direction for each read- or write-only operation.
            raw = encoded(profile, word | ((access != "R") << 20))
            for decode in (isa.disassemble, isa.decode_flows):
                with pytest.raises(ValueError):
                    decode(Image(raw, BASE), BASE)


@pytest.mark.parametrize("profile", PROFILES)
def test_cp15_selector_space(profile: str) -> None:
    """Compare every CP15 transfer selector and direction with B3.17.2, before decoder filtering."""
    valid = {case.data for _, _, case in cp15_forms(profile)}
    for read in (False, True):
        for op1, crn, crm, op2 in product(range(8), range(16), range(16), range(8)):
            word = 0xEE002F10 | op1 << 21 | read << 20 | crn << 16 | op2 << 5 | crm
            raw = encoded(profile, word)
            insn = SimpleNamespace(id=arm.ARM_INS_MRC if read else arm.ARM_INS_MCR, bytes=raw)
            assert valid_cp15(insn, profile == "armv7a_thumb") == (raw in valid), hex(word)
        for op1, crm in product(range(16), repeat=2):
            word = 0xEC432F00 | read << 20 | op1 << 4 | crm
            raw = encoded(profile, word)
            insn = SimpleNamespace(id=arm.ARM_INS_MRRC if read else arm.ARM_INS_MCRR, bytes=raw)
            assert valid_cp15(insn, profile == "armv7a_thumb") == (raw in valid), hex(word)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("word", [
    0xEE10FF10, 0xEE01FF10,  # No CP15 MRC to APSR_nzcv or MCR from PC.
    0xEC522F0E, 0xEC5F2F0E, 0xEC53FF0E, 0xEC4F2F02, 0xEC43FF02,
    0xEE142F10, 0xEE172F90, 0xEE072F3D,  # c4 and retired c7 operations.
    0xEE102FD2, 0xEE1D2FB0, 0xEE1E2F12 | 0x40, 0xEC532F52,  # Reserved selectors.
    0xFE1D2F70, 0xFC532F0E, 0xEE1D2E70, 0xEC532E0E,  # MRC2, MRRC2 and wrong coprocessor.
])
def test_cp15_rejected_fields(profile: str, word: int) -> None:
    isa = create_isa(profile)
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError):
            decode(Image(encoded(profile, word), BASE), BASE)


@pytest.mark.parametrize("profile", PROFILES)
def test_cp15_register_fields(profile: str) -> None:
    """A32 allows SP. Only a read needs distinct core registers in the pair."""
    isa = create_isa(profile)
    for word, reads, writes in (
        (0xEE1DDF70, "system", "sp"), (0xEE0DDF50, "sp,system", "system"),
        (0xEC5D2F0E, "system", "r2,sp"), (0xEC53DF0E, "system", "r3,sp"),
        (0xEC4D2F2E, "r2,sp,system", "system"), (0xEC43DF2E, "r3,sp,system", "system"),
        (0xEC422F2E, "r2,system", "system"),
    ):
        raw = encoded(profile, word)
        if profile == "armv7a_thumb" and "sp" in reads + writes:
            for decode in (isa.disassemble, isa.decode_flows):
                with pytest.raises(ValueError):
                    decode(Image(raw, BASE), BASE)
        else:
            check_encoding(isa, hex(word), raw, Expectation(raw, InstructionType.ARITHMETIC, "+", "=", reads, writes))


@pytest.mark.parametrize("name", ("cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33"))
def test_no_cp15_on_m_profiles(name: str) -> None:
    isa = create_isa(name)
    for _, _, case in cp15_forms("armv7a_thumb"):
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(Image(case.data, BASE), BASE)
