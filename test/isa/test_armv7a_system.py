"""Exercise privileged ARMv7-A effects, transfers, status masks and predicates."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from capstone import arm
import pytest

from ir import Address, InstructionType
from isa import create_isa
from isa.cortex_m3.armv7a_system import valid_fp_status_transfer, valid_status_transfer
from isa.cortex_m3.isa import _valid_common_operands
from test.isa.armv7a_manual import PROFILES, encoded
from test.isa.armv7a_system import BANKED, SAVED, SRS_MODES, banked_word, system_forms
from test.isa.manual_cases import BASE, Image, check_encoding, check_placements
from test.isa.test_arm_manual import assembled


@pytest.mark.parametrize("profile", PROFILES)
def test_system_inventory(tmp_path: Path, profile: str) -> None:
    rows = list(assembled(tmp_path, profile, system_forms(profile)))
    thumb = profile == "armv7a_thumb"
    assert len({label.split()[0] for label, _ in rows}) == (15 if thumb else 19)
    assert len({label for label, _ in rows}) == (160 if thumb else 349)
    check_placements((case for _, case in rows), (147, 0, 13) if thumb else (294, 24, 31))
    isa = create_isa(profile)
    for label, case in rows:
        check_encoding(isa, label, case.data, case)
        item = isa.disassemble(Image(case.data, BASE), BASE)
        assert not isa.is_outlinable(item) and not isa.is_tail_return(item), label
        if "system" in case.reads:
            assert isa.accesses_system_state(item), label


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("rd", [0, 2])
def test_mrs_sees_system_controls(profile: str, rd: int) -> None:
    """B9.3.8. MRS can read CPSR.E and the interrupt mask changed by SETEND and CPSID."""
    isa = create_isa(profile)
    thumb = profile == "armv7a_thumb"
    mrs = encoded(profile, (0xF3EF8000 | rd << 8) if thumb else (0xE10F0000 | rd << 12))
    read = isa.disassemble(Image(mrs, BASE), BASE)
    assert {s.name for s in read.depends_on} == {"system", "xpsr"}
    assert isa.accesses_system_state(read)
    for data in (("58b6", "72b6") if thumb else ("000201f1", "80000cf1")):
        change = isa.disassemble(Image(bytes.fromhex(data), BASE), BASE)
        shared = set(change.modifies).intersection(read.depends_on)
        assert {s.name for s in shared} == {"system"}


@pytest.mark.parametrize("profile", PROFILES)
def test_exception_reserved_bits(profile: str) -> None:
    """B9.3.13–16, D16.2.1. Flip each parenthesized bit, leaving opcode, mode and immediate intact."""
    fields = (
        ((0xE9BDC000, 0, 16), (0xE82DC013, 5, 20), (0xF7F08000, 0, 12)) if profile == "armv7a_thumb"
        else ((0xF8BD0A00, 0, 16), (0xF96D0513, 5, 20), (0xE1600070, 8, 20))
    )
    for word, start, stop in fields:
        for bit in range(start, stop):
            raw = encoded(profile, word ^ (1 << bit))
            _invalid(profile, raw)
            if start == 0 and stop == 16:
                insn = SimpleNamespace(size=4, id=arm.ARM_INS_RFEIA, bytes=raw)
                assert not _valid_common_operands(insn, thumb=profile == "armv7a_thumb", m_class=False)
    if profile == "armv7a_thumb":
        smc = SimpleNamespace(size=4, id=arm.ARM_INS_SMC, bytes=encoded(profile, 0xF7F08000))
        assert not _valid_common_operands(smc, thumb=True, m_class=True)


def _invalid(name: str, raw: bytes) -> None:
    isa = create_isa(name)
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError):
            decode(Image(raw, BASE), BASE)
    assert list(isa.decode_range(Image(raw, BASE), BASE, BASE + 1)) == [None]


@pytest.mark.parametrize("profile", PROFILES)
def test_srs_bad_modes(profile: str) -> None:
    base = 0xE82DC000 if profile == "armv7a_thumb" else 0xF96D0500
    for mode in set(range(32)) - SRS_MODES:
        _invalid(profile, encoded(profile, base | mode))


@pytest.mark.parametrize("profile", PROFILES)
def test_mrs_msr_banked_fields(profile: str) -> None:
    for saved, valid in ((True, SAVED), (False, BANKED)):
        for read in (False, True):
            for selector in set(range(32)) - set(valid):
                raw = encoded(profile, banked_word(profile, read, saved, selector))
                _invalid(profile, raw)
                # Some reserved encodings never reach operand validation in Capstone.
                kind = arm.ARM_INS_MRS if read else arm.ARM_INS_MSR
                insn = SimpleNamespace(id=kind, bytes=raw, group=lambda feature: True)
                assert not valid_status_transfer(insn, profile == "armv7a_thumb")
            for reg in ((13, 15) if profile == "armv7a_thumb" else (15,)):
                _invalid(profile, encoded(profile, banked_word(profile, read, saved, 16, reg)))


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("a32,t32", [
    (0xF8BF0A00, 0xE9BFC000),  # RFE PC!
    (0xE12FFF2F, 0xF3CF8F00),  # BXJ PC
    (0xE12FF00F, 0xF38F8F00), (0xE10FF000, 0xF3EF8F00),  # MSR and MRS using PC.
    (0xE160F002, 0xF3928000),  # MSR SPSR without any field.
    (0xEEF8FA10, 0xEEF8FA10), (0xEEE1FA10, 0xEEE1FA10),  # Invalid VMRS and VMSR register.
    (0xEEE60A10, 0xEEE60A10), (0xEEE70A10, 0xEEE70A10),  # MVFR1 and MVFR0 are read-only.
])
def test_invalid_system_operands(profile: str, a32: int, t32: int) -> None:
    _invalid(profile, encoded(profile, a32 if profile == "armv7a" else t32))


@pytest.mark.parametrize("word", [
    0xF79FF103, 0xF792F10F,  # PLDW with PC as base or index.
    0x18F20001, 0xE8E20001,  # User LDM and STM with writeback.
    0xE8F28004, 0xE8DF8001,  # Exception return using the updated base or PC.
    0x11400070,  # Predicated HVC.
])
def test_invalid_a32_system(word: int) -> None:
    _invalid("armv7a", encoded("armv7a", word))


@pytest.mark.parametrize("word", [0xF3CD8F00, 0xF38D8F00, 0xF3EF8D00, 0xEEF1DA10, 0xEEE1DA10])
def test_thumb_system_rejects_sp(word: int) -> None:
    _invalid("armv7a_thumb", encoded("armv7a_thumb", word))


@pytest.mark.parametrize("profile", [*PROFILES, "cortex_m4", "cortex_m7", "cortex_m33"])
def test_fp_status_selectors(profile: str) -> None:
    """Check B9.3.21–22 and A7.7.246–247 independently of decoder filtering."""
    thumb, m_class = profile != "armv7a", profile.startswith("cortex")
    for read in (True, False):
        allowed = {1} if m_class else ({0, 1, 6, 7, 8} if read else {0, 1, 8})
        for selector in range(16):
            for core in (1, 13, 15):
                word = 0xEEE00A10 | read << 20 | selector << 16 | core << 12
                raw = encoded("armv7a_thumb" if thumb else "armv7a", word)
                insn = SimpleNamespace(id=arm.ARM_INS_VMRS if read else arm.ARM_INS_VMSR, bytes=raw)
                valid = selector in allowed and (core == 1 or core == 13 and not thumb
                                                or core == 15 and selector == 1 and read)
                assert valid_fp_status_transfer(insn, thumb, m_class) == valid, hex(word)


@pytest.mark.parametrize("name", ("cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33"))
def test_no_a_system_transfers_on_m_profiles(name: str) -> None:
    for word in (0xF7E08000, 0xF7F08000, 0xF3DE8F00, 0xE9BDC000, 0xE82DC013, 0xF3C48F00,
                 0xF8B2F00C, 0xF3E38330, 0xEEE80A10, 0xEEF80A10):
        _invalid(name, encoded("armv7a_thumb", word))


@pytest.mark.parametrize("raw", ["e0f70280", "58b6"])  # HVC and SETEND BE
def test_system_forbidden_in_it(raw: str) -> None:
    isa = create_isa("armv7a_thumb")
    binary = Image(bytes.fromhex("08bf" + raw), BASE)
    block = [isa.disassemble(binary, pc) for pc in (BASE, BASE + 2)]
    with pytest.raises(ValueError, match="IT"):
        isa.apply_decode_context(block)


@pytest.mark.parametrize("word", [0xE9BDC000, 0xF3DE8F00, 0xF3DE8F04])
def test_exception_return_it_position(word: int) -> None:
    """A predicated exception return may only occupy the final IT slot."""
    isa = create_isa("armv7a_thumb")
    raw = encoded("armv7a_thumb", word)
    for prefix in ("08bf", "04bf"):
        binary = Image(bytes.fromhex(prefix) + raw, BASE)
        block = [isa.disassemble(binary, pc) for pc in (BASE, BASE + 2)]
        if prefix == "04bf":
            with pytest.raises(ValueError, match="before the final"):
                isa.apply_decode_context(block)
        else:
            isa.apply_decode_context(block)
            item = block[1]
            assert item.type == InstructionType.RET and item.flows_to == [Address.absolute(BASE + 6)]
            assert item.context_dependent and not isa.can_encode(item, BASE + 4)
