"""Advanced SIMD encodings, register aliases and structure transfers in DDI 0406C.c A8.8."""

from __future__ import annotations

from pathlib import Path

import pytest

from binary.raw import RawBinary, Region
from ir import Function, InstructionType
from isa import create_isa
from test.isa.armv7a_manual import PROFILES, encoded, neon_forms
from test.isa.manual_cases import BASE, Expectation, Image, check_encoding, check_placements
from test.isa.test_arm_manual import assembled


@pytest.mark.parametrize("profile", PROFILES)
def test_neon_inventory(tmp_path: Path, profile: str) -> None:
    # Scalar or VFP-only sections are covered by the scalar inventory.
    scalar = {303, 306, 308, 309, 311, 312, 318, 332, 333, 343, 344, 345, 348, 349,
              356, 367, 368, 401, 412, 413}
    rows = list(assembled(tmp_path, profile, neon_forms(profile)))
    assert {int(label.split()[0]) for label, _ in rows} == set(range(277, 424)) - scalar
    assert len({label for label, _ in rows}) == 1296
    assert len({case.data for _, case in rows}) == 1288  # Immediate aliases and D-register permutations.
    check_placements((case for _, case in rows), (1296, 0, 0))
    isa = create_isa(profile)
    for label, case in rows:
        check_encoding(isa, label, case.data, case)
        item = isa.disassemble(Image(case.data, BASE), BASE)
        assert not isa.is_outlinable(item) and not item.context_dependent, label


@pytest.mark.parametrize("name", ("cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33"))
def test_neon_keeps_m_profile_restrictions(name: str) -> None:
    isa = create_isa(name)
    # Even the VFP VMOV.32 lane encodings in this inventory use D21.
    for _, _, case in neon_forms("armv7a_thumb"):
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(Image(case.data, BASE), BASE)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("a32,t32", [
    (0xF2221844, 0xEF221844), (0xF2230844, 0xEF230844), (0xF2220845, 0xEF220845),  # Odd Q register.
    (0xF3020F54, 0xFF020F54),  # VMAXNM requires ARMv8.
    (0xF42F070F, 0xF92F070F), (0xF40F070F, 0xF90F070F),  # PC base.
    (0xF462F20F, 0xF962F20F), (0xF442F10F, 0xF942F10F),  # D list extends beyond D31.
    (0xF4E2FE2F, 0xF9E2FE2F), (0xF3BF0B84, 0xFFBF0B84), (0xF3BF0BC4, 0xFFBF0BC4),
    (0xF422077F, 0xF922077F), (0xF4220F0F, 0xF9220F0F),  # Invalid alignment or type.
    (0xEEA0FB10, 0xEEA0FB10), (0xEE03FB10, 0xEE03FB10), (0xEE13FB10, 0xEE13FB10),  # PC transfer.
])
def test_neon_reserved_operands(profile: str, a32: int, t32: int) -> None:
    isa = create_isa(profile)
    raw = encoded(profile, a32 if profile == "armv7a" else t32)
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError):
            decode(Image(raw, BASE), BASE)


@pytest.mark.parametrize("word", (0xEEA0DB10, 0xEE03DB10, 0xEE13DB10))
def test_neon_sp_transfer(word: int) -> None:
    """A8.8.314, .341–342. A32 accepts SP and T32 excludes SP."""
    for profile in PROFILES:
        isa = create_isa(profile)
        raw = encoded(profile, word)
        if profile == "armv7a":
            reads, writes = {
                0xEEA0DB10: ("fpscr,sp", "d0,d1,fpscr"),
                0xEE03DB10: ("d3,fpscr,sp", "d3,fpscr"),
                0xEE13DB10: ("d3,fpscr", "fpscr,sp"),
            }[word]
            check_encoding(isa, hex(word), raw, Expectation(raw, InstructionType.ARITHMETIC, "+", "=", reads, writes))
        else:
            for decode in (isa.disassemble, isa.decode_flows):
                with pytest.raises(ValueError):
                    decode(Image(raw, BASE), BASE)


def test_neon_is_not_integer_pc_data() -> None:
    """The unconditional A32 encoding space overlaps ADR, MOV and MOVW without the cond bits."""
    isa = create_isa("armv7a")
    for raw in (bytes.fromhex("11008ff2"), bytes.fromhex("1100a0f3"), bytes.fromhex("540102f3")):
        item = isa.disassemble(Image(raw, BASE), BASE)
        assert item.type == InstructionType.ARITHMETIC
        assert not list(isa.iter_address_references(Image(raw, BASE), BASE, BASE + 1, {0x10, 0x2154, BASE + 24}))


@pytest.mark.parametrize("cached", [False, True])
def test_neon_does_not_supply_movt_highs(tmp_path: Path, cached: bool) -> None:
    """VABA.S8 shares bits 27:20 with MOVT. Only the conditional space supplies a high half."""
    isa = create_isa("armv7a")
    for prefix, wide in ((0xF, False), (0xE, True), (1, True)):
        raw = bytes.fromhex("8010a0e3") + (prefix << 28 | 0x034517BE).to_bytes(4, "little")
        if cached:
            path = tmp_path / "code.bin"
            path.write_bytes(raw)
            image = RawBinary(path, [Region(BASE, 0, len(raw), 5)])
        else:
            image = Image(raw, BASE)
        expected = [(BASE, 0x57BE0080)] if wide else []
        assert list(isa.iter_address_references(image, BASE, BASE + 8, {0x57BE0080})) == expected
        item = isa.disassemble(image, BASE + 4)
        assert isa._valid_outline_context(Function("sample", 0, BASE, 8), {BASE + 4: item}) == (not wide)
