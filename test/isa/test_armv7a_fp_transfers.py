"""ARM DDI 0406C.c A8.8.50, .332, .344–345 and .412 floating-point transfers."""

from __future__ import annotations

from pathlib import Path

import pytest

from ir import InstructionType as Kind
from isa import create_isa
from test.isa.armv7a_manual import PROFILES, encoded, fp_legacy_forms, fp_pc_forms
from test.isa.manual_cases import BASE, Expectation, Image, check_encoding, check_placements
from test.isa.test_arm_manual import assembled
from test.isa.test_arm_profiles import _assemble
from test.isa.test_armv7a_transfers import _rejected


_FP_PROFILES = (*PROFILES, "cortex_m4", "cortex_m7", "cortex_m33")


@pytest.mark.parametrize("profile", _FP_PROFILES)
def test_fp_legacy_inventory(tmp_path: Path, profile: str) -> None:
    isa = create_isa(profile)
    mode = "armv7a" if profile == "armv7a" else "armv7a_thumb"
    forms = list(fp_legacy_forms(mode))
    assert len({case.data for _, _, case in forms}) == 30
    check_placements((case for _, _, case in forms), (30, 0, 0))
    for _, source, case in forms:
        raw = _assemble(tmp_path, profile, source)
        check_encoding(isa, source, raw, case)
        item = isa.disassemble(Image(raw, BASE), BASE)
        assert not isa.is_outlinable(item)
        assert isa.literal_span(item) is None


def test_a32_fp_pc_inventory(tmp_path: Path) -> None:
    isa = create_isa("armv7a")
    rows = list(assembled(tmp_path, isa.name, fp_pc_forms()))
    assert len({case.data for _, case in rows}) == 40
    check_placements((case for _, case in rows), (0, 12, 28))
    for label, case in rows:
        check_encoding(isa, label, case.data, case)
        assert not isa.is_outlinable(isa.disassemble(Image(case.data, BASE), BASE))


@pytest.mark.parametrize("profile", _FP_PROFILES)
def test_fp_multiple_invalid(profile: str) -> None:
    """DDI 0406C.c A8.8.332 and .412 and DDI 0403E.e A7.7.235 and .258."""
    mode = "armv7a" if profile == "armv7a" else "armv7a_thumb"
    for load in (0, 1):
        for suffix in (0x0A01, 0x0B02, 0x0B03, 0x0B20, 0x0B21):
            for prefix in (0xEC8F0000, 0xECAF0000, 0xED2F0000):  # IA, IA!, DB!
                if profile != "armv7a" or prefix != 0xEC8F0000:
                    _rejected(profile, encoded(mode, prefix | load << 20 | suffix))
        for suffix in (0x0A00, 0x0B00, 0x0B01, 0x0B22, 0x0A21, 0xFB05, 0x40FB04):
            # An odd imm8 restricts the list to D0-D15. D31 cannot start a two-element list.
            _rejected(profile, encoded(mode, 0xEC810000 | load << 20 | suffix))
    if mode == "armv7a_thumb":
        for _, _, case in fp_legacy_forms(mode):
            _rejected("cortex_m3", case.data)


@pytest.mark.parametrize("profile", _FP_PROFILES)
@pytest.mark.parametrize("pair", [False, True])
def test_vmov_pair_registers(profile: str, pair: bool) -> None:
    """A8.8.344–345. Core destinations are distinct. A repeated core source is allowed."""
    isa = create_isa(profile)
    mode = "armv7a" if profile == "armv7a" else "armv7a_thumb"
    suffix = 0xA10 if pair else 0xB10
    _rejected(profile, encoded(mode, 0xEC522000 | suffix))
    for word, reads, writes in (
        (0xEC422000, "fpscr,r2", "d0,fpscr"), (0xEC532000, "d0,fpscr", "fpscr,r2,r3"),
    ):
        raw = encoded(mode, word | suffix)
        check_encoding(isa, hex(word | suffix), raw, Expectation(raw, Kind.ARITHMETIC, "+", "=", reads, writes))
    if pair:
        for word in (0xEC432A3F, 0xEC532A3F):  # S31:S32 runs off the end of the bank.
            _rejected(profile, encoded(mode, word))


@pytest.mark.parametrize("word,size", [
    (0xEC9F0B08, 32), (0xEC8F0B08, 32), (0xEC9F0A20, 128), (0xEC8F0A20, 128),
    (0xECDF0B20, 128), (0xECCF0B20, 128), (0xEC9F0B21, 128), (0xEC8F0B03, 8),
])
def test_a32_fp_pc_span(word: int, size: int) -> None:
    """Count transferred registers, excluding the extra FLDMX/FSTMX writeback word."""
    isa = create_isa("armv7a")
    for pc in (BASE, 0xFFFFFFD0, 0xFFFFFFFC):
        image = Image(encoded(isa.name, word), pc)
        item = isa.disassemble(image, pc)
        start = (pc + 8) & 0xFFFFFFFF
        assert isa.literal_span(item) == (start, start + size)
        halves = [(start + d) & 0xFFFFFFFF for d in range(0, size, 2)]
        targets = {*halves, start - 2, (start + size) & 0xFFFFFFFF}
        assert list(isa.iter_data_references(image, pc, pc + 1, targets)) == [(pc, d, True) for d in halves]
        for target in (halves[0], halves[-1]):
            assert list(isa.iter_literal_references(image, pc, pc + 1, {target})) == [(pc, target)]
        assert not list(isa.iter_literal_references(image, pc, pc + 1, {(start + size) & 0xFFFFFFFF}))


@pytest.mark.parametrize("word,op,reg", [
    (0xEC9F0A01, "vldr", "s0"), (0xEC8F0A01, "vstr", "s0"),
    (0xEC9F0B02, "vldr", "d0"), (0xEC8F0B02, "vstr", "d0"),
    (0xEC9F0B03, "vldr", "d0"), (0xEC8F0B03, "vstr", "d0"),
])
def test_fp_one_register_literal(tmp_path: Path, word: int, op: str, reg: str) -> None:
    """One-register VLDMIA/VSTMIA has the same word accesses as VLDR/VSTR without writeback."""
    import unicorn
    from unicorn import arm_const as regs

    isa = create_isa("armv7a")
    raw = encoded(isa.name, word)
    item = isa.disassemble(Image(raw, BASE), BASE)
    for delta in (-1024, 1024):
        assert not isa.can_encode(item, BASE + delta)
        for action in (isa.required_length, isa.relocate_instruction):
            with pytest.raises(ValueError):
                action(item, BASE + delta)
    for delta in (0, -1020, 1020):
        site = BASE + delta
        assert isa.can_encode(item, site) and isa.required_length(item, site) == 4
        moved = isa.relocate_instruction(item, site)
        if delta:
            expected = _assemble(tmp_path, isa.name, f".fpu vfpv3-d16\n{op} {reg},[pc,#{-delta}]")
            assert moved.original_data == expected
            assert isa.literal_span(moved) == isa.literal_span(item)
        cpu = unicorn.Uc(unicorn.UC_ARCH_ARM, unicorn.UC_MODE_ARM)
        cpu.mem_map(BASE - 4096, 8192)
        cpu.mem_write(site, moved.original_data)
        cpu.mem_write(BASE + 8, b"abcdefghijklmnop")
        cpu.reg_write(regs.UC_ARM_REG_C1_C0_2, 0xF << 20)
        cpu.reg_write(regs.UC_ARM_REG_FPEXC, 1 << 30)
        cpu.reg_write(regs.UC_ARM_REG_D0, 0x8877665544332211)
        cpu.emu_start(site, site + 4, count=1)
        result = (cpu.reg_read(regs.UC_ARM_REG_D0), bytes(cpu.mem_read(BASE + 8, 16)))
        if delta == 0:
            original = result
        else:
            assert result == original
