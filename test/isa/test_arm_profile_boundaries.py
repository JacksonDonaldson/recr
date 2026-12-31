"""ARM and Thumb execution-state, coprocessor and M33 Main Extension boundaries."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from ir import Address, InstructionType as Kind
from isa import create_isa
from test.isa.armv7a_manual import PROFILES, encoded
from test.isa.manual_cases import BASE, Expectation, Image, check_encoding, check_placements
from test.isa.test_arm_manual import Form, _assemble
from test.isa.test_arm_profiles import _assemble as assemble_one


_MICRO = ("cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33")


def _invalid(name: str, data: bytes) -> None:
    isa = create_isa(name)
    image = Image(data, BASE)
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError):
            decode(image, BASE)
    assert list(isa.decode_range(image, BASE, BASE + 1)) == [None]
    assert not list(isa.decode_control_flow_range(image, BASE, BASE + 1))


def write_preloads() -> list[tuple[str, Expectation]]:
    """DDI 0553A.e C2.4.107–108. W=1 is bit 5 of the leading halfword."""
    rows = []
    for source, word in (
        ("pldw [r2,#12]", 0xF8B2F00C), ("pldw [sp,#4095]", 0xF8BDFFFF),
        ("pldw [r2,#-16]", 0xF832FC10), ("pldw [sp,#-255]", 0xF83DFCFF),
        *((f"pldw [r2,r3,lsl #{shift}]", 0xF832F003 | shift << 4) for shift in range(4)),
    ):
        reads = "r2,r3" if "r3" in source else "sp" if "sp" in source else "r2"
        raw = encoded("armv7a_thumb", word)
        rows.append((source, Expectation(raw, Kind.ARITHMETIC, "+", "=", reads, "-")))
    return rows


@pytest.mark.parametrize("source", ["pldw [r2,#12]", "pldw [r2,#-16]", "pldw [r2,r3,lsl #2]"])
@pytest.mark.xfail(strict=True, raises=subprocess.CalledProcessError, reason="GAS 2.45 omits M33 PLDW")
def test_gas_m33_pldw(tmp_path: Path, source: str) -> None:
    assert assemble_one(tmp_path, "cortex_m33", source) == dict(write_preloads())[source].data


def test_m33_write_preload(tmp_path: Path) -> None:
    isa = create_isa("cortex_m33")
    rows = write_preloads()
    check_placements((case for _, case in rows), (8, 0, 0))
    # GNU as accepts the matching T32 mnemonic in the Multiprocessing
    # Extension. Assemble the Main Extension diagram on the M33 as well.
    forms = []
    for source, case in rows:
        assert assemble_one(tmp_path, "armv7a_thumb", source) == case.data
        word = int.from_bytes(case.data[2:] + case.data[:2], "little")
        forms.append(Form("m33", "pldw", "-", "-", "-", f".inst.w {word:#x}"))
        check_encoding(isa, source, case.data, case)
        for name in _MICRO[:-1]:
            _invalid(name, case.data)
    for abi in ("soft", "softfp", "hard"):
        assert _assemble(tmp_path, "m33", forms, abi=abi) == [case.data for _, case in rows]
    for word in (0xF8BFF00C, 0xF83FFC10, 0xF832F02D, 0xF832F02F):
        _invalid("cortex_m33", encoded("armv7a_thumb", word))


@pytest.mark.parametrize("name", (*_MICRO, *PROFILES))
def test_coprocessor_assignments(name: str) -> None:
    """DDI 0403E.e A2.6, 0553A.e B3.35, 0406C.c A2.9. No vendor CP is selected."""
    # CDP, LDC immediate and literal, MCR, MCRR, MRC, MRRC and STC, in
    # that order. Bit 28 selects the second form of each instruction.
    forms = (0xEE121003, 0xED921001, 0xED9F1001, 0xEE021013,
             0xEC421003, 0xEE121013, 0xEC521003, 0xED821001)
    state = "armv7a" if name == "armv7a" else "armv7a_thumb"
    for cp in range(16):
        if cp in (10, 11) or name in PROFILES and cp >= 14:
            continue  # Assigned FP, ARMv7-A Debug and system interfaces have their own inventories.
        for prefix in (0, 1 << 28):
            for form in forms:
                _invalid(name, encoded(state, form | prefix | cp << 8))


@pytest.mark.parametrize("name", PROFILES)
def test_jazelle_transfers(name: str) -> None:
    """A8.8.28. T1 excludes SP. Both forms need a real BX fallback register."""
    isa = create_isa(name)
    for rm in range(16):
        word = 0xF3C08F00 | rm << 16 if isa.thumb else 0xE12FFF20 | rm
        raw = encoded(name, word)
        if rm == 15 or isa.thumb and rm == 13:
            _invalid(name, raw)
            continue
        register = {13: "sp", 14: "lr"}.get(rm, f"r{rm}")
        case = Expectation(raw, Kind.BRANCH, "?", "=", f"{register},system,xpsr", "pc,system,xpsr")
        check_encoding(isa, "bxj " + register, raw, case)
        item = isa.disassemble(Image(raw, BASE), BASE)
        assert isa.accesses_system_state(item) and not isa.is_outlinable(item)
        assert isa.fallthrough_target(item) is None
        if isa.thumb:
            image = Image(bytes.fromhex("08bf") + raw, BASE - 2)  # IT EQ
            items = [isa.disassemble(image, address) for address in (BASE - 2, BASE)]
            isa.apply_decode_context(items)
            assert Address.absolute(BASE + 4) in items[1].flows_to
            assert not isa.can_encode(items[1], BASE + 8)


@pytest.mark.parametrize("source", ["vlldm r0", "vlstm r1", "mrs r0,msp_ns", "msr psp_ns,r1"])
def test_m33_secure_only_operands(tmp_path: Path, source: str) -> None:
    """C2.4.95–96 and .270–271. Secure banked state is outside the Non-secure profile."""
    raw = assemble_one(tmp_path, "cortex_m33", source)
    for name in _MICRO:
        _invalid(name, raw)
