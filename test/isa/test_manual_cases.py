"""Validate the evidence required for each manual placement decision."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pytest

from ir import Address, InstructionType
from isa import create_isa
from test.isa.intel_manual import expectation
from test.isa.manual_cases import BASE, DIRECTORY, MOVE, Expectation, check_encoding, check_placements
from test.isa.riscv_manual import scalar_case


# Intel SDM vol. 2, Jcc 74 cb. The rel8 is relative to the next IP.
_JE = expectation(64, "JE rel8", "JE $+0x40", bytes.fromhex("743e"))


def test_manual_models_import_without_decoders() -> None:
    """Load the operand rules without the backends already imported by conftest."""
    models = (
        "test.isa.aarch64_manual", "test.isa.arm_manual", "test.isa.armv7a_manual",
        "test.isa.armv7a_system", "test.isa.armv7a_cp14", "test.isa.intel_manual", "test.isa.intel_extensions",
        "test.isa.intel_vector_system",
        "test.isa.mips_cases", "test.isa.powerpc_manual", "test.isa.powerpc_assembly", "test.isa.riscv_manual",
        "test.isa.riscv_compressed", "test.isa.riscv_listing", "test.gpu.riscv_states",
    )
    subprocess.run([
        sys.executable, "-c",
        "import importlib, sys\n"
        "for name in ('isa', 'gpu', 'capstone', 'unicorn'):\n"
        "    sys.modules[name] = None\n"
        "for model in sys.argv[1:]:\n"
        "    importlib.import_module(model)\n",
        *models,
    ], check=True, cwd=Path(__file__).resolve().parents[2])


def test_coverage_summary() -> None:
    """The documented total counts the placement partition once per listed run."""
    guide = (DIRECTORY / "README.md").read_text()
    table = guide.split("## Coverage by profile", 1)[1].split("| Target |", 1)[1].split("\n\n", 1)[0]
    rows = [line.strip("| ").split(" | ") for line in table.splitlines()[2:]]
    assert len(rows) == len({row[0] for row in rows})
    total = [0, 0, 0, 0]
    for name, runs, entries, *numbers, link in rows[:-1]:
        cases, copies, fixups, fixed = (int(n.replace(",", "")) for n in numbers)
        assert 0 < int(entries.replace(",", "")) <= cases and int(runs) > 0, name
        assert cases == copies + fixups + fixed and min(copies, fixups, fixed) >= 0, name
        assert (DIRECTORY / link.split("](")[1].removesuffix(")")).is_file(), name
        for i, count in enumerate((cases, copies, fixups, fixed)):
            total[i] += count * int(runs)
    assert rows[-1][0] == "**Total**"
    assert rows[-1][3:7] == [f"{n:,}" for n in total]


@pytest.mark.parametrize("changes,message", [
    ({"data": b""}, "requires an encoding"),
    ({"move": 0}, "different PC"),
    ({"address_bits": 0}, "width"),
    ({"move": 1 << 32, "address_bits": 32}, "different PC"),
    ({"relocation": "fixed", "reason": " "}, "requires a reason"),
    ({"reason": "range error"}, "movable instruction"),
    ({"relocation": ""}, "original instruction length"),
    ({"relocation": "0f841a000000"}, "original instruction length"),
    ({"relocation": "743e"}, "must change the encoding"),
])
def test_incomplete_placement_evidence(changes: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        replace(_JE, **changes)


def test_manual_placement_partition() -> None:
    # Intel SDM vol. 2, NOP and UD2. An invalid-opcode fault exposes its IP.
    nop = expectation(64, "NOP", "NOP", b"\x90")
    trap = expectation(64, "UD2", "UD2", b"\x0f\x0b")
    cases = (nop, _JE, trap)
    check_placements(cases, (1, 1, 1))
    with pytest.raises(AssertionError):
        check_placements(cases, (1, 0, 2))
    assert _JE.relocation == "741e"
    for pc in (BASE, BASE + MOVE):
        assert _JE.flows(pc) == (Address.absolute(BASE + 64), Address.absolute(pc + 2))


@pytest.mark.parametrize("target,bits", [
    ("x86", 32), ("x86_64", 64), ("riscv32", 32), ("riscv64", 64), ("aarch64", 64),
])
def test_manual_wraparound(target: str, bits: int) -> None:
    """Move a branch across zero. Its taken target stays fixed while fallthrough advances."""
    if target.startswith("x86"):
        case = _JE
    elif target.startswith("riscv"):
        case = scalar_case("beq a0,a1,.+64", bytes.fromhex("6300b504"), bytes.fromhex("6300b502"))
    else:
        # Arm DDI 0602 B.cond, imm19 = 16 then 8, condition NE.
        case = Expectation(bytes.fromhex("01020054"), InstructionType.BRANCH, "64,+",
                           "01010054", "nzcv,pc", "pc")
    origin = (1 << bits) - len(case.data)
    case = replace(case, address_bits=bits)
    assert case.flows(origin, origin=origin) == (Address.absolute(64 - len(case.data)), Address.absolute(0))
    check_encoding(create_isa(target), target, case.data, case, origin=origin)
