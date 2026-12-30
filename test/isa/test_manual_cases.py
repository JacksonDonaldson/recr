"""Validate the evidence required for each manual placement decision."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pytest

from ir import Address
from test.isa.intel_manual import expectation
from test.isa.manual_cases import BASE, MOVE, check_placements


# Intel SDM vol. 2, Jcc 74 cb. The rel8 is relative to the next IP.
_JE = expectation(64, "JE rel8", "JE $+0x40", bytes.fromhex("743e"))


def test_manual_models_import_without_decoders() -> None:
    """Load the operand rules without the backends already imported by conftest."""
    models = (
        "test.isa.aarch64_manual", "test.isa.arm_manual", "test.isa.armv7a_manual",
        "test.isa.armv7a_system", "test.isa.armv7a_cp14", "test.isa.intel_manual", "test.isa.intel_extensions",
        "test.isa.mips_cases", "test.isa.powerpc_manual", "test.isa.riscv_manual",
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


@pytest.mark.parametrize("changes,message", [
    ({"data": b""}, "requires an encoding"),
    ({"move": 0}, "different PC"),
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
