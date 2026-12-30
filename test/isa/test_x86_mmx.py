"""Intel SDM vol. 2A §§2.1–2.2 and vol. 2B MMX register selectors."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
import subprocess

import pytest

from isa import create_isa
from test.isa.intel_encodings import TARGETS
from test.isa.intel_manual import expectation
from test.isa.manual_cases import BASE, Expectation, Image, check_encoding, check_prefixes


# In each of these RM forms the destination is ModR/M.reg. Only the XMM
# selector extends to 4 bits in 64-bit mode (SDM vol. 2A §2.2.1.2).
TRANSFERS = {
    "MOVDQ2Q": ("f2", 0xd6, "mm"), "MOVQ2DQ": ("f3", 0xd6, "xmm"),
    "CVTPD2PI": ("66", 0x2d, "mm"), "CVTPS2PI": ("", 0x2d, "mm"),
    "CVTTPD2PI": ("66", 0x2c, "mm"), "CVTTPS2PI": ("", 0x2c, "mm"),
    "CVTPI2PD": ("66", 0x2a, "xmm"), "CVTPI2PS": ("", 0x2a, "xmm"),
}


def transfers(bits: int, name: str) -> Iterator[tuple[str, Expectation]]:
    prefix, opcode, dest = TRANSFERS[name]
    for mm in range(8):
        for xmm in range(16 if bits == 64 else 8):
            if dest == "mm":
                reg, rm = mm, xmm
                asm = f"{name} mm{mm}, xmm{xmm}"
            else:
                reg, rm = xmm, mm
                asm = f"{name} xmm{xmm}, mm{mm}"
            rex = bytes([0x44]) if reg >= 8 else bytes([0x41]) if rm >= 8 else b""
            data = bytes.fromhex(prefix) + rex + bytes((0x0f, opcode, 0xc0 | (reg & 7) << 3 | (rm & 7)))
            yield asm, expectation(bits, asm, asm, data)


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("name", TRANSFERS)
def test_mmx_register_selectors(bits: int, name: str, tmp_path: Path) -> None:
    """Check the SDM field mapping with NASM, including unequal register numbers."""
    isa = create_isa(TARGETS[bits])
    cases = list(transfers(bits, name))
    source, output = tmp_path / "mmx.asm", tmp_path / "mmx.bin"
    source.write_text(f"bits {bits}\n" + "\n".join(label for label, _ in cases) + "\n")
    subprocess.run(["nasm", "-f", "bin", source, "-o", output], check=True)
    assert output.read_bytes() == b"".join(case.data for _, case in cases)
    for label, case in cases:
        assert case.relocation == "="
        check_encoding(isa, label, case.data, case)
        check_prefixes(isa, label, case.data)


# Legacy PEXTRW 0F C5 takes a register source. Only the separate
# 66 0F 3A 15 form can name a memory destination. The implicit store
# in MASKMOVQ/DQU leaves both ModR/M fields for registers.
REGISTER_ONLY = {
    "MOVDQ2Q": ("f20fd6", ""), "MOVQ2DQ": ("f30fd6", ""),
    "PEXTRW-mm": ("0fc5", "03"), "PEXTRW-xmm": ("660fc5", "03"),
    "MASKMOVQ": ("0ff7", ""), "MASKMOVDQU": ("660ff7", ""),
    "PMOVMSKB-mm": ("0fd7", ""), "PMOVMSKB-xmm": ("660fd7", ""),
}


def invalid_memory_forms(name: str) -> Iterator[bytes]:
    prefix, immediate = REGISTER_ONLY[name]
    for modrm in range(0xc0):
        # Include enough trailing bytes for any SIB, disp32 and imm8.
        yield bytes.fromhex(prefix) + bytes([modrm]) + bytes.fromhex(immediate) + bytes(6)


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("name", REGISTER_ONLY)
def test_mmx_register_only(bits: int, name: str) -> None:
    """SDM vol. 2A Tables 2-1 and 2-2. Memory is not an r/m alternative here."""
    isa = create_isa(TARGETS[bits])
    for raw in invalid_memory_forms(name):
        image = Image(raw, BASE)
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(image, BASE)
        assert list(isa.decode_range(image, BASE, BASE + 1)) == [None], raw.hex()
