"""RISC-V instruction listings by extension and XLEN."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

import pytest

from isa import create_isa
from isa.sleigher import SlaSpec
from test.isa.manual_cases import BASE, Image, check_encoding, check_names, goldens, lines
from test.isa.test_riscv import assemble, binutils, text_bytes


@dataclass(frozen=True)
class Form:
    extension: str
    width: str
    mnemonic: str
    assembly: str

    @property
    def key(self) -> str:
        return f"{self.extension}/{self.assembly.replace(' ', '_')}"


def _expand(line: str) -> list[Form]:
    label, operands = line.split(" | ")
    extension, width, *entries = label.split()
    result = []
    for mnemonic in entries:
        if operands.startswith("ORDER "):
            forms = [mnemonic + suffix + operands[5:] for suffix in ("", ".aq", ".rl", ".aqrl")]
        elif operands.endswith(",RM"):
            forms = [mnemonic + " " + operands[:-2] + mode for mode in ("rne", "rtz", "rdn", "rup", "rmm", "dyn")]
        else:
            forms = [mnemonic if operands == "-" else mnemonic + " " + operands]
        result.extend(Form(extension, width, mnemonic, asm) for asm in forms)
    return result


INDEX = [row for line in lines("riscv.txt") for row in _expand(line)]


def _assemble(path: Path, xlen: int, rows: list[Form]) -> list[bytes]:
    source = "".join((".option rvc\n" if r.extension == "C" else ".option norvc\n")
                     + r.assembly + "\n" for r in rows)
    try:
        obj = assemble(path, xlen, source, "h_zba_zbb_zbc_zbs")
        linked = path / "manual.elf"
        binutils("ld", "-m", f"elf{xlen}lriscv", "--no-relax", f"-Ttext={BASE:#x}",
                 "-e", "0", "-o", str(linked), str(obj))
    except subprocess.CalledProcessError as error:
        pytest.fail(error.stderr)
    data = text_bytes(linked)
    result = []
    offset = 0
    for row in rows:
        size = 2 if row.extension == "C" else 4
        result.append(data[offset:offset + size])
        offset += size
    assert offset == len(data)
    return result


# Entry and expanded form totals for RV32 and RV64, respectively.
TOTALS = {
    "I": ((41, 44), (53, 59)), "M": ((8, 8), (13, 13)), "A": ((11, 44), (22, 88)),
    "F": ((26, 91), (30, 115)), "D": ((26, 86), (32, 112)), "C": ((35, 36), (37, 41)),
    "Zifencei": ((1, 1), (1, 1)), "Zicsr": ((6, 12), (6, 12)),
    "Zba": ((3, 3), (8, 8)), "Zbb": ((18, 18), (24, 24)),
    "Zbc": ((3, 3), (3, 3)), "Zbs": ((8, 8), (8, 8)),
    "Priv": ((5, 8), (5, 8)), "H": ((12, 12), (15, 15)),
}


@pytest.mark.parametrize("xlen", [32, 64])
def test_riscv_manual_encodings(xlen: int, tmp_path: Path) -> None:
    isa = create_isa(f"riscv{xlen}")
    rows = [r for r in INDEX if r.width in ("both", str(xlen))]
    expected = goldens(isa.name)
    check_names({r.key for r in rows}, set(expected))
    check_names(set(TOTALS), {r.extension for r in rows})
    for extension, counts in TOTALS.items():
        group = [r.mnemonic for r in rows if r.extension == extension]
        assert (len(set(group)), len(group)) == counts[xlen == 64], extension
    encodings = _assemble(tmp_path, xlen, rows)
    assert len(set(encodings)) == len(rows)
    for row, raw in zip(rows, encodings, strict=True):
        check_encoding(isa, row.key, raw, expected[row.key])


FENCES = {"fence.tso": 0x8330000F, "hfence.vvma": 0x22B50073, "hfence.gvma": 0x62B50073}


@pytest.mark.parametrize("xlen", [32, 64])
@pytest.mark.parametrize("mnemonic", FENCES)
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Ghidra 12.2 lacks these fence encodings")
def test_stock_riscv_fences(xlen: int, mnemonic: str) -> None:
    isa = create_isa(f"riscv{xlen}")
    filename = "riscv.ilp32d.sla" if xlen == 32 else "riscv.lp64d.sla"
    spec = SlaSpec(isa.spec.path.with_name(filename))
    assert spec.resolve(FENCES[mnemonic].to_bytes(4, "little"), isa.context) is not None


@pytest.mark.parametrize("xlen", [32, 64])
@pytest.mark.parametrize("mnemonic", FENCES)
def test_riscv_fence_operands(xlen: int, mnemonic: str) -> None:
    isa = create_isa(f"riscv{xlen}")
    word = FENCES[mnemonic]
    for value in ([word] if mnemonic == "fence.tso" else [word, word & ~0x1FF8000, word | 0x1FF8000]):
        data = value.to_bytes(4, "little")
        item = isa.disassemble(Image(data, BASE), BASE)
        assert isa.spec.mnemonic(isa.spec.resolve(data, isa.context)) == mnemonic
        assert item.modifies == item.depends_on
        assert {s.name for s in item.modifies} >= {"ram", "csreg", "ra", "v31"}
        assert not isa.is_outlinable(item) and not isa.can_encode(item, BASE + 4)
    for bit in ((7, 12, 15, 20, 25, 28) if mnemonic == "fence.tso" else (7, 25, 28)):
        raw = (word ^ (1 << bit)).to_bytes(4, "little")
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(Image(raw, BASE), BASE)
