"""Assemble RISC-V scalar cases for CPU and device tests without loading an ISA backend."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
import subprocess

from elftools.elf.elffile import ELFFile
import pytest

from test.isa.manual_cases import BASE, Expectation, check_names, lines
from test.isa.riscv_listing import scalar_listing
from test.isa.riscv_manual import moved_assembly, scalar_case


def binutils(command: str, *args: str) -> str:
    return subprocess.run(
        [f"riscv64-linux-gnu-{command}", *args], check=True,
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ).stdout


def assemble(path: Path, xlen: int, source: str, extensions: str = "", *, abi: str | None = None) -> Path:
    asm, obj = path / "fixture.s", path / "fixture.o"
    asm.write_text(".text\n.option norelax\n" + source)
    flags = [f"-mabi={abi}"] if abi else []
    binutils("as", f"-march=rv{xlen}gc{extensions}", *flags, "-mno-relax", "-o", str(obj), str(asm))
    return obj


def text_bytes(obj: Path, *, abi: str | None = None) -> bytes:
    with obj.open("rb") as stream:
        elf = ELFFile(stream)
        if abi is not None:
            assert elf.elfclass == (32 if abi.startswith("ilp32") else 64)
            assert elf["e_flags"] & 14 == {"d": 4, "f": 2}.get(abi[-1], 0), abi
        return elf.get_section_by_name(".text").data()


@dataclass(frozen=True)
class Form:
    extension: str
    width: str
    mnemonic: str
    assembly: str
    words: tuple[int, ...]

    @property
    def key(self) -> str:
        return f"{self.extension}/{self.assembly.replace(' ', '_')}"

    def data(self, xlen: int) -> bytes:
        word = self.words[0 if xlen == 32 else -1]
        return word.to_bytes(2 if self.extension == "C" else 4, "little")


def _expand(line: str) -> list[Form]:
    label, operands, words = line.split(" | ")
    extension, width, *entries = label.split()
    result = []
    for mnemonic, value in zip(entries, words.split(), strict=True):
        base = tuple(int(v, 16) for v in value.split("/"))
        if operands.startswith("ORDER "):
            # RV32/64G A listing, aq in bit 26 and rl in bit 25.
            forms = [(mnemonic + suffix + operands[5:], order << 25)
                     for suffix, order in (("", 0), (".aq", 2), (".rl", 1), (".aqrl", 3))]
        elif operands.endswith(",RM"):
            # F rounding-mode table. 101 and 110 are reserved.
            forms = [(mnemonic + " " + operands[:-2] + mode, code << 12)
                     for mode, code in zip(("rne", "rtz", "rdn", "rup", "rmm", "dyn"),
                                           (0, 1, 2, 3, 4, 7), strict=True)]
        else:
            forms = [(mnemonic if operands == "-" else mnemonic + " " + operands, 0)]
        result.extend(Form(extension, width, mnemonic, asm, tuple(w | bits for w in base))
                      for asm, bits in forms)
    return result


INDEX = [row for line in lines("riscv.txt") for row in _expand(line)]


def assemble_forms(path: Path, xlen: int, rows: list[Form], *, abi: str | None = None) -> list[bytes]:
    source = "".join((".option rvc\n" if r.extension == "C" else ".option norvc\n")
                     + r.assembly + "\n" for r in rows)
    try:
        obj = assemble(path, xlen, source, "h_zba_zbb_zbc_zbs", abi=abi)
        linked = path / "manual.elf"
        binutils("ld", "-m", f"elf{xlen}lriscv", "--no-relax", f"-Ttext={BASE:#x}",
                 "-e", "0", "-o", str(linked), str(obj))
    except subprocess.CalledProcessError as error:
        pytest.fail(error.stderr)
    data = text_bytes(linked, abi=abi)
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
    "I": ((41, 53), (53, 68)), "M": ((8, 8), (13, 13)), "A": ((11, 44), (22, 88)),
    "F": ((26, 91), (30, 115)), "D": ((26, 86), (32, 112)), "C": ((35, 39), (37, 43)),
    "Zifencei": ((1, 1), (1, 1)), "Zicsr": ((6, 12), (6, 12)),
    "Zba": ((3, 3), (8, 8)), "Zbb": ((18, 18), (24, 24)),
    "Zbc": ((3, 3), (3, 3)), "Zbs": ((8, 8), (8, 8)),
    "Priv": ((5, 8), (5, 8)), "H": ((12, 12), (15, 15)),
}


def assembled_cases(tmp_path: Path, xlen: int, *, abi: str | None = None) -> Iterator[tuple[str, Expectation]]:
    rows = [r for r in INDEX if r.width in ("both", str(xlen))]
    assert len({r.key for r in rows}) == len(rows)
    listing = scalar_listing(xlen)
    check_names(set(listing), set(TOTALS))
    check_names(set(listing), {r.extension for r in rows})
    for extension, counts in TOTALS.items():
        group = [r.mnemonic for r in rows if r.extension == extension]
        check_names(listing[extension], set(group))
        assert (len(set(group)), len(group)) == counts[xlen == 64], extension
    encodings = assemble_forms(tmp_path, xlen, rows, abi=abi)
    moved_rows = [replace(r, assembly=moved_assembly(r.assembly)) for r in rows]
    relocated = assemble_forms(tmp_path, xlen, moved_rows, abi=abi)
    assert len(set(encodings)) == len(rows)
    for row, raw, moved in zip(rows, encodings, relocated, strict=True):
        expected = scalar_case(row.assembly, row.data(xlen), moved)
        assert raw == expected.data, row.key
        yield row.key, expected
