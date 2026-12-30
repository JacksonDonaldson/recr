"""Power ISA instruction forms across the classic System V and ELF targets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

from elftools.elf.elffile import ELFFile
import pytest

from isa import create_isa
from test.isa.manual_cases import check_encoding, check_names, check_placements, lines
from test.isa.powerpc_manual import expectation
from test.isa.test_powerpc import cases
from test.powerpc_toolchain import assemble

SUFFIXES = {"-": ("",), "oe": ("", ".", "o", "o."), "rc": ("", "."), "lk": ("", "l")}
ALIASES = {
    "li": "addi", "lis": "addis", "nop": "ori",
    "ba": "b", "bca": "bc", "cmpw": "cmp", "cmpd": "cmp", "cmplw": "cmpl", "cmpld": "cmpl",
    "cmpwi": "cmpi", "cmpdi": "cmpi", "cmplwi": "cmpli", "cmpldi": "cmpli",
    "mflr": "mfspr", "mfctr": "mfspr", "mfxer": "mfspr",
    "mtlr": "mtspr", "mtctr": "mtspr", "mtxer": "mtspr", "lwsync": "sync", "ptesync": "sync",
}


@dataclass(frozen=True)
class Form:
    wide: bool
    format: str
    entry: str
    assembly: str

    @property
    def key(self) -> str:
        return f"{self.format}/{self.assembly.replace(' ', '_')}"


def _expand(line: str) -> list[Form]:
    label, operands = line.split(" | ")
    width, fmt, variants, *names = label.split()
    result = []
    for name in names:
        args = ["" if operands == "-" else " " + operands]
        if "BO" in operands:
            # CR false/true, CTR nonzero/zero, both, and unconditional.
            # BCCTR cannot decrement its target register.
            options = (4, 12, 20) if name == "bcctr" else (0, 2, 4, 8, 10, 12, 16, 18, 20)
            args = [" " + operands.replace("BO", str(bo)) for bo in options]
        for suffix in SUFFIXES[variants]:
            op = name + suffix
            if op in ("bal", "bcal"):
                op = op[:-2] + "la"
            result.extend(Form(width == "64", fmt, ALIASES.get(name, name), op + arg) for arg in args)
    return result


INDEX = [row for line in lines("powerpc.txt") for row in _expand(line)]
WORDS = dict(line.split() for line in lines("powerpc.words"))


def _assemble(path: Path, target: str, rows: list[Form]) -> bytes:
    source = "\n".join(r.assembly for r in rows) + "\n"
    if target != "elfv1":
        return assemble(path, target, source)
    asm, obj = path / "manual.s", path / "manual.o"
    asm.write_text(".abiversion 1\n.text\n" + source)
    subprocess.run(["powerpc64-linux-gnu-as", "-a64", "-mbig", "-many", "-o", obj, asm], check=True)
    with obj.open("rb") as stream:
        elf = ELFFile(stream)
        assert elf.header["e_flags"] & 3 == 1
        return elf.get_section_by_name(".text").data()


@pytest.mark.parametrize("wide", [False, True])
def test_powerpc_manual_index(wide: bool) -> None:
    rows = [r for r in INDEX if wide or not r.wide]
    entries = {r.entry for r in rows}
    check_names({r.key for r in INDEX}, set(WORDS))
    assert len(WORDS) == len(lines("powerpc.words"))
    assert (len(entries), len(rows)) == ((209, 404) if wide else (165, 331))

    # Map every existing assembler spelling, including aliases and OE/Rc
    # suffixes, then account for the entries outside its state table.
    mapping = {r.assembly.split()[0]: r.entry for r in rows}
    covered = {mapping[asm.split()[0]] for asm, *_ in cases(wide)}
    supplements = {"b", "bc", "bclr", "bcctr", "sc", "tw", "twi", "mfocrf", "mtocrf", "fre", "frsqrtes"}
    if wide:
        supplements.update(("td", "tdi"))
    check_names(supplements, entries - covered)


@pytest.mark.parametrize("target", ["ppc32", "elfv1", "ppc64", "ppc64le"])
def test_powerpc_manual_encodings(tmp_path: Path, target: str) -> None:
    isa = create_isa("ppc64" if target == "elfv1" else target)
    rows = [r for r in INDEX if target != "ppc32" or not r.wide]
    data = _assemble(tmp_path, target, rows)
    assert len(data) == 4 * len(rows)
    assert len({data[i:i + 4] for i in range(0, len(data), 4)}) == len(rows)
    examples = [expectation(row.assembly, WORDS[row.key], target, move=32) for row in rows]
    check_placements(examples, (278, 10, 43) if target == "ppc32" else (346, 10, 48))
    for i, (row, case) in enumerate(zip(rows, examples, strict=True)):
        check_encoding(isa, row.key, data[4 * i:4 * i + 4], case)
