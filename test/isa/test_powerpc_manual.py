"""Power ISA instruction forms across the classic System V and ELF targets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from isa import create_isa
from test import powerpc_toolchain
from test.isa.manual_cases import Expectation, check_encoding, check_names, check_placements, lines
from test.isa.powerpc_assembly import assemble_gnu
from test.isa.powerpc_manual import TARGETS, expectation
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


def assembled_cases(path: Path, target: str) -> list[tuple[str, Expectation]]:
    rows = [r for r in INDEX if target != "ppc32" or not r.wide]
    if target.endswith("_elfv1"):
        data = assemble_gnu(path, target, ((r.assembly, WORDS[r.key]) for r in rows), alignment=4)
    else:
        data = assemble(path, target, "\n".join(r.assembly for r in rows) + "\n")
    assert len(data) == 4 * len(rows)
    assert len({data[i:i + 4] for i in range(0, len(data), 4)}) == len(rows)
    cases = [(r.assembly, expectation(r.assembly, WORDS[r.key], target, move=32)) for r in rows]
    for i, (label, case) in enumerate(cases):
        assert data[4 * i:4 * i + 4] == case.data, label
    return cases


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


@pytest.mark.parametrize("target", TARGETS)
def test_powerpc_manual_encodings(tmp_path: Path, target: str) -> None:
    isa = create_isa(target.removesuffix("_elfv1"))
    cases = assembled_cases(tmp_path, target)
    check_placements((case for _, case in cases), (278, 10, 43) if target == "ppc32" else (346, 10, 48))
    for label, case in cases:
        check_encoding(isa, label, case.data, case)


@pytest.mark.parametrize("field", ["machine", "class", "order", "sysv", "elfv2"])
def test_classic_object_header(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    # Give assemble() a real object with just one mismatched header field.
    target = {"sysv": "ppc32", "elfv2": "ppc64le"}.get(field, "ppc64")
    actual = {"class": "ppc32", "order": "ppc64le"}.get(field, target)
    obj = powerpc_toolchain.build(tmp_path, actual, "nop\n", "wrong.o", "-c")
    raw = bytearray(obj.read_bytes())
    if field == "machine":
        raw[18:20] = (18).to_bytes(2, "big")  # EM_PPC instead of EM_PPC64.
    elif field == "class":
        raw[18:20] = (21).to_bytes(2, "big")
        raw[36:40] = (2).to_bytes(4, "big")
    elif field == "sysv":
        raw[36:40] = (1).to_bytes(4, "big")
    elif field == "elfv2":
        raw[48:52] = (1).to_bytes(4, "little")
    obj.write_bytes(raw)
    monkeypatch.setattr(powerpc_toolchain, "build", lambda *args: obj)
    with pytest.raises(ValueError, match=f"expected PowerPC object for {target}"):
        assemble(tmp_path, target, "nop\n")
