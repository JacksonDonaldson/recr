"""Thumb and ARM-state manual coverage, including the optional M-profile extensions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

from elftools.elf.elffile import ELFFile
import pytest

from isa import create_isa
from test.isa.cortex_m3_cases import GROUPS
from test.isa.manual_cases import BASE, Image, check_encoding, check_names, goldens, lines


# AAPCS float argument conventions do not change instruction decoding.
PROFILES = {
    "m3": ("cortex_m3", "cortex-m3", "softvfp", "t m"),
    "m4": ("cortex_m4", "cortex-m4", "softvfp", "t m dsp"),
    "m4f": ("cortex_m4", "cortex-m4", "fpv4-sp-d16", "t m dsp fp"),
    "m7": ("cortex_m7", "cortex-m7", "fpv5-d16", "t m dsp fp dp v5 v5d"),
    "m33": ("cortex_m33", "cortex-m33", "fpv5-sp-d16", "t m dsp fp v5 m33"),
    "thumb": ("armv7a_thumb", "cortex-a15", "vfpv4", "t dsp fp dp at"),
    "arm": ("armv7a", "cortex-a15", "vfpv4", "a fp dp"),
}


@dataclass(frozen=True)
class Form:
    group: str
    m: str
    a: str
    assembly: str

    @property
    def key(self) -> str:
        return f"{self.group}/{self.m}/{self.a}/{self.assembly.replace(' ', '_')}"


INDEX = [Form(*line.split(maxsplit=3)) for line in lines("arm.txt")]


def _assemble(path: Path, profile: str, rows: list[Form]) -> list[bytes]:
    name, cpu, fpu, _ = PROFILES[profile]
    mode = ".arm" if name == "armv7a" else ".thumb"
    instructions = [".syntax unified", mode, ".text"]
    for i, row in enumerate(rows):
        # End the IT block in the assembler, keeping just IT for the scalar decoder.
        assembly = row.assembly
        # GAS rejects the scalar spelling with -sp-d16. DDI 0403E.e
        # A7.7.241–242 encode lane 1 in bit 21 of the instruction.
        if "-sp-" in fpu and row.m in ("241", "242"):
            assembly = ".inst.w " + ("0xee200b10" if row.m == "241" else "0xee300b10")
        instructions.extend((".balign 4", f"i{i}:", assembly, f".size i{i}, .-i{i}"))
        if row.assembly.startswith("it "):
            instructions.append("nop" + row.assembly.split()[1])
    source, obj = path / "manual.s", path / "manual.o"
    source.write_text("\n".join(instructions) + "\n")
    subprocess.run(["arm-none-eabi-as", "-mcpu=" + cpu, "-mfpu=" + fpu, "-o", obj, source], check=True)
    with obj.open("rb") as stream:
        elf = ELFFile(stream)
        data = elf.get_section_by_name(".text").data()
        symbols = {s.name: s for s in elf.get_section_by_name(".symtab").iter_symbols()}
        result = []
        for i, row in enumerate(rows):
            symbol = symbols[f"i{i}"]
            start, size = symbol["st_value"], symbol["st_size"]
            assert size in (2, 4), row
            result.append(data[start:start + size])
        return result


TOTALS = {
    "m3": (146, 326), "m4": (215, 416), "m4f": (245, 485), "m7": (252, 569),
    "m33": (265, 522), "thumb": (246, 504), "arm": (266, 460),
}


def _forms(profile: str) -> list[Form]:
    return [r for r in INDEX if r.group in PROFILES[profile][3].split()]


def test_arm_manual_indexes() -> None:
    thumb = goldens("t32")
    keys = {r.key for r in INDEX if r.group != "a"}
    # Only M3 has no FP call clobbers.
    calls = {r.key for r in _forms("m3") if r.m in {"17", "18", "19", "178", "194"}}
    check_names(keys | {"m3/" + k for k in calls}, set(thumb))
    check_names({r.key for r in _forms("arm")}, set(goldens("arm")))
    excluded = {22, 30, 39, 40, 72, 73, 78, 80, 81, 87, 158}
    check_names({str(i) for i in range(1, 264) if i not in excluded}, {r.m for r in _forms("m7")})
    for profile, (entries, forms) in TOTALS.items():
        rows = _forms(profile)
        numbers = {r.a if profile in ("arm", "thumb") else r.m for r in rows}
        assert "-" not in numbers and len(numbers) == entries, profile
        assert len({r.key for r in rows}) == len(rows) == forms, profile


def test_m3_existing_corpus_coverage() -> None:
    corpus = {case.asm for group in GROUPS.values() for case in group}
    assert len(corpus) == 5695
    supplemental = {"add.w r8,sp,#255", "sub.w r8,sp,#255", "dbg #3", "csdb", "pssbb", "ssbb"}
    supplemental.update("it " + c for c in "eq ne cs cc mi pl vs vc hi ls ge lt gt le".split())
    check_names(supplemental, {r.assembly for r in _forms("m3")} - corpus)


@pytest.mark.parametrize("profile", PROFILES)
def test_arm_manual_encodings(tmp_path: Path, profile: str) -> None:
    isa = create_isa(PROFILES[profile][0])
    rows = _forms(profile)
    expected = goldens("arm" if profile == "arm" else "t32")
    encodings = _assemble(tmp_path, profile, rows)
    assert len(set(encodings)) == len(rows)
    for row, raw in zip(rows, encodings, strict=True):
        key = "m3/" + row.key if profile == "m3" and "m3/" + row.key in expected else row.key
        check_encoding(isa, row.key, raw, expected[key])


@pytest.mark.parametrize("raw", ["b2ee410a", "b3ee410a", "b2eec10a", "b3eec10a"])
def test_thumb_half_precision_conversions(raw: str) -> None:
    data = bytes.fromhex(raw)
    for target in ("cortex_m4", "cortex_m7", "cortex_m33", "armv7a_thumb"):
        isa = create_isa(target)
        item = isa.disassemble(Image(data, BASE), BASE)
        assert {s.name for s in item.depends_on} == {"d0", "d1", "fpscr"}
        assert {s.name for s in item.modifies} == {"d0", "fpscr"}
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(Image(data[:2], BASE), BASE)
    m3 = create_isa("cortex_m3")
    for decode in (m3.disassemble, m3.decode_flows):
        with pytest.raises(ValueError):
            decode(Image(data, BASE), BASE)
