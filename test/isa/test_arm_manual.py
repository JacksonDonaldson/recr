"""Thumb and ARM-state manual coverage, including the optional M-profile extensions."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
import subprocess

from elftools.elf.elffile import ELFFile
import pytest

from ir import InstructionType
from isa import create_isa
from recompiler.arm_target import elf_arm_abi
from test.isa.arm_manual import Effects, effects
from test.isa.cortex_m3_cases import GROUPS
from test.isa.manual_cases import BASE, Expectation, Image, check_encoding, check_names, check_placements, lines


PROFILES = {
    "m3": ("cortex_m3", "cortex-m3", "softvfp", "t m"),
    "m4": ("cortex_m4", "cortex-m4", "softvfp", "t m dsp"),
    "m4f": ("cortex_m4", "cortex-m4", "fpv4-sp-d16", "t m dsp fp"),
    "m7": ("cortex_m7", "cortex-m7", "fpv5-d16", "t m dsp fp dp v5 v5d"),
    "m7sp": ("cortex_m7", "cortex-m7", "fpv5-sp-d16", "t m dsp fp v5"),
    "m33": ("cortex_m33", "cortex-m33", "fpv5-sp-d16", "t m dsp fp v5 m33"),
    "thumb": ("armv7a_thumb", "cortex-a15", "vfpv4", "t dsp fp dp at"),
    "arm": ("armv7a", "cortex-a15", "vfpv4", "a fp dp"),
}


@dataclass(frozen=True)
class Form:
    group: str
    m: str
    a: str
    thumb_bytes: str
    arm_bytes: str
    assembly: str

    @property
    def key(self) -> str:
        return f"{self.group}/{self.m}/{self.a}/{self.assembly.replace(' ', '_')}"


INDEX = [Form(*line.split(maxsplit=5)) for line in lines("arm.txt")]


def _assemble(
    path: Path, profile: str, rows: list[Form], *, neon: bool = False, abi: str | None = None,
) -> list[bytes]:
    name, cpu, fpu, _ = PROFILES[profile]
    if abi == "soft":
        fpu = "softvfp"
    if neon:
        fpu = "neon-vfpv4"
    if abi is None:
        abi = "soft" if fpu == "softvfp" else "softfp"
    mode = ".arm" if name == "armv7a" else ".thumb"
    instructions = [".syntax unified", mode, ".text"]
    # GAS accepts -mfloat-abi=hard without emitting Tag_ABI_VFP_args.
    if abi == "hard":
        instructions.append(".eabi_attribute 28, 1")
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
    subprocess.run(["arm-none-eabi-as", "-mcpu=" + cpu, "-mfpu=" + fpu,
                    "-mfloat-abi=" + abi, "-o", obj, source], check=True)
    with obj.open("rb") as stream:
        elf = ELFFile(stream)
        target, actual = elf_arm_abi(elf)
        # Without FPv5 the v7E-M ELF attributes select the M4/M7 common subset.
        assert target == ("cortex_m4" if profile == "m7" and abi == "soft" else name)
        assert actual.float_abi == abi
        assert actual.single_only == (profile == "m7sp")
        data = elf.get_section_by_name(".text").data()
        symbols = {s.name: s for s in elf.get_section_by_name(".symtab").iter_symbols()}
        result = []
        for i, row in enumerate(rows):
            symbol = symbols[f"i{i}"]
            start, size = symbol["st_value"], symbol["st_size"]
            assert size in (2, 4), row
            result.append(data[start:start + size])
        return result


def assembled(
    tmp_path: Path, profile: str, forms: Iterable[tuple[str, str, Expectation]],
) -> Iterator[tuple[str, Expectation]]:
    """Cross-check the independently specified A32 and T32 encodings with GNU as."""
    rows = list(forms)
    mode = "arm" if profile == "armv7a" else "thumb"
    sources = [Form(mode, "-", section, "-", "-", asm) for section, asm, _ in rows]
    encodings = _assemble(tmp_path, mode, sources, neon=True)
    assert encodings == _assemble(tmp_path, mode, sources, neon=True, abi="hard")
    for (section, source, case), raw in zip(rows, encodings, strict=True):
        assert raw == case.data, (profile, section, source, raw.hex(), case.data.hex())
        yield f"{section} {source}", case


TOTALS = {
    "m7sp": (251, 512),
    "m3": (146, 332), "m4": (215, 422), "m4f": (245, 491), "m7": (252, 575),
    "m33": (267, 530), "thumb": (248, 537), "arm": (268, 484),
}

PLACEMENTS = {
    "m7sp": (440, 49, 23),
    "m3": (262, 47, 23), "m4": (352, 47, 23), "m4f": (419, 49, 23), "m7": (503, 49, 23),
    "m33": (458, 49, 23), "thumb": (460, 49, 28), "arm": (415, 30, 39),
}


def _forms(profile: str) -> list[Form]:
    return [r for r in INDEX if r.group in PROFILES[profile][3].split()]


def test_arm_manual_section_assignments() -> None:
    # A7.7 and A8.8 use different numbers, and sometimes different
    # headings, for the same operation. Check both before profile selection.
    headings = {}
    groups = set()
    for line in lines("arm_sections.txt"):
        section, applicable, names = line.split()
        assert section not in headings
        headings[section] = names.split(",")
        groups.update(f"{group}/{section}" for group in applicable.split(","))
    assert len(headings) == 252 + 287
    # A7.3 and A8.3 describe suffixes and alternate spellings in the
    # syntax diagrams. DDI 0553A.e C2.4 labels the M33 additions by name.
    suffixes = {"", *"s w ie id bt tb x r ia db eq ne cs cc mi pl vs vc hi ls ge lt gt le".split()}
    used = set()
    for row in INDEX:
        mnemonic = row.assembly.split()[0].split(".")[0]
        if row.group == "m33":
            assert row.m == mnemonic
            continue
        for prefix, number in (("A7.7.", row.m), ("A8.8.", row.a)):
            if number == "-":
                continue
            section = prefix + number
            assert any(mnemonic.startswith(op) and mnemonic[len(op):] in suffixes
                       for op in headings[section]), (row, section)
            used.add(f"{row.group}/{section}")
    check_names(groups, used)
    check_names(set("lda ldab ldah stl stlb stlh ldaex ldaexb ldaexh stlex stlexb stlexh mrs msr tt ttt".split()),
                {r.m for r in INDEX if r.group == "m33"})


def test_arm_manual_indexes() -> None:
    check_names({r.key for r in INDEX}, {r.key for profile in PROFILES for r in _forms(profile)})
    arm_rows = set(_forms("arm"))
    for row in INDEX:
        assert (row.thumb_bytes != "-") == (row.group != "a")
        assert (row.arm_bytes != "-") == (row in arm_rows)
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
    supplemental = {"add.w r8,sp,#255", "sub.w r8,sp,#255", "dbg #3", "csdb", "pssbb", "ssbb", "mov.n r0,pc"}
    supplemental.update("it " + c for c in "eq ne cs cc mi pl vs vc hi ls ge lt gt le".split())
    check_names(supplemental, {r.assembly for r in _forms("m3")} - corpus)


def assembled_cases(tmp_path: Path, profile: str, abi: str | None = None) -> Iterator[tuple[str, Expectation, Effects]]:
    rows = _forms(profile)
    if abi == "soft":
        rows = [row for row in rows if row.group not in {"fp", "dp", "v5", "v5d"}]
    encodings = _assemble(tmp_path, profile, rows, abi=abi)
    assert len(set(encodings)) == len(rows)
    rules = [effects(profile, row.assembly) for row in rows]
    adjusted = [replace(row, assembly=rule.fixup) for row, rule in zip(rows, rules, strict=True) if rule.fixup]
    moved = iter(_assemble(tmp_path, profile, adjusted, abi=abi))
    for row, raw, rule in zip(rows, encodings, rules, strict=True):
        pin = bytes.fromhex(row.arm_bytes if profile == "arm" else row.thumb_bytes)
        expected = rule.expectation(pin, next(moved) if rule.fixup else None)
        assert raw == pin, row.key
        yield row.key, expected, rule


SOFT_PLACEMENTS = {
    "m3": PLACEMENTS["m3"], "m4": PLACEMENTS["m4"], "m7": PLACEMENTS["m4"],
    "m33": (370, 47, 23), "thumb": (355, 47, 28), "arm": (310, 28, 39),
}


@pytest.mark.parametrize("profile,abi", [
    *((profile, "soft") for profile in SOFT_PLACEMENTS),
    *((profile, abi) for profile in ("m4f", "m7", "m7sp", "m33", "thumb", "arm") for abi in ("softfp", "hard")),
])
def test_arm_manual_encodings(tmp_path: Path, profile: str, abi: str) -> None:
    isa = create_isa(PROFILES[profile][0])
    cases = list(assembled_cases(tmp_path, profile, abi))
    counts = SOFT_PLACEMENTS if abi == "soft" else PLACEMENTS
    check_placements((case for _, case, _ in cases), counts[profile])
    for label, expected, rule in cases:
        raw = expected.data
        check_encoding(isa, label, raw, expected)
        item = isa.disassemble(Image(raw, BASE), BASE)
        assert item.context_dependent == rule.context_dependent, label
        if "system" in rule.reads | rule.writes:
            assert not isa.is_outlinable(item) and not isa.can_reorder_across(item), label


@pytest.mark.parametrize("profile", PROFILES)
def test_arm_long_multiply_register_restrictions(profile: str) -> None:
    """DDI 0406C.c A8.8.178–180, .183, .189, .255–257 and DDI 0553A.e C2.4.166."""
    isa = create_isa(PROFILES[profile][0])
    arm = profile == "arm"
    # RdLo, RdHi, Rn, Rm in a little-endian integer (first Thumb halfword low).
    lo, hi, n, m = (12, 16, 0, 8) if arm else (28, 24, 0, 16)
    rows = [r for r in _forms(profile) if r.a in {"178", "179", "180", "183", "189", "255", "256", "257"}]
    assert len(rows) == (4 if profile == "m3" else 13)
    for row in rows:
        valid = bytes.fromhex(row.arm_bytes if arm else row.thumb_bytes)
        word = int.from_bytes(valid, "little")
        assert isa.decode_flows(Image(valid, BASE), BASE).type is InstructionType.ARITHMETIC
        invalid = [(hi, (word >> lo) & 15)]  # RdHi must differ from RdLo.
        invalid.extend((shift, reg) for shift in (lo, hi, n, m) for reg in ((15,) if arm else (13, 15)))
        for shift, reg in invalid:
            malformed = (word & ~(15 << shift)) | reg << shift
            image = Image(malformed.to_bytes(4, "little"), BASE)
            for decode in (isa.disassemble, isa.decode_flows):
                with pytest.raises(ValueError):
                    decode(image, BASE)


@pytest.mark.parametrize(("profile", "row"), [
    pytest.param(profile, row, id=f"{profile}-{row.assembly.split()[0]}")
    for profile in PROFILES for row in _forms(profile)
    if row.assembly.startswith(("ldrex", "strex", "lda", "stl"))
])
def test_arm_synchronization_register_restrictions(profile: str, row: Form) -> None:
    """DDI 0406C.c A8.8.75–78, .212–215, 0403E.e A7.7.52–54, .167–169
    and 0553A.e C2.4.42–47, .175–180. Vary one register field at a time.
    """
    isa = create_isa(PROFILES[profile][0])
    op = row.assembly.split()[0]
    arm = profile == "arm"
    data = bytes.fromhex(row.arm_bytes if arm else row.thumb_bytes)
    word = int.from_bytes(data, "little")
    # Field shifts in the GNU bytes, first Thumb halfword in the low bits.
    n = 16 if arm else 0
    t = (0 if op.startswith("st") else 12) if arm else 28
    forbidden = (15,) if arm else (13, 15)
    invalid = [(n, 15), *((t, reg) for reg in forbidden)]
    if op in ("ldrexd", "strexd"):
        if arm:
            # A1 encodes the even first register of a consecutive pair.
            invalid.extend((t, reg) for reg in (1, 13, 14))
        else:
            invalid.extend((24, reg) for reg in forbidden)
            if op == "ldrexd":
                invalid.append((24, word >> t & 15))
    if op.startswith(("strex", "stlex")):
        d = 12 if arm else 24 if op == "strex" else 16
        invalid.extend((d, reg) for reg in (*forbidden, word >> n & 15, word >> t & 15))
        if op == "strexd":
            invalid.append((d, (word >> t & 15) + 1 if arm else word >> 24 & 15))
    for shift, reg in invalid:
        malformed = ((word & ~(15 << shift)) | reg << shift).to_bytes(4, "little")
        image = Image(malformed, BASE)
        for decode in (isa.disassemble, isa.decode_flows):
            try:
                decode(image, BASE)
            except ValueError:
                continue
            pytest.fail(f"{decode.__name__} accepted invalid {op} {malformed.hex()}")
        assert list(isa.decode_range(image, BASE, BASE + 1)) == [None], malformed.hex()
        assert not list(isa.decode_control_flow_range(image, BASE, BASE + 1)), malformed.hex()


@pytest.mark.parametrize("profile", PROFILES)
def test_arm_synchronization_register_aliases(tmp_path: Path, profile: str) -> None:
    """A8.8.75–78, .212–215 allow Rn to alias data. Only T1 bars SP as Rt or Rd."""
    isa = create_isa(PROFILES[profile][0])
    sources = ["ldrex r2,[r2]", "strex r3,r0,[r2]", "strexb r3,r2,[r2]", "strexh lr,r0,[sp]"]
    if profile == "arm":
        sources.extend(("ldrex sp,[r2]", "strex r3,sp,[r2]", "strex sp,r0,[r2]",
                        "ldrexd r12,sp,[r2]", "strexd r3,r12,sp,[r2]", "strexd sp,r0,r1,[r1]"))
    elif profile == "thumb":
        # T1 encodes both data registers independently. Only LDREXD
        # requires distinct data registers.
        sources.extend(("ldrexd r4,r1,[r1]", "strexd r3,r1,r4,[r1]", "strexd r3,r0,r0,[r2]"))
    elif profile == "m33":
        sources.extend(("lda r1,[r1]", "stl r0,[sp]", "ldaex r1,[r1]", "stlex r2,r1,[r1]"))
    rows = [Form("", "-", "-", "-", "-", source) for source in sources]
    for row, raw in zip(rows, _assemble(tmp_path, profile, rows), strict=True):
        rule = effects(profile, row.assembly)
        check_encoding(isa, row.assembly, raw, rule.expectation(raw, None))
        item = isa.disassemble(Image(raw, BASE), BASE)
        assert not isa.is_outlinable(item) and not isa.can_reorder_across(item), row.assembly


def test_a32_predication(tmp_path: Path) -> None:
    """A8.3. An explicit condition reads APSR and survives a change of PC."""
    isa = create_isa("armv7a")
    rows = [Form("a", "-", "-", "-", "-", f"mov{suffix} r0,r1")
            for suffix in "eq ne cs cc mi pl vs vc hi ls ge lt gt le".split()]
    for cond, (row, raw) in enumerate(zip(rows, _assemble(tmp_path, "arm", rows), strict=True)):
        pin = (cond << 28 | 0x01A00001).to_bytes(4, "little")
        check_encoding(isa, row.assembly, raw, effects("arm", row.assembly).expectation(pin, None))
        item = isa.disassemble(Image(raw, BASE), BASE)
        assert not isa.is_call_outlinable(item) and not isa.can_reorder_across(item)


@pytest.mark.parametrize("shift", ("lsl", "lsr", "asr", "ror"))
def test_a32_register_controlled_shifts(tmp_path: Path, shift: str) -> None:
    """A8.4.2 specifies Rs<7:0> as an input, including on compares and MOV aliases."""
    isa = create_isa("armv7a")
    rows = []
    for op in "and eor sub rsb add adc sbc rsc tst teq cmp cmn orr mov bic mvn".split():
        compare = op in ("tst", "teq", "cmp", "cmn")
        operands = "r1,r2" if compare else "r0,r2" if op in ("mov", "mvn") else "r0,r1,r2"
        for suffix in (("",) if compare else ("", "s")):
            for count in ("r3", "lr"):
                rows.append(Form("a", "-", "-", "-", "-", f"{op}{suffix} {operands},{shift} {count}"))
    for row, raw in zip(rows, _assemble(tmp_path, "arm", rows), strict=True):
        rule = effects("arm", row.assembly)
        check_encoding(isa, row.assembly, raw, rule.expectation(raw, None))
        if row.assembly.endswith(" lr"):
            item = isa.disassemble(Image(raw, BASE), BASE)
            assert not isa.is_call_outlinable(item) and not isa.can_reorder_across(item)
        # A8.8.3 etc. prohibit PC as Rs. Change just that field.
        invalid = raw[:1] + bytes([raw[1] | 15]) + raw[2:]
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(Image(invalid, BASE), BASE)


@pytest.mark.parametrize("raw", ["b2ee410a", "b3ee410a", "b2eec10a", "b3eec10a"])
def test_thumb_half_precision_conversions(raw: str) -> None:
    """DDI 0403E.e A7.7 VCVTB, VCVTT. S0 aliases half of D0 and S2 aliases D1."""
    data = bytes.fromhex(raw)
    expected = Expectation(data, InstructionType.ARITHMETIC, "+", "=", "d0,d1,fpscr", "d0,fpscr")
    for target in ("cortex_m4", "cortex_m7", "cortex_m33", "armv7a_thumb"):
        isa = create_isa(target)
        check_encoding(isa, raw, data, expected)
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(Image(data[:2], BASE), BASE)
    m3 = create_isa("cortex_m3")
    for decode in (m3.disassemble, m3.decode_flows):
        with pytest.raises(ValueError):
            decode(Image(data, BASE), BASE)
