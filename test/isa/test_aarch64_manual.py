"""Reconcile the A64 base and SIMD&FP encoding index with both assembled corpora."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from isa import create_isa
from test.aarch64_toolchain import build, section
from test.isa.manual_cases import check_encoding, check_names, goldens, lines
from test.isa.test_aarch64 import RELATIVE_FORMS, STATE_CASES


@dataclass(frozen=True)
class Encoding:
    page: str
    feature: str
    mask: int
    value: int
    excluded: tuple[int, ...]
    assembly: str

    @property
    def key(self) -> str:
        return f"{self.page}/{self.value:08x}"

    def matches(self, word: int) -> bool:
        return word & self.mask == self.value and (
            not self.excluded or word & self.excluded[0] != self.excluded[1]
        )


def _row(line: str) -> Encoding:
    page, _, feature, mask, value, exclusion, assembly = line.split(maxsplit=6)
    excluded = () if exclusion == "-" else tuple(int(n, 16) for n in exclusion.split("/"))
    return Encoding(page, feature, int(mask, 16), int(value, 16), excluded, assembly)


INDEX = [_row(line) for line in lines("aarch64.txt")]


def test_a64_manual_index() -> None:
    check_names({r.key for r in INDEX}, set(goldens("aarch64")))
    assert len({r.page for r in INDEX}) == 631
    assert len({r.key for r in INDEX}) == len(INDEX) == 1536
    assert Counter(r.feature for r in INDEX) == {
        "-": 303, "AdvSIMD": 519, "FP": 219, "LSE": 168, "FP16": 168, "PAuth": 48,
        "LRCPC2": 13, "FRINTTS": 12, "CRC32": 8, "RDM": 8, "FHM": 8, "LOR": 8,
        "SM3": 7, "SHA1": 6, "FlagM": 4, "AES": 4, "SHA256": 4, "DotProd": 4,
        "SHA512": 4, "LRCPC": 4, "FCMA": 3, "SHA3": 4, "FlagM2": 2, "SM4": 2,
        "RAS": 1, "SPE": 1, "TRF": 1, "BTI": 1, "SB": 1, "JSCVT": 1,
    }


def _assemble(directory: Path, instructions: list[str]) -> list[int]:
    source = ".arch armv8.5-a+crypto+sha3+sm4+fp16+fp16fml+dotprod\n.text\n"
    # LLVM accepts the architectural HINT spelling without the optional SPE switch.
    source += "\n".join("hint #17" if asm == "psb csync" else asm for asm in instructions)
    data = section(build(directory, source, "forms.o", "-c"))
    assert len(data) == 4 * len(instructions)
    return [int.from_bytes(data[i:i + 4], "little") for i in range(0, len(data), 4)]


def test_a64_manual_encodings(tmp_path: Path) -> None:
    isa = create_isa("aarch64")
    expected = goldens("aarch64")
    words = _assemble(tmp_path, [r.assembly for r in INDEX])
    assert len(set(words)) == len(words)
    for row, word in zip(INDEX, words, strict=True):
        assert row.matches(word), row
        check_encoding(isa, row.assembly, word.to_bytes(4, "little"), expected[row.key])


def test_a64_existing_cases_have_manual_entries(tmp_path: Path) -> None:
    assemblies = [a for a, *_ in STATE_CASES]
    assemblies.extend(f"{op} #{scale * 2}" for op, _, _, scale, *_ in RELATIVE_FORMS)
    covered = set()
    for assembly, word in zip(assemblies, _assemble(tmp_path, assemblies), strict=True):
        # A named hint (e.g. BTI) also matches the general HINT encoding.
        matches = [r for r in INDEX if r.matches(word)]
        assert matches, assembly
        covered.add(max(matches, key=lambda r: r.mask.bit_count()).key)
    assert len(covered) == 643


def test_a64_conditions(tmp_path: Path) -> None:
    isa = create_isa("aarch64")
    expected = goldens("aarch64")
    conditions = "eq ne hs lo mi pl vs vc hi ls ge lt gt le al nv".split()
    rows = [r for r in INDEX if r.page == "b_cond" or r.assembly.endswith(", ne")]
    assert len(rows) == 26
    variants = [
        (r, code, f"b.{cc} #128" if r.page == "b_cond" else r.assembly[:-2] + cc)
        for r in rows for code, cc in enumerate(conditions)
    ]
    words = _assemble(tmp_path, [asm for _, _, asm in variants])
    for (row, code, asm), word in zip(variants, words, strict=True):
        case = expected[row.key]
        branch = row.page == "b_cond"
        shift = 0 if branch else 12
        # Each index example uses NE (0001). Only cond changes.
        assert word == int.from_bytes(case.data, "little") ^ ((code ^ 1) << shift), asm
        if branch:
            moved = int.from_bytes(bytes.fromhex(case.relocation), "little") ^ (code ^ 1)
            case = replace(case, relocation=moved.to_bytes(4, "little").hex())
            if code >= 14:
                case = replace(case, targets="128", reads="pc")
        raw = word.to_bytes(4, "little")
        check_encoding(isa, asm, raw, replace(case, data=raw))
