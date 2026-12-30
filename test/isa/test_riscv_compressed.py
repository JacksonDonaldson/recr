"""Check every RV32GC and RV64GC 16-bit code point, including HINTs."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import subprocess

import pytest

from isa import create_isa
from test.isa.manual_cases import BASE, Image, check_encoding
from test.isa.riscv_assembly import assemble, binutils, text_bytes
from test.isa.riscv_compressed import compressed_case, is_hint
from test.isa.riscv_listing import scalar_listing


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("quadrant", range(3))
@pytest.mark.parametrize("op", range(8))
def test_compressed_code_points(bits: int, quadrant: int, op: int) -> None:
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}gc")
    for fields in range(2048):
        word = op << 13 | fields << 2 | quadrant
        case = compressed_case(bits, word)
        raw = word.to_bytes(2, "little")
        if case is None:
            image = Image(raw, BASE)
            for decode in (isa.decode_flows, isa.disassemble):
                with pytest.raises(ValueError):
                    decode(image, BASE)
            assert list(isa.decode_range(image, BASE, BASE + 1)) == [None], hex(word)
        else:
            asm, expected = case
            check_encoding(isa, f"{word:04x} {asm}", raw, expected, profile="gc")


@pytest.mark.parametrize("bits", [32, 64])
def test_compressed_fields_against_gnu(bits: int, tmp_path: Path) -> None:
    # C 2.0 Table 4. Q0 excludes 8 zero offsets and a reserved group.
    # Q1 excludes 32 zero LUI offsets, shifts or wide ALU encodings and
    # RV64 ADDIW x0. Q2 excludes custom shifts, invalid stack loads and JR x0.
    totals = Counter()
    forms = set()
    lines = []
    words = []
    for word in range(1 << 16):
        if word & 3 == 3:
            continue
        case = compressed_case(bits, word)
        if case is None:
            totals["invalid"] += 1
            continue
        asm, expected = case
        forms.add(asm.split()[0])
        totals[word & 3] += 1
        if is_hint(word):
            totals["hints"] += 1
            continue
        lines.append(asm)
        words.append(word)
        if expected.relocation == "fixed":
            totals["fixed"] += 1
        elif expected.relocation != "=":
            totals["fixups"] += 1
            prefix, offset = asm.rsplit(".", 1)
            lines.append(f"{prefix}.{int(offset) - expected.move:+d}")
            words.append(int.from_bytes(bytes.fromhex(expected.relocation), "little"))
    assert forms == scalar_listing(bits)["C"]
    assert totals == {
        0: 14328, 1: 15584 if bits == 32 else 16160, 2: 15295 if bits == 32 else 16255,
        "invalid": 3945 if bits == 32 else 2409, "hints": 362 if bits == 32 else 394,
        "fixed": 2 if bits == 32 else 1, "fixups": 8191 if bits == 32 else 6144,
    }
    try:
        obj = assemble(tmp_path, bits, ".option rvc\n" + "\n".join(lines) + "\n")
        linked = tmp_path / "compressed.elf"
        binutils("ld", "-m", f"elf{bits}lriscv", "--no-relax", f"-Ttext={BASE:#x}",
                 "-e", "0", "-o", str(linked), str(obj))
    except subprocess.CalledProcessError as error:
        pytest.fail(error.stderr)
    data = text_bytes(linked)
    assert len(data) == 2 * len(words)
    for i, (asm, word) in enumerate(zip(lines, words, strict=True)):
        assert data[2*i:2*i+2] == word.to_bytes(2, "little"), asm
