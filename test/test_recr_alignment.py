"""Exercise Ghidra function alignment gaps and replacement references."""

from __future__ import annotations

from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

from elftools.elf.elffile import ELFFile
import pytest
import yaml

from binary.binary import Binary
from binary.raw import RawBinary, Region
import codezip
from ir import Address, Function, Instruction
from isa import X86_64ISA
from parsers.alignment import join_alignment_gaps
from parsers.base import ParseResult, SplitFunction
from recompiler.raw import read_raw_input
import recr
from uplifter import Uplifter


@pytest.mark.parametrize("case", [
    "join", "adjacent", "non-nop", "fallthrough", "truncated", "unreachable", "overlap",
    "wrong-entry", "other-function", "switch", "nonexec", "short-map", "other-split", "cold",
    "partial-start", "no-terminator", "context", "marker",
])
def test_alignment_gaps(tmp_path: Path, case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "input"
    # Two jumps over complete NOPs, including a multibyte NOP and a run of NOPs.
    data = bytearray.fromhex("eb 06 66 0f 1f 44 00 00 eb 06 90 90 90 90 90 90 c3")
    ranges = ((0, 2), (8, 10), (16, 17))
    if case == "non-nop":
        data[13] = 0xcc
    if case == "fallthrough":
        data[:2] = b"\x90\x90"
    if case == "truncated":
        ranges = ((0, 2), (7, 10), (16, 17))
    if case == "partial-start":
        ranges = ((0, 1), (8, 10), (16, 17))
    if case == "no-terminator":
        data[-1] = 0x90
    if case == "wrong-entry":
        ranges = ((1, 2), (8, 10), (16, 17))
    if case == "unreachable":
        data[1] = 14
    if case == "adjacent":
        data[:2] = b"\x90\x90"
        ranges = ((0, 2), (2, 10), (16, 17))
    if case == "overlap":
        data[:2] = b"\x90\x90"
        ranges = ((0, 9), (8, 10), (16, 17))
    path.write_bytes(data)
    regions = [Region(0, 0, len(data), 4 if case == "nonexec" else 5)]
    if case == "short-map":
        regions = [Region(0, 0, 16, 5), Region(16, 16, 1, 4)]
    binary = RawBinary(path, regions)
    fn = Function("test", -1, 0, len(data))
    split = SplitFunction(fn, ranges, thumb_entry_marker=case == "marker")
    parsed = ParseResult("x86_64", split_functions=[split], warnings=[split.warning])
    if case == "context":
        # Isolate this check from the fallthrough rule that also excludes Thumb IT.
        def mark_context(self: X86_64ISA, instructions: tuple[Instruction, ...]) -> None:
            instructions[1].context_dependent = True

        monkeypatch.setattr(X86_64ISA, "apply_decode_context", mark_context)
    if case == "other-function":
        parsed.functions.append(Function("other", -1, 12, 1))
    if case == "switch":
        parsed.switch_case_ranges.append((12, 13))
    if case in ("other-split", "cold"):
        # A separately owned cold block outside the proposed extent is fine.
        cold = (12, 13) if case == "other-split" else (17, 18)
        other = SplitFunction(Function("other", -1, 20, 3), (cold, (20, 23)))
        parsed.split_functions.append(other)
        parsed.warnings.append(other.warning)
    result = join_alignment_gaps(parsed, binary)
    if case not in ("join", "adjacent", "cold"):
        assert split in result.split_functions
        assert result.functions == parsed.functions
        assert split.warning in result.warnings
        return
    assert result.split_functions == parsed.split_functions[1:]
    assert result.warnings == parsed.warnings[1:]
    joined, = result.functions
    assert joined.alignment_gaps == (((2, 8), (10, 16)) if case != "adjacent" else ((10, 16),))
    assert not joined.basic_blocks
    Uplifter("x86_64", binary).uplift_function(joined)
    insns = [i for b in joined.basic_blocks for i in b.instructions]
    assert b"".join(i.original_data for i in insns) == data
    assert set(insns[-1].flows_from) == {Address.absolute(8), Address.absolute(15)}


@pytest.mark.parametrize(("isa", "jump", "nop", "ret"), [
    ("x86", "eb06", "660f1f440000", "c3"),
    ("x86_64", "eb06", "660f1f440000", "c3"),
    ("cortex_m3", "00e0", "00bf", "7047"),
    ("aarch64", "02000014", "1f2003d5", "c0035fd6"),
    ("riscv32", "6f008000", "13000000", "67800000"),
    ("riscv64", "6f008000", "13000000", "67800000"),
    ("ppc32", "48000008", "60000000", "4e800020"),
    ("ppc64", "48000008", "60000000", "4e800020"),
    ("ppc64le", "08000048", "00000060", "2000804e"),
])
def test_alignment_isa(tmp_path: Path, isa: str, jump: str, nop: str, ret: str) -> None:
    path = tmp_path / "input"
    data = bytes.fromhex(jump + nop + ret)
    path.write_bytes(data)
    binary = RawBinary(path, [Region(0, 0, len(data), 5)])
    lo, hi = len(jump) // 2, len(jump + nop) // 2
    split = SplitFunction(Function("test", -1, 0, len(data)), ((0, lo), (hi, len(data))))
    result = join_alignment_gaps(ParseResult(isa, split_functions=[split]), binary)
    assert not result.split_functions
    assert result.functions[0].alignment_gaps == ((lo, hi),)


@pytest.mark.parametrize("reference", [
    "none", "branch", "address", "fixed-address", "scan", "markup", "symbol", "loader", "cold",
])
def test_rejoined_replacement(tmp_path: Path, capsys: pytest.CaptureFixture[str], reference: str) -> None:
    asm, binary, xml, source, output, receipt = (
        tmp_path / name for name in ("test.s", "program", "export.xml", "test.re.c", "patched", "receipt")
    )
    # The apparent jump in the immediate of the MOV has the same destination as the real JMP.
    extra = {
        "branch": "jmp tail", "address": "lea tail(%rip), %rdi",
        "fixed-address": "lea tail(%rip), %rdi",
        "scan": ".byte 0xb8, 0xeb, tail - . - 1, 0, 0",
    }.get(reference, "")
    asm.write_text(f"""
        .text
        .globl _start
    _start:
        {extra}
        call original
        mov %eax, %edi
        mov $60, %eax
        syscall
        ret
    after:
        .balign 16
    original:
        mov $3, %eax
        jmp tail
    pad:
        .balign 16
    tail:
        ret
    finish:
        ret
        .data
        .quad {'tail' if reference == 'loader' else '0'}
    """)
    fixed = reference == "fixed-address"
    subprocess.run(["gcc", "-nostdlib", "-no-pie" if fixed else "-pie", asm, "-o", binary], check=True)
    image = Binary(binary)
    start, after, entry, pad, tail, end = (
        image.symbol_address(s) for s in ("_start", "after", "original", "pad", "tail", "finish")
    )
    assert pad == entry + 7 and tail == entry + 16
    bias = 0 if fixed else 0x100000
    root = ET.Element("PROGRAM", IMAGE_BASE=f"{bias:x}")
    ET.SubElement(root, "PROCESSOR", LANGUAGE_PROVIDER="x86:LE:64:default:gcc")
    functions = ET.SubElement(root, "FUNCTIONS")
    records = [("_start", [(start, after)]), ("original", [(entry, pad), (tail, end)])]
    if reference == "cold":
        # An unrelated split function has code on both sides of the replacement.
        records.append(("other", [(after, entry), (end, end + 1)]))
    for name, ranges in records:
        node = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=f"{ranges[0][0]+bias:x}")
        for lo, hi in ranges:
            ET.SubElement(node, "ADDRESS_RANGE", START=f"{lo+bias:x}", END=f"{hi+bias-1:x}")
        ET.SubElement(node, "TYPEINFO_CMT").text = f"int {name}(void)"
    if reference == "markup":
        ET.SubElement(ET.SubElement(root, "MARKUP"), "MEMORY_REFERENCE",
                      ADDRESS=f"{start+bias:x}", TO_ADDRESS=f"{tail+bias:x}")
    if reference == "symbol":
        ET.SubElement(ET.SubElement(root, "SYMBOL_TABLE"), "SYMBOL", NAME="caseD_a", ADDRESS=f"{tail+bias:x}")
    ET.ElementTree(root).write(xml)
    source.write_text("int @original(void) { return 17; }")
    output.write_bytes(b"old image")
    receipt.write_bytes(b"old receipt")
    args = [str(binary), str(xml), str(source), "-o", str(output), "-r", str(receipt)]
    if reference != "cold":
        args.append("-Werror=ghidra-noncontiguous-function")
    args.extend(["--", "-fcf-protection=none"])
    result = recr.main(args)
    diag = capsys.readouterr().err
    if reference in ("branch", "address", "fixed-address", "markup", "loader"):
        assert result == 1
        assert "reference into replacement body" in diag and f"{tail:#x}" in diag
        assert (output.read_bytes(), receipt.read_bytes()) == (b"old image", b"old receipt")
        return
    assert result == 0, diag
    assert ("[-Wreplacement-reference]" in diag) == (reference in ("scan", "symbol"))
    assert subprocess.run([binary]).returncode == 3
    assert subprocess.run([output]).returncode == 17
    assert output.stat().st_size == binary.stat().st_size
    assert yaml.safe_load(receipt.read_text())["freed"] == [
        dict(address=entry + 11, length=end - entry - 11, permissions="rx")
    ]
    if reference == "none":
        assert codezip.main([str(binary), str(xml), "-o", str(output), "-Werror=ghidra-noncontiguous-function"]) == 0
        assert subprocess.run([output]).returncode == 3
        with binary.open("rb") as stream:
            text = ELFFile(stream).get_section_by_name(".text")
            region = dict(start_address=text["sh_addr"] + bias, file_offset=text["sh_offset"], length=text["sh_size"])
        manifest = tmp_path / "image.yaml"
        manifest.write_text(yaml.safe_dump(dict(binary=binary.name, regions=[region])))
        raw = read_raw_input(manifest, xml)
        assert not raw.parsed.split_functions and not raw.parsed.warnings
        original, = raw.exports.functions["original"]
        assert original.alignment_gaps == ((pad + bias, tail + bias),)
        assert raw.exports.address("original") == entry + bias
