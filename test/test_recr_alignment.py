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
from ir import Address, Function, Instruction, InstructionType
from isa import X86_64ISA
from parsers.alignment import join_alignment_gaps
from parsers.base import ParseResult, SplitFunction
from recompiler.raw import read_raw_input
import recr
from uplifter import FunctionFallthroughError, Uplifter


@pytest.mark.parametrize(("isa", "code", "target", "accepted"), [
    ("x86", "e80b000000", 16, True),
    ("x86_64", "e80b000000", 16, True),
    ("x86_64", "e80b000000", 17, False),
    ("x86_64", "ffd0", 2, False),  # Indirect call, continuation marked.
    ("x86_64", "750e", 16, False),  # Conditional branch.
    ("cortex_m3", "00f000f8", 4, True),
    ("cortex_m3", "08bf00f000f8", 6, False),  # BL under IT EQ.
    ("aarch64", "04000094", 16, True),
    ("riscv32", "ef000001", 16, True),
    ("riscv64", "ef000001", 16, True),
    ("ppc32", "48000011", 16, True),
    ("ppc64", "42800011", 16, True),  # BCL ignoring both CR and CTR.
    ("ppc64le", "11008042", 16, True),
    ("ppc32", "41820011", 16, False),
    ("ppc64", "42000011", 16, False),
    ("ppc64le", "11008241", 16, False),
])
def test_final_call(tmp_path: Path, isa: str, code: str, target: int, accepted: bool) -> None:
    path = tmp_path / "input"
    size = path.write_bytes(bytes.fromhex(code))
    image = RawBinary(path, [Region(0, 0, size, 5)])
    fn = Function("caller", -1, 0, size)
    with pytest.raises(FunctionFallthroughError) as error:
        Uplifter(isa, image).uplift_function(fn, require_terminator=True)
    assert ("No Return in Ghidra" in str(error.value)) == (code != "750e")
    uplifter = Uplifter(isa, image, noreturn_entries=frozenset({target}))
    if accepted:
        uplifter.uplift_function(fn, require_terminator=True)
        assert fn.basic_blocks[-1].instructions[-1].flows_to == [Address.absolute(target), Address.absolute(size)]
    else:
        with pytest.raises(FunctionFallthroughError):
            uplifter.uplift_function(fn, require_terminator=True)


def test_unresolved_final_call(tmp_path: Path) -> None:
    # An unknown address has a numeric placeholder of zero. Address zero
    # can itself be a marked entry in a raw image.
    path = tmp_path / "input"
    size = path.write_bytes(bytes.fromhex("ffd0"))
    image = RawBinary(path, [Region(0, 0, size, 5)])
    uplifter = Uplifter("x86_64", image, noreturn_entries=frozenset({0}))
    call = uplifter.isa.disassemble(image, 0)
    assert call.flows_to == [Address.unknown_nonlocal(), Address.absolute(size)]
    assert uplifter.extent_fallthrough(call) == size
    call.type = InstructionType.CALL_INDIRECT
    call.flows_to[0] = Address.absolute(0)
    assert uplifter.extent_fallthrough(call) == size


@pytest.mark.parametrize("first", ["cc", "90"])
def test_bad_gap_before_decode_failure(tmp_path: Path, first: str) -> None:
    path = tmp_path / "input"
    size = path.write_bytes(bytes.fromhex(f"eb 01 {first} eb 01 0f c3"))
    image = RawBinary(path, [Region(0, 0, size, 5)])
    split = SplitFunction(Function("test", -1, 0, 5), ((0, 2), (3, 5), (6, 7)))
    result = join_alignment_gaps(ParseResult("x86_64", split_functions=[split]), image)
    error = result.split_functions[0].join_error
    if first == "cc":
        assert "gap [0x2, 0x3)" in error and "non-NOP" in error
    else:
        assert "gap [0x5, 0x6)" in error and "failed to decode" in error


@pytest.mark.parametrize("case", [
    "join", "adjacent", "non-nop", "fallthrough", "truncated", "unreachable", "overlap",
    "wrong-entry", "other-function", "switch", "skipped", "nonexec", "short-map", "other-split", "cold",
    "partial-start", "no-terminator", "context", "marker", "overlay",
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
        data[1] = 0  # Keep the NOP reachable even if the broken gap is ignored.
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
    fn = Function("test", -1, 0, sum(hi - lo for lo, hi in ranges))
    split = SplitFunction(fn, ranges, thumb_entry_marker=case == "marker")
    parsed = ParseResult("x86_64", split_functions=[split], warnings=[split.warning])
    if case == "context":
        # Isolate this check from the fallthrough rule that also excludes Thumb IT.
        def mark_context(self: X86_64ISA, instructions: tuple[Instruction, ...]) -> None:
            instructions[1].context_dependent = True

        monkeypatch.setattr(X86_64ISA, "apply_decode_context", mark_context)
    if case == "other-function":
        parsed.functions.append(Function("other", -1, 12, 1))
    if case == "skipped":
        parsed.skipped_ranges.append((12, 13, "bad"))
    if case == "overlay":
        parsed.overlay_ranges.append((12, 13, "bank"))
    if case == "switch":
        parsed.switch_case_ranges.append((12, 13))
    if case in ("other-split", "cold"):
        # A separately owned cold block outside the proposed extent is fine.
        cold = (12, 13) if case == "other-split" else (17, 18)
        other = SplitFunction(Function("other", -1, 20, 4), (cold, (20, 23)))
        parsed.split_functions.append(other)
        parsed.warnings.append(other.warning)
    result = join_alignment_gaps(parsed, binary)
    if case not in ("join", "adjacent", "cold"):
        assert split in result.split_functions
        assert result.functions == parsed.functions
        failed = result.split_functions[0]
        assert failed.join_error and failed.warning in result.warnings
        if case in ("partial-start", "truncated"):
            assert "cuts through an instruction" in failed.join_error
        if case == "non-nop":
            assert "gap [0xa, 0x10)" in failed.join_error and "0xd" in failed.join_error
        if case == "fallthrough":
            assert "gap [0x2, 0x8)" in failed.join_error and "falls through" in failed.join_error
        if case in ("other-function", "switch", "skipped", "other-split"):
            assert "gap [0xa, 0x10)" in failed.join_error
        return
    assert result.split_functions == parsed.split_functions[1:]
    assert result.warnings == [item.warning for item in result.split_functions]
    if case == "cold":
        assert "away from entry 0x14" in result.split_functions[0].join_error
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
    split = SplitFunction(Function("test", -1, 0, lo + len(data) - hi), ((0, lo), (hi, len(data))))
    result = join_alignment_gaps(ParseResult(isa, split_functions=[split]), binary)
    assert not result.split_functions
    assert result.functions[0].alignment_gaps == ((lo, hi),)
    assert result.functions[0].length == len(data)


def test_replacement_addresses_avoid_quadratic_scan(tmp_path: Path) -> None:
    comparisons = 0

    class Target(int):
        def __lt__(self, other: int) -> bool:
            nonlocal comparisons
            comparisons += 1
            return super().__lt__(other)

    count = 256
    path = tmp_path / "image"
    size = path.write_bytes((b"\x90" * 7 + b"\xc3") * count)
    image = RawBinary(path, [Region(0, 0, size, 5)])
    functions = [Function(f"f{i}", -1, 8 * i, 8) for i in range(count)]
    selected = {f.name: f for f in functions}
    hooks = [recr.Hook(f.name, f.start_address, (), b"") for f in functions]
    labels = {f.name: {Target(f.start_address)} for f in functions}
    references = {Target(f.start_address) for f in functions}
    exports = recr.Exports({}, labels, {}, [], references)
    tails = recr._replacement_tails(
        hooks, selected, {}, ParseResult("x86_64", functions), exports, image, X86_64ISA(),
        recr.Diagnostics("recr"), verbose=False,
    )
    assert tails == {f"f{i}": (8 * i + 5, 8 * i + 8) for i in range(count)}
    # Allow sorting and logarithmic lookups, but no full scan of either collection per hook.
    assert comparisons < 8 * count * count.bit_length()


@pytest.mark.parametrize("reference", [
    "none", "branch", "address", "fixed-address", "scan", "markup", "markup-no-source", "symbol", "loader", "cold",
    "markup-start", "markup-end",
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
    metadata = ParseResult("x86_64", image_base=bias, noreturn_entries=frozenset({bias + entry}))
    metadata.skipped_ranges.append((bias + pad, bias + tail, "bad"))
    normalized = image.normalize_export(metadata)
    assert normalized.noreturn_entries == {entry}
    assert normalized.skipped_ranges == [(pad, tail, "bad")]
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
    if reference in ("markup", "markup-no-source"):
        ref = ET.SubElement(ET.SubElement(root, "MARKUP"), "MEMORY_REFERENCE", TO_ADDRESS=f"{tail+bias:x}")
        if reference == "markup":
            ref.set("ADDRESS", f"{start+bias:x}")
    if reference in ("markup-start", "markup-end"):
        markup = ET.SubElement(root, "MARKUP")
        for address in ([tail, entry + 5] if reference == "markup-start" else [end]):
            ET.SubElement(markup, "MEMORY_REFERENCE", TO_ADDRESS=f"{address+bias:x}")
    if reference == "symbol":
        symbols = ET.SubElement(root, "SYMBOL_TABLE")
        for i, address in enumerate((tail, end, entry + 5, tail)):
            ET.SubElement(symbols, "SYMBOL", NAME=f"caseD_{i}", ADDRESS=f"{address+bias:x}")
    ET.ElementTree(root).write(xml)
    source.write_text("int @original(void) { return 17; }")
    output.write_bytes(b"old image")
    receipt.write_bytes(b"old receipt")
    args = [str(binary), str(xml), str(source), "-o", str(output), "-r", str(receipt)]
    if reference == "symbol":
        args.append("-v")
    if reference != "cold":
        args.append("-Werror=ghidra-noncontiguous-function")
    args.extend(["--", "-fcf-protection=none"])
    result = recr.main(args)
    diag = capsys.readouterr().err
    if reference in ("branch", "address", "fixed-address", "markup", "markup-no-source", "markup-start", "loader"):
        assert result == 1
        assert "reference into replacement body of 'original'" in diag
        if reference in ("branch", "address", "fixed-address"):
            assert f"to {tail:#x}" in diag
        else:
            target = entry + 5 if reference == "markup-start" else tail
            assert f"at {target:#x}" in diag
        if reference == "markup":
            assert f"XML memory reference from {start:#x}" in diag
        if reference == "loader":
            assert "loader" in diag
        elif reference in ("markup-no-source", "markup-start"):
            assert "XML memory reference" in diag and "'_start'" not in diag
        else:
            assert "'_start'" in diag
        assert (output.read_bytes(), receipt.read_bytes()) == (b"old image", b"old receipt")
        return
    assert result == 0, diag
    assert ("[-Wreplacement-reference]" in diag) == (reference in ("scan", "symbol"))
    if reference == "symbol":
        assert f"symbol ({entry + 5:#x}, {tail:#x})" in diag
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
