"""Exercise recompilation, trampolines, and fragmented ELF placement."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from struct import Struct, pack_into
import subprocess
import xml.etree.ElementTree as ET
from zlib import crc32

from elftools.elf.elffile import ELFFile
from elftools.elf.enums import ENUM_RELOC_TYPE_x64
import pytest
import yaml

import codezip
from binary.binary import Binary
from binary.elf import ELF
from binary.permissions import PermissionRange
from binary.raw import RawBinary, Region
from ir import Address, Instruction, InstructionType
from isa.x86_64 import X86_64ISA
from optimizers.outliner import FunctionRewrite
from parsers.ghidra_xml import parse_with_program
from recr import __version__, _verified_instruction_interiors, main
from recompiler.compiler import compile_rec, rewrite_hooks
from recompiler.exports import read_exports
from recompiler.growth import Growth
from recompiler.patchstream import build_patch_output, select_patch_ranges
from recompiler.placement import Object, Relocation, Section, Space, Symbol, place
from recompiler.target import X86_64
from recompiler.x86 import plt_addresses, plt_hooks
from test.isa.manual_cases import Image


TEST = Path(__file__).resolve().parent
FIXTURES = TEST / "fixtures"


def test_version_without_inputs(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    captured = capsys.readouterr()
    assert captured.out == f"{__version__}\n"
    assert captured.err == ""


@pytest.fixture(scope="module")
def input_image(tmp_path_factory, ghidra_export):
    path = tmp_path_factory.mktemp("recr")
    binary = path / "sample"
    subprocess.run([
        "gcc", "-m64", "-O0", "-g3", "-fno-omit-frame-pointer", "-fno-inline",
        "-fno-pie", "-no-pie", "-fcf-protection=branch", "-Wl,--section-start=.recr_space=0x500000,-z,ibtplt",
        str(TEST / "sample.c"), str(FIXTURES / "recr_space.S"), str(FIXTURES / "recr_scale.c"), "-o", str(binary),
    ], check=True, capture_output=True)
    return binary, ghidra_export(binary)


def check_load_overlap(
    input_image: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str],
    *, compact: bool = False, backend: str | None = None,
) -> None:
    binary, export = input_image
    with binary.open("rb") as stream:
        elf = ELFFile(stream)
        loads = [(i, segment) for i, segment in enumerate(elf.iter_segments()) if segment["p_type"] == "PT_LOAD"]
        (index, first), (_, second) = next(
            (a, b) for a, b in zip(loads, loads[1:]) if not b[1]["p_flags"] & 1
        )
        size_offset = elf["e_phoff"] + index * elf["e_phentsize"] + 40  # ELF64 p_memsz
        size = second["p_vaddr"] - first["p_vaddr"]
        assert first["p_memsz"] <= size

    image = bytearray(binary.read_bytes())
    source, output, receipt = (tmp_path / name for name in ("source", "output", "receipt.yaml"))
    run = codezip.main if compact else main
    args = [str(source), str(export)]
    if not compact:
        args.append(str(FIXTURES / "sample.re.c"))
    args.extend(["-o", str(output), "-r", str(receipt)])
    if backend:
        args.append(f"--{backend}")
    # Extend zero fill exactly to the next segment, then one byte into it.
    pack_into("<Q", image, size_offset, size)
    source.write_bytes(image)
    assert run(args) == 0
    capsys.readouterr()
    before = output.read_bytes(), receipt.read_bytes()
    pack_into("<Q", image, size_offset, size + 1)
    source.write_bytes(image)
    assert run(args) == 1
    error = capsys.readouterr().err
    assert "error:" in error and "warning:" not in error
    assert "overlapping PT_LOAD" in error and str(source) in error
    assert f"{first['p_vaddr']:#x}" in error and f"{second['p_vaddr']:#x}" in error
    assert (output.read_bytes(), receipt.read_bytes()) == before


@pytest.mark.parametrize("compact", [True, False], ids=["codezip", "recr"])
def test_rejects_overlapping_load_segments(input_image, tmp_path, capsys, compact):
    check_load_overlap(input_image, tmp_path, capsys, compact=compact)


def _assert_ghidra_matches_elf(binary: Path, xml: Path, isa: str, *names: str) -> None:
    parsed, _ = parse_with_program(str(xml))
    assert parsed.isa == isa
    functions = {function.name: function for function in parsed.functions}
    with binary.open("rb") as stream:
        symbols = ELFFile(stream).get_section_by_name(".symtab")
        for name in names:
            symbol, = symbols.get_symbol_by_name(name)
            assert functions[name].start_address == symbol["st_value"]
            assert functions[name].length == symbol["st_size"]


def test_ghidra_exports_match_sample_binaries(
    sample_elf: Path, sample_xml: Path, input_image: tuple[Path, Path],
) -> None:
    _assert_ghidra_matches_elf(sample_elf, sample_xml, "x86_64", "main", "min_int")
    _assert_ghidra_matches_elf(*input_image, "x86_64", "main", "min_int", "recr_spare_a", "recr_scale")


@pytest.mark.parametrize("namespace", ["", "main_app::console::"], ids=["global", "nested-namespace"])
def test_hook_uses_original_functions_and_shadows_exports(input_image, tmp_path, namespace):
    binary, export = input_image
    if namespace:
        xml = ET.parse(export)
        xml.find("./FUNCTIONS/FUNCTION[@NAME='min_int']").set("NAME", f"{namespace}min_int")
        export = tmp_path / "namespaced.xml"
        xml.write(export)
    output = tmp_path / "hooked"
    receipt = tmp_path / "receipt.yaml"
    assert main([str(binary), str(export), str(FIXTURES / "sample.re.c"), "-o", str(output), "-r", str(receipt)]) == 0
    assert output.stat().st_size == binary.stat().st_size
    original = subprocess.run([binary], check=True, text=True, capture_output=True)
    rewritten = subprocess.run([output], check=True, text=True, capture_output=True)
    assert "min_int just got called" not in original.stdout
    assert rewritten.stdout.splitlines() == [
        "min_int just got called",
        "original min_int=3 add=6 subtract=1",
        "typed result=2.5",
        "in hook: global_string=alobal string other_global_string=cook global string",
        "total=9835 factorial=720 first=1 last=9",
        "global_string=alobal string other_global_string=other global string",
    ]
    before, after = Binary(binary), Binary(output)
    target = before.symbol_address("min_int")
    assert after.read(target, 4) == before.read(target, 4) == bytes.fromhex("f30f1efa")
    assert after.read(target + 4, 1) == b"\xe9"
    assert any(item["address"] == target + 4 for item in yaml.safe_load(receipt.read_text())["modified"])


def _apply_patchstream(image: Binary, data: bytes, word_format: str, *, verify: bool = True) -> bytes:
    header = Struct(f"<{word_format}{word_format}")
    word_size = header.size // 2
    end_marker = b"\xff" * word_size
    offset = 0
    checked_ranges = []
    if verify:
        check = Struct(f"<{word_format}{word_format}I")
        while data[offset:offset + word_size] != end_marker:
            address, length, expected = check.unpack_from(data, offset)
            assert length > 0 and crc32(image.read(address, length)) == expected, f"CRC32 mismatch at {address:#x}"
            checked_ranges.append((address, length))
            offset += check.size
        offset += word_size
    changed_ranges = []
    while data[offset:offset + word_size] != end_marker:
        address, length = header.unpack_from(data, offset)
        offset += header.size
        replacement = data[offset:offset + length]
        assert 0 < length == len(replacement)
        assert all(old != new for old, new in zip(image.read(address, length), replacement))
        image.write(address, replacement)
        changed_ranges.append((address, length))
        offset += length
    assert data[offset:] == end_marker
    if verify:
        assert checked_ranges == changed_ranges
    return image.image_bytes()


@pytest.mark.parametrize("options", [
    pytest.param(("--patchstream",), id="checked"),
    pytest.param(("--yolopatchstream",), id="unchecked"),
    pytest.param(("--patchstream", "--yolopatchstream"), id="both"),
])
def test_recr_writes_elf_and_patchstream_together(input_image, tmp_path, capsys, options):
    binary, export = input_image
    args = [str(binary), str(export), str(FIXTURES / "sample.re.c")]
    output = tmp_path / "hooked"
    receipt = tmp_path / "receipt.yaml"
    patches = {option: tmp_path / option.removeprefix("--") for option in options}
    patch_args = [arg for option, patch in patches.items() for arg in (option, str(patch))]
    before = binary.read_bytes()
    assert main([*args, "-o", str(output), "-r", str(receipt), *patch_args]) == 0
    patch_summary = json.loads(capsys.readouterr().err.splitlines()[-1])
    for option, patch in patches.items():
        replayed = _apply_patchstream(Binary(binary), patch.read_bytes(), "Q", verify=option == "--patchstream")
        assert replayed == output.read_bytes()
    if len(patches) == 2:
        assert patches["--patchstream"].read_bytes().endswith(patches["--yolopatchstream"].read_bytes())
    full_output, full_receipt = tmp_path / "full", tmp_path / "full.yaml"
    assert main([*args, "-o", str(full_output), "-r", str(full_receipt)]) == 0
    full_summary = json.loads(capsys.readouterr().err.splitlines()[-1])
    full, minimal, original = Binary(full_output), Binary(output), Binary(binary)
    freed = yaml.safe_load(full_receipt.read_text())["freed"]
    assert freed
    for permissions, totals in full_summary.items():
        remaining = sum(region["length"] for region in freed if region["permissions"] == permissions)
        assert totals["freed"] - totals["used"] == remaining
    assert set(full_summary) >= {region["permissions"] for region in freed}
    assert patch_summary == full_summary  # The hook calls its original through the trampoline.
    for region in freed:
        start, length = region["address"], region["length"]
        assert full.read(start, length) == b"\xff" * length
        assert minimal.read(start, length) == original.read(start, length)
    assert full_output.read_bytes() != output.read_bytes()
    minimal_receipt = yaml.safe_load(receipt.read_text())
    assert minimal_receipt["freed"] == []
    described = set()
    for region in minimal_receipt["modified"]:
        offset = original.virtual_to_file(region["address"])
        described.update(range(offset, offset + region["length"]))
    assert described == {i for i, (old, new) in enumerate(zip(before, output.read_bytes())) if old != new}
    assert subprocess.check_output([output]) == subprocess.check_output([full_output])
    assert binary.read_bytes() == before


@pytest.mark.parametrize("destination", ["input", "output", "receipt"])
@pytest.mark.parametrize("option", ["-p", "--yolopatchstream"])
def test_recr_rejects_patchstream_path_aliases(input_image, tmp_path, capsys, destination, option):
    binary, export = input_image
    output, receipt = tmp_path / "hooked", tmp_path / "receipt.yaml"
    output.write_bytes(b"existing image")
    receipt.write_bytes(b"existing receipt")
    patch = {"input": binary, "output": output, "receipt": receipt}[destination]
    before = binary.read_bytes()
    assert main([
        str(binary), str(export), str(FIXTURES / "sample.re.c"),
        "-o", str(output), "-r", str(receipt), option, str(patch),
    ]) == 1
    assert "patch stream must use a separate path" in capsys.readouterr().err
    assert binary.read_bytes() == before
    assert output.read_bytes() == b"existing image"
    assert receipt.read_bytes() == b"existing receipt"


def test_recr_rejects_patchstreams_aliasing_each_other(input_image, tmp_path: Path, capsys) -> None:
    binary, export = input_image
    output, receipt = tmp_path / "hooked", tmp_path / "receipt.yaml"
    checked, unchecked = tmp_path / "checked", tmp_path / "unchecked"
    unchecked.symlink_to(checked)
    for path in (output, receipt, checked):
        path.write_bytes(b"existing contents")
    assert main([
        str(binary), str(export), str(FIXTURES / "sample.re.c"),
        "-o", str(output), "-r", str(receipt), "-p", str(checked), "--yolopatchstream", str(unchecked),
    ]) == 1
    assert "patch stream must use a separate path" in capsys.readouterr().err
    assert unchecked.is_symlink()
    assert all(path.read_bytes() == b"existing contents" for path in (output, receipt, checked))


def test_patchstream_ranges_cross_segments_and_gaps(tmp_path: Path) -> None:
    path = tmp_path / "image.bin"
    before = bytes(16)
    path.write_bytes(before)
    regions = [Region(0x10, 12, 4, 6), Region(0x14, 0, 4, 6), Region(0x20, 4, 8, 6)]
    image = RawBinary(path, regions)
    for region in regions:
        image.write(region.start_address, b"x" * region.length)
    ranges = [(0x26, 0x30), (0x14, 0x22), (0x08, 0x10), (0x12, 0x15), (0x24, 0x25)]
    patched = build_patch_output(before, image, 4, ranges)
    assert patched.changed_ranges == [(0x12, 2), (0x14, 4), (0x20, 2), (0x24, 1), (0x26, 2)]
    assert _apply_patchstream(RawBinary(path, regions), patched.stream, "I") == patched.image


def test_patchstream_reserves_the_all_ones_address(tmp_path: Path) -> None:
    path = tmp_path / "image.bin"
    before = bytes(2)
    path.write_bytes(before)
    image = RawBinary(path, [Region(0xFFFFFFFE, 0, len(before), 6)])
    ranges = [(0xFFFFFFFE, 0x100000000)]
    unchanged = build_patch_output(before, image, 4, ranges)
    assert unchanged.stream == bytes.fromhex("ffffffff ffffffff")
    assert unchanged.image == before
    assert unchanged.changed_ranges == []
    assert build_patch_output(before, image, 4, ranges, include_checksums=False).stream == bytes.fromhex("ffffffff")

    image.write(0xFFFFFFFE, b"\x01\xff")
    patched = build_patch_output(before, image, 4, ranges)
    diffs = bytes.fromhex("feffffff 02000000 01ff ffffffff")
    assert patched.stream == bytes.fromhex("feffffff 02000000 ff12d941 ffffffff") + diffs
    assert patched.image == b"\x01\xff"
    assert patched.changed_ranges == [(0xFFFFFFFE, 2)]
    unchecked = build_patch_output(before, image, 4, ranges, include_checksums=False)
    assert unchecked.stream == diffs
    assert unchecked.image == patched.image
    assert unchecked.changed_ranges == patched.changed_ranges

    image.write(0xFFFFFFFE, b"\x00")
    with pytest.raises(ValueError, match="patch stream terminator"):
        build_patch_output(before, image, 4, ranges)


def test_patchstream_checks_all_original_ranges_before_replay(tmp_path: Path) -> None:
    path = tmp_path / "image.bin"
    start = 0x100000000
    before = b"123456789\x00x"
    path.write_bytes(before)
    region = Region(start, 0, len(before), 6)
    image = RawBinary(path, [region])
    after = bytes(10) + b"y"
    image.write(start, after)
    patched = build_patch_output(before, image, 8, [(start, region.end_address)])
    check = Struct("<QQI")
    assert patched.stream.startswith(
        check.pack(start, 9, 0xCBF43926) + check.pack(start + 10, 1, 0x8CDC1683) + b"\xff" * 8
    )
    assert _apply_patchstream(RawBinary(path, [region]), patched.stream, "Q") == after

    wrong_base = RawBinary(path, [region])
    wrong_base.write(start + 10, b"z")
    with pytest.raises(AssertionError, match="CRC32 mismatch at 0x10000000a"):
        _apply_patchstream(wrong_base, patched.stream, "Q")
    assert wrong_base.image_bytes() == before[:-1] + b"z"


def test_patchstream_follows_shared_blocks_in_reclaimed_tails() -> None:
    rewrites = [
        FunctionRewrite(0x10, 0x20, 0x30, ((0x44, 0x48),)),
        FunctionRewrite(0x30, 0x40, 0x50, ((0x27, 0x2A),)),
        FunctionRewrite(0x50, 0x60, 0x70, ((0x44, 0x48),)),
    ]
    assert select_patch_ranges([(0x22, 0x24)], rewrites) == {
        (0x10, 0x20), (0x22, 0x24), (0x27, 0x2A), (0x30, 0x40), (0x44, 0x48),
    }


def test_patchstream_follows_shared_blocks_in_skipped_ranges() -> None:
    rewrites = [
        FunctionRewrite(0x10, 0x20, 0x30, ((0x44, 0x48),)),
        FunctionRewrite(0x30, 0x60, 0x60, ((0x27, 0x2A),), ((0x40, 0x50), (0x54, 0x58))),
    ]
    assert select_patch_ranges([(0x50, 0x54)], rewrites) == {(0x50, 0x54)}
    assert select_patch_ranges([(0x55, 0x56)], rewrites) == {
        (0x55, 0x56), (0x30, 0x40), (0x50, 0x54), (0x58, 0x60),
        (0x27, 0x2A), (0x10, 0x20), (0x44, 0x48),
    }


def test_fragmented_hook_executes_calls_and_jumps_with_a_static_library(input_image, tmp_path):
    binary, export = input_image
    source = tmp_path / "library.c"
    obj, archive = tmp_path / "library.o", tmp_path / "libexample.a"
    source.write_text("int extra(int n) { return n + 7; }\n")
    subprocess.run(["gcc", "-Os", "-fno-pic", "-c", source, "-o", obj], check=True)
    subprocess.run(["ar", "rcs", archive, obj], check=True)
    rec = tmp_path / "split.re.c"
    rec.write_text("""
        extern int extra(int);
        int @min_int(int a, int b) {
            if (b) __asm__ volatile(".rept 280\\n nop\\n .endr");
            return extra(min_int(a + DELTA, b));
        }
    """)
    output = tmp_path / "split"
    receipt = tmp_path / "receipt.yaml"
    assert main([
        str(binary), str(export), str(rec), "-o", str(output), "-r", str(receipt),
        "--", "-DDELTA=1", f"-L{tmp_path}", "-lexample",
    ]) == 0
    result = subprocess.run([output], check=True, text=True, capture_output=True)
    assert "total=9844 " in result.stdout
    ranges = yaml.safe_load(receipt.read_text())["modified"]
    large_fragments = [
        item for item in ranges if item["address"] >= 0x500000 and item["length"] > 100
    ]
    assert len(large_fragments) >= 2


def test_recr_rejects_missing_hook(sample_elf, sample_xml, tmp_path, capsys):
    rec = tmp_path / "missing.re.c"
    rec.write_text("int @no_such_function(void) { return 0; }")
    output = tmp_path / "output"
    assert main([str(sample_elf), str(sample_xml), str(rec), "-o", str(output)]) == 1
    assert "must match exactly one original function, found 0" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(("flags", "mode"), [
    pytest.param(("-no-pie", "-Wl,-z,lazy"), "classic", id="classic-lazy"),
    pytest.param(("-fPIE", "-pie", "-Wl,-z,ibtplt,-z,lazy"), "external", id="ibt-pie-external-prototypes"),
    pytest.param(("-fPIE", "-pie", "-Wl,-z,ibtplt,-z,now"), "eager", id="eager-pie"),
    pytest.param(("-fPIE", "-pie", "-Wl,-z,ibtplt"), "plt-got", id="glob-dat"),
    pytest.param(("-no-pie", "-Wl,-z,lazy"), "unsafe-slot", id="reject-unsafe-initial-slot"),
])
def test_recr_hooks_multiple_elf_plt_imports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flags: tuple[str, ...], mode: str,
) -> None:
    program, binary, export, source, output, receipt = (
        tmp_path / name for name in ("program.c", "program", "functions.xml", "hooks.re.c", "patched", "receipt")
    )
    # Some linkers keep separate JUMP_SLOT and GLOB_DAT relocations for free.
    # Call the GLOB_DAT stub directly to exercise .plt.got on every linker.
    free_stub = r"""
        extern void release(void *);
        #define free release
        __asm__(".pushsection .plt.got,\"ax\",@progbits\n"
                "release:\njmp *free@GOTPCREL(%rip)\n.byte 0x66,0x90\n.popsection\n");
    """ if mode == "plt-got" else ""
    program.write_text(r"""
        #include <stdlib.h>
        #include <string.h>
    """ + free_stub + r"""
        static volatile int observed;
        void record(int count) { observed += count; }
        int main(void) {
            free(malloc(32));
            free(malloc(48));
            int length = (int)strlen("abc");
            return length + observed;
        }
        /* Keep spare unreachable even if the syscall returns. */
        __asm__(".text\n.globl _start\n_start:\ncall main\nmov %eax,%edi\nmov $60,%eax\nsyscall\n1: jmp 1b\n"
                ".type spare,@function\nspare:\n.fill 160,1,0x90\nret\n.size spare,.-spare\n");
    """)
    subprocess.run([
        "gcc", "-O0", "-nostartfiles", "-fno-builtin", "-fcf-protection=none", *flags,
        str(program), "-o", str(binary),
    ], check=True)
    root = ET.fromstring('<PROGRAM><PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default"/><FUNCTIONS/></PROGRAM>')
    functions = root.find("FUNCTIONS")
    prototypes = {"free": "void free(void *ptr)", "strlen": "size_t strlen(const char *text)"}
    stub_sizes = {}
    ET.SubElement(ET.SubElement(root, "MEMORY_MAP"), "MEMORY_SECTION",
                  NAME="EXTERNAL", ARTIFICIAL="y", START_ADDR="70000000", LENGTH="100")
    with binary.open("rb") as stream:
        elf = ELFFile(stream)
        imports = plt_addresses(elf)
        verified = plt_hooks(elf, imports)
        for index, (name, signature) in enumerate(prototypes.items()):
            entry, = imports[name]
            stub = verified[name, entry]
            stub_sizes[name] = 16
            if mode == "plt-got" and name == "free":
                section = elf.get_section_by_name(".plt.got")
                assert section["sh_addr"] <= entry < section["sh_addr"] + section["sh_size"]
                stub_sizes[name] = section["sh_entsize"] or 8
            address = 0x70000000 + index * 8 if mode == "external" else entry
            end = address + 1 if mode == "external" else stub.end
            node = ET.SubElement(functions, "FUNCTION", NAME=f"<EXTERNAL>::{name}", ENTRY_POINT=f"{address:x}")
            ET.SubElement(node, "ADDRESS_RANGE", START=f"{address:x}", END=f"{end - 1:x}")
            ET.SubElement(node, "TYPEINFO_CMT").text = signature
        symbols = elf.get_section_by_name(".symtab")
        for name in ("record", "spare"):
            symbol, = symbols.get_symbol_by_name(name)
            start = symbol["st_value"]
            node = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=f"{start:x}")
            ET.SubElement(node, "ADDRESS_RANGE", START=f"{start:x}", END=f"{start + symbol['st_size'] - 1:x}")
            if name == "record":
                ET.SubElement(node, "RETURN_TYPE", DATATYPE="void")
                ET.SubElement(node, "TYPEINFO_CMT").text = "void record(int count)"
    ET.ElementTree(root).write(export)
    source.write_text("""
        void @@free(void *ptr) { record(1); free(ptr); }
        size_t @@strlen(const char *text) { return strlen(text) + 3; }
    """)
    if mode == "unsafe-slot":
        image = Binary(binary)
        entry, = imports["free"]
        offset = image.virtual_to_file(verified["free", entry].slot)
        with binary.open("r+b") as stream:
            stream.seek(offset)
            stream.write(entry.to_bytes(8, "little"))
        output.write_bytes(b"previous output")
        receipt.write_bytes(b"previous receipt")
        assert main([str(binary), str(export), str(source), "-o", str(output), "-r", str(receipt)]) == 1
        assert "overlaps ELF loader bytes" in capsys.readouterr().err
        assert (output.read_bytes(), receipt.read_bytes()) == (b"previous output", b"previous receipt")
        return

    if mode == "classic":
        original = Binary(binary)
        parsed, _ = parse_with_program(str(export))
        exports = read_exports(binary, export, parsed.functions)
        entry, = imports["free"]
        interior = {verified["free", entry].jump + 2}
        assert _verified_instruction_interiors(original, X86_64ISA(), parsed, exports, interior) == interior
        exports.local_jumps.update(interior)
        assert not _verified_instruction_interiors(original, X86_64ISA(), parsed, exports, interior)
        exports.local_jumps.clear()
        exports.references.update(interior)
        assert not _verified_instruction_interiors(original, X86_64ISA(), parsed, exports, interior)
    if mode == "external":
        assert main(["--inspect", "--json", str(binary), str(export), "free", "strlen"]) == 0
        rows = json.loads(capsys.readouterr().out)["entries"]
        assert [row["name"] for row in rows] == ["free", "strlen"]
        assert all(row["kind"] == "PLT" and row["hook"] == "@@" for row in rows)

    assert main([str(binary), str(export), str(source), "-o", str(output), "-r", str(receipt)]) == 0
    original, patched = Binary(binary), Binary(output)
    for name in prototypes:
        entry, = imports[name]
        stub = verified[name, entry]
        assert patched.read(stub.slot, 8) == original.read(stub.slot, 8)
        assert patched.read(entry, stub.jump - entry) == original.read(entry, stub.jump - entry)
        tail_length = stub_sizes[name] - (stub.end - entry)
        assert patched.read(stub.end, tail_length) == original.read(stub.end, tail_length)
    assert output.stat().st_size == binary.stat().st_size
    for bind_now in (False, True):
        env = os.environ.copy()
        env.pop("LD_BIND_NOW", None)
        if bind_now:
            env["LD_BIND_NOW"] = "1"
        assert subprocess.run([binary], env=env).returncode == 3
        assert subprocess.run([output], env=env).returncode == 8
    if mode == "external":
        # The hook was synthesized from an external prototype and the ELF PLT.
        before = output.read_bytes(), receipt.read_bytes()
        entry, = imports["free"]
        last = verified["free", entry].end - 1
        ET.SubElement(root.find("MEMORY_MAP"), "MEMORY_SECTION",
                      NAME="bank", START_ADDR=f"bank::ram:{last:x}", LENGTH="1")
        ET.ElementTree(root).write(export)
        assert main([str(binary), str(export), str(source), "-o", str(output), "-r", str(receipt)]) == 1
        assert "Ghidra overlay" in capsys.readouterr().err
        assert before == (output.read_bytes(), receipt.read_bytes())
        node = ET.SubElement(functions, "FUNCTION", NAME="free", ENTRY_POINT=f"{entry:x}")
        ET.SubElement(node, "ADDRESS_RANGE", START=f"{entry:x}", END=f"{last:x}")
        ET.ElementTree(root).write(export)
        assert main(["--inspect", "--json", str(binary), str(export), "free"]) == 0
        row, = json.loads(capsys.readouterr().out)["entries"]
        assert row["normal_error"]["reason"] == row["forced_error"]["reason"] == "ghidra-overlay"


@pytest.mark.parametrize("case", ["target", "namespaced-target", "interior", "overlay", "after-window"])
def test_recr_protects_ghidra_switch_cases(input_image, tmp_path, capsys, case):
    binary, original_export = input_image
    root = ET.parse(original_export)
    functions = root.find("FUNCTIONS")
    function = functions.find("FUNCTION[@NAME='min_int']")
    start = int(function.get("ENTRY_POINT"), 16)
    end = int(function.find("ADDRESS_RANGE").get("END"), 16)
    case_name = f"switchD_ram:{start:x}::caseD_0"
    if case in ("target", "namespaced-target"):
        function.set("NAME", "main_app::caseD_0" if case == "namespaced-target" else case_name)
        function.find("TYPEINFO_CMT").text = "int caseD_0(int a, int b)"
        hook = "caseD_0"
    else:
        # The overwritten window starts after ENDBR64 and ends at the first store's end.
        start += 11 if case == "after-window" else 10
        node = ET.SubElement(functions, "FUNCTION", NAME=case_name, ENTRY_POINT=f"ram:{start:x}")
        ET.SubElement(node, "ADDRESS_RANGE", START=f"ram:{start:x}", END=f"ram:{end:x}")
        if case == "overlay":
            ET.SubElement(node, "ADDRESS_RANGE", START="bank::ram:71000000", END="bank::ram:71000000")
        hook = "min_int"
    export, rec, output, receipt = (tmp_path / name for name in ("input.xml", "hook.re.c", "output", "receipt.yaml"))
    root.write(export)
    rec.write_text(f"int @{hook}(int a, int b) {{ return a + b; }}")
    output.write_bytes(b"existing image")
    receipt.write_text("existing receipt\n")

    status = main([str(binary), str(export), str(rec), "-o", str(output), "-r", str(receipt)])

    if case == "after-window":
        assert status == 0
        assert Binary(output).read(start, end - start + 1) == Binary(binary).read(start, end - start + 1)
    else:
        assert status == 1
        diagnostic = capsys.readouterr().err
        if case in ("target", "namespaced-target"):
            assert "hook 'caseD_0' must match exactly one original function, found 0" in diagnostic
        else:
            assert f"overlaps a Ghidra switch case at {start:#x}" in diagnostic
        assert output.read_bytes() == b"existing image"
        assert receipt.read_text() == "existing receipt\n"


@pytest.mark.parametrize("namespaced", [False, True], ids=["duplicate-record", "namespace-collision"])
def test_recr_rejects_ambiguous_hook(sample_elf, sample_xml, tmp_path, capsys, namespaced):
    root = ET.parse(sample_xml)
    nodes = root.find("FUNCTIONS")
    function = nodes.find("FUNCTION[@NAME='min_int']")
    if namespaced:
        function.set("NAME", "main_app::min_int")
        nodes.find("FUNCTION[@NAME='abs_int']").set("NAME", "other_app::min_int")
    else:
        nodes.append(function)
    export, rec = tmp_path / "duplicate.xml", tmp_path / "duplicate.re.c"
    output = tmp_path / "output"
    root.write(export)
    rec.write_text("int @min_int(int a, int b) { return a + b; }")
    assert main([str(sample_elf), str(export), str(rec), "-o", str(output)]) == 1
    diagnostic = capsys.readouterr().err
    assert "must match exactly one original function, found 2" in diagnostic
    assert f"{function.get('NAME')!r} at {int(function.get('ENTRY_POINT'), 16):#x}" in diagnostic
    if namespaced:
        assert "'other_app::min_int' at 0x" in diagnostic
    assert not output.exists()


@pytest.mark.parametrize("marker", ("@", "@@"))
def test_recr_selects_a_duplicate_by_explicit_entry(tmp_path: Path, capsys, marker: str) -> None:
    assembly, binary, xml, source, output = (
        tmp_path / name for name in ("input.s", "program", "input.xml", "hook.re.c", "patched")
    )
    assembly.write_text("""
        .text
        .globl _start
    _start:
        call first
        mov %eax, %ebx
        call second
        imul $10, %eax
        lea (%rax,%rbx), %edi
        mov $60, %eax
        syscall
    first:
        mov $2, %eax
        ret
    second:
        mov $3, %eax
        ret
    spare:
        .fill 128, 1, 0x90
        ret
    """)
    subprocess.run(["gcc", "-nostdlib", "-no-pie", str(assembly), "-o", str(binary)], check=True)
    image = Binary(binary)
    root = ET.fromstring('<PROGRAM><PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default"/><FUNCTIONS/></PROGRAM>')
    functions = root.find("FUNCTIONS")
    for label, name, size in (("first", "left::value", 6), ("second", "right::value", 6), ("spare", "spare", 129)):
        entry = image.symbol_address(label)
        node = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=f"{entry:x}")
        ET.SubElement(node, "ADDRESS_RANGE", START=f"{entry:x}", END=f"{entry + size - 1:x}")
        if label != "spare":
            ET.SubElement(node, "TYPEINFO_CMT").text = "int value(void)"
    ET.ElementTree(root).write(xml)
    source.write_text(f"int {marker}value(void) {{ return value() + 1; }}")
    args = [str(binary), str(xml), str(source), "-o", str(output), "--hook-entry",
            f"value={image.symbol_address('second'):#x}"]
    if marker == "@":
        assert main(args) == 1
        assert "--hook-entry requires @@" in capsys.readouterr().err
        assert not output.exists()
    else:
        assert main([*args[:-1], f"value={image.symbol_address('second') + 1:#x}"]) == 1
        assert "must match exactly one original function" in capsys.readouterr().err
        assert main(args) == 0
        assert subprocess.run([binary]).returncode == 32
        assert subprocess.run([output]).returncode == 42


@pytest.mark.parametrize(("marker", "alternate_entry"), [("@", False), ("@@", False), ("@@", True)])
def test_recr_force_rechecks_scanned_x86_instruction_interiors(tmp_path: Path, capsys, marker, alternate_entry):
    assembly, binary, xml, source, output = (
        tmp_path / name for name in ("input.s", "program", "input.xml", "hook.re.c", "patched")
    )
    alternate = "jmp holder+2" if alternate_entry else "ret"
    assembly.write_text(f"""
        .text
        .globl _start
    _start:
        call transform
        mov %eax, %edi
        mov $60, %eax
        syscall
    transform:
        mov $3, %eax
        ret
    holder:
        .byte 0x48, 0xb8, 0xe9
        .long transform + 1 - (. + 4)
        .fill 3, 1, 0
        ret
    alternate:
        {alternate}
    spare:
        .fill 128, 1, 0x90
        ret
    spare_end:
    """)
    subprocess.run(["gcc", "-nostdlib", "-pie", "-Wl,--no-dynamic-linker", str(assembly), "-o", str(binary)], check=True)
    image = Binary(binary)
    root = ET.fromstring('<PROGRAM><PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default"/><FUNCTIONS/></PROGRAM>')
    functions = root.find("FUNCTIONS")
    for label, stop in (("transform", "holder"), ("holder", "alternate"), ("alternate", "spare"), ("spare", "spare_end")):
        entry = image.symbol_address(label)
        end = image.symbol_address(stop)
        node = ET.SubElement(functions, "FUNCTION", NAME=label, ENTRY_POINT=f"{entry:x}")
        ET.SubElement(node, "ADDRESS_RANGE", START=f"{entry:x}", END=f"{end - 1:x}")
        if label == "transform":
            ET.SubElement(node, "TYPEINFO_CMT").text = "int transform(void)"
    ET.ElementTree(root).write(xml)
    assert main(["--inspect", "--json", str(binary), str(xml), "transform", "spare"]) == 0
    transform, spare = json.loads(capsys.readouterr().out)["entries"]
    assert transform["normal_error"]["reason"] == "scanned-entry-reference"
    assert transform["hook"] == (None if alternate_entry else "@@")
    assert spare["hook"] == "@"
    source.write_text(f"int {marker}transform(void) {{ return transform() + 1; }}")
    result = main([str(binary), str(xml), str(source), "-o", str(output)])
    if marker == "@" or alternate_entry:
        assert result == 1
        assert "into its entry window" in capsys.readouterr().err
        assert not output.exists()
    else:
        assert result == 0
        assert subprocess.run([binary]).returncode == 3
        assert subprocess.run([output]).returncode == 4


@pytest.mark.parametrize("lengths", [(8, 12), (4, 4), (4, 12, 16)], ids=["no-short-entry", "tie", "three-entries"])
def test_recr_short_hook_exception_requires_two_unequal_entries(sample_elf, tmp_path, capsys, lengths):
    root = ET.Element("PROGRAM")
    ET.SubElement(root, "PROCESSOR", LANGUAGE_PROVIDER="x86:LE:64:default:gcc")
    functions = ET.SubElement(root, "FUNCTIONS")
    for index, length in enumerate(lengths):
        start = 0x1000 + index * 0x10
        node = ET.SubElement(functions, "FUNCTION", NAME="target", ENTRY_POINT=f"{start:x}")
        ET.SubElement(node, "ADDRESS_RANGE", START=f"{start:x}", END=f"{start + length - 1:x}")
    export, rec, output = tmp_path / "duplicate.xml", tmp_path / "duplicate.re.c", tmp_path / "output"
    ET.ElementTree(root).write(export)
    rec.write_text("int @target(void) { return 0; }")
    assert main([str(sample_elf), str(export), str(rec), "-o", str(output)]) == 1
    assert f"must match exactly one original function, found {len(lengths)}" in capsys.readouterr().err
    assert not output.exists()


def test_patchstream_placement_failure_preserves_an_existing_output(sample_elf, sample_xml, tmp_path, capsys):
    rec, output = tmp_path / "too_large.re.c", tmp_path / "output"
    rec.write_text('int @min_int(int a, int b) { __asm__ volatile(".rept 500\\n nop\\n .endr"); return a + b; }')
    output.write_bytes(b"previous output")
    args = [str(sample_elf), str(sample_xml), str(rec), "-o", str(output)]
    assert main([*args, "-p", str(tmp_path / "patch")]) == 1
    assert "insufficient cleared executable space" in capsys.readouterr().err
    assert output.read_bytes() == b"previous output"
    assert not (tmp_path / "patch").exists()
    assert main(args) == 0
    assert ".text2" in capsys.readouterr().err
    subprocess.run([output], check=True)


def test_patchstream_writable_data_requires_a_writable_receipt_range(sample_elf, sample_xml, tmp_path, capsys):
    rec = tmp_path / "writable.re.c"
    rec.write_text("volatile int state = 3; int @min_int(int a, int b) { return state++; }")
    output = tmp_path / "output"
    args = [str(sample_elf), str(sample_xml), str(rec), "-o", str(output)]
    assert main([*args, "--yolopatchstream", str(tmp_path / "patch")]) == 1
    diagnostic = capsys.readouterr().err
    assert re.search(r"insufficient cleared space for \.data(?:\.\w+)? \(4 contiguous bytes\)", diagnostic)
    assert "needs rw permissions" in diagnostic
    assert "0 usable bytes across 0 cleared ranges" in diagnostic
    assert not output.exists() and not (tmp_path / "patch").exists()
    assert main(args) == 0
    assert ".data2" in capsys.readouterr().err
    subprocess.run([output], check=True)


def test_recr_undefined_import_identifies_the_export_and_reference(sample_elf, sample_xml, tmp_path, capsys):
    rec = tmp_path / "unresolved.re.c"
    rec.write_text("extern int absent_value; int @min_int(int a, int b) { return absent_value; }")
    output = tmp_path / "output"
    assert main([str(sample_elf), str(sample_xml), str(rec), "-o", str(output)]) == 1
    diagnostic = capsys.readouterr().err
    assert "import at .text.__recr_hook_min_int+" in diagnostic
    assert "undefined exported symbol 'absent_value'" in diagnostic
    assert str(sample_xml) in diagnostic
    assert not output.exists()


def test_recr_missing_compiler_names_the_executable_and_option(sample_elf, sample_xml, tmp_path, capsys):
    compiler = tmp_path / "unavailable-gcc"
    output = tmp_path / "output"
    rec = tmp_path / "hook.re.c"
    rec.write_text("int @min_int(int a, int b) { return a; }")
    assert main([
        str(sample_elf), str(sample_xml), str(rec), "--cc", str(compiler), "-o", str(output),
    ]) == 1
    diagnostic = capsys.readouterr().err
    assert f"compiler executable {str(compiler)!r} was not found for x86_64" in diagnostic
    assert "Check PATH or --cc" in diagnostic
    assert not output.exists()


@pytest.mark.parametrize("entry", [0x8ffff000, 0x90001000], ids=["below", "above"])
def test_hook_intersects_signed_relocation_limits(entry: int) -> None:
    # CALL and LEA require opposite ends of the signed range at the only valid start.
    base = 0x90000000
    low = Symbol("low", "SHN_ABS", 0x10000005)
    high = Symbol("high", 2, 4)
    code = Section(".text", bytes.fromhex("e800000000 488d0500000000 c3"), 6, 1, [
        Relocation(1, ENUM_RELOC_TYPE_x64["R_X86_64_PLT32"], low, -4),
        Relocation(8, ENUM_RELOC_TYPE_x64["R_X86_64_PC32"], high, 3),
    ])
    data = Section(".data", bytes(16), 3, 1)
    space = Space([PermissionRange(base - 32, base + 32, 5), PermissionRange(0x110000000, 0x110000010, 6)])
    place(Object({1: code, 2: data}, {}), space, {}, X86_64ISA(), hook_entries={Symbol("hook", 1, 0): entry})
    fragment, = code.fragments
    assert fragment.address == base
    assert fragment.data == bytes.fromhex("e800000080 488d05ffffff7f c3")


@pytest.mark.parametrize("extra", [0, 1], ids=["last-start", "one-too-far"])
def test_hook_intersects_import_and_entry_reach(extra: int) -> None:
    entry = 0x10000000
    hook = Symbol("hook", 1, 3)
    remote = Symbol("remote", "SHN_UNDEF", 0)
    code = Section(".text", bytes.fromhex("909090 e800000000 c3"), 6, 1, [
        Relocation(4, ENUM_RELOC_TYPE_x64["R_X86_64_PLT32"], remote, -4),
    ])
    # The smaller slot is in range of remote but out of reach of the entry jump.
    last = 0x90000001
    ranges = [PermissionRange(last - 16, last + 16, 5), PermissionRange(last + 32, last + 41, 5)]
    space = Space(ranges)
    imports = {"remote": 0x110000008 + extra}
    extension = Object({1: code}, {})
    if extra:
        with pytest.raises(ValueError, match="R_X86_64_PLT32.*remote"):
            place(extension, space, imports, X86_64ISA(), hook_entries={hook: entry})
        assert space.ranges == ranges and not code.fragments
    else:
        fragment, = place(extension, space, imports, X86_64ISA(), hook_entries={hook: entry})
        assert fragment.address == last
        assert X86_64.jump(entry, code.address(hook.offset)) == bytes.fromhex("e9ffffff7f")
        assert fragment.data == bytes.fromhex("909090 e8ffffff7f c3")


def test_hook_keeps_preferred_start_with_absolute_and_forward_references() -> None:
    base = 0x100000000
    low = Symbol("low", "SHN_ABS", 0x1234)
    later = Symbol("later", 2, 0)
    code = Section(".text", bytes.fromhex("b800000000 e800000000 c3") + bytes(8), 6, 16, [
        Relocation(1, ENUM_RELOC_TYPE_x64["R_X86_64_32"], low, 0),
        Relocation(6, ENUM_RELOC_TYPE_x64["R_X86_64_PLT32"], later, -4),
        Relocation(11, ENUM_RELOC_TYPE_x64["R_X86_64_PC64"], low, 0),
    ])
    extension = Object({1: code, 2: Section(".text.later", b"\xc3", 6, 1)}, {})
    space = Space([PermissionRange(base, base + 64, 5)])
    hook, callee = place(extension, space, {}, X86_64ISA(), hook_entries={Symbol("hook", 1, 0): base + 0x1000})
    assert hook.address == base + 32 and callee.address == base + 51
    assert hook.data[:11] == bytes.fromhex("b834120000 e809000000 c3")
    assert int.from_bytes(hook.data[11:], "little", signed=True) == 0x1234 - (hook.address + 11)


def test_hook_call_to_split_section_uses_final_instruction_addresses() -> None:
    target = Symbol("target", 1, 0)
    callee = Section(".text.target", b"\x90" * 13 + b"\xc3", 6, 1)
    caller = Section(".text.caller", bytes.fromhex("e800000000 c3"), 6, 1, [
        Relocation(1, ENUM_RELOC_TYPE_x64["R_X86_64_PLT32"], target, -4),
    ])
    # Account for the call's PC bias before looking up the split target.
    ranges = [
        PermissionRange(0x1000, 0x100a, 5), PermissionRange(0x2000, 0x200a, 5), PermissionRange(0x3000, 0x3006, 5),
    ]
    hooks = {target: 0x4000, Symbol("caller", 2, 0): 0x5000}
    place(Object({1: callee, 2: caller}, {}), Space(ranges), {}, X86_64ISA(), hook_entries=hooks)
    assert len(callee.fragments) == 2
    fragment, = caller.fragments
    assert fragment.address == 0x3000
    assert fragment.address + 5 + int.from_bytes(fragment.data[1:5], "little", signed=True) == callee.address(0)


def _split_call(code: bytes, relocations: list[Relocation], isa: X86_64ISA, growth: Growth | None = None) -> Section:
    # Only one instruction and a five-byte bridge fit in the first slot. The original
    # section offsets are out of rel32 reach of either slot.
    base = 0x100000000
    section = Section(".text", code + b"\x90" * 6 + b"\xc3", 6, 1, relocations)
    slots = [PermissionRange(base, base + len(code) + 5, 5), PermissionRange(base + 256, base + 263, 5)]
    place(Object({1: section}, {}), Space(slots, growth), {}, isa)
    return section


@pytest.mark.parametrize("prefix", ["", "67"], ids=["rip", "eip"])
def test_split_nop_and_prefetch(prefix: str) -> None:
    """SDM vol. 2B. Only the prefetch has an address to preserve across a split."""
    nop = bytes.fromhex(prefix + "0f1f0500000000")
    first, second = _split_call(nop, [], X86_64ISA()).fragments
    assert (first.address, second.address) == (0x100000000, 0x100000100)
    assert first.data == nop + b"\xe9" + (256 - len(nop) - 5).to_bytes(4, "little")
    assert second.data == b"\x90" * 6 + b"\xc3"
    with pytest.raises(ValueError, match="unrelocated PC-relative operand"):
        _split_call(bytes.fromhex(prefix + "0f180500000000"), [], X86_64ISA())


@pytest.mark.parametrize("kind", ["R_X86_64_PC32", "R_X86_64_PLT32"])
@pytest.mark.parametrize("prefix", ["", "6748"], ids=["plain", "prefixed"])
@pytest.mark.parametrize("delta", [-0x80000001, -0x80000000, -1, 0, 1, 0x7fffffff, 0x80000000])
def test_split_call_uses_final_elf_displacement(kind: str, prefix: str, delta: int) -> None:
    op = bytes.fromhex(prefix + "e8")
    code = op + bytes(4)
    target = Symbol("target", "SHN_ABS", 0x100000000 + len(code) + delta)
    fixup = Relocation(len(op), ENUM_RELOC_TYPE_x64[kind], target, -4)
    if not delta or not -0x80000000 <= delta <= 0x7fffffff:
        problem = "zero displacement" if not delta else "signed 32-bit"
        with pytest.raises(ValueError, match=rf"{kind}.*target.*{problem}"):
            _split_call(code, [fixup], X86_64ISA())
        return
    first, second = _split_call(code, [fixup], X86_64ISA()).fragments
    assert (first.address, second.address) == (0x100000000, 0x100000100)
    bridge = b"\xe9" + (256 - len(code) - 5).to_bytes(4, "little")
    assert first.data == op + delta.to_bytes(4, "little", signed=True) + bridge
    assert second.data == b"\x90" * 6 + b"\xc3"


@pytest.mark.parametrize("kind", ["R_X86_64_PC32", "R_X86_64_PLT32"])
@pytest.mark.parametrize("section_symbol", [False, True], ids=["named", "section"])
@pytest.mark.parametrize("leading", ["", "90 6748"], ids=["plain", "prefixed"])
def test_split_call_next_same_section(
    sample_elf: Path, kind: str, section_symbol: bool, leading: str,
) -> None:
    op = bytes.fromhex(leading + "e8")
    end = len(op) + 4
    target = Symbol("", 7, 0, section_symbol=True) if section_symbol else Symbol("next", 7, end)
    fixup = Relocation(len(op), ENUM_RELOC_TYPE_x64[kind], target, len(op) if section_symbol else -4)
    # RELA supplies the displacement even when the object bytes are nonzero.
    code = op + (bytes.fromhex("7f000000") if leading else bytes(4)) + bytes.fromhex("58 9090909090 c3")
    expected = op + bytes(4) + code[end:]

    def extension() -> Object:
        return Object({7: Section(".text", code, 6, 1, [fixup])}, {})

    isa = X86_64ISA()
    intact, = place(extension(), Space([PermissionRange(0x1000, 0x1010, 5)]), {}, isa)
    assert intact.address == 0x1000 and intact.data == expected
    # A bridge between CALL and POP would change both the pushed RIP and
    # whether CET creates a shadow-stack entry.
    slots = [PermissionRange(0x1000, 0x1000 + end + 5, 5), PermissionRange(0x1100, 0x1107, 5)]
    current, space = extension(), Space(slots)
    with pytest.raises(ValueError, match="cannot split .*CALL to the next instruction"):
        place(current, space, {}, isa)
    assert space.ranges == slots and not current.sections[7].fragments

    growth = Growth(ELF(sample_elf))
    space = Space(slots, growth)
    grown, = place(extension(), space, {}, isa, hook_entries={Symbol("entry", 7, 0): 0x1000})
    assert space.ranges == slots and grown.address == growth.sections[5].start
    assert grown.data == expected


@pytest.mark.parametrize(("symbol", "addend", "target"), [
    (Symbol("start", 7, 0), -4, 0x1000),
    (Symbol("before", 7, 4), -4, None),
    (Symbol("after", 7, 6), -4, 0x1101),
    (Symbol("", 7, 0, section_symbol=True), 2, 0x1101),
    (Symbol("other", 8, 5), -4, 0x1205),
    (Symbol("", 8, 0, section_symbol=True), 1, 0x1205),
    (Symbol("external", "SHN_UNDEF", 0), -4, 0x1300),
], ids=["start", "before", "after", "section", "other", "other-section", "external"])
def test_split_call_near_continuation(symbol: Symbol, addend: int, target: int | None) -> None:
    fixup = Relocation(1, ENUM_RELOC_TYPE_x64["R_X86_64_PC32"], symbol, addend)
    caller = Section(".text", bytes.fromhex("e800000000 58 9090909090 c3"), 6, 1, [fixup])
    other = Section(".text", bytes.fromhex("9090909090 c3"), 6, 1)
    slots = [
        PermissionRange(0x1000, 0x100a, 5), PermissionRange(0x1100, 0x1107, 5), PermissionRange(0x1200, 0x1206, 5),
    ]
    extension = Object({7: caller, 8: other}, {})
    if target is None:
        with pytest.raises(ValueError, match="non-instruction boundary in split section"):
            place(extension, Space(slots), {}, X86_64ISA())
        return
    first, second, callee = place(extension, Space(slots), {"external": 0x1300}, X86_64ISA())
    assert (first.address, second.address, callee.address) == (0x1000, 0x1100, 0x1200)
    assert first.data == b"\xe8" + (target - 0x1005).to_bytes(4, "little", signed=True) + bytes.fromhex("e9f6000000")
    assert second.data == caller.data[5:]


@pytest.mark.parametrize("fields", [
    [], [("PC32", 2)], [("PLT32", 4)], [("PC64", 3)], [("32", 3)],
    [("PC32", 3), ("PLT32", 3)], [("PC32", 3), ("PC32", 2)],
], ids=[
    "local", "early", "late", "wide", "absolute", "duplicate", "overlap",
])
def test_split_call_next_requires_exact_rel32_fixup(fields: list[tuple[str, int]]) -> None:
    code = bytes.fromhex("6748 e800000000")
    # Fits both the signed PC-relative and unsigned absolute fields.
    symbol = Symbol("target", "SHN_ABS", 0x90000020)
    fixes = [Relocation(offset, ENUM_RELOC_TYPE_x64["R_X86_64_" + kind], symbol, -4) for kind, offset in fields]
    with pytest.raises(ValueError, match="cannot split .*CALL"):
        _split_call(code, fixes, X86_64ISA())


def test_split_call_reports_an_unsupported_relocation() -> None:
    target = Symbol("target", "SHN_ABS", 0x100000020)
    fixup = Relocation(1, ENUM_RELOC_TYPE_x64["R_X86_64_PLT32"], target, -4)
    unknown = Relocation(5, 999, target, 0)
    with pytest.raises(ValueError, match="unsupported x86_64 relocation 999"):
        _split_call(bytes.fromhex("e800000000"), [fixup, unknown], X86_64ISA())


@pytest.mark.parametrize("op", ["ff94e8", "b8"], ids=["indirect-call", "mov"])
def test_split_call_ignores_other_operands(op: str) -> None:
    # The indirect CALL's SIB byte resembles the E8 opcode.
    opcode = bytes.fromhex(op)
    symbol = Symbol("offset", "SHN_ABS", 42)
    fixup = Relocation(len(opcode), ENUM_RELOC_TYPE_x64["R_X86_64_32S"], symbol, 0)
    first, _ = _split_call(opcode + bytes(4), [fixup], X86_64ISA()).fragments
    assert first.data[:-5] == opcode + bytes.fromhex("2a000000")


def test_split_indirect_call_first_placement() -> None:
    # The section offset is not a previously linked return address.
    code = bytes.fromhex("ffd7")
    first, _ = _split_call(code, [], X86_64ISA()).fragments
    assert first.data[:-5] == code
    with pytest.raises(ValueError, match="cannot split|cannot encode"):
        _split_call(bytes.fromhex("ff1500000000"), [], X86_64ISA())


def test_split_call_next_with_growth(sample_elf: Path) -> None:
    code = bytes.fromhex("e800000000")
    growth = Growth(ELF(sample_elf))
    intact, = _split_call(code, [], X86_64ISA(), growth).fragments
    assert intact.address == growth.sections[5].start
    assert intact.data == code + b"\x90" * 6 + b"\xc3"

    # A successful trial split must retain the final displacement check.
    target = Symbol("target", "SHN_ABS", 0x100000005)
    fixup = Relocation(1, ENUM_RELOC_TYPE_x64["R_X86_64_PLT32"], target, -4)
    with pytest.raises(ValueError, match="R_X86_64_PLT32.*target.*zero displacement"):
        _split_call(code, [fixup], X86_64ISA(), Growth(ELF(sample_elf)))


def test_split_call_placeholder_checks_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    isa = X86_64ISA()
    can_encode = isa.can_encode
    checked = []

    def reject_call(instruction: Instruction, address: int) -> bool:
        if instruction.type is InstructionType.OUTLINE_RESULT_CALL:
            checked.append((instruction.original_data, address))
            return False
        return can_encode(instruction, address)

    monkeypatch.setattr(isa, "can_encode", reject_call)
    symbol = Symbol("target", "SHN_ABS", 0x100000020)
    fixup = Relocation(1, ENUM_RELOC_TYPE_x64["R_X86_64_PC32"], symbol, -4)
    with pytest.raises(ValueError, match="cannot encode split instruction e8"):
        _split_call(bytes.fromhex("e800000000"), [fixup], isa)
    assert checked == [(bytes.fromhex("e800000000"), 0x100000000)]


def test_split_local_call_cannot_become_call_next() -> None:
    # A normal CALL into the second fragment must reach the intended NOP.
    first, second = _split_call(bytes.fromhex("e801000000"), [], X86_64ISA()).fragments
    assert first.data == bytes.fromhex("e8fc000000 e9f6000000")
    assert second.data == b"\x90" * 6 + b"\xc3"

    # In reverse placement order the target would immediately follow CALL.
    section = Section(".text", b"\x90" * 6 + bytes.fromhex("c3 e8f4ffffff"), 6, 1)
    slots = [PermissionRange(0x1000, 0x1005, 5), PermissionRange(0x1005, 0x100c, 5)]
    with pytest.raises(ValueError, match="cannot split .*CALL"):
        place(Object({1: section}, {}), Space(slots), {}, X86_64ISA())


def test_split_section_promotes_a_short_branch_to_a_distant_fragment():
    code = bytes.fromhex("31c0 7402 90 c3 b807000000 c3")
    # The original section fits in one slot before promotion, so both slots
    # are just smaller than the section. A final fragment has no stitch jump.
    code += b"\x90\x90\xc3"
    section = Section(".text.example", code, 6, 1)
    ranges = [PermissionRange(0x10000, 0x1000c, 5), PermissionRange(0x20000, 0x2000c, 7)]
    isa = X86_64ISA()
    fragments = place(Object({1: section}, {}), Space(ranges), {}, isa)
    assert len(fragments) == 2
    assert {fragment.address: fragment.permissions for fragment in fragments} == {0x10000: 5, 0x20000: 7}
    first = fragments[0]
    branch = isa.disassemble(Image(bytes(first.data), first.address), first.address + 2)
    assert branch.length == 6
    assert branch.flows_to == [Address.absolute(fragments[1].address), Address.absolute(first.address + 8)]
    # At an artificial origin of zero the same backward displacement wraps.
    relative = isa.disassemble(Image(bytes(first.data), 0), 2)
    assert relative.flows_to[0] == Address.absolute((fragments[1].address - first.address) % (1 << 64))


@pytest.mark.parametrize(("head", "size"), [
    ("9090", 12), ("eb00", 12), ("7500", 13), ("e802000000", 12),
], ids=["nop", "jmp", "jcc", "call"])
def test_split_x87_save_after_branch(head: str, size: int) -> None:
    # FLD1 records its PC. FNSTENV [RBX] exposes it after the bridge.
    code = bytes.fromhex(head + " d9e8 d933 90909090909090 c3")
    section = Section(".text", code, 6, 1)
    slots = [PermissionRange(0x1000, 0x1000 + size, 5), PermissionRange(0x1100, 0x110a, 5)]
    with pytest.raises(ValueError, match="cannot encode split instruction d9 e8"):
        place(Object({7: section}, {}), Space(slots), {}, X86_64ISA())


def test_split_x87_save_with_growth(sample_elf: Path) -> None:
    code = bytes.fromhex("eb00 d9e8 d933 90909090909090 c3")
    slots = [PermissionRange(0x1000, 0x100c, 5), PermissionRange(0x1100, 0x110a, 5)]
    growth = Growth(ELF(sample_elf))
    space = Space(slots, growth)
    isa = X86_64ISA()
    intact, = place(Object({7: Section(".text", code, 6, 1)}, {}), space, {}, isa)
    assert intact.data == code and intact.address == growth.sections[5].start
    assert space.ranges == slots

    # FNSTSW AX is a control operation. Its own PC is never saved.
    control = Section(".text", bytes.fromhex("eb00 dfe0") + code[4:], 6, 1)
    first, second = place(Object({7: control}, {}), Space(slots), {}, isa)
    assert first.data == bytes.fromhex("e900000000 dfe0 e9f4000000")
    assert second.data == code[4:]


@pytest.mark.parametrize(("observer", "flags", "blocked"), [
    ("d933", 6, True), ("9bd933", 6, True), ("dd33", 6, True),
    ("480fae03", 6, True), ("480fae23", 6, True),
    ("d933", 2, False), ("b8d9330000", 6, False), ("d92b", 6, False), ("0fae0b", 6, False),
    ("60d933", 6, True), ("600fae0b", 6, False),
    # A second instruction stream can start inside the linear MOV operand.
    ("eb01b0d933", 6, True), ("7501b0d933", 6, True), ("e801000000b0d933", 6, True),
    ("eb01b890d93390", 6, True), ("eb00b8d9339090", 6, False),
    ("75feb8d9339090", 6, False), ("ffe0b8d9339090", 6, True),
    ("eb01b8c3d93390", 6, False), ("c3d933", 6, True),
], ids=[
    "fnstenv", "fstenv", "fnsave", "fxsave64", "xsave64", "data", "immediate", "fldcw", "fxrstor",
    "undecoded-save", "undecoded-restore",
    "jmp-save", "jcc-save", "call-save", "jmp-nop-save", "jmp-mov", "loop-mov", "indirect",
    "jmp-ret", "unlisted-save",
])
@pytest.mark.parametrize("hook", [False, True], ids=["deferred", "hook"])
def test_split_x87_other_section(observer: str, flags: int, blocked: bool, hook: bool) -> None:
    writer = Section(".text.writer", bytes.fromhex("eb00 d9e8") + b"\x90" * 9 + b"\xc3", 6, 1)
    other = Section(".other", bytes.fromhex(observer + " c3"), flags, 1)
    extension = Object({7: writer, 8: other}, {})
    slots = [
        PermissionRange(0x1000, 0x100c, 5), PermissionRange(0x1100, 0x110a, 5),
        PermissionRange(0x1200, 0x1200 + len(other.data), 5),
    ]
    entries = {Symbol("writer", 7, 0): 0x1000} if hook else {}
    if blocked:
        with pytest.raises(ValueError, match="cannot encode split instruction d9 e8"):
            place(extension, Space(slots), {}, X86_64ISA(), hook_entries=entries)
        return
    place(extension, Space(slots), {}, X86_64ISA(), hook_entries=entries)
    first, second = writer.fragments
    assert first.data == bytes.fromhex("e900000000 d9e8 e9f4000000")
    assert second.data == writer.data[4:]


@pytest.mark.parametrize("source", [
    "symbol", "function", "hook", "PC32", "PLT32", "64", "table", "text-table", "local", "lea", "trailing",
])
@pytest.mark.parametrize("offset", [1, 5], ids=["save", "ret"])
def test_split_x87_other_entry(source: str, offset: int) -> None:
    writer = Section(".text.writer", bytes.fromhex("eb00 d9e8") + b"\x90" * 9 + b"\xc3", 6, 1)
    # At offset 0 MOV EAX, imm32 consumes D9 33. At offset 1 those bytes save FIP.
    observer = Section(".text.save", bytes.fromhex("b8 d9339090 c3"), 6, 1)
    extension = Object({7: writer, 8: observer}, {})
    slots = [
        PermissionRange(0x1000, 0x100c, 5), PermissionRange(0x1100, 0x110a, 5),
        PermissionRange(0x1200, 0x1206, 5),
    ]
    entry = Symbol("entry", 8, offset)
    hooks = {}
    if source == "symbol":
        extension.symbols[entry.name] = entry
    elif source == "function":
        extension.function_symbols = (entry,)
    elif source == "hook":
        hooks[entry] = 0x1200
    elif source in ("PC32", "PLT32"):
        symbol = entry if source == "PLT32" else Symbol("", 8, 0)
        fixup = Relocation(1, ENUM_RELOC_TYPE_x64["R_X86_64_" + source], symbol, offset - symbol.offset - 4)
        extension.sections[9] = Section(".text.jump", bytes.fromhex("e900000000"), 6, 1, [fixup])
        slots.append(PermissionRange(0x1300, 0x1305, 5))
    elif source == "local":
        # The original displacement points to the opposite entry. RELA replaces it.
        observer.data = b"\xe9" + (6 - offset).to_bytes(4, "little") + observer.data
        fixup = Relocation(1, ENUM_RELOC_TYPE_x64["R_X86_64_PC32"], Symbol("", 8, 0), 1 + offset)
        observer.relocations.append(fixup)
        slots[-1] = PermissionRange(0x1200, 0x1200 + len(observer.data), 5)
    elif source == "lea":
        observer.data = bytes.fromhex("488d05") + offset.to_bytes(4, "little") + observer.data
        slots[-1] = PermissionRange(0x1200, 0x1200 + len(observer.data), 5)
    elif source == "trailing":
        # In CMP [RIP + disp32], imm8 the RIP base includes the trailing byte.
        fixup = Relocation(2, ENUM_RELOC_TYPE_x64["R_X86_64_PC32"], Symbol("", 8, 0), offset - 5)
        extension.sections[9] = Section(".text.ref", bytes.fromhex("833d 00000000 00 c3"), 6, 1, [fixup])
        slots.append(PermissionRange(0x1300, 0x1308, 5))
    else:
        kind = "R_X86_64_64" if source == "64" else "R_X86_64_PC32"
        fixup = Relocation(0, ENUM_RELOC_TYPE_x64[kind], Symbol("", 8, 0), offset)
        table = Section(".table", bytes(8), 6 if source == "text-table" else 2, 1, [fixup])
        extension.sections[9] = table
        slots.append(PermissionRange(0x1300, 0x1308, table.permissions))
    if offset == 1:
        with pytest.raises(ValueError, match="cannot encode split instruction d9 e8"):
            place(extension, Space(slots), {}, X86_64ISA(), hook_entries=hooks)
        return
    place(extension, Space(slots), {}, X86_64ISA(), hook_entries=hooks)
    first, second = writer.fragments
    assert first.data == bytes.fromhex("e900000000 d9e8 e9f4000000")
    assert second.data == writer.data[4:]
    if source == "local":
        assert observer.fragments[0].data[:5] == bytes.fromhex("e905000000")


@pytest.mark.parametrize("opcode", ["e8", "e9"], ids=["call", "jmp"])
def test_split_x87_alternate_continuation(opcode: str) -> None:
    # A second entry in MOV RAX, imm64 calls or jumps to RET. Only the CALL
    # returns to FNSTENV, even though the unlinked rel32 field is zero in both.
    code = bytes.fromhex("48b8 " + opcode + " 00000000 d933 90 c3")
    fixup = Relocation(3, ENUM_RELOC_TYPE_x64["R_X86_64_PC32"], Symbol("", 8, 0), 6)
    observer = Section(".text.save", code, 6, 1, [fixup])
    writer = Section(".text.writer", bytes.fromhex("eb00 d9e8") + b"\x90" * 9 + b"\xc3", 6, 1)
    extension = Object({7: writer, 8: observer}, {"entry": Symbol("entry", 8, 2)})
    slots = [
        PermissionRange(0x1000, 0x100c, 5), PermissionRange(0x1100, 0x110a, 5),
        PermissionRange(0x1200, 0x120b, 5),
    ]
    if opcode == "e8":
        with pytest.raises(ValueError, match="cannot encode split instruction d9 e8"):
            place(extension, Space(slots), {}, X86_64ISA())
        return
    place(extension, Space(slots), {}, X86_64ISA())
    assert len(writer.fragments) == 2
    assert observer.fragments[0].data[2:7] == bytes.fromhex("e903000000")


@pytest.mark.parametrize("offset", [5, 9], ids=["save", "nop"])
def test_split_x87_same_section_entry(offset: int) -> None:
    code = bytes.fromhex("eb00 d9e8 b8d9339090 90909090 c3")
    extension = Object({7: Section(".text", code, 6, 1)}, {"entry": Symbol("entry", 7, offset)})
    slots = [PermissionRange(0x1000, 0x100c, 5), PermissionRange(0x1100, 0x110a, 5)]
    if offset == 5:
        with pytest.raises(ValueError, match="cannot encode split instruction d9 e8"):
            place(extension, Space(slots), {}, X86_64ISA())
        return
    first, second = place(extension, Space(slots), {}, X86_64ISA())
    assert first.data == bytes.fromhex("e900000000 d9e8 e9f4000000")
    assert second.data == code[4:]


@pytest.mark.parametrize("save", ["d933", "eb01b0d933"], ids=["direct", "jump"])
def test_split_x87_other_section_with_growth(sample_elf: Path, save: str) -> None:
    isa = X86_64ISA()
    code = bytes.fromhex("eb00 d9e8") + b"\x90" * 9 + b"\xc3"
    observer = Section(".text.save", bytes.fromhex(save + " c3"), 6, 1)
    writer = Section(".text.writer", code, 6, 1)
    slots = [
        PermissionRange(0x1000, 0x100c, 5), PermissionRange(0x1100, 0x110a, 5),
        PermissionRange(0x1200, 0x1200 + len(observer.data), 5),
    ]
    growth = Growth(ELF(sample_elf))
    place(Object({1: writer, 2: observer}, {}), Space(slots, growth), {}, isa)
    intact, = writer.fragments
    assert intact.data == code and intact.address == growth.sections[5].start

    # A later object with no save may split using the same ISA.
    first, second = place(Object({1: Section(".text", code, 6, 1)}, {}), Space(slots), {}, isa)
    assert first.data == bytes.fromhex("e900000000 d9e8 e9f4000000")
    assert second.data == code[4:]


def test_hook_syntax_preserves_comments_and_literals():
    ignored = '/* @comment @@comment */ char s[] = "@literal @@literal";\n// @@line\n'
    source = ignored + (
        'int @@target(void);\nint @@target(void) { return 0; }\nint @other(void) { return 0; }\n'
    )
    rewritten, names, forced = rewrite_hooks(source)
    assert rewritten == ignored + (
        'int __recr_hook_target(void);\nint __recr_hook_target(void) { return 0; }\n'
        'int __recr_hook_other(void) { return 0; }\n'
    )
    assert names == ("target", "other")
    assert forced == {"target"}


@pytest.mark.parametrize("template", [False, True])
def test_only_function_declarations_register_hooks(template):
    untouched = (
        '/* @@ignored */ const char *text = "@target";\n'
        'int prefix@target, @target, @@variable;\n'
        'int (*@callback)(void); typedef int @signature(void);\n'
        'int helper(int @parameter(void)) { int @local; return @other(); }\n'
    )
    source = untouched + 'int (@target)(void); int @target(void) { return 1; }\n'
    rewritten, names, forced = rewrite_hooks(source, template=template)
    assert names == ("target",) and not forced
    assert rewritten == untouched + 'int (__recr_hook_target)(void); int __recr_hook_target(void) { return 1; }\n'


def test_only_references_to_declared_hooks_are_rewritten():
    source = (
        'int @foo(void);\n'
        'int (*p)(void) = &@foo, (*q)(void) = @foo;\n'
        'int @bar(int @foo) { int @foo = 0; return @foo() + @other(); }\n'
    )
    rewritten, names, forced = rewrite_hooks(source)
    assert names == ("foo", "bar") and not forced
    assert rewritten == (
        'int __recr_hook_foo(void);\n'
        'int (*p)(void) = &__recr_hook_foo, (*q)(void) = __recr_hook_foo;\n'
        'int __recr_hook_bar(int @foo) { int @foo = 0; return __recr_hook_foo() + @other(); }\n'
    )


def test_hook_references_in_expressions_and_attributes():
    source = (
        'int @@foo(void); int @bar(void);\n'
        '__typeof__(&@foo) p = &@foo;\n'
        'int __attribute__((@foo)) x;\n'
        'int __attribute__((@bar(1))) y;\n'
        'int f(void) { for (; @foo;) return sizeof(@foo()); return @@bar(); }\n'
    )
    rewritten, names, forced = rewrite_hooks(source)
    assert names == ("foo", "bar") and forced == {"foo"}
    assert rewritten == (
        'int __recr_hook_foo(void); int __recr_hook_bar(void);\n'
        '__typeof__(&__recr_hook_foo) p = &__recr_hook_foo;\n'
        'int __attribute__((@foo)) x;\n'
        'int __attribute__((@bar(1))) y;\n'
        'int f(void) { for (; __recr_hook_foo;) return sizeof(__recr_hook_foo()); return __recr_hook_bar(); }\n'
    )


@pytest.mark.parametrize("metadata", [
    "return-only", "no-entry-types", "empty-parameter-list", "unsupported-formal-return",
])
def test_recr_missing_and_unsupported_ghidra_prototypes(
    input_image, tmp_path: Path, capsys: pytest.CaptureFixture[str], metadata: str,
) -> None:
    binary, original_export = input_image
    xml = ET.parse(original_export)
    function = xml.find("./FUNCTIONS/FUNCTION[@NAME='min_int']")
    type_info = function.find("TYPEINFO_CMT")
    if metadata == "empty-parameter-list":
        type_info.text = "int min_int()"
    elif metadata == "unsupported-formal-return":
        type_info.text = "Result __stdcall min_int(int a, int b)"
        function.find("RETURN_TYPE").set("DATATYPE", "Result *")
    else:
        function.remove(type_info)
    if metadata == "no-entry-types":
        function.remove(function.find("RETURN_TYPE"))
    export, source = tmp_path / "untyped.xml", tmp_path / "hook.re.c"
    xml.write(export)
    source.write_text("int @min_int(int a, int b) { return min_int(a, b); }", encoding="utf-8")
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    args = [str(binary), str(export), str(source), "-o", str(output), "-r", str(receipt)]
    missing = metadata in ("return-only", "no-entry-types")
    if missing:
        assert main(args) == 0
        diagnostic = capsys.readouterr().err
        assert "Ghidra XML export has no usable prototype for 'min_int'" in diagnostic
        assert "Commit Params/Return" in diagnostic and diagnostic.count("[-Wmissing-prototype]") == 1
        assert subprocess.check_output([output]) == subprocess.check_output([binary])

    output.write_bytes(b"previous output")
    receipt.write_bytes(b"previous receipt")
    assert main([*args, "-Werror=missing-prototype" if missing else "-Wno-missing-prototype"]) == 1
    diagnostic = capsys.readouterr().err
    assert "Ghidra XML export has no usable prototype for 'min_int'" in diagnostic
    if missing:
        assert "[-Werror=missing-prototype]" in diagnostic
    else:
        assert "Recr cannot translate the exported signature" in diagnostic
    assert output.read_bytes() == b"previous output"
    assert receipt.read_bytes() == b"previous receipt"


def test_template_uses_entry_before_shared_xml_definition(input_image, tmp_path: Path, capsys) -> None:
    binary, original_export = input_image
    xml = ET.parse(original_export)
    function = xml.find("./FUNCTIONS/FUNCTION[@NAME='min_int']")
    function.remove(function.find("TYPEINFO_CMT"))
    xml.find("./DATATYPES/FUNCTION_DEF[@NAME='min_int']/RETURN_TYPE").set("DATATYPE", "void")
    export, source, header = (tmp_path / name for name in ("missing.xml", "hooks.re.c", "api.h"))
    xml.write(export)
    source.write_text(
        '#include "api.h"\n'
        'int @min_int(int a,\n             int b) { return min_int(a, b); }\n'
    )
    args = [str(binary), str(export), str(source)]
    template = ["--template", *args, "min_int", "max_int", "-o", str(header)]
    assert main(template) == 0
    assert "[-Wmissing-prototype]" in capsys.readouterr().err
    contents = " ".join(header.read_text().split())
    assert "extern int min_int(int a, int b);" in contents
    assert "extern int max_int(int, int);" in contents
    assert main(["--plan", *args]) == 0
    ET.SubElement(function, "TYPEINFO_CMT").text = "int min_int()"
    xml.write(export)
    assert main(template) == 1
    assert "cannot translate the exported signature" in capsys.readouterr().err
    assert " ".join(header.read_text().split()) == contents


@pytest.mark.parametrize("forward", [True, False])
def test_source_prototype_declares_original_for_other_hooks(input_image, tmp_path, capsys, forward):
    binary, original_export = input_image
    xml = ET.parse(original_export)
    function = xml.find("./FUNCTIONS/FUNCTION[@NAME='min_int']")
    function.remove(function.find("TYPEINFO_CMT"))
    # The import candidate by name is unrelated to the selected entry.
    xml.find("./DATATYPES/FUNCTION_DEF[@NAME='min_int']/RETURN_TYPE").set("DATATYPE", "void")
    export, source, output = (tmp_path / name for name in ("missing.xml", "hook.re.c", "patched"))
    xml.write(export)
    prototype = "typedef int Value;\n"
    definition = "Value @min_int(Value a, Value b) { return a < b ? a : b; }\n"
    other = "int @max_int(int a, int b) { return min_int(a, b); }\n"
    if forward:
        source.write_text(prototype + "Value @min_int(Value, Value);\n" + other + definition)
    else:
        source.write_text(prototype + definition + other)
    assert main([str(binary), str(export), str(source), "-o", str(output)]) == 0
    assert capsys.readouterr().err.count("[-Wmissing-prototype]") == 1
    original = subprocess.check_output([binary])
    total = int(original.partition(b" ")[0].removeprefix(b"total="))
    assert subprocess.check_output([output]) == original.replace(str(total).encode(), str(total - 5).encode(), 1)


@pytest.mark.parametrize(("code", "symbol"), [
    pytest.param("long @min_int(int a, int b) { return a; }", "@min_int", id="return-type"),
    pytest.param("int @min_int(unsigned a, int b) { return a; }", "@min_int", id="parameter-type"),
    pytest.param("int @min_int(int a) { return a; }", "@min_int", id="parameter-count"),
    pytest.param("int @min_int(int a, int b, ...) { return a; }", "@min_int", id="variadic"),
    pytest.param("extern int min_int(unsigned a, int b);\n"
                 "int @min_int(int a, int b) { return min_int(a, b); }", "min_int", id="original-redeclaration"),
])
def test_recr_rejects_incompatible_prototypes(
    input_image, tmp_path: Path, capsys: pytest.CaptureFixture[str], code: str, symbol: str,
) -> None:
    binary, export = input_image
    source, output, receipt = tmp_path / "hook.re.c", tmp_path / "output", tmp_path / "receipt"
    source.write_text(code, encoding="utf-8")
    output.write_bytes(b"previous output")
    receipt.write_bytes(b"previous receipt")

    assert main([str(binary), str(export), str(source), "-o", str(output), "-r", str(receipt)]) == 1

    diagnostic = capsys.readouterr().err
    assert f"failed to compile {source} for x86_64" in diagnostic
    assert re.search(rf"error: .*['‘]{symbol}['’]", diagnostic)
    assert output.read_bytes() == b"previous output"
    assert receipt.read_bytes() == b"previous receipt"


def test_hook_passes_named_pointers_and_a_callback_to_the_original(tmp_path):
    program, binary = tmp_path / "program.c", tmp_path / "input"
    program.write_text("""
        struct box { int value; };
        static int twice(int value) { return value * 2; }
        int transform(const struct box *box, int (*callback)(int)) {
            return callback(box->value);
        }
        static void __attribute__((used)) spare(void) {
            __asm__ volatile(".rept 128; nop; .endr");
        }
        int main(void) {
            const struct box box = { 11 };
            return transform(&box, twice);
        }
    """)
    subprocess.run(["gcc", "-O0", "-fno-pie", "-no-pie", str(program), "-o", str(binary)], check=True)
    export, source, output = (tmp_path / name for name in ("fixture.xml", "hook.re.c", "patched"))
    root = ET.Element("PROGRAM")
    ET.SubElement(root, "PROCESSOR", LANGUAGE_PROVIDER="x86:LE:64:default")
    types = ET.SubElement(root, "DATATYPES")
    ET.SubElement(types, "STRUCTURE", NAME="box", NAMESPACE="/types")
    ET.SubElement(types, "TYPE_DEF", NAME="BoxPtr", DATATYPE="const box *", DATATYPE_NAMESPACE="/types")
    ET.SubElement(types, "TYPE_DEF", NAME="Alias", DATATYPE="BoxPtr")
    ET.SubElement(types, "FUNCTION_DEF", NAME="Callback")
    functions = ET.SubElement(root, "FUNCTIONS")
    with binary.open("rb") as stream:
        symbols = ELFFile(stream).get_section_by_name(".symtab")
        for name in ("transform", "spare"):
            symbol, = symbols.get_symbol_by_name(name)
            entry, size = symbol["st_value"], symbol["st_size"]
            function = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=f"{entry:x}")
            ET.SubElement(function, "ADDRESS_RANGE", START=f"{entry:x}", END=f"{entry + size - 1:x}")
            if name == "transform":
                ET.SubElement(function, "TYPEINFO_CMT").text = "int transform(Alias box, Callback *callback)"
    ET.ElementTree(root).write(export)
    source.write_text("""
        int @transform(const struct box *box, struct Callback *callback) {
            return transform(box, callback) + 1;
        }
    """)

    assert main([str(binary), str(export), str(source), "-o", str(output)]) == 0
    assert subprocess.run([binary]).returncode == 22
    assert subprocess.run([output]).returncode == 23
    assert output.stat().st_size == binary.stat().st_size


@pytest.mark.parametrize("matching_layout", [True, False])
def test_hook_uses_zig_pointers_and_a_c_aggregate(tmp_path, capsys, matching_layout):
    program, binary = tmp_path / "program.c", tmp_path / "input"
    program.write_text("""
        struct result { int quot; int rem; };
        struct result transform(const char **text, const unsigned short (*weights)[3]) {
            return (struct result){(*text)[0] - '0', (*weights)[2]};
        }
        static void __attribute__((used)) spare(void) {
            __asm__ volatile(".rept 128; nop; .endr");
        }
        int main(void) {
            const char *text = "2";
            const unsigned short weights[3] = {1, 3, 7};
            struct result value = transform(&text, &weights);
            return value.quot * 10 + value.rem;
        }
    """)
    subprocess.run(["gcc", "-O0", "-fno-pie", "-no-pie", str(program), "-o", str(binary)], check=True)
    export, source, output, receipt = (tmp_path / name for name in ("fixture.xml", "hook.re.c", "patched", "receipt"))
    root = ET.fromstring("""<PROGRAM>
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default" />
      <DATATYPES>
        <TYPE_DEF NAME="c_char" NAMESPACE="/DWARF" DATATYPE="char" DATATYPE_NAMESPACE="/" />
        <TYPE_DEF NAME="c_ushort" NAMESPACE="/DWARF" DATATYPE="ushort" DATATYPE_NAMESPACE="/" />
        <STRUCTURE NAME="c.div_t" NAMESPACE="/DWARF/c.zig" SIZE="0x8">
          <MEMBER NAME="quot" DATATYPE="c_int" OFFSET="0x0" SIZE="0x4" />
          <MEMBER NAME="rem" DATATYPE="c_int" OFFSET="0x4" SIZE="0x4" />
        </STRUCTURE>
      </DATATYPES>
      <FUNCTIONS />
    </PROGRAM>""")
    if not matching_layout:
        root.find("DATATYPES/STRUCTURE/MEMBER[@NAME='rem']").set("SIZE", "0x2")
    functions = root.find("FUNCTIONS")
    with binary.open("rb") as stream:
        symbols = ELFFile(stream).get_section_by_name(".symtab")
        for name in ("transform", "spare"):
            symbol, = symbols.get_symbol_by_name(name)
            entry, size = symbol["st_value"], symbol["st_size"]
            function = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=f"{entry:x}")
            ET.SubElement(function, "ADDRESS_RANGE", START=f"{entry:x}", END=f"{entry + size - 1:x}")
            if name == "transform":
                ET.SubElement(function, "TYPEINFO_CMT").text = (
                    "c.div_t transform(?*[*:0]const_c_char text, const c_ushort[3] * weights)"
                )
    ET.ElementTree(root).write(export)
    source.write_text("""
        struct recr_div_t @transform(const char **text, const unsigned short (*weights)[3]) {
            struct recr_div_t value = transform(text, weights);
            value.quot += 1;
            return value;
        }
    """)
    output.write_bytes(b"previous output")
    receipt.write_bytes(b"previous receipt")

    result = main([str(binary), str(export), str(source), "-o", str(output), "-r", str(receipt)])
    if matching_layout:
        assert result == 0
        assert subprocess.run([binary]).returncode == 27
        assert subprocess.run([output]).returncode == 37
        assert output.stat().st_size == binary.stat().st_size
    else:
        assert result == 1
        assert "Recr cannot translate the exported signature 'c.div_t transform" in capsys.readouterr().err
        assert (output.read_bytes(), receipt.read_bytes()) == (b"previous output", b"previous receipt")


@pytest.mark.parametrize(("mode", "diagnostic"), [
    pytest.param("forced", None, id="forced-live-gap"),
    pytest.param("normal", "Use @@transform", id="requires-force"),
    pytest.param("short", "within its entry range", id="first-range-too-short"),
    pytest.param("partial", "extends past the function end", id="partial-instruction-in-first-range"),
    pytest.param("gap-reference", "into its entry window", id="gap-jumps-into-the-patch"),
    pytest.param("raw", None, id="raw-xml"),
    pytest.param("raw-overlap", "overlaps protected function 'transform'", id="raw-free-overlaps-gap"),
])
def test_split_ghidra_hook_first_range_and_preservation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], mode: str, diagnostic: str | None,
) -> None:
    assembly, binary, export, source, output, receipt = (
        tmp_path / name for name in ("fixture.s", "program", "fixture.xml", "hook.re.c", "patched", "receipt")
    )
    unexpected_branch = "jmp transform + 3" if mode == "gap-reference" else "nop"
    assembly.write_text(f"""
        .text
        .globl _start
    _start:
        xor %edi, %edi
        call transform
        mov %eax, %ebx
        mov $1, %edi
        call transform
        lea (%rax,%rbx), %edi
        mov $60, %eax
        syscall
    transform:
        lea 4(%rdi), %eax
        test %edi, %edi
    gap:
        je gap_owner
        jmp tail
        {unexpected_branch}
    gap_owner:
        add $3, %eax
        ret
    tail:
        add $2, %eax
        ret
    transform_end:
    spare:
        .rept 128
        nop
        .endr
        ret
    spare_end:
    """)
    subprocess.run(["gcc", "-nostdlib", "-no-pie", str(assembly), "-o", str(binary)], check=True)
    before = Binary(binary)
    names = ("transform", "gap", "gap_owner", "tail", "transform_end", "spare", "spare_end")
    entry, gap, gap_owner, tail, end, spare, spare_end = (before.symbol_address(name) for name in names)
    assert gap == entry + 5
    first_end = gap + {"short": -1, "partial": 1}.get(mode, 0)
    root = ET.Element("PROGRAM")
    ET.SubElement(root, "PROCESSOR", LANGUAGE_PROVIDER="x86:LE:64:default:gcc")
    functions = ET.SubElement(root, "FUNCTIONS")
    for name, ranges in (
        ("transform", ((entry, first_end), (tail, end))),
        ("gap_owner", ((gap_owner, tail),)),
        ("spare", ((spare, spare_end),)),
    ):
        function = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=f"{ranges[0][0]:x}")
        for start, stop in ranges:
            ET.SubElement(function, "ADDRESS_RANGE", START=f"{start:x}", END=f"{stop - 1:x}")
        if name == "transform":
            ET.SubElement(function, "TYPEINFO_CMT").text = "int transform(int value)"
    ET.ElementTree(root).write(export)
    marker = "@" if mode == "normal" else "@@"
    source.write_text(f"int {marker}transform(int value) {{ return transform(value) + 10; }}")

    input_file, flags = binary, []
    if mode in ("raw", "raw-overlap"):
        input_file = tmp_path / "image.yaml"
        flags = ["--codezipless"]
        if mode == "raw-overlap":
            free = dict(address=gap, length=tail - gap, permissions="rx")
        else:
            free = dict(address=spare, length=spare_end - spare, permissions="rx")
        with binary.open("rb") as stream:
            text = ELFFile(stream).get_section_by_name(".text")
            region = dict(start_address=text["sh_addr"], file_offset=text["sh_offset"],
                          length=text["sh_size"], permissions="rx")
        input_file.write_text(yaml.safe_dump(dict(binary=binary.name, isa="x86_64", regions=[region], freed=[free])))

    output.write_bytes(b"previous output")
    receipt.write_bytes(b"previous receipt")
    result = main([str(input_file), str(export), str(source), "-o", str(output), "-r", str(receipt), *flags])
    if diagnostic is not None:
        assert result == 1
        assert diagnostic in capsys.readouterr().err
        assert (output.read_bytes(), receipt.read_bytes()) == (b"previous output", b"previous receipt")
        return
    assert result == 0
    assert "skipping function transform" not in capsys.readouterr().err
    assert subprocess.run([binary]).returncode == 14
    assert subprocess.run([output]).returncode == 34
    patched = Binary(output)
    assert patched.read(gap, end - gap) == before.read(gap, end - gap)
    assert output.stat().st_size == binary.stat().st_size


@pytest.mark.parametrize(("flags", "source_type", "accepted", "warning"), [
    ([], "uint32_t", True, "-Wundefined-type"),
    (["-Wno-undefined-type"], "uint32_t", True, None),
    (["-Werror=undefined-type"], "uint32_t", False, "-Werror=undefined-type"),
    ([], "uint64_t", False, "-Wundefined-type"),
])
def test_recr_undefined_hook_type_warns_and_checks_prototype(
    input_image, tmp_path, capsys, flags, source_type, accepted, warning,
):
    binary, export = input_image
    xml = ET.parse(export)
    xml.find("FUNCTIONS/FUNCTION[@NAME='min_int']/TYPEINFO_CMT").text = (
        "undefined4 min_int(undefined4 a, undefined4 b)"
    )
    export, source, output, receipt = (tmp_path / name for name in ("types.xml", "hook.re.c", "output", "receipt"))
    xml.write(export)
    source.write_text(f"{source_type} @min_int(uint32_t a, uint32_t b) {{ return min_int(a, b); }}")
    output.write_bytes(b"previous output")
    receipt.write_bytes(b"previous receipt")

    assert main([str(binary), str(export), str(source), "-o", str(output), "-r", str(receipt), *flags]) == (0 if accepted else 1)
    diagnostic = capsys.readouterr().err
    if warning:
        assert f"treats Ghidra undefined4 as uint32_t. Verify the original ABI. [{warning}]" in diagnostic
    else:
        assert "undefined-type" not in diagnostic
    if accepted:
        assert subprocess.check_output([output]) == subprocess.check_output([binary])
    else:
        if source_type == "uint64_t":
            assert f"failed to compile {source} for x86_64" in diagnostic
            assert re.search(r"error: .*@min_int\b", diagnostic)
        assert (output.read_bytes(), receipt.read_bytes()) == (b"previous output", b"previous receipt")


def test_import_uses_namespaced_entry_before_shared_definition(input_image, tmp_path, capsys):
    binary, original = input_image
    xml = ET.parse(original)
    function = xml.find("FUNCTIONS/FUNCTION[@NAME='add']")
    function.set("NAME", "app::add")
    signature = function.find("TYPEINFO_CMT")
    signature.text = "int app::add(int a, int b)"
    definition = xml.find("DATATYPES/FUNCTION_DEF[@NAME='add']")
    definition.clear()
    definition.set("NAME", "add")
    ET.SubElement(definition, "RETURN_TYPE", DATATYPE="void")
    export, source, output, receipt = (tmp_path / name for name in ("app.xml", "hook.re.c", "out", "receipt"))
    xml.write(export)
    source.write_text("int @min_int(int a, int b) { return add(min_int(a, b), 0); }")
    args = [str(binary), str(export), str(source), "-o", str(output), "-r", str(receipt)]
    assert main(args) == 0
    assert subprocess.check_output([output]) == subprocess.check_output([binary])
    before = output.read_bytes(), receipt.read_bytes()

    signature.text = "int app::add(int a)"
    xml.write(export)
    assert main(args) == 1
    assert "too many arguments" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == before


@pytest.mark.parametrize("explicit", [False, True])
def test_recr_warns_only_for_imports_using_an_undefined_type(input_image, tmp_path, capsys, explicit):
    binary, export = input_image
    xml = ET.parse(export)
    for name in ("add", "subtract"):
        xml.find(f"FUNCTIONS/FUNCTION[@NAME='{name}']/TYPEINFO_CMT").text = f"int {name}(undefined4 a, int b)"
    export, source, output = (tmp_path / name for name in ("types.xml", "hook.re.c", "output"))
    xml.write(export)
    declaration = "extern int add(int, int);\n" if explicit else ""
    source.write_text(declaration + "int @min_int(int a, int b) { return add(min_int(a, b), 0); }")

    assert main([str(binary), str(export), str(source), "-o", str(output)]) == 0
    diagnostic = capsys.readouterr().err
    assert ("import 'add' treats Ghidra undefined4 as uint32_t" in diagnostic) == (not explicit)
    assert "import 'subtract'" not in diagnostic
    assert subprocess.check_output([output]) == subprocess.check_output([binary])

    if explicit:
        helper = tmp_path / "helper.re.c"
        args = [str(binary), str(export), str(source), str(helper), "-o", str(output), "-Werror=undefined-type"]
        helper.write_text("int extra(void) { return 0; }")
        assert main(args) == 0
        before = output.read_bytes()
        helper.write_text("int extra(void) { return add(0, 0); }")
        source.write_text(declaration + "int extra(void); int @min_int(int a, int b) { return add(min_int(a,b), extra()); }")
        assert main(args) == 1
        assert "import 'add' treats Ghidra undefined4 as uint32_t" in capsys.readouterr().err
        assert output.read_bytes() == before


def test_rec_still_requires_declarations_for_other_imports(tmp_path: Path) -> None:
    source = tmp_path / "missing.re.c"
    source.write_text("int @target(void) { return target() + other(); }", encoding="utf-8")
    text = source.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="implicit declaration of function ['‘]other['’]") as exc:
        compile_rec(source, text, ("target",), {"target": "extern int target(void);"}, [], "gcc", tmp_path, X86_64)
    assert str(exc.value).count("implicit declaration of function ") == 1


def test_compiler_warnings_are_visible_and_can_fail_the_build(input_image, tmp_path, capsys):
    binary, export = input_image
    source, output, receipt = tmp_path / "warning.re.c", tmp_path / "output", tmp_path / "receipt"
    line = "int @min_int(int a, int b) { int unused; return a < b ? a : b; }"
    source.write_text(line + "\n")
    column = line.index("unused") + 1
    args = [str(binary), str(export), str(source), "--cc", "gcc", "-o", str(output), "-r", str(receipt)]

    assert main([*args, "--", "-Wunused-variable"]) == 0
    warning = capsys.readouterr().err
    assert re.search(rf"{re.escape(str(source))}:1:{column}: warning: .*\[-Wunused-variable\]", warning)
    assert "__recr_hook_" not in warning
    assert f"| {line}\n      | {' ' * (column - 1)}^~~~~~" in warning
    previous_output, previous_receipt = output.read_bytes(), receipt.read_bytes()

    assert main([*args, "-Werror", "--", "-Wunused-variable"]) == 1
    error = capsys.readouterr().err
    assert f"recr: error: failed to compile {source} for x86_64 using gcc" in error
    assert re.search(rf"{re.escape(str(source))}:1:{column}: error: .*\[-Werror=unused-variable\]", error)
    assert "__recr_hook_" not in error
    assert f"| {line}\n      | {' ' * (column - 1)}^~~~~~" in error
    assert output.read_bytes() == previous_output
    assert receipt.read_bytes() == previous_receipt

    assert main([*args, "-Werror", "--", "-Wunused-variable", "-Wno-unused-variable"]) == 0
    assert "unused-variable" not in capsys.readouterr().err


def test_linker_warnings_are_visible_and_can_fail_the_build(input_image, tmp_path, capsys):
    binary, export = input_image
    source, output, receipt = tmp_path / "warning.re.c", tmp_path / "output", tmp_path / "receipt"
    source.write_text("int common_symbol;\nint @min_int(int a, int b) { return a < b ? a : b; }\n")
    other, obj = tmp_path / "other.c", tmp_path / "other.o"
    other.write_text("int common_symbol;\n")
    subprocess.run(["gcc", "-fcommon", "-c", other, "-o", obj], check=True)
    args = [str(binary), str(export), str(source), "--cc", "gcc", "-o", str(output), "-r", str(receipt)]
    flags = ["--", "-fuse-ld=bfd", "-fcommon", "-Wl,--warn-common", str(obj)]

    assert main([*args, *flags]) == 0
    assert "warning: multiple common" in capsys.readouterr().err
    previous_output, previous_receipt = output.read_bytes(), receipt.read_bytes()

    assert main([*args, "-Werror", *flags]) == 1
    diagnostics = capsys.readouterr().err
    assert f"recr: error: link failed for {source} using gcc" in diagnostics
    assert "warning: multiple common" in diagnostics
    assert output.read_bytes() == previous_output
    assert receipt.read_bytes() == previous_receipt
