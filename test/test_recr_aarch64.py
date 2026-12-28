"""Exercise AArch64 ELF and raw image rewriting through both CLIs."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import shlex
import shutil
import xml.etree.ElementTree as ET

from elftools.elf.elffile import ELFFile
import pytest
import yaml

from binary.binary import Binary
from binary.permissions import PermissionRange
import codezip
from input_parser import ParseError, parse_re_file
from isa import create_isa
from recr import main
from recompiler.aarch64 import plt_addresses
from recompiler.exports import read_exports
from recompiler.placement import Object, Space, place, validate_relocations
from recompiler.raw import read_raw_input
from recompiler.target import AARCH64
from test.aarch64_toolchain import build, compiler, run, section
from test.e2e.run_e2e import verify_retained_tail
from test.test_recr import _apply_patchstream


_PROGRAM = r"""
.text
.macro function name
.global \name
.hidden \name
.type \name,%function
\name:
.endm
.macro end name
.size \name, . - \name
.endm
function _start
    mov w0, #3
    bl transform
    adrp x8, address_target
    mov x9, x8
    nop
    add x9, x9, :lo12:address_target
    blr x9
    mov w8, #93
    svc #0
    b .
end _start

function transform
    ldr w1, literal
    add w0, w0, w1
    lsl w0, w0, #1
    ret
end transform

function helper
    add w0, w0, #4
    ret
end helper

.p2align 7
function address_target
    add w0, w0, #2
    ret
end address_target

literal:
.word 5

.p2align 12
function spare
    .rept 64
    nop
    .endr
    ret
end spare
"""


def _firmware(tmp_path, *, pie=False, extra="", program=_PROGRAM):
    flags = ("-shared", "-Wl,-e,_start") if pie else ("-static", "-no-pie")
    elf = build(tmp_path, program + extra, "fixture.elf", *flags)
    xml, manifest, raw = (tmp_path / name for name in ("functions.xml", "fixture.yaml", "fixture.bin"))
    root = ET.Element("PROGRAM")
    ET.SubElement(root, "PROCESSOR", LANGUAGE_PROVIDER="AARCH64:LE:64:v8A:default", ENDIAN="little")
    functions = ET.SubElement(root, "FUNCTIONS")
    records = {}
    with elf.open("rb") as stream:
        image = ELFFile(stream)
        text = image.get_section_by_name(".text")
        offset = text["sh_offset"]
        base = text["sh_addr"]
        code = text.data()
        symtab = image.get_section_by_name(".symtab")
        for name in ("_start", "transform", "helper", "address_target", "spare"):
            symbol, = symtab.get_symbol_by_name(name)
            address, size = symbol["st_value"], symbol["st_size"]
            records[name] = {"start_address": address, "length": size}
            node = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=f"{address:x}")
            ET.SubElement(node, "ADDRESS_RANGE", START=f"{address:x}", END=f"{address + size - 1:x}")
            if name in ("transform", "helper"):
                declaration = f"int {name}(int value)"
                records[name]["declaration"] = declaration + ";"
                ET.SubElement(node, "TYPEINFO_CMT").text = declaration
                ET.SubElement(node, "RETURN_TYPE", DATATYPE="int")
                ET.SubElement(node, "REGISTER_VAR", NAME="value", DATATYPE="int", REGISTER="w0")
    ET.ElementTree(root).write(xml)
    raw.write_bytes(code)
    manifest.write_text(yaml.safe_dump({
        "isa": "aarch64", "binary": raw.name, "functions": records,
        "regions": [{"start_address": base, "file_offset": 0, "length": len(code)}],
        "entry_points": [records["_start"]["start_address"]],
    }))
    return elf, xml, raw, manifest, records, offset, base


@pytest.fixture
def firmware(tmp_path):
    return _firmware(tmp_path)


@pytest.mark.parametrize("register", ("x9", "w9"))
def test_codezip_preserves_direct_and_page_address_targets(tmp_path, register):
    program = _PROGRAM.replace("add x9, x9,", f"add {register}, {register},")
    elf, xml, _, _, records, _, _ = _firmware(tmp_path, program=program)
    parsed = parse_re_file(str(xml))
    assert parsed.isa == "aarch64"
    assert {f.name: (f.start_address, f.length) for f in parsed.functions} == {
        name: (record["start_address"], record["length"]) for name, record in records.items()
    }
    assert read_exports(elf, xml, parsed.functions).target == AARCH64
    original = Binary(elf)
    entry = records["_start"]["start_address"]
    target = records["address_target"]["start_address"]
    # Verify the linked ADD still uses the intended width and page offset.
    add = 0x91000129 if register == "x9" else 0x11000129
    assert int.from_bytes(original.read(entry + 20, 4), "little") == add | ((target & 0xFFF) << 10)
    output, receipt = tmp_path / "compacted", tmp_path / "receipt.yaml"
    assert codezip.main([str(elf), str(xml), "-o", str(output), "-r", str(receipt)]) == 0
    assert run(elf) == run(output) == 18
    report = yaml.safe_load(receipt.read_text())
    assert report["freed"]
    assert not report.get("modified")
    ranges = {(item["address"], item["length"]) for item in report["freed"]}
    assert ranges == {(records[name]["start_address"], records[name]["length"]) for name in ("helper", "spare")}
    assert output.stat().st_size == elf.stat().st_size
    assert Binary(output).read(target, 8) == original.read(target, 8)
    isa = create_isa("aarch64")
    assert not list(isa.iter_control_flow_references(original, entry, entry + 28, {target}))
    # ADRP and its consumer are separated by two instructions. The consumer
    # is mapped just past the end of the scanned range.
    assert list(isa.iter_address_references(original, entry + 8, entry + 20, {target})) == [(entry + 8, target)]


def test_codezip_leaves_a64_unwind_sources_and_destinations_out_of_outlining(tmp_path):
    source = Path(__file__).parent / "e2e" / "aarch64_outline.S"
    elf = build(tmp_path, ".set OUTLINE_UNWIND,1\n" + source.read_text(), "unwind.elf", "-static", "-no-pie")
    export, output, receipt = (tmp_path / name for name in ("functions.yaml", "compacted", "receipt.yaml"))
    with elf.open("rb") as stream:
        image = ELFFile(stream)
        symbols = image.get_section_by_name(".symtab")
        records = {}
        for name in ("_start", "outline_a", "outline_b", "outline_c", "spare_unwind", "spare_plain"):
            symbol, = symbols.get_symbol_by_name(name)
            records[name] = {"start_address": symbol["st_value"], "length": symbol["st_size"], "file_offset": -1}
    export.write_text(yaml.safe_dump({"isa": "aarch64", "functions": records}))
    assert codezip.main([str(elf), str(export), "-o", str(output), "-r", str(receipt)]) == 0
    assert run(elf) == run(output) == 0
    original, compacted = Binary(elf), Binary(output)
    protected = records["outline_a"]
    start, length = protected["start_address"], protected["length"]
    assert compacted.read(start, length) == original.read(start, length)
    isa = create_isa("aarch64")
    sites = [records[name]["start_address"] + 4 for name in ("outline_b", "outline_c")]
    verify_retained_tail(isa, original, compacted, sites, length - 4)
    reclaimed = yaml.safe_load(receipt.read_text())["freed"]
    assert any(row["address"] == records["spare_unwind"]["start_address"] for row in reclaimed)


@pytest.mark.parametrize("mode", ("elf", "pie", "raw", "codezipless"))
def test_hook_relocates_literal_load_and_calls_original(tmp_path, mode):
    elf, xml, raw, manifest, records, offset, _ = _firmware(tmp_path, pie=mode == "pie")
    source, output, patch, receipt = (tmp_path / name for name in ("hook.re.c", "patched", "patch", "receipt.yaml"))
    source.write_text("int @transform(int value) { return helper(transform(value)) + 1; }")
    options = []
    if mode == "codezipless":
        document = yaml.safe_load(manifest.read_text())
        spare = records["spare"]
        document["freed"] = [{"address": spare["start_address"], "length": spare["length"], "permissions": "rx"}]
        manifest.write_text(yaml.safe_dump(document))
        options.append("--codezipless")
    elf_input = mode in ("elf", "pie")
    inputs = [elf, xml] if elf_input else [manifest]
    assert main([
        *map(str, inputs), str(source), "--cc", shlex.join(compiler()), "-o", str(output),
        "-r", str(receipt), "-p", str(patch), *options,
    ]) == 0
    if elf_input:
        image, executable = Binary(elf), output
        assert image.position_independent == (mode == "pie")
    else:
        image, executable = read_raw_input(manifest).binary, tmp_path / "patched.elf"
        data = bytearray(elf.read_bytes())
        data[offset:offset + raw.stat().st_size] = output.read_bytes()
        executable.write_bytes(data)
        executable.chmod(0o755)
    assert len(output.read_bytes()) == len(image.image_bytes())
    assert output.read_bytes() == _apply_patchstream(image, patch.read_bytes(), "Q")
    assert run(elf) == 18
    assert run(executable) == 23


@pytest.mark.parametrize("forced_include", [False, True])
def test_versioned_zig_driver(firmware, tmp_path: Path, forced_include: bool) -> None:
    elf, xml, *_ = firmware
    zig = shutil.which(os.environ.get("ZIG", "zig"))
    assert zig is not None
    driver = tmp_path / "zig-0.17"
    driver.symlink_to(Path(zig).resolve())
    source, output = tmp_path / "hook.re.c", tmp_path / "patched"
    flags = []
    if forced_include:
        (tmp_path / "value.h").write_text("#define VALUE 17\n")
        flags = ["-Werror", "--", f"-I{tmp_path}", "-include", "value.h"]
    value = "VALUE" if forced_include else "17"
    source.write_text(f"int @transform(int value) {{ return {value}; }}\n")
    cc = shlex.join([str(driver), "cc", "-target", "aarch64-linux-musl"])
    assert main([
        str(elf), str(xml), str(source), "--cc", cc, "-o", str(output), *flags,
    ]) == 0
    assert run(elf) == 18
    assert run(output) == 19


def test_rejects_elf_branch_protection(tmp_path, capsys):
    elf, xml, *_ = _firmware(tmp_path, extra="""
    .section .note.gnu.property,"a",%note
    .p2align 3
    .long 4, 16, 5
    .asciz "GNU"
    .long 0xc0000000, 4, 1, 0
    """)
    assert codezip.main([str(elf), str(xml), "--report-outline-matches"]) == 1
    assert capsys.readouterr().out.strip() == "outlining skipped: AArch64 ELF has GNU branch protection properties"
    source, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    source.write_text("int @transform(int value) { return value + 1; }")
    output.write_bytes(b"previous binary")
    receipt.write_bytes(b"previous receipt")
    assert main([str(elf), str(xml), str(source), "-o", str(output), "-r", str(receipt)]) == 1
    assert "GNU branch protection properties" in capsys.readouterr().err
    assert output.read_bytes() == b"previous binary"
    assert receipt.read_bytes() == b"previous receipt"


@pytest.mark.parametrize("extra_distance", (0, 4))
def test_literal_load_trampoline_reach(firmware, tmp_path, capsys, extra_distance):
    elf, _, raw, manifest, records, _, _ = firmware
    with elf.open("rb") as stream:
        literal, = ELFFile(stream).get_section_by_name(".symtab").get_symbol_by_name("literal")
        address = literal["st_value"]
    # A signed imm19 scaled by 4 reaches exactly -1 MiB.
    trampoline = address + 0x100000 + extra_distance
    document = yaml.safe_load(manifest.read_text())
    raw_data = raw.read_bytes()
    raw.write_bytes(raw_data + b"\0" * 64)
    document["regions"].append({"start_address": trampoline, "file_offset": len(raw_data), "length": 64})
    document["freed"] = [{"address": trampoline, "length": 64, "permissions": "rx"}]
    manifest.write_text(yaml.safe_dump(document))
    source, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    source.write_text("int @transform(int value) { return transform(value) + 1; }")
    output.write_bytes(b"previous binary")
    receipt.write_bytes(b"previous receipt")
    status = main([
        str(manifest), str(source), "--codezipless", "--cc", shlex.join(compiler()),
        "-o", str(output), "-r", str(receipt),
    ])
    if extra_distance:
        assert status == 1
        assert "no encodable trampoline placement" in capsys.readouterr().err
        assert output.read_bytes() == b"previous binary"
        assert receipt.read_bytes() == b"previous receipt"
    else:
        assert status == 0
        assert len(output.read_bytes()) == raw.stat().st_size
        # LDR W1 with the most negative imm19 value.
        assert output.read_bytes()[len(raw_data):len(raw_data) + 4] == b"\x01\x00\x80\x18"
        assert any(item["address"] == records["transform"]["start_address"]
                   for item in yaml.safe_load(receipt.read_text())["modified"])


@pytest.mark.parametrize("language", ("AARCH64:BE:64:v8A:default", "AARCH64:LE:32:ilp32:default"))
def test_rejects_other_aarch64_abis(tmp_path, language):
    xml = tmp_path / "unsupported.xml"
    xml.write_text(f'<PROGRAM><PROCESSOR NAME="AARCH64" LANGUAGE_PROVIDER="{language}"/></PROGRAM>')
    with pytest.raises(ParseError, match="unsupported Ghidra processor"):
        parse_re_file(str(xml))


def test_codezip_rejects_mismatched_elf_and_preserves_outputs(firmware, tmp_path, capsys):
    elf, xml, *_ = firmware
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    output.write_bytes(b"previous binary")
    receipt.write_bytes(b"previous receipt")
    assert codezip.main([str(elf), str(xml), "--isa", "x86_64", "-o", str(output), "-r", str(receipt)]) == 1
    assert "expected an ELF and function export for aarch64" in capsys.readouterr().err
    assert output.read_bytes() == b"previous binary"
    assert receipt.read_bytes() == b"previous receipt"


@pytest.mark.parametrize("word", ("5f2403d5", "3f2303d5", "01000094"))
def test_rejects_bti_pac_and_control_flow_at_hook_entry(firmware, tmp_path, capsys, word):
    _, _, raw, manifest, records, _, base = firmware
    data = bytearray(raw.read_bytes())
    entry = records["transform"]["start_address"] - base
    data[entry:entry + 4] = bytes.fromhex(word)
    raw.write_bytes(data)
    source, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    source.write_text("int @transform(int value) { return value + 1; }")
    output.write_bytes(b"previous binary")
    receipt.write_bytes(b"previous receipt")
    assert main([str(manifest), str(source), "--cc", shlex.join(compiler()), "-o", str(output), "-r", str(receipt)]) == 1
    assert "cannot move AArch64 control flow or a context-dependent instruction" in capsys.readouterr().err
    assert output.read_bytes() == b"previous binary"
    assert receipt.read_bytes() == b"previous receipt"


@pytest.mark.parametrize(("body", "initial", "status"), [
    ("b helper", 3, 9),
    ("cbz w0, helper\n    add w0, w0, #1\n    ret", 0, 6),
    ("ret", 3, 5),
    ("mrs x8, fpcr\n    mov w0, #7\n    ret", 3, 9),
])
def test_aarch64_hook_can_relocate_an_entry_branch_or_return(tmp_path, body, initial, status):
    start = _PROGRAM.index("function transform\n")
    end = _PROGRAM.index("end transform\n", start)
    program = _PROGRAM[:start] + f"function transform\n    {body}\n" + _PROGRAM[end:]
    program = program.replace("mov w0, #3", f"mov w0, #{initial}")
    elf, xml, _, _, _, _, _ = _firmware(tmp_path, program=program)
    source, output = tmp_path / "hook.re.c", tmp_path / "patched"
    source.write_text("int @transform(int value) { return transform(value) + 1; }")

    assert main([str(elf), str(xml), str(source), "--cc", shlex.join(compiler()), "-o", str(output)]) == 0
    assert run(elf) == status
    assert run(output) == status + 1
    assert output.stat().st_size == elf.stat().st_size


def test_fixups_match_linker_and_validate_failures(tmp_path):
    assembly = r"""
    .text
    .global _start
_start:
    bl remote
    b remote
    b.ne remote
    tbz x3, #62, remote
    adr x1, remote
    adrp x5, remote
    add x6, x5, :lo12:remote
    ldr q2, [x5, :lo12:remote]
    ldr x0, [x5, :lo12:remote]
    ldr w2, [x5, :lo12:remote]
    ldr h4, [x5, :lo12:remote]
    ldrb w2, [x5, :lo12:remote]
    ldr x7, remote
    .quad remote + 4
    .word remote - .
    """
    source, destination = 0x400000, 0x401020
    target = build(tmp_path, ".section .dest,\"ax\"\n.global remote\nremote:\nnop\n", "remote.o", "-c")
    obj = build(tmp_path, assembly, "ext.o", "-c")
    script = tmp_path / "oracle.ld"
    script.write_text("SECTIONS { .text 0x400000 : { *(.text) } .dest 0x401020 : { *(.dest) } }")
    oracle = build(tmp_path, assembly, "oracle", str(target), "-static", "-no-pie", f"-Wl,-T,{script}")
    expected = section(oracle)
    extension = Object.read(obj, AARCH64)
    imports = {"remote": destination}
    assert not validate_relocations(extension, imports, AARCH64)
    errors = validate_relocations(extension, imports, replace(AARCH64, position_independent=True))
    assert len(errors) == 1 and "R_AARCH64_ABS64" in errors[0] and "load-time relocation" in errors[0]
    free = [PermissionRange(source, source + len(expected), 5)]
    def place_at(address):
        return place(extension, Space(free), {"remote": address}, create_isa("aarch64"), AARCH64)

    assert b"".join(fragment.data for fragment in place_at(destination)) == expected
    extension = Object.read(obj, AARCH64)
    with pytest.raises(ValueError, match="R_AARCH64_LDST128_ABS_LO12_NC.*must be aligned"):
        place_at(destination + 4)
    text = next(section for section in extension.sections.values() if section.name == ".text")
    text.data = b"\0" * 4 + text.data[4:]
    assert any("R_AARCH64_CALL26" in error and "unexpected AArch64 instruction" in error
               for error in validate_relocations(extension, imports, AARCH64))


def test_dynamic_metadata_and_existing_plt(tmp_path):
    elf = build(tmp_path, r"""
    .text
    .global fixture
    .type fixture,%function
fixture:
    bl imported
    ret
    .type local_callback,%function
local_callback:
    ret
    .data
    .global callback
callback:
    .quad local_callback
    """, "shared.so", "-shared")
    with elf.open("rb") as stream:
        parsed = ELFFile(stream)
        addresses = plt_addresses(parsed)
        assert len(addresses["imported"]) == 1
        callback, = parsed.get_section_by_name(".symtab").get_symbol_by_name("local_callback")
        image = Binary(elf)
        assert callback["st_value"] in image.loader_metadata.targets
        plt, = addresses["imported"]
        assert image.loader_metadata.protects(plt, plt + 4)
