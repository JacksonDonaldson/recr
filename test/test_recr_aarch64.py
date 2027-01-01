"""Exercise AArch64 ELF and raw image rewriting through both CLIs."""

from __future__ import annotations

from dataclasses import replace
import json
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
from binary.raw import RawBinary, Region
import codezip
from input_parser import ParseError, parse_re_file
from isa import create_isa
from recr import Hook, _trampoline_at, _trampoline_window, main
from recompiler.aarch64 import plt_addresses
from recompiler.exports import read_exports
from recompiler.placement import Object, Space, place, validate_relocations
from recompiler.raw import read_raw_input
from recompiler.target import AARCH64
from test.aarch64_toolchain import build, compiler, run, section
from test.e2e.run_e2e import verify_retained_tail
from test.isa.manual_cases import Image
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


@pytest.mark.parametrize("distance,live", [(12, True), (16, False)])
def test_a64_codezip_keeps_bytes_read_by_a_literal(tmp_path: Path, distance: int, live: bool) -> None:
    # The last four bytes of a Q register can lie in another function.
    program = _PROGRAM.replace("mov w0, #3", f"ldr q1, helper - {distance}\n    mov w0, #3")
    elf, xml, _, _, records, _, _ = _firmware(tmp_path, program=program)
    output, receipt = tmp_path / "compacted", tmp_path / "receipt.yaml"
    assert codezip.main([str(elf), str(xml), "-o", str(output), "-r", str(receipt)]) == 0
    freed = {row["address"] for row in yaml.safe_load(receipt.read_text())["freed"]}
    assert (records["helper"]["start_address"] in freed) is not live
    assert records["spare"]["start_address"] in freed
    assert run(elf) == run(output) == 18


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


def _raw_entry_hook(tmp_path: Path):
    _, _, raw, manifest, records, _, base = _firmware(tmp_path)
    document = yaml.safe_load(manifest.read_text())
    spare = records["spare"]
    document["freed"] = [{"address": spare["start_address"], "length": spare["length"], "permissions": "rx"}]
    source, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    source.write_text("int @transform(int value) { return transform(value) + 1; }")
    args = [str(manifest), str(source), "--codezipless", "--cc", shlex.join(compiler()),
            "-o", str(output), "-r", str(receipt)]
    return raw, manifest, document, base, records["transform"]["start_address"], args, output, receipt


@pytest.mark.parametrize("op,width", [
    ("ldr w1", 4), ("ldr x1", 8), ("ldrsw x1", 4),
    ("ldr s1", 4), ("ldr d1", 8), ("ldr q1", 16),
])
def test_a64_entry_literal_boundary(tmp_path: Path, capsys, op: str, width: int) -> None:
    """DDI 0602 LDR (literal) and LDRSW. A hook changes the entire first word."""
    raw, manifest, document, base, address, args, output, receipt = _raw_entry_hook(tmp_path)
    entry = address - base
    manifest.write_text(yaml.safe_dump(document))
    data = bytearray(raw.read_bytes())
    for overlap in (0, 4):
        offset = overlap - width
        data[entry:entry + 4] = section(build(tmp_path, f"{op}, #{offset}", "load.o", "-c"))
        raw.write_bytes(data)
        status = main(args)
        if not overlap:
            assert status == 0
            previous = output.read_bytes(), receipt.read_bytes()
        else:
            assert status == 1
            assert "reads a literal overlapping its entry window" in capsys.readouterr().err
            assert (output.read_bytes(), receipt.read_bytes()) == previous


def test_a64_entry_literal_executable_region(tmp_path: Path, capsys) -> None:
    """Only executable bytes can be an unlisted LDR crossing into the hook."""
    raw, manifest, document, base, entry, args, output, receipt = _raw_entry_hook(tmp_path)
    pc = base + 0x3000
    code = section(build(tmp_path, f"ldr x1, #{entry - 4 - pc}", "reader.o", "-c"))
    region = {"start_address": pc, "file_offset": raw.stat().st_size, "length": 4, "permissions": "r"}
    raw.write_bytes(raw.read_bytes() + code)
    document["regions"].append(region)
    manifest.write_text(yaml.safe_dump(document))
    assert main(args) == 0
    previous = output.read_bytes(), receipt.read_bytes()
    region["permissions"] = "rx"
    manifest.write_text(yaml.safe_dump(document))
    assert main(args) == 1
    assert f"literal load at {pc:#x} overlapping its entry window at {entry:#x}" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("where", ["local", "caller", "omitted"])
@pytest.mark.parametrize("marker", ["@", "@@"])
def test_a64_literal_observes_patched_word(tmp_path: Path, capsys, where: str, marker: str) -> None:
    # DDI 0602 LDR (literal, SIMD&FP). A Q load beginning three words
    # before the function still consumes the word replaced by the B.
    replace_line = "add w0, w0, w1" if where == "local" else "mov w0, #3"
    program = _PROGRAM.replace(replace_line, "ldr q1, transform - 12")
    elf, xml, _, _, records, _, _ = _firmware(tmp_path, program=program)
    if where == "omitted":
        tree = ET.parse(xml)
        functions = tree.find("FUNCTIONS")
        functions.remove(functions.find("FUNCTION[@NAME='_start']"))
        tree.write(xml)
    source, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    source.write_text(f"int {marker}transform(int value) {{ return transform(value); }}")
    output.write_bytes(b"previous binary")
    receipt.write_bytes(b"previous receipt")
    assert main([str(elf), str(xml), str(source), "--cc", shlex.join(compiler()),
                 "-o", str(output), "-r", str(receipt)]) == 1
    error = capsys.readouterr().err
    assert "literal" in error and "entry window" in error
    if where != "local":
        assert hex(records["_start"]["start_address"]) in error
    assert output.read_bytes() == b"previous binary" and receipt.read_bytes() == b"previous receipt"
    assert main(["--inspect", "--json", str(elf), str(xml), "transform"]) == 0
    row, = json.loads(capsys.readouterr().out)["entries"]
    assert row["hook"] is None and "literal" in row["forced_error"]["diagnostic"]


@pytest.mark.parametrize("operand", ["adr x1, #0", "prfm pldl1keep, #0", "adrp x1, #0", "ldr w1, #4"])
def test_a64_entry_without_literal_overlap(tmp_path: Path, operand: str) -> None:
    program = _PROGRAM.replace("ldr w1, literal", operand)
    elf, xml, *_ = _firmware(tmp_path, program=program)
    hook = tmp_path / "hook.re.c"
    hook.write_text("int @transform(int value) { return transform(value); }")
    assert main([str(elf), str(xml), str(hook), "--cc", shlex.join(compiler()),
                 "-o", str(tmp_path / "patched")]) == 0


@pytest.mark.parametrize("omitted", [False, True])
@pytest.mark.parametrize("marker", ["@", "@@"])
@pytest.mark.parametrize("offset", [4, 12, 16])
def test_a64_replacement_literal(
    tmp_path: Path, capsys, omitted: bool, marker: str, offset: int,
) -> None:
    # DDI 0602 LDR (literal). The caller reads the instruction word as
    # an integer and never calls transform. Only +16 is outside its body.
    program = _PROGRAM.replace("mov w0, #3\n    bl transform", f"ldr w0, transform + {offset}")
    elf, xml, _, _, records, _, _ = _firmware(tmp_path, program=program)
    if omitted:
        tree = ET.parse(xml)
        functions = tree.find("FUNCTIONS")
        functions.remove(functions.find("FUNCTION[@NAME='_start']"))
        tree.write(xml)
    source, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    source.write_text(f"int {marker}transform(int value) {{ return 15; }}")
    output.write_bytes(b"previous binary")
    receipt.write_bytes(b"previous receipt")
    status = main([str(elf), str(xml), str(source), "--cc", shlex.join(compiler()),
                   "-o", str(output), "-r", str(receipt)])
    if offset == 16:
        assert status == 0
        assert run(elf) == run(output)
    else:
        assert status == 1
        error = capsys.readouterr().err
        assert "reference into replacement body" in error
        assert hex(records["_start"]["start_address"]) in error
        assert hex(records["transform"]["start_address"] + offset) in error
        assert output.read_bytes() == b"previous binary" and receipt.read_bytes() == b"previous receipt"


@pytest.mark.parametrize("extra", [
    '.section .rodata,"a"\n.p2align 2\nldr w0, transform + 4',
    "adr x0, transform + 4",
    "prfm pldl1keep, transform + 4",
], ids=["data", "address", "prefetch"])
def test_a64_replacement_without_literal_read(tmp_path: Path, capsys, extra: str) -> None:
    # A data word matching an LDR encoding cannot execute. Neither ADR
    # nor PRFM reads the instruction bytes at the computed address.
    elf, xml, *_ = _firmware(tmp_path, extra=extra)
    source, output = tmp_path / "hook.re.c", tmp_path / "output"
    source.write_text("int @transform(int value) { return 15; }")
    assert main([str(elf), str(xml), str(source), "--cc", shlex.join(compiler()), "-o", str(output)]) == 0
    assert "[-Wreplacement-reference]" in capsys.readouterr().err
    assert run(elf) == 18 and run(output) == 17


@pytest.mark.parametrize("extra_distance", (0, 4))
def test_literal_load_trampoline_reach(firmware, tmp_path, capsys, extra_distance):
    elf, _, _, _, _, _, _ = firmware
    with elf.open("rb") as stream:
        literal, = ELFFile(stream).get_section_by_name(".symtab").get_symbol_by_name("literal")
        address = literal["st_value"]
    # A signed imm19 scaled by 4 reaches exactly -1 MiB.
    trampoline = address + 0x100000 + extra_distance
    expected = None if extra_distance else bytes.fromhex("01008018")  # LDR W1, most negative imm19.
    _check_raw_trampoline(firmware, tmp_path, capsys, trampoline, expected)


@pytest.mark.parametrize("address", [0xffff, 0x10001, 0x10002])
def test_adr_trampoline_reach(firmware, tmp_path, capsys, address):
    _, _, raw, manifest, records, _, base = firmware
    # Map the code at 0x10000. All targets exceed ADR reach from the
    # trampoline. A 16-bit value fits MOVZ. Repeated bits can use ORR.
    doc = yaml.safe_load(manifest.read_text())
    doc["regions"][0]["start_address"] = 0x10000
    for record in doc["functions"].values():
        record["start_address"] += 0x10000 - base
    doc["entry_points"] = [doc["functions"]["_start"]["start_address"]]
    manifest.write_text(yaml.safe_dump(doc))
    offset = records["transform"]["start_address"] - base
    delta = (address - 0x10000 - offset) & 0x1fffff
    word = 0x10000001 | ((delta & 3) << 29) | ((delta >> 2) << 5)
    code = bytearray(raw.read_bytes())
    code[offset:offset + 4] = word.to_bytes(4, "little")
    raw.write_bytes(code)
    expected = {0xffff: bytes.fromhex("e1ff9fd2"), 0x10001: bytes.fromhex("e1830032")}.get(address)
    _check_raw_trampoline(firmware, tmp_path, capsys, 0x210000, expected)


def _check_raw_trampoline(firmware, tmp_path, capsys, trampoline, expected):
    _, _, raw, manifest, _, _, _ = firmware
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
    if expected is None:
        assert status == 1
        assert "no encodable trampoline placement" in capsys.readouterr().err
        assert output.read_bytes() == b"previous binary"
        assert receipt.read_bytes() == b"previous receipt"
    else:
        assert status == 0
        assert len(output.read_bytes()) == raw.stat().st_size
        assert output.read_bytes()[len(raw_data):len(raw_data) + 4] == expected
        assert any(item["address"] == document["functions"]["transform"]["start_address"]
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


@pytest.mark.parametrize("word", (
    "5f2403d5", "3f2303d5", "01000094",  # BTI C, PACIASP, BL
    "a000c1da", "df4103d5", "02421bd5",  # PACIA X0, X5, MSR DAIFSet, MSR NZCV
    "60d03bd5", "60d01bd5", "800f30d5",  # MRS/MSR TPIDRRO_EL0, MRS DBGBVR15_EL1
))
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
    ("mrs x8, nzcv\n    mov w0, #7\n    ret", 3, 9),
    ("mrs x8, tpidr_el0\n    mov w0, #7\n    ret", 3, 9),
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


@pytest.mark.parametrize(("form", "scale", "limit"), [
    ("b.ne", 4, 1 << 20), ("tbz x0, #2,", 4, 1 << 15),
    ("adr x0,", 1, 1 << 20), ("ldr x0,", 4, 1 << 20), ("adrp x0,", 4096, 1 << 32),
])
@pytest.mark.parametrize("direction", [-1, 1])
def test_aarch64_trampoline_with_wrapped_operand(tmp_path, form, scale, limit, direction):
    step = max(scale, 4)
    source = 0 if direction < 0 else (1 << 64) - 2 * step
    delta = direction * 2 * step
    data = section(build(tmp_path, f"{form} #{delta}", "wrapped.o", "-c"))
    isa = create_isa("aarch64")
    item = isa.disassemble(Image(data, source), source)
    window = _trampoline_window(Hook("entry", source, (item,), b""), isa, AARCH64)
    start, end = window.return_bounds
    # The plain return jump keeps the source near the original site.
    # ADRP permits an entire page of sources at the upper limit.
    target = source + delta
    if form == "adr x0," and target % 4096 == 0:
        limit, scale = 1 << 32, 4096
    assert window.bounds == (
        max(start, target - limit + scale),
        min(end, target + limit + (4095 if scale == 4096 else 0)),
    )
    pc = source - direction * step
    assert window.bounds[0] <= pc <= window.bounds[1] and isa.can_encode(item, pc)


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


@pytest.mark.parametrize("pie", [False, True])
def test_address_load_policy(tmp_path, pie):
    program = _PROGRAM.replace("ldr w1, literal", "adr x1, .")
    elf, _, _, _, records, offset, base = _firmware(tmp_path, pie=pie, program=program)
    pc = records["transform"]["start_address"]
    isa = create_isa("aarch64")
    # ADR x1 to the previous 64 KiB boundary fits a single MOVZ lane.
    shift = (-(pc & 0xffff)) & 0x1fffff
    word = 0x10000001 | ((shift & 3) << 29) | ((shift >> 2) << 5)
    image = Binary.open(elf)
    image.write(pc, word.to_bytes(4, "little"))
    instruction = isa.disassemble(image, pc)
    assert isa.can_encode(instruction, 0x212345000) == (not pie)
    if pie:
        # A raw manifest can omit the ELF header from its virtual mappings.
        wrapped = RawBinary(elf, [Region(pc, offset + pc - base, 4, 5)])
        wrapped.write(pc, word.to_bytes(4, "little"))
        assert not isa.can_encode(isa.disassemble(wrapped, pc), 0x212345000)


def test_address_trampoline_policy(tmp_path):
    path = tmp_path / "address.bin"
    path.write_bytes(bytes.fromhex("00000010"))
    isa = create_isa("aarch64")
    pc, site = 0x1004, 0x201000
    item = isa.disassemble(RawBinary(path, [Region(pc, 0, 4, 5)]), pc)
    hook = Hook("entry", pc, (item,), b"")
    for pie in (False, True):
        target = replace(AARCH64, position_independent=pie)
        window = _trampoline_window(hook, isa, target)
        assert (window.bounds[0] <= site <= window.bounds[1]) == (not pie)
        if pie:
            with pytest.raises(ValueError, match="cannot relocate"):
                _trampoline_at(hook, site, isa, target)
        else:
            assert _trampoline_at(hook, site, isa, target).data[:4].hex() == "800082d2"
    # The final encoder would also reject this site. Check the plan itself.
    pc = 0x10004
    item = isa.disassemble(RawBinary(path, [Region(pc, 0, 4, 5)]), pc)
    window = _trampoline_window(Hook("entry", pc, (item,), b""), isa, AARCH64)
    assert window.bounds == (pc - 0xfffff, pc + 0x100000)


def test_repeated_address_in_export(tmp_path, capsys):
    # Only the middle of three identical address materializations belongs to a listed function.
    instruction = "orr w2,wzr,#0x1fffc"
    program = _PROGRAM.replace("function _start", f"{instruction}\nfunction _start\n    {instruction}")
    program = program.replace("end _start", f"end _start\n{instruction}")
    _, _, _, manifest, records, _, _ = _firmware(tmp_path, program=program)
    doc = yaml.safe_load(manifest.read_text())
    delta = 0x1fffc - records["transform"]["start_address"] - 4
    doc["regions"][0]["start_address"] += delta
    for record in doc["functions"].values():
        record["start_address"] += delta
    doc["entry_points"] = [doc["functions"]["_start"]["start_address"]]
    manifest.write_text(yaml.safe_dump(doc))
    source, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    source.write_text("int @transform(int value) { return 15; }")
    output.write_bytes(b"previous binary")
    receipt.write_bytes(b"previous receipt")
    assert main([str(manifest), str(source), "--cc", shlex.join(compiler()),
                 "-o", str(output), "-r", str(receipt)]) == 1
    error = capsys.readouterr().err
    assert "reference into replacement body" in error and "0x1fffc" in error
    assert hex(doc["entry_points"][0]) in error
    assert output.read_bytes() == b"previous binary" and receipt.read_bytes() == b"previous receipt"
