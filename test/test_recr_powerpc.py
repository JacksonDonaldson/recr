"""PowerPC export selection, compaction, placement and original calls."""

from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess
import xml.etree.ElementTree as ET

from elftools.elf.elffile import ELFFile
import pytest
import yaml

from binary.binary import Binary
from binary.permissions import PermissionRange
import codezip
from input_parser import ParseError, parse_re_file
from isa import create_isa
from parsers import ghidra_xml
from recr import Hook, _instruction_starts, _trampoline, _trampoline_space_error, _trampoline_window, main
from recompiler import powerpc
from recompiler.exports import read_exports
from recompiler.placement import Fragment, Relocation, Section, Space, Symbol
from recompiler.raw import read_raw_input
from recompiler.target import PPC_TARGETS
from test.e2e.run_e2e import verify_retained_tail
from test.isa.manual_cases import Image
from test.powerpc_toolchain import ELFV1_LE, ELFV1_TARGETS, TARGETS, assemble, build, compiler, emulator, run
from test.test_recr import _apply_patchstream


_PROGRAM = r"""
.macro begin name
.global \name
.type \name,@function
\name:
.endm
.macro end name
.size \name, . - \name
.endm

begin _start
    li 3,3
    cmpwi 3,3
    bl transform
    lis 9, indirect@ha
    addi 9,9,indirect@l
    mtctr 9
    bctrl
    li 0,1
    sc
    b .
end _start

begin transform
    addi 3,3,5
    slwi 3,3,1
    blr
end transform

begin indirect
    addi 3,3,2
    blr
end indirect

.p2align 8
begin spare
    .rept 128
    nop
    .endr
    blr
end spare
"""


@pytest.fixture(params=TARGETS)
def firmware(request, tmp_path):
    isa = request.param
    elf = build(tmp_path, isa, _PROGRAM, "fixture.elf")
    xml, raw, manifest = (tmp_path / x for x in ("functions.xml", "image.bin", "image.yaml"))
    width, order = isa[3:5], "LE" if isa.endswith("le") else "BE"
    root = ET.Element("PROGRAM")
    ET.SubElement(root, "PROCESSOR", NAME="PowerPC", LANGUAGE_PROVIDER=f"PowerPC:{order}:{width}:default:gcc",
                  ENDIAN="little" if order == "LE" else "big")
    functions = ET.SubElement(root, "FUNCTIONS")
    records = {}
    with elf.open("rb") as stream:
        image = ELFFile(stream)
        text = image.get_section_by_name(".text")
        raw.write_bytes(text.data())
        base, offset = text["sh_addr"], text["sh_offset"]
        for name in ("_start", "transform", "indirect", "spare"):
            symbol, = image.get_section_by_name(".symtab").get_symbol_by_name(name)
            start, size = symbol["st_value"], symbol["st_size"]
            records[name] = {"start_address": start, "length": size}
            node = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=f"{start:x}")
            ET.SubElement(node, "ADDRESS_RANGE", START=f"{start:x}", END=f"{start + size - 1:x}")
            if name == "transform":
                records[name]["declaration"] = "int transform(int value);"
                ET.SubElement(node, "TYPEINFO_CMT").text = "int transform(int value)"
                ET.SubElement(node, "RETURN_TYPE", DATATYPE="int")
                ET.SubElement(node, "REGISTER_VAR", NAME="value", DATATYPE="int", REGISTER="r3")
    ET.ElementTree(root).write(xml)
    manifest.write_text(yaml.safe_dump({
        "isa": isa, "binary": raw.name, "functions": records, "entry_points": [base],
        "regions": [{"start_address": base, "file_offset": 0, "length": raw.stat().st_size}],
    }))
    return isa, elf, xml, manifest, records, offset


def test_codezip_powerpc(firmware, tmp_path):
    isa, elf, xml, _, records, _ = firmware
    assert run(isa, elf) == 18
    parsed = parse_re_file(str(xml))
    assert parsed.isa == isa
    target = read_exports(elf, xml, parsed.functions).target
    assert (target.isa, target.bits) == (isa, int(isa[3:5]))
    output, receipt = tmp_path / "out", tmp_path / "receipt.yaml"
    assert codezip.main([str(elf), str(xml), "-o", str(output), "-r", str(receipt)]) == 0
    assert run(isa, output) == 18
    assert output.stat().st_size == elf.stat().st_size
    freed = yaml.safe_load(receipt.read_text())["freed"]
    assert [(r["address"], r["length"]) for r in freed] == [
        (records["spare"]["start_address"], records["spare"]["length"])
    ]


@pytest.mark.parametrize("name", TARGETS)
@pytest.mark.parametrize("taken", [True, False])
@pytest.mark.parametrize("indirect", [False, True], ids=["load", "bctr"])
def test_branch_join_execution(name, taken, indirect, tmp_path):
    script = tmp_path / "fixture.ld"
    script.write_text("SECTIONS { .text 0x800000 : { *(.text) } }")
    exit_code = "li 0,1\nsc\nb ."
    consumer = "mtctr 12\nbctr" if indirect else f"lwz 3,0(12)\n{exit_code}"
    elf = build(tmp_path, name, f"""
        .global _start
    _start:
        li 3,{0 if taken else 1}
        cmpwi 3,0
        lis 12,0x81
        beq .+8
        lis 12,0x82
        addi 12,12,0x120
        {consumer}
        .org 0x10120
        li 3,42
        {exit_code}
        .org 0x20120
        li 3,73
        {exit_code}
        blr
    """, "join.elf", "-Wl,-e,_start", f"-Wl,-T,{script}")
    manifest, output, receipt = (tmp_path / part for part in ("functions.yaml", "out", "receipt.yaml"))
    manifest.write_text(f"""isa: {name}
functions:
  taken: {{start_address: 0x810120, file_offset: -1, length: 16}}
  fallthrough: {{start_address: 0x820120, file_offset: -1, length: 16}}
  spare: {{start_address: 0x820130, file_offset: -1, length: 4}}
""")
    expected = 42 if taken else 73
    assert run(name, elf) == expected
    assert codezip.main([str(elf), str(manifest), "-o", str(output), "-r", str(receipt)]) == 0
    assert run(name, output) == expected
    assert yaml.safe_load(receipt.read_text())["freed"] == [
        {"address": 0x820130, "length": 4, "permissions": "rx"}
    ]
    original, compacted = Binary(elf), Binary(output)
    for address in (0x810120, 0x820120):
        assert compacted.read(address, 16) == original.read(address, 16)


@pytest.mark.parametrize("name", ["ppc64", "ppc64le"])
def test_raw_addis_indirect_destination(name, tmp_path):
    raw, manifest, source, output, receipt = (
        tmp_path / part for part in ("image.bin", "image.yaml", "empty.re.c", "out", "receipt.yaml")
    )
    data = assemble(tmp_path, name, """
        li 12,0x1234
        addis 2,12,1
        addi 12,2,4
        mtctr 12
        bctr
        blr
        blr
        blr
    """)
    raw.write_bytes(data)
    manifest.write_text(yaml.safe_dump({
        "isa": name, "binary": raw.name, "entry_points": [0x1000],
        "regions": [
            dict(start_address=start, file_offset=offset, length=size, permissions="rx")
            for start, offset, size in ((0x1000, 0, 20), (0x11008, 20, 4), (0x11238, 24, 8))
        ],
        "functions": {
            "caller": dict(start_address=0x1000, length=20),
            "from_entry": dict(start_address=0x11008, length=4),
            "from_register": dict(start_address=0x11238, length=4),
            "spare": dict(start_address=0x1123C, length=4),
        },
    }))
    source.write_text("")
    assert main([str(manifest), str(source), "--cc", shlex.join(compiler(name)),
                 "-o", str(output), "-r", str(receipt)]) == 0
    assert output.read_bytes() == data[:-4] + b"\xff" * 4
    assert yaml.safe_load(receipt.read_text())["freed"] == [
        {"address": 0x1123C, "length": 4, "permissions": "rx"}
    ]


@pytest.mark.parametrize("name", ["ppc64", "ppc64le"])
def test_addis_both_paths_execute(name, tmp_path):
    # Fall through with r12 = 0x1234, then re-enter at the ADDIS with r12 = its PC.
    script = tmp_path / "fixture.ld"
    script.write_text("SECTIONS { .text 0x10000 : { *(.text) } }")
    elf = build(tmp_path, name, """
        .global _start
    _start:
        li 12,0x1234
    dispatch:
        addis 2,12,1
        addi 12,2,4
        mtctr 12
        bctr
        .org 0x1238
        lis 12,1
        addi 12,12,4
        b dispatch
        blr
        .org 0x10008
        li 3,42
        li 0,1
        sc
        b .
    """, "fixture.elf", "-Wl,-e,_start", f"-Wl,-T,{script}")
    manifest, output, receipt = (tmp_path / part for part in ("functions.yaml", "out", "receipt.yaml"))
    manifest.write_text(f"""isa: {name}
functions:
  _start: {{start_address: 0x10000, file_offset: -1, length: 20}}
  from_register: {{start_address: 0x11238, file_offset: -1, length: 12}}
  spare: {{start_address: 0x11244, file_offset: -1, length: 4}}
  from_entry: {{start_address: 0x20008, file_offset: -1, length: 16}}
""")
    assert run(name, elf) == 42
    assert codezip.main([str(elf), str(manifest), "-o", str(output), "-r", str(receipt)]) == 0
    assert run(name, output) == 42
    assert yaml.safe_load(receipt.read_text())["freed"] == [
        {"address": 0x11244, "length": 4, "permissions": "rx"}
    ]


@pytest.mark.parametrize("firmware", ["ppc32"], indirect=True)
def test_powerpc_rejects_required_cuda(firmware, tmp_path, capsys):
    _, _, _, manifest, _, _ = firmware
    source, output, receipt = (tmp_path / part for part in ("test.re.c", "out", "receipt.yaml"))
    source.write_text("int @transform(int value) { return value + 1; }")
    output.write_bytes(b"existing image")
    receipt.write_bytes(b"existing receipt")
    assert main([str(manifest), str(source), "--cuda", "-o", str(output), "-r", str(receipt)]) == 1
    assert "PowerPC compaction does not support --cuda" in capsys.readouterr().err
    assert output.read_bytes() == b"existing image"
    assert receipt.read_bytes() == b"existing receipt"


@pytest.mark.parametrize("mode", ["elf", "raw", "codezipless"])
def test_hook_original(firmware, mode, tmp_path):
    isa, elf, xml, manifest, records, offset = firmware
    source, output = tmp_path / "test.re.c", tmp_path / "out"
    source.write_text("int @transform(int value) { return transform(value) + 7; }")
    args = [str(elf), str(xml)] if mode == "elf" else [str(manifest)]
    if mode == "codezipless":
        doc = yaml.safe_load(manifest.read_text())
        spare = records["spare"]
        doc["freed"] = [{"address": spare["start_address"], "length": spare["length"], "permissions": "rx"}]
        manifest.write_text(yaml.safe_dump(doc))
        args.append("--codezipless")
    patch = tmp_path / "stream"
    assert main([*args, str(source), "--cc", shlex.join(compiler(isa)), "-o", str(output), "-p", str(patch)]) == 0
    original = Binary(elf) if mode == "elf" else read_raw_input(manifest).binary
    assert _apply_patchstream(original, patch.read_bytes(), "I" if isa == "ppc32" else "Q") == output.read_bytes()
    executable = output
    if mode != "elf":
        data = bytearray(elf.read_bytes())
        assert output.stat().st_size == (tmp_path / "image.bin").stat().st_size
        data[offset:offset + output.stat().st_size] = output.read_bytes()
        executable = tmp_path / "raw.elf"
        executable.write_bytes(data)
        executable.chmod(0o755)
    assert executable.stat().st_size == elf.stat().st_size
    assert run(isa, executable) == 25


@pytest.mark.parametrize("language,order", [
    ("PowerPC:BE:64:64-32addr", "big"), ("PowerPC:BE:32:A2ALT", "big"),
    ("PowerPC:BE:64:VLE-32addr", "big"), ("PowerPC:BE:64:default", "little"),
    ("PowerPC:LE:32:default", "little"), ("PowerPC:BE:32", "big"),
])
def test_unsupported_export(tmp_path, language, order):
    xml = tmp_path / "invalid.xml"
    xml.write_text(f'<PROGRAM><PROCESSOR NAME="PowerPC" LANGUAGE_PROVIDER="{language}" ENDIAN="{order}"/></PROGRAM>')
    assert not ghidra_xml.is_supported(str(xml))
    with pytest.raises(ParseError, match="PowerPC"):
        parse_re_file(str(xml))


def test_export_fallback_and_mismatch(firmware, tmp_path, capsys):
    name, elf, xml, _, _, _ = firmware
    root = ET.parse(xml)
    processor = root.find("PROCESSOR")
    if name == "ppc32":
        processor.set("LANGUAGE_PROVIDER", "PowerPC:BE:32:e500:default")
        root.write(xml)
        assert parse_re_file(str(xml)).isa == name
    processor.attrib.pop("LANGUAGE_PROVIDER")
    processor.set("ADDRESS_MODEL", name[3:5] + "-bit")
    root.write(xml)
    assert parse_re_file(str(xml)).isa == name
    processor.set("ADDRESS_MODEL", "64-bit")
    processor.set("ENDIAN", "big" if name == "ppc64le" else "little")
    root.write(xml)
    output, receipt = tmp_path / "out", tmp_path / "receipt"
    output.write_bytes(b"previous binary")
    receipt.write_bytes(b"previous receipt")
    assert codezip.main([str(elf), str(xml), "-o", str(output), "-r", str(receipt)]) == 1
    error = capsys.readouterr().err
    assert "PowerPC ELF machine" in error or "expected an ELF" in error
    assert output.read_bytes() == b"previous binary" and receipt.read_bytes() == b"previous receipt"


def test_reject_abi_and_preserve_outputs(firmware, tmp_path, capsys):
    name, elf, xml, _, _, _ = firmware
    output, receipt, source = (tmp_path / p for p in ("out", "receipt", "hook.re.c"))
    source.write_text("int @transform(int value) { return value; }")
    args = [str(elf), str(xml), str(source), "-o", str(output), "-r", str(receipt), "--cc", shlex.join(compiler(name))]
    assert main(args) == 0
    previous = output.read_bytes(), receipt.read_bytes()
    invalid = bytearray(elf.read_bytes())
    offset = 36 if name == "ppc32" else 48
    invalid[offset:offset + 4] = (1).to_bytes(4, create_isa(name).byteorder)
    elf.write_bytes(invalid)
    assert main(args) == 1
    error = capsys.readouterr().err
    assert "PowerPC" in error and "flags" in error
    assert previous == (output.read_bytes(), receipt.read_bytes())


def test_raw_hook_reach_boundary(firmware, tmp_path, capsys):
    name, _, _, manifest, records, _ = firmware
    output, receipt, source = (tmp_path / p for p in ("out", "receipt", "hook.re.c"))
    source.write_text("int @transform(int value) { return value + 1; }")
    args = [str(manifest), str(source), "--codezipless", "-o", str(output), "-r", str(receipt),
            "--cc", shlex.join(compiler(name)), "--", "-falign-functions=4"]
    doc = yaml.safe_load(manifest.read_text())
    entry = records["transform"]["start_address"]
    spare = records["spare"]["start_address"]
    split = spare - doc["regions"][0]["start_address"]
    doc["regions"][0]["length"] = split
    doc["regions"].append({"file_offset": split, "length": records["spare"]["length"]})
    del doc["functions"]["spare"]
    for displacement in ((1 << 25) - 4, 1 << 25):
        destination = entry + displacement
        doc["regions"][1]["start_address"] = destination
        doc["freed"] = [{"address": destination, "length": records["spare"]["length"], "permissions": "rx"}]
        manifest.write_text(yaml.safe_dump(doc))
        result = main(args)
        if displacement < 1 << 25:
            assert result == 0
            saved = (output.read_bytes(), receipt.read_bytes())
            assert saved[0][entry - doc["regions"][0]["start_address"]:][:4] == (0x49FFFFFC).to_bytes(
                4, create_isa(name).byteorder,
            )
        else:
            assert result == 1
            assert "insufficient cleared space" in capsys.readouterr().err
            assert saved == (output.read_bytes(), receipt.read_bytes())


@pytest.mark.parametrize("name", ["ppc64", "ppc64le"])
def test_outline_elfv2_global_and_local_entries(name, tmp_path, capsys):
    # Enter once with r12 naming the global entry, then directly with
    # a different r2. Both paths must see the caller's expected TOC.
    source = _PROGRAM.split("begin _start")[0] + """
        begin _start
        li 3,0
        li 10,0
    """
    sites = ["first", "second", "third", "other_ref", "bad_prefix", "bad_offset"]
    for site in sites:
        source += f"""
            lis 12,{site}@ha
            addi 12,12,{site}@l
            addis 8,12,1
            addi 8,8,-8
            mtctr 12
            bctrl
            li 12,0
            li 2,{131 if site == 'bad_offset' else 123}
            li 8,123
            bl .L{site}{'-4' if site == 'bad_offset' else ''}
        """
    source += """
        cmpdi 10,0
        beq 1f
        li 3,255
    1:  li 0,1
        sc
        b .
        end _start
    """
    for site in sites:
        prefix = "addis 2,12,1\naddi 2,2,-8" if site != "bad_prefix" else "mr 2,8\nnop"
        source += f"""
            begin {site}
            {prefix}
            .localentry {site},{4 if site == 'bad_offset' else 8}
        .L{site}:
            mflr 0
            subf 9,8,2
            or 10,10,9
            addi 3,3,1
            addi 3,3,2
            addi 3,3,3
            addi 3,3,4
            addi 3,3,5
            addi 3,3,6
            mtlr 0
            blr
            end {site}
        """
    source += _PROGRAM[_PROGRAM.index(".p2align"):] + "\n.data\n.quad other_ref+12\n"
    elf = build(tmp_path, name, source, "dual.elf")
    before = Binary(elf)
    assert run(name, elf) == 252
    with elf.open("rb") as stream:
        symbols = ELFFile(stream).get_section_by_name(".symtab")
        records = {
            s.name: dict(start_address=s["st_value"], length=s["st_size"], file_offset=-1)
            for s in symbols.iter_symbols() if s.name in [*sites, "spare", "_start"]
        }
    manifest, output = tmp_path / "input.yaml", tmp_path / "out"
    manifest.write_text(yaml.safe_dump({"isa": name, "functions": records}))
    assert codezip.main([str(elf), str(manifest), "-o", str(output)]) == 0
    warnings = [line for line in capsys.readouterr().err.splitlines() if "[-Winterior-control-flow]" in line]
    assert len(warnings) == 2
    assert all(any(f"'{site}'" in line for line in warnings) for site in ("bad_prefix", "bad_offset"))
    after = Binary(output)
    assert after.ppc64_local_entries == before.ppc64_local_entries
    for site in sites:
        start, size = records[site]["start_address"], records[site]["length"]
        assert before.ppc64_local_entries[start] == (4 if site == "bad_offset" else 8)
        assert after.read(start, 12) == before.read(start, 12)
        if site not in sites[:3]:
            assert after.read(start, size) == before.read(start, size)
    starts = [records[site]["start_address"] + 16 for site in sites[:3]]
    verify_retained_tail(create_isa(name), before, after, starts, 36)
    assert output.stat().st_size == elf.stat().st_size
    assert run(name, output) == 252


@pytest.mark.parametrize("name", ["ppc64", "ppc64le"])
@pytest.mark.parametrize("separate", [False, True])
def test_local_and_global_entries_share_hook(name, tmp_path, separate, capsys):
    source = _PROGRAM.replace("bl transform", """
        lis 12, transform@ha
        addi 12,12,transform@l
        mtctr 12
        bctrl
        bl transform
    """).replace("begin transform", """
        begin transform
        addis 2,12,1
        addi 2,2,-8
        .localentry transform,.-transform
    """)
    elf = build(tmp_path, name, source, "dual.elf")
    image = Binary(elf)
    entry = image.symbol_address("transform")
    assert image.ppc64_local_entries == {entry: 8}
    assert run(name, elf) == 44
    xml = tmp_path / "input.xml"
    root = ET.Element("PROGRAM")
    order = "LE" if name.endswith("le") else "BE"
    ET.SubElement(root, "PROCESSOR", LANGUAGE_PROVIDER=f"PowerPC:{order}:64:A2ALT:default")
    functions = ET.SubElement(root, "FUNCTIONS")
    entries = [("transform", 8), (".transform", 12)] if separate else [("transform", 20)]
    for symbol, size in [*entries, ("spare", 516)]:
        start = entry + 8 if symbol == ".transform" else image.symbol_address(symbol)
        node = ET.SubElement(functions, "FUNCTION", NAME=symbol, ENTRY_POINT=f"{start:x}")
        ET.SubElement(node, "ADDRESS_RANGE", START=f"{start:x}", END=f"{start + size - 1:x}")
        if symbol == "transform":
            ET.SubElement(node, "TYPEINFO_CMT").text = "int transform(int value)"
            ET.SubElement(node, "RETURN_TYPE", DATATYPE="int")
            ET.SubElement(node, "REGISTER_VAR", DATATYPE="int", NAME="value", REGISTER="r3")
    ET.ElementTree(root).write(xml)
    assert main(["--inspect", str(elf), str(xml), "transform", "--json"]) == 0
    row, = json.loads(capsys.readouterr().out)["entries"]
    assert row["address"] == entry and row["target"] == entry + (8 if separate else 0)
    assert row["ranges"] == [[row["target"], entry + 20]]
    assert row["window"] == [entry + 8, entry + 12]
    hook, output = tmp_path / "test.re.c", tmp_path / "out"
    hook.write_text("int @transform(int value) { return transform(value) + 7; }")
    args = [str(elf), str(xml), str(hook), "--cc", shlex.join(compiler(name)), "-o", str(output)]
    for mode in ("--requirements", "--plan"):
        assert main([mode, *args]) == 0
        resolved, = json.loads(capsys.readouterr().out)["hooks"]
        assert resolved["entry"] == entry and resolved["patch_address"] == entry + 8
        assert resolved["calls_original"]
    assert main(args) == 0
    assert Binary(output).read(entry, 8) == image.read(entry, 8)
    assert run(name, output) == 65
    if separate:
        functions.find("FUNCTION[@NAME='.transform']").set("NAME", "unrelated")
        ET.ElementTree(root).write(xml)
        previous = output.read_bytes()
        assert main(args) == 1
        assert output.read_bytes() == previous


def test_context_dependent_entry_rejected(firmware, tmp_path, capsys):
    name, _, _, manifest, records, _ = firmware
    raw, source = tmp_path / "image.bin", tmp_path / "test.re.c"
    data = bytearray(raw.read_bytes())
    offset = records["transform"]["start_address"] - records["_start"]["start_address"]
    data[offset:offset + 4] = (0x48000005).to_bytes(4, create_isa(name).byteorder)
    raw.write_bytes(data)
    source.write_text("int @@transform(int value) { return value; }")
    assert main([str(manifest), str(source), "--cc", shlex.join(compiler(name)), "-o", str(tmp_path / "out")]) == 1
    assert "cannot move PowerPC control flow" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_spr_trampoline(firmware: tuple, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Book III §5.4.4. Preserve a register transfer, refuse a branch-sensitive one."""
    name, elf, _, manifest, records, offset = firmware
    raw, source, output, receipt = (tmp_path / f for f in ("image.bin", "spr.re.c", "out", "receipt"))
    source.write_text("int @transform(int value) { return transform(value) + 7; }")
    args = [str(manifest), str(source), "--cc", shlex.join(compiler(name)), "-o", str(output), "-r", str(receipt)]
    base = records["_start"]["start_address"]
    entry, spare = (records[f]["start_address"] - base for f in ("transform", "spare"))
    data = bytearray(raw.read_bytes())
    order = "little" if name == "ppc64le" else "big"
    # MF(SRR0) and its MFTB encoding need privileged execution. PPC64
    # QEMU user mode also exposes the non-privileged SPRG3 view as SPR 259.
    words = [0x7C9A02A6, 0x7C9A02E6]
    if name != "ppc32":
        words.append(0x7C8342A6)
    for word in words:
        stolen = word.to_bytes(4, order)
        data[entry:entry + 8] = stolen + assemble(tmp_path, name, "addi 3,4,11")
        raw.write_bytes(data)
        assert main(args) == 0, hex(word)
        patched, report = output.read_bytes(), receipt.read_bytes()
        assert len(patched) == len(data)
        assert int.from_bytes(patched[entry:entry + 4], order) & 0xFC000003 == 0x48000000
        assert patched.count(stolen) == 1
        trampoline = patched.index(stolen, spare)
        assert trampoline % 4 == 0
        assert patched[trampoline + 4:trampoline + 8] == assemble(tmp_path, name, f"b .{entry - trampoline:+d}")
        if word == 0x7C8342A6:
            wrapper = bytearray(elf.read_bytes())
            for body, expected in ((data, 13), (patched, 20)):
                wrapper[offset:offset + len(body)] = body
                elf.write_bytes(wrapper)
                assert run(name, elf) == expected
    for word in (0x7C9C02A6, 0x7C9C02E6, 0x7C9D03A6, 0x7C9902A6):  # CFAR, AMR write, unassigned
        data[entry:entry + 4] = word.to_bytes(4, order)
        raw.write_bytes(data)
        assert main(args) == 1, hex(word)
        assert "cannot move PowerPC control flow or a context-dependent instruction" in capsys.readouterr().err
        assert (output.read_bytes(), receipt.read_bytes()) == (patched, report)


@pytest.mark.parametrize("arch", ELFV1_TARGETS)
def test_elfv1_descriptors_preserve_code_and_reject_undescribed_hook(arch, tmp_path, capsys):
    little = arch == ELFV1_LE
    asm, obj, elf = (tmp_path / name for name in ("descriptors.s", "descriptors.o", "descriptors"))
    asm.write_text("""
        .abiversion 1
        .section ".opd","aw"
        .p2align 3
        .global _start
    _start:
        .quad entry,.TOC.@tocbase,0
        .quad retained,.TOC.@tocbase,0
        .text
        .global entry,retained,spare
    entry:
        li 0,1
        li 3,42
        sc
        b .
    retained: blr
    spare: nop
        blr
    """)
    subprocess.run(["powerpc64-linux-gnu-as", "-a64", "-mlittle" if little else "-mbig", "-o", obj, asm], check=True)
    subprocess.run(["powerpc64-linux-gnu-ld", "-melf64lppc" if little else "-melf64ppc", "-o", elf, obj], check=True)
    image = Binary(elf)
    records = {name: {"start_address": image.symbol_address(name), "length": size, "file_offset": -1}
               for name, size in [("entry", 16), ("retained", 4), ("spare", 8)]}
    manifest, output, receipt = (tmp_path / name for name in ("functions.yaml", "out", "receipt.yaml"))
    manifest.write_text(yaml.safe_dump({"isa": arch.removesuffix("_elfv1"), "functions": records}))
    assert codezip.main([str(elf), str(manifest), "-o", str(output), "-r", str(receipt)]) == 0
    assert run(arch, elf) == run(arch, output) == 42
    freed, = yaml.safe_load(receipt.read_text())["freed"]
    assert (freed["address"], freed["length"]) == (image.symbol_address("spare"), 8)
    previous = (output.read_bytes(), receipt.read_bytes())
    hook = tmp_path / "hook.re.c"
    hook.write_text("int @spare(void) { return 1; }")
    xml = tmp_path / "functions.xml"
    start = image.symbol_address("spare")
    xml.write_text(f"""
        <PROGRAM><PROCESSOR LANGUAGE_PROVIDER="PowerPC:{'LE' if little else 'BE'}:64:default"/>
        <FUNCTIONS><FUNCTION NAME="spare" ENTRY_POINT="{start:x}">
        <ADDRESS_RANGE START="{start:x}" END="{start + 7:x}"/>
        <TYPEINFO_CMT>int spare(void)</TYPEINFO_CMT></FUNCTION></FUNCTIONS></PROGRAM>
    """)
    assert main([str(elf), str(xml), str(hook), "--cc", shlex.join(compiler(arch)),
                 "-o", str(output), "-r", str(receipt)]) == 1
    assert "lacks an ELFv1 function descriptor" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("name", TARGETS)
def test_extension_fixups_and_invalid_fields(name):
    target = PPC_TARGETS[name]
    symbol = Symbol("function", "SHN_UNDEF", 0)
    address = 0x4000000
    cases = [
        (1, 4, 0, 0x10208000, 0x10208000),
        (3, 2, 0, 0x4567, 0x4567),
        (26, 4, 0, address - 8, 0xFFFFFFF8),
        (10, 4, 0x48000001, address - 4, 0x4BFFFFFD),
        (11, 4, 0x41820000, address + 32764, 0x41827FFC),
    ]
    if target.bits == 32:
        cases.extend([(4, 2, 0, 0x12348000, 0x8000), (5, 2, 0, 0x12348000, 0x1234), (6, 2, 0, 0x12348000, 0x1235)])
    else:
        cases.extend([(38, 8, 0, 0x123456789A, 0x123456789A), (44, 8, 0, address + 4, 4)])
    for kind, width, word, value, expected in cases:
        field = word.to_bytes(width, target.byteorder)
        section = Section(".text", field, 6, 4, fragments=[Fragment(address, bytearray(field))])
        relocation = Relocation(0, kind, symbol, 0)
        powerpc.apply(section, relocation, lambda *_: value, target)
        assert section.fragments[0].data == expected.to_bytes(width, target.byteorder)
        with pytest.raises(ValueError, match="outside the section"):
            powerpc.validate_relocation(section, Relocation(1, kind, symbol, 0), target)
    section = Section(".text", bytes(8), 6, 4)
    for kind in (10, 11, 9999):
        with pytest.raises(ValueError):
            powerpc.validate_relocation(section, Relocation(0, kind, symbol, 0), target)
    if target.bits == 64:
        with pytest.raises(ValueError, match="global entry"):
            powerpc.use_local_entries(section, {0}, target)
    with pytest.raises(ValueError, match="padding"):
        target.padding(2)


@pytest.mark.parametrize("word,result", [(0x41820008, 12), (0x40820008, 15)])
def test_branch_entry_trampoline(firmware, tmp_path, word, result):
    name, elf, _, manifest, records, offset = firmware
    raw, source, out = (tmp_path / file for file in ("image.bin", "branch.re.c", "out"))
    data = bytearray(raw.read_bytes())
    base = records["_start"]["start_address"]
    start = records["transform"]["start_address"]
    # A conditional branch to a nearby target needs both a relocated
    # displacement and a continuation from the trampoline.
    data[start - base:start - base + 4] = word.to_bytes(4, create_isa(name).byteorder)
    raw.write_bytes(data)
    source.write_text("int @transform(int value) { return transform(value) + 7; }")
    assert main([str(manifest), str(source), "--cc", shlex.join(compiler(name)), "-o", str(out)]) == 0
    wrapper = bytearray(elf.read_bytes())
    wrapper[offset:offset + len(data)] = out.read_bytes()
    executable = tmp_path / "branch.elf"
    executable.write_bytes(wrapper)
    executable.chmod(0o755)
    assert run(name, executable) == result


def test_elf_growth_runs_hook(firmware, tmp_path, capsys):
    isa, elf, xml, _, _, _ = firmware
    source, output = tmp_path / "large.re.c", tmp_path / "out"
    with elf.open("rb") as stream:
        image = ELFFile(stream)
        header = image.header
        data = bytearray(elf.read_bytes())
        for index, segment in enumerate(image.iter_segments()):
            if segment["p_type"] == "PT_LOAD":
                offset = header.e_phoff + index * header.e_phentsize
                segment.header.p_align = 4096
                data[offset:offset + header.e_phentsize] = image.structs.Elf_Phdr.build(segment.header)
    elf.write_bytes(data)
    source.write_text('int @transform(int value) { __asm__ volatile(".rept 160; nop; .endr"); return value + 5; }')
    assert main([str(elf), str(xml), str(source), "--cc", shlex.join(compiler(isa)), "-o", str(output)]) == 0
    assert ".text2" in capsys.readouterr().err
    with output.open("rb") as stream:
        grown = ELFFile(stream)
        text = grown.get_section_by_name(".text2")
        segment, = [s for s in grown.iter_segments(type="PT_LOAD") if s.section_in_segment(text)]
        assert segment["p_align"] == 65536
        assert text["sh_addr"] % 65536 == text["sh_offset"] % 65536
        assert len(data) <= text["sh_offset"] < len(data) + 64
    assert run(isa, output) == 10


@pytest.mark.parametrize("name", TARGETS)
def test_powerpc_prefixed_entry_and_reference(name, tmp_path, capsys):
    raw, manifest, source, output, receipt = (
        tmp_path / part for part in ("image.bin", "image.yaml", "test.re.c", "out", "receipt.yaml")
    )
    # paddi r4,0,16,1 / mtctr r4 / bctr / blr / blr
    words = (0x06100000, 0x38800010, 0x7C8903A6, 0x4E800420, 0x4E800020, 0x4E800020)
    raw.write_bytes(b"".join(word.to_bytes(4, create_isa(name).byteorder) for word in words))

    def write_manifest(start):
        manifest.write_text(yaml.safe_dump({
            "isa": name, "binary": raw.name, "entry_points": [start],
            "regions": [dict(start_address=start, file_offset=0, length=24, permissions="rx")],
            "functions": {
                "caller": dict(start_address=start, length=16, declaration="int caller(void);"),
                "target": dict(start_address=start + 16, length=4),
                "spare": dict(start_address=start + 20, length=4),
            },
        }))

    write_manifest(0x1038)
    parsed = read_raw_input(manifest)
    assert _instruction_starts({0x103C}, parsed.parsed, parsed.binary, create_isa(name)) == {0x103C}
    source.write_text("")
    args = [str(manifest), str(source), "--cc", shlex.join(compiler(name)),
            "-o", str(output), "-r", str(receipt)]
    assert main(args) == 0
    assert output.read_bytes() == raw.read_bytes()[:-4] + b"\xff" * 4
    assert yaml.safe_load(receipt.read_text())["freed"] == [
        {"address": 0x104C, "length": 4, "permissions": "rx"}
    ]
    previous = output.read_bytes(), receipt.read_bytes()
    source.write_text("int @@caller(void) { return caller(); }")
    # An external branch to the independently executable suffix prevents
    # replacing both words, even when unresolved local flow is allowed.
    original = raw.read_bytes()
    raw.write_bytes(original[:-4] + (0x4BFFFFF0).to_bytes(4, create_isa(name).byteorder))
    assert main(args) == 1
    assert "reference from 0x104c into its entry window at 0x103c" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous
    for ops in (
        (0x4C600004, 0x8063FFFC, 0x60000000, 0x4E800020),  # ADDPCIS / LWZ from entry
        (0x06100000, 0x38600000, 0x88630001, 0x4E800020),  # PADDI / LBZ from entry + 1
        (0x06100000, 0x38600000, 0x7C6018AE, 0x4E800020),  # PADDI / LBZX r3,0,r3
        (0x06100000, 0x38600010, 0x8C83FFFC, 0x8863FFF4),  # LBZU advances RA before LBZ
    ):
        raw.write_bytes(b"".join(w.to_bytes(4, create_isa(name).byteorder) for w in ops) + original[16:])
        assert main(args) == 1
        assert "into its entry window at 0x1038 (memory access)" in capsys.readouterr().err
        assert (output.read_bytes(), receipt.read_bytes()) == previous
    raw.write_bytes(original)
    source.write_text("")
    write_manifest(0x103C)
    assert main(args) == 1
    assert "failed to decode instruction at 0x103c" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("name", ["ppc64", "ppc64le"])
def test_power10_prefixed_dispatch_executes(name, tmp_path):
    # PADDI materializes its own address. PNOP's suffix would overwrite r4
    # if executed separately. Only the prefixed path reaches the exit code.
    script = tmp_path / "fixture.ld"
    script.write_text("SECTIONS { .text 0x10000 : { *(.text) } }")
    elf = build(tmp_path, name, """
        .global _start
    _start:
        .long 0x06100000,0x38800000
        .long 0x07000000,0x38803000
        addi 4,4,32
        mtctr 4
        bctr
        blr
        li 3,-1
        popcntd 3,3
        li 0,1
        sc
        b .
    """, "power10.elf", "-Wl,-e,_start", f"-Wl,-T,{script}")
    manifest, output, receipt = (tmp_path / part for part in ("functions.yaml", "out", "receipt.yaml"))
    manifest.write_text(f"""isa: {name}
functions:
  _start: {{start_address: 0x10000, file_offset: -1, length: 28}}
  spare: {{start_address: 0x1001c, file_offset: -1, length: 4}}
  target: {{start_address: 0x10020, file_offset: -1, length: 20}}
""")
    assert codezip.main([str(elf), str(manifest), "-o", str(output), "-r", str(receipt)]) == 0
    assert yaml.safe_load(receipt.read_text())["freed"] == [
        {"address": 0x1001C, "length": 4, "permissions": "rx"}
    ]
    for image in (elf, output):
        result = subprocess.run([emulator(name), "-cpu", "power10", image], cwd=tmp_path, timeout=15)
        assert result.returncode == 64


@pytest.mark.parametrize("name", TARGETS)
def test_prefixed_trampoline_placement(name, tmp_path):
    isa, target = create_isa(name), PPC_TARGETS[name]
    start = 0x1038
    raw = assemble(tmp_path, name, ".long 0x06100000,0x38800010")  # PADDI r4,0,16,1
    item = isa.disassemble(Image(raw, start), start)
    hook = Hook("test", start, (item,), b"")

    def space(first, last):
        return Space([PermissionRange(first, last + 12, 5)])

    # A sole slot on a four-byte but not an eight-byte boundary can work.
    assert _trampoline(hook, space(0x2034, 0x2034), isa, target).address == 0x2034
    assert _trampoline_space_error(hook, space(0x203C, 0x203C), isa, target) is not None
    with pytest.raises(ValueError, match="invalid prefixed"):
        _trampoline(hook, space(0x203C, 0x203C), isa, target)
    # Neither endpoint is legal. The first interior candidate is.
    avail = space(0x203C, 0x207C)
    assert _trampoline_space_error(hook, avail, isa, target) is None
    placed = _trampoline(hook, avail, isa, target)
    assert placed.address == 0x2040
    assert placed.data[:8] == assemble(tmp_path, name, ".long 0x0613ffff,0x3880f008")
    assert placed.data[8:] == assemble(tmp_path, name, f"b .{start + 8 - 0x2048:+d}")


@pytest.mark.parametrize("name", TARGETS)
@pytest.mark.parametrize("first,second,side", [
    (0x06120000, 0x38800000, "upper"), (0x0611FFFF, 0x3880FFFF, "lower"),
    (0x4C808004, None, "upper"), (0x4C9F7FC5, None, "lower"),
])
def test_pc_data_trampoline_window(name, first, second, side):
    isa, target = create_isa(name), PPC_TARGETS[name]
    # An extreme negative displacement permits only earlier placement.
    start = 0x30001234
    raw = first.to_bytes(4, isa.byteorder)
    if second is not None:
        raw += second.to_bytes(4, isa.byteorder)
    item = isa.disassemble(Image(raw, start), start)
    hook = Hook("test", start, (item,), b"")
    window = _trampoline_window(hook, isa, target)
    assert window.bounds[1 if side == "upper" else 0] == start
    assert window.alignment == (4 if second else 65536)
    assert window.residue == start % window.alignment


@pytest.mark.parametrize("name", TARGETS)
@pytest.mark.parametrize("word", [0x48000020, 0x41820020])
def test_wrapped_branch_move(name, word):
    isa, target = create_isa(name), PPC_TARGETS[name]
    start = (1 << isa.bits) - 16
    raw = word.to_bytes(4, isa.byteorder)
    item = isa.disassemble(Image(raw, start), start)
    assert item.flows_to[0].value == 16
    assert isa.can_encode(item, start + 4)
    moved = isa.relocate_instruction(item, start + 4)
    assert moved.original_data == (word - 4).to_bytes(4, isa.byteorder)
    assert moved.flows_to[0] == item.flows_to[0]
    window = _trampoline_window(Hook("test", start, (item,), b""), isa, target)
    assert window.bounds[0] <= start - 64 <= window.bounds[1]
    # Synthesized hooks and calls retain their linear placement rule.
    with pytest.raises(ValueError, match="range"):
        target.jump(start, 16)


@pytest.mark.parametrize("name", TARGETS)
def test_addpcis_hook_residue(tmp_path, name, capsys):
    raw, manifest, source, out, receipt = (
        tmp_path / part for part in ("image.bin", "image.yaml", "hook.re.c", "out", "receipt.yaml")
    )
    order = create_isa(name).byteorder
    entry = 0x1234
    raw.write_bytes(assemble(tmp_path, name, ".long 0x4c600004\nblr") + bytes(512))
    source.write_text("int @test(void) { return test() + 1; }")
    args = [str(manifest), str(source), "--cc", shlex.join(compiler(name)), "--codezipless",
            "-o", str(out), "-r", str(receipt)]
    for spare in (0x11230, 0x11238):
        manifest.write_text(yaml.safe_dump({
            "isa": name, "binary": raw.name, "entry_points": [entry],
            "functions": {"test": dict(start_address=entry, length=8, declaration="int test(void);")},
            "regions": [dict(start_address=entry, file_offset=0, length=8, permissions="rx"),
                        dict(start_address=spare, file_offset=8, length=512, permissions="rx")],
            "freed": [dict(address=spare, length=512, permissions="rx")],
        }))
        if spare < 0x11234:
            assert main(args) == 0
            saved = out.read_bytes(), receipt.read_bytes()
            # ADDPCIS r3,0 becomes ADDPCIS r3,-1 exactly 64 KiB away.
            assert saved[0][12:16] == (0x4C7FFFC5).to_bytes(4, order)
            assert saved[0][16:20] == assemble(tmp_path, name, f"b .{entry + 4 - 0x11238:+d}")
        else:
            assert main(args) == 1
            assert "cannot relocate" in capsys.readouterr().err
            assert saved == (out.read_bytes(), receipt.read_bytes())


@pytest.mark.parametrize("name", ["ppc64", "ppc64le"])
@pytest.mark.parametrize("first,second", [(0x06100000, 0x88600008), (0x06100000, 0x38600008)])
def test_power10_original_call(name, first, second, tmp_path, capsys):
    # PLBZ reads the first byte of BLR. PADDI returns its address.
    # A stale displacement reads or returns a byte of the trampoline instead.
    elf = build(tmp_path, name, _PROGRAM.replace("addi 3,3,5\n    slwi 3,3,1", f".long {first},{second}"), "test.elf")
    raw, manifest, source, out, receipt = (
        tmp_path / part for part in ("image.bin", "image.yaml", "hook.re.c", "out", "receipt.yaml")
    )
    with elf.open("rb") as stream:
        binary = ELFFile(stream)
        text = binary.get_section_by_name(".text")
        symtab = binary.get_section_by_name(".symtab")
        entry = symtab.get_symbol_by_name("transform")[0]["st_value"]
        spare = symtab.get_symbol_by_name("spare")[0]["st_value"]
        base, offset = text["sh_addr"], text["sh_offset"]
        raw.write_bytes(text.data())
    manifest.write_text(yaml.safe_dump({
        "isa": name, "binary": raw.name, "entry_points": [base],
        "functions": {"transform": dict(start_address=entry, length=12, declaration="int transform(int v);")},
        "regions": [dict(start_address=base, file_offset=0, length=raw.stat().st_size, permissions="rx")],
        "freed": [dict(address=spare, length=512, permissions="rx")],
    }))
    source.write_text("int @transform(int v) { return transform(v) + 7; }")
    args = [str(manifest), str(source), "--cc", shlex.join(compiler(name)), "--codezipless",
            "-o", str(out), "-r", str(receipt)]
    assert main(args) == 0
    saved = out.read_bytes(), receipt.read_bytes()
    order = create_isa(name).byteorder
    assert saved[0][entry - base + 4:entry - base + 8] == (0x60000000).to_bytes(4, order)
    wrapper = bytearray(elf.read_bytes())
    wrapper[offset:offset + len(saved[0])] = saved[0]
    executable = tmp_path / "hook.elf"
    executable.write_bytes(wrapper)
    executable.chmod(0o755)
    expected = raw.read_bytes()[entry - base + 8] if second >> 26 == 34 else entry + 8
    for path, extra in [(elf, 0), (executable, 7)]:
        result = subprocess.run([emulator(name), "-cpu", "power10", path], cwd=tmp_path, timeout=15)
        assert result.returncode == (expected + extra + 2) & 255

    # A prefixed load starting before the entry can still overlap its first byte.
    data = bytearray(raw.read_bytes())
    source.write_text("int @@transform(int v) { return transform(v) + 7; }")
    for displacement, accepted in ((-4, True), (-3, False)):
        data[entry - base:entry - base + 8] = (0x0613FFFF).to_bytes(4, order) + (
            0x80600000 | (displacement & 0xFFFF)).to_bytes(4, order)
        raw.write_bytes(data)
        if accepted:
            assert main(args) == 0
            saved = out.read_bytes(), receipt.read_bytes()
        else:
            assert main(args) == 1
            assert f"into its entry window at {entry:#x} (memory access)" in capsys.readouterr().err
            assert saved == (out.read_bytes(), receipt.read_bytes())


@pytest.mark.parametrize("name", TARGETS)
def test_suffix_entry_preserved(name, tmp_path, capsys):
    raw, manifest, source, out, receipt = (
        tmp_path / part for part in ("image.bin", "image.yaml", "hook.re.c", "out", "receipt.yaml")
    )
    # ADDI r3,r3,1 is also the suffix of PADDI. The preceding prefix
    # is outside all declared extents. At byte 60 it cannot own ADDI.
    raw.write_bytes(assemble(tmp_path, name, ".long 0x06000000\naddi 3,3,1\nblr") + bytes(512))
    args = [str(manifest), str(source), "--cc", shlex.join(compiler(name)), "-o", str(out), "-r", str(receipt)]
    for prefix in (0x103C, 0x1038):
        manifest.write_text(yaml.safe_dump({
            "isa": name, "binary": raw.name, "entry_points": [prefix],
            "functions": {"test": dict(start_address=prefix + 4, length=8, declaration="int test(int x);")},
            "regions": [dict(start_address=prefix, file_offset=0, length=524, permissions="rx")],
            "freed": [dict(address=prefix + 12, length=512, permissions="rx")],
        }))
        source.write_text("")
        assert main(args) == 0
        assert out.read_bytes()[4:12] == (raw.read_bytes()[4:12] if prefix == 0x1038 else b"\xff" * 8)
        saved = out.read_bytes(), receipt.read_bytes()
        source.write_text("int @@test(int x) { return test(x) + 1; }")
        if prefix == 0x103C:
            assert main(args) == 0
        else:
            assert main(args) == 1
            assert "may start in a PowerPC instruction suffix" in capsys.readouterr().err
            assert saved == (out.read_bytes(), receipt.read_bytes())


@pytest.mark.parametrize("name", TARGETS)
@pytest.mark.parametrize("operation,entry,inside,outside", [
    (0x7C201E0C, 0x107C, 0x1000, 0x1080),  # COPY reaches the last word.
    (0x7C201E0C, 0x107C, 0x1000, 0x1001),  # Misaligned COPY faults before reading.
    (0x7C201F0D, 0x107C, 0x1000, 0x1080),  # PASTE. reaches the last word.
    (0x7C001FEC, 0x1FFC, 0x1000, 0x0FFF),  # DCBZ can reach the end of the page.
    (0x7C001FEC, 0x1000, 0x1FFF, 0x2000),  # Align downward from near the end.
])
def test_powerpc_block_access_protects_hook(name, operation, entry, inside, outside, tmp_path, capsys):
    raw, manifest, source, output, receipt = (
        tmp_path / part for part in ("image.bin", "image.yaml", "test.re.c", "out", "receipt.yaml")
    )
    order = create_isa(name).byteorder
    manifest.write_text(yaml.safe_dump({
        "isa": name, "binary": raw.name, "entry_points": [entry, 0x3000],
        "regions": [
            dict(start_address=entry, file_offset=0, length=520, permissions="rwx"),
            dict(start_address=0x3000, file_offset=520, length=12, permissions="rx"),
        ],
        "functions": {"target": dict(start_address=entry, length=8, declaration="int target(int x);")},
        "freed": [dict(address=entry + 8, length=512, permissions="rwx")],
    }))
    source.write_text("int @@target(int x) { return x + 1; }")
    args = [str(manifest), str(source), "--codezipless", "--cc", shlex.join(compiler(name)),
            "-o", str(output), "-r", str(receipt)]

    def image(address):
        words = (0x38630001, 0x4E800020, *(0x60000000 for _ in range(128)),
                 0x38600000 | address, operation, 0x4E800020)
        return b"".join(word.to_bytes(4, order) for word in words)

    raw.write_bytes(image(outside))
    assert main(args) == 0
    previous = output.read_bytes(), receipt.read_bytes()
    capsys.readouterr()
    raw.write_bytes(image(inside))
    assert main(args) == 1
    assert f"into its entry window at {entry:#x} (memory access)" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous
