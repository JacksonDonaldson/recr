"""PowerPC export selection, compaction, placement and original calls."""

from __future__ import annotations

import json
import shlex
import subprocess
import xml.etree.ElementTree as ET

from elftools.elf.elffile import ELFFile
import pytest
import yaml

from binary.binary import Binary
import codezip
from input_parser import ParseError, parse_re_file
from isa import create_isa
from parsers import ghidra_xml
from recr import main
from recompiler import powerpc
from recompiler.exports import read_exports
from recompiler.placement import Fragment, Relocation, Section, Symbol
from recompiler.raw import read_raw_input
from recompiler.target import PPC_TARGETS
from test.e2e.run_e2e import verify_retained_tail
from test.powerpc_toolchain import TARGETS, assemble, build, compiler, run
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
def test_outline_elfv2_global_and_local_entries(name, tmp_path):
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


def test_elfv1_descriptors_preserve_code_and_reject_hooks(tmp_path, capsys):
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
    subprocess.run(["powerpc64-linux-gnu-as", "-a64", "-o", obj, asm], check=True)
    subprocess.run(["powerpc64-linux-gnu-ld", "-melf64ppc", "-o", elf, obj], check=True)
    image = Binary(elf)
    records = {name: {"start_address": image.symbol_address(name), "length": size, "file_offset": -1}
               for name, size in [("entry", 16), ("retained", 4), ("spare", 8)]}
    manifest, output, receipt = (tmp_path / name for name in ("functions.yaml", "out", "receipt.yaml"))
    manifest.write_text(yaml.safe_dump({"isa": "ppc64", "functions": records}))
    assert codezip.main([str(elf), str(manifest), "-o", str(output), "-r", str(receipt)]) == 0
    assert run("ppc64", elf) == run("ppc64", output) == 42
    freed, = yaml.safe_load(receipt.read_text())["freed"]
    assert (freed["address"], freed["length"]) == (image.symbol_address("spare"), 8)
    previous = (output.read_bytes(), receipt.read_bytes())
    hook = tmp_path / "hook.re.c"
    hook.write_text("int @entry(void) { return 1; }")
    xml = tmp_path / "functions.xml"
    xml.write_text('<PROGRAM><PROCESSOR LANGUAGE_PROVIDER="PowerPC:BE:64:default"/></PROGRAM>')
    assert main([str(elf), str(xml), str(hook), "-o", str(output), "-r", str(receipt)]) == 1
    assert "requires ELFv2" in capsys.readouterr().err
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
        text = ELFFile(stream).get_section_by_name(".text2")
        assert text["sh_addr"] % 65536 == text["sh_offset"] % 65536 == 0
    assert run(isa, output) == 10
