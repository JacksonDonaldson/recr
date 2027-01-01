"""MIPS export selection, compaction, placement and original calls."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shlex
import xml.etree.ElementTree as ET

from elftools.elf.elffile import ELFFile
import pytest
import yaml

from binary.binary import Binary
import codezip
from input_parser import ParseError, parse_re_file
from isa import create_isa
from parsers import ghidra_xml
from parsers.base import SplitFunction
from recr import main
from recompiler.exports import read_exports
from recompiler.placement import Fragment, Relocation, Section, Symbol
from recompiler.raw import read_raw_input
from recompiler.target import MIPS_TARGETS
from test.mips_toolchain import TARGETS, build, compiler, run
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

.option pic0
begin _start
    STACK $sp,$sp,-32
    jal transform
    addiu $4,$zero,3
    la $25, indirect
    jalr $25
    move $4,$2
    move $4,$2
    li $2,EXIT
    syscall
    b .
    nop
end _start

begin transform
    addiu $2,$4,5
    sll $2,$2,1
    jr $ra
    addiu $2,$2,1
end transform

begin indirect
    jr $ra
    addiu $2,$4,2
end indirect

.p2align 12
begin spare
    .rept 128
    nop
    .endr
    jr $ra
    nop
end spare
"""


@pytest.fixture(params=TARGETS)
def firmware(request, tmp_path):
    return _firmware(tmp_path, request.param)


def _firmware(tmp_path, isa, extra="", *, program=_PROGRAM):
    wide = "64" in isa
    program = (program + extra).replace("STACK", "daddiu" if wide else "addiu").replace("EXIT", "5058" if wide else "4001")
    elf = build(tmp_path, isa, program.replace(" la ", " dla " if wide else " la "), "fixture.elf", "-Wl,-e,_start")
    xml, raw, manifest = (tmp_path / x for x in ("functions.xml", "image.bin", "image.yaml"))
    width, order = isa[4:6], "LE" if isa.endswith("le") else "BE"
    root = ET.Element("PROGRAM")
    ET.SubElement(root, "PROCESSOR", NAME="MIPS", LANGUAGE_PROVIDER=f"MIPS:{order}:{width}:default:gcc",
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
                ET.SubElement(node, "REGISTER_VAR", NAME="value", DATATYPE="int", REGISTER="a0")
    ET.ElementTree(root).write(xml)
    manifest.write_text(yaml.safe_dump({
        "isa": isa, "binary": raw.name, "functions": records, "entry_points": [base],
        "regions": [{"start_address": base, "file_offset": 0, "length": raw.stat().st_size}],
    }))
    return isa, elf, xml, manifest, records, offset


def test_compact_mips_growth(firmware, tmp_path: Path, capsys) -> None:
    isa, binary, xml, _, _, _ = firmware
    tree = ET.parse(xml)
    functions = tree.find("FUNCTIONS")
    functions.remove(functions.find("FUNCTION[@NAME='spare']"))
    tree.write(xml)
    hook, output = tmp_path / "hook.re.c", tmp_path / "out"
    hook.write_text("int @transform(int value) { return transform(value) + 7; }")
    args = [str(binary), str(xml), str(hook), "--cc", shlex.join(compiler(isa)), "-o", str(output)]
    assert main(["--plan", *args]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert main(args) == 0
    size = binary.stat().st_size
    with output.open("rb") as stream:
        elf = ELFFile(stream)
        text = elf.get_section_by_name(".text2")
        assert text["sh_addr"] == plan["trampolines"]["transform"]["address"]
        assert text["sh_offset"] == (size + 3) & -4
        assert elf.header.e_phoff < text["sh_offset"] + text["sh_size"] + 8
    assert output.stat().st_size < size + 4096
    assert run(isa, output) == 26


def test_inspect_mips_interior(firmware, capsys) -> None:
    _, elf, xml, _, records, _ = firmware
    start = records["transform"]["start_address"]
    addresses = [hex(start + offset) for offset in (4, 8, 12)]
    assert main(["--inspect", str(elf), str(xml), *addresses, "--json"]) == 0
    shift, jump, slot = json.loads(capsys.readouterr().out)["entries"]
    assert shift["owner"] == "transform" and shift["offset"] == 4
    assert shift["instruction_boundary"] is jump["instruction_boundary"] is True
    # Recr keeps the delay slot together with the transfer.
    assert slot["instruction_boundary"] is False


def test_codezip_mips(firmware, tmp_path):
    isa, elf, xml, _, records, _ = firmware
    assert run(isa, elf) == 19
    parsed = parse_re_file(str(xml))
    assert parsed.isa == isa
    target = read_exports(elf, xml, parsed.functions).target
    assert target == replace(MIPS_TARGETS[isa], mips_fr=Binary(elf).mips_fr)
    output, receipt = tmp_path / "out", tmp_path / "receipt.yaml"
    assert codezip.main([str(elf), str(xml), "-o", str(output), "-r", str(receipt)]) == 0
    assert run(isa, output) == 19
    assert output.stat().st_size == elf.stat().st_size
    freed = yaml.safe_load(receipt.read_text())["freed"]
    assert [(r["address"], r["length"]) for r in freed] == [
        (records["spare"]["start_address"], records["spare"]["length"])
    ]


@pytest.mark.parametrize("name", TARGETS)
@pytest.mark.parametrize("mode", ["annulled", "returning", "exiting"])
def test_unlisted_mips_call_continuation(name: str, mode: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Keep the PC + 8 entry when only the ELF loader identifies the caller."""
    getpid = 5038 if "64" in name else 4020
    call = ("bltzall $zero,indirect\n    break" if mode == "annulled"
            else f"li $2,{getpid}\n    jal indirect\n    syscall")
    callee = ("li $4,99\n    li $2,EXIT\n    syscall\n    b .\n    nop" if mode == "exiting"
              else "jr $ra\n    nop")
    program = _PROGRAM[:_PROGRAM.index("begin _start")] + f"""
begin _start
    {call}
end _start
begin transform
    li $4,42
    li $2,EXIT
    syscall
    b .
    nop
end transform
begin indirect
    {callee}
end indirect
""" + _PROGRAM[_PROGRAM.index(".p2align 12"):]
    _, elf, xml, _, records, _ = _firmware(tmp_path, name, program=program)
    tree = ET.parse(xml)
    functions = tree.find("FUNCTIONS")
    functions.remove(functions.find("FUNCTION[@NAME='_start']"))
    tree.write(xml)
    start = records["transform"]["start_address"]
    assert start == records["_start"]["start_address"] + records["_start"]["length"]
    expected = 99 if mode == "exiting" else 42
    assert run(name, elf) == expected
    output, receipt = tmp_path / "out", tmp_path / "receipt.yaml"
    assert codezip.main([str(elf), str(xml), "-o", str(output), "-r", str(receipt)]) == 0
    assert "[-Winterior-control-flow]" not in capsys.readouterr().err
    assert output.stat().st_size == elf.stat().st_size
    freed = yaml.safe_load(receipt.read_text())["freed"]
    assert [(r["address"], r["length"]) for r in freed] == [
        (records["spare"]["start_address"], records["spare"]["length"])
    ]
    assert Binary(output).read(start, 20) == Binary(elf).read(start, 20)
    assert run(name, output) == expected


@pytest.mark.parametrize("name", ["mips32", "mips32le"])
def test_sll_indirect_destination(name: str, tmp_path: Path) -> None:
    script = tmp_path / "fixture.ld"
    script.write_text("SECTIONS { .text 0x800000 : { *(.text) } .data 0x810000 : { *(.data) *(.got) } }")
    elf = build(tmp_path, name, """
        .global _start
    _start:
        lui $8,0x20
        sll $8,$8,2
        addiu $8,$8,0x120
        jr $8
        nop
        .word _start
        .org 0x120
        li $4,42
        li $2,4001
        syscall
        b .
        nop
        .org 0x140
        jr $ra
        nop
    """, "fixture.elf", "-Wl,-e,_start", f"-Wl,-T,{script}")
    export, output, receipt = (tmp_path / part for part in ("functions.yaml", "out", "receipt"))
    export.write_text(f"""isa: {name}
functions:
  _start: {{start_address: 0x800000, file_offset: -1, length: 20}}
  target: {{start_address: 0x800120, file_offset: -1, length: 20}}
  spare: {{start_address: 0x800140, file_offset: -1, length: 8}}
""")
    assert run(name, elf) == 42
    assert codezip.main([str(elf), str(export), "-o", str(output), "-r", str(receipt)]) == 0
    assert run(name, output) == 42
    assert Binary(output).read(0x800120, 20) == Binary(elf).read(0x800120, 20)
    freed = yaml.safe_load(receipt.read_text())["freed"]
    assert [(r["address"], r["length"]) for r in freed] == [(0x800140, 8)]


def test_sll_candidate_limit(firmware, tmp_path: Path, capsys) -> None:
    name, elf, xml, _, records, _ = firmware
    image = Binary(elf)
    isa = create_isa(name)
    start = records["spare"]["start_address"]
    # Eleven independently annulled ADDIU slots give $8 the range 0x2000..0x27ff.
    words = [0x24082000]
    for bit in range(11):
        words.extend((0x50000001 | ((9 + bit) << 21), 0x25080000 | (1 << bit)))
    # One in-place SLL reaches 4096 candidates. A second exceeds the bound.
    shift = 0x00084040
    words.append(shift)
    image.write(start, b"".join(word.to_bytes(4, isa.byteorder) for word in words))
    elf.write_bytes(image.image_bytes())
    output, receipt = tmp_path / "out", tmp_path / "receipt"
    args = [str(elf), str(xml), "-o", str(output), "-r", str(receipt)]
    assert codezip.main(args) == 0
    output.write_bytes(b"prior binary")
    receipt.write_bytes(b"prior receipt")
    pc = start + 4 * len(words)
    image.write(pc, shift.to_bytes(4, isa.byteorder))
    elf.write_bytes(image.image_bytes())
    assert codezip.main(args) == 1
    assert f"too many possible MIPS base addresses at {pc:#x}" in capsys.readouterr().err
    assert output.read_bytes() == b"prior binary"
    assert receipt.read_bytes() == b"prior receipt"


@pytest.mark.parametrize("firmware", ["mips32"], indirect=True)
def test_mips_rejects_required_cuda(firmware, tmp_path, capsys):
    name, _, _, manifest, _, _ = firmware
    source, output, receipt = (tmp_path / part for part in ("test.re.c", "out", "receipt.yaml"))
    source.write_text("int @transform(int value) { return value + 1; }")
    output.write_bytes(b"existing image")
    receipt.write_bytes(b"existing receipt")
    assert main([str(manifest), str(source), "--cuda", "--cc", shlex.join(compiler(name)),
                 "-o", str(output), "-r", str(receipt)]) == 1
    assert "MIPS compaction does not support --cuda" in capsys.readouterr().err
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
    assert _apply_patchstream(original, patch.read_bytes(), "I" if "32" in isa else "Q") == output.read_bytes()
    executable = output
    if mode != "elf":
        data = bytearray(elf.read_bytes())
        assert output.stat().st_size == (tmp_path / "image.bin").stat().st_size
        data[offset:offset + output.stat().st_size] = output.read_bytes()
        executable = tmp_path / "raw.elf"
        executable.write_bytes(data)
        executable.chmod(0o755)
    assert executable.stat().st_size == elf.stat().st_size
    assert run(isa, executable) == 26



@pytest.mark.parametrize("language,order", [
    ("MIPS:BE:32:16e", "big"), ("MIPS:LE:64:micro", "little"), ("MIPS:LE:32:R6", "little"),
    ("MIPS:BE:64:64-32addr", "big"), ("MIPS:BE:32:default", "little"), ("MIPS:BE:32:default:eabi", "big"),
])
def test_unsupported_export(tmp_path, language, order):
    xml = tmp_path / "unsupported.xml"
    xml.write_text(f'<PROGRAM><PROCESSOR NAME="MIPS" LANGUAGE_PROVIDER="{language}" ENDIAN="{order}"/></PROGRAM>')
    assert not ghidra_xml.is_supported(str(xml))
    with pytest.raises(ParseError, match="MIPS"):
        parse_re_file(str(xml))


def test_reject_flags(firmware, tmp_path, capsys):
    name, elf, xml, _, _, _ = firmware
    isa = create_isa(name)
    source, output, receipt = (tmp_path / part for part in ("test.re.c", "out", "receipt"))
    source.write_text("int @transform(int value) { return value + 1; }")
    args = [str(elf), str(xml), str(source), "--cc", shlex.join(compiler(name)), "-o", str(output), "-r", str(receipt)]
    assert main(args) == 0
    saved = output.read_bytes(), receipt.read_bytes()
    data = bytearray(elf.read_bytes())
    off = 36 if isa.bits == 32 else 48
    flags = int.from_bytes(data[off:off + 4], isa.byteorder)
    for flag in (0x20, 0x02000000, 0x04000000, 0x2, 0x2000):
        data[off:off + 4] = (flags | flag).to_bytes(4, isa.byteorder)
        elf.write_bytes(data)
        assert main(args) == 1
        assert "MIPS ISA or ABI flags" in capsys.readouterr().err
        assert (output.read_bytes(), receipt.read_bytes()) == saved


def test_raw_jump_region(firmware, tmp_path, capsys):
    name, _, _, manifest, records, _ = firmware
    source, output, receipt = (tmp_path / part for part in ("test.re.c", "out", "receipt"))
    source.write_text("int @transform(int value) { return value + 1; }")
    doc = yaml.safe_load(manifest.read_text())
    spare = records["spare"]
    region, = doc["regions"]
    region["length"] = spare["start_address"] - region["start_address"]
    doc["functions"].pop("spare")
    doc["regions"].append({"file_offset": region["length"], "start_address": 0, "length": spare["length"]})
    doc["freed"] = [{"address": 0, "length": spare["length"], "permissions": "rx"}]
    args = [str(manifest), str(source), "--codezipless", "--cc", shlex.join(compiler(name)),
            "-o", str(output), "-r", str(receipt)]
    for address in (0xffffff0, 0x10000000):
        doc["regions"][-1]["start_address"] = doc["freed"][0]["address"] = address
        manifest.write_text(yaml.safe_dump(doc))
        if address == 0xffffff0:
            assert main(args) == 0
            saved = output.read_bytes(), receipt.read_bytes()
        else:
            assert main(args) == 1
            assert "insufficient cleared space" in capsys.readouterr().err
            assert (output.read_bytes(), receipt.read_bytes()) == saved


@pytest.mark.parametrize("fault,diagnostic", [
    ("slot", "may start in a MIPS delay slot"), ("call", "cannot move MIPS"), ("slot-target", "entry window"),
    ("privileged", "cannot move MIPS"), ("reservation", "cannot move MIPS"), ("truncated", "extends past the function end"),
    ("forced-indirect", "cannot move MIPS"), ("slot-sync", "cannot move MIPS"), ("slot-trap", "cannot move MIPS"),
    ("slot-ctc1", "cannot move MIPS"), ("slot-ehb", "cannot move MIPS"),
    ("slot-break", "cannot move MIPS"), ("slot-entry", "entry window"),
])
def test_unsafe_hook(firmware, tmp_path, capsys, fault, diagnostic):
    name, _, _, manifest, records, _ = firmware
    isa = create_isa(name)
    source, output, receipt = (tmp_path / part for part in ("test.re.c", "out", "receipt"))
    source.write_text("int @transform(int value) { return value + 1; }")
    path = tmp_path / "image.bin"
    data = bytearray(path.read_bytes())
    base = records["_start"]["start_address"]
    entry = records["transform"]["start_address"]
    off = entry - base

    def write(address: int, word: int) -> None:
        data[address:address + 4] = word.to_bytes(4, isa.byteorder)

    if fault == "slot":
        # The preceding transfer is outside the metadata. Only the hook
        # entry check can detect that its slot overlaps this function.
        doc = yaml.safe_load(manifest.read_text())
        doc["functions"].pop("_start")
        manifest.write_text(yaml.safe_dump(doc))
        write(off - 4, 0x03e00008)
    elif fault == "call":
        write(off, 0x0c000000 | (entry >> 2))
    elif fault == "privileged":
        write(off, 0x41626000)  # DI $2
    elif fault == "reservation":
        write(off, 0xc0820000)
    elif fault == "forced-indirect":
        # Bypass the unresolved-local-flow check only. The trampoline
        # must still reject JR even when its bytes can move independently.
        source.write_text("int @@transform(int value) { return value + 1; }")
        write(off, 0x03200008)  # jr $25
        write(off + 4, 0)
    elif fault in ("slot-sync", "slot-trap", "slot-ctc1", "slot-ehb"):
        write(off, 0x10000001)  # b .+8
        write(off + 4, {"slot-sync": 15, "slot-trap": 0x00850036, "slot-ctc1": 0x44c2f800, "slot-ehb": 0xc0}[fault])
    elif fault in ("slot-break", "slot-entry"):
        # BNEL $4,$5 can execute BREAK. BNEL $4,$4 annuls it but an
        # independent incoming call to the slot still protects the bytes.
        write(off, 0x54850001 if fault == "slot-break" else 0x54840001)
        write(off + 4, 0x0000000d)
        if fault == "slot-entry":
            write(4, 0x0c000000 | ((entry + 4) >> 2))
    elif fault == "slot-target":
        write(4, 0x0c000000 | ((entry + 4) >> 2))
    else:
        doc = yaml.safe_load(manifest.read_text())
        doc["functions"]["transform"]["length"] = 12
        manifest.write_text(yaml.safe_dump(doc))
    path.write_bytes(data)
    output.write_bytes(b"saved")
    receipt.write_bytes(b"previous")
    assert main([str(manifest), str(source), "--cc", shlex.join(compiler(name)),
                 "-o", str(output), "-r", str(receipt)]) == 1
    assert diagnostic in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == (b"saved", b"previous")


def test_cp0_hook(firmware, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Move a PRId read, then refuse the adjacent EBase selector without changing outputs."""
    name, _, _, manifest, records, _ = firmware
    source, output, receipt = (tmp_path / part for part in ("test.re.c", "out", "receipt"))
    source.write_text("int @transform(int value) { return transform(value) + 1; }")
    path = tmp_path / "image.bin"
    data = bytearray(path.read_bytes())
    base = records["_start"]["start_address"]
    offset = records["transform"]["start_address"] - base
    order = MIPS_TARGETS[name].byteorder
    args = [str(manifest), str(source), "--cc", shlex.join(compiler(name)), "-o", str(output), "-r", str(receipt)]
    data[offset:offset + 4] = (0x40027800).to_bytes(4, order)
    path.write_bytes(data)
    assert main(["--plan", *args]) == 0
    replay = json.loads(capsys.readouterr().out)["trampolines"]["transform"]["address"] - base
    assert main(args) == 0
    previous = output.read_bytes(), receipt.read_bytes()
    assert previous[0][replay:replay + 8] == data[offset:offset + 8]
    capsys.readouterr()
    data[offset:offset + 4] = (0x40027801).to_bytes(4, order)
    path.write_bytes(data)
    assert main(args) == 1
    assert "cannot move MIPS" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("name", TARGETS)
def test_static_relocations(name):
    from recompiler import mips

    target = MIPS_TARGETS[name]
    order = target.byteorder
    wide = target.bits == 64
    symbol = Symbol("data", "SHN_UNDEF", 0)
    base = 0x1234abcd80008000 if wide else 0x12348000
    fields = [(mips.HI, 0x3c020000), (mips.LO, 0x24420000)]
    if wide:
        fields += [(mips.HIGHER, 0x64420000), (mips.HIGHEST, 0x3c020000)]
    data = b"".join(w.to_bytes(4, order) for _, w in fields) + bytes(8)
    section = Section(".text", data, 6, 4, fragments=[Fragment(0x1000, bytearray(data))])
    section.relocations = [Relocation(i * 4, kind, symbol, 0) for i, (kind, _) in enumerate(fields)]
    for item in section.relocations:
        mips.apply(section, item, lambda s, a: base + a, target)
    words = [int.from_bytes(section.fragments[0].data[i:i+4], order) for i in range(0, len(fields)*4, 4)]
    assert words == ([0x3c028001, 0x24428000, 0x6442abce, 0x3c021235] if wide else [0x3c021235, 0x24428000])
    item = Relocation(len(fields) * 4, mips.ABS64 if wide else mips.ABS32, symbol, 0)
    mips.apply(section, item, lambda s, a: base, target)
    assert section.fragments[0].data[item.offset:item.offset+target.bits//8] == base.to_bytes(target.bits//8, order)
    for offset, kind in ((1, 5), (0, 4), (len(data)-1, 2), (0, 9), (0, 6)):
        with pytest.raises(ValueError):
            mips.validate(section, Relocation(offset, kind, symbol, 0), target)
    unaligned = Section(".text", b"!" + data, 6, 1)
    with pytest.raises(ValueError, match="word-aligned"):
        mips.validate(unaligned, Relocation(1, mips.HI, symbol, 0), target)
    with pytest.raises(ValueError, match="word-aligned"):
        mips.validate(Section(".data", data, 3, 4), Relocation(0, mips.HI, symbol, 0), target)
    if not wide:
        section.relocations = [Relocation(0, 5, symbol, 0)]
        with pytest.raises(ValueError, match="unpaired"):
            mips.implicit_addends(section, target)


def test_slot_reference_protects_function(firmware, tmp_path):
    name, elf, xml, _, records, _ = firmware
    image = Binary(elf)
    isa = create_isa(name)
    spare = records["spare"]
    slot = spare["start_address"] + spare["length"] - 4
    address = records["_start"]["start_address"] + 4
    image.write(address, (0x0c000000 | (slot >> 2)).to_bytes(4, isa.byteorder))
    elf.write_bytes(image.image_bytes())
    output, receipt = tmp_path / "out", tmp_path / "receipt"
    assert codezip.main([str(elf), str(xml), "-o", str(output), "-r", str(receipt)]) == 0
    assert all(r["address"] != spare["start_address"] for r in yaml.safe_load(receipt.read_text())["freed"])


@pytest.mark.parametrize("name", TARGETS)
@pytest.mark.parametrize("taken", [True, False])
def test_fp_branch_trampoline(name, taken, tmp_path):
    # Set FCC0 immediately before the call. The integer hook and its jump
    # to the trampoline must leave the FP operands and condition intact.
    program = _PROGRAM.replace("    jal transform", f"""
    li $4,3
    mtc1 $4,$f0
    cvt.d.w $f2,$f0
    add.d $f4,$f2,$f2
    c.eq.d $f2,{"$f2" if taken else "$f4"}
    jal transform""")
    start = program.index("begin transform")
    end = program.index("end transform")
    program = program[:start] + """begin transform
    bc1tl 1f
    add.d $f2,$f2,$f2
    add.d $f2,$f2,$f4
1:
    trunc.w.d $f0,$f2
    jr $ra
    mfc1 $2,$f0
""" + program[end:]
    _, elf, xml, _, _, _ = _firmware(tmp_path, name, program=program)
    expected = 8 if taken else 11
    assert run(name, elf) == expected
    source, output = tmp_path / "hook.re.c", tmp_path / "out"
    source.write_text("int @transform(int x) { return transform(x) + 7; }")
    assert main([str(elf), str(xml), str(source), "--cc", shlex.join(compiler(name)), "-o", str(output)]) == 0
    assert run(name, output) == expected + 7


@pytest.mark.parametrize("data,expected", [
    # B .+8 with useful work in the slot, then JR with a shift.
    ((0x10000001, 0x24820005, 0x03e00008, 0x00021040), 18),
    # BGEZ $zero,.+8 with a provably false TNE $4,$4, then JR and ADDIU.
    ((0x04010001, 0x00840036, 0x03e00008, 0x24820005), 10),
    # BNEL with equal registers skips even an unconditional trap or breakpoint.
    ((0x54000001, 0x00000034, 0x03e00008, 0x24820005), 10),
    ((0x54840001, 0x0000000d, 0x03e00008, 0x24820005), 10),
])
def test_original_with_slot(firmware, tmp_path, data, expected):
    name, elf, xml, _, records, _ = firmware
    image = Binary(elf)
    isa = create_isa(name)
    start = records["transform"]["start_address"]
    image.write(start, b"".join(w.to_bytes(4, isa.byteorder) for w in data))
    elf.write_bytes(image.image_bytes())
    assert run(name, elf) == expected
    source, output = tmp_path / "hook.re.c", tmp_path / "out"
    source.write_text("int @transform(int x) { return transform(x) + 7; }")
    assert main([str(elf), str(xml), str(source), "--cc", shlex.join(compiler(name)), "-o", str(output)]) == 0
    assert run(name, output) == expected + 7


@pytest.mark.parametrize("name", TARGETS)
def test_live_syscall_slot(name: str, tmp_path: Path) -> None:
    # Exit with transform's result from a live slot. Missing the slot would
    # instead execute the branch target and report the sentinel status 99.
    program = _PROGRAM.replace("    syscall", """    b 1f
    syscall
1:  li $4,99
    li $2,EXIT
    syscall""")
    _, elf, xml, _, records, _ = _firmware(tmp_path, name, program=program)
    assert run(name, elf) == 19
    hook, output = tmp_path / "hook.re.c", tmp_path / "out"
    hook.write_text("int @transform(int x) { return transform(x) + 7; }")
    assert main([str(elf), str(xml), str(hook), "--cc", shlex.join(compiler(name)), "-o", str(output)]) == 0
    start, size = records["_start"]["start_address"], records["_start"]["length"]
    assert Binary(output).read(start, size) == Binary(elf).read(start, size)
    assert run(name, output) == 26


@pytest.mark.parametrize("name", TARGETS)
@pytest.mark.parametrize("mode", ["annulled", "possible", "slot-entry"])
def test_annulled_slot_outline(name: str, mode: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The direct and indirect calls both contribute to the process exit status."""
    # Equal values at runtime keep BREAK inactive in all fixtures. Only a
    # same-register comparison proves that from the branch word alone.
    second = 5 if mode == "possible" else 4
    body = "addiu $2,$4,1\n" + "".join(f"    addiu $2,$2,{i}\n" for i in range(2, 9))
    program = _PROGRAM[:_PROGRAM.index("begin transform")]
    if mode == "slot-entry":
        program = program.replace("    jal transform", "    bne $0,$0,transform_slot\n    nop\n    jal transform")
    for symbol in ("transform", "indirect"):
        program += f"""begin {symbol}
    move $5,$4
    move $8,$ra
    {body}
    bnel $4,${second},.+8
{symbol}_slot:
    break
    move $ra,$8
    jr $ra
    nop
end {symbol}
"""
    program += _PROGRAM[_PROGRAM.index(".p2align 12"):]
    _, elf, xml, _, records, _ = _firmware(tmp_path, name, program=program)
    assert run(name, elf) == 75  # 3 + 2 * sum(1..8)
    output, receipt = tmp_path / "out", tmp_path / "receipt"
    assert codezip.main([str(elf), str(xml), "-o", str(output), "-r", str(receipt)]) == 0
    warnings = capsys.readouterr().err
    assert warnings.count("[-Winterior-control-flow]") == int(mode == "slot-entry")
    if mode == "slot-entry":
        assert f"to {records['transform']['start_address'] + 44:#x}" in warnings
    assert output.stat().st_size == elf.stat().st_size
    assert run(name, output) == 75
    before, after = Binary(elf), Binary(output)
    order = MIPS_TARGETS[name].byteorder
    calls = set()
    for symbol in ("transform", "indirect"):
        start, length = records[symbol]["start_address"], records[symbol]["length"]
        original = before.read(start, length)
        bundle = (0x54800001 | second << 16).to_bytes(4, order) + (13).to_bytes(4, order)
        assert length == 60 and original[40:48] == bundle
        if mode != "annulled":
            assert after.read(start, length) == original
            continue
        word = int.from_bytes(after.read(start + 8, 4), order)
        assert word >> 26 == 3 and after.read(start + 12, 4) == bytes(4)  # JAL and NOP
        target = ((start + 12) & ~0x0fffffff) | ((word & 0x03ffffff) << 2)
        calls.add(target)
        assert after.read(target, 32) == original[8:40]
        assert after.read(target + 32, 8) == (0x03e00008).to_bytes(4, order) + bytes(4)
        assert after.read(start + 16, 20) == original[40:]
    assert len(calls) == (1 if mode == "annulled" else 0)


@pytest.mark.parametrize("name", TARGETS)
def test_fccr_trampoline(name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # FCCR projects the eight condition bits of FCSR. The caller supplies
    # 3, the two control transfers must return 3, and indirect then adds 2.
    program = _PROGRAM.replace("addiu $2,$4,5\n    sll $2,$2,1", "ctc1 $4,$25\n    cfc1 $2,$25")
    program = program.replace("addiu $2,$2,1", "nop")
    # Only a write clearing all causes guarantees a safe replay. Even
    # a condition-only write rechecks a pre-existing unimplemented cause.
    safe = program.replace("ctc1 $4,$25", "ctc1 $zero,$26\n    nop\n    ctc1 $4,$25")
    _, elf, xml, _, _, _ = _firmware(tmp_path, name, program=safe)
    assert run(name, elf) == 5
    source, output, receipt = tmp_path / "hook.re.c", tmp_path / "out", tmp_path / "receipt"
    source.write_text("int @transform(int x) { return transform(x) + 7; }")
    args = [str(elf), str(xml), str(source), "--cc", shlex.join(compiler(name)), "-o", str(output), "-r", str(receipt)]
    assert main(args) == 0
    assert run(name, output) == 12
    saved = output.read_bytes(), receipt.read_bytes()
    _firmware(tmp_path, name, program=program)
    assert run(name, elf) == 5
    assert main(args) == 1
    assert "cannot move MIPS" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == saved


@pytest.mark.parametrize("offset", [0, 4])
@pytest.mark.parametrize("mode", ["direct", "movt", "cop1x"])
def test_self_read_in_entry(firmware, tmp_path, capsys, offset, mode):
    name, _, _, manifest, records, _ = firmware
    order = create_isa(name).byteorder
    source, output = tmp_path / "hook.re.c", tmp_path / "out"
    source.write_text("int @transform(int x) { return transform(x); }")
    entry = records["transform"]["start_address"]
    pos = entry - records["_start"]["start_address"]
    image = tmp_path / "image.bin"
    data = bytearray(image.read_bytes())
    low = (entry + offset) & 0xffff
    load = (0x8c420000 | low, 0x03e00008, 0)
    if mode == "movt":  # movt a0,v0,fcc0 / jr ra / lw v0,lo(a0)
        load = (0x00412001, 0x03e00008, 0x8c820000 | low)
    elif mode == "cop1x":  # ori a0,zero,lo / jr ra / lwxc1 f0,a0(v0)
        load = (0x34040000 | low, 0x03e00008, 0x4c440000)
    words = (0x3c020000 | (entry >> 16), *load)
    data[pos:pos+16] = b"".join(word.to_bytes(4, order) for word in words)
    image.write_bytes(data)
    assert main([str(manifest), str(source), "--cc", shlex.join(compiler(name)), "-o", str(output)]) == 1
    assert "entry window" in capsys.readouterr().err
    assert not output.exists()


def test_pic_original(firmware, tmp_path, capsys):
    name, _, _, manifest, records, _ = firmware
    source, output = tmp_path / "hook.re.c", tmp_path / "out"
    source.write_text("int @transform(int x) { return transform(x); }")
    pos = records["transform"]["start_address"] - records["_start"]["start_address"]
    image = tmp_path / "image.bin"
    data = bytearray(image.read_bytes())
    isa = create_isa(name)
    word = 0x0059e021 if isa.bits == 32 else 0x0039082d
    data[pos+4:pos+8] = word.to_bytes(4, isa.byteorder)
    image.write_bytes(data)
    assert main([str(manifest), str(source), "--cc", shlex.join(compiler(name)), "-o", str(output)]) == 1
    assert "$t9" in capsys.readouterr().err
    assert not output.exists()


def test_annulled_slot_address(firmware, tmp_path):
    name, elf, xml, _, records, _ = firmware
    image = Binary(elf)
    isa = create_isa(name)
    entry = records["_start"]["start_address"]
    target = records["spare"]["start_address"]
    high = 0x3c190000 | (target >> 16)
    words = [high, 0x50800004, high + 1, 0x27390000 | (target & 0xffff), 0x0320f809, 0, 0x03e00008, 0]
    image.write(entry, b"".join(w.to_bytes(4, isa.byteorder) for w in words))
    elf.write_bytes(image.image_bytes())
    tree = ET.parse(xml)
    tree.find("./FUNCTIONS/FUNCTION/ADDRESS_RANGE").set("END", f"{entry+31:x}")
    tree.write(xml)
    output, receipt = tmp_path / "out", tmp_path / "receipt"
    assert codezip.main([str(elf), str(xml), "-o", str(output), "-r", str(receipt)]) == 0
    assert all(r["address"] != target for r in yaml.safe_load(receipt.read_text())["freed"])
    assert (entry+12, target) in isa.iter_address_references(image, entry, entry+32, {target})


def test_n64_truncated_high_pair():
    from recompiler import mips

    section = Section(".text", bytes.fromhex("3c02000064420000"), 6, 4,
                      fragments=[Fragment(0x1000, bytearray(8))])
    symbol = Symbol("data", "SHN_UNDEF", 0)
    section.relocations = [Relocation(0, mips.HI, symbol, 0), Relocation(4, mips.LO, symbol, 0)]
    with pytest.raises(ValueError, match="N64"):
        mips.apply(section, section.relocations[0], lambda s, a: 0x100001234, MIPS_TARGETS["mips64"])


def test_implicit_high_carry():
    from recompiler import mips

    target = MIPS_TARGETS["mips32"]
    symbol = Symbol("data", "SHN_UNDEF", 0)
    section = Section(".text", bytes.fromhex("3c0100013c02000224218000"), 6, 4)
    section.relocations = [Relocation(i*4, kind, symbol, 0) for i, kind in enumerate((5, 5, 6))]
    mips.implicit_addends(section, target)
    assert [r.addend for r in section.relocations] == [0x8000, 0x18000, -0x8000]
    section.fragments.append(Fragment(0x1000, bytearray(section.data)))
    for item in section.relocations:
        mips.apply(section, item, lambda s, a: 0x18000 + a, target)
    assert section.fragments[0].data.hex() == "3c0100023c02000324210000"


def test_relocation_reach():
    from recompiler import mips

    target = MIPS_TARGETS["mips32"]
    symbol = Symbol("data", "SHN_UNDEF", 0)
    section = Section(".text", bytes.fromhex("0c00000000000000"), 6, 4)
    section.fragments.append(Fragment(0x1000, bytearray(section.data)))
    for value in (0x10000000, 1, -4, 1 << 32):
        with pytest.raises(ValueError):
            mips.apply(section, Relocation(0, 4, symbol, 0), lambda s, a: value, target)
    for value in (-1, 1 << 32):
        with pytest.raises(ValueError, match="address space"):
            mips.apply(section, Relocation(0, 2, symbol, 0), lambda s, a: value, target)


def test_hook_data_fixups(firmware, tmp_path):
    name, elf, xml, _, _, _ = firmware
    source, output = tmp_path / "data.re.c", tmp_path / "out"
    source.write_text("""
        volatile int values[] = {42, 7};
        volatile int *volatile delta = &values[1];
        int @transform(int x) { return transform(x) + *delta; }
    """)
    assert main([str(elf), str(xml), str(source), "--cc", shlex.join(compiler(name)), "-o", str(output)]) == 0
    assert run(name, output) == 26


@pytest.mark.parametrize("name", TARGETS)
def test_address_scan_data_segment(name, tmp_path):
    # The same words can occur in large constant tables. Absolute pointers
    # there must remain visible even though the tables do not execute.
    elf = build(tmp_path, name, """
.global _start
_start:
    lui $2,0x40
    addiu $2,$2,32
    jr $ra
    nop
.section .rodata
table:
    .word 0x3c020040,0x24420020,0x00400020
""", "table.elf", "-Wl,-e,_start")
    image = Binary(elf)
    with elf.open("rb") as stream:
        linked = ELFFile(stream)
        code = linked.get_section_by_name(".text")["sh_addr"]
        table = linked.get_section_by_name(".rodata")["sh_addr"]
    isa = create_isa(name)
    targets = {0x400020}
    assert list(isa.iter_address_references(image, code, code + 8, targets)) == [(code + 4, 0x400020)]
    assert not list(isa.iter_address_references(image, table, table + 12, targets))
    assert (table + 8, 0x400020) in isa.iter_pointer_references(image, table, table + 12, targets)


def test_pcre2_decodes_coprocessor_function(firmware, tmp_path, monkeypatch, capsys):
    import sys
    from test.e2e import codezip_cross

    name, elf, xml, _, records, _ = firmware
    spare = records["spare"]
    start, size = spare["start_address"], spare["length"]
    image = Binary(elf)
    image.write(start, (0x44020000).to_bytes(4, create_isa(name).byteorder))
    elf.write_bytes(image.image_bytes())
    output, receipt = tmp_path / "out", tmp_path / "receipt"
    monkeypatch.setattr(sys, "argv", ["codezip_cross", str(elf), str(xml), "-o", str(output), "-r", str(receipt)])
    assert codezip_cross.main() == 0
    assert Binary(output).read(start, size) == bytes([255]) * size
    assert [r["address"] for r in yaml.safe_load(receipt.read_text())["freed"]] == [start]
    saved = output.read_bytes(), receipt.read_bytes()

    # A reserved low bit in the same MFC1 must reach the decoder, too.
    image.write(start, (0x44020001).to_bytes(4, create_isa(name).byteorder))
    elf.write_bytes(image.image_bytes())
    assert codezip_cross.main() == 1
    assert "0x44020001" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == saved


def test_musl_address_recovery(firmware, monkeypatch):
    name, elf, _, _, records, _ = firmware
    isa = create_isa(name)
    image = Binary(elf)
    gp = image.symbol_address("_gp")
    monkeypatch.setattr(image, "symbol_address", lambda name: None)
    assert gp is not None and gp == image.mips_gp
    width = isa.pointer_size
    start = records["spare"]["start_address"]
    target = records["transform"]["start_address"]
    ra = start + 8
    literals = (ra - gp, target - gp, -gp)
    jump = 0x04110004 if width == 4 else 0x04110007
    image.write(start, jump.to_bytes(4, isa.byteorder) + bytes(4) + b"".join(
        (v & isa.mask).to_bytes(width, isa.byteorder) for v in literals
    ))
    end = ra + 3 * width
    assert (ra + width, target) in isa.iter_address_references(image, start, end, {target})
    assert (ra + width * 2, 0) in isa.iter_address_references(image, start, end, {0})

    # A local GOT page address with a negative low half, as in musl vsnprintf.
    with elf.open("rb") as stream:
        section = ELFFile(stream).get_section_by_name(".got")
        slot = section["sh_addr"]
    assert -32768 <= slot - gp < 0
    image.write(start, (0x93800000 | ((slot + 1 - gp) & 0xffff)).to_bytes(4, isa.byteorder))  # lbu zero,off(gp)
    assert (start, slot, True) in isa.iter_data_references(image, start, start + 4, {slot})
    image.write(slot, (target + 32768).to_bytes(width, isa.byteorder))
    load = (0x8f820000 if width == 4 else 0xdf820000) | ((slot - gp) & 0xffff)
    add = 0x24428000 if width == 4 else 0x64428000
    for prefix in (0, 0x03e00008):
        image.write(start, b"".join(w.to_bytes(4, isa.byteorder) for w in (prefix, load, add)))
        assert (start + 8, target) in isa.iter_address_references(image, start, start + 12, {target})


@pytest.mark.parametrize("delta", [-4, 0])
def test_got_page_reference_protects_function(firmware, tmp_path, delta):
    name, elf, xml, _, records, _ = firmware
    isa = create_isa(name)
    image = Binary(elf)
    start = records["_start"]["start_address"]
    spare = records["spare"]["start_address"]
    with elf.open("rb") as stream:
        slot = ELFFile(stream).get_section_by_name(".got")["sh_addr"]
    image.write(slot, (spare + delta + 32768).to_bytes(isa.pointer_size, isa.byteorder))
    load = (0x8f820000 if isa.bits == 32 else 0xdf820000) | ((slot - image.mips_gp) & 0xffff)
    add = 0x24428000 if isa.bits == 32 else 0x64428000
    image.write(start, b"".join(w.to_bytes(4, isa.byteorder) for w in (load, add)))
    elf.write_bytes(image.image_bytes())
    output, receipt = tmp_path / "out", tmp_path / "receipt"
    assert codezip.main([str(elf), str(xml), "-o", str(output), "-r", str(receipt)]) == 0
    freed = yaml.safe_load(receipt.read_text())["freed"]
    assert any(r["address"] == spare for r in freed) == (delta == -4)
    assert Binary(output).read(spare, 4) == (b"\xff" * 4 if delta else image.read(spare, 4))


def test_missing_gp_record(firmware, monkeypatch):
    name, elf, *_ = firmware
    image = Binary(elf)
    expected = image.symbol_address("_gp")
    assert expected is not None
    data = bytearray(elf.read_bytes())
    with elf.open("rb") as stream:
        linked = ELFFile(stream)
        if "32" in name:
            # A missing reginfo section leaves only the linker symbol.
            data = data.replace(b".reginfo\0", b".unknown\0")
        else:
            # An incomplete option must not read into the next record.
            options = linked.get_section_by_name(".MIPS.options")
            data[options["sh_offset"] + 1] = 0
    elf.write_bytes(data)
    assert Binary(elf).mips_gp == expected
    stripped = Binary(elf)
    monkeypatch.setattr(stripped, "symbol_address", lambda name: None)
    assert stripped.mips_gp is None


@pytest.mark.parametrize("name", TARGETS)
def test_extended_user_code(name: str, tmp_path: Path) -> None:
    # The possible TEQI trap must follow the two relocated entry instructions.
    body = """
    pref 0,0($sp)
    teqi $2,0
"""
    if "64" in name:
        body += """
    daddiu $sp,$sp,-16
    sd $2,0($sp)
    li $5,3
    luxc1 $f0,$5($sp)
    dmtc1 $zero,$f2
    suxc1 $f2,$5($sp)
    ld $2,0($sp)
    dmfc1 $5,$f0
    daddu $2,$2,$5
    daddiu $sp,$sp,16
"""
    program = _PROGRAM.replace("    sll $2,$2,1\n", "    sll $2,$2,1\n" + body)
    _, elf, xml, _, _, _ = _firmware(tmp_path, name, program=program)
    assert run(name, elf) == 19
    source, output = tmp_path / "test.re.c", tmp_path / "out"
    source.write_text("int @transform(int value) { return transform(value) + 7; }")
    assert main([str(elf), str(xml), str(source), "--cc", shlex.join(compiler(name)), "-o", str(output)]) == 0
    assert run(name, output) == 26


@pytest.mark.parametrize("name", TARGETS)
@pytest.mark.parametrize("byte", [True, False], ids=["byte", "entry-words"])
def test_code_as_data(tmp_path: Path, name: str, byte: bool, capsys: pytest.CaptureFixture[str]) -> None:
    reads = ("lbu $4,%lo(transform+1)($8)" if byte else
             "lw $4,%lo(transform)($8)\n    lw $5,%lo(indirect)($8)\n    xor $4,$4,$5")
    body = "    addiu $2,$2,1\n" * 8 + "    jr $ra\n    nop\n"
    program = _PROGRAM.split("begin _start")[0] + f"""begin _start
    lui $8,%hi(transform)
    {reads}
    li $2,EXIT
    syscall
    b .
    nop
end _start
.p2align 5
begin transform
{body}end transform
.p2align 5
begin indirect
{body}end indirect
begin spare
    jr $ra
    nop
end spare
"""
    _, elf, xml, _, records, _ = _firmware(tmp_path, name, program=program)
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    assert codezip.main([str(elf), str(xml), "-o", str(out), "-r", str(receipt)]) == 0
    assert run(name, elf) == run(name, out) == (66 if byte and not name.endswith("le") else 0)
    freed = {r["address"] for r in yaml.safe_load(receipt.read_text())["freed"]}
    assert records["spare"]["start_address"] in freed
    for symbol in ("transform", "indirect"):
        start = records[symbol]["start_address"]
        if byte and symbol == "indirect":
            assert start in freed
        else:
            assert Binary(elf).read(start, 40) == Binary(out).read(start, 40)
    source = tmp_path / "hook.re.c"
    source.write_text("int @@transform(int x) { return x + 1; }")
    saved = out.read_bytes(), receipt.read_bytes()
    assert main([str(elf), str(xml), str(source), "--cc", shlex.join(compiler(name)),
                 "-o", str(out), "-r", str(receipt)]) == 1
    assert "memory access" in capsys.readouterr().err
    assert (out.read_bytes(), receipt.read_bytes()) == saved


def _split_profile(elf: Path, xml: Path, diagnostic: str | None) -> None:
    functions = parse_re_file(str(xml)).functions
    entry = next(f for f in functions if f.name == "transform")
    start = entry.start_address
    split = SplitFunction(entry, ((start, start + 4), (start + 8, start + 16)))
    exports = read_exports(elf, xml, [f for f in functions if f is not entry], split_functions=(split,))
    error = exports.split_import_error(start)
    if diagnostic is None:
        assert error is None
    else:
        assert error and diagnostic in error


def test_release_flags(firmware, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    name, elf, xml, _, records, offset = firmware
    isa = create_isa(name)
    with elf.open("rb") as stream:
        abi = ELFFile(stream).get_section_by_name(".MIPS.abiflags")["sh_offset"]
    raw = bytearray(elf.read_bytes())
    at = offset + records["transform"]["start_address"] - records["_start"]["start_address"]
    raw[at:at + 4] = (0x7c821040).to_bytes(4, isa.byteorder)  # EXT
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    args = [str(elf), str(xml), "-o", str(out), "-r", str(receipt)]
    elf.write_bytes(raw)
    _split_profile(elf, xml, None)
    assert codezip.main(args) == 0
    saved = out.read_bytes(), receipt.read_bytes()
    pos = 36 if isa.bits == 32 else 48
    flags = int.from_bytes(raw[pos:pos + 4], isa.byteorder)
    raw[pos:pos + 4] = (flags - (2 << 28)).to_bytes(4, isa.byteorder)
    raw[abi + 3] = 1
    elf.write_bytes(raw)
    assert codezip.main(args) == 1
    _split_profile(elf, xml, "Release 1")
    assert "Release 1" in capsys.readouterr().err
    assert (out.read_bytes(), receipt.read_bytes()) == saved


@pytest.mark.parametrize("name", ["mips32", "mips32le"])
def test_o32_fp_flags(name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _, elf, xml, _, records, offset = _firmware(tmp_path, name)
    with elf.open("rb") as stream:
        abi = ELFFile(stream).get_section_by_name(".MIPS.abiflags")["sh_offset"]
    raw = bytearray(elf.read_bytes())
    at = offset + records["transform"]["start_address"] - records["_start"]["start_address"]
    raw[at:at + 4] = (0x44621800).to_bytes(4, create_isa(name).byteorder)  # MFHC1 v0,f3
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    args = [str(elf), str(xml), "-o", str(out), "-r", str(receipt)]
    raw[abi + 7] = 5  # FPXX
    elf.write_bytes(raw)
    assert read_exports(elf, xml, parse_re_file(str(xml)).functions).target.mips_fr is None
    _split_profile(elf, xml, None)
    assert codezip.main(args) == 0
    saved = out.read_bytes(), receipt.read_bytes()
    raw[abi + 7] = 1  # FP32
    elf.write_bytes(raw)
    assert read_exports(elf, xml, parse_re_file(str(xml)).functions).target.mips_fr == 0
    assert codezip.main(args) == 1
    _split_profile(elf, xml, "odd MIPS O32 double")
    assert "odd MIPS O32 double" in capsys.readouterr().err
    assert (out.read_bytes(), receipt.read_bytes()) == saved


@pytest.mark.parametrize("name", TARGETS)
def test_local_code_read(name: str, tmp_path: Path) -> None:
    # Only the image-wide scan knows the GP value. Looking at the
    # instructions of one function in isolation cannot recover it.
    program = _PROGRAM.split("begin transform")[0]
    program = program.replace("    jal transform", "    la $gp,transform-256\n    jal transform")
    body = "\n".join(f"    addiu $2,$2,{n}" for n in range(1, 9))
    for i, symbol in enumerate(("transform", "indirect", "spare")):
        program += f"""begin {symbol}
    lbu $2,{256 + i * 52 + 17}($gp)
    move $8,$ra
{body}
    move $ra,$8
    jr $ra
    nop
end {symbol}
"""
    _, elf, xml, _, records, _ = _firmware(tmp_path, name, program=program)
    isa = create_isa(name)
    raw = bytearray(elf.read_bytes())
    gp = records["transform"]["start_address"] - 256
    with elf.open("rb") as stream:
        linked = ELFFile(stream)
        if isa.bits == 32:
            offset = linked.get_section_by_name(".reginfo")["sh_offset"] + 20
        else:
            offset = linked.get_section_by_name(".MIPS.options")["sh_offset"] + 32
    raw[offset:offset + isa.pointer_size] = gp.to_bytes(isa.pointer_size, isa.byteorder)
    elf.write_bytes(raw)
    assert gp == Binary(elf).mips_gp
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    assert codezip.main([str(elf), str(xml), "-o", str(out), "-r", str(receipt)]) == 0
    assert run(name, elf) == run(name, out) == (36 if name.endswith("le") else 102)
    for symbol in ("transform", "indirect"):
        start = records[symbol]["start_address"]
        assert Binary(elf).read(start, 52) == Binary(out).read(start, 52)
    assert records["spare"]["start_address"] in {r["address"] for r in yaml.safe_load(receipt.read_text())["freed"]}


@pytest.mark.parametrize("name", TARGETS)
def test_unlisted_mips_replacement(name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source, output, receipt = (tmp_path / part for part in ("hook.re.c", "out", "receipt"))
    source.write_text("int @@transform(int x) { return x + 1; }")
    for offset in (16, 15):
        program = _PROGRAM.replace("    jal transform", f"""    lui $8,%hi(transform+{offset})
    lbu $9,%lo(transform+{offset})($8)
    jal transform""")
        _, elf, xml, _, _, _ = _firmware(tmp_path, name, program=program)
        doc = ET.parse(xml)
        functions = doc.find("FUNCTIONS")
        functions.remove(functions.find("FUNCTION[@NAME='_start']"))
        doc.write(xml)
        status = main([str(elf), str(xml), str(source), "--cc", shlex.join(compiler(name)),
                       "-o", str(output), "-r", str(receipt)])
        if offset == 16:
            assert status == 0
            saved = output.read_bytes(), receipt.read_bytes()
        else:
            assert status == 1
            error = capsys.readouterr().err
            assert "reference into replacement body" in error and "memory access" in error
            assert (output.read_bytes(), receipt.read_bytes()) == saved
