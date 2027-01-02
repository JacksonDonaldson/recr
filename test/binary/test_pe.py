"""Exercise PE mapping and loader metadata without requiring a cross compiler."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from struct import pack, pack_into, unpack_from
import subprocess

import pytest
import unicorn
from unicorn.x86_const import UC_X86_REG_EAX, UC_X86_REG_RIP, UC_X86_REG_RSP
import yaml

import codezip
from binary.binary import Binary
from binary.pe import PE
from ir import Address, Function, Instruction, InstructionType, Reference
from parsers.base import ParseResult
from recr import HookError, _hook, _trampoline_at, main
from recompiler import coff
from recompiler.exports import read_exports
from recompiler.growth import Growth
from recompiler.pe import import_tail_jump
from uplifter import Uplifter


BASE = 0x140000000
OPTIONAL = 0x98
DIRECTORIES = OPTIONAL + 112
SECTIONS = OPTIONAL + 240


@pytest.fixture
def pe_bytes() -> bytearray:
    data = bytearray(0xA09)
    data[:2] = b"MZ"
    pack_into("<I", data, 0x3C, 0x80)
    data[0x80:0x84] = b"PE\0\0"
    pack_into("<HHIIIHH", data, 0x84, 0x8664, 3, 0, 0, 0, 240, 0x22)
    pack_into("<H", data, OPTIONAL, 0x20B)
    pack_into("<I", data, OPTIONAL + 16, 0x1000)
    pack_into("<Q", data, OPTIONAL + 24, BASE)
    pack_into("<II", data, OPTIONAL + 32, 0x1000, 0x200)
    pack_into("<II", data, OPTIONAL + 56, 0x4000, 0x200)
    pack_into("<HH", data, OPTIONAL + 68, 3, 0x40)
    pack_into("<I", data, OPTIONAL + 108, 16)
    for index, (name, size, rva, offset, flags) in enumerate((
        (b".text", 0x180, 0x1000, 0x200, 0x60000020),
        (b".rdata", 0x200, 0x2000, 0x400, 0x40000040),
        (b".data", 0x300, 0x3000, 0x800, 0xC0000040),
    )):
        pack_into("<8sIIIIIIHHI", data, SECTIONS + 40 * index,
                  name, size, rva, 0x200, offset, 0, 0, 0, 0, flags)
    for rva in range(0x1000, 0x1080, 0x10):
        offset = 0x200 + rva - 0x1000
        data[offset:offset + 6] = b"\x90" * 5 + b"\xc3"
    data[0x800:0xA00] = b"A" * 0x200
    data[0xA00:] = b"overlay!!"
    # The loader knows about the entry, runtime function, exported function,
    # a rebased data pointer, and a TLS callback independently of xrefs.
    pack_into("<II", data, DIRECTORIES, 0x2000, 0x40)
    pack_into("<IIIII", data, 0x400 + 20, 1, 0, 0x2030, 0, 0)
    pack_into("<I", data, 0x430, 0x1020)
    pack_into("<II", data, DIRECTORIES + 3 * 8, 0x2040, 12)
    pack_into("<III", data, 0x440, 0x1010, 0x1016, 0x2050)
    data[0x450] = 1
    pack_into("<II", data, DIRECTORIES + 5 * 8, 0x2060, 12)
    pack_into("<IIHH", data, 0x460, 0x3000, 12, 0xA008, 0)
    pack_into("<Q", data, 0x808, BASE + 0x1031)
    pack_into("<II", data, DIRECTORIES + 9 * 8, 0x2080, 40)
    pack_into("<QQQQII", data, 0x480, 0, 0, 0, BASE + 0x20B0, 0, 0)
    pack_into("<QQ", data, 0x4B0, BASE + 0x1040, 0)
    return data


def write_image(tmp_path: Path, data: bytearray) -> Path:
    original = tmp_path / "input.exe"
    original.write_bytes(data)
    return original


@pytest.mark.parametrize("import_slot", [True, False], ids=["iat", "ordinary-data"])
def test_recr_only_relocates_pe_tail_jumps_through_import_slots(tmp_path, pe_bytes, import_slot):
    pack_into("<II", pe_bytes, DIRECTORIES + 8, 0x20C0, 40)
    pack_into("<IIIII", pe_bytes, 0x4C0, 0x2100, 0, 0, 0x20F0, 0x2110)
    pe_bytes[0x4F0:0x4FB] = b"sample.dll\0"
    pack_into("<Q", pe_bytes, 0x500, 0x2120)
    pack_into("<Q", pe_bytes, 0x510, 0x2120)
    pe_bytes[0x522:0x529] = b"target\0"
    entry, slot = BASE + 0x1070, BASE + (0x2110 if import_slot else 0x2130)
    pe_bytes[0x270:0x276] = b"\xff\x25" + (slot - entry - 6).to_bytes(4, "little", signed=True)
    binary = write_image(tmp_path, pe_bytes)
    image = PE(binary)
    xml = tmp_path / "functions.xml"
    xml.write_text(f"""
        <PROGRAM><FUNCTIONS>
          <FUNCTION NAME="target" ENTRY_POINT="{entry:x}">
            <ADDRESS_RANGE START="{entry:x}" END="{entry + 5:x}"/>
            <TYPEINFO_CMT>int target(void)</TYPEINFO_CMT>
          </FUNCTION>
        </FUNCTIONS></PROGRAM>
    """)
    function = Function("target", -1, entry, 6)
    exports = read_exports(binary, xml, [function], pe=image)
    uplifter = Uplifter("x86_64", image)
    if not import_slot:
        with pytest.raises(HookError, match="unresolved local control flow"):
            _hook("target", function, image, uplifter, exports, [], force=False)
        with pytest.raises(HookError, match="cannot move Windows control flow"):
            _hook("target", function, image, uplifter, exports, [], force=True)
        return

    hook = _hook("target", function, image, uplifter, exports, [], force=False)
    assert not hook.unwind
    address = BASE + 0x1100
    trampoline = _trampoline_at(hook, address, uplifter.isa, exports.target)
    assert trampoline.data[:2] == b"\xff\x25"
    assert address + 6 + int.from_bytes(trampoline.data[2:6], "little", signed=True) == slot


def test_inspect_preferred_addresses(tmp_path: Path, pe_bytes: bytearray, capsys) -> None:
    binary = write_image(tmp_path, pe_bytes)
    xml = tmp_path / "program.xml"
    xml.write_text("""<PROGRAM IMAGE_BASE="100000">
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default:windows" />
      <FUNCTIONS>
        <FUNCTION NAME="first" ENTRY_POINT="101050">
          <ADDRESS_RANGE START="101050" END="101055" />
        </FUNCTION>
        <FUNCTION NAME="second" ENTRY_POINT="101030">
          <ADDRESS_RANGE START="101030" END="101035" />
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    assert main(["--inspect", str(binary), str(xml), hex(BASE + 0x1050), "second", hex(BASE + 0x1051), "--json"]) == 0
    first, second, interior = json.loads(capsys.readouterr().out)["entries"]
    assert first["ghidra_address"] == 0x101050 and first["address"] == BASE + 0x1050
    assert first["hook"] == "@"
    assert second["forced_error"]["reason"] == "entry-reference" and second["hook"] is None
    assert interior["address"] == BASE + 0x1051 and interior["ghidra_address"] == 0x101051
    assert interior["owner"] == "first" and interior["instruction_boundary"] is True
    assert interior["hook"] is None
    assert binary.read_bytes() == pe_bytes


def test_recr_pe_rva_into_hook_window(tmp_path: Path, pe_bytes: bytearray, capsys) -> None:
    binary = write_image(tmp_path, pe_bytes)
    xml = tmp_path / "program.xml"
    xml.write_text("""<PROGRAM IMAGE_BASE="100000">
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default:windows" />
      <FUNCTIONS>
        <FUNCTION NAME="target" ENTRY_POINT="101050">
          <ADDRESS_RANGE START="101050" END="101055" />
          <TYPEINFO_CMT>int target(void)</TYPEINFO_CMT>
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    for rva in (0x1050, 0x1051):
        pack_into("<I", pe_bytes, 0x513, rva)
        binary.write_bytes(pe_bytes)
        assert main(["--inspect", str(binary), str(xml), "target", "--json"]) == 0
        entry, = json.loads(capsys.readouterr().out)["entries"]
        if rva == 0x1050:
            assert entry["hook"] == "@"
        else:
            assert entry["hook"] == "@@"
            assert entry["normal_error"]["reason"] == "possible-entry-pointer"

    source = tmp_path / "hook.re.c"
    source.write_text("int @target(void) { return 7; }")
    output, receipt = tmp_path / "out.exe", tmp_path / "receipt.yaml"
    output.write_bytes(b"old binary")
    receipt.write_bytes(b"old receipt")
    # Only preprocessing runs before the entry check.
    assert main([str(binary), str(xml), str(source), "--cc", "gcc", "-o", str(output), "-r", str(receipt)]) == 1
    assert "possible pointer from 0x140002113 into its entry window at 0x140001051" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == (b"old binary", b"old receipt")


def test_pe_rebase_noreturn(tmp_path: Path, pe_bytes: bytearray) -> None:
    image = PE(write_image(tmp_path, pe_bytes))
    parsed = ParseResult("x86_64", image_base=0x100000, noreturn_entries=frozenset({0x101020}))
    parsed.skipped_ranges.append((0x101030, 0x101034, "bad"))
    parsed.overlay_ranges.append((0x101050, 0x101051, "bank"))
    normalized = image.normalize_export(parsed)
    assert normalized.noreturn_entries == {BASE + 0x1020}
    assert normalized.skipped_ranges == [(BASE + 0x1030, BASE + 0x1034, "bad")]
    assert normalized.overlay_ranges == [(BASE + 0x1050, BASE + 0x1051, "bank")]


def test_pe_mapping_read_write_and_overlay(tmp_path: Path, pe_bytes: bytearray) -> None:
    original = write_image(tmp_path, pe_bytes)
    image = Binary.open(original)
    assert isinstance(image, PE)
    assert image.position_independent
    assert image.mapped_segments() == [
        (BASE, 0, 0x200, 0x200),
        (BASE + 0x1000, 0x200, 0x180, 0x180),
        (BASE + 0x2000, 0x400, 0x200, 0x200),
        (BASE + 0x3000, 0x800, 0x200, 0x300),
    ]
    assert image.executable_file_ranges() == [(BASE + 0x1000, BASE + 0x1180)]
    assert image.read(BASE + 0x31fe, 4) == b"AA\0\0"
    assert image.virtual_to_file(BASE + 0x31ff) == 0x9ff
    with pytest.raises(ValueError, match="not file-backed"):
        image.virtual_to_file(BASE + 0x3200)
    with pytest.raises(ValueError, match="not mapped"):
        image.read(BASE + 0x1180, 1)
    with pytest.raises(ValueError, match="section boundary"):
        image.write(BASE + 0x117f, b"AB")
    image.write(BASE + 0x31fe, b"BC")
    assert image.image_revision() == 1
    assert image.read(BASE + 0x31fe, 4) == b"BC\0\0"
    output = tmp_path / "patched.exe"
    image.write_to_disk(output)
    assert output.read_bytes()[0x9fe:] == b"BCoverlay!!"
    assert original.read_bytes() == pe_bytes


def test_pe_rva_readings(tmp_path: Path, pe_bytes: bytearray, x86_64_isa) -> None:
    # Fixed-base image with an unsigned RVA and no loader directories.
    base, rva = 0x400000, 0x80001050
    pack_into("<I", pe_bytes, OPTIONAL + 16, 0x80001000)
    pack_into("<Q", pe_bytes, OPTIONAL + 24, base)
    pack_into("<I", pe_bytes, OPTIONAL + 56, 0x80002000)
    pack_into("<H", pe_bytes, OPTIONAL + 70, 0)
    pack_into("<I", pe_bytes, OPTIONAL + 108, 0)
    pack_into("<I", pe_bytes, SECTIONS + 12, 0x80001000)
    pack_into("<II", pe_bytes, 0x5f8, rva, rva)
    image = PE(write_image(tmp_path, pe_bytes))
    assert not image.position_independent
    readings = {Address.absolute(rva), Address.absolute(base + rva), Address.absolute(0xFFFFFFFF80001050)}
    assert x86_64_isa.try_interpret_as_pointer(image, base + 0x21f8) == readings | {
        Address.absolute((rva << 32) | rva),
    }
    assert x86_64_isa.try_interpret_as_pointer(image, base + 0x21fc) == readings
    assert not x86_64_isa.try_interpret_as_pointer(image, base + 0x21fd)
    for value, expected in (
        (0, {0}),
        (image.image_size - 1, {0x80001FFF, base + 0x80001FFF, 0xFFFFFFFF80001FFF}),
        (image.image_size, {0x80002000, 0xFFFFFFFF80002000}),
    ):
        image.write(base + 0x21fc, value.to_bytes(4, "little"))
        assert x86_64_isa.try_interpret_as_pointer(image, base + 0x21fc) == {Address.absolute(v) for v in expected}


@pytest.mark.parametrize(("offset", "fmt", "value", "message"), [
    (0x3c, "<I", 0x10000, "PE signature"),
    (0x84, "<H", 0x14c, "only AMD64"),
    (OPTIONAL + 108, "<I", 17, "data directories"),
    (SECTIONS + 40 + 12, "<I", 0x1100, "virtual mappings overlap"),
    (SECTIONS + 40 + 20, "<I", 0x200, "file-backed sections overlap"),
    (SECTIONS + 40 + 20, "<I", 0x1000, "invalid raw section"),
])
def test_pe_rejects_invalid_headers(tmp_path, pe_bytes, offset, fmt, value, message) -> None:
    pack_into(fmt, pe_bytes, offset, value)
    with pytest.raises(ValueError, match=message):
        Binary(write_image(tmp_path, pe_bytes))


def test_pe_short_dos_header(tmp_path) -> None:
    with pytest.raises(ValueError, match="missing DOS header"):
        Binary(write_image(tmp_path, b"MZ"))


def test_codezip_protects_windows_loader_entries(tmp_path: Path, pe_bytes: bytearray) -> None:
    # LEA at RVA 0x1100 materializes a pointer into one uncalled function.
    pe_bytes[0x300:0x307] = bytes.fromhex("48 8d 05") + (0x1051 - 0x1107).to_bytes(4, "little", signed=True)
    # This absolute interior pointer has no loader relocation metadata.
    pack_into("<Q", pe_bytes, 0x810, BASE + 0x1061)
    original = write_image(tmp_path, pe_bytes)
    image = PE(original)
    assert image.runtime_functions == ((0x1010, 0x1016, 0x2050),)
    assert image.base_relocations == {0x3008: 10}
    assert image.loader_metadata.targets == {BASE + rva for rva in (0x1000, 0x1020, 0x1031, 0x1040)}
    bias = 0x20000000
    functions = [Function(name=f"f{rva:x}", file_offset=-1, start_address=BASE + bias + rva, length=6)
                 for rva in range(0x1000, 0x1080, 0x10)]
    parsed = ParseResult("x86_64", functions, image_base=BASE + bias)
    output = tmp_path / "compacted.exe"
    args = codezip.build_arg_parser().parse_args([str(original), "unused.xml", "-o", str(output)])
    assert codezip.run_pipeline(args, parsed=parsed, binary=image) == 0
    expected = bytearray(pe_bytes)
    expected[0x270:0x276] = b"\xff" * 6
    assert output.read_bytes() == expected


def _run_pe_entry(path: Path) -> int:
    image = PE(path)
    cpu = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64)
    cpu.mem_map(BASE, image.image_size)
    for address, size in image.mapped_ranges():
        cpu.mem_write(address, image.read(address, size))
    stack = BASE + image.image_size - 8
    cpu.mem_write(stack, BASE.to_bytes(8, "little"))
    cpu.reg_write(UC_X86_REG_RSP, stack)
    cpu.emu_start(BASE + image.entry_rva, BASE, count=10)
    assert cpu.reg_read(UC_X86_REG_RIP) == BASE
    return cpu.reg_read(UC_X86_REG_EAX)


@pytest.mark.parametrize("delta", [0, 1], ids=["entry", "interior"])
@pytest.mark.parametrize("slot,offset", [(0x3011, 0x811), (0x21fc, 0x5fc)], ids=["unaligned", "last-word"])
def test_codezip_preserves_pe_rva_target(
    tmp_path: Path, pe_bytes: bytearray, delta: int, slot: int, offset: int,
) -> None:
    # The caller is absent from the export. Load the DWORD, add __ImageBase and jump.
    pack_into("<I", pe_bytes, OPTIONAL + 16, 0x1100)
    pe_bytes[0x300:0x312] = (
        b"\x48\x8d\x0d" + (-0x1107).to_bytes(4, "little", signed=True)
        + b"\x8b\x05" + (slot - 0x110d).to_bytes(4, "little")
        + b"\x48\x01\xc8\xff\xe0"
    )
    target = 0x1050 + delta
    pack_into("<I", pe_bytes, offset, target)
    pe_bytes[0x250 + delta:0x256 + delta] = bytes.fromhex("b8 2a 00 00 00 c3")
    original = write_image(tmp_path, pe_bytes)
    export = tmp_path / "input.yaml"
    export.write_text(yaml.safe_dump({"isa": "x86_64", "functions": {
        "live": dict(start_address=BASE + 0x1050, length=6 + delta, file_offset=-1),
        "dead": dict(start_address=BASE + 0x1070, length=6, file_offset=-1),
    }}))
    output, receipt = tmp_path / "output.exe", tmp_path / "receipt.yaml"
    assert _run_pe_entry(original) == 42
    assert codezip.main([str(original), str(export), "-o", str(output), "-r", str(receipt)]) == 0
    assert _run_pe_entry(output) == 42
    expected = bytearray(pe_bytes)
    expected[0x270:0x276] = b"\xff" * 6
    assert output.read_bytes() == expected
    assert yaml.safe_load(receipt.read_text()) == {
        "freed": [{"address": BASE + 0x1070, "length": 6, "permissions": "rx"}],
    }

    image = PE(original)
    assert not image.loader_metadata.protects(BASE + 0x1050, BASE + 0x1057)
    lifter = Uplifter("x86_64", image)
    live = Function("live", -1, BASE + 0x1050, 6 + delta)
    lifter.uplift_function(live)
    lifter.build_xrefs(include_interior=True, include_interior_pointers=True)
    assert live.incoming_references == [Reference(Address.absolute(BASE + slot), Address.absolute(BASE + target))]


@pytest.mark.parametrize("source", [0x1000, 0x1040, 0x1031], ids=["entry", "tls", "relocated-data"])
def test_pe_interior_warning_requires_control_flow(tmp_path, pe_bytes, source, capsys):
    # A relocated data pointer names RVA 0x1031. All three encodings match
    # the PE reference scan. Only the entry and TLS callback are known callers.
    offset = 0x200 + source - 0x1000
    pack_into("<BiB", pe_bytes, offset, 0xe8, 0x1051 - source - 5, 0xc3)
    original = write_image(tmp_path, pe_bytes)
    image = PE(original)
    assert image.loader_metadata.entry_points == {BASE + 0x1000, BASE + 0x1040}
    assert BASE + source in image.loader_metadata.targets
    live = Function("live", -1, BASE + 0x1050, 6)
    parsed = ParseResult("x86_64", [live], image_base=BASE)
    output = tmp_path / "out.exe"
    args = codezip.build_arg_parser().parse_args([str(original), "unused.xml", "-o", str(output)])
    assert codezip.run_pipeline(args, parsed=parsed, binary=image) == 0
    assert output.read_bytes() == pe_bytes
    assert capsys.readouterr().err.count("[-Winterior-control-flow]") == int(source != 0x1031)


def test_codezip_outline_report_pe(tmp_path: Path, pe_bytes: bytearray, capsys) -> None:
    original = write_image(tmp_path, pe_bytes)
    export = tmp_path / "input.yaml"
    export.write_text("isa: x86_64\nfunctions: {}\n")
    assert codezip.main([str(original), str(export), "--report-outline-matches"]) == 1
    assert capsys.readouterr().out.strip() == "outlining skipped: Codezip cannot update PE unwind and exception ranges"


def test_codezip_runtime_range_boundary(tmp_path: Path, pe_bytes: bytearray, capsys) -> None:
    original = write_image(tmp_path, pe_bytes)
    export = tmp_path / "input.yaml"
    output = tmp_path / "output.exe"
    receipt = tmp_path / "receipt.yaml"
    address = BASE + 0x1070
    export.write_text(yaml.safe_dump({"isa": "x86_64", "functions": {
        "candidate": dict(start_address=address, length=6, file_offset=-1),
    }}))
    args = [str(original), str(export), "-o", str(output), "-r", str(receipt)]
    # A separate slot can name the very same address as the exclusive end.
    for end, slot in ((0x1070, 0), (0x1070, 0x1070), (0x1071, 0)):
        pack_into("<II", pe_bytes, 0x440, 0x106f, end)
        pack_into("<I", pe_bytes, 0x510, slot)
        original.write_bytes(pe_bytes)
        assert codezip.main(args) == 0
        expected = bytearray(pe_bytes)
        freed = []
        if end == 0x1070 and not slot:
            expected[0x270:0x276] = b"\xff" * 6
            freed.append({"address": address, "length": 6, "permissions": "rx"})
        assert output.read_bytes() == expected
        assert yaml.safe_load(receipt.read_text()) == {"freed": freed}

    previous = output.read_bytes(), receipt.read_bytes()
    pack_into("<I", pe_bytes, 0x444, 0x106f)
    original.write_bytes(pe_bytes)
    assert codezip.main(args) == 1
    assert "invalid exception entry at function RVA 0x106f" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize(("directory", "offset", "value", "message"), [
    (3, 4, 11, "truncated exception directory"),
    (5, 4, 9, "invalid base relocation block"),
])
def test_pe_rejects_malformed_loader_metadata(tmp_path, pe_bytes, directory, offset, value, message) -> None:
    pack_into("<I", pe_bytes, DIRECTORIES + directory * 8 + offset, value)
    image = PE(write_image(tmp_path, pe_bytes))
    with pytest.raises(ValueError, match=message):
        _ = image.loader_metadata


@pytest.mark.parametrize(("offset", "format_", "value", "message"), [
    (DIRECTORIES + 4 * 8, "<I", 0xA00, "signed PE"),
    (OPTIONAL + 70, "<H", 0x4040, "Control Flow Guard"),
])
def test_pe_rejects_unsupported_loader_modes(tmp_path, pe_bytes, offset, format_, value, message) -> None:
    pack_into(format_, pe_bytes, offset, value)
    image = PE(write_image(tmp_path, pe_bytes))
    with pytest.raises(ValueError, match=message):
        image.require_rewritable()


def test_pe_trampoline_describes_relocated_prologue(tmp_path, pe_bytes) -> None:
    from isa.x86_64 import X86_64ISA
    from recompiler.pe import trampoline_unwind

    entry = BASE + 0x1010
    pe_bytes[0x210:0x21b] = bytes.fromhex("53 48 83 ec 20 48 83 c4 20 5b c3")
    pack_into("<I", pe_bytes, 0x444, 0x101B)
    pe_bytes[0x450:0x458] = bytes((1, 5, 2, 0, 5, 0x32, 1, 0x30))
    image = PE(write_image(tmp_path, pe_bytes))
    isa = X86_64ISA()
    prefix = [isa.disassemble(image, entry), isa.disassemble(image, entry + 1)]
    assert trampoline_unwind(image, entry, prefix) == bytes((1, 10, 2, 0, 5, 0x32, 1, 0x30))

    with pytest.raises(ValueError, match="beyond the prologue"):
        trampoline_unwind(image, entry, [*prefix, isa.disassemble(image, entry + 5)])

    pe_bytes[0x450] = 0x21  # UNW_FLAG_CHAININFO
    image = PE(write_image(tmp_path, pe_bytes))
    with pytest.raises(ValueError, match="chained unwind metadata"):
        trampoline_unwind(image, entry, prefix)


@pytest.fixture
def cfg_bytes(pe_bytes: bytearray) -> bytearray:
    # The load configuration points to the original CFG function, IAT, and
    # long-jump tables. GFIDS has one byte of flags per entry.
    pack_into("<H", pe_bytes, OPTIONAL + 70, 0x4040)
    pack_into("<II", pe_bytes, DIRECTORIES + 10 * 8, 0x20c0, 192)
    pack_into("<I", pe_bytes, 0x4c0, 192)
    pack_into("<QQQQI", pe_bytes, 0x4c0 + 112,
              BASE + 0x2180, BASE + 0x2188, BASE + 0x2190, 2, 0x1001c500)
    pack_into("<QQQQ", pe_bytes, 0x4c0 + 160, BASE + 0x21a0, 1, BASE + 0x21a8, 1)
    pack_into("<QQ", pe_bytes, 0x580, BASE + 0x1010, BASE + 0x1010)
    pack_into("<IBIB", pe_bytes, 0x590, 0x1050, 0, 0x1060, 1)
    pack_into("<IB", pe_bytes, 0x5a0, 0x3010, 0)
    pack_into("<IB", pe_bytes, 0x5a8, 0x1041, 0)
    return pe_bytes


def test_codezip_preserves_cfg_targets_and_tables(tmp_path, cfg_bytes) -> None:
    original = write_image(tmp_path, cfg_bytes)
    image = PE(original)
    guard = image.guard_cf
    assert guard is not None
    assert guard.function_entries == {0x1050: b"\0", 0x1060: b"\1"}
    assert guard.iat_entries == {0x3010: b"\0"}
    assert guard.jump_entries == {0x1041: b"\0"}
    # Windows CFG validates targets at 16-byte granularity.
    assert image.loader_metadata.protects(BASE + 0x105f, BASE + 0x1060)
    assert not image.patch_metadata.protects(BASE + 0x105f, BASE + 0x1060)

    functions = [Function(name=f"f{rva:x}", file_offset=-1, start_address=BASE + rva, length=6)
                 for rva in range(0x1000, 0x1080, 0x10)]
    parsed = ParseResult("x86_64", functions, image_base=BASE)
    output = tmp_path / "compacted.exe"
    args = codezip.build_arg_parser().parse_args([str(original), "unused.xml", "-o", str(output)])
    assert codezip.run_pipeline(args, parsed=parsed, binary=image) == 0
    expected = bytearray(cfg_bytes)
    expected[0x270:0x276] = b"\xff" * 6
    assert output.read_bytes() == expected


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("helper", ["b.re.c", "b.re.s"])
def test_multiple_pe_units(tmp_path: Path, request: pytest.FixtureRequest, guarded: bool, helper: str) -> None:
    if not shutil.which("x86_64-w64-mingw32-gcc") or guarded and not shutil.which("clang"):
        pytest.skip("needs MinGW-w64 and Windows-targeted Clang for CFG")
    binary = write_image(tmp_path, request.getfixturevalue("cfg_bytes" if guarded else "pe_bytes"))
    xml, first, second, output = (tmp_path / name for name in ("api.xml", "a.re.c", helper, "out.exe"))
    xml.write_text("""<PROGRAM IMAGE_BASE="100000">
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default:windows" />
      <FUNCTIONS>
        <FUNCTION NAME="target" ENTRY_POINT="101050">
          <ADDRESS_RANGE START="101050" END="101055" />
          <TYPEINFO_CMT>int target(void)</TYPEINFO_CMT>
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    first.write_text("int helper(void); int @target(void) { return helper() + 1; }")
    if second.suffix == ".s":
        second.write_text(".text\n.globl helper\nhelper:\nmov $17, %eax\nret\n")
    else:
        second.write_text("int helper(void) { return 17; }")
    assert main([str(binary), str(xml), str(first), str(second), "-o", str(output)]) == 0
    image = PE(output)
    assert (image.guard_cf is not None) == guarded
    emulator = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64)
    emulator.mem_map(BASE, image.image_size)
    for address, _, size, _ in image.mapped_segments():
        emulator.mem_write(address, image.read(address, size))
    emulator.mem_map(0x10000, 4096)
    emulator.reg_write(UC_X86_REG_RSP, 0x10808)
    emulator.mem_write(0x10808, (BASE + 0x1000).to_bytes(8, "little"))
    emulator.emu_start(BASE + 0x1050, BASE + 0x1000, count=100)
    assert emulator.reg_read(UC_X86_REG_RIP) == BASE + 0x1000
    assert emulator.reg_read(UC_X86_REG_EAX) == 18


@pytest.mark.parametrize(("offset", "format_", "value", "message"), [
    (0x4c0, "<I", 140, "truncated Control Flow Guard"),
    (0x550, "<I", 0x1001c400, "instrumentation or function table flag"),
    (0x550, "<I", 0x2001c500, "unsupported Control Flow Guard flags"),
    (0x550, "<I", 0x2081c500, "unsupported Control Flow Guard flags"),
    (0x590 + 5, "<I", 0x1050, "unsorted, duplicate, or invalid CFG function"),
    (0x590 + 9, "<B", 4, "unsorted, duplicate, or invalid CFG function"),
    (0x590, "<I", 0x2050, "outside executable bytes"),
    (0x548, "<Q", 0xffffffffffffffff, "outside one file-backed section"),
])
def test_pe_rejects_malformed_cfg(tmp_path, cfg_bytes, offset, format_, value, message) -> None:
    pack_into(format_, cfg_bytes, offset, value)
    with pytest.raises(ValueError, match=message):
        PE(write_image(tmp_path, cfg_bytes)).require_rewritable()


@pytest.mark.parametrize("grow", [False, True])
def test_cfg_reference_checks_and_rebuild(tmp_path, cfg_bytes, grow) -> None:
    from recompiler.pe import cfg_references, metadata_fragments
    from recompiler.placement import Fragment, Object, Section, Space, Symbol

    image = PE(write_image(tmp_path, cfg_bytes))
    base = image.image_base
    caller, callee = base + 0x1100, base + 0x1120
    # An indirect call through the dispatch slot, with a new function address in RAX.
    machine_code = (
        b"\x48\x8d\x05" + (callee - (caller + 7)).to_bytes(4, "little", signed=True)
        + b"\xff\x15" + (image.guard_cf.dispatch - (caller + 13)).to_bytes(4, "little", signed=True)
        + b"\xc3"
    )
    caller_section = Section(".text$caller", machine_code, 6, 16,
                             fragments=[Fragment(caller, bytearray(machine_code))])
    callee_section = Section(".text$callee", b"\xc3", 6, 16,
                             fragments=[Fragment(callee, bytearray(b"\xc3"))])
    extension = Object({1: caller_section, 2: callee_section}, {}, (Symbol("callee", 2, 0),))
    targets, imports = cfg_references(image, extension, ())
    assert targets == {0x1120}
    assert not imports

    imports.add(0x3018)
    cleared, = image.permissions_for([(base + 0x1130, base + 0x1180)])
    space = Space([], Growth(image)) if grow else Space([cleared])
    tables, patches = metadata_fragments(image, extension, space, [], targets, imports)
    if grow:
        image = space.growth.materialize(tmp_path / "expanded.exe")
        assert image.sections[-1].name == ".rodata2"
        assert image.sections[-1].flags == 4
    assert {table.permissions for table in tables} == {4 if grow else cleared.flags}
    for fragment in (*tables, *patches):
        image.write(fragment.address, fragment.data)
    output = tmp_path / "hooked.exe"
    image.write_to_disk(output)
    hooked = PE(output)
    assert hooked.guard_cf.flags == image.guard_cf.flags
    assert hooked.guard_cf.function_entries == {0x1050: b"\0", 0x1060: b"\1", 0x1120: b"\0"}
    assert hooked.guard_cf.iat_entries == {0x3010: b"\0", 0x3018: b"\0"}
    assert hooked.guard_cf.jump_entries == image.guard_cf.jump_entries
    assert hooked.base_relocations == {0x2140: 10, 0x2160: 10, 0x3008: 10}

    caller_section.fragments[0].data[:] = b"\xff\xd0\xc3"
    with pytest.raises(ValueError, match="unguarded indirect transfer"):
        cfg_references(image, extension, ())
    caller_section.fragments[0].data[:] = (
        b"\x48\x8d\x05" + (base + 0x1060 - (caller + 7)).to_bytes(4, "little", signed=True) + b"\xc3"
    )
    with pytest.raises(ValueError, match="suppressed CFG target"):
        cfg_references(image, extension, ())


def test_cfg_accepts_rva_only_function_entries_and_check_only_images(tmp_path, cfg_bytes) -> None:
    pack_into("<Q", cfg_bytes, 0x538, 0)  # GuardCFDispatchFunctionPointer
    pack_into("<I", cfg_bytes, 0x550, 0x1c500)
    pack_into("<II", cfg_bytes, 0x590, 0x1050, 0x1060)
    image = PE(write_image(tmp_path, cfg_bytes))
    image.require_rewritable()
    guard = image.guard_cf
    assert guard.check == BASE + 0x2180 and guard.dispatch == 0
    assert guard.extra_bytes == 0
    assert guard.function_entries == {0x1050: b"", 0x1060: b""}
    assert guard.iat_entries == {0x3010: b""}
    assert guard.jump_entries == {0x1041: b""}


def test_grow_pe_headers(tmp_path, pe_bytes):
    # Only zero bytes of header padding. Debug, COFF, and section file
    # pointers must survive both the header insertion and overlay move.
    pack_into("<II", pe_bytes, DIRECTORIES + 6 * 8, 0x20C0, 28)
    pack_into("<III", pe_bytes, 0x4C0 + 16, 9, 0, 0xA00)
    pack_into("<I", pe_bytes, 0x80 + 12, 0xA00)
    original = PE(write_image(tmp_path, pe_bytes))
    growth = Growth(original)
    growth.allocate(5, 1, 5)
    growth.allocate(513, 4, 6)
    growth.allocate(100, 4, 4)
    image = growth.materialize(tmp_path / "grown")
    data = image.image_bytes()
    assert image.sections[0].size == 0x400
    assert image.image_size == 0x7000
    assert image.read(BASE + 0x1000, 6) == original.read(BASE + 0x1000, 6)
    assert image.read(BASE + 0x3000, 0x300) == original.read(BASE + 0x3000, 0x300)
    assert image.runtime_functions == original.runtime_functions
    assert image.base_relocations == original.base_relocations
    assert data.endswith(b"overlay!!")
    for field in (0x80 + 12, image.virtual_to_file(BASE + 0x20C0) + 24):
        assert unpack_from("<I", data, field) == (len(data) - 9,)
    assert [s.offset for s in image.sections[-3:]] == [0xC00, 0xE00, 0x1200]
    assert [s.address - BASE for s in image.sections[-3:]] == [0x4000, 0x5000, 0x6000]
    assert [s.flags for s in image.sections[-3:]] == [5, 6, 4]


@pytest.mark.parametrize(("field", "value", "error"), [
    (OPTIONAL + 32, 4095, "image alignment"),
    (OPTIONAL + 36, 513, "image alignment"),
    (OPTIONAL + 56, 0xFFFFF000, "SizeOfImage"),
    (OPTIONAL + 4, 0xFFFFFFFF, "section sizes"),
    (0x80 + 12, 0xA0A, "invalid PE file pointer"),
    (DIRECTORIES + 6 * 8 + 4, 27, "debug directory size"),
    (DIRECTORIES + 6 * 8, 0x21F0, "debug directory exceeds"),
])
def test_pe_growth_limits(tmp_path, pe_bytes, field, value, error):
    pack_into("<II", pe_bytes, DIRECTORIES + 6 * 8, 0x20C0, 28)
    pack_into("<I", pe_bytes, field, value)
    growth = Growth(PE(write_image(tmp_path, pe_bytes)))
    with pytest.raises(ValueError, match=error):
        growth.allocate(5, 1, 5)
        growth.materialize(tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("occupied", ["bytes", "directory", "mapping"])
def test_pe_growth_preserves_header_data(tmp_path, pe_bytes, occupied):
    if occupied == "mapping":
        pack_into("<I", pe_bytes, SECTIONS + 12, 0x200)
        error = "no room for additional PE section headers"
    else:
        # Keep two original sections and use the former third header as padding.
        pack_into("<H", pe_bytes, 0x86, 2)
        offset = SECTIONS + 80
        pe_bytes[offset:offset + 40] = bytes(40)
        if occupied == "bytes":
            pe_bytes[offset] = 1
        else:
            pack_into("<II", pe_bytes, DIRECTORIES + 6 * 8, offset, 28)
        error = "overwrite occupied header bytes"
    growth = Growth(PE(write_image(tmp_path, pe_bytes)))
    growth.allocate(5, 1, 5)
    with pytest.raises(ValueError, match=error):
        growth.materialize(tmp_path / "out")


def test_pe_growth_file_limit(tmp_path, pe_bytes):
    from recompiler.growth import Addition, _extend_pe

    class LargeOverlay(bytearray):
        def __len__(self):
            return (1 << 32) - 1

    image = PE(write_image(tmp_path, pe_bytes))
    with pytest.raises(ValueError, match="32-bit file offset limit"):
        _extend_pe(LargeOverlay(pe_bytes), image, [Addition(".text2", BASE + 0x4000, BASE + 0x4010, 5)])


def test_pe_growth_name_limit(tmp_path, pe_bytes):
    # Fill all remaining single-digit names for a PE read-only section.
    pe_bytes[0x200:0x200] = bytes(0x200)
    pack_into("<I", pe_bytes, OPTIONAL + 60, 0x400)
    pack_into("<H", pe_bytes, 0x86, 8)
    for index in range(8):
        pack_into("<8sIIIIIIHHI", pe_bytes, SECTIONS + 40 * index,
                  f".rodata{index+2}".encode(), 16, 0x1000 + index * 16, 0, 0, 0, 0, 0, 0, 0x40000040)
    growth = Growth(PE(write_image(tmp_path, pe_bytes)))
    with pytest.raises(ValueError, match="exceeds eight bytes"):
        growth.allocate(16, 1, 4)


@pytest.fixture
def modern_pe(request, pe_bytes):
    """Small PE32 SafeSEH and PE32+ EHCONT/retpoline images with CFG."""
    data = pe_bytes
    kind = request.param.removesuffix("-plain")
    guarded = request.param == kind
    native = kind == "native"
    bits = 32 if kind == "i386" else 64
    base = 0x10000000 if bits == 32 else BASE
    pack_into("<IHH", data, OPTIONAL + 64, 1, 1 if native else 3, 0x4140)
    # Put the complete load configuration in .rdata and tables in .data.
    data[0x400:0x600] = bytes(512)
    data[0x800:0xa00] = bytes(512)
    data[DIRECTORIES:SECTIONS] = bytes(128)
    if bits == 32:
        pack_into("<H", data, 0x84, 0x14c)
        pack_into("<H", data, OPTIONAL, 0x10b)
        pack_into("<II", data, OPTIONAL + 24, 0x3000, base)
        pack_into("<I", data, OPTIONAL + 92, 16)
        data[OPTIONAL + 96:DIRECTORIES] = bytes(16)
        directories, size = OPTIONAL + 96, 196
        pack_into("<IIIIIII", data, 0x440, base + 0x3050, 1, base + 0x3000, 0, base + 0x3020, 1, 0x10017500)
        pack_into("<I", data, 0x400 + 184, base + 0x3004)
        pack_into("<I", data, 0x850, 0x1020)
        pack_into("<II", data, directories + 5 * 8, 0x2180, 12)
        pack_into("<IIHH", data, 0x580, 0x3000, 12, 0x3000, 0)
    else:
        directories, size = DIRECTORIES, 328
        flags = {"native": 0x51c500, "retpoline": 0x11c500, "ehcont": 0x10417500}[kind]
        pack_into("<QQQQI", data, 0x470, base + 0x3000, base + 0x3008, base + 0x3020, 1, flags)
        pack_into("<IH", data, 0x400 + 224, 0x180, 2)
        pack_into("<II", data, 0x580, 1, 120)
        if kind == "ehcont":
            pack_into("<QQ", data, 0x400 + 264, base + 0x3050, 2)
            pack_into("<IBIB", data, 0x850, 0x1021, 0, 0x117f, 0)
        pack_into("<Q", data, 0x400 + 280, base + 0x3010)
    pack_into("<II", data, directories + 80, 0x2000, size)
    pack_into("<I", data, 0x400, size)
    pack_into("<Q", data, 0x800, base + 0x1010)
    pack_into("<I", data, 0x820, 0x1050)
    if not guarded:
        pack_into("<H", data, OPTIONAL + 70, 0x140)
        if bits == 32:
            data[0x448:0x400 + size] = bytes(size - 72)
        else:
            pack_into("<II", data, directories + 80, 0, 0)
    return data, bits, base


def standalone_inputs(tmp_path, modern_pe):
    data, bits, base = modern_pe
    path = write_image(tmp_path, data)
    xml = tmp_path / "api.xml"
    xml.write_text(f"""<PROGRAM IMAGE_BASE="{base:x}">
      <PROCESSOR LANGUAGE_PROVIDER="x86:LE:{bits}:default:windows" />
      <FUNCTIONS>
        <FUNCTION NAME="spare" ENTRY_POINT="{base+0x1070:x}">
          <ADDRESS_RANGE START="{base+0x1070:x}" END="{base+0x1075:x}"/>
          <TYPEINFO_CMT>int spare(void)</TYPEINFO_CMT>
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    source = tmp_path / "standalone.re.c"
    source.write_text("int standalone(void) { return 42; }")
    return path, xml, source


@pytest.mark.parametrize(
    "modern_pe", ["i386", "i386-plain", "native", "native-plain", "ehcont", "retpoline"], indirect=True,
)
@pytest.mark.parametrize("calls_original", [False, True], ids=["replace", "call-original"])
def test_pe_hook_e2e(tmp_path: Path, modern_pe, calls_original: bool, capsys: pytest.CaptureFixture[str]) -> None:
    require_pe_hook_compilers()
    data, bits, base = modern_pe
    if bits == 64:
        # An empty dynamic relocation table has no fixups in the code.
        pack_into("<I", data, 0x584, 0)
        if unpack_from("<I", data, 0x490)[0] == 0x10417500:
            # A continuation at the first untouched byte is permitted.
            pack_into("<I", data, 0x855, 0x1075)
    pack_into("<I", data, 0x820, 0x1070)  # Existing CFG target at the entry.
    data[0x270:0x276] = bytes.fromhex("b8 11 00 00 00 c3")  # mov eax, 17; ret
    if bits == 32:
        data[0x200:0x206] = bytes.fromhex("e8 6b 00 00 00 c3")
    else:
        data[0x200:0x20e] = bytes.fromhex("48 83 ec 28 e8 67 00 00 00 48 83 c4 28 c3")
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    source.write_text("int @spare(void) { return " + ("spare() + 156;" if calls_original else "173;") + " }")
    output, receipt = tmp_path / "hooked.exe", tmp_path / "hooked.yaml"
    snapshot = path.read_bytes()
    args = [str(path), str(xml), str(source)]
    assert main([*args, "--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["success"]
    hook, = plan["hooks"]
    entry = base + 0x1070
    assert (hook["name"], hook["entry"], hook["patch_address"], hook["calls_original"]) == (
        "spare", entry, entry, calls_original,
    )
    assert hook["state"] == ("x86" if bits == 32 else "x86_64")
    assert main([*args, "-o", str(output), "-r", str(receipt)]) == 0
    assert path.read_bytes() == snapshot
    before, after = PE(path), PE(output)
    after.require_rewritable()
    assert after.image_size > before.image_size
    assert after.entry_rva == before.entry_rva
    assert after.guard_cf == before.guard_cf
    assert before.base_relocations.items() <= after.base_relocations.items()
    assert set(before.runtime_functions) <= set(after.runtime_functions)
    assert after.read(entry, 1) == b"\xe9"
    assert not after.update_checksum()
    report = yaml.safe_load(receipt.read_text())
    assert {"address": entry, "length": 5} in report["modified"]
    assert not report["freed"]
    for section in before.sections[1:]:
        expected = bytearray(before.read(section.address, section.size))
        if section.address <= entry < section.end:
            offset = entry - section.address
            expected[offset:offset + 5] = after.read(entry, 5)
        assert after.read(section.address, section.size) == expected

    for image, value in ((before, 17), (after, 173)):
        x86 = unicorn.x86_const
        mode, sp, ip = (unicorn.UC_MODE_32, x86.UC_X86_REG_ESP, x86.UC_X86_REG_EIP) if bits == 32 else (
            unicorn.UC_MODE_64, UC_X86_REG_RSP, UC_X86_REG_RIP,
        )
        cpu = unicorn.Uc(unicorn.UC_ARCH_X86, mode)
        cpu.mem_map(base, image.image_size)
        for address, size in image.mapped_ranges():
            cpu.mem_write(address, image.read(address, size))
        stop, stack = 0x10000, 0x10808
        cpu.mem_map(stop, 4096)
        cpu.mem_write(stack, stop.to_bytes(bits // 8, "little"))
        cpu.reg_write(sp, stack)
        cpu.emu_start(base + image.entry_rva, stop, count=64)
        assert cpu.reg_read(ip) == stop
        assert cpu.reg_read(sp) == stack + bits // 8
        assert cpu.reg_read(UC_X86_REG_EAX) == value


def require_pe_hook_compilers() -> None:
    if not shutil.which("clang") or not shutil.which("x86_64-w64-mingw32-gcc"):
        pytest.skip("requires Clang and MinGW-w64")


@pytest.mark.parametrize(
    "modern_pe, hazard, message",
    [
        ("ehcont", "eh-continuation", "redirects a PE loader continuation"),
        ("retpoline", "long-jump", "redirects a PE loader continuation"),
        ("native", "dynamic-relocation", "cannot verify the targets of PE dynamic relocations"),
        ("i386", "stack-adjustment", "cannot move a Windows stack adjustment"),
    ],
    indirect=["modern_pe"],
)
def test_pe_hook_preserves_loader_targets(tmp_path: Path, modern_pe, hazard: str, message: str,
                                          capsys: pytest.CaptureFixture[str]) -> None:
    require_pe_hook_compilers()
    data, bits, _ = modern_pe
    if bits == 64 and hazard != "dynamic-relocation":
        pack_into("<I", data, 0x584, 0)
    if hazard == "eh-continuation":
        pack_into("<I", data, 0x855, 0x1070)
    if hazard == "long-jump":
        pack_into("<QQ", data, 0x4b0, BASE + 0x3050, 1)
        pack_into("<I", data, 0x850, 0x1070)
    if hazard == "stack-adjustment":
        data[0x270:0x276] = bytes.fromhex("50 31 c0 90 58 c3")  # push eax; xor eax,eax; nop; pop eax; ret
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    source.write_text("int @@spare(void) { return spare() + 1; }")
    output, receipt = tmp_path / "hooked.exe", tmp_path / "hooked.yaml"
    for file in (output, receipt):
        file.write_bytes(b"previous")
    assert main([str(path), str(xml), str(source), "-o", str(output), "-r", str(receipt)]) == 1
    assert message in capsys.readouterr().err
    assert output.read_bytes() == receipt.read_bytes() == b"previous"
    assert path.read_bytes() == data


@pytest.mark.parametrize("modern_pe", ["i386"], indirect=True)
@pytest.mark.parametrize("prefix_rva", [0x1070, 0x1075], ids=["entry", "after-window"])
def test_pe32_hook_preserves_lock_prefix(tmp_path: Path, modern_pe, prefix_rva: int,
                                        capsys: pytest.CaptureFixture[str]) -> None:
    require_pe_hook_compilers()
    data, _, base = modern_pe
    pack_into("<I", data, 0x420, base + 0x3060)
    pack_into("<II", data, 0x860, base + prefix_rva, 0)
    offset = 0x200 + prefix_rva - 0x1000
    data[0x270:0x279] = b"\x90" * 8 + b"\xc3"
    data[offset:offset + 3] = b"\xf0\xff\x00"  # lock inc DWORD PTR [eax]
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    xml.write_text(xml.read_text().replace("10001075", "10001078"))
    source.write_text("int @@spare(void) { return 173; }")
    assert (base + 0x3060, base + 0x3068) in PE(path).patch_metadata.ranges
    output, receipt = tmp_path / "hooked.exe", tmp_path / "hooked.yaml"
    for file in (output, receipt):
        file.write_bytes(b"previous")
    status = main([str(path), str(xml), str(source), "-o", str(output), "-r", str(receipt)])
    if prefix_rva == 0x1070:
        assert status == 1
        assert "overlaps PE loader bytes" in capsys.readouterr().err
        assert output.read_bytes() == receipt.read_bytes() == b"previous"
    else:
        assert status == 0
        assert PE(output).read(base + prefix_rva, 3) == b"\xf0\xff\x00"


@pytest.mark.parametrize("modern_pe", ["i386"], indirect=True)
def test_pe32_rejects_unterminated_lock_prefix_table(tmp_path: Path, modern_pe) -> None:
    data, _, base = modern_pe
    pack_into("<I", data, 0x420, base + 0x31fc)
    pack_into("<I", data, 0x9fc, base + 0x1070)
    with pytest.raises(ValueError, match="unterminated LockPrefixTable"):
        PE(write_image(tmp_path, data)).require_rewritable()


@pytest.mark.parametrize("modern_pe", ["i386"], indirect=True)
def test_pe32_rejects_unbacked_lock_prefix_target(tmp_path: Path, modern_pe) -> None:
    data, _, base = modern_pe
    pack_into("<I", data, 0x420, base + 0x3060)
    pack_into("<II", data, 0x860, base + 0x3200, 0)
    with pytest.raises(ValueError, match="outside one file-backed section"):
        PE(write_image(tmp_path, data)).require_rewritable()


@pytest.mark.parametrize("modern_pe", ["i386", "native-plain"], indirect=True)
def test_pe_hook_preserves_security_cookie(tmp_path: Path, modern_pe, capsys: pytest.CaptureFixture[str]) -> None:
    require_pe_hook_compilers()
    data, bits, base = modern_pe
    if bits == 32:
        pack_into("<I", data, 0x43c, base + 0x1070)
    else:
        pack_into("<II", data, DIRECTORIES + 80, 0x2000, 112)
        pack_into("<I", data, 0x400, 112)
        pack_into("<Q", data, 0x458, base + 0x1070)
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    source.write_text("int @@spare(void) { return 173; }")
    assert main([str(path), str(xml), str(source)]) == 1
    assert "overlaps PE loader bytes" in capsys.readouterr().err
    assert not path.with_name(path.name + ".recr").exists()


def add_pe32_import(data: bytearray) -> None:
    pack_into("<II", data, OPTIONAL + 96 + 8, 0x20d0, 40)
    pack_into("<IIIII", data, 0x4d0, 0x2110, 0, 0, 0x2100, 0x2120)
    data[0x500:0x504] = b"lib\0"
    pack_into("<I", data, 0x510, 0x2130)
    pack_into("<I", data, 0x520, 0x2130)
    data[0x532:0x537] = b"func\0"


@pytest.mark.parametrize("modern_pe", ["i386"], indirect=True)
def test_pe32_does_not_treat_absolute_jump_as_rip_relative_iat_thunk(tmp_path: Path, modern_pe) -> None:
    data, _, base = modern_pe
    add_pe32_import(data)
    image = PE(write_image(tmp_path, data))
    entry, slot = base + 0x1070, base + 0x2120
    assert image.imports[0] == {"func": {slot}}
    # In PE32 the operand is the absolute address 0x10aa.
    raw = b"\xff\x25" + (slot - entry - 6).to_bytes(4, "little")
    assert not import_tail_jump(image, Instruction(raw, InstructionType.BRANCH, 6, entry))


@pytest.mark.parametrize("modern_pe", ["i386-plain"], indirect=True)
def test_pe_hook_e2e_calls_i386_iat_after_rebase(tmp_path: Path, modern_pe) -> None:
    require_pe_hook_compilers()
    data, _, base = modern_pe
    add_pe32_import(data)
    data[0x250:0x258] = bytes.fromhex("8b 44 24 04 83 c0 11 c3")  # return arg + 17
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    xml.write_text(xml.read_text().replace("</FUNCTIONS>", """
        <FUNCTION NAME="lib::func"><TYPEINFO_CMT>int func(int arg)</TYPEINFO_CMT></FUNCTION>
        </FUNCTIONS>"""))
    source.write_text("int @spare(void) { return func(156); }")
    output = tmp_path / "hooked.exe"
    assert main([str(path), str(xml), str(source), "-o", str(output)]) == 0
    image = PE(output)
    iat, = image.imports[0]["func"]
    location, = set(image.base_relocations) - {0x3000}
    assert image.read(base + location, 4) == iat.to_bytes(4, "little")

    bias, stop, stack = 0x10000, 0x20000, 0x20808
    cpu = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_32)
    cpu.mem_map(base + bias, image.image_size)
    for address, size in image.mapped_ranges():
        cpu.mem_write(address + bias, image.read(address, size))
    for rva, kind in image.base_relocations.items():
        assert kind == 3
        address = base + rva
        value = int.from_bytes(image.read(address, 4), "little")
        cpu.mem_write(address + bias, (value + bias).to_bytes(4, "little"))
    cpu.mem_write(iat + bias, (base + bias + 0x1050).to_bytes(4, "little"))
    cpu.mem_map(stop, 4096)
    cpu.mem_write(stack, stop.to_bytes(4, "little"))
    cpu.reg_write(unicorn.x86_const.UC_X86_REG_ESP, stack)
    cpu.emu_start(base + bias + 0x1070, stop, count=64)
    assert cpu.reg_read(unicorn.x86_const.UC_X86_REG_EIP) == stop
    assert cpu.reg_read(unicorn.x86_const.UC_X86_REG_ESP) == stack + 4
    assert cpu.reg_read(UC_X86_REG_EAX) == 173


def test_pe32_rejects_colliding_coff_names(tmp_path: Path) -> None:
    compiler = shutil.which("x86_64-w64-mingw32-gcc")
    if compiler is None:
        pytest.skip("requires MinGW-w64")
    assembly, obj = tmp_path / "symbols.s", tmp_path / "symbols.o"
    assembly.write_text(".text\n.globl _foo, foo\n_foo: ret\nfoo: ret\n")
    subprocess.run([compiler, "-m32", "-c", assembly, "-o", obj], check=True)
    with pytest.raises(ValueError, match="ambiguous i386 COFF symbol 'foo'"):
        coff.read(obj, bits=32)


@pytest.mark.parametrize("modern_pe", ["native-plain"], indirect=True)
@pytest.mark.parametrize("patch_flag", ["--patchstream", "--yolopatchstream"])
def test_pe_hooks_requiring_new_sections_cannot_emit_patchstreams(
    tmp_path: Path, modern_pe, patch_flag: str, capsys: pytest.CaptureFixture[str],
) -> None:
    require_pe_hook_compilers()
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    source.write_text("int @spare(void) { return 173; }")
    output, receipt, stream = (tmp_path / name for name in ("hooked.exe", "hooked.yaml", "hooked.patch"))
    for file in (output, receipt, stream):
        file.write_bytes(b"previous")
    assert main([str(path), str(xml), str(source), "-o", str(output), "-r", str(receipt), patch_flag, str(stream)]) == 1
    assert "insufficient cleared space" in capsys.readouterr().err
    assert output.read_bytes() == receipt.read_bytes() == stream.read_bytes() == b"previous"


@pytest.mark.parametrize("modern_pe", ["i386", "native", "ehcont"], indirect=True)
def test_standalone_pe_build(tmp_path, modern_pe):
    if not shutil.which("clang") or not shutil.which("x86_64-w64-mingw32-gcc"):
        pytest.skip("requires Clang and MinGW-w64")
    data, bits, base = modern_pe
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    output, receipt = tmp_path / "result.exe", tmp_path / "result.yaml"
    assert main([str(path), str(xml), str(source), "-o", str(output), "-r", str(receipt)]) == 0
    original, result = PE(path), PE(output)
    result.require_rewritable()
    target = read_exports(path, xml, [], pe=original).target
    assert (target.bits, target.isa, target.machine) == (
        (32, "x86", "EM_386") if bits == 32 else (64, "x86_64", "EM_X86_64")
    )
    assert target.guard_cf and target.pe_image_base == base
    assert result.guard_cf == original.guard_cf
    assert result.guard_cf.function_entries == {0x1050: b"" if original.subsystem == 1 else b"\0"}
    assert result.entry_rva == original.entry_rva
    assert result.image_size > original.image_size
    assert not result.update_checksum()
    assert not yaml.safe_load(receipt.read_text())["freed"]
    for section in original.sections[1:]:
        assert result.read(section.address, section.size) == original.read(section.address, section.size)
    if bits == 32:
        assert result.base_relocations == {0x3000: 3}
        assert base + 0x1020 in result.patch_metadata.targets
    elif result.subsystem == 3:
        assert {base + 0x1021, base + 0x117f} <= result.patch_metadata.targets
    # Run only the newly compiled function.
    cpu = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_32 if bits == 32 else unicorn.UC_MODE_64)
    code, = [s for s in result.sections if s.flags & 1 and s.address >= base + original.image_size]
    cpu.mem_map(code.address, 4096)
    cpu.mem_write(code.address, result.read(code.address, code.size))
    cpu.mem_map(0x10000, 4096)
    cpu.reg_write(unicorn.x86_const.UC_X86_REG_ESP if bits == 32 else UC_X86_REG_RSP, 0x10808)
    cpu.mem_write(0x10808, base.to_bytes(bits // 8, "little"))
    cpu.emu_start(code.address, base, count=10)
    assert cpu.reg_read(UC_X86_REG_EAX) == 42


@pytest.mark.parametrize("modern_pe", ["ehcont"], indirect=True)
@pytest.mark.parametrize("offset, fmt, value, message", [
    (OPTIONAL + 68, "H", 4, "unsupported subsystem 4"),
    (DIRECTORIES + 14 * 8, "I", 0x2000, "with CLR"),
    (0x494, "I", 1, "unsupported advanced load configuration"),
    (0x490, "I", 0x10c17500, "unsupported Control Flow Guard flags"),
    (0x490, "I", 0x10117500, "missing EH continuation table flag"),
    (0x400, "I", 279, "truncated advanced load configuration"),
    (0x400 + 192, "I", 1, "unsupported advanced load configuration"),
    (0x400 + 228, "H", 4, "invalid dynamic relocation section"),
    (0x400 + 224, "I", 0x1f9, "truncated dynamic relocation header"),
    (0x580, "I", 2, "invalid dynamic relocation table"),
    (0x584, "I", 121, "invalid dynamic relocation table"),
    (0x400 + 272, "Q", 0, "invalid EH continuation table pointer or count"),
    (0x400 + 280, "Q", BASE + 0x31fc, "outside one file-backed section"),
    (0x855, "I", 0x1021, "unsorted, duplicate, or invalid EH continuation"),
    (0x855, "I", 0x1180, "outside executable bytes"),
])
def test_standalone_pe_rejection(tmp_path, modern_pe, capsys, offset, fmt, value, message):
    data, _, _ = modern_pe
    if offset == 0x400:
        data[0x400 + value:0x400 + 328] = bytes(328 - value)
    pack_into("<" + fmt, data, offset, value)
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    output, receipt = tmp_path / "result.exe", tmp_path / "result.yaml"
    for file in (output, receipt):
        file.write_bytes(b"previous")
    assert main([str(path), str(xml), str(source), "-o", str(output), "-r", str(receipt)]) == 1
    assert message in capsys.readouterr().err
    assert output.read_bytes() == receipt.read_bytes() == b"previous"


@pytest.mark.parametrize("modern_pe", ["ehcont"], indirect=True)
@pytest.mark.parametrize("code, message", [
    ("int probe(void) {return spare();}", "cannot import symbols"),
    ("int probe(void) {return 1;} int (*ptr)(void) = probe;", "does not support adding CFG targets"),
])
def test_standalone_pe_rejects_edits(tmp_path, modern_pe, capsys, code, message):
    if not shutil.which("clang") or not shutil.which("x86_64-w64-mingw32-gcc"):
        pytest.skip("requires Clang and MinGW-w64")
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    source.write_text(code)
    assert main([str(path), str(xml), str(source)]) == 1
    assert message in capsys.readouterr().err
    assert not path.with_name(path.name + ".recr").exists()


@pytest.mark.parametrize("modern_pe", ["i386"], indirect=True)
def test_pe32_loader_fields(tmp_path, modern_pe):
    data, _, base = modern_pe
    directories = OPTIONAL + 96
    pack_into("<II", data, directories + 8, 0x30a0, 40)
    pack_into("<IIIII", data, 0x8a0, 0x3100, 0, 0, 0x30e0, 0x3110)
    data[0x8e0:0x8eb] = b"sample.dll\0"
    pack_into("<III", data, 0x900, 0x80000001, 0x3120, 0)
    data[0x922:0x929] = b"target\0"
    pack_into("<II", data, directories + 72, 0x3140, 24)
    pack_into("<IIIIII", data, 0x940, 0, 0, base + 0x3170, base + 0x3160, 0, 0)
    pack_into("<II", data, 0x960, base + 0x1040, 0)
    image = PE(write_image(tmp_path, data))
    assert image.imports[0] == {"target": {base + 0x3114}}
    assert image.loader_metadata.entry_points == {base + 0x1000, base + 0x1040}
    assert (base + 0x3000, base + 0x3004) in image.patch_metadata.ranges
    assert (base + 0x3160, base + 0x3168) in image.patch_metadata.ranges
    pack_into("<H", data, 0x588, 0xa000)
    with pytest.raises(ValueError, match="base relocation type 10"):
        _ = PE(write_image(tmp_path, data)).base_relocations


@pytest.mark.parametrize("modern_pe", ["i386"], indirect=True)
def test_pe32_address_limit(tmp_path, modern_pe):
    data, _, _ = modern_pe
    pack_into("<I", data, OPTIONAL + 28, 0xffffc000)
    image = PE(write_image(tmp_path, data))
    with pytest.raises(ValueError, match="exceeds the image address space"):
        Growth(image).allocate(1, 1, 5)
    pack_into("<I", data, OPTIONAL + 28, 0xffffc001)
    with pytest.raises(ValueError, match="32-bit address space"):
        PE(write_image(tmp_path, data))


@pytest.mark.parametrize("modern_pe", ["i386", "native", "ehcont"], indirect=True)
def test_standalone_codezip_refusal(tmp_path, modern_pe, capsys):
    path, xml, _ = standalone_inputs(tmp_path, modern_pe)
    args = codezip.build_arg_parser().parse_args([str(path), str(xml)])
    assert codezip.run_pipeline(args) == 1
    assert "compaction is unsupported" in capsys.readouterr().err


@pytest.mark.parametrize("modern_pe", ["i386"], indirect=True)
@pytest.mark.parametrize("offset, fmt, value, message", [
    (0x458, "I", 0x10417500, "unsupported advanced PE32 Guard flags"),
    (0x478, "I", 1, "unsupported advanced PE32 load configuration"),
    (0x850, "I", 0x1180, "SafeSEH target"),
    (OPTIONAL + 96 + 24, "II", (0x2100, 12), "PE32 exception directory"),
    (OPTIONAL + 96 + 72, "II", (0x2100, 23), "truncated TLS directory"),
    (0x588, "H", 0xa000, "base relocation type 10"),
])
def test_pe32_invalid_metadata(tmp_path, modern_pe, offset, fmt, value, message):
    data, _, _ = modern_pe
    pack_into("<" + fmt, data, offset, *(value if isinstance(value, tuple) else (value,)))
    with pytest.raises(ValueError, match=message):
        PE(write_image(tmp_path, data)).require_rewritable()


@pytest.mark.parametrize("modern_pe", ["i386"], indirect=True)
def test_pe32_extension_rebase(tmp_path, modern_pe):
    if not shutil.which("clang") or not shutil.which("x86_64-w64-mingw32-gcc"):
        pytest.skip("requires Clang and MinGW-w64")
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    source.write_text("volatile int value = 42; int probe(void) {return value;}")
    output = tmp_path / "rebased.exe"
    assert main([str(path), str(xml), str(source), "-o", str(output)]) == 0
    image = PE(output)
    code, data, _ = image.sections[-3:]
    site, = set(image.base_relocations) - {0x3000}
    assert image.base_relocations == {0x3000: 3, site: 3}
    assert code.address <= image.image_base + site < code.end
    assert image.read(image.image_base + site, 4) == data.address.to_bytes(4, "little")
    assert image.read(data.address, 4) == (42).to_bytes(4, "little")


def test_native_subsystem_without_cfg(tmp_path, pe_bytes):
    pack_into("<H", pe_bytes, OPTIONAL + 68, 1)
    image = PE(write_image(tmp_path, pe_bytes))
    image.require_rewritable()
    assert image.requires_new_sections and image.update_checksum()
    assert not image.update_checksum()


@pytest.mark.parametrize("modern_pe", ["i386"], indirect=True)
def test_pe32_rejects_extension_pdata(tmp_path, modern_pe):
    from recompiler.pe import metadata_fragments
    from recompiler.placement import Fragment, Object, Section, Space

    image = PE(write_image(tmp_path, modern_pe[0]))
    pdata = Section(".pdata", bytes(12), 2, 4)
    pdata.fragments.append(Fragment(image.image_base + 0x4000, bytearray(pdata.data)))
    obj = Object({1: pdata}, {})
    with pytest.raises(ValueError, match="unsupported PE32 extension runtime function table"):
        metadata_fragments(image, obj, Space([]), [], set(), set())


def test_pe64_truncated_optional_header(tmp_path, pe_bytes):
    pack_into("<H", pe_bytes, 0x94, 96)
    with pytest.raises(ValueError, match="truncated optional header"):
        PE(write_image(tmp_path, pe_bytes))


@pytest.mark.parametrize("modern_pe", ["i386"], indirect=True)
def test_pe32_growth_includes_page_padding(tmp_path, modern_pe):
    from recompiler.growth import Addition, _extend_pe

    data, _, _ = modern_pe
    pack_into("<I", data, OPTIONAL + 28, 0xffffb001)
    pack_into("<H", data, OPTIONAL + 70, 0x40)
    pack_into("<II", data, OPTIONAL + 96 + 80, 0, 0)
    image = PE(write_image(tmp_path, data))
    start = image.image_base + image.image_size
    with pytest.raises(ValueError, match="SizeOfImage"):
        _extend_pe(data, image, [Addition(".text2", start, start + 1, 5)])


@pytest.mark.parametrize("modern_pe", ["native", "ehcont"], indirect=True)
def test_modern_pe_ranges(tmp_path, modern_pe):
    data, _, base = modern_pe
    image = PE(write_image(tmp_path, data))
    assert (base + 0x2180, base + 0x2200) in image.guard_cf.ranges
    assert (base + 0x3010, base + 0x3018) in image.guard_cf.ranges
    assert image.guard_cf.continuations == (set() if image.subsystem == 1 else {0x1021, 0x117f})
    if image.subsystem == 1:
        pack_into("<H", data, OPTIONAL + 68, 3)
        pack_into("<I", data, 0x490, 0x11c500)
        assert PE(write_image(tmp_path, data)).requires_new_sections


@pytest.mark.parametrize("modern_pe", ["i386"], indirect=True)
def test_pe32_safe_seh_without_cfg(tmp_path, modern_pe):
    data, _, base = modern_pe
    pack_into("<H", data, OPTIONAL + 70, 0x40)
    data[0x448:0x4c4] = bytes(124)
    image = PE(write_image(tmp_path, data))
    image.require_rewritable()
    assert image.guard_cf is None
    assert base + 0x1020 in image.loader_metadata.targets
    assert (base + 0x3050, base + 0x3054) in image.loader_metadata.ranges
    pack_into("<I", data, 0x400, 64)
    with pytest.raises(ValueError, match="unsupported advanced load configuration"):
        PE(write_image(tmp_path, data)).require_rewritable()


@pytest.mark.parametrize("modern_pe", ["i386"], indirect=True)
def test_pe32_protects_zero_tls_terminator(tmp_path, modern_pe):
    data, _, base = modern_pe
    # A standard 224-byte PE32 optional header leaves 16 bytes of padding.
    pack_into("<H", data, 0x94, 224)
    data[SECTIONS-16:0x200] = data[SECTIONS:0x200] + bytes(16)
    pack_into("<II", data, OPTIONAL + 96 + 72, 0x3140, 24)
    pack_into("<IIIIII", data, 0x940, 0, 0, base + 0x3170, base + 0x1f0, 0, 0)
    growth = Growth(PE(write_image(tmp_path, data)))
    growth.allocate(6, 1, 5)
    with pytest.raises(ValueError, match="occupied header bytes"):
        growth.materialize(tmp_path / "out")


@pytest.mark.parametrize("size, flags, message", [
    (168, 0x10000500, "truncated CFG address-taken IAT table fields"),
    (176, 0x1001c500, "truncated Control Flow Guard auxiliary tables"),
])
def test_pe_rejects_malformed_cfg_table_sizes(tmp_path, cfg_bytes, size, flags, message):
    pack_into("<I", cfg_bytes, 0x4c0, size)
    pack_into("<I", cfg_bytes, 0x550, flags)
    cfg_bytes[0x4c0+size:0x580] = bytes(192 - size)
    with pytest.raises(ValueError, match=message):
        PE(write_image(tmp_path, cfg_bytes)).require_rewritable()


def install_dvrt(modern_pe, *, symbol: int, offset: int, prologue: bytes = b"", va: bool = False) -> None:
    """One page block with one site and a trailing alignment word."""
    data, bits, base = modern_pe
    field = "I" if bits == 32 else "Q"
    config_size = 196 if bits == 32 else 328
    directories = OPTIONAL + (96 if bits == 32 else 112)
    if not unpack_from("<I", data, directories + 80)[0]:
        data[0x400:0x400 + config_size] = bytes(config_size)
    pack_into("<II", data, directories + 80, 0x2000, config_size)
    pack_into("<I", data, 0x400, config_size)
    if va:
        pack_into("<" + field, data, 0x400 + (120 if bits == 32 else 192), base + 0x2150)
        pack_into("<IH", data, 0x400 + (136 if bits == 32 else 224), 0, 0)
    else:
        pack_into("<IH", data, 0x400 + (136 if bits == 32 else 224), 0x150, 2)
    if prologue:
        header = 16 + bits // 8 + 1 + len(prologue)
        pack_into("<IIII" + field + "IIB", data, 0x550, 2, header + 12, header, 12, symbol, 0, 0, len(prologue))
        data[0x558 + header - len(prologue):0x558 + header] = prologue
    else:
        header = 4 + bits // 8
        pack_into("<II" + field + "I", data, 0x550, 1, header + 12, symbol, 12)
    pack_into("<IIHH", data, 0x558 + header, 0x1000, 12, offset, 0)


@pytest.mark.parametrize("modern_pe", ["i386", "native-plain", "retpoline"], indirect=True)
@pytest.mark.parametrize("original", [True, False])
def test_dvrt_short_relay(tmp_path: Path, modern_pe, original: bool, capsys) -> None:
    require_pe_hook_compilers()
    data, bits, base = modern_pe
    entry = base + 0x1070
    # xor eax,eax; call [slot]; jmp done; alignment gap; done: ret
    slot = base + 0x3080
    data[0x270:0x281] = bytes.fromhex("31 c0 ff 15 00 00 00 00 90 eb 05 90 90 90 90 90 c3")
    pack_into("<I", data, 0x274, slot if bits == 32 else slot - entry - 8)
    pack_into("<Q", data, 0x880, base + 0x10a0)
    data[0x2a0:0x2a6] = bytes.fromhex("b8 11 00 00 00 c3")
    install_dvrt(modern_pe, symbol=4, offset=0x5072, va=bits == 32)
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    xml.write_text(xml.read_text().replace(f'{entry+5:x}"/>', f'{entry+10:x}"/>'
                   f'<ADDRESS_RANGE START="{entry+16:x}" END="{entry+16:x}"/>'))
    source.write_text("int @spare(void) { return " + ("spare()+156;" if original else "173;") + " }")
    args = [str(path), str(xml), str(source)]
    assert main([*args, "--requirements"]) == 0
    req = json.loads(capsys.readouterr().out)
    assert req["hooks"][0]["relay_bounds"] == [entry - 126, entry + 129]
    assert main([*args, "--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["hooks"][0]["relay_address"] == entry + 11
    output = tmp_path / "hook.exe"
    assert main([*args, "-o", str(output)]) == 0
    result = PE(output)
    assert result.read(entry, 2) == b"\xeb\x09"
    assert result.read(entry + 2, 9) == data[0x272:0x27b]
    assert result.read(entry + 11, 1) == b"\xe9"
    assert result.read(base + 0x2150, 32) == data[0x550:0x570]
    cpu = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_32 if bits == 32 else unicorn.UC_MODE_64)
    cpu.mem_map(base, result.image_size)
    for address, size in result.mapped_ranges():
        cpu.mem_write(address, result.read(address, size))
    cpu.mem_map(0x10000, 4096)
    cpu.mem_write(0x10808, (0x10000).to_bytes(bits // 8, "little"))
    cpu.reg_write(unicorn.x86_const.UC_X86_REG_ESP if bits == 32 else UC_X86_REG_RSP, 0x10808)
    cpu.emu_start(entry, 0x10000, count=64)
    assert cpu.reg_read(UC_X86_REG_EAX) == 173


@pytest.mark.parametrize("modern_pe", ["i386-plain", "ehcont"], indirect=True)
@pytest.mark.parametrize("original", [True, False])
def test_dvrt_inert_prefix(tmp_path: Path, modern_pe, original: bool, capsys) -> None:
    require_pe_hook_compilers()
    data, bits, base = modern_pe
    entry = base + 0x1070
    data[0x270:0x279] = bytes.fromhex("90 90 90 b8 11 00 00 00 c3")
    install_dvrt(modern_pe, symbol=1, offset=0x70, prologue=b"\x90"*3)
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    xml.write_text(xml.read_text().replace(f"{entry+5:x}", f"{entry+8:x}"))
    source.write_text("int @spare(void) { return " + ("spare()+156;" if original else "173;") + " }")
    args = [str(path), str(xml), str(source)]
    assert main(["--inspect", str(path), str(xml), "spare", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["entries"][0]["window"] == [entry + 3, entry + 8]
    output = tmp_path / "hook.exe"
    assert main([*args, "-o", str(output)]) == 0
    assert PE(output).read(entry, 4) == bytes.fromhex("90 90 90 e9")


@pytest.mark.parametrize("modern_pe", ["native-plain", "i386"], indirect=True)
def test_pe_replacement_without_replay(tmp_path: Path, modern_pe, capsys) -> None:
    require_pe_hook_compilers()
    data, _, base = modern_pe
    data[0x270:0x276] = bytes.fromhex("e8 9b ff ff ff c3")
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    args = [str(path), str(xml), str(source)]
    source.write_text("int @spare(void) { return 42; }")
    assert main([*args, "--plan"]) == 0
    assert not json.loads(capsys.readouterr().out)["trampolines"]
    source.write_text("int @spare(void) { return spare()+1; }")
    assert main([*args, "--requirements"]) == 1
    assert "cannot move Windows control flow" in capsys.readouterr().err


@pytest.mark.parametrize("modern_pe", ["native-plain", "i386-plain"], indirect=True)
@pytest.mark.parametrize("symbol,width", [(3, 12), (4, 7), (5, 5)])
def test_dvrt_window_edges(tmp_path: Path, modern_pe, symbol: int, width: int, capsys) -> None:
    require_pe_hook_compilers()
    data, bits, base = modern_pe
    entry = base + 0x1070
    data[0x270:0x276] = bytes.fromhex("b8 11 00 00 00 c3")
    output, receipt = tmp_path / "out.exe", tmp_path / "out.yaml"
    for offset in (0x70 - width, 0x71 - width):
        install_dvrt(modern_pe, symbol=symbol, offset=offset, va=bits == 64)
        path, xml, source = standalone_inputs(tmp_path, modern_pe)
        source.write_text("int @@spare(void) { return 173; }")
        args = [str(path), str(xml), str(source), "-o", str(output), "-r", str(receipt)]
        fixup = base + 0x1000 + offset
        image = PE(path)
        assert (fixup, fixup + width) in image.patch_metadata.ranges
        if fixup + width == entry:
            assert main(args) == 0
            assert PE(output).read(entry, 1) == b"\xe9"
        else:
            for file in (output, receipt):
                file.write_bytes(b"previous")
            assert main(args) == 1
            assert "overlaps PE loader bytes" in capsys.readouterr().err
            assert output.read_bytes() == receipt.read_bytes() == b"previous"


@pytest.mark.parametrize("modern_pe", ["retpoline"], indirect=True)
@pytest.mark.parametrize("hazard", [
    "pointer", "branch", "rip", "fixup", "short", "unknown", "predecessor", "substitution", "rf-target", "rf-read",
    "override-target", "override-site",
])
def test_pe_relay_protection(tmp_path: Path, modern_pe, hazard: str, capsys) -> None:
    require_pe_hook_compilers()
    data, _, base = modern_pe
    entry = base + 0x1070
    # A two-byte conditional branch terminates the first block after xor.
    data[0x270:0x27c] = bytes.fromhex("31 c0 74 07 eb 05 90 90 90 90 90 c3")
    install_dvrt(modern_pe, symbol=5, offset=0x76 if hazard == "fixup" else 0x120)
    if hazard == "override-target":
        install_override(modern_pe, override_entry(0x1040, (0x107a,), 0x1091))
    elif hazard == "override-site":
        install_override(modern_pe, override_entry(0x1040, (0x1060,), 0x107a))
    elif hazard in ("rf-target", "rf-read"):
        code = bytes.fromhex("eb 38" if hazard == "rf-target" else "8b 05 2d 00 00 00")
        data[0x240:0x246] = b"\x90" * 6
        install_dvrt(modern_pe, symbol=1, offset=0x40, prologue=code)
    elif hazard == "substitution":
        install_dvrt(modern_pe, symbol=1, offset=0x74, prologue=b"\x90\x90")
    elif hazard == "predecessor":
        install_dvrt(modern_pe, symbol=5, offset=0x74)
        data[0x274:0x279] = bytes.fromhex("e9 05 00 00 00")
        data[0x273] = 10
        data[0x27b:0x27f] = bytes.fromhex("90 90 90 c3")
    elif hazard == "pointer":
        pack_into("<I", data, 0x890, 0x107a)
    elif hazard == "branch":
        data[0x260:0x262] = bytes.fromhex("eb 14")
    elif hazard == "rip":
        data[0x260:0x266] = bytes.fromhex("8b 05 0e 00 00 00")
    elif hazard == "short":
        data[0x274:0x277] = bytes.fromhex("90 eb 04")
    elif hazard == "unknown":
        data[0x274:0x276] = bytes.fromhex("ff e0")
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    last = entry + (14 if hazard == "predecessor" else 11)
    gap = entry + {"short": 7, "predecessor": 9}.get(hazard, 6)
    if hazard in ("override-target", "override-site"):
        # The raw RVA scan can independently reject a relay. Verify that
        # the loader metadata itself protects the bytes before scanning.
        assert PE(path).loader_metadata.protects(gap, gap + 5)
    xml.write_text(xml.read_text().replace(f'{entry+5:x}"/>', f'{gap-1:x}"/>'
                   f'<ADDRESS_RANGE START="{last:x}" END="{last:x}"/>'))
    source.write_text("int @@spare(void) { return 173; }")
    output, receipt = tmp_path / "out.exe", tmp_path / "out.yaml"
    for file in (output, receipt):
        file.write_bytes(b"previous")
    assert main([str(path), str(xml), str(source), "-o", str(output), "-r", str(receipt)]) == 1
    assert "no safe five-byte PE relay" in capsys.readouterr().err
    assert output.read_bytes() == receipt.read_bytes() == b"previous"


@pytest.mark.parametrize("modern_pe", ["ehcont"], indirect=True)
@pytest.mark.parametrize("hazard", ["original", "selected", "group", "size", "landing", "other-loader"])
def test_dvrt_rejects_unsafe_prefix(tmp_path: Path, modern_pe, hazard: str, capsys) -> None:
    data, _, base = modern_pe
    entry = base + 0x1070
    data[0x270:0x27a] = bytes.fromhex("90 90 90 90 b8 11 00 00 00 c3")
    install_dvrt(modern_pe, symbol=1, offset=0x70, prologue=b"\x90" * 4)
    if hazard == "original":
        data[0x270] = 0x50
    elif hazard == "selected":
        data[0x571] = 0x50
    elif hazard == "group":
        data[0x568] = 1
    elif hazard == "size":
        data[0x570] = 3
    elif hazard == "landing":
        data[0x270:0x274] = bytes.fromhex("f3 0f 1e fa")
        install_dvrt(modern_pe, symbol=5, offset=0x6f)
    else:
        pack_into("<Q", data, 0x400 + 280, entry)
    path, xml, _ = standalone_inputs(tmp_path, modern_pe)
    xml.write_text(xml.read_text().replace(f"{entry+5:x}", f"{entry+9:x}"))
    result = main(["--inspect", str(path), str(xml), "spare", "--json"])
    captured = capsys.readouterr()
    if hazard in ("group", "size", "other-loader"):
        assert result == 1
        assert "DVRT" in captured.err
    else:
        assert result == 0
        row, = json.loads(captured.out)["entries"]
        assert row["hook"] is None and row["forced_error"]["reason"] == "loader-overlap"


@pytest.mark.parametrize("modern_pe", ["retpoline"], indirect=True)
@pytest.mark.parametrize("delta", [-129, -128, 127, 128])
def test_pe_relay_reach(tmp_path: Path, modern_pe, delta: int) -> None:
    from binary.permissions import PermissionRange
    from recompiler.pe import allocate_relay
    from recompiler.placement import Space

    data, _, base = modern_pe
    pack_into("<I", data, 0x584, 0)
    path, xml, _ = standalone_inputs(tmp_path, modern_pe)
    image = PE(path)
    exports = read_exports(path, xml, [], pe=image)
    start = base + 0x1090
    dest = start + 2 + delta
    space = Space([PermissionRange(dest, dest + 5, 5)])
    args = (image, Function("short", -1, start, 3), start, space, exports, Uplifter("x86_64", image).isa, {})
    if -128 <= delta <= 127:
        assert allocate_relay(*args) == dest
        assert not space.ranges
    else:
        with pytest.raises(ValueError, match="no safe five-byte PE relay"):
            allocate_relay(*args)


@pytest.mark.parametrize("modern_pe", ["retpoline"], indirect=True)
@pytest.mark.parametrize("field,fmt,value,reason", [
    (0x558, "Q", 0x99, "unsupported DVRT symbol"),
    (0x560, "I", 16, "invalid DVRT record length"),
    (0x560, "I", 4, "truncated DVRT page"),
    (0x564, "I", 0x1001, "invalid DVRT page"),
    (0x568, "I", 16, "invalid DVRT page"),
    (0x56c, "H", 0x8070, "unsupported DVRT fixup flags"),
    (0x564, "I", 0x2000, "outside executable code"),
    (0x56c, "H", 0x17a, "outside one file-backed section"),
])
def test_dvrt_invalid_record(tmp_path: Path, modern_pe, field: int, fmt: str, value: int, reason: str, capsys) -> None:
    data, _, _ = modern_pe
    install_dvrt(modern_pe, symbol=4, offset=0x120)
    pack_into("<" + fmt, data, field, value)
    path, xml, _ = standalone_inputs(tmp_path, modern_pe)
    assert main(["--inspect", str(path), str(xml), "spare", "--json"]) == 0
    row, = json.loads(capsys.readouterr().out)["entries"]
    assert row["hook"] is None
    assert reason in row["forced_error"]["diagnostic"]


@pytest.mark.parametrize("modern_pe", ["native-plain"], indirect=True)
@pytest.mark.parametrize("cause", ["scan", "replay", "endbr"])
def test_pe_retry_shorter_window(tmp_path: Path, modern_pe, cause: str, capsys) -> None:
    require_pe_hook_compilers()
    data, _, base = modern_pe
    entry = base + 0x1070
    data[0x270:0x27c] = bytes.fromhex("31 c0 90 90 90 e9 05 00 00 00 90 90")
    data[0x27c:0x280] = bytes.fromhex("90 90 90 c3")
    if cause == "scan":
        pack_into("<I", data, 0x890, 0x1073)
    elif cause == "endbr":
        data[0x272:0x27a] = bytes.fromhex("f3 0f 1e fa 90 90 eb 05")
    else:
        data[0x272:0x275] = bytes.fromhex("50 58 90")
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    xml.write_text(xml.read_text().replace(f'{entry+5:x}"/>', f'{entry+9:x}"/>'
                   f'<ADDRESS_RANGE START="{entry+15:x}" END="{entry+15:x}"/>'))
    source.write_text("int @spare(void) { return spare()+1; }")
    args = [str(path), str(xml), str(source)]
    assert main([*args, "--plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["hooks"][0]["relay_address"] == entry + 10
    assert plan["trampolines"]["spare"]["size"] == 7
    if cause == "replay":
        source.write_text("int @spare(void) { return 1; }")
        assert main([*args, "--plan"]) == 0
        assert "relay_address" not in json.loads(capsys.readouterr().out)["hooks"][0]


@pytest.mark.parametrize("modern_pe", ["native-plain"], indirect=True)
@pytest.mark.parametrize("condition", ["unknown", "short"])
def test_pe_relay_gap_eligibility(tmp_path: Path, modern_pe, condition: str) -> None:
    from recompiler.pe import allocate_relay
    from recompiler.placement import Space

    data, _, base = modern_pe
    entry = base + 0x1070
    data[0x270:0x27c] = bytes.fromhex("31 c0 74 07 eb 05 90 90 90 90 90 c3")
    path, xml, _ = standalone_inputs(tmp_path, modern_pe)
    image = PE(path)
    exports = read_exports(path, xml, [], pe=image)
    function = Function("spare", -1, entry, 12, alignment_gaps=((entry + 6, entry + 11),))
    lifter = Uplifter("x86_64", image)
    lifter.uplift_function(function)
    args = (image, function, entry, Space([]), exports, lifter.isa, {})
    assert allocate_relay(*args) == entry + 6
    # Vary just one piece of the verified IR without introducing a second
    # disqualifying pointer or branch into the candidate.
    if condition == "unknown":
        function.outgoing_references.append(Reference(Address.absolute(entry + 4), Address.unknown_local()))
    else:
        function.alignment_gaps = ((entry + 6, entry + 10),)
    with pytest.raises(ValueError, match="no safe five-byte PE relay"):
        allocate_relay(*args)


@pytest.mark.parametrize("modern_pe", ["native"], indirect=True)
def test_dvrt_growth_preserves_table(tmp_path: Path, modern_pe) -> None:
    data, _, _ = modern_pe
    install_dvrt(modern_pe, symbol=3, offset=4)
    # The final field of a malformed debug record aliases the DVRT block.
    # A header expansion would shift this apparent file pointer (0x400).
    pack_into("<II", data, DIRECTORIES + 6 * 8, 0x216b - 24, 28)
    original = PE(write_image(tmp_path, data))
    growth = Growth(original)
    growth.allocate(16, 16, 5)
    growth.allocate(16, 16, 4)
    with pytest.raises(ValueError, match="overlaps PE dynamic relocations"):
        growth.materialize(tmp_path / "expanded")


def rf_record(bits: int, symbol: int, header: bytes, *offsets: int) -> bytes:
    """Pack a v2 RF record with a single page of ordered fixups."""
    words = (*offsets, 0) if len(offsets) % 2 else offsets
    block = pack("<II" + "H" * len(words), 0x1000, 8 + 2 * len(words), *words)
    fmt = "<II" + ("I" if bits == 32 else "Q") + "II"
    return pack(fmt, 16 + bits // 8 + len(header), len(block), symbol, 0, 0) + header + block


def install_records(modern_pe, version: int, *records: bytes) -> None:
    data, bits, _ = modern_pe
    install_dvrt(modern_pe, symbol=1, offset=0x40, prologue=b"\x90", va=bits == 32)
    payload = b"".join(records)
    # Keep clear of the existing i386 base relocations.
    if bits == 32 and unpack_from("<I", data, OPTIONAL + 96 + 5 * 8)[0] == 0x2180:
        data[0x5e0:0x5ec] = data[0x580:0x58c]
        pack_into("<I", data, OPTIONAL + 96 + 5 * 8, 0x21e0)
    assert len(payload) <= 0x88
    pack_into("<II", data, 0x550, version, len(payload))
    data[0x558:0x558 + len(payload)] = payload


def install_rf(modern_pe, *records: bytes) -> None:
    install_records(modern_pe, 2, *records)


@pytest.mark.parametrize("modern_pe", ["i386-plain", "ehcont"], indirect=True)
@pytest.mark.parametrize("original", [True, False])
def test_rf_unrelated_hook(tmp_path: Path, modern_pe, original: bool, capsys) -> None:
    require_pe_hook_compilers()
    data, bits, base = modern_pe
    # Stateful substitution on a different function, followed by two
    # epilogue sites. The zero at the end of the first block is padding.
    prefix = bytes.fromhex("8b 04 24") if bits == 32 else bytes.fromhex("48 8b 04 24")
    data[0x240:0x244] = b"\x90" * 4
    data[0x290:0x294] = bytes.fromhex("c3 90 90 90")
    data[0x2a0:0x2a4] = bytes.fromhex("c3 90 90 90")
    data[0x270:0x276] = bytes.fromhex("b8 11 00 00 00 c3")
    install_rf(modern_pe, rf_record(bits, 1, bytes([len(prefix)]) + prefix, 0x40),
               rf_record(bits, 2, pack("<IBBHHBB", 2, 4, 3, 1, 1, 0xc3, 3), 0x90, 0xa0))
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    source.write_text("int @spare(void) { return " + ("spare()+156;" if original else "173;") + " }")
    args = [str(path), str(xml), str(source)]
    assert main(["--inspect", str(path), str(xml), "spare", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["entries"][0]["hook"] == "@"
    assert main([*args, "--plan"]) == 0
    assert json.loads(capsys.readouterr().out)["hooks"][0]["calls_original"] is original
    output = tmp_path / "hooked.exe"
    assert main([*args, "-o", str(output)]) == 0
    after = PE(output)
    assert after.read(base + 0x1070, 1) == b"\xe9"
    dynamic = after.dynamic_relocations
    assert dynamic.sites == ((base + 0x1040, base + 0x1040 + len(prefix)),
                             (base + 0x1090, base + 0x1094), (base + 0x10a0, base + 0x10a4))
    for start, end in dynamic.ranges:
        assert PE(path).read(start, end - start) == after.read(start, end - start)


@pytest.mark.parametrize("modern_pe", ["i386", "native-plain"], indirect=True)
@pytest.mark.parametrize("form", ["original", "selected", "read", "epilogue"])
def test_rf_variant_boundary(tmp_path: Path, modern_pe, form: str, capsys) -> None:
    require_pe_hook_compilers()
    data, bits, base = modern_pe
    entry = base + 0x1070
    data[0x270:0x276] = bytes.fromhex("b8 11 00 00 00 c3")
    output, receipt = tmp_path / "hooked.exe", tmp_path / "hooked.yaml"
    for overlap in (False, True):
        destination = entry - 4 + overlap if form == "read" else entry + 5 - overlap
        if form == "read":
            operand = destination if bits == 32 else destination - (base + 0x1046)
            code = b"\x8b\x05" + pack("<I", operand)
        else:
            code = b"\xe9" + pack("<i", destination - (base + 0x1045))
        nops = b"\x90" * len(code)
        data[0x240:0x240 + len(code)] = code if form == "original" else nops
        if form == "epilogue":
            record = rf_record(bits, 2, pack("<IBBHH", 1, 5, 7, 1, 0x415) + code + b"\x01", 0x40)
        else:
            record = rf_record(bits, 1, bytes([len(code)]) + (nops if form == "original" else code), 0x40)
        install_rf(modern_pe, record)
        path, xml, source = standalone_inputs(tmp_path, modern_pe)
        image = PE(path)
        dynamic = image.dynamic_relocations
        if form == "read":
            assert dynamic.accesses == ((destination, destination + 4),)
            assert dynamic.accesses[0] in image.patch_metadata.ranges
        else:
            assert destination in dynamic.targets
        source.write_text("int @@spare(void) { return 1; }")
        args = [str(path), str(xml), str(source), "-o", str(output), "-r", str(receipt)]
        if not overlap:
            assert main(args) == 0
            assert PE(output).read(entry, 1) == b"\xe9"
        else:
            for file in (output, receipt):
                file.write_bytes(b"previous")
            assert main(args) == 1
            assert "DVRT" in capsys.readouterr().err
            assert output.read_bytes() == receipt.read_bytes() == b"previous"


@pytest.mark.parametrize("modern_pe", ["i386", "native-plain"], indirect=True)
def test_rf_execute_variants(tmp_path: Path, modern_pe) -> None:
    require_pe_hook_compilers()
    data, bits, base = modern_pe
    entry = base + 0x1070
    # Both variants start just beyond the five stolen bytes. Calling the
    # original must continue at the live site in the image.
    data[0x270:0x27b] = b"\x90" * 5 + bytes.fromhex("b8 11 00 00 00 c3")
    selected = bytes.fromhex("b8 22 00 00 00")
    install_rf(modern_pe, rf_record(bits, 1, b"\x05" + selected, 0x75))
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    xml.write_text(xml.read_text().replace(f"{entry+5:x}", f"{entry+10:x}"))
    source.write_text("int @spare(void) { return spare()+1; }")
    output = tmp_path / "hooked.exe"
    assert main([str(path), str(xml), str(source), "-o", str(output)]) == 0
    image = PE(output)
    record, = image.dynamic_relocations.rf_records
    assert record.prologue == selected and record.sites == (entry + 5,)
    for enabled in (False, True):
        cpu = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_32 if bits == 32 else unicorn.UC_MODE_64)
        cpu.mem_map(base, image.image_size)
        for address, size in image.mapped_ranges():
            cpu.mem_write(address, image.read(address, size))
        if enabled:
            cpu.mem_write(record.sites[0], record.prologue)
        cpu.mem_map(0x10000, 4096)
        cpu.mem_write(0x10808, (0x10000).to_bytes(bits // 8, "little"))
        cpu.reg_write(unicorn.x86_const.UC_X86_REG_ESP if bits == 32 else UC_X86_REG_RSP, 0x10808)
        cpu.emu_start(entry, 0x10000, count=64)
        assert cpu.reg_read(UC_X86_REG_EAX) == (35 if enabled else 18)


@pytest.mark.parametrize("modern_pe", ["i386-plain", "native"], indirect=True)
def test_rf_selectors(tmp_path: Path, modern_pe) -> None:
    data, bits, base = modern_pe
    offsets = (0, 0x40, 0x50, 0x60, 0x90)
    for offset in offsets:
        data[0x200 + offset:0x204 + offset] = b"\x90" * 4
    # Three bits per site. Selector 4 straddles the byte boundary.
    header = (pack("<IBBHHHHH", 5, 4, 4, 4, 0x112, 1, 1, 0x112)
              + bytes.fromhex("eb 20 c3 00 c3 00 eb 30") + pack("<H", 0 | 2 << 3 | 4 << 6 | 1 << 9 | 3 << 12))
    install_rf(modern_pe, rf_record(bits, 2, header, *offsets))
    image = PE(write_image(tmp_path, data))
    image.require_rewritable()
    dynamic = image.dynamic_relocations
    record, = dynamic.rf_records
    assert not dynamic.unsupported
    assert record.sites == tuple(base + 0x1000 + i for i in offsets)
    assert record.selectors == (0, 2, 4, 1, 3)
    assert [b.value for b in record.branches] == [b"\xeb ", b"\xc3\0", b"\xc3\0", b"\xeb0"]
    assert dynamic.targets == {base + 0x1000 + i for i in (
        4, 0x44, 0x54, 0x64, 0x94, 0x22, 0x23, 0x24, 0x82, 0x83, 0x84, 0xc2, 0xc3, 0xc4,
    )}
    assert dynamic.targets <= image.patch_metadata.targets


@pytest.mark.parametrize("modern_pe", ["native-plain"], indirect=True)
@pytest.mark.parametrize("header,offsets,reason", [
    (b"\0", (0x40,), "truncated DVRT v2"),
    (pack("<IBBH", 2, 1, 0, 0), (0x40,), "epilogue count"),
    (pack("<IBBH", 1, 0, 0, 0), (0x40,), "byte length"),
    (pack("<IBBH", 1, 1, 1, 1) + b"\x01\x00", (0x40,), "descriptor stride"),
    (pack("<IBBHH", 1, 1, 2, 1, 1), (0x40,), "bitmap length"),
    (pack("<IBBHHB", 1, 1, 2, 1, 0x1001, 1), (0x40,), "descriptor fields"),
    (pack("<IBBHHB", 1, 1, 2, 1, 0, 1), (0x40,), "descriptor fields"),
    (pack("<IBBHHB", 1, 1, 2, 1, 2, 1), (0x40,), "descriptor fields"),
    (pack("<IBBHHB", 1, 2, 2, 1, 0x122, 1), (0x40,), "descriptor fields"),
    (pack("<IBBHHB", 1, 4, 2, 1, 0x314, 1), (0x40,), "descriptor fields"),
    (pack("<IBBHHB", 1, 1, 2, 1, 0x11, 1), (0x40,), "descriptor fields"),
    (pack("<IBBHHHB", 1, 1, 2, 2, 1, 1, 3), (0x40,), "branch selector"),
    (pack("<IBBHHB", 1, 1, 2, 1, 1, 2), (0x40,), "bitmap padding"),
    (pack("<IBBH", 2, 4, 0, 0), (0x40, 0x43), "overlapping DVRT RF"),
    (pack("<IBBH", 1, 1, 0, 0), (0x1040,), "RF fixup flags"),
    (pack("<IBBH", 2, 1, 0, 0), (0x40, 0, 0x50), "alignment word"),
])
def test_rf_malformed(tmp_path: Path, modern_pe, header: bytes, offsets: tuple[int, ...], reason: str) -> None:
    data, bits, _ = modern_pe
    install_rf(modern_pe, rf_record(bits, 2, header, *offsets))
    with pytest.raises(ValueError, match=reason):
        PE(write_image(tmp_path, data)).require_rewritable()


@pytest.mark.parametrize("modern_pe", ["i386"], indirect=True)
def test_rf_relocated_record(tmp_path: Path, modern_pe) -> None:
    data, bits, _ = modern_pe
    install_rf(modern_pe, rf_record(bits, 1, b"\x01\x90", 0x40))
    pack_into("<IIHH", data, 0x5e0, 0x2000, 12, 0x3150, 0)
    with pytest.raises(ValueError, match="base relocation overlaps DVRT"):
        PE(write_image(tmp_path, data)).require_rewritable()


@pytest.mark.parametrize("modern_pe", ["native-plain"], indirect=True)
@pytest.mark.parametrize("symbol,header,reason", [
    (1, b"\x02\xff\xe0", "unresolved DVRT transfer"),
    (1, b"\x02\x8b\x00", "unbounded DVRT memory"),
    (1, bytes.fromhex("03 8b 04 04"), "unbounded DVRT memory"),
    (1, bytes.fromhex("07 64 8b 05 00 00 00 00"), "unbounded DVRT memory"),
    (1, bytes.fromhex("01 d7"), "unbounded DVRT memory"),
    (1, bytes.fromhex("04 65 8b 04 24"), "unbounded DVRT memory"),
    (1, b"\x01\xe9", "incomplete DVRT instruction"),
    (2, pack("<IBBHHBB", 1, 2, 3, 1, 0x112, 0xeb, 1), "unsupported DVRT branch value"),
    (2, pack("<IBBHHBBB", 1, 2, 4, 1, 1, 0xc3, 0x90, 1), "unsupported DVRT branch value"),
    (2, pack("<IBBHHBB", 1, 2, 3, 1, 1, 0xeb, 1), "undecodable DVRT branch"),
    (2, pack("<IBBHHBBB", 1, 2, 4, 1, 2, 0xeb, 0, 1), "unverified DVRT branch displacement"),
    (2, pack("<IBBHHB", 1, 2, 2, 1, 1, 1), "unverified DVRT branch displacement"),
])
def test_rf_unverified(tmp_path: Path, modern_pe, symbol: int, header: bytes, reason: str, capsys) -> None:
    require_pe_hook_compilers()
    data, bits, _ = modern_pe
    data[0x240:0x247] = b"\x90" * 7
    install_rf(modern_pe, rf_record(bits, symbol, header, 0x40))
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    source.write_text("int @@spare(void) { return 1; }")
    output, receipt = tmp_path / "out.exe", tmp_path / "out.yaml"
    for file in (output, receipt):
        file.write_bytes(b"previous")
    assert main([str(path), str(xml), str(source), "-o", str(output), "-r", str(receipt)]) == 1
    assert reason in capsys.readouterr().err
    assert output.read_bytes() == receipt.read_bytes() == b"previous"


@pytest.mark.parametrize("modern_pe", ["native-plain"], indirect=True)
@pytest.mark.parametrize("kind", ["entry", "fallthrough", "lea", "descriptor", "no-branches"])
def test_rf_entry_target(tmp_path: Path, modern_pe, kind: str, capsys) -> None:
    data, bits, base = modern_pe
    data[0x240:0x246] = b"\x90" * 6
    data[0x26e:0x270] = b"\x90\x90"
    data[0x270:0x276] = bytes.fromhex("b8 11 00 00 00 c3")
    if kind == "entry":
        record = rf_record(bits, 1, b"\x02\xeb\x2e", 0x40)
    elif kind == "fallthrough":
        record = rf_record(bits, 1, b"\x02\x31\xc0", 0x6e)
    elif kind == "lea":
        record = rf_record(bits, 1, bytes.fromhex("06 8d 05 2a 00 00 00"), 0x40)
    elif kind == "descriptor":
        data[0x240:0x242] = b"\xeb\x2c"
        record = rf_record(bits, 2, pack("<IBBHHB", 1, 4, 2, 1, 0x112, 1), 0x40)
    else:
        record = rf_record(bits, 2, pack("<IBBH", 1, 2, 0, 0), 0x6e)
    install_rf(modern_pe, record)
    path, xml, _ = standalone_inputs(tmp_path, modern_pe)
    assert base + 0x1070 in PE(path).dynamic_relocations.targets
    assert main(["--inspect", str(path), str(xml), "spare", "--json"]) == 0
    row, = json.loads(capsys.readouterr().out)["entries"]
    assert row["hook"] is None and row["forced_error"]["reason"] == "entry-reference"


@pytest.mark.parametrize("modern_pe", ["native-plain"], indirect=True)
@pytest.mark.parametrize("kind", ["bit-index", "internal", "external", "pointer", "epilogue", "switch"])
def test_rf_ambiguous_reference(tmp_path: Path, modern_pe, kind: str, capsys) -> None:
    require_pe_hook_compilers()
    data, bits, base = modern_pe
    data[0x240:0x247] = b"\x90" * 7
    data[0x270:0x276] = bytes.fromhex("b8 11 00 00 00 c3")
    if kind == "bit-index":
        # A register bit index can select a later word than the encoded base.
        selected = bytes.fromhex("0f a3 05 25 00 00 00")
    else:
        # The branch enters the immediate of a MOV in the selected form.
        selected = bytes.fromhex("90 90 b8 eb 2c 00 00")
        if kind == "internal":
            selected = b"\xeb\x01" + selected[2:]
        elif kind == "pointer":
            pack_into("<I", data, 0x890, 0x1043)
        elif kind != "switch":
            data[0x230:0x232] = bytes.fromhex("eb 11")
    if kind == "epilogue":
        record = rf_record(bits, 2, pack("<IBBH", 1, 7, 0, 0), 0x40)
    else:
        record = rf_record(bits, 1, b"\x07" + selected, 0x40)
    install_rf(modern_pe, record)
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    if kind == "switch":
        address = base + 0x1043
        xml.write_text(xml.read_text().replace("</FUNCTIONS>",
            f'<FUNCTION NAME="caseD_0" ENTRY_POINT="{address:x}">'
            f'<ADDRESS_RANGE START="{address:x}" END="{address:x}"/></FUNCTION></FUNCTIONS>'))
    if kind != "bit-index":
        assert base + 0x1043 in PE(path).dynamic_relocations.interiors
    source.write_text("int @@spare(void) { return 1; }")
    output, receipt = tmp_path / "hooked.exe", tmp_path / "hooked.yaml"
    for file in (output, receipt):
        file.write_bytes(b"previous")
    assert main([str(path), str(xml), str(source), "-o", str(output), "-r", str(receipt)]) == 1
    reason = "unbounded DVRT memory" if kind == "bit-index" else "DVRT instruction interior"
    assert reason in capsys.readouterr().err
    assert output.read_bytes() == receipt.read_bytes() == b"previous"


def override_entry(original: int, alternatives: tuple[int, ...], *fixups: int, bdd: int = 0) -> bytes:
    words = (*fixups, 0) if len(fixups) % 2 else fixups
    block = pack("<II" + "H" * len(words), 0x1000, 8 + len(words) * 2, *words) if words else b""
    return pack("<IIII" + "I" * len(alternatives), original, bdd, 4 * len(alternatives), len(block),
                *alternatives) + block


def install_override(modern_pe, entries: bytes, *, version: int = 1, diagrams: int = 1) -> None:
    _, bits, _ = modern_pe
    # Model the version-one decision graph in Windows 10.0.28000.3779 kernelbase.dll.
    diagram = pack("<IIHHIHHIHHI", 1, 24, 2, 1, 322, 1, 1, 0, 0, 0, 0)
    payload = pack("<I", len(entries)) + entries + diagram * diagrams
    symbol = "I" if bits == 32 else "Q"
    if version == 1:
        record = pack("<" + symbol + "I", 7, len(payload))
    else:
        record = pack("<II" + symbol + "II", 16 + bits // 8, len(payload), 7, 0, 0)
    install_records(modern_pe, version, record + payload)


@pytest.mark.parametrize("modern_pe", ["i386-plain", "native", "ehcont", "retpoline"], indirect=True)
@pytest.mark.parametrize("version", [1, 2])
def test_dvrt_override_hook(tmp_path: Path, modern_pe, version: int, capsys) -> None:
    require_pe_hook_compilers()
    data, _, base = modern_pe
    data[0x270:0x276] = bytes.fromhex("b8 11 00 00 00 c3")
    data[0x290:0x295] = b"\xe9" + pack("<i", 0x1040 - 0x1095)
    install_override(modern_pe, override_entry(0x1040, (0x1040, 0x1060), 0x1091), version=version)
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    source.write_text("int @spare(void) { return spare() + 1; }")
    assert main(["--inspect", str(path), str(xml), "spare", "--json"]) == 0
    row, = json.loads(capsys.readouterr().out)["entries"]
    assert row["hook"] == "@"
    image = PE(path)
    dynamic = image.dynamic_relocations
    assert dynamic.targets == {base + 0x1040, base + 0x1060}
    assert dynamic.sites == ((base + 0x1091, base + 0x1095),)
    assert dynamic.targets <= image.patch_metadata.targets
    output = tmp_path / "hook.exe"
    assert main([str(path), str(xml), str(source), "-o", str(output)]) == 0
    result = PE(output)
    assert result.read(base + 0x1070, 1) == b"\xe9"
    assert result.dynamic_relocations == dynamic
    for lo, hi in dynamic.ranges:
        assert image.read(lo, hi - lo) == result.read(lo, hi - lo)


@pytest.mark.parametrize("modern_pe", ["i386", "native-plain"], indirect=True)
@pytest.mark.parametrize("kind", ["original", "alternative", "rel32"])
def test_dvrt_override_boundary(tmp_path: Path, modern_pe, kind: str, capsys) -> None:
    require_pe_hook_compilers()
    data, _, base = modern_pe
    entry = base + 0x1070
    data[0x270:0x276] = bytes.fromhex("b8 11 00 00 00 c3")
    output, receipt = tmp_path / "out.exe", tmp_path / "out.yaml"
    for overlap in (False, True):
        original = 0x1075 - overlap if kind == "original" else 0x1040
        alternative = 0x1075 - overlap if kind == "alternative" else 0x1060
        site = 0x106c + overlap if kind == "rel32" else 0x1091
        install_override(modern_pe, override_entry(original, (0x1050, alternative), site))
        path, xml, source = standalone_inputs(tmp_path, modern_pe)
        source.write_text("int @@spare(void) { return 1; }")
        args = [str(path), str(xml), str(source), "-o", str(output), "-r", str(receipt)]
        if not overlap:
            assert main(args) == 0
            assert PE(output).read(entry, 1) == b"\xe9"
        else:
            output.write_bytes(b"previous binary")
            receipt.write_bytes(b"previous receipt")
            assert main(args) == 1
            reason = "overlaps PE loader bytes" if kind == "rel32" else "DVRT reference"
            assert reason in capsys.readouterr().err
            assert output.read_bytes() == b"previous binary"
            assert receipt.read_bytes() == b"previous receipt"


@pytest.mark.parametrize("modern_pe", ["native-plain"], indirect=True)
def test_dvrt_override_multiple(tmp_path: Path, modern_pe) -> None:
    data, _, base = modern_pe
    entries = (override_entry(0x1040, (0x1040,), 0x1000, 0x1091)
               + override_entry(0x1050, (0x1060,), bdd=32))
    install_override(modern_pe, entries, diagrams=2)
    dynamic = PE(write_image(tmp_path, data)).dynamic_relocations
    assert not dynamic.unsupported
    assert dynamic.targets == {base + rva for rva in (0x1040, 0x1050, 0x1060)}
    assert dynamic.sites == ((base + 0x1000, base + 0x1004), (base + 0x1091, base + 0x1095))


@pytest.mark.parametrize("modern_pe", ["native-plain"], indirect=True)
@pytest.mark.parametrize("version", [1, 2])
def test_dvrt_override_mixed(tmp_path: Path, modern_pe, version: int) -> None:
    data, bits, base = modern_pe
    install_override(modern_pe, override_entry(0x1040, (0x1050,), 0x1091), version=version)
    size, = unpack_from("<I", data, 0x554)
    record = bytes(data[0x558:0x558 + size])
    if version == 1:
        extra = pack("<QIIIHH", 5, 12, 0x1000, 12, 0x120, 0x130)
        additional = ((base + 0x1120, base + 0x1125), (base + 0x1130, base + 0x1135))
    else:
        extra = rf_record(bits, 1, b"\x02\xeb\x0e", 0x60)
        additional = ((base + 0x1060, base + 0x1062),)
    install_records(modern_pe, version, record, extra)
    dynamic = PE(write_image(tmp_path, data)).dynamic_relocations
    assert not dynamic.unsupported
    assert dynamic.sites == tuple(sorted((*additional, (base + 0x1091, base + 0x1095))))
    expected = {base + 0x1040, base + 0x1050}
    if version == 2:
        expected.update((base + 0x1062, base + 0x1070))
    assert dynamic.targets == expected


@pytest.mark.parametrize("modern_pe", ["retpoline"], indirect=True)
@pytest.mark.parametrize("field,value,reason", [
    ("outer-length", 2, "truncated DVRT function override header"),
    ("size", 0, "function override size"),
    ("size", 68, "function override size"),
    ("size", 4, "function override entry"),
    ("original", 0x2000, "override target outside executable code"),
    ("alternative", 0x2000, "override target outside executable code"),
    ("offset", 8, "BDD offset"),
    ("rvas", 0, "override RVA"),
    ("rvas", 3, "override RVA"),
    ("blocks", 16, "override RVA"),
    ("blocks", 4, "truncated DVRT override page"),
    ("page", 0x1001, "invalid DVRT override page"),
    ("page-size", 8, "invalid DVRT override page"),
    ("page-size", 10, "invalid DVRT override page"),
    ("page-size", 16, "invalid DVRT override page"),
    ("type", 0x2091, "unsupported DVRT override relocation type"),
    ("type", 0x117d, "outside one file-backed section"),
    ("outer-length", 40, "truncated DVRT override BDD header"),
    ("bdd-version", 2, "BDD version or size"),
    ("bdd-size", 0, "BDD version or size"),
    ("bdd-size", 23, "BDD version or size"),
    ("bdd-size", 32, "BDD version or size"),
])
def test_dvrt_override_invalid(tmp_path: Path, modern_pe, field: str, value: int, reason: str, capsys) -> None:
    data, _, _ = modern_pe
    install_override(modern_pe, override_entry(0x1040, (0x1060,), 0x1091))
    fields = {"outer-length": -4, "size": 0, "original": 4, "offset": 8, "rvas": 12, "blocks": 16,
              "alternative": 20, "page": 24, "page-size": 28, "type": 32, "bdd-version": 36, "bdd-size": 40}
    pack_into("<I", data, 0x564 + fields[field], value)
    if field == "bdd-size" and not value:
        # End the record at the empty graph. Extra bytes would look like
        # another invalid header even if zero-sized graphs were accepted.
        pack_into("<I", data, 0x554, 12 + 44)
        pack_into("<I", data, 0x560, 44)
    path, xml, _ = standalone_inputs(tmp_path, modern_pe)
    assert main(["--inspect", str(path), str(xml), "spare", "--json"]) == 0
    row, = json.loads(capsys.readouterr().out)["entries"]
    assert row["hook"] is None
    assert reason in row["forced_error"]["diagnostic"]


@pytest.mark.parametrize("modern_pe", ["i386-plain", "ehcont"], indirect=True)
def test_dvrt_override_execute(tmp_path: Path, modern_pe) -> None:
    require_pe_hook_compilers()
    data, bits, base = modern_pe
    entry = base + 0x1070
    data[0x240:0x246] = bytes.fromhex("b8 11 00 00 00 c3")
    data[0x260:0x266] = bytes.fromhex("b8 22 00 00 00 c3")
    # The trampoline must return to the original tail jump, whose REL32
    # operand Windows can update after mapping the image.
    data[0x275:0x27a] = b"\xe9" + pack("<i", 0x1040 - 0x107a)
    install_override(modern_pe, override_entry(0x1040, (0x1060,), 0x1076))
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    xml.write_text(xml.read_text().replace(f"{entry+5:x}", f"{entry+9:x}"))
    source.write_text("int @spare(void) { return spare()+1; }")
    output = tmp_path / "hooked.exe"
    assert main([str(path), str(xml), str(source), "-o", str(output)]) == 0
    result = PE(output)
    assert result.read(entry + 5, 5) == data[0x275:0x27a]
    (start, end), = result.dynamic_relocations.sites
    for selected, expected in ((False, 18), (True, 35)):
        cpu = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_32 if bits == 32 else unicorn.UC_MODE_64)
        cpu.mem_map(base, result.image_size)
        for address, length in result.mapped_ranges():
            cpu.mem_write(address, result.read(address, length))
        if selected:
            cpu.mem_write(start, pack("<i", base + 0x1060 - end))
        cpu.mem_map(0x10000, 4096)
        cpu.mem_write(0x10808, (0x10000).to_bytes(bits // 8, "little"))
        cpu.reg_write(unicorn.x86_const.UC_X86_REG_ESP if bits == 32 else UC_X86_REG_RSP, 0x10808)
        cpu.emu_start(entry, 0x10000, count=64)
        assert cpu.reg_read(UC_X86_REG_EAX) == expected


@pytest.mark.parametrize("modern_pe", ["native-plain"], indirect=True)
def test_dvrt_override_targets_only(tmp_path: Path, modern_pe, capsys) -> None:
    data, _, base = modern_pe
    pack_into("<H", data, OPTIONAL + 68, 3)
    install_override(modern_pe, override_entry(0x1040, (0x1070,)))
    path, xml, _ = standalone_inputs(tmp_path, modern_pe)
    image = PE(path)
    assert not image.dynamic_relocations.sites
    assert image.dynamic_relocations.targets == {base + 0x1040, base + 0x1070}
    assert image.requires_new_sections
    assert main(["--inspect", str(path), str(xml), "spare", "--json"]) == 0
    row, = json.loads(capsys.readouterr().out)["entries"]
    assert row["hook"] is None and "DVRT reference" in row["forced_error"]["diagnostic"]


@pytest.mark.parametrize("modern_pe", ["i386"], indirect=True)
def test_dvrt_override_relocated_table(tmp_path: Path, modern_pe) -> None:
    data, _, _ = modern_pe
    install_override(modern_pe, override_entry(0x1040, (0x1060,), 0x1091))
    pack_into("<IIHH", data, 0x5e0, 0x2000, 12, 0x3150, 0)
    with pytest.raises(ValueError, match="base relocation overlaps DVRT"):
        PE(write_image(tmp_path, data)).require_rewritable()


@pytest.mark.parametrize("modern_pe", ["ehcont"], indirect=True)
def test_dvrt_override_virtual_target(tmp_path: Path, modern_pe) -> None:
    data, _, _ = modern_pe
    pack_into("<I", data, SECTIONS + 8, 0x300)
    install_override(modern_pe, override_entry(0x1040, (0x1200,), 0x1091))
    assert "outside one file-backed section" in PE(write_image(tmp_path, data)).dynamic_relocations.unsupported


@pytest.mark.parametrize("modern_pe", ["native-plain"], indirect=True)
def test_dvrt_override_extended_header(tmp_path: Path, modern_pe) -> None:
    data, _, _ = modern_pe
    install_override(modern_pe, override_entry(0x1040, (0x1060,), 0x1091), version=2)
    size, = unpack_from("<I", data, 0x554)
    record = bytes(data[0x558:0x558 + size])
    install_records(modern_pe, 2, pack("<I", 28) + record[4:24] + bytes(4) + record[24:])
    with pytest.raises(ValueError, match="unsupported DVRT v2 header"):
        PE(write_image(tmp_path, data)).require_rewritable()


@pytest.mark.parametrize("modern_pe", ["native-plain"], indirect=True)
def test_dvrt_override_misaligned_page(tmp_path: Path, modern_pe) -> None:
    data, _, _ = modern_pe
    entries = pack("<IIIII", 0x1040, 0, 4, 14, 0x1060) + pack("<IIHHH", 0x1000, 14, 0x1091, 0x1095, 0x1099)
    install_override(modern_pe, entries)
    assert "invalid DVRT override page" in PE(write_image(tmp_path, data)).dynamic_relocations.unsupported


@pytest.mark.parametrize("modern_pe", ["i386-plain"], indirect=True)
@pytest.mark.parametrize("rva", [OPTIONAL + 56, 0x2150, 0x3000])
def test_dvrt_override_loader_overlap(tmp_path: Path, modern_pe, rva: int, capsys) -> None:
    require_pe_hook_compilers()
    data, _, _ = modern_pe
    install_override(modern_pe, override_entry(0x1040, (0x1060,), 0x1000 | (rva & 0xfff)))
    pack_into("<I", data, 0x560 + 24, rva & ~0xfff)
    path, xml, source = standalone_inputs(tmp_path, modern_pe)
    source.write_text("int @@spare(void) { return 1; }")
    output, receipt = tmp_path / "output.exe", tmp_path / "output.yaml"
    for file in (output, receipt):
        file.write_bytes(b"previous")
    assert main([str(path), str(xml), str(source), "-o", str(output), "-r", str(receipt)]) == 1
    assert "DVRT" in capsys.readouterr().err
    assert output.read_bytes() == receipt.read_bytes() == b"previous"


@pytest.mark.parametrize("modern_pe", ["native-plain"], indirect=True)
def test_dvrt_override_overlapping_fields(tmp_path: Path, modern_pe) -> None:
    data, _, _ = modern_pe
    for gap in (4, 3):
        install_override(modern_pe, override_entry(0x1040, (0x1060,), 0x1091, 0x1091 + gap))
        reason = PE(write_image(tmp_path, data)).dynamic_relocations.unsupported
        assert ("overlapping DVRT override" in reason) == (gap < 4)
