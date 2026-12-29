"""Exercise PE mapping and loader metadata without requiring a cross compiler."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from struct import pack_into, unpack_from

import pytest
import unicorn
from unicorn.x86_const import UC_X86_REG_EAX, UC_X86_REG_RIP, UC_X86_REG_RSP
import yaml

import codezip
from binary.binary import Binary
from binary.pe import PE
from ir import Address, Function, Reference
from parsers.base import ParseResult
from recr import HookError, _hook, _trampoline_at, main
from recompiler.exports import read_exports
from recompiler.growth import Growth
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
