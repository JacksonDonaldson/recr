"""Tests for the command-line pipeline wiring."""

from __future__ import annotations

from pathlib import Path
import shutil
import struct
import subprocess

import pytest
import yaml

import gpu
from binary.binary import Binary
from binary.permissions import PermissionRange
from codezip import _render_receipt, build_arg_parser, main, run_pipeline
from input_parser import parse_re_file
from ir import Address, FreeSpace, Reference
from isa import create_isa
from uplifter import Uplifter

SHARED_BLOCK = bytes.fromhex("897dfc8b45fc01c083c00389c7c3")
MIX_CALLERS = ("mix_a", "mix_b", "mix_c")
TAIL_PAIRS = (("reverse_bits", "popcount"), ("count_bytes", "checksum"), ("max_array", "sum_array"))


@pytest.fixture(scope="module")
def sample_ranges(sample_xml: Path) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Expected ranges from the input functions and the known shared expression."""
    functions = {f.name: f for f in parse_re_file(str(sample_xml)).functions}
    # The startup call is indirect. Its continuation can resume through
    # HLT and the alignment NOPs to the first static PIE helper. That
    # helper ends in RET, so later helpers have no incoming fallthrough.
    helpers = sorted(
        (f.start_address, f.length) for f in functions.values()
        if f.name.startswith("_dl_relocate_static_pie")
    )
    freed = helpers[1:]
    unused = functions["unreferenced_function"]
    shared_size = len(SHARED_BLOCK)
    modified = [(unused.start_address, shared_size)]
    freed.append((unused.start_address + shared_size, unused.length - shared_size))

    # The five-byte outline call returns to a short jump. Its target is
    # the reordered MOV ESI,imm32 just before the pinned helper call.
    gap = 0xC + 5 + 2
    resume = 0xC + shared_size - 1
    for name in MIX_CALLERS:
        caller = functions[name]
        modified.append((caller.start_address, gap))
        freed.append((caller.start_address + gap, resume - gap))
        modified.append((caller.start_address + resume, caller.length - resume))
    # A short jump replaces the five-byte return sequence at each second site.
    for name, _ in TAIL_PAIRS:
        caller = functions[name]
        modified.append((caller.start_address, caller.length - 3))
        freed.append((caller.start_address + caller.length - 3, 3))
    return sorted(freed), sorted(modified)


@pytest.fixture(scope="module")
def expected_receipt(sample_ranges) -> dict:
    freed, modified = sample_ranges
    return {
        "freed": [{"address": address, "length": length, "permissions": "rx"} for address, length in freed],
        "modified": [{"address": address, "length": length} for address, length in modified],
    }


def test_parser_defaults() -> None:
    parser = build_arg_parser()
    args = parser.parse_args(["sample.bin", "sample.yaml"])

    assert args.output is None
    assert args.receipt is None
    assert args.verbose is False
    assert args.report_outline_matches is False


def test_verbose_flags_are_accepted() -> None:
    parser = build_arg_parser()

    assert parser.parse_args(["sample.bin", "sample.xml", "-v"]).verbose is True
    assert (
        parser.parse_args(["sample.bin", "sample.xml", "--verbose"]).verbose
        is True
    )


def test_outline_report_flag_is_accepted() -> None:
    parser = build_arg_parser()

    args = parser.parse_args(
        ["sample.bin", "sample.yaml", "--report-outline-matches"]
    )

    assert args.report_outline_matches is True


def test_receipt_takes_a_path() -> None:
    parser = build_arg_parser()

    args = parser.parse_args(
        ["sample.bin", "sample.xml", "--receipt", "receipt.yaml"]
    )

    assert args.receipt == Path("receipt.yaml")


def test_pipeline_writes_binary_with_free_space_filled(
    capsys, sample_elf: Path, sample_xml: Path, sample_ranges, tmp_path: Path
) -> None:
    output = tmp_path / "sample.codezip"

    result = main(
        [str(sample_elf), str(sample_xml), "--verbose", "-o", str(output)]
    )

    assert result == 0
    freed, modified = sample_ranges
    binary = Binary(sample_elf)
    assert f"function main @ {binary.symbol_address('main'):#x}" in capsys.readouterr().out

    original = sample_elf.read_bytes()
    actual = output.read_bytes()
    assert len(actual) == len(original)

    expected = bytearray(original)
    for address, size in freed:
        offset = binary.virtual_to_file(address)
        expected[offset : offset + size] = b"\xff" * size

    # Everything outside the rewritten live-code ranges must match the
    # original apart from the freed ranges.
    modified_offsets: set[int] = set()
    for address, size in modified:
        offset = binary.virtual_to_file(address)
        modified_offsets.update(range(offset, offset + size))
    for index, expected_byte in enumerate(expected):
        if index not in modified_offsets:
            assert actual[index] == expected_byte

    # The shared block starts with the extracted expression and ends in ret.
    unused_address = binary.symbol_address("unreferenced_function")
    assert unused_address is not None
    shared_offset = binary.virtual_to_file(unused_address)
    assert (
        actual[shared_offset : shared_offset + len(SHARED_BLOCK)]
        == SHARED_BLOCK
    )

    # Each caller keeps its frame and replaces the expression with a call.
    for name in MIX_CALLERS:
        address = binary.symbol_address(name)
        offset = binary.virtual_to_file(address)
        call = actual[offset + 0xC : offset + 0x11]
        assert call[0] == 0xE8
        assert address + 0x11 + int.from_bytes(call[1:], "little", signed=True) == unused_address
        assert actual[offset + 0x11:offset + 0x13] == bytes.fromhex("eb06")
        assert actual[offset + 0x19:offset + 0x1E] == original[offset + 0x17:offset + 0x1C]
        assert actual[offset + 0x1E:offset + 0x25] == original[offset + 0x1E:offset + 0x25]

    functions = {f.name: f for f in parse_re_file(str(sample_xml)).functions}
    for source, retained in TAIL_PAIRS:
        src, dst = functions[source], functions[retained]
        pc = src.start_address + src.length - 5
        target = dst.start_address + dst.length - 5
        offset = binary.virtual_to_file(pc)
        assert actual[offset:offset + 2] == struct.pack("Bb", 0xeb, target - pc - 2)
        assert binary.read(pc, 5) == binary.read(target, 5)


def test_outline_report_prints_matches_and_exits(
    capsys, sample_elf: Path, sample_xml: Path, tmp_path: Path
) -> None:
    output = tmp_path / "sample.codezip"

    result = main(
        [
            str(sample_elf),
            str(sample_xml),
            "-o",
            str(output),
            "--report-outline-matches",
        ]
    )

    assert result == 1
    assert not output.exists()

    stdout = capsys.readouterr().out
    assert "profitable basic-block match(es)" in stdout
    assert "match 1:" in stdout
    assert "shared instructions:" in stdout
    assert "source blocks:" in stdout


@pytest.mark.parametrize(("segment_type", "expected"), [
    pytest.param(0, "0 profitable basic-block match(es)", id="no-unwind-header"),
    pytest.param(0x6474E550, "outlining skipped: unable to recover ELF unwind ranges", id="gnu-eh-frame"),
])
def test_outline_report_sectionless_aarch64(tmp_path: Path, capsys, segment_type: int, expected: str) -> None:
    binary, export, output, receipt = (tmp_path / name for name in ("in", "in.yaml", "out", "receipt"))
    # The same RET with a PT_NULL or PT_GNU_EH_FRAME program header and no section table.
    ident = b"\x7fELF\x02\x01\x01" + bytes(9)
    header = struct.pack("<HHIQQQIHHHHHH", 2, 183, 1, 0x1000, 64, 0, 0, 64, 56, 2, 0, 0, 0)
    load = struct.pack("<IIQQQQQQ", 1, 5, 176, 0x1000, 0x1000, 8, 8, 4)
    extra = struct.pack("<IIQQQQQQ", segment_type, 4, 180, 0x1004, 0x1004, 4, 4, 4)
    binary.write_bytes(ident + header + load + extra + bytes.fromhex("c0035fd6 01ffffff"))
    export.write_text("isa: aarch64\nfunctions:\n  entry: {start_address: 0x1000, file_offset: 176, length: 4}\n")
    output.write_bytes(b"prior binary")
    receipt.write_bytes(b"prior receipt")

    assert main([str(binary), str(export), "--report-outline-matches", "-o", str(output), "-r", str(receipt)]) == 1
    assert capsys.readouterr().out.strip() == expected
    assert output.read_bytes() == b"prior binary"
    assert receipt.read_bytes() == b"prior receipt"


def _check_rip_loads(data: bytes, base: int, start: int, values: tuple[int, ...]) -> None:
    import unicorn
    from unicorn import x86_const as x86

    cpu = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64)
    cpu.mem_map(base, 4096)
    cpu.mem_write(base, data)
    cpu.mem_write(base + 4088, struct.pack("<Q", base))
    cpu.reg_write(x86.UC_X86_REG_RSP, base + 4088)
    cpu.emu_start(base + start, base, count=10)
    assert cpu.reg_read(x86.UC_X86_REG_RIP) == base
    assert cpu.reg_read(x86.UC_X86_REG_RSP) == base + 4096
    registers = (x86.UC_X86_REG_RAX, x86.UC_X86_REG_RCX, x86.UC_X86_REG_RDX,
                 x86.UC_X86_REG_RSI, x86.UC_X86_REG_RDI)
    assert tuple(map(cpu.reg_read, registers)) == values


@pytest.mark.parametrize("base,same_target", [
    (0x400000, True), (0x90000000, True), (0x140000000, True), (0x90000000, False),
])
def test_outline_rip_relative_loads(tmp_path: Path, capsys, base: int, same_target: bool) -> None:
    binary, export, output, receipt = (tmp_path / name for name in ("in", "in.yaml", "out", "receipt"))
    image = bytearray(4096)
    image[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<HHIQQQIHHHHHH", image, 16, 2, 62, 1, base + 0x100, 64, 0, 0, 64, 56, 1, 0, 0, 0)
    struct.pack_into("<IIQQQQQQ", image, 64, 1, 5, 0, base, base, 4096, 4096, 4096)
    values = (11, 22, 33, 44, 55)
    struct.pack_into("<5Q", image, 0x800, *values)

    def loads(start: int) -> bytes:
        return b"".join(
            struct.pack("<BBBi", 0x48, 0x8b, modrm, 0x800 + 8 * i - (start + 7 * (i + 1)))
            for i, modrm in enumerate((0x05, 0x0d, 0x15, 0x35, 0x3d))
        ) + b"\xc3"

    # The ELF entry stays fixed. The pointer table keeps both other copies live.
    sites = (0x200, 0x300)
    struct.pack_into("<QQ", image, 0x700, *(base + start for start in sites))
    bodies = {start: loads(start) for start in (0x100, *sites)}
    if not same_target:
        # Identical machine code now reads a different array at base + 0x900.
        bodies[0x300] = bodies[0x200]
        struct.pack_into("<5Q", image, 0x900, *reversed(values))
    bodies[0x500] = b"\x90" * 127 + b"\xc3"
    for start, body in bodies.items():
        image[start:start + len(body)] = body
    binary.write_bytes(image)
    export.write_text(yaml.safe_dump({"isa": "x86_64", "functions": {
        f"f{start:x}": dict(start_address=base + start, file_offset=start, length=len(body))
        for start, body in bodies.items()
    }}))
    args = [str(binary), str(export), "-o", str(output), "-r", str(receipt)]
    assert main([*args, "--report-outline-matches"]) == 1
    report = capsys.readouterr().out
    assert f"{int(same_target)} profitable basic-block match(es)" in report
    if same_target:
        assert "0x23 shared bytes, estimated 0x18 bytes saved" in report
    assert main(args) == 0
    rewritten = output.read_bytes()
    assert len(rewritten) == len(image)
    freed = sum(item["length"] for item in yaml.safe_load(receipt.read_text())["freed"])
    if same_target:
        assert freed == 152
        assert rewritten[0x100:0x124] == loads(0x100)
        assert rewritten[0x500:0x524] == loads(0x500)
        for start in sites:
            assert rewritten[start:start + 6] == struct.pack("<BiB", 0xe8, 0x500 - start - 5, 0xc3)
    else:
        assert freed == 128
        assert rewritten == image[:0x500] + b"\xff" * 128 + image[0x580:]
    for start in sites:
        expected = values if same_target or start == 0x200 else values[::-1]
        _check_rip_loads(bytes(image), base, start, expected)
        _check_rip_loads(rewritten, base, start, expected)


def test_receipt_records_freed_and_modified_ranges(
    sample_elf: Path, sample_xml: Path, expected_receipt, tmp_path: Path
) -> None:
    output = tmp_path / "sample.codezip"
    receipt = tmp_path / "sample.receipt.yaml"

    result = main(
        [
            str(sample_elf),
            str(sample_xml),
            "-o",
            str(output),
            "--receipt",
            str(receipt),
        ]
    )

    assert result == 0
    assert yaml.safe_load(receipt.read_text(encoding="utf-8")) == expected_receipt


def test_yaml_and_ghidra_produce_the_same_sample_output(
    sample_elf: Path, sample_xml: Path, tmp_path: Path,
) -> None:
    parsed = parse_re_file(str(sample_xml))
    sample_yaml = tmp_path / "sample.yaml"
    sample_yaml.write_text(yaml.safe_dump({
        "isa": parsed.isa,
        "functions": {
            f.name: {"start_address": f.start_address, "file_offset": f.file_offset, "length": f.length}
            for f in parsed.functions
        },
    }))
    xml_output, yaml_output = tmp_path / "from-xml", tmp_path / "from-yaml"
    xml_receipt, yaml_receipt = tmp_path / "xml.receipt.yaml", tmp_path / "yaml.receipt.yaml"
    for export, output, receipt in (
        (sample_xml, xml_output, xml_receipt),
        (sample_yaml, yaml_output, yaml_receipt),
    ):
        assert main([
            str(sample_elf), str(export), "-o", str(output), "--receipt", str(receipt),
        ]) == 0

    assert xml_output.read_bytes() == yaml_output.read_bytes()
    assert xml_receipt.read_bytes() == yaml_receipt.read_bytes()
    original = subprocess.run([sample_elf], capture_output=True, check=True)
    rewritten = subprocess.run([yaml_output], capture_output=True, check=True)
    assert (rewritten.stdout, rewritten.stderr) == (original.stdout, original.stderr)


@pytest.fixture(scope="module")
def expected_space_report(sample_ranges) -> str:
    freed, _ = sample_ranges
    remaining = sum(size for _, size in freed)
    used = len(SHARED_BLOCK)
    return (
        f"codezip reclaimed {remaining + used} bytes, used {used} bytes for outlined code, "
        f"and left {remaining} bytes free in {len(freed)} ranges."
    )


@pytest.mark.parametrize("report_space", [False, True])
def test_in_memory_pipeline_captures_receipt_and_rewrites_without_writes(
    sample_elf: Path, sample_xml: Path, sample_ranges, expected_receipt, tmp_path: Path,
    report_space: bool, expected_space_report: str, capsys,
) -> None:
    output, receipt_path = tmp_path / "image", tmp_path / "receipt.yaml"
    options = build_arg_parser().parse_args([
        str(sample_elf), str(sample_xml), "-o", str(output), "--receipt", str(receipt_path),
    ])
    image = Binary(sample_elf)
    receipt = {}
    assert run_pipeline(options, binary=image, in_memory_receipt=receipt, report_space=report_space) == 0
    reports = [line for line in capsys.readouterr().err.splitlines() if line.startswith("codezip reclaimed")]
    assert reports == ([expected_space_report] if report_space else [])
    assert receipt == expected_receipt
    freed, _ = sample_ranges
    assert not output.exists() and not receipt_path.exists()
    assert image.read(image.symbol_address("unreferenced_function"), len(SHARED_BLOCK)) == SHARED_BLOCK
    for address, length in freed:
        assert image.read(address, length) == b"\xff" * length


def test_receipt_with_no_free_space() -> None:
    assert _render_receipt([]) == "freed: []\n"


def test_receipt_records_modified_ranges() -> None:
    free_space = [PermissionRange(0x2000, 0x2010, 5)]
    modified = [
        FreeSpace(Address.absolute(0x1000), 0x20),
        FreeSpace(Address.absolute(0x3000), 0x8),
    ]

    assert _render_receipt(free_space, modified) == (
        "freed:\n"
        "  - address: 0x2000\n"
        "    length: 0x10\n"
        "    permissions: rx\n"
        "modified:\n"
        "  - address: 0x1000\n"
        "    length: 0x20\n"
        "  - address: 0x3000\n"
        "    length: 0x8\n"
    )


def test_receipt_with_only_modified_ranges() -> None:
    modified = [FreeSpace(Address.absolute(0x1000), 0x20)]

    assert _render_receipt([], modified) == (
        "freed: []\n"
        "modified:\n"
        "  - address: 0x1000\n"
        "    length: 0x20\n"
    )


def test_receipt_sorts_ranges_by_address() -> None:
    free_space = [
        PermissionRange(0x2000, 0x2020, 6),
        PermissionRange(0x1000, 0x1010, 4),
    ]

    assert _render_receipt(free_space) == (
        "freed:\n"
        "  - address: 0x1000\n"
        "    length: 0x10\n"
        "    permissions: r\n"
        "  - address: 0x2000\n"
        "    length: 0x20\n"
        "    permissions: rw\n"
    )


def test_default_output_is_binary_path_plus_codezip(
    sample_elf: Path, sample_xml: Path, tmp_path: Path
) -> None:
    binary = tmp_path / "sample"
    shutil.copyfile(sample_elf, binary)

    result = main([str(binary), str(sample_xml)])

    assert result == 0
    assert (tmp_path / "sample.codezip").is_file()


def test_non_verbose_mode_does_not_pretty_print(
    capsys, sample_elf: Path, sample_xml: Path, expected_space_report: str, tmp_path: Path
) -> None:
    result = main(
        [str(sample_elf), str(sample_xml), "-o", str(tmp_path / "out")]
    )

    assert result == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines()[-1] == expected_space_report


def test_missing_export_is_reported_as_an_error(
    capsys, sample_elf: Path, tmp_path: Path
) -> None:
    result = main([str(sample_elf), str(tmp_path / "missing.xml")])

    assert result == 1
    assert capsys.readouterr().err.startswith("codezip: error: input export does not exist:")


def test_pipeline_skips_a_fallthrough_extent_and_preserves_its_successor(
    capsys, tmp_path: Path,
) -> None:
    source, binary, export, output, receipt = (
        tmp_path / name for name in ("input.s", "input", "input.xml", "output", "receipt.yaml")
    )
    source.write_text(
        ".global _start\n"
        "_start: ret\n"
        "fragment: nop\n"
        "continuation: ret\n"
        "tail_call: .byte 0xeb, 0x00\n"  # jmp to the next address
        "tail_target: ret\n"
        "spare: ret\n"
    )
    subprocess.run([
        "gcc", "-nostdlib", "-static", "-no-pie", "-Wl,--build-id=none,-Ttext=0x401000",
        source, "-o", binary,
    ], check=True, capture_output=True)
    export.write_text("""<PROGRAM>
      <PROCESSOR NAME="x86" ADDRESS_MODEL="64-bit" />
      <FUNCTIONS>
        <FUNCTION NAME="fragment" ENTRY_POINT="401001">
          <ADDRESS_RANGE START="401001" END="401001" />
        </FUNCTION>
        <FUNCTION NAME="continuation" ENTRY_POINT="401002">
          <ADDRESS_RANGE START="401002" END="401002" />
        </FUNCTION>
        <FUNCTION NAME="tail_call" ENTRY_POINT="401003">
          <ADDRESS_RANGE START="401003" END="401004" />
        </FUNCTION>
        <FUNCTION NAME="tail_target" ENTRY_POINT="401005">
          <ADDRESS_RANGE START="401005" END="401005" />
        </FUNCTION>
        <FUNCTION NAME="spare" ENTRY_POINT="401006">
          <ADDRESS_RANGE START="401006" END="401006" />
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")

    args = [str(binary), str(export), "-o", str(output), "--receipt", str(receipt)]
    assert main([*args, "-v", "-Werror"]) == 0
    assert "falls through" not in capsys.readouterr().err
    previous_output, previous_receipt = output.read_bytes(), receipt.read_bytes()

    assert main([*args, "-Wno-invalid-function-extent", "-Werror", "-Wall"]) == 0
    assert "falls through" not in capsys.readouterr().err

    assert main([*args, "-Wno-invalid-function-extent", "-Winvalid-function-extent"]) == 0
    warning = capsys.readouterr().err.splitlines()[0]
    assert warning.startswith("codezip: warning: cannot uplift function fragment")
    assert "instruction at 0x401001 falls through to 0x401002" in warning
    assert warning.endswith("[-Winvalid-function-extent]")

    assert main([*args, "-Werror=invalid-function-extent"]) == 1
    error = capsys.readouterr().err.strip()
    assert error.startswith("codezip: error: cannot uplift function fragment")
    assert error.endswith("[-Werror=invalid-function-extent]")
    assert output.read_bytes() == previous_output
    assert receipt.read_bytes() == previous_receipt
    assert Binary(output).read(0x401001, 6) == bytes.fromhex("90 c3 ff ff c3 ff")
    assert yaml.safe_load(receipt.read_text()) == {
        "freed": [
            {"address": 0x401003, "length": 2, "permissions": "rx"},
            {"address": 0x401006, "length": 1, "permissions": "rx"},
        ],
    }


@pytest.mark.parametrize(("machine", "isa", "wrong", "endian", "bits"), [
    (62, "x86_64", "riscv64", "<", 64),
    (243, "riscv64", "x86_64", "<", 64),
    (243, "riscv64", "riscv32", "<", 64),
    (243, "riscv64", "riscv64", ">", 64),
    (62, "x86_64", "x86_64", ">", 64),
    (62, "x86_64", "x86_64", "<", 32),
])
def test_elf_decoder_matches_header(tmp_path: Path, capsys, machine, isa, wrong, endian, bits):
    binary, export, output, receipt = (tmp_path / name for name in ("in", "in.yaml", "out", "receipt"))

    def image(order, width=64):
        ident = b"\x7fELF" + bytes([width // 32, 1 if order == "<" else 2, 1]) + bytes(9)
        if width == 32:
            header = struct.pack(order + "HHIIIIIHHHHHH", 2, machine, 1, 0x1000, 52, 0, 0, 52, 32, 1, 0, 0, 0)
            segment = struct.pack(order + "IIIIIIII", 1, 84, 0x1000, 0x1000, 4, 4, 5, 4)
            return ident + header + segment + bytes(4)
        header = struct.pack(order + "HHIQQQIHHHHHH", 2, machine, 1, 0x1000, 64, 0, 0, 64, 56, 1, 0, 0, 0)
        segment = struct.pack(order + "IIQQQQQQ", 1, 5, 120, 0x1000, 0x1000, 4, 4, 4)
        return ident + header + segment + bytes(4)

    args = [str(binary), str(export), "-o", str(output), "-r", str(receipt)]
    binary.write_bytes(image("<"))
    export.write_text(f"isa: {isa}\nfunctions: {{}}\n")
    assert main(args) == 0
    output.write_bytes(b"prior binary")
    receipt.write_bytes(b"prior receipt")
    binary.write_bytes(image(endian, bits))
    for override in (True, False):
        export.write_text(f"isa: {isa if override else wrong}\nfunctions: {{}}\n")
        assert main([*args, *(["--isa", wrong] if override else [])]) == 1
        message = capsys.readouterr().err
        assert f"ELF{bits}" in message and wrong in message
        assert output.read_bytes() == b"prior binary"
        assert receipt.read_bytes() == b"prior receipt"


def check_x86_64_live_callee(tmp_path: Path, pie: bool, indirect: bool, export_caller: bool) -> None:
    source, binary, export, output, receipt = (
        tmp_path / name for name in ("input.s", "input", "input.yaml", "output", "receipt.yaml")
    )
    source.write_text(f"""
        .global _start
        _start:
            {"lea live(%rip), %rax; call *%rax" if indirect else "call live"}
            mov %eax, %edi
            mov $60, %eax
            syscall
            ret
        entry_end:
        .p2align 5
        live: mov $42, %eax
            ret
        .p2align 5
        spare: mov $43, %eax
            ret
    """)
    subprocess.run(["gcc", "-nostdlib", "-pie" if pie else "-no-pie", source, "-o", binary], check=True)
    original = Binary(binary)
    assert original.position_independent == pie
    assert subprocess.run([binary]).returncode == 42
    entry, end, live, spare = (original.symbol_address(name) for name in ("_start", "entry_end", "live", "spare"))
    functions = {
        "live": dict(start_address=live, file_offset=-1, length=6),
        "spare": dict(start_address=spare, file_offset=-1, length=6),
    }
    if export_caller:
        functions["_start"] = dict(start_address=entry, file_offset=-1, length=end - entry)
    export.write_text(yaml.safe_dump({"isa": "x86_64", "functions": functions}))
    assert main([str(binary), str(export), "-o", str(output), "-r", str(receipt)]) == 0
    assert yaml.safe_load(receipt.read_text()) == {
        "freed": [dict(address=spare, length=6, permissions="rx")],
    }
    compacted = Binary(output)
    assert compacted.read(entry, end - entry) == original.read(entry, end - entry)
    assert compacted.read(live, 6) == original.read(live, 6)
    assert compacted.read(spare, 6) == b"\xff" * 6
    output.chmod(binary.stat().st_mode)
    assert subprocess.run([output]).returncode == 42
    # Restrict the candidate start to the first byte. The complete LEA
    # still fits in the executable mapping beyond that scan boundary.
    isa = create_isa("x86_64")
    references = list(isa.iter_address_references(original, entry, entry + 1, {live, spare}))
    assert references == ([(entry, live)] if indirect else [])


@pytest.mark.parametrize("pie", [False, True], ids=["fixed", "pie"])
@pytest.mark.parametrize("indirect", [False, True], ids=["direct", "lea"])
@pytest.mark.parametrize("export_caller", [False, True])
def test_x86_64_live_callee(
    tmp_path: Path, pie: bool, indirect: bool, export_caller: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gpu, "available", lambda: False)
    check_x86_64_live_callee(tmp_path, pie, indirect, export_caller)


@pytest.mark.parametrize("export_caller", [False, True])
def test_signed_immediate_keeps_high_callee(tmp_path: Path, export_caller: bool) -> None:
    binary, export, output, receipt = (tmp_path / name for name in ("in", "in.yaml", "out", "receipt"))
    base = 0xFFFFFFFF81000000
    # mov rax, sign_extended_imm32; call rax; ret. Only the caller has a
    # full pointer in mapped memory. The ELF headers are outside the load.
    caller = bytes.fromhex("48c7c0 0a000081 ffd0 c3")
    callee = bytes.fromhex("b82a000000 c3")
    payload = caller + callee + b"\xc3" + struct.pack("<Q", base)
    ident = b"\x7fELF\x02\x01\x01" + bytes(9)
    header = struct.pack("<HHIQQQIHHHHHH", 2, 62, 1, base, 64, 0, 0, 64, 56, 1, 0, 0, 0)
    segment = struct.pack("<IIQQQQQQ", 1, 5, 0x1000, base, base, len(payload), len(payload), 0x1000)
    binary.write_bytes((ident + header + segment).ljust(0x1000, b"\0") + payload)
    functions = {
        "callee": dict(start_address=base + 10, file_offset=-1, length=len(callee)),
        "spare": dict(start_address=base + 16, file_offset=-1, length=1),
    }
    if export_caller:
        functions["caller"] = dict(start_address=base, file_offset=-1, length=len(caller))
    export.write_text(yaml.safe_dump({"isa": "x86_64", "functions": functions}))
    assert main([str(binary), str(export), "-o", str(output), "-r", str(receipt)]) == 0
    expected = bytearray(binary.read_bytes())
    expected[0x1010] = 0xFF
    assert output.read_bytes() == expected
    assert yaml.safe_load(receipt.read_text()) == {
        "freed": [dict(address=base + 16, length=1, permissions="rx")],
    }

    lifter = Uplifter("x86_64", Binary(binary))
    parsed = parse_re_file(str(export))
    for function in parsed.functions:
        lifter.uplift_function(function)
    lifter.build_xrefs()
    live = lifter.function_map[Address.absolute(base + 10)]
    assert live.incoming_references == [Reference(Address.absolute(base + 3), Address.absolute(base + 10))]


@pytest.mark.parametrize("reverse", [False, True])
def test_pipeline_protects_overlapping_extents(tmp_path: Path, reverse: bool, capsys) -> None:
    source, binary, export, output, receipt = (
        tmp_path / name for name in ("input.s", "input", "input.yaml", "output", "receipt.yaml")
    )
    source.write_text("""
        .global _start
        .space 16, 0xcc
        outer: nop
        inner: ret
        .byte 0xb8, 0xc3, 0x90, 0x90, 0xb8, 0xc3, 0x90, 0x90, 0x90, 0xc3
        alias: ret
        spare: ret
        ptr: .quad inner
        _start:
            call *ptr(%rip)
            xor %edi, %edi
            mov $60, %eax
            syscall
    """)
    subprocess.run([
        "gcc", "-nostdlib", "-static", "-no-pie", "-Wl,--build-id=none,-Ttext=0x401000",
        source, "-o", binary,
    ], check=True, capture_output=True)
    # The second MOV starts inside the first MOV's immediate, after a nested RET.
    records = [
        ("outer", 0, 2), ("inner", 1, 1),
        ("first", 2, 6), ("nested", 3, 1), ("second", 6, 6),
        ("alias", 12, 1), ("duplicate", 12, 1), ("spare", 13, 1),
    ]
    if reverse:
        records.reverse()
    export.write_text(yaml.safe_dump({"isa": "x86_64", "functions": {
        name: dict(start_address=0x401010 + offset, length=size, file_offset=-1)
        for name, offset, size in records
    }}, sort_keys=False))
    args = [str(binary), str(export), "-o", str(output), "-r", str(receipt)]
    assert main(args) == 0
    warnings = capsys.readouterr().err
    assert warnings.count("[-Woverlapping-functions]") == 4
    assert "'alias'" in warnings and "'duplicate'" in warnings and "0x40101c" in warnings
    assert "'spare'" not in warnings
    before = output.read_bytes(), receipt.read_bytes()
    assert main([*args, "-Werror"]) == 1
    assert "[-Werror=overlapping-functions]" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == before
    assert main([*args, "-Werror", "-Wno-overlapping-functions"]) == 0
    assert "overlapping-functions" not in capsys.readouterr().err
    expected = bytearray(binary.read_bytes())
    expected[Binary(binary).virtual_to_file(0x40101d)] = 0xff
    assert output.read_bytes() == expected
    assert yaml.safe_load(receipt.read_text()) == {"freed": [{"address": 0x40101d, "length": 1, "permissions": "rx"}]}
    for program in (binary, output):
        subprocess.run([program], check=True, timeout=5)


def test_pipeline_excludes_overlapping_outline_sites(sample_elf: Path, sample_xml: Path, tmp_path: Path) -> None:
    export, output, receipt = (tmp_path / name for name in ("input.yaml", "output", "receipt.yaml"))
    functions = {
        f.name: dict(start_address=f.start_address, length=f.length, file_offset=-1)
        for f in parse_re_file(str(sample_xml)).functions
    }
    # Each normally profitable caller shares its final RET with another entry.
    original = Binary(sample_elf)
    for name in MIX_CALLERS:
        fn = functions[name]
        end = fn["start_address"] + fn["length"]
        assert original.read(end - 1, 1) == b"\xc3"
        functions[name + "_ret"] = dict(start_address=end - 1, length=1, file_offset=-1)
    export.write_text(yaml.safe_dump({"isa": "x86_64", "functions": functions}))
    assert main([str(sample_elf), str(export), "-o", str(output), "-r", str(receipt)]) == 0
    rewritten = Binary(output)
    report = yaml.safe_load(receipt.read_text())
    for name in MIX_CALLERS:
        fn = functions[name]
        start, size = fn["start_address"], fn["length"]
        assert rewritten.read(start, size) == original.read(start, size)
        for region in report["freed"] + report.get("modified", []):
            assert region["address"] >= start + size or region["address"] + region["length"] <= start
    assert subprocess.check_output([output]) == subprocess.check_output([sample_elf])


def test_xbegin_abort_target_is_retained(tmp_path: Path) -> None:
    binary, export, output, receipt = (tmp_path / name for name in ("input", "input.yaml", "output", "receipt"))
    subprocess.run(
        ["gcc", "-nostdlib", "-static", "-no-pie", "-x", "assembler", "-", "-o", binary],
        input=".globl _start\n_start: xbegin abort_path\nret\nabort_path: ret\nspare: ret\n",
        text=True, check=True,
    )
    image = Binary(binary)
    functions = {
        name: dict(start_address=image.symbol_address(name), file_offset=-1, length=1)
        for name in ("abort_path", "spare")
    }
    export.write_text(yaml.safe_dump({"isa": "x86_64", "functions": functions}))
    assert main([str(binary), str(export), "-o", str(output), "-r", str(receipt)]) == 0
    assert yaml.safe_load(receipt.read_text())["freed"] == [
        dict(address=image.symbol_address("spare"), length=1, permissions="rx"),
    ]


@pytest.mark.parametrize("alias", [False, True], ids=["dead-slot", "live-alias"])
def test_red_zone_alias_preserves_native_result(tmp_path: Path, alias: bool) -> None:
    source, binary, export, output, receipt = (
        tmp_path / name for name in ("input.s", "input", "input.yaml", "output", "receipt.yaml")
    )
    # All three share just the stores. The alias can expose the return address
    # pushed by an outline call, even though the load does not mention RSP.
    functions = []
    for i, reg in enumerate(("rdx", "rcx", "r8")):
        functions.append(f"""
        f{i}:
            mov {reg}, {'rsp' if alias else 'rdi'}
            mov [rsp-8], {reg}
            mov [rdi+8], rax
            mov [rdi+16], rax
            mov [rdi+24], rax
            mov rax, [{reg}-8]
            cmp rax, {reg}
            ret
        end{i}:
        """)
    source.write_text("""
        .intel_syntax noprefix
        .global _start
        _start:
            lea rdi, [rip+buffer]
            mov [rdi-8], rdi
            call f0
            jne bad
            call f1
            jne bad
            call f2
            jne bad
            xor edi, edi
            jmp done
        bad: mov edi, 1
        done: mov eax, 60
            syscall
    """ + "".join(functions) + """
        spare: .fill 63,1,0x90
            ret
        .data
            .quad 0
        buffer: .zero 32
    """)
    subprocess.run(["gcc", "-nostdlib", "-static", "-no-pie", source, "-o", binary], check=True)
    image = Binary(binary)
    records = {"spare": dict(start_address=image.symbol_address("spare"), file_offset=-1, length=64)}
    sites = []
    for i in range(3):
        start = image.symbol_address(f"f{i}")
        end = image.symbol_address(f"end{i}")
        records[f"f{i}"] = dict(start_address=start, length=end - start, file_offset=-1)
        sites.append((start, end))
    export.write_text(yaml.safe_dump({"isa": "x86_64", "functions": records}))
    subprocess.run([binary], check=True, timeout=5)
    assert main([str(binary), str(export), "-o", str(output), "-r", str(receipt)]) == 0
    rewritten = Binary(output)
    for start, end in sites:
        if alias:
            assert rewritten.read(start, end - start) == image.read(start, end - start)
        else:
            assert rewritten.read(start + 8, 1) == b"\xe8"
    subprocess.run([output], check=True, timeout=5)


@pytest.mark.parametrize(("observer", "offset", "width"), [
    (None, 0, 0),
    ("fnstenv", 12, 4),
    ("fnsave", 12, 4),
    ("fsave", 12, 4),
    ("fxsave", 8, 4),
    ("fxsave64", 8, 8),
])
def test_native_x87_instruction_pointer(tmp_path: Path, observer: str | None, offset: int, width: int) -> None:
    binary, export, output = (tmp_path / name for name in ("in", "in.yaml", "out"))
    # The observer is in the caller, outside the exported functions.
    assembly = """
        .intel_syntax noprefix
        .global _start
        _start:
            sub rsp, 512
            call f0
            call f1
            call f2
    """ + (f"""
            {observer} [rsp]
            mov eax, 1
            mov edi, 1
            lea rsi, [rsp+{offset}]
            mov edx, {width}
            syscall
    """ if observer else "") + r"""
            mov eax, 60
            xor edi, edi
            syscall
        .macro body index
        f\index:
            fld1
            fldpi
            fchs
            fabs
            fsqrt
            fxam
            fstp st(0)
        last\index:
            fstp st(0)
            ret
        end\index:
        .endm
        body 0
        body 1
        body 2
        spare: .fill 63,1,0x90
            ret
    """
    subprocess.run(["gcc", "-nostdlib", "-static", "-no-pie", "-x", "assembler", "-", "-o", binary],
                   input=assembly, text=True, check=True)
    image = Binary(binary)
    functions = {"spare": dict(start_address=image.symbol_address("spare"), file_offset=-1, length=64)}
    for i in range(3):
        start = image.symbol_address(f"f{i}")
        functions[f"f{i}"] = dict(start_address=start, length=image.symbol_address(f"end{i}") - start, file_offset=-1)
    export.write_text(yaml.safe_dump({"isa": "x86_64", "functions": functions}))
    assert main([str(binary), str(export), "-o", str(output)]) == 0
    rewritten = Binary(output)
    from isa import create_isa
    from test.e2e.run_e2e import verify_retained_tail

    starts = [image.symbol_address(f"f{i}") for i in range(3)]
    size = functions["f0"]["length"]
    expected = image.symbol_address("last2").to_bytes(width, "little") if observer else b""
    assert subprocess.check_output([binary]) == subprocess.check_output([output]) == expected
    if observer:
        for start in starts:
            assert rewritten.read(start, size) == image.read(start, size)
    else:
        # The reference scan protects the first site in this fixture.
        assert rewritten.read(starts[0], size) == image.read(starts[0], size)
        verify_retained_tail(create_isa("x86_64"), image, rewritten, starts[1:], size)


@pytest.mark.parametrize("zero_fill", [0, 1])
def test_x87_fxsave_at_file_boundary(tmp_path: Path, zero_fill: int) -> None:
    binary, export, output, receipt = (tmp_path / name for name in ("in", "in.yaml", "out", "receipt"))
    body = bytes.fromhex("d9e8 d9eb d9e0 d9e1 d9fa d9e5 ddd8 ddd8 c3")
    starts = [0x1000 + i * len(body) for i in range(3)]
    # One zero-filled ModRM byte completes FXSAVE [rax] after the calls.
    calls = b"".join(
        b"\xe8" + struct.pack("<i", start - 0x1040 - 5 * (i + 1)) for i, start in enumerate(starts)
    )
    payload = (body * 3).ljust(64, b"\x90") + calls + b"\x0f\xae"
    ident = b"\x7fELF\x02\x01\x01" + bytes(9)
    header = struct.pack("<HHIQQQIHHHHHH", 2, 62, 1, 0x1040, 64, 0, 0, 64, 56, 1, 0, 0, 0)
    load = struct.pack("<IIQQQQQQ", 1, 5, 120, 0x1000, 0x1000, len(payload), len(payload) + zero_fill, 1)
    binary.write_bytes(ident + header + load + payload)
    functions = {
        f"f{i}": dict(start_address=start, file_offset=-1, length=len(body)) for i, start in enumerate(starts)
    }
    export.write_text(yaml.safe_dump({"isa": "x86_64", "functions": functions}))

    assert main([str(binary), str(export), "-o", str(output), "-r", str(receipt)]) == 0
    if zero_fill:
        assert output.read_bytes() == binary.read_bytes()
        assert yaml.safe_load(receipt.read_text()) == {"freed": []}
    else:
        # The third copy jumps back to the second copy.
        assert Binary(output).read(starts[2], 2) == struct.pack("Bb", 0xeb, starts[1] - starts[2] - 2)


def test_ghidra_entry_must_start_range(tmp_path: Path, capsys) -> None:
    binary, export, output, receipt = (tmp_path / name for name in ("input", "input.xml", "out", "receipt"))
    subprocess.run([
        "gcc", "-nostdlib", "-static", "-no-pie", "-Wl,--build-id=none,-Ttext=0x401000",
        "-x", "assembler", "-", "-o", binary,
    ], input=".global _start\n_start: ret\nret\n.fill 15,1,0x90\nret\n", text=True, check=True)
    args = [str(binary), str(export), "-o", str(output), "--receipt", str(receipt)]
    template = """<PROGRAM>
      <PROCESSOR NAME="x86" ADDRESS_MODEL="64-bit"/>
      <FUNCTIONS>
        <FUNCTION NAME="spare" ENTRY_POINT="{entry:x}">
          <ADDRESS_RANGE START="401010" END="401011"/>
        </FUNCTION>
        <FUNCTION NAME="valid" ENTRY_POINT="401001">
          <ADDRESS_RANGE START="401001" END="401001"/>
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>"""
    export.write_text(template.format(entry=0x401010))
    assert main(args) == 0
    assert yaml.safe_load(receipt.read_text())["freed"] == [
        dict(address=0x401001, length=1, permissions="rx"),
        dict(address=0x401010, length=2, permissions="rx"),
    ]
    for entry in (0x40100f, 0x401011):
        export.write_text(template.format(entry=entry))
        previous = output.read_bytes(), receipt.read_bytes()
        assert main([*args, "-Werror=ghidra-entry-point-mismatch"]) == 1
        assert (output.read_bytes(), receipt.read_bytes()) == previous
        capsys.readouterr()
        assert main(args) == 0
        error = capsys.readouterr().err
        assert "spare" in error and f"{entry:#x}" in error and "start of a body range" in error
        assert "[-Wghidra-entry-point-mismatch]" in error
        assert yaml.safe_load(receipt.read_text())["freed"] == [dict(address=0x401001, length=1, permissions="rx")]
        assert Binary(output).read(0x40100f, 3) == bytes.fromhex("90 90 c3")


def test_skipped_entry_preserves_fallthrough(tmp_path: Path) -> None:
    binary, export, output = (tmp_path / name for name in ("input", "input.xml", "out"))
    subprocess.run([
        "gcc", "-nostdlib", "-static", "-no-pie", "-Wl,--build-id=none,-Ttext=0x401000",
        "-x", "assembler", "-", "-o", binary,
    ], input=".global _start\n_start: ret\nnop\nnop\nret\nret\n", text=True, check=True)
    export.write_text("""<PROGRAM>
      <PROCESSOR NAME="x86" ADDRESS_MODEL="64-bit"/>
      <FUNCTIONS>
        <FUNCTION NAME="bad" ENTRY_POINT="401002"><ADDRESS_RANGE START="401001" END="401002"/></FUNCTION>
        <FUNCTION NAME="next" ENTRY_POINT="401003"><ADDRESS_RANGE START="401003" END="401003"/></FUNCTION>
        <FUNCTION NAME="spare" ENTRY_POINT="401004"><ADDRESS_RANGE START="401004" END="401004"/></FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")
    assert main([str(binary), str(export), "-o", str(output)]) == 0
    assert Binary(output).read(0x401001, 4) == bytes.fromhex("90 90 c3 ff")


def test_switch_label_at_artificial_block_boundary(tmp_path: Path, capsys) -> None:
    binary, export, output, receipt = (tmp_path / name for name in ("input", "input.xml", "out", "receipt"))
    subprocess.run([
        "gcc", "-nostdlib", "-static", "-no-pie", "-Wl,--build-id=none,-Ttext=0x401000",
        "-x", "assembler", "-", "-o", binary,
    ], input=".global _start\n_start: ret\nret\n", text=True, check=True)
    template = """<PROGRAM>
      <PROCESSOR NAME="x86" ADDRESS_MODEL="64-bit"/>
      <MEMORY_MAP>
        <MEMORY_SECTION NAME="EXTERNAL" START_ADDR="400f00" LENGTH="0x100" ARTIFICIAL="y"/>
      </MEMORY_MAP>
      <FUNCTIONS>
        <FUNCTION NAME="caseD_0" ENTRY_POINT="{entry}"/>
        <FUNCTION NAME="spare" ENTRY_POINT="401001"><ADDRESS_RANGE START="401001" END="401001"/></FUNCTION>
      </FUNCTIONS>
    </PROGRAM>"""
    args = [str(binary), str(export), "-o", str(output), "-r", str(receipt), "-Wghidra-external-function"]
    export.write_text(template.format(entry="400fff"))
    assert main(args) == 0
    assert "caseD_0: address is in an artificial memory block" in capsys.readouterr().err
    assert Binary(output).read(0x401000, 2) == bytes.fromhex("c3 ff")
    assert yaml.safe_load(receipt.read_text())["freed"] == [dict(address=0x401001, length=1, permissions="rx")]

    previous = output.read_bytes(), receipt.read_bytes()
    export.write_text(template.format(entry="401000"))
    assert main(args) == 1
    error = capsys.readouterr().err
    assert "cannot preserve Ghidra switch case 'caseD_0'" in error and "no ADDRESS_RANGE" in error
    assert (output.read_bytes(), receipt.read_bytes()) == previous


def test_pipeline_preserves_switch_cases_and_overlapping_functions(tmp_path: Path) -> None:
    source, binary, export, output, receipt = (
        tmp_path / name for name in ("input.s", "input", "input.xml", "output", "receipt.yaml")
    )
    source.write_text(".global _start\n_start: ret\nret\nnop\nret\nnop\nret\nret\n")
    subprocess.run([
        "gcc", "-nostdlib", "-static", "-no-pie", "-Wl,--build-id=none,-Ttext=0x401000",
        source, "-o", binary,
    ], check=True, capture_output=True)
    export.write_text("""<PROGRAM>
      <PROCESSOR NAME="x86" ADDRESS_MODEL="64-bit" />
      <FUNCTIONS>
        <FUNCTION NAME="main_app::caseD_0" ENTRY_POINT="ram:401001">
          <ADDRESS_RANGE START="ram:401001" END="ram:401001" />
        </FUNCTION>
        <FUNCTION NAME="overlapping" ENTRY_POINT="401002">
          <ADDRESS_RANGE START="401002" END="401003" />
        </FUNCTION>
        <FUNCTION NAME="switchD_401000::caseD_f" ENTRY_POINT="401003">
          <ADDRESS_RANGE START="401003" END="401003" />
        </FUNCTION>
        <FUNCTION NAME="switchD_401000::default" ENTRY_POINT="401004">
          <ADDRESS_RANGE START="401004" END="401004" />
        </FUNCTION>
        <FUNCTION NAME="continuation" ENTRY_POINT="401005">
          <ADDRESS_RANGE START="401005" END="401005" />
        </FUNCTION>
        <FUNCTION NAME="ordinary::caseD_0_handler" ENTRY_POINT="401006">
          <ADDRESS_RANGE START="401006" END="401006" />
        </FUNCTION>
      </FUNCTIONS>
    </PROGRAM>""")

    assert main([str(binary), str(export), "-o", str(output), "--receipt", str(receipt)]) == 0

    assert Binary(output).read(0x401001, 6) == bytes.fromhex("c3 90 c3 90 c3 ff")
    assert yaml.safe_load(receipt.read_text()) == {"freed": [{"address": 0x401006, "length": 1, "permissions": "rx"}]}


@pytest.mark.parametrize("case", ["same", "default", "relative", "symlink", "hardlink"])
def test_receipt_cannot_replace_output(
    capsys, sample_elf: Path, sample_xml: Path, tmp_path: Path, case: str,
) -> None:
    binary = tmp_path / "input"
    shutil.copy2(sample_elf, binary)
    output = tmp_path / "input.codezip"
    receipt = output
    args = [str(binary), str(sample_xml)]
    if case != "default":
        args.extend(["-o", str(output)])
    if case == "relative":
        (tmp_path / "sub").mkdir()
        receipt = tmp_path / "sub" / ".." / output.name
    elif case == "symlink":
        receipt = tmp_path / "receipt"
        receipt.symlink_to(output.name)
    elif case == "hardlink":
        output.write_bytes(b"previous output")
        receipt = tmp_path / "receipt"
        receipt.hardlink_to(output)

    assert main([*args, "--receipt", str(receipt)]) == 1
    error = capsys.readouterr().err
    assert "receipt and output binary must be different files" in error
    assert str(output) in error and str(receipt) in error
    if case == "hardlink":
        assert output.read_bytes() == receipt.read_bytes() == b"previous output"
    else:
        assert not output.exists()
        assert receipt.is_symlink() == (case == "symlink")


def test_in_place_output_with_separate_receipt(
    sample_elf: Path, sample_xml: Path, tmp_path: Path, expected_receipt,
) -> None:
    binary, receipt = tmp_path / "input", tmp_path / "receipt"
    shutil.copy2(sample_elf, binary)
    assert main([str(binary), str(sample_xml), "-o", str(binary), "-r", str(receipt)]) == 0
    assert binary.read_bytes() != sample_elf.read_bytes()
    assert subprocess.check_output([binary]) == subprocess.check_output([sample_elf])
    assert yaml.safe_load(receipt.read_text()) == expected_receipt


def test_receipt_write_error_reports_published_binary(
    capsys, sample_elf: Path, sample_xml: Path, tmp_path: Path,
) -> None:
    output = tmp_path / "out.elf"
    receipt = tmp_path / "missing" / "receipt.yaml"

    assert main([str(sample_elf), str(sample_xml), "-o", str(output), "--receipt", str(receipt)]) == 1
    assert f"codezip: error: modified binary written to {output}, but cannot write receipt to {receipt}" in capsys.readouterr().err
    assert output.is_file()
    assert not receipt.exists()
