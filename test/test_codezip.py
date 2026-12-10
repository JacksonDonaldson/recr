"""Tests for the command-line pipeline wiring."""

from __future__ import annotations

import logging
from pathlib import Path
import re
import shutil
import subprocess

import yaml

from binary.binary import Binary
from binary.permissions import PermissionRange
from codezip import _render_receipt, build_arg_parser, main, run_pipeline
from ir import Address, FreeSpace

GHIDRA_XML = Path(__file__).parent / "fixtures" / "sample_ghidra.xml"
YAML_EXPORT = GHIDRA_XML.with_suffix(".yaml")

# Ranges freed by the unreferenced-function pass and the outliner.
FREE_RANGES = (
    (0x4010A0, 0x5),
    (0x401B9C, 0x26),
    (0x401BDF, 0x8),
    (0x401C04, 0x8),
    (0x401C29, 0x8),
)

# Live code rewritten by outlining: the shared block and its three callers.
MODIFIED_RANGES = (
    (0x401B8E, 0xE),
    (0x401BC2, 0x1D),
    (0x401BE7, 0x1D),
    (0x401C0C, 0x1D),
)

SHARED_BLOCK = bytes.fromhex("897dfc8b45fc01c083c00389c7c3")


def test_verbose_defaults_to_disabled() -> None:
    parser = build_arg_parser()
    args = parser.parse_args(["sample.bin", "sample.yaml"])

    assert args.verbose is False


def test_verbose_flags_are_accepted() -> None:
    parser = build_arg_parser()

    assert parser.parse_args(["sample.bin", "sample.xml", "-v"]).verbose is True
    assert (
        parser.parse_args(["sample.bin", "sample.xml", "--verbose"]).verbose
        is True
    )


def test_outline_report_defaults_to_disabled() -> None:
    parser = build_arg_parser()

    args = parser.parse_args(["sample.bin", "sample.yaml"])

    assert args.report_outline_matches is False


def test_outline_report_flag_is_accepted() -> None:
    parser = build_arg_parser()

    args = parser.parse_args(
        ["sample.bin", "sample.yaml", "--report-outline-matches"]
    )

    assert args.report_outline_matches is True


def test_receipt_defaults_to_disabled() -> None:
    parser = build_arg_parser()

    assert parser.parse_args(["sample.bin", "sample.yaml"]).receipt is None


def test_receipt_takes_a_path() -> None:
    parser = build_arg_parser()

    args = parser.parse_args(
        ["sample.bin", "sample.xml", "--receipt", "receipt.yaml"]
    )

    assert args.receipt == Path("receipt.yaml")


def test_pipeline_writes_binary_with_free_space_filled(
    caplog, capsys, sample_elf: Path, tmp_path: Path
) -> None:
    caplog.set_level(logging.DEBUG, logger="codezip")
    output = tmp_path / "sample.codezip"

    result = main(
        [str(sample_elf), str(GHIDRA_XML), "--verbose", "-o", str(output)]
    )

    assert result == 0
    assert "function main @ 0x40182b" in capsys.readouterr().out

    assert "uplifted 44/45 function(s)" in caplog.text
    assert "recovering cross-references" in caplog.text
    assert "incoming reference(s)" in caplog.text
    assert "removing unreferenced functions" in caplog.text
    assert "marked 2 function(s) as free space" in caplog.text
    assert (
        "free space 0x401b8e (0x34 bytes): "
        "unreferenced function unreferenced_function"
    ) in caplog.text
    assert re.search(
        r"selected 1 of \d+ outline match\(es\)", caplog.text
    )
    assert "filling 5 free space range(s) with 0xff" in caplog.text
    assert f"writing modified binary to {output}" in caplog.text

    original = sample_elf.read_bytes()
    actual = output.read_bytes()
    assert len(actual) == len(original)

    binary = Binary(sample_elf)
    expected = bytearray(original)
    for address, size in FREE_RANGES:
        offset = binary.virtual_to_file(address)
        expected[offset : offset + size] = b"\xff" * size

    # Everything outside the rewritten live-code ranges must match the
    # original apart from the freed ranges.
    modified_offsets: set[int] = set()
    for address, size in MODIFIED_RANGES:
        offset = binary.virtual_to_file(address)
        modified_offsets.update(range(offset, offset + size))
    for index, expected_byte in enumerate(expected):
        if index not in modified_offsets:
            assert actual[index] == expected_byte

    # The shared block starts with the extracted expression and ends in ret.
    shared_offset = binary.virtual_to_file(MODIFIED_RANGES[0][0])
    assert (
        actual[shared_offset : shared_offset + len(SHARED_BLOCK)]
        == SHARED_BLOCK
    )

    # Each caller keeps its frame and replaces the expression with a call.
    for address, _ in MODIFIED_RANGES[1:]:
        offset = binary.virtual_to_file(address)
        assert actual[offset + 0xC] == 0xE8


def test_outline_report_prints_matches_and_exits(
    capsys, sample_elf: Path, tmp_path: Path
) -> None:
    output = tmp_path / "sample.codezip"

    result = main(
        [
            str(sample_elf),
            str(GHIDRA_XML),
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


def test_receipt_records_freed_and_modified_ranges(
    sample_elf: Path, tmp_path: Path
) -> None:
    output = tmp_path / "sample.codezip"
    receipt = tmp_path / "sample.receipt.yaml"

    result = main(
        [
            str(sample_elf),
            str(GHIDRA_XML),
            "-o",
            str(output),
            "--receipt",
            str(receipt),
        ]
    )

    assert result == 0
    assert receipt.read_text(encoding="utf-8") == (
        "freed:\n"
        "  - address: 0x4010a0\n"
        "    length: 0x5\n"
        "    permissions: rx\n"
        "  - address: 0x401b9c\n"
        "    length: 0x26\n"
        "    permissions: rx\n"
        "  - address: 0x401bdf\n"
        "    length: 0x8\n"
        "    permissions: rx\n"
        "  - address: 0x401c04\n"
        "    length: 0x8\n"
        "    permissions: rx\n"
        "  - address: 0x401c29\n"
        "    length: 0x8\n"
        "    permissions: rx\n"
        "modified:\n"
        "  - address: 0x401b8e\n"
        "    length: 0xe\n"
        "  - address: 0x401bc2\n"
        "    length: 0x1d\n"
        "  - address: 0x401be7\n"
        "    length: 0x1d\n"
        "  - address: 0x401c0c\n"
        "    length: 0x1d\n"
    )


def test_yaml_and_ghidra_produce_the_same_sample_output(
    sample_elf: Path, tmp_path: Path,
) -> None:
    xml_output, yaml_output = tmp_path / "from-xml", tmp_path / "from-yaml"
    xml_receipt, yaml_receipt = tmp_path / "xml.receipt.yaml", tmp_path / "yaml.receipt.yaml"
    for export, output, receipt in (
        (GHIDRA_XML, xml_output, xml_receipt),
        (YAML_EXPORT, yaml_output, yaml_receipt),
    ):
        assert main([
            str(sample_elf), str(export), "-o", str(output), "--receipt", str(receipt),
        ]) == 0

    assert xml_output.read_bytes() == yaml_output.read_bytes()
    assert xml_receipt.read_bytes() == yaml_receipt.read_bytes()
    original = subprocess.run([sample_elf], capture_output=True, check=True)
    rewritten = subprocess.run([yaml_output], capture_output=True, check=True)
    assert (rewritten.stdout, rewritten.stderr) == (original.stdout, original.stderr)


def test_in_memory_pipeline_captures_receipt_and_rewrites_without_writes(sample_elf: Path, tmp_path: Path) -> None:
    output, receipt_path = tmp_path / "image", tmp_path / "receipt.yaml"
    options = build_arg_parser().parse_args([
        str(sample_elf), str(GHIDRA_XML), "-o", str(output), "--receipt", str(receipt_path),
    ])
    image = Binary(sample_elf)
    receipt = {}
    assert run_pipeline(options, binary=image, in_memory_receipt=receipt) == 0
    assert receipt == {
        "freed": [{"address": address, "length": length, "permissions": "rx"} for address, length in FREE_RANGES],
        "modified": [{"address": address, "length": length} for address, length in MODIFIED_RANGES],
    }
    assert not output.exists() and not receipt_path.exists()
    assert image.read(MODIFIED_RANGES[0][0], len(SHARED_BLOCK)) == SHARED_BLOCK
    for address, length in FREE_RANGES:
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
    sample_elf: Path, tmp_path: Path
) -> None:
    binary = tmp_path / "sample"
    shutil.copyfile(sample_elf, binary)

    result = main([str(binary), str(GHIDRA_XML)])

    assert result == 0
    assert (tmp_path / "sample.codezip").is_file()


def test_non_verbose_mode_does_not_pretty_print(
    capsys, sample_elf: Path, tmp_path: Path
) -> None:
    result = main(
        [str(sample_elf), str(GHIDRA_XML), "-o", str(tmp_path / "out")]
    )

    assert result == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    remaining = sum(size for _, size in FREE_RANGES)
    used = len(SHARED_BLOCK)
    assert captured.err.splitlines()[-1] == (
        f"codezip reclaimed {remaining + used} bytes, used {used} bytes for outlined code, "
        f"and left {remaining} bytes free in {len(FREE_RANGES)} ranges."
    )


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


def test_receipt_write_error_reports_published_binary(capsys, sample_elf: Path, tmp_path: Path) -> None:
    output = tmp_path / "out.elf"
    receipt = tmp_path / "missing" / "receipt.yaml"

    assert main([str(sample_elf), str(GHIDRA_XML), "-o", str(output), "--receipt", str(receipt)]) == 1
    assert f"codezip: error: modified binary written to {output}, but cannot write receipt to {receipt}" in capsys.readouterr().err
    assert output.is_file()
    assert not receipt.exists()
