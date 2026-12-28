"""Keep ELF loads sharing file bytes readable and out of rewriting."""

from __future__ import annotations

import json
from pathlib import Path
from struct import pack
import subprocess

import pytest
import yaml

from binary.elf import ELF, ELFError
import codezip
import recr
from recompiler.growth import Growth
from test.test_recr import _apply_patchstream


def _elf(path: Path, loads: list[tuple[int, int, int, int]], payload: bytes) -> None:
    ident = b"\x7fELF\x02\x01\x01" + bytes(9)
    header = pack("<HHIQQQIHHHHHH", 2, 62, 1, 0x401000, 64, 0, 0, 64, 56, len(loads), 0, 0, 0)
    programs = b"".join(
        pack("<IIQQQQQQ", 1, flags, offset, va, va, size, max(1, size), 1)
        for va, offset, size, flags in loads
    )
    path.write_bytes((ident + header + programs).ljust(0x1000, b"\0") + payload)


def _export(path: Path, functions: dict[str, tuple[int, int]]) -> None:
    records = "".join(
        f'<FUNCTION NAME="{name}" ENTRY_POINT="{start:x}">'
        f'<ADDRESS_RANGE START="{start:x}" END="{start + size - 1:x}"/>'
        f'<TYPEINFO_CMT>int {name}(void)</TYPEINFO_CMT></FUNCTION>'
        for name, (start, size) in functions.items()
    )
    path.write_text(f'<PROGRAM><PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default"/>'
                    f'<FUNCTIONS>{records}</FUNCTIONS></PROGRAM>')


def test_duplicate_file_mapping_keeps_live_entry(tmp_path: Path, capsys) -> None:
    binary, xml, output, receipt = (tmp_path / name for name in ("in", "in.xml", "out", "receipt"))
    payload = b"\x90\xc3" + pack("<Q", 0x401000)
    _elf(binary, [(0x401000, 0x1000, 10, 5), (0x402000, 0x1000, 10, 5)], payload)
    _export(xml, {"live": (0x401000, 2), "alias": (0x402000, 2)})
    args = [str(binary), str(xml), "-o", str(output), "-r", str(receipt)]
    assert codezip.main(args) == 0
    assert output.read_bytes() == binary.read_bytes()
    assert yaml.safe_load(receipt.read_text()) == {"freed": []}
    warning = capsys.readouterr().err
    assert "overlapping PT_LOAD file ranges" in warning and "[-Woverlapping-segments]" in warning
    assert all(value in warning for value in ("0x401000", "0x402000", "0x1000", "0x100a"))


def test_both_views_keep_distinct_relative_targets(tmp_path: Path) -> None:
    binary, xml, output, receipt = (tmp_path / name for name in ("in", "in.xml", "out", "receipt"))
    # Call both aliases and exit with the sum of their results. Each alias
    # jumps forward 0x2000 from its own PC using the same five file bytes.
    start = bytes.fromhex("e8 fb0f0000 89c3 e8 f41f0000 01c3 89df b83c000000 0f05")
    jump = bytes.fromhex("e9 fb1f0000")
    payload = start.ljust(0x1000, b"\0") + jump.ljust(0x1000, b"\0")
    payload += bytes.fromhex("b82a000000c3").ljust(0x1000, b"\0") + bytes.fromhex("b82b000000c3 90c3")
    _elf(binary, [(0x401000, 0x1000, len(start), 5), (0x402000, 0x2000, 5, 5), (0x403000, 0x2000, 5, 5),
                  (0x404000, 0x3000, 6, 5), (0x405000, 0x4000, 8, 5)], payload)
    binary.chmod(0o755)
    _export(xml, {"first": (0x404000, 6), "second": (0x405000, 6), "unused": (0x405006, 2)})
    assert codezip.main([str(binary), str(xml), "-o", str(output), "-r", str(receipt)]) == 0
    assert output.read_bytes() == binary.read_bytes()[:-2] + b"\xff\xff"
    for program in (binary, output):
        assert subprocess.run([program], timeout=5).returncode == 85


def test_nested_file_overlaps_and_zero_fill(tmp_path: Path) -> None:
    path = tmp_path / "nested"
    # A short nested load ends before a second overlap with the outer load.
    loads = [(0x405000, 0x1010, 8, 5), (0x402000, 0x1004, 2, 4),
             (0x401000, 0x1000, 20, 5), (0x404000, 0x1019, 0, 6), (0x403000, 0x1018, 4, 5)]
    _elf(path, loads, bytes(range(28)))
    image = ELF(path)
    assert image.mapped_segments() == [(va, off, size, max(1, size)) for va, off, size, _ in loads]
    assert image.read(0x405000, 4) == image.read(0x401010, 4) == bytes(range(16, 20))
    assert image.read(0x404000, 1) == b"\0"
    for address in (0x401000, 0x402000, 0x405007):
        with pytest.raises(ELFError, match="overlapping PT_LOAD file ranges"):
            image.write(address, b"x")
    assert image.image_bytes() == path.read_bytes()
    image.write(0x403000, b"x")
    assert image.read(0x403000, 1) == b"x"


@pytest.mark.parametrize("overlap", [False, True])
def test_outline_sites_in_partially_aliased_segment(tmp_path: Path, overlap: bool) -> None:
    binary, xml, output, receipt = (tmp_path / name for name in ("in", "in.xml", "out", "receipt"))
    # Three live functions and a separate spare. A non-executable view
    # shares only the final byte of the pointer table after the functions.
    body = bytes.fromhex("b8 01 00 00 00 b9 02 00 00 00 ba 03 00 00 00 01 c8 01 d0 c3")
    sites = {f"f{i}": (0x401001 + i * len(body), len(body)) for i in range(3)}
    code = b"\xc3" + body * 3 + b"".join(pack("<Q", address) for address, _ in sites.values())
    _elf(binary, [(0x401000, 0x1000, len(code), 5), (0x402000, 0x1000 + len(code) - overlap, 1, 4),
                  (0x403000, 0x2000, 128, 5)], code.ljust(0x1000, b"\0") + b"\x90" * 127 + b"\xc3")
    _export(xml, {**sites, "spare": (0x403000, 128)})
    assert codezip.main([str(binary), str(xml), "-o", str(output), "-r", str(receipt)]) == 0
    result = ELF(output)
    if overlap:
        assert result.read(0x401000, len(code)) == code
        assert yaml.safe_load(receipt.read_text()) == {
            "freed": [{"address": 0x403000, "length": 128, "permissions": "rx"}],
        }
    else:
        for start, _ in sites.values():
            assert result.read(start, 1) == b"\xe8"


def _partial(tmp_path: Path, overlap: int) -> tuple[Path, Path]:
    binary, xml = tmp_path / "in", tmp_path / "in.xml"
    # Only the last byte of the first load can overlap. Both candidate
    # functions lie outside the intersection. The pointer keeps target live.
    function = bytes.fromhex("b8 2a 00 00 00 c3")
    payload = function + pack("<Q", 0x403000) + b"\x90" * 2 + function
    payload = payload.ljust(0x1000, b"\0") + function + b"\x90" * 137 + b"\xc3"
    _elf(binary, [(0x402000, 0x100e - overlap, 8 + overlap, 5), (0x401000, 0x1000, 14, 5),
                  (0x403000, 0x2000, 144, 5)], payload)
    _export(xml, {"first": (0x401000, 6), "second": (0x402002 + overlap, 6),
                  "target": (0x403000, 6), "spare": (0x403010, 128)})
    return binary, xml


@pytest.mark.parametrize("compact", [True, False], ids=["codezip", "recr"])
def test_one_byte_overlap_warning_and_unrelated_space(tmp_path: Path, capsys, compact: bool) -> None:
    source, output, receipt = (tmp_path / name for name in ("hook.re.c", "out", "receipt"))
    source.write_text("int @target(void) { return 17; }")
    run = codezip.main if compact else recr.main
    binary, xml = _partial(tmp_path, 0)
    args = [str(binary), str(xml), *([] if compact else [str(source)]), "-o", str(output), "-r", str(receipt)]
    assert run([*args, "-Werror"]) == 0
    assert "overlapping-segments" not in capsys.readouterr().err
    if compact:
        assert ELF(output).read(0x402002, 6) == b"\xff" * 6
    previous = output.read_bytes(), receipt.read_bytes()
    _partial(tmp_path, 1)
    assert run([*args, "-Werror=overlapping-segments"]) == 1
    assert "[-Werror=overlapping-segments]" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous

    for flags in ([], ["-Werror", "-Wno-overlapping-segments"]):
        assert run([*args, *flags]) == 0
        assert capsys.readouterr().err.count("[-Woverlapping-segments]") == (0 if flags else 1)
        assert output.read_bytes()[:0x2000] == binary.read_bytes()[:0x2000]
        report = yaml.safe_load(receipt.read_text())
        assert all(item["address"] >= 0x403000 for ranges in report.values() for item in ranges)
        if compact:
            assert report == {"freed": [{"address": 0x403010, "length": 128, "permissions": "rx"}]}
            assert ELF(output).read(0x403000, 6) == ELF(binary).read(0x403000, 6)
        else:
            assert ELF(output).read(0x403000, 1) == b"\xe9"
            assert len(output.read_bytes()) == len(binary.read_bytes())


def test_hooks_cannot_write_either_alias(tmp_path: Path, capsys) -> None:
    binary, xml = _partial(tmp_path, 1)
    source, output, receipt, patch = (tmp_path / name for name in ("hook.re.c", "out", "receipt", "patch"))
    args = [str(binary), str(xml), str(source), "-o", str(output), "-r", str(receipt), "--patchstream", str(patch)]
    source.write_text("int @target(void) { return target() + 1; }")
    assert recr.main(args) == 0
    assert "[-Woverlapping-segments]" in capsys.readouterr().err
    assert output.read_bytes() == _apply_patchstream(ELF(binary), patch.read_bytes(), "Q")
    assert output.read_bytes()[:0x2000] == binary.read_bytes()[:0x2000]
    previous = output.read_bytes(), receipt.read_bytes(), patch.read_bytes()
    assert recr.main(["--inspect", "--json", str(binary), str(xml), "first", "second"]) == 0
    entries = json.loads(capsys.readouterr().out)["entries"]
    assert len(entries) == 2
    for row in entries:
        assert row["hook"] is None
        for key in ("normal_error", "forced_error"):
            assert row[key]["reason"] == "overlapping-segments"
    for marker, name in (("@", "first"), ("@@", "second")):
        source.write_text(f"int {marker}{name}(void) {{ return 17; }}")
        assert recr.main([*args, "-Wno-overlapping-segments"]) == 1
        assert "overlapping PT_LOAD file ranges" in capsys.readouterr().err
        assert (output.read_bytes(), receipt.read_bytes(), patch.read_bytes()) == previous


@pytest.mark.parametrize("size", [32, 33])
def test_growth_preserves_shared_elf_header(tmp_path: Path, size: int) -> None:
    binary, output = tmp_path / "in", tmp_path / "out"
    # ELF64 e_phoff is the first field changed by growth, at file offset 32.
    _elf(binary, [(0x401000, 0, size, 4), (0x402000, 0, 1, 4)], b"")
    growth = Growth(ELF(binary))
    growth.allocate(16, 1, 5)
    if size == 32:
        image = growth.materialize(output)
        assert image.read(0x401000, size) == binary.read_bytes()[:size]
    else:
        output.write_bytes(b"previous")
        with pytest.raises(ValueError, match="overlapping PT_LOAD file ranges"):
            growth.materialize(output)
        assert output.read_bytes() == b"previous"
