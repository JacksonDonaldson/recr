"""Tests for ELF binary support."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from elftools.elf.elffile import ELFFile
import pytest

from binary.binary import Binary, UnsupportedBinaryFormat
from binary.elf import ELF, ELFError
from binary.permissions import PermissionRange
from input_parser import parse_re_file


@pytest.fixture(scope="module")
def headers(sample_elf: Path) -> Iterator[ELFFile]:
    """Read expected symbol and segment locations independently of Binary."""
    with sample_elf.open("rb") as stream:
        yield ELFFile(stream)


@pytest.fixture(scope="module")
def writable_load(headers: ELFFile):
    return next(segment for segment in headers.iter_segments(type="PT_LOAD")
                if segment["p_flags"] & 2 and segment["p_memsz"] > segment["p_filesz"])


def test_binary_constructor_routes_elf(sample_elf: Path) -> None:
    binary = Binary(sample_elf)

    assert isinstance(binary, ELF)
    assert isinstance(Binary.open(sample_elf), ELF)


@pytest.mark.parametrize("kind", ["duplicate", "nested", "partial", "empty", "adjacent"])
def test_load_overlap_in_unsorted_headers(sample_elf: Path, headers: ELFFile, tmp_path: Path, kind: str) -> None:
    # Repurpose a later note header to put a load out of virtual address order.
    index = next(i for i, segment in enumerate(headers.iter_segments()) if segment["p_type"] == "PT_NOTE")
    first = next(headers.iter_segments(type="PT_LOAD"))
    start = first["p_vaddr"]
    end = start + first["p_memsz"]
    extra = first.header.copy()
    if kind != "duplicate":
        extra.update(p_align=1, p_filesz=1, p_memsz=1, p_vaddr=start + 1)
    if kind == "partial":
        extra.update(p_vaddr=end - 1, p_memsz=2, p_filesz=2)
    elif kind == "empty":
        extra.update(p_memsz=0, p_filesz=0)
    elif kind == "adjacent":
        extra.update(p_vaddr=end)
    data = bytearray(sample_elf.read_bytes())
    offset = headers["e_phoff"] + index * headers["e_phentsize"]
    data[offset:offset + headers["e_phentsize"]] = headers.structs.Elf_Phdr.build(extra)
    path = tmp_path / "loads.elf"
    path.write_bytes(data)
    if kind in ("empty", "adjacent"):
        image = Binary(path)
        segments = image.mapped_segments()
        assert len(segments) == len(list(headers.iter_segments(type="PT_LOAD"))) + (kind == "adjacent")
        if kind == "adjacent":
            assert segments[-1] == (end, first["p_offset"], 1, 1)
            # The adjacent byte precedes the next load in memory but follows it in the headers.
            next_start = segments[1][0]
            mappings = image.file_backed_permissions()
            assert image.permissions_for([(end, next_start + 1)]) == [
                PermissionRange(next_start, next_start + 1, mappings[1].flags),
                PermissionRange(end, end + 1, first["p_flags"] & 7),
            ]
    else:
        with pytest.raises(ELFError, match="overlapping PT_LOAD"):
            Binary(path)


def test_read_main_function_from_ghidra_export(
    sample_elf: Path, sample_xml: Path, headers: ELFFile,
) -> None:
    result = parse_re_file(str(sample_xml))
    main = next(function for function in result.functions if function.name == "main")

    symbol, = headers.get_section_by_name(".symtab").get_symbol_by_name("main")
    assert main.start_address == symbol["st_value"]
    assert main.length == symbol["st_size"]

    binary = Binary(sample_elf)
    file_offset = binary.virtual_to_file(main.start_address)
    main_bytes = binary.read(main.start_address, main.length)
    file_bytes = sample_elf.read_bytes()

    assert file_offset == next(headers.address_offsets(main.start_address, main.length))
    assert len(main_bytes) == main.length
    assert main_bytes == file_bytes[file_offset : file_offset + main.length]

    # main starts with endbr64 followed by the standard -O0 frame setup, and
    # ends with leave; ret.
    assert main_bytes[:4] == b"\xf3\x0f\x1e\xfa"
    assert main_bytes[4:8] == b"\x55\x48\x89\xe5"
    assert main_bytes[-2:] == b"\xc9\xc3"


def test_virtual_to_file_maps_load_segments(sample_elf: Path, headers: ELFFile) -> None:
    binary = Binary(sample_elf)
    first = next(headers.iter_segments(type="PT_LOAD"))["p_vaddr"]
    assert binary.virtual_to_file(first) == 0
    assert binary.read(first, 4) == b"\x7fELF"

    entry = headers.get_section_by_name(".symtab").get_symbol_by_name("add")[0]["st_value"]
    assert binary.virtual_to_file(entry) == next(headers.address_offsets(entry))
    assert binary.read(entry, 4) == b"\xf3\x0f\x1e\xfa"


def test_mapped_ranges_reports_load_segments(sample_elf: Path, headers: ELFFile) -> None:
    binary = Binary(sample_elf)
    assert binary.mapped_ranges() == sorted(
        (segment["p_vaddr"], segment["p_memsz"]) for segment in headers.iter_segments(type="PT_LOAD")
    )


def test_mapped_segments_describe_the_file_image(sample_elf: Path, headers: ELFFile) -> None:
    binary = Binary(sample_elf)
    segments = binary.mapped_segments()
    assert segments == [
        (s["p_vaddr"], s["p_offset"], s["p_filesz"], s["p_memsz"])
        for s in headers.iter_segments(type="PT_LOAD")
    ]
    for virtual_address, file_offset, file_size, memory_size in segments:
        assert memory_size >= file_size
        assert file_offset + file_size <= len(binary.image_bytes())
        # The first byte of a segment reads back from its file offset.
        assert binary.read(virtual_address, 1) == binary.image_bytes()[
            file_offset : file_offset + 1
        ]


def test_image_revision_changes_only_on_write(sample_elf: Path) -> None:
    binary = Binary(sample_elf)

    before = binary.image_revision()
    entry = binary.symbol_address("add")
    binary.write(entry, b"\x90")

    assert binary.image_revision() == before + 1
    assert binary.image_bytes()[binary.virtual_to_file(entry)] == 0x90


def test_file_backed_permissions_split_relro_and_exclude_bss(
    sample_elf: Path, headers: ELFFile, writable_load,
) -> None:
    binary = Binary(sample_elf)
    relro = next(headers.iter_segments(type="PT_GNU_RELRO"))
    split = relro["p_vaddr"] + relro["p_memsz"]
    start = writable_load["p_vaddr"]
    file_end = start + writable_load["p_filesz"]
    assert start < split < file_end
    assert binary.permissions_for([(split - 1, start + writable_load["p_memsz"])]) == [
        PermissionRange(split - 1, split, 4),
        PermissionRange(split, file_end, 6),
    ]


def test_read_zero_fills_bss(sample_elf: Path, writable_load) -> None:
    binary = Binary(sample_elf)
    start = writable_load["p_vaddr"] + writable_load["p_filesz"]
    size = writable_load["p_memsz"] - writable_load["p_filesz"]
    assert binary.read(start, size) == bytes(size)
    with pytest.raises(ValueError, match="not file-backed"):
        binary.virtual_to_file(start)


def test_unmapped_addresses_are_rejected(sample_elf: Path) -> None:
    binary = Binary(sample_elf)

    with pytest.raises(ValueError, match="not mapped"):
        binary.read(0, 4)
    with pytest.raises(ValueError, match="not mapped"):
        binary.virtual_to_file(0)


def test_write_to_disk_round_trip(sample_elf: Path, tmp_path: Path) -> None:
    binary = Binary(sample_elf)
    output = tmp_path / "sample.copy"

    binary.write_to_disk(output)

    assert output.read_bytes() == sample_elf.read_bytes()
    assert output.stat().st_mode == sample_elf.stat().st_mode


def test_write_patches_only_the_in_memory_image(
    sample_elf: Path, tmp_path: Path
) -> None:
    binary = Binary(sample_elf)
    original = sample_elf.read_bytes()
    address = binary.symbol_address("add")
    file_offset = binary.virtual_to_file(address)

    binary.write(address, b"\xcc\xcc")

    assert binary.read(address, 2) == b"\xcc\xcc"
    assert sample_elf.read_bytes() == original

    output = tmp_path / "patched"
    binary.write_to_disk(output)

    assert output.read_bytes() == (
        original[:file_offset] + b"\xcc\xcc" + original[file_offset + 2 :]
    )


def test_write_rejects_unmapped_addresses(sample_elf: Path) -> None:
    binary = Binary(sample_elf)

    with pytest.raises(ValueError, match="not mapped"):
        binary.write(0, b"\0")
    with pytest.raises(ValueError, match="non-negative"):
        binary.write(-1, b"\0")


def test_write_rejects_non_file_backed_ranges(
    sample_elf: Path, headers: ELFFile, writable_load,
) -> None:
    binary = Binary(sample_elf)
    with pytest.raises(ValueError, match="not file-backed"):
        binary.write(writable_load["p_vaddr"] + writable_load["p_filesz"], b"\0")

    text = next(s for s in headers.iter_segments(type="PT_LOAD") if s["p_flags"] & 1)
    last_byte = text["p_vaddr"] + text["p_filesz"] - 1
    binary.write(last_byte, b"\0")
    with pytest.raises(ValueError, match="not file-backed"):
        binary.write(last_byte, b"\0\0")


def test_write_of_no_bytes_is_a_noop(sample_elf: Path) -> None:
    binary = Binary(sample_elf)

    binary.write(0, b"")


def test_elf_rejects_malformed_file(tmp_path: Path) -> None:
    path = tmp_path / "truncated.elf"
    path.write_bytes(b"\x7fELF")

    with pytest.raises(ELFError, match="failed to parse ELF"):
        ELF(path)
    with pytest.raises(ELFError, match="failed to parse ELF"):
        Binary(path)


def test_binary_constructor_rejects_unrecognized_format(tmp_path: Path) -> None:
    path = tmp_path / "unknown.bin"
    path.write_bytes(b"\0" * 16)

    with pytest.raises(UnsupportedBinaryFormat, match="not a supported binary"):
        Binary(path)
