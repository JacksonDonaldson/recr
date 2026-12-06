"""AMD64 COFF extension loading and placement without MinGW."""

from dataclasses import replace
from struct import pack

import pytest

from isa.x86_64 import X86_64ISA
from recompiler.exports import Exports, Segment
from recompiler.placement import Object, Space, place, validate_relocations
from recompiler.target import X86_64


BASE = 0x180000000
PE_TARGET = replace(X86_64, pe_image_base=BASE, position_independent=True)


def coff_object(kind: int, *, symbol_index: int = 0, addend: int = 0) -> bytes:
    section = pack("<8sIIIIIIHHI", b".data", 0, 0, 8, 60, 68, 0, 1, 0, 0xC0400040)
    header = pack("<HHIIIHH", 0x8664, 1, 0, 78, 1, 0, 0)
    symbol = pack("<8sIhHBB", b"imported", 0, 0, 0, 2, 0)
    return header + section + pack("<qIIH", addend, 0, symbol_index, kind) + symbol + pack("<I", 4)


@pytest.mark.parametrize(("kind", "addend", "expected"), [
    (1, 0, 0x180004000),
    (1, -1, 0x180003FFF),
    (3, 0, 0x4000),
    (4, -1, 0x2FFB),
    (5, 0, 0x2FFB),
    (6, 0, 0x2FFA),
    (7, 0, 0x2FF9),
    (8, 0, 0x2FF8),
    (9, 0, 0x2FF7),
])
def test_coff_relocation_fields(tmp_path, kind, addend, expected) -> None:
    path = tmp_path / "extension.o"
    path.write_bytes(coff_object(kind, addend=addend))
    extension = Object.read(path, PE_TARGET)
    assert extension.imports() == {"imported"}
    imports = {"imported": BASE + 0x4000}
    assert validate_relocations(extension, imports, PE_TARGET) == []
    address = BASE + 0x1000
    exports = Exports({}, {}, {}, [Segment(address, 8, 8, 6)], [], set(), PE_TARGET)
    fragment, = place(extension, Space([(address, 8)], exports), imports, X86_64ISA(), PE_TARGET)
    assert fragment.address == address
    width = 8 if kind == 1 else 4
    assert fragment.data[:width] == expected.to_bytes(width, "little")


def test_coff_rejects_absolute_32bit_aslr_fixups(tmp_path) -> None:
    path = tmp_path / "extension.o"
    path.write_bytes(coff_object(2))
    extension = Object.read(path, PE_TARGET)
    error, = validate_relocations(extension, {"imported": 0x400100}, PE_TARGET)
    assert "IMAGE_REL_AMD64_ADDR32 at .data+0x0" in error
    assert "requires a 64-bit base relocation" in error


def test_coff_rejects_relocations_to_unknown_symbols(tmp_path) -> None:
    path = tmp_path / "extension.o"
    path.write_bytes(coff_object(1, symbol_index=1))
    with pytest.raises(ValueError, match="invalid COFF symbol index 1"):
        Object.read(path, PE_TARGET)


def test_coff_rejects_new_loader_import_sections(tmp_path) -> None:
    path = tmp_path / "extension.o"
    payload = bytearray(coff_object(1))
    payload[20:28] = b".idata$5"
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="unsupported COFF extension loader section"):
        Object.read(path, PE_TARGET)
