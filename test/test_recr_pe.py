"""AMD64 COFF extension loading and placement without MinGW."""

from dataclasses import replace
from struct import pack

import pytest

from binary.permissions import PermissionRange
from isa.x86_64 import X86_64ISA
from recompiler.placement import (
    Object, Relocation, Section, Space, Symbol, extension_saves_x87_pointer, place,
    validate_relocations, x86_original_entries,
)
from recompiler.target import Target, X86_64


BASE = 0x180000000
PE_TARGET = replace(X86_64, pe_image_base=BASE, position_independent=True)


@pytest.mark.parametrize("flags,raw,observer", [
    (6, "d937c3", True),    # Executable FNSTENV [RDI].
    (2, "d937c3", False),   # The same bytes in a data section.
    (6, "d93fc3", False),   # FNSTCW saves only the control word.
])
@pytest.mark.parametrize("target", [X86_64, PE_TARGET], ids=["elf", "coff"])
def test_x86_object_x87_observer(flags: int, raw: str, observer: bool, target: Target) -> None:
    """Intel SDM vol. 2B FNSTENV and FNSTCW, with executable section permissions."""
    extension = Object({1: Section(".section", bytes.fromhex(raw), flags, 1)}, {})
    assert extension_saves_x87_pointer(X86_64ISA(), extension, target) is observer


@pytest.mark.parametrize("target,addend", [(X86_64, 2), (PE_TARGET, 6)], ids=["elf", "coff"])
def test_x86_imported_entry_addend(target: Target, addend: int) -> None:
    """Both CALL fixups address the symbol plus six bytes through different bases."""
    observer = Symbol("observe", "SHN_UNDEF", 0)
    local = Symbol("local", 1, 0)
    text = Section(".text", bytes.fromhex("e800000000 e800000000 c3"), 6, 1,
                   [Relocation(1, 4, observer, addend), Relocation(6, 4, local, addend)])
    # An ELF field in executable bytes can also hold a table entry.
    assert set(x86_original_entries(X86_64ISA(), Object({1: text}, {}), {"observe": BASE}, target)) == {
        BASE, BASE + 6, BASE + addend,
    }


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
    space = Space([PermissionRange(address, address + 8, 6)])
    fragment, = place(extension, space, imports, X86_64ISA(), PE_TARGET)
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


def test_i386_coff_fixups(tmp_path):
    from recompiler.target import X86_32

    target = replace(X86_32, pe_image_base=0x10000000, position_independent=True)
    path = tmp_path / "extension.o"
    path.write_bytes(coff_object(6))
    with pytest.raises(ValueError, match="i386 relocatable COFF"):
        Object.read(path, target)
    for kind, normalized in ((6, 2), (7, 3), (20, 4)):
        path.write_bytes(b"\x4c\x01" + coff_object(kind)[2:])
        obj = Object.read(path, target)
        relocation, = obj.sections[1].relocations
        assert relocation.kind == normalized
    path.write_bytes(b"\x4c\x01" + coff_object(1)[2:])
    with pytest.raises(ValueError, match="unsupported i386 COFF relocation 1"):
        Object.read(path, target)
