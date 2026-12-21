"""PowerPC System V and ELFv2 static extension fixups."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

from binary.elf import ELF
from isa.powerpc import encoding

if TYPE_CHECKING:
    from binary.binary import Binary
    from ir import Function
    from recompiler.placement import Relocation, Section, Symbol
    from recompiler.target import Target


_ADDR32, _ADDR16, _LO, _HI, _HA = 1, 3, 4, 5, 6
REL24, _REL14, _REL32, _ADDR64, _REL64 = 10, 11, 26, 38, 44
_REL16_LO, _REL16_HA = 250, 252
_FIELDS = {_ADDR32: 4, _ADDR16: 2, _REL32: 4, _ADDR64: 8, _REL64: 8}


def relocation_name(kind: int, bits: int) -> str:
    suffix = {
        _ADDR32: "ADDR32", _ADDR16: "ADDR16", _LO: "ADDR16_LO", _HI: "ADDR16_HI", _HA: "ADDR16_HA",
        REL24: "REL24", _REL14: "REL14", _REL32: "REL32", _ADDR64: "ADDR64", _REL64: "REL64",
        _REL16_LO: "REL16_LO", _REL16_HA: "REL16_HA",
    }.get(kind)
    if suffix is None:
        return f"PowerPC relocation type {kind}"
    return f"R_PPC64_{suffix}" if bits == 64 else f"R_PPC_{suffix}"


def toc_prologue(data: bytes, order: str) -> bool:
    return (len(data) == 8 and int.from_bytes(data[:4], order) >> 16 == 0x3C4C
            and int.from_bytes(data[4:], order) >> 16 == 0x3842)


def hook_body(image: Binary, entry: Function, functions: list[Function], order: str) -> Function:
    """Follow Ghidra's separate ELFv2 global entry to its adjacent local body."""
    start = entry.start_address
    if entry.length != 8 or not toc_prologue(image.read(start, 8), order):
        return entry
    if isinstance(image, ELF) and image.ppc64_local_entries.get(start, 8) != 8:
        return entry
    local = [f for f in functions if f.start_address == start + 8 and f.name == "." + entry.name]
    if len(local) != 1:
        raise ValueError(f"PowerPC64 global entry {entry.name!r} requires one local body at {start + 8:#x}")
    return local[0]


def use_local_entries(section: Section, entries: set[int], target: Target) -> None:
    # Direct calls enter with the original image's r2. A TOC-independent
    # extension can retain it by skipping the ELFv2 global entry sequence.
    # Other TOC relocations are rejected by validate_relocation.
    offset = 2 if target.byteorder == "big" else 0
    for entry in entries:
        pair = [r for r in section.relocations if entry <= r.offset < entry + 8]
        expected = {(entry + offset, _REL16_HA, offset), (entry + offset + 4, _REL16_LO, offset + 4)}
        if (not section.flags & 4 or entry % 4
                or not toc_prologue(section.data[entry:entry + 8], target.byteorder)
                or len(pair) != 2 or any(r.symbol.name != ".TOC." for r in pair)
                or {(r.offset, r.kind, r.addend) for r in pair} != expected):
            raise ValueError(f"unsupported PowerPC64 global entry at {section.name}+{entry:#x}")
        section.data = section.data[:entry] + target.padding(8) + section.data[entry + 8:]
        section.relocations = [r for r in section.relocations if r not in pair]


def validate_relocation(section: Section, relocation: Relocation, target: Target) -> tuple[int | None, bool]:
    kind, offset = relocation.kind, relocation.offset
    width = _FIELDS.get(kind, 4 if kind in (REL24, _REL14) else 2)
    if not 0 <= offset <= len(section.data) - width:
        raise ValueError(f"{width}-byte relocation extends outside the section")
    if kind in _FIELDS and width <= target.bits // 8:
        return (None if kind in (_REL32, _REL64) else width), False
    if kind in (REL24, _REL14):
        word = int.from_bytes(section.data[offset:offset + 4], target.byteorder)
        if (not section.flags & 4 or offset % 4 or word & 2
                or word >> 26 != (18 if kind == REL24 else 16)):
            raise ValueError(f"expected an aligned relative PowerPC branch, got {word:#010x}")
    elif kind not in (_LO, _HI, _HA) or target.bits != 32:
        raise ValueError(f"unsupported PowerPC relocation {kind}")
    return None, False


def apply(section: Section, relocation: Relocation, resolve: Callable[[Symbol, int], int], target: Target) -> None:
    validate_relocation(section, relocation, target)
    kind, offset = relocation.kind, relocation.offset
    address = section.address(offset)
    value = resolve(relocation.symbol, relocation.addend)
    if not 0 <= value < 1 << target.bits:
        raise ValueError(f"PowerPC relocation target {value:#x} outside the address space")
    signed = kind in (_REL32, _REL64)
    if signed:
        value -= address
    elif kind in (REL24, _REL14):
        word = int.from_bytes(section.data[offset:offset + 4], target.byteorder)
        value = encoding.encode(word, address, value, target.bits)
    elif kind in (_LO, _HI, _HA):
        if kind != _LO:
            value = (value + (0x8000 if kind == _HA else 0)) >> 16
        value &= 0xFFFF
    width = _FIELDS.get(kind, 4 if kind in (REL24, _REL14) else 2)
    section.write_word(address, value, width, signed=signed, byteorder=target.byteorder)
