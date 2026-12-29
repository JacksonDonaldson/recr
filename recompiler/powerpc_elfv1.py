"""Resolve PPC64 ELFv1 descriptors while retaining the executable's TOC."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from struct import iter_unpack
from typing import TYPE_CHECKING

from elftools.elf.elffile import ELFFile

from recompiler import powerpc

if TYPE_CHECKING:
    from recompiler.placement import Object, Symbol


_DESCRIPTOR_SIZE = 24
_TOC = 51


@dataclass(frozen=True)
class Descriptors:
    toc: int
    by_entry: dict[int, int] = field(hash=False)
    data_ranges: tuple[tuple[int, int], ...]


def read_descriptors(elf: ELFFile) -> Descriptors:
    """Require one TOC so direct calls can share r2 without linker stubs."""
    opd = elf.get_section_by_name(".opd")
    start, size = opd["sh_addr"], opd["sh_size"]
    if (opd["sh_type"] != "SHT_PROGBITS" or opd["sh_flags"] & 0x806 != 2
            or start % 8 or not size or size % _DESCRIPTOR_SIZE
            or list(elf.address_offsets(start, size)) != [opd["sh_offset"]]):
        raise ValueError("expected a mapped ELFv1 .opd table of aligned 24-byte descriptors")
    executable = [
        (s["p_vaddr"], s["p_vaddr"] + s["p_filesz"]) for s in elf.iter_segments("PT_LOAD") if s["p_flags"] & 1
    ]
    entries = {}
    toc = None
    records = iter_unpack("<QQQ" if elf.little_endian else ">QQQ", opd.data())
    for index, (entry, base, environment) in enumerate(records):
        address = start + index * _DESCRIPTOR_SIZE
        if entry % 4 or not any(lo <= entry and entry + 4 <= hi for lo, hi in executable):
            raise ValueError(f"ELFv1 descriptor at {address:#x} has invalid code entry {entry:#x}")
        if entry in entries:
            raise ValueError(f"ambiguous ELFv1 descriptors for code entry {entry:#x}")
        if base % 8 or toc is not None and base != toc:
            raise ValueError("ELFv1 descriptors require a single aligned TOC base")
        if environment:
            raise ValueError(f"unsupported ELFv1 environment at descriptor {address:#x}")
        entries[entry] = address
        toc = base
    assert toc is not None
    data_ranges = tuple(
        (s["sh_addr"], s["sh_addr"] + s["sh_size"]) for s in elf.iter_sections() if s["sh_flags"] & 6 == 2
    )
    return Descriptors(toc, entries, data_ranges)


def resolve_entries(obj: Object, abi: Descriptors) -> None:
    """Resolve hook labels and branch targets to code. Keep data references to .opd."""
    from recompiler.placement import Symbol

    for index, opd in obj.sections.items():
        if opd.name != ".opd":
            continue
        relocations = sorted(opd.relocations, key=lambda r: r.offset)
        if (opd.flags & 4 or opd.alignment < 8 or any(opd.data)
                or len(opd.data) % _DESCRIPTOR_SIZE or len(relocations) != 2 * (len(opd.data) // _DESCRIPTOR_SIZE)):
            raise ValueError("invalid ELFv1 extension .opd layout")
        entries = {}
        for i, offset in enumerate(range(0, len(opd.data), _DESCRIPTOR_SIZE)):
            code, toc = relocations[2 * i:2 * i + 2]
            section = obj.sections.get(code.symbol.section)
            start = code.symbol.offset + code.addend
            if (code.offset != offset or code.kind != powerpc.ADDR64 or section is None
                    or not section.flags & 4 or start % 4 or not 0 <= start <= len(section.data) - 4
                    or toc.offset != offset + 8 or toc.kind != _TOC or toc.addend
                    or toc.symbol != Symbol("", "SHN_UNDEF", 0)):
                raise ValueError(f"invalid ELFv1 extension descriptor at .opd+{offset:#x}")
            entries[offset] = replace(code.symbol, offset=start)
            relocations[2 * i + 1] = replace(toc, kind=powerpc.ADDR64, symbol=Symbol(".TOC.", "SHN_ABS", abi.toc))
        opd.relocations = relocations

        def entry(symbol: Symbol, addend: int = 0) -> Symbol:
            offset = symbol.offset + addend
            if offset not in entries:
                raise ValueError(f"no ELFv1 extension descriptor at .opd+{offset:#x}")
            return replace(entries[offset], name=symbol.name)

        for name, symbol in obj.symbols.items():
            if symbol.section == index:
                obj.symbols[name] = entry(symbol)
        for section in obj.sections.values():
            for i, r in enumerate(section.relocations):
                if r.kind in powerpc.BRANCHES and r.symbol.section == index:
                    section.relocations[i] = replace(r, symbol=entry(r.symbol, r.addend), addend=0)


def bind_imports(
    obj: Object, abi: Descriptors, imports: dict[str, int], functions: set[str], hooks: set[str], aliases: dict[str, str],
) -> None:
    """Address-taken originals need descriptors pointing at their eventual trampolines."""
    from recompiler.placement import Relocation, Section, Symbol

    originals: dict[str, Symbol] = {}
    index = max(obj.sections, default=0) + 1
    pointers = Section(".opd.trampolines", b"", 2, 8)
    for section in obj.sections.values():
        for i, r in enumerate(section.relocations):
            name = r.symbol.name
            if r.symbol.section != "SHN_UNDEF" or name not in imports:
                continue
            address = imports[name]
            descriptor = abi.by_entry.get(address)
            if descriptor is None:
                # GCC emits untyped ADDR64 imports for both data and function
                # pointers. A bare code label cannot serve as a descriptor.
                if (name in functions or r.kind in powerpc.BRANCHES
                        or not any(lo <= address < hi for lo, hi in abi.data_ranges)):
                    raise ValueError(f"ELFv1 import {name!r} lacks a function descriptor")
                continue
            if r.addend:
                raise ValueError(f"unsupported ELFv1 function addend for {name!r}")
            if r.kind in powerpc.BRANCHES:
                continue
            original = aliases.get(name, name)
            if original in hooks:
                if original not in originals:
                    offset = len(pointers.data)
                    originals[original] = Symbol(original, index, offset)
                    pointers.data += bytes(_DESCRIPTOR_SIZE)
                    pointers.relocations.extend((
                        Relocation(offset, powerpc.ADDR64, Symbol(original, "SHN_UNDEF", 0), 0),
                        Relocation(offset + 8, powerpc.ADDR64, Symbol(".TOC.", "SHN_ABS", abi.toc), 0),
                    ))
                pointer = originals[original]
            else:
                pointer = Symbol(name, "SHN_ABS", descriptor)
            section.relocations[i] = replace(r, symbol=pointer)
    if originals:
        obj.sections[index] = pointers
