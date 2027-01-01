"""Read MinGW's relocatable x86 COFF output and describe its fixups."""

from __future__ import annotations

from pathlib import Path
from struct import Struct, unpack_from
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from recompiler.placement import Object

ADDR64, ADDR32, ADDR32NB, REL32, REL32_5 = 1, 2, 3, 4, 9
RELOCATION = Struct("<IIH")


def relocation_name(kind: int) -> str:
    if REL32 <= kind <= REL32_5:
        return "IMAGE_REL_AMD64_REL32" + (f"_{kind - REL32}" if kind != REL32 else "")
    return {
        ADDR64: "IMAGE_REL_AMD64_ADDR64", ADDR32: "IMAGE_REL_AMD64_ADDR32",
        ADDR32NB: "IMAGE_REL_AMD64_ADDR32NB",
    }.get(kind, f"AMD64 COFF relocation {kind}")


def relocation_format(kind: int) -> tuple[int, bool]:
    if kind == ADDR64:
        return 8, False
    if kind in (ADDR32, ADDR32NB):
        return 4, False
    if REL32 <= kind <= REL32_5:
        return 4, True
    raise ValueError(f"unsupported {relocation_name(kind)}")


def read(path: Path, *, guarded: bool = False, bits: int = 64) -> Object:
    # This back end builds the same placement model as the ELF object reader.
    from recompiler.placement import Object, Relocation, Section, Symbol

    data = path.read_bytes()

    def span(offset: int, size: int) -> bytes:
        if offset < 0 or size < 0 or offset + size > len(data):
            raise ValueError(f"truncated COFF object {path} at file offset {offset:#x}")
        return data[offset:offset + size]

    machine, count, _, sym_offset, sym_count, optional_size, flags = unpack_from("<HHIIIHH", span(0, 20))
    if machine != (0x14c if bits == 32 else 0x8664) or optional_size or flags & 2:
        arch = "i386" if bits == 32 else "AMD64"
        raise ValueError(f"GCC must produce an {arch} relocatable COFF object. Check --cc and flags after -- ({path})")
    if not sym_offset or not sym_count:
        raise ValueError(f"COFF object {path} has no symbol table")
    string_offset = sym_offset + sym_count * 18
    size, = unpack_from("<I", span(string_offset, 4))
    if size < 4:
        raise ValueError(f"invalid COFF string table in {path}")
    strings = span(string_offset, size)

    def name_at(offset: int) -> str:
        end = strings.find(b"\0", offset)
        if offset < 4 or end < 0:
            raise ValueError(f"invalid COFF string offset {offset:#x} in {path}")
        return strings[offset:end].decode("ascii", "replace")

    sections = {}
    relocs = {}
    for index in range(1, count + 1):
        name, _, _, size, start, fixups, _, number, _, flags = unpack_from(
            "<8sIIIIIIHHI", span(20 + (index - 1) * 40, 40),
        )
        name = name.rstrip(b"\0")
        if name.startswith(b"/"):
            name = name_at(int(name[1:])).encode()
        label = name.decode("ascii", "replace")
        if flags & 0x800 or not flags & 0xE0 or not size:
            continue
        if label.startswith(".tls"):
            raise ValueError(f"unsupported COFF extension TLS section {label!r}")
        if guarded and label in (".gfids$y", ".giats$y"):
            # These contain COFF symbol indices, which GNU ld -r renumbers.
            # Infer the final addresses from the retained relocations instead.
            continue
        if label.startswith((
            ".CRT", ".ctors", ".dtors", ".idata", ".didat", ".edata", ".reloc", ".gfids", ".giats", ".gljmp",
        )):
            raise ValueError(f"unsupported COFF extension loader section {label!r}")
        alignment = (flags >> 20) & 15
        if alignment > 14 or flags & 0x01000000:
            raise ValueError(f"unsupported alignment or extended relocation count in COFF section {label!r}")
        payload = span(start, size) if start else bytes(size)
        permissions = 2 | (1 if flags & 0x80000000 else 0) | (4 if flags & 0x20000000 else 0)
        sections[index] = Section(label, payload, permissions, 1 << max(0, alignment - 1))
        relocs[index] = span(fixups, number * RELOCATION.size)

    by_index = {}
    symbols = {}
    functions = []
    external_names: dict[str, str] = {}
    index = 0
    while index < sym_count:
        raw, value, section, type_, storage, aux = unpack_from("<8sIhHBB", span(sym_offset + index * 18, 18))
        name = name_at(unpack_from("<I", raw, 4)[0]) if raw[:4] == bytes(4) else raw.rstrip(b"\0").decode("ascii", "replace")
        if bits == 32 and storage == 2:
            # i386 COFF adds one underscore to C identifiers.
            undecorated = "__imp_" + name[len("__imp__"):] if name.startswith("__imp__") else name.removeprefix("_")
            if external_names.setdefault(undecorated, name) != name:
                raise ValueError(f"ambiguous i386 COFF symbol {undecorated!r} in {path}")
            name = undecorated
        if section == 0:
            selected = "SHN_UNDEF" if storage == 2 and not value else "COFF_UNSUPPORTED"
        else:
            selected = "SHN_ABS" if section == -1 else section
        symbol = Symbol(name, selected, value)
        by_index[index] = symbol
        if selected in sections:
            if storage == 2:
                symbols[name] = symbol
            if guarded and type_ & 0x30 == 0x20 and sections[selected].flags & 4:
                functions.append(symbol)
        index += 1 + aux
    if index != sym_count:
        raise ValueError(f"invalid COFF auxiliary symbols in {path}")

    for index, section in sections.items():
        for offset, symbol_index, kind in RELOCATION.iter_unpack(relocs[index]):
            if not kind:
                continue
            if bits == 32:
                # Normalize i386 DIR32, DIR32NB and REL32 to the shared fixup model.
                if kind not in (6, 7, 20):
                    raise ValueError(f"unsupported i386 COFF relocation {kind} in {section.name}")
                kind = {6: ADDR32, 7: ADDR32NB, 20: REL32}[kind]
            symbol = by_index.get(symbol_index)
            if symbol is None:
                raise ValueError(f"invalid COFF symbol index {symbol_index} in {section.name}")
            try:
                width, _ = relocation_format(kind)
            except ValueError:
                # Report all unsupported fixups in the placement preflight.
                addend = 0
            else:
                if offset + width > len(section.data):
                    raise ValueError(f"{relocation_name(kind)} extends outside {section.name}+{offset:#x}")
                addend = int.from_bytes(section.data[offset:offset + width], "little", signed=True)
            section.relocations.append(Relocation(offset, kind, symbol, addend))
    return Object(sections, symbols, tuple(functions))
