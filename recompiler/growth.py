"""Allocate overflow sections and add their file and loader mappings."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from io import BytesIO
from pathlib import Path
import shutil
from struct import pack_into, unpack_from

from elftools.construct import Container
from elftools.elf.elffile import ELFFile

from binary.elf import ELF
from binary.pe import PE
from binary.permissions import PermissionRange


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _compact_address(base: int, cursor: int, modulus: int, align: int, residue: int = 0) -> int:
    """Match the first usable file offset on a fresh virtual page."""
    offset = _align(cursor - residue, align) + residue
    return base + (offset - base) % max(modulus, align)


@dataclass(frozen=True)
class _Layout:
    end: int
    page: int
    limit: int
    names: set[str]
    file_end: int


@dataclass
class Addition:
    name: str
    start: int
    end: int
    flags: int
    used: int = 0
    alignment: int = 1

    @property
    def size(self) -> int:
        return self.end - self.start

    def file_offset(self, cursor: int, page: int) -> int:
        # A later allocation in the same group can raise its load alignment.
        return cursor + (self.start - cursor) % max(page, self.alignment)


class Growth:
    """Append allocations in permission order, keeping each group contiguous."""

    def __init__(self, image: ELF | PE, *, compact: bool = True):
        self.image = image
        self.compact = compact and isinstance(image, ELF)
        self.sections: dict[int, Addition] = {}
        self._alignments: dict[int, int] = {}

    def anticipate_alignment(self, flags: int, align: int) -> None:
        """Account for over-aligned sections that may follow a trampoline."""
        self._alignments[flags] = max(self._alignments.get(flags, 1), align)

    @cached_property
    def _layout(self) -> _Layout:
        image = self.image
        data = image.image_bytes()
        if isinstance(image, PE):
            pe, = unpack_from("<I", data, 60)
            alignment, file_align = unpack_from("<II", data, pe + 24 + 32)
            if (alignment < 4096 or alignment & (alignment - 1) or file_align & (file_align - 1)
                    or not 512 <= file_align <= min(alignment, 65536) or image.image_size % alignment):
                raise ValueError("cannot add PE sections with invalid or unsupported image alignment")
            return _Layout(image.image_base + image.image_size, alignment,
                           min(1 << image.bits, image.image_base + (1 << 32)), {s.name for s in image.sections}, len(data))

        elf = ELFFile(BytesIO(data))
        end = max(address + size for address, size in image.mapped_ranges())
        loads = list(elf.iter_segments(type="PT_LOAD"))
        alignment = max(4096, *(s["p_align"] for s in loads))
        if alignment & (alignment - 1):
            raise ValueError("cannot add ELF sections with invalid segment alignment")
        # Keep distinct permission groups on distinct loader pages, even
        # when a single original load advertised only 4 KiB alignment.
        page = 65536 if image.machine in ("EM_AARCH64", "EM_PPC", "EM_PPC64") else min(alignment, 65536)
        # The loader cannot clear the tail of a read-only file page. Keep
        # any zero-filled bytes there intact when extending a stripped ELF.
        cursor = len(data)
        for load in loads:
            if load["p_filesz"] and not load["p_flags"] & 2:
                last = load["p_offset"] + load["p_filesz"]
                cursor = max(cursor, min(load["p_offset"] + load["p_memsz"], _align(last, page)))
        return _Layout(end, page, 1 << elf.elfclass, {s.name for s in elf.iter_sections()}, cursor)

    def allocate(
        self, size: int, align: int, flags: int, *, bounds: tuple[int, int] | None = None, residue: int = 0,
        allowed_starts: tuple[int, ...] | None = None,
        excluded_starts: frozenset[int] = frozenset(),
    ) -> PermissionRange:
        layout = self._layout
        end, alignment, limit = layout.end, layout.page, layout.limit
        last = next(reversed(self.sections.values()), None)
        if last is not None:
            end = last.end
        if flags not in self.sections:
            prefix = {4: ".rodata", 5: ".text", 6: ".data", 7: ".wx"}[flags]
            number = 2
            while f"{prefix}{number}" in layout.names:
                number += 1
            name = f"{prefix}{number}"
            if isinstance(self.image, PE) and len(name) > 8:
                raise ValueError(f"new PE section name {name} exceeds eight bytes")
            end = _align(end, alignment)
            if self.compact and allowed_starts is None:
                cursor = layout.file_end
                for previous in self.sections.values():
                    cursor = previous.file_offset(cursor, alignment) + previous.size
                # Match the whole group's alignment without forcing the
                # first allocation to start at an over-aligned boundary.
                modulus = max(alignment, self._alignments.get(flags, 1))
                address = _compact_address(end, cursor, modulus, align, residue)
                if address + size <= limit and (bounds is None or bounds[0] <= address <= bounds[1]):
                    end = address
            section = Addition(name, end, end, flags)
        else:
            section = self.sections[flags]
        assert section.end == end
        start = _align(end - residue, align) + residue
        if allowed_starts is not None:
            # The first encodable offset may be inside the next page.
            for at in allowed_starts:
                if at in excluded_starts:
                    continue
                if at >= start and (at - residue) % align == 0 and (bounds is None or bounds[0] <= at <= bounds[1]):
                    start = at
                    break
            else:
                raise ValueError(f"no encodable placement for new section {section.name} at or above {start:#x}")
        else:
            while start in excluded_starts:
                start += align
        if bounds is not None and not bounds[0] <= start <= bounds[1]:
            raise ValueError(f"new section {section.name} at {start:#x} is outside jump range "
                             f"[{bounds[0]:#x}, {bounds[1]:#x}]")
        if start + size > limit:
            raise ValueError(f"new section {section.name} exceeds the image address space")
        if flags not in self.sections:
            if allowed_starts is not None:
                section.start = start
            self.sections[flags] = section
        section.alignment = max(section.alignment, align)
        section.used += size
        section.end = start + size
        return PermissionRange(start, section.end, flags)

    def materialize(self, path: Path) -> ELF | PE:
        data = bytearray(self.image.image_bytes())
        sections = list(self.sections.values())
        if isinstance(self.image, PE):
            _extend_pe(data, self.image, sections)
        else:
            protected = tuple((s.file_offset, s.file_offset + s.file_size) for s in self.image.overlapping_loads)
            data.extend(bytes(self._layout.file_end - len(data)))
            _extend_elf(data, sections, self._layout.page, protected=protected)
        path.write_bytes(data)
        shutil.copymode(self.image.path, path)
        return type(self.image)(path)


def _extend_elf(
    data: bytearray, sections: list[Addition], alignment: int, *, protected: tuple[tuple[int, int], ...] = (),
) -> None:
    """Keep existing indices and mappings. Map the larger program table read-only."""
    elf = ELFFile(BytesIO(data))
    hdr = elf.header
    word = elf.elfclass // 8
    ph, sh = elf.structs.Elf_Phdr, elf.structs.Elf_Shdr
    if hdr.e_phentsize != ph.sizeof() or (hdr.e_shoff and hdr.e_shentsize != sh.sizeof()):
        raise ValueError("cannot extend nonstandard ELF header tables")

    def load(
        address: int, offset: int, size: int, flags: int, kind: str = "PT_LOAD", align: int = alignment,
    ) -> bytes:
        return ph.build(Container(
            p_type=kind, p_flags=flags, p_offset=offset, p_vaddr=address, p_paddr=address,
            p_filesz=size, p_memsz=size, p_align=align,
        ))

    def section(name: int, kind: str, flags: int, address: int, offset: int, size: int, align: int) -> bytes:
        return sh.build(Container(
            sh_name=name, sh_type=kind, sh_flags=flags, sh_addr=address, sh_offset=offset, sh_size=size,
            sh_link=0, sh_info=0, sh_addralign=align, sh_entsize=0,
        ))

    def table(offset: int, count: int, size: int) -> list[bytes]:
        if offset + count * size > len(data):
            raise ValueError("cannot extend a truncated ELF header table")
        return [bytes(data[i:i+size]) for i in range(offset, offset + count * size, size)]

    programs = table(hdr.e_phoff, elf.num_segments(), ph.sizeof())
    headers = table(hdr.e_shoff, elf.num_sections(), sh.sizeof()) or [bytes(sh.sizeof())]
    if hdr.e_shstrndx >= len(headers):
        raise ValueError("cannot extend ELF with invalid section name table index")
    names = elf.get_section(hdr.e_shstrndx) if hdr.e_shstrndx else None
    strings = bytearray(names.data() if names else b"\0")
    if names is None or names["sh_flags"] & 2:
        # Do not move an allocated string table shared with runtime symbols.
        hdr.e_shstrndx = len(headers)
        headers.append(b"")
        string_name = len(strings)
        strings.extend(b".shstrtab\0")
    else:
        string_name = names["sh_name"]
    for item in sections:
        # For PIEs and DSOs the load bias must preserve the alignment of
        # every allocation, including over-aligned objects within a section.
        segment_align = max(alignment, item.alignment)
        offset = item.file_offset(len(data), alignment)
        data.extend(bytes(offset - len(data)))
        programs.append(load(item.start, offset, item.size, item.flags, align=segment_align))
        flags = 2 | (1 if item.flags & 2 else 0) | (4 if item.flags & 1 else 0)
        section_align = min(segment_align, item.start & -item.start)
        headers.append(section(len(strings), "SHT_PROGBITS", flags, item.start, offset, item.size, section_align))
        strings.extend(item.name.encode() + b"\0")
        data.extend(bytes(item.size))

    # Old PHDR slots can be full even when there is ample file space.
    programs = [p for p in programs if ph.parse(p).p_type != "PT_PHDR"]
    count = len(programs) + 2
    size = count * ph.sizeof()
    base = _align(sections[-1].end, alignment)
    address = _compact_address(base, len(data), alignment, word)
    if address + size > 1 << elf.elfclass:
        address = base
    if count >= 65535 or size > 65536 or len(headers) >= 0xff00 or address + size > 1 << elf.elfclass:
        raise ValueError("new ELF header tables exceed loader limits")
    data.extend(bytes((address - len(data)) % alignment))
    hdr.e_phoff = len(data)
    hdr.e_phnum = count
    programs.insert(0, load(address, len(data), size, 4, "PT_PHDR", word))
    programs.append(load(address, len(data), size, 4))
    data.extend(b"".join(programs))

    headers[hdr.e_shstrndx] = section(string_name, "SHT_STRTAB", 0, 0, len(data), len(strings), 1)
    data.extend(strings)
    data.extend(bytes(-len(data) % word))
    hdr.e_shoff = len(data)
    hdr.e_shnum = len(headers)
    hdr.e_shentsize = sh.sizeof()
    data.extend(b"".join(headers))
    # The header is the only in-place change. Keep the original identification
    # bytes, including ABI padding, and check any loads that map the header.
    header = elf.structs.Elf_Ehdr.build(hdr)
    for start, end in protected:
        lo, hi = max(16, start), min(len(header), end)
        if lo < hi and data[lo:hi] != header[lo:hi]:
            raise ValueError("cannot grow ELF because header changes would modify overlapping PT_LOAD file ranges")
    data[16:len(header)] = header[16:]


def _extend_pe(data: bytearray, image: PE, sections: list[Addition]) -> None:
    """Make room for section headers without changing existing RVAs."""
    pe, = unpack_from("<I", data, 60)
    optional = pe + 24
    count, = unpack_from("<H", data, pe + 6)
    optional_size, = unpack_from("<H", data, pe + 20)
    table = optional + optional_size
    alignment, file_align = unpack_from("<II", data, optional + 32)
    headers, = unpack_from("<I", data, optional + 60)
    start = table + count * 40
    end = start + len(sections) * 40
    new_headers = max(headers, _align(end, file_align))
    shift = new_headers - headers
    if count + len(sections) > 96 or any(s.address < image.image_base + new_headers for s in image.sections[1:]):
        raise ValueError("no room for additional PE section headers")
    directories = (image.directory(i) for i in range(image.directory_count))
    protected = image.requires_new_sections and image.loader_metadata.protects(
        image.image_base + start, image.image_base + end,
    )
    if protected or any(data[start:min(end, headers)]) or any(
        rva < end and start < rva + length for rva, length in directories
    ):
        raise ValueError("new PE section headers would overwrite occupied header bytes")
    size = _align(sections[-1].end - image.image_base, alignment)
    if size >= 1 << 32 or image.image_base + size > 1 << image.bits:
        raise ValueError("new PE SizeOfImage exceeds the image address space")

    # Preserve the overlay at EOF and fix file pointers (not RVAs) across both insertions.
    pointers = [pe + 12]
    overlay = headers
    for entry in range(table, start, 40):
        raw_size, raw = unpack_from("<II", data, entry + 16)
        if raw_size:
            overlay = max(overlay, raw + raw_size)
        pointers.extend((entry + 20, entry + 24, entry + 28))
    debug, debug_size = image.directory(6)
    if debug_size:
        if debug_size % 28:
            raise ValueError("invalid PE debug directory size")
        debug_address = image.image_base + debug
        if any(lo < debug_address + debug_size and debug_address < hi
               for lo, hi in image.dynamic_relocations.ranges):
            raise ValueError("debug directory overlaps PE dynamic relocations")
        offset = image.virtual_to_file(image.image_base + debug)
        if not any(s.address <= image.image_base + debug and
                   image.image_base + debug + debug_size <= s.address + s.file_size for s in image.sections):
            raise ValueError("PE debug directory exceeds file-backed section")
        pointers.extend(range(offset + 24, offset + debug_size, 28))
    raw = _align(overlay + shift, file_align)
    added = raw - overlay - shift + sum(_align(s.size, file_align) for s in sections)
    if len(data) + shift + added >= 1 << 32:
        raise ValueError("new PE sections exceed the 32-bit file offset limit")
    for field in pointers:
        pointer, = unpack_from("<I", data, field)
        if pointer >= headers:
            if pointer > len(data):
                raise ValueError("invalid PE file pointer while adding sections")
            pack_into("<I", data, field, pointer + shift + (added if pointer >= overlay else 0))

    data[overlay:overlay] = bytes(added)
    data[headers:headers] = bytes(shift)
    pack_into("<H", data, pe + 6, count + len(sections))
    pack_into("<II", data, optional + 56, size, new_headers)
    for index, item in enumerate(sections):
        raw_size = _align(item.size, file_align)
        code = item.flags & 1
        flags = 0x60000020 if code else 0x40000040
        if item.flags & 2:
            flags |= 0x80000000
        pack_into("<8sIIIIIIHHI", data, start + index * 40, item.name.encode(), item.size,
                  item.start - image.image_base, raw_size, raw, 0, 0, 0, 0, flags)
        total = optional + (4 if code else 8)
        previous, = unpack_from("<I", data, total)
        if previous + raw_size >= 1 << 32:
            raise ValueError("new PE section sizes exceed 32 bits")
        pack_into("<I", data, total, previous + raw_size)
        raw += raw_size
