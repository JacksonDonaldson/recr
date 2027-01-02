"""File mappings and loader metadata for i386 PE32 and AMD64 PE32+ images."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
import shutil
from struct import Struct, pack, unpack_from

from binary import pe_dvrt
from binary.binary import Binary, LoaderMetadata
from binary.permissions import PermissionRange
from parsers.base import ParseResult


EXPORT, IMPORT, EXCEPTION, SECURITY, RELOC, TLS, LOAD_CONFIG, CLR = 0, 1, 3, 4, 5, 9, 10, 14
RUNTIME_FUNCTION = Struct("<III")
GUARD_CF = 0x4000
GUARD_INSTRUMENTED = 0x100
GUARD_TABLE_PRESENT = 0x400
GUARD_EXPORT_INFO = 0x4000
GUARD_EXPORT_ENABLE = 0x8000
GUARD_LONGJUMP = 0x10000
GUARD_RETPOLINE = 0x100000
GUARD_EHCONT = 0x400000
GUARD_STRIDE_SHIFT = 28
_GUARD_SUPPORTED = 0x1FD00 | 0xF0000000 | GUARD_RETPOLINE | GUARD_EHCONT
GUARD_FUNCTION_TABLE = 128
GUARD_IAT_TABLE = 160


@dataclass(frozen=True)
class GuardCF:
    address: int
    flags: int
    check: int
    dispatch: int
    function_entries: dict[int, bytes]
    iat_entries: dict[int, bytes]
    jump_entries: dict[int, bytes]
    ranges: tuple[tuple[int, int], ...]
    continuations: frozenset[int]

    @property
    def extra_bytes(self) -> int:
        return self.flags >> GUARD_STRIDE_SHIFT



@dataclass(frozen=True)
class Section:
    name: str
    address: int
    offset: int
    file_size: int
    size: int
    flags: int

    @property
    def end(self) -> int:
        return self.address + self.size


class PE(Binary):
    """Map an unsigned Windows executable or DLL at its preferred image base."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._data = bytearray(self.path.read_bytes())
        self._revision = 0
        self._parse_headers()

    def _error(self, message: str) -> ValueError:
        return ValueError(f"invalid PE {self.path}. {message}")

    def _parse_headers(self) -> None:
        data = self._data
        if len(data) < 64 or data[:2] != b"MZ":
            raise self._error("missing DOS header")
        pe, = unpack_from("<I", data, 60)
        if pe < 64 or pe + 24 > len(data) or data[pe:pe+4] != b"PE\0\0":
            raise self._error("missing PE signature or COFF header")
        machine, count, _, _, _, optional_size, characteristics = unpack_from("<HHIIIHH", data, pe + 4)
        optional = pe + 24
        first_section = optional + optional_size
        section_end = first_section + count * 40
        if optional_size < 96 or section_end > len(data):
            raise self._error("truncated optional header or section table")
        magic, = unpack_from("<H", data, optional)
        if (machine, magic) not in ((0x8664, 0x20b), (0x14c, 0x10b)):
            raise self._error(
                f"only AMD64 PE32+ and i386 PE32 images are supported (machine {machine:#x}, magic {magic:#x})"
            )
        if not characteristics & 2:
            raise self._error("COFF header does not describe an executable image")

        self.bits = 32 if magic == 0x10b else 64
        self.pointer = Struct("<I" if self.bits == 32 else "<Q")
        header_size = 96 if self.bits == 32 else 112
        if optional_size < header_size:
            raise self._error("truncated optional header")
        self.entry_rva, = unpack_from("<I", data, optional + 16)
        self.image_base, = self.pointer.unpack_from(data, optional + 32 - self.pointer.size)
        self.image_size, headers_size = unpack_from("<II", data, optional + 56)
        self._checksum_offset = optional + 64
        self.subsystem, self.dll_flags = unpack_from("<HH", data, optional + 68)
        self._directory_offset = optional + header_size
        directory_count, = unpack_from("<I", data, self._directory_offset - 4)
        if directory_count > (optional_size - header_size) // 8:
            raise self._error("data directories extend beyond the optional header")
        self._directories = tuple(
            unpack_from("<II", data, self._directory_offset + 8 * index)
            for index in range(directory_count)
        )
        if not section_end <= headers_size <= min(self.image_size, len(data)):
            raise self._error("invalid SizeOfHeaders")
        if self.image_base + self.image_size > 1 << self.bits:
            raise self._error(f"image exceeds the {self.bits}-bit address space")
        self.position_independent = not characteristics & 1 and bool(self.dll_flags & 0x40 or self.directory(RELOC)[1])

        self._section_headers = []
        sections = [Section("<headers>", self.image_base, 0, headers_size, headers_size, 4)]
        for index in range(count):
            offset = first_section + 40 * index
            name, size, rva, raw_size, raw_offset, _, _, _, _, flags = unpack_from("<8sIIIIIIHHI", data, offset)
            # VirtualSize excludes file-alignment padding. If zero, use SizeOfRawData.
            size = size or raw_size
            self._section_headers.append((self.image_base + rva, min(size, raw_size)))
            if not size:
                continue
            if rva < headers_size or rva + size > self.image_size:
                raise self._error(f"section at RVA {rva:#x} exceeds the image mapping")
            if raw_size and (raw_offset < headers_size or raw_offset + raw_size > len(data)):
                raise self._error(f"invalid raw section at file offset {raw_offset:#x}")
            permissions = (1 if flags & 0x20000000 else 0) | (4 if flags & 0x40000000 else 0) | (2 if flags & 0x80000000 else 0)
            sections.append(Section(name.rstrip(b"\0").decode("ascii", "replace"), self.image_base + rva,
                                    raw_offset, min(size, raw_size), size, permissions))
        self.sections = tuple(sorted(sections, key=lambda item: item.address))
        self._starts = tuple(section.address for section in self.sections)
        self._file_order = tuple(sorted(self.sections, key=lambda item: item.offset))
        if any(a.end > b.address for a, b in zip(self.sections, self.sections[1:])):
            raise self._error("section virtual mappings overlap")
        backed = [s for s in self._file_order if s.file_size]
        if any(a.offset + a.file_size > b.offset for a, b in zip(backed, backed[1:])):
            raise self._error("file-backed sections overlap")

    @property
    def directory_count(self) -> int:
        return len(self._directories)

    @property
    def requires_new_sections(self) -> bool:
        """Keep original code out of the pool of space available for placement."""
        return self.bits == 32 or self.subsystem == 1 or bool(
            self.dynamic_relocations.sites or self.dynamic_relocations.targets or self.dynamic_relocations.unsupported
        ) or bool(
            self.guard_cf and self.guard_cf.flags & (GUARD_RETPOLINE | GUARD_EHCONT)
        )

    def require_rewritable(self) -> None:
        if self.directory(SECURITY) != (0, 0):
            raise ValueError(f"cannot rewrite signed PE image {self.path}")
        if self.directory(CLR) != (0, 0):
            raise ValueError(f"cannot rewrite PE image {self.path} with CLR")
        if self.subsystem not in (1, 2, 3):
            raise ValueError(f"cannot rewrite PE image {self.path} with unsupported subsystem {self.subsystem}")
        # Reject unsupported configurations before any compaction or hook placement.
        _ = self.guard_cf
        if self.requires_new_sections:
            _ = self.loader_metadata

    def _guard_ranges(self, config: bytes, size: int, advanced: bool) -> list[tuple[int, int]]:
        """Validate loader fields following the long-jump table."""
        width = self.pointer.size
        ranges = []
        if advanced:
            # The DVRT fields were consumed separately from the loader slots.
            if size < 280 or (size < 328 and size % 8):
                raise self._error("truncated advanced load configuration")
            if any(config[192:224]) or any(config[230:264]) or any(config[328:]):
                raise self._error("unsupported advanced load configuration metadata")
            slots = range(280, min(size, 328), width)
        elif self.bits == 32:
            # The PE32 layout places five optional loader slots at 172..191.
            if any(config[120:172]) or any(config[192:]) or (size < 192 and size % 4):
                raise self._error("unsupported advanced PE32 load configuration metadata")
            slots = range(172, min(size, 192), width)
        else:
            if any(config[192:]):
                raise self._error("unsupported advanced load configuration metadata")
            slots = ()
        for field in slots:
            slot, = self.pointer.unpack_from(config, field)
            if slot:
                self._file_data(slot, width)
                ranges.append((slot, slot + width))
        return ranges

    def _load_table(
        self, config: bytes, offset: int, label: str, ranges: list[tuple[int, int]],
        step: int, *, code: bool, metadata: bool = False,
    ) -> dict[int, bytes]:
        """Read a sorted RVA table referenced by the load configuration."""
        size = len(config)
        width = self.pointer.size
        base = self.image_base
        executable = self.executable_file_ranges()
        if size <= offset:
            return {}
        if size < offset + 2 * width:
            if any(config[offset:size]):
                raise self._error(f"truncated {label} table fields")
            return {}
        address, = self.pointer.unpack_from(config, offset)
        count, = self.pointer.unpack_from(config, offset + width)
        if not count and not address:
            return {}
        if not count or not address or address % 4:
            raise self._error(f"invalid {label} table pointer or count")
        raw = self._file_data(address, count * step)
        ranges.append((address, address + len(raw)))
        entries = {}
        previous = -1
        for off in range(0, len(raw), step):
            rva, = unpack_from("<I", raw, off)
            extra = raw[off+4:off+step]
            if rva <= previous or (extra and extra[0] & ~(3 if metadata else 0)):
                raise self._error(f"unsorted, duplicate, or invalid {label} entry at RVA {rva:#x}")
            if code:
                if not any(lo <= base + rva < hi for lo, hi in executable):
                    raise self._error(f"{label} target at RVA {rva:#x} is outside executable bytes")
            else:
                self._file_data(base + rva, width)
                ranges.append((base + rva, base + rva + width))
            entries[rva] = extra
            previous = rva
        return entries

    @cached_property
    def _load_configuration(self) -> tuple[bytes, pe_dvrt.DynamicRelocations]:
        config = self._directory_data(LOAD_CONFIG)
        if not config:
            return b"", pe_dvrt.DynamicRelocations()
        size = int.from_bytes(config[:4], "little")
        if len(config) < 4 or not 4 <= size <= len(config):
            raise self._error("invalid load configuration size")
        fields = bytearray(config[:size])
        relocations = pe_dvrt.parse(self, fields)
        return bytes(fields) + config[size:], relocations

    @property
    def dynamic_relocations(self) -> pe_dvrt.DynamicRelocations:
        return self._load_configuration[1]

    @cached_property
    def guard_cf(self) -> GuardCF | None:
        config, dynamic = self._load_configuration
        enabled = bool(self.dll_flags & GUARD_CF)
        if not config:
            if enabled:
                raise self._error("Control Flow Guard image has no load configuration")
            return None
        size = int.from_bytes(config[:4], "little")
        width = self.pointer.size
        check_offset = 72 if self.bits == 32 else 112
        if not enabled:
            if any(config[check_offset:]) or (self.bits == 32 and any(config[size:])):
                raise self._error("unsupported advanced load configuration metadata")
            return None
        flags_offset = check_offset + 4 * width
        iat_offset = flags_offset + 16
        jump_offset = iat_offset + 2 * width
        if size < flags_offset + 4:
            raise self._error("truncated Control Flow Guard configuration")
        check, = self.pointer.unpack_from(config, check_offset)
        dispatch, = self.pointer.unpack_from(config, check_offset + width)
        flags, = unpack_from("<I", config, flags_offset)
        required_flags = GUARD_INSTRUMENTED | GUARD_TABLE_PRESENT
        if flags & required_flags != required_flags:
            raise self._error("Control Flow Guard instrumentation or function table flag is missing")
        if flags & ~_GUARD_SUPPORTED or flags >> GUARD_STRIDE_SHIFT > 1:
            raise self._error(f"unsupported Control Flow Guard flags {flags:#x}")
        advanced = flags & (GUARD_EHCONT | GUARD_RETPOLINE)
        if advanced and self.bits != 64:
            raise self._error("unsupported advanced PE32 Guard flags")
        end = jump_offset + 2 * width
        if any(config[flags_offset + 4:iat_offset]) or any(config[size:]):
            raise self._error("unsupported advanced load configuration metadata")
        if not (check or dispatch):
            raise self._error("Control Flow Guard configuration has no check or dispatch slot")
        if flags & GUARD_EXPORT_ENABLE and not flags & GUARD_EXPORT_INFO:
            raise self._error("Control Flow Guard export suppression metadata is missing")
        if (flags & GUARD_EXPORT_INFO and size < jump_offset) or (flags & GUARD_LONGJUMP and size < end):
            raise self._error("truncated Control Flow Guard auxiliary tables")

        base = self.image_base
        ranges = self._guard_ranges(config, size, bool(advanced))
        if dynamic.table:
            ranges.append(dynamic.table)
        stride = 4 + (flags >> GUARD_STRIDE_SHIFT)
        config = config[:size]
        for slot in (check, dispatch):
            if slot:
                self._file_data(slot, width)
                ranges.append((slot, slot + width))
        functions = self._load_table(
            config, check_offset + 2 * width, "CFG function", ranges, stride, code=True, metadata=True,
        )
        iat = self._load_table(config, iat_offset, "CFG address-taken IAT", ranges, stride, code=False)
        jumps = self._load_table(config, jump_offset, "CFG long jump", ranges, stride, code=True)
        if (iat and not flags & GUARD_EXPORT_INFO) or (jumps and not flags & GUARD_LONGJUMP):
            raise self._error("Control Flow Guard auxiliary table flag is missing")
        continuations = {}
        if advanced:
            continuations = self._load_table(config, 264, "EH continuation", ranges, stride, code=True)
            if continuations and not flags & GUARD_EHCONT:
                raise self._error("missing EH continuation table flag")
        config_rva, _ = self.directory(LOAD_CONFIG)
        return GuardCF(base + config_rva, flags, check, dispatch, functions, iat, jumps, tuple(ranges),
                       frozenset(continuations))

    @property
    def checksum_address(self) -> int:
        return self.image_base + self._checksum_offset

    def update_checksum(self, final_image: bytes | bytearray | None = None) -> bool:
        """Refresh the checksum for native images and images with an existing checksum."""
        data = self._data if final_image is None else final_image
        offset = self._checksum_offset
        old = int.from_bytes(data[offset:offset + 4], "little")
        if not old and self.subsystem != 1:
            return False
        words = Struct("<H")
        even_end = len(data) & ~1
        total = sum(value for (value,) in words.iter_unpack(memoryview(data)[:even_end]))
        total -= (old & 0xffff) + (old >> 16)
        if even_end != len(data):
            total += data[-1]
        while total >> 16:
            total = (total & 0xffff) + (total >> 16)
        replacement = pack("<I", (total + len(data)) & 0xffffffff)
        if replacement == data[offset:offset + 4]:
            return False
        self.write(self.checksum_address, replacement)
        return True

    def directory(self, index: int) -> tuple[int, int]:
        return self._directories[index] if index < len(self._directories) else (0, 0)

    def directory_address(self, index: int) -> int:
        if index >= len(self._directories):
            raise ValueError(f"PE optional header has no slot for data directory {index}")
        return self.image_base + self._directory_offset + 8 * index

    def _file_data(self, address: int, length: int) -> bytes:
        section = self._section_at(address)
        offset = address - section.address
        if length < 0 or offset + length > section.file_size:
            raise self._error(f"range at {address:#x} ({length} bytes) is outside one file-backed section")
        start = section.offset + offset
        return bytes(self._data[start:start + length])

    def _directory_data(self, index: int) -> bytes:
        rva, size = self.directory(index)
        if not rva and not size:
            return b""
        if not rva or not size:
            raise self._error(f"incomplete data directory {index}")
        return self._file_data(self.image_base + rva, size)

    @cached_property
    def runtime_functions(self) -> tuple[tuple[int, int, int], ...]:
        data = self._directory_data(EXCEPTION)
        if self.bits == 32 and data:
            raise self._error("unexpected PE32 exception directory")
        if len(data) % RUNTIME_FUNCTION.size:
            raise self._error("truncated exception directory")
        entries = tuple(RUNTIME_FUNCTION.iter_unpack(data))
        executable = self.executable_file_ranges()
        previous_end = 0
        for start, end, unwind in entries:
            if start < previous_end or not any(
                lo <= self.image_base + start < self.image_base + end <= hi for lo, hi in executable
            ) or not unwind or unwind % 4:
                raise self._error(f"invalid exception entry at function RVA {start:#x}")
            self._file_data(self.image_base + unwind, 4)
            previous_end = end
        return entries

    @cached_property
    def _runtime_end_fields(self) -> range:
        # The second DWORD of each validated RUNTIME_FUNCTION is an
        # exclusive bound. It can coincide with the next function's entry.
        start = self.image_base + self.directory(EXCEPTION)[0] + 4
        stride = RUNTIME_FUNCTION.size
        return range(start, start + len(self.runtime_functions) * stride, stride)

    def rva_pointer(self, source: int, value: int) -> int | None:
        """Resolve a possible image-relative pointer at its preferred address."""
        if 0 < value < self.image_size and source not in self._runtime_end_fields:
            return self.image_base + value
        return None

    @cached_property
    def base_relocations(self) -> dict[int, int]:
        data = self._directory_data(RELOC)
        relocations = {}
        offset = 0
        while offset < len(data):
            if offset + 8 > len(data):
                raise self._error("truncated base relocation block")
            page, size = unpack_from("<II", data, offset)
            if page % 4096 or size < 8 or size % 4 or offset + size > len(data):
                raise self._error("invalid base relocation block")
            for cursor in range(offset + 8, offset + size, 2):
                item, = unpack_from("<H", data, cursor)
                kind, delta = divmod(item, 4096)
                if kind == 0:
                    continue
                if kind != (3 if self.bits == 32 else 10) or page + delta in relocations:
                    raise self._error(f"unsupported or duplicate base relocation type {kind} at RVA {page + delta:#x}")
                self._file_data(self.image_base + page + delta, self.pointer.size)
                relocations[page + delta] = kind
            offset += size
        return relocations

    def _file_string(self, rva: int) -> bytes:
        address = self.image_base + rva
        section = self._section_at(address)
        offset = self.virtual_to_file(address)
        end = self._data.find(b"\0", offset, section.offset + section.file_size)
        if end < 0:
            raise self._error(f"unterminated string at RVA {rva:#x}")
        return bytes(self._data[offset:end])

    @cached_property
    def imports(self) -> tuple[dict[str, set[int]], tuple[tuple[int, int], ...]]:
        data = self._directory_data(IMPORT)
        if not data:
            return {}, ()
        addresses = defaultdict(set)
        ranges = []
        base = self.image_base
        for offset in range(0, len(data) - 19, 20):
            lookup, timestamp, chain, dll, iat = unpack_from("<IIIII", data, offset)
            if not any((lookup, timestamp, chain, dll, iat)):
                return dict(addresses), tuple(ranges)
            if not dll or not iat:
                raise self._error("incomplete import descriptor")
            name = self._file_string(dll)
            ranges.append((base + dll, base + dll + len(name) + 1))
            cursor = 0
            lookup = lookup or iat
            while True:
                slot = base + iat + cursor
                self._file_data(slot, self.pointer.size)
                entry, = self.pointer.unpack(self._file_data(base + lookup + cursor, self.pointer.size))
                cursor += self.pointer.size
                if not entry:
                    break
                if entry >> (self.bits - 1) or (lookup == iat and timestamp):
                    continue  # Ordinal-only or bound IAT without a separate lookup table.
                name = self._file_string(entry + 2)
                ranges.append((base + entry, base + entry + 3 + len(name)))
                addresses[name.decode("ascii", "replace")].add(slot)
            ranges.extend(((base + iat, base + iat + cursor), (base + lookup, base + lookup + cursor)))
        raise self._error("unterminated import descriptor table")

    def _lock_prefix_ranges(self, table: int) -> list[tuple[int, int]]:
        section = self._section_at(table)
        size = (section.address + section.file_size - table) // 4 * 4
        ranges = []
        # The loader can replace each listed prefix with a NOP.
        for index, (address,) in enumerate(self.pointer.iter_unpack(self._file_data(table, size)), 1):
            if not address:
                ranges.append((table, table + 4 * index))
                return ranges
            self._file_data(address, 1)
            ranges.append((address, address + 1))
        raise self._error("unterminated LockPrefixTable")

    @cached_property
    def patch_metadata(self) -> LoaderMetadata:
        base = self.image_base
        targets = {base + self.entry_rva} if self.entry_rva else set()
        entries = set(targets)
        ranges = [(base + rva, base + rva + size)
                  for index, (rva, size) in enumerate(self._directories) if rva and size and index != SECURITY]
        ranges.extend(self.imports[1])
        guard = self.guard_cf
        if guard is not None:
            ranges.extend(guard.ranges)
            targets.update(base + rva for rva in guard.function_entries)
            targets.update(base + rva for rva in guard.jump_entries)
            targets.update(base + rva for rva in guard.continuations)
            for slot in (guard.check, guard.dispatch):
                if slot:
                    target, = self.pointer.unpack(self._file_data(slot, self.pointer.size))
                    targets.add(target)
        config = self._directory_data(LOAD_CONFIG)
        config = config[:int.from_bytes(config[:4], "little")]
        cookie_offset = 60 if self.bits == 32 else 88
        if len(config) >= cookie_offset + self.pointer.size:
            cookie, = self.pointer.unpack_from(config, cookie_offset)
            if cookie:
                ranges.append((cookie, cookie + self.pointer.size))
        if self.bits == 32:
            if len(config) >= 36:
                table, = self.pointer.unpack_from(config, 32)
                if table:
                    ranges.extend(self._lock_prefix_ranges(table))
            handlers = self._load_table(config, 64, "SafeSEH", ranges, 4, code=True)
            targets.update(base + rva for rva in handlers)
        handler_data = {}
        for _, _, unwind in self.runtime_functions:
            address = base + unwind
            version_flags, _, count, _ = self._file_data(address, 4)
            section = self._section_at(address)
            if version_flags in (1, 2):
                size = 4 + ((count + 1) & ~1) * 2
                self._file_data(address, size)
                ranges.append((address, address + size))
            else:
                # Language-specific data can use RVAs for code references.
                # Its layout is private to each exception handler.
                limit = section.address + section.file_size
                handler_data[limit] = min(handler_data.get(limit, address), address)
        executable = self.executable_file_ranges()
        for end, start in handler_data.items():
            ranges.append((start, end))
            data = self._file_data(start, (end - start) // 4 * 4)
            targets.update(base + rva for (rva,) in Struct("<I").iter_unpack(data)
                           if any(lo <= base + rva < hi for lo, hi in executable))
        dynamic = self.dynamic_relocations
        for rva in self.base_relocations:
            address = base + rva
            if ((dynamic.rf_records or dynamic.targets) and dynamic.table and address < dynamic.table[1]
                    and dynamic.table[0] < address + self.pointer.size):
                raise self._error("base relocation overlaps DVRT records")
            ranges.append((address, address + self.pointer.size))
            targets.add(self.pointer.unpack(self._file_data(address, self.pointer.size))[0])
        exports = self._directory_data(EXPORT)
        if exports:
            if len(exports) < 40:
                raise self._error("truncated export directory")
            count, _, table, _, _ = unpack_from("<IIIII", exports, 20)
            if count:
                addresses = self._file_data(base + table, 4 * count)
                ranges.append((base + table, base + table + len(addresses)))
                targets.update(base + rva for (rva,) in Struct("<I").iter_unpack(addresses) if rva)
        tls = self._directory_data(TLS)
        if tls:
            if len(tls) < 4 * self.pointer.size + 8:
                raise self._error("truncated TLS directory")
            start, end, index, callbacks = unpack_from("<IIII" if self.bits == 32 else "<QQQQ", tls)
            if start < end:
                ranges.append((start, end))
            if index:
                ranges.append((index, index + 4))
            if callbacks:
                slot = callbacks
                while True:
                    target, = self.pointer.unpack(self._file_data(slot, self.pointer.size))
                    slot += self.pointer.size
                    if not target:
                        break
                    targets.add(target)
                    entries.add(target)
                ranges.append((callbacks, slot))
        if dynamic.rf_records or dynamic.targets:
            # A second loader write could invalidate the decoded variants.
            if dynamic.table:
                ranges.append(dynamic.table)
            other = LoaderMetadata(frozenset(), tuple(ranges))
            if any(other.protects(lo, hi) for lo, hi in dynamic.sites):
                raise self._error("DVRT site overlaps other loader bytes")
        targets.update(dynamic.targets)
        ranges.extend(dynamic.accesses)
        ranges.extend(dynamic.ranges)
        return LoaderMetadata(frozenset(targets), tuple(sorted(set(ranges))), frozenset(entries))

    @cached_property
    def loader_metadata(self) -> LoaderMetadata:
        metadata = self.patch_metadata
        runtime_ranges = tuple((self.image_base + start, self.image_base + end)
                               for start, end, _ in self.runtime_functions)
        guard = self.guard_cf
        slots = () if guard is None else tuple(
            (self.image_base + (rva & ~15), self.image_base + (rva & ~15) + 16)
            for rva in guard.function_entries
        )
        return replace(metadata, ranges=metadata.ranges + runtime_ranges + slots)

    def export_bias(self, image_base: int | None) -> int:
        return 0 if image_base is None else image_base - self.image_base

    def normalize_export(self, parsed: ParseResult) -> ParseResult:
        bias = self.export_bias(parsed.image_base)
        if not bias:
            return parsed
        return replace(
            parsed, image_base=self.image_base,
            functions=[replace(function, start_address=function.start_address - bias) for function in parsed.functions],
            switch_case_ranges=[(lo - bias, hi - bias) for lo, hi in parsed.switch_case_ranges],
            noreturn_entries=frozenset(address - bias for address in parsed.noreturn_entries),
            split_functions=[split.rebased(bias) for split in parsed.split_functions],
            skipped_ranges=[(lo - bias, hi - bias, name) for lo, hi, name in parsed.skipped_ranges],
            overlay_ranges=[(lo - bias, hi - bias, name) for lo, hi, name in parsed.overlay_ranges],
        )

    def executable_file_ranges(self) -> list[tuple[int, int]]:
        return [(s.address, s.address + s.file_size) for s in self.sections if s.flags & 1 and s.file_size]

    def _section_at(self, address: int) -> Section:
        index = bisect_right(self._starts, address) - 1
        if index >= 0 and address < self.sections[index].end:
            return self.sections[index]
        raise ValueError(f"virtual address {address:#x} is not mapped in {self.path}")

    def mapped_ranges(self) -> list[tuple[int, int]]:
        return [(s.address, s.size) for s in self.sections]

    def mapped_segments(self) -> list[tuple[int, int, int, int]]:
        return [(s.address, s.offset, s.file_size, s.size) for s in self._file_order]

    def file_backed_permissions(self) -> list[PermissionRange]:
        return [PermissionRange(s.address, s.address + s.file_size, s.flags) for s in self.sections if s.file_size]

    def image_bytes(self) -> bytes:
        return bytes(self._data)

    def image_revision(self) -> int:
        return self._revision

    def read(self, address: int, length: int) -> bytes:
        if length < 0:
            raise ValueError("read length must be non-negative")
        data = bytearray()
        while length:
            section = self._section_at(address)
            offset = address - section.address
            chunk = min(length, section.size - offset)
            backed = min(chunk, max(0, section.file_size - offset))
            start = section.offset + offset
            data.extend(self._data[start:start + backed])
            data.extend(bytes(chunk - backed))
            address += chunk
            length -= chunk
        return bytes(data)

    def virtual_to_file(self, address: int) -> int:
        section = self._section_at(address)
        offset = address - section.address
        if offset >= section.file_size:
            raise ValueError(f"virtual address {address:#x} is not file-backed in {self.path}")
        return section.offset + offset

    def write(self, address: int, data: bytes) -> None:
        if not data:
            return
        offset = self.virtual_to_file(address)
        section = self._section_at(address)
        if offset + len(data) > section.offset + section.file_size:
            raise ValueError(f"write at {address:#x} crosses a PE file-backed section boundary")
        self._data[offset:offset + len(data)] = data
        self._revision += 1

    def write_to_disk(self, path: str | Path) -> None:
        output = Path(path)
        output.write_bytes(self._data)
        shutil.copymode(self.path, output)
