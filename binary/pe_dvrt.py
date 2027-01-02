"""Read PE dynamic relocation sites without changing loader records."""

from __future__ import annotations

from dataclasses import dataclass
from struct import Struct, unpack_from
from typing import TYPE_CHECKING

from binary import pe_rf

if TYPE_CHECKING:
    from binary.pe import PE


_FUNCTION_OVERRIDE = 7
_OVERRIDE = Struct("<IIII")
_DWORD = Struct("<I")
_WORD = Struct("<H")


@dataclass(frozen=True)
class DynamicRelocations:
    table: tuple[int, int] | None = None
    sites: tuple[tuple[int, int], ...] = ()
    inert_prefixes: frozenset[tuple[int, int]] = frozenset()
    unsupported: str = ""
    rf_records: tuple[pe_rf.Record, ...] = ()
    targets: frozenset[int] = frozenset()
    accesses: tuple[tuple[int, int], ...] = ()
    interiors: frozenset[int] = frozenset()

    @property
    def ranges(self) -> tuple[tuple[int, int], ...]:
        return (self.table, *self.sites) if self.table else ()


def parse(image: PE, config: bytearray) -> DynamicRelocations:
    """Consume only complete DVRT fields. Leave all other fields for CFG validation."""
    va, pair = (120, 136) if image.bits == 32 else (192, 224)
    pointer = image.pointer
    address = 0
    if len(config) >= va + pointer.size:
        address, = pointer.unpack_from(config, va)
        config[va:va + pointer.size] = bytes(pointer.size)
    if len(config) >= pair + 6:
        offset, section = unpack_from("<IH", config, pair)
        config[pair:pair + 6] = bytes(6)
        if section or offset:
            if not 1 <= section <= len(image._section_headers):
                raise image._error("invalid dynamic relocation section")
            start, size = image._section_headers[section - 1]
            if offset + 8 > size:
                raise image._error("truncated dynamic relocation header")
            if address and address != start + offset:
                raise image._error("unsupported advanced load configuration with conflicting dynamic relocation pointers")
            address = start + offset
    if not address:
        return DynamicRelocations()
    if address < image.sections[0].end:
        label = "PE32 " if image.bits == 32 else ""
        raise image._error(f"unsupported advanced {label}load configuration with invalid dynamic relocation VA")
    version, size = unpack_from("<II", image._file_data(address, 8))
    section = image._section_at(address)
    if version not in (1, 2) or address + 8 + size > section.address + section.file_size:
        raise image._error("invalid dynamic relocation table")
    table = address, address + 8 + size
    payload = image._file_data(address, 8 + size)[8:]
    try:
        return _decode(image, table, version, payload)
    except ValueError as exc:
        # Previously supported standalone extensions can preserve opaque v1
        # payloads. Only permit hooks when every record was understood.
        if version != 1:
            raise image._error(f"invalid dynamic relocation table. {exc}") from exc
        return DynamicRelocations(table, unsupported=str(exc))


def _override_sites(image: PE, data: bytes, sites: list[tuple[int, int]]) -> None:
    """Reserve the REL32 operands described by one function's base relocation blocks."""
    cursor = 0
    while cursor < len(data):
        if cursor + 8 > len(data):
            raise ValueError("truncated DVRT override page")
        page, size = unpack_from("<II", data, cursor)
        if page % 4096 or size < 12 or size % 4 or cursor + size > len(data):
            raise ValueError("invalid DVRT override page")
        for (word,) in _WORD.iter_unpack(data[cursor + 8:cursor + size]):
            if not word:  # Type zero is alignment padding, never a REL32 at offset zero.
                continue
            if word >> 12 != 1:
                raise ValueError(f"unsupported DVRT override relocation type {word >> 12}")
            address = image.image_base + page + (word & 0xfff)
            if address < image.sections[0].end:
                raise ValueError("DVRT override field in PE headers")
            image._file_data(address, 4)
            sites.append((address, address + 4))
        cursor += size


def _overrides(image: PE, data: bytes, sites: list[tuple[int, int]], targets: set[int]) -> None:
    """Collect every possible function entry without evaluating the loader's decision graph."""
    if len(data) < 4:
        raise ValueError("truncated DVRT function override header")
    size, = _DWORD.unpack_from(data)
    limit = 4 + size
    if not size or limit > len(data):
        raise ValueError("invalid DVRT function override size")

    offsets = set()
    cursor = 4
    while cursor < limit:
        if cursor + _OVERRIDE.size > limit:
            raise ValueError("truncated DVRT function override entry")
        original, bdd, rvas, blocks = _OVERRIDE.unpack_from(data, cursor)
        cursor += _OVERRIDE.size
        offsets.add(bdd)
        if not rvas or rvas % 4 or cursor + rvas + blocks > limit:
            raise ValueError("invalid DVRT override RVA or relocation size")
        targets.add(image.image_base + original)
        targets.update(image.image_base + rva for (rva,) in _DWORD.iter_unpack(data[cursor:cursor + rvas]))
        cursor += rvas
        _override_sites(image, data[cursor:cursor + blocks], sites)
        cursor += blocks

    # BDDOffset names an IMAGE_BDD_INFO header relative to the end of
    # FuncOverrideInfo. Several functions can share one decision graph.
    while cursor < len(data):
        if cursor + 8 > len(data):
            raise ValueError("truncated DVRT override BDD header")
        version, length = unpack_from("<II", data, cursor)
        if version > 1 or not length or length % 8 or cursor + 8 + length > len(data):
            raise ValueError("invalid DVRT override BDD version or size")
        offsets.discard(cursor - limit)
        cursor += 8 + length
    if offsets:
        raise ValueError("invalid DVRT override BDD offset")


def _decode(image: PE, table: tuple[int, int], version: int, data: bytes) -> DynamicRelocations:
    """IMAGE_DYNAMIC_RELOCATION32/64 are packed, including the 12-byte 64-bit v1 header."""
    symbol_type = "I" if image.bits == 32 else "Q"
    record = Struct("<" + symbol_type + "I" if version == 1 else "<II" + symbol_type + "II")
    cursor = 0
    sites = []
    override_sites = []
    records = []
    targets = set()
    while cursor < len(data):
        if cursor + record.size > len(data):
            raise ValueError("truncated DVRT record")
        fields = record.unpack_from(data, cursor)
        addresses = []
        if version == 1:
            symbol, length = fields
            cursor += record.size
            # Windows retpoline fixups include reserved padding. Reserve
            # the longest indirect transfer form, including its REX prefix.
            width = {3: 12, 4: 7, 5: 5}.get(symbol)
            if width is None and symbol != _FUNCTION_OVERRIDE:
                raise ValueError(f"unsupported DVRT symbol {symbol:#x}")
        else:
            header, length, symbol, group, flags = fields
            valid = header == record.size if symbol == _FUNCTION_OVERRIDE else symbol in (1, 2) and header > record.size
            if not valid or cursor + header > len(data) or group or flags:
                raise ValueError("unsupported DVRT v2 header or symbol")
            extra = data[cursor + record.size:cursor + header]
            cursor += header
        end = cursor + length
        if not length or end > len(data):
            raise ValueError("invalid DVRT record length")
        if symbol == _FUNCTION_OVERRIDE:
            _overrides(image, data[cursor:end], override_sites, targets)
            cursor = end
            continue
        item = Struct("<I" if symbol == 3 else "<H")
        while cursor < end:
            if cursor + 8 > end:
                raise ValueError("truncated DVRT page")
            page, size = unpack_from("<II", data, cursor)
            if page % 4096 or size < 12 or size % 4 or cursor + size > end:
                raise ValueError("invalid DVRT page")
            for pos in range(cursor + 8, cursor + size, item.size):
                value, = item.unpack_from(data, pos)
                if version == 2:
                    if value > 0xfff:
                        raise ValueError("unsupported DVRT RF fixup flags")
                    # An offset of zero is valid in the first slot. A
                    # final zero word after another offset aligns the block.
                    if not value and pos != cursor + 8:
                        if pos + 2 != cursor + size:
                            raise ValueError("misplaced DVRT RF alignment word")
                        continue
                elif symbol == 4 and value & 0x8000:
                    raise ValueError("unsupported DVRT fixup flags")
                start = image.image_base + page + (value & 0xfff)
                if not image._section_at(start).flags & 1:
                    raise ValueError("DVRT fixup outside executable code")
                addresses.append(start)
            cursor += size
        if version == 2:
            rf = pe_rf.record(symbol, extra, tuple(addresses))
            width = rf.width
            records.append(rf)
        for start in addresses:
            image._file_data(start, width)
            sites.append((start, start + width))

    for target in targets:
        if not image._section_at(target).flags & 1:
            raise ValueError("DVRT override target outside executable code")
        image._file_data(target, 1)
    # Other v1 symbols reserve conservative windows which may overlap.
    # Override fields have an exact width and must be disjoint.
    override_sites.sort()
    if any(a[1] > b[0] for a, b in zip(override_sites, override_sites[1:])):
        raise ValueError("overlapping DVRT override fields")
    sites.extend(override_sites)
    sites.sort()
    if not records:
        return DynamicRelocations(table, tuple(sites), targets=frozenset(targets))
    if any(a[1] > b[0] for a, b in zip(sites, sites[1:])):
        raise ValueError("overlapping DVRT RF fixups")
    try:
        effects = pe_rf.analyze(image, tuple(records))
    except pe_rf.Unverified as exc:
        return DynamicRelocations(table, tuple(sites), unsupported=str(exc), rf_records=tuple(records))
    return DynamicRelocations(
        table, tuple(sites), frozenset(effects.inert), rf_records=tuple(records),
        targets=frozenset(targets | effects.targets), accesses=tuple(sorted(effects.accesses)),
        interiors=frozenset(effects.interiors),
    )
