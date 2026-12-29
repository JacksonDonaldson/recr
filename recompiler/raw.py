"""Read a raw firmware manifest and build the metadata needed by recr."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from elftools.common.exceptions import ELFError
from elftools.elf.elffile import ELFFile

from binary.permissions import PermissionRange, format_permissions, parse_permissions
from binary.raw import RawBinary, Region
from input_parser import parse_re_file
from ir import Function
from parsers import ghidra_xml
from parsers.alignment import join_alignment_gaps
from parsers.base import UNKNOWN_FILE_OFFSET, ParseResult
from parsers.ghidra_db import SavedProgram
from parsers.yaml import load_document, parse_functions
from recompiler.exports import IDENTIFIER, Exports, Segment, read_ghidra_exports
from recompiler.arm_target import A_PROFILE, bind_states, context_mapping, specialize_arm
from recompiler.target import raw_target


FUNCTION_OUTSIDE_EXECUTABLE_RANGE = "function-outside-executable-range"
SKIP_SHORT_FUNCTIONS = "skip-short-functions"


@dataclass(frozen=True)
class RawInput:
    binary: RawBinary
    parsed: ParseResult
    exports: Exports
    protected_entries: frozenset[int]
    symbols: dict[str, int]
    freed: list[PermissionRange] | None = None

    def is_dynamic_elf(self) -> bool:
        """Recognize an ELF PIE or shared object even when its header is unmapped."""
        target = self.exports.target
        with self.binary.path.open("rb") as stream:
            if stream.read(4) != b"\x7fELF":
                return False
            try:
                elf = ELFFile(stream)
            except ELFError:
                return False
            return (
                elf.header.e_type == "ET_DYN" and elf.header.e_machine == target.machine
                and elf.elfclass == target.bits and elf.little_endian == (target.byteorder == "little")
            )


def _integer(value: object, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer greater than or equal to {minimum}. Received {value!r}")
    return value


def _regions(records: object, address_limit: int) -> tuple[list[Region], list[Segment]]:
    if not isinstance(records, list) or not records:
        raise ValueError("'regions' must be a nonempty list of mappings")
    file_regions = []
    segments = []
    for index, record in enumerate(records, 1):
        label = f"region {index}"
        if not isinstance(record, dict):
            raise ValueError(f"{label} must be a mapping")
        start = _integer(record.get("start_address"), f"{label} start_address")
        length = _integer(record.get("length"), f"{label} length", 1)
        if start + length > address_limit:
            raise ValueError(f"{label} [{start:#x}, {start + length:#x}) extends past the target address space ending at {address_limit:#x} (exclusive)")
        permissions = record.get("permissions", "rx")
        if permissions not in ("r", "rw", "rx", "rwx"):
            raise ValueError(f"{label} permissions must be r, rw, rx, or rwx. Received {permissions!r}")
        flags = parse_permissions(permissions, label)
        file_size = 0
        if "file_offset" in record:
            offset = _integer(record["file_offset"], f"{label} file_offset")
            file_regions.append(Region(start, offset, length, flags))
            file_size = length
        segments.append(Segment(start, file_size, length, flags))

    virtual_order = sorted(segments, key=lambda segment: segment.start)
    for left, right in zip(virtual_order, virtual_order[1:]):
        if left.start + left.memory_size > right.start:
            raise ValueError(
                f"raw regions overlap in virtual address space at {right.start:#x}. "
                f"The region starting at {left.start:#x} ends at {left.start + left.memory_size:#x} (exclusive)"
            )
    return file_regions, segments


def _symbols(records: object, address_limit: int) -> dict[str, int]:
    if not isinstance(records, dict):
        raise ValueError("'symbols' must be a mapping")
    symbols = {}
    for name, record in records.items():
        if not isinstance(name, str) or not name:
            raise ValueError("symbol names must be nonempty strings")
        if not isinstance(record, dict):
            raise ValueError(f"symbol {name!r} must be a mapping")
        address = _integer(record.get("address"), f"symbol {name!r} address")
        if address >= address_limit:
            raise ValueError(f"symbol {name!r} at {address:#x} is outside the target address space ending at {address_limit:#x} (exclusive)")
        symbols[name] = address
    return symbols


def _declarations(records: dict) -> dict[str, str]:
    declarations = {}
    for name, record in records.items():
        if "declaration" not in record:
            continue
        declaration = record["declaration"]
        if not IDENTIFIER.fullmatch(name) or not isinstance(declaration, str) or not declaration.strip().endswith(";"):
            raise ValueError(f"declaration for {name!r} must be a C declaration ending in ';'")
        declarations[name] = declaration
    return declarations


def _entry_points(binary: RawBinary, records: object, *, thumb: bool = False) -> set[int]:
    if not isinstance(records, list):
        raise ValueError("'entry_points' must be a list of executable virtual addresses")
    entries = set()
    for index, value in enumerate(records, 1):
        address = _integer(value, f"entry point {index}")
        if thumb:
            address &= ~1
        try:
            region = binary.region_at(address)
        except ValueError:
            region = None
        if region is None or not region.flags & 1:
            raise ValueError(f"entry point {address:#x} is outside mapped executable memory")
        entries.add(address)
    return entries


def _freed_ranges(
    binary: RawBinary, records: object, protected_points: list[int],
) -> list[PermissionRange]:
    if not isinstance(records, list):
        raise ValueError("'freed' must be a list of address, length, and permissions mappings")
    ranges = []
    for index, record in enumerate(records, 1):
        label = f"freed range {index}"
        if not isinstance(record, dict):
            raise ValueError(f"{label} must be a mapping")
        start = _integer(record.get("address"), f"{label} address")
        length = _integer(record.get("length"), f"{label} length", 1)
        flags = parse_permissions(record.get("permissions"), label)
        try:
            region = binary.region_at(start)
        except ValueError:
            region = None
        end = start + length
        if region is None or end > region.end_address:
            raise ValueError(f"{label} [{start:#x}, {end:#x}) must fit in one file-backed region")
        if flags & ~region.flags:
            raise ValueError(
                f"{label} [{start:#x}, {end:#x}) declares {format_permissions(flags)} permissions "
                f"that exceed the backing region's {format_permissions(region.flags)} permissions"
            )
        point = bisect_left(protected_points, start)
        if point < len(protected_points) and protected_points[point] < end:
            raise ValueError(f"{label} overlaps a declared entry point or symbol at {protected_points[point]:#x}")
        ranges.append(PermissionRange(start, end, flags))
    ranges.sort(key=lambda region: region.start)
    for left, right in zip(ranges, ranges[1:]):
        if right.start < left.end:
            raise ValueError(f"freed ranges overlap at {right.start:#x}")
    return ranges


def _check_ghidra_free(freed: list[PermissionRange], saved: SavedProgram | None, parsed: ParseResult) -> None:
    def overlaps(start: int, end: int) -> bool:
        index = bisect_right(freed, start, key=lambda region: region.end)
        return index < len(freed) and freed[index].start < end

    for region in freed:
        if (bank := parsed.overlay_at(region.start, region.end)) is not None:
            raise ValueError(f"freed range at {region.start:#x} overlaps Ghidra overlay {bank!r}")
    # The overlay can cover only one fragment of a split function.
    overlay_names = {name for name, _ in parsed.overlay_functions}
    for lo, hi, name in parsed.skipped_ranges:
        if (saved is not None or name in overlay_names) and overlaps(lo, hi):
            raise ValueError(f"freed range overlaps skipped function {name!r} at {lo:#x}")
    if saved is None:
        return
    targets = sorted(saved.references)

    def first_target(start: int, end: int) -> int | None:
        index = bisect_left(targets, start)
        return targets[index] if index < len(targets) and targets[index] < end else None

    for region in freed:
        if (target := first_target(region.start, region.end)) is not None:
            raise ValueError(f"freed range overlaps a saved Ghidra reference at {target:#x}")

    for function in parsed.functions:
        start = function.start_address
        end = start + function.length
        if overlaps(start, end) and first_target(start, end) is not None:
            raise ValueError(f"freed range overlaps protected function {function.name!r} at {start:#x}")

    # A reference into one fragment keeps every fragment live. An unrelated
    # function or a free range may still occupy the gap between them.
    for split in parsed.split_functions:
        if any(first_target(lo, hi) is not None for lo, hi in split.ranges):
            for lo, hi in split.ranges:
                if overlaps(lo, hi):
                    raise ValueError(
                        f"freed range overlaps referenced split function {split.function.name!r} at {lo:#x}"
                    )


def _check_functions(
    binary: RawBinary, functions: list[Function], alignment: int, warn: Callable[[str, str], None] | None,
) -> list[Function]:
    accepted = []
    default_alignment = alignment
    for function in functions:
        alignment = {"armv7a": 4, "armv7a_thumb": 2}.get(function.arm_state, default_alignment)
        start = function.start_address
        if function.length < alignment:
            if warn is not None:
                warn(
                    f"skipping raw function {function.name!r} at {start:#x}: "
                    f"length {function.length} is below the target alignment of {alignment} bytes",
                    SKIP_SHORT_FUNCTIONS,
                )
            continue
        end = start + function.length
        try:
            region = binary.region_at(start)
        except ValueError:
            region = None
        if region is None or end > region.end_address or not region.flags & 1:
            if warn is not None:
                warn(
                    f"skipping raw function {function.name!r} at {start:#x}: must fit in one executable region",
                    FUNCTION_OUTSIDE_EXECUTABLE_RANGE,
                )
            continue
        if start % alignment or function.length % alignment:
            raise ValueError(
                f"raw function {function.name!r} is misaligned for the target ISA. "
                f"Is at {start:#x}, length {function.length:#x}, but must be aligned to {alignment:#x}"
            )
        offset = binary.virtual_to_file(start)
        if function.file_offset not in (UNKNOWN_FILE_OFFSET, offset):
            raise ValueError(
                f"raw function {function.name!r} file_offset disagrees with the region map. "
                f"The export declares {function.file_offset:#x}, while {start:#x} maps to {offset:#x}"
            )
        function.file_offset = offset
        accepted.append(function)

    ordered = sorted(accepted, key=lambda item: item.start_address)
    for left, right in zip(ordered, ordered[1:]):
        end = left.start_address + left.length
        if right.start_address < end:
            raise ValueError(
                f"raw function {right.name!r} at {right.start_address:#x} overlaps another function, "
                f"{left.name!r} in [{left.start_address:#x}, {end:#x})"
            )
    return accepted


@dataclass(frozen=True)
class RawManifest:
    binary: Path
    document: dict

    @classmethod
    def load(cls, manifest: Path) -> RawManifest:
        document = {"functions": {}, **load_document(manifest)}
        path = document.get("binary")
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"'binary' must name the raw image file in {manifest}")
        return cls(manifest.parent / path, document)


def read_raw_input(
    manifest: Path | RawManifest, xml: Path | None = None, *, warn: Callable[[str, str], None] | None = None,
    codezipless: bool = False, saved: SavedProgram | None = None,
) -> RawInput:
    if isinstance(manifest, Path):
        manifest = RawManifest.load(manifest)
    document = manifest.document
    program = None
    if xml is None:
        parsed = parse_functions(document, mapped_offsets=True, allow_empty=True)
    else:
        if document["functions"] != {}:
            raise ValueError("supply function records in either the manifest or the Ghidra XML export")
        if saved is not None:
            saved.check_binary(manifest.binary)
            parsed = saved.parsed
        elif xml.suffix.lower() == ".xml" and xml.is_file():
            parsed, program = ghidra_xml.parse_with_program(str(xml))
        else:
            parsed = parse_re_file(str(xml))
        if parsed.generic_arm_language and parsed.isa == "armv7a" and "isa" not in document and not parsed.arm_ranges:
            raise ValueError("raw ARMv7-A requires an explicit isa of armv7a or armv7a_thumb")
        parsed = specialize_arm(parsed, document.get("isa", parsed.isa))
        if "isa" in document and document["isa"] != parsed.isa:
            raise ValueError(f"the manifest ISA {document['isa']!r} disagrees with the {parsed.isa} Ghidra export {xml}")
    mapping = None
    if parsed.isa in A_PROFILE and parsed.arm_ranges:
        mapping = context_mapping(parsed.arm_ranges, parsed.isa)
        if mapping.default != parsed.isa and "isa" in document:
            raise ValueError("manifest ISA disagrees with ARM/Thumb state records")
        parsed.isa = mapping.default
        parsed = bind_states(parsed, mapping)
    target = raw_target(parsed.isa, document.get("riscv"), document.get("arm"))
    address_limit = 1 << target.bits
    file_regions, segments = _regions(document.get("regions"), address_limit)
    symbol_records = document.get("symbols", {})
    symbols = _symbols(symbol_records, address_limit)
    binary = RawBinary(manifest.binary, file_regions, symbols)
    if target.machine == "EM_RISCV":
        binary.riscv_march = target.march
    if not mapping:
        parsed = join_alignment_gaps(parsed, binary)
    points = document.get("entry_points", [])
    entries = _entry_points(binary, points, thumb=target.thumb or parsed.arm_mixed)
    binary.entry_points = frozenset(entries)
    if mapping:
        for index, point in enumerate(points):
            try:
                state = mapping.state(point & ~1)
            except ValueError as exc:
                raise ValueError(
                    f"entry_points[{index}] ({point:#x}): {exc}. "
                    "Cover the entry with a verified function state or Ghidra TMode range. "
                    "See recr --docs raw-arm"
                ) from exc
            if point & 1 and state != "armv7a_thumb":
                raise ValueError(f"entry_points[{index}] ({point:#x}): Thumb-tagged entry point in ARM state")
    elif target.isa == "armv7a" and any(entry % 4 for entry in entries):
        raise ValueError("ARM-state entry points must be word aligned")
    declared_references = entries | set(symbols.values())
    if target.machine == "EM_ARM":
        parsed.thumb_entry_points |= frozenset(address & ~1 for address in declared_references)
    points = sorted(declared_references)
    if codezipless and "freed" not in document:
        raise ValueError("--codezipless requires a 'freed' list of address, length, and permissions mappings")
    freed = _freed_ranges(binary, document["freed"], points) if "freed" in document else None
    if freed and xml is not None:
        _check_ghidra_free(freed, saved, parsed)
    parsed.functions = _check_functions(binary, parsed.functions, target.alignment, warn)
    protected = set()
    if xml is None:
        functions = {f.name: [f] for f in parsed.functions}
        addresses = {f.name: {f.start_address} for f in parsed.functions}
        declarations = _declarations({name: document["functions"][name] for name in functions})
        function_declarations = {
            (f.name, f.start_address): declarations[f.name] for f in parsed.functions if f.name in declarations
        }
        exports = Exports(
            functions, addresses, declarations, segments, set(), target, bodies=parsed.functions,
            function_declarations=function_declarations,
        )
    else:
        exports = read_ghidra_exports(
            xml, parsed.functions, segments, target, image=binary, program=program, saved=saved,
            split_functions=parsed.split_functions, rejected_entries=parsed.rejected_ghidra_entries,
        )
    split_entries = {id(split.function) for split in parsed.split_functions}
    for name, address in symbols.items():
        if any(id(function) not in split_entries for function in exports.functions.get(name, ())):
            raise ValueError(f"raw name {name!r} is declared as both a function and a symbol")
        if exports.functions.get(name) and exports.address(name) != address:
            raise ValueError(f"raw symbol {name!r} at {address:#x} disagrees with the split function entry")
        exports.addresses[name] = {address}
    declarations = _declarations(symbol_records)
    exports.declarations.update(declarations)
    exports.reject_overlays(parsed)
    exports.filter_split_declarations()
    for name in declarations:
        exports.import_type_assumptions.pop(name, None)
        exports.skipped_data_labels.pop(name, None)
    exports.references.update(declared_references)
    for address in entries:
        exports.reference_details.setdefault(address, []).append((None, "manifest entry"))
    for name, address in symbols.items():
        exports.reference_details.setdefault(address, []).append((None, f"manifest symbol {name!r}"))
    for function in parsed.functions:
        start = function.start_address
        index = bisect_left(points, start)
        if index < len(points) and points[index] < start + function.length:
            protected.add(start)
    return RawInput(binary, parsed, exports, frozenset(protected), symbols, freed)
