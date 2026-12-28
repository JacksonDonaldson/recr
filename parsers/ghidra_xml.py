"""Parse function metadata from Ghidra XML program exports."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from diagnostics import Warning
from parsers.base import UNKNOWN_FILE_OFFSET, ParseError, ParseResult, SplitFunction


_SWITCH_CASE_NAME = re.compile(
    r"(?:^|::)(?:caseD_[0-9a-fA-F]+|switchD_(?:[^:]+:{1,2})?[0-9a-fA-F]+::default)\Z"
)


def is_switch_case(name: str) -> bool:
    """Recognize generated case labels and defaults in a switch namespace."""
    return _SWITCH_CASE_NAME.search(name) is not None


def read_xml_root(filename: str | Path) -> ET.Element:
    """Translate malformed XML and unsupported encoding declarations to parser errors."""
    try:
        return ET.parse(filename).getroot()
    except (ET.ParseError, OSError, LookupError, ValueError) as exc:
        raise ParseError(f"failed to parse Ghidra XML {filename}: {exc}") from exc


def is_supported(filename: str) -> bool:
    """Return whether ``filename`` is a Ghidra XML program export."""
    if Path(filename).suffix.lower() != ".xml":
        return False

    try:
        root = read_xml_root(filename)
        if root.tag != "PROGRAM":
            return False
        _detect_isa(root)
    except ParseError:
        return False

    return True


def parse(filename: str) -> ParseResult:
    """Parse a Ghidra XML function export."""
    result, _ = parse_with_program(filename)
    return result


def parse_with_program(
    filename: str, *, skipped_functions: dict[ET.Element, Warning] | None = None,
) -> tuple[ParseResult, ET.Element]:
    """Parse functions, retaining the program tree and optionally recording skipped nodes."""
    root = read_xml_root(filename)

    if root.tag != "PROGRAM":
        raise ParseError(
            f"{filename} is not a Ghidra XML export "
            f"(expected <PROGRAM>, found <{root.tag}>)"
        )

    artificial_ranges = _find_artificial_ranges(root)
    try:
        isa = _detect_isa(root)
    except ParseError as exc:
        raise ParseError(f"cannot identify the ISA in Ghidra XML {filename}. {exc}") from exc

    try:
        image_base = _parse_hex(value) if (value := root.get("IMAGE_BASE")) else None
    except ValueError as exc:
        raise ParseError(f"invalid IMAGE_BASE {value!r} in {filename}") from exc
    result = ParseResult(
        isa, image_base=image_base,
        arm_ranges=_arm_ranges(root) if isa == "armv7a" else (),
        generic_arm_language=isa in ("cortex_m3", "armv7a"),
        thumb_entry_points=_thumb_entry_points(root) if isa in ("cortex_m3", "armv7a") else frozenset(),
    )
    warnings = result.warnings
    elements = root.findall("./FUNCTIONS/FUNCTION")
    overlays = _collect_overlays(root, elements, result)
    thumb_aliases, thumb_markers = (
        _thumb_aliases(elements, artificial_ranges) if isa in ("cortex_m3", "armv7a") else (set(), set())
    )
    for element in elements:
        entry = _function_entry(element, artificial_ranges, filename)
        if isinstance(entry, Warning):
            warnings.append(entry)
            if skipped_functions is not None:
                skipped_functions[element] = entry
            continue
        name, start_address = entry
        ram_entry = not _non_ram_overlay(element.get("ENTRY_POINT", ""))
        switch = is_switch_case(name) and ram_entry
        try:
            ranges = _address_ranges(element, ram_only=element in overlays)
            spans = tuple((lo, hi + 1) for lo, hi in sorted(ranges))
            if switch and not any(lo <= start_address < hi for lo, hi in spans):
                raise ValueError("ENTRY_POINT is outside the declared ADDRESS_RANGE elements")
        except ValueError as exc:
            if switch:
                raise ParseError(f"cannot preserve Ghidra switch case {name!r} in {filename}. {exc}") from exc
            spans = ()
            invalid = Warning(f"skipping function {name}: {exc}", "ghidra-invalid-address-range")

        if switch:
            result.switch_case_ranges.extend(spans)
            if skipped_functions is not None:
                skipped_functions[element] = Warning(
                    f"{name!r} is a protected switch case label", "ghidra-switch-label",
                )
            continue
        # A tagged one-byte duplicate can fill the first Thumb halfword for hooks.
        marker = (
            start_address % 2 == 0 and start_address + 1 in thumb_markers
            and len(spans) > 1 and spans[0] == (start_address, start_address + 1)
            and spans[1][0] == start_address + 2
        )
        effective = ((start_address, spans[1][1]), *spans[2:]) if marker else spans
        if result.skip_overlay(name, start_address, effective, overlays.get(element), ram_entry=ram_entry):
            if skipped_functions is not None:
                skipped_functions[element] = warnings[-1]
            continue
        if element in thumb_aliases:
            warnings.append(Warning(
                f"skipping Thumb-tagged duplicate {name!r} at {element.get('ENTRY_POINT')}",
                "ghidra-thumb-duplicate",
            ))
        elif not spans:
            warnings.append(invalid)
        elif (function := result.ghidra_function(name, start_address, spans)) is not None:
            if len(spans) == 1:
                result.functions.append(function)
                continue
            split = SplitFunction(function, spans, thumb_entry_marker=marker)
            result.split_functions.append(split)
            warnings.append(split.warning)
        if skipped_functions is not None:
            skipped_functions[element] = warnings[-1]

    return result, root


def _non_ram_overlay(value: str) -> bool:
    # Unloaded ELF sections such as .debug_info::OTHER do not cover RAM.
    _, separator, address = value.rpartition("::")
    return bool(separator) and ":" in address and not address.lower().startswith("ram:")


def _collect_overlays(
    root: ET.Element, functions: list[ET.Element], result: ParseResult,
) -> dict[ET.Element, str]:
    """Identify overlay functions and the ranges shadowing ordinary RAM."""
    owners = {}

    def bank(value: str, function: ET.Element | None = None) -> str | None:
        name, separator, _ = value.rpartition("::")
        if not separator:
            return None
        if function is not None:
            owners[function] = name
        return None if _non_ram_overlay(value) else name

    for section in root.iterfind("MEMORY_MAP/MEMORY_SECTION"):
        address = section.get("START_ADDR", "")
        name = bank(address)
        if name is None:
            continue
        try:
            start = _parse_hex(address)
            length = _parse_hex(section.get("LENGTH", ""))
            if start < 0 or length <= 0:
                raise ValueError
        except ValueError as exc:
            raise ParseError(f"invalid Ghidra overlay {name!r} memory range at {address!r}") from exc
        result.overlay_ranges.append((start, start + length, name))

    # Exports can omit the memory map. Collect all qualified fragments before
    # testing RAM functions so a later record can protect an earlier one.
    for function in functions:
        entry = function.get("ENTRY_POINT", "")
        try:
            name = bank(entry, function)
            if name is not None:
                start = _parse_hex(entry)
                result.overlay_ranges.append((start, start + 1, name))
            for node in function.iterfind("ADDRESS_RANGE"):
                lo, hi = node.get("START", ""), node.get("END", "")
                owner = bank(lo, function) or bank(hi, function) or name
                if owner is not None:
                    start, end = _parse_hex(lo), _parse_hex(hi)
                    if start < 0 or end < start:
                        raise ValueError
                    result.overlay_ranges.append((start, end + 1, owner))
        except ValueError as exc:
            raise ParseError(f"invalid Ghidra overlay function range at {entry!r}") from exc
    return owners


def _arm_ranges(root: ET.Element) -> tuple[tuple[int, int, str], ...]:
    ranges = []
    for node in root.iterfind("REGISTER_VALUES/REGISTER_VALUE_RANGE"):
        register = node.get("REGISTER", "").lower()
        if register not in ("tmode", "t", "contextreg") or "::" in node.get("START_ADDRESS", ""):
            continue
        try:
            start = _parse_hex(node.get("START_ADDRESS", ""))
            length = _parse_hex(node.get("LENGTH", ""))
            value = _parse_hex(node.get("VALUE", ""))
            if register == "contextreg":
                value >>= 63
            if value not in (0, 1) or not 0 <= start < start + length <= 1 << 32:
                raise ValueError
        except ValueError as exc:
            raise ParseError("invalid Ghidra ARM TMode register range") from exc
        ranges.append((start, start + length, "$t" if value else "$a"))
    return tuple(ranges)


def _thumb_entry_points(root: ET.Element) -> frozenset[int]:
    """Keep possible alternate instruction starts, including labels without functions."""
    entries = set()
    for path, attribute in (
        ("FUNCTIONS/FUNCTION", "ENTRY_POINT"),
        ("SYMBOL_TABLE/SYMBOL", "ADDRESS"),
        ("MARKUP/MEMORY_REFERENCE", "TO_ADDRESS"),
    ):
        for element in root.iterfind(path):
            value = element.get(attribute)
            if value and "::" not in value and not value.startswith("EXTERNAL:"):
                try:
                    entries.add(_parse_hex(value) & ~1)
                except ValueError:
                    # Optional records can name a non-memory address space.
                    continue
    return frozenset(entries)


def _thumb_aliases(
    elements: list[ET.Element], artificial_ranges: list[tuple[int, int]],
) -> tuple[set[ET.Element], set[int]]:
    """Recognize Ghidra's one-byte record for a duplicate Thumb-tagged symbol."""
    entries = set()
    split_halfwords = set()
    candidates = []
    for element in elements:
        name = element.get("NAME", "")
        try:
            if "::" in element.get("ENTRY_POINT", ""):
                continue
            entry = _parse_hex(element.get("ENTRY_POINT", ""))
            if _external_warning(name, entry, artificial_ranges):
                continue
            ranges = sorted(_address_ranges(element))
            if entry & 1:
                if ranges == [(entry, entry)]:
                    candidates.append((name, entry, element))
            elif any(start == entry for start, _ in ranges):
                entries.add((name, entry))
                if len(ranges) > 1 and ranges[0] == (entry, entry) and ranges[1][0] == entry + 2:
                    split_halfwords.add(entry + 1)
        except ValueError:
            continue
    return (
        {element for name, entry, element in candidates
         if entry in split_halfwords or name and (name, entry - 1) in entries},
        {entry for _, entry, _ in candidates},
    )


def _detect_isa(root: ET.Element) -> str:
    processor = root.find("PROCESSOR")
    if processor is None:
        raise ParseError("Ghidra XML is missing the PROCESSOR element")

    return processor_isa(processor.attrib)


def processor_isa(processor: Mapping[str, str]) -> str:
    """Map Ghidra language and processor attributes to the decoder name."""
    language = processor.get("LANGUAGE_PROVIDER", "")
    parts = [part.strip().upper() for part in language.split(":")] if language.strip() else []
    if parts and parts[0] == "X86":
        if parts[1:4] == ["LE", "64", "DEFAULT"]:
            return "x86_64"
        if parts[1:4] == ["LE", "32", "DEFAULT"]:
            return "x86"
        raise ParseError(f"unsupported Ghidra processor: {language!r}")

    name = (processor.get("NAME") or "").lower()
    address_model = (processor.get("ADDRESS_MODEL") or "").lower()
    if (parts and parts[0] == "MIPS") or (not parts and name == "mips"):
        endian = (processor.get("ENDIAN") or "").lower()
        if parts:
            if len(parts) < 4 or parts[3] != "DEFAULT" or parts[4:] not in ([], ["DEFAULT"], ["GCC"]):
                raise ParseError(f"unsupported MIPS processor {language!r}")
            order = {"BE": "big", "LE": "little"}.get(parts[1])
            width = parts[2]
            if endian and endian != order:
                raise ParseError(f"inconsistent MIPS endianness for {language!r}")
        else:
            order = endian
            width = address_model.removesuffix("-bit")
        if width in ("32", "64") and order in ("little", "big"):
            return f"mips{width}" + ("le" if order == "little" else "")
        raise ParseError(f"unsupported MIPS processor {language or address_model!r}")

    if (parts and parts[0] == "POWERPC") or (not parts and name == "powerpc"):
        endian = (processor.get("ENDIAN") or "").lower()
        if parts:
            # Ghidra also chooses e500 and A2ALT for ordinary System V
            # executables. Accept only the native-width address models.
            variants = {"32": ("DEFAULT", "E500"), "64": ("DEFAULT", "A2ALT")}
            if len(parts) < 4 or parts[3] not in variants.get(parts[2], ()):
                raise ParseError(f"unsupported Ghidra processor: {language!r}")
            order = {"LE": "little", "BE": "big"}.get(parts[1])
            width = parts[2]
            if endian and order != endian:
                raise ParseError(f"inconsistent PowerPC endianness for {language!r}")
        else:
            order = endian
            width = "64" if "64" in address_model else "32" if "32" in address_model else ""
        if order == "big" and width in ("32", "64"):
            return f"ppc{width}"
        if order == "little" and width == "64":
            return "ppc64le"
        raise ParseError(f"unsupported PowerPC processor: {language or address_model!r}")

    if name in ("x86", "x86_64", "x86-64"):
        if (processor.get("ENDIAN") or "little").lower() != "little":
            raise ParseError(f"unsupported Ghidra processor endianness: {processor.get('ENDIAN')!r}")
        if "16" in address_model:
            raise ParseError(f"unsupported Ghidra x86 address model: {address_model!r}")
        return "x86_64" if ("64" in name or "64" in address_model) else "x86"

    if parts and parts[0] == "RISCV":
        if len(parts) >= 4 and parts[1] == "LE" and parts[3] == "DEFAULT":
            if parts[2] in ("32", "64"):
                return f"riscv{parts[2]}"
        raise ParseError(f"unsupported Ghidra processor: {language!r}")
    if parts[:4] == ["ARM", "LE", "32", "V7"]:
        return "armv7a"
    if parts[:4] == ["ARM", "LE", "32", "CORTEX"]:
        return "cortex_m3"
    if parts[:4] == ["AARCH64", "LE", "64", "V8A"]:
        return "aarch64"
    if not parts and name == "aarch64" and "64" in address_model and (processor.get("ENDIAN") or "").lower() == "little":
        return "aarch64"
    if name == "riscv":
        if (processor.get("ENDIAN") or "little").lower() != "little":
            raise ParseError(f"unsupported Ghidra processor endianness: {processor.get('ENDIAN')!r}")
        if "64" in address_model:
            return "riscv64"
        if "32" in address_model:
            return "riscv32"

    display_name = language or name or "<unknown>"
    raise ParseError(f"unsupported Ghidra processor: {display_name!r}")


def _find_artificial_ranges(root: ET.Element) -> list[tuple[int, int]]:
    """Return address ranges Ghidra created only to hold external symbols."""
    ranges: list[tuple[int, int]] = []

    for section in root.findall("./MEMORY_MAP/MEMORY_SECTION"):
        if (section.get("ARTIFICIAL") or "").lower() != "y" or "::" in section.get("START_ADDR", ""):
            continue

        start_value = section.get("START_ADDR")
        length_value = section.get("LENGTH")
        if not start_value or not length_value:
            continue

        try:
            start = _parse_hex(start_value)
            length = _parse_hex(length_value)
        except ValueError:
            continue

        ranges.append((start, start + length))

    return ranges


def _function_entry(
    element: ET.Element,
    artificial_ranges: list[tuple[int, int]],
    filename: str,
) -> tuple[str, int] | Warning:
    """Filter external entries before inspecting function or switch bodies."""
    name = element.get("NAME") or ""
    entry_point = element.get("ENTRY_POINT", "")

    try:
        start_address = _parse_hex(entry_point)
    except ValueError as exc:
        if is_switch_case(name):
            raise ParseError(f"cannot preserve Ghidra switch case {name!r} in {filename}. {exc}") from exc
        reason = f"invalid ENTRY_POINT {entry_point!r}" if entry_point else "missing ENTRY_POINT"
        return Warning(f"skipping function {name or '<unnamed>'}: {reason}", "ghidra-invalid-entry-point")

    if not name:
        name = f"sub_{start_address:x}"
    # An artificial block in the default space cannot classify a banked entry.
    if "::" in entry_point:
        return name, start_address
    return _external_warning(name, start_address, artificial_ranges) or (name, start_address)


def _external_warning(
    name: str, start_address: int, artificial_ranges: list[tuple[int, int]],
) -> Warning | None:
    if any(start <= start_address < end for start, end in artificial_ranges):
        return Warning(
            f"skipping function {name}: address is in an artificial memory block", "ghidra-external-function",
        )

    # Older or stripped exports may not mark the external block as artificial.
    if not artificial_ranges and name.startswith("<EXTERNAL>::"):
        return Warning(f"skipping external function {name}", "ghidra-external-function")
    return None


def _address_ranges(element: ET.Element, *, ram_only: bool = False) -> list[tuple[int, int]]:
    """Read the inclusive bounds of each declared body range."""
    ranges: list[tuple[int, int]] = []
    for address_range in element.findall("ADDRESS_RANGE"):
        start_value = address_range.get("START")
        end_value = address_range.get("END")
        if not start_value or not end_value:
            raise ValueError("incomplete ADDRESS_RANGE")
        if ram_only and (
            _non_ram_overlay(start_value) or _non_ram_overlay(end_value)
            or _non_ram_overlay(element.get("ENTRY_POINT", ""))
        ):
            continue
        try:
            start = _parse_hex(start_value)
            end = _parse_hex(end_value)
        except ValueError as exc:
            raise ValueError("invalid ADDRESS_RANGE") from exc
        if end < start:
            raise ValueError("ADDRESS_RANGE ends before it starts")
        ranges.append((start, end))
    if not ranges:
        raise ValueError("no ADDRESS_RANGE")
    return ranges


def _parse_hex(value: str) -> int:
    """Parse a Ghidra numeric value.

    Values are hexadecimal with or without ``0x``.  Some exports qualify an
    address with its address space, for example ``ram:00011220``; the offset is
    the virtual address in the binary image.
    """
    text = value.strip()
    if not text:
        raise ValueError("empty address")

    space, separator, offset = text.rpartition(":")
    if separator:
        if not space or not offset:
            raise ValueError(f"invalid address {value!r}")
        text = offset

    return int(text, 16)
