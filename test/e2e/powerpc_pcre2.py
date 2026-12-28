"""Select complete PCRE2 functions from a static PowerPC Ghidra export."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

from elftools.dwarf.descriptions import describe_form_class
from elftools.elf.elffile import ELFFile

from binary.binary import Binary
from input_parser import parse_re_file
from isa import create_isa


def _pcre2_functions(binary: Path) -> dict[int, tuple[str, int]]:
    """Use PCRE2 compilation units to exclude the separately built C runtime."""
    functions = {}
    with binary.open("rb") as stream:
        elf = ELFFile(stream)
        for unit in elf.get_dwarf_info().iter_CUs():
            source = unit.get_top_DIE().attributes.get("DW_AT_name")
            if not source or not Path(source.value.decode()).match("pcre2*.c"):
                continue
            for die in unit.iter_DIEs():
                attrs = die.attributes
                if die.tag != "DW_TAG_subprogram" or "DW_AT_low_pc" not in attrs:
                    continue
                start = attrs["DW_AT_low_pc"].value
                high = attrs["DW_AT_high_pc"]
                end = high.value if describe_form_class(high.form) == "address" else start + high.value
                functions[start] = attrs["DW_AT_name"].value.decode(), end
    return functions


def check_decoding(binary: Path, export: Path) -> int:
    """Decode every exported code range before restricting compaction to PCRE2."""
    image = Binary(binary)
    parsed = parse_re_file(str(export))
    isa = create_isa(parsed.isa)
    ranges = [(f.start_address, f.start_address + f.length) for f in parsed.functions]
    ranges.extend(span for split in parsed.split_functions for span in split.ranges)
    addresses = set()
    for start, end in ranges:
        pc = start
        while pc < end:
            try:
                item = isa.disassemble(image, pc)
            except ValueError as exc:
                raise ValueError(f"{export} failed to decode {pc:#x}: {exc}") from exc
            addresses.add(pc)
            pc += item.length
        if pc != end:
            raise ValueError(f"{export} cuts an instruction at {end:#x}")
    return len(addresses)


def pcre2_export(binary: Path, export: Path) -> Path:
    """Keep Ghidra extents corroborated by DWARF, including split ELFv2 entries."""
    tree = ET.parse(export)
    functions = tree.find("FUNCTIONS")
    entries = {}
    for node in functions.findall("FUNCTION"):
        ranges = node.findall("ADDRESS_RANGE")
        if len(ranges) == 1 and ":" not in node.get("ENTRY_POINT"):
            start = int(node.get("ENTRY_POINT"), 16)
            if int(ranges[0].get("START"), 16) == start:
                entries[start] = node, int(ranges[0].get("END"), 16) + 1

    image = Binary(binary)
    local = image.ppc64_local_entries if image.machine == "EM_PPC64" else {}
    selected = {}
    for start, (name, limit) in _pcre2_functions(binary).items():
        if start not in entries:
            continue
        node, end = entries[start]
        # Ghidra often separates the two-word TOC setup from the local body.
        if end == start + 8 and local.get(start) == 8 and end in entries:
            body, end = entries[end]
            node.find("ADDRESS_RANGE").set("END", body.find("ADDRESS_RANGE").get("END"))
        # LLVM includes the minimal traceback table in DW_AT_high_pc.
        if image.machine == "EM_PPC64" and limit - end == 12 and image.read(end, 12) == bytes(12):
            limit -= 12
        if end == limit:
            selected[name, start] = node
    if not any(name == "pcre2_match_8" for name, _ in selected):
        raise ValueError(f"{export} does not cover the complete PCRE2 matcher")
    functions[:] = selected.values()
    output = export.with_suffix(".pcre2.xml")
    tree.write(output, encoding="utf-8")
    print(f"selected {len(selected)} complete PCRE2 functions in {output}")
    return output
