"""Read ELF runtime unwind coverage and identify plain call frame records."""

from __future__ import annotations

from dataclasses import dataclass
import io
import struct

from elftools.common.exceptions import DWARFError, ELFError
from elftools.dwarf.callframe import CIE, FDE, ZERO, CallFrameInfo
from elftools.dwarf.structs import DWARFStructs
from elftools.elf.elffile import ELFFile


@dataclass(frozen=True)
class UnwindInfo:
    # Unknown coverage disables outlining on targets that rely on this information.
    coverage: tuple[tuple[int, int], ...] | None = None
    plain_records: tuple[tuple[int, int], ...] = ()


def read_unwind_info(elf: ELFFile) -> UnwindInfo:
    try:
        sections = list(elf.iter_sections())
        frames = [section for section in sections if section.name == ".eh_frame"]
        if not frames:
            # A stripped section table can still leave runtime CFI discoverable.
            return UnwindInfo() if any(elf.iter_segments("PT_GNU_EH_FRAME")) else UnwindInfo(())
        if len(frames) != 1:
            return UnwindInfo()
        section, = frames
        if not section["sh_flags"] & 2:  # SHF_ALLOC
            return UnwindInfo(())
        if section["sh_type"] not in ("SHT_PROGBITS", "SHT_X86_64_UNWIND") or section["sh_flags"] != 2:
            return UnwindInfo()
        start, size = section["sh_addr"], section["sh_size"]
        segments = list(elf.iter_segments("PT_LOAD"))
        loads = [p for p in segments
                 if p["p_vaddr"] < start + size and start < p["p_vaddr"] + p["p_memsz"]]
        if len(loads) != 1 or not loads[0].section_in_segment(section):
            return UnwindInfo()
        load, = loads
        if section["sh_offset"] - load["p_offset"] != start - load["p_vaddr"]:
            return UnwindInfo()
        if any(other is not section and other["sh_flags"] & 2 and other["sh_size"]
               and other["sh_addr"] < start + size and start < other["sh_addr"] + other["sh_size"]
               for other in sections):
            return UnwindInfo()
        data = section.data()
        cfi = CallFrameInfo(
            io.BytesIO(data), size, start,
            DWARFStructs(little_endian=elf.little_endian, dwarf_format=32, address_size=elf.elfclass // 8),
            for_eh_frame=True,
        )
        entries = cfi.get_entries()
    except (DWARFError, ELFError, ValueError, IndexError, KeyError, AssertionError,
            OverflowError, RecursionError, struct.error):
        # pyelftools also uses assertions for unsupported pointer encodings.
        return UnwindInfo()

    executable = [(p["p_vaddr"], p["p_vaddr"] + p["p_filesz"]) for p in segments if p["p_flags"] & 1]
    return _classify(entries, start, data, executable)


def _classify(
    entries: list[CIE | FDE | ZERO], start: int, data: bytes, executable: list[tuple[int, int]],
) -> UnwindInfo:
    size = len(data)
    coverage = []
    simple_cies = set()
    plain = []
    offset = 0
    for entry in entries:
        if entry.offset != offset:
            return UnwindInfo()
        if isinstance(entry, ZERO):
            # The terminator can be followed by linker padding.
            if any(data[offset:]):
                return UnwindInfo()
            if plain and plain[-1][1] == start + offset:
                plain[-1] = plain[-1][0], start + size
            offset = size
            break
        offset += entry.structs.initial_length_field_size() + entry["length"]
        # DW_CFA_def_cfa_expression, DW_CFA_expression and DW_CFA_val_expression
        # may embed real addresses, even in a record with a plain zR header.
        expressions = any(insn.opcode in (0x0f, 0x10, 0x16) for insn in entry.instructions)
        if isinstance(entry, FDE):
            lo = entry["initial_location"]
            hi = lo + entry["address_range"]
            if not any(a <= lo < hi <= b for a, b in executable):
                return UnwindInfo()
            coverage.append((lo, hi))
            simple = entry.cie.offset in simple_cies and not entry.augmentation_bytes
        else:
            simple = entry["augmentation"] == b"zR" and len(entry.augmentation_bytes) == 1
            if simple:
                simple_cies.add(entry.offset)
        # zR only describes the encoding of the covered PC. Keep scanning
        # other augmentations, including personality and LSDA addresses.
        if simple and not expressions:
            lo = start + entry.offset
            if plain and plain[-1][1] == lo:
                lo = plain.pop()[0]
            plain.append((lo, start + offset))
    if offset != size:
        return UnwindInfo()
    return UnwindInfo(tuple(coverage), tuple(plain))
