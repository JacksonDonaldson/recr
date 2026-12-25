"""AAPCS64 ELF fixups and existing PLT imports."""

from __future__ import annotations

from struct import iter_unpack
from typing import TYPE_CHECKING, Callable

from elftools.elf.elffile import ELFFile
from elftools.elf.enums import ENUM_RELOC_TYPE_AARCH64
from elftools.elf.relocation import RelocationSection
from elftools.elf.segments import NoteSegment

from isa.aarch64 import encoding
from recompiler.target import LoadTimeRelocationError

if TYPE_CHECKING:
    from recompiler.placement import Relocation, Section, Symbol


_NAMES = {kind: name for name, kind in ENUM_RELOC_TYPE_AARCH64.items()}
_NAMES[299] = "R_AARCH64_LDST128_ABS_LO12_NC"
FIELDS = {257: (8, False), 258: (4, False), 259: (2, False), 260: (8, True), 261: (4, True), 262: (2, True)}
_LOW_ADD = 277
_LOW_LOAD_STORE = {278: 0, 284: 1, 285: 2, 286: 3, 299: 4}
_LOW_FIELDS = {_LOW_ADD, *_LOW_LOAD_STORE}
_PC_REL = {
    273: encoding.LITERAL, 274: encoding.ADR, 275: encoding.ADRP, 276: encoding.ADRP,
    279: encoding.BRANCH14, 280: encoding.BRANCH19, 282: encoding.BRANCH26, 283: encoding.BRANCH26,
}


def relocation_name(kind: int) -> str:
    return _NAMES.get(kind, f"AArch64 relocation type {kind}")


def has_branch_protection(elf: ELFFile) -> bool:
    for segment in elf.iter_segments():
        if not isinstance(segment, NoteSegment):
            continue
        for note in segment.iter_notes():
            if note["n_type"] != "NT_GNU_PROPERTY_TYPE_0" or note["n_name"] != "GNU":
                continue
            for prop in note["n_desc"]:
                if prop.pr_type == "GNU_PROPERTY_AARCH64_FEATURE_1_AND" and prop.pr_data:
                    return True
    return False


def require_rewritable(elf: ELFFile) -> None:
    if has_branch_protection(elf):
        raise ValueError("recr does not support AArch64 ELF with GNU branch protection properties")


def _valid_opcode(kind: int, word: int) -> bool:
    if kind in _LOW_LOAD_STORE:
        return encoding.load_store_scale(word) == _LOW_LOAD_STORE[kind]
    if kind == _LOW_ADD:
        return word & 0xFFC00000 == 0x91000000
    if kind in (282, 283):
        return word >> 26 == (0b000101 if kind == 282 else 0b100101)
    return _PC_REL[kind] is (encoding.branch_immediate(word) if kind in (279, 280) else encoding.data_immediate(word))


def validate_relocation(section: Section, relocation: Relocation, position_independent: bool) -> tuple[int | None, bool]:
    kind = relocation.kind
    width, relative = FIELDS.get(kind, (4, True))
    if not 0 <= relocation.offset <= len(section.data) - width:
        raise ValueError(f"{width}-byte relocation extends outside the section")
    if kind not in FIELDS:
        if kind not in _PC_REL and kind not in _LOW_FIELDS:
            raise ValueError(f"unsupported AArch64 relocation {kind}")
        if not section.flags & 4 or relocation.offset % 4:
            raise ValueError("expected a 4-byte aligned instruction in an executable section")
        word = int.from_bytes(section.data[relocation.offset:relocation.offset + 4], "little")
        if not _valid_opcode(kind, word):
            raise ValueError(f"unexpected AArch64 instruction {word:#010x} for this relocation")
    absolute = relocation.symbol.section == "SHN_ABS"
    if position_independent and kind not in _LOW_FIELDS and relative == absolute:
        raise LoadTimeRelocationError()
    return (width if not relative else None), False


def apply(section: Section, relocation: Relocation, resolve: Callable[[Symbol, int], int]) -> None:
    kind = relocation.kind
    address = section.address(relocation.offset)
    destination = resolve(relocation.symbol, relocation.addend)
    if kind in FIELDS:
        width, relative = FIELDS[kind]
        value = destination - address if relative else destination
        section.write_word(address, value, width, signed=relative)
        return
    encoding.check_address(address)
    word = section.read_word(address, 4)
    if kind in _PC_REL:
        immediate = _PC_REL[kind]
        if immediate is encoding.ADRP:
            destination &= encoding.PAGE_MASK
        value = immediate.encode(word, address, destination)
    else:
        scale = _LOW_LOAD_STORE.get(kind, 0)
        offset = destination & 0xFFF
        if offset % (1 << scale):
            raise ValueError(f"AArch64 low offset {offset:#x} must be aligned to {1 << scale}")
        value = (word & ~0x003FFC00) | ((offset >> scale) << 10)
    section.write_word(address, value, 4)


def plt_addresses(elf: ELFFile) -> dict[str, set[int]]:
    """Resolve standard AArch64 PLT stubs by their relocated GOT slots."""
    plt = elf.get_section_by_name(".plt")
    if plt is None or not plt["sh_flags"] & 4:
        return {}
    slots = {}
    for section in elf.iter_sections():
        if not isinstance(section, RelocationSection) or not section["sh_flags"] & 2:
            continue
        symbols = elf.get_section(section["sh_link"])
        for relocation in section.iter_relocations():
            if relocation["r_info_type"] == 1026:  # JUMP_SLOT
                symbol = symbols.get_symbol(relocation["r_info_sym"])
                if symbol.name and symbol["st_shndx"] == "SHN_UNDEF":
                    slots[relocation["r_offset"]] = symbol.name

    entries: dict[str, set[int]] = {}
    code = plt.data()
    words = [word for (word,) in iter_unpack("<I", code[:len(code) & ~3])]
    for index in range(len(words) - 3):
        adrp, ldr, add, br = words[index:index + 4]
        if (
            adrp & 0x9F00001F != 0x90000010 or ldr & 0xFFC003FF != 0xF9400211
            or add & 0xFFC003FF != 0x91000210 or br != 0xD61F0220
        ):
            continue
        address = plt["sh_addr"] + index * 4
        offset = ((ldr >> 10) & 0xFFF) * 8
        if offset == (add >> 10) & 0xFFF:
            slot = encoding.ADRP.target(adrp, address) + offset
            if slot in slots:
                entries.setdefault(slots[slot], set()).add(address)
    return entries
