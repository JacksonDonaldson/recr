"""Static ARM EABI relocations for ARM and Thumb extensions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from elftools.elf.enums import ENUM_RELOC_TYPE_ARM

from isa.armv7a import arm_jump
from isa.cortex_m3.encoding import BC32, B32, branch_encoding, mov_immediate, set_mov_immediate, sign_extend

if TYPE_CHECKING:
    from recompiler.placement import Object, Relocation, Section


CALL = ENUM_RELOC_TYPE_ARM["R_ARM_CALL"]
JUMP24 = ENUM_RELOC_TYPE_ARM["R_ARM_JUMP24"]
ARM_MOVW = ENUM_RELOC_TYPE_ARM["R_ARM_MOVW_ABS_NC"]
ARM_MOVT = ENUM_RELOC_TYPE_ARM["R_ARM_MOVT_ABS"]
_ARM = (CALL, JUMP24, ARM_MOVW, ARM_MOVT)
ABS32 = ENUM_RELOC_TYPE_ARM["R_ARM_ABS32"]
REL32 = ENUM_RELOC_TYPE_ARM["R_ARM_REL32"]
THM_CALL = ENUM_RELOC_TYPE_ARM["R_ARM_THM_CALL"]
THM_JUMP24 = ENUM_RELOC_TYPE_ARM["R_ARM_THM_JUMP24"]
THM_JUMP19 = ENUM_RELOC_TYPE_ARM["R_ARM_THM_JUMP19"]
MOVW = ENUM_RELOC_TYPE_ARM["R_ARM_THM_MOVW_ABS_NC"]
MOVT = ENUM_RELOC_TYPE_ARM["R_ARM_THM_MOVT_ABS"]
_NAMES = {value: name for name, value in ENUM_RELOC_TYPE_ARM.items()}
_BRANCHES = {THM_CALL: (B32, 0xD000), THM_JUMP24: (B32, 0x9000), THM_JUMP19: (BC32, 0x8000)}


def relocation_name(kind: int) -> str:
    return _NAMES.get(kind, f"ARM relocation type {kind}")


def _normalize_arm_call(word: int, kind: int) -> int:
    # A32 BLX immediate and unconditional BL share R_ARM_CALL and the same
    # imm24 addend. Placement selects BL or BLX and sets H from the target.
    if kind == CALL and word >> 25 == 0x7D:
        return 0xEB000000 | (word & 0xFFFFFF)
    return word


def implicit_addend(data: bytes, offset: int, kind: int) -> int:
    # Unsupported types are reported together during validation.
    if kind not in (ABS32, REL32, MOVW, MOVT, *_ARM) and kind not in _BRANCHES:
        return 0
    if not 0 <= offset <= len(data) - 4:
        raise ValueError(f"{relocation_name(kind)} at offset {offset:#x} extends outside its section")
    word = int.from_bytes(data[offset:offset + 4], "little")
    if kind in (ABS32, REL32):
        return sign_extend(word, 32)
    if kind in (MOVW, MOVT):
        return sign_extend(mov_immediate(word), 16)
    if kind in (CALL, JUMP24):
        return sign_extend(word & 0xFFFFFF, 24) * 4
    if kind in (ARM_MOVW, ARM_MOVT):
        return sign_extend(((word >> 4) & 0xF000) | (word & 4095), 16)
    branch, _ = _BRANCHES[kind]
    return branch.displacement(word)


def validate_relocation(section: Section, relocation: Relocation, *, thumb: bool) -> None:
    kind = relocation.kind
    if kind not in (ABS32, REL32, MOVW, MOVT, *_ARM) and kind not in _BRANCHES:
        raise ValueError("is unsupported for ARM")
    offset = relocation.offset
    if not 0 <= offset <= len(section.data) - 4:
        raise ValueError("extends outside its section")
    if kind in (ABS32, REL32):
        return
    if offset & 1 or not section.flags & 4:
        raise ValueError("requires a halfword-aligned instruction in an executable section")
    word = int.from_bytes(section.data[offset:offset + 4], "little")
    if thumb == (kind in _ARM):
        raise ValueError("relocation disagrees with the instruction state")
    if kind in _ARM:
        word = _normalize_arm_call(word, kind)
        opcode = {CALL: 0xB0, JUMP24: 0xA0, ARM_MOVW: 0x30, ARM_MOVT: 0x34}[kind]
        mask = 0xF0 if kind in (CALL, JUMP24) else 0xFF
        if offset % 4 or word >> 28 == 15 or (word >> 20) & mask != opcode:
            raise ValueError("has an unexpected ARM instruction encoding")
    elif kind in _BRANCHES:
        branch, opcode = _BRANCHES[kind]
        if branch_encoding(word, 4) is not branch or (word >> 16) & 0xD000 != opcode:
            raise ValueError("has an unexpected Thumb branch encoding")
    elif word & 0x8000FBF0 != (0xF240 if kind == MOVW else 0xF2C0):
        raise ValueError("has an unexpected Thumb MOVW/MOVT encoding")


def apply(
    object_: Object, section: Section, relocation: Relocation,
    imports: dict[str, int], thumb_imports: frozenset[str], *, interwork: bool = False,
) -> None:
    kind = relocation.kind
    symbol = relocation.symbol
    address = section.address(relocation.offset)
    thumb = symbol.thumb
    if symbol.section == "SHN_UNDEF" and symbol.name in imports:
        value = imports[symbol.name]
        thumb = symbol.name in thumb_imports
    elif symbol.section == "SHN_ABS":
        value = symbol.offset
    elif symbol.section in object_.sections:
        value = object_.sections[symbol.section].address(symbol.offset)
        # A section symbol can refer to Thumb code via a branch relocation.
        destination = object_.sections[symbol.section]
        if symbol.section_symbol and destination.flags & 4:
            thumb = destination.arm_thumb if destination.arm_thumb is not None else kind in _BRANCHES
    else:
        raise ValueError(f"cannot resolve {symbol.name!r}")
    value += relocation.addend

    if kind in (CALL, JUMP24):
        word = _normalize_arm_call(section.read_word(address, 4), kind)
        if thumb:
            if not interwork or kind != CALL or word >> 28 != 14 or value & 1:
                raise ValueError("ARM branch requires an ARM-state destination")
            # BLX uses bit 24 for bit 1 of the destination.
            word = 0xFA000000 | ((value & 2) << 23)
            value &= ~2
        raw = arm_jump(address, value + 8, word)
        result = int.from_bytes(raw, "little")
    elif kind in _BRANCHES:
        exchange = interwork and not thumb and kind == THM_CALL
        if exchange and (value & 3 or address & 1):
            raise ValueError("Thumb BLX requires a word-aligned ARM destination")
        if not exchange and (not thumb or value & 1):
            raise ValueError("target is not a halfword-aligned Thumb function")
        if not 0 <= value + 4 < (1 << 32):
            raise ValueError("target is outside the 32-bit Thumb address space")
        branch, _ = _BRANCHES[kind]
        word = section.read_word(address, 4)
        if exchange:
            word &= ~(1 << 28)
        # BLX aligns the PC base, even when the actual instruction is at 4n+2.
        base = address & ~3 if exchange else address
        raw = branch.encode(word, value - base)
        result = int.from_bytes(raw, "little")
    else:
        if thumb and not symbol.section_symbol and kind != MOVT:
            value |= 1
        if kind == REL32:
            value -= address
        if kind in (MOVW, MOVT):
            immediate = (value >> 16 if kind == MOVT else value) & 0xFFFF
            value = set_mov_immediate(section.read_word(address, 4), immediate)
        elif kind in (ARM_MOVW, ARM_MOVT):
            immediate = (value >> 16 if kind == ARM_MOVT else value) & 0xFFFF
            word = section.read_word(address, 4)
            value = (word & ~0xF0FFF) | ((immediate & 0xF000) << 4) | (immediate & 4095)
        result = value & 0xFFFFFFFF
    section.write_word(address, result, 4)
