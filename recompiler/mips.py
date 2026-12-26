"""Static O32 REL and N64 RELA extension relocations."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Callable

from isa.mips import encoding

if TYPE_CHECKING:
    from recompiler.placement import Relocation, Section, Symbol
    from recompiler.target import Target


ABS32, JUMP, HI, LO, ABS64, HIGHER, HIGHEST = 2, 4, 5, 6, 18, 28, 29
_NAMES = {ABS32: "32", JUMP: "26", HI: "HI16", LO: "LO16", ABS64: "64", HIGHER: "HIGHER", HIGHEST: "HIGHEST"}


def relocation_name(kind: int) -> str:
    return f"R_MIPS_{_NAMES[kind]}" if kind in _NAMES else f"MIPS relocation type {kind}"


def validate(section: Section, relocation: Relocation, target: Target) -> int:
    kind, offset = relocation.kind, relocation.offset
    if kind not in _NAMES or target.bits == 32 and kind in (ABS64, HIGHER, HIGHEST):
        raise ValueError(f"unsupported MIPS relocation {kind}")
    width = 8 if kind == ABS64 else 4
    if not 0 <= offset <= len(section.data) - width:
        raise ValueError(f"{width}-byte MIPS relocation extends outside the section")
    word = int.from_bytes(section.data[offset:offset + width], target.byteorder)
    if kind in (ABS32, ABS64):
        return word
    op = word >> 26
    if not section.flags & 4 or offset % 4:
        raise ValueError("expected a word-aligned MIPS code relocation")
    if (kind == JUMP and op not in (2, 3)
            or kind in (HI, HIGHEST) and op not in (15, 25)
            or kind == HIGHER and op != 25
            or kind == LO and op not in (8, 9, 24, 25, *range(32, 47), *range(48, 64))):
        raise ValueError(f"unexpected instruction {word:#010x} for {relocation_name(kind)}")
    return word


def implicit_addends(section: Section, target: Target) -> None:
    # One LO16 can supply the signed low half for multiple outstanding HI16s.
    pending: dict[Symbol, list[int]] = {}
    for i, item in enumerate(section.relocations):
        word = validate(section, item, target)
        if item.kind == HI:
            pending.setdefault(item.symbol, []).append(i)
            addend = (word & 0xffff) << 16
        elif item.kind == LO:
            addend = encoding.signed(word, 16)
            for index in pending.pop(item.symbol, []):
                high = section.relocations[index]
                section.relocations[index] = replace(high, addend=encoding.signed(high.addend + addend, 32))
        elif item.kind == JUMP:
            addend = encoding.signed(word << 2, 28)
        else:
            addend = encoding.signed(word, 32)
        section.relocations[i] = replace(item, addend=addend)
    if pending:
        raise ValueError(f"unpaired R_MIPS_HI16 in {section.name}")


def apply(section: Section, item: Relocation, resolve: Callable[[Symbol, int], int], target: Target) -> None:
    word = validate(section, item, target)
    address = section.address(item.offset)
    value = resolve(item.symbol, item.addend)
    if not 0 <= value < 1 << target.bits:
        raise ValueError(f"MIPS relocation target {value:#x} outside the address space")
    if target.bits == 64 and item.kind in (HI, LO, HIGHER, HIGHEST):
        high = encoding.signed((value + 0x8000) & ~0xffff, 32)
        short = (high + encoding.signed(value, 16)) & ((1 << 64) - 1)
        if short != value or item.kind in (HIGHER, HIGHEST):
            parts = {r.kind for r in section.relocations if r.symbol == item.symbol and r.addend == item.addend}
            if not {HIGHEST, HIGHER, HI, LO} <= parts:
                raise ValueError(f"incomplete N64 address construction for {value:#x}")
    if item.kind == JUMP:
        value = encoding.encode(word, address, value, target.bits)
    elif item.kind not in (ABS32, ABS64):
        # Each following DADDIU (or memory operand) sign-extends its field.
        shift, carry = {LO: (0, 0), HI: (16, 0x8000), HIGHER: (32, 0x80008000),
                        HIGHEST: (48, 0x800080008000)}[item.kind]
        value = word & 0xffff0000 | ((value + carry) >> shift & 0xffff)
    section.write_word(address, value, 8 if item.kind == ABS64 else 4, byteorder=target.byteorder)
