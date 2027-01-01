"""PowerPC branches and PC-relative data operands."""

from __future__ import annotations

from ir import JumpRange


BRANCH = JumpRange(-(1 << 25), (1 << 25) - 4)
CONDITIONAL = JumpRange(-32768, 32764)
ADDPCIS = JumpRange(-(1 << 31), (1 << 31) - 65536)
PREFIXED = JumpRange(-(1 << 33), (1 << 33) - 1)
NOP = 0x60000000
BLR = 0x4E800020


def toc_prologue(data: bytes, order: str) -> bool:
    """Recognize the ELFv2 addis r2,r12,ha / addi r2,r2,lo pair."""
    return (len(data) == 8 and int.from_bytes(data[:4], order) >> 16 == 0x3C4C
            and int.from_bytes(data[4:], order) >> 16 == 0x3842)


def signed(value: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (value & (sign - 1)) - (value & sign)


def instruction_word(data: bytes, order: str) -> int:
    """A prefix always comes first, including in little-endian code."""
    first = int.from_bytes(data[:4], order)
    return first if len(data) == 4 else first << 32 | int.from_bytes(data[4:], order)


def data_offset(word: int) -> int:
    """Decode a PC-relative displacement from CIA (prefix) or NIA (ADDPCIS)."""
    if word > 0xffffffff:
        return signed((word >> 32 & 0x3ffff) << 16 | (word & 0xffff), 34)
    imm = (word & 0xffc0) | ((word >> 16 & 31) << 1) | (word & 1)
    return signed(imm, 16) << 16


def data_address_bits(word: int, bits: int) -> int:
    # ADDPCIS and PADDI produce full-width GPR results in both modes.
    # Prefixed memory operations use the mode's effective address width.
    return 64 if word <= 0xffffffff or word >> 26 & 63 == 14 else bits


def relocate_data(word: int, source: int, address: int, bits: int, order: str) -> bytes:
    # Both NIA biases cancel for ADDPCIS. Preserve the full displacement
    # when possible, including the upper two bits of a PPC32 prefix.
    offset = data_offset(word) + source - address
    bounds = PREFIXED if word > 0xffffffff else ADDPCIS
    if not bounds.minimum <= offset <= bounds.maximum:
        offset = signed(offset, data_address_bits(word, bits))
        if not bounds.minimum <= offset <= bounds.maximum:
            raise ValueError("PowerPC PC-relative data displacement is out of range")
    if word > 0xffffffff:
        prefix = (word >> 32 & ~0x3ffff) | (offset >> 16 & 0x3ffff)
        suffix = (word & 0xffff0000) | (offset & 0xffff)
        return prefix.to_bytes(4, order) + suffix.to_bytes(4, order)
    if offset & 0xffff:
        raise ValueError("PowerPC ADDPCIS requires the same low 16 address bits")
    imm = offset >> 16
    fields = (imm & 0xffc0) | ((imm >> 1 & 31) << 16) | (imm & 1)
    return ((word & ~0x1fffc1) | fields).to_bytes(4, order)


def is_link_branch(word: int) -> bool:
    """Recognize B, BC, BCLR, BCCTR and BCTAR with LK set."""
    op = word >> 26
    return bool(word & 1) and (op in (16, 18) or op == 19 and word >> 1 & 1023 in (16, 528, 560))


def check_address(address: int, bits: int) -> None:
    if address % 4 or not 0 <= address < 1 << bits:
        raise ValueError(f"PowerPC address {address:#x} must be 4-byte aligned and fit in {bits} bits")


def displacement_range(word: int) -> JumpRange:
    if word >> 26 == 18:
        return BRANCH
    if word >> 26 == 16:
        return CONDITIONAL
    raise ValueError("expected a direct PowerPC branch")


def branch_offset(word: int) -> int:
    return signed(word & ~3, 26 if word >> 26 == 18 else 16)


def destination(word: int, address: int, bits: int) -> int:
    base = 0 if word & 2 else address
    return (base + branch_offset(word)) & ((1 << bits) - 1)


def encode(word: int, address: int, target: int, bits: int, *, wrap: bool = False) -> int:
    check_address(address, bits)
    check_address(target, bits)
    bounds = displacement_range(word)
    offset = signed(target, bits) if word & 2 else target - address
    if wrap:
        offset = signed(offset, bits)
    if not bounds.minimum <= offset <= bounds.maximum:
        raise ValueError(f"PowerPC branch from {address:#x} to {target:#x} is out of range")
    mask = bounds.maximum | -bounds.minimum
    return (word & ~mask) | (offset & mask)
