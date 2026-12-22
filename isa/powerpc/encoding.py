"""Classic PowerPC I-form and B-form branch fields."""

from __future__ import annotations

from ir import JumpRange


BRANCH = JumpRange(-(1 << 25), (1 << 25) - 4)
CONDITIONAL = JumpRange(-32768, 32764)
NOP = 0x60000000
BLR = 0x4E800020


def toc_prologue(data: bytes, order: str) -> bool:
    """Recognize the ELFv2 addis r2,r12,ha / addi r2,r2,lo pair."""
    return (len(data) == 8 and int.from_bytes(data[:4], order) >> 16 == 0x3C4C
            and int.from_bytes(data[4:], order) >> 16 == 0x3842)


def signed(value: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (value & (sign - 1)) - (value & sign)


def is_link_branch(word: int) -> bool:
    """Recognize B, BC, BCLR and BCCTR with LK set."""
    op = word >> 26
    return bool(word & 1) and (op in (16, 18) or op == 19 and word >> 1 & 1023 in (16, 528))


def check_address(address: int, bits: int) -> None:
    if address % 4 or not 0 <= address < 1 << bits:
        raise ValueError(f"PowerPC address {address:#x} must be 4-byte aligned and fit in {bits} bits")


def displacement_range(word: int) -> JumpRange:
    if word >> 26 == 18:
        return BRANCH
    if word >> 26 == 16:
        return CONDITIONAL
    raise ValueError("expected a direct PowerPC branch")


def destination(word: int, address: int, bits: int) -> int:
    base = 0 if word & 2 else address
    return (base + signed(word & ~3, 26 if word >> 26 == 18 else 16)) & ((1 << bits) - 1)


def encode(word: int, address: int, target: int, bits: int) -> int:
    check_address(address, bits)
    check_address(target, bits)
    bounds = displacement_range(word)
    offset = signed(target, bits) if word & 2 else target - address
    if not bounds.minimum <= offset <= bounds.maximum:
        raise ValueError(f"PowerPC branch from {address:#x} to {target:#x} is out of range")
    mask = bounds.maximum | -bounds.minimum
    return (word & ~mask) | (offset & mask)
