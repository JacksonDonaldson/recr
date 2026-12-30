"""Classic MIPS transfers, including the implicit PC+4 region of J and JAL."""

from __future__ import annotations

from ir import JumpRange


REGION = 1 << 28


class JumpRegion(JumpRange):
    def __init__(self, bits: int):
        super().__init__(4 - REGION, REGION)
        # The frozen JumpRange setter fails on subclass fields on Python 3.13.
        object.__setattr__(self, "mask", (1 << bits) - 1)

    def destinations(self, source: int) -> tuple[int, int]:
        start = (source + 4) & self.mask & -REGION
        return start, start + REGION - 4

    def sources(self, destination: int) -> tuple[int, int]:
        start = destination & -REGION
        return max(0, start - 4), start + REGION - 8


def check_address(address: int, bits: int) -> None:
    if address % 4 or not 0 <= address < 1 << bits:
        raise ValueError(f"invalid or misaligned MIPS{bits} address {address:#x}")


def signed(value: int, width: int) -> int:
    sign = 1 << (width - 1)
    return ((value & (2 * sign - 1)) ^ sign) - sign


def delayed(word: int) -> bool:
    op = word >> 26
    return (op in (2, 3, 4, 5, 6, 7, 20, 21, 22, 23, 29)
            or op == 0 and word & 63 in (8, 9)
            or op == 1 and word >> 16 & 31 in (0, 1, 2, 3, 16, 17, 18, 19)
            or op in (16, 17, 18) and word >> 21 & 31 == 8)


def exception_call(word: int) -> bool:
    """SYSCALL, BREAK and SDBBP accept a 20-bit code in bits 25..6."""
    return word & 0xfc00003f in (12, 13, 0x7000003f)


def annulled_slot(word: int) -> bool:
    """Only branch-likely instructions with a provably false predicate annul every time."""
    op, rs, rt = word >> 26, word >> 21 & 31, word >> 16 & 31
    if op == 21:  # BNEL
        return rs == rt
    if op == 23:  # BGTZL
        return rs == 0
    return op == 1 and rs == 0 and rt in (2, 18)  # BLTZL, BLTZALL


def always_taken(word: int) -> bool:
    """Recognize unconditional jumps and branch predicates true for every register value."""
    op, rs, rt = word >> 26, word >> 21 & 31, word >> 16 & 31
    if op in (4, 20):  # BEQ, BEQL
        return rs == rt
    if op in (6, 22):  # BLEZ, BLEZL
        return rs == rt == 0
    if op == 1:  # BGEZ, BGEZL, BGEZAL (BAL), BGEZALL
        return rs == 0 and rt in (1, 3, 17, 19)
    return op in (2, 3)


def branch_offset(word: int) -> int:
    """Displacement from the branch, measured relative to its delay slot."""
    return 4 + signed(word, 16) * 4


def destination(word: int, address: int, bits: int) -> int:
    if word >> 26 in (2, 3, 29):
        return JumpRegion(bits).destinations(address)[0] | ((word & 0x3ffffff) << 2)
    return (address + branch_offset(word)) & ((1 << bits) - 1)


def encode(word: int, address: int, target: int, bits: int) -> int:
    check_address(address, bits)
    check_address(target, bits)
    if word >> 26 in (2, 3):
        lo, hi = JumpRegion(bits).destinations(address)
        if lo <= target <= hi:
            return word & 0xfc000000 | (target >> 2 & 0x3ffffff)
    elif delayed(word) and word >> 26 not in (0, 29):
        delta = signed(target - address - 4, bits)
        if -(1 << 17) <= delta < 1 << 17:
            return word & 0xffff0000 | (delta >> 2 & 0xffff)
    raise ValueError(f"cannot encode MIPS transfer from {address:#x} to {target:#x}")
