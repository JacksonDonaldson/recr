"""Classic MIPS data transfer widths and aligned instruction words touched by a transfer."""

from __future__ import annotations

from collections.abc import Iterator


# Vol II, Appendix A. The left/right instructions transfer part of an
# aligned word or doubleword. Use the full unit as their IR alias width.
_WIDTH = {
    32: 1, 36: 1, 40: 1,  # LB, LBU, SB
    33: 2, 37: 2, 41: 2,  # LH, LHU, SH
    34: 4, 35: 4, 38: 4, 39: 4, 42: 4, 43: 4, 46: 4,
    26: 8, 27: 8, 44: 8, 45: 8, 55: 8, 63: 8,
    48: 4, 49: 4, 50: 4, 56: 4, 57: 4, 58: 4,
    52: 8, 53: 8, 54: 8, 60: 8, 61: 8, 62: 8,
}
_INDEXED = {0: 4, 1: 8, 5: 8, 8: 4, 9: 8, 13: 8}


def access_width(word: int) -> int:
    op = word >> 26
    return _INDEXED.get(word & 63, 0) if op == 19 else _WIDTH.get(op, 0)


def accessed_words(word: int, address: int, byteorder: str, mask: int) -> Iterator[int]:
    """Include only the transferred side of a left/right merge."""
    size = access_width(word)
    if not size:
        return
    op = word >> 26
    first, last = address, address + size - 1
    if op in (26, 27, 34, 38, 42, 44, 45, 46):
        left = op in (26, 34, 42, 44)
        if left == (byteorder == "big"):
            last = address | (size - 1)
        else:
            first, last = address & -size, address
    for pc in range(first & -4, last + 1, 4):
        yield pc & mask
