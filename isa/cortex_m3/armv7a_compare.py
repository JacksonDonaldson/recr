"""A32 comparison flags for PC and a shifted register (DDI 0406C.c A2.2.1, A8.4.2)."""

from __future__ import annotations

from functools import lru_cache


_SIGN = 1 << 31
_MASK = (1 << 32) - 1


def _operands(word: int, carries: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    """Each pair gives the fixed ones and the independently variable bits of Operand2."""
    kind, amount = (word >> 5) & 3, (word >> 7) & 31
    if kind == 0:  # LSL
        return ((0, _MASK << amount & _MASK),)
    if kind == 1:  # LSR
        return ((0, _MASK >> (amount or 32)),)
    if kind == 2:  # ASR replicates the sign bit.
        low = (_SIGN - 1) >> (amount or 32)
        return ((0, low), (_MASK ^ low, low))
    if amount:  # ROR permutes all the bits.
        return ((0, _MASK),)
    return tuple((carry << 31, _SIGN - 1) for carry in carries)  # RRX


@lru_cache(maxsize=256)
def _sum_bounds(pc: int, subtract: bool, fixed: int, mask: int) -> tuple[int, int]:
    """Intersect the PC intervals preserving NZCV for every possible shifted operand."""
    # For fixed operand2, keeping the sign of PC and the full unsigned
    # sum's high bits preserves C, N and signed overflow. Crossing a
    # multiple of 2^31 changes N. A zero result needs a separate boundary
    # one past each multiple of 2^32.
    first, last = pc & _SIGN, pc | (_SIGN - 1)
    if subtract:
        boundaries = (-_SIGN, 0, 1, _SIGN)
        start, end = fixed, fixed | mask
    else:
        boundaries = (1, _SIGN, 2 * _SIGN, 2 * _SIGN + 1, 3 * _SIGN)
        start, end = -(fixed | mask), -fixed
    # Each boundary in PC +/- operand2 becomes an arithmetic progression
    # of PCs. LSL can leave large gaps. Keep the nearest cuts on each side.
    step = mask & -mask or 1
    for cut in boundaries:
        low, high = cut + start, cut + end
        before = pc - (pc - low) % step
        if pc >= low:
            first = max(first, min(before, high))
        if pc < high:
            last = min(last, max(low, before + step) - 1)
    return first, last


def variable_compare(word: int, pc: int, lo: int, hi: int, carries: tuple[int, ...]) -> bool:
    """Can a PC in the supplied interval preserve the flags for every Rm?"""
    opcode = (word >> 21) & 15
    for fixed, mask in _operands(word, carries):
        # The same register shift gives the same shifter carry and leaves
        # V unchanged for TST and TEQ. Check N and Z independently.
        if opcode == 8:  # TST
            if (pc ^ lo) & (pc ^ hi) & (fixed | mask) & _SIGN:
                return False
            if pc & fixed:
                if not hi & fixed:  # Z must always be clear.
                    return False
            elif lo & fixed or (pc ^ lo) & (pc ^ hi) & mask:
                return False  # Each variable bit can be tested by itself.
        elif opcode == 9:  # TEQ
            if (pc ^ lo) & (pc ^ hi) & _SIGN:
                return False
            if pc & ~mask == fixed:
                if not lo <= pc <= hi:  # Some Rm makes the old result zero.
                    return False
            elif lo & ~mask == hi & ~mask == fixed:
                return False  # Every candidate introduces a new zero.
        else:  # CMP and CMN
            first, last = _sum_bounds(pc, opcode == 10, fixed, mask)
            if hi < first or lo > last:
                return False
    return True
