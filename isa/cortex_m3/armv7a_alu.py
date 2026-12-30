"""A32 modified immediates and exception returns through the ALU (DDI 0406C.c B9.3.20)."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from itertools import product

from isa.cortex_m3.encoding import sign_extend, signed_delta


_MASK = 0xFFFFFFFF
_IMMEDIATE = 1 << 25
_SHIFT = 0xFE0
_REGISTER_VALUES = (0, 0x55555555, _MASK)


def rotate(value: int, count: int) -> int:
    return (value >> count | value << (32 - count)) & _MASK


def _modified_immediate(value: int) -> int | None:
    for rotation in range(16):
        byte = rotate(value, 32 - rotation * 2)
        if byte <= 255:
            return rotation << 8 | byte
    return None


def encode_add_sub(word: int, offset: int) -> int | None:
    """A5.2.4. Adjust the ADR offset, preserving S, Rd, Rn and the predicate."""
    # Only one of the two unsigned magnitudes may be a rotated byte.
    for delta in (offset, offset + (1 << 32) if offset < 0 else offset - (1 << 32)):
        if (imm := _modified_immediate(abs(delta))) is not None:
            opcode = 0x02800000 if delta >= 0 else 0x02400000
            return (word & ~0x01E00FFF) | opcode | imm
    return None


def _shift(word: int, value: int, carry: int) -> int:
    """A8.4.2 and A2.2.1. Shift the second operand using the incoming APSR.C."""
    kind, amount = (word >> 5) & 3, (word >> 7) & 31
    if kind == 0:
        return value << amount & _MASK
    if kind == 1:
        return value >> (amount or 32)
    if kind == 2:
        return sign_extend(value, 32) >> (amount or 32) & _MASK
    return rotate(value, amount) if amount else carry << 31 | value >> 1


def _alu(opcode: int, left: int, right: int, carry: int) -> int:
    # CPSRWriteByInstr(SPSR) discards the arithmetic flags.
    return {
        0: left & right, 1: left ^ right, 2: left - right, 3: right - left,
        4: left + right, 5: left + right + carry,
        6: left - right + carry - 1, 7: right - left + carry - 1,
        12: left | right, 13: right, 14: left & ~right, 15: ~right,
    }[opcode] & _MASK


def _results(word: int, pc: int, carry: int) -> tuple[int, ...]:
    """One raw result if constant, otherwise witnesses to register dependence."""
    opcode, rn, rm = (word >> 21) & 15, (word >> 16) & 15, word & 15
    # Every bit of a shifted register is constant or a copy of an input
    # bit. Zero and all ones therefore cover both values of every unknown
    # bit. A bitwise result is constant iff these choices always agree.
    # Arithmetic is injective in either independently varying operand.
    # A shift retaining two or more input bits also retains two adjacent
    # bits. The alternating pattern then gives a third distinct result,
    # so the results cannot all agree after dropping only bit zero.
    left = (pc,) if rn == 15 or opcode in (13, 15) else _REGISTER_VALUES
    if word & _IMMEDIATE:
        right = (rotate(word & 255, (word >> 7) & 30),)
    elif rn == rm and not word & _SHIFT and opcode not in (13, 15):
        # Both reads use the same value. SUB, RSB, SBC, RSC, EOR and
        # BIC cancel it. Never infer cancellation from a shifted alias.
        return tuple(dict.fromkeys(_alu(opcode, x, x, carry) for x in left))
    else:
        right = tuple(_shift(word, x, carry) for x in ((pc,) if rm == 15 else _REGISTER_VALUES))
    return tuple(dict.fromkeys(_alu(opcode, x, y, carry) for x, y in product(left, right)))


def return_targets(address: int, word: int) -> tuple[int, ...]:
    """B9.3.20. Compute explicit alternatives using the old predicate and restored state."""
    pc = (address + 8) & _MASK
    cond = word >> 28
    carries = (1,) if cond in (2, 8) else (0,) if cond == 3 else (0, 1)
    targets: dict[int, None] = {}
    for carry in carries:
        results = _results(word, pc, carry)
        if all(value & ~1 == results[0] & ~1 for value in results):
            # A2.3.2 BranchWritePC uses the state restored from SPSR.
            # Bit zero does not choose between ARM and Thumb.
            targets[results[0] & ~3] = None
            targets[results[0] & ~1] = None
    return tuple(targets)


# B9.3.20 has exactly these operations. Prefer the original operation
# or its inverse/complement before trying a different way to form a constant.
_OPCODES = (4, 2, 5, 6, 3, 7, 1, 0, 14, 12, 13, 15)
_PAIRED = {0: 14, 14: 0, 2: 4, 4: 2, 5: 6, 6: 5, 13: 15, 15: 13}
_REVERSE = {2: 3, 3: 2, 6: 7, 7: 6}


def _pair(word: int, pc: int, register: int) -> tuple[int, int]:
    """Both raw results when at most one source besides PC can vary."""
    opcode = (word >> 21) & 15
    left = pc if (word >> 16) & 15 == 15 else register
    if word & _IMMEDIATE:
        right0 = right1 = rotate(word & 255, (word >> 7) & 30)
    else:
        right = pc if word & 15 == 15 else register
        right0, right1 = _shift(word, right, 0), _shift(word, right, 1)
    return _alu(opcode, left, right0, 0), _alu(opcode, left, right1, 1)


def _operand(opcode: int, left: int, result: int) -> int:
    # Solve for operand2 at C=0. For AND, ORR and BIC set only the
    # required bits. The caller checks that the new PC admits the mask.
    return {
        0: result, 1: result ^ left, 2: left - result, 3: result + left,
        4: result - left, 5: result - left, 6: left - result - 1, 7: result + left + 1,
        12: result & ~left, 13: result, 14: left & ~result, 15: ~result,
    }[opcode] & _MASK


@lru_cache(maxsize=64)
def _pc_shifts(opcode: int, pc: int, left: int) -> dict[tuple[int, int], int]:
    """Index the 128 possible shifts of the new PC by both unaligned results."""
    fields = {}
    for field in range(0, _SHIFT + 1, 32):
        pair = (_alu(opcode, left, _shift(field, pc, 0), 0), _alu(opcode, left, _shift(field, pc, 1), 1))
        fields.setdefault(pair, field)
    return fields


def _candidates(
    word: int, pc: int, reg: int | None, zero: tuple[int, int], ones: tuple[int, int],
) -> Iterator[int]:
    """Solve A1 and A2 using only the original register, PC and incoming carry."""
    first = (word >> 21) & 15
    if reg is not None and (word >> 16) & 15 == 15 and not word & _SHIFT:
        # To use an immediate, exchange an unshifted Rm and PC. SUB
        # becomes RSB and SBC becomes RSC, including the reverse cases.
        first = _REVERSE.get(first, first)
    if reg is None and first in (2, 4):
        first = 2 if signed_delta(zero[0] - pc) < 0 else 4
    preferred = (first, _PAIRED[first]) if first in _PAIRED else (first,)
    for operations in (preferred, tuple(op for op in _OPCODES if op not in preferred)):
        shifts = []
        for opcode in operations:
            # Keep the condition, S=1 and Rd=PC. A5.2.1 and A5.2.3
            # require a zero Rn for the unary operations.
            unary = opcode in (13, 15)
            prefix = (word & 0xF010F000) | opcode << 21
            if not unary or reg is None:
                rn = 0 if unary else 15 if reg is None else reg
                base = prefix | rn << 16
                # With a variable first operand, choose a value exposing
                # every bit of operand2. This makes the solution unique.
                if reg is None:
                    left, wanted = pc, zero
                elif opcode in (0, 14):
                    left, wanted = _MASK, ones
                else:
                    left, wanted = 0, zero
                if (imm := _modified_immediate(_operand(opcode, left, wanted[0]))) is not None:
                    yield base | _IMMEDIATE | imm
                shifts.append((opcode, base, left, wanted))
        for opcode, base, left, wanted in shifts:
            if (field := _pc_shifts(opcode, pc, left).get(wanted)) is not None:
                yield base | field | 15
        if reg is None:
            continue
        for opcode in operations:
            # Also allow the variable operand in the shifter. A zero
            # register and C=0 produce zero for every shift.
            if _alu(opcode, pc, 0, 0) != zero[0]:
                continue
            rn = 0 if opcode in (13, 15) else 15
            base = (word & 0xF010F000) | opcode << 21 | rn << 16 | reg
            for field in range(0, _SHIFT + 1, 32):
                if _alu(opcode, pc, _shift(field, _MASK, 0), 0) == ones[0]:
                    yield base | field
    if reg is not None:
        # When PC wraps to zero, ADCS PC,PC,Rm,LSL #1 computes 2*Rm+C.
        # A shift alone would lose the carry. Only use this arithmetic
        # alias. Logic between two variable operands can mix input bits.
        yield (word & 0xF010F000) | 5 << 21 | reg << 16 | reg


def encode_return(word: int, address: int, destination: int) -> bytes:
    """Preserve both raw results, including the bits discarded by BranchWritePC."""
    rn, rm = (word >> 16) & 15, word & 15
    if rn != 15 and (word & _IMMEDIATE or rm != 15):
        return word.to_bytes(4, "little")
    pc, new_pc = (address + 8) & _MASK, (destination + 8) & _MASK
    zero, ones = _pair(word, pc, 0), _pair(word, pc, _MASK)
    # With the same shift, these inputs cover every possible bit value.
    # Arithmetic is injective in a variable operand and logic is bitwise.
    if _pair(word, new_pc, 0) == zero and _pair(word, new_pc, _MASK) == ones:
        return word.to_bytes(4, "little")
    reg = None if zero == ones else rm if rn == 15 else rn
    for candidate in _candidates(word, new_pc, reg, zero, ones):
        if _pair(candidate, new_pc, 0) != zero:
            continue
        # At fixed C there is at most one variable register. Every shifted
        # bit is constant or a copy of one input bit. Logic can also invert
        # that bit. Thus the integer result is a constant plus a weighted
        # sum of input bits modulo 2^32, including for ASR and subtraction.
        # Check every weight before accepting a different expression.
        if reg is None or all(_pair(candidate, new_pc, 1 << bit) == _pair(word, pc, 1 << bit)
                              for bit in range(32)):
            return candidate.to_bytes(4, "little")
    raise ValueError("ARM exception return result does not fit")
