"""A32 ALU operands, PC reads and exception returns (DDI 0406C.c A5.2 and B9.3.20)."""

from __future__ import annotations

from collections.abc import Iterator
from functools import cache, lru_cache
from itertools import product

from isa.cortex_m3.armv7a_compare import variable_compare
from isa.cortex_m3.armv7a_system import alu_exception_return
from isa.cortex_m3.encoding import sign_extend, signed_delta


_MASK = 0xFFFFFFFF
_IMMEDIATE = 1 << 25
_SHIFT = 0xFE0
_REGISTER_VALUES = (0, 0x55555555, _MASK)
_COMPARE = {8: 0, 9: 1, 10: 2, 11: 4}  # TST, TEQ, CMP, CMN discard the result.


def rotate(value: int, count: int) -> int:
    return (value >> count | value << (32 - count)) & _MASK


def _modified_immediate(value: int, carry: int | None = None) -> int | None:
    """A5.2.4 ARMExpandImm_C. Rotation zero forwards C, otherwise use result[31]."""
    for rotation in range(16):
        byte = rotate(value, 32 - rotation * 2)
        if byte <= 255 and (carry is None or carry == (value >> 31 if rotation else -1)):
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
    return {
        0: left & right, 1: left ^ right, 2: left - right, 3: right - left,
        4: left + right, 5: left + right + carry,
        6: left - right + carry - 1, 7: right - left + carry - 1,
        12: left | right, 13: right, 14: left & ~right, 15: ~right,
    }[_COMPARE.get(opcode, opcode)] & _MASK


def register_alu(word: int) -> bool:
    """A5.2.1 permits PC and SP with immediate shifts, including shift aliases."""
    if word >> 28 == 15 or word & 0x0E000010:
        return False
    opcode = (word >> 21) & 15
    if opcode in _COMPARE:
        return word & 0x0010F000 == 0x00100000  # S = 1 and no Rd.
    return opcode not in (13, 15) or not word & 0xF0000  # No Rn for MOV/MVN.


def pc_alu(word: int) -> bool:
    """A5.2.1 and A5.2.3 data-processing operations reading PC without writing it."""
    if word >> 28 == 15 or word & 0xF000 == 0xF000:
        return False
    if word & _IMMEDIATE:
        if word & 0x0E0F0000 != 0x020F0000:
            return False
        opcode = (word >> 21) & 15
        if opcode in _COMPARE:  # S=0 selects MOVW, MOVT or system instructions.
            return word & 0x0010F000 == 0x00100000
        return opcode not in (13, 15)
    return (word & 15 == 15 or word & 0xF0000 == 0xF0000) and register_alu(word)


def _carries(word: int) -> tuple[int, ...]:
    """A8.3. CS and HI require C=1, CC requires C=0. LS can also pass with Z=1."""
    condition = word >> 28
    return (1,) if condition in (2, 8) else (0,) if condition == 3 else (0, 1)


def _flag_immediate(word: int, value: int, carry: int | None) -> int | None:
    """Rotation zero forwards C. Other rotations set C to bit 31 of the operand."""
    if value <= 255 and _carries(word) == (carry,):
        return value  # A fixed carry-out can instead come from the predicate.
    if carry == -1 and _carries(word) == (value >> 31,):
        carry = None  # Any encoding reproduces the forwarded carry.
    return _modified_immediate(value, carry)


def pc_values(word: int, address: int) -> tuple[int, ...]:
    """A32 data addresses computed solely from PC when the predicate passes."""
    opcode = (word >> 21) & 15
    if not pc_alu(word) or opcode in _COMPARE:
        return ()
    pc = (address + 8) & _MASK
    values = _pair(word, pc, 0)
    # A shifted register can become a constant, e.g. LSR #32.
    ones = _pair(word, pc, _MASK)
    carries = _carries(word)
    if any(values[c] != ones[c] for c in carries):
        return ()
    return tuple(dict.fromkeys(values[c] for c in carries))


def _shifter_carry(word: int, value: int) -> int:
    """A2.2.1 Shift_C. -1 forwards the input C."""
    if not word & _SHIFT:
        return -1
    kind, amount = (word >> 5) & 3, (word >> 7) & 31
    if kind == 0:
        bit = 32 - amount
    elif kind == 3 and not amount:
        bit = 0  # RRX
    else:
        bit = (amount or 32) - 1
    return (value >> bit) & 1


def _same_flags(word: int, pc: int, new_pc: int) -> bool:
    """Given equal results, preserve shifter carry or arithmetic carry and overflow."""
    if word & _IMMEDIATE:
        # A copied immediate has the same shifter carry. An arithmetic
        # result with the same operand2 determines the first operand.
        return True
    opcode = (word >> 21) & 15
    opcode = _COMPARE.get(opcode, opcode)
    if not 2 <= opcode <= 7:
        return word & 15 != 15 or _shifter_carry(word, pc) == _shifter_carry(word, new_pc)
    if word & 0xF000F != 0xF000F:
        # Addition and subtraction are injective in either operand. With
        # just one PC source equal results already imply equal operands.
        return True
    # For each carry, compare the untruncated unsigned and signed sums
    # used by AddWithCarry. Negation and carry-in are identical constants.
    for carry in (0, 1):
        old = _shift(word, pc, carry)
        new = _shift(word, new_pc, carry)
        if not _same_sums(opcode, pc, old, new_pc, new):
            return False
    return True


def _same_sums(opcode: int, pc: int, old: int, new_pc: int, new: int) -> bool:
    """A2.2.1 AddWithCarry. Equal full sums preserve C and V for either carry-in."""
    sign = 1 if opcode in (4, 5) else -1
    return (pc + sign * old == new_pc + sign * new
            and sign_extend(pc, 32) + sign * sign_extend(old, 32)
            == sign_extend(new_pc, 32) + sign * sign_extend(new, 32))


def _pc_compare(word: int) -> bool:
    """TST, TEQ, CMP or CMN with PC in the first operand."""
    return (word >> 21) & 15 in _COMPARE and word & 0xF0000 == 0xF0000


def _sum_flags(value: int) -> tuple[int, bool]:
    """Partition full sums into ordered intervals with identical flags.

    On unsigned operands the high bits give C and N (no borrow for CMP).
    On signed operands they distinguish negative overflow, negative,
    nonnegative and positive overflow. A zero result starts its own interval.
    """
    return value >> 31, bool(value & _MASK)


def _compare_range(word: int, pc: int, lo: int, hi: int) -> bool:
    """Conservative for a range of PCs, exact at one PC. Only NZCV is observable."""
    opcode = (word >> 21) & 15
    if word & _IMMEDIATE:
        imm = rotate(word & 255, (word >> 7) & 30)
        operands = [(imm, imm, imm)]
    elif word & 15 != 15:
        return variable_compare(word, pc, lo, hi, _carries(word))
    else:
        if opcode in (8, 9) and _shifter_carry(word, pc) not in (_shifter_carry(word, lo), _shifter_carry(word, hi)):
            return False
        operands = [(_shift(word, pc, c), _shift(word, lo, c), _shift(word, hi, c)) for c in _carries(word)]
    for old, a, b in operands:
        if opcode in (8, 9):
            result = _alu(opcode, pc, old, 0)
            if opcode == 8:
                low, high = lo & a, hi & b
            else:
                varying = (lo ^ hi) | (a ^ b)
                low, high = (lo ^ a) & ~varying, (lo ^ a) | varying
            if (result ^ low) & (result ^ high) & 0x80000000 or (not result and low) or (result and not high):
                return False
        else:
            # Split again if either operand can cross the sign boundary.
            if ((lo ^ hi) | (a ^ b)) & 0x80000000:
                continue
            sign = -1 if opcode == 10 else 1
            if sign < 0:
                a, b = b, a
            if not _sum_flags(lo + sign * a) <= _sum_flags(pc + sign * old) <= _sum_flags(hi + sign * b):
                return False
            signed = sign_extend(pc, 32) + sign * sign_extend(old, 32)
            first = sign_extend(lo, 32) + sign * sign_extend(a, 32)
            last = sign_extend(hi, 32) + sign * sign_extend(b, 32)
            if not _sum_flags(first) <= _sum_flags(signed) <= _sum_flags(last):
                return False
    return True


def _flag_fixup(word: int, pc: int, new_pc: int) -> int | None:
    """Rebase a modified immediate while keeping the opcode, S bit and condition."""
    opcode = (word >> 21) & 15
    opcode = _COMPARE.get(opcode, opcode)
    old = rotate(word & 255, (word >> 7) & 30)
    if opcode == 1:  # EORS and TEQ must retain the rotated immediate's carry.
        new = old ^ pc ^ new_pc
        carry = old >> 31 if word & 0xF00 else -1
    elif 2 <= opcode <= 7:
        new = _operand(opcode, new_pc, _alu(opcode, pc, old, 0))
        if not _same_sums(opcode, pc, old, new_pc, new):
            return None
        carry = None
    else:
        return None
    if (imm := _flag_immediate(word, new, carry)) is not None:
        return word & ~0xFFF | imm
    return None


def _flag_sites(word: int, address: int) -> set[int]:
    """Invert the immediate fixup at each distinct rotated byte."""
    pc = (address + 8) & _MASK
    opcode = (word >> 21) & 15
    opcode = _COMPARE.get(opcode, opcode)
    if not 1 <= opcode <= 7:
        return set()
    value = _pair(word, pc, 0)[0]
    reverse = _REVERSE.get(opcode, opcode)
    return {(base - 8) & _MASK for imm in _immediates()
            if _flag_fixup(word, pc, base := _operand(reverse, imm, value)) is not None}


def _load_constant(word: int, value: int, carry: int | None = None) -> int | None:
    """A8.8.102 and .115. Only MOV and MVN can reproduce a logical flag update."""
    prefix = word & 0xF010F000
    for opcode, operand in ((0x03A00000, value), (0x03E00000, value ^ _MASK)):
        if (imm := _flag_immediate(word, operand, carry)) is not None:
            return prefix | opcode | imm
    if carry is None and value <= 0xFFFF:
        return prefix | 0x03000000 | (value & 0xF000) << 4 | (value & 0xFFF)
    return None


def _flag_constant(word: int, pc: int) -> int | None:
    """Keep NZ from the result, C from ARMExpandImm_C and V unchanged."""
    if (word >> 21) & 15 not in (0, 1, 12, 14):
        return None
    carry = rotate(word & 255, (word >> 7) & 30) >> 31 if word & 0xF00 else -1
    return _load_constant(word, _pair(word, pc, 0)[0], carry)


def _immediate_operand(word: int, pc: int) -> int | None:
    """Replace one PC operand without changing the arithmetic or shifter flags."""
    opcode, rn, rm = (word >> 21) & 15, (word >> 16) & 15, word & 15
    if rn == 15:
        # Exchange the operands only for commutative operations and the
        # SUB/RSB and SBC/RSC pairs. CMP and BIC have no reversed form.
        if rm == 15 or word & _SHIFT or opcode in (10, 14):
            return None
        opcode, rn = _REVERSE.get(opcode, opcode), rm
    carries = _carries(word)
    value = _shift(word, pc, carries[0])
    if len(carries) == 2 and value != _shift(word, pc, 1):
        return None  # RRX inserts C into bit 31, so the predicate must fix C.
    carry = None
    if word & 0x100000 and not 2 <= _COMPARE.get(opcode, opcode) <= 7:
        carry = _shifter_carry(word, pc)
    if (imm := _flag_immediate(word, value, carry)) is not None:
        return (word & 0xF010F000) | _IMMEDIATE | opcode << 21 | rn << 16 | imm
    return None


def pc_alu_sites(word: int, address: int) -> set[int] | None:
    """All rotated-immediate placements. The original bytes can work at other sites too."""
    if not pc_alu(word):
        return None
    if word & 0x100000:
        if word & _IMMEDIATE:
            if _flag_constant(word, (address + 8) & _MASK) is not None:
                return None
            return _flag_sites(word, address)
        if _pc_compare(word) and _immediate_operand(word, (address + 8) & _MASK) is not None:
            return None  # An unshifted register can exchange places with the old PC.
        return set() if both_pc_inputs(word) or _pc_compare(word) else None
    values = pc_values(word, address)
    if len(values) == 2:
        return _carry_sites(*values)
    if len(values) == 1 and _load_constant(word, values[0]) is None:
        return {(values[0] - 8 - delta) & _MASK for delta in adr_offsets()}
    if len(values) != 1 and both_pc_inputs(word):
        return set()
    return None


def both_pc_inputs(word: int) -> bool:
    """The result combines PC with a shifted copy of itself."""
    return not word & _IMMEDIATE and word & 0xF000F == 0xF000F and bool(word & _SHIFT)


def _carry_sites(zero: int, one: int) -> set[int]:
    """Invert ADC/SBC/RSC immediates for a known pair. RRX needs a shift."""
    if (zero + 1) & _MASK != one:
        return set()
    return {(site - 8) & _MASK for imm in _immediates()
            for site in (zero - imm, one + imm, imm - one)}


def _carry_pair(word: int, pc: int, values: tuple[int, int]) -> bool:
    return (not word & 0x100000 and values[0] != values[1] and len(_carries(word)) == 2
            and values == _pair(word, pc, _MASK))


def _same_results(word: int, old: tuple[int, int], new: tuple[int, int]) -> bool:
    """A failed predicate changes neither the destination nor the flags."""
    return old == new or all(old[c] == new[c] for c in _carries(word))


def needs_copy_search(word: int, address: int) -> bool:
    """An immediate mask or a shifted second PC can leave irregular sets of copies."""
    pc = (address + 8) & _MASK
    if _carry_pair(word, pc, _pair(word, pc, 0)):
        return True
    return _pc_compare(word) or both_pc_inputs(word) or bool(word & _IMMEDIATE and (word >> 21) & 15 in (0, 12, 14))


def _varying_bits(first: int, last: int) -> int:
    # An interval stepped by four, possibly wrapping at zero. Its low two
    # bits and the common high prefix are fixed throughout the interval.
    return ((1 << (first ^ last).bit_length()) - 1) & ~3


def _possible_copy(word: int, pc: int, wanted: tuple[int, int], first: int, last: int) -> bool:
    """Test an interval of offsets conservatively, and a single offset exactly."""
    left, right = (pc + first) & _MASK, (pc + last) & _MASK
    varying = _varying_bits(left, right)
    lo, hi = left & ~varying, left | varying
    if _pc_compare(word):
        return _compare_range(word, pc, lo, hi)
    if first == last:
        return _same_results(word, wanted, _pair(word, left, 0)) and (
            not word & 0x100000 or _same_flags(word, pc, left)
        )
    if word & _IMMEDIATE:
        # AND, ORR and BIC are bitwise. An unchanging result bit
        # that disagrees at both extremes rules out the whole interval.
        return not ((_pair(word, lo, 0)[0] ^ wanted[0]) & (_pair(word, hi, 0)[0] ^ wanted[0]))
    a, b = _shift(word, lo, 0), _shift(word, hi, 0)
    opcode = (word >> 21) & 15
    opcode = _COMPARE.get(opcode, opcode)
    if 2 <= opcode <= 7:
        # At C=0 the required second operand is a constant plus or
        # minus PC. Its low two bits are fixed even if it is unaligned.
        x, y = _operand(opcode, left, wanted[0]), _operand(opcode, right, wanted[0])
        return not (a ^ x) & ~((a ^ b) | _varying_bits(x, y))
    # A logical operation is bitwise. At each bit all possibilities
    # occur among these four combinations, allowing independent inputs.
    for carry in (_carries(word) if word & _SHIFT == 0x60 else (0,)):
        mismatch = _MASK
        for x, y in product((lo, hi), (a, b)):
            mismatch &= _alu(opcode, x, y | carry << 31, carry) ^ wanted[carry]
        if mismatch:
            return False
    return not word & 0x100000 or _shifter_carry(word, pc) in (_shifter_carry(word, lo), _shifter_carry(word, hi))


def _copy_forms(word: int, pc: int, wanted: tuple[int, int]) -> Iterator[int]:
    """Mirror the two-result shifted alternatives considered by encode_return."""
    if not _carry_pair(word, pc, wanted):
        yield word
        return
    # Without RRX only ADC/SBC/RSC can distinguish the incoming carries.
    # With RRX the high bit also changes, so the difference is 2^31
    # or 2^31 + 1 for distinct, register-independent results.
    difference = (wanted[1] - wanted[0]) & _MASK
    shifts = (0x60,) if difference != 1 else range(0, _SHIFT + 1, 32)
    for opcode in _OPCODES:
        if (opcode in (5, 6, 7)) != bool(difference & 1):
            continue
        base = (word & 0xF000F000) | opcode << 21 | 15
        if opcode not in (13, 15):
            base |= 15 << 16
        for field in shifts:
            if field != 0x60 or difference != 1:
                yield base | field


_CopyTest = tuple[int, int, tuple[int, int]]


def pc_copy_offset(inputs: list[tuple[int, int]], first: int, last: int, period: int) -> int | None:
    """Find the first offset in either direction preserving all combined PC reads."""
    tests = []
    for word, address in inputs:
        pc = (address + 8) & _MASK
        wanted = _pair(word, pc, 0)
        tests.append([(form, pc, wanted) for form in _copy_forms(word, pc, wanted)])
    step = period if first <= last else -period

    def search(start: int, end: int, groups: list[list[_CopyTest]]) -> int | None:
        possible = []
        for options in groups:
            remaining = [test for test in options if _possible_copy(*test, start, end)]
            if not remaining:
                return None
            possible.append(remaining)
        if start == end:
            return start
        middle = start + ((end - start) // step // 2) * step
        match = search(start, middle, possible)
        return match if match is not None else search(middle + step, end, possible)

    return search(first, last, tests)


def pc_alu_period(word: int) -> int:
    """A2.2.1. Find repeating copies when a shift discards the high bits of PC."""
    if word & _IMMEDIATE or not (pc_alu(word) or pc_write(word)):
        return 4
    kind, amount = (word >> 5) & 3, (word >> 7) & 31
    opcode = (word >> 21) & 15
    opcode = _COMPARE.get(opcode, opcode)
    if kind == 0 and amount and word & 0xF0000 != 0xF0000:
        # Rm = PC. A logical S operation also exposes the last discarded bit.
        if word & 0x100000 and not 2 <= opcode <= 7:
            amount -= 1
    elif kind == 1 and opcode == 0 and word & 15 != 15:
        # AND/TST PC, Rm, LSR #n masks out the high n bits of Rn = PC.
        amount = amount or 32
    else:
        return 4
    return max(4, 1 << (32 - amount))


@cache
def _immediates() -> frozenset[int]:
    return frozenset(rotate(byte, rotation) for byte in range(256) for rotation in range(0, 32, 2))


@cache
def adr_offsets() -> frozenset[int]:
    """All A32 ADR byte offsets from either ADD or SUB (DDI 0406C.c A5.2.4)."""
    return frozenset(sign * value for value in _immediates() for sign in (1, -1))


def encode_pc_alu(word: int, address: int, destination: int) -> bytes:
    """Retain an equivalent operation or re-encode the PC contribution."""
    pc, new_pc = (address + 8) & _MASK, (destination + 8) & _MASK
    # At most one other register varies. With the same operation and
    # shift, zero and all ones exercise both states of every variable bit.
    flags = bool(word & 0x100000)
    if _pc_compare(word) and _compare_range(word, pc, new_pc, new_pc):
        return word.to_bytes(4, "little")
    if (all(_same_results(word, _pair(word, pc, reg), _pair(word, new_pc, reg)) for reg in (0, _MASK))
            and (not flags or _same_flags(word, pc, new_pc))):
        return word.to_bytes(4, "little")
    if flags and word & _IMMEDIATE:
        candidate = _flag_fixup(word, pc, new_pc)
        if candidate is None:
            candidate = _flag_constant(word, pc)
        if candidate is not None:
            return candidate.to_bytes(4, "little")
    values = pc_values(word, address)
    if not flags and len(values) == 1:
        # Preserve the predicate and destination. ADR reads Rn = PC.
        base = (word & 0xF000F000) | 0x000F0000
        if (candidate := encode_add_sub(base, signed_delta(values[0] - new_pc))) is not None:
            return candidate.to_bytes(4, "little")
        if (candidate := _load_constant(word, values[0])) is not None:
            return candidate.to_bytes(4, "little")
    elif not flags and len(values) == 2 and (values[0] + 1) & _MASK == values[1]:
        # A8.8.1, .161 and .155. Respect both possible carries.
        for opcode, operand in ((5, values[0] - new_pc), (6, new_pc - values[1]), (7, values[1] + new_pc)):
            if (imm := _modified_immediate(operand & _MASK)) is not None:
                return ((word & 0xF000F000) | 0x020F0000 | opcode << 21 | imm).to_bytes(4, "little")
    if not flags and len(values) == 2:
        for candidate in _copy_forms(word, pc, (values[0], values[1])):
            if _pair(candidate, new_pc, 0) == values:
                return candidate.to_bytes(4, "little")
    if not word & _IMMEDIATE and (candidate := _immediate_operand(word, pc)) is not None:
        return candidate.to_bytes(4, "little")
    raise ValueError("ARM PC-relative ALU result or flags cannot be preserved")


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
    targets: dict[int, None] = {}
    for carry in _carries(word):
        results = _results(word, pc, carry)
        if all(value & ~1 == results[0] & ~1 for value in results):
            # A2.3.2 BranchWritePC uses the state restored from SPSR.
            # Bit zero does not choose between ARM and Thumb.
            targets[results[0] & ~3] = None
            targets[results[0] & ~1] = None
    return tuple(targets)


def pc_write(word: int) -> bool:
    """A5.2.1 and A5.2.3. The S=0 counterpart of B9.3.20 uses ALUWritePC."""
    return word & 0x0C10F000 == 0x0000F000 and alu_exception_return(word | 0x100000)


def pc_write_values(word: int, address: int) -> tuple[int | None, ...]:
    """A2.3.2. Keep the instruction-state bit. None denotes a variable destination."""
    if not pc_write(word):
        return ()
    values: dict[int | None, None] = {}
    for carry in _carries(word):
        results = _results(word, (address + 8) & _MASK, carry)
        if all(value & ~1 == results[0] & ~1 for value in results):
            # Even when only the state depends on a register, the scan
            # still needs the explicit destination.
            for value in results:
                values[value] = None
        else:
            values[None] = None
    return tuple(values)


def pc_write_branch_target(word: int, address: int) -> int | None:
    """Only a single known ARM-state result may become a plain A32 B."""
    values = pc_write_values(word, address)
    if len(values) == 1 and values[0] is not None and not values[0] & 3:
        return values[0]
    return None


def _write_immediate(word: int, value: int) -> int | None:
    # A8.8.102 and .115. MOVW forbids PC even when the value fits in 16 bits.
    for opcode, operand in ((0x03A0F000, value), (0x03E0F000, value ^ _MASK)):
        if (imm := _modified_immediate(operand)) is not None:
            return (word & 0xF0000000) | opcode | imm
    return None


def _reads_pc(word: int) -> bool:
    return word & 0xF0000 == 0xF0000 or not word & _IMMEDIATE and word & 15 == 15


def pc_write_sites(word: int, address: int) -> set[int] | None:
    """Sparse ADR and carry-dependent placements, in addition to plain B sites."""
    if not _reads_pc(word):
        return None
    values = pc_write_values(word, address)
    if len(values) == 1 and (value := values[0]) is not None:
        if _write_immediate(word, value) is None:
            return {(value - 8 - delta) & _MASK for delta in adr_offsets()}
    elif len(values) == 2 and None not in values:
        pc = (address + 8) & _MASK
        pair = _pair(word, pc, 0)
        if _carry_pair(word, pc, pair):
            return _carry_sites(*pair)
    return None


def encode_pc_target(word: int, address: int, value: int) -> bytes | None:
    """Preserve the predicate and the complete, unaligned ALUWritePC operand."""
    base = (word & 0xF0000000) | 0x020FF000
    if (candidate := encode_add_sub(base, signed_delta(value - address - 8))) is not None:
        return candidate.to_bytes(4, "little")
    if (candidate := _write_immediate(word, value)) is not None:
        return candidate.to_bytes(4, "little")
    return None


def unchanged_pc_write(word: int, address: int, destination: int) -> bool:
    """With a single varying register, check both extremes and each possible carry."""
    if not _reads_pc(word):
        return True
    pc, new_pc = (address + 8) & _MASK, (destination + 8) & _MASK
    return all(_same_results(word, _pair(word, pc, reg), _pair(word, new_pc, reg)) for reg in (0, _MASK))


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
