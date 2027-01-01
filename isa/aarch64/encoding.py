"""Immediate fields in little-endian A64 instructions."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from ir import JumpRange


ADDRESS_MASK = (1 << 64) - 1
PAGE_MASK = ~0xFFF
NOP = b"\x1f\x20\x03\xd5"


def check_address(address: int) -> None:
    if not 0 <= address <= ADDRESS_MASK or address % 4:
        raise ValueError(f"AArch64 instruction address {address:#x} must be a 4-byte aligned 64-bit address")


@dataclass(frozen=True)
class Immediate:
    bits: int
    scale: int = 4
    shift: int = 5
    split: bool = False

    @property
    def displacement_range(self) -> JumpRange:
        limit = (1 << (self.bits - 1)) * self.scale
        return JumpRange(-limit, limit - self.scale)

    def base(self, address: int) -> int:
        return address & PAGE_MASK if self.scale == 4096 else address

    def displacement(self, word: int) -> int:
        mask = (1 << self.bits) - 1
        value = word >> self.shift
        if self.split:
            value = (value & 0x7FFFF) << 2 | (word >> 29) & 3
        value &= mask
        sign = 1 << (self.bits - 1)
        return ((value ^ sign) - sign) * self.scale

    def target(self, word: int, address: int) -> int:
        return (self.base(address) + self.displacement(word)) & ADDRESS_MASK

    def wrapped_offset(self, source: int, destination: int) -> int:
        """Original operands add a signed offset to a bits(64) PC."""
        sign = 1 << 63
        return ((destination - self.base(source) + sign) & ADDRESS_MASK) - sign

    def encode(self, word: int, source: int, destination: int, *, wrap: bool = False) -> int:
        if not 0 <= destination <= ADDRESS_MASK:
            raise ValueError(f"AArch64 target {destination:#x} is outside the 64-bit address space")
        # Generated transfers and ELF relocations use linear bounds.
        displacement = self.wrapped_offset(source, destination) if wrap else destination - self.base(source)
        bounds = self.displacement_range
        if displacement % self.scale or not bounds.minimum <= displacement <= bounds.maximum:
            raise ValueError(
                f"AArch64 displacement {displacement:+#x} must be aligned to {self.scale} "
                f"and in [{bounds.minimum:+#x}, {bounds.maximum:+#x}]"
            )
        mask = (1 << self.bits) - 1
        value = displacement // self.scale & mask
        if self.split:
            return (word & ~0x60FFFFE0) | ((value & 3) << 29) | ((value >> 2) << 5)
        return (word & ~(mask << self.shift)) | (value << self.shift)


BRANCH26 = Immediate(26, shift=0)
BRANCH19 = Immediate(19)
BRANCH14 = Immediate(14)
ADR = Immediate(21, scale=1, split=True)
ADRP = Immediate(21, scale=4096, split=True)
LITERAL = Immediate(19)


def branch_immediate(word: int) -> Immediate | None:
    if word & 0x7C000000 == 0x14000000:  # B, BL
        return BRANCH26
    if word & 0xFF000010 == 0x54000000 or word & 0x7E000000 == 0x34000000:  # B.cond, CBZ, CBNZ
        return BRANCH19
    if word & 0x7E000000 == 0x36000000:  # TBZ, TBNZ
        return BRANCH14
    return None


def data_immediate(word: int) -> Immediate | None:
    if word & 0x1F000000 == 0x10000000:
        return ADRP if word & 0x80000000 else ADR
    # Integer/SIMD literal loads and PRFM. Vector opc=3 is reserved.
    if word & 0x3B000000 == 0x18000000 and word & 0xC4000000 != 0xC4000000:
        return LITERAL
    return None


def logical_move(word: int) -> int | None:
    """Decode ORR (immediate) from ZR to a general register, per DecodeBitMasks."""
    if word & 0x7F8003E0 != 0x320003E0 or word & 31 == 31:
        return None
    bits = 64 if word >> 31 else 32
    imms = (word >> 10) & 63
    length = (((word >> 16) & 64) | (imms ^ 63)).bit_length() - 1
    if length < 1 or 1 << length > bits:
        return None
    size = 1 << length
    ones = (imms & (size - 1)) + 1
    if ones == size:
        return None
    rotation = (word >> 16) & (size - 1)
    element = (1 << ones) - 1
    mask = (1 << size) - 1
    element = ((element >> rotation) | (element << (size - rotation))) & mask
    return element * (((1 << bits) - 1) // mask)


@cache
def _logical_moves() -> dict[int, int]:
    # Prefer Xd and the smallest immr when rotations have redundant high bits.
    result = {}
    for base in (0xB20003E0, 0x320003E0):
        for field in range(8192):
            word = base | field << 10
            if (value := logical_move(word)) is not None:
                result.setdefault(value, word)
    return result


def address_constant(word: int, target: int) -> int | None:
    """Materialize an ADR or ADRP result with one non-flag-setting instruction."""
    if data_immediate(word) not in (ADR, ADRP):
        return None
    # Writing Wd clears the top half. MOVN Wd therefore also covers
    # 32-bit results such as 0xffff1234 that neither X form can encode.
    for opcode, mask, lanes in ((0xD2800000, 0, 4), (0x92800000, ADDRESS_MASK, 4), (0x12800000, 0xFFFFFFFF, 2)):
        immediate = target ^ mask
        for lane in range(lanes):
            shift = 16 * lane
            if not immediate & ~(0xFFFF << shift):
                return opcode | lane << 21 | (immediate >> shift) << 5 | (word & 31)
    # Rd=31 is SP for ORR immediate, but XZR for ADR and the wide moves.
    if word & 31 != 31 and (move := _logical_moves().get(target)) is not None:
        return move | (word & 31)
    return None


def literal_span(word: int, address: int) -> tuple[int, int] | None:
    """Return the bytes loaded by LDR (literal) or LDRSW, excluding PRFM."""
    if data_immediate(word) is not LITERAL or word >> 30 == 3:
        return None
    # SIMD loads read S, D or Q. LDRSW sign-extends a single word.
    size = (4, 8, 16 if word & (1 << 26) else 4)[word >> 30]
    start = LITERAL.target(word, address)
    return start, start + size


def load_store_scale(word: int) -> int | None:
    """Return the scale of an unsigned-offset integer or SIMD load/store."""
    if word & 0x3B000000 != 0x39000000:
        return None
    size, opc = word >> 30, (word >> 22) & 3
    if word & 0x04000000:
        return 4 if opc >= 2 and size == 0 else size if opc < 2 else None
    if opc == 3 and size >= 2 or opc == 2 and size == 3:  # Reserved or PRFM.
        return None
    return size


def jump(source: int, destination: int) -> bytes:
    check_address(source)
    check_address(destination)
    return BRANCH26.encode(0x14000000, source, destination).to_bytes(4, "little")
