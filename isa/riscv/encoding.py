"""RISC-V instruction parcels and split PC-relative immediates."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property


def sign_extend(value: int, width: int) -> int:
    sign = 1 << (width - 1)
    return (value ^ sign) - sign


@dataclass(frozen=True)
class RelativeImmediate:
    width: int
    alignment: int
    # Each field is (immediate bit, instruction bit, width).
    fields: tuple[tuple[int, int, int], ...]

    @cached_property
    def _field_masks(self) -> tuple[tuple[int, int, int], ...]:
        return tuple((immediate, instruction, (1 << width) - 1) for immediate, instruction, width in self.fields)

    @cached_property
    def _instruction_mask(self) -> int:
        mask = 0
        for _, instruction_bit, field in self._field_masks:
            mask |= field << instruction_bit
        return mask

    def decode(self, word: int) -> int:
        value = 0
        for immediate_bit, instruction_bit, mask in self._field_masks:
            value |= ((word >> instruction_bit) & mask) << immediate_bit
        return sign_extend(value, self.width)

    def encode(self, word: int, displacement: int, *, label: str = "RISC-V displacement") -> int:
        limit = 1 << (self.width - 1)
        if not -limit <= displacement < limit:
            raise ValueError(
                f"{label} {displacement:+#x} does not fit "
                f"the encodable range [{-limit:+#x}, {limit - self.alignment:+#x}]"
            )
        if displacement % self.alignment:
            raise ValueError(
                f"{label} {displacement:+#x} does not fit the encoding. "
                f"It must be a multiple of {self.alignment:#x}"
            )
        word &= ~self._instruction_mask
        for immediate_bit, instruction_bit, mask in self._field_masks:
            word |= ((displacement >> immediate_bit) & mask) << instruction_bit
        return word


BRANCH = RelativeImmediate(13, 2, ((1, 8, 4), (5, 25, 6), (11, 7, 1), (12, 31, 1)))
JUMP = RelativeImmediate(21, 2, ((1, 21, 10), (11, 20, 1), (12, 12, 8), (20, 31, 1)))
UPPER = RelativeImmediate(32, 4096, ((12, 12, 20),))
COMPRESSED_BRANCH = RelativeImmediate(
    9, 2, ((1, 3, 2), (3, 10, 2), (5, 2, 1), (6, 5, 2), (8, 12, 1))
)
COMPRESSED_JUMP = RelativeImmediate(
    12, 2, ((1, 3, 3), (4, 11, 1), (5, 2, 1), (6, 7, 1), (7, 6, 1),
            (8, 9, 2), (10, 8, 1), (11, 12, 1))
)
_WORD_IMMEDIATES = {0x63: BRANCH, 0x6F: JUMP, 0x17: UPPER}


def may_disable_compressed(word: int) -> bool:
    """Can this Zicsr operation clear misa.C and raise IALIGN to 32?"""
    if word & 0xfff0007f != 0x30100073:
        return False
    op = (word >> 12) & 7
    source = (word >> 15) & 31
    if op == 1:  # CSRRW, including a write of zero
        return True
    if op == 3:  # CSRRC, unless rs1=x0 suppresses the write
        return source != 0
    if op == 5:  # CSRRWI replaces the low bits
        return not source & 4
    return op == 7 and bool(source & 4)  # CSRRCI explicitly clears C


def relative_immediate(word: int, length: int, xlen: int) -> RelativeImmediate | None:
    if length == 2:
        if word & 3 == 1:
            funct3 = word >> 13
            if funct3 in (6, 7):
                return COMPRESSED_BRANCH
            if funct3 == 5 or (funct3 == 1 and xlen == 32):
                return COMPRESSED_JUMP
        return None
    return _WORD_IMMEDIATES.get(word & 0x7F)


def relocation_immediate(word: int, length: int, xlen: int) -> RelativeImmediate | None:
    """Return the field that must retain its absolute value across a move."""
    # RV32I Table 4. AUIPC x0 discards the PC-derived value. Keep its HINT
    # payload intact. Zicfilp selects LPAD separately and forbids moving it.
    if length == 4 and word & 0xFFF == 0x17:
        return None
    return relative_immediate(word, length, xlen)
