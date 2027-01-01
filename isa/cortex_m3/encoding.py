"""Thumb immediate fields used by relocation and hook jumps."""

from __future__ import annotations

from dataclasses import dataclass

from ir import JumpRange


def sign_extend(value: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (value ^ sign) - sign


def signed_delta(delta: int) -> int:
    """Return a decoded PC-relative difference in the 32-bit address space."""
    return sign_extend(delta & 0xFFFFFFFF, 32)


@dataclass(frozen=True)
class Branch:
    width: int
    fields: tuple[tuple[int, int, int], ...]
    signed: bool = True
    complemented_j: bool = False

    @property
    def displacement_range(self) -> JumpRange:
        limit = 1 << (self.width - int(self.signed))
        return JumpRange(-limit if self.signed else 0, limit - 2)

    def displacement(self, word: int) -> int:
        if self.complemented_j and not word & (1 << 10):
            word ^= (1 << 29) | (1 << 27)
        value = sum(
            ((word >> encoded) & ((1 << size) - 1)) << logical
            for encoded, logical, size in self.fields
        )
        return sign_extend(value, self.width) if self.signed else value

    def encode(self, word: int, displacement: int) -> bytes:
        bounds = self.displacement_range
        if not bounds.minimum <= displacement <= bounds.maximum or displacement & 1:
            raise ValueError(
                f"Thumb branch displacement {displacement:+#x} must be even and in "
                f"[{bounds.minimum:+#x}, {bounds.maximum:+#x}]"
            )
        for encoded, logical, size in self.fields:
            mask = (1 << size) - 1
            word = (word & ~(mask << encoded)) | (((displacement >> logical) & mask) << encoded)
        if self.complemented_j and not word & (1 << 10):
            word ^= (1 << 29) | (1 << 27)
        return word.to_bytes(4 if self.width >= 21 else 2, "little")


class _MovePC(Branch):
    """MOV PC,PC T1 reads PC+4 without interworking. B.n can retarget it."""

    def encode(self, word: int, displacement: int) -> bytes:
        return B16.encode(0xE000, displacement)


B16 = Branch(12, ((0, 1, 11),))
MOV_PC_PC = _MovePC(B16.width, ())  # No immediate field, hence zero displacement.
BC16 = Branch(9, ((0, 1, 8),))
CB = Branch(7, ((3, 1, 5), (9, 6, 1)), signed=False)
BC32 = Branch(21, ((16, 1, 11), (0, 12, 6), (29, 18, 1), (27, 19, 1), (10, 20, 1)))
B32 = Branch(25, ((16, 1, 11), (0, 12, 10), (27, 22, 1), (29, 23, 1), (10, 24, 1)), complemented_j=True)
BL = 0xF800F000  # BL with displacement zero from PC + 4.
BLX_REGISTER = 0x4780
MOVW = 0xF240
MOVT = 0xF2C0
JUMP_RANGE = JumpRange(4 - (1 << 24), 2 + (1 << 24))


def it_mask(word: int, length: int) -> int:
    return word & 15 if length == 2 and word & 0xFF00 == 0xBF00 else 0


def branch_encoding(word: int, length: int) -> Branch | None:
    if length == 2:
        if word == 0x46FF:
            return MOV_PC_PC
        if word & 0xF800 == 0xE000:
            return B16
        if word & 0xF000 == 0xD000 and ((word >> 8) & 15) < 14:
            return BC16
        if word & 0xF500 == 0xB100:
            return CB
    elif word & 0xF800 == 0xF000:
        second = (word >> 16) & 0xD000
        if second in (0x9000, 0xD000):
            return B32
        if second == 0x8000 and ((word >> 6) & 15) < 14:
            return BC32
    return None


def check_address(address: int) -> None:
    if not 0 <= address < (1 << 32) or address & 1:
        raise ValueError(f"Thumb address {address:#x} must be halfword aligned and fit in 32 bits")


def jump(source: int, destination: int) -> bytes:
    check_address(source)
    check_address(destination)
    return B32.encode(0x9000F000, destination - (source + 4))


def mov_immediate(word: int) -> int:
    return ((word & 15) << 12) | ((word & 0x400) << 1) | ((word >> 20) & 0x700) | ((word >> 16) & 255)


def address_move(word: int, length: int) -> tuple[int, int] | None:
    """Return the opcode and value written by MOV(S), MVN(S), MOVW or shifted into MOVT."""
    if length == 2 and word & 0xF800 == 0x2000:
        return 0x2000, word & 0xFF
    if length != 4 or word & (1 << 31) or (word >> 24) & 15 in (13, 15):
        return None
    opcode = word & 0xFBF0
    if opcode in (MOVW, MOVT):
        return opcode, mov_immediate(word)
    opcode = word & 0xFBFF
    if opcode not in (0xF04F, 0xF05F, 0xF06F, 0xF07F):
        return None
    immediate = _expand_imm(mov_immediate(word) & 0xFFF)
    if immediate is None:
        return None
    return opcode, immediate ^ (0xFFFFFFFF if opcode & 0x20 else 0)


def _expand_imm(imm12: int) -> int | None:
    """ThumbExpandImm replicates imm8 or rotates a byte with bit 7 set."""
    if imm12 < 0x400:
        pattern, byte = divmod(imm12, 256)
        if pattern and not byte:
            return None
        return byte * (1, 0x00010001, 0x01000100, 0x01010101)[pattern]
    return (0x80 | (imm12 & 0x7F)) << (32 - (imm12 >> 7))


_MODIFIED_IMMEDIATES = {v: i for i, v in enumerate(map(_expand_imm, range(4096))) if v is not None}


def set_mov_immediate(word: int, value: int) -> int:
    return (
        (word & ~0x70FF040F) | ((value >> 12) & 15) | ((value >> 1) & 0x400)
        | ((value & 0x700) << 20) | ((value & 255) << 16)
    )


def adr_offset(word: int, length: int) -> int | None:
    """Return the displacement of a narrow or wide Thumb ADR."""
    if length == 2 and word & 0xF800 == 0xA000:
        return (word & 255) * 4
    if length == 4 and word & 0xFBFF in (0xF20F, 0xF2AF):
        offset = mov_immediate(word) & 0xFFF
        return -offset if word & 0x80 else offset
    return None


def adr_constant(word: int, length: int, target: int) -> bytes | None:
    """A wide ADR can materialize an address without reading PC or changing flags."""
    rd = (word >> 24) & 15
    if length != 4 or adr_offset(word, length) is None or rd in (13, 15):
        return None
    if 0 <= target <= 0xFFFF:
        return set_mov_immediate(MOVW | rd << 24, target).to_bytes(4, "little")
    for opcode, value in ((0xF04F, target), (0xF06F, target ^ 0xFFFFFFFF)):
        if (imm12 := _MODIFIED_IMMEDIATES.get(value)) is not None:
            # The MOVW imm4 field is Rn=1111 on MOV.W and MVN.W.
            return (set_mov_immediate(opcode | rd << 24, imm12) | 15).to_bytes(4, "little")
    return None


def moves_pc(word: int, length: int) -> bool:
    """MOV T1 with Rm = PC and a data destination. MOV PC,PC is a branch."""
    return length == 2 and word & 0xFF78 == 0x4678 and word != 0x46FF


def pc_move_adr(word: int, address: int) -> int | None:
    """MOV reads PC + 4 without the word alignment of ADR T1."""
    if address & 2 or word & 0x80:
        return None
    return 0xA000 | (word & 7) << 8


def dcc_literal(word: int) -> bool:
    """T32 LDC p14,c5,[PC,#offset] (DDI 0406C.c A8.8.56 and C6-1)."""
    return word & 0xFF00FF7F == 0x5E00ED1F


def _scaled_literal(word: int) -> bool:
    return word & 0xFF7F == 0xE95F or word & 0x0E00FF3F == 0x0A00ED1F or dcc_literal(word)


def pc_data_offset(word: int, length: int) -> int | None:
    """Offset from the word-aligned Thumb PC for supported literal and ADR forms."""
    if length == 2:
        if word & 0xF800 == 0x4800:
            return (word & 255) * 4
    elif word & 0xFF7F in (0xF81F, 0xF83F, 0xF85F, 0xF91F, 0xF93F):
        offset = (word >> 16) & 0xFFF
        return offset if word & 0x80 else -offset
    elif _scaled_literal(word):
        offset = ((word >> 16) & 255) * 4
        return offset if word & 0x80 else -offset
    return adr_offset(word, length)


def pc_data_displacement_range(word: int, length: int) -> tuple[int, int]:
    if length == 2:
        return 0, 1020
    if _scaled_literal(word):
        return -1020, 1020
    return -4095, 4095


def encode_pc_data(word: int, length: int, offset: int) -> bytes:
    minimum, maximum = pc_data_displacement_range(word, length)
    if not minimum <= offset <= maximum:
        raise ValueError(f"Thumb PC-relative data offset {offset:+#x} does not fit its {length}-byte encoding")
    if length == 2:
        if offset % 4:
            raise ValueError(f"Thumb narrow PC-relative data offset {offset:+#x} must be word aligned")
        return ((word & ~255) | (offset // 4)).to_bytes(2, "little")
    if length != 4:
        raise ValueError(f"invalid Thumb PC-relative instruction width {length}")
    if _scaled_literal(word):
        if offset % 4:
            raise ValueError(f"Thumb scaled literal offset {offset:+#x} must be word aligned")
        word = (word & ~0x00FF0080) | ((abs(offset) // 4) << 16) | (0x80 if offset >= 0 else 0)
    elif word & 0xFBFF in (0xF20F, 0xF2AF):
        word = set_mov_immediate(word, abs(offset)) | 15
        word = (word | 0xA0) if offset < 0 else (word & ~0xA0)
    else:
        word = (word & ~0x0FFF0080) | (abs(offset) << 16) | (0x80 if offset >= 0 else 0)
    return word.to_bytes(4, "little")
