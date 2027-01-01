"""Reserved MIPS fields, operand limits and randomized manual encodings."""

from __future__ import annotations

from collections.abc import Iterator
import random

import pytest

from ir import Address, InstructionType as Kind
from isa import create_isa
from isa.isa import DecodedFlow
from isa.mips import MIPS32ISA
from test.isa.mips_cases import FIXED_REASON, MANUAL, gprs, manual_effects
from test.isa.test_mips import BASE, Image, _check_encoding, _refuse, isa


def _word(isa, word: int) -> bytes:
    return word.to_bytes(4, isa.byteorder)


def _reject(isa, word: int) -> None:
    # A malformed instruction must also be rejected as the slot of a valid transfer.
    for data in (_word(isa, word) + bytes(4), _word(isa, 0x03e00008) + _word(isa, word)):
        for decode in (isa.disassemble, isa.decode_flows):
            try:
                decode(Image(data), BASE)
            except ValueError:
                continue
            pytest.fail(f"{decode.__name__} accepted {data.hex()} on {isa.name}")


def _reserved_fields(wide: bool) -> Iterator[int]:
    for bit in range(5):
        # One forbidden operand field bit at a time.
        for word, shift in (
            (0x00851021, 6), (0x00041000, 21), (0x00001010, 21), (0x00800011, 11),
            (0x00850018, 11), (0x00850018, 6), (0x70000000, 11), (0x70000002, 6),
            (0x70821020, 16), (0x3c020000, 21), (0x03e00008, 11), (0x03e00008, 16),
            (0x0320f809, 16), (0x18000000, 16), (0x00811001, 6), (0x7c03e83b, 21),
            (0x7c03e83b, 6), (0x7c0408a4, 21), (0x4c220080, 11), (0x4c221008, 6),
        ):
            yield word ^ (1 << (shift + bit))
        for fmt in (20, 21):
            for fn in (32, 33):
                yield (17 << 26) | (fmt << 21) | (1 << (16 + bit)) | fn
        for fmt in (16, 17):
            for fn in (4, 5, 6, 7, 12, 13, 14, 15, 21, 22, 36):
                yield (17 << 26) | (fmt << 21) | (1 << (16 + bit)) | fn
    for sel in range(32):
        # RDHWR table 3.31 and CFC1/CTC1 operation tables. FIR is read-only.
        if 4 <= sel <= 28:
            yield 0x7c03003b | sel << 11
        if sel not in (2, 5):
            yield 0x7c040824 | sel << 6
        if sel not in (2, 16, 24):
            yield 0x7c040820 | sel << 6
        if sel not in (0, 16):
            yield 0x03e00008 | sel << 6
        if sel & 2:
            yield 0x00801001 | sel << 16
            yield 0x46001011 | sel << 16
        if sel & 3:
            for cond in range(16):
                yield 0x46041030 | sel << 6 | cond
        if sel not in (0, 25, 26, 28, 31):
            yield 0x44420000 | sel << 11
        if sel not in (25, 26, 28, 31):
            yield 0x44c20000 | sel << 11
        if sel in (2, 3) or 8 <= sel <= 20:  # PREF and PREFX, table 3.30
            yield 0xcc800010 | sel << 16
            yield 0x4c85000f | sel << 11
    for fmt in range(8):
        for bit in range(11):
            yield 0x44000000 | fmt << 21 | (31 if fmt in (2, 6) else 2) << 11 | 1 << bit
    if not wide:
        yield from (0x44220000, 0x44a20000, 0x7c0408a4, 0x7c040964)


@pytest.mark.parametrize("name", ["mips32", "mips32le"])
def test_fr_zero_pairs(name: str) -> None:
    isa = create_isa(name, fr=0)
    for reg in range(1, 32, 2):
        # Double operands must begin a register pair. Try every operand position.
        for base, shifts in (
            (0x46200000, (16, 11, 6)), (0x4c000021, (21, 16, 11, 6)),
            (0xd4000000, (16,)), (0xf4000000, (16,)), (0x4c000001, (6,)),
            (0x4c000009, (11,)), (0x44620000, (11,)), (0x44e20000, (11,)),
            (0x46000021, (6,)), (0x46200020, (11,)),
        ):
            for shift in shifts:
                _reject(isa, base | reg << shift)


def test_reserved_operands(isa):
    for word in _reserved_fields(isa.bits == 64):
        _reject(isa, word)


def test_fp_opcode_matrix(isa: MIPS32ISA) -> None:
    # Set every register field to zero in the section 3.2 examples. Odd
    # halves of O32 doubles become f1, all other FPR operands become f0.
    # GPR zero is immutable. MOVT uses the same function field as MOVF.
    def project(states: set[str]) -> set[str]:
        return (states & {"memory", "fcsr"}) | {
            f"f{int(reg[1:]) % 2}" for reg in states if reg.startswith("f") and reg[1:].isdigit()
        }

    projections = {}
    names = {}
    for row in MANUAL:
        opcode = row.word >> 26
        if opcode == 17 and (row.word >> 21 & 31) >= 16:
            word = row.word & 0xffe0003f
        elif opcode == 19:
            word = row.word & 0xfc00003f
        else:
            continue
        reads, writes = manual_effects(row, isa.bits == 64)

        names[word] = row.mnemonic
        projected = project(reads), project(writes), FIXED_REASON.get(row.mnemonic, "")
        assert projections.setdefault(word, projected) == projected, row

    def check(word: int) -> None:
        reads, writes, reason = projections.pop(word)
        flow = DecodedFlow(BASE, 4, Kind.ARITHMETIC, (Address.absolute(BASE + 4),))
        _check_encoding(isa, Image(_word(isa, word)), flow, reads, writes, names[word], reason=reason)

    scalar = {*range(16), 17, 18, 19, 21, 22, 36, 37, *range(48, 64)}
    formats = {
        16: scalar | {33, 38}, 17: scalar | {32}, 20: {32, 33}, 21: {32, 33},
        22: {0, 1, 2, 5, 6, 7, 17, 18, 19, 32, 40, *range(44, 64)},
    }
    for fmt in range(16, 32):
        for fn in range(64):
            word = (17 << 26) | (fmt << 21) | fn
            if fn in formats.get(fmt, set()):
                check(word)
            else:
                _reject(isa, word)
    for fn in range(64):
        if fn in (0, 1, 5, 8, 9, 13, 15, 30, 32, 33, 38, 40, 41, 46, 48, 49, 54, 56, 57, 62):
            check((19 << 26) | fn)
        else:
            _reject(isa, (19 << 26) | fn)
    assert not projections


def test_forbidden_bitfields(isa):
    # Valid counterparts are all assembled by bitfields() in the form corpus.
    for pos in range(32):
        for encoded in range(32):
            base = 0x7c820000 | (encoded << 11) | (pos << 6)
            if pos + encoded + 1 > 32:
                for fn in (0, 1, 2):
                    _reject(isa, base | fn)
            if pos > encoded:
                for fn in (4, 6, 7):
                    _reject(isa, base | fn)
            if isa.bits == 32:
                for fn in (1, 2, 3, 5, 6, 7):
                    _reject(isa, base | fn)


def test_random_words_and_slots(isa: MIPS32ISA) -> None:
    # Draw independent fields from the SPECIAL and delayed transfer
    # tables. In particular, no decoder verdict determines whether to move.
    rng = random.Random(0x4d495053)
    wide = isa.bits == 64
    names = gprs(wide)
    slots = [row for row in MANUAL if row.supported(isa.bits)
             and row.mnemonic not in ("wait", "pause", "eret", "deret",
                                      "j", "jal", "jr", "jr.hb", "jalr", "jalr.hb")
             and not row.assembly.endswith(".+16")]
    flow = DecodedFlow(BASE, 4, Kind.ARITHMETIC, (Address.absolute(BASE + 4),))
    for _ in range(2000):
        selector = rng.randrange(4)
        if selector == 0:
            # BLEZ and BGTZ reserve rt. The following word is unrestricted.
            word = rng.choice((6, 7, 22, 23)) << 26 | rng.getrandbits(5) << 21
            word |= rng.randrange(1, 32) << 16 | rng.getrandbits(16)
            _reject(isa, word)
            image = Image(_word(isa, word) + rng.randbytes(4))
            for decode in (isa.disassemble, isa.decode_flows):
                with pytest.raises(ValueError):
                    decode(image, BASE)
            continue
        rs, rt, rd = (rng.getrandbits(5) for _ in range(3))
        reads = {names[rs], names[rt]} - {"zero"}
        if selector == 1:
            fn = rng.choice((32, 33, 34, 35, 36, 37, 38, 39, 42, 43))
            word = rs << 21 | rt << 16 | rd << 11 | fn
            image = Image(_word(isa, word) + rng.randbytes(4))
            _check_encoding(isa, image, flow, reads, {names[rd]} - {"zero"}, hex(word))
            continue
        slot = rng.choice(slots)
        inputs, outputs = manual_effects(slot, wide)
        reason = FIXED_REASON.get(slot.mnemonic, "")
        op = rng.choice((4, 5, 20, 21))
        prefix = op << 26 | rs << 21 | rt << 16
        offset = rng.randrange(-32768, 32768)
        pc = BASE + 128 if offset >= 0 else BASE - 128
        target = Address.absolute(BASE + 4 + 4 * offset)
        targets = (target,) if op in (4, 20) and rs == rt else (target, Address.absolute(BASE + 8))
        if op == 21 and rs == rt:
            inputs, outputs, reason = set(), set(), ""
        elif slot.mnemonic in ("break", "syscall", "sdbbp"):
            targets += (Address.unknown_nonlocal(),)
        expected = DecodedFlow(BASE, 8, Kind.BRANCH, targets)
        word = prefix | (offset & 0xffff)
        data = _word(isa, word) + _word(isa, slot.word)
        relocated = _word(isa, prefix | ((offset + (BASE - pc) // 4) & 0xffff)) + data[4:]
        item = _check_encoding(isa, Image(data), expected, reads | inputs | {"pc"}, outputs | {"pc"},
                               f"{slot.assembly} in {word:#x} slot", reason=reason, destination=pc, relocated=relocated)
        if not reason:
            beyond = BASE + (offset + 32769) * 4
            _refuse(isa, item, beyond, "A displacement of -32769 words cannot fit.")


def test_system_fields(isa):
    for bit in range(3, 11):
        for base in (0x40026000, 0x40826000, 0x40226000, 0x40a26000, 0x40027800, 0x40224000):
            _reject(isa, base | 1 << bit)
    for bit in range(11):
        for base in (0x41441000, 0x41c41000):
            _reject(isa, base | 1 << bit)
    for bit in range(16):
        if bit != 5:
            _reject(isa, 0x41626000 ^ (1 << bit))
    for base in (0x42000001, 0x42000002, 0x42000006, 0x42000008, 0x42000018, 0x4200001f):
        for bit in range(6, 25):
            _reject(isa, base | 1 << bit)
    for word in (0x42000000, 0x42000019, 0x4200003f, 0x41200020, 0x048d0001, 0x048f0001, 0x49200000):
        _reject(isa, word)


def test_paired_fields(isa):
    for field in range(1, 32):
        for fn in (5, 6, 7, 32, 40):
            _reject(isa, 0x46c01000 | field << 16 | fn)
        for fn in (8, 9, 10, 11, 37):
            _reject(isa, 0x46201000 | field << 16 | fn)
        _reject(isa, 0x4c850085 | field << 11)
        _reject(isa, 0x4c85100d | field << 6)
        _reject(isa, 0x4c85000f | field << 6)
        if field & 6:
            _reject(isa, 0x46c01011 | field << 16)
        if field & 7:
            _reject(isa, 0x46c41032 | field << 6)
