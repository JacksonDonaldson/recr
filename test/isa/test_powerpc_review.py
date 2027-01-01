"""Power ISA mode, operand and relocation regressions."""

from __future__ import annotations

import pytest

from ir import InstructionType as Kind
from isa import create_isa
from test.isa.manual_cases import BASE, Expectation, Image, check_encoding


TARGETS = ("ppc32", "ppc64", "ppc64le")


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("word", [
    0x7C000424, 0x7C000464, 0x7C0004A4, 0x7C0004E4,
    0x7CE52425,  # Reserved no-op with nonzero operand bits and bit 31.
    0x7C41003C, 0x7C42003C, 0x7C43003C,  # WAIT with WC=2 and PL=1–3.
])
def test_powerpc_movable_noops(target: str, word: int) -> None:
    isa = create_isa(target)
    raw = word.to_bytes(4, isa.byteorder)
    check_encoding(isa, hex(word), raw, Expectation(raw, Kind.NOP, "+", "=", "-", "-"))


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("legal,reserved", [
    (0x4E800820, 0x4E801020),
    (0x4E800420, 0x4E800C20),
    (0x4E800460, 0x4E800C60),
    (0x4E800420, 0x4E801420),
    (0x4E800460, 0x4E801460),
    (0x4E801C61, 0x4E801461),
])
def test_powerpc_reserved_branch_hint(target: str, legal: int, reserved: int) -> None:
    isa = create_isa(target)
    valid_image = Image(legal.to_bytes(4, isa.byteorder), BASE)
    assert isa.decode_flows(valid_image, BASE)
    assert isa.disassemble(valid_image, BASE)
    image = Image(reserved.to_bytes(4, isa.byteorder), BASE)
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError, match="reserved PowerPC indirect branch hint"):
            decode(image, BASE)
    assert list(isa.decode_range(image, BASE, BASE + 1)) == [None]
    assert list(isa.decode_control_flow_range(image, BASE, BASE + 1)) == []


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("plain,hinted", [
    (0x40820008, 0x40A20008),
    (0x41820008, 0x41A20008),
    (0x42000008, 0x42200008),
    (0x42400008, 0x42600008),
])
def test_powerpc_prediction_hints(target: str, plain: int, hinted: int) -> None:
    # Book I p.39 guarantees identical results for historical a/t/z bits.
    isa = create_isa(target)
    original = isa.disassemble(Image(plain.to_bytes(4, isa.byteorder), BASE), BASE)
    item = isa.disassemble(Image(hinted.to_bytes(4, isa.byteorder), BASE), BASE)
    assert item.depends_on == original.depends_on
    assert item.modifies == original.modifies
    assert item.flows_to == original.flows_to
    for instruction in (original, item):
        assert isa.can_encode(instruction, BASE + 32)
    moved = isa.relocate_instruction(item, BASE + 32)
    assert moved.flows_to[0] == item.flows_to[0]
    assert int.from_bytes(moved.original_data, isa.byteorder) & 0xFFFF0003 == hinted & 0xFFFF0003



@pytest.mark.parametrize("raw,source,legal,rejected,expected", [
    ("0612000038600000", 0x1000, 0xFF8, 0x1004, "0612000038600008"),
    ("4c608004", 0x80001234, 0x7FFF1234, 0x80011234, "4c608005"),
    ("04120000e4800000", 0x1000, 0x1004, None, "0413ffffe480fffc"),
])
def test_powerpc_32bit_result_and_address_width(raw, source, legal, rejected, expected) -> None:
    # Book I §§1.5 and 1.10.3. PADDI/ADDPCIS expose the entire value.
    # PLD uses only the low word for storage translation.
    isa = create_isa("ppc32")
    data = bytes.fromhex(raw)
    case = Expectation(data, Kind.PC_RELATIVE, "+", expected,
                       "memory,pc" if raw.endswith("e4800000") else "pc",
                       "r4" if raw.endswith("e4800000") else "r3", move=legal - source)
    check_encoding(isa, raw, data, case, origin=source, rejected=() if rejected is None else (rejected,))


@pytest.mark.parametrize("raw,reads,writes", [
    ("e8640000", "memory,r4", "r3"),  # LD
    ("7c8303f4", "r4", "r3"),        # POPCNTD
    ("78830000", "r4", "r3"),        # RLDICL
])
def test_powerpc_32bit_mode_doubleword_instructions(raw: str, reads: str, writes: str) -> None:
    isa = create_isa("ppc32")
    data = bytes.fromhex(raw)
    check_encoding(isa, raw, data, Expectation(data, Kind.ARITHMETIC, "+", "=", reads, writes))
    item = isa.disassemble(Image(data, BASE), BASE)
    assert all(state.size == 8 for state in item.depends_on + item.modifies if state.name.startswith("r"))


@pytest.mark.parametrize("target", TARGETS)
def test_powerpc_wait_keeps_real_wait_fixed(target: str) -> None:
    isa = create_isa(target)
    raw = (0x7C40003C).to_bytes(4, isa.byteorder)
    check_encoding(isa, "wait 2,0", raw,
                   Expectation(raw, Kind.ARITHMETIC, "+", "fixed", "reservation,system",
                               "reservation,system", reason="Book II p. 1029, retains the resume address"))


@pytest.mark.parametrize("target", TARGETS)
def test_powerpc_reserved_wait(target: str) -> None:
    isa = create_isa(target)
    image = Image((0x7C60003C).to_bytes(4, isa.byteorder), BASE)
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError, match="reserved PowerPC WAIT WC"):
            decode(image, BASE)
    assert list(isa.decode_range(image, BASE, BASE + 1)) == [None]
    assert list(isa.decode_control_flow_range(image, BASE, BASE + 1)) == []
