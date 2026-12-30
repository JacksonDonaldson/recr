"""Power ISA v3.1C forms whose effects depend on the register numbers."""

from __future__ import annotations

import pytest

from ir import InstructionType as Kind, StateSpace, StateSpaceKind
from isa import create_isa
from test.isa.manual_cases import BASE, Expectation, Image, check_encoding
from test.isa.powerpc_manual import expectation, target_bytes


TARGETS = ("ppc32", "ppc64", "ppc64le")


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("single", [False, True], ids=["mtcrf", "mtocrf"])
def test_power_cr_masks(target: str, single: bool) -> None:
    """Book I p. 129, XFX-form. A mask bit selects exactly four CR bits."""
    isa = create_isa(target)
    for mask in range(256):
        word = 31 << 26 | 4 << 21 | single << 20 | mask << 12 | 144 << 1
        raw = target_bytes(f"{word:08x}", target)
        if single and mask.bit_count() != 1:
            # An undefined CR result is outside the supported operand set.
            for decode in (isa.disassemble, isa.decode_flows):
                with pytest.raises(ValueError):
                    decode(Image(raw, BASE), BASE)
            continue
        assembly = f"{'mtocrf' if single else 'mtcrf'} {mask},4"
        fields = {i for i in range(8) if mask & (128 >> i)}
        reads = "-" if not fields else "r4" if len(fields) == 8 else "cr,r4"
        expected = Expectation(raw, Kind.ARITHMETIC, "+", "=", reads, "cr" if fields else "-", move=8)
        assert expectation(assembly, f"{word:08x}", target) == expected
        check_encoding(isa, assembly, raw, expected)
        item = isa.disassemble(Image(raw, BASE), BASE)
        assert isa.is_call_outlinable(item) == isa.can_reorder_across(item) == (mask == 0)


@pytest.mark.parametrize("target", TARGETS)
def test_system_call_levels(target: str) -> None:
    # Book I §2.6 and III §4.3.1. SC has three legal LEV values, while
    # SCV selects one of 128 services. SC 20 is reserved, SCV 20 is valid.
    isa = create_isa(target)
    for level in reversed(range(128)):
        for mnemonic, base in (("sc", 0x44000002), ("scv", 0x44000001)):
            word = base | level << 5
            raw = target_bytes(f"{word:08x}", target)
            label = f"{mnemonic} {level}"
            if mnemonic == "sc" and level > 2:
                image = Image(raw, BASE)
                with pytest.raises(ValueError, match="reserved PowerPC SC level"):
                    isa.disassemble(image, BASE)
                with pytest.raises(ValueError, match="reserved PowerPC SC level"):
                    isa.decode_flows(image, BASE)
                assert list(isa.decode_range(image, BASE, BASE + 1)) == [None]
            else:
                check_encoding(isa, label, raw, expectation(label, f"{word:08x}", target))


@pytest.mark.parametrize("target", TARGETS)
def test_trap_options(target: str) -> None:
    # Book I pp. 94–95. Compare equal and distinct registers, then
    # immediates at both unsigned endpoints and strictly between them.
    isa = create_isa(target)
    for name, base in (("tw", 0x7C000008), ("td", 0x7C000088), ("twi", 0x0C000000), ("tdi", 0x08000000)):
        if target == "ppc32" and name.startswith("td"):
            continue
        immediate = name.endswith("i")
        for rhs in ((-1, 0, 1) if immediate else (3, 4)):
            for to in range(32):
                label = f"{name} {to},3,{rhs}"
                word = base | to << 21 | 3 << 16 | (rhs & 65535 if immediate else rhs << 11)
                raw = target_bytes(f"{word:08x}", target)
                check_encoding(isa, label, raw, expectation(label, f"{word:08x}", target))


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("register", range(32))
def test_or_shared_resources(target: str, register: int) -> None:
    # Book II §3.2 and III Fig. 5.12 specify priorities for 31,1,6,2,5,3,7.
    # The II §3.2 note warns about other encodings. II §4.3.3 assigns
    # the MISO hint to 26.
    isa = create_isa(target)
    for rc in (0, 1):
        # Book I p. 99, OR X-form, with RS=RA=RB.
        word = 0x7C000378 | register << 21 | register << 16 | register << 11 | rc
        raw = target_bytes(f"{word:08x}", target)
        label = f"{'or.' if rc else 'or'} {register},{register},{register}"
        check_encoding(isa, label, raw, expectation(label, f"{word:08x}", target))
        item = isa.disassemble(Image(raw, BASE), BASE)
        assert not isa.is_call_outlinable(item) and not isa.can_reorder_across(item)
        priority = StateSpace(StateSpaceKind.REGISTER, "ppr", 8)
        changes = not rc and register != 26
        assert (priority in item.modifies) == changes
        # Book III §5.4.3. Only high, very high and unassigned levels
        # can retain the incoming priority. Medium high has a fallback.
        retains = register in {3, 7} or register not in {31, 1, 6, 2, 5, 3, 7}
        assert (priority in item.depends_on) == (changes and retains)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("spr", [896, 898])
def test_priority_register_views(target: str, spr: int) -> None:
    # Book II Fig. 3.1 and Book III Table 5.1. PPR32 exposes PPR[0:31].
    # MFSPR and the phased-out MFTB read without changing execution state.
    isa = create_isa(target)
    for name, opcode in (("mfspr", 0x7C8002A6), ("mftb", 0x7C8002E6), ("mtspr", 0x7C8003A6)):
        word = opcode | (spr % 32) << 16 | (spr // 32) << 11
        raw = target_bytes(f"{word:08x}", target)
        write = name == "mtspr"
        label = f"mtspr {spr},4" if write else f"{name} 4,{spr}"
        check_encoding(isa, label, raw, expectation(label, f"{word:08x}", target))
        item = isa.disassemble(Image(raw, BASE), BASE)
        assert not isa.is_outlinable(item) and not isa.can_reorder_across(item)
        state = item.modifies if write else item.depends_on
        assert state == [StateSpace(StateSpaceKind.REGISTER, "ppr", 8)]
        if write:
            assert {s.name for s in item.depends_on} == {"r4", "ppr"}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("word,assembly", [
    (0x63FF0000, "ori 31,31,0"),  # Book III §9.2.1, EXSER
    (0x7C000038, "and 0,0,0"),  # Book III §11.3, PMU probes
    (0x7C210838, "and 1,1,1"),
])
def test_special_logical_ordering(target: str, word: int, assembly: str) -> None:
    isa = create_isa(target)
    raw = target_bytes(f"{word:08x}", target)
    check_encoding(isa, assembly, raw, expectation(assembly, f"{word:08x}", target))
    item = isa.disassemble(Image(raw, BASE), BASE)
    assert item.context_dependent and not isa.is_outlinable(item) and not isa.can_reorder_across(item)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("word,reads,writes", [
    (0x7CC63338, "r6", "r6"),  # ORC r6,r6,r6
    (0x7CC53378, "r6", "r5"),  # OR r5,r6,r6
    (0x7CC62B78, "r5,r6", "r6"),  # OR r6,r6,r5
    (0x7CA63378, "r5,r6", "r6"),  # OR r6,r5,r6
    (0x63FF0001, "r31", "r31"),  # ORI r31,r31,1
    (0x7C000338, "r0", "r0"),  # ORC r0,r0,r0
    (0x7C842038, "r4", "r4"),  # AND r4,r4,r4
    (0x7C000039, "cr,r0,xer", "cr,r0"),  # AND. r0,r0,r0
])
def test_ordinary_logical_operands(target: str, word: int, reads: str, writes: str) -> None:
    # Book I pp. 98–100. Vary one field of the special forms.
    isa = create_isa(target)
    raw = target_bytes(f"{word:08x}", target)
    check_encoding(isa, hex(word), raw, Expectation(raw, Kind.ARITHMETIC, "+", "=", reads, writes))
    item = isa.disassemble(Image(raw, BASE), BASE)
    assert isa.is_call_outlinable(item) == isa.can_reorder_across(item) == ("cr" not in writes)


@pytest.mark.parametrize("word", [
    0xFC80465C, 0xFC80465E, 0xFC80475C, 0xFC80475E,
    0xFC80469C, 0xEC80469C, 0xFC80479C, 0xEC80479C,
])
def test_ppc32_doubleword_fp_conversions(word: int) -> None:
    # Book I §1.5 and pp. 171–172, 175–176. Both operands are FPRs.
    isa = create_isa("ppc32")
    for rc in (0, 1):
        raw = (word | rc).to_bytes(4, "big")
        expected = Expectation(raw, Kind.ARITHMETIC, "+", "=", "cr,f8,fpscr" if rc else "f8,fpscr",
                               "cr,f4,fpscr" if rc else "f4,fpscr")
        check_encoding(isa, hex(word | rc), raw, expected)
        assert not isa.is_outlinable(isa.disassemble(Image(raw, BASE), BASE))
    # FRA is reserved for every member of this group.
    bad = Image((word | 0x10000).to_bytes(4, "big"), BASE)
    with pytest.raises(ValueError):
        isa.disassemble(bad, BASE)
    with pytest.raises(ValueError):
        isa.decode_flows(bad, BASE)
