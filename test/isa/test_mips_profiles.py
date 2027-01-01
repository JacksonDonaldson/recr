"""Revision, FPU mode, ordered moves and data access boundaries on classic MIPS."""

from __future__ import annotations

from pathlib import Path

from elftools.elf.elffile import ELFFile
import pytest

from ir import Address, InstructionType as Kind
from isa import create_isa
from isa.isa import DecodedFlow
from isa.mips import MIPS32ISA
from test.isa.test_mips import BASE, Image, _check_encoding, isa
from test.mips_toolchain import build


def _words(isa: MIPS32ISA, *words: int) -> bytes:
    return b"".join(w.to_bytes(4, isa.byteorder) for w in words)


def test_release_slot(isa: MIPS32ISA) -> None:
    old = create_isa(isa.name, march=f"mips{isa.bits}")
    slot = Image(_words(isa, 0x03e00008, 0x140))
    _check_encoding(old, slot, DecodedFlow(BASE, 8, Kind.RET, ()), {"ra"}, {"pc"}, "jr ra / sll zero,zero,5")
    with pytest.raises(ValueError, match="slot"):
        isa.disassemble(slot, BASE)
    for word in (0x7c821040, 0x41626000, 0x44621000, 0x049f0028):
        for decode in (old.disassemble, old.decode_flows):
            for data in (_words(isa, word), _words(isa, 0x54000003, word)):
                with pytest.raises(ValueError, match="Release 1"):
                    decode(Image(data), BASE)


@pytest.mark.parametrize("word,reads,writes", [
    (0x44621800, {"f3"}, {"v0"}), (0x44e21800, {"v0", "f3"}, {"f3"}),
])
def test_odd_high_half(isa: MIPS32ISA, word: int, reads: set[str], writes: set[str]) -> None:
    image = Image(_words(isa, word))
    flow = DecodedFlow(BASE, 4, Kind.ARITHMETIC, (Address.absolute(BASE + 4),))
    _check_encoding(isa, image, flow, reads, writes, hex(word))
    if isa.bits == 32:
        paired = create_isa(isa.name, fr=0)
        for decode in (paired.decode_flows, paired.disassemble):
            with pytest.raises(ValueError, match="odd"):
                decode(image, BASE)
        _check_encoding(create_isa(isa.name, fr=1), image, flow, reads, writes, hex(word))


@pytest.mark.parametrize("word,reads,writes,fixed", [
    (0xf, {"memory"}, {"memory"}, False),
    (0x44c2f800, {"v0"}, {"fcsr"}, True),
    (0x44c0f800, set(), {"fcsr"}, False),
    (0x44c2c800, {"v0", "fcsr"}, {"fcsr"}, True),  # FCCR retains Cause.E
    (0x44c0e000, {"fcsr"}, {"fcsr"}, True),  # FENR clears Enables but retains Cause.E
    (0x44c0d000, {"fcsr"}, {"fcsr"}, False),  # FEXR clears all causes
])
def test_ordered_slot(isa: MIPS32ISA, word: int, reads: set[str], writes: set[str], fixed: bool) -> None:
    flow = DecodedFlow(BASE, 8, Kind.BRANCH, (Address.absolute(BASE + 16), Address.absolute(BASE + 8)))
    for branch in (0x10850003, 0x54840003):
        annul = branch == 0x54840003
        item = _check_encoding(isa, Image(_words(isa, branch, word)), flow,
                               {"pc", "a0"} if annul else {"pc", "a0", "a1"} | reads,
                               {"pc"} if annul else {"pc"} | writes, hex(word),
                               reason="FP exception" if fixed and not annul else "",
                               destination=BASE + 4, relocated=_words(isa, branch - 1, word))
        assert not isa.is_outlinable(item) and not isa.can_reorder_across(item)


def test_access_boundaries(isa: MIPS32ISA) -> None:
    first, second = BASE + 32, BASE + 36
    targets = {first - 4, first, second, second + 4}

    def check(words: tuple[int, ...], expected: set[int]) -> None:
        image = Image(_words(isa, 0x3c040040, *words))  # lui a0,64
        pc = BASE + len(image.data) - 4
        hits: set[tuple[int, int]] = set()
        result = list(isa.iter_address_references(image, BASE, pc + 4, targets, memory_references=hits))
        assert hits == {(pc, addr) for addr in expected}, words
        assert result == sorted(hits), words

    for op in (32, 36, 40):  # LB, LBU, SB
        for offset in range(8):
            check((op << 26 | 0x820020 | offset,), {first if offset < 4 else second})
    check((0x10850002, 0x90800021), {first})  # LBU zero in a slot
    check((0x84820022,), {first})  # LH
    check((0x8c820020,), {first})  # LW
    for op in (53, 54, 61, 62):  # LDC1, LDC2, SDC1, SDC2
        check((op << 26 | 0x820020,), {first, second})
    for fn in (1, 5, 9, 13):  # indexed and unaligned double transfers
        check((0x24050020 | (7 if fn in (5, 13) else 0), 0x4c850000 | fn), {first, second})
    if isa.bits == 64:
        for op in (26, 27, 44, 45):  # LDL, LDR, SDL, SDR
            for offset in range(8):
                increasing = (op in (26, 44)) == (isa.byteorder == "big")
                expected = {first, second}
                if increasing and offset >= 4:
                    expected = {second}
                if not increasing and offset < 4:
                    expected = {first}
                check((op << 26 | 0x820020 | offset,), expected)
    image = Image(_words(isa, 0x3c040040, 0x90820021))
    assert list(isa.iter_data_references(image, BASE, BASE + 8, {first + 1})) == [(BASE + 4, first + 1, True)]
    image = Image(_words(isa, 0x9002ffff))  # LBU v0,-1(zero)
    assert list(isa.iter_data_references(image, BASE, BASE + 4, {isa.mask - 3})) == [(BASE, isa.mask - 3, True)]
    image = Image(_words(isa, 0x3c040040, 0x24820020))
    assert list(isa.iter_data_references(image, BASE, BASE + 8, targets)) == [(BASE + 4, first, False)]


def test_ordered_barriers(isa: MIPS32ISA) -> None:
    flow = DecodedFlow(BASE, 4, Kind.ARITHMETIC, (Address.absolute(BASE + 4),))
    for stype in range(32):
        word = stype << 6 | 15
        reason = "" if stype in (0, 4, 16, 17, 18, 19) else "Vendor or reserved barrier"
        item = _check_encoding(isa, Image(_words(isa, word)), flow, {"memory"}, {"memory"},
                               f"sync {stype}", reason=reason)
        assert isa.has_barrier(item)
        assert not isa.can_reorder_across(item) and not isa.is_outlinable(item)
    for word in (0x40, 0xc0, 15):
        for branch in (0x54840003, 0x54850003):
            item = isa.disassemble(Image(_words(isa, branch, word)), BASE)
            assert isa.has_barrier(item) == (branch == 0x54850003)
    for word in (0x03e00408, 0x03200409):
        item = isa.disassemble(Image(_words(isa, word, 0)), BASE)
        assert isa.has_barrier(item) and isa.can_encode(item, BASE + 4)


@pytest.mark.parametrize("word,reads,writes,fixed", [
    (0x41401000, {"cp0"}, {"v0"}, False),  # rdpgpr v0,zero
    (0x41440000, {"cp0", "a0"}, set(), False),  # rdpgpr zero,a0
    (0x41441000, {"cp0", "a0"}, {"v0"}, True),
    (0x41c40000, {"cp0", "a0"}, {"cp0"}, False),  # wrpgpr zero,a0
    (0x41c01000, {"cp0", "v0"}, {"cp0", "v0"}, True),
])
def test_shadow_operands(isa: MIPS32ISA, word: int, reads: set[str], writes: set[str], fixed: bool) -> None:
    flow = DecodedFlow(BASE, 4, Kind.ARITHMETIC, (Address.absolute(BASE + 4),))
    item = _check_encoding(isa, Image(_words(isa, word)), flow, reads, writes, hex(word),
                           reason="Previous bank depends on SRSCtl.PSS" if fixed else "")
    assert not isa.can_reorder_across(item) and not isa.is_outlinable(item)


def test_invalid_profile(isa: MIPS32ISA) -> None:
    base = f"mips{isa.bits}"
    with pytest.raises(ValueError, match="architecture"):
        create_isa(isa.name, march=base + "r6")
    with pytest.raises(ValueError, match="FR"):
        create_isa(isa.name, march=base, fr=1 if isa.bits == 32 else 0)


def test_fr_one_assembly(isa: MIPS32ISA, tmp_path: Path) -> None:
    source = "mfhc1 $2,$f3\nmthc1 $2,$f3\nadd.d $f7,$f3,$f5\n"
    obj = build(tmp_path, isa.name, source, "odd.o", "-c", "-mfp64", "-modd-spreg")
    with obj.open("rb") as stream:
        data = ELFFile(stream).get_section_by_name(".text").data()
    assert data[:12] == _words(isa, 0x44621800, 0x44e21800, 0x462519c0)
    flow = DecodedFlow(BASE, 4, Kind.ARITHMETIC, (Address.absolute(BASE + 4),))
    for profile in (isa, create_isa(isa.name, fr=1)):
        for word, reads, writes in (
            (0x46261880, {"f3", "f6"}, {"f2"}),  # ADD.D f2,f3,f6
            (0x462620c0, {"f4", "f6"}, {"f3"}),  # ADD.D f3,f4,f6
            (0x4c8620e1, {"f4", "f6"}, {"f3"}),  # MADD.D f3,f4,f4,f6
        ):
            _check_encoding(profile, Image(_words(isa, word)), flow, reads | {"fcsr"}, writes | {"fcsr"}, hex(word))
        _check_encoding(profile, Image(data[8:12]), flow, {"f3", "f5", "fcsr"}, {"f7", "fcsr"}, "add.d")
