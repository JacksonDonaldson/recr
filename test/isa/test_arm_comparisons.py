"""A32 TST, TEQ, CMP and CMN discard the result (DDI 0406C.c A5.2 and A8.8)."""

from __future__ import annotations

from itertools import product
from pathlib import Path

import pytest

from ir import InstructionType
from isa import create_isa
from isa.cortex_m3.armv7a_alu import pc_copy_offset
from isa.cortex_m3.armv7a_compare import _sum_bounds
from test.isa.manual_cases import Image
from test.isa.test_arm_pc_alu import _alu_observer, _execute, _reject
from test.isa.test_arm_profiles import _assemble


@pytest.mark.parametrize("source", [
    "cmp pc,#0", "cmn pc,#4", "teq pc,#255", "tst pc,#255", "tst pc,#28",
    "teq pc,pc,ror #16", "cmp pc,pc,ror #16",
    "cmp pc,pc,lsr #1", "cmn pc,pc", "teq pc,pc,lsl #1", "tst pc,pc",
    "cmp pc,r1,lsr #32", "cmn pc,r1,asr #32", "cmpcc pc,pc,rrx",
    "cmp pc,r1,lsr #31", "cmn pc,r1,lsr #31", "teq pc,r1,lsr #31",
    "cmp pc,r1,lsl #16", "cmn pc,r1,lsl #16", "teq pc,r1,lsl #16", "tst pc,r1,lsl #16",
    "cmp pc,r1,asr #24", "cmn pc,r1,asr #24", "teq pc,r1,asr #24", "tst pc,r1,asr #31",
    "teqcs pc,r1,rrx",
])
def test_compare_copy(tmp_path: Path, source: str) -> None:
    """Unequal, nonzero results have the same NZCV for every permitted input."""
    start, site = 0x1000, 0x2004
    isa = create_isa("armv7a")
    raw = _assemble(tmp_path, isa.name, source)
    item = isa.disassemble(Image(raw, start), start)
    assert item.type is InstructionType.PC_RELATIVE
    assert {s.name for s in item.modifies} == {"xpsr"}
    assert {s.name for s in item.depends_on} == {"pc", "xpsr"} | ({"r1"} if "r1" in source else set())
    assert isa.can_encode(item, site) and isa.required_length(item, site) == 4
    assert isa.relocate_instruction(item, site) == isa.disassemble(Image(raw, site), site)
    for nzcv, reg in product(range(16), (0, 0x80000000)):
        assert _execute(start, raw, nzcv << 28, reg) == _execute(site, raw, nzcv << 28, reg)


@pytest.mark.parametrize("source,start,site,change", [
    ("cmp pc,#8", 0, 0x2004, 4),
    ("cmn pc,#8", 0xFFFFFFF0, 0xFFFEFFF0, 14),
    ("cmp pc,#0x40000000", 0x1000, 0xC0001000, 2),
    ("cmn pc,#0x40000000", 0x1000, 0xC0001000, 2),
    ("cmp pc,#0x40000000", 0x40001000, 0x80002004, 1),
    ("cmn pc,#0x40000000", 0x40001000, 0x80001000, 1),
    ("teq pc,#0", 0x1000, 0x80001000, 8),
    ("tst pc,#255", 0x1000, 0x10F8, 4),
    ("tst pc,pc,lsl #1", 0x1000, 0x80001000, 2),
    ("cmp pc,pc,lsr #1", 0x1000, 0xFFFFFFF8, 4),
])
def test_compare_changed_flags(tmp_path: Path, source: str, start: int, site: int, change: int) -> None:
    """Even a single changed flag makes an unchanged copy observable."""
    isa = create_isa("armv7a")
    raw = _assemble(tmp_path, isa.name, source)
    item = isa.disassemble(Image(raw, start), start)
    assert _execute(start, raw)[1] ^ _execute(site, raw)[1] == change << 28
    _reject(isa, item, site)


@pytest.mark.parametrize("op,reg", [("cmp", 0x2010), ("cmn", 0xFFFFDFF0), ("teq", 0x2010), ("tst", 8)])
def test_compare_variable(tmp_path: Path, op: str, reg: int) -> None:
    """One nonzero register value distinguishes two moves that agree at zero."""
    start, site = 0x1000, 0x2004
    isa = create_isa("armv7a")
    shift = "asr" if op == "cmn" else "lsr"
    raw = _assemble(tmp_path, isa.name, f"{op} pc,r1,{shift} #1")
    assert _execute(start, raw) == _execute(site, raw)
    assert _execute(start, raw, register=reg) != _execute(site, raw, register=reg)
    _reject(isa, isa.disassemble(Image(raw, start), start), site)


@pytest.mark.parametrize("source,reg", [
    ("cmp pc,r1,lsr #19", 0x1008 << 19),
    ("cmn pc,r1,asr #18", 0x100000000 - (0x1008 << 18)),
    ("teq pc,r1,lsl #3", 0x201), ("tst pc,r1,lsl #2", 1),
    ("teq pc,r1,ror #4", 0x10080), ("teqls pc,r1,rrx", 0x2010),
])
def test_compare_counterexample(tmp_path: Path, source: str, reg: int) -> None:
    """A shifted nonzero register can distinguish the old and new PCs."""
    start, site = 0x1000, 0x2004
    isa = create_isa("armv7a")
    raw = _assemble(tmp_path, isa.name, source)
    assert _execute(start, raw) == _execute(site, raw)
    assert _execute(start, raw, register=reg) != _execute(site, raw, register=reg)
    _reject(isa, isa.disassemble(Image(raw, start), start), site)


@pytest.mark.parametrize("opcode", [8, 9, 10, 11])
def test_compare_shift_domain(opcode: int) -> None:
    """Run every shifted operand for LSL/LSR/ASR retaining at most six input bits."""
    isa = create_isa("armv7a")
    pairs = [(0, 4), (0x1000, 0x2004), (0xFF8, 0xFFC), (0x7FFFFFF0, 0x7FFFFFF4),
             (0x7FFFFFF4, 0x7FFFFFF8), (0x80000000, 0x80000010),
             (0xFFFFFFEC, 0xFFFFFFF0), (0xFFFFFFF4, 0xFFFFFFF8)]
    for kind, count in product(range(3), range(26, 33)):
        if kind == 0 and count == 32:
            continue  # LSL has no shift by 32.
        field = (count % 32) << 7 | kind << 5
        word = 0xE01F0001 | opcode << 21 | field
        raw = word.to_bytes(4, "little")
        # ASR #32 still selects the sign bit. One witness per retained
        # value suffices since moving PC never changes the shifter carry.
        shift = min(count, 31) if kind == 2 else count
        regs = tuple(r if kind == 0 else r << shift for r in range(1 << (32 - shift)))
        observe = _alu_observer(pairs, registers=regs)
        for start, site in pairs:
            item = isa.disassemble(Image(raw, start), start)
            valid = observe(start, raw) == observe(site, raw)
            assert isa.can_encode(item, site) == valid, (hex(word), hex(start), hex(site))
            if valid:
                assert isa.relocate_instruction(item, site).original_data == raw


@pytest.mark.parametrize("opcode,minimum", [
    (8, (14, 30, 29)), (9, (4, 20, 19)), (10, (14, 20, 19)), (11, (14, 2, 19)),
])
def test_compare_shift_counts(opcode: int, minimum: tuple[int, ...]) -> None:
    """At PC=0x1008 and 0x200c, the table gives the first safe LSL, LSR and ASR counts.

    TST must hide bits 13, 12 and 2. TEQ must exclude equality to both PCs.
    CMP can distinguish a multiple of 8192 or the smaller PC. CMN can add
    -8192, -0x1008 or a positive value crossing the signed limit.
    ROR and unrestricted RRX can produce any 32-bit operand.
    """
    start, site = 0x1000, 0x2004
    isa = create_isa("armv7a")
    for kind, field in product(range(4), range(32)):
        amount = 32 if field == 0 and kind in (1, 2) else field
        expected = kind != 3 and amount >= minimum[kind]
        word = 0xE01F0001 | opcode << 21 | field << 7 | kind << 5
        raw = word.to_bytes(4, "little")
        item = isa.disassemble(Image(raw, start), start)
        assert isa.can_encode(item, site) == expected, hex(word)
        if expected:
            assert isa.relocate_instruction(item, site).original_data == raw
        delta = site - start
        assert pc_copy_offset([(word, start)], delta, delta, 4) == (delta if expected else None)


@pytest.mark.parametrize("cond,copy", [("cs", True), ("hi", True), ("cc", False), ("ls", False)])
def test_compare_variable_rrx(tmp_path: Path, cond: str, copy: bool) -> None:
    """TST has N=1 and Z=0 for any shifted operand whose top bit is set."""
    start, site = 0x80001000, 0x80002004
    isa = create_isa("armv7a")
    raw = _assemble(tmp_path, isa.name, f"tst{cond} pc,r1,rrx")
    item = isa.disassemble(Image(raw, start), start)
    assert isa.can_encode(item, site) == copy
    assert all(_execute(start, raw, nzcv << 28, 8) == _execute(site, raw, nzcv << 28, 8)
               for nzcv in range(16)) == copy


def test_compare_sign_fill(tmp_path: Path) -> None:
    """ASR #32 retains either no bits of PC or all of them, depending on R1[31]."""
    start, site = 0x1000, 0x80001000
    isa = create_isa("armv7a")
    raw = _assemble(tmp_path, isa.name, "tst pc,r1,asr #32")
    assert _execute(start, raw) == _execute(site, raw)
    assert _execute(start, raw, register=0x80000000) != _execute(site, raw, register=0x80000000)
    _reject(isa, isa.disassemble(Image(raw, start), start), site)


@pytest.mark.parametrize("source,start,site,reg", [
    ("cmp pc,r1,lsl #16", 0xFFF8, 0xFFFC, 1),
    ("tst pc,r1,asr #19", 0x1000, 0, 0x80000000),
])
def test_compare_zero_boundary(tmp_path: Path, source: str, start: int, site: int, reg: int) -> None:
    """Only Z differs for the selected multiple or the replicated sign bits."""
    isa = create_isa("armv7a")
    raw = _assemble(tmp_path, isa.name, source)
    assert _execute(start, raw, register=reg)[1] ^ _execute(site, raw, register=reg)[1] == 1 << 30
    for first, last in ((start, site), (site, start)):
        _reject(isa, isa.disassemble(Image(raw, first), first), last)


def test_compare_negative_group(tmp_path: Path) -> None:
    """CMN with the negative ASR #32 result crosses only V at the sign boundary."""
    raw = _assemble(tmp_path, "armv7a", "cmn pc,r1,asr #32")
    before, after = 0x7FFFFFF4, 0x7FFFFFF8
    old = _execute(before, raw, register=0x80000000)[1]
    new = _execute(after, raw, register=0x80000000)[1]
    assert old ^ new == 1 << 28
    # Test this group alone. R1 >= 0 gives a different witness (N).
    assert _sum_bounds(before + 8, False, 0xFFFFFFFF, 0)[1] == 0x7FFFFFFF
    assert _sum_bounds(after + 8, False, 0xFFFFFFFF, 0)[0] == 0x80000000


@pytest.mark.parametrize("cond,copy", [("cc", True), ("cs", False), ("ls", False), ("", False)])
@pytest.mark.parametrize("start,site", [(0x1000, 0x80001000), (0x1010, 0x80001030)])
def test_compare_rrx_carry(tmp_path: Path, cond: str, copy: bool, start: int, site: int) -> None:
    """Only C=1 changes N. With C=0 the second pair discards 8 and 24 respectively."""
    isa = create_isa("armv7a")
    raw = _assemble(tmp_path, isa.name, f"tst{cond} pc,pc,rrx")
    item = isa.disassemble(Image(raw, start), start)
    equal = [_execute(start, raw, nzcv << 28) == _execute(site, raw, nzcv << 28) for nzcv in range(16)]
    assert all(equal) == copy
    offset = site - start
    assert pc_copy_offset([(int.from_bytes(raw, "little"), start)], offset, offset, 4) == (offset if copy else None)
    if copy:
        assert isa.can_encode(item, site)
        assert isa.relocate_instruction(item, site) == isa.disassemble(Image(raw, site), site)
    else:
        _reject(isa, item, site)


@pytest.mark.parametrize("opcode", [8, 9, 10, 11])
def test_compare_search(opcode: int) -> None:
    """Check forward and reverse search against execution at every word, including wrap."""
    pairs = [(pc, (pc + off) & 0xFFFFFFFF)
             for pc in (0x1000, 0x7FFFFFEC, 0xFFFFFFE8) for off in range(4, 36, 4)]
    observe = _alu_observer(pairs)
    prefix = 0xE01F0000 | opcode << 21
    words = [prefix | shift << 5 | 15 for shift in (0, 1, 2, 3, 4, 5, 6, 7, 67, 124)]
    words.extend(prefix | 0x02000000 | imm for imm in (0, 4, 8, 12, 28, 255, 0x102, 0x401))
    for word, start in product(words, (0x1000, 0x7FFFFFEC, 0xFFFFFFE8)):
        raw = word.to_bytes(4, "little")
        old = observe(start, raw)
        offsets = [off for off in range(4, 36, 4) if observe((start + off) & 0xFFFFFFFF, raw) == old]
        for first, last in ((4, 32), (32, 4)):
            expected = offsets[0 if first < last else -1] if offsets else None
            assert pc_copy_offset([(word, start)], first, last, 4) == expected, (hex(word), hex(start))


def test_compare_subtract_interval() -> None:
    """CMP PC, PC, LSL #1 gives -PC. The largest shifted value gives the lowest difference."""
    word = 0xE15F008F
    raw = word.to_bytes(4, "little")
    for site in (0, 4, 8, 0x1000):
        assert _execute(site, raw) == (0xBEEF, 0x80000000)
    for first, last in ((0, 8), (8, 0)):
        assert pc_copy_offset([(word, 0x1000)], first - 0x1000, last - 0x1000, 4) == first - 0x1000
