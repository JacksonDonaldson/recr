"""Check the MIPS32 and MIPS64 Volume II instruction indexes on every target."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import os
from pathlib import Path
import subprocess

from elftools.elf.elffile import ELFFile
import pytest

from ir import Address, InstructionType as Kind
from isa import create_isa
from isa.isa import DecodedFlow
from isa.mips import MIPS32ISA
from test.isa.mips_cases import (
    EXTENDED, FIXED_REASON, LINK, LONG, MANUAL, TRAP, ManualForm, available, call_state, gprs, manual_effects,
)
from test.isa.test_mips import BASE, Image, _check_encoding, _refuse, isa
from test.mips_toolchain import assemble


# Vol II, section 3.2. All these rows branch to .+16. The displacement is
# measured in words from the delay slot and is independent of the ABI.
_BRANCHES = set("b bc1f bc1fl bc1t bc1tl bc2f bc2fl bc2t bc2tl beq beql bgez bgezl bgtz bgtzl "
                "blez blezl bltz bltzl bne bnel".split())
_BRANCH_LINKS = {"bal", "bgezal", "bgezall", "bltzal", "bltzall"}
_SELECTORS = [
    ("rdhwr", (0, 1, 2, 3, 29, 30, 31)),
    ("cfc1", (0, 25, 26, 28, 31)),
    ("ctc1", (25, 26, 28, 31)),
]


def test_manual_inventory() -> None:
    # Each section 3.2 entry starts on a separate page. Formats and
    # comparison predicates share the page of the parent instruction.
    for pages, entries, forms in (
        ([row.page32 for row in MANUAL], 200, 293),
        ([row.page64 for row in MANUAL], 246, 339),
    ):
        assert len(set(pages) - {"-"}) == entries
        assert len(pages) - pages.count("-") == forms
    assert Counter(row.abi for row in MANUAL) == {"both": 293, "n64": 47}
    assert len({row.mnemonic for row in MANUAL}) == len({row.word for row in MANUAL}) == 340
    assert all(row.supported(32) == (row.page32 != "-") for row in MANUAL)
    assert {row.mnemonic for row in MANUAL if row.page64 == "-"} == {"pause"}
    assert {row.mnemonic for row in MANUAL if row.assembly.endswith(".+16")} == _BRANCHES | _BRANCH_LINKS
    assert FIXED_REASON.keys() <= {row.mnemonic for row in MANUAL}
    for bits, unchanged, fixed in ((32, 220, 52), (64, 262, 57)):
        names = {row.mnemonic for row in MANUAL if row.supported(bits)}
        assert len(names & FIXED_REASON.keys()) == fixed
        assert len(names & _BRANCHES) == 21
        assert len(names - _BRANCHES - FIXED_REASON.keys()) == unchanged
    conditions = "f un eq ueq olt ult ole ule sf ngle seq ngl lt nge le ngt".split()
    assert {row.mnemonic for row in MANUAL if row.mnemonic.startswith("c.")} == {
        f"c.{cond}.{fmt}" for cond in conditions for fmt in ("s", "d", "ps")
    }


def test_manual_assembly(isa: MIPS32ISA, tmp_path: Path) -> None:
    rows = [row for row in MANUAL if row.supported(isa.bits)]
    forms = {row.mnemonic: row for row in rows}
    for op, selectors in _SELECTORS:
        for selector in selectors:
            row = forms[op]
            rows.append(replace(row, assembly=f"{op} $2,${selector}",
                                word=(row.word & ~(31 << 11)) | (selector << 11)))
    rows.append(replace(forms["tne"], assembly="tne $4,$4", word=0x00840036))
    if assembler := os.environ.get("MIPS_AS"):
        # GNU as accepts the entire manual, including the optional FR=1 forms.
        for row in MANUAL:
            if row.mnemonic.startswith("bc2"):
                for delta, encoded in ((-131068, 0x8000), (131072, 0x7fff)):
                    rows.append(replace(row, assembly=f"{row.mnemonic} .{delta:+d}",
                                        word=(row.word & 0xffff0000) | encoded))
        source, obj = tmp_path / "manual.s", tmp_path / "manual.o"
        source.write_text(".text\n.set noreorder\n.set noat\n" +
                          "".join(f"{row.assembly}\nnop\n" for row in rows))
        subprocess.run([assembler, f"-{isa.bits}", f"-mips{isa.bits}r2", "-mfp64",
                        "-EB" if isa.byteorder == "big" else "-EL", "-o", obj, source], check=True)
        with obj.open("rb") as stream:
            data = ELFFile(stream).get_section_by_name(".text").data()
        assert data[8*len(rows):] in (b"", bytes(8))  # GNU section alignment
    else:
        # LLVM lacks several PS, CP2 and shadow-set mnemonics. Every raw
        # word still goes through the decoder and effect tests below.
        rows = [row for row in rows if row.mnemonic not in EXTENDED or
                isa.bits == 64 and row.mnemonic in LONG]
        source = "\n".join(f"{row.assembly}\nnop" for row in rows)
        data = assemble(tmp_path, isa.name, source)
        assert len(data) == 8 * len(rows)
    for i, row in enumerate(rows):
        assert data[8*i:8*i+8] == row.word.to_bytes(4, isa.byteorder) + bytes(4), row


def _expected_flow(row: ManualForm, address: int = BASE) -> DecodedFlow:
    op = row.mnemonic
    after = Address.absolute(address + 4)
    resume = Address.absolute(address + 8)
    if op in ("eret", "deret"):
        return DecodedFlow(address, 4, Kind.RET, ())
    if op in ("jr", "jr.hb"):
        return DecodedFlow(address, 8, Kind.RET, ())
    if op in ("jalr", "jalr.hb", "syscall", "break", "sdbbp"):
        length = 8 if op.startswith("jalr") else 4
        return DecodedFlow(address, length, Kind.CALL_INDIRECT,
                           (Address.unknown_nonlocal(), resume if length == 8 else after))
    if op in ("j", "jal") or op in _BRANCHES | _BRANCH_LINKS:
        target = Address.absolute(0x401234 if op in ("j", "jal") else address + 16)
        call = op == "jal" or op in _BRANCH_LINKS
        targets = (target,) if op in ("j", "b") else (target, resume)
        return DecodedFlow(address, 8, Kind.CALL if call else Kind.BRANCH, targets)
    return DecodedFlow(address, 4, Kind.NOP if op == "nop" else Kind.ARITHMETIC, (after,))


@pytest.mark.parametrize("row", MANUAL, ids=lambda row: row.mnemonic)
def test_manual_form(isa: MIPS32ISA, row: ManualForm) -> None:
    _check_form(isa, row, 2, None)


def _check_form(isa: MIPS32ISA, row: ManualForm, release: int, fr: int | None) -> None:
    # Always provide a valid slot so truncation cannot hide a decoder gap.
    image = Image(row.word.to_bytes(4, isa.byteorder) + bytes(4))
    if not available(row, isa.bits, release, fr):
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError, match=f"{row.word:#010x}"):
                decode(image, BASE)
        assert list(isa.decode_range(image, BASE, BASE + 1)) == [None]
        return

    op = row.mnemonic
    flow = _expected_flow(row)
    reads, writes = manual_effects(row, isa.bits == 64)
    reason = FIXED_REASON.get(op, "")
    if release == 1 and op == "pause":
        op, reads, writes, reason = "sll", set(), set(), ""
    if fr == 1 and isa.bits == 32 and "$f" in row.assembly:
        # All indexed examples use even FPR operands. FR=1 removes the
        # implicit halves without changing the O32 GPR or call convention.
        halves = {f"f{i}" for i in range(1, 32, 2)}
        reads, writes = reads - halves, writes - halves
    if op in _BRANCHES:
        # Check the original idiom's +4 move and both signed limits. Each
        # expected word preserves the upper halfword, including the FCC.
        for offset in (2, -32768, 32767):
            pc = BASE + 16 - 4 - 4 * offset
            word = (row.word & 0xffff0000) | (offset & 0xffff)
            raw = word.to_bytes(4, isa.byteorder) + bytes(4)
            item = _check_encoding(isa, image, flow, reads, writes, row.assembly,
                                   destination=pc, relocated=raw)
            if offset != 2:
                beyond = pc + (4 if offset < 0 else -4)
                _refuse(isa, item, beyond, "The offset exceeds the signed 16-bit word displacement.")
    else:
        item = _check_encoding(isa, image, flow, reads, writes, row.assembly, reason=reason)
    if op in EXTENDED or reason:
        assert not isa.is_outlinable(item) and not isa.can_reorder_across(item)
    if op in _BRANCH_LINKS:
        assert isa.call_may_be_skipped(item) == (op != "bal")

    slot = Image((0x03e00008).to_bytes(4, isa.byteorder) + image.data[:4])
    # WAIT, PAUSE, exception returns and other branches forbid a delay slot.
    if flow.length == 8 or flow.type is Kind.RET or op in ("wait", "pause"):
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError, match="delay slot"):
                decode(slot, BASE)
    else:
        handlers = (Address.unknown_nonlocal(),) if op in ("syscall", "break", "sdbbp") else ()
        _check_encoding(isa, slot, DecodedFlow(BASE, 8, Kind.RET, handlers), reads | {"ra"}, writes | {"pc"},
                        row.assembly + " in jr $ra slot", reason=reason)


@pytest.mark.parametrize("op,word,reads,writes", [
    ("cache", 0xbc840010, "a0 memory", "cp0"), ("cache", 0xbc880010, "a0 memory cp0", "memory"),
    ("cache", 0xbc8f0010, "a0 memory cp0", "memory cp0"),
    ("ei", 0x41606020, "cp0", "cp0"), ("wait", 0x43ffffe0, "cp0", "cp0"),
    ("mfc2", 0x4802ffff, "cp2", "v0"), ("mtc2", 0x4882ffff, "cp2 v0", "cp2"),
    ("cop2", 0x4bffffff, "cp2 memory", "cp2 memory"),
    ("add.ps", 0x46df18c0, "f31 f3 fcsr", "f3 fcsr"),  # destination overlap
    ("movt.ps", 0x46d91851, "f3 f1 fcsr", "f1"),  # FCC6
    ("c.eq.ps", 0x46df1e32, "f3 f31 fcsr", "fcsr"),  # FCC6
    ("cvt.l.d", 0x46201fe5, "f3 fcsr", "f31 fcsr"), ("cvt.d.l", 0x46a01fe1, "f3 fcsr", "f31 fcsr"),
    ("luxc1", 0x4c8507c5, "a0 a1 memory", "f31"), ("suxc1", 0x4c85f80d, "a0 a1 f31", "memory"),
])
def test_extended_operands(isa: MIPS32ISA, op: str, word: int, reads: str, writes: str) -> None:
    flow = DecodedFlow(BASE, 4, Kind.ARITHMETIC, (Address.absolute(BASE + 4),))
    _check_encoding(isa, Image(word.to_bytes(4, isa.byteorder)), flow, set(reads.split()),
                    set(writes.split()), f"{op} {word:#x}", reason=FIXED_REASON.get(op, ""))


@pytest.mark.parametrize("cc", range(8))
def test_bc2_likely_slot(isa: MIPS32ISA, cc: int) -> None:
    # Annulled writes must preserve the previous value along the untaken path.
    for variant in range(4):
        word = 0x49000003 | cc << 18 | variant << 16
        data = b"".join(w.to_bytes(4, isa.byteorder) for w in (
            0x3c040040, word, 0x3c040041, 0x24850020,
        ))
        image = Image(data)
        flow = DecodedFlow(BASE + 4, 8, Kind.BRANCH, (Address.absolute(BASE + 20), Address.absolute(BASE + 12)))
        relocated = (word - 1).to_bytes(4, isa.byteorder) + data[8:12]
        _check_encoding(isa, image, flow, {"cp2", "pc"}, {"pc", "a0"}, hex(word),
                        destination=BASE + 8, relocated=relocated)
        refs = list(isa.iter_address_references(image, BASE, BASE + 16, {BASE + 32, BASE + 65568}))
        assert refs == ([(BASE + 12, BASE + 32)] if variant & 2 else []) + [(BASE + 12, BASE + 65568)]


@pytest.mark.parametrize("op,selectors", _SELECTORS)
def test_control_selectors(isa: MIPS32ISA, op: str, selectors: tuple[int, ...]) -> None:
    """Vol II pp 99, 104, 207–208 (O32) and 104, 110–111, 288–289 (N64)."""
    flow = DecodedFlow(BASE, 4, Kind.ARITHMETIC, (Address.absolute(BASE + 4),))
    for selector in selectors:
        for rt, name in enumerate(gprs(isa.bits == 64)):
            reg = {name} - {"zero"}
            reason = ""
            if op == "rdhwr":
                base = 0x7c00003b
                reads, writes = ({"userlocal"} if selector == 29 else {"cp0"}), reg
                if selector in (30, 31):
                    reason = "Implementation-defined hardware registers have no specified move semantics."
            elif op == "cfc1":
                base = 0x44400000
                reads, writes = ({"fir"} if selector == 0 else {"fcsr"}), reg
            else:
                base = 0x44c00000
                # FCCR, FEXR and FENR leave the other FCSR fields intact.
                reads = reg if selector == 31 else reg | {"fcsr"}
                writes = {"fcsr"}
                if rt or selector in (25, 28):  # Cause.E has no enable bit.
                    reason = FIXED_REASON["ctc1"]
            word = base | (rt << 16) | (selector << 11)
            image = Image(word.to_bytes(4, isa.byteorder))
            item = _check_encoding(isa, image, flow, reads, writes, f"{op} ${rt},${selector}", reason=reason)
            assert not isa.is_outlinable(item) and not isa.can_reorder_across(item)


@pytest.mark.parametrize("fn,op", [
    (48, "tge"), (49, "tgeu"), (50, "tlt"), (51, "tltu"), (52, "teq"), (54, "tne"),
])
def test_register_trap_predicates(isa: MIPS32ISA, fn: int, op: str) -> None:
    """Vol II pp 258–275 and 355–373. The ten code bits do not affect the predicate."""
    names = gprs(isa.bits == 64)
    flow = DecodedFlow(BASE, 4, Kind.ARITHMETIC, (Address.absolute(BASE + 4),))
    for rs in range(32):
        for rt in {rs, 0, (rs + 1) % 32}:
            invariant = (rs == rt and op in ("tlt", "tltu", "tne")) or (op == "tltu" and rt == 0)
            for code in (0, 1023):
                word = (rs << 21) | (rt << 16) | (code << 6) | fn
                reads = {names[rs], names[rt]} - {"zero"}
                _check_encoding(isa, Image(word.to_bytes(4, isa.byteorder)), flow, reads, set(),
                                f"{op} ${rs},${rt},{code}", reason="" if invariant else TRAP)


@pytest.mark.parametrize("rt,op,nontrapping", [
    (8, "tgei", {1, 32767}),
    (9, "tgeiu", {-32768, -1, 1, 32767}),
    (10, "tlti", {-32768, -1, 0}),
    (11, "tltiu", {0}),
    (12, "teqi", {-32768, -1, 1, 32767}),
    (14, "tnei", {0}),
])
def test_immediate_trap_predicates(isa: MIPS32ISA, rt: int, op: str, nontrapping: set[int]) -> None:
    """The unsigned comparisons still sign-extend the immediate before comparing with zero."""
    flow = DecodedFlow(BASE, 4, Kind.ARITHMETIC, (Address.absolute(BASE + 4),))
    for rs, reads in ((0, set()), (4, {"a0"})):
        for imm in (-32768, -1, 0, 1, 32767):
            word = 0x04000000 | (rs << 21) | (rt << 16) | (imm & 0xffff)
            invariant = (not rs and imm in nontrapping) or (op == "tltiu" and not imm)
            _check_encoding(isa, Image(word.to_bytes(4, isa.byteorder)), flow, reads, set(),
                            f"{op} ${rs},{imm}", reason="" if invariant else TRAP)


def test_zero_shift_aliases(isa: MIPS32ISA) -> None:
    """SLL, SSNOP, EHB and PAUSE in Vol II pp 226, 237, 120 and 197."""
    aliases = {0: "nop", 1: "ssnop", 3: "ehb", 5: "pause"}
    for shift in range(32):
        for rt, rd in ((0, 0), (0, 2), (4, 0)):
            op = aliases.get(shift, "sll") if not (rt or rd) else "sll"
            reads, writes = ({"a0"} if rt else set()), ({"v0"} if rd else set())
            if op == "pause":
                reads, writes = {"reservation", "pc"}, {"cp0"}
            word = (rt << 16) | (rd << 11) | (shift << 6)
            kind = Kind.NOP if op == "nop" else Kind.ARITHMETIC
            flow = DecodedFlow(BASE, 4, kind, (Address.absolute(BASE + 4),))
            _check_encoding(isa, Image(word.to_bytes(4, isa.byteorder)), flow, reads, writes,
                            f"sll ${rd},${rt},{shift}", reason=FIXED_REASON.get(op, ""))


@pytest.mark.parametrize("indexed", [False, True])
def test_prefetch_hints(isa: MIPS32ISA, indexed: bool) -> None:
    """Vol II Table 3.30 (MIPS32) and Table 3-30 (MIPS64)."""
    flow = DecodedFlow(BASE, 4, Kind.ARITHMETIC, (Address.absolute(BASE + 4),))
    reads = {"a0", "memory"} | ({"a1"} if indexed else set())
    for hint in (0, 1, 4, 5, 6, 7, *range(21, 32)):
        word = (0x4c85000f | hint << 11) if indexed else (0xcc800010 | hint << 16)
        if hint in (0, 1, 4, 5, 6, 7, 25):
            reason = ""
        elif hint == 30:
            reason = "PrepareForStore can zero a full line on a cache miss at the new site."
        else:
            reason = "Implementation-specific hints have no portable ordering guarantee."
        item = _check_encoding(isa, Image(word.to_bytes(4, isa.byteorder)), flow, reads, {"memory"},
                               f"{'prefx' if indexed else 'pref'} {hint}", reason=reason)
        assert not isa.is_outlinable(item) and not isa.can_reorder_across(item)


@pytest.mark.parametrize("row", [row for row in MANUAL if row.mnemonic in _BRANCHES], ids=lambda row: row.mnemonic)
def test_wrapped_branch(isa: MIPS32ISA, row: ManualForm) -> None:
    """The PC + 4 base and signed word offset both use the native address width."""
    limit = 1 << isa.bits
    slot = (0x24420001).to_bytes(4, isa.byteorder)  # addiu v0,v0,1
    prefix = row.word & 0xffff0000
    reads, writes = manual_effects(row, isa.bits == 64)
    for pc, target, source_field, dest, field, edge, edge_field, step in (
        (0x10, limit - 16, 0xfff7, 0x20, 0xfff3, 131052, 0x8000, 4),
        (limit - 32, 16, 0x000b, limit - 48, 0x000f, limit - 131056, 0x7fff, -4),
    ):
        image = Image((prefix | source_field).to_bytes(4, isa.byteorder) + slot, pc)
        targets = (Address.absolute(target),)
        if row.mnemonic != "b":
            targets += (Address.absolute(pc + 8),)
        flow = DecodedFlow(pc, 8, Kind.BRANCH, targets)
        for address, disp in ((dest, field), (edge, edge_field)):
            data = (prefix | disp).to_bytes(4, isa.byteorder) + slot
            item = _check_encoding(isa, image, flow, reads | {"v0"}, writes | {"v0"}, row.assembly,
                                   destination=address, relocated=data)
        _refuse(isa, item, edge + step, "The wrapped word offset must remain in [-32768, 32767].")
        assert isa.set_instruction_target(item, Address.absolute(target)) == item
        for bad in (target - limit, target + limit, target + 1):
            with pytest.raises(ValueError, match="invalid or misaligned"):
                isa.set_instruction_target(item, Address.absolute(bad))


@pytest.mark.parametrize("barrier", [False, True])
def test_jump_register_operands(isa: MIPS32ISA, barrier: bool) -> None:
    """Vol II pp 131–137 and 190–199. JALR requires distinct target and link registers."""
    names = gprs(isa.bits == 64)
    args, volatile = call_state(isa.bits == 64)
    for rs, source in enumerate(names):
        for rd in (None, *range(32)):
            # JR has no link field. JALR with rd=0 discards the link.
            word = (rs << 21) | (barrier << 10) | (8 if rd is None else 9 | rd << 11)
            image = Image(word.to_bytes(4, isa.byteorder) + bytes(4))
            if rd == rs:
                for decode in (isa.disassemble, isa.decode_flows):
                    with pytest.raises(ValueError, match="invalid or unsupported MIPS"):
                        decode(image, BASE)
                continue
            reads = {source} - {"zero"}
            if rd:
                flow = DecodedFlow(BASE, 8, Kind.CALL_INDIRECT, (Address.unknown_nonlocal(), Address.absolute(BASE + 8)))
                reads = reads | args | {"pc"}
                writes, reason = volatile | {names[rd]}, LINK
            else:
                flow = (DecodedFlow(BASE, 8, Kind.RET, ()) if rs == 31 else
                        DecodedFlow(BASE, 8, Kind.BRANCH, (Address.unknown_local(),)))
                writes, reason = {"pc"}, ""
            _check_encoding(isa, image, flow, reads, writes, f"rs={rs} rd={rd} hb={barrier}", reason=reason)


@pytest.mark.parametrize("op,base", [
    ("bgez", 0x04010003), ("bgezl", 0x04030003), ("blez", 0x18000003), ("blezl", 0x58000003),
    ("bgezal", 0x04110003), ("bgezall", 0x04130003),
])
def test_zero_branch_predicates(isa: MIPS32ISA, op: str, base: int) -> None:
    """Vol II pp 70–78, 67–78. Both signed zero-inclusive predicates are true on r0."""
    names = gprs(isa.bits == 64)
    args, volatile = call_state(isa.bits == 64)
    target, resume = BASE + 16, BASE + 8
    for rs in range(32):
        word = base | rs << 21
        image = Image(word.to_bytes(4, isa.byteorder) + bytes(4))
        reads = {names[rs], "pc"} - {"zero"}
        if op in _BRANCH_LINKS:
            if rs == 31:
                for decode in (isa.disassemble, isa.decode_flows):
                    with pytest.raises(ValueError, match="invalid or unsupported MIPS"):
                        decode(image, BASE)
                continue
            flow = DecodedFlow(BASE, 8, Kind.CALL, (Address.absolute(target), Address.absolute(resume)))
            item = _check_encoding(isa, image, flow, reads | args, volatile, f"{op} ${rs}", reason=LINK)
            assert isa.call_may_be_skipped(item) == (rs != 0)
        else:
            targets = (target, resume) if rs else (target,)
            flow = DecodedFlow(BASE, 8, Kind.BRANCH, tuple(map(Address.absolute, targets)))
            relocated = (word - 1).to_bytes(4, isa.byteorder) + bytes(4)
            item = _check_encoding(isa, image, flow, reads, {"pc"}, f"{op} ${rs}",
                                   destination=BASE + 4, relocated=relocated)
            assert isa.fallthrough_target(item) == (resume if rs else None)
            assert list(isa.iter_control_flow_references(image, BASE, BASE + 1, {target, resume})) == [
                (BASE, address) for address in targets
            ]


@pytest.mark.parametrize("bits,release,fr,entries,total,moves,fixed", [
    (32, 1, 0, 157, 207, 143, 43), (32, 2, 0, 185, 241, 168, 52),
    (32, 2, 1, 200, 293, 220, 52), (64, 1, 1, 221, 315, 246, 48),
    (64, 2, 1, 246, 340, 262, 57),
])
@pytest.mark.parametrize("suffix", ["", "le"])
def test_manual_profiles(bits: int, release: int, fr: int, entries: int, total: int, moves: int,
                         fixed: int, suffix: str) -> None:
    isa = create_isa(f"mips{bits}{suffix}", march=f"mips{bits}r{release}", fr=fr)
    rows = [row for row in MANUAL if available(row, bits, release, fr)]
    pages = {row.page32 if bits == 32 else row.page64 for row in rows}
    assert len(pages - {"-"}) == entries
    assert len(rows) == total
    names = {row.mnemonic for row in rows}
    pinned = names & FIXED_REASON.keys()
    if release == 1:
        pinned.discard("pause")
    assert len(pinned) == fixed
    assert len(names & _BRANCHES) == 21
    assert len(names - pinned - _BRANCHES) == moves
    for row in MANUAL:
        _check_form(isa, row, release, fr)
