"""Check the MIPS32 and MIPS64 Volume II instruction indexes on every target."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import os
from pathlib import Path
import subprocess

from elftools.elf.elffile import ELFFile
import pytest

from ir import Address, Instruction, InstructionType as Kind
from isa.isa import DecodedFlow
from isa.mips import MIPS32ISA
from test.isa.mips_cases import EXTENDED, FIXED, LONG, MANUAL, PAIRED, ManualForm, gprs
from test.isa.test_mips import BASE, Image, _call_state, _check_prefixes, _check_state, isa
from test.mips_toolchain import assemble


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
    conditions = "f un eq ueq olt ult ole ule sf ngle seq ngl lt nge le ngt".split()
    assert {row.mnemonic for row in MANUAL if row.mnemonic.startswith("c.")} == {
        f"c.{cond}.{fmt}" for cond in conditions for fmt in ("s", "d", "ps")
    }


def test_manual_assembly(isa: MIPS32ISA, tmp_path: Path) -> None:
    rows = [row for row in MANUAL if row.supported(isa.bits)]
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


def _expected_flow(row: ManualForm) -> DecodedFlow:
    op = row.mnemonic
    after = Address.absolute(BASE + 4)
    resume = Address.absolute(BASE + 8)
    if op in ("eret", "deret"):
        return DecodedFlow(BASE, 4, Kind.RET, ())
    if op in ("jr", "jr.hb"):
        return DecodedFlow(BASE, 8, Kind.RET, ())
    if op in ("jalr", "jalr.hb", "syscall", "break", "sdbbp"):
        length = 8 if op.startswith("jalr") else 4
        return DecodedFlow(BASE, length, Kind.CALL_INDIRECT,
                           (Address.unknown_nonlocal(), resume if length == 8 else after))
    if op in ("j", "jal") or row.assembly.endswith(".+16"):
        target = Address.absolute(0x401234 if op in ("j", "jal") else BASE + 16)
        call = op in ("jal", "bal", "bltzal", "bltzall", "bgezal", "bgezall")
        targets = (target,) if op in ("j", "b") else (target, resume)
        return DecodedFlow(BASE, 8, Kind.CALL if call else Kind.BRANCH, targets)
    return DecodedFlow(BASE, 4, Kind.NOP if op == "nop" else Kind.ARITHMETIC, (after,))


@pytest.mark.parametrize("row", MANUAL, ids=lambda row: row.mnemonic)
def test_manual_form(isa: MIPS32ISA, row: ManualForm) -> None:
    # Always provide a valid slot so truncation cannot hide a decoder gap.
    image = Image(row.word.to_bytes(4, isa.byteorder) + bytes(4))
    if not row.supported(isa.bits):
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError, match=f"unsupported MIPS .*instruction {row.word:#010x}"):
                decode(image, BASE)
        assert list(isa.decode_range(image, BASE, BASE + 1)) == [None]
        return

    expected = _expected_flow(row)
    item = isa.disassemble(image, BASE)
    assert item.original_data == image.data[:expected.length]
    assert DecodedFlow(item.address, item.length, item.type, tuple(item.flows_to)) == expected
    assert isa.decode_flows(image, BASE) == expected
    assert list(isa.decode_range(image, BASE, BASE + 1)) == [expected]
    _check_prefixes(isa, item.original_data)
    if row.mnemonic in EXTENDED:
        _check_extended(isa, row, item)
    elif row.mnemonic == "b":
        _check_state(isa, item, {"pc"}, {"pc"}, row.assembly)
        assert isa.can_encode(item, BASE + 4)
        moved = isa.relocate_instruction(item, BASE + 4)
        assert moved.original_data == (0x10000002).to_bytes(4, isa.byteorder) + bytes(4)
        assert moved.flows_to == item.flows_to
    elif row.mnemonic == "bal":
        args, clobbers = _call_state(isa.bits == 64)
        _check_state(isa, item, args | {"pc"}, clobbers, row.assembly)
        assert not isa.call_may_be_skipped(item)
        assert not isa.can_encode(item, BASE + 4)
        with pytest.raises(ValueError):
            isa.relocate_instruction(item, BASE + 4)


def _check_extended(isa: MIPS32ISA, row: ManualForm, item: Instruction) -> None:
    op = row.mnemonic
    fixed = op in FIXED or op == "sdbbp"
    if op == "sdbbp":
        system = set(gprs(isa.bits == 64)[1:]) | {
            "hi", "lo", "pc", "memory", "fcsr", "userlocal", "reservation", "cp0", "cp2",
        } | {f"f{i}" for i in range(32)}
        _check_state(isa, item, system, system, op)
    elif op.startswith("bc2"):
        _check_state(isa, item, {"cp2", "pc"}, {"pc"}, op)
    else:
        if op in LONG:
            reads, writes = "f2 fcsr", "f0 fcsr"
        else:
            reads, writes = FIXED[op] if fixed else PAIRED[op]
        _check_state(isa, item, set(reads.split()), set(writes.split()), op)
    assert not isa.is_outlinable(item) and not isa.can_reorder_across(item)
    assert item.context_dependent == fixed
    assert isa.can_encode(item, BASE) and not isa.can_encode(item, BASE + 2)
    assert isa.can_encode(item, BASE + 256) != fixed
    slot = Image((0x03e00008).to_bytes(4, isa.byteorder) + item.original_data[:4])
    if fixed or item.length == 8:
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError, match="delay slot"):
                decode(slot, BASE)
    else:
        bundle = isa.disassemble(slot, BASE)
        assert set(bundle.depends_on) == {*item.depends_on, isa.state.ra}
        assert set(bundle.modifies) == {*item.modifies, isa.state.pc}
    if fixed:
        with pytest.raises(ValueError, match="original execution context"):
            isa.relocate_instruction(item, BASE + 256)
    elif op.startswith("bc2"):
        for offset in (-32768, 32767):
            pc = BASE + 16 - 4 - 4 * offset
            assert isa.can_encode(item, pc)
            moved = isa.relocate_instruction(item, pc)
            expected = row.word & 0xffff0000 | offset & 0xffff
            assert moved.original_data == expected.to_bytes(4, isa.byteorder) + bytes(4)
            assert moved.flows_to == [Address.absolute(BASE + 16), Address.absolute(pc + 8)]
            beyond = pc + (4 if offset < 0 else -4)
            assert not isa.can_encode(item, beyond)
            with pytest.raises(ValueError):
                isa.relocate_instruction(item, beyond)
    else:
        moved = isa.relocate_instruction(item, BASE + 256)
        assert moved.original_data == item.original_data
        assert moved.flows_to == [Address.absolute(BASE + 260)]
        assert moved.depends_on == item.depends_on and moved.modifies == item.modifies


@pytest.mark.parametrize("word,reads,writes", [
    (0xbc840010, "a0 memory", "cp0"), (0xbc880010, "a0 memory cp0", "memory"),
    (0xbc8f0010, "a0 memory cp0", "memory cp0"),
    (0x40022002, "cp0 userlocal", "v0"), (0x40822002, "v0 cp0", "cp0 userlocal"),
    (0x40022007, "cp0", "v0"), (0x40822007, "cp0 v0", "cp0"),
    (0x41606020, "cp0", "cp0"), (0x43ffffe0, "cp0", "cp0"),
    (0x4802ffff, "cp2", "v0"), (0x4882ffff, "cp2 v0", "cp2"),
    (0x4bffffff, "cp2 memory", "cp2 memory"),
    (0x46df18c0, "f31 f3 fcsr", "f3 fcsr"),  # ADD.PS with destination overlap
    (0x46d91851, "f3 f1 fcsr", "f1"),  # MOVT.PS, FCC6
    (0x46df1e32, "f3 f31 fcsr", "fcsr"),  # C.EQ.PS, FCC6
    (0x46201fe5, "f3 fcsr", "f31 fcsr"), (0x46a01fe1, "f3 fcsr", "f31 fcsr"),
    (0x4c8507c5, "a0 a1 memory", "f31"), (0x4c85f80d, "a0 a1 f31", "memory"),
])
def test_extended_operands(isa: MIPS32ISA, word: int, reads: str, writes: str) -> None:
    item = isa.disassemble(Image(word.to_bytes(4, isa.byteorder)), BASE)
    _check_state(isa, item, set(reads.split()), set(writes.split()), hex(word))


def test_bc2_likely_slot(isa: MIPS32ISA) -> None:
    # Annulled writes must preserve the previous value along the untaken path.
    for variant in range(4):
        word = 0x491c0003 | variant << 16  # FCC7
        data = b"".join(w.to_bytes(4, isa.byteorder) for w in (
            0x3c040040, word, 0x3c040041, 0x24850020,
        ))
        image = Image(data)
        branch = isa.disassemble(image, BASE + 4)
        _check_state(isa, branch, {"cp2", "pc"}, {"pc", "a0"}, hex(word))
        assert branch.flows_to == [Address.absolute(BASE + 20), Address.absolute(BASE + 12)]
        refs = list(isa.iter_address_references(image, BASE, BASE + 16, {BASE + 32, BASE + 65568}))
        assert refs == ([(BASE + 12, BASE + 32)] if variant & 2 else []) + [(BASE + 12, BASE + 65568)]
