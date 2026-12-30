"""Assembler-backed PowerPC inventory, state, control flow and relocation checks."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from ir import Address, BasicBlock, Function, InstructionType as Kind
from isa import create_isa
from isa.isa import DecodedFlow
from isa.powerpc.state import classify
from test.isa.manual_state import check_views
from test.powerpc_toolchain import TARGETS, assemble


BASE = 0x4010000


@dataclass
class Image:
    data: bytes
    start: int = BASE

    def read(self, address: int, length: int) -> bytes:
        i = address - self.start
        if not 0 <= i <= len(self.data) - length:
            raise ValueError("unmapped fixture bytes")
        return self.data[i:i + length]


@pytest.fixture(params=TARGETS)
def isa(request):
    return create_isa(request.param)


# Power ISA v3.1C Book I §§2.5, 3.3, 4.6 and 7.6, Book II §4.6.
# The operands below exercise different registers from Appendix H's
# examples in manual/power31.txt. Those entries give the instruction
# pages for each mnemonic. Book I Appendix C covers the aliases.
_GROUPS = [
    ("li lis", "3,17", "", "r3"),
    ("addi addis mulli", "3,4,-17", "r4", "r3"),
    ("subfic addic", "3,4,15", "r4", "r3 xer"),
    ("addic.", "3,4,-2", "r4 xer cr", "r3 xer cr"),
    ("cmpwi cmplwi", "4,23", "r4 xer cr", "cr"),
    ("cmpw cmplw", "4,5", "r4 r5 xer cr", "cr"),
    ("ori oris xori xoris", "3,4,17", "r4", "r3"),
    ("andi. andis.", "3,4,9", "r4 xer cr", "r3 cr"),
    ("add subf mullw mulhw mulhwu divw divwu and andc or orc xor nand nor eqv slw srw",
     "3,4,5", "r4 r5", "r3"),
    ("addc subfc sraw", "3,4,5", "r4 r5", "r3 xer"),
    ("adde subfe", "3,4,5", "r4 r5 xer", "r3 xer"),
    ("addme addze subfme subfze", "3,4", "r4 xer", "r3 xer"),
    ("neg cntlzw cnttzw extsh extsb", "3,4", "r4", "r3"),
    ("srawi", "3,4,9", "r4", "r3 xer"),
    ("rlwinm", "3,4,5,6,7", "r4", "r3"),
    ("rlwnm", "3,4,5,6,7", "r4 r5", "r3"),
    ("rlwimi", "3,4,5,6,7", "r3 r4", "r3"),
    ("isel", "3,4,5,6", "r4 r5 cr", "r3"),
    ("crand crandc cror crorc crxor crnand crnor creqv", "3,4,5", "cr", "cr"),
    ("mcrf", "1,2", "cr", "cr"),
    ("mfcr", "3", "cr", "r3"),
    ("mtcrf", "255,3", "r3", "cr"),
    ("lwz lbz lha lhz", "3,-4(4)", "r4 memory", "r3"),
    ("lwzu lbzu lhau lhzu", "3,4(4)", "r4 memory", "r3 r4"),
    ("stw stb sth", "3,4(4)", "r3 r4", "memory"),
    ("stwu stbu sthu", "3,4(4)", "r3 r4", "memory r4"),
    ("lwzx lbzx lhax lhzx lwbrx lhbrx", "3,4,5", "r4 r5 memory", "r3"),
    ("lwzux lbzux lhaux lhzux", "3,4,5", "r4 r5 memory", "r3 r4"),
    ("stwx stbx sthx stwbrx sthbrx", "3,4,5", "r3 r4 r5", "memory"),
    ("stwux stbux sthux", "3,4,5", "r3 r4 r5", "memory r4"),
    ("lmw", "29,0(4)", "r4 memory", "r29 r30 r31"),
    ("stmw", "29,0(4)", "r29 r30 r31 r4", "memory"),
    ("lfs lfd", "3,0(4)", "r4 memory", "f3"),
    ("lfsu lfdu", "3,4(4)", "r4 memory", "f3 r4"),
    ("stfs stfd", "3,0(4)", "r4 f3", "memory"),
    ("stfsu stfdu", "3,4(4)", "r4 f3", "memory r4"),
    ("lfsx lfdx", "3,4,5", "r4 r5 memory", "f3"),
    ("lfsux lfdux", "3,4,5", "r4 r5 memory", "f3 r4"),
    ("stfsx stfdx stfiwx", "3,4,5", "f3 r4 r5", "memory"),
    ("stfsux stfdux", "3,4,5", "f3 r4 r5", "memory r4"),
    ("fadd fsub fmul fdiv fadds fsubs fmuls fdivs", "3,4,5", "f4 f5 fpscr", "f3 fpscr"),
    ("fmadd fmsub fnmadd fnmsub fmadds fmsubs fnmadds fnmsubs fsel",
     "3,4,5,6", "f4 f5 f6 fpscr", "f3 fpscr"),
    ("fneg fmr fabs fnabs frsp fctiw fctiwz fsqrt fsqrts fres frsqrte", "3,4", "f4 fpscr", "f3 fpscr"),
    ("fcmpu fcmpo", "1,4,5", "f4 f5 fpscr cr", "cr fpscr"),
    ("fcfid fctid fctidz", "3,4", "f4 fpscr", "f3 fpscr"),
    ("lwarx", "3,4,5", "r4 r5 memory", "r3 reservation"),
    ("lwarx", "6,1,4,1", "r1 r4 memory", "r6 reservation"),
    ("stwcx.", "3,4,5", "r3 r4 r5 xer cr reservation", "cr memory reservation"),
    ("sync isync eieio", "", "memory", "memory"),
]
_WIDE = [
    ("ld lwa", "3,-8(4)", "r4 memory", "r3"),
    ("ldu", "3,8(4)", "r4 memory", "r3 r4"),
    ("std", "3,8(4)", "r3 r4", "memory"),
    ("stdu", "3,8(4)", "r3 r4", "memory r4"),
    ("ldx lwax ldbrx", "3,4,5", "r4 r5 memory", "r3"),
    ("ldux lwaux", "3,4,5", "r4 r5 memory", "r3 r4"),
    ("stdx stdbrx", "3,4,5", "r3 r4 r5", "memory"),
    ("stdux", "3,4,5", "r3 r4 r5", "memory r4"),
    ("ldarx", "3,4,5", "r4 r5 memory", "r3 reservation"),
    ("ldarx", "3,1,4,1", "r1 r4 memory", "r3 reservation"),
    ("stdcx.", "3,4,5", "r3 r4 r5 xer cr reservation", "cr memory reservation"),
    ("mulld mulhd mulhdu divd divdu sld srd", "3,4,5", "r4 r5", "r3"),
    ("srad", "3,4,5", "r4 r5", "r3 xer"),
    ("sradi", "3,4,5", "r4", "r3 xer"),
    ("cntlzd cnttzd extsw", "3,4", "r4", "r3"),
    ("rldicl rldicr rldic", "3,4,39,40", "r4", "r3"),
    ("rldimi", "3,4,39,40", "r3 r4", "r3"),
    ("rldcl rldcr", "3,4,5,40", "r4 r5", "r3"),
    ("cmpdi cmpldi", "4,23", "r4 xer cr", "cr"),
    ("cmpd cmpld", "4,5", "r4 r5 xer cr", "cr"),
    ("xxland xxlandc xxlor xxlxor xxlnor", "35,4,37", "vs4 vs37", "vs35"),
    ("lxvw4x lxvd2x", "35,4,5", "r4 r5 memory", "vs35"),
    ("stxvw4x stxvd2x", "35,4,5", "r4 r5 vs35", "memory"),
]


def cases(wide):
    groups = _GROUPS + (_WIDE if wide else [])
    for names, operands, reads, writes in groups:
        for mnemonic in names.split():
            yield f"{mnemonic} {operands}", reads, writes
    for reg in ("lr", "ctr", "xer"):
        yield f"mf{reg} 3", reg, "r3"
        yield f"mt{reg} 3", "r3", reg
    for mnemonic in ("add", "addc", "adde", "subf", "subfc", "subfe", "mullw", "divw", "divwu"):
        yield f"{mnemonic}o. 3,4,5", "r4 r5 xer cr", "r3 xer cr"
    for mnemonic in ("and", "or", "xor", "nor", "add", "subf", "slw", "srw"):
        yield f"{mnemonic}. 3,4,5", "r4 r5 xer cr", "r3 cr"
    for i in range(32):
        yield f"addi {i},{i},-32768", f"r{i}" if i else "", f"r{i}"
        yield f"ori {i},{i},65535", f"r{i}", f"r{i}"
        yield f"lwz {i},0(0)", "memory", f"r{i}"
        yield f"stw {i},0(0)", f"r{i}", "memory"
    yield "nop", "", ""


def test_assembled_state_inventory_and_relocation(isa, tmp_path):
    wide = isa.name != "ppc32"
    assert isa.bits == (64 if wide else 32)
    inventory = list(cases(wide))
    assert len(inventory) == (354 if wide else 307)
    data = assemble(tmp_path, isa.name, "\n".join(row[0] for row in inventory))
    assert len(data) == 4 * len(inventory)
    assert len(set(row[0] for row in inventory)) == len(inventory)

    def expected(names):
        return {"vs" + name[1:] if wide and name.startswith("f") and name[1:].isdigit() else name
                for name in names.split()}

    def check_item(item, image, address):
        assert item.address == address and item.original_data == raw and item.length == 4, assembly
        assert {s.name for s in item.depends_on} == expected(reads), assembly
        assert {s.name for s in item.modifies} == expected(writes), assembly
        check_views(item.depends_on, isa.name, "", assembly)
        check_views(item.modifies, isa.name, "", assembly)
        assert item.type is kind and item.context_dependent == fixed, assembly
        assert item.flows_to == [Address.absolute(address + 4)]
        assert isa.decode_flows(image, address) == DecodedFlow(address, 4, kind, (Address.absolute(address + 4),))

    destination = BASE + 0x4000
    image = Image(data)
    for i, (assembly, reads, writes) in enumerate(inventory):
        address = BASE + 4 * i
        raw = data[4 * i:4 * i + 4]
        kind = Kind.NOP if assembly == "nop" else Kind.ARITHMETIC
        # Keep ordering and reservation instructions at their original PCs.
        fixed = assembly.split()[0] in {"sync", "isync", "eieio", "lwarx", "stwcx.", "ldarx", "stdcx."}
        item = isa.disassemble(image, address)
        check_item(item, image, address)
        for n in range(4):
            for decode in (isa.disassemble, isa.decode_flows):
                with pytest.raises(ValueError):
                    decode(Image(raw[:n]), BASE)
        assert isa.can_encode(item, address) and isa.required_length(item, address) == 4
        assert isa.relocate_instruction(item, address) == item
        assert isa.can_encode(item, destination) != fixed
        if fixed:
            assert not isa.is_outlinable(item)
            for encode in (isa.required_length, isa.relocate_instruction):
                with pytest.raises(ValueError):
                    encode(item, destination)
        else:
            assert isa.required_length(item, destination) == 4
            moved = isa.relocate_instruction(item, destination)
            assert moved.address == destination and moved.original_data == raw, assembly
            assert moved.flows_to == [Address.absolute(destination + 4)], assembly
            placed = Image(raw, destination)
            check_item(moved, placed, destination)
            assert moved == isa.disassemble(placed, destination), assembly


@pytest.mark.parametrize(("branch", "limit"), [("b ", 1 << 25), ("bc 12,2,", 1 << 15)])
def test_relative_limits(isa, tmp_path, branch, limit):
    # Compare both extreme displacements to the independent assembler.
    raw = assemble(tmp_path, isa.name, f"{branch}.+16\n{branch}.-{limit}\n{branch}.+{limit - 4}")
    item = isa.disassemble(Image(raw), BASE)
    target = BASE + 16
    assert isa.can_encode(item, BASE) and isa.required_length(item, BASE) == 4
    assert isa.relocate_instruction(item, BASE) == item
    assert item.type is Kind.BRANCH and item.flows_to[0] == Address.absolute(target)
    for index, displacement in enumerate((-limit, limit - 4), 1):
        location = target - displacement
        assert isa.can_encode(item, location) and isa.required_length(item, location) == 4
        moved = isa.relocate_instruction(item, location)
        assert moved.address == location
        assert moved.original_data == raw[4 * index:4 * index + 4]
        assert moved.flows_to[0] == Address.absolute(target)
        assert isa.fallthrough_target(moved) == (None if branch == "b " else location + 4)
        assert isa.set_instruction_target(item, Address.absolute(BASE + displacement)).original_data == moved.original_data
    for bad in (-limit - 4, limit, 2):
        assert not isa.can_encode(item, target - bad)
        for encode in (isa.required_length, isa.relocate_instruction):
            with pytest.raises(ValueError):
                encode(item, target - bad)
        with pytest.raises(ValueError):
            isa.set_instruction_target(item, Address.absolute(BASE + bad))
    with pytest.raises(ValueError):
        isa.set_instruction_target(item, Address.unknown_local())


def test_control_flow_and_call_state(isa, tmp_path):
    # Power ISA v3.1C Book I §2.4. AA selects a signed absolute
    # address. The other direct targets are relative to CIA.
    cases = [
        ("b .+4", Kind.BRANCH, "pc", "pc", False),
        ("ba 256", Kind.BRANCH, "", "pc", False),
        ("bca 12,2,256", Kind.BRANCH, "cr", "pc", True),
        ("bdnz .-8", Kind.BRANCH, "pc ctr", "pc ctr", True),
        ("bctr", Kind.BRANCH, "ctr", "pc", False),
        ("bclr 12,2", Kind.BRANCH, "lr cr", "pc", True),
        ("bcctr 12,2", Kind.BRANCH, "ctr cr", "pc", True),
        ("blr", Kind.RET, "lr", "pc", False),
        ("bl .+8", Kind.CALL, "pc", "", True),
        ("bcl 16,0,.-4", Kind.CALL, "pc ctr", "", True),
        ("bla 256", Kind.CALL, "pc", "", True),
        ("blrl", Kind.CALL_INDIRECT, "lr pc", "", True),
        ("bctrl", Kind.CALL_INDIRECT, "ctr pc", "", True),
    ]
    data = assemble(tmp_path, isa.name, "\n".join(row[0] for row in cases))
    fixups = assemble(tmp_path, isa.name, "b .-4\nbdnz .-16")
    moved_bytes = {"b .+4": fixups[:4], "bdnz .-8": fixups[4:]}
    inputs = {"cr", "memory", *(f"r{i}" for i in range(1, 11))}
    clobbers = {"pc", "lr", "ctr", "xer", "cr", "fpscr", "reservation", "memory", "r0",
                *(f"r{i}" for i in range(3, 13))}
    if isa.bits == 64:
        inputs.update(f"vs{i}" for i in (*range(1, 14), *range(34, 46)))
        clobbers.update(f"vs{i}" for i in range(52))
    else:
        inputs.update(f"f{i}" for i in range(1, 14))
        clobbers.update(f"f{i}" for i in range(14))
    image = Image(data)
    expected = []
    for i, (asm, kind, reads, writes, fallthrough) in enumerate(cases):
        address = BASE + i * 4
        raw = data[4 * i:4 * i + 4]
        item = isa.disassemble(image, address)
        assert item.address == address and item.original_data == raw and item.length == 4
        assert item.type == kind and not isa.is_outlinable(item)
        call = kind in (Kind.CALL, Kind.CALL_INDIRECT)
        assert {s.name for s in item.depends_on} == set(reads.split()) | (inputs if call else set()), asm
        assert {s.name for s in item.modifies} == set(writes.split()) | (clobbers if call else set()), asm
        if kind is Kind.RET:
            targets = []
        elif kind is Kind.CALL_INDIRECT:
            targets = [Address.unknown_nonlocal()]
        elif "." in asm:
            targets = [Address.absolute(address + int(asm.split(".")[1]))]
        elif asm.endswith("256"):
            targets = [Address.absolute(256)]
        else:
            targets = [Address.unknown_local()]
        flows = targets + ([Address.absolute(address + 4)] if fallthrough else [])
        expected.append(DecodedFlow(address, 4, kind, tuple(flows)))
        assert item.flows_to == flows and isa.decode_flows(image, address) == expected[-1], asm
        assert isa.fallthrough_target(item) == (address + 4 if fallthrough else None)
        assert isa.can_encode(item, address) and isa.required_length(item, address) == 4
        assert isa.relocate_instruction(item, address) == item
        destination = address + 8
        if call:
            # LK exposes the original CIA + 4 in LR.
            assert not isa.can_encode(item, destination)
            for encode in (isa.required_length, isa.relocate_instruction):
                with pytest.raises(ValueError):
                    encode(item, destination)
            continue
        assert isa.can_encode(item, destination) and isa.required_length(item, destination) == 4
        moved = isa.relocate_instruction(item, destination)
        encoded = moved_bytes.get(asm, raw)
        placed = Image(encoded, destination)
        assert moved.address == destination and moved.original_data == encoded, asm
        next_flows = targets + ([Address.absolute(destination + 4)] if fallthrough else [])
        assert moved.flows_to == next_flows, asm
        assert isa.decode_flows(placed, destination) == DecodedFlow(destination, 4, kind, tuple(next_flows))
        assert moved == isa.disassemble(placed, destination)
        assert {s.name for s in moved.depends_on} == set(reads.split()), asm
        assert {s.name for s in moved.modifies} == set(writes.split()), asm
    start, end = BASE - 2, BASE + len(data) + 1
    flows = list(isa.decode_range(image, start, end))
    assert [f for f in flows if f] == expected
    assert list(isa.decode_control_flow_range(image, start, end)) == expected
    assert len(flows) == end - start and sum(f is not None for f in flows) == len(cases)


@pytest.mark.parametrize("word", [
    0x7C64282F,  # lwzx with reserved low bit set
    0x7C64292C,  # stwcx. without the required record bit
    0x7C6429AC,  # stdcx. without the required record bit
])
def test_invalid_indexed_transfer_low_bit(word: int) -> None:
    # Check the structural rule independently of the opcode mask.
    with pytest.raises(ValueError, match="invalid PowerPC indexed transfer"):
        classify(word, wide=True)


def test_malformed_encodings_and_context(isa, tmp_path):
    invalid = [
        0, 0x04000000, 0x84600004, 0x84630004, 0x94600004, 0x7C63086E, 0x4E000420,
        0x4E80E020, 0x7C0803A7, 0x7C6420D0, 0x7C64292C, 0x2C400000, 0xE8630001,
        0xE8600003, 0xF8600002, 0xF8600001,
    ]
    if isa.bits == 32:
        invalid.extend([0xE8010010, 0xF821FFE1, 0x7C6307B4, 0x790807C6, 0x2C230000])
        invalid.extend([0x7C6120A8, 0x7C6120A9])  # ldarx with either hint
    for word in invalid:
        image = Image(word.to_bytes(4, isa.byteorder))
        assert list(isa.decode_range(image, BASE, BASE + 4)) == [None] * 4, hex(word)
        with pytest.raises(ValueError):
            isa.disassemble(image, BASE)
    for mnemonic in ("sc", "tw 31,3,4", "twi 31,3,1"):
        image = Image(assemble(tmp_path, isa.name, mnemonic))
        item = isa.disassemble(image, BASE)
        assert item.type is Kind.CALL_INDIRECT
        assert item.context_dependent and not isa.can_encode(item, BASE + 4)
        assert not isa.is_outlinable(item)


def test_reference_recovery(isa, tmp_path):
    source = """
        lis 8,0x1235
        mr 9,8
        nop
        addi 9,9,-32768
        lis 10,0x1234
        ori 10,10,0xabcc
        lwz 11,8(10)
        bl .+4
        mflr 12
        addi 12,12,32
        b .+8
        nop
        blr
    """
    base = BASE - 8
    data = assemble(tmp_path, isa.name, source)
    image = Image(data, base)
    end = base + len(data)
    targets = {0x12348000, 0x1234ABCC, 0x1234ABD4, base + 64}
    assert list(isa.iter_address_references(image, base - 1, end + 1, targets)) == [
        (base + 12, 0x12348000), (base + 20, 0x1234ABCC), (base + 24, 0x1234ABD4), (base + 36, base + 64),
    ]
    assert list(isa.iter_control_flow_references(image, base + 1, end, {base + 32, base + 48})) == [
        (base + 28, base + 32), (base + 40, base + 48),
    ]
    value = 0x1234567812348000 & isa.mask
    data = b"!" + value.to_bytes(isa.pointer_size, isa.byteorder)
    image = Image(data)
    assert (BASE + 1, value) in isa.iter_pointer_references(image, BASE, BASE + len(data), {value})
    assert isa.try_interpret_as_pointer(image, BASE + len(data) - 4) == {
        Address.absolute(int.from_bytes(data[-4:], isa.byteorder))
    }
    assert not isa.try_interpret_as_pointer(image, BASE + len(data) - 3)
    if isa.bits == 64:
        data = assemble(tmp_path, isa.name, """
            lis 8,0x1234
            ori 8,8,0x5678
            sldi 8,8,32
            oris 8,8,0x1234
            ori 8,8,0x8000
            addis 2,12,1
            addi 2,2,-12
            addi 3,2,4
        """)
        toc_target = BASE + 0x10000 + 12
        assert list(isa.iter_address_references(Image(data), BASE, BASE + 32, {value, toc_target})) == [
            (BASE + 16, value), (BASE + 28, toc_target),
        ]


@pytest.mark.parametrize("branch", ["beq .+8", "b .+8", "bca 12,2,0x100c", "nop"])
def test_branch_join_bases(isa, tmp_path, branch):
    data = assemble(tmp_path, isa.name, f"""
        li 7,0x1000
        {branch}
        lwzu 8,32(7)
        lbz 3,4(7)
        li 7,0x1040
        lbz 3,4(7)
    """)
    targets = {0x1004, 0x1024, 0x1044}
    expected = [] if branch == "nop" else [(0x100C, 0x1004, True)]
    expected.extend([(0x100C, 0x1024, True), (0x1014, 0x1044, True)])
    hits = isa.iter_data_references(Image(data, 0x1000), 0x1000, 0x1018, targets)
    assert list(hits) == expected


def test_branch_join_indirect_targets(isa, tmp_path):
    # Two branches and the fallthrough reach ORI. MTCTR drops the low bits.
    data = assemble(tmp_path, isa.name, """
        lis 12,0x1234
        beq .+16
        lis 12,0x1235
        bne .+8
        lis 12,0x1236
        ori 12,12,0x5679
        mtctr 12
        bctr
    """)
    targets = {0x12345678, 0x12355678, 0x12365678}
    hits = isa.iter_data_references(Image(data), BASE, BASE + len(data), targets)
    assert list(hits) == [(BASE + 24, target, False) for target in sorted(targets)]


def test_branch_join_links(isa, tmp_path):
    # Use a fresh GPR for the second MFLR so a value retained by the
    # conservative linear scan cannot supply the second load's base.
    data = assemble(tmp_path, isa.name, """
        bl .+4
        beq .+8
        bl .+4
        mflr 12
        lwz 3,64(12)
        bl .+8
        mtlr 0
        mflr 11
        lwz 3,64(11)
    """)
    targets = {BASE + 68, BASE + 76, BASE + 88}
    hits = isa.iter_data_references(Image(data), BASE, BASE + len(data), targets)
    assert list(hits) == [
        (BASE + 16, BASE + 68, True), (BASE + 16, BASE + 76, True),
        (BASE + 32, BASE + 88, True),
    ]
    # The first MFLR can start the next contiguous mapping.
    hits = isa.iter_data_references(Image(data), BASE, BASE + 12, {BASE + 4, BASE + 12})
    assert list(hits) == [(BASE + 8, BASE + 4, False), (BASE + 8, BASE + 12, False)]


@pytest.mark.parametrize("replace_link", ["mtlr 11", "bctrl"])
def test_branch_join_saved_return(isa, tmp_path, replace_link):
    # Both calls supply return addresses to the prologue. Only the indexed
    # read observes code at those addresses. Saving LR and a NOP do not.
    data = assemble(tmp_path, isa.name, f"""
        bl .+20
        bl .+16
        mtlr 11
        blr
        nop
        mflr 0
        stw 0,8(1)
        nop
        lwzx 3,0,0
        {replace_link}
        mflr 9
        lwz 3,0(9)
    """)
    hits = isa.iter_data_references(Image(data), BASE, BASE + len(data), {BASE + 4, BASE + 8})
    assert list(hits) == [(BASE + 32, BASE + 4, True), (BASE + 32, BASE + 8, True)]


def test_branch_join_return_dispatch(isa, tmp_path):
    # The saved link can outlive LR itself. MTCTR consumes an aligned
    # destination that saving the return address alone did not report.
    data = assemble(tmp_path, isa.name, """
        bl .+16
        li 3,42
        mtlr 11
        blr
        mflr 12
        mtlr 11
        mtctr 12
        bctr
    """)
    hits = isa.iter_data_references(Image(data), BASE, BASE + len(data), {BASE + 4})
    assert list(hits) == [(BASE + 24, BASE + 4, False)]


@pytest.mark.parametrize("name", ["ppc64", "ppc64le"])
@pytest.mark.parametrize("dest", [0, 9])
def test_branch_join_counter_overwrite(name, tmp_path, dest):
    # A loop can reuse r0 for a count after saving the link in the prologue.
    isa = create_isa(name)
    data = assemble(tmp_path, name, f"""
        bl .+12
        mtlr 11
        blr
        mflr 0
        srdi {dest},7,5
        mtctr 0
    """)
    hits = isa.iter_data_references(Image(data), BASE, BASE + len(data), {BASE + 4})
    assert list(hits) == ([(BASE + 20, BASE + 4, False)] if dest else [])


@pytest.mark.parametrize("name,consumer,targets", [
    *((name, "addis 12,12,0x81", {0x810120, 0x810140}) for name in TARGETS),
    *((name, "sldi 12,12,32", {0x120 << 32, 0x140 << 32}) for name in ("ppc64", "ppc64le")),
])
def test_branch_join_adjacent_arithmetic(name, tmp_path, consumer, targets):
    isa = create_isa(name)
    data = assemble(tmp_path, isa.name, f"""
        li 12,0x120
        beq .+8
        li 12,0x140
        {consumer}
    """)
    hits = isa.iter_data_references(Image(data), BASE, BASE + 12, targets)
    assert list(hits) == [(BASE + 8, target, False) for target in sorted(targets)]


@pytest.mark.parametrize("following,live", [
    ("beqlr", True), ("bctrl", True), ("blr", False), ("bctr", False), ("b .+8", False),
    ("mr 7,9", False), ("ori 7,9,1", False), ("addi 7,9,4", False), ("lwz 7,0(9)", False),
])
def test_branch_join_lifetime(isa, tmp_path, following, live):
    # Only the taken branch supplies 64. Its value should reach LBZ only
    # if there is a continuation and r7 has not been replaced.
    data = assemble(tmp_path, isa.name, f"""
        li 7,64
        beq .+8
        li 7,80
        {following}
        lbz 3,4(7)
    """)
    hits = isa.iter_data_references(Image(data), BASE, BASE + len(data), {68})
    assert list(hits) == ([(BASE + 16, 68, True)] if live else [])


@pytest.mark.parametrize("reg", [2, 9])
def test_addis_bases(isa, reg, tmp_path):
    data = assemble(tmp_path, isa.name, f"""
        li 12,0x1234
        addis {reg},12,1
        addi 12,{reg},4
        mtctr 12
        bctr
    """)
    image = Image(data, 0x1000)
    targets = {0x11234, 0x11238, 0x11004, 0x11008}
    # The final ADDI may also be the first word of an adjacent mapping.
    for end, consumer in ((0x1014, 0x1008), (0x1008, 0x1004)):
        expected = [(0x1004, 0x11234), (consumer, 0x11238)]
        if isa.bits == 64 and reg == 2:
            expected.extend([(0x1004, 0x11004), (consumer, 0x11008)])
        refs = isa.iter_address_references(image, 0x1000, end, targets)
        assert sorted(refs) == sorted(expected)


@pytest.mark.parametrize("name", ["ppc64", "ppc64le"])
def test_addis_entry_does_not_redefine_r12(name, tmp_path):
    isa = create_isa(name)
    data = assemble(tmp_path, name, """
        li 12,0x1004
        addis 2,12,1
        addis 2,12,1
        addi 2,12,4
        addis 2,11,1
    """)
    targets = {0x11004, 0x11008, 0x1008, 0x100C, 0x1010, 0x11010}
    refs = isa.iter_address_references(Image(data, 0x1000), 0x1000, 0x1014, targets)
    assert sorted(refs) == [
        (0x1004, 0x11004),  # The two bases agree here.
        (0x1008, 0x11004), (0x1008, 0x11008),
        (0x100C, 0x1008),
    ]


@pytest.mark.parametrize("name", ["ppc64", "ppc64le"])
def test_addis_chained_candidates(name, tmp_path):
    isa = create_isa(name)
    data = assemble(tmp_path, name, """
        li 12,0x1234
        addis 2,12,1
        mr 12,2
        addis 2,12,-1
        ori 9,2,0x40
        oris 9,9,2
        sldi 9,9,32
        ld 3,4(9)
    """)
    # Either ADDIS can be a global entry, or both can use the preceding value.
    expected = [
        (0x100C, 0xFFFFFFFFFFFF100C),
        (0x1018, 0xFFFF104C00000000),
        (0x101C, 0x2104400000004),
        (0x101C, 0x2127400000004),
        (0x101C, 0xFFFF104C00000004),
    ]
    targets = {target for _, target in expected}
    assert list(isa.iter_address_references(Image(data, 0x1000), 0x1000, 0x1020, targets)) == expected


@pytest.mark.parametrize("name", ["ppc64", "ppc64le"])
def test_addis_long_chain(name, tmp_path):
    isa = create_isa(name)
    data = assemble(tmp_path, name, """
        .rept 4097
        addis 2,12,0
        mr 12,2
        .endr
        addi 3,2,4
    """)
    # Each ADDIS contributes one more possible entry, all used by the final ADDI.
    targets = {BASE + 4, BASE + 2048 * 8 + 4, BASE + 4096 * 8 + 4}
    end = BASE + len(data)
    refs = isa.iter_address_references(Image(data), BASE, end, targets)
    assert list(refs) == [(end - 4, target) for target in sorted(targets)]


def test_link_address_recovery_stops_at_restore(isa, tmp_path):
    data = assemble(tmp_path, isa.name, """
        bl .+1024
        mflr 7
        bctrl
        mflr 8
        mtlr 0
        blr
        mflr 0
    """)
    targets = {BASE + 4, BASE + 12}
    assert list(isa.iter_address_references(Image(data), BASE, BASE + len(data), targets)) == [
        (BASE + 4, BASE + 4), (BASE + 12, BASE + 12),
    ]


def test_link_liveness_and_call_placement(isa, tmp_path):
    data = assemble(tmp_path, isa.name, """
        mflr 0
        addi 3,3,1
        xor 4,4,3
        mtlr 0
        blr
        addi 1,1,-16
        lwz 5,0(3)
        lwarx 6,0,4
    """)
    items = [isa.disassemble(Image(data), BASE + n) for n in range(0, len(data), 4)]
    assert [isa.is_call_outlinable(i) for i in items] == [False, True, True, False, False, False, False, False]
    assert [isa.is_outlinable(i) for i in items] == [False, True, True, True, False, False, False, False]
    assert not isa.can_reorder_across(items[3])  # MTLR r0 belongs only in an identical tail.
    function = Function("site", -1, BASE, 20)
    block = BasicBlock(Address.absolute(BASE), function, items[:5])
    function.basic_blocks = [block]
    assert isa.can_outline_region(function, block, block.instructions, 1, 2)
    assert not isa.can_outline_region(function, block, block.instructions, 0, 2)
    assert not isa.can_outline_region(function, block, [*items[:3], items[4]], 1, 2)
    block.instructions.append(items[-1])
    assert not isa.can_outline_region(function, block, block.instructions, 1, 2)
    call = isa.make_call_instruction()
    assert isa.can_encode(call, BASE)
    call = isa.relocate_instruction(call, BASE)
    assert call.type is Kind.OUTLINE_RESULT_CALL and not call.flows_to
    for delta in (-(1 << 25), (1 << 25) - 4):
        patched = isa.set_instruction_target(call, Address.absolute(BASE + delta))
        assert patched.flows_to == [Address.absolute(BASE + delta), Address.absolute(BASE + 4)]
        assert patched.original_data == assemble(tmp_path, isa.name, f"bl .{delta:+}")
    for delta in (-(1 << 25) - 4, 1 << 25, 2):
        with pytest.raises(ValueError):
            isa.set_instruction_target(call, Address.absolute(BASE + delta))
    assert isa.make_return_instruction().original_data == items[4].original_data


def test_adjacent_consumer_and_flow_only_decode(isa, tmp_path, monkeypatch):
    data = assemble(tmp_path, isa.name, "lis 7,0x1234\naddi 7,7,0x4000\nb .+16")
    target = 0x12344000
    assert list(isa.iter_address_references(Image(data), BASE, BASE + 4, {target})) == [(BASE, target)]
    assert not list(isa.iter_address_references(Image(data[:7]), BASE, BASE + 4, {target}))

    def reject_state(*args):
        pytest.fail("flow-only decoding computed state")

    monkeypatch.setattr(isa.state, "effects", reject_state)
    assert isa.decode_flows(Image(data), BASE).type == Kind.ARITHMETIC
    assert list(isa.iter_control_flow_references(Image(data), BASE, BASE + 9, {BASE + 24})) == [
        (BASE + 8, BASE + 24)
    ]


def test_wrap_and_alignment(isa, tmp_path):
    last = (1 << isa.bits) - 4
    data = assemble(tmp_path, isa.name, "beq .+8")
    item = isa.disassemble(Image(data, last), last)
    assert item.flows_to == [Address.absolute(4), Address.absolute(0)]
    assert isa.fallthrough_target(item) == 0
    assert not isa.can_encode(item, last - 4)
    for address in (-4, BASE + 2, last + 4):
        assert not isa.can_encode(item, address)
        with pytest.raises(ValueError):
            isa.disassemble(Image(data, address), address)
