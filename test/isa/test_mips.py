"""Independent assembly, state, relocation and rejection checks for classic MIPS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from ir import Address, Function, InstructionType as Kind, StateSpace, StateSpaceKind
from isa import create_isa
from isa.isa import DecodedFlow
from test.isa.mips_cases import EXTENDED, MANUAL, bitfields, branches, cases, fp_cases, gprs, integer_edges
from test.mips_toolchain import TARGETS, assemble
from uplifter import Uplifter


BASE = 0x400000


@dataclass
class Image:
    data: bytes
    base: int = BASE

    def read(self, address: int, size: int) -> bytes:
        off = address - self.base
        if not 0 <= off <= len(self.data) - size:
            raise ValueError("unmapped")
        return self.data[off:off + size]


@pytest.fixture(params=TARGETS)
def isa(request):
    return create_isa(request.param)


def _states(names: set[str], width: int) -> set[StateSpace]:
    sizes = {"reservation": 1, "memory": 0, "fcsr": 4}
    sizes.update({f"f{i}": 8 for i in range(32)})
    kinds = {"reservation": StateSpaceKind.FLAG, "fcsr": StateSpaceKind.FLAG, "memory": StateSpaceKind.MEMORY}
    return {StateSpace(kinds.get(name, StateSpaceKind.REGISTER), name, sizes.get(name, width)) for name in names}


def _check_state(isa, item, reads, writes, line):
    for states, names in ((item.depends_on, reads), (item.modifies, writes)):
        assert len(set(states)) == len(states), line
        assert set(states) == _states(names, isa.pointer_size), line


def _check_prefixes(isa, data):
    for length in range(len(data)):
        prefix = Image(data[:length])
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(prefix, BASE)


@pytest.mark.parametrize("forms", [cases, fp_cases, integer_edges, bitfields], ids=lambda group: group.__name__)
def test_form_corpus(isa, tmp_path, forms):
    corpus = list(forms(isa.bits == 64))
    source = "\n".join(line for line, _, _ in corpus)
    image = Image(assemble(tmp_path, isa.name, source))
    reference = assemble(tmp_path, isa.name, ".space 256\n" + source)[256:]
    assert len(image.data) == len(reference) == len(corpus) * 4
    for i, (line, reads, writes) in enumerate(corpus):
        pc = BASE + 4 * i
        item = isa.disassemble(image, pc)
        op = line.split()[0]
        expected = image.data[i * 4:i * 4 + 4]
        assert item.address == pc and item.original_data == expected and item.length == 4, line
        assert item.type is (Kind.NOP if op == "nop" else Kind.ARITHMETIC), line
        assert item.flows_from == [] and item.flows_to == [Address.absolute(pc + 4)], line
        _check_state(isa, item, reads, writes, line)
        assert isa.decode_flows(image, pc) == DecodedFlow(pc, 4, item.type, tuple(item.flows_to)), line
        fixed = op in "ll sc lld scd sync teq tne tge tgeu tlt tltu".split()
        assert item.context_dependent == fixed, line
        assert isa.can_encode(item, pc) and not isa.can_encode(item, pc + 2), line
        assert isa.can_encode(item, pc + 256) != fixed, line
        if fixed:
            with pytest.raises(ValueError):
                isa.relocate_instruction(item, pc + 256)
        else:
            moved = isa.relocate_instruction(item, pc + 256)
            assert moved.original_data == reference[4*i:4*i+4] == expected, line
            assert moved.address == pc + 256 and moved.length == isa.required_length(item, pc + 256) == 4
            assert moved.flows_to == [Address.absolute(pc + 260)] and not moved.flows_from
            _check_state(isa, moved, reads, writes, line)
        if "fcsr" in reads or any(name.startswith("f") and name != "fp" for name in reads | writes):
            assert not isa.is_outlinable(item) and not isa.can_reorder_across(item), line
        _check_prefixes(isa, expected)


def _call_state(wide):
    names = gprs(wide)
    args = set(names[4:12 if wide else 8]) | {"t9", "gp", "sp", "memory", "fcsr"}
    args.update(f"f{i}" for i in range(12, 20 if wide else 16))
    clobbers = set(names[1:16]) | {"t8", "t9", "ra", "hi", "lo", "pc", "memory", "fcsr"}
    clobbers.update(f"f{i}" for i in range(24 if wide else 20))
    return args, clobbers


@pytest.mark.parametrize("slot", ["addiu $2,$2,1", "add.d $f0,$f2,$f4"])
def test_branch_corpus(isa, tmp_path, slot):
    corpus = list(branches())

    def source(delta):
        return "\n".join(f"{line},.{delta:+d}\n{slot}" for line, _, _ in corpus)

    wide = isa.bits == 64
    slot_reads, slot_writes = {"v0"}, {"v0"}
    if slot.startswith("add.d"):
        slot_reads, slot_writes = {"f2", "f4", "fcsr"}, {"f0", "fcsr"}
        if not wide:
            slot_reads.update(("f3", "f5"))
            slot_writes.add("f1")
    image = Image(assemble(tmp_path, isa.name, source(16)))
    assert len(image.data) == len(corpus) * 8
    for delta in (-131068, 131072):
        reference = assemble(tmp_path, isa.name, source(delta))
        for i, (line, reads, writes) in enumerate(corpus):
            pc = BASE + 8 * i
            item = isa.disassemble(image, pc)
            call = "al" in line.split()[0]
            if call:
                args, clobbers = _call_state(wide)
                reads, writes = reads | args, writes | clobbers
            assert item.type is (Kind.CALL if call else Kind.BRANCH), line
            assert item.flows_to == [Address.absolute(pc + 16), Address.absolute(pc + 8)]
            assert isa.decode_flows(image, pc) == DecodedFlow(pc, 8, item.type, tuple(item.flows_to))
            assert item.length == 8 and item.original_data == image.data[8*i:8*i+8]
            _check_state(isa, item, reads | slot_reads, writes | slot_writes, line)
            _check_prefixes(isa, item.original_data)
            dest = pc + 16 - delta
            if call:
                assert not isa.can_encode(item, dest)
                with pytest.raises(ValueError):
                    isa.relocate_instruction(item, dest)
            else:
                assert isa.can_encode(item, dest)
                moved = isa.relocate_instruction(item, dest)
                assert moved.original_data == reference[8*i:8*i+8], line
                assert moved.length == 8 and moved.address == dest and not moved.flows_from
                assert moved.flows_to == [Address.absolute(pc + 16), Address.absolute(dest + 8)]
                _check_state(isa, moved, reads | slot_reads, writes | slot_writes, line)
                beyond = dest + (4 if delta < 0 else -4)
                assert not isa.can_encode(item, beyond)
                with pytest.raises(ValueError):
                    isa.relocate_instruction(item, beyond)


def test_jump_region_and_call_link(isa):
    pc = 0x0ffffffc
    target = 0x1ffffffc
    assert isa.jump_displacement_range().destinations(pc) == (0x10000000, target)
    assert isa.jump_displacement_range().sources(target) == (pc, 0x1ffffff8)
    data = (0x0bffffff).to_bytes(4, isa.byteorder) + bytes(4)
    branch = isa.disassemble(Image(data, pc), pc)
    assert branch.flows_to == [Address.absolute(target)]
    assert not isa.can_encode(branch, pc - 4)
    assert isa.can_encode(branch, pc + 4)
    for bad in (pc, target + 4, target - 1, -4, 1 << isa.bits):
        with pytest.raises(ValueError):
            isa.set_instruction_target(branch, Address.absolute(bad))
    for word, kind in [(0x0fffffff, Kind.CALL), (0x0320f809, Kind.CALL_INDIRECT),
                       (0x03e00008, Kind.RET), (0x03200008, Kind.BRANCH)]:
        item = isa.disassemble(Image(word.to_bytes(4, isa.byteorder) + bytes(4), pc), pc)
        assert item.type is kind
        assert isa.can_encode(item, pc + 4) == (kind is Kind.RET)
        if kind in (Kind.CALL, Kind.CALL_INDIRECT):
            assert item.flows_to[-1] == Address.absolute(pc + 8)
            assert isa.state.ra in item.modifies
            assert isa.state.reg[4] in item.depends_on and isa.state.memory in item.depends_on


def test_invalid(isa):
    for word in [0x3c220001, 0x00201000, 0x00201061, 0x18010000, 0x03e00808, 0x03e0f809,
                 0x7c00ffc0, 0x7c0007c4, 0x74000000, 0x42000019, 0x0020000f]:
        with pytest.raises(ValueError):
            isa.disassemble(Image(word.to_bytes(4, isa.byteorder) + bytes(4)), BASE)
    for slot in (0x03e00008, 0x10000001, 0x0000000c, 0x0000000f):
        image = Image((0x03e00008).to_bytes(4, isa.byteorder) + slot.to_bytes(4, isa.byteorder))
        with pytest.raises(ValueError, match="delay slot"):
            isa.disassemble(image, BASE)
    with pytest.raises(ValueError, match="misaligned"):
        isa.disassemble(Image(bytes(8)), BASE + 2)
    if isa.bits == 32:
        for wide in (0xdc220000, 0x64020001, 0x00021038, 0x7c21f803):
            with pytest.raises(ValueError):
                isa.disassemble(Image(wide.to_bytes(4, isa.byteorder)), BASE)


def test_slot_entry_rejected(isa):
    data = b"".join(w.to_bytes(4, isa.byteorder) for w in (0x10000000, 0, 0x03e00008, 0))
    with pytest.raises(ValueError, match="middle|boundary"):
        Uplifter(isa.name, Image(data)).uplift_function(Function("slot", 0, BASE, len(data)))


@pytest.mark.parametrize("suffix,allowed", [
    ([0x03e00008, 0], False), ([0x03e01025, 0x0100f825], False),
    ([0x0100f825], True), ([0x8fbf0010], True), ([0x0c200000, 0], True),
    ([0x0320f809, 0], True), ([0x0c100001, 0], False),
    ([0x50010001, 0x0100f825], False), ([0x0022f80a], False),
    ([0xc0820000, 0x0100f825], False), ([0x0100f825, 0xe0820000], False),
])
def test_link_proof(isa, suffix, allowed):
    words = [0x24420001, *suffix]
    if suffix[0] != 0x03e00008:
        words.extend((0x03e00008, 0))
    image = Image(b"".join(w.to_bytes(4, isa.byteorder) for w in words))
    fn = Function("candidate", 0, BASE, len(image.data))
    Uplifter(isa.name, image).uplift_function(fn)
    bb = fn.basic_blocks[0]
    assert isa.can_outline_region(fn, bb, bb.instructions, 0, 1) == allowed
    assert (BASE in isa.contiguous_outline_ends(bb)) is allowed


def test_outline_operands(isa):
    def item(word):
        return isa.disassemble(Image(word.to_bytes(4, isa.byteorder)), BASE)

    assert isa.is_call_outlinable(item(0x24820001))
    for word in (0x27e20001, 0x245f0001, 0x27bdfff0, 0x8fa20010, 0x20420001, 0x000000c0):
        assert not isa.is_call_outlinable(item(word))
        assert not isa.can_reorder_across(item(word))
    assert isa.is_outlinable(item(0x8fa20010))
    assert not isa.is_outlinable(item(0x8f820010))
    assert not isa.is_outlinable(item(0xafbc0010))
    assert not isa.is_outlinable(item(0x27bdfff0))
    with pytest.raises(ValueError):
        isa.set_instruction_target(item(0x24820001), Address.absolute(BASE))
    with pytest.raises(ValueError):
        isa.set_instruction_target(isa.make_call_instruction(), Address.unknown_local())


def test_narrow_skip_rejected(isa):
    image = Image(b"".join(w.to_bytes(4, isa.byteorder) for w in (0, 0, 0, 0, 0x0c400000, 0, 0x03e00008, 0)))
    fn = Function("site", 0, BASE, len(image.data))
    Uplifter(isa.name, image).uplift_function(fn)
    with pytest.raises(ValueError, match="no room"):
        isa.make_outline_skip(fn, BASE+8, BASE+16)
    jump = isa.make_outline_skip(fn, BASE+4, BASE+16)
    assert jump.type is Kind.BRANCH and jump.flows_to == [Address.absolute(BASE+16)]


def test_forward_references(isa):
    # The branch skips an overwrite of the high half.
    words = (0x3c190040, 0x10800002, 0, 0x3c190041, 0x27390020)
    image = Image(b"".join(w.to_bytes(4, isa.byteorder) for w in words))
    targets = {0x400020, 0x410020}
    assert list(isa.iter_address_references(image, BASE, BASE+20, targets)) == [
        (BASE+16, target) for target in sorted(targets)
    ]
    assert list(isa.iter_address_references(image, BASE+16, BASE+20, targets)) == [
        (BASE+16, target) for target in sorted(targets)
    ]


def test_sll_address_references(isa, tmp_path: Path) -> None:
    # The two paths shift 1 or 2 into bit 31 or past the end of the word.
    image = Image(assemble(tmp_path, isa.name, """
        addiu $8,$zero,1
        beq $4,$zero,1f
        nop
        addiu $8,$zero,2
    1:  sll $9,$8,31
        sll $10,$9,0
        ori $11,$10,0x20
    """))
    high = 0x80000000 if isa.bits == 32 else 0xffffffff80000000
    targets = {0, 0x80000000, 0x100000000, 0xffffffff80000000}
    refs = isa.iter_address_references(image, BASE + 16, BASE + 28, targets | {t + 32 for t in targets})
    assert list(refs) == [
        (BASE + 16, 0), (BASE + 16, high),
        (BASE + 20, 0), (BASE + 20, high),
        (BASE + 24, 32), (BASE + 24, high + 32),
    ]


@pytest.mark.parametrize("shift,undo", [(8, "srl"), (7, "sra"), (8, "rotr")])
def test_sll_restored_base(isa, tmp_path: Path, shift: int, undo: str) -> None:
    image = Image(assemble(tmp_path, isa.name, f"""
        lui $8,0x80
        sll $8,$8,{shift}
        {undo} $8,$8,{shift}
        addiu $8,$8,0x120
        jr $8
        nop
    """))
    assert list(isa.iter_address_references(image, BASE, BASE + 24, {0x800120})) == [
        (BASE + 12, 0x800120)
    ]


@pytest.mark.parametrize("combine,undo", [("addu $8,$8,$10", "subu"), ("or $8,$10,$8", "xor")])
def test_sll_restored_indexed_base(isa, tmp_path: Path, combine: str, undo: str) -> None:
    if isa.bits == 64 and undo == "subu":
        combine, undo = "d" + combine, "dsubu"
    image = Image(assemble(tmp_path, isa.name, f"""
        lui $8,0x80
        addiu $9,$zero,1
        sll $10,$9,8
        {combine}
        {undo} $8,$8,$10
        addiu $8,$8,0x120
        jr $8
        nop
    """))
    assert list(isa.iter_address_references(image, BASE, BASE + 32, {0x800120})) == [
        (BASE + 20, 0x800120)
    ]


def test_code_address_overflow(isa):
    for pc in (-4, 1 << isa.bits, isa.mask - 3):
        with pytest.raises(ValueError):
            isa.disassemble(Image((0x03e00008).to_bytes(4, isa.byteorder) + bytes(4), pc), pc)
    branch = isa.make_return_instruction()
    assert not isa.can_encode(branch, isa.mask - 3)


def test_address_combinations(isa):
    # Vary the load in each likely slot. Both states reach the next word.
    words = [0x3c020001]
    for i in range(2, 67):
        words.extend((0x50800001, 0x3c020000 + i))
    words.append(0x00421821)
    with pytest.raises(ValueError, match="too many possible MIPS address pairs"):
        list(isa._constructions((BASE + i * 4, word) for i, word in enumerate(words)))

@pytest.mark.parametrize("overwrite,retained", [
    (0x8c820000, False),  # lw v0,0(a0)
    (0x00851021, False),  # addu v0,a0,a1
    (0x0085100a, True),   # movz v0,a0,a1
    (0x88820000, True),   # lwl v0,0(a0)
    (0x00021000, True),   # sll v0,v0,0
    (0x00021080, True),   # sll v0,v0,2 (an unmodeled shift can undo it)
    (0x00001080, False),  # sll v0,zero,2
    (0x00041080, False),  # sll v0,a0,2 (unknown source)
    (0x00020080, True),   # sll zero,v0,2
    (0x00201080, True),   # reserved rs field, not SLL
    (0x00421021, False),  # addu v0,v0,v0 (no separate index)
    (0x8c800000, True),   # lw zero,0(a0)
])
def test_address_overwrites(isa, overwrite, retained):
    target = 0x400020
    for branch in (0, 0x50850001, 0x45030002):  # BEQL and BC1TL can annul the overwrite
        words = (0x3c020040, branch, overwrite, 0x24430020)
        refs = list(isa._constructions((BASE + i * 4, word) for i, word in enumerate(words)))
        assert ((BASE + 12, target) in refs) == (retained or branch != 0)


def test_return_address_scan(isa):
    # A definition reaches the return slot, but cannot fall through the
    # return. An independent forward edge can reach the slot or bypass it.
    for branch, expected in [(0, False), (0x10800002, True), (0x10800003, True)]:
        words = (0x3c020040, branch, 0, 0x03e00008, 0x24430020, 0x24440024)
        refs = list(isa._constructions((BASE + i * 4, word) for i, word in enumerate(words)))
        assert (BASE + 16, 0x400020) in refs
        assert ((BASE + 20, 0x400024) in refs) == expected
    words = (0x03e00008, 0x3c020040, 0x24430020)
    assert (BASE + 8, 0x400020) in isa._constructions((BASE + i * 4, w) for i, w in enumerate(words))


def test_return_slot_reads_link(isa):
    # JR uses the old RA as its target. The slot can still read it.
    words = (0x3c1f0040, 0x03e00008, 0x27e40020)
    refs = isa._constructions((BASE + i * 4, word) for i, word in enumerate(words))
    assert (BASE + 8, 0x400020) in refs


_TRANSFERS = ("j 0x401234", "jal 0x401234", "jr $31", "jr $25", "jalr $31,$25",
              "jalr $16,$25", "jalr $0,$25", "jr.hb $31", "jalr.hb $31,$25")
_SYSTEM = ("syscall", "break", "ssnop", "ehb", "pause")


def test_transfer_forms(isa, tmp_path):
    source = "\n".join(f"{op}\nmtc1 $4,$f0" for op in _TRANSFERS)
    data = assemble(tmp_path, isa.name, source)
    assert len(data) == 8 * len(_TRANSFERS)
    args, clobbers = _call_state(isa.bits == 64)
    for i, op in enumerate(_TRANSFERS):
        pc = BASE + 8 * i
        insn = isa.disassemble(Image(data), pc)
        dest = Address.absolute(0x401234)
        if op.startswith("j "):
            kind, flows, reads, writes = Kind.BRANCH, [dest], {"pc"}, {"pc"}
        elif op.startswith("jal "):
            kind, flows = Kind.CALL, [dest, Address.absolute(pc + 8)]
            reads, writes = {"pc"} | args, clobbers
        elif op in ("jr $31", "jr.hb $31"):
            kind, flows, reads, writes = Kind.RET, [], {"ra"}, {"pc"}
        elif op in ("jr $25", "jalr $0,$25"):
            kind, flows, reads, writes = Kind.BRANCH, [Address.unknown_local()], {"t9"}, {"pc"}
        else:
            kind, flows = Kind.CALL_INDIRECT, [Address.unknown_nonlocal(), Address.absolute(pc + 8)]
            reads, writes = args, clobbers | ({"s0"} if "$16" in op else set())
        assert insn.type is kind and insn.flows_to == flows, op
        assert isa.decode_flows(Image(data), pc) == DecodedFlow(pc, 8, kind, tuple(flows))
        _check_state(isa, insn, reads | {"a0"}, writes | {"f0"}, op)
        _check_prefixes(isa, insn.original_data)
        if op in ("jr $31", "j 0x401234"):
            assert isa.can_encode(insn, pc + 256)
            moved = isa.relocate_instruction(insn, pc + 256)
            assert moved.original_data == data[8*i:8*i+8] and moved.flows_to == flows
            _check_state(isa, moved, reads | {"a0"}, writes | {"f0"}, op)
        else:
            assert not isa.can_encode(insn, pc + 256)
            with pytest.raises(ValueError):
                isa.relocate_instruction(insn, pc + 256)


def test_system_forms(isa, tmp_path):
    data = assemble(tmp_path, isa.name, "\n".join(_SYSTEM))
    assert len(data) == len(_SYSTEM) * 4
    system = set(gprs(isa.bits == 64)[1:]) | {"hi", "lo", "pc", "memory", "fcsr", "userlocal",
                                          "cp0", "cp2", "reservation"}
    system.update(f"f{i}" for i in range(32))
    for i, op in enumerate(_SYSTEM):
        pc = BASE + i * 4
        item = isa.disassemble(Image(data), pc)
        call = op in ("syscall", "break")
        flows = ([Address.unknown_nonlocal()] if call else []) + [Address.absolute(pc + 4)]
        kind = Kind.CALL_INDIRECT if call else Kind.ARITHMETIC
        assert item.flows_to == flows and item.type is kind
        assert isa.decode_flows(Image(data), pc) == DecodedFlow(pc, 4, kind, tuple(flows))
        _check_state(isa, item, system if call else set(), system if call else set(), op)
        assert item.context_dependent and not isa.can_encode(item, pc + 4)
        with pytest.raises(ValueError):
            isa.relocate_instruction(item, pc + 4)
        _check_prefixes(isa, item.original_data)


def test_fp_slots(isa, tmp_path, monkeypatch):
    corpus = list(fp_cases(isa.bits == 64))
    source = "\n".join(f"jr $ra\n{line}" for line, _, _ in corpus)
    image = Image(assemble(tmp_path, isa.name, source))
    assert len(image.data) == len(corpus) * 8
    expected = []
    for i, (line, reads, writes) in enumerate(corpus):
        pc = BASE + 8 * i
        insn = isa.disassemble(image, pc)
        assert insn.type is Kind.RET and not insn.flows_to, line
        _check_state(isa, insn, {"ra"} | reads, {"pc"} | writes, line)
        assert isa.can_encode(insn, pc + 128)
        moved = isa.relocate_instruction(insn, pc + 128)
        assert moved.original_data == image.data[8*i:8*i+8] and not moved.flows_to
        _check_state(isa, moved, {"ra"} | reads, {"pc"} | writes, line)
        _check_prefixes(isa, insn.original_data)
        expected.append(DecodedFlow(pc, 8, Kind.RET, ()))

    def unexpected_effects(word):
        pytest.fail(f"flow decoding calculated effects for {word:#x}")

    monkeypatch.setattr(isa.state, "effects", unexpected_effects)
    assert [isa.decode_flows(image, item.address) for item in expected] == expected
    assert list(isa.decode_control_flow_range(image, BASE, BASE + len(image.data))) == expected


def test_fp_links_and_indexed_addresses(isa, tmp_path):
    # A conditional GPR move or annulled FP transfer need not overwrite ra.
    for op, allowed in (("movt $ra,$4,$fcc0", False), ("mtc1 $ra,$f0", False),
                        ("mfc1 $ra,$f0", True), ("bc1tl .+8\nmfc1 $ra,$f0", False)):
        data = assemble(tmp_path, isa.name, f"addiu $2,$2,1\n{op}\njr $ra\nnop")
        function = Function("candidate", 0, BASE, len(data))
        Uplifter(isa.name, Image(data)).uplift_function(function)
        block = function.basic_blocks[0]
        assert isa.can_outline_region(function, block, block.instructions, 0, 1) == allowed, op
    for name in ("lwxc1", "ldxc1", "swxc1", "sdxc1"):
        data = assemble(tmp_path, isa.name, f"lui $4,64\nli $5,32\n{name} $f2,$5($4)")
        assert list(isa.iter_address_references(Image(data), BASE, BASE + 12, {BASE + 32})) == [
            (BASE + 8, BASE + 32)
        ]


def test_form_inventory(isa):
    wide = isa.bits == 64
    source = [line for line, _, _ in (*cases(wide), *integer_edges(wide), *bitfields(wide), *fp_cases(wide),
                                     *branches())]
    covered = {line.split()[0] for line in (*source, *_TRANSFERS, *_SYSTEM)}
    covered.update(row.mnemonic for row in MANUAL if row.mnemonic in EXTENDED and row.supported(isa.bits))
    inventory = (Path(__file__).parents[2] / "isa/mips/README.md").read_text()
    section = inventory.split("## Instruction inventory")[1].split("## Reference scans")[0]
    common, extra = section.split("```")[1::2]
    assert covered == set((common + (extra if wide else "")).split())
    # The manuals list B and BAL separately from BEQ and BGEZAL.
    assert covered | {"b", "bal"} == {row.mnemonic for row in MANUAL if row.supported(isa.bits)}


@pytest.mark.parametrize("op", ["movt $5,$4,$fcc0", "movf $5,$4,$fcc7", "movn $5,$4,$6", "movz $5,$4,$6"])
def test_conditional_pointer_copy(isa, tmp_path, op):
    source = f"lui $4,64\nlui $5,65\n{op}\naddiu $5,$5,32\njr $5\nnop"
    image = Image(assemble(tmp_path, isa.name, source))
    assert list(isa.iter_address_references(image, BASE, BASE + 24, {0x400020, 0x410020})) == [
        (BASE + 12, 0x400020), (BASE + 12, 0x410020)
    ]


def test_cache_addresses(isa):
    for word, offset in ((0x4c850085, 32), (0x4c85100d, 32), (0x4c85000f, 35), (0x049f0028, 40)):
        data = b"".join(w.to_bytes(4, isa.byteorder) for w in (0x3c040040, 0x24050023, word))
        assert list(isa.iter_address_references(Image(data), BASE, BASE + 12, {BASE + 32, BASE + 35, BASE + 40})) == [
            (BASE + 8, BASE + offset)
        ]


@pytest.mark.parametrize("word", [0x41442800, 0x41c42800])
def test_shadow_copy(isa, word: int) -> None:
    # The previous shadow set might coincide with the current one.
    data = b"".join(w.to_bytes(4, isa.byteorder) for w in (0x3c040040, 0x3c050041, word, 0x24a50020))
    assert list(isa.iter_address_references(Image(data), BASE, BASE + 16, {0x400020, 0x410020})) == [
        (BASE + 12, 0x400020), (BASE + 12, 0x410020)
    ]
