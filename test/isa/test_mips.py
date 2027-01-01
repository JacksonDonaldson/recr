"""Independent assembly, state, relocation and rejection checks for classic MIPS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from ir import Address, AddressKind, Function, Instruction, InstructionType as Kind, StateSpace, StateSpaceKind
from isa import create_isa
from isa.isa import DecodedFlow
from isa.mips import MIPS32ISA
from recr import Hook, _trampoline_at, _trampoline_window
from recompiler.target import MIPS_TARGETS
from test.isa.mips_cases import (
    EXTENDED, FIXED_REASON, MANUAL, bitfields, branches, call_state, cases, fp_cases,
    integer_edges, system_state,
)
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


@pytest.fixture(params=("mips32", "mips32le", "mips64", "mips64le"))
def isa(request: pytest.FixtureRequest) -> MIPS32ISA:
    name = request.param
    decoder = create_isa(name)
    assert isinstance(decoder, MIPS32ISA)
    bits = 64 if "64" in name else 32
    order = "little" if name.endswith("le") else "big"
    assert (decoder.name, decoder.bits, decoder.pointer_size, decoder.byteorder) == (name, bits, bits // 8, order)
    assert TARGETS[name] == "mips" + ("64" if bits == 64 else "") + ("el" if order == "little" else "")
    return decoder


def _states(names: set[str], width: int, access: int) -> set[StateSpace]:
    sizes = {"reservation": 1, "memory": access, "fcsr": 4, "fir": 4}
    sizes.update({f"f{i}": 8 for i in range(32)})
    kinds = {"reservation": StateSpaceKind.FLAG, "fcsr": StateSpaceKind.FLAG, "memory": StateSpaceKind.MEMORY}
    return {StateSpace(kinds.get(name, StateSpaceKind.REGISTER), name, sizes.get(name, width)) for name in names}


_ACCESS_BYTES = {
    name: size for size, forms in (
        (1, "lb lbu sb"), (2, "lh lhu sh"),
        (4, "lw lwu lwl lwr sw swl swr ll sc lwc1 swc1 lwc2 swc2 lwxc1 swxc1"),
        (8, "ld ldl ldr sd sdl sdr lld scd ldc1 sdc1 ldc2 sdc2 ldxc1 sdxc1 luxc1 suxc1"),
    ) for name in forms.split()
}


def _check_state(isa: MIPS32ISA, item: Instruction, reads: set[str], writes: set[str], line: str) -> None:
    # The subject mnemonic identifies the transfer, including a live slot.
    size = _ACCESS_BYTES.get(line.split()[0], 0)
    for states, names in ((item.depends_on, reads), (item.modifies, writes)):
        assert len(set(states)) == len(states), line
        assert set(states) == _states(names, isa.pointer_size, size), line


def _check_prefixes(isa: MIPS32ISA, data: bytes, pc: int = BASE) -> None:
    for length in range(len(data)):
        prefix = Image(data[:length], pc)
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(prefix, pc)


def _refuse(isa: MIPS32ISA, item: Instruction, destination: int, reason: str) -> None:
    assert reason and not isa.can_encode(item, destination), reason
    with pytest.raises(ValueError):
        isa.required_length(item, destination)
    with pytest.raises(ValueError):
        isa.relocate_instruction(item, destination)


def _check_encoding(
    isa: MIPS32ISA, image: Image, flow: DecodedFlow, reads: set[str], writes: set[str],
    label: str, *, reason: str = "", destination: int | None = None, relocated: bytes | None = None,
) -> Instruction:
    """Check manual or assembled words, treating a transfer and slot as one instruction."""
    def decode(source: Image, expected: DecodedFlow) -> Instruction:
        pc = expected.address
        item = isa.disassemble(source, pc)
        assert item.original_data == source.read(pc, expected.length) and not item.flows_from, label
        assert DecodedFlow(item.address, item.length, item.type, tuple(item.flows_to)) == expected, label
        assert isa.decode_flows(source, pc) == expected, label
        assert list(isa.decode_range(source, pc, pc + 1)) == [expected], label
        following = (pc + expected.length) % (1 << isa.bits)
        destinations = sum(t.kind is AddressKind.ABSOLUTE for t in expected.flows_to)
        if expected.type is Kind.RET or expected.type is Kind.BRANCH and destinations < 2:
            following = None
        assert isa.fallthrough_target(item) == following, label
        assert item.context_dependent == bool(reason), (label, reason)
        _check_state(isa, item, reads, writes, label)
        return item

    pc = flow.address
    raw = image.read(pc, flow.length)
    item = decode(image, flow)
    _check_prefixes(isa, raw, pc)
    assert isa.can_encode(item, pc), label
    assert isa.required_length(item, pc) == flow.length, label
    assert isa.relocate_instruction(item, pc) == item, label
    _refuse(isa, item, pc + 2, "MIPS instructions require word alignment.")
    if destination is None:
        destination = pc + 256
    assert pc != destination, label
    if reason:
        _refuse(isa, item, destination, reason)
        return item

    assert isa.can_encode(item, destination), label
    assert isa.required_length(item, destination) == flow.length, label
    moved = isa.relocate_instruction(item, destination)
    expected_bytes = raw if relocated is None else relocated
    assert moved.original_data == expected_bytes and len(expected_bytes) == flow.length, label
    targets = flow.flows_to
    if flow.type in (Kind.NOP, Kind.ARITHMETIC) or flow.type is Kind.BRANCH and len(targets) == 2:
        targets = (*targets[:-1], Address.absolute((destination + flow.length) % (1 << isa.bits)))
    expected = DecodedFlow(destination, flow.length, flow.type, targets)
    assert moved == decode(Image(expected_bytes, destination), expected), label
    return item


@pytest.mark.parametrize("forms", [cases, fp_cases, integer_edges, bitfields], ids=lambda group: group.__name__)
def test_form_corpus(isa, tmp_path, forms):
    corpus = list(forms(isa.bits == 64))
    source = "\n".join(line for line, _, _ in corpus)
    image = Image(assemble(tmp_path, isa.name, source))
    reference = assemble(tmp_path, isa.name, ".space 256\n" + source)[256:]
    assert len(image.data) == len(reference) == len(corpus) * 4
    for i, (line, reads, writes) in enumerate(corpus):
        pc = BASE + 4 * i
        op = line.split()[0]
        kind = Kind.NOP if op == "nop" else Kind.ARITHMETIC
        flow = DecodedFlow(pc, 4, kind, (Address.absolute(pc + 4),))
        assert reference[4*i:4*i+4] == image.read(pc, 4), line
        item = _check_encoding(isa, image, flow, reads, writes, line, reason=FIXED_REASON.get(op, ""))
        if "fcsr" in reads or any(name.startswith("f") and name != "fp" for name in reads | writes):
            assert not isa.is_outlinable(item) and not isa.can_reorder_across(item), line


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
            op = line.split()[0]
            call = op in ("bltzal", "bltzall", "bgezal", "bgezall")
            if call:
                args, clobbers = call_state(wide)
                reads, writes = reads | args, writes | clobbers
            flow = DecodedFlow(pc, 8, Kind.CALL if call else Kind.BRANCH,
                               (Address.absolute(pc + 16), Address.absolute(pc + 8)))
            dest = pc + 16 - delta
            item = _check_encoding(isa, image, flow, reads | slot_reads, writes | slot_writes, line,
                                   reason=FIXED_REASON.get(op, ""), destination=dest,
                                   relocated=reference[8*i:8*i+8])
            if not call:
                beyond = dest + (4 if delta < 0 else -4)
                _refuse(isa, item, beyond, "The offset exceeds the signed 16-bit word displacement.")


def test_jump_region_and_call_link(isa):
    pc = 0x0ffffffc
    target = 0x1ffffffc
    assert isa.jump_displacement_range().destinations(pc) == (0x10000000, target)
    assert isa.jump_displacement_range().sources(target) == (pc, 0x1ffffff8)
    data = (0x0bffffff).to_bytes(4, isa.byteorder) + bytes(4)
    flow = DecodedFlow(pc, 8, Kind.BRANCH, (Address.absolute(target),))
    branch = _check_encoding(isa, Image(data, pc), flow, {"pc"}, {"pc"}, "j", destination=pc + 4)
    _refuse(isa, branch, pc - 4, "J takes the high bits from the region of PC + 4.")
    for bad in (pc, target + 4, target - 1, -4, 1 << isa.bits):
        with pytest.raises(ValueError):
            isa.set_instruction_target(branch, Address.absolute(bad))
    args, clobbers = call_state(isa.bits == 64)
    resume = Address.absolute(pc + 8)
    for word, op, kind, targets, reads, writes in [
        (0x0fffffff, "jal", Kind.CALL, (Address.absolute(target), resume), args | {"pc"}, clobbers),
        (0x0320f809, "jalr", Kind.CALL_INDIRECT, (Address.unknown_nonlocal(), resume), args | {"pc", "t9"}, clobbers),
        (0x03e00008, "jr", Kind.RET, (), {"ra"}, {"pc"}),
        (0x03200008, "jr", Kind.BRANCH, (Address.unknown_local(),), {"t9"}, {"pc"}),
    ]:
        image = Image(word.to_bytes(4, isa.byteorder) + bytes(4), pc)
        _check_encoding(isa, image, DecodedFlow(pc, 8, kind, targets), reads, writes, op,
                        reason=FIXED_REASON.get(op, ""), destination=pc + 4)


@pytest.mark.parametrize("bias", (0, 4))
@pytest.mark.parametrize("backward", (False, True))
def test_wrapped_trampoline_bounds(isa: MIPS32ISA, bias: int, backward: bool) -> None:
    """BEQ and slot reach across zero, while the return jump stays in the entry region."""
    limit = 1 << isa.bits
    target = MIPS_TARGETS[isa.name]
    pc, word = (0x10, 0x1085fff7) if backward else (limit - 0x20, 0x1085000b)
    before = (0x24820001).to_bytes(4, isa.byteorder)[:bias]
    image = Image(before + word.to_bytes(4, isa.byteorder) + bytes(4), pc - bias)
    items = tuple(isa.disassemble(image, address) for address in range(pc - bias, pc + 1, 4))
    hook = Hook("wrapped", image.base, items, b"")
    window = _trampoline_window(hook, isa, target)
    if backward:
        edge = -16 + 131068 - bias
        assert window.bounds == (window.return_bounds[0], edge)
        expected, beyond = 0x10858000, edge + 4
    else:
        edge = limit + 16 - 131072 - bias
        assert window.bounds == (edge, window.return_bounds[1])
        expected, beyond = 0x10857fff, edge - 4
    fragment = _trampoline_at(hook, edge, isa, target)
    assert fragment.data[:hook.size] == before + expected.to_bytes(4, isa.byteorder) + bytes(4)
    with pytest.raises(ValueError, match="cannot encode MIPS transfer"):
        _trampoline_at(hook, beyond, isa, target)


def test_invalid(isa: MIPS32ISA) -> None:
    for word in [0x3c220001, 0x00201000, 0x00201061, 0x18010000, 0x03e00808, 0x03e0f809,
                 0x7c00ffc0, 0x7c0007c4, 0x74000000, 0x42000019, 0x0020000f]:
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(Image(word.to_bytes(4, isa.byteorder) + bytes(4)), BASE)
    for slot in (0x03e00008, 0x10000001, 0x42000018, 0x4200001f, 0x42000020, 0x43ffffe0, 0x00000140):
        image = Image((0x03e00008).to_bytes(4, isa.byteorder) + slot.to_bytes(4, isa.byteorder))
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError, match="delay slot"):
                decode(image, BASE)
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError, match="misaligned"):
            decode(Image(bytes(8)), BASE + 2)
        if isa.bits == 32:
            for wide in (0xdc220000, 0x64020001, 0x00021038, 0x7c21f803):
                with pytest.raises(ValueError):
                    decode(Image(wide.to_bytes(4, isa.byteorder)), BASE)


def test_slot_entry_rejected(isa):
    data = b"".join(w.to_bytes(4, isa.byteorder) for w in (0x10000000, 0, 0x03e00008, 0))
    with pytest.raises(ValueError, match="middle|boundary"):
        Uplifter(isa.name, Image(data)).uplift_function(Function("slot", 0, BASE, len(data)))


@pytest.mark.parametrize("suffix,allowed", [
    ([0x03e00008, 0], False), ([0x03e01025, 0x0100f825], False),
    ([0x0100f825], True), ([0x8fbf0010], True), ([0x0c200000, 0], True),
    ([0x0320f809, 0], True), ([0x0c100001, 0], False),
    ([0x0c200000, 0xc0820000], False), ([0x0320f809, 0x000000c0], False),
    ([0x0c200000, 0x0000000c], False), ([0x0320f809, 0x7000003f], False),
    # PRId is read-only. EBase shares rd=15 but can change before the read.
    ([0x401f7800], True), ([0x401f7801], False), ([0x40027800], False),
    ([0x0c200000, 0x40027800], True), ([0x0c200000, 0x40027801], False),
    ([0x54000001, 0x401f7800], False),  # Annulled, leaving ra live.
    ([0x40826000, 0x401f7800], False),  # A Status write still bars the whole function.
    ([0x54000001, 0x0000000d, 0x0100f825], True),
    ([0x54850001, 0x0000000d, 0x0100f825], False),
    # Overwrite ra before the fixed branch-and-link. BLTZALL zero
    # annuls the slot, but BLTZALL a0 and BLTZAL zero can execute it.
    ([0x0100f825, 0x04120003, 0x0000000c], True),
    ([0x0100f825, 0x04920003, 0x0000000c], False),
    ([0x0100f825, 0x04100003, 0x0000000c], False),
    ([0x50010001, 0x0100f825], False), ([0x0022f80a], False),
    ([0xc0, 0x0100f825], False), ([0x40, 0x0100f825], False), ([15, 0x0100f825], True),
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


def test_code_address_overflow(isa: MIPS32ISA) -> None:
    branch = isa.make_return_instruction()
    for pc in (-4, 1 << isa.bits, (1 << isa.bits) - 4):
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(Image((0x03e00008).to_bytes(4, isa.byteorder) + bytes(4), pc), pc)
        _refuse(isa, branch, pc, "The jump and slot must both fit within the address space.")


def test_last_instruction_fallthrough(isa: MIPS32ISA) -> None:
    # A complete instruction may end exactly at the address-space boundary.
    # An unconditional branch to zero has no implicit continuation there.
    limit = 1 << isa.bits
    zero = Address.absolute(0)
    flow = DecodedFlow(limit - 4, 4, Kind.NOP, (zero,))
    _check_encoding(isa, Image(bytes(4), limit - 4), flow, set(), set(), "nop", destination=limit - 20)
    args, volatile = call_state(isa.bits == 64)
    for word, kind, targets, reads, writes, reason in (
        (0x10000001, Kind.BRANCH, (zero,), {"pc"}, {"pc"}, ""),
        (0x10850003, Kind.BRANCH, (Address.absolute(8), zero), {"a0", "a1", "pc"}, {"pc"}, ""),
        (0x0c000000, Kind.CALL, (Address.absolute(limit - (1 << 28)), zero),
         args | {"pc"}, volatile, FIXED_REASON["jal"]),
    ):
        flow = DecodedFlow(limit - 8, 8, kind, targets)
        data = word.to_bytes(4, isa.byteorder) + bytes(4)
        moved = None if reason else (word + 4).to_bytes(4, isa.byteorder) + bytes(4)
        _check_encoding(isa, Image(data, limit - 8), flow, reads, writes, hex(word),
                        destination=limit - 24, relocated=moved, reason=reason)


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
    args, clobbers = call_state(isa.bits == 64)
    for i, op in enumerate(_TRANSFERS):
        pc = BASE + 8 * i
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
            reads, writes = args | {"pc", "t9"}, clobbers | ({"s0"} if "$16" in op else set())
        reason = "" if op == "jalr $0,$25" else FIXED_REASON.get(op.split()[0], "")
        _check_encoding(isa, Image(data), DecodedFlow(pc, 8, kind, tuple(flows)),
                        reads | {"a0"}, writes | {"f0"}, op, reason=reason)


def test_system_forms(isa, tmp_path):
    data = assemble(tmp_path, isa.name, "\n".join(_SYSTEM))
    assert len(data) == len(_SYSTEM) * 4
    system = system_state(isa.bits == 64)
    for i, op in enumerate(_SYSTEM):
        pc = BASE + i * 4
        call = op in ("syscall", "break")
        flows = ([Address.unknown_nonlocal()] if call else []) + [Address.absolute(pc + 4)]
        kind = Kind.CALL_INDIRECT if call else Kind.ARITHMETIC
        reads = writes = system if call else set()
        if op == "pause":
            reads, writes = {"reservation", "pc"}, {"cp0"}
        _check_encoding(isa, Image(data), DecodedFlow(pc, 4, kind, tuple(flows)),
                        reads, writes, op, reason=FIXED_REASON.get(op, ""), destination=pc + 4)


def test_fp_slots(isa, tmp_path, monkeypatch):
    corpus = list(fp_cases(isa.bits == 64))
    source = "\n".join(f"jr $ra\n{line}" for line, _, _ in corpus)
    image = Image(assemble(tmp_path, isa.name, source))
    assert len(image.data) == len(corpus) * 8
    expected = []
    for i, (line, reads, writes) in enumerate(corpus):
        pc = BASE + 8 * i
        flow = DecodedFlow(pc, 8, Kind.RET, ())
        _check_encoding(isa, image, flow, {"ra"} | reads, {"pc"} | writes, line, destination=pc + 128,
                        reason=FIXED_REASON.get(line.split()[0], ""))
        expected.append(flow)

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
