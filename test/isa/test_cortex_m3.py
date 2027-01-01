"""ARMv7-M state, decoding, and in-place relocation with GNU binutils fixtures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

import pytest
from elftools.elf.elffile import ELFFile

from binary.raw import RawBinary, Region
from ir import Address, Function, InstructionType
from isa import create_isa
from isa.cortex_m3.encoding import jump
from isa.isa import DecodedFlow
from uplifter import FunctionExtentError, Uplifter


@dataclass(frozen=True)
class Image:
    data: bytes
    base: int = 0x1000

    def read(self, address: int, length: int) -> bytes:
        offset = address - self.base
        if not 0 <= offset <= offset + length <= len(self.data):
            raise ValueError("unmapped")
        return self.data[offset:offset + length]


def assemble(directory: Path, source: str, cpu: str = "cortex-m3") -> bytes:
    asm, obj = directory / "thumb.s", directory / "thumb.o"
    asm.write_text(".syntax unified\n.thumb\n.text\n" + source)
    subprocess.run(["arm-none-eabi-as", f"-mcpu={cpu}", "-o", obj, asm], check=True, capture_output=True)
    with obj.open("rb") as stream:
        return ELFFile(stream).get_section_by_name(".text").data()


@pytest.mark.parametrize(("source", "reads", "writes"), [
    ("adds r2,r0,r1", {"r0", "r1", "xpsr"}, {"r2", "xpsr"}),
    ("adcs r0,r1", {"r0", "r1", "xpsr"}, {"r0", "xpsr"}),
    ("movt r8,#0x1234", {"r8"}, {"r8"}),
    ("push {r7,lr}", {"r7", "lr", "sp"}, {"sp", "mem"}),
    ("pop {r7,pc}", {"sp", "mem"}, {"r7", "pc", "sp"}),
    ("push.w {r4,r8,lr}", {"r4", "r8", "lr", "sp"}, {"sp", "mem"}),
    ("pop.w {r4,r8,pc}", {"sp", "mem"}, {"r4", "r8", "pc", "sp"}),
    ("ldr.w r4,[r9,r1,lsl #2]", {"r9", "r1", "mem"}, {"r4"}),
    ("str r2,[sp,#16]", {"sp", "r2"}, {"mem"}),
    ("ldrex r0,[r1]", {"r1", "mem"}, {"r0", "reservation"}),
    ("strex r0,r2,[r1]", {"r1", "r2", "reservation"}, {"r0", "mem", "reservation"}),
    ("mrs r0,primask", {"system"}, {"r0"}),
])
def test_state_effects(tmp_path, source, reads, writes):
    isa = create_isa("cortex_m3")
    image = Image(assemble(tmp_path, source))
    instruction = isa.disassemble(image, image.base)
    assert reads == {state.name for state in instruction.depends_on}
    assert writes == {state.name for state in instruction.modifies}
    returns = source.startswith("pop")
    kind = InstructionType.RET if returns else InstructionType.ARITHMETIC
    targets = () if returns else (Address.absolute(image.base + len(image.data)),)
    assert isa.decode_flows(image, image.base) == DecodedFlow(image.base, len(image.data), kind, targets)
    assert instruction.type is kind and instruction.flows_to == list(targets)


@pytest.mark.parametrize("source", ["ldr.w r1,[pc,#64]", "bl .+128", "movw r0,#0x1234", "bx lr"])
def test_rejects_each_proper_prefix(tmp_path, source):
    isa = create_isa("cortex_m3")
    encoding = assemble(tmp_path, source)
    for length in range(len(encoding)):
        with pytest.raises(ValueError):
            isa.disassemble(Image(encoding[:length]), 0x1000)
    with pytest.raises(ValueError, match="halfword aligned"):
        isa.disassemble(Image(encoding), 0x1001)


def test_rejects_arm_state_and_other_cortex_instructions(tmp_path):
    isa = create_isa("cortex_m3")
    for source, cpu in [
        ("sadd16 r0,r1,r2", "cortex-m4"),
        ("lda r0,[r1]", "cortex-m33"),
        ("tt r0,r1", "cortex-m33"),
        ("blx .+0x20", "cortex-a7"),
        ("mrc p15,0,r0,c0,c0,0", "cortex-a7"),
    ]:
        with pytest.raises(ValueError, match="ARMv7-M|ARM state"):
            isa.disassemble(Image(assemble(tmp_path, source, cpu)), 0x1000)
    with pytest.raises(ValueError, match="invalid"):
        isa.disassemble(Image(bytes.fromhex("ff ff ff ff")), 0x1000)


def test_thumb_it_state_does_not_leak_into_independent_decode():
    isa = create_isa("cortex_m3")
    image = Image(bytes.fromhex("08 bf 01 30"))  # IT EQ; ADD r0, #1
    isa.decode_flows(image, image.base)
    instruction = isa.disassemble(image, image.base + 2)
    assert {state.name for state in instruction.modifies} == {"r0", "xpsr"}


@pytest.mark.parametrize("source", ["pop.w {pc}", "pop.w {r4,r8,pc}"])
def test_thumb_pop_alias_is_a_return(tmp_path, source):
    isa = create_isa("cortex_m3")
    image = Image(assemble(tmp_path, source))
    instruction = isa.disassemble(image, image.base)
    assert instruction.type is isa.decode_flows(image, image.base).type is InstructionType.RET
    assert instruction.flows_to == []


@pytest.mark.parametrize("source", ["udf #1", "udf #249", "udf.w #0x1234"])
def test_thumb_udf_traps(tmp_path, source):
    isa = create_isa("cortex_m3")
    image = Image(assemble(tmp_path, source))
    instruction = isa.disassemble(image, image.base)
    assert instruction.type is isa.decode_flows(image, image.base).type is InstructionType.CALL_INDIRECT
    assert instruction.flows_to == [Address.unknown_nonlocal(), Address.absolute(image.base + len(image.data))]
    assert not isa.can_encode(instruction, image.base + 8)


@pytest.mark.parametrize("registers", [
    0x8000,  # Only one register.
    0x8110 | (1 << 5),  # The writeback base is in the register list.
    0x8110 | (1 << 13),  # SP is in the register list.
    0x8110 | (1 << 14),  # LR and PC are both in the register list.
])
def test_thumb_rejects_invalid_wide_ldm_lists(tmp_path, registers):
    isa = create_isa("cortex_m3")
    valid = assemble(tmp_path, "ldmia r5!, {r4,r8,pc}")
    assert int.from_bytes(valid[2:], "little") == 0x8110
    image = Image(valid[:2] + registers.to_bytes(2, "little"))
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError, match="invalid or truncated ARMv7-M"):
            decode(image, image.base)


@pytest.mark.parametrize(("asm", "moved_asm", "target"), [
    ("b.n .+128", "b.n .+126", 0x1080),
    ("b.w .-65536", "b.w .-65538", 0x100000),
    ("beq.n .+128", "beq.n .+126", 0x1080),
    ("beq.w .+0x40000", "beq.w .+0x3fffe", 0x41000),
    ("cbz r0,1f\n.space 20\n1:", "cbz r0,1f\n.space 18\n1:", 0x1016),
    ("bl .+0x100000", "bl .+0xffffe", 0x101000),
])
def test_relocation_matches_gnu_branches(tmp_path, asm, moved_asm, target):
    base = 0x110000 if target == 0x100000 else 0x1000
    isa = create_isa("cortex_m3")
    instruction = isa.disassemble(Image(assemble(tmp_path, asm), base), base)
    assert instruction.flows_to[0] == Address.absolute(target)
    assert isa.can_encode(instruction, base + 2)
    moved = isa.relocate_instruction(instruction, base + 2)
    assert moved.original_data == assemble(tmp_path, moved_asm)[:instruction.length]
    assert moved.length == instruction.length
    assert moved.flows_to[0] == instruction.flows_to[0]
    assert not isa.can_encode(instruction, base + 0x2000000)


@pytest.mark.parametrize(("source", "moved", "address"), [
    ("ldr.n r0,[pc,#32]", "ldr.n r0,[pc,#28]", 0x1004),
    ("ldr.w r9,[pc,#4]", "ldr.w r9,[pc,#-4]", 0x1008),
    ("ldrsb.w r0,[pc,#4]", "ldrsb.w r0,[pc,#-4]", 0x1008),
    ("adr.w r0, .+12", "adr.w r0, .-4", 0x1010),
])
def test_relocation_preserves_aligned_pc_data_address(tmp_path, source, moved, address):
    isa = create_isa("cortex_m3")
    instruction = isa.disassemble(Image(assemble(tmp_path, source)), 0x1000)
    assert instruction.type is InstructionType.PC_RELATIVE
    assert isa.can_encode(instruction, address)
    relocated = isa.relocate_instruction(instruction, address)
    assert relocated.original_data == assemble(tmp_path, moved)
    assert relocated.length == instruction.length
    assert isa.can_encode(instruction, 0x3000) == source.startswith("adr.w")


def test_direct_jump_limit_includes_thumb_pc_bias(tmp_path: Path) -> None:
    isa = create_isa("cortex_m3")
    source = 0x2000000
    lower, upper = isa.jump_displacement_range().destinations(source)
    assert (lower, upper) == (0x1000004, 0x3000002)
    for target in (lower, upper):
        data = jump(source, target)
        assert data == assemble(tmp_path, f"b.w .{target - source:+d}")
        assert isa.decode_flows(Image(data, source), source).flows_to == (Address.absolute(target),)
    for target in (lower - 2, upper + 2, upper - 1):
        with pytest.raises(ValueError):
            jump(source, target)


def test_it_tracks_conditional_return_and_cannot_move_members(tmp_path):
    raw = assemble(tmp_path, "cmp r0,#0\nit eq\nbxeq lr\nmovs r0,#1\nbx lr")
    image = Image(raw)
    uplifter = Uplifter("cortex_m3", image)
    function = Function("test", 0, image.base, len(raw))
    uplifter.uplift_function(function, require_terminator=True)
    returned = function.basic_blocks[0].instructions[-1]
    assert returned.type is InstructionType.RET
    assert returned.flows_to == [Address.absolute(0x1006)]
    assert "xpsr" in {state.name for state in returned.depends_on}
    assert not uplifter.isa.can_encode(returned, 0x2000)
    with pytest.raises(FunctionExtentError, match="ends inside a Thumb IT block"):
        uplifter.uplift_function(Function("incomplete", 0, image.base, 4))


@pytest.mark.parametrize(("asm", "lower", "upper"), [
    ("b.n", -2048, 2046),
    ("bne.n", -256, 254),
    ("b.w", -(1 << 24), (1 << 24) - 2),
    ("bge.w", -(1 << 20), (1 << 20) - 2),
    ("bl", -(1 << 24), (1 << 24) - 2),
    ("cbz r0,", 0, 126),
    ("cbnz r7,", 0, 126),
])
def test_thumb_retargeting_and_moving_at_gnu_displacement_limits(tmp_path, asm, lower, upper):
    isa = create_isa("cortex_m3")
    source, target = 0x08000000, 0x08000040
    original = isa.disassemble(Image(assemble(tmp_path, f"{asm} .+64"), source), source)
    for displacement in (lower, lower + 2, upper - 2, upper):
        relative = displacement + 4
        expected = assemble(tmp_path, f"{asm} .{relative:+d}")
        retargeted = isa.set_instruction_target(original, Address.absolute(source + relative))
        assert retargeted.original_data == expected
        assert retargeted.flows_to[0] == Address.absolute(source + relative)
        site = target - relative
        assert isa.can_encode(original, site)
        assert isa.required_length(original, site) == original.length
        moved = isa.relocate_instruction(original, site)
        assert moved.original_data == expected
        assert moved.flows_to[0] == Address.absolute(target)
        assert moved.length == original.length
    for displacement in (lower - 2, upper + 2):
        relative = displacement + 4
        assert not isa.can_encode(original, target - relative)
        with pytest.raises(ValueError, match="displacement"):
            isa.set_instruction_target(original, Address.absolute(source + relative))
    with pytest.raises(ValueError, match="halfword aligned"):
        isa.set_instruction_target(original, Address.absolute(target + 1))


@pytest.mark.parametrize("mnemonic", ["ldr", "ldrb", "ldrh", "ldrsb", "ldrsh", "pld", "pli"])
def test_wide_literal_relocation_on_both_pc_alignments(tmp_path, mnemonic):
    isa = create_isa("cortex_m3")
    register = "" if mnemonic.startswith("pl") else "r8,"
    size_suffix = "" if not register else ".w"
    asm = f"{mnemonic}{size_suffix} {register}[pc,#40]"
    target = 0x08003000
    instruction = isa.disassemble(Image(assemble(tmp_path, asm), target - 42), target - 42)
    assert instruction.type is InstructionType.PC_RELATIVE
    for offset in (-4092, -4, 0, 4, 4092):
        expected = assemble(tmp_path, f"{mnemonic}{size_suffix} {register}[pc,#{offset}]")
        for residue in (0, 2):
            address = target - 4 - offset + residue
            assert isa.can_encode(instruction, address)
            moved = isa.relocate_instruction(instruction, address)
            assert moved.original_data == expected
            assert moved.length == instruction.length
            references = isa.iter_address_references(Image(expected, address), address, address + 2, {target})
            assert list(references) == [(address, target)]
    for address in (target - 4100, target + 4092):
        assert not isa.can_encode(instruction, address)


def test_thumb_adr_minimizes_only_displacement_and_keeps_original_width(tmp_path):
    isa = create_isa("cortex_m3")
    base, target = 0x08000000, 0x08000040
    instruction = isa.disassemble(Image(assemble(tmp_path, "adr.n r7,.+64"), base), base)
    for offset in (0, 4, 1016, 1020):
        expected = assemble(tmp_path, f"adr.n r7,.+{offset + 4}")
        address = target - offset - 4
        assert isa.can_encode(instruction, address)
        assert isa.relocate_instruction(instruction, address).original_data == expected
    for offset in (-4, 1024):
        assert not isa.can_encode(instruction, target - offset - 4)
    for asm in ("mov.n r7,pc", "tbb [pc,r5]"):
        unsupported = isa.disassemble(Image(assemble(tmp_path, asm), base), base)
        assert not isa.can_encode(unsupported, base + 4), asm
        with pytest.raises(ValueError):
            isa.relocate_instruction(unsupported, base + 4)


def test_thumb_ldrd_literal_relocation_at_both_displacement_limits(tmp_path):
    isa = create_isa("cortex_m3")
    target = 0x08001000
    original = Image(assemble(tmp_path, "ldrd r8,r10,[pc,#0]"), target - 4)
    instruction = isa.disassemble(original, original.base)
    for offset in (-1020, -4, 0, 4, 1020):
        expected = assemble(tmp_path, f"ldrd r8,r10,[pc,#{offset}]")
        for residue in (0, 2):
            address = target - 4 - offset + residue
            assert isa.can_encode(instruction, address)
            assert isa.required_length(instruction, address) == 4
            moved = isa.relocate_instruction(instruction, address)
            assert moved.length == 4
            assert moved.original_data == expected
            assert list(isa.iter_address_references(Image(expected, address), address, address + 1, {target})) == [
                (address, target),
            ]
    for offset in (-1024, 1024):
        assert not isa.can_encode(instruction, target - 4 - offset)


def test_thumb_address_references_survive_split_reads_and_repeated_immediates(tmp_path):
    isa = create_isa("cortex_m3")
    base = 0x08001000
    data = assemble(tmp_path, """
        adr.n r2,.+16
        nop
        movw r2,#0x1041
        movw r3,#0x1041
        movt r2,#0x0800
        movt r3,#0x0800
        ldr.n r0,[pc,#16]
    """)
    path = tmp_path / "thumb.bin"
    path.write_bytes(data)
    binary = RawBinary(path, [
        Region(base, 0, 5, 5), Region(base + 5, 5, 7, 5), Region(base + 12, 12, len(data) - 12, 5),
    ])
    targets = {base + 16, base + 40, base + 64}
    refs = set(isa.iter_address_references(binary, base, base + len(data), targets))
    assert {(base, base + 16), (base + 20, base + 40), (base + 4, base + 64), (base + 8, base + 64)} <= refs
    assert list(isa.iter_address_references(binary, base + 5, base + 12, {base + 64})) == [(base + 8, base + 64)]


@pytest.mark.parametrize("name", ["cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33", "armv7a_thumb"])
def test_thumb_movs_movt_references_across_mappings(tmp_path, name):
    isa = create_isa(name)
    base, target = 0x1000, 0x080000fe
    data = assemble(tmp_path, "movs.n r7,#255; movt r7,#0x0800; bx r7")
    path = tmp_path / "thumb.bin"
    path.write_bytes(data)
    image = RawBinary(path, [Region(base, 0, 2, 5), Region(base + 2, 2, len(data) - 2, 5)])
    targets = {target, target - 2, target + 0x10000}
    assert set(isa.iter_address_references(image, base, base + len(data), targets)) == {
        (base, target), (base + 2, target),
    }
    assert list(isa.iter_address_references(image, base, base + 2, targets)) == [(base, target)]
    assert not list(isa.iter_address_references(image, base - 2, base, {0xfe}))
    assert not list(isa.iter_address_references(Image(data[:5]), base, base + 5, targets))


@pytest.mark.parametrize(("source", "value"), [
    ("movs.n r0,#0", 0),
    ("movs.n r0,#128; mov r7,r0", 128),
    ("movs.n r7,#129; nop", 129),
    ("movs.w r7,#129", 129),
    ("mov.w r8,#0x8000; mov r7,r8", 0x8000),
    ("movs.w r7,#0x00810081", 0x00810081),
    ("movs.w r7,#0x08000800", 0x08000800),  # MOVT leaves the value unchanged.
    ("movs.w r7,#0x81008100", 0x81008100),
    ("movs.w r7,#0x81818181", 0x81818181),
])
def test_thumb_movs_low_half(tmp_path, source, value):
    image = Image(assemble(tmp_path, f"{source}; movt r7,#0x0800"))
    end = image.base + len(image.data)
    low = value & 0xFFFE
    target = 0x08000000 | low
    refs = create_isa("cortex_m3").iter_address_references(image, image.base, end, {value & ~1, low, target})
    assert sorted(refs) == sorted({(image.base, value & ~1), (image.base, target), (end - 4, target)})


@pytest.mark.parametrize("source", [
    "cmp.n r7,#129", "orrs.w r7,r0,#129", ".hword 0xf05f,0x8781",  # Branch encoding.
    ".hword 0xf05f,0x0f81", ".hword 0xf05f,0x0d81",  # PC and SP.
    ".hword 0xf05f,0x1700",  # Invalid repeated zero.
])
def test_thumb_non_movs_does_not_supply_a_low_half(tmp_path, source):
    image = Image(assemble(tmp_path, f"{source}; movt r7,#0x0800"))
    end = image.base + len(image.data)
    refs = create_isa("cortex_m3").iter_address_references(image, image.base, end, {0x08000000, 0x08000080})
    assert not list(refs)


@pytest.mark.parametrize(("pair", "extra", "keep"), [
    ("movw r3,#0x6d00; movt r3,#0x217b", "", False),
    ("movw r3,#0x6d01; movt r3,#0x217b", "", False),
    ("movw r3,#0x6d00; movt r3,#0x217b", "movt r0,#0x217b", True),
    ("movw r3,#0x6d00; movt r0,#0x217b", "", True),
    ("movw r3,#0x6d00; mov r3,r0; movt r3,#0x217b", "", True),
    ("it eq; movweq r3,#0x6d00; movt r3,#0x217b", "", True),
    ("beq 1f; movw r3,#0x6d00; 1: movt r3,#0x217b", "", True),
    ("movw r3,#0x6d00; movt r3,#0x217b; bx r1", "", True),
    ("movw r3,#0x6d00; movt r3,#0x217b; blx r1", "", True),
    ("movw r3,#0x6d00; movt r3,#0x217b", "b.w pair+4", True),
    ("movw r3,#0x6d00; movt r3,#0x217b", "b.w pair+2", True),
    ("movw r3,#0x6d00; movt r3,#0x217b", ".word 0x08000005", True),
    ("movw r3,#0x6d00; movt r3,#0x217b", "adr.w r0,pair+4", True),
    ("movw r3,#0x6d00; movt r3,#0x217b", "movw r0,#5; movt r0,#0x800", True),
    ("movw r3,#0x6d00; movt r3,#0x217b", "movs r0,#5; movt r0,#0x800", True),
])
def test_thumb_movt_requires_a_unique_low_half(tmp_path, pair, extra, keep):
    # Mixing the heap limit and a table pointer keeps an unrelated spare.
    base, live, spare = 0x08000000, 0x217b6d00, 0x217b6e10
    code = assemble(tmp_path, f"{pair}; bx lr")
    data = assemble(tmp_path, f"""
        pair: {pair}; bx lr
        movw r0,#0x6e11
        movt r0,#0x0807
        bx lr
        {extra}
    """)
    path = tmp_path / "thumb.bin"
    path.write_bytes(data + assemble(tmp_path, "bx lr; bx lr"))
    binary = RawBinary(path, [
        Region(base, 0, len(data), 5), Region(live, len(data), 2, 5), Region(spare, len(data) + 2, 2, 5),
    ])
    uplifter = Uplifter("cortex_m3", binary)
    real, decoy = Function("live", -1, live, 2), Function("spare", -1, spare, 2)
    for function in (Function("pair", -1, base, len(code)), real, decoy):
        uplifter.uplift_function(function, require_terminator=True)
    uplifter.build_xrefs()
    assert bool(decoy.incoming_references) is keep
    if not keep:
        assert {ref.from_.value for ref in real.incoming_references} == {base, base + 4}


def test_thumb_movw_can_feed_another_movt_across_a_tail_call(tmp_path):
    base, target = 0x08000000, 0x217b6e10
    data = assemble(tmp_path, """
        movw r0,#0x6e11
        movt r0,#0x0807
        b.n finish
    finish:
        movt r0,#0x217b
        bx lr
        bx lr
    """)
    path = tmp_path / "firmware.bin"
    path.write_bytes(data)
    uplifter = Uplifter("cortex_m3", RawBinary(path, [
        Region(base, 0, 16, 5), Region(target, 16, 2, 5),
    ]))
    live = Function("live", -1, target, 2)
    for function in (Function("load", -1, base, 10), Function("finish", -1, base + 10, 6), live):
        uplifter.uplift_function(function, require_terminator=True)
    uplifter.build_xrefs()
    assert {ref.from_.value for ref in live.incoming_references} == {base, base + 10}


def test_it_context_distinguishes_implicit_and_explicit_flag_updates(tmp_path):
    raw = assemble(tmp_path, """
    cmp r0,#0
    ittte eq
    addeq.n r1,r1,r2
    addseq.w r3,r3,r4
    cmpeq.n r1,r3
    movne.n r5,#1
    bx lr
    """)
    image = Image(raw)
    uplifter = Uplifter("cortex_m3", image)
    function = Function("it_effects", 0, image.base, len(raw))
    uplifter.uplift_function(function, require_terminator=True)
    setup, it, add, adds, compare, move, ret = function.basic_blocks[0].instructions
    assert all(insn.context_dependent for insn in (add, adds, compare, move))
    assert not any(insn.context_dependent for insn in (setup, it, ret))
    assert [set(s.name for s in insn.modifies) for insn in (it, add, adds, compare, move)] == [
        {"xpsr"}, {"r1"}, {"r3", "xpsr"}, {"xpsr"}, {"r5"},
    ]
    assert [set(s.name for s in insn.depends_on) for insn in (it, add, adds, compare, move)] == [
        {"xpsr"}, {"r1", "r2", "xpsr"}, {"r3", "r4", "xpsr"}, {"r1", "r3", "xpsr"}, {"xpsr"},
    ]
    for insn in (it, add, adds, compare, move):
        assert not uplifter.isa.can_encode(insn, 0x2000)


@pytest.mark.parametrize("vector_prefix", ["41fe899f", "71fe4d0f"])
def test_vector_predicate_state_does_not_leak_into_independent_thumb_decode(vector_prefix):
    # A halfword scan can encounter VPT or VPST in data. Capstone remembers
    # its predicate even when the following decode is at an unrelated address.
    isa = create_isa("cortex_m3")
    image = Image(bytes.fromhex(vector_prefix + "6c29 4830 ff48"))
    # DDI 0403E.e A7.7.27, CMP (immediate) T1, 0x296c.
    expected = DecodedFlow(image.base + 4, 2, InstructionType.ARITHMETIC, (Address.absolute(image.base + 6),))
    list(isa.decode_range(image, image.base, image.base + 1))
    assert isa.decode_flows(image, image.base + 4) == expected
