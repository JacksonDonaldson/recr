"""ARM and Thumb profile-specific instructions, branches and relocation limits."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from binary.raw import RawBinary, Region
from ir import Address, InstructionType
from isa import create_isa
from isa.isa import ISA
from test.isa.test_cortex_m3 import Image, assemble


def _assemble(tmp_path: Path, name: str, source: str) -> bytes:
    state = ".arm" if name == "armv7a" else ".thumb"
    cpu = "cortex-a9" if name.startswith("armv7a") else name.replace("_", "-")
    fpu = "fpv5-d16" if name == "cortex_m7" else "fpv4-sp-d16"
    return assemble(tmp_path, f"{state}\n.fpu {fpu}\n{source}\n", cpu)


_PROFILES = ("cortex_m4", "cortex_m7", "cortex_m33", "armv7a", "armv7a_thumb")
_EXTENSIONS = [
    ("sadd16 r0,r1,r2", "r1 r2 xpsr", "r0 xpsr"),
    ("qadd r0,r1,r2", "r1 r2 xpsr", "r0 xpsr"),
    ("sel r0,r1,r2", "r1 r2 xpsr", "r0"),
    ("vadd.f32 s0,s1,s2", "d0 d1 fpscr", "d0 fpscr"),
    ("vmov s1,r0", "r0 d0 fpscr", "d0 fpscr"),
    ("vstr s1,[r0,#4]", "r0 d0 fpscr", "fpscr mem"),
    ("vpush {d8,d9}", "d8 d9 fpscr sp", "sp fpscr mem"),
    ("vpop {d8,d9}", "d8 d9 fpscr sp mem", "sp d8 d9 fpscr"),
]
_A32 = [
    ("adds r0,r1,r2", "r1 r2 xpsr", "r0 xpsr"),
    ("mov r11,sp", "sp", "r11"),
    ("movw r0,#0x1234", "", "r0"),
    ("movt r0,#0x5678", "r0", "r0"),
    ("mul r0,r1,r2", "r1 r2", "r0"),
    ("str r0,[sp,#8]", "r0 sp", "mem"),
    ("ldr r1,[sp,#16]", "sp mem", "r1"),
    ("push {r4,lr}", "r4 lr sp", "sp mem"),
    ("pop {r4,pc}", "sp mem", "r4 pc sp"),
    ("bx lr", "lr", "pc"),
]


@pytest.mark.parametrize("name,source,reads,writes",
    [(name, *case) for name in _PROFILES for case in _EXTENSIONS] + [("armv7a", *case) for case in _A32])
def test_profile_corpus(tmp_path, name, source, reads, writes):
    isa = create_isa(name)
    raw = _assemble(tmp_path, name, source)
    original = isa.disassemble(Image(raw), 0x1000)
    assert original.original_data == raw and original.length == len(raw)
    assert {s.name for s in original.depends_on} == set(reads.split())
    assert {s.name for s in original.modifies} == set(writes.split())
    ret = source in ("bx lr", "pop {r4,pc}")
    assert original.type is (InstructionType.RET if ret else InstructionType.ARITHMETIC)
    assert original.flows_to == ([] if ret else [Address.absolute(0x1000 + len(raw))])
    assert isa.can_encode(original, 0x1800)
    assert isa.relocate_instruction(original, 0x1800) == replace(
        original, address=0x1800, flows_to=[] if ret else [Address.absolute(0x1800 + len(raw))])
    for end in range(len(raw)):
        with pytest.raises(ValueError):
            isa.decode_flows(Image(raw[:end]), 0x1000)


@pytest.mark.parametrize("mnemonic", ["b", "bne", "bl"])
def test_arm_branch_limits(tmp_path, mnemonic):
    isa = create_isa("armv7a")
    base = 0x08000000
    raw = _assemble(tmp_path, isa.name, f"{mnemonic} .+64")
    instruction = isa.disassemble(Image(raw, base), base)
    assert instruction.flows_to == [Address.absolute(base + 64)] + (
        [] if mnemonic == "b" else [Address.absolute(base + 4)])
    for displacement in (-(1 << 25), (1 << 25) - 4):
        delta = displacement + 8
        expected = _assemble(tmp_path, isa.name, f"{mnemonic} .{delta:+d}")
        assert isa.set_instruction_target(instruction, Address.absolute(base + delta)).original_data == expected
        site = base + 64 - delta
        if mnemonic != "bl":
            assert isa.can_encode(instruction, site)
            assert isa.relocate_instruction(instruction, site).original_data == expected
        else:
            assert not isa.can_encode(instruction, site)
        bad = delta + (4 if delta > 0 else -4)
        with pytest.raises(ValueError, match="out of range"):
            isa.set_instruction_target(instruction, Address.absolute(base + bad))
    with pytest.raises(ValueError, match="word aligned"):
        isa.set_instruction_target(instruction, Address.absolute(base + 2))


@pytest.mark.parametrize("name", _PROFILES)
def test_vldr_literal_limits(tmp_path, name):
    isa = create_isa(name)
    pc = 8 if name == "armv7a" else 4
    target = 0x08001000
    data = _assemble(tmp_path, name, "vldr s1,[pc,#0]")
    original = isa.disassemble(Image(data, target - pc), target - pc)
    assert original.type is InstructionType.PC_RELATIVE
    for offset in (-1020, 4, 1020):
        site = target - pc - offset
        expected = _assemble(tmp_path, name, f"vldr s1,[pc,#{offset}]")
        assert isa.can_encode(original, site)
        assert isa.relocate_instruction(original, site).original_data == expected
        assert list(isa.iter_address_references(Image(expected, site), site, site + 1, {target})) == [(site, target)]
    for offset in (-1024, 1024):
        assert not isa.can_encode(original, target - pc - offset)


@pytest.mark.parametrize("mnemonic", ["ldr r0,", "ldrb r2,", "add r3,", "ldrd r0,r1,", "ldrsh r1,"])
def test_arm_pc_data(tmp_path, mnemonic):
    isa = create_isa("armv7a")
    adr = mnemonic.startswith("add")
    raw = _assemble(tmp_path, isa.name, mnemonic + ("pc,#24" if adr else "[pc,#24]"))
    original = isa.disassemble(Image(raw), 0x1000)
    assert original.type is InstructionType.PC_RELATIVE
    assert list(isa.iter_address_references(Image(raw), 0x1000, 0x1001, {0x1020})) == [(0x1000, 0x1020)]
    if mnemonic.startswith(("ldrd", "ldrsh")):
        assert not isa.can_encode(original, 0x1020)
    else:
        expected = _assemble(tmp_path, isa.name, "sub r3,pc,#8" if adr else mnemonic + "[pc,#-8]")
        assert isa.can_encode(original, 0x1020)
        assert isa.relocate_instruction(original, 0x1020).original_data == expected
        assert not isa.can_encode(original, 0x201C)


@pytest.mark.parametrize("word", [0xE3A0F00D, 0xE1A0F10E, 0xE12FFF10])
def test_arm_unknown_jump_is_not_return(word):
    isa = create_isa("armv7a")
    item = isa.disassemble(Image(word.to_bytes(4, "little")), 0x1000)
    assert item.type is InstructionType.BRANCH and item.flows_to == [Address.unknown_local()]
    assert not isa.can_encode(item, 0x1004)


@pytest.mark.parametrize("word", [0xE1B0F00E, 0xE12FFF3F, 0xE8B00003, 0xE4900004, 0xE300F000, 0xFFFFFFFF])
def test_arm_illegal_or_exception_return(word):
    with pytest.raises(ValueError):
        create_isa("armv7a").disassemble(Image(word.to_bytes(4, "little")), 0x1000)


@pytest.mark.parametrize("source", ["lda r0,[r1]", "stl r0,[r1]"])
def test_acquire_release_requires_m33_and_stays_fixed(tmp_path, source):
    raw = _assemble(tmp_path, "cortex_m33", source)
    isa = create_isa("cortex_m33")
    item = isa.disassemble(Image(raw), 0x1000)
    assert {"system", "mem"} <= {s.name for s in item.depends_on}
    assert not isa.is_outlinable(item) and not isa.can_encode(item, 0x2000)
    with pytest.raises(ValueError):
        create_isa("cortex_m7").disassemble(Image(raw), 0x1000)


@pytest.mark.parametrize("source", ["sg", "tt r0,r1", "bxns r1", "blxns r2"])
def test_m33_security_transitions_excluded(tmp_path, source):
    raw = _assemble(tmp_path, "cortex_m33", source)
    with pytest.raises(ValueError):
        create_isa("cortex_m33").disassemble(Image(raw), 0x1000)


def test_arm_range_and_mapping_edges(tmp_path):
    isa = create_isa("armv7a")
    data = _assemble(tmp_path, isa.name, "bne .+64\nbl .+32\nblx .+18\n.word 0xffffffff")
    image = Image(data)
    assert list(isa.decode_range(image, 0xFFF, 0x1013)) == list(ISA.decode_range(isa, image, 0xFFF, 0x1013))
    targets = {0x1004, 0x1040, 0x1024, 0x101A}
    assert list(isa.iter_control_flow_references(image, 0xFFF, 0x1009, targets)) == [
        (0x1000, 0x1040), (0x1000, 0x1004), (0x1004, 0x1024), (0x1008, 0x101A)]


@pytest.mark.parametrize("name", ["cortex_m4", "cortex_m7", "cortex_m33"])
def test_fp_register_bank(name):
    isa = create_isa(name)
    isa.disassemble(Image(bytes.fromhex("90ed00fb")), 0x1000)  # VLDR D15,[R0]
    with pytest.raises(ValueError):
        isa.disassemble(Image(bytes.fromhex("d0ed000b")), 0x1000)  # VLDR D16,[R0]


def test_m7_double_and_m33_stack_limit(tmp_path):
    raw = _assemble(tmp_path, "cortex_m7", "vadd.f64 d0,d1,d2")
    create_isa("cortex_m7").disassemble(Image(raw), 0x1000)
    for name in ("cortex_m4", "cortex_m33"):
        with pytest.raises(ValueError):
            create_isa(name).disassemble(Image(raw), 0x1000)
    data = Image(bytes.fromhex("eff30a80"))
    isa = create_isa("cortex_m33")
    assert not isa.can_encode(isa.disassemble(data, data.base), 0x1004)
    with pytest.raises(ValueError):
        create_isa("cortex_m4").disassemble(data, data.base)


def test_a32_rotated_constants_and_conditional_link(tmp_path):
    isa = create_isa("armv7a")
    code = _assemble(tmp_path, isa.name, "mov r0,#0x10000\nmvn r1,#0xff\nmovne lr,r1")
    assert list(isa.iter_address_references(Image(code), 0x1000, 0x100C, {0x10000, 0xFFFFFF00})) == [
        (0x1000, 0x10000), (0x1004, 0xFFFFFF00)]
    conditional = isa.disassemble(Image(code), 0x1008)
    assert conditional.context_dependent and not isa.can_encode(conditional, 0x2000)


@pytest.mark.parametrize(("source", "value"), [
    ("mov r3,#128", 0x80),
    ("movs r3,#129; nop", 0x81),
    ("movne r3,#0x8100", 0x8100),
    ("mov r1,#0x40000020; mov r3,r1", 0x40000020),
    ("mvn r3,#0xff", 0xffffff00),
    ("mov r3,#0", 0),
    ("mov r3,#128; bl .+64", 0x80),
    ("mov r3,#128; .word 0xffffffff", 0x80),
    ("mov r3,#0x80; .rept 16\nadd r3,r3,#0\n.endr\n", 0x80),
])
def test_a32_movt_low_half(tmp_path: Path, source: str, value: int) -> None:
    isa = create_isa("armv7a")
    data = _assemble(tmp_path, isa.name, f"{source}; movt r3,#0x800; blx r3")
    image = Image(data)
    target = 0x08000000 | (value & 0xfffe)
    targets = {value & ~1, target, target + 4, target + 0x10000}
    refs = isa.iter_address_references(image, image.base, image.base + len(data), targets)
    assert sorted(refs) == sorted([(image.base, value & ~1), (image.base, target)])


def test_a32_movt_across_mappings(tmp_path: Path) -> None:
    isa = create_isa("armv7a")
    base, target = 0x1000, 0x08000080
    data = _assemble(tmp_path, isa.name, "mov r3,#128; movt r3,#0x800; bx r3")
    path = tmp_path / "arm.bin"
    path.write_bytes(data)
    image = RawBinary(path, [Region(base, 0, 2, 5), Region(base + 2, 2, len(data) - 2, 5)])
    assert list(isa.iter_address_references(image, base, base + 2, {target})) == [(base, target)]
    assert not list(isa.iter_address_references(image, base + 2, base + len(data), {target}))
    assert not list(isa.iter_address_references(Image(data[:7]), base, base + 7, {target}))


def test_a32_movt_in_another_mapping_tracks_image_changes(tmp_path: Path) -> None:
    isa = create_isa("armv7a")
    base, target = 0x1000, 0x08000080
    path = tmp_path / "split.bin"
    path.write_bytes(_assemble(tmp_path, isa.name, "mov r3,#128; b .+0xffc; movt r3,#0x800; bx r3"))
    regions = [Region(base, 0, 8, 5), Region(0x2000, 8, 8, 5)]
    image = RawBinary(path, regions)
    other = RawBinary(path, regions)
    alternate = 0x18010080
    targets = {target, alternate}
    assert list(isa.iter_address_references(image, base, base + 8, targets)) == [(base, target)]
    image.write(0x2000, _assemble(tmp_path, isa.name, "movt r3,#0x1801"))
    assert list(isa.iter_address_references(image, base, base + 8, targets)) == [(base, alternate)]
    other.write(0x2000, _assemble(tmp_path, isa.name, "nop"))
    assert not list(isa.iter_address_references(other, base, base + 8, targets))


@pytest.mark.parametrize(("taken", "fallthrough", "keep"), [
    ("sub r3,fp,#16", "mvn r3,#33", False),
    ("sub r3,fp,#16", "mvneq r3,#33", True),
    ("sub r3,r3,#0", "mvn r3,#33", True),
    ("mov r2,r3; mov r3,#0; mov r3,r2", "mvn r3,#33", True),
    ("orr r3,r1,r2,lsl r3", "mvn r3,#33", True),
    ("sub r3,fp,#16", "add r3,r3,#0", True),
])
def test_a32_movt_reused_low_half(tmp_path: Path, taken: str, fallthrough: str, keep: bool) -> None:
    # An immediate mask can share its low half with a code address. A second
    # MOVT can reuse it unless both paths unconditionally replace the register.
    isa = create_isa("armv7a")
    data = _assemble(tmp_path, isa.name, f"""
        mov r3,#0xbf00
        movt r3,#0x1fff
        movt r4,#0x801
        and r3,r3,r2
        cmp r0,#0
        beq 1f
        {fallthrough}
        b 2f
    1:  {taken}
    2:  movt r3,#0x801
        bx r3
    """)
    mask, target = 0x1fffbf00, 0x0801bf00
    image = Image(data)
    refs = isa.iter_address_references(image, image.base, image.base + len(data), {mask, target})
    expected = {mask, target} if keep else {mask}
    assert sorted(refs) == sorted((image.base, value) for value in expected)


def test_thumb_blx_calls_arm_and_stays_fixed(tmp_path):
    raw = _assemble(tmp_path, "armv7a_thumb", "blx .+16")
    isa = create_isa("armv7a_thumb")
    image = Image(raw, 0x1002)
    item = isa.disassemble(image, image.base)
    assert item.type is InstructionType.CALL and item.flows_to == [Address.absolute(0x1010), Address.absolute(0x1006)]
    assert not isa.can_encode(item, 0x1008)
    assert list(isa.iter_control_flow_references(image, image.base, image.base + 1, {0x1010})) == [(0x1002, 0x1010)]
