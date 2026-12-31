"""ARM and Thumb profile-specific instructions, branches and relocation limits."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from capstone import arm
import pytest

from binary.raw import RawBinary, Region
from ir import Address, InstructionType
from isa import create_isa
from isa.armv7a import arm_jump
from isa.cortex_m3.encoding import jump as thumb_jump
from isa.cortex_m3.isa import _valid_cps, _valid_operands
from isa.isa import DecodedFlow
from test.isa.manual_cases import BASE, Expectation, check_encoding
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
    ("vpop {d8,d9}", "fpscr sp mem", "sp d8 d9 fpscr"),
    ("vpop {s1-s4}", "d0 d2 fpscr sp mem", "sp d0 d1 d2 fpscr"),
    ("vcmp.f32 s0,s2", "d0 d1 fpscr", "fpscr"),
    ("vmrs apsr_nzcv,fpscr", "xpsr fpscr", "xpsr fpscr"),
    ("smlsd r0,r1,r2,r3", "r1 r2 r3 xpsr", "r0 xpsr"),
    ("qadd16 r0,r1,r2", "r1 r2", "r0"),
]
_A32 = [
    ("adds r0,r1,r2", "r1 r2 xpsr", "r0 xpsr"),
    ("mov r11,sp", "sp", "r11"),
    ("movw r0,#0x1234", "", "r0"),
    ("movt r0,#0x5678", "r0", "r0"),
    ("mul r0,r1,r2", "r1 r2", "r0"),
    ("rrx r0,r1", "r1 xpsr", "r0"),
    ("swp r0,r1,[r2]", "r1 r2 mem", "r0 mem"),
    ("smulls r0,r1,r2,r3", "r2 r3 xpsr", "r0 r1 xpsr"),
    ("smlals r0,r1,r2,r3", "r0 r1 r2 r3 xpsr", "r0 r1 xpsr"),
    ("str r0,[sp,#8]", "r0 sp", "mem"),
    ("ldr r1,[sp,#16]", "sp mem", "r1"),
    ("push {r4,lr}", "r4 lr sp", "sp mem"),
    ("pop {r4,pc}", "sp mem", "r4 pc sp"),
    ("bx lr", "lr", "pc"),
]


@pytest.mark.parametrize("name,source,reads,writes",
    [(name, *case) for name in _PROFILES for case in _EXTENSIONS] + [("armv7a", *case) for case in _A32])
def test_profile_corpus(tmp_path, name, source, reads, writes):
    """DDI 0406C.c A8.8 and 0403E.e A7.7 with the register aliases in ir.md."""
    isa = create_isa(name)
    raw = _assemble(tmp_path, name, source)
    ret = source in ("bx lr", "pop {r4,pc}")
    kind = InstructionType.RET if ret else InstructionType.ARITHMETIC
    expected = Expectation(raw, kind, "-" if ret else "+", "=",
                           ",".join(sorted(reads.split())) or "-", ",".join(sorted(writes.split())), move=0x800)
    check_encoding(isa, source, raw, expected)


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


@pytest.mark.parametrize(("name", "branch", "width"), [
    ("armv7a", "b", 4), ("armv7a", "bne", 4),
    ("armv7a_thumb", "b.n", 2), ("armv7a_thumb", "bne.w", 4),
    ("cortex_m3", "b.w", 4), ("cortex_m3", "cbz r0,", 2),
])
def test_arm_branch_wrap(tmp_path: Path, name: str, branch: str, width: int) -> None:
    """DDI 0406C.c A8.8.18, .29 and DDI 0403E.e A7.7.12, .21."""
    isa = create_isa(name)
    for start, delta in [(0xffffffe0, 64), (0x20, -64)]:
        if delta < 0 and branch.startswith("cbz"):
            continue  # CBZ has a forward-only displacement.
        target = (start + delta) % (1 << 32)
        raw = _assemble(tmp_path, name, f"{branch} .{delta:+}")
        fixup = _assemble(tmp_path, name, f"{branch} .{delta + 4:+}")
        assert len(raw) == len(fixup) == width
        item = isa.disassemble(Image(raw, start), start)
        assert item.flows_to[0] == Address.absolute(target)
        site = start - 4
        assert isa.can_encode(item, site)
        assert isa.required_length(item, site) == width
        moved = isa.relocate_instruction(item, site)
        assert moved.original_data == fixup and moved.flows_to[0] == Address.absolute(target)
        assert moved == isa.disassemble(Image(fixup, site), site)
        assert isa.set_instruction_target(item, Address.absolute(target + 4)).original_data == fixup
        for invalid in (-4, 1 << 32, target + 1):
            with pytest.raises(ValueError):
                isa.set_instruction_target(item, Address.absolute(invalid))
            damaged = replace(item, flows_to=[Address.absolute(invalid), *item.flows_to[1:]])
            assert not isa.can_encode(damaged, site)
        assert not isa.can_encode(item, 0x80000000)


@pytest.mark.parametrize("name", ["armv7a", "armv7a_thumb", "cortex_m3"])
def test_arm_generated_transfers_are_linear(name: str) -> None:
    isa = create_isa(name)
    call = replace(isa.make_call_instruction(), address=0xffffffe0)
    with pytest.raises(ValueError):
        isa.set_instruction_target(call, Address.absolute(0x20))
    with pytest.raises(ValueError):
        (arm_jump if name == "armv7a" else thumb_jump)(call.address, 0x20)


@pytest.mark.parametrize(("name", "asm", "continues"), [
    ("armv7a", "nop", True), ("armv7a", "bne .+8", True), ("armv7a", "b .+4", False),
    ("cortex_m3", "nop", True), ("cortex_m3", "bne.n .+8", True),
    ("armv7a_thumb", "b.w .+4", False), ("armv7a_thumb", "bl .+8", True),
])
def test_arm_last_instruction_fallthrough(tmp_path: Path, name: str, asm: str, continues: bool) -> None:
    raw = _assemble(tmp_path, name, asm)
    start = (1 << 32) - len(raw)
    isa = create_isa(name)
    item = isa.disassemble(Image(raw, start), start)
    assert item.flows_to[-1] == Address.absolute(0)
    assert isa.fallthrough_target(item) == (0 if continues else None)


def test_thumb_it_last_return_fallthrough() -> None:
    # IT EQ, BX LR. The skipped return resumes at address zero.
    isa = create_isa("cortex_m3")
    image = Image(bytes.fromhex("08bf7047"), 0xfffffffc)
    items = [isa.disassemble(image, address) for address in (0xfffffffc, 0xfffffffe)]
    isa.apply_decode_context(items)
    assert items[-1].flows_to == [Address.absolute(0)]
    assert isa.fallthrough_target(items[-1]) == 0


@pytest.mark.parametrize("raw,target", [
    ("00f002e8", 4), ("00f000e8", 0),  # BLX
    ("00f002f8", 4), ("00f000f8", 0),  # BL
    ("9847", None), ("00df", None),    # BLX r3, SVC
    ("0048", None),                    # LDR literal
])
def test_thumb_wrapped_continuation(raw: str, target: int | None) -> None:
    isa = create_isa("armv7a_thumb")
    data = bytes.fromhex(raw)
    pc = (1 << 32) - len(data)
    image = Image(data, pc)
    for targets in ({0}, {4}, {0, 4}):
        refs = list(isa.iter_control_flow_references(image, pc, pc + 1, targets))
        assert refs == ([(pc, target)] if target in targets else [])


@pytest.mark.parametrize("profile,prefix,encoding,conditional", [
    ("armv7a_thumb", "08bf", "00f007f8", True),
    ("armv7a_thumb", "e8bf", "00f007f8", False),
    ("cortex_m3", "18bf", "00f007f8", True),
    ("cortex_m3", "e8bf", "00f007f8", False),
    ("armv7a_thumb", "", "00f000e8", False),  # BLX
    ("armv7a", "", "010000fa", False),        # BLX
    ("armv7a", "", "0100000b", True),         # BLEQ
])
def test_call_predicate(profile: str, prefix: str, encoding: str, conditional: bool) -> None:
    isa = create_isa(profile)
    image = Image(bytes.fromhex(prefix + encoding), BASE)
    items = [isa.disassemble(image, BASE)]
    if prefix:
        items.append(isa.disassemble(image, BASE + 2))
    isa.apply_decode_context(items)
    call = items[-1]
    assert call.context_dependent
    assert isa.call_may_be_skipped(call) == conditional
    assert ("xpsr" in {r.name for r in call.depends_on}) == conditional


def test_thumb_it_flow_context() -> None:
    """DDI 0406C.c A2.5.2 and A8.8.54. Each mask encodes one to four conditions."""
    isa = create_isa("armv7a_thumb")
    for first in range(15):
        for mask in range(1, 16):
            if first == 14 and mask.bit_count() != 1:
                continue  # IT AL permits only Then slots.
            # After the first slot, the next condition's low bit comes
            # from mask[3], then mask[2], then mask[1], up to the marker.
            count = 4 - next(n for n in range(4) if mask & 1 << n)
            conditions = [first] + [(first & 14) | ((mask >> (4 - i)) & 1) for i in range(1, count)]
            image = Image(bytes([first << 4 | mask, 0xBF]) + bytes.fromhex("aff30080") * (count - 1)
                          + bytes.fromhex("7047"), BASE)
            flow = isa.decode_flows(image, BASE)
            _, state = isa.apply_flow_context(image, flow, 0)
            for i, expected in enumerate(conditions):
                assert state >> 4 == expected
                pc = BASE + 2 + i * 4
                original = isa.decode_flows(image, pc)
                flow, state = isa.apply_flow_context(image, original, state)
                if i + 1 < count:
                    assert flow == original
                else:
                    assert flow.flows_to == (() if expected == 14 else (Address.absolute(pc + 2),))
                    assert not state


@pytest.mark.parametrize(("name", "asm", "offset", "width"), [
    ("armv7a", "ldrh r0,[pc,#{:d}]", 16, 2), ("armv7a", "ldr r1,[pc,#{:d}]", 8, 4),
    ("armv7a", "vldr s2,[pc,#{:d}]", 12, 4), ("armv7a", "add r3,pc,#{:d}", 0, 0),
    ("armv7a", "add r3,pc,#{:d}", 0x80000000, 0),
    ("armv7a_thumb", "ldr.n r0,[pc,#{:d}]", 0, 4),
    ("cortex_m3", "ldr.w r2,[pc,#{:d}]", 12, 4), ("cortex_m3", "adr.w r2,.+{:d}", 16, 0),
])
def test_arm_pc_operand_wrap(tmp_path: Path, name: str, asm: str, offset: int, width: int) -> None:
    """A8.3–4. Data processing uses 32-bit arithmetic. Thumb literals align PC first."""
    isa = create_isa(name)
    first = _assemble(tmp_path, name, asm.format(offset))
    # GAS treats a PC-relative constant as a signed addend. Use the
    # explicit rotation for 0x80000004 = ROR(0x12, 2) (A5.2.4).
    fixup = "add r3,pc,#18,2" if offset == 0x80000000 else asm.format(offset + 4)
    second = _assemble(tmp_path, name, fixup)
    target = offset + (8 if name == "armv7a" else 0 if asm.startswith("adr") else 4)
    for start, raw, site, expected in ((0, first, 0xfffffffc, second), (0xfffffffc, second, 0, first)):
        item = isa.disassemble(Image(raw, start), start)
        assert isa.can_encode(item, site)
        assert isa.required_length(item, site) == len(raw)
        moved = isa.relocate_instruction(item, site)
        assert moved.original_data == expected and moved == isa.disassemble(Image(expected, site), site)
        image = Image(expected, site)
        assert (site, target) in isa.iter_address_references(image, site, site + 1, {target})
        if width:
            assert isa.literal_span(item) == isa.literal_span(moved) == (target, target + width)
            assert not isa.can_encode(item, 0x80000000)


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
    expected = _assemble(tmp_path, isa.name, "sub r3,pc,#8" if adr else mnemonic + "[pc,#-8]")
    assert isa.can_encode(original, 0x1020)
    assert isa.relocate_instruction(original, 0x1020).original_data == expected
    if adr:
        assert isa.can_encode(original, 0x201C)
        assert isa.relocate_instruction(original, 0x201C).original_data == _assemble(tmp_path, isa.name, "movw r3,#0x1020")
    else:
        assert not isa.can_encode(original, 0x201C)


@pytest.mark.parametrize(("word", "reads"), [
    (0xE1A0F001, "r1"),  # MOV pc,r1
    (0xE1A0F10E, "lr"),  # MOV pc,lr,LSL #2
    (0xE12FFF10, "r0"),  # BX r0
])
def test_arm_unknown_jump_is_not_return(word: int, reads: str) -> None:
    """A8.8.27, .94, .104. Each writes PC and uses no PC-relative operand."""
    isa = create_isa("armv7a")
    data = word.to_bytes(4, "little")
    check_encoding(isa, hex(word), data, Expectation(data, InstructionType.BRANCH, "?", "=", reads, "pc", move=4))
    assert not isa.is_outlinable(isa.disassemble(Image(data, BASE), BASE))


@pytest.mark.parametrize("word", [0xE1B0F11E, 0xE12FFF3F, 0xE8B00003, 0xE4900004, 0xE300F000, 0xFFFFFFFF])
def test_arm_illegal_instruction(word):
    with pytest.raises(ValueError):
        create_isa("armv7a").disassemble(Image(word.to_bytes(4, "little")), 0x1000)


@pytest.mark.parametrize("source", ["lda r0,[r1]", "stl r0,[r1]"])
def test_acquire_release_requires_m33_and_preserves_order(tmp_path, source):
    raw = _assemble(tmp_path, "cortex_m33", source)
    isa = create_isa("cortex_m33")
    item = isa.disassemble(Image(raw), 0x1000)
    load = source.startswith("lda")
    assert {s.name for s in item.depends_on} == {"system", "mem", "r1"} | (set() if load else {"r0"})
    assert {s.name for s in item.modifies} == {"system", "r0" if load else "mem"}
    assert not isa.is_outlinable(item) and not isa.can_reorder_across(item)
    assert isa.can_encode(item, 0x2000)
    assert isa.relocate_instruction(item, 0x2000).original_data == raw
    with pytest.raises(ValueError):
        create_isa("cortex_m7").disassemble(Image(raw), 0x1000)


@pytest.mark.parametrize("source", ["sg", "tta r0,r1", "ttat r0,r1", "bxns r1", "blxns r2"])
def test_m33_security_transitions_excluded(tmp_path, source):
    raw = _assemble(tmp_path, "cortex_m33", source)
    with pytest.raises(ValueError):
        create_isa("cortex_m33").disassemble(Image(raw), 0x1000)


@pytest.mark.parametrize("name", ["cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33", "armv7a_thumb"])
def test_arm_target_queries(name: str) -> None:
    """DDI 0553A.e C2.4.213. Only alternate-domain queries require Secure state."""
    isa = create_isa(name)
    registers = [getattr(arm, f"ARM_REG_R{reg}") for reg in range(16)]
    names = [*(f"r{reg}" for reg in range(13)), "sp", "lr", "pc"]
    for rd in range(16):
        for rn in range(16):
            for variant in range(4):
                raw = bytes((0x40 | rn, 0xE8, variant << 6, 0xF0 | rd))
                image = Image(raw)
                if name == "cortex_m33" and variant < 2:
                    # Exercise the operand rule independently. Capstone
                    # already marks SP destinations and PC operands illegal.
                    insn = SimpleNamespace(id=arm.ARM_INS_TTT if variant else arm.ARM_INS_TT, size=4, bytes=raw,
                                           operands=[SimpleNamespace(reg=registers[r]) for r in (rd, rn)])
                    assert _valid_operands(insn, m_class=True) == (rd not in (13, 15) and rn != 15)
                if name != "cortex_m33" or variant >= 2 or rd in (13, 15) or rn == 15:
                    for decode in (isa.disassemble, isa.decode_flows):
                        with pytest.raises(ValueError):
                            decode(image, image.base)
                    continue
                item = isa.disassemble(image, image.base)
                assert {s.name for s in item.depends_on} == {names[rn], "system"}
                assert {s.name for s in item.modifies} == {names[rd]}
                assert not isa.is_outlinable(item) and not isa.can_reorder_across(item)
                assert isa.can_encode(item, 0x2000) and isa.required_length(item, 0x2000) == 4
                assert isa.relocate_instruction(item, 0x2000) == isa.disassemble(Image(raw, 0x2000), 0x2000)


def test_arm_range_and_mapping_edges(tmp_path):
    isa = create_isa("armv7a")
    data = _assemble(tmp_path, isa.name, "bne .+64\nbl .+32\nblx .+18\n.word 0xffffffff")
    image = Image(data)
    expected = [None] * (0x1013 - 0xFFF)
    for pc, kind, dest in ((0x1000, InstructionType.BRANCH, 0x1040),
                           (0x1004, InstructionType.CALL, 0x1024),
                           (0x1008, InstructionType.CALL, 0x101A)):
        expected[pc - 0xFFF] = DecodedFlow(pc, 4, kind, (Address.absolute(dest), Address.absolute(pc + 4)))
    assert list(isa.decode_range(image, 0xFFF, 0x1013)) == expected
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
    assert isa.can_encode(isa.disassemble(data, data.base), 0x1004)
    with pytest.raises(ValueError):
        create_isa("cortex_m4").disassemble(data, data.base)


def test_a32_rotated_constants_and_conditional_link(tmp_path):
    isa = create_isa("armv7a")
    code = _assemble(tmp_path, isa.name, "mov r0,#0x10000\nmvn r1,#0xff\nmovne lr,r1")
    assert list(isa.iter_address_references(Image(code), 0x1000, 0x100C, {0x10000, 0xFFFFFF00})) == [
        (0x1000, 0x10000), (0x1004, 0xFFFFFF00)]
    conditional = isa.disassemble(Image(code), 0x1008)
    assert not conditional.context_dependent and isa.can_encode(conditional, 0x2000)
    assert {s.name for s in conditional.depends_on} == {"r1", "xpsr"}
    assert not isa.is_call_outlinable(conditional)
    assert isa.relocate_instruction(conditional, 0x2000).original_data == code[8:]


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


@pytest.mark.parametrize(("source", "limit", "size"), [
    ("ldrd r0,r1,", 252, 8), ("ldrh r0,", 254, 2), ("ldrsb r0,", 255, 1),
    ("ldrshne r2,", 254, 2), ("ldr pc,", 4092, 4), ("pli ", 4095, 0),
])
def test_a32_literal_fixups(tmp_path: Path, source: str, limit: int, size: int) -> None:
    """A8.8.64, .73, .81, .85, .89, .129 use PC+8 and U:imm12 or U:imm4H:imm4L."""
    isa = create_isa("armv7a")
    for sign in (-1, 1):
        # Keep the effective address congruent to the largest aligned offset.
        offset = sign * limit
        target = 0x8001000 + (offset % 4)
        site = target - 8 - offset
        start = site + sign * 16
        raw = _assemble(tmp_path, isa.name, f"{source}[pc,#{offset - sign * 16}]")
        item = isa.disassemble(Image(raw, start), start)
        assert item.type is (InstructionType.BRANCH if "pc," in source else InstructionType.PC_RELATIVE)
        assert isa.can_encode(item, site) and isa.required_length(item, site) == 4
        moved = isa.relocate_instruction(item, site)
        expected = _assemble(tmp_path, isa.name, f"{source}[pc,#{offset}]")
        assert moved.original_data == expected
        assert isa.literal_span(moved) == ((target, target + size) if size else None)
        assert list(isa.iter_address_references(Image(expected, site), site, site + 1, {target & ~1})) == [
            (site, target & ~1)]
        for bad in (site - sign * 4, site + 2):
            assert not isa.can_encode(item, bad)
            with pytest.raises(ValueError):
                isa.required_length(item, bad)
            with pytest.raises(ValueError):
                isa.relocate_instruction(item, bad)


@pytest.mark.parametrize("source", ("strh r0,", "strd r0,r1,"))
def test_a32_legacy_pc_store_references(tmp_path: Path, source: str) -> None:
    """A8.8 STRH and STRD use split imm8. Keep address scanning conservative."""
    isa = create_isa("armv7a")
    for offset in (-24, 24):
        raw = _assemble(tmp_path, isa.name, f"{source}[pc,#{offset}]")
        image = Image(raw)
        target = image.base + 8 + offset
        assert list(isa.iter_address_references(image, image.base, image.base + 1, {target})) == [
            (image.base, target)]


@pytest.mark.parametrize("name", ("cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33", "armv7a_thumb"))
def test_thumb_literal_pc_is_a_branch(tmp_path: Path, name: str) -> None:
    """A7.7.44 LDR T2 may write PC. The memory access still uses Align(PC,4)."""
    isa = create_isa(name)
    raw = _assemble(tmp_path, name, "ldr.w pc,[pc,#4]")
    for start in (0x1000, 0x1002):
        item = isa.disassemble(Image(raw, start), start)
        assert item.type is InstructionType.BRANCH
        assert not isa.is_outlinable(item)
        for dest in (0x1020, 0x1022):
            assert isa.can_encode(item, dest) and isa.required_length(item, dest) == 4
            moved = isa.relocate_instruction(item, dest)
            assert moved.original_data == _assemble(tmp_path, name, "ldr.w pc,[pc,#-28]")
            assert moved.flows_to == [Address.unknown_local()]
            assert isa.literal_span(moved) == (0x1008, 0x100C)
        assert not isa.can_encode(item, 0x2004)


@pytest.mark.parametrize(("name", "raw"), [
    ("armv7a", "10ff11ee"),  # CP15 Rt == PC, A8.7.
    ("armv7a", "100f14ee"),  # Reserved CP15 CRn == 4.
    ("armv7a", "100d11ee"),  # CP13 is reserved. CP14 selects DBGDRAR.
    *((m, "11ee100f") for m in ("cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33")),
    ("armv7a_thumb", "11ee10df"),  # SP in T1 is unpredictable.
    ("armv7a_thumb", "11ee10ff"),
    ("armv7a_thumb", "60b6"),  # B9.3.1 CPS with no mask.
    ("armv7a_thumb", "aff30086"),  # T2 with no mask.
    ("armv7a_thumb", "aff34186"),  # M == 0 but mode != 0.
    ("armv7a_thumb", "aff34082"),  # Reserved imod == 01.
    ("armv7a_thumb", "aff34087"),  # M == 1 but mode 0 is unallocated (B1-1, B9.1.2).
    ("armv7a_thumb", "aff31187"),  # CPSID T2 with a mode but no interrupt mask.
    ("armv7a_thumb", "aff35181"),  # CPS T2 with A:I:F populated but imod == 00.
    ("armv7a_thumb", "aff35183"),  # Reserved imod with a valid mode.
    ("armv7a_thumb", "aff30181"),  # Unallocated mode.
    *((m, "aff35387") for m in ("cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33")),
    ("armv7a", "00000cf1"),  # B9.3.2. CPSID with no mask.
    ("armv7a", "81000cf1"),  # M == 0 but mode != 0.
    ("armv7a", "800004f1"),  # Reserved imod == 01.
    ("armv7a", "80000ef1"),  # M == 1 with an unallocated mode.
    ("armv7a", "010002f1"),  # CPS #1 also selects an unallocated mode.
])
def test_system_operand_constraints(name: str, raw: str) -> None:
    image = Image(bytes.fromhex(raw))
    isa = create_isa(name)
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError):
            decode(image, image.base)


@pytest.mark.parametrize(("raw", "thumb", "m_class", "valid"), [
    ("72b6", True, True, True), ("70b6", True, True, False),
    ("74b6", True, True, False), ("74b6", True, False, True),
    ("aff35387", True, True, False), ("aff35387", True, False, True),
    ("aff34186", True, False, False),  # T2 M == 0 with nonzero mode.
    ("aff31383", True, False, False),  # T2 imod == 01, M == 1.
    ("81000cf1", False, False, False),  # A1 M == 0 with nonzero mode.
    ("130006f1", False, False, False),  # A1 imod == 01, M == 1.
    ("000000f1", False, False, False),  # A1 neither a mask nor a mode.
])
def test_cps_operand_validation(raw: str, thumb: bool, m_class: bool, valid: bool) -> None:
    # DDI 0403E.e A7.7.29 and DDI 0406C.c B9.3.1–2. Capstone versions
    # can independently filter these encodings before the operand check.
    assert _valid_cps(bytes.fromhex(raw), thumb=thumb, m_class=m_class) == valid


@pytest.mark.parametrize("name", ["armv7a", "armv7a_thumb"])
def test_armv7a_cps_mode_fields(name: str) -> None:
    """DDI 0406C.c B1-1 and B9.3.1–2. Decode even if privileged execution might trap."""
    isa = create_isa(name)
    for mode in range(32):
        for imod, mask in [(0, 0), *((imod, mask) for imod in (2, 3) for mask in range(1, 8))]:
            if name == "armv7a":
                word = 0xf1020000 | imod << 18 | mask << 6 | mode
            else:
                word = 0x8100f3af | imod << 25 | mask << 21 | mode << 16
            raw = word.to_bytes(4, "little")
            if mode in (16, 17, 18, 19, 22, 23, 26, 27, 31):
                case = Expectation(raw, InstructionType.ARITHMETIC, "+", "fixed", "system", "system",
                                   "A change of processor mode may change which register bank is visible.")
                check_encoding(isa, f"CPS mode {mode}, imod {imod}, mask {mask}", raw, case)
                assert isa.disassemble(Image(raw), 0x1000).context_dependent
            else:
                for decode in (isa.disassemble, isa.decode_flows):
                    with pytest.raises(ValueError):
                        decode(Image(raw), 0x1000)


@pytest.mark.parametrize("name", ["armv7a_thumb", "cortex_m3"])
def test_thumb_it_rejects_cps(name: str) -> None:
    """CPS is not permitted in IT, even in the final slot (B9.3.1, A7.7.29)."""
    isa = create_isa(name)
    for raw in (["72b6", "aff35387"] if name == "armv7a_thumb" else ["72b6"]):
        image = Image(bytes.fromhex("08bf" + raw))
        items = [isa.disassemble(image, pc) for pc in (0x1000, 0x1002)]
        with pytest.raises(ValueError, match="CPS.*IT"):
            isa.apply_decode_context(items)


@pytest.mark.parametrize(("name", "source"), [
    ("armv7a", "cps #19"),
    ("armv7a", "msr cpsr_c,r0"),
    ("armv7a_thumb", "msr cpsr_c,r0"),
])
def test_armv7a_mode_changes_require_original_context(tmp_path: Path, name: str, source: str) -> None:
    """DDI 0406C.c B9.3. Writes to CPSR.M can switch the visible bank of registers."""
    isa = create_isa(name)
    raw = _assemble(tmp_path, name, source)
    item = isa.disassemble(Image(raw), 0x1000)
    assert item.context_dependent and not isa.is_outlinable(item)
    assert "system" in {state.name for state in item.modifies}
    assert isa.can_encode(item, 0x1000) and not isa.can_encode(item, 0x1020)
    with pytest.raises(ValueError):
        isa.relocate_instruction(item, 0x1020)


@pytest.mark.parametrize(("name", "source"), [
    ("armv7a", "movs r1,pc"), ("armv7a", "rrx pc,pc"), ("armv7a", "add pc,pc,r1"),
    ("armv7a", "ldr pc,[pc,r1]"), ("armv7a_thumb", "add.n pc,r1"),
    ("cortex_m3", "tbh [r1,r0,lsl #1]"),
])
def test_unadjustable_pc_input_retains_its_address(tmp_path: Path, name: str, source: str) -> None:
    isa = create_isa(name)
    raw = _assemble(tmp_path, name, source)
    item = isa.disassemble(Image(raw), 0x1000)
    assert "pc" in {s.name for s in item.depends_on}
    assert isa.can_encode(item, 0x1000) and not isa.can_encode(item, 0x1020)
    with pytest.raises(ValueError):
        isa.relocate_instruction(item, 0x1020)
