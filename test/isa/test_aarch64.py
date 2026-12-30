"""A64 corpus state, flow, malformed input, and assembler relocation checks."""

from __future__ import annotations

from dataclasses import dataclass, replace
from random import Random

import pytest

from ir import Address, InstructionType as Kind, StateSpaceKind
from isa import create_isa
from isa.aarch64 import AArch64ISA
from isa.isa import DecodedFlow
from test.aarch64_toolchain import build, section
from test.isa.aarch64_cases import FORM_CASES


BASE = 0x400000
# Instruction, depends_on, modifies. W and SIMD views alias the full register.
STATE_CASES = [
    ("nop", "", ""),
    ("mov w0, wzr", "", "x0"),
    ("mov x1, xzr", "", "x1"),
    ("mov x2, sp", "sp", "x2"),
    ("mov wsp, w0", "x0", "sp"),
    ("movz x8, #0xfede, lsl #48", "", "x8"),
    ("movn w9, #1", "", "x9"),
    ("movk x10, #0x101, lsl #32", "x10", "x10"),
    ("movk w11, #0xff, lsl #16", "x11", "x11"),
    ("movk w8, #8, lsl #16", "x8", "x8"),
    ("movk x0, #0xc8a0, lsl #32", "x0", "x0"),
    ("add w0, w1, w2, lsl #4", "x1 x2", "x0"),
    ("add x0, sp, w1, uxtw #3", "sp x1", "x0"),
    ("sub sp, sp, #48", "sp", "sp"),
    ("adds x6, x7, #2", "x7", "x6 nzcv"),
    ("subs wzr, w4, #2", "x4", "nzcv"),
    ("cmp x0, x1", "x0 x1", "nzcv"),
    ("cmn w2, w3", "x2 x3", "nzcv"),
    ("tst x16, #0xff", "x16", "nzcv"),
    ("adc x0, x2, x1", "x1 x2 nzcv", "x0"),
    ("adcs x0, x1, x2", "x1 x2 nzcv", "x0 nzcv"),
    ("sbc w0, w1, w2", "x1 x2 nzcv", "x0"),
    ("ngcs x0, x1", "x1 nzcv", "x0 nzcv"),
    ("ccmp x1, x2, #8, gt", "x1 x2 nzcv", "nzcv"),
    ("csel w18, w2, w4, mi", "x2 x4 nzcv", "x18"),
    ("cset x29, lo", "nzcv", "x29"),
    ("eor x0, x1, x2, ror #5", "x1 x2", "x0"),
    ("and w10, w11, #0x7fffffff", "x11", "x10"),
    ("mvn x5, x4", "x4", "x5"),
    ("lsl w5, w4, #31", "x4", "x5"),
    ("asr x3, x2, x1", "x1 x2", "x3"),
    ("extr x3, x2, x1, #63", "x1 x2", "x3"),
    ("ubfx x14, x15, #5, #59", "x15", "x14"),
    ("bfi x14, x15, #5, #59", "x14 x15", "x14"),
    ("bfi w1, w1, #8, #8", "x1", "x1"),
    ("rbit w0, w2", "x2", "x0"),
    ("rev32 x0, x2", "x2", "x0"),
    ("clz x0, x2", "x2", "x0"),
    ("sdiv w0, w1, w2", "x1 x2", "x0"),
    ("udiv x0, x1, x2", "x1 x2", "x0"),
    ("madd x0, x1, x2, x3", "x1 x2 x3", "x0"),
    ("smsubl x0, w1, w2, x3", "x1 x2 x3", "x0"),
    ("umulh x0, x1, x2", "x1 x2", "x0"),
    ("crc32cx w0, w1, x2", "x1 x2", "x0"),
    ("ldr x3, [sp, #24]", "sp mem", "x3"),
    ("ldrsh x3, [x2, w1, uxtw #1]", "x1 x2 mem", "x3"),
    ("ldrb wzr, [x2]", "x2 mem", ""),
    ("ldrsw x3, [x2, #-12]!", "x2 mem", "x2 x3"),
    ("ldur x3, [x2, #-12]", "x2 mem", "x3"),
    ("ldr w3, [x2], #12", "x2 mem", "x2 x3"),
    ("ldp x29, x30, [sp], #16", "sp mem", "sp x29 x30"),
    ("ldpsw x5, x6, [x7, #4]", "x7 mem", "x5 x6"),
    ("ldnp w5, w6, [x7, #4]", "x7 mem", "x5 x6"),
    ("ldar x3, [x2]", "x2 mem", "x3"),
    ("ldtrh w3, [x2, #-9]", "x2 mem", "x3"),
    ("str wzr, [sp]", "sp", "mem"),
    ("strb w3, [x2, w1, sxtw]", "x1 x2 x3", "mem"),
    ("str x1, [x2, #8]!", "x1 x2", "x2 mem"),
    ("str x1, [x2], #8", "x1 x2", "x2 mem"),
    ("stp x29, x30, [sp, #-16]!", "sp x29 x30", "sp mem"),
    ("stur q3, [x2, #-12]", "x2 v3", "mem"),
    ("stlr w3, [x2]", "x2 x3", "mem"),
    ("prfm pldl1keep, [x2, #24]", "x2 mem", ""),
    ("ldr q0, [x2, #32]", "x2 mem", "v0"),
    ("ld1 {v1.16b, v2.16b}, [x3], #32", "x3 mem", "x3 v1 v2"),
    ("st2 {v1.4s, v2.4s}, [x3], x4", "v1 v2 x3 x4", "x3 mem"),
    ("ld1 {v3.h}[4], [x2]", "v3 x2 mem", "v3"),
    ("ldxr w3, [x2]", "x2 mem", "x3 reservation"),
    ("ldaxp x3, x4, [x2]", "x2 mem", "x3 x4 reservation"),
    ("stlxr w1, w3, [x2]", "x3 x2 reservation", "x1 mem reservation"),
    ("stxp w1, x3, x4, [x2]", "x2 x3 x4 reservation", "x1 mem reservation"),
    ("clrex", "", "reservation"),
    ("casal x3, x4, [x2]", "x2 x3 x4 mem", "x3 mem"),
    ("cas x5, x1, [x5]", "x1 x5 mem", "x5 mem"),
    ("swp x3, x4, [x2]", "x2 x3 mem", "x4 mem"),
    ("ldaddal w3, w4, [x2]", "x2 x3 mem", "x4 mem"),
    ("stadd w3, [x2]", "x2 x3 mem", "mem"),
    ("fadd d0, d1, d2", "v1 v2 fpstate", "v0 fpstate"),
    ("fdiv s0, s1, s2", "v1 v2 fpstate", "v0 fpstate"),
    ("fcmpe d5, #0.0", "v5 fpstate", "nzcv fpstate"),
    ("fcvtzs w0, d1", "v1 fpstate", "x0 fpstate"),
    ("scvtf d1, x0", "x0 fpstate", "v1 fpstate"),
    ("add v0.4s, v1.4s, v2.4s", "v1 v2", "v0"),
    ("eor v0.16b, v1.16b, v2.16b", "v1 v2", "v0"),
    ("ext v0.16b, v1.16b, v2.16b, #9", "v1 v2", "v0"),
    ("dup v0.4s, w2", "x2", "v0"),
    ("umov w1, v2.b[7]", "v2", "x1"),
    ("ins v0.d[1], x3", "v0 x3", "v0"),
    ("mla v0.4s, v1.4s, v2.s[3]", "v0 v1 v2", "v0"),
    ("tbl v0.16b, {v2.16b, v3.16b}, v4.16b", "v2 v3 v4", "v0"),
    ("aese v0.16b, v1.16b", "v0 v1", "v0"),
    ("mrs x3, nzcv", "nzcv", "x3"),
    ("msr nzcv, x3", "x3", "nzcv"),
    ("mrs x3, fpsr", "fpstate", "x3"),
    ("msr fpcr, x3", "fpstate x3", "fpstate"),
    ("mrs x3, tpidr_el0", "system", "x3"),
    ("dmb ish", "mem system", "mem system"),
    ("dsb sy", "mem system", "mem system"),
    ("isb", "mem system", "mem system"),
    ("paciasp", "sp x30 system", "x30"),
    ("bti c", "", ""),
    ("ret", "x30", "pc"),
    ("ret x3", "x3", "pc"),
    ("retaa", "x30 sp system", "pc"),
    ("br x3", "x3", "pc"),
    ("braa x3, x5", "x3 x5 system", "pc"),
]

FORM_OFFSETS = {}
for family, cases in FORM_CASES.items():
    FORM_OFFSETS[family] = len(STATE_CASES) * 4
    STATE_CASES.extend(cases)

RELATIVE_FORMS = [
    ("b", Kind.BRANCH, 26, 4, "pc", "pc", False),
    ("bl", Kind.CALL, 26, 4, None, None, True),
    *((f"b.{condition}", Kind.BRANCH, 19, 4, "pc nzcv", "pc", True)
      for condition in ("eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le")),
    ("b.al", Kind.BRANCH, 19, 4, "pc", "pc", False),
    ("b.nv", Kind.BRANCH, 19, 4, "pc", "pc", False),
    ("cbz w5,", Kind.BRANCH, 19, 4, "pc x5", "pc", True),
    ("cbz x5,", Kind.BRANCH, 19, 4, "pc x5", "pc", True),
    ("cbnz w6,", Kind.BRANCH, 19, 4, "pc x6", "pc", True),
    ("cbnz x6,", Kind.BRANCH, 19, 4, "pc x6", "pc", True),
    ("tbz w10, #0,", Kind.BRANCH, 14, 4, "pc x10", "pc", True),
    ("tbz x10, #63,", Kind.BRANCH, 14, 4, "pc x10", "pc", True),
    ("tbnz w11, #31,", Kind.BRANCH, 14, 4, "pc x11", "pc", True),
    ("tbnz x11, #32,", Kind.BRANCH, 14, 4, "pc x11", "pc", True),
    ("adr x4,", Kind.PC_RELATIVE, 21, 1, "pc", "x4", True),
    ("adrp x5,", Kind.PC_RELATIVE, 21, 4096, "pc", "x5", True),
    ("ldr w7,", Kind.PC_RELATIVE, 19, 4, "pc mem", "x7", True),
    ("ldr x7,", Kind.PC_RELATIVE, 19, 4, "pc mem", "x7", True),
    ("ldrsw x7,", Kind.PC_RELATIVE, 19, 4, "pc mem", "x7", True),
    ("ldr s8,", Kind.PC_RELATIVE, 19, 4, "pc mem", "v8", True),
    ("ldr d8,", Kind.PC_RELATIVE, 19, 4, "pc mem", "v8", True),
    ("ldr q8,", Kind.PC_RELATIVE, 19, 4, "pc mem", "v8", True),
    ("prfm pldl1keep,", Kind.PC_RELATIVE, 19, 4, "pc mem", "", True),
]

CALL_INPUTS = {"sp", "mem", "fpstate", "x18", *(f"x{i}" for i in range(9)), *(f"v{i}" for i in range(8))}
CALL_CLOBBERS = {"pc", "x30", "nzcv", "mem", "fpstate", "reservation",
                 *(f"x{i}" for i in range(19)), *(f"v{i}" for i in range(32))}


@dataclass
class Image:
    data: bytes
    start: int = BASE

    def read(self, address: int, length: int) -> bytes:
        offset = address - self.start
        if not 0 <= offset <= len(self.data) - length:
            raise ValueError("read outside fixture")
        return self.data[offset:offset + length]


@pytest.fixture(scope="module")
def isa():
    return create_isa("aarch64")


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    directory = tmp_path_factory.mktemp("a64-corpus")
    assembly = ".text\n" + "\n".join(instruction for instruction, _, _ in STATE_CASES)
    data = section(build(directory, assembly, "corpus.o", "-c"))
    assert len(data) == 4 * len(STATE_CASES)
    return Image(data)


def test_state_corpus_covers_form_inventory(corpus):
    expected_counts = {
        "data processing": 284,
        "single transfers": 197,
        "pair transfers": 54,
        "exclusive transfers": 24,
        "atomic transfers": 232,
        "vector structures": 318,
        "vector lanes and broadcasts": 288,
    }
    assert FORM_CASES.keys() == expected_counts.keys()
    assemblies = {assembly for assembly, _, _ in STATE_CASES}
    assert len(assemblies) == len(STATE_CASES)
    for family, count in expected_counts.items():
        assert len(FORM_CASES[family]) == count, family
        start = FORM_OFFSETS[family]
        assert len({corpus.data[index:index + 4] for index in range(start, start + count * 4, 4)}) == count, family


def state_corpus_flow(assembly: str, source: int) -> DecodedFlow:
    """DDI 0602 branch-register and sequential instructions in STATE_CASES."""
    opcode = assembly.split()[0]
    if opcode in ("ret", "retaa"):
        kind, flows = Kind.RET, ()
    elif opcode in ("br", "braa"):
        kind, flows = Kind.BRANCH, (Address.unknown_local(),)
    else:
        kind = Kind.NOP if opcode == "nop" else Kind.ARITHMETIC
        flows = (Address.absolute(source + 4),)
    return DecodedFlow(source, 4, kind, flows)


@pytest.mark.parametrize("index", range(len(STATE_CASES)), ids=[case[0] for case in STATE_CASES])
def test_state_corpus(isa, corpus, index):
    assembly, depends, modifies = STATE_CASES[index]
    source = BASE + index * 4
    instruction = isa.disassemble(corpus, source)
    assert instruction.length == 4
    assert instruction.original_data == corpus.read(source, 4)
    expected = state_corpus_flow(assembly, source)
    assert instruction.type is expected.type
    assert instruction.flows_to == list(expected.flows_to)
    assert isa.decode_flows(corpus, source) == expected
    assert {state.name for state in instruction.depends_on} == set(depends.split())
    assert {state.name for state in instruction.modifies} == set(modifies.split())
    for state in (*instruction.depends_on, *instruction.modifies):
        if state.name.startswith("v"):
            assert (state.kind, state.size) == (StateSpaceKind.REGISTER, 16)
        elif state.name == "mem":
            assert (state.kind, state.size) == (StateSpaceKind.MEMORY, 0)
        elif state.name == "nzcv":
            assert (state.kind, state.size) == (StateSpaceKind.FLAG, 4)
        else:
            assert (state.kind, state.size) == (StateSpaceKind.REGISTER, 8)


def test_state_corpus_relocation(isa: AArch64ISA, corpus: Image) -> None:
    for index, (assembly, depends, modifies) in enumerate(STATE_CASES):
        source = corpus.start + index * 4
        address = source + 0x1000
        instruction = isa.disassemble(corpus, source)
        opcode = assembly.split()[0]
        exclusive_transfer = opcode != "clrex" and "reservation" in (*depends.split(), *modifies.split())
        assert isa.can_encode(instruction, source), assembly
        assert isa.required_length(instruction, source) == 4, assembly
        assert isa.relocate_instruction(instruction, source) == instruction, assembly
        # The only system register operands here are NZCV, TPIDR_EL0,
        # FPCR and FPSR. The same execution level and register bank apply.
        if opcode in {"bti", "paciasp", "retaa", "braa"} or exclusive_transfer:
            assert not isa.can_encode(instruction, address), assembly
            with pytest.raises(ValueError, match="execution context"):
                isa.required_length(instruction, address)
            with pytest.raises(ValueError, match="execution context"):
                isa.relocate_instruction(instruction, address)
            continue

        assert isa.can_encode(instruction, address), assembly
        assert isa.required_length(instruction, address) == 4, assembly
        moved = isa.relocate_instruction(instruction, address)
        expected = state_corpus_flow(assembly, address)
        assert moved == replace(instruction, address=address, flows_to=list(expected.flows_to)), assembly
        image = Image(corpus.read(source, 4), address)
        assert isa.disassemble(image, address) == moved, assembly
        assert isa.decode_flows(image, address) == expected, assembly


def test_truncations_and_alignment(isa, corpus, relocation_corpus):
    for image in (corpus, *relocation_corpus[1:]):
        for offset in range(0, len(image.data), 4):
            raw = image.data[offset:offset + 4]
            for decode in (isa.disassemble, isa.decode_flows):
                for end in range(4):
                    with pytest.raises(ValueError):
                        decode(Image(raw[:end]), BASE)
                for alignment in (1, 2, 3):
                    with pytest.raises(ValueError, match="4-byte aligned"):
                        decode(Image(raw, BASE + alignment), BASE + alignment)


@pytest.mark.parametrize("word", [
    0xffffffff, 0x02000000, 0xd65f03c1, 0xd61f0021, 0x2a020020 | (1 << 15),
    0x52800000 | (2 << 21), 0x12000000 | (1 << 22), 0xdc000000,
    0xa9400000,  # LDP X0, X0, [X0]
    0xf8408c21,  # LDR X1, [X1, #8]!
    0x88007c40,  # STXR W0, W0, [X2]
    0x04a00020,  # SVE ADD Z0.S, Z1.S, Z0.S
])
def test_invalid_words(isa, word):
    _assert_invalid(isa, word.to_bytes(4, "little"))


def _assert_invalid(isa: AArch64ISA, raw: bytes) -> None:
    image = Image(raw)
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError, match="invalid, unsupported, or truncated"):
            decode(image, BASE)
    assert list(isa.decode_range(image, BASE, BASE + 4)) == [None] * 4
    assert list(isa.decode_control_flow_range(image, BASE, BASE + 4)) == []


# Each mutation changes one field of an independently assembled valid word.
INVALID_MUTATIONS = [
    *((f"{opcode} W halfword {halfword}", f"{opcode} w0, #1, lsl #16", 3 << 21, halfword << 21)
      for opcode in ("movn", "movz", "movk") for halfword in (2, 3)),
    *((f"{opcode} W shift 32", f"{opcode} w0, w1, w2, lsl #0", 1 << 15, 1 << 15)
      for opcode in ("add", "adds", "sub", "subs", "and", "ands", "orr", "eor")),
    *((f"{opcode} {width.upper()} reserved shift", f"{opcode} {width}0, {width}1, {width}2, asr #1", 3 << 22, 3 << 22)
      for opcode in ("add", "adds", "sub", "subs") for width in ("w", "x")),
    *((f"{opcode} W immediate with N set", f"{opcode} w0, w1, #0xff", 1 << 22, 1 << 22)
      for opcode in ("and", "ands", "orr", "eor")),
    *((f"{opcode} W bitfield with N set", f"{opcode} w0, w1, #1, #12", 1 << 22, 1 << 22)
      for opcode in ("sbfm", "ubfm", "bfm")),
    *((f"{opcode} W bitfield {field} out of range", f"{opcode} w0, w1, #1, #12", 1 << bit, 1 << bit)
      for opcode in ("sbfm", "ubfm", "bfm") for field, bit in (("immr", 21), ("imms", 15))),
    *((f"{opcode} nonzero fixed low bits", f"{opcode} x2", 31, 1)
      for opcode in ("br", "blr", "ret")),
    ("reserved SIMD literal opc", "ldr q7, #8", 3 << 30, 3 << 30),
    *((f"{opcode} repeated destination", f"{opcode} x0, x1, [x5]", 31 << 10, 0)
      for opcode in ("ldp", "ldnp", "ldpsw", "ldxp", "ldaxp")),
    *((f"{opcode} {mode} base aliases transfer", f"{opcode} x1, {address}", 31 << 5, 1 << 5)
      for opcode in ("ldr", "str", "ldrsw")
      for mode, address in (("preindex", "[x5, #8]!"), ("postindex", "[x5], #8"))),
    *((f"{opcode} {mode} base aliases {register}", f"{opcode} x1, x2, {address}", 31 << 5, register << 5)
      for opcode in ("ldp", "stp", "ldpsw") for register in (1, 2)
      for mode, address in (("preindex", "[x5, #8]!"), ("postindex", "[x5], #8"))),
    *((f"{opcode} status aliases {register}", f"{opcode} w0, {operands}, [x5]", 31 << 16, register << 16)
      for opcode, operands, registers in (("stxr", "x1", (1, 5)), ("stlxr", "x1", (1, 5)),
                                         ("stxp", "x1, x2", (1, 2, 5)), ("stlxp", "x1, x2", (1, 2, 5)))
      for register in registers),
]


@pytest.fixture(scope="module")
def mutation_corpus(tmp_path_factory):
    directory = tmp_path_factory.mktemp("a64-invalid")
    assembly = ".text\n" + "\n".join(valid for _, valid, _, _ in INVALID_MUTATIONS)
    data = section(build(directory, assembly, "invalid.o", "-c"))
    assert len(data) == len(INVALID_MUTATIONS) * 4
    return Image(data)


@pytest.mark.parametrize("index", range(len(INVALID_MUTATIONS)), ids=[case[0] for case in INVALID_MUTATIONS])
def test_malformed_operand_fields(isa: AArch64ISA, mutation_corpus: Image, index: int) -> None:
    _, _, mask, replacement = INVALID_MUTATIONS[index]
    source = BASE + index * 4
    raw = mutation_corpus.read(source, 4)
    assert isa.disassemble(mutation_corpus, source).original_data == raw
    assert isa.decode_flows(mutation_corpus, source).length == 4
    word = int.from_bytes(raw, "little")
    invalid = (word & ~mask) | replacement
    assert invalid != word
    _assert_invalid(isa, invalid.to_bytes(4, "little"))


def test_random_words_agree_across_decoders(isa: AArch64ISA) -> None:
    random = Random(0xA6415A)
    image = Image(random.randbytes(8192), 1 << 35)
    flows = list(isa.decode_range(image, image.start, image.start + len(image.data)))
    assert len(flows) == len(image.data)
    for offset, flow in enumerate(flows):
        if offset % 4:
            assert flow is None
            continue
        address = image.start + offset
        if flow is None:
            with pytest.raises(ValueError, match="invalid, unsupported, or truncated"):
                isa.disassemble(image, address)
            with pytest.raises(ValueError, match="invalid, unsupported, or truncated"):
                isa.decode_flows(image, address)
            continue
        instruction = isa.disassemble(image, address)
        assert instruction.original_data == image.read(address, 4)
        assert flow == isa.decode_flows(image, address) == DecodedFlow(
            instruction.address, instruction.length, instruction.type, tuple(instruction.flows_to),
        )


@pytest.fixture(scope="module")
def relocation_corpus(tmp_path_factory):
    directory = tmp_path_factory.mktemp("a64-reloc")
    assembly = ".text\n.global _start\n_start:\n" + "\n".join(
        f"{form} destination" for form, *_ in RELATIVE_FORMS
    ) + "\n.section .destination,\"ax\"\n.global destination\ndestination:\nnop\n"
    destination = BASE + 0x3000
    def assemble(name, start):
        script = directory / f"{name}.ld"
        sections = sorted([(start, ".text"), (destination, ".destination")])
        script.write_text("SECTIONS { " + " ".join(f"{name} {addr:#x} : {{ *({name}) }}" for addr, name in sections) + " }")
        return section(build(directory, assembly, name, "-static", "-no-pie",
                             f"-Wl,-T,{script}"))
    return destination, Image(assemble("original", BASE)), Image(assemble("moved", BASE + 0x4000), BASE + 0x4000)


@pytest.mark.parametrize("index", range(len(RELATIVE_FORMS)), ids=[case[0] for case in RELATIVE_FORMS])
def test_relative_encoding(isa, relocation_corpus, index):
    _, kind, _, _, depends, modifies, falls_through = RELATIVE_FORMS[index]
    destination, original, moved = relocation_corpus
    source = original.start + index * 4
    relocated = moved.start + index * 4
    instruction = isa.disassemble(original, source)
    assert instruction.type is kind
    flows = [Address.absolute(destination)] if kind in (Kind.BRANCH, Kind.CALL) else []
    if falls_through:
        flows.append(Address.absolute(source + 4))
    assert instruction.flows_to == flows
    assert isa.fallthrough_target(instruction) == (source + 4 if falls_through else None)
    assert {s.name for s in instruction.depends_on} == (CALL_INPUTS | {"pc"} if depends is None else set(depends.split()))
    assert {s.name for s in instruction.modifies} == (CALL_CLOBBERS if modifies is None else set(modifies.split()))
    assert isa.can_encode(instruction, relocated)
    result = isa.relocate_instruction(instruction, relocated)
    assert result.original_data == moved.read(relocated, 4)
    assert result.length == isa.required_length(instruction, relocated) == 4
    assert result.flows_to == [Address.absolute(relocated + 4) if flow.value == source + 4 else flow for flow in flows]
    assert not isa.can_encode(instruction, relocated + 2)


def _boundary_displacements(bits: int, scale: int) -> tuple[int, int]:
    limit = (1 << (bits - 1)) * scale
    return -limit, limit - scale


def _original_displacement(displacement: int, scale: int) -> int:
    # For ADR preserve the target's low bits so the relocated source stays aligned.
    return displacement % 4 if scale == 1 else scale * 2


@pytest.fixture(scope="module")
def boundary_encodings(tmp_path_factory):
    lines = [".text"]
    for form, _, bits, scale, *_ in RELATIVE_FORMS:
        for displacement in _boundary_displacements(bits, scale):
            lines.append(f"{form} #{_original_displacement(displacement, scale)}")
            lines.append(f"{form} #{displacement}")
    directory = tmp_path_factory.mktemp("a64-boundaries")
    data = section(build(directory, "\n".join(lines), "boundaries.o", "-c"))
    assert len(data) == len(RELATIVE_FORMS) * 16
    return data


@pytest.mark.parametrize("index", range(len(RELATIVE_FORMS)), ids=[case[0] for case in RELATIVE_FORMS])
@pytest.mark.parametrize("edge", (0, 1), ids=("minimum", "maximum"))
def test_relative_encoding_matches_assembler_at_limit(
    isa: AArch64ISA, boundary_encodings: bytes, index: int, edge: int,
) -> None:
    _, kind, bits, scale, _, _, falls_through = RELATIVE_FORMS[index]
    displacement = _boundary_displacements(bits, scale)[edge]
    offset = index * 16 + edge * 8
    raw, expected = boundary_encodings[offset:offset + 4], boundary_encodings[offset + 4:offset + 8]
    source = (1 << 35) + 0x24
    base = source & ~0xfff if scale == 4096 else source
    target = base + _original_displacement(displacement, scale)
    relocated = target - displacement + (0xc4 if scale == 4096 else 0)
    instruction = isa.disassemble(Image(raw, source), source)
    assert isa.can_encode(instruction, relocated)
    result = isa.relocate_instruction(instruction, relocated)
    assert result.original_data == expected
    assert result.length == isa.required_length(instruction, relocated) == 4
    assert result.type is kind
    assert result.depends_on == instruction.depends_on
    assert result.modifies == instruction.modifies
    direct_control = kind in (Kind.BRANCH, Kind.CALL)
    flows = [Address.absolute(target)] if direct_control else []
    if falls_through:
        flows.append(Address.absolute(relocated + 4))
    assert result.flows_to == flows

    # A smaller source gives a larger displacement to the same absolute target.
    step = max(scale, 4)
    out_of_range = relocated + step if edge == 0 else relocated - step
    assert not isa.can_encode(instruction, out_of_range)
    with pytest.raises(ValueError, match="displacement"):
        isa.required_length(instruction, out_of_range)
    with pytest.raises(ValueError, match="displacement"):
        isa.relocate_instruction(instruction, out_of_range)
    if direct_control:
        retargeted = isa.set_instruction_target(instruction, Address.absolute(source + displacement))
        assert retargeted.original_data == expected
        assert retargeted.flows_to[0] == Address.absolute(source + displacement)
        outside = source + displacement + (-scale if edge == 0 else scale)
        with pytest.raises(ValueError, match="displacement"):
            isa.set_instruction_target(instruction, Address.absolute(outside))
        with pytest.raises(ValueError, match="4-byte aligned"):
            isa.set_instruction_target(instruction, Address.absolute(source + 2))


def test_indirect_edges_and_range_api(isa):
    # BLR X2; BR X3; RET; SVC #0; NOP; B .+4
    data = bytes.fromhex("40003fd660001fd6c0035fd6010000d41f2003d501000014")
    image = Image(data)
    decoded = list(isa.decode_range(image, BASE, BASE + len(data)))
    assert all(flow is None for index, flow in enumerate(decoded) if index % 4)
    assert [flow.type for flow in decoded[::4]] == [
        Kind.CALL_INDIRECT, Kind.BRANCH, Kind.RET, Kind.CALL_INDIRECT, Kind.NOP, Kind.BRANCH,
    ]
    assert decoded[0].flows_to == (Address.unknown_nonlocal(), Address.absolute(BASE + 4))
    assert decoded[4].flows_to == (Address.unknown_local(),)
    assert decoded[8].flows_to == ()
    assert decoded[12].flows_to == (Address.unknown_nonlocal(), Address.absolute(BASE + 16))
    assert isa.fallthrough_target(isa.disassemble(image, BASE + 20)) is None
    assert list(isa.decode_control_flow_range(image, BASE + 1, BASE + len(data))) == [
        decoded[index] for index in (4, 8, 12, 20)
    ]
    indirect = isa.disassemble(image, BASE)
    assert {s.name for s in indirect.depends_on} == CALL_INPUTS
    assert {s.name for s in indirect.modifies} == CALL_CLOBBERS
    assert not isa.can_encode(isa.disassemble(image, BASE + 12), BASE + 4)


@pytest.mark.parametrize(("base", "consumer", "target", "wrong_width"), [
    (0x180000000, "add w1, w0, #0xffc", 0x80000FFC, 0x180000FFC),
    (0x180000000, "add x1, x0, #0xffc", 0x180000FFC, 0x80000FFC),
    (0x180000000, "ldr w1, [x0, #0xffc]", 0x180000FFC, 0x80000FFC),
    (0xFFFFF000, "add w1, w0, #2, lsl #12", 0x1000, 0x100001000),
    (0, "sub w1, w0, #4", 0xFFFFFFFC, 0xFFFFFFFFFFFFFFFC),
    (0, "sub x1, x0, #4", 0xFFFFFFFFFFFFFFFC, 0xFFFFFFFC),
])
def test_adrp_consumer_width_across_adjacent_ranges(isa, tmp_path, base, consumer, target, wrong_width):
    from binary.raw import RawBinary, Region

    data = section(build(tmp_path, f"adrp x0, #0\n{consumer}", "page.o", "-c"))
    path = tmp_path / "page.bin"
    path.write_bytes(data)
    image = RawBinary(path, [Region(base, 0, 4, 5), Region(base + 4, 4, 4, 5)])
    targets = {target, target - 4, wrong_width}
    assert list(isa.iter_address_references(image, base, base + 4, targets)) == [(base, target)]
    assert not list(isa.iter_address_references(Image(data[:-1], base), base, base + 4, targets))


def test_adrp_mixed_width_offsets(isa, tmp_path):
    code = "adrp x0, #0\nadd w1, w0, #4\nadd x2, x0, #4"
    data = section(build(tmp_path, code, "page.o", "-c"))
    high = BASE + (1 << 32)
    targets = {BASE + 4, high + 4}
    assert list(isa.iter_address_references(Image(data), BASE, BASE + len(data), targets)) == [(BASE, BASE + 4)]
    assert sorted(isa.iter_address_references(Image(data, high), high, high + len(data), targets)) == [
        (high, BASE + 4), (high, high + 4),
    ]


def test_a64_wide_move_address_can_span_adjacent_ranges(isa, tmp_path):
    from binary.raw import RawBinary, Region

    data = section(build(tmp_path, "movz x4,#0x5678\nmovk x4,#0x1234,lsl #16", "wide-address"))
    path = tmp_path / "wide-address.bin"
    path.write_bytes(data)
    image = RawBinary(path, [Region(BASE, 0, 4, 5), Region(BASE + 4, 4, 4, 5)])
    assert list(isa.iter_address_references(image, BASE, BASE + 4, {0x12345678})) == [(BASE, 0x12345678)]
    assert not list(isa.iter_address_references(image, BASE, BASE + 4, {0x1234567C}))
