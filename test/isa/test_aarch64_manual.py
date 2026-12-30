"""Reconcile the A64 base and SIMD&FP encoding index with both assembled corpora."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from unicorn import Uc, UC_ARCH_ARM64, UC_MODE_ARM
from unicorn.arm64_const import (
    UC_ARM64_REG_FPCR, UC_ARM64_REG_FPSR, UC_ARM64_REG_Q2, UC_ARM64_REG_Q5,
    UC_ARM64_REG_X2, UC_ARM64_REG_X3,
)

from ir import Address, InstructionType as Kind
from isa import create_isa
from isa.aarch64.encoding import jump
from isa.isa import DecodedFlow
from test.aarch64_toolchain import build, section
from test.isa.aarch64_manual import INDEX, PAGE_COUNTS, ROLES, Encoding, expectation
from test.isa.manual_cases import BASE, MOVE, Expectation, Image, check_encoding, check_placements
from test.isa.test_aarch64 import RELATIVE_FORMS, STATE_CASES


def test_a64_manual_index() -> None:
    assert Counter(r.page for r in INDEX) == PAGE_COUNTS
    assert Counter(role for r in INDEX for role in ROLES[r.page]) == {
        "Xd": 35, "Vd": 111, "Vpart": 38, "cond": 26, "NZCV": 55, "FPCR": 423, "QC": 76,
    }
    assert len({r.page for r in INDEX}) == 631
    assert len({r.key for r in INDEX}) == len(INDEX) == 1536
    assert Counter(r.feature for r in INDEX) == {
        "-": 303, "AdvSIMD": 519, "FP": 219, "LSE": 168, "FP16": 168, "PAuth": 48,
        "LRCPC2": 13, "FRINTTS": 12, "CRC32": 8, "RDM": 8, "FHM": 8, "LOR": 8,
        "SM3": 7, "SHA1": 6, "FlagM": 4, "AES": 4, "SHA256": 4, "DotProd": 4,
        "SHA512": 4, "LRCPC": 4, "FCMA": 3, "SHA3": 4, "FlagM2": 2, "SM4": 2,
        "RAS": 1, "SPE": 1, "TRF": 1, "BTI": 1, "SB": 1, "JSCVT": 1,
    }


def _assemble(directory: Path, instructions: list[str]) -> list[int]:
    source = ".arch armv8.5-a+crypto+sha3+sm4+fp16+fp16fml+dotprod\n.text\n"
    # LLVM accepts the architectural HINT spelling without the optional SPE switch.
    source += "\n".join("hint #17" if asm == "psb csync" else asm for asm in instructions)
    data = section(build(directory, source, "forms.o", "-c"))
    assert len(data) == 4 * len(instructions)
    return [int.from_bytes(data[i:i + 4], "little") for i in range(0, len(data), 4)]


def assembled_cases(directory: Path, rows: list[Encoding]) -> Iterator[tuple[str, Expectation]]:
    words = _assemble(directory, [r.assembly for r in rows])
    moved = _assemble(directory, [r.moved_assembly for r in rows])
    assert len(set(words)) == len(words)
    for row, word, fixup in zip(rows, words, moved, strict=True):
        assert row.matches(word), row
        case = expectation(row, fixup.to_bytes(4, "little"))
        assert case.data == word.to_bytes(4, "little"), row
        yield row.assembly, case


def _check_forms(directory: Path, rows: list[Encoding], counts: tuple[int, int, int]) -> None:
    isa = create_isa("aarch64")
    cases = list(assembled_cases(directory, rows))
    check_placements((case for _, case in cases), counts)
    for label, case in cases:
        check_encoding(isa, label, case.data, case)


def test_a64_manual_encodings(tmp_path: Path) -> None:
    _check_forms(tmp_path, INDEX, (1466, 18, 52))


def test_a64_existing_cases_have_manual_entries(tmp_path: Path) -> None:
    assemblies = [a for a, *_ in STATE_CASES]
    assemblies.extend(f"{op} #{scale * 2}" for op, _, _, scale, *_ in RELATIVE_FORMS)
    covered = set()
    for assembly, word in zip(assemblies, _assemble(tmp_path, assemblies), strict=True):
        # A named hint (e.g. BTI) also matches the general HINT encoding.
        matches = [r for r in INDEX if r.matches(word)]
        assert matches, assembly
        covered.add(max(matches, key=lambda r: r.mask.bit_count()).key)
    assert len(covered) == 643


def condition_variants() -> list[Encoding]:
    conditions = "eq ne hs lo mi pl vs vc hi ls ge lt gt le al nv".split()
    rows = [r for r in INDEX if "cond" in ROLES[r.page]]
    assert len(rows) == 26
    variants = []
    for row in rows:
        # NE (0001) is the index example. Encode the other condition
        # values at cond[3:0] for B.cond and cond[15:12] elsewhere.
        branch = row.group == "condbranch"
        shift = 0 if branch else 12
        for code, cc in enumerate(conditions):
            asm = f"b.{cc} #128" if branch else row.assembly[:-2] + cc
            word = row.word ^ ((code ^ 1) << shift)
            variants.append(replace(row, assembly=asm, word=word))
    return variants


def test_a64_conditions(tmp_path: Path) -> None:
    # The 26 NE encodings are already exercised in the main index.
    original = set(INDEX)
    rows = [row for row in condition_variants() if row not in original]
    _check_forms(tmp_path, rows, (375, 15, 0))


# Arm DDI 0602, RMIF, SETF8, CSEL, FCSEL, FP conversions and data moves.
# These also distinguish identical inputs from an unused false operand.
_ALTERNATIVES = [
    ("rmif x5, #63, #0", "x5", "-"),
    ("rmif x5, #63, #1", "nzcv,x5", "nzcv"),
    ("rmif x5, #63, #15", "x5", "nzcv"),
    ("setf8 w5", "nzcv,x5", "nzcv"),
    ("csel x0, x30, x30, al", "x30", "x0"),
    ("csinc x0, xzr, x30, nv", "-", "x0"),
    ("csinv x0, x1, x30, eq", "nzcv,x1,x30", "x0"),
    ("csneg x0, x30, x1, al", "x30", "x0"),
    ("fcsel s31, s31, s31, nv", "v31", "v31"),
    ("fcsel d0, d1, d31, al", "v1", "v0"),
    ("fcsel d0, d1, d31, ne", "nzcv,v1,v31", "v0"),
    ("scvtf v0.4s, v1.4s", "fpstate,v1", "fpstate,v0"),
    ("ucvtf v0.4s, v1.4s, #8", "fpstate,v1", "fpstate,v0"),
    ("fmov d0, d1", "v1", "v0"),
    ("fabs v0.4s, v1.4s", "v1", "v0"),
    ("fneg d7, d12", "v12", "v7"),
    ("msr DAIFSet, #2", "system", "system"),
    ("msr DAIFClr, #2", "system", "system"),
    ("msr fpsr, x2", "fpstate,x2", "fpstate"),
    ("msr fpcr, x2", "fpstate,x2", "fpstate"),
    ("msr nzcv, x2", "x2", "nzcv"),
    ("pacia x1, x30", "system,x1,x30", "x1"),
    ("pacda x1, sp", "sp,system,x1", "x1"),
]


def test_a64_status_inputs(tmp_path: Path) -> None:
    isa = create_isa("aarch64")
    words = _assemble(tmp_path, [asm for asm, *_ in _ALTERNATIVES])
    for (asm, reads, writes), word in zip(_ALTERNATIVES, words, strict=True):
        raw = word.to_bytes(4, "little")
        check_encoding(isa, asm, raw, Expectation(raw, Kind.ARITHMETIC, "+", "=", reads, writes))


@pytest.mark.parametrize("register", ["fpcr", "fpsr"])
@pytest.mark.parametrize("source", ["x2", "xzr"])
def test_a64_partial_fpstate(tmp_path: Path, register: str, source: str) -> None:
    """DDI 0602 MSR (register) and DDI 0601 FPCR.FZ and FPSR.QC."""
    isa = create_isa("aarch64")
    asm = f"msr {register}, {source}"
    word, = _assemble(tmp_path, [asm])
    row = replace(next(r for r in INDEX if r.page == "msr_reg"), word=word, assembly=asm)
    assert row.matches(word)
    case = expectation(row, row.data)
    assert case.reads == ("fpstate,x2" if source == "x2" else "fpstate")
    assert case.writes == "fpstate"
    check_encoding(isa, asm, row.data, case)
    item = isa.disassemble(Image(row.data, BASE), BASE)
    assert isa.can_encode(item, BASE + MOVE)
    moved = isa.relocate_instruction(item, BASE + MOVE)
    for pc, raw in ((BASE, row.data), (BASE + MOVE, moved.original_data)):
        cpu = Uc(UC_ARCH_ARM64, UC_MODE_ARM)
        cpu.mem_map(BASE, 4096)
        cpu.mem_write(pc, raw)
        cpu.reg_write(UC_ARM64_REG_X2, 0)
        cpu.reg_write(UC_ARM64_REG_FPCR, 1 << 24)
        cpu.reg_write(UC_ARM64_REG_FPSR, 1 << 27)
        cpu.emu_start(pc, pc + 4, count=1)
        assert cpu.reg_read(UC_ARM64_REG_FPCR) == (0 if register == "fpcr" else 1 << 24)
        assert cpu.reg_read(UC_ARM64_REG_FPSR) == (0 if register == "fpsr" else 1 << 27)


def test_a64_position_independent_context(tmp_path: Path) -> None:
    # Re-encoding in the same architectural context is independent of
    # whether the instruction can execute after a call or a hook prologue.
    isa = create_isa("aarch64")
    ops = [r.assembly for r in INDEX if r.feature == "PAuth" or r.page == "msr_imm"]
    ops += ["msr fpcr, x0", "msr nzcv, x2", "msr DAIFClr, #1"]
    for asm, word in zip(ops, _assemble(tmp_path, ops), strict=True):
        item = isa.disassemble(Image(word.to_bytes(4, "little"), BASE), BASE)
        assert item.context_dependent and not isa.is_outlinable(item), asm
        fixed = asm.split()[0] in {
            "paciasp", "pacibsp", "braa", "brab", "braaz", "brabz", "blraa", "blrab",
            "blraaz", "blrabz", "retaa", "retab", "eretaa", "eretab",
        }
        assert isa.can_encode(item, BASE + MOVE) == (not fixed), asm


def test_a64_sp_signing_can_consume_pc(tmp_path: Path) -> None:
    # DDI 0602 PACIA/PACIB. The same words can use AddPACIA2 or AddPACIB2
    # on a later implementation with PSTATE.PACM, even outside HINT space.
    isa = create_isa("aarch64")
    ops = ["pacia x1, sp", "pacib x1, sp"]
    for asm, word in zip(ops, _assemble(tmp_path, ops), strict=True):
        data = word.to_bytes(4, "little")
        case = Expectation(data, Kind.ARITHMETIC, "+", "fixed", "sp,system,x1", "x1",
                           "SP-based instruction signing can use this PC as a second modifier")
        check_encoding(isa, asm, data, case)


@pytest.mark.parametrize(("opcode", "operand", "initial", "expected"), [
    ("sqadd", 0x7fffffff, 0, 1 << 27),
    ("sqadd", 1, 0, 0),
    ("sqadd", 1, 1 << 27, 1 << 27),
    ("add", 0x7fffffff, 0, 0),
])
def test_a64_cumulative_saturation(tmp_path: Path, opcode: str, operand: int, initial: int, expected: int) -> None:
    # SQADD can set FPSR.QC and cannot clear it. Ordinary ADD wraps.
    isa = create_isa("aarch64")
    asm = f"{opcode} v0.4s, v5.4s, v2.4s"
    add, mrs = (w.to_bytes(4, "little") for w in _assemble(tmp_path, [asm, "mrs x3, fpsr"]))
    fp = "fpstate," if opcode == "sqadd" else ""
    check_encoding(isa, asm, add, Expectation(add, Kind.ARITHMETIC, "+", "=", fp + "v2,v5", fp + "v0"))
    item = isa.disassemble(Image(add, BASE), BASE)
    assert isa.can_encode(item, BASE + MOVE)
    moved = isa.relocate_instruction(item, BASE + MOVE)
    for pc, raw in ((BASE, add), (BASE + MOVE, moved.original_data)):
        cpu = Uc(UC_ARCH_ARM64, UC_MODE_ARM)
        cpu.mem_map(BASE, 4096)
        cpu.mem_write(pc, raw + mrs)
        cpu.reg_write(UC_ARM64_REG_FPSR, initial)
        cpu.reg_write(UC_ARM64_REG_Q5, operand)
        cpu.reg_write(UC_ARM64_REG_Q2, 1)
        cpu.emu_start(pc, pc + 8, count=2)
        assert cpu.reg_read(UC_ARM64_REG_X3) == expected


@pytest.mark.parametrize("pc", [BASE, 0])
@pytest.mark.parametrize("op,width", [
    ("ldr w0", 4), ("ldr x0", 8), ("ldrsw x0", 4),
    ("ldr s0", 4), ("ldr d0", 8), ("ldr q0", 16),
    ("prfm pldl1keep", 0), ("adr x0", 0),
])
def test_a64_literal_words(tmp_path: Path, pc: int, op: str, width: int) -> None:
    # DDI 0602. LDRSW reads four bytes even though X0 receives eight.
    # A prefetch or ADR only forms an address.
    isa = create_isa("aarch64")
    word, = _assemble(tmp_path, [op + ", #-4"])
    image = Image(word.to_bytes(4, "little"), pc)
    candidates = [(pc + delta) % (1 << 64) for delta in range(-4, 16, 4)]
    reads = [(pc, target) for target in candidates[:width // 4]]
    assert list(isa.iter_literal_references(image, pc, pc + 1, set(candidates))) == reads
    assert not list(isa.iter_literal_references(image, pc, pc + 1, {candidates[-1]}))
    assert not list(isa.iter_literal_references(Image(image.data[:3], pc), pc, pc + 4, set(candidates)))
    refs = list(isa.iter_address_references(image, pc, pc + 1, set(candidates)))
    assert refs == (reads or [(pc, candidates[0])])


def test_a64_reserved_literal() -> None:
    # DDI 0602, LDR (literal, SIMD&FP). opc=11 is unallocated.
    isa = create_isa("aarch64")
    image = Image(bytes.fromhex("000000dc"), 0)
    assert not list(isa.iter_literal_references(image, 0, 4, {0}))
    assert not list(isa.iter_address_references(image, 0, 4, {0}))


@pytest.mark.parametrize("direction", [-1, 1])
def test_a64_pc_relative_wrap(tmp_path: Path, direction: int) -> None:
    # The A64 PC, the address computed by ADR(P) and the branch/literal
    # target are all bits(64). Use LLVM displacements in both directions.
    cases = []
    top = 1 << 64
    for form, kind, bits, scale, _, _, continues in RELATIVE_FORMS:
        step = max(scale, 4)
        offset = direction * step
        source = 0 if direction < 0 else top - step
        cases.append((form, kind, bits, scale, source, offset, continues))
    isa = create_isa("aarch64")
    original = _assemble(tmp_path, [f"{op} #{delta}" for op, *_, delta, _ in cases])
    moved = _assemble(tmp_path, [f"{op} #{2 * delta}" for op, *_, delta, _ in cases])
    for args, word, expected in zip(cases, original, moved, strict=True):
        form, kind, bits, scale, source, delta, continues = args
        pc, target = source - delta, (source + delta) % top
        image = Image(word.to_bytes(4, "little"), source)
        item = isa.disassemble(image, source)
        assert isa.can_encode(item, pc), form
        assert isa.required_length(item, pc) == 4
        relocated = isa.relocate_instruction(item, pc)
        data = expected.to_bytes(4, "little")
        assert relocated.original_data == data, form
        assert relocated == isa.disassemble(Image(data, pc), pc)
        assert (relocated.depends_on, relocated.modifies) == (item.depends_on, item.modifies)
        for instruction in (item, relocated):
            edges = [] if kind is Kind.PC_RELATIVE else [Address.absolute(target)]
            if continues:
                edges.append(Address.absolute((instruction.address + 4) % top))
            assert instruction.type is kind and instruction.flows_to == edges, form
        if kind is not Kind.PC_RELATIVE:
            retargeted = isa.set_instruction_target(item, Address.absolute((source + 2 * delta) % top))
            assert retargeted.original_data == data, form
        # A large, aligned displacement still fails after modular reduction.
        outside = (target - direction * ((1 << (bits - 1)) * scale + abs(delta))) % top
        assert not isa.can_encode(item, outside), form
        with pytest.raises(ValueError, match="displacement"):
            isa.required_length(item, outside)
        with pytest.raises(ValueError, match="displacement"):
            isa.relocate_instruction(item, outside)


def test_a64_generated_transfers_respect_linear_bounds() -> None:
    isa = create_isa("aarch64")
    high = (1 << 64) - 4
    with pytest.raises(ValueError, match="displacement"):
        jump(0, high)
    with pytest.raises(ValueError, match="displacement"):
        isa.set_instruction_target(isa.make_call_instruction(), Address.absolute(high))
    call = isa.set_instruction_target(isa.make_call_instruction(), Address.absolute(16))
    assert not isa.can_encode(call, high)


def test_a64_undefined_immediate_range(tmp_path: Path) -> None:
    # DDI 0602 UDF_only_perm_undef allocates imm16 in bits 15:0. Higher
    # bits are fixed, unlike the imm16 at 20:5 in exception generation.
    values = [0, 1, 3, 31, 32, 0x8000, 0xffff]
    assert _assemble(tmp_path, [f"udf #{i}" for i in values]) == values
    data = b"".join(word.to_bytes(4, "little") for word in (*values, 0x10000))
    image = Image(data, BASE)
    isa = create_isa("aarch64")
    expected = [DecodedFlow(pc, 4, Kind.CALL_INDIRECT, (Address.unknown_nonlocal(), Address.absolute(pc + 4)))
                for pc in range(BASE, BASE + 4 * len(values), 4)]
    assert list(isa.decode_range(image, BASE, BASE + len(data)))[::4] == expected + [None]
    assert list(isa.decode_control_flow_range(image, BASE, BASE + len(data))) == expected
