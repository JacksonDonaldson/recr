"""Reconcile the A64 base and SIMD&FP encoding index with both assembled corpora."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

from capstone import CS_ARCH_AARCH64, CS_MODE_ARM, Cs
import pytest
from unicorn import Uc, UC_ARCH_ARM64, UC_MODE_ARM
from unicorn.arm64_const import (
    UC_ARM64_REG_FPCR, UC_ARM64_REG_FPSR, UC_ARM64_REG_NZCV, UC_ARM64_REG_Q2, UC_ARM64_REG_Q5,
    UC_ARM64_REG_TPIDRRO_EL0, UC_ARM64_REG_X0, UC_ARM64_REG_X2, UC_ARM64_REG_X3, UC_ARM64_REG_X30,
)

from binary.raw import RawBinary, Region
from ir import Address, InstructionType as Kind
from isa import create_isa
from isa.aarch64 import system
from isa.aarch64.encoding import address_constant, jump, logical_move
from isa.isa import DecodedFlow
from test.aarch64_toolchain import build, section
from test.isa.aarch64_manual import INDEX, PAGE_COUNTS, ROLES, Encoding, expectation, system_registers
from test.isa.manual_cases import BASE, MOVE, Expectation, Image, check_encoding, check_placements, lines
from test.isa.test_aarch64 import RELATIVE_FORMS, STATE_CASES


@pytest.mark.parametrize("word", [0xD51B9C60, 0xD51B9E60], ids=["PMOVSCLR_EL0", "PMOVSSET_EL0"])
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Capstone 6.0.0a11 reports a spurious NZCV write")
def test_capstone_pmovs_flags(word: int) -> None:
    decoder = Cs(CS_ARCH_AARCH64, CS_MODE_ARM)
    decoder.detail = True
    insn = next(decoder.disasm(word.to_bytes(4, "little"), BASE, 1))
    assert not insn.update_flags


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
    _check_forms(tmp_path, INDEX, (1467, 18, 51))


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
        # A BL to its continuation is a link-value materialization, tested separately.
        step = max(scale, 8 if kind is Kind.CALL else 4)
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
        if form == "adr x4," and target % 4096 == 0:
            assert isa.can_encode(item, outside)
            outside = (target - direction * ((1 << 32) + 4096)) % top
        assert not isa.can_encode(item, outside), form
        with pytest.raises(ValueError, match="displacement"):
            isa.required_length(item, outside)
        with pytest.raises(ValueError, match="displacement"):
            isa.relocate_instruction(item, outside)


@pytest.mark.parametrize("target", [0, BASE, 1 << 47])
@pytest.mark.parametrize("before,after", [(4, 8), (8, 4), (0, 4), (4, 0), (8, 0), (0, 8)])
def test_a64_bl_continuation(tmp_path: Path, target: int, before: int, after: int) -> None:
    """DDI 0602 BL. X30 receives PC + 4, including at the last aligned 64-bit PC."""
    isa = create_isa("aarch64")
    source, destination = ((target - offset) % (1 << 64) for offset in (before, after))
    words = _assemble(tmp_path, [f"bl #{offset}" for offset in (before, after)])
    raw, expected = (word.to_bytes(4, "little") for word in words)
    image = Image(raw, source)
    item = isa.disassemble(image, source)
    continuation = (source + 4) % (1 << 64)
    edges = (Address.absolute(target), Address.absolute(continuation))
    assert item.type is Kind.CALL and tuple(item.flows_to) == edges
    assert isa.decode_flows(image, source) == DecodedFlow(source, 4, Kind.CALL, edges)
    assert list(isa.iter_control_flow_references(image, source, source + 4, {target, continuation})) == [
        (source, target)
    ]
    assert not isa.is_outlinable(item) and not isa.can_reorder_across(item)
    assert isa.can_encode(item, source) and isa.required_length(item, source) == 4
    assert isa.relocate_instruction(item, source) == item
    if 4 in (before, after):
        assert not isa.can_encode(item, destination)
        for operation in (isa.required_length, isa.relocate_instruction):
            with pytest.raises(ValueError, match="continuation"):
                operation(item, destination)
    else:
        assert isa.can_encode(item, destination) and isa.required_length(item, destination) == 4
        moved = isa.relocate_instruction(item, destination)
        assert moved.original_data == expected and moved == isa.disassemble(Image(expected, destination), destination)
        assert moved.flows_to == [Address.absolute(target), Address.absolute((destination + 4) % (1 << 64))]


def test_a64_bl_observable_link_and_placeholders(tmp_path: Path) -> None:
    """Reading the link after BL .+4 exposes the original continuation address."""
    first, second = _assemble(tmp_path, ["bl #4", "mov x0, x30"])
    cpu = Uc(UC_ARCH_ARM64, UC_MODE_ARM)
    cpu.mem_map(BASE, 4096)
    cpu.mem_write(BASE, first.to_bytes(4, "little") + second.to_bytes(4, "little"))
    cpu.emu_start(BASE, BASE + 8, count=2)
    assert cpu.reg_read(UC_ARM64_REG_X0) == cpu.reg_read(UC_ARM64_REG_X30) == BASE + 4

    isa = create_isa("aarch64")
    placeholder = isa.make_call_instruction()
    assert isa.can_encode(placeholder, BASE)
    call = isa.relocate_instruction(placeholder, BASE)
    assert not call.flows_to
    call = isa.set_instruction_target(call, Address.absolute(BASE + 64))
    assert isa.can_encode(call, BASE + 8)
    moved = isa.relocate_instruction(call, BASE + 8)
    assert moved.type is Kind.OUTLINE_RESULT_CALL
    assert moved.flows_to == [Address.absolute(BASE + 64), Address.absolute(BASE + 12)]
    provisional = isa.set_instruction_target(call, Address.absolute(BASE + 4))
    assert isa.can_encode(provisional, BASE + 8)
    assert isa.relocate_instruction(provisional, BASE + 8).flows_to[0] == Address.absolute(BASE + 4)


def test_a64_wrapped_call_references(tmp_path: Path) -> None:
    isa = create_isa("aarch64")
    source = (1 << 64) - 4
    for op, word in zip(("bl", "blr", "brk", "adr"), _assemble(
        tmp_path, ["bl #-4", "blr x0", "brk #0", "adr x0, #4"]
    ), strict=True):
        image = Image(word.to_bytes(4, "little"), source)
        expected = [(source, source - 4)] if op == "bl" else []
        assert list(isa.iter_control_flow_references(image, source, source + 4, {source - 4, 0})) == expected


@pytest.mark.parametrize("immediate", [0, 1])
def test_a64_stack_bank_immediate(tmp_path: Path, immediate: int) -> None:
    isa = create_isa("aarch64")
    instructions = [f"msr {state}, #{immediate}" for state in ("SPSel", "UAO", "PAN")]
    for name, word in zip(instructions, _assemble(tmp_path, instructions), strict=True):
        data = word.to_bytes(4, "little")
        stack = "SPSel" in name
        case = Expectation(data, Kind.ARITHMETIC, "+", "fixed" if stack else "=", "-",
                           "sp,system" if stack else "system", "Changes active SP bank" if stack else "")
        check_encoding(isa, name, data, case)


def test_a64_mrs_tpidrro(tmp_path: Path) -> None:
    """DDI 0595 TPIDRRO_EL0, selector S3_3_C13_C0_3. The thread stays the same."""
    isa = create_isa("aarch64")
    word, = _assemble(tmp_path, ["mrs x0, TPIDRRO_EL0"])
    data = bytes.fromhex("60d03bd5")
    assert word.to_bytes(4, "little") == data
    check_encoding(isa, "TPIDRRO_EL0", data, Expectation(data, Kind.ARITHMETIC, "+", "=", "system", "x0"))
    item = isa.disassemble(Image(data, BASE), BASE)
    assert item.context_dependent and not isa.is_outlinable(item) and not isa.can_reorder_across(item)
    for pc in (BASE, BASE + MOVE):
        assert isa.can_encode(item, pc)
        moved = isa.relocate_instruction(item, pc)
        cpu = Uc(UC_ARCH_ARM64, UC_MODE_ARM)
        cpu.mem_map(BASE, 4096)
        cpu.mem_write(pc, moved.original_data)
        value = 0xAABBCCDD11223344
        cpu.reg_write(UC_ARM64_REG_TPIDRRO_EL0, value)
        cpu.emu_start(pc, pc + 4, count=1)
        assert cpu.reg_read(UC_ARM64_REG_X0) == value


@pytest.mark.parametrize("rt", [0, 30, 31])
def test_a64_system_register_selectors(tmp_path: Path, rt: int) -> None:
    """Verify each Armv8.5-A named selector and access direction, including X30 and XZR."""
    isa = create_isa("aarch64")
    rows = list(system_registers(rt))
    assert len(lines("aarch64_registers.txt")) == 563
    assert Counter(label[:3] for label, _, _ in rows) == {"mrs": 550, "msr": 467}
    assert len({case.data for _, _, case in rows}) == len(rows)
    check_placements((case for _, _, case in rows), (903, 0, 114))
    words = _assemble(tmp_path, [numeric for _, numeric, _ in rows])
    for (label, _, case), word in zip(rows, words, strict=True):
        check_encoding(isa, label, word.to_bytes(4, "little"), case)
        item = isa.disassemble(Image(case.data, BASE), BASE)
        allowed = label.startswith("mrs ") and label.split()[-1] in {"NZCV", "FPCR", "FPSR", "TPIDR_EL0"}
        assert item.context_dependent == (not allowed), label
        assert not isa.is_outlinable(item) and not isa.can_reorder_across(item), label


def test_a64_unverified_system_selector_or_direction() -> None:
    """A generic numeric encoding alone cannot justify moving an unsupported access."""
    isa = create_isa("aarch64")
    for mnemonic, supported in (("mrs", system.MOVABLE_READS), ("msr", system.MOVABLE_WRITES)):
        # Account for holes between architectural fields as well as reversed directions.
        assert supported == {
            int.from_bytes(rule.data, "little") >> 5 & 0xFFFF
            for name, _, rule in system_registers(0) if name.startswith(mnemonic) and rule.relocation == "="
        }
    verified = {int.from_bytes(rule.data, "little") for _, _, rule in system_registers(0)}
    unchecked = {word ^ (1 << 21) for word in verified} - verified
    assert len(unchecked) == 99  # Read-only or write-only in this edition of the manual.
    for word in sorted(unchecked | {0xD53FFFFF, 0xD51FFFFF, 0xD53BD080, 0xD51BD080, 0xD53854E0, 0xD51854E0}):
        data = word.to_bytes(4, "little")
        item = isa.disassemble(Image(data, BASE), BASE)
        assert item.context_dependent and not isa.is_outlinable(item)
        assert isa.can_encode(item, BASE) and not isa.can_encode(item, BASE + MOVE)
        for operation in (isa.required_length, isa.relocate_instruction):
            with pytest.raises(ValueError, match="execution context"):
                operation(item, BASE + MOVE)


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


@pytest.mark.parametrize("raw", ["011003d5", "211003d5", "50000054", "41008091", "620820d9"])
def test_a64_profile_boundary(raw: str) -> None:
    # WFET, WFIT, BC.EQ, ADDG and STG require WFxT, HBC or MTE.
    isa = create_isa("aarch64")
    image = Image(bytes.fromhex(raw), BASE)
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError):
            decode(image, BASE)
    assert list(isa.decode_range(image, BASE, BASE + 1)) == [None]
    assert not list(isa.iter_control_flow_references(image, BASE, BASE + 1, {BASE + 4, BASE + 8}))


@pytest.mark.parametrize("site", [0x201000, 0x201ffc, 0x100001000, 0x100001ffc])
def test_a64_page_adr(tmp_path: Path, site: int) -> None:
    raw, expected = _assemble(tmp_path, ["adr x0, #0", f"adrp x0, #{0x1000 - (site & ~4095)}"])
    data = raw.to_bytes(4, "little")
    isa = create_isa("aarch64")
    check_encoding(isa, "far ADR", data, Expectation(data, Kind.PC_RELATIVE, "+",
                   expected.to_bytes(4, "little").hex(), "pc", "x0", move=site - 0x1000),
                   origin=0x1000, rejected=(0x100002000, site + 2))
    for pc, word in ((0x1000, raw), (site, expected)):
        cpu = Uc(UC_ARCH_ARM64, UC_MODE_ARM)
        cpu.mem_map(pc & ~4095, 8192)
        cpu.mem_write(pc, word.to_bytes(4, "little"))
        cpu.emu_start(pc, 0, count=1)
        assert cpu.reg_read(UC_ARM64_REG_X0) == 0x1000
    unaligned = Image(data, 0x1004)
    assert not isa.can_encode(isa.disassemble(unaligned, 0x1004), site)


def test_a64_tag_system_aliases(tmp_path: Path) -> None:
    # DDI 0595 (2019-06), AArch64-dc-*.xml with an Armv8.5-MemTag condition.
    aliases = ("gva gzva igvac igsw igdvac igdsw cgsw cgdsw cigsw cigdsw "
               "cgvac cgdvac cgvap cgdvap cgvadp cgdvadp cigvac cigdvac").split()
    tags = [f"dc {op},x1" for op in aliases] + ["msr TCO,#0", "msr TCO,#1"]
    controls = ["dc zva,x1", "dc ivac,x1", "dc isw,x1", "dc cvac,x1", "dc civac,x1", "msr PAN,#1"]
    words = _assemble(tmp_path, [".arch_extension memtag\n" + tags[0], *tags[1:], *controls])
    isa = create_isa("aarch64")
    for i, word in enumerate(words):
        image = Image(word.to_bytes(4, "little"), BASE)
        if i < len(tags):
            with pytest.raises(ValueError):
                isa.disassemble(image, BASE)
            assert list(isa.decode_range(image, BASE, BASE + 1)) == [None]
        else:
            assert isa.disassemble(image, BASE).type is Kind.ARITHMETIC


@pytest.mark.parametrize("source,word,replacement", [
    (0x1004, 0x10000002, "movz x2,#0x1004"),
    (0x12340000, 0x90000002, "movz x2,#0x1234,lsl #16"),
    (0x123400000000, 0x10000002, "movz x2,#0x1234,lsl #32"),
    (0x1234000000000000, 0x90000002, "movz x2,#0x1234,lsl #48"),
    (0xffffffffffff1234, 0x10000002, "movn x2,#0xedcb"),
    (0xffff1234, 0x10000002, "movn w2,#0xedcb"),
    (0x1234fffc, 0x70000002, "movn w2,#0xedcb,lsl #16"),
    (0x1004, 0x1000001f, "movz xzr,#0x1004"),
    (0x10001000, 0x90000002, "orr w2,wzr,#0x10001000"),
    (0x1fffffffc, 0x70000002, "orr x2,xzr,#0x1ffffffff"),
    (0xf00000000000000c, 0x70000002, "orr x2,xzr,#0xf00000000000000f"),
])
def test_a64_fixed_address(tmp_path: Path, source: int, word: int, replacement: str) -> None:
    """Compare the assembler, decoded state and actual register value for each lane."""
    isa = create_isa("aarch64")
    raw = word.to_bytes(4, "little")
    path = tmp_path / "address.bin"
    path.write_bytes(raw)
    binary = RawBinary(path, [Region(source, 0, 4, 5)])
    item = isa.disassemble(binary, source)
    site = 0x212345000
    assert isa.can_encode(item, site) and isa.required_length(item, site) == 4
    moved = isa.relocate_instruction(item, site)
    assert moved.original_data == _assemble(tmp_path, [replacement])[0].to_bytes(4, "little")
    assert moved == isa.disassemble(Image(moved.original_data, site), site)
    assert moved.modifies == item.modifies and not moved.depends_on
    assert isa.can_encode(item, source + 4)
    near = isa.relocate_instruction(item, source + 4)
    assert isa.can_encode(near, site)
    assert isa.relocate_instruction(near, site) == moved
    # The same ISA may also receive code with no fixed-address guarantee.
    assert not isa.can_encode(isa.disassemble(Image(raw, source), source), site)
    for pc, code in ((source, raw), (site, moved.original_data)):
        if pc >= 1 << 48:  # Unicorn cannot fetch these virtual addresses.
            continue
        cpu = Uc(UC_ARCH_ARM64, UC_MODE_ARM)
        cpu.mem_map(pc & ~4095, 4096)
        cpu.mem_write(pc, code)
        cpu.reg_write(UC_ARM64_REG_X2, (1 << 64) - 1)
        cpu.reg_write(UC_ARM64_REG_NZCV, 0xa0000000)
        cpu.emu_start(pc, pc + 4, count=1)
        expected = (1 << 64) - 1 if word & 31 == 31 else source + (word >> 29 & 3)
        assert cpu.reg_read(UC_ARM64_REG_X2) == expected
        assert cpu.reg_read(UC_ARM64_REG_NZCV) == 0xa0000000


def test_a64_fixed_address_limits(tmp_path: Path) -> None:
    isa = create_isa("aarch64")
    path = tmp_path / "address.bin"
    for pc, word in ((0x10004, 0x10000002), (0x1004, 0x58000002), (0x1004, 0x14000000),
                     (0x100001234, 0x10000002), (0x10001000, 0x9000001f),
                     (0x1fffffffc, 0x7000001f)):  # Lane 2 of MOVN W is invalid and ORR would write SP.
        path.write_bytes(word.to_bytes(4, "little"))
        item = isa.disassemble(RawBinary(path, [Region(pc, 0, 4, 5)]), pc)
        assert not isa.can_encode(item, 0x212345000)
        with pytest.raises(ValueError):
            isa.relocate_instruction(item, 0x212345000)
    # Check the encoder's opcode guard separately from decode-time permission.
    for word in (0x58000002, 0x14000000):
        assert address_constant(word, 0x1004) is None
    pc = 0x1000
    path.write_bytes(bytes.fromhex("00000010"))
    item = isa.disassemble(RawBinary(path, [Region(pc, 0, 4, 5)]), pc)
    assert isa.can_encode(item, 0x201000)
    assert isa.relocate_instruction(item, 0x201000).original_data.hex() == "00f0ff90"


def test_a64_move_wide_fields() -> None:
    """DDI 0602 move wide immediate group. W forms admit only lanes 0 and 1."""
    isa = create_isa("aarch64")
    for sf in (0, 1):
        for opc in range(4):
            for lane in range(4):
                for rd in (0, 30, 31):
                    word = 0x12800000 | sf << 31 | opc << 29 | lane << 21 | 0xffff << 5 | rd
                    image = Image(word.to_bytes(4, "little"), BASE)
                    if opc == 1 or (not sf and lane >= 2):
                        for decode in (isa.disassemble, isa.decode_flows):
                            with pytest.raises(ValueError):
                                decode(image, BASE)
                    else:
                        item = isa.disassemble(image, BASE)
                        assert item.type is Kind.ARITHMETIC
                        assert {state.name for state in item.modifies} == (set() if rd == 31 else {f"x{rd}"})
                        assert item.depends_on == (item.modifies if opc == 3 else [])


@pytest.mark.parametrize("selector", range(64))
def test_a64_pstate_fields(selector: int) -> None:
    """DDI 0602 PSTATE table for the v8.5-A profile, varying op1, op2 and CRm."""
    isa = create_isa("aarch64")
    flags = ("cfinv", "xaflag", "axflag")
    fields = {3: "UAO", 4: "PAN", 5: "SPSel", 25: "SSBS", 26: "DIT", 30: "DAIFSet", 31: "DAIFClr"}
    op1, op2 = divmod(selector, 8)
    for imm in range(16):
        word = 0xd500401f | op1 << 16 | imm << 8 | op2 << 5
        raw = word.to_bytes(4, "little")
        if selector < 3 and imm == 0:
            check_encoding(isa, flags[selector], raw, Expectation(raw, Kind.ARITHMETIC, "+", "=", "nzcv", "nzcv"))
        elif selector in fields:
            label = f"msr {fields[selector]}, #{imm}"
            stack = selector == 5
            check_encoding(isa, label, raw, Expectation(
                raw, Kind.ARITHMETIC, "+", "fixed" if stack else "=",
                "system" if selector in (30, 31) else "-", "sp,system" if stack else "system",
                "The stack bank can change" if stack else ""))
        else:
            image = Image(raw, BASE)
            for decode in (isa.disassemble, isa.decode_flows):
                with pytest.raises(ValueError):
                    decode(image, BASE)
            assert list(isa.decode_range(image, BASE, BASE + 1)) == [None]


def test_a64_raw_header_boundary(tmp_path: Path) -> None:
    """An MZ prefix can also be the low half of an ordinary ADR."""
    isa = create_isa("aarch64")
    path = tmp_path / "address.bin"
    for header in (b"", bytes(84), bytes(56) + bytes.fromhex("40000000") + b"PE\x00\x00" + bytes(20)):
        path.write_bytes(bytes.fromhex("4d5a0010") + header)
        pc, site = 0x1000, 0x201000
        item = isa.disassemble(RawBinary(path, [Region(pc, 0, 4, 5)]), pc)
        if b"PE" in header:
            assert not isa.can_encode(item, site)
        else:
            assert isa.can_encode(item, site)
            assert isa.relocate_instruction(item, site).original_data.hex() == "0d6983d2"


def test_a64_logical_address_references(tmp_path: Path) -> None:
    isa = create_isa("aarch64")
    words = _assemble(tmp_path, [
        "orr w2,wzr,#0x10001000", "orr x2,xzr,#0x1ffffffff",
        "orr x2,x1,#0x1ffffffff", "orr sp,xzr,#0x1ffffffff",
    ])
    assert words[:2] == [0x320483e2, 0xb24083e2]
    for index, word in enumerate(words):
        data = word.to_bytes(4, "little")
        target = 0x10001000 if not index else 0x1ffffffff
        refs = isa.iter_address_references(Image(data, BASE), BASE, BASE + 4, {target})
        assert list(refs) == ([(BASE, target)] if index < 2 else [])


@pytest.mark.parametrize("width,reg", [(32, "w"), (64, "x")])
def test_a64_logical_masks(tmp_path: Path, width: int, reg: str) -> None:
    """Assemble every nonempty, nonfull run of ones in each repeating element."""
    masks = set()
    for length in range(1, width.bit_length()):
        size = 1 << length
        for start in range(size):
            mask = 0
            for index in range(size - 1):
                bit = (start + index) % size
                mask |= sum(1 << i for i in range(bit, width, size))
                masks.add(mask)
    assert len(masks) == (1302 if width == 32 else 5334)
    values = sorted(masks)
    words = _assemble(tmp_path, [f"orr {reg}2,{reg}zr,#{v:#x}" for v in values])
    for word, value in zip(words, values, strict=True):
        assert logical_move(word) == value
        moved = address_constant(0x10000002, value)
        assert moved is not None and moved & 31 == 2
        if moved & 0x1f800000 != 0x12800000:
            assert logical_move(moved) == value
    for word in (0x324003e2, 0x3200ffe2, 0x3200fbe2, 0xb240ffe2, 0xb24083ff, 0xb2408022):
        assert logical_move(word) is None


@pytest.mark.parametrize("page", [0x10001000, 0x12340000, 0xffffffffffffc000])
def test_a64_constant_page_consumers(tmp_path: Path, page: int) -> None:
    """Consumers must still identify the same addresses after ADRP becomes ORR, MOVZ or MOVN."""
    words = _assemble(tmp_path, ["adrp x2,#0", "add x3,x2,#32", "sub x4,x2,#16", "ldr x5,[x2,#48]"])
    data = b"".join(word.to_bytes(4, "little") for word in words)
    path = tmp_path / "page.bin"
    path.write_bytes(data)
    isa = create_isa("aarch64")
    item = isa.disassemble(RawBinary(path, [Region(page, 0, len(data), 5)]), page)
    site = 0x212345000
    assert isa.can_encode(item, site)
    copy = isa.relocate_instruction(item, site)
    targets = {page, page + 32, page - 16, page + 48}
    for pc, code in ((page, data), (site, copy.original_data + data[4:])):
        refs = isa.iter_address_references(Image(code, pc), pc, pc + len(code), targets | {page + 4})
        assert sorted(refs) == sorted((pc, target) for target in targets)


@pytest.mark.parametrize("asm,target", [
    ("orr w2,wzr,#0x10001000", 0x10001000), ("movz x2,#0x1234", 0x1234),
    ("movn x2,#3", 0xfffffffffffffffc), ("adrp x2,#0", BASE),
])
def test_a64_all_address_sources(tmp_path: Path, asm: str, target: int) -> None:
    isa = create_isa("aarch64")
    word, add = _assemble(tmp_path, [asm, "add x3,x2,#32"])
    data = word.to_bytes(4, "little") * 3 + add.to_bytes(4, "little")
    targets = {target}
    if target % 4096 == 0:
        targets.add(target + 32)
    refs = isa.iter_address_references(Image(data, BASE), BASE, BASE + len(data), targets)
    sources = (BASE, BASE + 4, BASE + 8)
    assert sorted(refs) == sorted((pc, address) for pc in sources for address in targets)
