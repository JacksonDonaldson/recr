"""Independent operand and state expectations for sampled RISC-V device words.

Use the RV32/64G listings in §35.1 and B 1.0 in §29.1 (20260120).
Only operand fields vary from the manual's example encodings. The same
psABI names and operation rules apply to compressed and full-width words.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from itertools import chain
from pathlib import Path
from random import Random

from ir import Address, AddressKind, Instruction, InstructionType as Kind
from test.isa import riscv_assembly as rv
from test.isa.manual_cases import Expectation
from test.isa.manual_state import check_views
from test.isa.riscv_compressed import _X, _bits
from test.isa.riscv_manual import scalar_case


_OPCODES = (0x03, 0x13, 0x17, 0x1b, 0x23, 0x33, 0x37, 0x3b, 0x63, 0x67)
_DISPLACEMENTS = {
    0x63: (31, 7, *range(30, 24, -1), *range(11, 7, -1)),
    0x6f: (31, *range(19, 11, -1), 20, *range(30, 20, -1)),
}


def _patterns(bits: int) -> dict[int, dict[int, rv.Form]]:
    """Pin each sampled major opcode's non-operand bits to its manual row."""
    patterns: dict[int, dict[int, rv.Form]] = {}
    for row in rv.INDEX:
        if row.extension == "C" or row.width not in ("both", str(bits)):
            continue
        word = int.from_bytes(row.data(bits), "little")
        opcode = word & 0x7f
        if opcode not in (*_OPCODES, 0x6f):
            continue
        mask = 0x707f  # I, S, B select funct3.
        if opcode in (0x17, 0x37, 0x6f):
            mask = 0x7f  # U, J
        elif opcode in (0x33, 0x3b):
            # ZEXT.H fixes rs2 to zero in the R format.
            mask = 0xfff0707f if row.mnemonic == "zext.h" else 0xfe00707f
        elif opcode in (0x13, 0x1b) and (word >> 12 & 7) in (1, 5):
            # Unary B operations fix all 12 bits. Shifts use five bits
            # for word results and six for full RV64 results, including SLLI.UW.
            if row.assembly.count(",") == 1:
                mask = 0xfff0707f
            elif bits == 64 and (opcode == 0x13 or row.mnemonic == "slli.uw"):
                mask = 0xfc00707f
            else:
                mask = 0xfe00707f
        forms = patterns.setdefault(mask, {})
        previous = forms.setdefault(word & mask, row)
        assert previous.mnemonic == row.mnemonic, (row.assembly, previous)
    return patterns


def _sample(word: int, patterns: dict[int, dict[int, rv.Form]]) -> rv.Form | None:
    matches = [(mask, forms[word & mask]) for mask, forms in patterns.items() if word & mask in forms]
    if not matches:
        return None  # Reserved or unavailable with this XLEN and extension set.
    (mask, row), = matches
    name = row.mnemonic
    opcode = word & 0x7f
    rd, rs1, rs2 = (_X[word >> pos & 31] for pos in (7, 15, 20))
    imm = _bits(word, tuple(range(31, 19, -1)), signed=True)
    if opcode in _DISPLACEMENTS:
        displacement = 2 * _bits(word, _DISPLACEMENTS[opcode], signed=True)
        sources = f"{rs1},{rs2}" if opcode == 0x63 else rd
        asm = f"{name} {sources},.{displacement:+d}"
    elif opcode in (0x17, 0x37):
        asm = f"{name} {rd},{word >> 12:#x}"
    elif opcode in (0x03, 0x67):
        asm = f"{name} {rd},{imm}({rs1})"
    elif opcode == 0x23:
        offset = (imm & ~31) | (word >> 7 & 31)
        asm = f"{name} {rs2},{offset}({rs1})"
    elif mask == 0xfff0707f:  # Unary B operation.
        asm = f"{name} {rd},{rs1}"
    elif opcode in (0x33, 0x3b):
        asm = f"{name} {rd},{rs1},{rs2}"
    else:
        if mask != 0x707f:
            imm &= 63 if mask == 0xfc00707f else 31
        asm = f"{name} {rd},{rs1},{imm}"
    return replace(row, assembly=asm, words=(word,))


def _expectation(asm: str, data: bytes) -> Expectation:
    word = int.from_bytes(data, "little")
    opcode = word & 0x7f
    if opcode in _DISPLACEMENTS or opcode == 0x17:
        # The scalar model also needs a legal second placement. Flipping
        # the lowest displacement bit works even at either signed limit.
        bit, step = (12, 4096) if opcode == 0x17 else (_DISPLACEMENTS[opcode][-1], 2)
        moved = word ^ (1 << bit)
        expected = scalar_case(asm, data, moved.to_bytes(4, "little"))
        return replace(expected, move=step if word & (1 << bit) else -step)
    expected = scalar_case(asm, data, data)
    if word == 0x13:  # RV32I §1.1.4.3, canonical ADDI x0,x0,0.
        expected = replace(expected, kind=Kind.NOP)
    elif opcode == 0x67 and (word >> 15 & 31) == 0:
        # RV32I §1.1.5. With x0 as base, clear bit zero of the signed
        # immediate for the absolute address. Only a call has ABI effects.
        target = (int.from_bytes(data, "little", signed=True) >> 20) & ~1
        if expected.kind is Kind.CALL_INDIRECT:
            return replace(expected, targets=f"{target},+")
        rd = _X[word >> 7 & 31]
        expected = replace(expected, targets=str(target), writes="-" if rd == "zero" else rd)
    return expected


def scalar_words(bits: int, tmp_path: Path) -> Iterator[tuple[bytes, tuple[str, Expectation] | None]]:
    """Preserve the seeded stream, then exercise every assembled 32-bit row."""
    random = Random(1984)
    words = ((random.getrandbits(32) & ~0x7f) | opcode for opcode in _OPCODES for _ in range(2048))
    jumps = ((random.getrandbits(32) & ~0xfff) | (link << 7) | 0x6f
             for link in (0, 1, 5) for _ in range(1024))
    jalr = (0x67 | (link << 7) | (base << 15) | (displacement << 20)
            for link in (1, 5) for base in range(32) for displacement in (0, 1, 0x7ff, 0x800))
    # Both return aliases, NOP, a zero-base jump to -4 and two transfers
    # whose explicit target coincides with their continuation (ir.md).
    edges = (0x8067, 0x28067, 0x13, 0xffd00067, 0x004000ef, 0x00b50263)
    patterns = _patterns(bits)
    legal = []
    for word in chain(words, jumps, jalr, edges):
        raw = word.to_bytes(4, "little")
        row = _sample(word, patterns)
        if row is None:
            yield raw, None
        else:
            legal.append(row)
            yield raw, (row.assembly, _expectation(row.assembly, raw))
    # GNU as and ld cross-check the operand extraction, including split
    # and sign-extended displacements. They supply no state expectations.
    for row, raw in zip(legal, rv.assemble_forms(tmp_path, bits, legal), strict=True):
        assert raw == row.data(bits), (row.assembly, raw.hex(), row.data(bits).hex())
    for label, case in rv.assembled_cases(tmp_path, bits):
        if len(case.data) == 4:
            yield case.data, (label.split("/", 1)[1].replace("_", " ", 1), case)


def check_state(bits: int, pc: int, actual: Instruction, asm: str, expected: Expectation) -> None:
    label = f"{asm} at {pc:#x} ({expected.data.hex()})"
    assert actual.original_data == expected.data and actual.length == len(expected.data), label
    assert actual.address == pc and actual.type is expected.kind and not actual.flows_from, label
    targets = expected.flows(pc, origin=0 if asm.startswith("jalr ") else pc)
    wrapped = tuple(Address.absolute(t.value % (1 << bits)) if t.kind is AddressKind.ABSOLUTE else t
                    for t in targets)
    wanted = tuple(dict.fromkeys(wrapped))
    assert tuple(actual.flows_to) == wanted, (label, actual.flows_to, wanted)
    for states, names in ((actual.depends_on, expected.reads), (actual.modifies, expected.writes)):
        observed = ",".join(sorted(s.name for s in states)) or "-"
        assert observed == names, (label, observed, names)
        check_views(states, f"riscv{bits}", "gc", label)
