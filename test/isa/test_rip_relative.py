"""Intel SDM vol. 2A §2.2.1.6, RIP-relative addressing and relocation."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from binary.raw import RawBinary, Region
from ir import Address, InstructionType, StateSpaceKind
from isa import create_isa
from isa.sleigher import X86Sleigher
from isa.x86_64 import X86_64ISA
from test.isa.intel_encodings import TARGETS
from test.isa.intel_operands import tracked, typed
from test.isa.manual_cases import BASE, Expectation, Image, check_encoding, check_prefixes


FLAGS = (StateSpaceKind.FLAG, "flags")
RAM = (StateSpaceKind.MEMORY, "ram")


def reg(name: str) -> tuple[StateSpaceKind, str]:
    return StateSpaceKind.REGISTER, name


CALLEE_SAVED = {"RBX", "RBP", "R12", "R13", "R14", "R15"}
CALL_ARGUMENTS = frozenset(
    {
        RAM,
        reg("RAX"),
        reg("RCX"),
        reg("RDX"),
        reg("RSI"),
        reg("RDI"),
        reg("R8"),
        reg("R9"),
        reg("R10"),
        reg("RSP"),
        *(reg(f"ZMM{index}") for index in range(8)),
    }
)


@dataclass(frozen=True)
class RipCase:
    name: str
    original: bytes
    original_address: int
    relocated_address: int
    relocated: bytes
    modifies: frozenset[tuple[StateSpaceKind, str]] | None
    depends_on: frozenset[tuple[StateSpaceKind, str]]
    flow: str = "fallthrough"


def _expected_flows(
    flow: str, address: int, length: int
) -> list[Address]:
    fallthrough = Address.absolute(address + length)
    if flow == "fallthrough":
        return [fallthrough]
    if flow == "call_indirect":
        return [Address.unknown_nonlocal(), fallthrough]
    if flow == "branch_indirect":
        return [Address.unknown_local()]
    raise AssertionError(f"unknown flow kind {flow!r}")


CASES = [
    RipCase(
        "mov eax, [rip+0x10]",
        bytes.fromhex("8b0510000000"),
        0x1000,
        0x2000,
        bytes.fromhex("8b0510f0ffff"),
        frozenset({reg("RAX")}),
        frozenset({RAM}),
    ),
    RipCase(
        "lea rax, [rip+0x20]",
        bytes.fromhex("488d0520000000"),
        0x1000,
        0x3000,
        bytes.fromhex("488d0520e0ffff"),
        frozenset({reg("RAX")}),
        frozenset(),
    ),
    RipCase(
        "cmp byte [rip+0x30], 0",
        bytes.fromhex("803d3000000000"),
        0x1000,
        0x4000,
        bytes.fromhex("803d30d0ffff00"),
        frozenset({FLAGS}),
        frozenset({RAM}),
    ),
    RipCase(
        "movss xmm0, [rip+0x40]",
        bytes.fromhex("f30f100540000000"),
        0x1000,
        0x5000,
        bytes.fromhex("f30f100540c0ffff"),
        frozenset({reg("ZMM0")}),
        frozenset({RAM}),
    ),
    RipCase(
        "call qword [rip+0x50]",
        bytes.fromhex("ff1550000000"),
        0x1000,
        0x6000,
        bytes.fromhex("ff1550b0ffff"),
        None,
        CALL_ARGUMENTS,
        flow="call_indirect",
    ),
    RipCase(
        "jmp qword [rip+0x60]",
        bytes.fromhex("ff2560000000"),
        0x1000,
        0x7000,
        bytes.fromhex("ff2560a0ffff"),
        None,
        frozenset({RAM}),
        flow="branch_indirect",
    ),
    RipCase(
        "add dword [rip+0x70], eax",
        bytes.fromhex("010570000000"),
        0x1000,
        0x8000,
        bytes.fromhex("01057090ffff"),
        frozenset({FLAGS, RAM}),
        frozenset({RAM, reg("RAX")}),
    ),
    RipCase(
        "mov qword [rip+0x80], rax",
        bytes.fromhex("48890580000000"),
        0x1000,
        0x9000,
        bytes.fromhex("4889058080ffff"),
        frozenset({RAM}),
        frozenset({reg("RAX")}),
    ),
    RipCase(
        "mov rax, [rip-0x10]",
        bytes.fromhex("488b05f0ffffff"),
        0x1000,
        0xA000,
        bytes.fromhex("488b05f06fffff"),
        frozenset({reg("RAX")}),
        frozenset({RAM}),
    ),
]


def _target(
    sleigher: X86Sleigher,
    data: bytes,
    address: int,
) -> int:
    resolved = sleigher.spec.resolve(data, sleigher.context)
    assert resolved is not None
    relative = sleigher.spec.relative_target(resolved, data, address)
    assert relative is not None
    return relative[0]


@pytest.mark.parametrize("case", CASES, ids=[case.name for case in CASES])
def test_rip_relative_reassemble_preserves_target(
    case: RipCase, sleigher: X86Sleigher
) -> None:
    instruction = sleigher.parse(case.original, address=case.original_address)
    assert instruction is not None

    expected_modifies = case.modifies
    if expected_modifies is None:
        expected_modifies = typed(tracked(64) - CALLEE_SAVED)
    assert {
        (state.kind, state.name) for state in instruction.modifies
    } == expected_modifies
    assert {
        (state.kind, state.name) for state in instruction.depends_on
    } == case.depends_on
    assert instruction.flows_from == []
    assert instruction.flows_to == _expected_flows(
        case.flow, case.original_address, len(case.original)
    )

    relocated = sleigher.reassemble(instruction, case.relocated_address)
    assert relocated is not None
    assert relocated.address == case.relocated_address
    assert relocated.length == len(case.original)
    assert relocated.original_data == case.relocated
    assert {(s.kind, s.name) for s in relocated.modifies} == expected_modifies
    assert {(s.kind, s.name) for s in relocated.depends_on} == case.depends_on
    assert relocated.flows_from == []
    assert relocated.flows_to == _expected_flows(
        case.flow, case.relocated_address, len(case.original)
    )

    old_target = _target(
        sleigher, case.original, case.original_address
    )
    new_target = _target(
        sleigher, relocated.original_data, case.relocated_address
    )
    displacement = int(case.name.split("[rip")[1].split("]")[0], 0)
    target = case.original_address + len(case.original) + displacement
    assert new_target == old_target == target


def test_rip_relative_reassemble_at_low_address(
    sleigher: X86Sleigher,
) -> None:
    instruction = sleigher.parse(
        bytes.fromhex("8b0510000000"), address=0x1000
    )
    assert instruction is not None

    relocated = sleigher.reassemble(instruction, 0)
    assert relocated is not None
    assert relocated.original_data == bytes.fromhex("8b0510100000")
    assert relocated.flows_from == []
    assert relocated.length == 6 and relocated.flows_to == [Address.absolute(6)]


@pytest.mark.parametrize("new_address", [0x80002000, 0x100000000])
def test_rip_relative_reassemble_rejects_out_of_range(
    new_address: int, sleigher: X86Sleigher
) -> None:
    instruction = sleigher.parse(
        bytes.fromhex("8b0510000000"), address=0x1000
    )
    assert instruction is not None

    assert sleigher.reassemble(instruction, new_address) is None


def modrm_nops(bits: int) -> Iterator[tuple[str, Expectation]]:
    """SDM vol. 2B NOP, 0F 1F /0. The operands contribute only to instruction length."""
    for size in ("", "66"):
        # Vol. 2A Tables 2-1–2-3 and §2.2.1.6. Mod=00, r/m=101 is
        # absolute in IA-32 and PC-relative in long mode. A 67H override
        # selects [DI] in IA-32 and EIP-relative addressing in long mode.
        operands = [
            ("", "0500000000"), ("", "05ffffff7f"), ("", "0500000080"),
            ("", "042555000000"),  # SIB with no base or index
        ]
        if bits == 32:
            operands.extend([("67", "05"), ("67", "065500")])
        else:
            operands.extend([("67", "0555000000"), ("41", "05ffffffff"), ("6741", "05ffffffff")])
        for prefix, modrm in operands:
            raw = bytes.fromhex(size + prefix + "0f1f" + modrm)
            yield raw.hex(), Expectation(raw, InstructionType.NOP, "+", "=", "-", "-")


@pytest.mark.parametrize("bits,label,case", [
    (bits, label, case) for bits in TARGETS for label, case in modrm_nops(bits)
])
@pytest.mark.parametrize("move", [32, 2**31 + 1], ids=["near", "distant"])
def test_modrm_nop_moves_unchanged(bits: int, label: str, case: Expectation, move: int) -> None:
    isa = create_isa(TARGETS[bits])
    check_prefixes(isa, label, case.data)
    check_encoding(isa, label, case.data, replace(case, move=move))
    for pc in (BASE, BASE + move):
        item = isa.disassemble(Image(case.data, pc), pc)
        assert isa.outline_key(item) == case.data
        assert isa._sleigher.spec.relative_target(isa._resolve(item), case.data, pc) is None


@pytest.mark.parametrize("prefix,opcode,write", [
    ("", "0f1805", "-"), ("67", "0f1805", "-"),  # PREFETCHNTA has no register or RAM state in this IR.
    # Vol. 2B PREFETCHh (2024). Earlier specs label these NOP/reserved.
    ("", "0f1835", "-"), ("", "0f183d", "-"),  # PREFETCHIT1, PREFETCHIT0
    ("", "8d05", "RAX"), ("67", "8d05", "RAX"),  # LEA computes the address without loading memory.
])
def test_pc_relative_address_consumers(x86_64_isa: X86_64ISA, prefix: str, opcode: str, write: str) -> None:
    """SDM vol. 2 PREFETCHh and LEA still consume the address with this ModR/M byte."""
    head = bytes.fromhex(prefix + opcode)
    raw = head + bytes(4)
    case = Expectation(raw, InstructionType.ARITHMETIC, "+", head.hex() + "e0ffffff", "-", write)
    check_prefixes(x86_64_isa, opcode, raw)
    check_encoding(x86_64_isa, opcode, raw, case)
    item = x86_64_isa.disassemble(Image(raw, BASE), BASE)
    other = x86_64_isa.disassemble(Image(raw, BASE + 32), BASE + 32)
    assert x86_64_isa.outline_key(item) != x86_64_isa.outline_key(other)

    # At either signed limit, one byte farther requires EIP wrapping.
    for original, move, limit, beyond, wrapped in (
        ("00000000", 2**31, "00000080", 2**31 + 1, "ffffff7f"),
        ("feffff7f", -1, "ffffff7f", -2, "00000080"),
    ):
        raw = head + bytes.fromhex(original)
        boundary = replace(case, data=raw, move=move, relocation=head.hex() + limit)
        check_encoding(x86_64_isa, opcode, raw, boundary)
        if prefix:
            wrap = replace(boundary, move=beyond, relocation=head.hex() + wrapped)
            check_encoding(x86_64_isa, opcode, raw, wrap)
            continue
        item = x86_64_isa.disassemble(Image(raw, BASE), BASE)
        assert not x86_64_isa.can_encode(item, BASE + beyond)
        with pytest.raises(ValueError):
            x86_64_isa.required_length(item, BASE + beyond)
        with pytest.raises(ValueError):
            x86_64_isa.relocate_instruction(item, BASE + beyond)


@pytest.mark.parametrize("prefix", ["", "67"], ids=["rip", "eip"])
def test_nop_and_prefetch_references(x86_64_isa: X86_64ISA, tmp_path: Path, prefix: str) -> None:
    """The same disp32 denotes a reference only for the cache hint."""
    base = BASE + 2**32
    nop = bytes.fromhex(prefix + "0f1f0500000000")
    prefetch = bytes.fromhex(prefix + "0f180500000000")
    path = tmp_path / "hints"
    path.write_bytes(nop + prefetch)
    image = RawBinary(path, [Region(base, 0, len(nop + prefetch), 5)])
    second = base + len(nop)
    target = (BASE if prefix else base) + len(nop)
    assert not list(x86_64_isa.iter_rip_references(image, base, base + 1, {target}))
    target += len(prefetch)
    assert list(x86_64_isa.iter_rip_references(image, second, second + 1, {target})) == [(second, target)]


@pytest.mark.parametrize("prefix", ["", "67"], ids=["rip", "eip"])
@pytest.mark.parametrize("opcode", ["488d05", "488b05", "0f1f05"])
def test_split_rip_references(x86_64_isa: X86_64ISA, tmp_path: Path, prefix: str, opcode: str) -> None:
    """LEA and MOV can span adjacent executable mappings. NOP has no address operand."""
    base = BASE + 2**32
    raw = bytes.fromhex(prefix + opcode + "f0ffffff")
    target = (BASE if prefix else base) + len(raw) - 16
    path = tmp_path / "operands"
    path.write_bytes(raw)
    for split in range(1, len(raw)):
        for gap, flags in ((0, 5), (1, 5), (0, 4)):
            binary = RawBinary(path, [
                Region(base, 0, split, 5),
                Region(base + split + gap, split, len(raw) - split, flags),
            ])
            expected = [(base, target)] if not gap and flags == 5 and opcode != "0f1f05" else []
            assert list(x86_64_isa.iter_rip_references(binary, base, base + 1, {target})) == expected
