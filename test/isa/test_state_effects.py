"""Intel SDM vol. 2 Operation and Flags Affected, projected into ir.md state."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from ir import Address, InstructionType, StateSpaceKind
from isa.sleigher import X86Sleigher
from test.isa.intel_operands import tracked, typed


FLAGS = (StateSpaceKind.FLAG, "flags")
MXCSR = (StateSpaceKind.REGISTER, "MXCSR")
FSW = (StateSpaceKind.REGISTER, "FPUStatusWord")
FCW = (StateSpaceKind.REGISTER, "FPUControlWord")
FTW = (StateSpaceKind.REGISTER, "FPUTagWord")
FIP = (StateSpaceKind.REGISTER, "FPUInstructionPointer")
FDP = (StateSpaceKind.REGISTER, "FPUDataPointer")
FOP = (StateSpaceKind.REGISTER, "FPULastInstructionOpcode")
RAM = (StateSpaceKind.MEMORY, "ram")


def reg(name: str) -> tuple[StateSpaceKind, str]:
    return StateSpaceKind.REGISTER, name


def st_range(*indices: int) -> set[tuple[StateSpaceKind, str]]:
    return {reg(f"ST{index}") for index in indices}


# name, modified states, source states
CASES: list[
    tuple[
        str,
        set[tuple[StateSpaceKind, str]],
        set[tuple[StateSpaceKind, str]],
    ]
] = [
    # Partial GPR writes canonicalize to the 64-bit parent.
    ("mov al, 1", {reg("RAX")}, set()),
    ("mov ah, 1", {reg("RAX")}, set()),
    ("mov ax, 1", {reg("RAX")}, set()),
    ("add al, bl", {FLAGS, reg("RAX")}, {reg("RAX"), reg("RBX")}),
    ("inc ah", {FLAGS, reg("RAX")}, {reg("RAX")}),
    ("movzx eax, bh", {reg("RAX")}, {reg("RBX")}),
    # SDM vol. 1 §10.2.3. Vector arithmetic can set sticky exception flags.
    ("addsd xmm0, xmm1", {MXCSR, reg("ZMM0")}, {MXCSR, reg("ZMM0"), reg("ZMM1")}),
    ("mulss xmm2, xmm3", {MXCSR, reg("ZMM2")}, {MXCSR, reg("ZMM2"), reg("ZMM3")}),
    ("movdqa xmm0, xmm1", {reg("ZMM0")}, {reg("ZMM1")}),
    ("vaddsd xmm0, xmm1, xmm2", {MXCSR, reg("ZMM0")}, {MXCSR, reg("ZMM1"), reg("ZMM2")}),
    (
        "vaddps ymm0, ymm1, ymm2",
        {MXCSR, reg("ZMM0")},
        {MXCSR, reg("ZMM1"), reg("ZMM2")},
    ),
    ("pxor mm0, mm1", {reg("MM0"), FTW, FSW}, {reg("MM0"), reg("MM1"), FCW, FSW}),
    # x87 state.
    (
        "fld st0",
        {FSW, FTW, FLAGS, FIP, FDP, FOP, *st_range(0, 1, 2, 3, 4, 5, 6, 7)},
        {FSW, FCW, FTW, *st_range(0, 1, 2, 3, 4, 5, 6)},
    ),
    (
        "fadd st0, st1",
        {FSW, FTW, FLAGS, FIP, FDP, FOP, reg("ST0")},
        {FSW, FCW, FTW, reg("ST0"), reg("ST1")},
    ),
    (
        "fstp st0",
        {FSW, FTW, FLAGS, FIP, FDP, FOP, *st_range(0, 1, 2, 3, 4, 5, 6)},
        {FSW, FCW, FTW, *st_range(0, 1, 2, 3, 4, 5, 6, 7)},
    ),
    # Memory addressing and segment state.
    (
        "mov rax, [rbx+rcx*4+8]",
        {reg("RAX")},
        {RAM, reg("RBX"), reg("RCX")},
    ),
    (
        "mov [rbx+rcx*4+8], rax",
        {RAM},
        {reg("RAX"), reg("RBX"), reg("RCX")},
    ),
    (
        "mov rax, fs:[0x10]",
        {reg("RAX")},
        {RAM, reg("FS"), reg("FS_OFFSET")},
    ),
    # Flags and conditional operations.
    ("pushfq", {RAM, reg("RSP")}, {FLAGS, reg("RSP")}),
    ("popfq", {FLAGS, reg("RSP")}, {FLAGS, RAM, reg("RSP")}),
    (
        "cmovz eax, ebx",
        {reg("RAX")},
        {FLAGS, reg("RAX"), reg("RBX")},
    ),
    ("setz al", {reg("RAX")}, {FLAGS}),
    # Mask registers, fences, and upper-lane zeroing.
    ("kmovw k1, eax", {reg("K1")}, {reg("RAX")}),
    ("mfence", set(), set()),
    ("vzeroupper", {reg(f"ZMM{index}") for index in range(16)}, set()),
    (
        "movsx rax, byte [rdi]",
        {reg("RAX")},
        {RAM, reg("RDI")},
    ),
]


CALLEE_SAVED = {"RBX", "RBP", "R12", "R13", "R14", "R15"}
CALL_ARGUMENTS = {
    "RAX",
    "RCX",
    "RDX",
    "RSI",
    "RDI",
    "R8",
    "R9",
    "R10",
    "RSP",
    *(f"ZMM{index}" for index in range(8)),
}


def _state_keys(states) -> set[tuple[StateSpaceKind, str]]:
    return {(state.kind, state.name) for state in states}


def _assemble(instruction: str, tmp_path: Path) -> bytes:
    source = tmp_path / "state.s"
    output = tmp_path / "state.bin"
    source.write_text(f"bits 64\norg 0\n{instruction}\n", encoding="utf-8")

    result = subprocess.run(
        ["nasm", "-f", "bin", str(source), "-o", str(output)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        pytest.fail(f"NASM failed for {instruction!r}: {result.stderr}")

    return output.read_bytes()


@pytest.mark.parametrize(
    "instruction,expected_modifies,expected_sources",
    CASES,
    ids=[case[0] for case in CASES],
)
def test_state_effects(
    instruction: str,
    expected_modifies: set[tuple[StateSpaceKind, str]],
    expected_sources: set[tuple[StateSpaceKind, str]],
    sleigher: X86Sleigher,
    tmp_path: Path,
) -> None:
    data = _assemble(instruction, tmp_path)
    decoded = sleigher.parse(data)

    assert decoded is not None, instruction
    assert decoded.length == len(data) and decoded.original_data == data
    assert {
        (state.kind, state.name) for state in decoded.modifies
    } == expected_modifies, instruction
    assert {
        (state.kind, state.name) for state in decoded.depends_on
    } == expected_sources, instruction
    assert decoded.flows_from == [], instruction
    assert decoded.flows_to == [Address.absolute(len(data))], instruction


_VOLATILE = tracked(64) - CALLEE_SAVED
ADDRESS_SENSITIVE_ENCODINGS = [
    ("rip-relative load", "8b0510000000", InstructionType.ARITHMETIC, {"ram"}, {"RAX"}),
    ("rip-relative store", "890510000000", InstructionType.ARITHMETIC, {"RAX"}, {"ram"}),
    ("direct call", "e810000000", InstructionType.CALL, CALL_ARGUMENTS | {"ram"}, _VOLATILE),
    ("push rbp", "55", InstructionType.ARITHMETIC, {"RBP", "RSP"}, {"RSP", "ram"}),
    ("rsp-relative load", "8b442408", InstructionType.ARITHMETIC, {"RSP", "ram"}, {"RAX"}),
    ("sse rip-relative load", "f30f100540000000", InstructionType.ARITHMETIC, {"ram"}, {"ZMM0"}),
    ("ret", "c3", InstructionType.RET, {"RSP", "ram"}, _VOLATILE),
]


@pytest.mark.parametrize(
    "name,encoded,kind,reads,writes",
    ADDRESS_SENSITIVE_ENCODINGS,
    ids=[case[0] for case in ADDRESS_SENSITIVE_ENCODINGS],
)
def test_state_effects_are_address_independent(
    name: str, encoded: str, kind: InstructionType, reads: set[str],
    writes: set[str] | frozenset[str], sleigher: X86Sleigher,
) -> None:
    data = bytes.fromhex(encoded)

    low = sleigher.parse(data, address=0x1000)
    high = sleigher.parse(data, address=0x7FFF00000000)

    assert low is not None and high is not None, name
    assert low.length == high.length == len(data), name
    assert low.type is high.type is kind, name
    for item in (low, high):
        assert _state_keys(item.depends_on) == typed(reads), name
        assert _state_keys(item.modifies) == typed(writes), name
    assert low.modifies == high.modifies, name
    assert low.depends_on == high.depends_on, name


def test_repeated_decode_returns_independent_state_lists(
    sleigher: X86Sleigher,
) -> None:
    data = bytes.fromhex("488b442408")

    first = sleigher.parse(data, address=0x1000)
    second = sleigher.parse(data, address=0x2000)

    assert first is not None and second is not None
    assert _state_keys(first.modifies) == typed({"RAX"})
    assert _state_keys(first.depends_on) == typed({"RSP", "ram"})
    assert first.modifies == second.modifies
    assert first.depends_on == second.depends_on

    first.modifies.append(first.depends_on[0])
    first.depends_on.clear()
    assert first.modifies != second.modifies
    assert second.depends_on != []


@pytest.mark.parametrize(
    "instruction",
    ["call 0x1234", "call rax", "ret", "jmp rax"],
)
def test_unknown_transfer_clobbers_non_callee_saved_state(
    instruction: str,
    sleigher: X86Sleigher,
    tmp_path: Path,
) -> None:
    decoded = sleigher.parse(_assemble(instruction, tmp_path))
    assert decoded is not None, instruction

    expected = typed(tracked(64) - CALLEE_SAVED)
    assert _state_keys(decoded.modifies) == expected, instruction
    assert {
        (state.kind, state.name) for state in decoded.modifies
    } & {(StateSpaceKind.REGISTER, name) for name in CALLEE_SAVED} == set()
    assert (StateSpaceKind.REGISTER, "RSP") in expected
    assert (StateSpaceKind.REGISTER, "RIP") in expected
    assert FLAGS in expected
    assert RAM in expected


@pytest.mark.parametrize(
    "instruction", ["int 0x80", "int3", "hlt", "ud2"]
)
def test_trap_clobbers_and_depends_on_all_state(
    instruction: str,
    sleigher: X86Sleigher,
    tmp_path: Path,
) -> None:
    decoded = sleigher.parse(_assemble(instruction, tmp_path))
    assert decoded is not None, instruction

    expected = typed(tracked(64))
    assert _state_keys(decoded.modifies) == expected, instruction
    assert _state_keys(decoded.depends_on) == expected, instruction


def test_direct_branch_does_not_clobber_state(
    sleigher: X86Sleigher,
    tmp_path: Path,
) -> None:
    decoded = sleigher.parse(_assemble("jmp 0x1234", tmp_path))
    assert decoded is not None

    assert decoded.modifies == []
    assert decoded.depends_on == []


@pytest.mark.parametrize(
    "instruction", ["call 0x1234", "call rax", "call qword [rax]"]
)
def test_call_depends_on_potential_arguments(
    instruction: str,
    sleigher: X86Sleigher,
    tmp_path: Path,
) -> None:
    decoded = sleigher.parse(_assemble(instruction, tmp_path))
    assert decoded is not None, instruction

    expected = {
        (StateSpaceKind.REGISTER, name) for name in CALL_ARGUMENTS
    } | {RAM}
    assert _state_keys(decoded.depends_on) == expected, instruction
    # The nested function static chain is an input even though R10 is volatile.
    assert reg("R10") in _state_keys(decoded.modifies), instruction


def test_return_keeps_precise_dependencies(
    sleigher: X86Sleigher,
    tmp_path: Path,
) -> None:
    decoded = sleigher.parse(_assemble("ret", tmp_path))
    assert decoded is not None

    assert _state_keys(decoded.depends_on) == {
        RAM,
        (StateSpaceKind.REGISTER, "RSP"),
    }


@pytest.mark.parametrize("asm, reads, writes", [
    ("mov eax, ebx", "RBX", "RAX"), ("mov esi, edi", "RDI", "RSI"),
    ("mov edi, esi", "RSI", "RDI"), ("mov r8d, r9d", "R9", "R8"),
    ("mov eax, [rax]", "RAX ram", "RAX"), ("movzx eax, ah", "RAX", "RAX"),
    ("movzx eax, bh", "RBX", "RAX"), ("movzx edi, sil", "RSI", "RDI"),
    ("add eax, ebx", "RAX RBX", "RAX flags"), ("mul ebx", "RAX RBX", "RAX RDX flags"),
    ("mul edx", "RAX RDX", "RAX RDX flags"), ("imul eax, ebx, 3", "RBX", "RAX flags"),
    ("cmova eax, ecx", "RAX RCX flags", "RAX"), ("adc eax, edi", "RAX RDI flags", "RAX flags"),
    ("jmp rax", "RAX", None), ("ret", "RSP ram", None),
    ("vaddps ymm0, ymm1, ymm2", "ZMM1 ZMM2 MXCSR", "ZMM0 MXCSR"),
    ("vsubps ymm0, ymm1, ymm2", "ZMM1 ZMM2 MXCSR", "ZMM0 MXCSR"),
    ("vaddps ymm0, ymm1, ymm0", "ZMM0 ZMM1 MXCSR", "ZMM0 MXCSR"),
    ("vaddps zmm0, zmm1, zmm2", "ZMM1 ZMM2 MXCSR", "ZMM0 MXCSR"),
    ("vaddps zmm0{k2}, zmm1, zmm2", "ZMM0 ZMM1 ZMM2 K2 MXCSR", "ZMM0 MXCSR"),
    ("vaddps zmm0{k2}{z}, zmm1, zmm2", "ZMM1 ZMM2 K2 MXCSR", "ZMM0 MXCSR"),
    ("vaddps zmm0{k2}{z}, zmm1, zmm0", "ZMM0 ZMM1 K2 MXCSR", "ZMM0 MXCSR"),
    ("vfmadd132ps zmm0{k2}{z}, zmm1, zmm2", "ZMM0 ZMM1 ZMM2 K2 MXCSR", "ZMM0 MXCSR"),
    ("vmovaps xmm0, xmm1", "ZMM1", "ZMM0"), ("vmovdqa xmm0, xmm1", "ZMM1", "ZMM0"),
    ("unpcklpd xmm0, xmm1", "ZMM0 ZMM1", "ZMM0"),
    ("punpcklqdq xmm0, xmm1", "ZMM0 ZMM1", "ZMM0"),
    ("punpckldq mm0, mm1", "MM0 MM1 FPUControlWord FPUStatusWord", "MM0 FPUTagWord FPUStatusWord"),
    ("fld dword [rax]", "RAX ram FPUControlWord FPUStatusWord FPUTagWord ST0 ST1 ST2 ST3 ST4 ST5 ST6",
     "ST0 ST1 ST2 ST3 ST4 ST5 ST6 ST7 FPUInstructionPointer FPUDataPointer FPULastInstructionOpcode "
     "FPUStatusWord FPUTagWord flags"),
])
def test_incoming_state(
    asm: str, reads: str, writes: str | None, sleigher: X86Sleigher, tmp_path: Path,
) -> None:
    """SDM vol. 1 §3.4.1.1 and vol. 2 Operation. Only pre-instruction inputs count."""
    item = sleigher.parse(_assemble(asm, tmp_path))
    assert item is not None
    assert _state_keys(item.depends_on) == typed(set(reads.split()))
    destinations = tracked(64) - CALLEE_SAVED if writes is None else set(writes.split())
    assert _state_keys(item.modifies) == typed(destinations)
