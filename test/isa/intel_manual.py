"""Intel SDM vol. 2 instruction effects, flow and movement for both address sizes.

Derive the branch distance from the NASM source. The independent byte pin
is used for the instruction length and the fields unaffected by the move.
The fall-through and indirect targets use the conventions in ir.md.
"""

from __future__ import annotations

import re

from ir import Address, InstructionType
from test.isa.intel_encodings import pins, rows_for
from test.isa.intel_operands import Operands, operands
from test.isa.intel_scalar import BRANCHES, RETURNS, TRAPS, effects
from test.isa.intel_x87 import CONTROL
from test.isa.manual_cases import BASE, MOVE, Expectation


def kind(op: Operands) -> InstructionType:
    if op.name == "CALL":
        return InstructionType.CALL
    if op.name in BRANCHES:
        return InstructionType.BRANCH
    if op.name in RETURNS:
        return InstructionType.RET
    if op.name == "NOP":
        return InstructionType.NOP
    return InstructionType.ARITHMETIC


def _immediate_target(assembly: str) -> int | None:
    parts = assembly.split()
    if len(parts) < 2:
        return None
    try:
        return int(parts[-1], 0)
    except ValueError:
        return None


def source_flows(
    form: str, assembly: str, address: int, length: int
) -> list[Address]:
    """Derive the expected flow targets from the Intel form and NASM line."""
    mnemonic = form.split()[0].upper()
    fallthrough = Address.absolute(address + length)

    if mnemonic in {"RET", "RETF", "IRET", "IRETD", "IRETQ"}:
        return []
    if mnemonic in {"CALL", "CALLF"}:
        if "rel" in form:
            target = _immediate_target(assembly)
            assert target is not None, form
            return list(dict.fromkeys([Address.absolute(target), fallthrough]))
        return list(dict.fromkeys([Address.unknown_nonlocal(), fallthrough]))
    if mnemonic in {"JMP", "JMPF"}:
        if "rel" in form:
            target = _immediate_target(assembly)
            assert target is not None, form
            return [Address.absolute(target)]
        return [Address.unknown_local()]
    if mnemonic.startswith(("J", "LOOP")) or mnemonic == "XBEGIN":
        target = _immediate_target(assembly)
        assert target is not None, form
        return list(dict.fromkeys([Address.absolute(target), fallthrough]))
    return [fallthrough]


def _relative_delta(op: Operands) -> int:
    assert op.args[0].startswith("$+"), op
    return int(op.args[0][2:], 0)


def _position(op: Operands, length: int) -> str:
    if op.name == "MOV" and ("DR4" in op.args or "DR5" in op.args):
        return "SDM vol. 2B p. 4-44, #UD can expose the original PC when CR4.DE is set"
    if op.name == "MOV" and op.args[0] in {"CR0", "CR3", "CR4"}:
        return "SDM vol. 3A ch. 5, paging changes can invalidate the next fetch at a trampoline"
    if op.name == "WRMSR":
        return "SDM vol. 3A ch. 5, ECX can select IA32_EFER and change execution permissions"
    if op.name in TRAPS - {"XABORT"}:
        return "SDM vol. 2, trap-frame PC, SYSCALL return PC or an opaque change of privilege/context"
    if op.name == "STI":
        return "SDM vol. 3A §7.8.1, with IF initially clear STI protects the following instruction"
    if op.name in {"MOV", "POP"} and op.args[0] == "SS":
        return "SDM vol. 3A §7.8.3, MOV or POP to SS protects the following instruction"
    if op.wide and op.form == "CALL rel32" and _relative_delta(op) == length:
        return "SDM vol. 2A CALL, the following instruction can consume the pushed RIP"
    # In this test each encoding is an entire image. There is no second
    # instruction saving FIP. The IA-32 backend always assumes one can.
    if not op.wide:
        if op.name == "CALL":
            return "ir.md, an IA-32 PC thunk may consume the pushed EIP"
        if op.name.startswith("F") and op.name not in CONTROL and op.name not in {"FXRSTOR", "FXSAVE"}:
            return "SDM vol. 1 §8.1.8, x87 updates the saved instruction pointer"
        if op.name == "XBEGIN":
            return "IA-32 preserves the start of the transactional region"
    return ""


def _flow(op: Operands, form: str, data: bytes, move: int) -> tuple[str, str]:
    if op.name in RETURNS:
        return "-", "="
    if op.name != "CALL" and op.name not in BRANCHES:
        return "+", "="
    relative = re.search(r"rel(8|16|32)\b", form)
    if relative is None:
        # CALL and JMP through registers, memory and segment selectors.
        assert op.name in {"JMP", "CALL"}, form
        return ("*,+" if op.name == "CALL" else "?"), "="

    # SDM vol. 2A/B CALL, JMP, Jcc, LOOP, XBEGIN. The displacement
    # refers to the following instruction. rel16 branch destinations wrap
    # to 16 bits except for XBEGIN, which sign-extends to the PC width.
    size = int(relative[1]) // 8
    delta = _relative_delta(op)
    assert int.from_bytes(data[-size:], "little", signed=True) == delta - len(data)
    displacement = (delta - len(data) - move).to_bytes(size, "little", signed=True)
    if size == 2 and op.name != "XBEGIN":
        assert not op.wide
        delta = ((BASE + delta) & 0xffff) - BASE
    targets = str(delta) + ("" if op.name == "JMP" else ",+")
    return targets, (data[:-size] + displacement).hex()


def _extra_memory(op: Operands, form: str) -> list[str]:
    # A concrete multi-byte memory operand and an opaque RAM alias (or
    # ABI stack argument state) are different IR nodes, even with the same
    # name. Far CALL fetches the offset and selector through the far pointer.
    if (op.name == "CALL" and "r/m" in form and "MEM" in op.args
            or op.name in {"INVPCID", "LGDT", "LIDT", "LLDT", "LTR", "PTWRITE", "VLDMXCSR"}
            and "MEM" in op.args or op.name in {"OUTSW", "OUTSD"} or op.name.startswith("VGATHERPF")):
        return ["ram"]
    return []


def expectation(bits: int, form: str, assembly: str, data: bytes, variant: str = "") -> Expectation:
    return expectation_for_operands(operands(bits, form, assembly, data, variant), data)


def inventory(bits: int) -> dict[str, Expectation]:
    """Apply the operation for the indexed SDM row to each operand alternative."""
    by_line = {row.number: row for row in rows_for(bits)}
    result = {}
    for key, raw in pins(bits).items():
        number, _, *variant = key.split("/")
        row = by_line[int(number)]
        result[key] = expectation(bits, row.form, row.assembly, raw, *variant)
    return result


def expectation_for_operands(op: Operands, data: bytes) -> Expectation:
    """Apply the same SDM operation after substituting an addressing mode."""
    reads, writes = effects(op, data)
    move = MOVE
    if op.wide and op.form == "CALL rel32" and _relative_delta(op) == len(data) + move:
        # SDM vol. 2A CALL. A zero rel32 would suppress the CET shadow-stack push.
        move += 1
    targets, moved = _flow(op, op.form, data, move)
    reason = _position(op, len(data))
    return Expectation(
        data, kind(op), targets, "fixed" if reason else moved,
        ",".join(sorted([*reads, *_extra_memory(op, op.form)])) or "-",
        ",".join(sorted(writes)) or "-", reason, move=move, unique_targets=True,
    )
