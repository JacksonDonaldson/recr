"""Intel SDM vol. 2A ADD (83 /0 ib) and the SLEIGH P-code input rules."""

from __future__ import annotations

import pytest

from ir import Address, InstructionType, StateSpaceKind
from isa.isa import DecodedFlow
from isa.sleigher import X86Sleigher
from isa.sleigher.sla import (
    A_S, A_VAL, E_CONST_HANDLE, OP_CBRANCH, OP_COPY, OP_LABEL, Constructor, ConstTpl,
    ConstructTpl, OpTpl, ResolvedConstructor, SlaElement, SlaError, VarnodeTpl, _Interner, _parse_const,
)

ADD_EAX_0X20 = b"\x83\xc0\x20"


@pytest.mark.parametrize("selector", [-1, 4, 99, "bad", None])
def test_invalid_handle_selector_in_sla(selector: int | str | None) -> None:
    element = SlaElement(E_CONST_HANDLE, {A_VAL: 1})
    if selector is not None:
        element.attributes[A_S] = selector
    with pytest.raises(SlaError, match=f"unknown handle selector {selector}"):
        _parse_const(element, _Interner())


def test_invalid_selector_on_unresolved_handle(sleigher: X86Sleigher) -> None:
    # A legal selector can return None for the immediate in MOV EAX, 1.
    data = bytes.fromhex("b801000000")
    spec = sleigher.spec
    resolved = spec.resolve(data, sleigher.context)
    assert resolved is not None
    assert spec._const_value(ConstTpl("handle", 1, 1), resolved, data, resolved.context, 0) is None
    bad = ConstTpl("handle", 1, 99)
    with pytest.raises(SlaError, match="unknown handle selector 99"):
        spec._const_value(bad, resolved, data, resolved.context, 0)


def test_parse_add_modifies_rax(sleigher: X86Sleigher) -> None:
    instruction = sleigher.parse(ADD_EAX_0X20)

    assert instruction is not None
    assert instruction.original_data == b"\x83\xc0\x20"
    assert instruction.length == 3
    assert instruction.type is InstructionType.ARITHMETIC

    registers = [
        state
        for state in instruction.modifies
        if state.kind is StateSpaceKind.REGISTER
    ]
    assert any(state.name == "RAX" and state.size == 8 for state in registers)
    assert any(state.kind is StateSpaceKind.FLAG for state in instruction.modifies)

    assert any(
        state.kind is StateSpaceKind.REGISTER and state.name == "RAX"
        for state in instruction.depends_on
    )

    assert instruction.flows_from == []
    assert instruction.flows_to == [Address.absolute(3)]


def test_reassemble_position_independent_instruction(
    sleigher: X86Sleigher,
) -> None:
    instruction = sleigher.parse(ADD_EAX_0X20)
    assert instruction is not None

    moved = sleigher.reassemble(instruction, 0x401000)

    assert moved is not None
    assert moved.address == 0x401000
    for decoded in (instruction, moved):
        assert decoded.original_data == ADD_EAX_0X20
        assert decoded.length == 3
        assert decoded.type is InstructionType.ARITHMETIC
        assert {(s.kind, s.name, s.size) for s in decoded.depends_on} == {(StateSpaceKind.REGISTER, "RAX", 8)}
        assert {(s.kind, s.name, s.size) for s in decoded.modifies} == {
            (StateSpaceKind.REGISTER, "RAX", 8), (StateSpaceKind.FLAG, "flags", 1),
        }
    assert moved.flows_from == []
    assert moved.flows_to == [Address.absolute(0x401003)]


@pytest.mark.parametrize("write_size,skip,inputs", [
    (2, False, {"RBX"}),  # AX := BX defines every byte of AX.
    (1, False, {"RBX", "RAX"}),  # AL := BL leaves AH unchanged.
    (2, True, {"RBX", "RDX", "RAX"}),  # A branch can bypass AX := BX.
])
def test_incoming_register_bytes(
    sleigher: X86Sleigher, write_size: int, skip: bool, inputs: set[str],
) -> None:
    """Ghidra 12.2 P-Code Reference COPY and CBRANCH, then ir.md register aliasing."""
    spec = sleigher.spec
    space = ConstTpl("spaceid", spec._space_index("register"))

    def register(offset: int, size: int) -> VarnodeTpl:
        return VarnodeTpl(space, ConstTpl("real", offset), ConstTpl("real", size))

    # Synthetic templates use ia.sinc's 64-bit register layout. Each
    # sequence ends in CX := AX. Only incoming values can be dependencies.
    write = OpTpl(OP_COPY, register(0, write_size), (register(24, write_size),))
    read = OpTpl(OP_COPY, register(8, 2), (register(0, 2),))
    if skip:
        label = VarnodeTpl(ConstTpl("spaceid", 0), ConstTpl("real", 0), ConstTpl("real", 4))
        branch = OpTpl(OP_CBRANCH, None, (label, register(16, 1)))
        ops = (branch, write, OpTpl(OP_LABEL, None, (label,)), read)
    else:
        ops = (write, read)
    constructor = Constructor(0, 0, 1, [], [("text", "EXAMPLE")], [], ConstructTpl(None, ops))
    resolved = ResolvedConstructor(constructor, 0, 1)
    flow = DecodedFlow(0, 1, InstructionType.ARITHMETIC, (Address.absolute(1),))
    writes, reads = spec._compute_state_effects(b"", flow, resolved, 0)
    assert {s.name for s in reads} == inputs
    assert {s.name for s in writes} == {"RAX", "RCX"}
