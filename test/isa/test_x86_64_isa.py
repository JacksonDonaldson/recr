"""Intel SDM vol. 2A chapter 2 addressing, operand fields and IR movement."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from binary.raw import RawBinary, Region
from ir import Address, Instruction, InstructionType
from isa.x86_64 import X86_64ISA
from test.isa.intel_manual import expectation
from test.isa.manual_cases import BASE, MOVE, Image, check_encoding, check_prefixes


class _BoundedBinary:
    """Binary stand-in that rejects reads crossing the mapped region."""

    def __init__(self, data: bytes) -> None:
        self.data = data

    def read(self, address: int, length: int) -> bytes:
        if address < 0 or address + length > len(self.data):
            raise ValueError(f"virtual address {address:#x} is not mapped")
        return self.data[address : address + length]


def test_disassemble_clamps_read_to_mapped_memory(
    x86_64_isa: X86_64ISA,
) -> None:
    instruction_bytes = bytes.fromhex("488b442408")
    data = b"\x90" * 13 + instruction_bytes

    instruction = x86_64_isa.disassemble(_BoundedBinary(data), 13)

    assert instruction.original_data == instruction_bytes
    assert instruction.length == len(instruction_bytes)
    assert instruction.flows_from == []
    assert instruction.flows_to == [Address.absolute(13 + len(instruction_bytes))]


def test_disassemble_rejects_unmapped_address(
    x86_64_isa: X86_64ISA,
) -> None:
    with pytest.raises(ValueError, match="cannot read instruction bytes"):
        x86_64_isa.disassemble(_BoundedBinary(b"\x90"), 1)


def test_decode_flows_clamps_read_to_mapped_memory(
    x86_64_isa: X86_64ISA,
) -> None:
    instruction_bytes = bytes.fromhex("488b442408")
    data = b"\x90" * 13 + instruction_bytes

    flow = x86_64_isa.decode_flows(_BoundedBinary(data), 13)

    assert flow.address == 13
    assert flow.length == len(instruction_bytes)
    assert flow.type is InstructionType.ARITHMETIC
    assert flow.flows_to == (Address.absolute(13 + len(instruction_bytes)),)


def test_decode_flows_rejects_unmapped_address(
    x86_64_isa: X86_64ISA,
) -> None:
    with pytest.raises(ValueError, match="cannot read instruction bytes"):
        x86_64_isa.decode_flows(_BoundedBinary(b"\x90"), 1)


@pytest.mark.parametrize(
    "data",
    [b"\x48", b"\x66", b"\x0f", b"\x62", bytes.fromhex("83c0")],
    ids=[
        "lone-rex",
        "lone-operand-size",
        "lone-opcode-0f",
        "lone-evex",
        "truncated-add",
    ],
)
def test_decode_flows_rejects_undecodable_bytes(
    data: bytes, x86_64_isa: X86_64ISA
) -> None:
    with pytest.raises(ValueError, match="cannot decode instruction"):
        x86_64_isa.decode_flows(_BoundedBinary(data), 0)


def _decode(x86_64_isa: X86_64ISA, data: bytes) -> Instruction:
    return x86_64_isa.disassemble(_BoundedBinary(data), 0)


def test_make_call_instruction_is_an_outline_call(
    x86_64_isa: X86_64ISA,
) -> None:
    call = x86_64_isa.make_call_instruction()

    assert call.type is InstructionType.OUTLINE_RESULT_CALL
    assert call.length == 5
    assert call.original_data == bytes.fromhex("e800000000")
    assert any(
        state.name == "RSP" for state in call.modifies
    )
    assert any(state.name == "RAX" for state in call.modifies)


@pytest.mark.parametrize("prefix", ["", "67", "48", "6648", "2e6748", "f2"])
@pytest.mark.parametrize("displacement", [0, 1, MOVE])
def test_relative_call_next(x86_64_isa: X86_64ISA, prefix: str, displacement: int) -> None:
    """SDM vol. 2A CALL. The next RIP includes prefixes and is pushed even for rel32 = 0."""
    raw = bytes.fromhex(prefix + "e8") + displacement.to_bytes(4, "little")
    assembly = f"CALL $+{len(raw) + displacement}"
    case = expectation(64, "CALL rel32", assembly, raw)
    assert (case.relocation == "fixed") is (displacement == 0)
    assert case.move != displacement
    check_encoding(x86_64_isa, assembly, raw, case)
    check_prefixes(x86_64_isa, assembly, raw)
    item = x86_64_isa.disassemble(Image(raw, BASE), BASE)
    assert not x86_64_isa.is_outlinable(item)
    if not displacement:
        assert not x86_64_isa.can_reorder_across(item)


@pytest.mark.parametrize("prefix", ["", "6748"])
@pytest.mark.parametrize("delta", [-64, 64])
def test_relocation_cannot_create_call_next(x86_64_isa: X86_64ISA, prefix: str, delta: int) -> None:
    """SDM vol. 2A CALL. CET pushes the shadow-stack link only for a nonzero rel32."""
    op = bytes.fromhex(prefix + "e8")
    raw = op + delta.to_bytes(4, "little", signed=True)
    item = x86_64_isa.disassemble(Image(raw, BASE), BASE)
    destination = BASE + delta
    assert item.flows_to[0] == Address.absolute(destination + len(raw))
    assert not x86_64_isa.can_encode(item, destination)
    with pytest.raises(ValueError, match="CALL"):
        x86_64_isa.required_length(item, destination)
    with pytest.raises(ValueError, match="CALL"):
        x86_64_isa.relocate_instruction(item, destination)
    for pc, disp in ((destination - 1, "01000000"), (destination + 1, "ffffffff")):
        assert x86_64_isa.can_encode(item, pc)
        assert x86_64_isa.required_length(item, pc) == len(raw)
        moved = x86_64_isa.relocate_instruction(item, pc)
        assert moved == x86_64_isa.disassemble(Image(op + bytes.fromhex(disp), pc), pc)
        assert moved.flows_to == [item.flows_to[0], Address.absolute(pc + len(raw))]


def test_outline_call_next_placeholder(x86_64_isa: X86_64ISA) -> None:
    """The outliner chooses an address and target after creating its E8 placeholder."""
    call = x86_64_isa.make_call_instruction()
    assert x86_64_isa.can_encode(call, BASE)
    assert x86_64_isa.required_length(call, BASE) == 5
    placed = x86_64_isa.relocate_instruction(call, BASE)
    patched = x86_64_isa.set_instruction_target(placed, Address.absolute(BASE + 6))
    assert patched.type is InstructionType.OUTLINE_RESULT_CALL
    assert patched.original_data == bytes.fromhex("e801000000")
    assert patched.flows_to == [Address.absolute(BASE + 6), Address.absolute(BASE + 5)]


def test_indirect_call_with_call_next_bytes(x86_64_isa: X86_64ISA) -> None:
    # FF /2 [RAX + RBP*8 + disp32]. The SIB and offset resemble CALL rel32.
    raw = bytes.fromhex("ff94 e800000000")
    item = x86_64_isa.disassemble(Image(raw, BASE), BASE)
    assert item.type is InstructionType.CALL and item.flows_to[0] == Address.unknown_nonlocal()
    assert x86_64_isa.can_encode(item, BASE + 64)
    assert x86_64_isa.required_length(item, BASE + 64) == len(raw)
    moved = x86_64_isa.relocate_instruction(item, BASE + 64)
    assert moved == x86_64_isa.disassemble(Image(raw, BASE + 64), BASE + 64)


@pytest.mark.parametrize("prefix,extended", [
    ("", False), ("48", False), ("41", True), ("49", True), ("6741", True), ("6649", True),
])
@pytest.mark.parametrize("modrm", [False, True], ids=["short", "modrm"])
def test_pop_register_stack_effect(x86_64_isa: X86_64ISA, prefix: str, extended: bool, modrm: bool) -> None:
    """SDM vol. 2B POP. REX.B extends both 58+rd and the r/m field of 8F /0."""
    names = "R8 R9 R10 R11 R12 R13 R14 R15" if extended else "RAX RCX RDX RBX RSP RBP RSI RDI"
    for index, name in enumerate(names.split()):
        opcode = bytes((0x8f, 0xc0 + index)) if modrm else bytes((0x58 + index,))
        raw = bytes.fromhex(prefix) + opcode
        assembly = "POP " + name
        case = expectation(64, "POP r/m64" if modrm else "POP r64", assembly, raw)
        check_encoding(x86_64_isa, assembly, raw, case)
        check_prefixes(x86_64_isa, assembly, raw)
        item = x86_64_isa.disassemble(Image(raw, BASE), BASE)
        expected = None if name == "RSP" else (-24, None if name == "RBP" else -16)
        assert x86_64_isa._stack_effect(item, -32, -16) == expected, assembly


@pytest.mark.parametrize("raw", ["665d", "668fc5", "66418fc5", "66489d", "66480fa1"])
def test_pop_register_conservative_stack_transfer(x86_64_isa: X86_64ISA, raw: str) -> None:
    """Keep narrow POPs and prefixed flags or segment transfers opaque to the slot walk."""
    item = x86_64_isa.disassemble(Image(bytes.fromhex(raw), BASE), BASE)
    assert x86_64_isa._stack_effect(item, -32, -16) is None


def test_make_return_instruction_is_a_ret(x86_64_isa: X86_64ISA) -> None:
    instruction = x86_64_isa.make_return_instruction()

    assert instruction.type is InstructionType.RET
    assert instruction.length == 1
    assert instruction.original_data == b"\xc3"
    assert instruction.flows_to == []


def test_set_instruction_target_patches_a_call(x86_64_isa: X86_64ISA) -> None:
    call = x86_64_isa.make_call_instruction()
    call.address = 0x1000

    patched = x86_64_isa.set_instruction_target(
        call, Address.absolute(0x2000)
    )

    assert patched.original_data == bytes.fromhex("e8fb0f0000")
    assert patched.type is InstructionType.OUTLINE_RESULT_CALL
    assert patched.flows_to == [
        Address.absolute(0x2000),
        Address.absolute(0x1005),
    ]


def test_set_instruction_target_patches_a_conditional_branch(
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = replace(
        _decode(x86_64_isa, bytes.fromhex("0f8400000000")),
        address=0x1000,
    )

    patched = x86_64_isa.set_instruction_target(
        instruction, Address.absolute(0x2000)
    )

    assert patched.original_data == bytes.fromhex("0f84fa0f0000")
    assert patched.flows_to == [
        Address.absolute(0x2000),
        Address.absolute(0x1006),
    ]


def test_set_instruction_target_rejects_out_of_range_target(
    x86_64_isa: X86_64ISA,
) -> None:
    call = x86_64_isa.make_call_instruction()
    call.address = 0x1000

    with pytest.raises(ValueError, match="does not fit"):
        x86_64_isa.set_instruction_target(
            call, Address.absolute(0x100000000)
        )


def test_set_instruction_target_rejects_instruction_without_target(
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = _decode(x86_64_isa, b"\x90")

    with pytest.raises(ValueError, match="has no direct target"):
        x86_64_isa.set_instruction_target(
            instruction, Address.absolute(0x2000)
        )


@pytest.mark.parametrize("encoded,read,write", [
    ("67488d0555000000", "", "RAX"), ("678d3df0ffffff", "", "RDI"),
    ("66678d0d00000000", "", "RCX"), ("64674c8d35ffffffff", "", "R14"),
    ("678b0555000000", "ram", "RAX"), ("6748893555000000", "RSI", "ram"),
    ("67418d0555000000", "", "RAX"),  # REX.B leaves the special addressing mode intact.
])
@pytest.mark.parametrize("source,destination", [
    (0x1000, 0x2000), (0x2_00001000, 0xfffffff8), (0xfffffff8, 0x2_80000000),
])
def test_eip_relative_relocation(
    x86_64_isa: X86_64ISA, encoded: str, read: str, write: str, source: int, destination: int,
) -> None:
    """SDM vol. 2A §2.2.1.6. Compute the effective address modulo 2**32."""
    data = bytes.fromhex(encoded)
    inst = x86_64_isa._sleigher.parse(data, source)
    assert inst is not None and inst.original_data == data
    assert x86_64_isa.can_encode(inst, inst.address)
    assert x86_64_isa.can_encode(inst, destination)
    assert x86_64_isa.required_length(inst, destination) == len(data)
    target = (source + len(data) + int.from_bytes(data[-4:], "little")) % 2**32
    disp = (target - destination - len(data)) % 2**32
    expected = data[:-4] + disp.to_bytes(4, "little")
    moved = x86_64_isa.relocate_instruction(inst, destination)
    assert moved.original_data == expected
    for item, address in ((inst, source), (moved, destination)):
        assert item.address == address and item.length == len(data)
        assert item.type is InstructionType.ARITHMETIC
        assert item.flows_to == [Address.absolute(address + len(data))]
        assert {s.name for s in item.depends_on} == set(read.split())
        assert {s.name for s in item.modifies} == {write}
    assert moved == x86_64_isa._sleigher.parse(expected, destination)
    assert x86_64_isa.outline_key(inst) == x86_64_isa.outline_key(moved)
    other = x86_64_isa._sleigher.parse(data, source + 1)
    assert other is not None and x86_64_isa.outline_key(inst) != x86_64_isa.outline_key(other)
    assert x86_64_isa.can_encode(moved, source)
    assert x86_64_isa.relocate_instruction(moved, source) == inst


@pytest.mark.parametrize("encoding, immediate", [
    ("67488d0555000000", 0), ("67833d5500000001", 1), ("67813d5500000001000000", 4),
])
def test_eip_wrapping_address_scan(
    x86_64_isa: X86_64ISA, tmp_path: Path, encoding: str, immediate: int,
) -> None:
    """SDM §2.2.1.6, address truncation applies to data including an immediate tail."""
    code = bytes.fromhex(encoding)
    path = tmp_path / "image"
    base = 2**32 + 0x2000
    path.write_bytes(code)
    binary = RawBinary(path, [Region(base, 0, len(code), 5)])
    destination = 0x2000 + len(code) + 0x55
    references = x86_64_isa.iter_rip_references
    assert list(references(binary, base, base + 1, {destination})) == [(base, destination)]
    assert not list(references(binary, base, base + 1, {destination + 2**32}))
    # Starting at the opcode drops 67H, so this candidate uses full RIP.
    assert not list(references(binary, base + 1, base + 2, {destination}))
    assert list(references(binary, base + 1, base + 2, {destination + 2**32})) == [
        (base + 1, destination + 2**32),
    ]
    if immediate:
        assert not list(references(binary, base, base + 1, {destination - immediate}))


def test_address_override_on_near_branch(x86_64_isa: X86_64ISA) -> None:
    # SDM JMP rel32, 67H does not truncate a near branch target.
    pc = 2**32 + 0x2000
    instruction = x86_64_isa._sleigher.parse(bytes.fromhex("67e900000000"), pc)
    assert instruction is not None
    assert instruction.flows_to == [Address.absolute(pc + 6)]
    assert not x86_64_isa.can_encode(instruction, 0x2000)


@pytest.mark.parametrize("encoded", ["67488d042555000000", "67488d4555", "488d0567000000"])
def test_other_lea_forms_remain_relocatable(x86_64_isa: X86_64ISA, encoded: str) -> None:
    inst = _decode(x86_64_isa, bytes.fromhex(encoded))
    assert x86_64_isa.can_encode(inst, 0x2000)
    assert x86_64_isa.is_outlinable(inst)


def test_relocate_instruction_preserves_rip_relative_target(
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = _decode(x86_64_isa, bytes.fromhex("8b0510000000"))

    assert x86_64_isa.can_encode(instruction, 0x1000)
    assert x86_64_isa.required_length(instruction, 0x1000) == 6
    relocated = x86_64_isa.relocate_instruction(instruction, 0x1000)

    assert relocated.address == 0x1000
    assert relocated.length == instruction.length == 6
    assert relocated.original_data == bytes.fromhex("8b0510f0ffff")
    assert relocated.flows_from == []
    assert relocated.flows_to == [Address.absolute(0x1006)]


def test_relocate_instruction_rejects_out_of_range_address(
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = _decode(x86_64_isa, bytes.fromhex("8b0510000000"))

    assert not x86_64_isa.can_encode(instruction, 0x100000000)
    with pytest.raises(ValueError, match="cannot relocate"):
        x86_64_isa.relocate_instruction(instruction, 0x100000000)


def test_can_encode_and_required_length(
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = _decode(x86_64_isa, bytes.fromhex("8b0510000000"))

    assert x86_64_isa.can_encode(instruction, 0) is True
    assert x86_64_isa.can_encode(instruction, 0x1000) is True
    assert x86_64_isa.can_encode(instruction, 0x100000000) is False
    assert x86_64_isa.required_length(instruction, 0) == 6
    assert x86_64_isa.required_length(instruction, 0x1000) == 6

    with pytest.raises(ValueError, match="cannot encode"):
        x86_64_isa.required_length(instruction, 0x100000000)


def test_position_independent_instruction_encodes_anywhere(
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = _decode(x86_64_isa, b"\x90")

    assert x86_64_isa.can_encode(instruction, 0x100000000) is True
    assert x86_64_isa.required_length(instruction, 0x100000000) == 1


def test_try_interpret_as_pointer_reads_both_widths(
    x86_64_isa: X86_64ISA,
) -> None:
    binary = _BoundedBinary(
        b"\x56\x11\x40\x00\x00\x00\x00\x00" + b"\xff" * 8
    )

    assert x86_64_isa.try_interpret_as_pointer(binary, 0) == {
        Address.absolute(0x401156)
    }
    assert x86_64_isa.try_interpret_as_pointer(binary, 8) == {
        Address.absolute(0xFFFFFFFFFFFFFFFF),
        Address.absolute(0xFFFFFFFF),
    }


def test_try_interpret_as_pointer_falls_back_to_32_bits(
    x86_64_isa: X86_64ISA,
) -> None:
    binary = _BoundedBinary(b"\0" * 4 + b"\x56\x11\x40\x00")

    assert x86_64_isa.try_interpret_as_pointer(binary, 4) == {
        Address.absolute(0x401156)
    }


@pytest.mark.parametrize(("word", "expected"), [
    (0x7FFFFFFF, {0x7FFFFFFF}),
    (0x80000000, {0x80000000, 0xFFFFFFFF80000000}),
    (0xFFFFFFFF, {0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF}),
])
def test_signed_immediate_readings(x86_64_isa: X86_64ISA, word: int, expected: set[int]) -> None:
    data = word.to_bytes(4, "little")
    binary = _BoundedBinary(data + b"\x01\x00\x00\x00" + data)
    readings = {Address.absolute(value) for value in expected}
    assert x86_64_isa.try_interpret_as_pointer(binary, 0) == readings | {Address.absolute(0x100000000 + word)}
    assert x86_64_isa.try_interpret_as_pointer(binary, 8) == readings
    assert not x86_64_isa.try_interpret_as_pointer(binary, 9)


def test_try_interpret_as_pointer_rejects_unmapped_offsets(
    x86_64_isa: X86_64ISA,
) -> None:
    binary = _BoundedBinary(b"\0" * 8)

    assert x86_64_isa.try_interpret_as_pointer(binary, -1) == set()
    assert x86_64_isa.try_interpret_as_pointer(binary, 5) == set()
    assert x86_64_isa.try_interpret_as_pointer(binary, 8) == set()


def test_is_outlinable_accepts_empty_flows(
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = replace(
        _decode(x86_64_isa, b"\x90"),
        address=0x1000,
        flows_from=[],
        flows_to=[],
    )

    assert x86_64_isa.is_outlinable(instruction) is True


def test_is_outlinable_accepts_fallthrough_without_flows_from(
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = replace(
        _decode(x86_64_isa, b"\x90"),
        address=0x1000,
        flows_from=[],
        flows_to=[Address.absolute(0x1001)],
    )

    assert x86_64_isa.is_outlinable(instruction) is True


def test_is_outlinable_accepts_single_fallthrough_flow(
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = replace(
        _decode(x86_64_isa, b"\x90"),
        address=0x1000,
        flows_from=[Address.absolute(0x1000)],
        flows_to=[Address.absolute(0x1001)],
    )

    assert x86_64_isa.is_outlinable(instruction) is True


def test_is_outlinable_rejects_non_fallthrough_flow(
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = replace(
        _decode(x86_64_isa, b"\x90"),
        address=0x1000,
        flows_from=[Address.absolute(0x1000)],
        flows_to=[Address.absolute(0x1002)],
    )

    assert x86_64_isa.is_outlinable(instruction) is False


def test_is_outlinable_rejects_unpaired_flow(
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = replace(
        _decode(x86_64_isa, b"\x90"),
        address=0x1000,
        flows_from=[Address.absolute(0x1000)],
    )

    assert x86_64_isa.is_outlinable(instruction) is False


def test_is_outlinable_accepts_multi_byte_fallthrough(
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = replace(
        _decode(x86_64_isa, bytes.fromhex("83c020")),
        address=0x1000,
        flows_from=[Address.absolute(0x1000)],
        flows_to=[Address.absolute(0x1003)],
    )

    assert x86_64_isa.is_outlinable(instruction) is True


def test_is_outlinable_accepts_predecessor_address_in_flows_from(
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = replace(
        _decode(x86_64_isa, b"\x90"),
        address=0x1000,
        flows_from=[Address.absolute(0x0FFF)],
        flows_to=[Address.absolute(0x1001)],
    )

    assert x86_64_isa.is_outlinable(instruction) is True


def test_is_outlinable_accepts_multiple_predecessors(
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = replace(
        _decode(x86_64_isa, b"\x90"),
        address=0x1000,
        flows_from=[
            Address.absolute(0x0FFE),
            Address.absolute(0x0FFF),
        ],
        flows_to=[Address.absolute(0x1001)],
    )

    assert x86_64_isa.is_outlinable(instruction) is True


def test_is_outlinable_rejects_endbr64(x86_64_isa: X86_64ISA) -> None:
    instruction = replace(
        _decode(x86_64_isa, bytes.fromhex("f30f1efa")),
        address=0x1000,
        flows_from=[Address.absolute(0x0FFF)],
        flows_to=[Address.absolute(0x1004)],
    )

    assert x86_64_isa.is_outlinable(instruction) is False


def test_outline_call_and_return_lengths(x86_64_isa: X86_64ISA) -> None:
    assert x86_64_isa.call_instruction_length() == 5
    assert x86_64_isa.ret_instruction_length() == 1


def test_is_outlinable_rejects_outline_result_call(
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = replace(
        _decode(x86_64_isa, b"\x90"),
        type=InstructionType.OUTLINE_RESULT_CALL,
    )

    assert x86_64_isa.is_outlinable(instruction) is False


def test_is_outlinable_rejects_undecodable_instruction(
    x86_64_isa: X86_64ISA,
) -> None:
    instruction = Instruction(
        original_data=b"\xd6",
        type=InstructionType.ARITHMETIC,
        length=1,
    )

    assert x86_64_isa.is_outlinable(instruction) is False
    with pytest.raises(ValueError):
        x86_64_isa.add_extra_stack_space(instruction, 8)
