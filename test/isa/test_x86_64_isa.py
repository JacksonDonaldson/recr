"""Intel SDM vol. 2A chapter 2 addressing, operand fields and IR movement."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess

import pytest
import unicorn
from unicorn import x86_const as x86

from binary.raw import RawBinary, Region
from ir import Address, BasicBlock, Function, Instruction, InstructionType
from isa.isa import DecodedFlow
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
    assert case.relocation == "fixed"
    check_encoding(x86_64_isa, assembly, raw, case)
    check_prefixes(x86_64_isa, assembly, raw)
    item = x86_64_isa.disassemble(Image(raw, BASE), BASE)
    assert not x86_64_isa.is_outlinable(item)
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
    for pc in (destination - 1, destination, destination + 1):
        assert not x86_64_isa.can_encode(item, pc)
        with pytest.raises(ValueError, match="CALL"):
            x86_64_isa.required_length(item, pc)
        with pytest.raises(ValueError, match="CALL"):
            x86_64_isa.relocate_instruction(item, pc)


RIP_SPACE = 1 << 64


@pytest.mark.parametrize("source,target", [(0x10, RIP_SPACE - 16), (RIP_SPACE - 32, 16)])
@pytest.mark.parametrize("assembly,opcode,width,tail", [
    ("jmp short {}", "eb", 1, ""),
    ("jne short {}", "75", 1, ""),
    ("loop {}", "e2", 1, ""),
    ("jmp near {}", "e9", 4, ""),
    ("jne near {}", "0f85", 4, ""),
    ("call {}", "e8", 4, ""),
    ("xbegin {}", "c7f8", 4, ""),
    ("data16 xbegin {}", "66c7f8", 2, ""),
    ("lea rax,[rel {}]", "488d05", 4, ""),
    ("mov rdx,[rel {}]", "488b15", 4, ""),
    ("mov [rel {}],rdx", "488915", 4, ""),
    ("cmp dword [rel {}],byte 1", "833d", 4, "01"),
])
def test_rip_wrap(
    x86_64_isa: X86_64ISA, tmp_path: Path, source: int, target: int, assembly: str, opcode: str, width: int, tail: str,
) -> None:
    """SDM vol. 2A §§2.2.1.6, CALL/Jcc/JMP, XBEGIN. Signed fields add to the next 64-bit RIP."""
    isa = x86_64_isa
    head, end = bytes.fromhex(opcode), bytes.fromhex(tail)
    length = len(head) + width + len(end)
    limit = 1 << (width * 8 - 1)
    # Use NASM's local offsets on both sides of zero. A linear subtraction
    # of the unsigned absolute addresses would give a distance near 2**64.
    delta = -32 if source == 0x10 else 48
    controls = "rel" not in assembly
    kind = (InstructionType.CALL if opcode == "e8" else InstructionType.BRANCH) if controls else InstructionType.ARITHMETIC
    displacements = [delta - length, (16 if source == 0x10 else -16) - length, -limit, limit - 1]
    symbol = "." if width == 2 else "$"
    lines = [assembly.format(f"{symbol}+({distance + length})") for distance in displacements]
    asm, binary = tmp_path / "rip.asm", tmp_path / "rip.bin"
    if width == 2:
        # NASM 3.02 does not support XBEGIN rel16 in long mode.
        obj = tmp_path / "rip.o"
        subprocess.run(["as", "--64", "-o", obj], input="\n".join(lines) + "\n", text=True, check=True)
        subprocess.run(["objcopy", "-O", "binary", "-j", ".text", obj, binary], check=True)
    else:
        asm.write_text("bits 64\n" + "\n".join(lines) + "\n")
        subprocess.run(["nasm", "-f", "bin", asm, "-o", binary], check=True)
    encodings = [head + value.to_bytes(width, "little", signed=True) + end for value in displacements]
    assert binary.read_bytes() == b"".join(encodings)
    original = isa.disassemble(Image(encodings[0], source), source)
    # Only generated calls may move. Exercise their rel32 limits as well.
    if kind is InstructionType.CALL:
        original = isa.set_instruction_target(replace(isa.make_call_instruction(), address=source),
                                              Address.absolute(target))
    for distance, data in zip(displacements, encodings, strict=True):
        pc = (target - length - distance) % RIP_SPACE
        assert isa.can_encode(original, pc)
        assert isa.required_length(original, pc) == length
        moved = isa.relocate_instruction(original, pc)
        image = Image(data, pc)
        assert replace(moved, type=kind) == isa.disassemble(image, pc)
        assert moved.type is original.type
        assert moved.modifies == original.modifies and moved.depends_on == original.depends_on
        flows = (Address.absolute(target),) if controls else ()
        if not assembly.startswith("jmp"):
            flows += (Address.absolute((pc + length) % RIP_SPACE),)
        assert isa.decode_flows(image, pc) == DecodedFlow(pc, length, kind, flows)
        assert tuple(moved.flows_to) == flows
        if controls:
            assert list(isa.iter_control_flow_references(image, pc, pc + 1, {target})) == [(pc, target)]
            assert isa.set_instruction_target(moved, Address.absolute(target)).original_data == data
        else:
            assert isa.outline_key(original) == isa.outline_key(moved)
            path = tmp_path / "image"
            path.write_bytes(data)
            raw = RawBinary(path, [Region(pc, 0, length, 5)])
            assert list(isa.iter_rip_references(raw, pc, pc + 1, {target})) == [(pc, target)]
    for distance in (-limit - 1, limit):
        pc = (target - length - distance) % RIP_SPACE
        assert not isa.can_encode(original, pc)
        with pytest.raises(ValueError):
            isa.required_length(original, pc)
        with pytest.raises(ValueError):
            isa.relocate_instruction(original, pc)
        if controls:
            with pytest.raises(ValueError):
                isa.set_instruction_target(original, Address.absolute((source + length + distance) % RIP_SPACE))


def test_wrapped_lea_execution(x86_64_isa: X86_64ISA) -> None:
    """Observe the unsigned address as data, without dereferencing the high page."""
    pc = 16
    raw = bytes.fromhex("488d05d9ffffff")  # RIP after LEA is 23, disp32 is -39.
    item = x86_64_isa.disassemble(Image(raw, pc), pc)
    assert x86_64_isa.can_encode(item, 80)
    for ins in (item, x86_64_isa.relocate_instruction(item, 80)):
        cpu = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64)
        cpu.mem_map(0, 4096)
        cpu.mem_write(ins.address, ins.original_data)
        cpu.emu_start(ins.address, ins.address + len(raw), count=1)
        assert cpu.reg_read(x86.UC_X86_REG_RAX) == RIP_SPACE - 16
        assert list(ins.flows_to) == [Address.absolute(cpu.reg_read(x86.UC_X86_REG_RIP))]


@pytest.mark.parametrize("raw", ["90", "7407", "e808000000", "488d0507000000"])
def test_rip_end_of_address_space(x86_64_isa: X86_64ISA, raw: str) -> None:
    data = bytes.fromhex(raw)
    pc = RIP_SPACE - len(data)
    image = Image(data, pc)
    item = x86_64_isa.disassemble(image, pc)
    assert item.flows_to[-1] == Address.absolute(0)
    assert x86_64_isa.fallthrough_target(item) == 0
    assert x86_64_isa.decode_flows(image, pc).flows_to == tuple(item.flows_to)
    if item.type is InstructionType.CALL:
        assert list(x86_64_isa.iter_control_flow_references(image, pc, pc + 1, {0, 8})) == [(pc, 8)]
        following = x86_64_isa.disassemble(Image(b"\x90", 0), 0)
        function = Function("wrap", 0, pc, len(data) + 1)
        function.basic_blocks = [BasicBlock(Address.absolute(i.address), function, [i]) for i in (item, following)]
        assert x86_64_isa._block_entry_states(function) == {pc: {(0, None)}, 0: {(0, None)}}
    assert x86_64_isa.can_encode(item, pc)
    for invalid in (-1, pc + 1, RIP_SPACE):
        assert not x86_64_isa.can_encode(item, invalid)
        with pytest.raises(ValueError):
            x86_64_isa.required_length(item, invalid)
        with pytest.raises(ValueError):
            x86_64_isa.relocate_instruction(item, invalid)


def test_wrapped_call_next_and_66h(x86_64_isa: X86_64ISA) -> None:
    # A wrapped nonzero displacement must not become zero (CET).
    for pc, delta in ((16, -32), (RIP_SPACE - 16, 32)):
        data = b"\xe8" + delta.to_bytes(4, "little", signed=True)
        item = x86_64_isa.disassemble(Image(data, pc), pc)
        dest = (pc + delta) % RIP_SPACE
        assert not x86_64_isa.can_encode(item, dest)
        with pytest.raises(ValueError, match="CALL"):
            x86_64_isa.required_length(item, dest)
        with pytest.raises(ValueError, match="CALL"):
            x86_64_isa.relocate_instruction(item, dest)
        assert not x86_64_isa.can_encode(item, dest + 1)
    # Intel and AMD agree exactly when the wrapped taken target fits IP.
    pc = RIP_SPACE - 16
    data = bytes.fromhex("66eb0d")
    item = x86_64_isa.disassemble(Image(data, pc), pc)
    assert item.flows_to == [Address.absolute(0)]
    for invalid in (-1, RIP_SPACE):
        with pytest.raises(ValueError):
            x86_64_isa.set_instruction_target(item, Address.absolute(invalid))
    with pytest.raises(ValueError, match="66H"):
        x86_64_isa.decode_flows(Image(data, pc - 1), pc - 1)


def test_outline_skip_above_4g(x86_64_isa: X86_64ISA) -> None:
    pc = RIP_SPACE - 16
    call = x86_64_isa.disassemble(Image(bytes.fromhex("ffd7"), pc), pc)
    function = Function("site", 0, pc - 12, 14)
    function.basic_blocks = [BasicBlock(Address.absolute(pc), function, [call])]
    jump = x86_64_isa.make_outline_skip(function, pc - 7, pc)
    assert jump is not None and jump.original_data == bytes.fromhex("eb05")
    assert jump.flows_to == [Address.absolute(pc)]
    assert x86_64_isa.make_outline_skip(function, pc + 2, pc + 6) is None
    with pytest.raises(ValueError, match="no room"):
        x86_64_isa.make_outline_skip(function, pc - 2, pc)
    with pytest.raises(ValueError, match="signed 32-bit"):
        x86_64_isa.make_outline_skip(function, pc - 5 - (1 << 31), pc)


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


@pytest.mark.parametrize("encoding", [
    "ffd7", "41ffd7", "ff1550000000", "67ff1550000000",
    "ff94 e800000000",  # FF /2 with SIB and offset resembling CALL rel32.
])
def test_indirect_call_pins_return_rip(x86_64_isa: X86_64ISA, encoding: str) -> None:
    raw = bytes.fromhex(encoding)
    item = x86_64_isa.disassemble(Image(raw, BASE), BASE)
    assert item.type is InstructionType.CALL and item.flows_to[0] == Address.unknown_nonlocal()
    assert not x86_64_isa.can_reorder_across(item)
    assert x86_64_isa.can_encode(item, BASE)
    assert x86_64_isa.required_length(item, BASE) == len(raw)
    assert x86_64_isa.relocate_instruction(item, BASE) == item
    assert not x86_64_isa.can_encode(item, BASE + 64)
    with pytest.raises(ValueError, match="CALL"):
        x86_64_isa.required_length(item, BASE + 64)
    with pytest.raises(ValueError, match="CALL"):
        x86_64_isa.relocate_instruction(item, BASE + 64)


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
