"""IA-32 decode, state effects, reference scanning, and relinking.

Intel SDM vol. 2A Tables 2-1–2-3 and individual Operation and Flags
Affected entries, projected onto the register aliases in ir.md.
"""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from binary.raw import RawBinary, Region
from ir import Address, InstructionType
from isa import X86_32ISA
from isa.isa import DecodedFlow
from recompiler.target import X86_32
from test.isa.intel_operands import ARGUMENTS, CALLEE_SAVED, tracked, typed


# State pairs are writes and reads, using canonical registers and the width
# declared by the operand. The cases cover legacy and modern encodings.
STATE_CASES = (
    ("inc eax", "40", "EAX:4 flags:1", "EAX:4"),
    ("mov bl, ah", "88e3", "EBX:4", "EAX:4"),
    ("inc cx", "6641", "ECX:4 flags:1", "ECX:4"),
    ("mov eax, [esp+4]", "8b442404", "EAX:4", "ESP:4 ram:4"),
    ("a16 mov eax, [bp+si+1]", "678b4201", "EAX:4", "EBP:4 ESI:4 SS:2 ram:4"),
    ("mov eax, [fs:dword 0]", "64a100000000", "EAX:4", "FS:2 FS_OFFSET:4 ram:4"),
    ("mov eax, [dword 0x12345678]", "a178563412", "EAX:4", "ram:4"),
    ("mov [dword 0x12345678], eax", "a378563412", "ram:4", "EAX:4"),
    ("lea eax, [0x12345678]", "8d0578563412", "EAX:4", ""),
    ("bswap eax", "0fc8", "EAX:4", "EAX:4"),
    ("rep movsb", "f3a4", "ECX:4 EDI:4 ESI:4 ram:1", "ECX:4 EDI:4 ES:2 ESI:4 flags:1 ram:1"),
    ("cmovz eax, ebx", "0f44c3", "EAX:4", "EBX:4 flags:1"),
    ("addps xmm0, xmm1", "0f58c1", "ZMM0:64 MXCSR:4", "ZMM0:64 ZMM1:64 MXCSR:4"),
    ("paddb mm0, mm1", "0ffcc1", "MM0:8 FPUStatusWord:2 FPUTagWord:2",
     "MM0:8 MM1:8 FPUControlWord:2 FPUStatusWord:2"),
    ("paddb xmm0, xmm1", "660ffcc1", "ZMM0:64", "ZMM0:64 ZMM1:64"),
    ("vpaddb xmm0, xmm0, xmm1", "c5f9fcc1", "ZMM0:64", "ZMM0:64 ZMM1:64"),
    ("vpaddd zmm0, zmm1, zmm2", "62f17548fec2", "ZMM0:64", "ZMM1:64 ZMM2:64"),
    ("fadd st0, st1", "d8c1", "FPUInstructionPointer:4 FPUDataPointer:4 FPULastInstructionOpcode:2 "
     "ST0:10 FPUStatusWord:2 FPUTagWord:2 flags:1",
     "ST0:10 ST1:10 FPUControlWord:2 FPUStatusWord:2 FPUTagWord:2"),
    ("fnstsw ax", "dfe0", "EAX:4 FPUStatusWord:2 flags:1", "FPUStatusWord:2"),
    ("fwait", "9b", "FPUStatusWord:2 flags:1", "FPUControlWord:2 FPUStatusWord:2"),
    ("mov eax, cr0", "0f20c0", "EAX:4 flags:1", "CR0:4"),
    ("lock xadd [eax], ebx", "f00fc118", "EBX:4 flags:1 ram:4", "EAX:4 EBX:4 ram:4"),
    ("seto al", "0f90c0", "EAX:4", "flags:1"),
    ("imul eax, ebx, 3", "6bc303", "EAX:4 flags:1", "EBX:4"),
    ("enter 16, 0", "c8100000", "EBP:4 ESP:4 ram:1", "EBP:4 ESP:4"),
    ("popa", "61", "EAX:4 EBP:4 EBX:4 ECX:4 EDI:4 EDX:4 ESI:4 ESP:4", "ESP:4 ram:1"),
    ("endbr32", "f30f1efb", "", ""),
)

MALFORMED = (
    "0f", "26", "66", "67", "f0", "f2", "f3", "8f", "8ff8", "8dc0",
    "0f73c001", "c5f8", "c7f9", "d9d1", "fffe", "f089c0",
)


class Image:
    def __init__(self, data: bytes, base: int = 0x1000) -> None:
        self.data = data
        self.base = base

    def read(self, address: int, size: int) -> bytes:
        offset = address - self.base
        if not 0 <= offset <= offset + size <= len(self.data):
            raise ValueError("unmapped read")
        return self.data[offset:offset + size]


@pytest.fixture(scope="module")
def isa() -> X86_32ISA:
    return X86_32ISA()


@pytest.fixture(scope="module")
def assembled(tmp_path_factory) -> bytes:
    directory = tmp_path_factory.mktemp("x86-corpus")
    source, output = directory / "cases.asm", directory / "cases.bin"
    source.write_text("bits 32\n" + "\n".join(asm for asm, *_ in STATE_CASES) + "\n")
    subprocess.run(["nasm", "-f", "bin", source, "-o", output], check=True)
    return output.read_bytes()


def test_assembled_corpus_state_truncation_and_relocation(isa: X86_32ISA, assembled: bytes) -> None:
    assert assembled == b"".join(bytes.fromhex(raw) for _, raw, *_ in STATE_CASES)
    for asm, raw, writes, reads in STATE_CASES:
        data = bytes.fromhex(raw)
        start, destination = 0x1000, 0x8048001
        original = isa.disassemble(Image(data, start), start)
        assert original.address == start and original.original_data == data and original.length == len(data), asm
        assert original.type is InstructionType.ARITHMETIC
        assert original.flows_to == [Address.absolute(start + len(data))]
        assert isa.decode_flows(Image(data, start), start) == DecodedFlow(
            start, len(data), InstructionType.ARITHMETIC, (Address.absolute(start + len(data)),),
        )
        assert {f"{s.name}:{s.size}" for s in original.modifies} == set(writes.split()), asm
        assert {f"{s.name}:{s.size}" for s in original.depends_on} == set(reads.split()), asm
        for length in range(len(data)):
            for decode in (isa.disassemble, isa.decode_flows):
                with pytest.raises(ValueError, match="cannot decode" if length else "cannot read instruction bytes"):
                    decode(Image(data[:length], start), start)
        assert isa.can_encode(original, start)
        assert isa.required_length(original, start) == len(data)
        assert isa.relocate_instruction(original, start) == original
        if asm.startswith("fnstsw"):
            assert not isa.is_outlinable(original), asm
        if asm.startswith(("fadd", "endbr32")):
            assert not isa.is_outlinable(original), asm
            assert not isa.can_encode(original, destination), asm
            for encode in (isa.required_length, isa.relocate_instruction):
                with pytest.raises(ValueError, match="cannot move"):
                    encode(original, destination)
            continue
        assert isa.can_encode(original, destination), asm
        assert isa.required_length(original, destination) == len(data)
        moved = isa.relocate_instruction(original, destination)
        assert moved.original_data == data and moved.length == len(data), asm
        assert moved.address == destination and moved.type is InstructionType.ARITHMETIC, asm
        assert moved.flows_to == [Address.absolute(destination + len(data))], asm
        assert {f"{s.name}:{s.size}" for s in moved.modifies} == set(writes.split()), asm
        assert {f"{s.name}:{s.size}" for s in moved.depends_on} == set(reads.split()), asm
        assert moved == isa.disassemble(Image(data, destination), destination)
        assert isa.decode_flows(Image(data, destination), destination) == DecodedFlow(
            destination, len(data), InstructionType.ARITHMETIC, (Address.absolute(destination + len(data)),),
        )


@pytest.mark.parametrize("data", MALFORMED)
def test_malformed_encodings(isa: X86_32ISA, data: str) -> None:
    with pytest.raises(ValueError, match="cannot decode"):
        isa.disassemble(Image(bytes.fromhex(data)), 0x1000)


@pytest.mark.parametrize(("raw", "address", "target", "fallthrough"), [
    ("ebfd", 0, 0xFFFFFFFF, None),
    ("7502", 0xFFFFFFFC, 0, 0xFFFFFFFE),
    ("e9fb000000", 0xFFFFFF00, 0, None),
    ("660f850300", 0x8041000, 0x1008, 0x8041005),
    ("66e90100", 0x8041000, 0x1005, None),
    ("67e2fd", 0x23456, 0x23456, 0x23459),
    ("66e80100", 0x8041000, 0x1005, 0x8041004),
    ("66c7f80100", 0x8041000, 0x8041006, 0x8041005),
])
def test_flow_targets(isa, raw, address, target, fallthrough) -> None:
    image = Image(bytes.fromhex(raw), address)
    flow = isa.decode_flows(image, address)
    instruction = isa.disassemble(image, address)
    expected = (Address.absolute(target),)
    if fallthrough is not None:
        expected += (Address.absolute(fallthrough),)
    assert tuple(instruction.flows_to) == flow.flows_to == expected
    assert isa.fallthrough_target(instruction) == fallthrough


@pytest.mark.parametrize(("mnemonic", "opcode", "size", "target", "destination"), [
    ("jmp short", "eb", 1, 0x1081, 0x1000),
    ("jnz short", "75", 1, 0x0f82, 0x1000),
    ("jmp near", "e9", 4, 0xF0000100, 0x1000),
    ("jnz near", "0f85", 4, 0x100, 0xF0001000),
    ("jmp near word", "66e9", 2, 0x80, 0x1000),
])
def test_branch_retarget_matches_nasm(isa, tmp_path, mnemonic, opcode, size, target, destination) -> None:
    template = Image(bytes.fromhex(opcode) + bytes(size), destination)
    original = isa.disassemble(template, destination)
    length = len(template.data)
    assert original.length == length
    updated = isa.set_instruction_target(original, Address.absolute(target))
    source, output = tmp_path / "branch.asm", tmp_path / "branch.bin"
    # The NASM comparison uses the signed modular displacement explicitly for
    # wrapped targets, which do not fit NASM's linear absolute-address syntax.
    mask = (1 << (size * 8)) - 1
    displacement = (target - destination - length) & mask
    if displacement > mask // 2:
        displacement -= mask + 1
    source.write_text(f"bits 32\n{mnemonic} $ + ({length + displacement})\n")
    subprocess.run(["nasm", "-f", "bin", source, "-o", output], check=True)
    assert updated.original_data == output.read_bytes()
    fits = size != 1 or displacement != -128
    assert isa.can_encode(updated, destination + 1) is fits
    if fits:
        relocated = isa.relocate_instruction(updated, destination + 1)
        expected = bytes.fromhex(opcode) + ((displacement - 1) & mask).to_bytes(size, "little")
        assert relocated.original_data == expected
        assert relocated.flows_to[0] == Address.absolute(target)
    else:
        with pytest.raises(ValueError):
            isa.relocate_instruction(updated, destination + 1)
    if size == 1:
        for distance in (-129, 128):
            with pytest.raises(ValueError, match="does not fit"):
                isa.set_instruction_target(original, Address.absolute(destination + length + distance))


def test_call_stack_bias_and_pointer_scan(isa: X86_32ISA, tmp_path: Path) -> None:
    call = isa.disassemble(Image(bytes.fromhex("e801000000")), 0x1000)
    assert {(s.kind, s.name) for s in call.depends_on} == typed(ARGUMENTS[32])
    assert {(s.kind, s.name) for s in call.modifies} == typed(tracked(32) - CALLEE_SAVED[32])
    assert not isa.can_encode(call, 0x2000)
    assert X86_32.jump(0x1000, 0xF0001000) == bytes.fromhex("e9fbffffef")
    assert isa.set_instruction_target(isa.make_call_instruction(), Address.absolute(0xF0000000)).flows_to[0] == Address.absolute(0xF0000000)

    mov = isa.disassemble(Image(bytes.fromhex("8b442404")), 0x1000)
    assert isa.add_extra_stack_space(mov, 4).original_data == bytes.fromhex("8b442408")
    # The absolute offset in a moffs operand can resemble ModRM/SIB bytes.
    assert isa.is_outlinable(isa.disassemble(Image(bytes.fromhex("a104280000")), 0x1000))
    for raw in (
        "8b0424", "8b44247c", "8b440cff", "8b5429fc", "8b146d78563412",
        "648b4424ff", "678b4201", "89e0", "bc24000000",
    ):
        assert not isa.is_outlinable(isa.disassemble(Image(bytes.fromhex(raw)), 0x1000)), raw

    path = tmp_path / "pointers"
    path.write_bytes(bytes.fromhex("78563412efcdab"))
    image = RawBinary(path, [Region(0x1000, 0, 4, 5), Region(0x2000, 4, 3, 5)])
    assert isa.try_interpret_as_pointer(image, 0x1000) == {Address.absolute(0x12345678)}
    assert not isa.try_interpret_as_pointer(image, 0x1001)
    assert not isa.try_interpret_as_pointer(image, 0x2000)


def test_pc_relative_address_references(isa: X86_32ISA) -> None:
    # call next; pop ebx; lea eax,[ebx+0x12f]; call thunk; add edx,0x128
    # The thunk copies the saved EIP into EDX and returns.
    image = Image(bytes.fromhex("e800000000 5b 8d832f010000 e806000000 81c228010000 8b1424c3"))
    targets = {0x1134, 0x1139}
    assert list(isa.iter_address_references(image, 0x1000, 0x101B, targets)) == [
        (0x1006, 0x1134), (0x1011, 0x1139),
    ]
    assert list(isa.iter_address_references(image, 0x1000, 0x1006, targets)) == []


@pytest.mark.parametrize(("first", "second_target"), [
    ("8d4320", 0x1035),  # LEA EAX,[EBX+0x20] preserves EBX.
    ("8d5b20", 0x1055),  # LEA EBX,[EBX+0x20] updates EBX.
])
def test_consecutive_lea_references(isa: X86_32ISA, first: str, second_target: int) -> None:
    data = bytes.fromhex(f"e800000000 5b {first} 8d5330")
    image = Image(data)
    targets = {0x1025, 0x1035, 0x1055}
    assert list(isa.iter_address_references(image, 0x1000, 0x100C, targets)) == [
        (0x1006, 0x1025), (0x1009, second_target),
    ]


def test_pc_thunk_mixed_address_uses(isa: X86_32ISA) -> None:
    # The thunk sets EAX to 0x1005. ADD -8, LEA EDX,[EAX+4], ADD 16,
    # LEA EAX,[EAX-4], LEA ECX,[EAX+1]. Stop at the XOR that clears EAX.
    data = bytes.fromhex(
        "e819000000 83c0f8 8d5004 0510000000 8d80fcffffff 8d4801 31c0 8d4802 8b0424c3"
    )
    targets = {0x0FFD, 0x1001, 0x100D, 0x1009, 0x100A, 0x100B}
    assert list(isa.iter_address_references(Image(data), 0x1000, 0x1000 + len(data), targets)) == [
        (0x1005, 0x0FFD), (0x1008, 0x1001), (0x100B, 0x100D),
        (0x1010, 0x1009), (0x1016, 0x100A),
    ]


@pytest.mark.parametrize(("split", "permissions", "gap", "found"), [
    (3, 5, 0, True),  # Inside CALL.
    (5, 5, 0, True),  # Between CALL and POP.
    (6, 5, 0, True),  # Between POP and ADD.
    (12, 5, 0, True),  # Between ADDs.
    (15, 5, 0, True),  # Between ADD and LEA.
    (16, 5, 0, True),  # Inside LEA.
    (18, 5, 0, True),  # Between LEAs.
    (18, 4, 0, False),
    (18, 5, 1, False),
    (5, 4, 0, False),
    (5, 5, 1, False),
])
def test_pc_relative_references_across_raw_mappings(
    isa: X86_32ISA, tmp_path: Path, split: int, permissions: int, gap: int, found: bool,
) -> None:
    # CALL next; POP EBX; ADD EBX,1; ADD EBX,1; LEA EDX,[EBX+4]; LEA EAX,[EBX+0x12d].
    data = bytes.fromhex("e800000000 5b 81c301000000 83c301 8d5304 8d832d010000")
    path = tmp_path / "image"
    path.write_bytes(data[:split] + b"unmapped" + data[split:])
    start = 0x1000
    second = start + split + gap
    image = RawBinary(path, [
        Region(start, 0, split, 5),
        Region(second, split + len(b"unmapped"), len(data) - split, permissions),
    ])
    references = [
        reference
        for address, length in image.mapped_ranges()
        for reference in isa.iter_address_references(image, address, address + length, {0x1134})
    ]
    assert references == ([(0x1012, 0x1134)] if found else [])
    if found:
        image.write(0x1014, b"\x2e")
        assert list(isa.iter_address_references(image, start, start + len(data), {0x1134, 0x1135})) == [
            (0x1012, 0x1135),
        ]


def test_modrm_and_sib_addressing_matrix(isa: X86_32ISA) -> None:
    registers = ("EAX", "ECX", "EDX", "EBX", "ESP", "EBP", "ESI", "EDI")

    def check(encoding: bytes, dependencies: set[str]) -> None:
        instruction = isa.disassemble(Image(encoding), 0x1000)
        assert isa.can_encode(instruction, 0x2011)
        moved = isa.relocate_instruction(instruction, 0x2011)
        for ins, address in ((instruction, 0x1000), (moved, 0x2011)):
            assert ins.address == address and ins.length == len(encoding)
            assert ins.original_data == encoding and ins.type is InstructionType.ARITHMETIC
            assert ins.flows_to == [Address.absolute(address + len(encoding))]
            assert {(s.kind, s.name) for s in ins.modifies} == typed({"EDX"})
            assert {(s.kind, s.name) for s in ins.depends_on} == typed(dependencies)
        assert moved == isa.disassemble(Image(encoding, 0x2011), 0x2011)

    for mod in range(3):
        displacement = (b"", b"\x80", bytes.fromhex("00000080"))[mod]
        for rm, register in enumerate(registers):
            if rm == 4:
                continue
            absolute = mod == 0 and rm == 5
            encoded_displacement = bytes.fromhex("12345678") if absolute else displacement
            check(bytes((0x8B, mod << 6 | 2 << 3 | rm)) + encoded_displacement,
                  {"ram"} if absolute else {"ram", register})

        for base, base_register in enumerate(registers):
            for index, index_register in enumerate(registers):
                for scale in range(4):
                    absolute = mod == 0 and base == 5
                    encoded_displacement = bytes.fromhex("12345678") if absolute else displacement
                    encoding = bytes((0x8B, mod << 6 | 2 << 3 | 4, scale << 6 | index << 3 | base))
                    dependencies = {"ram"}
                    if not absolute:
                        dependencies.add(base_register)
                    if index != 4:
                        dependencies.add(index_register)
                    check(encoding + encoded_displacement, dependencies)

    for rm, register in enumerate(registers):
        check(bytes((0x8B, 0xD0 | rm)), {register})


def test_condition_code_encodings(isa: X86_32ISA) -> None:
    for condition in range(16):
        for prefix, opcode, field in (
            (b"", bytes((0x70 + condition,)), b"\x7f"),
            (b"", bytes((0x0F, 0x80 + condition)), bytes.fromhex("f0ffffff")),
            (b"\x66", bytes((0x0F, 0x80 + condition)), b"\xf0\xff"),
        ):
            encoding = prefix + opcode + field
            address = 0x8048000
            instruction = isa.disassemble(Image(encoding, address), address)
            assert instruction.type is InstructionType.BRANCH
            assert {state.name for state in instruction.depends_on} == {"flags"}
            assert not instruction.modifies
            target = address + len(encoding) + int.from_bytes(field, "little", signed=True)
            if prefix:
                target &= 0xFFFF
            assert instruction.flows_to == [Address.absolute(target), Address.absolute(address + len(encoding))]
            for length in range(1, len(encoding)):
                with pytest.raises(ValueError, match="cannot decode"):
                    isa.decode_flows(Image(encoding[:length], address), address)


@pytest.mark.parametrize(("prefix", "suffix", "safe"), [
    ("51 83c404", "83ec04 8b0424 83c404", False),  # Read the old push slot.
    ("51 83c404", "83ec04 891424 8b0424 83c404", True),  # Overwrite it first.
    ("8d5424fc", "8b02", False),  # LEA EDX,[ESP-4]; ...; MOV EAX,[EDX]
    ("89e5 31c9 895424fc", "8b5429fc", False),  # MOV EDX,[ECX+EBP-4]
    ("89e5 895424fc", "8b55f8", True),  # MOV EDX,[EBP-8]
    ("895424fc 892500200000", "8b0d00200000 8b51fc", False),  # Spill ESP, then reload it.
    ("89e5 895424fc 892d00200000", "8b0d00200000 8b51fc", False),  # Spill EBP.
    ("895424fc 89542404", "8b5424f8", True),  # Store EDX through ESP.
    # SDM §2.3.12. VSIB index 4 still consumes ZMM4. With a scale of
    # four, lane -5 and disp32=16 read the preceding store at ESP-4.
    ("895424fc", "62f27d49928ca410000000", False),
    ("895424fc", "62f27d49924ca410", False),  # disp8*N, lane -17
    ("89e5 895424fc", "62f27d49928ca510000000", False),
    ("895424fc", "62f27d49928ca310000000", True),  # EBX
    # SDM §2.6.4-5. A disabled mask lane or a scaled displacement can
    # leave ESP-4 untouched even when the encoding appears to cover it.
    ("895424fc", "62f1ff09118c24f8ffffff 8b4424fc", False),
    ("895424fc", "62f1ff08118c24f8ffffff 8b4424fc", True),
    ("895424fc", "62f1ff08114c24f8 8b4424fc", False),
    ("895424fc", "62f17e087f4c24f8 8b4424fc", False),
    ("895424fc", "c4e2692e4c24f0 8b4424fc", False),
    ("895424fc", "c4e2698e4c24f0 8b4424fc", False),
    ("895424fc", "0f004424fc 8b4424fc", False),  # SLDT m16
    ("895424fc", "0f016424fc 8b4424fc", False),  # SMSW m16
    ("895424fc", "660f3a174c24fc03 8b4424fc", True),  # EXTRACTPS m32 covers the whole slot
    ("895424fc", "624424f8", False),   # BOUND EAX, [ESP-8] reads the upper bound at ESP-4.
    ("895424fc", "624424f4", True),    # Both bounds precede the slot.
    ("895424fc", "66624424fa", False),  # BOUND AX, [ESP-6] reads the upper bound at ESP-4.
    ("895424fc", "66624424f8", True),
    ("895424fc", "628424f8ffffff", False),  # Same with disp32.
    ("895424fc", "628424f4ffffff", True),
    ("895424fc", "66628424faffffff", False),
    ("895424fc", "66628424f8ffffff", True),
    ("e800000000 5b", "", True),  # CALL next and POP EBX restore ESP.
    ("e800000000 5b", "8b4c24fc", False),  # Saved EIP is still live below ESP.
    ("", "e800000000 59", True),  # The original call overwrites the temporary slot.
    ("", "8b4c24fc e800000000 59", False),  # Read before the original call.
    ("", "e800000000 5c", False),  # POP ESP changes the stack base.
    ("", "e800000000 6658", False),  # Partial POP.
    ("", "e800000000 90 58", False),  # No adjacent POP.
    ("", "66e80000 58", False),  # Partial CALL.
])
def test_outlining_checks_stack_addresses_across_window(prefix: str, suffix: str, safe: bool) -> None:
    from ir import Function
    from uplifter import Uplifter

    before = bytes.fromhex(prefix)
    data = before + b"\x40" * 6 + bytes.fromhex(suffix) + b"\xc3"
    function = Function("stack_slot", -1, 0x1000, len(data))
    uplifter = Uplifter("x86", Image(data))
    uplifter.uplift_function(function)
    block, = function.basic_blocks
    start = next(i for i, instruction in enumerate(block.instructions) if instruction.address == 0x1000 + len(before))
    assert uplifter.isa.can_outline_region(function, block, block.instructions, start, 6) is safe
    assert uplifter.isa.contiguous_outline_limit(function, block, start, start + 6) == (start + 6 if safe else start)


@pytest.mark.parametrize("encoding", ["8ed2", "668ed2", "8e1424", "17", "6617", "6717", "666717"])
def test_ss_load_is_an_outline_and_relocation_barrier(isa: X86_32ISA, encoding: str) -> None:
    instruction = isa.disassemble(Image(bytes.fromhex(encoding)), 0x1000)
    assert instruction.original_data == bytes.fromhex(encoding)
    assert not isa.is_outlinable(instruction)
    assert not isa.can_reorder_across(instruction)
    assert isa.can_encode(instruction, 0x1000)
    assert not isa.can_encode(instruction, 0x1100)
    with pytest.raises(ValueError, match="cannot move"):
        isa.relocate_instruction(instruction, 0x1100)


@pytest.mark.parametrize("encoding,safe", [
    ("8ed2", False), ("50 17", False), ("6650 6617", False), ("50 6717", False),
    ("6a17 58", True),  # The immediate is not a POP SS opcode.
])
def test_outlining_preserves_ss_successor(encoding: str, safe: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from ir import Function
    from uplifter import Uplifter

    # Try both a region before the load and its successor in a separate block.
    load = bytes.fromhex(encoding)
    body = b"\x40" * 6
    data = body + bytes([0x74, len(load)]) + load + body + b"\xc3"
    function = Function("load_ss", -1, 0x1000, len(data))
    uplifter = Uplifter("x86", Image(data))
    uplifter.uplift_function(function)
    before, _, after = function.basic_blocks
    isa = uplifter.isa
    # Isolate interrupt protection from the stack walk's independent rejection of segment POPs.
    monkeypatch.setattr(isa, "_needs_outline_stack_walk", lambda fn: False)
    for block in (before, after):
        assert isa.can_outline_region(function, block, block.instructions, 0, 6) is safe
        assert isa.contiguous_outline_limit(function, block, 0, 6) == (6 if safe else 0)
    sites = [(block, block.instructions, 0, 6) for block in (before, after)]
    assert isa._check_outline_regions({}, sites) == [safe, safe]
    assert isa.tail_context(function) is safe
