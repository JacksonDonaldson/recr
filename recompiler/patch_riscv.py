"""Validate direct RISC-V patch handlers and the context of displaced instructions."""

from __future__ import annotations

from binary.binary import Binary
from ir import Function, Instruction, InstructionType
from isa import ISA, create_isa
from isa.riscv.encoding import COMPRESSED_JUMP, JUMP
from isa.riscv.references import address_operation
from recompiler import riscv
from recompiler.placement import Relocation, _Image
from recompiler.target import Target


def access_width(image: Binary, source: int, bits: int) -> int:
    """Bound a reference scan hit without treating a saved return PC as a load."""
    length = 4 if image.read(source, 2)[0] & 3 == 3 else 2
    word = int.from_bytes(image.read(source, length), "little")
    op = address_operation(word, length, bits)
    if op is not None:
        if op[0] == "load":
            return 1 << ((op[-1] >> 12) & 3)
        if op[0] != "address":
            return 0
    return 16  # Allow for the widest supported scalar access (FLQ/FSQ).


def _linear(isa: ISA, item: Instruction) -> bool:
    # The RISC-V outliner already distinguishes ordinary scalar instructions
    # from system, atomic and extension instructions with hidden side effects.
    return isa.is_outlinable(item) or (
        item.type in (InstructionType.NOP, InstructionType.PC_RELATIVE) and not item.context_dependent
    )


def validate_handler(
    code: bytes, address: int, relocation: Relocation, target: Target, continuation: int | None,
) -> None:
    if relocation.kind == riscv.JAL:
        size, mask, opcode, immediate = 4, 0xfff, 0x6f, JUMP  # JAL x0
    elif relocation.kind == riscv.RVC_JUMP and target.compressed:
        size, mask, opcode, immediate = 2, 0xe003, 0xa001, COMPRESSED_JUMP  # C.J
    else:
        raise ValueError("expected R_RISCV_JAL or R_RISCV_RVC_JUMP to the continuation")
    word = int.from_bytes(code[-size:], "little")
    if relocation.addend or relocation.offset != len(code) - size or word & mask != opcode:
        raise ValueError("expected a final non-linking RISC-V j to the continuation")

    # Decode only the prefix so the jump cannot overlap a 32-bit instruction.
    isa = create_isa(target.isa, march=target.march)
    image = _Image(code[:-size])
    offset = 0
    while offset < relocation.offset:
        item = isa.disassemble(image, offset)
        if not _linear(isa, item):
            raise ValueError(f"expected straight-line RISC-V assembly at {address + offset:#x}")
        offset += item.length
    if continuation is not None and address + offset + immediate.decode(word) != continuation:
        raise ValueError("incorrect RISC-V continuation jump destination")


def validate_window(
    image: Binary, function: Function, instructions: tuple[Instruction, ...], target: Target, isa: ISA,
) -> None:
    # A jump between LR and SC can break forward progress even when neither
    # instruction is displaced. A leading Zicfilp LPAD stays at its original PC.
    for block in function.basic_blocks:
        for item in block.instructions:
            word = int.from_bytes(item.original_data, "little")
            if word & 0x7f == 0x2f and word >> 27 in (2, 3):
                raise ValueError("unsafe LR/SC sequence in RISC-V patch owner")
            if item.context_dependent and (item.address != function.start_address or word & 0xfff != 0x17):
                raise ValueError(f"context-dependent RISC-V instruction at {item.address:#x}")
    for item in instructions:
        if not _linear(isa, item):
            raise ValueError(f"unsupported RISC-V instruction at {item.address:#x}")
