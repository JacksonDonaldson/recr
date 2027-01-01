"""Validate MIPS and PowerPC direct patch handlers and displaced instruction windows."""

from __future__ import annotations

from dataclasses import dataclass

from binary.binary import Binary
from ir import Function, Instruction, InstructionType
from isa import ISA, MIPS32ISA, PPC32ISA, create_isa
from recompiler import mips, powerpc
from recompiler.placement import Relocation
from recompiler.target import Target


@dataclass(frozen=True)
class _Body:
    data: bytes
    address: int

    def read(self, address: int, length: int) -> bytes:
        # A prefix or delayed transfer cannot consume the continuation jump.
        offset = address - self.address
        if not 0 <= offset <= len(self.data) - length:
            raise ValueError("incomplete instruction before continuation jump")
        return self.data[offset:offset + length]


def validate_handler(
    code: bytes, address: int, relocation: Relocation, target: Target, continuation: int | None,
) -> None:
    offset = len(code) - target.jump_size
    if target.machine == "EM_MIPS":
        kind, opcode, spelling = mips.JUMP, 0x08000000, "MIPS j with a nop delay slot"
    else:
        kind, opcode, spelling = powerpc.REL24, 0x48000000, "PowerPC b"
    if relocation.kind != kind or relocation.addend or relocation.offset != offset:
        raise ValueError(f"expected a final {spelling} to the continuation with zero addend")
    # The relocation type alone also admits a linking transfer (jal or bl).
    jump = opcode.to_bytes(4, target.byteorder) + bytes(target.jump_size - 4)
    if continuation is not None:
        jump = target.jump(address + offset, continuation)
    if code[offset:] != jump:
        raise ValueError(f"expected a final {spelling} to the continuation")

    body = _Body(code[:offset], address)
    isa = create_isa(target.isa, march=target.march, fr=target.mips_fr)
    pc = address
    while pc < address + offset:
        item = isa.disassemble(body, pc)
        barrier = isinstance(isa, MIPS32ISA) and isa.has_barrier(item)
        if item.context_dependent or barrier or item.type not in (
            InstructionType.NOP, InstructionType.ARITHMETIC, InstructionType.PC_RELATIVE,
        ):
            raise ValueError(f"expected straight-line assembly before continuation, invalid instruction at {pc:#x}")
        pc += item.length


def validate_window(
    image: Binary, function: Function, instructions: tuple[Instruction, ...], target: Target, isa: ISA,
) -> None:
    start = instructions[0].address
    if isinstance(isa, MIPS32ISA) and isa.in_delay_slot(image, start):
        raise ValueError("patch may start in a MIPS delay slot")
    if isinstance(isa, PPC32ISA) and isa.in_prefixed_suffix(image, start):
        raise ValueError("patch may start in a PowerPC instruction suffix")
    # Even outside the displaced bytes, a reservation or paired operation
    # in the owner can make an inserted transfer unsafe.
    if isinstance(isa, MIPS32ISA) and any(isa.has_barrier(item) for item in instructions):
        raise ValueError("cannot interrupt a MIPS barrier sequence")
    if not isa.tail_context(function):
        raise ValueError(f"unsafe {target.isa} instruction context in patch owner")
