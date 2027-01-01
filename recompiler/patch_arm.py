"""Check direct assembly handlers and displaced windows in A32, T32 and A64."""

from __future__ import annotations

from typing import TYPE_CHECKING

from elftools.elf.enums import ENUM_RELOC_TYPE_AARCH64

from binary.binary import Binary
from ir import Function, Instruction, InstructionType, StateSpaceKind
from isa import ArmISA, ISA, create_isa
from isa.aarch64.encoding import literal_span as a64_literal_span
from isa.cortex_m3.encoding import it_mask
from recompiler import arm
from recompiler.placement import Relocation, _Image
from recompiler.target import Target

if TYPE_CHECKING:
    from recompiler.patch_sites import Site


_STRAIGHT = (InstructionType.ARITHMETIC, InstructionType.NOP, InstructionType.PC_RELATIVE)


def _it(instruction: Instruction) -> bool:
    return bool(it_mask(int.from_bytes(instruction.original_data, "little"), instruction.length))


def validate_handler(
    code: bytes, address: int, relocation: Relocation, target: Target, continuation: int | None,
) -> None:
    """Require an unconditional, non-linking B or B.W to the exact continuation."""
    if target.machine == "EM_AARCH64":
        kind, addend = ENUM_RELOC_TYPE_AARCH64["R_AARCH64_JUMP26"], 0
    elif target.thumb:
        kind, addend = arm.THM_JUMP24, -4
    else:
        kind, addend = arm.JUMP24, -8
    offset = len(code) - 4
    if (relocation.offset, relocation.kind, relocation.addend) != (offset, kind, addend):
        raise ValueError(f"{target.isa} continuation requires a final direct branch without an extra offset")
    # The unrelocated instruction branches to itself. ARM REL encodes
    # the PC bias in its immediate, while A64 RELA uses zero.
    pc = address + offset
    if code[offset:] != target.jump(pc, pc if continuation is None else continuation):
        raise ValueError(f"expected unconditional {'B.W' if target.thumb else 'B'} to the continuation at +{offset:#x}")

    # Decoding just the prefix also rejects a wide Thumb instruction
    # whose second halfword would consume the start of the branch.
    image = _Image(code[:offset])
    decoder = create_isa(target.isa)
    cursor = 0
    while cursor < offset:
        instruction = decoder.disassemble(image, cursor)
        if instruction.type not in _STRAIGHT or instruction.context_dependent or _it(instruction):
            raise ValueError(f"{target.isa} handler must be straight-line before the continuation, at +{cursor:#x}")
        cursor += instruction.length


def literal_span(isa: ISA, instruction: Instruction) -> tuple[int, int] | None:
    """Return the bytes accessed by a PC-relative literal load or store."""
    if isinstance(isa, ArmISA):
        return isa.literal_span(instruction)
    return a64_literal_span(int.from_bytes(instruction.original_data, "little"), instruction.address)


def literal_is_store(instruction: Instruction) -> bool:
    """Distinguish stores after the decoder has identified a literal access."""
    return any(state.kind is StateSpaceKind.MEMORY for state in instruction.modifies)


def check_reads(image: Binary, isa: ISA, lo: int, hi: int, written: dict[int, Site]) -> None:
    """Check references from other functions, including partial literal overlaps."""
    # Include the full width because A32 and Thumb references clear bit 0.
    width = 8 if isinstance(isa, ArmISA) else 16
    targets = {pc - delta for pc in written for delta in range(width + 1) if pc >= delta}
    for source, dest in isa.iter_address_references(image, lo, hi, targets):
        if dest in written:
            raise ValueError(f"{written[dest].binding.label}: address reference from {source:#x} to {dest:#x}")
        span = literal_span(isa, isa.disassemble(image, source))
        if span:
            for pc in range(*span):
                if pc in written:
                    raise ValueError(f"{written[pc].binding.label}: literal from {source:#x} overlaps {pc:#x}")
        elif not isinstance(isa, ArmISA):
            # ADRP and wide moves can feed a later access. The address
            # scanner does not report its width, so allow for a Q register.
            for pc in range(dest, dest + width):
                if pc in written:
                    raise ValueError(f"{written[pc].binding.label}: address at {source:#x} may overlap {pc:#x}")


def validate_window(
    image: Binary, function: Function, instructions: tuple[Instruction, ...], target: Target, isa: ISA,
) -> None:
    """Reject IT openers, system accesses, exclusive sequences and accesses to overwritten code."""
    if any(item.thumb_ee for item in instructions):
        raise ValueError("cannot enter an ordinary Thumb assembly patch from ThumbEE")
    if any(_it(instruction) for instruction in instructions):
        raise ValueError("cannot move a Thumb IT block into an assembly patch trampoline")
    if isinstance(isa, ArmISA) and any(isa.accesses_system_state(item) for item in instructions):
        raise ValueError("cannot move ARM system state access into an assembly patch trampoline")
    start = instructions[0].address
    end = instructions[-1].address + instructions[-1].length
    for block in function.basic_blocks:
        for instruction in block.instructions:
            # The reservation can span blocks. Calls model a clobber too,
            # but do not themselves establish an exclusive sequence.
            # A ThumbEE null check gives LDREX and STREX a handler edge.
            checked = instruction.thumb_ee and instruction.type is InstructionType.BRANCH
            if (checked or instruction.type in _STRAIGHT) and any(
                state.name == "reservation" for state in instruction.modifies
            ):
                raise ValueError(
                    f"cannot patch {function.name!r} containing an exclusive sequence at {instruction.address:#x}"
                )
            span = literal_span(isa, instruction)
            if span and span[0] < end and start < span[1]:
                verb = "writes" if literal_is_store(instruction) else "reads"
                raise ValueError(
                    f"{instruction.address:#x} {verb} a literal overlapping the assembly patch at {start:#x}"
                )
