"""Verify x86 direct patch handlers, displaced instructions and static code reads."""

from __future__ import annotations

from typing import TYPE_CHECKING

from capstone import CS_ARCH_X86, CS_MODE_32, CS_MODE_64, Cs, CsInsn
from capstone.x86 import X86_OP_MEM, X86_REG_EIP, X86_REG_RIP

from binary.binary import Binary
from ir import Function, Instruction, InstructionType
from isa.isa import ISA
from recompiler.placement import Relocation
from recompiler.target import Target

if TYPE_CHECKING:
    from isa.x86_64 import X86ISA
    from recompiler.patch_sites import Site


# Scalar operations with no hidden transfer, saved instruction PC or interrupt shadow.
_LINEAR = frozenset("""
    nop mov movabs movzx movsx movsxd lea push pop pushfq popfq pushfd popfd
    add sub adc sbb cmp inc dec xor or and not neg test xchg imul mul
    shl shr sal sar rol ror rcr rcl bswap bt btc bts btr bsf bsr
    clc stc cmc cld std lahf sahf cdq cqo cdqe cwde cbw cwd
""".split())


def decoder(target: Target) -> Cs:
    engine = Cs(CS_ARCH_X86, CS_MODE_64 if target.bits == 64 else CS_MODE_32)
    engine.detail = True
    return engine


def _linear(insn: CsInsn) -> bool:
    return (insn.mnemonic in _LINEAR or insn.mnemonic.startswith(("cmov", "set"))) and (
        not insn.op_str.startswith(("ss,", "cs,", "ds,", "es,", "fs,", "gs,"))
    )


def validate_handler(
    code: bytes, address: int, relocation: Relocation, target: Target, continuation: int | None,
) -> None:
    if (relocation.kind not in (2, 4) or relocation.addend != -4 or relocation.offset != len(code) - 4
            or len(code) < 5 or code[-5] != 0xe9):
        raise ValueError("expected a final direct rel32 jmp to the continuation")
    end = address
    for insn in decoder(target).disasm(code[:-5], address):
        if not _linear(insn):
            raise ValueError(f"expected straight-line assembly before continuation, found {insn.mnemonic}")
        end += insn.size
    if end != address + len(code) - 5:
        raise ValueError("invalid instruction before continuation jump")
    if continuation is not None and code[-5:] != target.jump(end, continuation):
        raise ValueError("incorrect continuation jump destination")


def validate_window(
    image: Binary, function: Function, instructions: tuple[Instruction, ...], target: Target, isa: ISA,
) -> None:
    if not isa.tail_context(function):
        raise ValueError("unsafe interrupt shadow or bounds registers in patch owner")
    engine = decoder(target)
    for item in instructions:
        insn = next(engine.disasm(item.original_data, item.address), None)
        if insn is None or insn.size != item.length or not _linear(insn):
            raise ValueError(f"unsupported x86 instruction at {item.address:#x}")


def referenced_ranges(sites: list[Site], isa: X86ISA) -> set[tuple[int, int]]:
    """Preserve bytes addressed by patch owners even when raw scans omit RIP references."""
    engine = decoder(sites[0].target)
    spans = set()
    owners = {s.owner.start_address: s.owner for s in sites}
    mask = (1 << sites[0].target.bits) - 1
    for owner in owners.values():
        for block in owner.basic_blocks:
            for item in block.instructions:
                # SDM vol. 2. ENDBR and NOP use no address. Capstone can
                # reject redundant prefixes on a retained landing pad or
                # print a memory operand for multi-byte NOPs.
                if item.type is InstructionType.NOP or isa.is_landing_pad(item):
                    continue
                insn = next(engine.disasm(item.original_data, item.address), None)
                if insn is None or insn.size != item.length:
                    raise ValueError(f"cannot verify references at {item.address:#x}")
                for operand in insn.operands:
                    if operand.type != X86_OP_MEM or operand.mem.index:
                        continue
                    base = operand.mem.base
                    if base not in (0, X86_REG_RIP, X86_REG_EIP):
                        continue
                    limit = 0xffffffff if base == X86_REG_EIP else mask
                    address = (operand.mem.disp + (item.address + item.length if base else 0)) & limit
                    spans.add((address, address + max(1, operand.size)))
    return spans


def rip_bounds(instructions: tuple[Instruction, ...], target: Target) -> tuple[int, int]:
    lo, hi = 0, (1 << target.bits) - 1
    engine = decoder(target)
    for item in instructions:
        if item.type is InstructionType.NOP:
            continue
        insn = next(engine.disasm(item.original_data, item.address))
        for operand in insn.operands:
            # With addr32 the effective address wraps modulo 2**32, so
            # every EIP-relative target fits disp32 from every replay PC.
            if operand.type != X86_OP_MEM or operand.mem.base != X86_REG_RIP:
                continue
            base = instructions[0].address + operand.mem.disp
            lo = max(lo, base - ((1 << 31) - 1))
            hi = min(hi, base + (1 << 31))
    return lo, hi


def check_reads(image: Binary, isa: X86ISA, lo: int, hi: int, written: dict[int, Site]) -> None:
    # Include reads beginning before the first overwritten byte. A pointer
    # to the site itself is legal, an absolute load from it is not.
    targets = {pc - delta for pc in written for delta in range(64) if pc >= delta}
    engine = decoder(next(iter(written.values())).target)
    mask = (1 << (8 * isa.pointer_size)) - 1
    for field, dest in isa.iter_pointer_references(image, lo, hi, targets):
        if dest in written and dest != written[dest].start:
            raise ValueError(f"{written[dest].binding.label}: pointer at {field:#x} enters displaced bytes at {dest:#x}")
        for source in range(max(lo, field - 11), field):
            code = image.read(source, min(15, hi - source))
            item = next(engine.disasm(code, source, count=1), None)
            if not item or source + item.disp_offset != field or item.mnemonic == "lea":
                continue
            if item.mnemonic == "nop":
                # Speculative starts lack a lifted instruction. Require the
                # ISA to confirm the NOP, since Capstone also calls some
                # PREFETCHh encodings NOPs.
                flow = isa._sleigher.parse_flow(bytes(item.bytes), source)
                if flow is not None and flow.length == item.size and flow.type is InstructionType.NOP:
                    continue
            for operand in item.operands:
                if (operand.type != X86_OP_MEM or operand.mem.base or operand.mem.index
                        or operand.mem.disp & mask != dest):
                    continue
                for pc in range(dest, dest + operand.size):
                    if pc in written:
                        raise ValueError(f"{written[pc].binding.label}: absolute read from {source:#x} overlaps {pc:#x}")
    if isa.pointer_size == 4:
        for source, dest in isa.iter_address_references(image, lo, hi, written.keys()):
            raise ValueError(f"{written[dest].binding.label}: address reference from {source:#x} to {dest:#x}")
        return
    for source, dest in isa.iter_rip_references(image, lo, hi, targets):
        item = isa.disassemble(image, source)
        insn = next(engine.disasm(item.original_data, source), None)
        width = max((o.size for o in insn.operands if o.type == X86_OP_MEM), default=64) if insn else 64
        for pc in range(dest, dest + width):
            if pc in written:
                raise ValueError(f"{written[pc].binding.label}: RIP-relative reference from {source:#x} to {dest:#x}")
