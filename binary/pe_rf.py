"""Decode PE v2 Return Flow Guard records and bound both forms of each site."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from struct import Struct
from typing import TYPE_CHECKING

from capstone import CS_ARCH_X86, CS_GRP_CALL, CS_GRP_JUMP, CS_GRP_RET, CS_MODE_32, CS_MODE_64, Cs
from capstone.x86 import X86_OP_IMM, X86_OP_MEM, X86_REG_EIP, X86_REG_ESP, X86_REG_RIP, X86_REG_RSP

if TYPE_CHECKING:
    from binary.pe import PE


# Only these complete, state-neutral sequences can precede the hook.
_NOPS = re.compile(rb"(?:\x90|\x66\x90|\x0f\x1f\x00|\x0f\x1f\x40\x00|\x0f\x1f\x44\x00\x00)+")
_EPILOGUE = Struct("<IBBH")
_WORD = Struct("<H")
# Operand size alone does not bound bit strings, repeated operations or
# state saves. Only trust fixed-width memory forms.
_FIXED_MEMORY = frozenset({
    "mov", "movabs", "movsx", "movsxd", "movzx", "lea", "cmp", "test",
    "and", "or", "xor", "add", "sub", "push", "pop", "xchg",
})
_REGISTER_OR_STACK = frozenset({
    "inc", "dec", "neg", "not", "shl", "shr", "sar", "rol", "ror",
    "pushf", "pushfd", "pushfq", "popf", "popfd", "popfq", "leave",
    "endbr32", "endbr64", "int3",
})


@dataclass(frozen=True)
class Branch:
    size: int
    offset: int
    displacement: int
    value: bytes


@dataclass(frozen=True)
class Record:
    sites: tuple[int, ...]
    width: int
    prologue: bytes = b""
    branches: tuple[Branch, ...] = ()
    selectors: tuple[int, ...] = ()


def record(symbol: int, header: bytes, sites: tuple[int, ...]) -> Record:
    if symbol == 1:
        if not header or not header[0] or len(header) != 1 + header[0]:
            raise ValueError("invalid DVRT prologue length")
        return Record(sites, header[0], header[1:])
    if symbol != 2 or len(header) < _EPILOGUE.size:
        raise ValueError("unsupported or truncated DVRT v2 header")
    count, width, stride, total = _EPILOGUE.unpack_from(header)
    if not width or count != len(sites):
        raise ValueError("invalid DVRT epilogue count or byte length")
    if stride < 2 and (total or stride):
        raise ValueError("invalid DVRT branch descriptor stride")
    # Descriptor words precede the parallel array of per-descriptor values.
    # The packed selector stream follows both arrays, least significant bit first.
    bits = total.bit_length()
    bitmap = _EPILOGUE.size + stride * total
    if bitmap + (bits * count + 7) // 8 != len(header):
        raise ValueError("invalid DVRT epilogue descriptor or bitmap length")
    branches = []
    values = _EPILOGUE.size + 2 * total
    for (word,) in _WORD.iter_unpack(header[_EPILOGUE.size:values]):
        size, offset, displacement = word & 15, word >> 4 & 15, word >> 8 & 15
        if (word >> 12 or not size or size > width or offset + displacement > size
                or displacement not in (0, 1, 2, 4) or (not displacement and offset)):
            raise ValueError("invalid DVRT branch descriptor fields")
        value = header[values:values + stride - 2]
        values += stride - 2
        branches.append(Branch(size, offset, displacement, value))
    selectors = []
    for index in range(count):
        byte, shift = divmod(index * bits, 8)
        chunk = int.from_bytes(header[bitmap + byte:bitmap + byte + 3], "little")
        selector = (chunk >> shift) & ((1 << bits) - 1)
        if selector > total:
            raise ValueError("invalid DVRT epilogue branch selector")
        selectors.append(selector)
    if count * bits % 8 and header[-1] >> (count * bits % 8):
        raise ValueError("nonzero DVRT epilogue bitmap padding")
    return Record(sites, width, branches=tuple(branches), selectors=tuple(selectors))


class Unverified(ValueError):
    """The table is well formed but the loader-selected code cannot be bounded."""


@dataclass
class Effects:
    inert: set[tuple[int, int]] = field(default_factory=set)
    targets: set[int] = field(default_factory=set)
    accesses: set[tuple[int, int]] = field(default_factory=set)
    interiors: set[int] = field(default_factory=set)


def _scan(engine: Cs, bits: int, start: int, code: bytes, effects: Effects) -> None:
    """Resolve direct references at the site VA, never at the DVRT's storage VA."""
    mask = (1 << bits) - 1
    end = start
    for insn in engine.disasm(code, start):
        end = insn.address + insn.size
        effects.interiors.update(range(insn.address + 1, end))
        transfer = insn.group(CS_GRP_JUMP) or insn.group(CS_GRP_CALL)
        if transfer and (len(insn.operands) != 1 or insn.operands[0].type != X86_OP_IMM):
            raise Unverified(f"unresolved DVRT transfer at {insn.address:#x}")
        if insn.mnemonic == "nop":
            continue
        # Some implicit reads, including XLAT, have no memory operand.
        if (not transfer and not insn.group(CS_GRP_RET) and not any(o.type == X86_OP_MEM for o in insn.operands)
                and insn.mnemonic not in _FIXED_MEMORY and insn.mnemonic not in _REGISTER_OR_STACK):
            raise Unverified(f"unbounded DVRT memory or state at {insn.address:#x}")
        for operand in insn.operands:
            if operand.type == X86_OP_IMM:
                effects.targets.add(operand.imm & mask)
            elif operand.type == X86_OP_MEM:
                mem = operand.mem
                if mem.index or mem.segment or not operand.size or insn.mnemonic not in _FIXED_MEMORY:
                    raise Unverified(f"unbounded DVRT memory operand at {insn.address:#x}")
                if mem.base in (X86_REG_ESP, X86_REG_RSP):
                    continue
                if mem.base not in (0, X86_REG_RIP, X86_REG_EIP):
                    raise Unverified(f"unbounded DVRT memory operand at {insn.address:#x}")
                limit = (1 << (8 * insn.addr_size)) - 1
                address = ((end if mem.base else 0) + mem.disp) & limit
                if insn.mnemonic == "lea":
                    effects.targets.add(address)
                else:
                    effects.accesses.add((address, address + operand.size))
    if end != start + len(code):
        raise Unverified(f"incomplete DVRT instruction at {end:#x}")


def _branch(engine: Cs, branch: Branch, original: bytes, start: int) -> int | None:
    """Require a complete return or direct branch with the declared operand layout."""
    raw = branch.value or original[:branch.size]
    if len(raw) < branch.size or any(raw[branch.size:]):
        raise Unverified(f"unsupported DVRT branch value at {start:#x}")
    code = raw[:branch.size]
    insn = next(engine.disasm(code, start), None)
    if insn is None or insn.size != branch.size:
        raise Unverified(f"undecodable DVRT branch at {start:#x}")
    if insn.group(CS_GRP_RET) and not branch.displacement:
        return None
    if (insn.group(CS_GRP_JUMP) and insn.operands[0].type == X86_OP_IMM
            and (insn.imm_offset, insn.imm_size) == (branch.offset, branch.displacement)):
        return insn.operands[0].imm
    raise Unverified(f"unverified DVRT branch displacement at {start:#x}")


def analyze(image: PE, records: tuple[Record, ...]) -> Effects:
    """Union references instead of assuming that every RF site is enabled together."""
    engine = Cs(CS_ARCH_X86, CS_MODE_32 if image.bits == 32 else CS_MODE_64)
    engine.detail = True
    effects = Effects()
    for item in records:
        for index, start in enumerate(item.sites):
            original = image._file_data(start, item.width)
            _scan(engine, image.bits, start, original, effects)
            end = start + item.width
            if item.prologue:
                if _NOPS.fullmatch(original) and _NOPS.fullmatch(item.prologue):
                    effects.inert.add((start, end))
                else:
                    _scan(engine, image.bits, start, item.prologue, effects)
                    effects.targets.add(end)
                continue

            # RF epilogues describe the terminating transfer, not a literal
            # copy of the OS verifier. Preserve the complete reserved span.
            selector = item.selectors[index]
            effects.interiors.update(range(start + 1, end))
            # The SDK does not specify the selector sentinel or where the
            # verifier ends. Cover both index bases and every possible
            # position of the transfer within the reservation.
            for branch in item.branches[max(0, selector - 1):selector + 1]:
                target = _branch(engine, branch, original, start)
                if target is not None:
                    mask = (1 << image.bits) - 1
                    effects.targets.update((target + delta) & mask for delta in range(item.width - branch.size + 1))
            effects.targets.add(end)
    return effects
