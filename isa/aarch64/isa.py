"""A64 instruction decoding, state effects, and reference recovery."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from struct import iter_unpack
from typing import TYPE_CHECKING, AbstractSet, Iterator

from capstone import CS_ARCH_AARCH64, CS_MODE_LITTLE_ENDIAN, Cs, CsInsn, aarch64

from ir import Address, AddressKind, Instruction, InstructionType, JumpRange, StateSpace, StateSpaceKind
from isa.aarch64.encoding import (
    ADDRESS_MASK, ADR, ADRP, BRANCH26, LITERAL, PAGE_MASK, branch_immediate, check_address,
    data_immediate, load_store_scale,
)
from isa.isa import DecodedFlow, ISA

if TYPE_CHECKING:
    from binary.binary import Binary


def _register(name: str, size: int = 8) -> StateSpace:
    return StateSpace(StateSpaceKind.REGISTER, name, size)


_X = tuple(_register(f"x{i}") for i in range(31))
_V = tuple(_register(f"v{i}", 16) for i in range(32))
_SP = _register("sp")
_PC = _register("pc")
_FP = _register("fpstate")
_SYSTEM = _register("system")
_RESERVATION = _register("reservation")
_FLAGS = StateSpace(StateSpaceKind.FLAG, "nzcv", 4)
_MEMORY = StateSpace(StateSpaceKind.MEMORY, "mem", 0)
_CALL_INPUTS = {*_X[:9], _X[18], *_V[:8], _SP, _MEMORY, _FP}
# AAPCS64 preserves only the low 64 bits of v8-v15.
_CALL_CLOBBERS = {*_X[:19], _X[30], *_V, _FLAGS, _MEMORY, _FP, _RESERVATION}
_ALL_STATE = {*_X, *_V, _SP, _PC, _FLAGS, _MEMORY, _FP, _SYSTEM, _RESERVATION}
_TRAPS = {
    aarch64.AARCH64_INS_BRK, aarch64.AARCH64_INS_HLT, aarch64.AARCH64_INS_UDF, aarch64.AARCH64_INS_DCPS1,
    aarch64.AARCH64_INS_DCPS2, aarch64.AARCH64_INS_DCPS3, aarch64.AARCH64_INS_SVC, aarch64.AARCH64_INS_HVC, aarch64.AARCH64_INS_SMC,
}
_EXCEPTION_RETURNS = {aarch64.AARCH64_INS_ERET, aarch64.AARCH64_INS_ERETAA, aarch64.AARCH64_INS_ERETAB, aarch64.AARCH64_INS_DRPS}
_UNSUPPORTED_GROUPS = {
    getattr(aarch64, name) for name in dir(aarch64)
    if name.startswith("AARCH64_FEATURE_") and ("SVE" in name or "SME" in name)
    and name != "AARCH64_FEATURE_HASNEONORSME"
}
_PAUTH_HINTS = {
    getattr(aarch64, name) for name in dir(aarch64)
    if name.startswith(("AARCH64_INS_ALIAS_PAC", "AARCH64_INS_ALIAS_AUT", "AARCH64_INS_ALIAS_XPAC"))
}
_PAUTH_GROUPS = {aarch64.AARCH64_FEATURE_HASPAUTH, aarch64.AARCH64_FEATURE_HASPAUTHLR}
_LOAD_PAIRS = {aarch64.AARCH64_INS_LDP, aarch64.AARCH64_INS_LDPSW, aarch64.AARCH64_INS_LDNP,
               aarch64.AARCH64_INS_LDXP, aarch64.AARCH64_INS_LDAXP}
_EXCLUSIVE_LOADS = ("ldxr", "ldaxr", "ldxp", "ldaxp")
_EXCLUSIVE_STORES = ("stxr", "stlxr", "stxp", "stlxp")
_ATOMIC_OPS = ("add", "clr", "eor", "set", "smax", "smin", "umax", "umin")
_ATOMIC_LOADS = tuple("ld" + op for op in _ATOMIC_OPS)
_ATOMIC_STORES = tuple("st" + op for op in _ATOMIC_OPS)
_STRUCTURE_TRANSFERS = ("ld1", "ld2", "ld3", "ld4", "st1", "st2", "st3", "st4")
_FLAGS_READ = {
    aarch64.AARCH64_INS_ADC, aarch64.AARCH64_INS_ADCS, aarch64.AARCH64_INS_SBC, aarch64.AARCH64_INS_SBCS,
    aarch64.AARCH64_INS_RMIF, aarch64.AARCH64_INS_SETF8, aarch64.AARCH64_INS_SETF16,
}


def _state(name: str | None) -> StateSpace | None:
    if not name or name in ("xzr", "wzr"):
        return None
    if name in ("sp", "wsp"):
        return _SP
    if name in ("fp", "lr"):
        return _X[29 if name == "fp" else 30]
    if name == "nzcv":
        return _FLAGS
    if name in ("fpcr", "fpsr"):
        return _FP
    if name[1:].isdigit():
        if name[0] in "xw":
            return _X[int(name[1:])]
        if name[0] in "bhsdqv":
            return _V[int(name[1:])]
    return _SYSTEM


def _has_writeback(insn: CsInsn) -> bool:
    if insn.mnemonic.startswith("cas"):
        return False
    if insn.mnemonic.startswith(_STRUCTURE_TRANSFERS):
        # Bit 23 selects post-index in both Advanced SIMD structure encodings.
        return bool(insn.bytes[2] & 0x80)
    # Capstone also sets writeback for read/write register operands such as MOVK.
    return insn.writeback and any(op.type == aarch64.AARCH64_OP_MEM for op in insn.operands)


def _memory_effects(insn: CsInsn, depends: set[StateSpace], modifies: set[StateSpace]) -> None:
    mnemonic = insn.mnemonic
    if mnemonic.startswith(("ld", "cas", "swp", *_ATOMIC_STORES, "prfm", "prfum")):
        depends.add(_MEMORY)
    if mnemonic.startswith(("st", "cas", "swp", *_ATOMIC_LOADS)):
        modifies.add(_MEMORY)
    if mnemonic.startswith(_EXCLUSIVE_LOADS + _EXCLUSIVE_STORES):
        modifies.add(_RESERVATION)
        if mnemonic.startswith("st"):
            depends.add(_RESERVATION)
    if insn.id == aarch64.AARCH64_INS_CLREX:
        modifies.add(_RESERVATION)
    operands = insn.operands
    for index, operand in enumerate(operands):
        if operand.type == aarch64.AARCH64_OP_MEM:
            if (base := _state(insn.reg_name(operand.mem.base))) is not None:
                depends.add(base)
                if _has_writeback(insn):
                    modifies.add(base)
                elif mnemonic.startswith(("cas", *_STRUCTURE_TRANSFERS)):
                    # A read/write memory operand alone never changes the address register.
                    # CAS results are restored separately if a compare register aliases it.
                    modifies.discard(base)
            if (index_state := _state(insn.reg_name(operand.mem.index))) is not None:
                depends.add(index_state)
            for post_index in operands[index + 1:]:
                if post_index.type == aarch64.AARCH64_OP_REG:
                    if (state := _state(insn.reg_name(post_index.reg))) is not None:
                        depends.add(state)
            break
        if operand.type == aarch64.AARCH64_OP_REG and operand.vector_index >= 0:
            if (state := _state(insn.reg_name(operand.reg))) is not None:
                depends.add(state)


def _correct_operand_access(insn: CsInsn, depends: set[StateSpace], modifies: set[StateSpace]) -> None:
    """Recover operand access for forms with incomplete Capstone metadata."""
    operands = insn.operands
    registers = [_state(insn.reg_name(op.reg)) for op in operands if op.type == aarch64.AARCH64_OP_REG]
    mnemonic = insn.mnemonic
    if mnemonic.startswith(_STRUCTURE_TRANSFERS):
        vectors = {reg for reg in registers if reg in _V}
        if mnemonic.startswith("ld"):
            modifies.update(vectors)
            if not any(op.vector_index >= 0 for op in operands):
                depends.difference_update(vectors)
        else:
            depends.update(vectors)
            modifies.difference_update(vectors)
    elif mnemonic.startswith("cas"):
        depends.update(reg for reg in registers if reg is not None)
        modifies.update(reg for reg in registers[:len(registers) // 2] if reg is not None)
    elif mnemonic.startswith(("swp", *_ATOMIC_LOADS, *_ATOMIC_STORES)):
        if registers[0] is not None:
            depends.add(registers[0])
        if len(registers) > 1 and registers[1] is not None:
            modifies.add(registers[1])


def _words(binary: Binary, start: int, end: int) -> Iterator[tuple[int, int]]:
    """Read aligned words, including a full instruction starting before end."""
    first = (start + 3) & ~3
    if first >= end:
        return
    for base in range(first, end, 65536):
        limit = (min(base + 65536, end) + 3) & ~3
        try:
            data = binary.read(base, limit - base)
        except ValueError:
            for address in range(base, limit, 4):
                try:
                    word = int.from_bytes(binary.read(address, 4), "little")
                except ValueError:
                    continue
                yield address, word
        else:
            for index, (word,) in enumerate(iter_unpack("<I", data)):
                yield base + index * 4, word


def _uses_pauth(insn: CsInsn) -> bool:
    return insn.alias_id in _PAUTH_HINTS or bool(_PAUTH_GROUPS.intersection(insn.groups))


def _unsafe_context(insn: CsInsn) -> bool:
    return (
        insn.id in _TRAPS | _EXCEPTION_RETURNS
        or insn.alias_id == aarch64.AARCH64_INS_ALIAS_BTI
        or insn.group(aarch64.AARCH64_GRP_PRIVILEGE)
        or _uses_pauth(insn)
        or insn.mnemonic.startswith(_EXCLUSIVE_LOADS + _EXCLUSIVE_STORES)
    )


def _valid_operands(insn: CsInsn) -> bool:
    word = int.from_bytes(insn.bytes, "little")
    first, base, second, status = word & 31, (word >> 5) & 31, (word >> 10) & 31, (word >> 16) & 31
    if insn.id in _LOAD_PAIRS and first == second:
        return False
    if insn.mnemonic.startswith(_EXCLUSIVE_STORES):
        return status != first and (not word & (1 << 21) or status != second) and (base == 31 or status != base)
    if _has_writeback(insn) and base != 31:
        operands = insn.operands
        # Integer destinations/sources must not alias the writeback base.
        if operands and operands[0].type == aarch64.AARCH64_OP_REG:
            registers = (first, second) if word & 0x3A000000 == 0x28000000 else (first,)
            if _state(insn.reg_name(operands[0].reg)) in _X and base in registers:
                return False
    return True


class AArch64ISA(ISA):
    name = "aarch64"
    pointer_size = 8
    track_interior_references = True

    def __init__(self) -> None:
        self._decoder = Cs(CS_ARCH_AARCH64, CS_MODE_LITTLE_ENDIAN)
        self._decoder.detail = True

    def _decode(self, data: bytes, address: int) -> CsInsn:
        check_address(address)
        insn = next(self._decoder.disasm(data, address, count=1), None)
        if (insn is not None and not insn.illegal and insn.size == 4 and insn.bytes[3] & 0x1E != 0x04
                and not _UNSUPPORTED_GROUPS.intersection(insn.groups)
                and _valid_operands(insn)):
            return insn
        raise ValueError(f"invalid, unsupported, or truncated AArch64 instruction at {address:#x}")

    def _read(self, binary: Binary, address: int) -> CsInsn:
        check_address(address)
        return self._decode(binary.read(address, 4), address)

    @staticmethod
    def _flow(insn: CsInsn) -> DecodedFlow:
        address = insn.address
        next_address = Address.absolute((address + 4) & ADDRESS_MASK)
        word = int.from_bytes(insn.bytes, "little")
        immediate = branch_immediate(word)
        if immediate is not None:
            target = Address.absolute(immediate.target(word, address))
            if insn.id == aarch64.AARCH64_INS_BL:
                kind, flows = InstructionType.CALL, (target, next_address)
            elif immediate is BRANCH26 or word >> 24 == 0x54 and word & 0xE == 0xE:
                kind, flows = InstructionType.BRANCH, (target,)
            else:
                kind, flows = InstructionType.BRANCH, (target, next_address)
        elif insn.id in _TRAPS or insn.group(aarch64.AARCH64_GRP_CALL):
            kind, flows = InstructionType.CALL_INDIRECT, (Address.unknown_nonlocal(), next_address)
        elif insn.id in _EXCEPTION_RETURNS or insn.group(aarch64.AARCH64_GRP_RET):
            kind, flows = InstructionType.RET, ()
        elif insn.group(aarch64.AARCH64_GRP_JUMP):
            kind, flows = InstructionType.BRANCH, (Address.unknown_local(),)
        else:
            kind = InstructionType.ARITHMETIC
            if insn.alias_id == aarch64.AARCH64_INS_ALIAS_NOP:
                kind = InstructionType.NOP
            elif data_immediate(word) is not None:
                kind = InstructionType.PC_RELATIVE
            flows = (next_address,)
        return DecodedFlow(address, 4, kind, flows)

    def decode_flows(self, binary: Binary, address: int) -> DecodedFlow:
        return self._flow(self._read(binary, address))

    def _instruction(self, insn: CsInsn) -> Instruction:
        flow = self._flow(insn)
        reads, writes = insn.regs_access()
        depends = {state for reg in reads if (state := _state(insn.reg_name(reg))) is not None}
        modifies = {state for reg in writes if (state := _state(insn.reg_name(reg))) is not None}
        word = int.from_bytes(insn.bytes, "little")
        _memory_effects(insn, depends, modifies)
        _correct_operand_access(insn, depends, modifies)
        if insn.update_flags:
            modifies.add(_FLAGS)
        if flow.type is InstructionType.BRANCH:
            # CBZ/CBNZ and TBZ/TBNZ test their register directly.
            depends.discard(_FLAGS)
        if insn.cc not in (aarch64.AArch64CC_Invalid, aarch64.AArch64CC_AL, aarch64.AArch64CC_NV) or insn.id in _FLAGS_READ:
            depends.add(_FLAGS)
        if insn.id == aarch64.AARCH64_INS_MOVK:
            if (state := _state(insn.reg_name(insn.operands[0].reg))) is not None:
                depends.add(state)
        if insn.mnemonic.startswith("f") or (
            insn.group(aarch64.AARCH64_FEATURE_HASFPARMV8) and not insn.mnemonic.startswith(("ld", "st"))
        ):
            depends.add(_FP)
            modifies.add(_FP)
        if insn.id in (aarch64.AARCH64_INS_MRS, aarch64.AARCH64_INS_MSR):
            sysreg = (word >> 5) & 0xFFFF
            state = _FLAGS if sysreg == 0xDA10 else _FP if sysreg in (0xDA20, 0xDA21) else _SYSTEM
            if insn.id == aarch64.AARCH64_INS_MRS:
                depends.add(state)
            else:
                modifies.add(state)
        if insn.mnemonic in ("dmb", "dsb", "isb", "sys", "sysl", "ic", "dc", "at", "tlbi"):
            depends.update((_SYSTEM, _MEMORY))
            modifies.update((_SYSTEM, _MEMORY))
        if _uses_pauth(insn):
            depends.add(_SYSTEM)
        if flow.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT):
            depends.update(_CALL_INPUTS)
            modifies.update(_CALL_CLOBBERS)
        if flow.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT, InstructionType.BRANCH, InstructionType.RET):
            modifies.add(_PC)
        if branch_immediate(word) is not None or flow.type is InstructionType.PC_RELATIVE:
            depends.add(_PC)
        if insn.id == aarch64.AARCH64_INS_RET and not insn.operands:
            depends.add(_X[30])
        if insn.id in _TRAPS | _EXCEPTION_RETURNS:
            depends.update(_ALL_STATE)
            modifies.update(_ALL_STATE)
        order = lambda state: (state.kind.value, state.name)
        return Instruction(
            bytes(insn.bytes), flow.type, 4, insn.address, modifies=sorted(modifies, key=order),
            depends_on=sorted(depends, key=order), flows_to=list(flow.flows_to), context_dependent=_unsafe_context(insn),
        )

    def disassemble(self, binary: Binary, address: int) -> Instruction:
        return self._instruction(self._read(binary, address))

    def fallthrough_target(self, instruction: Instruction) -> int | None:
        if instruction.type is InstructionType.BRANCH and len(instruction.flows_to) == 1:
            return None
        following = (instruction.address + 4) & ADDRESS_MASK
        return following if Address.absolute(following) in instruction.flows_to else None

    def jump_displacement_range(self) -> JumpRange:
        return BRANCH26.displacement_range

    def _relocated_bytes(self, instruction: Instruction, address: int) -> bytes:
        check_address(address)
        if instruction.length != 4 or len(instruction.original_data) != 4:
            raise ValueError("AArch64 instructions are 4 bytes wide")
        if address == instruction.address:
            return instruction.original_data
        if instruction.context_dependent:
            raise ValueError("AArch64 instruction requires its original execution context")
        word = int.from_bytes(instruction.original_data, "little")
        immediate = branch_immediate(word) or data_immediate(word)
        if immediate is not None:
            target = immediate.target(word, instruction.address)
            word = immediate.encode(word, address, target)
        elif instruction.type is InstructionType.PC_RELATIVE:
            raise ValueError("unsupported AArch64 PC-relative instruction")
        return word.to_bytes(4, "little")

    def relocate_instruction(self, instruction: Instruction, new_base_address: int) -> Instruction:
        raw = self._relocated_bytes(instruction, new_base_address)
        if new_base_address == instruction.address:
            return replace(instruction, flows_from=[])
        return self._instruction(self._decode(raw, new_base_address))

    def set_instruction_target(self, instruction: Instruction, new_target_address: Address) -> Instruction:
        word = int.from_bytes(instruction.original_data, "little")
        immediate = branch_immediate(word)
        if immediate is None or new_target_address.kind is not AddressKind.ABSOLUTE:
            raise ValueError("expected an absolute target and a direct AArch64 branch or call")
        check_address(new_target_address.value)
        encoded = immediate.encode(word, instruction.address, new_target_address.value)
        return self._instruction(self._decode(encoded.to_bytes(4, "little"), instruction.address))

    def can_encode(self, instruction: Instruction, address: int) -> bool:
        try:
            self.required_length(instruction, address)
        except ValueError:
            return False
        return True

    def required_length(self, instruction: Instruction, address: int) -> int:
        return len(self._relocated_bytes(instruction, address))

    def try_interpret_as_pointer(self, binary: Binary, offset: int) -> set[Address]:
        pointers = set()
        for size in (8, 4):
            try:
                value = int.from_bytes(binary.read(offset, size), "little")
            except ValueError:
                continue
            pointers.add(Address.absolute(value))
        return pointers

    def decode_control_flow_range(self, binary: Binary, start: int, end: int) -> Iterator[DecodedFlow]:
        for address, word in _words(binary, start, end):
            # Branches/system and literal loads/ADR occupy separate encoding classes.
            if word & 0x1C000000 == 0x14000000 or data_immediate(word) is not None or word & 0xFFE0001F == 0:
                try:
                    flow = self._flow(self._decode(word.to_bytes(4, "little"), address))
                except ValueError:
                    continue
                if flow.type not in (InstructionType.ARITHMETIC, InstructionType.NOP):
                    yield flow

    def iter_control_flow_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        for address, word in _words(binary, start, end):
            if (immediate := branch_immediate(word)) is not None:
                target = immediate.target(word, address)
                if target in targets or address + 4 in targets:
                    try:
                        flow = self._flow(self._decode(word.to_bytes(4, "little"), address))
                    except ValueError:
                        continue
                    if flow.type is InstructionType.CALL and target == address + 4 and target in targets:
                        yield address, target  # This is also the explicit call destination.
                    else:
                        yield from flow.references(targets)

    def iter_address_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        pages = defaultdict(list)
        for target in targets:
            pages[target & PAGE_MASK].append(target)
        # Associate page bases with low immediates independently of register
        # allocation and instruction order. A base can feed multiple consumers
        # or be copied across basic blocks.
        page_sources: dict[int, tuple[int, int]] = {}
        offsets = {0}
        seeds: dict[tuple[int, int], tuple[int, int]] = {}
        inserts: list[set[int]] = [set() for _ in range(4)]
        for address, word in _words(binary, start, end):
            immediate = data_immediate(word)
            if immediate is ADRP and word & 31 != 31:
                page = ADRP.target(word, address)
                first, _ = page_sources.get(page, (address, address))
                page_sources[page] = first, address
            elif immediate in (ADR, LITERAL):
                target = immediate.target(word, address) & ~3
                if target in targets:
                    yield address, target
            elif word & 0xFF800000 in (0x91000000, 0xD1000000):
                offset = (word >> 10) & 0xFFF
                if word & 0x400000:
                    offset <<= 12
                offsets.add(-offset if word & 0x40000000 else offset)
            elif (scale := load_store_scale(word)) is not None:
                offsets.add(((word >> 10) & 0xFFF) << scale)
            elif word & 0x1F800000 == 0x12800000 and word & 31 != 31:
                shift = (word >> 21) & 3
                wide = bool(word & 0x80000000)
                if not wide and shift > 1:
                    continue
                value = (word >> 5) & 0xFFFF
                opcode = (word >> 29) & 3
                if opcode == 3:  # MOVK
                    inserts[shift].add(value)
                elif opcode in (0, 2):  # MOVN / MOVZ
                    seed = value << (16 * shift)
                    if opcode == 0:
                        seed ^= ADDRESS_MASK if wide else 0xFFFFFFFF
                    first, _ = seeds.get((shift, seed), (address, address))
                    seeds[shift, seed] = first, address
        # A scaled load/store or a shifted ADD/SUB can extend beyond one page.
        offsets_by_page = defaultdict(set)
        for offset in offsets:
            offsets_by_page[offset & PAGE_MASK].add(offset & ~PAGE_MASK)
        for page, (first, last) in page_sources.items():
            for page_offset, lows in offsets_by_page.items():
                for target in pages.get((page + page_offset) & ADDRESS_MASK, ()):
                    if target & ~PAGE_MASK in lows:
                        yield first, target
                        if first != last:
                            yield last, target
        for target in targets:
            chunks = tuple((target >> (16 * index)) & 0xFFFF for index in range(4))
            for shift, value in enumerate(chunks):
                for fill in (0, 0xFFFFFFFF, ADDRESS_MASK):
                    field = 0xFFFF << (16 * shift)
                    seed = (fill & ~field) | (value << (16 * shift))
                    sources = seeds.get((shift, seed))
                    if sources is not None and all(
                        (seed >> (16 * index)) & 0xFFFF == chunk or chunk in inserts[index]
                        for index, chunk in enumerate(chunks)
                    ):
                        first, last = sources
                        yield first, target
                        if first != last:
                            yield last, target
