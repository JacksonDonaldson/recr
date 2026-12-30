"""ARMv7-A A32 control flow, state, relocation and outlining."""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from struct import Struct
from typing import AbstractSet, Iterator, Mapping, Sequence, TYPE_CHECKING

from capstone import CS_ARCH_ARM, CS_MODE_ARM, Cs, arm

import gpu
from ir import Address, AddressKind, Function, Instruction, InstructionType, JumpRange
from isa.cortex_m3.encoding import sign_extend, signed_delta
from isa.cortex_m3.isa import (
    ARMv7AThumbISA, _EXCEPTIONS, _FLAGS, _LR, _MEMORY, _PC, _REGISTERS,
    _RESERVATION, _SP, _SYSTEM, _scan_chunks, _valid_common_operands,
)
from isa.isa import DecodedFlow
from isa.link_liveness import TailOperation

if TYPE_CHECKING:
    from binary.binary import Binary


_ROW = Struct("<IIQ")
_RANGE = JumpRange(8 - (1 << 25), 4 + (1 << 25))
_MASK = 0xFFFFFFFF
_ALU = {
    arm.ARM_INS_ADD, arm.ARM_INS_SUB, arm.ARM_INS_AND, arm.ARM_INS_EOR, arm.ARM_INS_ORR,
    arm.ARM_INS_BIC, arm.ARM_INS_MOV, arm.ARM_INS_MVN, arm.ARM_INS_RSB, arm.ARM_INS_CMP,
    arm.ARM_INS_TST, arm.ARM_INS_CMN, arm.ARM_INS_TEQ, arm.ARM_INS_MUL,
}


def _check_address(address: int) -> None:
    if address & 3 or not 0 <= address <= _MASK:
        raise ValueError(f"ARM address {address:#x} must be word aligned and fit in 32 bits")


def arm_jump(source: int, destination: int, opcode: int = 0xEA000000, *, wrap: bool = False) -> bytes:
    _check_address(source)
    _check_address(destination)
    delta = destination - source
    if wrap:
        delta = signed_delta(delta)
    if not _RANGE.minimum <= delta <= _RANGE.maximum:
        raise ValueError(f"ARM branch from {source:#x} to {destination:#x} is out of range")
    return ((opcode & 0xFF000000) | (((delta - 8) >> 2) & 0xFFFFFF)).to_bytes(4, "little")


def _branch(word: int) -> bool:
    return word >> 28 != 15 and word & 0x0E000000 == 0x0A000000


def _branch_target(address: int, word: int) -> int | None:
    if not _branch(word):
        return None
    return (address + 8 + sign_extend(word & 0xFFFFFF, 24) * 4) & _MASK


def _branch_flow(address: int, word: int, target: int) -> DecodedFlow:
    following = Address.absolute((address + 4) & _MASK)
    if word & 0x1000000 or word >> 28 == 15:
        return DecodedFlow(address, 4, InstructionType.CALL, (Address.absolute(target), following))
    fallback = (following,) if word >> 28 < 14 else ()
    return DecodedFlow(address, 4, InstructionType.BRANCH, (Address.absolute(target), *fallback))


def _rotate(value: int, count: int) -> int:
    return (value >> count | value << (32 - count)) & _MASK


@cache
def adr_offsets() -> frozenset[int]:
    """All A32 ADR byte offsets from either ADD or SUB (DDI 0406C.c A5.2.4)."""
    return frozenset(sign * _rotate(byte, rotation)
                     for byte in range(256) for rotation in range(0, 32, 2) for sign in (1, -1))


def _constant(word: int) -> int | None:
    if word & 0x0FE00000 not in (0x03A00000, 0x03E00000):
        return None
    value = _rotate(word & 255, (word >> 7) & 30)
    return (value ^ (_MASK if word & 0x400000 else 0)) & ~1


def _imm16(word: int) -> int:
    return ((word >> 4) & 0xF000) | (word & 0xFFF)


def _adr(word: int) -> bool:
    return word & 0x0FFF0000 in (0x028F0000, 0x024F0000) and (word >> 12) & 15 != 15


def _split_literal(word: int) -> bool:
    # DDI 0406C.c A8.8.73, .81, .85, .89. LDRD has bit 20 clear.
    return word & 0x0F7F00F0 in (0x014F00D0, 0x015F00B0, 0x015F00D0, 0x015F00F0)


def pc_offset(word: int) -> int | None:
    if _adr(word):
        value = _rotate(word & 255, (word >> 7) & 30)
    elif _split_literal(word):
        value = ((word >> 4) & 0xF0) | (word & 15)
    elif word & 0x0F7F0000 in (0x051F0000, 0x055F0000) or word & 0xFF7FF000 == 0xF45FF000:  # LDR/B, PLD/I
        value = word & 4095
    elif word & 0x0F3F0E00 == 0x0D1F0A00:  # VLDR literal
        value = (word & 255) * 4
    else:
        return None
    return value if word & 0x800000 else -value


def literal_displacement_limit(word: int) -> int | None:
    """Maximum unsigned displacement in bytes, excluding ADR's rotated immediate."""
    if _adr(word):
        return None
    if _split_literal(word):
        return 255
    return 1020 if word & 0x0F3F0E00 == 0x0D1F0A00 else 4095


def _encode_pc(word: int, offset: int) -> bytes:
    if _adr(word):
        # ADD and SUB can both form the same address. Only one of the
        # two unsigned magnitudes may be a rotated byte (A5.2.4).
        for delta in (offset, offset + (1 << 32) if offset < 0 else offset - (1 << 32)):
            for rotation in range(16):
                value = _rotate(abs(delta), 32 - rotation * 2)
                if value <= 255:
                    opcode = 0x02800000 if delta >= 0 else 0x02400000
                    return ((word & ~0x01E00FFF) | opcode | rotation << 8 | value).to_bytes(4, "little")
    elif _split_literal(word):
        if abs(offset) <= 255:
            immediate = ((abs(offset) & 0xF0) << 4) | (abs(offset) & 15)
            word = (word & ~0x800F0F) | (0x800000 if offset >= 0 else 0)
            return (word | immediate).to_bytes(4, "little")
    else:
        scaled = word & 0x0F3F0E00 == 0x0D1F0A00
        scale, mask = (4, 255) if scaled else (1, 4095)
        if abs(offset) <= mask * scale and offset % scale == 0:
            word = (word & ~(mask | 0x800000)) | (0x800000 if offset >= 0 else 0)
            return (word | abs(offset) // scale).to_bytes(4, "little")
    raise ValueError("ARM PC-relative offset does not fit")


def _words(binary: Binary, start: int, end: int) -> Iterator[tuple[int, int]]:
    for lo, hi, data in _scan_chunks(binary, max(0, start), min(end, 1 << 32)):
        for address in range((lo + 3) & ~3, hi, 4):
            offset = address - lo
            try:
                raw = data[offset:offset + 4] if offset + 4 <= len(data) else binary.read(address, 4)
            except ValueError:
                continue
            yield address, int.from_bytes(raw, "little")


class ARMv7AISA(ARMv7AThumbISA):
    name = "armv7a"
    architecture = "ARMv7-A"
    thumb = False
    _movt_cache: tuple[Binary, int, set[int]] | None = None

    @staticmethod
    def _new_decoder() -> Cs:
        decoder = Cs(CS_ARCH_ARM, CS_MODE_ARM)
        decoder.detail = True
        return decoder

    def _decode(self, data: bytes, address: int):
        insn = next(self._decoder.disasm(data, address, 1), None)
        if (insn is None or insn.illegal or insn.size != 4
                or not _valid_common_operands(insn, thumb=False, m_class=False)
                or self.excluded.intersection(insn.groups)
                or insn.id in (arm.ARM_INS_ERET, arm.ARM_INS_BXJ, arm.ARM_INS_SMC, arm.ARM_INS_HVC, arm.ARM_INS_HLT)
                or insn.mnemonic.startswith(("rfe", "srs"))
                or insn.id == arm.ARM_INS_BLX and insn.operands[0].type == arm.ARM_OP_REG
                and insn.operands[0].reg == arm.ARM_REG_PC
                or insn.update_flags and arm.ARM_REG_PC in insn.regs_access()[1]):
            raise ValueError(f"invalid or unsupported ARMv7-A instruction at {address:#x}")
        return insn

    def _read(self, binary: Binary, address: int):
        _check_address(address)
        return self._decode(binary.read(address, 4), address)

    @staticmethod
    def _flow(insn) -> DecodedFlow:
        address = insn.address
        word = int.from_bytes(insn.bytes, "little")
        conditional = word >> 28 < 14
        following = Address.absolute((address + 4) & _MASK)
        fallback = (following,) if conditional else ()
        if (target := _branch_target(address, word)) is not None:
            return _branch_flow(address, word, target)
        elif word >> 25 == 0x7D:  # BLX immediate, including its H bit
            kind, flows = InstructionType.CALL, (Address.absolute(insn.operands[0].imm & _MASK), following)
        elif insn.id in _EXCEPTIONS or insn.id == arm.ARM_INS_BLX:
            kind, flows = InstructionType.CALL_INDIRECT, (Address.unknown_nonlocal(), following)
        elif (word & 0x0FFFFFFF in (0x012FFF1E, 0x01A0F00E, 0x049DF004)
              or word & 0x0FFF8000 == 0x08BD8000):
            kind, flows = InstructionType.RET, fallback
        elif insn.group(arm.ARM_GRP_JUMP) or arm.ARM_REG_PC in insn.regs_access()[1]:
            kind, flows = InstructionType.BRANCH, (Address.unknown_local(), *fallback)
        else:
            flows = (following,)
            kind = InstructionType.ARITHMETIC
            if word == 0xE320F000:
                kind = InstructionType.NOP
            elif pc_offset(word) is not None or arm.ARM_REG_PC in insn.regs_access()[0]:
                kind = InstructionType.PC_RELATIVE
        return DecodedFlow(address, 4, kind, flows)

    def _instruction(self, insn) -> Instruction:
        item = super()._instruction(insn)
        word = int.from_bytes(item.original_data, "little")
        # A32 has its own predicate. Only calls need a separate indication
        # that a known no-return callee might be skipped.
        if word >> 28 < 14 and item.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT):
            item.context_dependent = True
        return item

    def apply_decode_context(self, instructions: Sequence[Instruction]) -> None:
        pass

    def _rows(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int] | None = None,
    ) -> Iterator[tuple[int, int, int | None]]:
        start, end = max(start, 0), min(end, 1 << 32)
        device = self._scan_device(binary, start, end, targets)
        entries = None
        if device is not None and targets is not None and gpu.backend_name() == "vulkan":
            entries = frozenset(targets)
        while device is not None and start < end:
            stop = min(end, start + self._RANGE_CHUNK)
            aligned = (start + 3) & ~3
            try:
                if entries is not None:
                    hits = device.scan_a32_flow_candidates(start, stop - start, entries)
                else:
                    rows = device.decode_a32(aligned, (stop - aligned + 3) // 4)
            except gpu.BackendError as exc:
                self._gpu_failed(binary, exc)
                break
            if entries is not None:
                for address, word in sorted(hits):
                    yield address, word, _branch_target(address, word)
            else:
                for i, (word, kind, target) in enumerate(_ROW.iter_unpack(rows)):
                    if kind:
                        yield aligned + 4 * i, word, target if kind >= 4 else None
            start = stop
        for address, word in _words(binary, start, end):
            yield address, word, _branch_target(address, word)

    def decode_range(self, binary: Binary, start: int, end: int) -> Iterator[DecodedFlow | None]:
        for address, word, target in self._rows(binary, start, end):
            while start < address:
                yield None
                start += 1
            start += 1
            if target is not None:
                yield _branch_flow(address, word, target)
            else:
                try:
                    yield self._flow(self._decode(word.to_bytes(4, "little"), address))
                except ValueError:
                    yield None
        for _ in range(start, end):
            yield None

    def iter_control_flow_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        if not targets:
            return
        for address, word, target in self._rows(binary, start, end, targets):
            if word >> 25 == 0x7D:
                target = (address + 8 + sign_extend(word & 0xFFFFFF, 24) * 4 + ((word >> 23) & 2)) & _MASK
            if target in targets:
                yield address, target
            if word >> 28 < 14 and (address + 4) & _MASK in targets:
                try:
                    flow = self.decode_flows(binary, address)
                except ValueError:
                    continue
                if flow.type is InstructionType.BRANCH:
                    yield address, (address + 4) & _MASK

    def _movt_highs(self, binary: Binary, start: int, end: int) -> set[int]:
        # A low half may reach a MOVT in another mapping via a branch or copy.
        if not hasattr(binary, "image_revision"):
            return {_imm16(w) for _, w in _words(binary, start, end + 4) if w & 0x0FF00000 == 0x03400000}
        revision = binary.image_revision()
        cached = self._movt_cache
        if cached is None or cached[0] is not binary or cached[1] != revision:
            highs = {
                _imm16(word) for base, size in binary.mapped_ranges()
                for _, word in _words(binary, base, base + size) if word & 0x0FF00000 == 0x03400000
            }
            self._movt_cache = cached = binary, revision, highs
        return cached[2]

    def _reachable_highs(self, binary: Binary, address: int, rd: int, highs: set[int]) -> set[int]:
        """Narrow the possible MOVTs only while the low half stays in one register."""
        reg = _REGISTERS[rd]
        pending = [(address + 4) & _MASK]
        seen = set()
        reachable = set()
        while pending:
            pc = pending.pop()
            if pc in seen:
                continue
            if len(seen) >= 16:
                return highs
            seen.add(pc)
            try:
                insn = self._read(binary, pc)
            except ValueError:
                return highs
            word = int.from_bytes(insn.bytes, "little")
            if insn.id == arm.ARM_INS_MOVT:
                if (word >> 12) & 15 == rd:
                    reachable.add(_imm16(word))
            elif (target := _branch_target(pc, word)) is not None and not word & 0x1000000:
                pending.append(target)
                if word >> 28 == 14:
                    continue
            elif insn.id in _ALU:
                item = self._instruction(insn)
                # A copy can reach a MOVT even after the original is overwritten.
                if any(state not in (reg, _FLAGS) for state in item.modifies):
                    return highs
                # Only prove overwrites for unconditional immediate operations.
                if word & 0xFE000000 == 0xE2000000 and reg in item.modifies and reg not in item.depends_on:
                    continue
            else:
                return highs
            pending.append((pc + 4) & _MASK)
        return reachable

    def iter_data_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
        *, movt_inputs: Mapping[int, int] | None = None,
        excluded_literals: AbstractSet[int] = frozenset(),
    ) -> Iterator[tuple[int, int, bool]]:
        if not targets or start >= end:
            return
        highs = self._movt_highs(binary, start, end)
        halves = {}
        for target in targets:
            halves.setdefault(target & 0xFFFE, []).append(target)
        for address, word in _words(binary, start, end):
            offset = pc_offset(word)
            if word & 0x0F7F00F0 in (0x014F00B0, 0x014F00F0):
                # Keep conservative references from legacy STRH/STRD with PC as a base.
                offset = ((word >> 4) & 0xF0) | (word & 15)
                if not word & 0x800000:
                    offset = -offset
            if offset is not None:
                yield from self._pc_references(address, word, 4, offset, targets)
            constant = _constant(word)
            if constant is not None:
                if constant in targets:
                    yield address, constant, False
                if highs and (candidates := halves.get(constant & 0xFFFF)):
                    reachable = self._reachable_highs(binary, address, (word >> 12) & 15, highs)
                    for target in candidates:
                        if target != constant and target >> 16 in reachable:
                            yield address, target, False
            elif word & 0x0FF00000 == 0x03000000:  # MOVW may feed a nonadjacent MOVT.
                for target in halves.get(_imm16(word) & ~1, ()):
                    yield address, target, False

    def jump_displacement_range(self) -> JumpRange:
        return _RANGE

    def outline_call_target_bounds(self, first: int, last: int) -> tuple[int, int]:
        return max(0, last + _RANGE.minimum), min(_MASK - 3, first + _RANGE.maximum)

    def outline_call_target_intervals(self, first: int, last: int) -> tuple[tuple[int, int], ...]:
        return (self.outline_call_target_bounds(last, first),)

    def ret_instruction_length(self) -> int:
        return 4

    def make_call_instruction(self) -> Instruction:
        return Instruction(bytes.fromhex("000000eb"), InstructionType.OUTLINE_RESULT_CALL, 4, 0,
                           depends_on=[_PC], modifies=[_LR, _PC])

    def make_return_instruction(self) -> Instruction:
        return self._instruction(self._decode(bytes.fromhex("1eff2fe1"), 0))

    def make_tail_branch(self) -> Instruction:
        return self._instruction(self._decode(arm_jump(0, 0), 0))

    def short_tail_branch(self, ending: Sequence[Instruction]) -> Instruction | None:
        return None

    def is_tail_return(self, item: Instruction) -> bool:
        word = int.from_bytes(item.original_data, "little")
        return word in (0xE12FFF1E, 0xE1A0F00E, 0xE49DF004) or word & 0xFFFFE000 == 0xE8BD8000

    def is_tail_jump(self, item: Instruction) -> bool:
        return item.original_data[3] == 0xEA

    def _tail_operation(self, instruction: Instruction) -> TailOperation | None:
        word = int.from_bytes(instruction.original_data, "little")
        if word & 0xFFEF0000 == 0xE58D0000 and (word >> 12) & 15 < 13:
            return TailOperation.STACK_ACCESS
        if word & 0xFFFFF000 == 0xE28DD000 or word & 0xFFFFE000 == 0xE8BD4000:
            return TailOperation.FRAME_RESTORE
        return None

    def _needs_outline_skip(self, function: Function, resume: int) -> bool:
        return any(
            i.address >= resume and i.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT, InstructionType.PC_RELATIVE)
            for block in function.basic_blocks for i in block.instructions
        )

    def _encode_outline_skip(self, address: int, resume: int) -> Instruction:
        if resume <= address + 4:
            raise ValueError("no room for an ARM outline jump")
        return self._instruction(self._decode(arm_jump(address, resume), address))

    def is_call_outlinable(self, instruction: Instruction) -> bool:
        if (instruction.context_dependent or instruction.type is not InstructionType.ARITHMETIC
                or instruction.original_data[3] >> 4 != 14
                or instruction.flows_to != [Address.absolute(instruction.address + 4)]
                or not {_LR, _PC, _SP, _MEMORY, _RESERVATION, _SYSTEM}.isdisjoint(
                    (*instruction.depends_on, *instruction.modifies))):
            return False
        return self._decode(instruction.original_data, instruction.address).id in _ALU

    def _valid_outline_context(self, function: Function, by_address: dict[int, Instruction]) -> bool:
        start, stop = function.start_address, function.start_address + function.length
        for item in by_address.values():
            if (item.context_dependent or self.accesses_system_state(item)
                    or _RESERVATION in item.depends_on
                    or _RESERVATION in item.modifies and item.type not in (InstructionType.CALL, InstructionType.CALL_INDIRECT)):
                return False
            if item.type is InstructionType.CALL and start < item.flows_to[0].value < stop:
                return False
            word = int.from_bytes(item.original_data, "little")
            if item.type is InstructionType.PC_RELATIVE:
                offset = pc_offset(word)
                if not _adr(word) or offset is None or start <= (item.address + 8 + offset) & _MASK < stop:
                    return False
            constant = _constant(word)
            if constant is not None and start < constant < stop:
                return False
            if word & 0x0FF00000 in (0x03000000, 0x03400000):
                return False
        return True

    @staticmethod
    def _link_is_dead(instruction: Instruction) -> bool | None:
        if _LR in instruction.depends_on:
            return False
        if instruction.original_data[3] >> 4 < 14:
            # A predicated write or stack return may fall through with LR live.
            return None
        if instruction.type is InstructionType.RET:
            return True
        if _LR in instruction.modifies:
            word = int.from_bytes(instruction.original_data, "little")
            if (instruction.type is InstructionType.CALL or word & 0xFFFFFFF0 == 0xE12FFF30
                    or word & 0xFFFFE000 == 0xE8BD4000 or word & 0xFFFFFFF0 == 0xE1A0E000):
                return True
        return None

    def relocate_instruction(self, instruction: Instruction, new_base_address: int) -> Instruction:
        _check_address(new_base_address)
        if new_base_address == instruction.address:
            return replace(instruction, flows_from=[])
        if instruction.context_dependent or instruction.type is InstructionType.CALL:
            raise ValueError("ARM instruction requires its execution context")
        raw = instruction.original_data
        word = int.from_bytes(raw, "little")
        if instruction.type is InstructionType.OUTLINE_RESULT_CALL:
            moved = replace(instruction, address=new_base_address, flows_from=[])
            return self.set_instruction_target(moved, moved.flows_to[0]) if moved.flows_to else moved
        if _branch(word):
            raw = arm_jump(new_base_address, instruction.flows_to[0].value, word, wrap=True)
        elif instruction.type is InstructionType.PC_RELATIVE or (
                instruction.type is InstructionType.BRANCH and _PC in instruction.depends_on):
            offset = pc_offset(word)
            if offset is None:
                raise ValueError("unsupported ARM PC-relative operand")
            raw = _encode_pc(word, signed_delta(instruction.address + offset - new_base_address))
        elif instruction.type is InstructionType.CALL_INDIRECT or _PC in instruction.depends_on:
            raise ValueError("ARM instruction requires its original address")
        return self._instruction(self._decode(raw, new_base_address))

    def set_instruction_target(self, instruction: Instruction, new_target_address: Address) -> Instruction:
        word = int.from_bytes(instruction.original_data, "little")
        if new_target_address.kind is not AddressKind.ABSOLUTE or not _branch(word) or instruction.context_dependent:
            raise ValueError("expected a direct ARM branch and an absolute target")
        raw = arm_jump(instruction.address, new_target_address.value, word,
                       wrap=instruction.type is not InstructionType.OUTLINE_RESULT_CALL)
        patched = self._instruction(self._decode(raw, instruction.address))
        if instruction.type is InstructionType.OUTLINE_RESULT_CALL:
            return replace(instruction, original_data=raw, flows_from=[], flows_to=patched.flows_to)
        return patched
