"""Thumb-2 decoding, reference recovery, and fixed-width relocation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from typing import TYPE_CHECKING, AbstractSet, Iterator, Sequence

from capstone import CS_ARCH_ARM, CS_MODE_MCLASS, CS_MODE_THUMB, Cs
from capstone import arm

from ir import Address, AddressKind, Instruction, InstructionType, JumpRange, StateSpace, StateSpaceKind
from isa.cortex_m3.encoding import (
    BC16, BC32, CB, JUMP_RANGE, branch_encoding, check_address, encode_pc_data, it_mask, mov_immediate,
    pc_data_offset,
)
from isa.isa import DecodedFlow, ISA

if TYPE_CHECKING:
    from binary.binary import Binary


_FLAGS = StateSpace(StateSpaceKind.FLAG, "xpsr", 4)
_MEMORY = StateSpace(StateSpaceKind.MEMORY, "mem", 0)
_SYSTEM = StateSpace(StateSpaceKind.REGISTER, "system", 4)
_RESERVATION = StateSpace(StateSpaceKind.REGISTER, "reservation", 4)
_NO_M3_GROUPS = {
    arm.ARM_FEATURE_ISNOTMCLASS, arm.ARM_FEATURE_HASDSP, arm.ARM_FEATURE_HASV8,
    # HasV8MBaseline also labels v7-M instructions such as MOVW and CBZ.
    arm.ARM_FEATURE_HASV8MMAINLINE, arm.ARM_FEATURE_HASV8_1MMAINLINE,
    arm.ARM_FEATURE_HASTRUSTZONE, arm.ARM_FEATURE_HAS8MSECEXT, arm.ARM_FEATURE_HASACQUIRERELEASE,
    arm.ARM_FEATURE_HASNEON, arm.ARM_FEATURE_HASVFP2, arm.ARM_FEATURE_HASVFP3, arm.ARM_FEATURE_HASVFP4,
    arm.ARM_FEATURE_HASDPVFP, arm.ARM_FEATURE_HASFPARMV8, arm.ARM_FEATURE_HASCRC,
}
_EXCEPTIONS = {
    arm.ARM_INS_SVC, arm.ARM_INS_BKPT, arm.ARM_INS_UDF,
    arm.ARM_INS___BRKDIV0,  # Capstone's ID for the Thumb UDF #249 encoding.
}
_FLAG_READERS = {arm.ARM_INS_ADC, arm.ARM_INS_SBC, arm.ARM_INS_RRX}
_COMPARES = {arm.ARM_INS_CMP, arm.ARM_INS_CMN, arm.ARM_INS_TST}
_SATURATES = {arm.ARM_INS_SSAT, arm.ARM_INS_USAT}
_DIRECT_BRANCHES = {arm.ARM_INS_B, arm.ARM_INS_BL, arm.ARM_INS_CBZ, arm.ARM_INS_CBNZ}
_TABLE_BRANCHES = {arm.ARM_INS_TBB, arm.ARM_INS_TBH}
_EXCLUSIVE_STORES = {arm.ARM_INS_STREX, arm.ARM_INS_STREXB, arm.ARM_INS_STREXH}
_MULTIPLE = {arm.ARM_INS_LDM, arm.ARM_INS_LDMDB, arm.ARM_INS_STM, arm.ARM_INS_STMDB}
_SPECIAL_REGISTER_NUMBERS = {0, 1, 2, 3, 5, 6, 7, 8, 9, 16, 17, 18, 19, 20}
_SP_OR_PC = {arm.ARM_REG_SP, arm.ARM_REG_PC}
_COPROCESSOR = {
    arm.ARM_INS_CDP, arm.ARM_INS_CDP2, arm.ARM_INS_LDC, arm.ARM_INS_LDC2,
    arm.ARM_INS_LDCL, arm.ARM_INS_LDC2L, arm.ARM_INS_STC, arm.ARM_INS_STC2,
    arm.ARM_INS_STCL, arm.ARM_INS_STC2L, arm.ARM_INS_MCR, arm.ARM_INS_MCR2,
    arm.ARM_INS_MCRR, arm.ARM_INS_MCRR2, arm.ARM_INS_MRC, arm.ARM_INS_MRC2,
    arm.ARM_INS_MRRC, arm.ARM_INS_MRRC2,
}
_REGISTERS = {i: StateSpace(StateSpaceKind.REGISTER, f"r{i}", 4) for i in range(13)}
_REGISTERS.update({i: StateSpace(StateSpaceKind.REGISTER, name, 4) for i, name in enumerate(("sp", "lr", "pc"), 13)})
_CALLER_SAVED = {_REGISTERS[i] for i in (0, 1, 2, 3, 12, 14)}
_CALL_INPUTS = {_REGISTERS[i] for i in (0, 1, 2, 3, 13)}
_SP = _REGISTERS[13]
_PC = _REGISTERS[15]


def _state(insn, reg: int) -> StateSpace:
    name = insn.reg_name(reg)
    aliases = {"sb": "r9", "sl": "r10", "fp": "r11", "ip": "r12"}
    name = aliases.get(name, name)
    if name.startswith("r") and name[1:].isdigit():
        return _REGISTERS[int(name[1:])]
    if name in ("sp", "lr", "pc"):
        return _REGISTERS[("sp", "lr", "pc").index(name) + 13]
    if name in ("apsr", "apsr_nzcv", "cpsr", "spsr", "itstate"):
        return _FLAGS
    return _SYSTEM


def _thumb32_prefix(halfword: int) -> bool:
    return halfword >> 11 >= 0b11101


def _hint_number(insn) -> int | None:
    if insn.id == arm.ARM_INS_HINT:
        return insn.bytes[0] >> 4 if insn.size == 2 else insn.bytes[2]
    return None


def _scan_halfwords(binary: Binary, start: int, end: int) -> Iterator[tuple[int, int, int]]:
    for address in range(start + (start & 1), end, 2):
        try:
            data = binary.read(address, 2)
            if _thumb32_prefix(int.from_bytes(data, "little")):
                data += binary.read(address + 2, 2)
        except ValueError:
            continue
        yield address, int.from_bytes(data, "little"), len(data)


def _is_return(insn) -> bool:
    operands = insn.operands
    if insn.id == arm.ARM_INS_BX:
        return operands[0].reg == arm.ARM_REG_LR
    if insn.id == arm.ARM_INS_MOV:
        return operands[0].reg == arm.ARM_REG_PC and operands[1].reg == arm.ARM_REG_LR
    if insn.id == arm.ARM_INS_POP or insn.alias_id == arm.ARM_INS_ALIAS_POP:
        return any(op.reg == arm.ARM_REG_PC for op in operands)
    if insn.id == arm.ARM_INS_LDR and len(operands) >= 2 and operands[0].reg == arm.ARM_REG_PC:
        return insn.writeback and operands[1].type == arm.ARM_OP_MEM and operands[1].mem.base == arm.ARM_REG_SP
    return False


def _valid_operands(insn) -> bool:
    """Check ARMv7-M operand constraints Capstone leaves to the caller."""
    kind, operands = insn.id, insn.operands
    if kind == arm.ARM_INS_BLX:
        return operands[0].type == arm.ARM_OP_REG and operands[0].reg != arm.ARM_REG_PC
    if kind == arm.ARM_INS_IT:
        condition, mask = divmod(insn.bytes[0], 16)
        return condition < 14 or condition == 14 and mask.bit_count() == 1
    if kind == arm.ARM_INS_CPS:
        mask = insn.bytes[0] & 7
        return 1 <= mask <= 3
    if kind in (arm.ARM_INS_MOV, arm.ARM_INS_ADD) and insn.size == 2:
        return not all(op.type == arm.ARM_OP_REG and op.reg == arm.ARM_REG_PC for op in operands[:2])
    if kind == arm.ARM_INS_MOVT or (
        insn.size == 4 and int.from_bytes(insn.bytes[:2], "little") & 0xFBF0 == 0xF240
    ):
        return operands[0].reg not in _SP_OR_PC
    if kind in _EXCLUSIVE_STORES:
        status, source, address = operands[:3]
        return status.reg not in _SP_OR_PC | {source.reg, address.mem.base} and source.reg not in _SP_OR_PC
    if kind == arm.ARM_INS_LDRD:
        left, right, address = operands[:3]
        return (
            left.reg != right.reg and not _SP_OR_PC.intersection((left.reg, right.reg))
            and (not insn.writeback or address.mem.base not in (left.reg, right.reg))
        )
    if kind in _MULTIPLE and insn.size == 4:
        # The PUSH/POP aliases omit SP from their operand list.
        base = insn.bytes[0] & 15
        registers = int.from_bytes(insn.bytes[2:], "little")
        return (
            base != 15 and registers.bit_count() >= 2 and not registers & (1 << 13)
            and (not insn.writeback or not registers & (1 << base))
            and registers & 0xC000 != 0xC000
        )
    if kind in (arm.ARM_INS_UBFX, arm.ARM_INS_SBFX):
        return operands[2].imm + operands[3].imm <= 32
    if kind in (arm.ARM_INS_BFI, arm.ARM_INS_BFC):
        # The encoded most-significant bit must be at or above the LSB.
        lsb = ((insn.bytes[3] >> 4) & 7) * 4 + (insn.bytes[2] >> 6)
        return lsb <= insn.bytes[2] & 31
    if kind in (arm.ARM_INS_MRS, arm.ARM_INS_MSR):
        return insn.bytes[2] in _SPECIAL_REGISTER_NUMBERS
    if kind in _TABLE_BRANCHES:
        return operands[0].mem.index not in _SP_OR_PC
    return kind not in (arm.ARM_INS_PLDW, arm.ARM_INS_SG)


class CortexM3ISA(ISA):
    name = "cortex_m3"
    pointer_size = 4
    track_interior_references = True

    def __init__(self) -> None:
        self._decoder = self._new_decoder()

    @staticmethod
    def _new_decoder() -> Cs:
        decoder = Cs(CS_ARCH_ARM, CS_MODE_THUMB | CS_MODE_MCLASS)
        decoder.detail = True
        return decoder

    def _decode(self, data: bytes, address: int):
        if len(data) >= 2:
            length = 4 if _thumb32_prefix(int.from_bytes(data[:2], "little")) else 2
            if len(data) >= length:
                # An IT decode mutates the handle. The uplifter applies IT context after decoding.
                word = int.from_bytes(data[:length], "little")
                decoder = self._new_decoder() if it_mask(word, length) else self._decoder
                insn = next(decoder.disasm(data[:length], address, 1), None)
                if (
                    insn is not None and not insn.illegal and insn.size == length and insn.id not in _COPROCESSOR
                    and not _NO_M3_GROUPS.intersection(insn.groups)
                ):
                    if insn.id == arm.ARM_INS_BLX and insn.operands[0].type != arm.ARM_OP_REG:
                        raise ValueError(f"Cortex-M3 cannot switch to ARM state at {address:#x}")
                    if _valid_operands(insn):
                        return insn
        raise ValueError(f"invalid or truncated ARMv7-M instruction at {address:#x}")

    def _read(self, binary: Binary, address: int):
        check_address(address)
        data = binary.read(address, 2)
        if _thumb32_prefix(int.from_bytes(data, "little")) and address <= 0xFFFFFFFC:
            data += binary.read(address + 2, 2)
        return self._decode(data, address)

    @staticmethod
    def _flow(insn) -> DecodedFlow:
        address = insn.address
        next_address = Address.absolute((address + insn.size) & 0xFFFFFFFF)
        word = int.from_bytes(insn.bytes, "little")
        branch = branch_encoding(word, insn.size)
        kind = InstructionType.ARITHMETIC
        if branch is not None and insn.id in _DIRECT_BRANCHES:
            target = Address.absolute((address + 4 + branch.displacement(word)) & 0xFFFFFFFF)
            if insn.id == arm.ARM_INS_BL:
                kind, flows = InstructionType.CALL, (target, next_address)
            else:
                kind = InstructionType.BRANCH
                flows = (target, next_address) if branch in (BC16, BC32, CB) else (target,)
        elif insn.id == arm.ARM_INS_BLX or insn.id in _EXCEPTIONS:
            kind, flows = InstructionType.CALL_INDIRECT, (Address.unknown_nonlocal(), next_address)
        elif _is_return(insn):
            kind, flows = InstructionType.RET, ()
        elif insn.group(arm.ARM_GRP_JUMP) or arm.ARM_REG_PC in insn.regs_access()[1]:
            kind, flows = InstructionType.BRANCH, (Address.unknown_local(),)
        else:
            flows = (next_address,)
            if _hint_number(insn) == 0:
                kind = InstructionType.NOP
            elif pc_data_offset(word, insn.size) is not None or arm.ARM_REG_PC in insn.regs_access()[0]:
                kind = InstructionType.PC_RELATIVE
        return DecodedFlow(address, insn.size, kind, flows)

    def decode_flows(self, binary: Binary, address: int) -> DecodedFlow:
        return self._flow(self._read(binary, address))

    def _instruction(self, insn) -> Instruction:
        flow = self._flow(insn)
        reads, writes = insn.regs_access()
        depends = {_state(insn, reg) for reg in reads}
        modifies = {_state(insn, reg) for reg in writes}
        operands = insn.operands
        if insn.id in (arm.ARM_INS_MOVT, arm.ARM_INS_SMLAL, arm.ARM_INS_UMLAL):
            count = 1 if insn.id == arm.ARM_INS_MOVT else 2
            depends.update(_state(insn, op.reg) for op in operands[:count])
        update_flags = insn.update_flags
        if insn.id == arm.ARM_INS_MSR:
            # Capstone reports a CPSR write for every MSR. Use SYSm below.
            update_flags = False
            modifies.discard(_FLAGS)
        elif insn.id in (arm.ARM_INS_ADC, arm.ARM_INS_SBC) and insn.size == 4:
            # The encoding's S bit determines whether ADC/SBC writes flags.
            update_flags = bool(insn.bytes[0] & 0x10)
            if not update_flags:
                modifies.discard(_FLAGS)
        if insn.id in _SATURATES:
            depends.add(_state(insn, operands[2].reg))
            update_flags = True  # SSAT and USAT can set the sticky Q bit.
        if update_flags:
            # Several forms only update some bits of xPSR.
            depends.add(_FLAGS)
            modifies.add(_FLAGS)
        if (
            insn.cc not in (arm.ARMCC_Invalid, arm.ARMCC_AL, arm.ARMCC_UNDEF) or insn.id in _FLAG_READERS
            or any(op.shift.type == arm.ARM_SFT_RRX for op in operands)
        ):
            depends.add(_FLAGS)
        mnemonic = insn.mnemonic
        if mnemonic.startswith(("ldr", "ldm", "pop")) or insn.id in _TABLE_BRANCHES:
            depends.add(_MEMORY)
        if mnemonic.startswith(("str", "stm", "push")):
            modifies.add(_MEMORY)
        if insn.id in (arm.ARM_INS_STRBT, arm.ARM_INS_STRHT):
            source = _state(insn, operands[0].reg)
            depends.add(source)
            modifies.discard(source)
        if insn.writeback and mnemonic.startswith(("ldm", "stm")):
            modifies.add(_state(insn, operands[0].reg))
        if mnemonic.startswith(("ldrex", "strex")) or insn.id == arm.ARM_INS_CLREX:
            if mnemonic.startswith("strex"):
                depends.add(_RESERVATION)
            modifies.add(_RESERVATION)
        if flow.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT):
            depends.update(_CALL_INPUTS | {_MEMORY, _PC})
            modifies.update(_CALLER_SAVED | {_FLAGS, _MEMORY, _RESERVATION})
        if flow.type in (InstructionType.BRANCH, InstructionType.RET, InstructionType.CALL, InstructionType.CALL_INDIRECT):
            modifies.add(_PC)
        if insn.id in _DIRECT_BRANCHES | _TABLE_BRANCHES or flow.type is InstructionType.PC_RELATIVE:
            depends.add(_PC)
        if insn.id in _EXCEPTIONS:
            depends.update(_REGISTERS.values())
            depends.update((_FLAGS, _MEMORY, _SYSTEM, _RESERVATION))
            modifies.update(depends)
        elif insn.id in (arm.ARM_INS_MRS, arm.ARM_INS_MSR):
            sysm = insn.bytes[2]
            state = _FLAGS if sysm < 8 else _SYSTEM
            depends.add(state)
            if insn.id == arm.ARM_INS_MSR:
                modifies.add(state)
                if sysm in (8, 9, 20):  # MSP, PSP, and CONTROL can change the active SP.
                    modifies.add(_SP)
            if sysm in (8, 9) or insn.id == arm.ARM_INS_MSR and sysm == 20:
                depends.add(_SP)
        elif insn.id == arm.ARM_INS_CPS or _hint_number(insn) in (2, 3, 4) or insn.group(arm.ARM_FEATURE_HASDB):
            depends.add(_SYSTEM)
            modifies.add(_SYSTEM)
            if insn.id in (arm.ARM_INS_DMB, arm.ARM_INS_DSB):
                depends.add(_MEMORY)
                modifies.add(_MEMORY)
        order = lambda state: (state.kind.value, state.name)
        return Instruction(
            bytes(insn.bytes), flow.type, flow.length, flow.address,
            modifies=sorted(modifies, key=order), depends_on=sorted(depends, key=order),
            flows_to=list(flow.flows_to),
        )

    def disassemble(self, binary: Binary, address: int) -> Instruction:
        return self._instruction(self._read(binary, address))

    def apply_decode_context(self, instructions: Sequence[Instruction]) -> None:
        remaining = 0
        for instruction in instructions:
            word = int.from_bytes(instruction.original_data, "little")
            mask = it_mask(word, instruction.length)
            if mask:
                if remaining:
                    raise ValueError(f"nested Thumb IT at {instruction.address:#x}")
                remaining = 5 - (mask & -mask).bit_length()
                continue
            if remaining:
                remaining -= 1
                instruction.context_dependent = True
                if _FLAGS not in instruction.depends_on:
                    instruction.depends_on.append(_FLAGS)
                branch = branch_encoding(word, instruction.length)
                if branch in (BC16, BC32, CB):
                    raise ValueError(f"explicit conditional branch inside a Thumb IT block at {instruction.address:#x}")
                if instruction.length == 2 and _FLAGS in instruction.modifies:
                    decoded = self._decode(instruction.original_data, instruction.address)
                    if decoded.update_flags and decoded.id not in _COMPARES:
                        # The narrow encodings with implicit S suppress it in IT.
                        instruction.modifies.remove(_FLAGS)
                if remaining and instruction.type in (
                    InstructionType.BRANCH, InstructionType.RET, InstructionType.CALL, InstructionType.CALL_INDIRECT,
                ):
                    raise ValueError(f"control transfer before the final instruction of a Thumb IT block at {instruction.address:#x}")
                if instruction.type in (InstructionType.BRANCH, InstructionType.RET):
                    continuation = Address.absolute(instruction.address + instruction.length)
                    instruction.flows_to.append(continuation)
        if remaining:
            raise ValueError("function ends inside a Thumb IT block")

    def fallthrough_target(self, instruction: Instruction) -> int | None:
        if instruction.type is InstructionType.BRANCH and len(instruction.flows_to) == 1:
            return None
        return super().fallthrough_target(instruction)

    def jump_displacement_range(self) -> JumpRange:
        return JUMP_RANGE

    def relocate_instruction(self, instruction: Instruction, new_base_address: int) -> Instruction:
        check_address(new_base_address)
        if new_base_address + instruction.length > (1 << 32):
            raise ValueError("Thumb instruction crosses the end of the address space")
        if new_base_address == instruction.address:
            return replace(instruction, flows_from=[])
        if instruction.context_dependent:
            raise ValueError("cannot relocate an instruction inside a Thumb IT block")
        raw = instruction.original_data
        word = int.from_bytes(raw, "little")
        branch = branch_encoding(word, instruction.length)
        if branch is not None:
            displacement = instruction.flows_to[0].value - (new_base_address + 4)
            raw = branch.encode(word, displacement)
        elif instruction.type is InstructionType.PC_RELATIVE:
            offset = pc_data_offset(word, instruction.length)
            if offset is None:
                raise ValueError("unsupported Thumb PC-relative instruction")
            old_pc = (instruction.address + 4) & ~3
            new_pc = (new_base_address + 4) & ~3
            raw = encode_pc_data(word, instruction.length, old_pc + offset - new_pc)
        elif (
            instruction.type in (InstructionType.CALL_INDIRECT, InstructionType.BRANCH)
            or _SYSTEM in instruction.modifies or _SYSTEM in instruction.depends_on or it_mask(word, instruction.length)
        ):
            raise ValueError("Thumb instruction requires its original address or execution context")
        return self._instruction(self._decode(raw, new_base_address))

    def set_instruction_target(self, instruction: Instruction, new_target_address: Address) -> Instruction:
        word = int.from_bytes(instruction.original_data, "little")
        branch = branch_encoding(word, instruction.length)
        if new_target_address.kind is not AddressKind.ABSOLUTE or branch is None or instruction.context_dependent:
            raise ValueError("expected an absolute target and a direct Thumb branch or call")
        check_address(new_target_address.value)
        raw = branch.encode(word, new_target_address.value - (instruction.address + 4))
        return self._instruction(self._decode(raw, instruction.address))

    def can_encode(self, instruction: Instruction, address: int) -> bool:
        try:
            self.required_length(instruction, address)
        except ValueError:
            return False
        return True

    def required_length(self, instruction: Instruction, address: int) -> int:
        return self.relocate_instruction(instruction, address).length

    def try_interpret_as_pointer(self, binary: Binary, offset: int) -> set[Address]:
        try:
            value = int.from_bytes(binary.read(offset, self.pointer_size), "little")
        except ValueError:
            return set()
        return {Address.absolute(value & ~1)}

    def iter_control_flow_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        for address, word, length in _scan_halfwords(binary, start, end):
            branch = branch_encoding(word, length)
            if branch is not None:
                target = (address + 4 + branch.displacement(word)) & 0xFFFFFFFF
                if target in targets:
                    yield address, target

    def iter_address_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        # Match the low and high immediates separately. They can be scheduled
        # apart, copied between registers, or materialized on different paths.
        halves = defaultdict(set)
        for target in targets:
            halves[target & 0xFFFE].add(target)
        lows = {}
        highs = {}
        for address, word, length in _scan_halfwords(binary, start, end):
            offset = pc_data_offset(word, length)
            if offset is not None:
                target = (((address + 4) & ~3) + offset) & 0xFFFFFFFE
                if target in targets:
                    yield address, target
            if length == 4 and not word & (1 << 31):
                opcode = word & 0xFBF0
                if opcode == 0xF240:
                    immediate = mov_immediate(word) & 0xFFFE
                    if immediate in halves:
                        lows[immediate] = address
                elif opcode == 0xF2C0:
                    highs[mov_immediate(word)] = address
        for low, source in lows.items():
            for target in halves[low]:
                high = target >> 16
                if high == 0 or high in highs:
                    yield highs.get(high, source), target
