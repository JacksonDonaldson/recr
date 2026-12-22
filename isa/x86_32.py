"""Intel IA-32 protected-mode instruction decoding and rewriting."""

from __future__ import annotations

from bisect import bisect_left
from typing import TYPE_CHECKING, AbstractSet, Iterator

from binary.elf import ELF
from binary.raw import RawBinary
from ir import Address, Instruction, InstructionType, JumpRange
from isa.sleigher.sla import ResolvedOperand
from isa.sleigher.x86_sleigher import X86_32Sleigher
from isa.x86_64.isa import X86ISA, _NotAdjustable, _StackOp

if TYPE_CHECKING:
    from binary.binary import Binary
    from ir import Function


_CALL_NEXT = b"\xe8\x00\x00\x00\x00"


def _is_pc_pop(opcode: int) -> bool:
    """A full-width, unprefixed POP to a register other than ESP."""
    return 0x58 <= opcode <= 0x5F and opcode != 0x5C


class X86_32ISA(X86ISA):
    """IA-32 with 32-bit code and stack segments."""

    name = "x86"
    display_name = "x86-32"
    pointer_size = 4
    stack_register = "ESP"
    frame_register = "EBP"
    sleigher_type = X86_32Sleigher
    track_interior_references = True

    def __init__(self) -> None:
        super().__init__()
        self._raw_reference_cache: tuple[RawBinary, int, list[tuple[int, int]]] | None = None

    def jump_displacement_range(self) -> JumpRange:
        # rel32 can reach every 32-bit destination by wrapping EIP.
        maximum = (1 << 32) - 1
        return JumpRange(-maximum, maximum)

    def make_outline_skip(self, function: "Function", address: int, resume: int) -> Instruction | None:
        # Layout is linear across blocks. Even a call on another path can
        # observe its pushed EIP, so leave every later call in place.
        if not any(
            item.address >= resume and item.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT)
            for block in reversed(function.basic_blocks) for item in reversed(block.instructions)
        ):
            return None
        if not 0 <= address < address + 2 < resume < 1 << 32:
            raise ValueError("no room for an x86-32 outline jump")
        template = b"\xeb\x00" if resume - (address + 2) <= 127 else b"\xe9\x00\x00\x00\x00"
        jump = self._sleigher.parse(template, address)
        if jump is None:
            raise ValueError("cannot decode the x86-32 outline jump")
        return self.set_instruction_target(jump, Address.absolute(resume))

    def iter_address_references(
        self, binary: "Binary", start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        # The pointer scan already covers absolute imm32 and disp32. Recover
        # addresses formed by adding a displacement to a call's saved EIP.
        if not targets or start >= end:
            return
        if isinstance(binary, RawBinary):
            references = self._raw_address_references(binary)
            for index in range(bisect_left(references, (start, 0)), bisect_left(references, (end, 0))):
                address, target = references[index]
                if target in targets:
                    yield address, target
            return

        ranges = binary.executable_file_ranges() if isinstance(binary, ELF) else [(start, end)]
        for first, last in ranges:
            base, limit = max(first, start), min(last, end)
            if base < limit:
                data = binary.read(base, min(last, limit + 12) - base)
                yield from (
                    (address, target) for address, target in self._scan_pc_references(binary, data, base, limit)
                    if target in targets
                )

    def _raw_address_references(self, binary: RawBinary) -> list[tuple[int, int]]:
        revision = binary.image_revision()
        cached = self._raw_reference_cache
        if cached is not None and cached[0] is binary and cached[1] == revision:
            return cached[2]

        # Callers query one range at a time. Scan each contiguous executable
        # run once so a sequence can start in a preceding mapping.
        ranges: list[tuple[int, int]] = []
        for region in binary.regions:
            if not region.flags & 1:
                continue
            first = region.start_address
            if ranges and ranges[-1][1] == first:
                first, _ = ranges.pop()
            ranges.append((first, region.end_address))
        references = sorted(
            reference for start, end in ranges
            for reference in self._scan_pc_references(binary, binary.read(start, end - start), start, end)
        )
        self._raw_reference_cache = binary, revision, references
        return references

    def _scan_pc_references(
        self, binary: "Binary", data: bytes, base: int, limit: int,
    ) -> Iterator[tuple[int, int]]:
        offset = data.find(b"\xe8")
        while 0 <= offset < limit - base and offset + 5 < len(data):
            following = offset + 5
            rd = self._pc_register(data, following, base, binary)
            if rd is not None:
                register, operand = rd
                for address, target in self._pc_address_uses(data, operand, register, base, following):
                    if address < limit:
                        yield address, target
            offset = data.find(b"\xe8", offset + 1)

    @staticmethod
    def _pc_register(data: bytes, following: int, base: int, binary: "Binary") -> tuple[int, int] | None:
        displacement = int.from_bytes(data[following - 4:following], "little", signed=True)
        if displacement == 0:
            pop = data[following]
            if _is_pc_pop(pop):
                return pop - 0x58, following + 1
            return None

        thunk = (base + following + displacement) & 0xFFFFFFFF
        try:
            code = binary.read(thunk, 4)
        except ValueError:
            return None
        if len(code) == 4 and code[0] == 0x8B and code[1] & 0xC7 == 4 and code[2:] == b"\x24\xc3":
            register = code[1] >> 3
            if register != 4:
                return register, following
        return None

    @staticmethod
    def _pc_address_uses(
        data: bytes, offset: int, register: int, base: int, following: int,
    ) -> Iterator[tuple[int, int]]:
        # GCC's thunk is usually followed by ADD. LEA also appears with
        # inline call/pop sequences, and can consume a GOT base set by ADD.
        pc = base + following
        while offset + 1 < len(data):
            opcode, modrm = data[offset:offset + 2]
            if opcode == 0x05 and register == 0:
                size, immediate = 4, offset + 1
            elif opcode in (0x81, 0x83) and modrm == 0xC0 | register:
                size, immediate = (4 if opcode == 0x81 else 1), offset + 2
            elif opcode == 0x8D and modrm & 0xC7 in (0x40 | register, 0x80 | register):
                size, immediate = (1 if modrm < 0x80 else 4), offset + 2
            else:
                return
            end = immediate + size
            if end > len(data):
                return
            displacement = int.from_bytes(data[immediate:end], "little", signed=True)
            target = (pc + displacement) & 0xFFFFFFFF
            yield base + offset, target
            if opcode == 0x8D:
                return
            pc, offset = target, end

    def try_interpret_as_pointer(self, binary: "Binary", offset: int) -> set[Address]:
        if offset >= 0:
            try:
                data = binary.read(offset, self.pointer_size)
            except ValueError:
                return set()
            if len(data) == self.pointer_size:
                return {Address.absolute(int.from_bytes(data, "little"))}
        return set()

    def _base_register(self, operand: ResolvedOperand, data: bytes) -> str | None:
        base = super()._base_register(operand, data)
        if operand.operand.name.lower().startswith("addr16"):
            # A 16-bit effective address can wrap and can use BP as an
            # untracked part of a base/index pair.
            raise _NotAdjustable("16-bit effective address")
        stack_base = base in (self.stack_register, self.frame_register)
        if operand.resolved is not None:
            for child in operand.resolved.operands:
                name = child.operand.name.lower()
                if name != "index" and not name.endswith("_vsib"):
                    continue
                # A scalar SIB index of 5 is EBP, even without a stack base.
                if stack_base or (name == "index" and ((data[child.offset] >> 3) & 7) == 5):
                    raise _NotAdjustable("indexed stack address")
        if stack_base:
            for prefix in data:
                if prefix not in self._LEGACY_PREFIXES:
                    break
                if prefix in (0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65):
                    raise _NotAdjustable("stack address with a segment override")
        return base

    def _decode_stack_operation(self, instruction: Instruction, modifies_rsp: bool) -> tuple[_StackOp, int]:
        data = instruction.original_data
        info = self._opcode_info(data)
        if info is not None:
            _, _, _, _, index, opcode = info
            # A segment PUSH may only write two of the four bytes.
            if opcode in (0x06, 0x0E, 0x16, 0x1E, 0x07, 0x17, 0x1F) or (
                opcode == 0x0F and data[index + 1:index + 2] in (b"\xa0", b"\xa1", b"\xa8", b"\xa9")
            ):
                return _StackOp.UNKNOWN, 0
        return super()._decode_stack_operation(instruction, modifies_rsp)

    def _is_near_return(self, instruction: Instruction) -> bool:
        info = self._opcode_info(instruction.original_data)
        return info is not None and not info[3] and super()._is_near_return(instruction)

    def _stack_operation(self, instruction: Instruction) -> tuple[_StackOp, int]:
        if instruction.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT):
            if instruction.original_data == _CALL_NEXT:
                # _block_entry_states requires the matching POP. There is
                # no callee to restore ESP before that instruction executes.
                return _StackOp.PUSH, -self.pointer_size
            info = self._opcode_info(instruction.original_data)
            if (
                info is None or info[3] or self._mnemonic(instruction) == "CALLF"
                or self._is_fallthrough(instruction)
            ):
                # Far and 16-bit calls have different return slots. Other
                # calls to the next instruction have no proven stack effect.
                return _StackOp.UNKNOWN, 0
        return super()._stack_operation(instruction)

    def _has_stack_alias(self, instruction: Instruction) -> bool:
        registers = {
            state.name for state in instruction.depends_on
            if state.name in (self.stack_register, self.frame_register)
        }
        if not registers:
            return False
        if self._creates_stack_alias(instruction):
            return True
        if not self._writes_memory(instruction):
            return False
        try:
            resolved = self._resolve(instruction)
        except _NotAdjustable:
            return True
        return any(self._uses_register_as_value(resolved, instruction.original_data, name) for name in registers)

    def _accesses_below_rsp(
        self, instruction: Instruction, rsp_delta: int, rbp_delta: int | None,
    ) -> bool:
        return self._has_stack_alias(instruction) or super()._accesses_below_rsp(instruction, rsp_delta, rbp_delta)

    def _needs_outline_stack_walk(self, function: "Function") -> bool:
        # A later ESP adjustment can expose the call slot at or above ESP.
        return True

    def _block_entry_states(self, function: "Function") -> dict[int, set[tuple[int, int | None]]] | None:
        # An escaped stack address can be used in a later block. Tracking
        # only ESP and EBP cannot prove that such an access misses the slot.
        if any(self._has_stack_alias(inst) for block in function.basic_blocks for inst in block.instructions):
            return None
        # An inserted CALL or a reordered instruction must not become the
        # successor of MOV SS, even when the successor starts another block.
        for block in function.basic_blocks:
            items = block.instructions
            for index, item in enumerate(items):
                if self._loads_ss(item):
                    return None
                if item.original_data == _CALL_NEXT and (
                    index + 1 == len(items) or not _is_pc_pop(items[index + 1].original_data[0])
                ):
                    return None
        return super()._block_entry_states(function)

    def can_reorder_across(self, instruction: Instruction) -> bool:
        return not self._position_sensitive(instruction)

    def is_outlinable(self, instruction: Instruction) -> bool:
        return not self._position_sensitive(instruction) and super().is_outlinable(instruction)

    def _loads_ss(self, instruction: Instruction) -> bool:
        data = instruction.original_data
        opcode = self._opcode_info(data)
        if opcode is None:
            return False
        offset, byte = opcode[-2:]
        return byte == 0x8E and offset + 1 < len(data) and (data[offset + 1] & 0x38) == 0x10

    def _position_sensitive(self, instruction: Instruction) -> bool:
        if instruction.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT):
            # A call/pop sequence or a PC thunk consumes the pushed EIP.
            return True
        data = instruction.original_data
        if data == b"\xf3\x0f\x1e\xfb" or self._loads_ss(instruction):
            return True
        opcode = self._opcode_info(data)
        if instruction.type is InstructionType.BRANCH and self._mnemonic(instruction) == "XBEGIN":
            return True
        # x87 saves the address of the last x87 instruction in its environment.
        return opcode is not None and (
            0xD8 <= opcode[-1] <= 0xDF
            or any(state.name == "FPUInstructionPointer" for state in instruction.modifies)
            and instruction.type is InstructionType.ARITHMETIC
        )

    def _can_move_to(self, instruction: Instruction, address: int) -> bool:
        if not 0 <= address < address + instruction.length <= 1 << 32:
            return False
        if address != instruction.address and self._position_sensitive(instruction):
            return False
        try:
            return self._resolve(instruction).length == instruction.length
        except _NotAdjustable:
            return False

    def can_encode(self, instruction: Instruction, address: int) -> bool:
        return self._can_move_to(instruction, address) and super().can_encode(instruction, address)

    def required_length(self, instruction: Instruction, address: int) -> int:
        if not self._can_move_to(instruction, address):
            raise ValueError(f"cannot move x86-32 instruction from {instruction.address:#x} to {address:#x}")
        return super().required_length(instruction, address)

    def relocate_instruction(self, instruction: Instruction, new_base_address: int) -> Instruction:
        self.required_length(instruction, new_base_address)
        return super().relocate_instruction(instruction, new_base_address)
