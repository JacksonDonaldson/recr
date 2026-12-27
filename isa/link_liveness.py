"""Check link liveness and preserve fixed call sites during outlining."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from enum import Enum, auto

from ir import Address, AddressKind, BasicBlock, Function, Instruction, InstructionType
from isa.isa import ISA


class TailOperation(Enum):
    STACK_ACCESS = auto()
    FRAME_RESTORE = auto()


class LinkRegisterISA(ISA):
    """Share faulting stack accesses only by branching to an identical suffix."""

    @abstractmethod
    def is_call_outlinable(self, instruction: Instruction) -> bool: ...

    @abstractmethod
    def _tail_operation(self, instruction: Instruction) -> TailOperation | None: ...

    @abstractmethod
    def _valid_outline_context(self, function: Function, by_address: dict[int, Instruction]) -> bool: ...

    @abstractmethod
    def _link_is_dead(self, instruction: Instruction) -> bool | None: ...

    def is_outlinable(self, instruction: Instruction) -> bool:
        return self.is_call_outlinable(instruction) or (
            not instruction.context_dependent
            and instruction.flows_to == [Address.absolute(instruction.address + instruction.length)]
            and self._tail_operation(instruction) is not None
        )

    def can_reorder_across(self, instruction: Instruction) -> bool:
        return self.is_call_outlinable(instruction)

    def contiguous_outline_ends(self, block: BasicBlock) -> set[int]:
        """Return eligible last instruction addresses among indexed call windows."""
        function = block.containing_function
        if function is None:
            return set()
        by_address = {i.address: i for bb in function.basic_blocks for i in bb.instructions}
        if not self._valid_outline_context(function, by_address):
            return set()

        # All indexed instructions passed is_call_outlinable. Contiguous
        # windows preserve the original suffix, including its successor edges.
        items = block.instructions
        dead = link_dead_after_window(items, len(items), by_address, self._link_is_dead)
        ends = set()
        for item in reversed(items):
            if dead:
                ends.add(item.address)
            verdict = self._link_is_dead(item)
            if verdict is not None:
                dead = verdict
        return ends

    def can_outline_region(
        self, function: Function, block: BasicBlock, instructions: list[Instruction],
        window_start: int, window_length: int,
    ) -> bool:
        end = window_start + window_length
        if not 0 <= window_start < end <= len(instructions) or not all(
            self.is_call_outlinable(item) for item in instructions[window_start:end]
        ):
            return False
        by_address = {i.address: i for bb in function.basic_blocks for i in bb.instructions}
        return self._valid_outline_context(function, by_address) and link_dead_after_window(
            instructions, end, by_address, self._link_is_dead,
        )

    def outline_tail(self, block: BasicBlock) -> tuple[int, int] | None:
        function, items = block.containing_function, block.instructions
        if (function is None or len(function.basic_blocks) != 1 or not items
                or items[-1].type is not InstructionType.RET
                or items[-1].original_data != self.make_return_instruction().original_data):
            return None
        # The branch preserves LR. Execute the suffix in its original
        # order and include an access beyond the frame restore itself.
        latest = None
        start = len(items) - 1
        while start and self.is_outlinable(items[start - 1]):
            start -= 1
            if latest is None and self._tail_operation(items[start]) is TailOperation.STACK_ACCESS:
                latest = start
        if latest is None or not self._valid_outline_context(function, {i.address: i for i in items}):
            return None
        return start, latest


def arm_needs_outline_skip(function: Function, resume: int) -> bool:
    """Keep later ADRs and recursive BLs at their original PCs across blocks."""
    for block in reversed(function.basic_blocks):
        for item in reversed(block.instructions):
            if item.address < resume:
                return False
            if item.type is InstructionType.PC_RELATIVE:
                return True
            if item.type is InstructionType.CALL and item.flows_to[0].value == function.start_address:
                return True
    return False


def link_dead_after_window(
    instructions: Sequence[Instruction], window_end: int, by_address: Mapping[int, Instruction],
    link_is_dead: Callable[[Instruction], bool | None],
) -> bool:
    # Keep the reordered suffix intact. Edges leaving it enter the original CFG.
    for instruction in instructions[window_end:]:
        verdict = link_is_dead(instruction)
        if verdict is not None:
            return verdict

    pending = list(instructions[-1].flows_to)
    if not pending:
        return False
    seen: set[int] = set()
    while pending:
        target = pending.pop()
        if target.kind is not AddressKind.ABSOLUTE or target.value not in by_address:
            return False
        if target.value in seen:
            continue
        seen.add(target.value)
        instruction = by_address[target.value]
        verdict = link_is_dead(instruction)
        if verdict is False:
            return False
        if verdict is None:
            if not instruction.flows_to:
                return False
            pending.extend(instruction.flows_to)
    return True
