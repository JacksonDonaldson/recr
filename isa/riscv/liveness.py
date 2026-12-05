"""Backward liveness for the RISC-V outliner's alternate link register."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Sequence

from ir import AddressKind, Function, Instruction, InstructionType

_LINK = 5
# These transfer values are also used by the CUDA block solver.
KEEP, LIVE, DEAD = range(3)
LinkRow = tuple[int, int, int, int]  # Transfer, open exit, and two local successors.
_CALLS = frozenset({
    InstructionType.CALL, InstructionType.CALL_INDIRECT,
    InstructionType.OUTLINE_RESULT_CALL,
})


def link_transfer(instruction: Instruction, definite_write: Callable[[Instruction], bool]) -> int:
    """Describe how the instruction transfers the link's live-after bit."""
    for state in instruction.depends_on:
        if state.name == "t0":
            return LIVE
    if instruction.type is InstructionType.OUTLINE_RESULT_CALL:
        return DEAD
    if instruction.type in _CALLS:
        # The callee can inspect the link even if the ABI lets it clobber it.
        # JAL and JALR with rd=x5 replace it before entering the callee.
        word = int.from_bytes(instruction.original_data, "little")
        writes_link = instruction.length == 4 and word & 0x7F in (0x67, 0x6F) and (word >> 7) & 31 == _LINK
        return DEAD if writes_link else LIVE
    return DEAD if definite_write(instruction) else KEEP


def link_live_before(
    instruction: Instruction, live_after: bool, definite_write: Callable[[Instruction], bool],
) -> bool:
    transfer = link_transfer(instruction, definite_write)
    return transfer == LIVE or (transfer == KEEP and live_after)


def summarize_link_graph(
    function: Function, definite_write: Callable[[Instruction], bool],
) -> list[LinkRow] | None:
    """Collapse linear instruction chains, deferring graphs with interior edges."""
    blocks = function.basic_blocks
    if not blocks or any(not block.instructions for block in blocks):
        return None
    starts = {block.instructions[0].address: index for index, block in enumerate(blocks)}
    first = min(starts)
    last = max(block.instructions[-1].address for block in blocks)
    rows = []
    for block in blocks:
        items = block.instructions
        terminator = items[-1]
        successors = []
        open_exit = not terminator.flows_to and terminator.type is not InstructionType.RET
        for target in terminator.flows_to:
            if target.kind is AddressKind.ABSOLUTE:
                successor = starts.get(target.value)
                if successor is not None:
                    successors.append(successor)
                    continue
                if first <= target.value <= last:
                    # The instruction graph can handle targets inside a block.
                    return None
            if terminator.type not in _CALLS:
                open_exit = True
        if len(successors) > 2:
            return None

        transfer = KEEP
        for index, instruction in enumerate(items):
            transfer = link_transfer(instruction, definite_write)
            if transfer != KEEP:
                break
            if index + 1 < len(items):
                targets = instruction.flows_to
                if (len(targets) != 1 or targets[0].kind is not AddressKind.ABSOLUTE
                        or targets[0].value != items[index + 1].address):
                    return None
        successors.extend([-1] * (2 - len(successors)))
        rows.append((transfer, int(open_exit), *successors))
    return rows


def solve_link_graph(rows: Sequence[LinkRow]) -> list[bool]:
    """Solve the block summaries with a reverse worklist on the CPU."""
    live_entries = [False] * len(rows)
    predecessors = [[] for _ in rows]
    work = deque()
    for index, (transfer, open_exit, left, right) in enumerate(rows):
        if transfer == LIVE or (transfer == KEEP and open_exit):
            live_entries[index] = True
            work.append(index)
        elif transfer == KEEP:
            for successor in (left, right):
                if successor >= 0:
                    predecessors[successor].append(index)
    while work:
        for index in predecessors[work.popleft()]:
            if not live_entries[index]:
                live_entries[index] = True
                work.append(index)
    return [
        bool(open_exit or (left >= 0 and live_entries[left]) or (right >= 0 and live_entries[right]))
        for _, open_exit, left, right in rows
    ]


def live_block_exits(
    function: Function, definite_write: Callable[[Instruction], bool],
) -> set[int]:
    """Return the block addresses with a live link value at exit."""
    instructions = {
        instr.address: instr
        for block in function.basic_blocks
        for instr in block.instructions
    }
    predecessors: dict[int, list[int]] = defaultdict(list)
    successors: dict[int, list[int]] = defaultdict(list)
    open_exits: set[int] = set()
    for address, instruction in instructions.items():
        for target in instruction.flows_to:
            if target.kind is AddressKind.ABSOLUTE and target.value in instructions:
                successors[address].append(target.value)
                predecessors[target.value].append(address)
            elif instruction.type not in _CALLS:
                open_exits.add(address)
        # A normal ABI return leaves no live caller-saved registers. An
        # unclassified terminal instruction has no such guarantee.
        if not instruction.flows_to and instruction.type is not InstructionType.RET:
            open_exits.add(address)

    live_at_entry = {
        address for address, instruction in instructions.items()
        if link_live_before(instruction, address in open_exits, definite_write)
    }
    work = deque(live_at_entry)
    while work:
        address = work.popleft()
        for predecessor in predecessors[address]:
            if predecessor in live_at_entry:
                continue
            if link_live_before(instructions[predecessor], True, definite_write):
                live_at_entry.add(predecessor)
                work.append(predecessor)

    live_exits = set()
    for block in function.basic_blocks:
        last = block.instructions[-1].address
        if last in open_exits or any(target in live_at_entry for target in successors[last]):
            live_exits.add(block.start_location.value)
    return live_exits
