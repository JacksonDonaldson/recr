"""Register liveness for RISC-V outline calls."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from ir import Address, AddressKind, Function, Instruction, InstructionType, StateSpace, StateSpaceKind
from isa.riscv.call_targets import indirect_targets, linked_branch
from isa.riscv.sleigher import _GPRS

# Bit n represents xn. Never borrow zero, sp, gp or tp.
LINKS = (5, 1, 6, 7, 28, 29, 30, 31, *range(10, 18), 8, 9, *range(18, 28))
_BITS = {_GPRS[n]: 1 << n for n in LINKS}
ALL = sum(_BITS.values())
T0 = _BITS["t0"]
_RA = _BITS["ra"]
# Each effect describes the registers read before a definite write, and
# those that can survive unchanged without a read.
Effect = tuple[int, int]
UNKNOWN: Effect = (ALL, 0)
LinkRow = tuple[int, int, bool, int, int]  # Reads, passes through, open exit, successors.
_CALLS = frozenset({
    InstructionType.CALL, InstructionType.CALL_INDIRECT,
    InstructionType.OUTLINE_RESULT_CALL,
})


def register_mask(states: list[StateSpace]) -> int:
    mask = 0
    for state in states:
        mask |= _BITS.get(state.name, 0)
    return mask


@dataclass
class CallLinks:
    """Facts about original calls in one outlining pass."""

    transfers: dict[int, Effect] = field(default_factory=dict)
    last_call: dict[int, int] = field(default_factory=dict)
    targets: dict[int, int] = field(default_factory=dict)  # Original instruction identity to callee entry.


def _successors(instruction: Instruction) -> list[Address]:
    # link_transfer accounts for the callee. Only the continuation is local.
    return instruction.flows_to[1:] if instruction.type in _CALLS else instruction.flows_to


def _call_target(instruction: Instruction, indirect: Mapping[int, int]) -> int | None:
    if len(instruction.flows_to) != 2:
        return None
    target, resume = instruction.flows_to
    if resume.kind is not AddressKind.ABSOLUTE or resume.value != instruction.address + instruction.length:
        return None
    if instruction.type is InstructionType.CALL and target.kind is AddressKind.ABSOLUTE:
        return target.value
    if instruction.type is InstructionType.CALL_INDIRECT:
        return indirect.get(id(instruction))
    return None


def link_transfer(
    instruction: Instruction, definite_write: Callable[[Instruction], bool],
    calls: CallLinks | None = None,
) -> Effect:
    """Transfer liveness backward through one instruction."""
    if instruction.context_dependent:
        return UNKNOWN
    reads = register_mask(instruction.depends_on)
    if instruction.type is InstructionType.OUTLINE_RESULT_CALL:
        return reads, ALL & ~(reads | register_mask(instruction.modifies))
    if instruction.type in _CALLS or linked_branch(instruction):
        # Only the explicit link write is guaranteed. JALR reads its base
        # before writing rd, including when both operands name the same GPR.
        word = int.from_bytes(instruction.original_data, "little")
        if instruction.length == 4 and word & 0x7F in (0x67, 0x6F):
            rd = (word >> 7) & 31
        elif instruction.length == 2 and (word >> 13 == 1 or word & 0xF07F == 0x9002):
            rd = 1  # C.JAL or C.JALR
        else:
            return UNKNOWN
        # A callee's RET uses ra. With an alternate link it can bypass the
        # continuation, including any overwrite that would kill a live value.
        target = calls.targets.get(id(instruction)) if calls and rd == 1 else None
        used, kept = calls.transfers.get(target, UNKNOWN) if calls and target is not None else UNKNOWN
        remaining = ALL & ~(reads | (1 << rd))
        return reads | (remaining & used), remaining & kept
    writes = register_mask(instruction.modifies) if definite_write(instruction) else 0
    return reads, ALL & ~(reads | writes)


def _return_copies(item: Instruction, copies: int, passes: int, xlen: int) -> int:
    """Keep only registers and stack slots proven to hold the original return PC."""
    if item.type in _CALLS:
        return copies & passes
    # Bits 32..95 represent the 64 doubleword slots addressable by
    # C.SDSP and C.LDSP at the current SP (RV64C, CSS and CI formats).
    word = int.from_bytes(item.original_data, "little")
    compressed = xlen == 64 and item.length == 2
    if compressed and word & 0xe003 == 0xe002:
        slot = (word >> 10) & 7 | (word >> 7 & 7) << 3
        saved = 1 << (32 + slot)
        return copies | saved if copies & (1 << (word >> 2 & 31)) else copies & ~saved
    if any(s.kind is StateSpaceKind.MEMORY or s.name == "sp" for s in item.modifies):
        copies &= ALL  # A different base or a possibly aliasing store invalidates the slots.
    writes = register_mask(item.modifies)
    if not writes:
        return copies
    if compressed and word & 0xe003 == 0x6002:
        source = 32 + ((word >> 5) & 3 | (word >> 10) & 4 | (word >> 2 & 7) << 3)
    elif item.length == 4 and word & 0xfff0707f == 0x13:  # ADDI rd,rs,0
        source = (word >> 15) & 31
    elif item.length == 2 and word & 0xf003 == 0x8002:  # C.MV
        source = (word >> 2) & 31
    else:
        return copies & ~writes
    return copies | writes if copies & (1 << source) else copies & ~writes


def _entry_transfer(
    function: Function, definite_write: Callable[[Instruction], bool], calls: CallLinks, xlen: int,
) -> Effect:
    """Track each incoming value until a read, overwrite or ordinary return."""
    instructions = {i.address: i for block in function.basic_blocks for i in block.instructions}
    pending = [(function.start_address, ALL, _RA)]
    seen: dict[int, tuple[int, int]] = {}
    used = kept = 0
    while pending:
        address, incoming, copies = pending.pop()
        previous, known = seen.get(address, (0, copies))
        copies &= known
        # Losing a return-address copy on a backedge invalidates the
        # earlier return proof even for values already seen at this PC.
        incoming = (incoming & ~previous if copies == known else incoming | previous) & ~used
        if not incoming:
            continue
        seen[address] = previous | incoming, copies
        item = instructions.get(address)
        if item is None:
            used |= incoming
            continue
        reads, passes = link_transfer(item, definite_write, calls)
        used |= incoming & reads
        incoming &= passes
        if not incoming:
            continue
        if item.type is InstructionType.RET:
            if copies & _RA and item.original_data in (b"\x67\x80\x00\x00", b"\x82\x80"):
                kept |= incoming
            else:
                used |= incoming
            continue
        targets = _successors(item)
        if not targets or any(target.kind is not AddressKind.ABSOLUTE for target in targets):
            used |= incoming
            continue
        copies = _return_copies(item, copies, passes, xlen)
        pending.extend((target.value, incoming, copies) for target in targets)
    return used, kept & ~used


def analyze_calls(
    functions: Sequence[Function], definite_write: Callable[[Instruction], bool], callers: Iterable[Function] | None,
    xlen: int,
) -> CallLinks:
    """Prove how eligible callees use each incoming register before returning."""
    calls = CallLinks()
    entries = {fn.start_address: fn for fn in functions}
    eligible = set(entries)
    if callers is not None:
        entries.update((fn.start_address, fn) for fn in callers)
    indirect = {id(item): target for item, target in indirect_targets(entries.values(), xlen, for_liveness=True)}
    parents: dict[int, set[int]] = defaultdict(set)
    for entry, fn in entries.items():
        for block in fn.basic_blocks:
            for item in block.instructions:
                if item.type not in _CALLS:
                    continue
                calls.last_call[entry] = item.address
                target = _call_target(item, indirect)
                if target is not None and target in entries:
                    calls.targets[id(item)] = target
                    parents[target].add(entry)

    # Start with every register live. Each improvement can unblock other
    # registers in a caller, even one with an existing partial proof.
    candidates = eligible.intersection(parents)
    pending = candidates.copy()
    while pending:
        entry = pending.pop()
        transfer = _entry_transfer(entries[entry], definite_write, calls, xlen)
        if transfer != calls.transfers.get(entry, UNKNOWN):
            calls.transfers[entry] = transfer
            pending.update(parents[entry] & candidates)
    return calls


def _open_exit(item: Instruction) -> bool:
    # An unresolved caller can observe any register on return.
    return item.type is InstructionType.RET or not item.flows_to


def summarize_link_graph(
    function: Function, definite_write: Callable[[Instruction], bool],
    calls: CallLinks | None = None,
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
        open_exit = _open_exit(terminator)
        for target in _successors(terminator):
            if target.kind is AddressKind.ABSOLUTE:
                successor = starts.get(target.value)
                if successor is not None:
                    successors.append(successor)
                    continue
                if first <= target.value <= last:
                    return None
            open_exit = True
        if len(successors) > 2:
            return None

        reads, passes = 0, ALL
        for index, instruction in enumerate(items):
            used, kept = link_transfer(instruction, definite_write, calls)
            reads |= passes & used
            passes &= kept
            if index + 1 < len(items):
                targets = _successors(instruction)
                if (len(targets) != 1 or targets[0].kind is not AddressKind.ABSOLUTE
                        or targets[0].value != items[index + 1].address):
                    return None
        successors.extend([-1] * (2 - len(successors)))
        rows.append((reads, passes, open_exit, *successors))
    return rows


def solve_link_graph(rows: Sequence[LinkRow], mask: int = ALL) -> list[int]:
    """Propagate live bits backward until every predecessor agrees."""
    exits = [mask if row[2] else 0 for row in rows]
    entries = [0] * len(rows)
    predecessors = [[] for _ in rows]
    for index, (_, _, _, left, right) in enumerate(rows):
        for successor in (left, right):
            if successor >= 0:
                predecessors[successor].append(index)
    work = list(range(len(rows)))
    while work:
        index = work.pop()
        reads, passes, *_ = rows[index]
        new = ((reads & mask) | (passes & exits[index])) & ~entries[index]
        if new:
            entries[index] |= new
            for pred in predecessors[index]:
                if new & ~exits[pred]:
                    exits[pred] |= new
                    work.append(pred)
    return exits


def live_block_exits(
    function: Function, definite_write: Callable[[Instruction], bool],
    calls: CallLinks | None = None,
) -> dict[int, int]:
    """Solve the full instruction graph when block summaries cannot represent it."""
    instructions = {i.address: i for block in function.basic_blocks for i in block.instructions}
    predecessors: dict[int, list[int]] = defaultdict(list)
    exits: dict[int, int] = {}
    for address, instruction in instructions.items():
        exits[address] = ALL if _open_exit(instruction) else 0
        for target in _successors(instruction):
            if target.kind is AddressKind.ABSOLUTE and target.value in instructions:
                predecessors[target.value].append(address)
            else:
                exits[address] = ALL

    transfers = {addr: link_transfer(i, definite_write, calls) for addr, i in instructions.items()}
    work = deque(instructions)
    while work:
        address = work.popleft()
        reads, passes = transfers[address]
        live = reads | (passes & exits[address])
        for predecessor in predecessors[address]:
            if live & ~exits[predecessor]:
                exits[predecessor] |= live
                work.append(predecessor)
    return {b.start_location.value: exits[b.instructions[-1].address] for b in function.basic_blocks}
