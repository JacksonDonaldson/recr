"""Prove constant RISC-V call targets in the original instruction graph."""

from __future__ import annotations

from collections import deque
from collections.abc import Collection, Iterator, Set
from itertools import chain

from binary.binary import Binary
from ir import AddressKind, Function, Instruction, InstructionType
from isa.riscv.encoding import UPPER, sign_extend
from isa.riscv.references import address_operation, arithmetic_value
from isa.riscv.sleigher import _GPRS

_LIVENESS_ARITHMETIC = frozenset({"add", "addw", "sub", "subw", "shift", "shiftw", "and", "or", "xor"})
_REFERENCE_ARITHMETIC = _LIVENESS_ARITHMETIC | {"srli", "srliw", "shadd", "shadd_uw"}


def jump_writes_link(word: int) -> bool:
    """A decoded JAL or JALR writes the next PC to every rd except x0."""
    return word & 0x7f in (0x67, 0x6f) and bool(word & 0xf80)


def linked_branch(item: Instruction) -> bool:
    """A link outside the conventional ra/t0 pair has no explicit IR continuation."""
    return item.type is InstructionType.BRANCH and jump_writes_link(int.from_bytes(item.original_data, "little"))


def adjacent_jump_target(binary: Binary, pc: int, length: int, xlen: int, upper_length: int = 4) -> int | None:
    """Resolve JALR, JR or their compressed forms following AUIPC, LUI or C.LUI."""
    upper_pc = (pc - upper_length) & ((1 << xlen) - 1)
    upper = int.from_bytes(binary.read(upper_pc, upper_length), "little")
    rd = (upper >> 7) & 31
    if not rd:
        return None
    if upper_length == 2:
        # rd=sp encodes C.ADDI16SP and a zero C.LUI immediate is reserved.
        if upper & 0xe003 != 0x6001 or rd == 2 or not upper & 0x107c:
            return None
        base = sign_extend((upper >> 7) & 32 | (upper >> 2) & 31, 6) << 12
    else:
        opcode = upper & 0x7f
        if opcode not in (0x17, 0x37):
            return None
        base = (upper_pc if opcode == 0x17 else 0) + UPPER.decode(upper)
    word = int.from_bytes(binary.read(pc, length), "little")
    operation = address_operation(word, length, xlen)
    if operation is None or operation[0] != "jump" or operation[2] != rd:
        return None
    return (base + operation[4]) & ((1 << xlen) - 2)


def _after(item: Instruction, before: dict[str, int], xlen: int, arithmetic: Set[str]) -> dict[str, int]:
    """Keep only definite constants. A call can invalidate even an ABI-preserved input."""
    if item.context_dependent or item.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT):
        return {}
    if not item.modifies:
        return before
    after = before.copy()
    for state in item.modifies:
        after.pop(state.name, None)
    if item.type not in (InstructionType.ARITHMETIC, InstructionType.PC_RELATIVE):
        return after
    operation = address_operation(int.from_bytes(item.original_data, "little"), item.length, xlen)
    if operation is None:
        return after
    name, rd, rs1, rs2, immediate = operation
    mask = (1 << xlen) - 1
    if name == "pc":
        after[_GPRS[rd]] = (item.address + immediate) & mask
    elif name in arithmetic:
        left = before.get(_GPRS[rs1]) if rs1 else 0
        right = before.get(_GPRS[rs2]) if rs2 else 0
        if left is not None and right is not None:
            after[_GPRS[rd]] = arithmetic_value(name, left, right, immediate, mask)
    return after


def _register_target(item: Instruction, values: dict[str, int], xlen: int) -> int | None:
    operation = address_operation(int.from_bytes(item.original_data, "little"), item.length, xlen)
    if operation is None or operation[0] != "jump":
        return None
    _, _, rs1, _, immediate = operation
    base = values.get(_GPRS[rs1]) if rs1 else 0
    return None if base is None else (base + immediate) & ((1 << xlen) - 2)


def has_local_jump(lists: tuple[list[Instruction], ...], xlen: int) -> bool:
    """A register transfer can reach an interior PC that has no retargetable edge."""
    items = tuple(block for block in lists if block)
    if not items:
        return False
    first, last = items[0][0].address, items[-1][-1]
    end = last.address + last.length
    values: dict[str, int] = {}
    # Follow the fallthrough path even at a join. A second predecessor
    # with an unknown base cannot invalidate a possible destination.
    for item in chain.from_iterable(items):
        if item.type in (InstructionType.RET, InstructionType.CALL_INDIRECT):
            target = _register_target(item, values, xlen)
            if target is not None and first < target < end:
                return True
        if item.type is InstructionType.RET or (
            item.type is InstructionType.BRANCH and not any(
                dest.kind is AddressKind.ABSOLUTE and dest.value == item.address + item.length
                for dest in item.flows_to
            )
        ):
            values = {}
        else:
            values = _after(item, values, xlen, _REFERENCE_ARITHMETIC)
    return False


def _inputs(
    function: Function, items: dict[int, Instruction], entries: Set[int], xlen: int, arithmetic: Set[str],
) -> dict[int, dict[str, int]]:
    # An alternate entry can bypass a definition anywhere in the sequence.
    # An unresolved local branch can enter at any instruction.
    if function.has_unk_local_reference():
        return {}
    before: dict[int, dict[str, int]] = {
        pc: {} for pc, item in items.items()
        if pc in entries or not item.flows_from
    }
    pending = deque(before)
    while pending:
        pc = pending.popleft()
        item = items[pc]
        values = _after(item, before[pc], xlen, arithmetic)
        for dest in item.flows_to:
            if dest.kind is not AddressKind.ABSOLUTE or dest.value not in items:
                continue
            target = dest.value
            if target not in before:
                before[target] = values
            else:
                old = before[target]
                common = {reg: val for reg, val in old.items() if values.get(reg) == val}
                if len(common) == len(old):
                    continue
                before[target] = common
            pending.append(target)

    return before


def _function_targets(
    fn: Function, entries: Set[int], xlen: int, arithmetic: Set[str],
) -> Iterator[tuple[Instruction, int]]:
    items = {i.address: i for b in fn.basic_blocks for i in b.instructions}
    calls = [i for i in items.values() if i.type is InstructionType.CALL_INDIRECT and not i.context_dependent]
    if not calls:
        return
    # Read the base before the link write, once all predecessors
    # (including loop backedges) have contributed to the result.
    before = _inputs(fn, items, entries, xlen, arithmetic)
    for item in calls:
        target = _register_target(item, before.get(item.address, {}), xlen)
        if target is not None:
            yield item, target


def indirect_targets(
    functions: Collection[Function], xlen: int, *, for_liveness: bool = False,
) -> Iterator[tuple[Instruction, int]]:
    """Find possible callees for removal or require a unique target for outlining."""
    entries = {fn.start_address for fn in functions}
    # An alternate entry can bypass a definition without invalidating the
    # reference from the normal entry. Keep that reference for removal.
    candidates = []
    for fn in functions:
        sites = list(_function_targets(fn, entries, xlen, _REFERENCE_ARITHMETIC))
        if not for_liveness:
            yield from sites
        elif sites:
            candidates.append((fn, sites))
    if not for_liveness:
        return

    # Every possible entry constrains a proof, even when we cannot use
    # the call itself to establish register liveness.
    entries.update(target for _, sites in candidates for _, target in sites)
    for fn in functions:
        for ref in chain(fn.incoming_references, fn.outgoing_references):
            if ref.to.kind is AddressKind.ABSOLUTE:
                entries.add(ref.to.value)
        # The callee can clobber the base register before returning to a
        # site also reached through a direct edge with a known base.
        for block in fn.basic_blocks:
            if block.instructions and linked_branch(item := block.instructions[-1]):
                entries.add((item.address + item.length) & ((1 << xlen) - 1))

    # Do not extend return assumptions to calls resolved by shifts or Zba
    # without proving that the callee preserves ra.
    for fn, _ in candidates:
        yield from _function_targets(fn, entries, xlen, _LIVENESS_ARITHMETIC)
