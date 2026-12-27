"""Prove constant RISC-V call targets in the original instruction graph."""

from __future__ import annotations

from bisect import bisect_right
from collections import deque
from collections.abc import Collection, Iterator, Set
from itertools import chain

from ir import AddressKind, Function, Instruction, InstructionType
from isa.riscv.references import address_operation, arithmetic_value
from isa.riscv.sleigher import _GPRS

_ARITHMETIC = frozenset({"add", "addw", "sub", "subw", "shift", "shiftw", "and", "or", "xor"})


def _after(item: Instruction, before: dict[str, int], xlen: int) -> dict[str, int]:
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
    elif name in _ARITHMETIC:
        left = before.get(_GPRS[rs1]) if rs1 else 0
        right = before.get(_GPRS[rs2]) if rs2 else 0
        if left is not None and right is not None:
            after[_GPRS[rd]] = arithmetic_value(name, left, right, immediate, mask)
    return after


def _inputs(
    function: Function, items: dict[int, Instruction], entries: Set[int], xlen: int,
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
        values = _after(item, before[pc], xlen)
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


def _function_targets(fn: Function, entries: Set[int], xlen: int) -> Iterator[tuple[Instruction, int]]:
    items = {i.address: i for b in fn.basic_blocks for i in b.instructions}
    calls = [i for i in items.values() if i.type is InstructionType.CALL_INDIRECT and not i.context_dependent]
    if not calls:
        return
    # Read the base before the link write, once all predecessors
    # (including loop backedges) have contributed to the result.
    before = _inputs(fn, items, entries, xlen)
    for item in calls:
        operation = address_operation(int.from_bytes(item.original_data, "little"), item.length, xlen)
        if operation is None or operation[0] != "jump":
            continue
        _, _, rs1, _, immediate = operation
        base = before.get(item.address, {}).get(_GPRS[rs1]) if rs1 else 0
        if base is not None:
            yield item, (base + immediate) & ((1 << xlen) - 2)


def indirect_targets(functions: Collection[Function], xlen: int) -> Iterator[tuple[Instruction, int]]:
    """Yield JALR and C.JALR destinations proven on every path to each call."""
    entries = {fn.start_address for fn in functions}
    for fn in functions:
        for ref in chain(fn.incoming_references, fn.outgoing_references):
            if ref.to.kind is AddressKind.ABSOLUTE:
                entries.add(ref.to.value)

    proofs = [(fn, list(_function_targets(fn, entries, xlen))) for fn in functions]
    # A proven call can itself enter another address calculation halfway
    # through. Adding entry points only removes constants, so one recheck
    # covers all such bypasses, independent of function order.
    extra = sorted({target for _, sites in proofs for _, target in sites} - entries)
    entries.update(extra)
    for fn, sites in proofs:
        if not sites:
            continue
        index = bisect_right(extra, fn.start_address)
        if index < len(extra) and extra[index] < fn.start_address + fn.length:
            yield from _function_targets(fn, entries, xlen)
        else:
            yield from sites
