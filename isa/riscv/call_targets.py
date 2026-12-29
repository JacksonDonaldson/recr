"""Prove constant RISC-V call targets in the original instruction graph."""

from __future__ import annotations

from collections import deque
from collections.abc import Collection, Iterator, Set
from itertools import chain

from binary.binary import Binary
from ir import AddressKind, Function, Instruction, InstructionType
from isa.riscv.encoding import UPPER
from isa.riscv.references import address_operation, arithmetic_value
from isa.riscv.sleigher import _GPRS

_LIVENESS_ARITHMETIC = frozenset({"add", "addw", "sub", "subw", "shift", "shiftw", "and", "or", "xor"})
_REFERENCE_ARITHMETIC = _LIVENESS_ARITHMETIC | {"srli", "srliw", "shadd", "shadd_uw"}


def adjacent_jump_target(binary: Binary, pc: int, length: int, xlen: int) -> int | None:
    """Resolve a decoded JALR immediately following a decoded AUIPC or LUI."""
    upper = int.from_bytes(binary.read(pc - 4, 4), "little")
    opcode, rd = upper & 0x7f, (upper >> 7) & 31
    if opcode not in (0x17, 0x37) or not rd:
        return None
    word = int.from_bytes(binary.read(pc, length), "little")
    operation = address_operation(word, length, xlen)
    if operation is None or operation[0] != "jump" or operation[2] != rd:
        return None
    base = (pc - 4 if opcode == 0x17 else 0) + UPPER.decode(upper)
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
        operation = address_operation(int.from_bytes(item.original_data, "little"), item.length, xlen)
        if operation is None or operation[0] != "jump":
            continue
        _, _, rs1, _, immediate = operation
        base = before.get(item.address, {}).get(_GPRS[rs1]) if rs1 else 0
        if base is not None:
            yield item, (base + immediate) & ((1 << xlen) - 2)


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

    # Do not extend return assumptions to calls resolved by shifts or Zba
    # without proving that the callee preserves ra.
    for fn, _ in candidates:
        yield from _function_targets(fn, entries, xlen, _LIVENESS_ARITHMETIC)
