"""Check whether a link value is dead after a window in a reordered block."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from ir import AddressKind, Instruction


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
