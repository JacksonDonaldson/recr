"""Find profitable terminal sequences shared by non-linking branches."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace

from ir import Address, AddressKind, BasicBlock, Function, Instruction, InstructionType
from isa.isa import ISA


@dataclass(frozen=True)
class Tail:
    """A retained site has no incoming transfer of its own."""

    exit: Instruction
    retained: int | None
    branches: tuple[Instruction | None, ...]


@dataclass(slots=True)
class _TailGroup:
    """Sites sharing the last count instructions, including the original exit."""

    sites: list[tuple[BasicBlock, int]]
    count: int
    size: int
    children: list[_TailGroup] = field(default_factory=list)
    savings: int = 0
    retained: int | None = None
    branches: tuple[Instruction | None, ...] = ()


def _best_tail_groups(root: _TailGroup, isa: ISA) -> Iterator[_TailGroup]:
    """Choose disjoint endings by scoring a compressed reverse trie bottom up."""
    groups = [root]
    for group in groups:
        # Only the longest ending for an unchanged set of sites can win.
        while True:
            partitions: dict[bytes, list[tuple[BasicBlock, int]]] = {}
            for site in group.sites:
                block, first = site
                index = len(block.instructions) - group.count - 1
                if index >= first:
                    encoding = block.instructions[index].original_data
                    partitions.setdefault(encoding, []).append(site)
            if len(partitions) != 1:
                break
            (encoding, sites), = partitions.items()
            if len(sites) != len(group.sites):
                break
            group.count += 1
            group.size += len(encoding)

        for encoding, sites in partitions.items():
            if len(sites) >= 2:
                group.children.append(_TailGroup(sites, group.count + 1, group.size + len(encoding)))
        groups.extend(group.children)

    for group in reversed(groups):
        savings = _score(group, isa)
        group.savings = sum(child.savings for child in group.children)
        # Keep the original, wider group on ties.
        if savings >= group.savings:
            group.savings = savings
            group.children.clear()
        if not group.savings and len(group.sites) > 2:
            # A short jump can pay for a small ending even when the wide
            # form breaks even. A distant site must not veto nearby pairs.
            group.children = list(_nearby_groups(group, isa))
            group.savings = sum(child.savings for child in group.children)

    pending = [root]
    while pending:
        group = pending.pop()
        if group.children:
            pending.extend(reversed(group.children))
        elif group.savings > 0:
            yield group


def branch_to(isa: ISA, jump: Instruction, destination: Address) -> Instruction:
    """Check a non-linking transfer at the proposed or final source address."""
    patched = isa.set_instruction_target(jump, destination)
    if (patched.type is not InstructionType.BRANCH or patched.flows_to != [destination]
            or patched.address != jump.address or patched.length != jump.length
            or not isa.is_tail_jump(patched) or not isa.can_encode(patched, jump.address)):
        raise ValueError("cannot encode the tail branch")
    return patched


def _nearby_groups(group: _TailGroup, isa: ISA) -> Iterator[_TailGroup]:
    """Partition address-ordered sites into runs that can reach the first."""
    count = group.count
    jump = isa.short_tail_branch(group.sites[0][0].instructions[-count:])
    if jump is None or jump.length >= group.size:
        return
    first = 0
    for end in range(1, len(group.sites) + 1):
        if end < len(group.sites):
            start = group.sites[end][0].instructions[-count].address
            dest = group.sites[first][0].instructions[-count].address
            try:
                branch_to(isa, replace(jump, address=start), Address.absolute(dest))
                continue
            except ValueError:
                pass
        if end > first + 1:
            n = end - first - 1
            yield _TailGroup(group.sites[first:end], count, group.size,
                             savings=n * (group.size - jump.length), retained=0,
                             branches=(None,) + (jump,) * n)
        first = end


def _score(group: _TailGroup, isa: ISA) -> int:
    """Try the central original site, otherwise budget for a separate copy."""
    sites = group.sites
    wide = isa.make_tail_branch()
    n = len(sites)
    fallback = (n - 1) * group.size - n * wide.length
    group.branches = (wide,) * n
    starts = [block.instructions[-group.count].address for block, _ in sites]
    # Sites are in address order. Choose a site near the midpoint so that
    # the two most distant branches have the best chance of reaching it.
    mid = starts[0] + starts[-1]
    anchor = min(range(n), key=lambda i: abs(2 * starts[i] - mid))
    dest = Address.absolute(starts[anchor])
    short = isa.short_tail_branch(sites[0][0].instructions[-group.count:])
    choices = (wide,) if short is None else (short, wide)
    branches: list[Instruction | None] = []
    savings = 0
    for index, start in enumerate(starts):
        if index == anchor:
            branches.append(None)
            continue
        for jump in choices:
            if jump.length >= group.size:
                continue
            try:
                branch_to(isa, replace(jump, address=start), dest)
            except ValueError:
                continue
            branches.append(jump)
            savings += group.size - jump.length
            break
        else:
            return fallback
    group.retained = anchor
    group.branches = tuple(branches)
    return savings


def referenced_addresses(functions: Iterable[Function]) -> list[int]:
    """Include supplied references and edges from lifted but protected functions."""
    return sorted({
        ref.to.value for fn in functions
        for refs in (fn.incoming_references, fn.outgoing_references)
        for ref in refs if ref.to.kind is AddressKind.ABSOLUTE
    })


def find_tails(
    blocks: list[BasicBlock], isa: ISA, references: list[int],
) -> Iterator[tuple[tuple[BasicBlock, ...], int, int, Tail]]:
    """Start at the original exit and extend identical instructions backwards."""
    contexts: dict[int, bool] = {}
    groups: dict[tuple[InstructionType, int, bytes | Address, tuple[bytes, ...]], list[tuple[BasicBlock, int]]] = {}
    for block in blocks:
        fn = block.containing_function
        if fn is None or not block.instructions or block.tail_referenced:
            continue
        bounds = isa.outline_tail(block)
        if bounds is None:
            continue
        if id(fn) not in contexts:
            contexts[id(fn)] = isa.tail_context(fn)
        if not contexts[id(fn)]:
            continue
        first, last = bounds
        end = block.instructions[-1]
        lo = max(fn.start_address + 1, block.instructions[first].address)
        pos = bisect_left(references, lo)
        if pos < len(references) and references[pos] < end.address + end.length:
            continue
        # Direct jumps may encode different displacements to the same PC.
        exit_key = end.flows_to[0] if end.type is InstructionType.BRANCH else end.original_data
        required = tuple(i.original_data for i in block.instructions[last:-1])
        key = (end.type, end.length, exit_key, required)
        groups.setdefault(key, []).append((block, first))
    for (_, length, _, required), sites in groups.items():
        if len(sites) < 2:
            continue
        root = _TailGroup(sites, 1 + len(required), length + sum(map(len, required)))
        for group in _best_tail_groups(root, isa):
            sources = tuple(block for block, _ in group.sites)
            yield sources, group.count, group.savings, Tail(sources[0].instructions[-1], group.retained, group.branches)


def shared_instructions(
    blocks: tuple[BasicBlock, ...], count: int, address: int, isa: ISA,
) -> list[Instruction]:
    """Prove every source would execute the same bytes at the shared PC."""
    shared: list[Instruction] = []
    for block in blocks:
        pc = address
        moved = []
        for item in block.instructions[-count:]:
            if not isa.can_encode(item, pc):
                raise ValueError("unencodable tail instruction")
            new = isa.relocate_instruction(item, pc)
            if new.address != pc or new.length != item.length or new.type is not item.type:
                raise ValueError("tail instruction changed shape")
            if item.type is InstructionType.BRANCH:
                if new.flows_to != item.flows_to or not isa.is_tail_jump(new):
                    raise ValueError("tail jump changed destination")
            elif new.original_data != item.original_data:
                raise ValueError("tail relocation changed bytes")
            if shared and new.original_data != shared[len(moved)].original_data:
                raise ValueError("inconsistent relocated endings")
            moved.append(new)
            pc += new.length
        shared = moved
    return shared
