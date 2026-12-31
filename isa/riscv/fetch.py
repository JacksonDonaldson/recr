"""Track RISC-V word fetches across calls, returns and non-linking transfers."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
import re
from typing import TYPE_CHECKING

from binary.binary import Binary
from binary.elf import ELF
from binary.raw import RawBinary
from ir import AddressKind, Function, Instruction, InstructionType
from isa.riscv.call_targets import adjacent_jump_target, indirect_targets, jump_writes_link
from isa.riscv.encoding import may_disable_compressed

if TYPE_CHECKING:
    from isa.riscv.isa import _RISCVISA


@dataclass
class WordFetch:
    """Instruction PCs reachable with C off, and entries that can return with it off."""

    disabled: set[int] = field(default_factory=set)
    returns_disabled: set[int] = field(default_factory=set)
    calls_returning_disabled: set[int] = field(default_factory=set)

    def requires_word_replay(self, items: Iterable[Instruction]) -> bool:
        """A displaced call can return with C off to the trampoline's final jump."""
        return any(item.address in self.disabled or item.address in self.calls_returning_disabled for item in items)


def _links(kind: InstructionType, word: int) -> bool:
    # JAL and JALR with other destinations remain branches in the IR.
    return kind in (InstructionType.CALL, InstructionType.CALL_INDIRECT) or (
        kind is InstructionType.BRANCH and jump_writes_link(word)
    )


def _has_writer(image: Binary) -> bool:
    """Avoid building a second graph for ordinary user-mode images."""
    carry = b""
    end = -1
    for region in sorted(image.file_backed_permissions(), key=lambda r: r.start):
        if not region.flags & 1:
            continue
        if end != region.start:
            carry = b""
        for start in range(region.start, region.end, 1 << 20):
            end = min(region.end, start + (1 << 20))
            data = carry + image.read(start, end - start)
            # SYSTEM opcode and CSR 0x301. A word can straddle two mappings.
            for match in re.finditer(rb"[\x73\xf3].[\x10-\x1f]\x30", data, re.DOTALL):
                if (start - len(carry) + match.start()) % 4 == 0 and may_disable_compressed(
                    int.from_bytes(match.group(), "little")
                ):
                    return True
            carry = data[-3:]
    return False


def _reachable(
    starts: Iterable[int], edges: Mapping[int, Iterable[int]], stop: Collection[int] = (),
) -> set[int]:
    pending = list(starts)
    seen = set()
    while pending:
        pc = pending.pop()
        if pc not in seen:
            seen.add(pc)
            if pc not in stop:
                pending.extend(edges.get(pc, ()))
    return seen


def word_fetch(
    isa: _RISCVISA, image: Binary, functions: Collection[Function], *,
    entries: Iterable[int] = (), disabled_entries: Collection[int] = (),
    disabled_returns: Collection[int] = (),
) -> WordFetch:
    """Follow direct paths, including code outside the supplied function list."""
    if isa.alignment != 2 or (not disabled_entries and not disabled_returns and not _has_writer(image)):
        return WordFetch()
    lifted = {i.address: i for fn in functions for b in fn.basic_blocks for i in b.instructions}
    local = {
        ref.from_.value: fn for fn in functions for ref in fn.outgoing_references
        if ref.to.kind is AddressKind.UNK_LOCAL
    }
    indirect = {item.address: addr for item, addr in indirect_targets(functions, isa.xlen)}
    pending = [fn.start_address for fn in functions]
    if isinstance(image, RawBinary):
        pending.extend(image.entry_points)
    elif isinstance(image, ELF):
        pending.extend(image.loader_metadata.entry_points)
    pending.extend(entries)
    pending.extend(disabled_entries)
    writes, restores, exits = set(), set(), set()
    calls: dict[int, tuple[list[int], int]] = {}
    following: dict[int, list[int]] = {}
    previous: dict[int, list[int]] = defaultdict(list)
    while pending:
        pc = pending.pop()
        if pc in following:
            continue
        following[pc] = []
        try:
            item = lifted.get(pc) or isa.decode_flows(image, pc)
            word = int.from_bytes(image.read(pc, item.length), "little")
        except ValueError:
            exits.add(pc)  # A transfer outside the decoded image can return.
            continue
        if pc % 4 == 0 and item.length == 4:
            if may_disable_compressed(word):
                writes.add(pc)
            elif word & 0xfff2707f == 0x30126073:  # CSRRSI misa with C in the immediate
                restores.add(pc)
        # Calls list their callee first. JAL or JALR through another link
        # register is a branch in the IR but writes the same return PC.
        links = _links(item.type, word)
        flows = item.flows_to[:1] if links else item.flows_to
        targets = [t.value for t in flows if t.kind is AddressKind.ABSOLUTE]
        if item.type is InstructionType.RET or len(targets) != len(flows):
            # An alternate path can skip the apparent base definition.
            # Even JALR writing a new link can return via the old one.
            exits.add(pc)
            possible = set()
            dest = indirect.get(pc)
            if dest is not None:
                possible.add(dest)
            # A word and its high parcel can both supply the jump base.
            for width in (4, 2):
                try:
                    dest = adjacent_jump_target(image, pc, item.length, isa.xlen, width)
                except ValueError:
                    continue  # No preceding mapped upper immediate of this width.
                if dest is not None:
                    possible.add(dest)
            targets.extend(possible)
            if pc in local:
                # An alternate entry can bypass a JALR's base calculation.
                targets.extend(i.address for b in local[pc].basic_blocks for i in b.instructions)
        if not targets:
            exits.add(pc)
        if links:
            # Any resolved or alternate local target can return through
            # the link. Keep the continuation separate from that list.
            resume = (pc + item.length) & isa.address_mask
            calls[pc] = targets, resume
            following[pc] = [*targets, resume]
            previous[resume].append(pc)
            # A call through a different link can return to the outer ra.
            if item.length == 2 or (word >> 7) & 31 == 1:
                targets = []
        else:
            following[pc] = targets
        pending.extend(following[pc])
        for target in targets:
            previous[target].append(pc)

    # A write need only affect a caller if some path to a return bypasses
    # every explicit restore. For an ordinary call that path must also
    # exist from its continuation. Solve cycles without a recursion limit.
    escapes = _reachable(exits, previous, restores) - restores
    for pc, (callees, resume) in calls.items():
        if resume in escapes:
            for callee in callees:
                previous[callee].append(pc)
    # A replacement can return directly without executing the original,
    # even if its very first instruction would restore C.
    returns = _reachable((writes & escapes) | set(disabled_returns), previous)
    starts = set(disabled_entries)
    starts.update(target for pc in writes for target in following[pc])
    starts.update(resume for callees, resume in calls.values() if not returns.isdisjoint(callees))
    disabled = _reachable(starts, following, restores)
    return WordFetch(disabled, returns, {pc for pc, (_, resume) in calls.items() if resume in disabled})


def word_fetch_functions(isa: _RISCVISA, image: Binary, functions: Collection[Function]) -> set[int]:
    """A new body or a retained tail could have only halfword alignment."""
    fetch = word_fetch(isa, image, functions)
    if not fetch.disabled:
        return set()
    return {
        fn.start_address for fn in functions
        if any(i.address in fetch.disabled for b in fn.basic_blocks for i in b.instructions)
    }
