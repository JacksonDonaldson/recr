"""Score contiguous outline windows without copying their instructions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ir import Address, BasicBlock, Instruction, InstructionType
from isa.isa import ISA, indexed_outline_skip
from isa.link_liveness import LinkRegisterISA
from isa.riscv import RISCV32ISA, RISCV64ISA
from isa.x86_64 import X86ISA


SkipEncoder = Callable[[int, int], Instruction | None]
Rank = tuple[int, int, int, int]


def check_skip(skip: Instruction | None, address: int, resume: int) -> None:
    if skip is not None and (
        skip.type is not InstructionType.BRANCH
        or skip.flows_to != [Address.absolute(resume)]
        or skip.length >= resume - address
    ):
        raise ValueError("invalid outline skip")


def best_link(registers: tuple[int, ...], sites: list[tuple[int, int]], per_site: int, cost: int) -> tuple[int, int]:
    """Choose a shared RISC-V link from (available registers, skip bytes) pairs."""
    common = sites[0][0]
    for mask, _ in sites[1:]:
        common &= mask
    best, savings = 0, 0
    for link in registers:
        bit = 1 << link
        if common and not common & bit:
            continue
        value = sum(per_site - skip for mask, skip in sites if mask & bit) - cost
        if value > savings:
            best, savings = link, value
        # Every retained site saves at least one byte after its skip.
        if common:
            break
    return best, savings


@dataclass
class Prefixes:
    block: BasicBlock
    address: int
    skip: SkipEncoder
    masks: list[int]
    template_limit: int


class BlockIndex:
    """Index only the first occurrence of each encoding, as in the full matcher."""

    def __init__(self, block: BasicBlock, encodings: dict[bytes, Instruction], isa: ISA):
        self.block = block
        self.isa = isa
        items = block.instructions
        positions = {id(item): i for i, item in enumerate(items)}
        self.starts = {key: positions[id(item)] for key, item in encodings.items()}
        function = block.containing_function
        assert function is not None
        self.skip = indexed_outline_skip(isa, function)
        self.ends: set[int] | None = None
        self.links: Callable[[int, int], list[int]] | None = None
        checker = getattr(isa.can_outline_region, "__func__", None)
        self.stack = checker is X86ISA.can_outline_region
        self.stack_limits: dict[tuple[int, int], int] = {}
        if isinstance(isa, LinkRegisterISA) and checker is LinkRegisterISA.can_outline_region:
            self.ends = isa.contiguous_outline_ends(block)
        elif isinstance(isa, (RISCV32ISA, RISCV64ISA)):
            self.links = isa.contiguous_outline_links(function, block)

        # A site may participate even if a different site must supply the
        # adjusted body. Track the first instruction that cannot be biased.
        self.template_end = [len(items)] * len(items)
        if self.links is None:
            limit = len(items)
            for i in reversed(self.starts.values()):
                item = items[i]
                try:
                    adjusted = isa.add_extra_stack_space(item, isa.pointer_size)
                    if adjusted.length != item.length:
                        limit = i
                except ValueError:
                    limit = i
                self.template_end[i] = limit

    def prefixes(self, first: bytes, count: int) -> Prefixes:
        start = self.starts[first]
        block, isa = self.block, self.isa
        items = block.instructions
        end = start + count
        if self.ends is not None:
            masks = [int(items[i].address in self.ends) for i in range(start, end)]
        elif self.links is not None:
            masks = self.links(start, count)
        elif isinstance(isa, X86ISA) and self.stack:
            key = start, end
            if key not in self.stack_limits:
                self.stack_limits[key] = isa.contiguous_outline_limit(block.containing_function, block, start, end)
            limit = self.stack_limits[key]
            masks = [1] * (limit - start) + [0] * (end - limit)
        else:
            masks = [
                int(isa.can_outline_region(block.containing_function, block, items, start, n))
                for n in range(1, count + 1)
            ]
        return Prefixes(block, items[start].address, self.skip, masks, self.template_end[start] - start)


def prefix_rank(
    prefixes: list[Prefixes], count: int, length: int, call: int, ret: int, registers: tuple[int, ...],
) -> Rank | None:
    """Rank the same sites as a single-order replacement, including skip costs."""
    sites = []
    blocks = []
    template = None
    for prefix in prefixes:
        mask = prefix.masks[count - 1]
        if not mask:
            continue
        try:
            address, resume = prefix.address + call, prefix.address + length
            skip = prefix.skip(address, resume)
            check_skip(skip, address, resume)
        except ValueError:
            continue
        sites.append((mask, skip.length if skip else 0))
        blocks.append(prefix.block)
        if template is None and count <= prefix.template_limit:
            template = prefix.block
    if len(sites) < 2 or template is None:
        return None
    if registers:
        link, savings = best_link(registers, sites, length - call, length + ret)
        if savings <= 0:
            return None
        bit = 1 << link
        template = next(b for b, (mask, _) in zip(blocks, sites, strict=True) if mask & bit)
        size = sum(bool(mask & bit) for mask, _ in sites)
    else:
        size = len(sites)
        savings = (length - call) * size - length - ret - sum(skip for _, skip in sites)
        if savings <= 0:
            return None
    return -savings, -size, -length, template.start_location.value
