"""Aggressive function outlining.

This pass finds repeated instruction regions, extracts them into a shared
target block, and replaces each source site with a call or tail branch. It must run after the
function remover.  Unwind information is intentionally out of scope for now.
"""

from __future__ import annotations

from array import array
from bisect import bisect_right
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterator
import logging
from dataclasses import dataclass, field, replace
from functools import lru_cache
from heapq import nsmallest
from typing import TYPE_CHECKING

from ir import (
    Address,
    AddressKind,
    BasicBlock,
    FreeSpace,
    Function,
    Instruction,
    InstructionType,
    Reference,
    StateSpace,
    StateSpaceKind,
)
from isa.mips import MIPS32ISA
from isa.riscv import RISCV32ISA, RISCV64ISA
from isa.riscv.fetch import word_fetch_functions
from isa.x86_64 import X86ISA
from optimizers import subsets, tail_merger

if TYPE_CHECKING:
    import gpu
    from binary.binary import Binary
    from isa.isa import ISA
    from uplifter import Uplifter

LOGGER = logging.getLogger(__name__)

_MAX_MATCHES_PER_BLOCK = 10
_MATCH_SCORE_CACHE_SIZE = 4096
_MATCH_SCORE_CACHE_MAX_GROUPS = 128
_OUTLINE_WINDOW_CACHE_SIZE = 65536
_GPU_MIN_SIGNATURES = 1024
_GPU_MAX_SIGNATURES = 1 << 18
_GPU_MAX_PAIRS_PER_BATCH = 1 << 21
_GPU_MIN_WINDOW_INSTRUCTIONS = 4096
_GPU_STACK_LOOKAHEAD = 256


@dataclass(slots=True)
class _MatchScore:
    rank: tuple[int, int, int]
    encodings: frozenset[bytes]
    groups: list[list[int]]
    # Full intersections reuse the source tuple across all their anchors.
    sources: tuple[BasicBlock, ...] | None = None
    first_positions: tuple[int, int] | None = None
    tied_sources: bool = False


@dataclass(frozen=True)
class BasicBlockMatch:
    """A set of blocks that can share a common instruction sequence."""

    blocks: tuple[BasicBlock, ...]
    common_instructions: tuple[Instruction, ...]
    encodings: frozenset[bytes]
    common_length: int
    estimated_savings: int
    is_subset: bool = False
    tail: tail_merger.Tail | None = None

    @property
    def is_tail(self) -> bool:
        return self.tail is not None

    @property
    def block_count(self) -> int:
        """Return how many source sites this match would replace."""
        return len(self.blocks)


@dataclass
class ExtractionResult:
    """Data returned by :func:`extract_instruction_regions`."""

    free_space: list[FreeSpace] = field(default_factory=list)
    extracted_instructions: list[BasicBlock] = field(default_factory=list)
    extracted_basic_blocks: list[BasicBlock] = field(default_factory=list)
    basic_blocks_to_regenerate: list[tuple[BasicBlock, BasicBlock]] = field(
        default_factory=list
    )
    matches: list[BasicBlockMatch] = field(default_factory=list)
    selected_matches: list[BasicBlockMatch] = field(default_factory=list)
    modified_ranges: list[FreeSpace] = field(default_factory=list)
    # The selected replacement plans and their regenerated function layouts.
    # ``extract_instruction_regions`` returns these so that
    # ``relink_in_instructions`` can place the extracted blocks without
    # repeating the matching and regeneration work.
    plans: list["_ReplacementPlan"] = field(
        default_factory=list, repr=False
    )
    layouts: dict[int, "_FunctionLayout"] = field(
        default_factory=dict, repr=False
    )

    def function_rewrites(self) -> list[FunctionRewrite]:
        """Describe the committed layouts and the shared code they call."""
        rewrites = []
        for layout in self.layouts.values():
            targets = (
                instruction.outline_target
                for block in layout.blocks
                for instruction in block.instructions
                if instruction.outline_target is not None
            )
            shared_blocks = tuple(sorted({
                (target.start_location.value, target.instructions[-1].address + target.instructions[-1].length)
                for target in targets
            }))
            rewrites.append(replace(layout.rewrite, shared_blocks=shared_blocks))
        return rewrites


@dataclass(frozen=True)
class FunctionRewrite:
    """A rewritten function, its freed ranges, and the shared blocks it calls."""

    start: int
    live_end: int
    original_end: int
    shared_blocks: tuple[tuple[int, int], ...] = ()
    gaps: tuple[tuple[int, int], ...] = ()

    def freed_ranges(self) -> Iterator[tuple[int, int]]:
        yield from self.gaps
        if self.live_end < self.original_end:
            yield self.live_end, self.original_end

    def live_ranges(self) -> Iterator[tuple[int, int]]:
        start = self.start
        for lo, hi in self.gaps:
            yield start, lo
            start = hi
        if start < self.live_end:
            yield start, self.live_end


@dataclass
class _InstructionIndex:
    """Index blocks by their complete sets of position-invariant encodings."""

    blocks: list[BasicBlock] = field(default_factory=list)
    positions: dict[int, int] = field(default_factory=dict)
    instructions: list[dict[bytes, Instruction]] = field(default_factory=list)
    postings: dict[bytes, set[int]] = field(default_factory=dict)
    lengths: dict[bytes, int] = field(default_factory=dict)
    signatures: list[frozenset[bytes]] = field(default_factory=list)
    signature_blocks: list[list[int]] = field(default_factory=list)
    block_signatures: list[int] = field(default_factory=list)


@dataclass(eq=False)
class _BlockReplacement:
    """A source block with its shared instructions replaced by a call or branch."""

    original: BasicBlock
    instructions: list[Instruction]
    call: Instruction
    window_start: int
    removed_addresses: tuple[int, ...]
    replaced_first_address: int
    skip: Instruction | None
    tail: bool = False


@dataclass(frozen=True)
class _OutlineWindow:
    instructions: list[Instruction]
    start: int
    selected: list[Instruction]
    skip: Instruction | None = None
    links: int = 0


@dataclass(eq=False)
class _ReplacementPlan:
    """One possible extraction for a :class:`BasicBlockMatch`."""

    match: BasicBlockMatch
    replacements: list[_BlockReplacement]
    extracted: BasicBlock
    extracted_instructions: list[Instruction]
    retained: BasicBlock | None = None

    def target_size(self, isa: ISA) -> int:
        tail = self.match.tail
        return self.extracted_length + (tail.exit.length if tail else isa.ret_instruction_length())

    @property
    def extracted_length(self) -> int:
        return sum(instruction.length for instruction in self.extracted_instructions)


@dataclass
class _OutlineCandidate:
    """Validated sites awaiting selection before their calls are built."""

    match: BasicBlockMatch
    windows: list[_OutlineWindow]
    extracted_instructions: list[Instruction]
    link: int | None = None

    def build_plan(self, isa: "ISA") -> _ReplacementPlan:
        shared = _placeholder_block()
        replacements = []
        for index, (block, window) in enumerate(zip(self.match.blocks, self.windows, strict=True)):
            if self.match.tail is not None:
                transfer = self.match.tail.branches[index]
                if transfer is None:
                    continue
                transfer = replace(transfer)
            elif isinstance(isa, (RISCV32ISA, RISCV64ISA)):
                assert self.link is not None and window.links & (1 << self.link)
                transfer = isa.make_call_instruction(self.link)
            else:
                transfer = isa.make_call_instruction()
            replacements.append(_make_replacement(block, window, shared, transfer))
        tail = self.match.tail
        anchor = self.match.blocks[tail.retained] if tail and tail.retained is not None else None
        return _ReplacementPlan(self.match, replacements, shared, self.extracted_instructions, anchor)


@dataclass(eq=False)
class _BlockLayout:
    """A source block after regeneration."""

    block: BasicBlock
    instructions: list[Instruction]
    start_address: int


@dataclass(eq=False)
class _FunctionLayout:
    """A function after all selected replacements were applied."""

    function: Function
    blocks: list[_BlockLayout]
    rewrite: FunctionRewrite
    old_to_new: dict[int, Instruction]
    replacements: tuple[_BlockReplacement, ...]
    call_sites: list[tuple[_BlockLayout, int]]


@dataclass(eq=False)
class _Placement:
    """A shared target block placed in free space."""

    plan: _ReplacementPlan
    block: BasicBlock
    patches: list[tuple[_BlockLayout, int, Instruction]]
    free_space: list[FreeSpace]


def run_optimizer(
    binary: "Binary",
    uplifter: "Uplifter",
    isa: "ISA",
    free_space: list[FreeSpace],
    *, protected_entries: frozenset[int] = frozenset(),
    warn: Callable[[str], None] | None = None,
) -> ExtractionResult | None:
    """Extract repeated regions and relink them into free space."""
    result = extract_instruction_regions(binary, uplifter, isa, protected_entries=protected_entries, warn=warn)
    if result is None:
        return None

    if (
        not result.extracted_instructions
        or not result.basic_blocks_to_regenerate
    ):
        return result

    result = relink_in_instructions(
        binary, uplifter, isa, result, free_space
    )
    if not result.selected_matches:
        LOGGER.info("outliner could not place any shared block")
        return result

    free_space[:] = result.free_space
    result.free_space = free_space
    LOGGER.info(
        "outliner selected %d of %d match(es)",
        len(result.selected_matches),
        len(result.matches),
    )
    return result


def extract_instruction_regions(
    binary: "Binary", uplifter: "Uplifter", isa: "ISA", *,
    protected_entries: frozenset[int] = frozenset(),
    warn: Callable[[str], None] | None = None,
) -> ExtractionResult | None:
    """Find profitable matches and regenerate the functions they touch."""
    if not isa.supports_outlining:
        if warn is not None:
            warn(f"ISA {isa.name or '<unknown>'} does not support function outlining")
        return None

    if isinstance(isa, (RISCV32ISA, RISCV64ISA)):
        protected_entries |= word_fetch_functions(isa, binary, uplifter.function_map.values())
    cache: dict[int, bytes | None] = {}
    functions = [
        function for function in _eligible_functions(uplifter, isa)
        if function.start_address not in protected_entries
    ]
    index = _build_instruction_index(functions, isa, cache)
    result = ExtractionResult()
    seen: set[tuple[frozenset[int], frozenset[bytes]]] = set()

    references = tail_merger.referenced_addresses(uplifter.function_map.values())
    result.matches.extend(_find_tail_matches(index.blocks, isa, references))
    for match in _find_indexed_matches(index, isa):
        signature = (
            frozenset(id(match_block) for match_block in match.blocks),
            match.encodings,
        )
        if signature in seen:
            continue
        seen.add(signature)
        result.matches.append(match)

    result.matches.sort(key=_match_sort_key)
    if not result.matches:
        LOGGER.info("outliner found no profitable basic-block matches")
        return result

    with isa.outline_context(functions, callers=uplifter.function_map.values()):
        selected = _select_plans(result.matches, isa, index)
    if not selected:
        LOGGER.info("outliner could not build a replacement plan")
        return result

    selected, layouts = _layout_selected(selected, isa)
    if not selected or layouts is None:
        return result

    result.plans = selected
    result.layouts = layouts
    result.selected_matches = [plan.match for plan in selected]
    result.free_space = _collect_free_space(layouts)
    result.extracted_instructions = [plan.extracted for plan in selected]
    result.extracted_basic_blocks = [
        replacement.original
        for plan in selected
        for replacement in plan.replacements
    ]
    result.basic_blocks_to_regenerate = _basic_blocks_to_regenerate(
        layouts, selected
    )
    return result


def _layout_selected(
    selected: list[_ReplacementPlan], isa: "ISA",
    cache: dict[int, _FunctionLayout] | None = None,
) -> tuple[list[_ReplacementPlan], dict[int, _FunctionLayout] | None]:
    """Regenerate functions until every remaining plan can be applied."""
    if cache is None:
        cache = {}
    while selected:
        layouts, failed_function = _layout_functions(selected, isa, cache)
        if layouts is not None:
            return selected, layouts
        selected = _drop_failed_function(selected, failed_function, isa)
    return [], None


def _drop_failed_function(
    selected: list[_ReplacementPlan], failed_function: Function | None, isa: "ISA",
) -> list[_ReplacementPlan]:
    from isa import X86_64ISA

    if failed_function is None:
        dropped = selected.pop()
        LOGGER.debug(
            "dropping outline match at %#x: regeneration failed",
            dropped.match.blocks[0].start_location.value,
        )
        return selected
    affected = {
        plan
        for plan in selected
        if any(
            replacement.original.containing_function is failed_function
            for replacement in plan.replacements
        )
    }
    # A new subset in an earlier block can shift a pinned instruction.
    # Retry the original selections before discarding them as well.
    discard = {plan for plan in affected if plan.match.is_subset} or affected
    remaining = [plan for plan in selected if plan not in discard]
    if isinstance(isa, X86_64ISA):
        # A short branch can pin one function even when the other checked
        # sites can still pay for the shared body. Retry those sites last.
        for plan in selected:
            if plan not in discard or plan.match.is_tail:
                continue
            sites = [r for r in plan.replacements if r.original.containing_function is not failed_function]
            savings = _outline_savings(
                plan.match.common_length, len(sites), isa.call_instruction_length(), isa.ret_instruction_length(),
            ) - sum(r.skip.length for r in sites if r.skip is not None)
            if savings > 0:
                match = replace(plan.match, blocks=tuple(r.original for r in sites), estimated_savings=savings)
                remaining.append(replace(plan, match=match, replacements=sites))
    if not discard:
        remaining.pop()
    LOGGER.debug(
        "dropping outline matches in %s: regeneration failed",
        failed_function.name,
    )
    return remaining


def _basic_blocks_to_regenerate(
    layouts: dict[int, _FunctionLayout],
    plans: list[_ReplacementPlan],
) -> list[tuple[BasicBlock, BasicBlock]]:
    modified_ids = _modified_block_ids(plans)
    return [
        (layout_block.block, _clone_block(layout_block))
        for layout in layouts.values()
        for layout_block in layout.blocks
        if id(layout_block.block) in modified_ids
    ]


def relink_in_instructions(
    binary: "Binary",
    uplifter: "Uplifter",
    isa: "ISA",
    result: ExtractionResult,
    free_space: list[FreeSpace],
) -> ExtractionResult:
    """Place extracted blocks in free space and rewrite live code."""
    selected = result.plans
    layouts = result.layouts
    layout_cache = dict(layouts)

    @lru_cache(maxsize=1)
    def potential_space() -> tuple[list[int], list[int]]:
        # Every freed range from a retry is inside an original function extent.
        ranges = {(free.start.value, free.start.value + free.size) for free in free_space}
        for plan in result.plans:
            for replacement in plan.replacements:
                function = replacement.original.containing_function
                if function is not None:
                    start = function.start_address
                    ranges.add((start, start + function.length))
        starts: list[int] = []
        ends: list[int] = []
        for start, end in sorted(ranges):
            starts.append(start)
            ends.append(max(ends[-1], end) if ends else end)
        return starts, ends

    @lru_cache(maxsize=None)
    def may_place(plan: _ReplacementPlan) -> bool:
        if plan.retained is not None:
            return True
        targets = _potential_call_targets(plan, isa)
        if targets is None:
            return True
        starts, ends = potential_space()
        needed = plan.target_size(isa)
        for lower, upper in targets:
            index = bisect_right(starts, upper) - 1
            if index >= 0 and ends[index] >= lower + needed:
                return True
        return False

    while selected and any(map(may_place, selected)):
        ranges = list(free_space) + _collect_free_space(layouts)
        placements, failed = _place_targets(
            selected, layouts, ranges, isa
        )
        if failed is None:
            _apply_placements(placements)
            _finalize_layouts(layouts)
            _finalize_extracted_blocks(placements)
            _write_layouts(binary, layouts, placements)
            _update_incoming_references(uplifter, layouts, placements)
            _commit_layouts(layouts, selected)
            _attach_retained_tails(placements)

            result.plans = selected
            result.selected_matches = [plan.match for plan in selected]
            result.extracted_instructions = [
                placement.block for placement in placements if placement.plan.retained is None
            ]
            result.extracted_basic_blocks = [
                replacement.original
                for plan in selected
                for replacement in plan.replacements
            ]
            result.modified_ranges = _modified_ranges(layouts, placements)
            result.basic_blocks_to_regenerate = _basic_blocks_to_regenerate(
                layouts, selected
            )
            if placements:
                ranges = placements[-1].free_space
            result.free_space = ranges
            return result

        selected = [plan for plan in selected if plan is not failed]
        if isinstance(isa, (RISCV32ISA, RISCV64ISA)) and failed.retained is not None:
            retry = _retry_retained_tail(failed, layouts)
            if retry is not None:
                selected.append(retry)
        LOGGER.debug(
            "dropping outline match at %#x. Could not place its %d-byte shared block and return within reach of all %d call sites",
            failed.match.blocks[0].start_location.value,
            failed.target_size(isa),
            failed.match.block_count,
        )
        if not selected:
            break
        selected, layouts = _layout_selected(selected, isa, layout_cache)
        if layouts is None:
            break
        result.plans = selected
        result.layouts = layouts

    result.plans = []
    result.layouts = {}
    result.selected_matches = []
    result.extracted_instructions = []
    result.extracted_basic_blocks = []
    result.modified_ranges = []
    result.basic_blocks_to_regenerate = []
    result.free_space = list(free_space)
    return result


def _retry_retained_tail(
    plan: _ReplacementPlan, layouts: dict[int, _FunctionLayout],
) -> _ReplacementPlan | None:
    """Retry a RISC-V ending whose retained copy moved during layout."""
    tail = plan.match.tail
    assert tail is not None and tail.retained is not None
    if len(plan.replacements) < 2:
        return None
    # Drop the previous anchor. Each retry removes a site and goes
    # through normal layout, branch reach and shared instruction checks.
    sites = list(plan.replacements)
    branches = list(tail.branches)
    del branches[tail.retained]
    blocks = tuple(site.original for site in sites)
    for index, site in enumerate(sites):
        layout = layouts[id(site.original.containing_function)]
        start = site.replaced_first_address
        moved = layout.old_to_new.get(start)
        if moved is None or moved.address != start:
            continue
        del sites[index]
        branches[index] = None
        size = plan.match.common_length + tail.exit.length
        savings = sum(size - branch.length for branch in branches if branch is not None)
        source = blocks[0].instructions
        body = source[-1 - len(plan.extracted_instructions):-1]
        replacement = tail_merger.Tail(source[-1], index, tuple(branches))
        match = replace(plan.match, blocks=blocks, common_instructions=tuple(body),
                        estimated_savings=savings, tail=replacement)
        return replace(plan, match=match, replacements=sites, retained=site.original,
                       extracted_instructions=body)
    return None


def _intersect_intervals(
    left: tuple[tuple[int, int], ...], right: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, int], ...]:
    return tuple((max(lo, first), min(hi, last)) for lo, hi in left for first, last in right
                 if lo <= last and first <= hi)


def _potential_call_targets(plan: _ReplacementPlan, isa: ISA) -> tuple[tuple[int, int], ...] | None:
    """Intersect target intervals that cover every possible source placement."""
    reachable = None
    checked: set[int] = set()
    for replacement in plan.replacements:
        function = replacement.original.containing_function
        if function is None or id(function) in checked:
            continue
        checked.add(id(function))
        start = function.start_address
        cover = isa.outline_call_target_intervals(start, start + function.length - 1)
        if cover is None:
            continue
        if reachable is None:
            reachable = cover
        else:
            reachable = _intersect_intervals(reachable, cover)
        if not reachable:
            break
    return reachable


def _find_tail_matches(
    blocks: list[BasicBlock], isa: ISA, references: list[int] | None = None,
) -> Iterator[BasicBlockMatch]:
    if references is None:
        functions = {id(b.containing_function): b.containing_function for b in blocks if b.containing_function}
        references = tail_merger.referenced_addresses(functions.values())
    for sources, count, savings, tail in tail_merger.find_tails(blocks, isa, references):
        body = tuple(sources[0].instructions[-count:-1])
        yield BasicBlockMatch(
            sources, body, frozenset(i.original_data for i in body),
            sum(i.length for i in body), savings, tail=tail,
        )


def _tail_candidate(match: BasicBlockMatch) -> _OutlineCandidate:
    count = len(match.common_instructions) + 1
    windows = [
        _OutlineWindow(b.instructions, len(b.instructions) - count, b.instructions[-count:])
        for b in match.blocks
    ]
    return _OutlineCandidate(match, windows, list(match.common_instructions))


def _find_indexed_matches(index: _InstructionIndex, isa: ISA) -> Iterator[BasicBlockMatch]:
    """Find matches in block order, using the GPU for large signature sets."""
    import gpu

    scores: OrderedDict[int, list[_MatchScore]] = OrderedDict()
    row_count = len(index.signatures)
    # Sparse postings let the CPU skip most comparisons. Avoid all-pairs
    # scans when even the sum of posting pair counts is small.
    use_gpu = (
        _GPU_MIN_SIGNATURES <= row_count <= _GPU_MAX_SIGNATURES
        and sum(len(posting) ** 2 for posting in index.postings.values()) * 32 >= row_count ** 2
        and len(index.lengths) <= 1 << 24
        and max(index.lengths.values(), default=0) <= 255
        and row_count + 1 + sum(map(len, index.signatures)) < 1 << 31
        and (not isinstance(isa, MIPS32ISA) or gpu.backend_name() == "vulkan")
        and gpu.available()
    )
    if not use_gpu:
        for block in index.blocks:
            if not block.used_for_outlining:
                yield from find_basic_block_matches(block, index, isa, scores=scores)
        return

    encodings = {
        key: number << 8 | index.lengths[key]
        for number, key in enumerate(sorted(index.lengths))
    }
    ordered = [tuple(sorted(signature)) for signature in index.signatures]
    call_length = isa.call_instruction_length()
    eligible = {
        signature for signature, keys in enumerate(ordered)
        if len(keys) <= 64 and sum(index.lengths[key] for key in keys) > call_length
    }
    rows = array("I", [0]) * (row_count + 1)
    for signature, keys in enumerate(ordered):
        rows[signature] = len(rows)
        rows.extend(encodings[key] for key in keys)
    rows[row_count] = len(rows)

    batch_size = max(1, min(128, _GPU_MAX_PAIRS_PER_BATCH // row_count))
    try:
        matcher = gpu.OutlineMatcher(rows, row_count, batch_size)
    except gpu.BackendError as exc:
        gpu.fail_on_fallback(exc)
        matcher = None
    try:
        for start in range(0, len(index.blocks), batch_size):
            positions = range(start, min(start + batch_size, len(index.blocks)))
            groups = {}
            if matcher is not None:
                anchors = ({index.block_signatures[position] for position in positions} & eligible) - scores.keys()
                try:
                    groups = _gpu_match_groups(matcher, ordered, anchors, call_length)
                except gpu.BackendError as exc:
                    matcher.close()
                    matcher = None
                    gpu.fail_on_fallback(exc)
            for position in positions:
                block = index.blocks[position]
                if not block.used_for_outlining:
                    yield from find_basic_block_matches(
                        block, index, isa, groups=groups.get(index.block_signatures[position]), scores=scores,
                    )
    finally:
        if matcher is not None:
            matcher.close()


def _gpu_match_groups(
    matcher: "gpu.OutlineMatcher", ordered: list[tuple[bytes, ...]], anchors: set[int], call_length: int,
) -> dict[int, dict[frozenset[bytes], list[int]]]:
    masks: dict[int, dict[int, list[int]]] = {anchor: {} for anchor in anchors}
    for anchor, candidate, mask in matcher.intersections(array("I", sorted(anchors)), call_length):
        masks[anchor].setdefault(mask, []).append(candidate)
    return {
        anchor: {_encodings_from_mask(ordered[anchor], mask): signatures
                 for mask, signatures in groups.items()}
        for anchor, groups in masks.items()
    }


def _encodings_from_mask(ordered: tuple[bytes, ...], mask: int) -> frozenset[bytes]:
    encodings = []
    while mask:
        bit = mask & -mask
        encodings.append(ordered[bit.bit_length() - 1])
        mask ^= bit
    return frozenset(encodings)


def _cpu_match_groups(
    index: _InstructionIndex, outlinable: dict[bytes, Instruction],
    anchor: frozenset[bytes], call_length: int,
) -> dict[frozenset[bytes], list[int]]:
    postings = index.postings
    lengths = index.lengths
    encodings_with_postings = [encoding for encoding in outlinable if encoding in postings]
    remaining = sum(lengths[encoding] for encoding in encodings_with_postings)
    candidates: set[int] = set()
    # Any profitable group must share more bytes than the call costs. Once
    # the unvisited encodings fit in that budget, they cannot introduce a
    # profitable candidate. Visit rare encodings first to keep the union small.
    for encoding in sorted(encodings_with_postings, key=lambda key: len(postings[key])):
        if remaining <= call_length:
            break
        candidates.update(postings[encoding])
        remaining -= lengths[encoding]

    groups: dict[frozenset[bytes], list[int]] = {}
    for signature in candidates:
        common = anchor & index.signatures[signature]
        groups.setdefault(common, []).append(signature)
    return groups


def find_basic_block_matches(
    block: BasicBlock,
    instruction_index: _InstructionIndex,
    isa: "ISA",
    cache: dict[int, bytes | None] | None = None, *,
    groups: dict[frozenset[bytes], list[int]] | None = None,
    scores: OrderedDict[int, list[_MatchScore]] | None = None,
) -> list[BasicBlockMatch]:
    """Return the most profitable sets of blocks that could share instructions.

    Instructions are compared by their position-invariant encoding.  A match
    groups blocks whose set of instructions in common with ``block`` is
    identical, and is kept only when the estimated saving is positive.
    """
    call_length = isa.call_instruction_length()
    ret_length = isa.ret_instruction_length()

    position = instruction_index.positions.get(id(block))
    outlinable = (
        _first_by_encoding(block, isa, cache)
        if position is None
        else instruction_index.instructions[position]
    )
    signature = None if position is None else instruction_index.block_signatures[position]
    anchor_encodings = (
        frozenset(outlinable) if signature is None else instruction_index.signatures[signature]
    )
    candidates = scores.get(signature) if scores is not None and signature is not None else None
    if candidates is None:
        if groups is None:
            groups = _cpu_match_groups(instruction_index, outlinable, anchor_encodings, call_length)
        candidates = _score_match_groups(
            instruction_index, anchor_encodings, signature is not None, groups, call_length, ret_length,
        )
    if scores is not None and signature is not None:
        if position == instruction_index.signature_blocks[signature][-1]:
            scores.pop(signature, None)
        elif signature in scores:
            scores.move_to_end(signature)
        elif sum(1 + len(candidate.groups) for candidate in candidates) <= _MATCH_SCORE_CACHE_MAX_GROUPS:
            scores[signature] = candidates
            if len(scores) > _MATCH_SCORE_CACHE_SIZE:
                scores.popitem(last=False)

    encoding_order = {encoding: offset for offset, encoding in enumerate(outlinable)}
    matches: list[tuple[BasicBlockMatch, int, int]] = []
    for candidate in candidates:
        encodings, score = candidate.encodings, candidate.rank
        if position is not None and encodings == anchor_encodings and not candidate.tied_sources:
            if candidate.sources is None:
                full = [other for group in candidate.groups for other in group]
                pairs = sorted((_block_sort_key(instruction_index.blocks[other]), other) for other in full)
                if any(left[0] == right[0] for left, right in zip(pairs, pairs[1:])):
                    candidate.tied_sources = True
                else:
                    candidate.sources = tuple(instruction_index.blocks[other] for _, other in pairs)
                    first, second = nsmallest(2, full)
                    candidate.first_positions = first, second
        if candidate.sources is not None:
            sources = candidate.sources
            assert candidate.first_positions is not None
            first, second = candidate.first_positions
            first_other = second if first == position else first
        else:
            positions = [other for group in candidate.groups for other in group if other != position]
            ordered_sources = [instruction_index.blocks[other] for other in sorted(positions)]
            ordered_sources.append(block)
            sources = tuple(sorted(ordered_sources, key=_block_sort_key))
            first_other = min(positions)

        # The former visitation order was the first common encoding in the
        # anchor followed by the block's index position. Keep it for ties.
        common_instructions = tuple(
            instruction
            for encoding, instruction in outlinable.items()
            if encoding in encodings
        )
        match = BasicBlockMatch(
            blocks=sources,
            common_instructions=common_instructions,
            encodings=encodings,
            common_length=-score[2],
            estimated_savings=-score[0],
        )
        first_encoding = min(encoding_order[encoding] for encoding in encodings)
        matches.append((match, first_encoding, first_other))

    matches.sort(key=lambda item: (_match_sort_key(item[0]), item[1], item[2]))
    return [match for match, _, _ in matches[:_MAX_MATCHES_PER_BLOCK]]


def _score_match_groups(
    index: _InstructionIndex, anchor: frozenset[bytes], indexed: bool,
    groups: dict[frozenset[bytes], list[int]], call_length: int, ret_length: int,
) -> list[_MatchScore]:
    candidates: list[_MatchScore] = []
    for encodings, signatures in groups.items():
        common_length = sum(index.lengths[encoding] for encoding in encodings)
        if common_length <= call_length:
            continue
        block_groups = [index.signature_blocks[signature] for signature in signatures]
        # The anchor is already part of its own full intersection.
        includes_anchor = indexed and encodings == anchor
        sites = sum(map(len, block_groups)) + (0 if includes_anchor else 1)
        estimated_savings = _outline_savings(common_length, sites, call_length, ret_length)
        if sites >= 2 and estimated_savings > 0:
            candidates.append(_MatchScore((-estimated_savings, -sites, -common_length), encodings, block_groups))

    # Keep every candidate tied at the cutoff for the per-block tie breakers.
    if len(candidates) > _MAX_MATCHES_PER_BLOCK:
        candidates.sort(key=lambda item: item.rank)
        cutoff = candidates[_MAX_MATCHES_PER_BLOCK - 1].rank
        del candidates[bisect_right(candidates, cutoff, key=lambda item: item.rank):]
    return candidates


def _outline_savings(length: int, sites: int, call_length: int, ret_length: int) -> int:
    return (length - call_length) * sites - (length + ret_length)


def format_match(match: BasicBlockMatch) -> list[str]:
    """Render ``match`` as human-readable output lines."""
    lines = [
        (
            f"{match.block_count} source block(s), "
            f"{len(match.common_instructions)} shared instruction(s), "
            f"{match.common_length:#x} shared bytes, "
            f"estimated {match.estimated_savings:#x} bytes saved"
        ),
        "  shared instructions:",
    ]
    for instruction in match.common_instructions:
        lines.append(
            f"    {instruction.original_data.hex():<30} "
            f"{instruction.length} bytes"
        )

    lines.append("  source blocks:")
    for block in match.blocks:
        function = block.containing_function
        name = function.name if function is not None else "<unknown>"
        lines.append(f"    {block.start_location.value:#x} {name}")
    return lines


def try_generate_replacement_bytes(
    match: BasicBlockMatch,
    isa: "ISA",
    cache: dict[int, bytes | None] | None = None,
    *,
    index: _InstructionIndex | None = None,
    find_window: Callable[[BasicBlock, tuple[bytes, ...]], _OutlineWindow | None] | None = None,
) -> _ReplacementPlan | None:
    """Try the full intersection, then its profitable contiguous subsets."""
    if match.is_tail:
        for tail in _find_tail_matches(list(match.blocks), isa):
            if (tuple(map(id, tail.blocks)) == tuple(map(id, match.blocks))
                    and tuple(map(id, tail.common_instructions)) == tuple(map(id, match.common_instructions))):
                return _tail_candidate(tail).build_plan(isa)
        return None
    encodings_by_block: dict[int, dict[bytes, Instruction]] = {}

    def encodings_for(block: BasicBlock) -> dict[bytes, Instruction]:
        if index is not None:
            return index.instructions[index.positions[id(block)]]
        key = id(block)
        if key not in encodings_by_block:
            encodings_by_block[key] = _first_by_encoding(block, isa, cache)
        return encodings_by_block[key]

    def instruction_order(block: BasicBlock, encodings: frozenset[bytes]) -> tuple[bytes, ...]:
        return tuple(filter(encodings.__contains__, encodings_for(block)))

    def compute_window(block: BasicBlock, order: tuple[bytes, ...]) -> _OutlineWindow | None:
        encodings = encodings_for(block)
        return _outline_window(block, [encodings[key] for key in order], isa)

    check_window = compute_window if find_window is None else find_window
    candidate = _find_replacement_sites(match, isa, instruction_order, check_window)
    if candidate is None:
        candidate = _best_subset(match, isa, encodings_for, check_window, custom=find_window is not None)
    return candidate.build_plan(isa) if candidate is not None else None


def _contiguous_orders(
    match: BasicBlockMatch, encodings_for: Callable[[BasicBlock], dict[bytes, Instruction]],
) -> Iterator[tuple[list[bytes], int, tuple[BasicBlock, ...]]]:
    """Yield an order, its shortest prefix for this site group, and the sites."""
    successors: dict[int, dict[bytes, bytes]] = {}
    for block in match.blocks:
        indexed = {id(item): key for key, item in encodings_for(block).items() if key in match.encodings}
        following: dict[bytes, bytes] = {}
        successors[id(block)] = following
        previous = None
        for item in block.instructions:
            key = indexed.get(id(item))
            if previous is not None and key is not None:
                following[previous] = key
            previous = key

    for first in encodings_for(match.blocks[0]):
        if first not in match.encodings:
            continue
        pending = [([first], match.blocks)]
        while pending:
            order, blocks = pending.pop()
            minimum = len(order)
            # Coalesce lengths with the same participating sites. Try the
            # longest first, keeping shorter prefixes for safety failures.
            while True:
                groups: dict[bytes, list[BasicBlock]] = {}
                for block in blocks:
                    key = successors[id(block)].get(order[-1])
                    if key is not None:
                        groups.setdefault(key, []).append(block)
                if len(groups) == 1:
                    (key, sites), = groups.items()
                    if len(sites) == len(blocks):
                        order.append(key)
                        continue
                for key, sites in groups.items():
                    if len(sites) >= 2:
                        pending.append((order + [key], tuple(sites)))
                break
            yield order, minimum, blocks


def _best_subset(
    match: BasicBlockMatch, isa: ISA,
    encodings_for: Callable[[BasicBlock], dict[bytes, Instruction]],
    find_window: Callable[[BasicBlock, tuple[bytes, ...]], _OutlineWindow | None],
    *, custom: bool = False, indices: dict[int, subsets.BlockIndex] | None = None,
) -> _OutlineCandidate | None:
    """Rank contiguous intervals, then build and recheck the winning replacement."""
    if len(match.blocks) < 2 or len(match.encodings) < 2:
        return None
    call, ret = isa.call_instruction_length(), isa.ret_instruction_length()
    longest = match.common_length - min(i.length for i in match.common_instructions)
    upper_bound = _outline_savings(longest, len(match.blocks), call, ret)
    if upper_bound <= 0:
        return None

    def build(blocks: tuple[BasicBlock, ...], order: list[bytes], count: int, length: int) -> _OutlineCandidate | None:
        source = encodings_for(blocks[0])
        keys = tuple(order[:count])
        subset = BasicBlockMatch(
            blocks, tuple(source[key] for key in keys), frozenset(keys), length,
            _outline_savings(length, len(blocks), call, ret), is_subset=True,
        )
        return _find_replacement_sites(subset, isa, lambda block, encodings: keys, find_window)

    if indices is None:
        indices = {}
    if not custom:
        possible = 0
        for block in match.blocks:
            if block.containing_function is None:
                continue
            encodings = encodings_for(block)
            if id(block) not in indices:
                indices[id(block)] = subsets.BlockIndex(block, encodings, isa)
            index = indices[id(block)]
            if index.ends is None or any(
                item.address in index.ends for key, item in encodings.items() if key in match.encodings
            ):
                possible += 1
        if possible < 2:
            return None

    registers = isa.outline_registers if isinstance(isa, (RISCV32ISA, RISCV64ISA)) else ()
    best_rank: subsets.Rank | None = None
    winner: tuple[tuple[BasicBlock, ...], list[bytes], int, int] | None = None
    candidate = None
    for order, minimum, blocks in _contiguous_orders(match, encodings_for):
        source = encodings_for(blocks[0])
        length = sum(source[key].length for key in order)
        prefixes = None
        for count in range(len(order), minimum - 1, -1):
            if count < len(order):
                length -= source[order[count]].length
            if count == len(match.encodings):
                continue
            savings = _outline_savings(length, len(blocks), call, ret)
            if savings <= 0 or best_rank is not None and savings < -best_rank[0]:
                break
            if custom:
                # A caller-supplied window checker can depend on the entire order.
                current = build(blocks, order, count, length)
                rank = _match_sort_key(current.match) if current else None
            else:
                if prefixes is None:
                    prefixes = [
                        indices[id(block)].prefixes(order[0], count)
                        for block in blocks if id(block) in indices
                    ]
                rank = subsets.prefix_rank(prefixes, count, length, call, ret, registers)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank = rank
                if custom:
                    candidate = current
                else:
                    winner = blocks, order, count, length
                if -rank[0] == upper_bound:
                    return current if custom else build(blocks, order, count, length)
    return build(*winner) if winner is not None else candidate


def _window_with_skip(
    block: BasicBlock, window: _OutlineWindow | None, length: int, call_length: int, isa: ISA,
) -> _OutlineWindow | None:
    if window is None or block.containing_function is None:
        return None
    start = window.selected[0].address
    resume = start + length
    try:
        skip = isa.make_outline_skip(block.containing_function, start + call_length, resume)
        subsets.check_skip(skip, start + call_length, resume)
    except ValueError:
        return None
    return window if skip is None else replace(window, skip=skip)


def _find_replacement_sites(
    match: BasicBlockMatch,
    isa: "ISA",
    instruction_order: Callable[[BasicBlock, frozenset[bytes]], tuple[bytes, ...]],
    find_window: Callable[[BasicBlock, tuple[bytes, ...]], _OutlineWindow | None],
) -> _OutlineCandidate | None:
    """Try each viable instruction order while preserving template priority."""
    if isinstance(isa, (RISCV32ISA, RISCV64ISA)):
        return _find_riscv_sites(match, isa, instruction_order, find_window)
    call_length = isa.call_instruction_length()
    ret_length = isa.ret_instruction_length()
    per_site_savings = match.common_length - call_length
    if not match.encodings or per_site_savings <= 0:
        return None
    minimum_sites = (match.common_length + ret_length) // per_site_savings + 1
    by_order: dict[tuple[bytes, ...], list[int]] = {}
    encoding_count = len(match.encodings)
    for position, block in enumerate(match.blocks):
        order = instruction_order(block, match.encodings)
        if len(order) == encoding_count:
            by_order.setdefault(order, []).append(position)

    # Reordering can move intervening instructions but never swaps two
    # selected instructions. Each block can therefore participate in only
    # one order, regardless of which site supplies the shared body.
    best_position = len(match.blocks)
    best_savings = 0
    best_sites: list[tuple[int, _OutlineWindow]] = []
    best_body: list[Instruction] = []
    for order, positions in by_order.items():
        if positions[0] >= best_position:
            break
        if len(positions) < minimum_sites:
            continue
        sites = []
        jump_bytes = 0
        for position in positions:
            block = match.blocks[position]
            window = _window_with_skip(block, find_window(block, order), match.common_length, call_length, isa)
            if window is None:
                continue
            if window.skip is not None:
                jump_bytes += window.skip.length
            sites.append((position, window))
        if len(sites) < minimum_sites:
            continue
        savings = _outline_savings(match.common_length, len(sites), call_length, ret_length) - jump_bytes
        if savings <= 0:
            continue
        for site_index, (position, window) in enumerate(sites):
            if position >= best_position:
                break
            adjusted = _adjust_shared_instructions(window.selected, isa)
            if adjusted is not None:
                sites.insert(0, sites.pop(site_index))
                best_position, best_sites, best_body = position, sites, adjusted
                best_savings = savings
                break
    if not best_sites:
        return None
    filtered_match = replace(
        match,
        blocks=tuple(match.blocks[position] for position, _ in best_sites),
        common_instructions=tuple(best_sites[0][1].selected),
        estimated_savings=best_savings,
    )
    return _OutlineCandidate(filtered_match, [window for _, window in best_sites], best_body)


def _find_riscv_sites(
    match: BasicBlockMatch, isa: RISCV32ISA | RISCV64ISA,
    instruction_order: Callable[[BasicBlock, frozenset[bytes]], tuple[bytes, ...]],
    find_window: Callable[[BasicBlock, tuple[bytes, ...]], _OutlineWindow | None],
) -> _OutlineCandidate | None:
    """Maximize savings from sites sharing both an instruction order and a link."""
    call = isa.call_instruction_length()
    cost = match.common_length + isa.ret_instruction_length()
    per_site = match.common_length - call
    if not match.encodings or per_site <= 0:
        return None
    by_order: dict[tuple[bytes, ...], list[tuple[BasicBlock, _OutlineWindow]]] = {}
    for block in match.blocks:
        order = instruction_order(block, match.encodings)
        if len(order) != len(match.encodings):
            continue
        window = _window_with_skip(block, find_window(block, order), match.common_length, call, isa)
        if window is not None:
            by_order.setdefault(order, []).append((block, window))

    best = None
    best_savings = 0
    for sites in by_order.values():
        if per_site * len(sites) - cost <= best_savings:
            continue
        costs = [(w.links, w.skip.length if w.skip else 0) for _, w in sites]
        link, savings = subsets.best_link(isa.outline_registers, costs, per_site, cost)
        if savings > best_savings:
            group = [(b, w) for b, w in sites if w.links & (1 << link)]
            windows = [w for _, w in group]
            body = windows[0].selected
            filtered = replace(match, blocks=tuple(b for b, _ in group),
                               common_instructions=tuple(body), estimated_savings=savings)
            best = _OutlineCandidate(filtered, windows, body.copy(), link)
            best_savings = savings
    return best


def find_indices(
    basic_block: BasicBlock,
    instructions_to_find: list[Instruction] | tuple[Instruction, ...],
) -> list[int]:
    """Return the indices of the given instruction objects in ``basic_block``."""
    return [
        index
        for index, instruction in enumerate(basic_block.instructions)
        if any(instruction is target for target in instructions_to_find)
    ]


def convert_basic_block_to_given_instruction_order_and_minimize_instruction_distance(
    basic_block: BasicBlock,
    instructions_to_move: list[Instruction],
    target_instruction_order: list[Instruction],
    isa: "ISA | None" = None,
) -> tuple[BasicBlock, int] | None:
    """Move the selected subsequence together without crossing dependencies."""
    target_ids = [id(instruction) for instruction in target_instruction_order]
    targets = set(target_ids)
    if not target_ids or len(targets) != len(target_ids):
        return None
    if {id(instruction) for instruction in instructions_to_move} != targets:
        return None

    items = basic_block.instructions
    indices = [index for index, item in enumerate(items) if id(item) in targets]
    if [id(items[index]) for index in indices] != target_ids:
        return None
    reordered = _reorder_window(items, indices, target_instruction_order, isa)
    if reordered is None:
        return None
    if reordered is items:
        reordered = items.copy()
    return _clone_block_with_instructions(basic_block, reordered), indices[0]


def _dependency_keys(states: list[StateSpace]) -> Iterator[StateSpace | str]:
    """Alias every access in a memory space, retaining widths in the IR."""
    for state in states:
        yield state.name if state.kind is StateSpaceKind.MEMORY else state


def _conflicts(
    instruction: Instruction, writes: set[StateSpace | str], reads: set[StateSpace | str],
) -> bool:
    if not writes.isdisjoint(_dependency_keys(instruction.depends_on)):
        return True
    return any(key in writes or key in reads for key in _dependency_keys(instruction.modifies))


def _reorder_window(
    items: list[Instruction], indices: list[int], selected: list[Instruction], isa: ISA | None,
    *, conflicts: tuple[int, ...] | None = None,
) -> list[Instruction] | None:
    first, last = indices[0], indices[-1]
    if last - first + 1 == len(selected):
        return items
    if conflicts is not None:
        targets = sum(1 << index for index in indices)
        gap_mask = ((1 << (last + 1)) - (1 << first)) & ~targets
        if any(conflicts[index] & gap_mask for index in indices):
            return None
        return items[:first] + selected + [
            items[index] for index in range(first + 1, last) if gap_mask & (1 << index)
        ] + items[last + 1:]
    targets = set(indices)
    gaps: list[Instruction] = []
    gap_writes: set[StateSpace | str] = set()
    gap_reads: set[StateSpace | str] = set()
    # Every gap stays after the selected subsequence, so a later selected
    # instruction must be able to cross every gap seen up to that point.
    for index in range(first + 1, last + 1):
        instruction = items[index]
        if index in targets:
            if gaps and (
                not _can_reorder(instruction, isa)
                or _conflicts(instruction, gap_writes, gap_reads)
            ):
                return None
        else:
            if not _can_reorder(instruction, isa):
                return None
            gaps.append(instruction)
            gap_writes.update(_dependency_keys(instruction.modifies))
            gap_reads.update(_dependency_keys(instruction.depends_on))

    return items[:first] + selected + gaps + items[last + 1:]


def _can_reorder(instruction: Instruction, isa: "ISA | None") -> bool:
    return not _is_non_fallthrough(instruction) and (
        isa is None or isa.can_reorder_across(instruction)
    )


def can_swap_instruction(
    group_to_move: list[Instruction], to_swap_with: Instruction,
    isa: "ISA | None" = None,
) -> bool:
    """Return whether two instruction groups can be reordered safely."""
    if not _can_reorder(to_swap_with, isa) or any(
        not _can_reorder(instruction, isa) for instruction in group_to_move
    ):
        return False

    writes = set(_dependency_keys(to_swap_with.modifies))
    reads = set(_dependency_keys(to_swap_with.depends_on))
    return not any(_conflicts(instruction, writes, reads) for instruction in group_to_move)


def _select_plans(
    matches: list[BasicBlockMatch],
    isa: "ISA",
    index: _InstructionIndex,
) -> list[_ReplacementPlan]:
    """Choose non-overlapping matches and build their replacement plans."""
    from isa import X86_64ISA

    conflicts = _prepare_window_conflicts(matches, isa, index)
    check_regions = isa.outline_region_checker() if isinstance(isa, X86_64ISA) else None
    check_region = isa.can_outline_region
    riscv = isinstance(isa, (RISCV32ISA, RISCV64ISA))
    if riscv:
        check_region = isa.indexed_outline_checker()
        isa.prepare_outline_liveness(
            block.containing_function for match in matches for block in match.blocks
            if block.containing_function is not None
        )
    batch_end = 0
    safety: dict[tuple[int, tuple[bytes, ...]], bool] = {}

    order_ids: dict[tuple[bytes, ...], int] = {}
    block_orders = {
        id(block): order_ids.setdefault(tuple(encodings), len(order_ids))
        for block, encodings in zip(index.blocks, index.instructions, strict=True)
    }
    orders = tuple(order_ids)

    @lru_cache(maxsize=_OUTLINE_WINDOW_CACHE_SIZE)
    def shared_order(order_id: int, encodings: frozenset[bytes]) -> tuple[bytes, ...]:
        return tuple(filter(encodings.__contains__, orders[order_id]))

    def instruction_order(block: BasicBlock, encodings: frozenset[bytes]) -> tuple[bytes, ...]:
        return shared_order(block_orders[id(block)], encodings)

    @lru_cache(maxsize=4096)
    def instruction_positions(position: int) -> dict[int, int]:
        return {id(item): offset for offset, item in enumerate(index.blocks[position].instructions)}

    def compute_window(position: int, order: tuple[bytes, ...]) -> _OutlineWindow | None:
        encodings = index.instructions[position]
        return _reordered_window(
            index.blocks[position], [encodings[key] for key in order], isa,
            positions=instruction_positions(position),
            conflicts=conflicts.get(position),
        )

    reordered_window = lru_cache(maxsize=_OUTLINE_WINDOW_CACHE_SIZE)(compute_window)

    def checked_window(position: int, order: tuple[bytes, ...]) -> _OutlineWindow | None:
        window = compute_window(position, order)
        block = index.blocks[position]
        if window is None:
            return None
        result = check_region(block.containing_function, block, window.instructions, window.start, len(window.selected))
        if not result:
            return None
        return replace(window, links=result) if riscv else window

    cached_window = lru_cache(maxsize=_OUTLINE_WINDOW_CACHE_SIZE)(checked_window)

    def find_window(block: BasicBlock, order: tuple[bytes, ...]) -> _OutlineWindow | None:
        position = index.positions[id(block)]
        if check_regions is None:
            return cached_window(position, order)
        window = reordered_window(position, order)
        if window is None:
            return None
        key = position, order
        if key not in safety:
            if len(safety) >= _OUTLINE_WINDOW_CACHE_SIZE:
                safety.clear()
            safety[key] = check_region(
                block.containing_function, block, window.instructions, window.start, len(window.selected),
            )
        return window if safety[key] else None

    selected: list[_OutlineCandidate] = []
    deferred: list[_OutlineCandidate] = []
    failed: list[BasicBlockMatch] = []
    tails: list[BasicBlockMatch] = []
    used: set[int] = set()
    for offset, match in enumerate(matches):
        if match.is_tail:
            tails.append(match)
            continue
        if any(id(block) in used for block in match.blocks):
            continue
        if check_regions is not None and offset >= batch_end:
            batch_end, keys = _lookahead_stack_windows(matches, index, isa, used, offset, instruction_order)
            pending = {}
            for position, order in keys:
                if (position, order) in safety:
                    continue
                window = reordered_window(position, order)
                if window is not None:
                    pending[position, order] = (
                        index.blocks[position], window.instructions, window.start, len(window.selected),
                    )
            if len(safety) + len(pending) > _OUTLINE_WINDOW_CACHE_SIZE:
                safety.clear()
            safety.update(zip(pending, check_regions(tuple(pending.values())), strict=True))
        plan = _find_replacement_sites(match, isa, instruction_order, find_window)
        if plan is None:
            failed.append(match)
            continue
        if len(plan.match.blocks) < len(match.blocks):
            # Sites blocked by a dependency can still share a contiguous
            # subset. The fallback filters out all blocks claimed above it.
            deferred.append(plan)
            failed.append(match)
            continue
        selected.append(plan)
        used.update(id(block) for block in plan.match.blocks)

    deferred.sort(key=lambda plan: plan.match.estimated_savings, reverse=True)
    for plan in deferred:
        if any(id(block) in used for block in plan.match.blocks):
            continue
        selected.append(plan)
        used.update(id(block) for block in plan.match.blocks)

    # Preserve all existing selections. Only unclaimed blocks participate
    # in fallback, ranked by the savings after filtering unsafe sites.
    def encodings_for(block: BasicBlock) -> dict[bytes, Instruction]:
        return index.instructions[index.positions[id(block)]]

    # Many failed intersections compete with the same tail. Reuse the
    # block analysis only while the input graph and all encodings are fixed.
    indices: dict[int, subsets.BlockIndex] = {}
    fallback = []
    for match in failed:
        remaining = tuple(block for block in match.blocks if id(block) not in used)
        candidate = _best_subset(replace(match, blocks=remaining), isa, encodings_for, find_window, indices=indices)
        if candidate is not None:
            fallback.append(candidate)
    for candidate in sorted(fallback, key=lambda item: _match_sort_key(item.match)):
        if not any(id(block) in used for block in candidate.match.blocks):
            selected.append(candidate)
            used.update(id(block) for block in candidate.match.blocks)
    if tails:
        # Each block belongs to at most one tail group. Compare that
        # group against all the calls it would displace, including subsets.
        owners = {id(b): (i, window) for i, c in enumerate(selected)
                  for b, window in zip(c.match.blocks, c.windows, strict=True)}
        displaced: set[int] = set()
        for tail in tails:
            overlap = set()
            count = len(tail.common_instructions) + 1
            for b in tail.blocks:
                if id(b) not in owners:
                    continue
                i, window = owners[id(b)]
                if i in displaced:
                    continue
                # A skip after a call pins the continuation. The unchanged
                # suffix can independently host or branch to a shared tail.
                if (window.skip is None or window.start + len(window.selected) > len(b.instructions) - count
                        or any(a is not b_item for a, b_item in zip(
                            window.instructions[-count:], b.instructions[-count:], strict=True))):
                    overlap.add(i)
            if tail.estimated_savings > sum(selected[i].match.estimated_savings for i in overlap):
                displaced.update(overlap)
                selected.append(_tail_candidate(tail))
        selected = [c for i, c in enumerate(selected) if i not in displaced]
    return [candidate.build_plan(isa) for candidate in selected]


def _lookahead_stack_windows(
    matches: list[BasicBlockMatch], index: _InstructionIndex, isa: "ISA",
    used: set[int], start: int,
    instruction_order: Callable[[BasicBlock, frozenset[bytes]], tuple[bytes, ...]],
) -> tuple[int, dict[tuple[int, tuple[bytes, ...]], None]]:
    """Collect a bounded set of windows without committing any source sites."""
    keys: dict[tuple[int, tuple[bytes, ...]], None] = {}
    call_length = isa.call_instruction_length()
    ret_length = isa.ret_instruction_length()
    budget = _GPU_STACK_LOOKAHEAD
    for offset in range(start, len(matches)):
        match = matches[offset]
        if len(match.blocks) > budget:
            # A single oversized match uses the ordinary on-demand checker.
            return max(start + 1, offset), keys
        budget -= len(match.blocks)
        if any(id(block) in used for block in match.blocks):
            continue
        by_order: dict[tuple[bytes, ...], list[int]] = {}
        for block in match.blocks:
            position = index.positions[id(block)]
            order = instruction_order(block, match.encodings)
            if len(order) == len(match.encodings):
                by_order.setdefault(order, []).append(position)
        for order, positions in by_order.items():
            if _outline_savings(match.common_length, len(positions), call_length, ret_length) > 0:
                keys.update(dict.fromkeys((position, order) for position in positions))
    return len(matches), keys


def _prepare_window_conflicts(
    matches: list[BasicBlockMatch], isa: ISA, index: _InstructionIndex,
) -> dict[int, tuple[int, ...]]:
    """Compute reusable dependencies for blocks considered by many matches."""
    import gpu

    if len(matches) < 64 or (isinstance(isa, MIPS32ISA) and gpu.backend_name() != "vulkan") or not gpu.available():
        return {}
    eligible = [position for position, block in enumerate(index.blocks) if 8 <= len(block.instructions) <= 64]
    if sum(match.block_count for match in matches) >= 16 * len(index.blocks):
        # Packing each eligible block once costs less than counting it across
        # thousands of overlapping source lists.
        positions = eligible
    else:
        by_block = {id(index.blocks[position]): position for position in eligible}
        visits = Counter(
            position for match in matches for block in match.blocks
            if (position := by_block.get(id(block))) is not None
        )
        positions = [position for position, count in visits.items() if count >= 4]
    if sum(len(index.blocks[position].instructions) for position in positions) < _GPU_MIN_WINDOW_INSTRUCTIONS:
        return {}

    rows = array("Q")
    ranges = {}
    for position in positions:
        instructions = index.blocks[position].instructions
        barriers = [not _can_reorder(instruction, isa) for instruction in instructions]
        # The device rejects a crossing involving a barrier before looking at
        # state, so its ABI clobbers need no bit positions.
        state_ids = dict.fromkeys(
            key for instruction, barrier in zip(instructions, barriers, strict=True) if not barrier
            for states in (instruction.modifies, instruction.depends_on) for key in _dependency_keys(states)
        )
        if len(state_ids) > 64:
            continue
        bits = {key: 1 << number for number, key in enumerate(state_ids)}
        start = len(rows) // 4
        for offset, (instruction, barrier) in enumerate(zip(instructions, barriers, strict=True)):
            if barrier:
                rows.extend((offset, 1, 0, 0))
                continue
            reads = 0
            for key in _dependency_keys(instruction.depends_on):
                reads |= bits[key]
            writes = 0
            for key in _dependency_keys(instruction.modifies):
                writes |= bits[key]
            rows.extend((offset, 0, reads, writes))
        ranges[position] = (start, len(rows) // 4)
    try:
        masks = gpu.outline_conflicts(rows)
    except gpu.BackendError as exc:
        gpu.fail_on_fallback(exc)
        return {}
    return {position: masks[start:end] for position, (start, end) in ranges.items()}


def _outline_window(
    block: BasicBlock, selected: list[Instruction], isa: "ISA",
) -> _OutlineWindow | None:
    window = _reordered_window(block, selected, isa)
    if window is None:
        return None
    args = block.containing_function, block, window.instructions, window.start, len(selected)
    if isinstance(isa, (RISCV32ISA, RISCV64ISA)):
        links = isa.outline_link_mask(*args)
        return replace(window, links=links) if links else None
    return window if isa.can_outline_region(*args) else None


def _reordered_window(
    block: BasicBlock, selected: list[Instruction], isa: "ISA",
    *, positions: dict[int, int] | None = None, conflicts: tuple[int, ...] | None = None,
) -> _OutlineWindow | None:
    function = block.containing_function
    if function is None:
        return None
    if positions is None:
        converted = convert_basic_block_to_given_instruction_order_and_minimize_instruction_distance(
            block, selected, selected, isa,
        )
        if converted is None:
            return None
        reordered, start = converted
        instructions = reordered.instructions
    else:
        # The indexed order is the order in which these instructions already
        # appear in the block. Only the intervening instructions can move.
        indices = [positions[id(item)] for item in selected]
        start = indices[0]
        instructions = _reorder_window(block.instructions, indices, selected, isa, conflicts=conflicts)
        if instructions is None:
            return None
    return _OutlineWindow(instructions, start, selected)


def _make_replacement(
    block: BasicBlock, window: _OutlineWindow, shared: BasicBlock, call: Instruction,
) -> _BlockReplacement:
    start, selected = window.start, window.selected
    call.outline_target = shared
    instructions = (
        window.instructions[:start]
        + [call]
        + window.instructions[start + len(selected):]
    )
    return _BlockReplacement(
        original=block,
        instructions=instructions,
        call=call,
        window_start=start,
        removed_addresses=tuple(instruction.address for instruction in selected),
        replaced_first_address=selected[0].address,
        skip=window.skip,
        tail=call.type is InstructionType.BRANCH,
    )


def _adjust_shared_instructions(
    instructions: list[Instruction], isa: "ISA",
) -> list[Instruction] | None:
    adjusted: list[Instruction] = []
    for instruction in instructions:
        try:
            moved = isa.add_extra_stack_space(instruction, isa.pointer_size)
        except ValueError:
            return None
        if moved.length != instruction.length:
            return None
        adjusted.append(moved)
    return adjusted


def _layout_functions(
    plans: list[_ReplacementPlan], isa: "ISA", cache: dict[int, _FunctionLayout],
) -> tuple[dict[int, _FunctionLayout] | None, Function | None]:
    functions: dict[int, tuple[Function, dict[int, _BlockReplacement]]] = {}
    for plan in plans:
        for replacement in plan.replacements:
            function = replacement.original.containing_function
            if function is None:
                return None, None
            function_id = id(function)
            if function_id not in functions:
                functions[function_id] = function, {}
            functions[function_id][1][id(replacement.call)] = replacement

    for function_id in cache.keys() - functions.keys():
        del cache[function_id]

    layouts: dict[int, _FunctionLayout] = {}
    for function_id, (function, replacements) in functions.items():
        # Dropping a plan affects only the functions containing its sites.
        signature = tuple(replacements.values())
        cached = cache.get(function_id)
        if cached is not None and cached.replacements == signature:
            layouts[function_id] = cached
            continue
        layout = _layout_function(function, replacements, isa)
        if layout is None:
            LOGGER.debug(
                "outliner cannot regenerate function %s", function.name
            )
            return None, function
        cache[function_id] = layout
        layouts[function_id] = layout
    return layouts, None


def _can_defer_branch(isa: ISA, item: Instruction, function: Function) -> bool:
    """Can a second placement attempt use a forward label in this layout?"""
    if (not isinstance(isa, X86ISA) or item.type is not InstructionType.BRANCH
            or item.context_dependent or not item.flows_to):
        return False
    target = item.flows_to[0]
    return (target.kind is AddressKind.ABSOLUTE
            and item.address < target.value < function.start_address + function.length)


def _layout_function(
    function: Function,
    replacements: dict[int, _BlockReplacement],
    isa: "ISA",
) -> _FunctionLayout | None:
    layouts: list[_BlockLayout] = []
    old_to_new: dict[int, Instruction] = {}
    branches: list[tuple[Instruction, _BlockLayout, int]] = []
    call_sites: list[tuple[_BlockLayout, int]] = []
    gaps: list[tuple[int, int]] = []
    removed: set[int] = set()
    address = function.start_address

    calls = {id(r.original): r for r in replacements.values() if not r.tail}
    tails = {id(r.original): r for r in replacements.values() if r.tail}
    for block in function.basic_blocks:
        call = calls.get(id(block))
        tail = tails.get(id(block))
        items = block.instructions if call is None else call.instructions
        if tail is not None:
            items = items[:-len(tail.removed_addresses)] + [tail.call]
        instructions: list[Instruction] = []
        block_layout = _BlockLayout(block=block, instructions=instructions, start_address=address)
        layouts.append(block_layout)
        for instruction in items:
            replacement = replacements.get(id(instruction))
            if replacement is not None:
                removed.update(replacement.removed_addresses)
                new_instruction = replace(
                    instruction,
                    address=address,
                    flows_from=[],
                    flows_to=[],
                )
                old_to_new[replacement.replaced_first_address] = new_instruction
                if instruction.outline_target is not None:
                    call_sites.append((block_layout, len(instructions)))
            else:
                try:
                    new_instruction = _relocate(isa, instruction, address)
                except ValueError:
                    # A forward branch can reach the new label even when
                    # the old label is out of range. Reserve its width only.
                    if _can_defer_branch(isa, instruction, function):
                        new_instruction = Instruction(b"", instruction.type, instruction.length, address)
                    else:
                        LOGGER.debug(
                            "outliner cannot relocate %s at %#x to %#x",
                            instruction.original_data.hex(),
                            instruction.address,
                            address,
                        )
                        return None
                if new_instruction.length != instruction.length:
                    LOGGER.debug(
                        "outliner relocation changes length for %s at %#x",
                        instruction.original_data.hex(),
                        instruction.address,
                    )
                    return None
                old_to_new[instruction.address] = new_instruction
                if instruction.type in (InstructionType.BRANCH, InstructionType.CALL) and instruction.flows_to:
                    if instruction.flows_to[0].kind is AddressKind.ABSOLUTE:
                        branches.append((instruction, block_layout, len(instructions)))
            instructions.append(new_instruction)
            address += new_instruction.length
            if replacement is not None and instruction is replacement.call and replacement.skip is not None:
                skip = replacement.skip
                if skip.address != address or not isa.can_encode(skip, address):
                    return None
                instructions.append(skip)
                resume = skip.flows_to[0].value
                gaps.append((address + skip.length, resume))
                address = resume
                # The jump ends this block. A window at the block's end
                # already has a separate successor in the original CFG.
                if instruction is not items[-1]:
                    instructions = []
                    suffix = BasicBlock(Address.absolute(resume), function)
                    block_layout = _BlockLayout(suffix, instructions, resume)
                    layouts.append(block_layout)

        if tail is not None and block is not function.basic_blocks[-1]:
            # A non-linking transfer already skips this gap. Keep every
            # subsequent block at its old PC, including calls and labels.
            end = block.instructions[-1].address + block.instructions[-1].length
            if address > end:
                return None
            if address < end:
                gaps.append((address, end))
                address = end

    for old_instruction, block_layout, index in branches:
        target = old_instruction.flows_to[0]
        new_target = old_to_new.get(target.value)
        new_instruction = block_layout.instructions[index]
        if new_target is None:
            if target.value in removed or not new_instruction.original_data:
                # A branch into the middle of an outlined window cannot be
                # preserved by replacing the window with one call.
                LOGGER.debug(
                    "outliner branch at %#x targets removed %#x",
                    old_instruction.address,
                    target.value,
                )
                return None
            continue

        try:
            dest = Address.absolute(new_target.address)
            if new_instruction.original_data:
                patched = isa.set_instruction_target(new_instruction, dest)
            else:
                # Reverse the order of the two operations. The ISA must
                # still approve the move from the original source PC.
                redirected = isa.set_instruction_target(old_instruction, dest)
                patched = _relocate(isa, redirected, new_instruction.address)
                if patched.length != old_instruction.length:
                    return None
                old_to_new[old_instruction.address] = patched
        except ValueError:
            LOGGER.debug(
                "outliner cannot retarget %s at %#x from %#x to %#x",
                old_instruction.original_data.hex(),
                old_instruction.address,
                target.value,
                new_target.address,
            )
            return None
        block_layout.instructions[index] = patched

    new_end = address
    if new_end > function.start_address + function.length:
        LOGGER.debug(
            "outliner grows function %s from %#x to %#x bytes",
            function.name,
            function.length,
            new_end - function.start_address,
        )
        return None
    return _FunctionLayout(
        function=function,
        blocks=layouts,
        rewrite=FunctionRewrite(
            function.start_address, new_end, function.start_address + function.length, gaps=tuple(gaps),
        ),
        old_to_new=old_to_new,
        replacements=tuple(replacements.values()),
        call_sites=call_sites,
    )


def _modified_ranges(
    layouts: dict[int, _FunctionLayout],
    placements: list[_Placement],
) -> list[FreeSpace]:
    """Return the live code ranges rewritten by outlining."""
    ranges: list[FreeSpace] = []
    for layout in layouts.values():
        for start, end in layout.rewrite.live_ranges():
            ranges.append(FreeSpace(Address.absolute(start), end - start, f"outlined function {layout.function.name}"))
    for placement in placements:
        if placement.plan.retained is not None:
            continue
        size = sum(
            instruction.length
            for instruction in placement.block.instructions
        )
        if size > 0:
            ranges.append(
                FreeSpace(
                    placement.block.start_location,
                    size,
                    "outlined shared block",
                )
            )
    ranges.sort(key=lambda item: item.start.value)
    return ranges


def _collect_free_space(
    layouts: dict[int, _FunctionLayout],
) -> list[FreeSpace]:
    """Return unused tails and ranges skipped by unconditional jumps."""
    return [
        FreeSpace(Address.absolute(start), end - start, f"outlined function {layout.function.name}")
        for layout in layouts.values()
        for start, end in layout.rewrite.freed_ranges()
    ]


def _place_targets(
    plans: list[_ReplacementPlan],
    layouts: dict[int, _FunctionLayout],
    free_space: list[FreeSpace],
    isa: "ISA",
) -> tuple[list[_Placement], _ReplacementPlan | None]:
    call_sites = _call_sites(layouts)
    placements: list[_Placement] = []
    ranges = list(free_space)

    for plan in sorted(plans, key=lambda item: (item.match.is_subset, -item.extracted_length)):
        anchor = plan.retained
        if anchor is not None:
            layout = layouts.get(id(anchor.containing_function))
            if layout is not None and any(
                (moved := layout.old_to_new.get(item.address)) is None
                or moved.address != item.address or moved.original_data != item.original_data
                for item in anchor.instructions[-1 - len(plan.extracted_instructions):]
            ):
                return placements, plan
        placement = _try_place(
            plan, call_sites.get(id(plan.extracted), []), ranges, isa
        )
        if placement is None:
            return placements, plan
        placements.append(placement)
        ranges = placement.free_space

    return placements, None


def _try_place(
    plan: _ReplacementPlan,
    call_sites: list[tuple[_BlockLayout, int, Instruction]],
    free_space: list[FreeSpace],
    isa: "ISA",
) -> _Placement | None:
    from isa import X86_64ISA

    if not call_sites:
        return None

    # A candidate must be reachable from both endpoints before the encoder
    # checks all of the sites and relocates the shared body.
    first = min(call_sites, key=lambda site: site[2].address)
    last = max(call_sites, key=lambda site: site[2].address)
    bounds = isa.outline_call_target_bounds(first[2].address, last[2].address)
    if bounds is not None and bounds[0] > bounds[1]:
        return None
    checks = [first]
    if last is not first:
        checks.append(last)
    checks.extend(site for site in call_sites if site is not first and site is not last)

    needed = plan.target_size(isa)
    candidates: list[tuple[int, int, int]] = []
    anchor = plan.retained
    reachable = None
    # x86-64 JMP rel32 has the same reach as CALL rel32 and covers
    # JMP rel8 as well. Other ISAs may encode tail branches differently.
    if anchor is None and (not plan.match.is_tail or isinstance(isa, X86_64ISA)):
        for _, _, transfer in checks:
            cover = isa.outline_call_target_intervals(transfer.address, transfer.address)
            if cover is None:
                continue
            reachable = cover if reachable is None else _intersect_intervals(reachable, cover)
            if not reachable:
                return None
    if anchor is not None:
        candidates.append((needed, anchor.instructions[-1 - len(plan.extracted_instructions)].address, -1))
    body = plan.extracted_instructions
    if plan.match.tail is not None:
        body = [*body, plan.match.tail.exit]
    for index, free in enumerate(free_space if anchor is None else ()):
        if free.size < needed:
            continue
        start = free.start.value
        end_start = start + free.size - needed
        spans = ((start, end_start),)
        if reachable is not None:
            spans = _intersect_intervals(spans, reachable)
        for lo, hi in spans:
            for address in isa.outline_body_starts(body, lo, hi, bounds):
                candidates.append((free.size, address, index))
    candidates.sort(key=lambda item: (item[0], item[1]))

    for _, address, index in candidates:
        destination = Address.absolute(address)
        patches: list[tuple[_BlockLayout, int, Instruction]] = []
        try:
            for block_layout, position, call in checks:
                if plan.match.is_tail:
                    patched = tail_merger.branch_to(isa, call, destination)
                else:
                    patched = isa.set_instruction_target(call, destination)
                patches.append((block_layout, position, patched))
        except ValueError:
            continue

        try:
            if plan.match.is_tail:
                relocated = tail_merger.shared_instructions(
                    plan.match.blocks, len(plan.extracted_instructions) + 1, address, isa,
                )
            else:
                relocated = []
                current = address
                for instruction in plan.extracted_instructions:
                    moved = _relocate(isa, instruction, current)
                    if moved.length != instruction.length:
                        raise ValueError("relocation changed instruction width")
                    relocated.append(moved)
                    current += moved.length
                return_instruction = isa.make_return_for_call(patches[0][2])
                return_instruction.address = current
                relocated.append(return_instruction)
        except ValueError:
            continue
        if sum(i.length for i in relocated) != needed:
            continue

        target = BasicBlock(
            start_location=Address.absolute(address),
            containing_function=None,
            instructions=relocated,
        )
        patches = [
            (block_layout, position, replace(patched, outline_target=target))
            for block_layout, position, patched in patches
        ]
        return _Placement(
            plan=plan,
            block=target,
            patches=patches,
            free_space=free_space if anchor is not None else _reserve_range(free_space, index, address, needed),
        )
    return None


def _reserve_range(
    free_space: list[FreeSpace], index: int, address: int, size: int
) -> list[FreeSpace]:
    ranges = list(free_space)
    free = ranges.pop(index)
    start = free.start.value
    end = start + free.size
    if address > start:
        ranges.append(
            FreeSpace(
                Address.absolute(start), address - start, free.diagnostic
            )
        )
    if address + size < end:
        ranges.append(
            FreeSpace(
                Address.absolute(address + size),
                end - (address + size),
                free.diagnostic,
            )
        )
    return ranges


def _call_sites(
    layouts: dict[int, _FunctionLayout],
) -> dict[int, list[tuple[_BlockLayout, int, Instruction]]]:
    sites: dict[int, list[tuple[_BlockLayout, int, Instruction]]] = {}
    for layout in layouts.values():
        for block_layout, index in layout.call_sites:
            instruction = block_layout.instructions[index]
            sites.setdefault(id(instruction.outline_target), []).append((block_layout, index, instruction))
    return sites


def _apply_placements(placements: list[_Placement]) -> None:
    for placement in placements:
        for block_layout, index, patched in placement.patches:
            block_layout.instructions[index] = patched


def _finalize_layouts(layouts: dict[int, _FunctionLayout]) -> None:
    for layout in layouts.values():
        instructions = [
            instruction
            for block_layout in layout.blocks
            for instruction in block_layout.instructions
        ]
        by_address = {
            instruction.address: instruction for instruction in instructions
        }
        for old, item in layout.old_to_new.items():
            layout.old_to_new[old] = by_address[item.address]
        for instruction in instructions:
            instruction.flows_from = []

        outgoing: list[Reference] = []
        for instruction in instructions:
            source = Address.absolute(instruction.address)
            for target in instruction.flows_to:
                if (
                    target.kind is AddressKind.ABSOLUTE
                    and target.value in by_address
                ):
                    target_instruction = by_address[target.value]
                    if source not in target_instruction.flows_from:
                        target_instruction.flows_from.append(source)
                else:
                    reference = Reference(source, target)
                    if reference not in outgoing:
                        outgoing.append(reference)
        layout.function.outgoing_references = outgoing


def _finalize_extracted_blocks(
    placements: list[_Placement],
) -> None:
    for placement in placements:
        block = placement.block
        by_address = {
            instruction.address: instruction for instruction in block.instructions
        }
        for instruction in block.instructions:
            instruction.flows_from = []
        for instruction in block.instructions:
            source = Address.absolute(instruction.address)
            for target in instruction.flows_to:
                if (
                    target.kind is AddressKind.ABSOLUTE
                    and target.value in by_address
                ):
                    target_instruction = by_address[target.value]
                    if source not in target_instruction.flows_from:
                        target_instruction.flows_from.append(source)

        if not block.instructions:
            continue
        first = block.instructions[0]
        for _, _, call in placement.patches:
            source = Address.absolute(call.address)
            if source not in first.flows_from:
                first.flows_from.append(source)


def _write_layouts(
    binary: "Binary",
    layouts: dict[int, _FunctionLayout],
    placements: list[_Placement],
) -> None:
    for layout in layouts.values():
        for block_layout in layout.blocks:
            data = b"".join(
                instruction.original_data
                for instruction in block_layout.instructions
            )
            binary.write(block_layout.start_address, data)

    for placement in placements:
        if placement.plan.retained is not None:
            continue
        data = b"".join(
            instruction.original_data
            for instruction in placement.block.instructions
        )
        binary.write(placement.block.start_location.value, data)


def _update_incoming_references(
    uplifter: "Uplifter", layouts: dict[int, _FunctionLayout], placements: list[_Placement],
) -> None:
    old_to_new_address: dict[int, int] = {}
    for layout in layouts.values():
        for old_address, new_instruction in layout.old_to_new.items():
            old_to_new_address[old_address] = new_instruction.address

    for placement in placements:
        exit_item = placement.block.instructions[-1]
        if placement.plan.match.is_tail and exit_item.type is InstructionType.BRANCH:
            for replacement in placement.plan.replacements:
                old_to_new_address[replacement.removed_addresses[-1]] = exit_item.address

    for function in uplifter.function_map.values():
        updated: list[Reference] = []
        for reference in function.incoming_references:
            if (
                reference.from_.kind is AddressKind.ABSOLUTE
                and reference.from_.value in old_to_new_address
            ):
                updated.append(
                    Reference(
                        Address.absolute(
                            old_to_new_address[reference.from_.value]
                        ),
                        reference.to,
                    )
                )
            else:
                updated.append(reference)
        function.incoming_references = list(dict.fromkeys(updated))


def _commit_layouts(
    layouts: dict[int, _FunctionLayout],
    plans: list[_ReplacementPlan],
) -> None:
    for layout in layouts.values():
        layout.function.basic_blocks = [block.block for block in layout.blocks]
        for block_layout in layout.blocks:
            block_layout.block.instructions = block_layout.instructions
            block_layout.block.start_location = Address.absolute(
                block_layout.start_address
            )
    for plan in plans:
        for replacement in plan.replacements:
            replacement.original.used_for_outlining = True


def _attach_retained_tails(placements: list[_Placement]) -> None:
    """Make each newly targeted suffix a leader in its original function."""
    for placement in placements:
        anchor = placement.plan.retained
        if anchor is None:
            continue
        owner = anchor.containing_function
        assert owner is not None
        target = placement.block
        # A simultaneous call extraction may have split the original block.
        index = next(i for i, block in enumerate(owner.basic_blocks)
                     if block.instructions[-1].address == target.instructions[-1].address)
        block = owner.basic_blocks[index]
        count = len(target.instructions)
        target.instructions = block.instructions[-count:]
        target.containing_function = owner
        target.used_for_outlining = True
        placement.plan.retained = target
        prefix = block.instructions[:-count]
        owner.basic_blocks[index:index + 1] = [replace(block, instructions=prefix), target] if prefix else [target]
        first = target.instructions[0]
        for source_block, _, jump in placement.patches:
            source = Address.absolute(jump.address)
            if source not in first.flows_from:
                first.flows_from.append(source)
            if source_block.block.containing_function is not owner:
                owner.incoming_references.append(Reference(source, target.start_location))


def _clone_block(block_layout: _BlockLayout) -> BasicBlock:
    return BasicBlock(
        start_location=Address.absolute(block_layout.start_address),
        containing_function=block_layout.block.containing_function,
        instructions=list(block_layout.instructions),
        used_for_outlining=True,
    )


def _modified_block_ids(plans: list[_ReplacementPlan]) -> set[int]:
    return {
        id(replacement.original)
        for plan in plans
        for replacement in plan.replacements
    }


def _build_instruction_index(
    functions: list[Function],
    isa: "ISA",
    cache: dict[int, bytes | None] | None = None,
) -> _InstructionIndex:
    """Index every outlinable instruction by its position-invariant encoding."""
    index = _InstructionIndex()
    signature_ids: dict[frozenset[bytes], int] = {}
    for function in functions:
        for block in function.basic_blocks:
            position = len(index.blocks)
            index.positions[id(block)] = position
            index.blocks.append(block)
            instructions = _first_by_encoding(block, isa, cache)
            index.instructions.append(instructions)
            signature = frozenset(instructions)
            signature_id = signature_ids.get(signature)
            if signature_id is None:
                signature_id = len(index.signatures)
                signature_ids[signature] = signature_id
                index.signatures.append(signature)
                index.signature_blocks.append([])
                for encoding, instruction in instructions.items():
                    index.postings.setdefault(encoding, set()).add(signature_id)
                    index.lengths.setdefault(encoding, instruction.length)
            index.block_signatures.append(signature_id)
            index.signature_blocks[signature_id].append(position)
    return index


def _first_by_encoding(
    block: BasicBlock, isa: "ISA", cache: dict[int, bytes | None] | None,
) -> dict[bytes, Instruction]:
    encodings: dict[bytes, Instruction] = {}
    for instruction in block.instructions:
        encoding = _outlinable_encoding(isa, instruction, cache)
        if encoding is not None:
            encodings.setdefault(encoding, instruction)
    return encodings


def _eligible_functions(
    uplifter: "Uplifter", isa: "ISA"
) -> list[Function]:
    functions: list[Function] = []
    for function in sorted(
        uplifter.function_map.values(), key=lambda item: item.start_address
    ):
        if function.has_unk_local_reference():
            continue
        if not _function_can_shrink(function):
            continue
        functions.append(function)
    return functions


def _function_can_shrink(function: Function) -> bool:
    """Return whether removing bytes cannot change an implicit fallthrough."""
    if not function.basic_blocks:
        return False
    last_block = function.basic_blocks[-1]
    if not last_block.instructions:
        return False
    last = last_block.instructions[-1]
    if last.type is InstructionType.RET:
        return True
    if last.type is InstructionType.BRANCH:
        for target in last.flows_to:
            if target.kind is not AddressKind.ABSOLUTE:
                return False
            if target.value == last.address + last.length:
                return False
        return True
    return False


def _outlinable_encoding(
    isa: "ISA",
    instruction: Instruction,
    cache: dict[int, bytes | None] | None,
) -> bytes | None:
    """Return the position-invariant encoding if it can be outlined.

    The same instruction object is visited by the index, the match finder, and
    every replacement plan, so the cache keeps the expensive SLEIGH resolution
    to one call per instruction.
    """
    if cache is not None and id(instruction) in cache:
        return cache[id(instruction)]

    encoding = isa.outline_key(instruction) if isa.is_call_outlinable(instruction) else None
    if cache is not None:
        cache[id(instruction)] = encoding
    return encoding


def _relocate(isa: "ISA", instruction: Instruction, address: int) -> Instruction:
    if not isa.can_encode(instruction, address):
        raise ValueError(f"cannot encode instruction at {address:#x}")
    return isa.relocate_instruction(instruction, address)


def _placeholder_block() -> BasicBlock:
    return BasicBlock(start_location=Address.absolute(0))


def _clone_block_with_instructions(
    block: BasicBlock, instructions: list[Instruction]
) -> BasicBlock:
    return BasicBlock(
        start_location=block.start_location,
        containing_function=block.containing_function,
        instructions=instructions,
        used_for_outlining=block.used_for_outlining,
    )


def _is_non_fallthrough(instruction: Instruction) -> bool:
    return instruction.type in (
        InstructionType.BRANCH,
        InstructionType.RET,
    )


def _block_sort_key(block: BasicBlock) -> tuple[int, str]:
    function = block.containing_function
    name = function.name if function is not None else ""
    return block.start_location.value, name


def _match_sort_key(
    match: BasicBlockMatch,
) -> tuple[int, int, int, int]:
    return (
        -match.estimated_savings,
        -match.block_count,
        -match.common_length,
        match.blocks[0].start_location.value,
    )
