"""Join Ghidra body ranges separated by verified alignment instructions."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
from dataclasses import replace

from binary.binary import Binary
from parsers.base import ParseResult
from uplifter import Uplifter


def join_alignment_gaps(parsed: ParseResult, image: Binary) -> ParseResult:
    """Run once addresses are in the image's coordinate system."""
    if not parsed.split_functions:
        return parsed
    executable = [r for r in image.file_backed_permissions() if r.flags & 1]
    spans = [(f.start_address, f.start_address + f.length) for f in parsed.functions]
    spans.extend(parsed.switch_case_ranges)
    spans.extend((lo, hi) for lo, hi, _ in parsed.skipped_ranges)
    spans.extend((lo, hi) for lo, hi, _ in parsed.overlay_ranges)
    spans.extend(r for s in parsed.split_functions for r in s.ranges)
    starts = sorted(lo for lo, _ in spans)
    ends = sorted(hi for _, hi in spans)

    uplifter = Uplifter(parsed.isa, image, noreturn_entries=parsed.noreturn_entries)
    joined = []
    remaining = []
    updates = defaultdict(deque)
    for split in parsed.split_functions:
        ranges = split.ranges
        start, end = ranges[0][0], ranges[-1][1]
        gaps = tuple((left[1], right[0]) for left, right in zip(ranges, ranges[1:]))
        # A distant cold block may bracket unrelated functions. Count only
        # actual ranges that intersect our proposed contiguous extent.
        owners = bisect_left(starts, end) - bisect_right(ends, start)
        reason = ""
        if split.thumb_entry_marker:
            reason = "Thumb entry marker splits the first instruction"
        elif start != split.function.start_address:
            reason = f"first range starts at {start:#x}, away from entry {split.function.start_address:#x}"
        elif any(lo > hi for lo, hi in gaps):
            reason = "Ghidra body ranges overlap"
        elif owners != len(ranges):
            reason = "body overlaps another function or switch case"
            for lo, hi in gaps:
                if lo < hi and bisect_left(starts, hi) > bisect_right(ends, lo):
                    reason = f"gap [{lo:#x}, {hi:#x}) overlaps another function or switch case"
                    break
        elif not any(r.start <= start and end <= r.end for r in executable):
            reason = f"extent [{start:#x}, {end:#x}) does not fit in one file-backed executable region"
        else:
            # Decode the complete proposed extent, including the gaps under verification.
            function = replace(
                split.function, length=end - start, alignment_gaps=tuple((lo, hi) for lo, hi in gaps if lo < hi),
            )
            try:
                uplifter.uplift_function(function, require_terminator=True)
            except (ValueError, NotImplementedError) as exc:
                reason = str(exc) or "instruction decoding is unsupported"
            else:
                joined.append(replace(split.function, length=function.length, alignment_gaps=function.alignment_gaps))
        if reason:
            rejected = replace(split, join_error=reason)
            remaining.append(rejected)
            updates[split.warning].append(rejected.warning)
        else:
            updates[split.warning].append(None)

    warnings = []
    for warning in parsed.warnings:
        if updates.get(warning):
            warning = updates[warning].popleft()
        if warning is not None:
            warnings.append(warning)
    return replace(parsed, functions=[*parsed.functions, *joined], split_functions=remaining, warnings=warnings)
