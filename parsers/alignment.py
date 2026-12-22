"""Join Ghidra body ranges separated by verified alignment instructions."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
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
    spans.extend(r for s in parsed.split_functions for r in s.ranges)
    starts = sorted(lo for lo, _ in spans)
    ends = sorted(hi for _, hi in spans)

    uplifter = Uplifter(parsed.isa, image)
    joined = []
    remaining = []
    removed = Counter()
    for split in parsed.split_functions:
        ranges = split.ranges
        start, end = ranges[0][0], ranges[-1][1]
        gaps = tuple((left[1], right[0]) for left, right in zip(ranges, ranges[1:]))
        # A distant cold block may bracket unrelated functions. Count only
        # actual ranges that intersect our proposed contiguous extent.
        owners = bisect_left(starts, end) - bisect_right(ends, start)
        if (split.thumb_entry_marker or start != split.function.start_address
                or owners != len(ranges) or any(lo > hi for lo, hi in gaps)
                or not any(r.start <= start and end <= r.end for r in executable)):
            remaining.append(split)
            continue
        function = replace(split.function, alignment_gaps=tuple((lo, hi) for lo, hi in gaps if lo < hi))
        try:
            uplifter.uplift_function(function, require_terminator=True)
        except (ValueError, NotImplementedError):
            remaining.append(split)
            continue
        joined.append(replace(split.function, alignment_gaps=function.alignment_gaps))
        removed[split.warning] += 1

    if not joined:
        return parsed
    warnings = []
    for warning in parsed.warnings:
        if removed[warning]:
            removed[warning] -= 1
        else:
            warnings.append(warning)
    return replace(parsed, functions=[*parsed.functions, *joined], split_functions=remaining, warnings=warnings)
