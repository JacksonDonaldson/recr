"""Index function body ranges for reference diagnostics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from operator import itemgetter

from ir import Function
from parsers.base import SplitFunction


_Range = tuple[int, int, int]  # Start, exclusive end, owner in export order.


@dataclass(slots=True)
class _Node:
    center: int
    by_start: list[_Range]
    by_end: list[_Range]
    left: _Node | None
    right: _Node | None


def _build(ranges: list[_Range]) -> _Node | None:
    if not ranges:
        return None
    # Partitioning preserves start order. The median start keeps both
    # children at most half the size even when many ranges share a start.
    center = ranges[len(ranges) // 2][0]
    left, middle, right = [], [], []
    for interval in ranges:
        lo, hi, _ = interval
        if hi <= center:
            left.append(interval)
        elif lo > center:
            right.append(interval)
        else:
            middle.append(interval)
    return _Node(center, middle, sorted(middle, key=itemgetter(1), reverse=True), _build(left), _build(right))


class SourceOwners:
    def __init__(self, bodies: Sequence[Function], splits: Sequence[SplitFunction]) -> None:
        self._functions = list(bodies)
        ranges = [(f.start_address, f.start_address + f.length, i) for i, f in enumerate(bodies) if f.length > 0]
        for split in splits:
            owner = len(self._functions)
            self._functions.append(split.function)
            ranges.extend((lo, hi, owner) for lo, hi in split.ranges if lo < hi)
        ranges.sort()
        self._root = _build(ranges)

    def functions_at(self, source: int) -> list[Function]:
        owners = set()
        node = self._root
        while node is not None:
            # Every range stored here contains the center, so only one
            # endpoint needs checking on either side.
            if source < node.center:
                for lo, _, owner in node.by_start:
                    if source < lo:
                        break
                    owners.add(owner)
                node = node.left
            else:
                for _, hi, owner in node.by_end:
                    if source >= hi:
                        break
                    owners.add(owner)
                node = node.right
        # Coalesce fragments of one owner, preserving distinct same-named bodies.
        return [self._functions[i] for i in sorted(owners)]
