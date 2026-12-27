"""Check loader protection queries against the original interval predicates."""

from __future__ import annotations

import pytest

from binary.binary import LoaderMetadata


@pytest.mark.parametrize("targets", [frozenset(), frozenset({2, 7, 17})])
@pytest.mark.parametrize("ranges", [
    (),
    ((12, 15), (6, 8), (4, 10), (9, 11), (6, 8), (15, 16)),
])
def test_loader_protection_boundaries(
    targets: frozenset[int], ranges: tuple[tuple[int, int], ...],
) -> None:
    metadata = LoaderMetadata(targets, ranges)
    for start in range(20):
        for end in range(start, 20):
            expected = any(start <= target < end for target in targets) or any(
                lo < end and start < hi for lo, hi in ranges
            )
            assert metadata.protects(start, end) == expected, (start, end)


@pytest.mark.parametrize("use_ranges", [False, True], ids=["targets", "ranges"])
def test_loader_misses_avoid_quadratic_scan(use_ranges: bool) -> None:
    comparisons = 0

    class Address(int):
        def __lt__(self, other: int) -> bool:
            nonlocal comparisons
            comparisons += 1
            return super().__lt__(other)

    count = 256
    addresses = [Address(4 * i) for i in reversed(range(count))]
    metadata = LoaderMetadata(
        frozenset() if use_ranges else frozenset(addresses),
        tuple((a, a + 1) for a in addresses) if use_ranges else (),
    )
    for i in range(count):
        assert not metadata.protects(4 * i + 2, 4 * i + 3)
    # Allow one sort and a logarithmic search per function.
    assert comparisons < 4 * count * count.bit_length()
