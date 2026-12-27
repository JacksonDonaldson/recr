"""Check virtual-to-file mapping and writes for headerless images."""

from __future__ import annotations

from pathlib import Path

import pytest

from binary.permissions import PermissionRange
from binary.raw import RawBinary, Region


def test_raw_virtual_neighbors_can_be_disjoint_in_the_file(tmp_path: Path) -> None:
    path = tmp_path / "image.bin"
    path.write_bytes(b"headEF-gap-ABCDtail")
    image = RawBinary(path, [Region(0x1004, 4, 2, 5), Region(0x1000, 11, 4, 5)])
    assert image.mapped_ranges() == [(0x1000, 4), (0x1004, 2)]
    assert image.mapped_segments() == [(0x1004, 4, 2, 2), (0x1000, 11, 4, 4)]
    assert image.read(0x1002, 4) == b"CDEF"
    assert image.virtual_to_file(0x1005) == 5
    with pytest.raises(ValueError, match="not mapped"):
        image.read(0x1004, 3)
    with pytest.raises(ValueError, match="crosses a raw region boundary"):
        image.write(0x1003, b"ab")
    assert image.image_revision() == 0
    image.write(0x1004, b"XY")
    assert image.image_revision() == 1
    output = tmp_path / "patched.bin"
    image.write_to_disk(output)
    assert output.read_bytes() == b"headXY-gap-ABCDtail"
    assert path.read_bytes() == b"headEF-gap-ABCDtail"


def test_permissions_preserve_extent_order_and_backing_boundaries(tmp_path: Path) -> None:
    path = tmp_path / "image.bin"
    path.write_bytes(bytes(12))
    image = RawBinary(path, [Region(4, 4, 4, 5), Region(8, 0, 4, 5), Region(16, 8, 4, 6)])
    extents = [(17, 21), (12, 16), (6, 18), (9, 9), (7, 5), (4, 8), (17, 21)]
    assert image.permissions_for(iter(extents)) == [
        PermissionRange(17, 20, 6),
        PermissionRange(6, 8, 5),
        PermissionRange(8, 12, 5),
        PermissionRange(16, 18, 6),
        PermissionRange(4, 8, 5),
        PermissionRange(17, 20, 6),
    ]


def test_permissions_avoid_quadratic_scan(tmp_path: Path) -> None:
    comparisons = 0

    class Address(int):
        def __lt__(self, other: int) -> bool:
            nonlocal comparisons
            comparisons += 1
            return super().__lt__(other)

        def __gt__(self, other: int) -> bool:
            nonlocal comparisons
            comparisons += 1
            return super().__gt__(other)

    count = 256
    path = tmp_path / "image.bin"
    path.write_bytes(bytes(4 * count))
    image = RawBinary(path, [Region(8 * i, 4 * i, 4, 5) for i in range(count)])
    extents = [(Address(8 * i + 1), Address(8 * i + 3)) for i in reversed(range(count))]
    assert image.permissions_for(extents) == [PermissionRange(lo, hi, 5) for lo, hi in extents]
    assert comparisons < 4 * count * count.bit_length()
