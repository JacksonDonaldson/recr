"""Exercise Vulkan window preparation without loading a compute driver."""

from __future__ import annotations

import pytest

from gpu import BackendError, Segment, vulkan


@pytest.fixture(autouse=True)
def _no_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vulkan, "library", lambda: None)


def test_sparse_windows_avoid_quadratic_scan() -> None:
    comparisons = 0

    class Address(int):
        def __lt__(self, other: int) -> bool:
            nonlocal comparisons
            comparisons += 1
            return super().__lt__(other)

    count = 256
    image = bytes(range(count)) * 4
    segments = [Segment(32 * i, 4 * i, 4, 4) for i in range(count)]
    device = vulkan.Device(None, image, segments)
    for i in reversed(range(count)):
        window, stride = device._window(Address(32 * i), 4)
        assert window.data[:4] == image[4 * i:4 * i + 4]
        assert window.data[stride:] == b"\xff" * 4 + bytes(stride - 4)
    assert comparisons < 2 * count * count.bit_length()


def test_window_priority_gaps_and_lookahead() -> None:
    base = 0xfffffff8
    segments = [
        Segment(base + 3, 12, 2, 5),  # Zero fill also shadows later file bytes.
        Segment(base + 3, 0, 3, 3),   # Expires while hidden.
        Segment(base, 0, 12, 12),
        Segment(base + 12, 14, 2, 2),
        Segment(base + 17, 16, 2, 2),
    ]
    device = vulkan.Device(None, b"abcdefghijklXYpqRS", segments)
    data = b"abcXY\0\0\0ijklpq\0\0\0RS"
    valid = b"\xff" * 14 + bytes(3) + b"\xff" * 2
    for offset in (0, 8, 3, 12, 14, 19, 1):
        window, stride = device._window(base + offset, 4)
        assert stride == 24
        assert window.data[:stride] == data[offset:offset + 18].ljust(stride, b"\0")
        assert window.data[stride:] == valid[offset:offset + 18].ljust(stride, b"\0")


def test_zero_length_mapping_and_closed_image() -> None:
    device = vulkan.Device(None, b"", [Segment(0, 0, 0, 0)])
    window, stride = device._window(0, 4)
    assert window.data == bytes(2 * stride)
    assert device._window(0, 4)[0] is window
    device.close()
    with pytest.raises(BackendError, match="image is closed"):
        device._window(0, 4)
