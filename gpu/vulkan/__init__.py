"""Vulkan adapters for the same packed batches consumed by the CUDA kernels."""

from __future__ import annotations

from array import array
from collections.abc import Iterator
from struct import Struct

from gpu.backend import BackendError, Segment
from gpu.vulkan.runtime import Resident, library

_HIT = Struct("<QQ")
_MASK = (1 << 32) - 1


class Device:
    """Stage one address window at a time, including reads past the scan end."""

    def __init__(self, tables: array | None, image: bytes, segments: list[Segment]) -> None:
        self._runtime = library()
        self._tables = Resident(tables) if tables is not None else None
        self._image = image
        self._segments = tuple(segments)
        self._targets: Resident | None = None
        self._cached: tuple[int, int, Resident] | None = None

    def close(self) -> None:
        self._cached = self._targets = self._tables = None
        self._image = b""
        self._segments = ()

    def _window(self, start: int, size: int) -> tuple[Resident, int]:
        if not self._segments:
            raise BackendError("Vulkan image is closed")
        # Each part is word-aligned, with up to 14 bytes of lookahead for
        # an x86 instruction and a final word for unaligned shader loads.
        stride = (size + 14 + 4 + 3) & ~3
        if self._cached is not None and self._cached[:2] == (start, size):
            return self._cached[2], stride
        window = bytearray(2 * stride)
        # Earlier segments win, including their zero-filled tails. Validity
        # distinguishes those tails from gaps, even across adjacent segments.
        for segment in reversed(self._segments):
            base = segment.virtual_address
            lo = max(start, base)
            hi = min(start + size + 14, base + segment.memory_size)
            if hi <= lo:
                continue
            offset = segment.file_offset + lo - base
            length = min(hi - lo, max(0, segment.file_size - (lo - base)))
            data = self._image[offset:offset + length]
            left, right = lo - start, hi - start
            window[left:right] = data.ljust(hi - lo, b"\0")
            window[stride + left:stride + right] = b"\xff" * (hi - lo)
        resident = Resident(bytes(window))
        self._cached = start, size, resident
        return resident, stride

    def _run(
        self, kernel: str, start: int, count: int, step: int, output_bytes: int, width: int,
        *, entries: int = 0, root: int = 0, context: int = 0, recipes: int = 0, avail: bytes = b"",
    ) -> bytes:
        window, stride = self._window(start, count * step)
        params = (start & _MASK, start >> 32, stride, width, entries, root, context & _MASK, context >> 32, recipes)
        table: Resident | bytes = b""
        if kernel in ("decodeRange", "riscvStates"):
            if self._tables is None:
                raise BackendError("Vulkan decode requires SLEIGH tables")
            table = self._tables
        aux = self._targets if entries else avail
        return self._runtime.run(
            kernel, count, count * output_bytes, (window, table, aux), params, hits=bool(entries),
        )

    def check_addresses(self, start: int, count: int) -> bytes:
        if count <= 0:
            return b""
        return self._run("checkAddresses", start, count, 1, 4, 0)[::4]

    def decode_range(
        self, start: int, count: int, avail: bytes, root: int, context: int, *, pointer_size: int = 8,
    ):
        if count <= 0:
            return b"", b"", b"", (), b""
        if len(avail) < count:
            raise BackendError("Vulkan decode needs one availability byte per address")
        data = self._run("decodeRange", start, count, 1, 24, pointer_size, root=root, context=context, avail=avail)
        # One status/type/length word and one pair of kinds per address,
        # followed by the two signed 64-bit flow targets per address.
        records = data[:4 * count]
        lengths = bytearray(2 * count)
        lengths[::2], lengths[1::2] = records[2::4], records[3::4]
        kinds = bytearray(2 * count)
        kinds[::2], kinds[1::2] = data[4 * count:8 * count:4], data[4 * count + 1:8 * count:4]
        return records[::4], records[1::4], bytes(lengths), array("q", data[8 * count:]), bytes(kinds)

    def riscv_states(self, start: int, size: int, root: int, context: int, recipes: int, xlen: int) -> bytes:
        if size < 2:
            return b""
        return self._run(
            "riscvStates", start, size // 2, 2, 4, xlen // 8, root=root, context=context, recipes=recipes,
        )

    def decode_thumb(self, start: int, parcels: int) -> bytes:
        if start & 1:
            raise BackendError("Vulkan Thumb decode requires an even start address")
        return self._run("decodeThumb", start, parcels, 2, 12, 4)

    def decode_a64(self, start: int, count: int) -> bytes:
        if start & 3:
            raise BackendError("Vulkan AArch64 decode requires a word-aligned start address")
        return self._run("decodeA64", start, count, 4, 16, 8)

    def decode_mips(self, start: int, count: int, *, big_endian: bool) -> bytes:
        if start & 3:
            raise BackendError("Vulkan MIPS decode requires a word-aligned start address")
        return self._run("decodeMips", start, count, 4, 8, 0, root=int(big_endian))

    def decode_ppc(self, start: int, count: int, *, big_endian: bool) -> bytes:
        if start & 3:
            raise BackendError("Vulkan PowerPC decode requires a word-aligned start address")
        return self._run("decodePpc", start, count, 4, 8, 0, root=int(big_endian))

    def set_reference_targets(self, values: array) -> None:
        self._targets = Resident(values)

    def scan_references(
        self, start: int, count: int, pointer_size: int, flow_isa: int, *, big_endian: bool = False,
    ) -> list[tuple[int, int]]:
        pointers = "scanPointersBE" if big_endian else "scanPointers"
        kernel = (pointers, "scanRiscv", "scanThumb", "scanA64", "scanPpc", "scanMips")[flow_isa]
        step = (1, 2, 2, 4, 4, 4)[flow_isa]
        skip = -start % step
        items = (count - skip + step - 1) // step
        if items <= 0:
            return []
        capacity = 2 if flow_isa == 0 and pointer_size == 8 else 1
        data = self._run(
            kernel, start + skip, items, step, _HIT.size * capacity, pointer_size,
            entries=len(self._targets.data), root=int(big_endian),
        )
        return list(_HIT.iter_unpack(data))


class OutlineMatcher:
    def __init__(self, rows: array, row_count: int, max_anchors: int) -> None:
        self._rows = Resident(rows)
        self._count = row_count
        self._max_anchors = max_anchors

    def close(self) -> None:
        self._rows = None

    def intersections(self, anchors: array, call_length: int) -> Iterator[tuple[int, int, int]]:
        if not anchors:
            return
        if self._rows is None or len(anchors) > self._max_anchors:
            raise BackendError("invalid Vulkan outline batch")
        count = self._count * len(anchors)
        data = library().run(
            "intersections", count, count * _HIT.size, (self._rows, anchors), (self._count, call_length), hits=True,
        )
        for pair, mask in _HIT.iter_unpack(data):
            yield pair >> 32, pair & _MASK, mask


def outline_conflicts(rows: array) -> tuple[int, ...]:
    if not rows:
        return ()
    count = len(rows) // 4
    return tuple(array("Q", library().run("conflicts", count, count * 8, (rows,))))


def outline_stack_slots(
    rows: array, orders: array, sites: array, *, pointer_size: int = 8,
) -> tuple[bool | None, ...]:
    if not sites:
        return ()
    count = len(sites) // 8
    data = library().run("stackSlots", count, count * 4, (rows, orders, sites), (pointer_size,))
    return tuple(None if value == 2 else value == 1 for value in data[::4])


def riscv_link_liveness(rows: array, offsets: array) -> bytes:
    if not offsets[-1]:
        return b""
    return library().run("linkLiveness", len(offsets) - 1, offsets[-1] * 4, (rows, offsets))[::4]
