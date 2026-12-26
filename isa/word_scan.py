"""Scalar and Vulkan image scans for aligned words in either byte order."""

from __future__ import annotations

from struct import Struct
from typing import AbstractSet, Iterator

import gpu
from binary.binary import Binary
from ir import Address
from isa.isa import ISA


_GPU_ROW = Struct("<II")


class WordScanISA(ISA):
    _RANGE_CHUNK = 1 << 20
    _mips = False
    _gpu_image: tuple[Binary, int, gpu.Device] | None = None
    byteorder: str
    mask: int

    def _may_transfer(self, word: int) -> bool:
        raise NotImplementedError

    def try_interpret_as_pointer(self, binary: Binary, offset: int) -> set[Address]:
        result = set()
        for width in range(4, self.pointer_size + 1, 4):
            try:
                data = binary.read(offset, width)
            except ValueError:
                continue
            result.add(Address.absolute(int.from_bytes(data, self.byteorder)))
        return result

    def _words(self, binary: Binary, start: int, end: int) -> Iterator[tuple[int, int]]:
        for address in range((max(0, start) + 3) & ~3, min(end, self.mask + 1), 4):
            try:
                data = binary.read(address, 4)
            except ValueError:
                continue
            yield address, int.from_bytes(data, self.byteorder)

    def device(self, binary: Binary) -> gpu.Device | None:
        if gpu.backend_name() != "vulkan" or not hasattr(binary, "mapped_segments") or not gpu.available():
            return None
        revision = binary.image_revision()
        cached = self._gpu_image
        if cached is not None and cached[0] is binary and cached[1] == revision:
            return cached[2]
        try:
            device = gpu.Device.from_nonoverlapping_image(binary)
        except gpu.BackendError as exc:
            gpu.fail_on_fallback(exc)
            return None
        self._gpu_image = (binary, revision, device)
        return device

    def iter_pointer_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        if not targets or start >= end:
            return
        device = self.device(binary) if 0 <= start < end < 1 << 63 else None
        if device is not None:
            entries = frozenset(targets)
            while start < end:
                count = min(self._RANGE_CHUNK, end - start)
                try:
                    hits = device.scan_pointers(start, count, entries, pointer_size=self.pointer_size,
                                                big_endian=self.byteorder == "big")
                except gpu.BackendError as exc:
                    self._gpu_image = None
                    gpu.fail_on_fallback(exc)
                    break
                yield from sorted(hits)
                start += count
        yield from super().iter_pointer_references(binary, start, end, targets)

    def _scan_words(
        self, binary: Binary, start: int, end: int, *, control_only: bool,
        targets: AbstractSet[int] | None = None,
    ) -> Iterator[tuple[int, int]]:
        start = (max(0, start) + 3) & ~3
        end = min(end, self.mask + 1)
        device = self.device(binary) if start < end < 1 << 63 else None
        if device is not None:
            entries = frozenset(targets) if targets is not None else None
            big_endian = self.byteorder == "big"
            while start < end:
                count = min(self._RANGE_CHUNK, end - start)
                words = (count + 3) // 4
                try:
                    if entries is not None:
                        scan = device.scan_mips_flow_candidates if self._mips else device.scan_ppc_flow_candidates
                        hits = scan(start, count, entries, self.pointer_size, big_endian=big_endian)
                    else:
                        decode = device.decode_mips if self._mips else device.decode_ppc
                        rows = decode(start, words, big_endian=big_endian)
                except gpu.BackendError as exc:
                    self._gpu_image = None
                    gpu.fail_on_fallback(exc)
                    break
                if entries is not None:
                    yield from sorted(hits)
                else:
                    for i, (word, status) in enumerate(_GPU_ROW.iter_unpack(rows)):
                        if status == 2 or status == 1 and not control_only:
                            yield start + i * 4, word
                start += words * 4
        if not control_only:
            yield from self._words(binary, start, end)
            return
        for address, word in self._words(binary, start, end):
            if self._may_transfer(word):
                yield address, word
