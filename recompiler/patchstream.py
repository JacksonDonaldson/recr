"""Build a patch stream and its matching file image."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import groupby
from typing import TYPE_CHECKING
from zlib import crc32

from binary.binary import Binary

if TYPE_CHECKING:
    from optimizers.outliner import FunctionRewrite


def select_patch_ranges(
    occupied: Iterable[tuple[int, int]], rewrites: list[FunctionRewrite],
) -> set[tuple[int, int]]:
    """Keep the rewrites needed to make room for the selected fragments."""
    ranges = set(occupied)
    pending = list(ranges)
    retained: set[int] = set()
    while pending:
        start, end = pending.pop()
        for rewrite in rewrites:
            if rewrite.start in retained or end <= rewrite.start or start >= rewrite.original_end:
                continue
            if not any(max(start, lo) < min(end, hi) for lo, hi in rewrite.freed_ranges()):
                continue
            retained.add(rewrite.start)
            new_blocks = set(rewrite.shared_blocks) - ranges
            pending.extend(new_blocks)
            ranges.update(new_blocks)
            ranges.update(rewrite.live_ranges())
    return ranges


def _mapped_spans(
    image: Binary, ranges: Iterable[tuple[int, int]],
) -> Iterator[tuple[int, int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            lower, upper = merged[-1]
            merged[-1] = lower, max(upper, end)
        else:
            merged.append((start, end))
    first = 0
    for address, file_offset, size, _ in sorted(image.mapped_segments()):
        # A range can span multiple segments. Retire it only once its end
        # is behind the next segment's start.
        while first < len(merged) and merged[first][1] <= address:
            first += 1
        for index in range(first, len(merged)):
            start, end = merged[index]
            if start >= address + size:
                break
            lower, upper = max(start, address), min(end, address + size)
            if lower < upper:
                yield lower, file_offset + lower - address, upper - lower


@dataclass(frozen=True)
class PatchOutput:
    checksums: bytes
    diffs: bytes
    image: bytearray
    changed_ranges: list[tuple[int, int]]

    @property
    def stream(self) -> bytes:
        return self.checksums + self.diffs


def build_patch_output(
    original: bytes, image: Binary, word_size: int, ranges: Iterable[tuple[int, int]],
    *, include_checksums: bool = True,
) -> PatchOutput:
    modified = image.image_bytes()
    if len(modified) != len(original):
        raise ValueError("cannot encode a patch stream for a change in image size")

    terminator = b"\xff" * word_size
    max_word = int.from_bytes(terminator, "little")
    checksums = bytearray()
    diffs = bytearray()
    patched_image = bytearray(original)
    changed_ranges = []
    for address, file_offset, size in _mapped_spans(image, ranges):
        end = file_offset + size
        before, after = original[file_offset:end], modified[file_offset:end]
        if before == after:
            continue

        offset = 0
        for changed, pairs in groupby(zip(before, after), lambda pair: pair[0] != pair[1]):
            length = sum(1 for _ in pairs)
            if changed:
                start = address + offset
                if start == max_word:
                    raise ValueError(f"cannot encode patch at {start:#x}. This address is the patch stream terminator")
                if length > max_word or start + length - 1 > max_word:
                    raise ValueError(f"cannot encode {length} patch bytes at {start:#x} with {word_size}-byte words")
                run_end = offset + length
                header = start.to_bytes(word_size, "little") + length.to_bytes(word_size, "little")
                if include_checksums:
                    checksums.extend(header)
                    checksums.extend(crc32(before[offset:run_end]).to_bytes(4, "little"))
                replacement = after[offset:run_end]
                diffs.extend(header)
                diffs.extend(replacement)
                patch_offset = file_offset + offset
                patched_image[patch_offset:patch_offset + length] = replacement
                changed_ranges.append((start, length))
            offset += length

    if include_checksums:
        checksums.extend(terminator)
    diffs.extend(terminator)
    return PatchOutput(bytes(checksums), bytes(diffs), patched_image, changed_ranges)
