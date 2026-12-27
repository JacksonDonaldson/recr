"""Types shared by all reverse-engineering input parsers."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from diagnostics import GHIDRA_ENTRY_POINT_MISMATCH, Warning
from ir import Function

UNKNOWN_FILE_OFFSET = -1


class ParseError(Exception):
    """Raised when an input file is not a valid supported export."""


@dataclass(frozen=True)
class SplitFunction:
    """A Ghidra function retained for hook selection, with half-open body ranges."""

    function: Function
    ranges: tuple[tuple[int, int], ...]
    thumb_entry_marker: bool = False
    join_error: str = field(default="", compare=False)

    @property
    def hook_ranges(self) -> tuple[tuple[int, int], ...]:
        if self.thumb_entry_marker:
            return ((self.ranges[0][0], self.ranges[1][1]), *self.ranges[2:])
        return self.ranges

    @property
    def warning(self) -> Warning:
        message = (
            f"skipping function {self.function.name}: {len(self.ranges)} non-contiguous "
            "address ranges are not supported"
        )
        if self.join_error:
            message += f". {self.join_error}"
        return Warning(message, "ghidra-noncontiguous-function")

    def rebased(self, bias: int) -> SplitFunction:
        return replace(
            self, function=replace(self.function, start_address=self.function.start_address - bias),
            ranges=tuple((start - bias, end - bias) for start, end in self.ranges),
        )


@dataclass
class ParseResult:
    """Function-level information recovered from an RE-tool export."""

    isa: str
    functions: list[Function] = field(default_factory=list)
    warnings: list[Warning] = field(default_factory=list)
    switch_case_ranges: list[tuple[int, int]] = field(default_factory=list)  # Half-open byte ranges.
    image_base: int | None = None
    split_functions: list[SplitFunction] = field(default_factory=list)
    thumb_entry_points: frozenset[int] = frozenset()
    noreturn_entries: frozenset[int] = frozenset()
    generic_arm_language: bool = False
    arm_ranges: tuple[tuple[int, int, str], ...] = ()  # Half-open TMode or manifest ranges.
    arm_mixed: bool = False
    skipped_ranges: list[tuple[int, int, str]] = field(default_factory=list)  # Protected fragments and owner names.
    rejected_ghidra_entries: dict[int, str] = field(default_factory=dict)  # Original export addresses.

    def ghidra_function(
        self, name: str, entry: int, ranges: tuple[tuple[int, int], ...],
    ) -> Function | None:
        """Check the entry and count all half-open body ranges, including earlier fragments."""
        if not any(lo == entry for lo, _ in ranges):
            message = f"skipping function {name!r} at {entry:#x}. ENTRY_POINT is not the start of a body range"
            self.warnings.append(Warning(message, GHIDRA_ENTRY_POINT_MISMATCH))
            self.rejected_ghidra_entries[entry] = message
            self.skipped_ranges.extend((lo, hi, name) for lo, hi in ranges)
            return None
        return Function(name, UNKNOWN_FILE_OFFSET, entry, sum(hi - lo for lo, hi in ranges))
