"""Warning options and diagnostic output shared by codezip and recr."""

from __future__ import annotations

from dataclasses import dataclass, field
import sys
from typing import NamedTuple


GHIDRA_ENTRY_POINT_MISMATCH = "ghidra-entry-point-mismatch"
GHIDRA_OVERLAY = "ghidra-overlay"
INVALID_FUNCTION_EXTENT = "invalid-function-extent"
INTERIOR_CONTROL_FLOW = "interior-control-flow"
OVERLAPPING_FUNCTIONS = "overlapping-functions"
OVERLAPPING_SEGMENTS = "overlapping-segments"
OUTLINING_UNSUPPORTED = "outlining-unsupported"
CODEZIP_DEFAULTS = {
    OVERLAPPING_FUNCTIONS: True, OVERLAPPING_SEGMENTS: True, GHIDRA_ENTRY_POINT_MISMATCH: True,
    INTERIOR_CONTROL_FLOW: True,
}
CODEZIP_WARNINGS = {
    INTERIOR_CONTROL_FLOW: "external control flow enters a function interior (enabled by default)",
    INVALID_FUNCTION_EXTENT: "a function extent cannot be safely compacted",
    OVERLAPPING_FUNCTIONS: "overlapping functions are excluded from compaction (enabled by default)",
    OVERLAPPING_SEGMENTS: "ELF loads sharing file bytes are excluded from rewriting (enabled by default)",
    OUTLINING_UNSUPPORTED: "the ISA does not support outlining",
    "ghidra-thumb-duplicate": "a duplicate Thumb-tagged function is skipped",
    "ghidra-invalid-entry-point": "a function entry point is missing or invalid",
    "ghidra-external-function": "an external function record is skipped",
    "ghidra-invalid-address-range": "a function address range is missing or invalid",
    "ghidra-noncontiguous-function": "a function has multiple address ranges",
    GHIDRA_OVERLAY: "a function in a Ghidra overlay is skipped",
    GHIDRA_ENTRY_POINT_MISMATCH: "a function entry does not start a body range (enabled by default)",
}


class Warning(NamedTuple):
    message: str
    option: str


class WarningError(Exception):
    """An enabled warning promoted to an error."""


@dataclass
class Diagnostics:
    program: str
    all_warnings: bool = False
    warnings_as_errors: bool = False
    overrides: dict[str, bool] = field(default_factory=dict)
    error_overrides: dict[str, bool] = field(default_factory=dict)

    def configure(
        self, flags: list[str], options: dict[str, str], *, forward_groups: bool = False,
    ) -> list[str]:
        """Apply warning options and return the arguments for further processing."""
        remaining = []
        for flag in flags:
            if flag in ("-Wall", "-Wno-all"):
                self.all_warnings = flag == "-Wall"
                if forward_groups:
                    remaining.append(flag)
            elif flag in ("-Werror", "-Wno-error"):
                self.warnings_as_errors = flag == "-Werror"
                if forward_groups:
                    remaining.append(flag)
            elif flag.startswith("-W"):
                name = flag[2:].removeprefix("no-")
                option = name.removeprefix("error=")
                if option not in options:
                    remaining.append(flag)
                elif name.startswith("error="):
                    promote = not flag.startswith("-Wno-")
                    self.error_overrides[option] = promote
                    if promote:
                        self.overrides[option] = True
                else:
                    self.overrides[option] = not flag.startswith("-Wno-")
            else:
                remaining.append(flag)
        return remaining

    def warn(self, message: str, option: str) -> None:
        if self.overrides.get(option, self.all_warnings):
            if self.error_overrides.get(option, self.warnings_as_errors):
                raise WarningError(f"{message} [-Werror={option}]")
            print(f"{self.program}: warning: {message} [-W{option}]", file=sys.stderr)

    def error(self, message: str, *args: object) -> None:
        if args:
            message = message % args
        print(f"{self.program}: error: {message}", file=sys.stderr)


def warning_help(options: dict[str, str]) -> str:
    return (
        "Tool warnings (off by default unless marked)\n"
        "  -Wall / -Wno-all        enable / disable the warning group\n"
        "  -Werror / -Wno-error    promote / demote enabled warnings\n"
        "  -WNAME / -Wno-NAME      enable / disable an individual warning\n"
        "  -Werror=NAME / -Wno-error=NAME   promote / demote an individual warning\n\n"
        + "\n".join(f"  {name:<36} {description}" for name, description in options.items())
    )
