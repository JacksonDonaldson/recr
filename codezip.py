#!/usr/bin/env python3
"""Codezip command-line orchestrator.

Drives the parse -> uplift -> optimize -> write pipeline.  The implemented
stages parse a reverse-engineering export, open the binary, uplift every
function, recover cross-references, remove unreferenced functions, outline
repeated instruction regions, fill the remaining free space with 0xff, write
the modified binary, and optionally write a YAML receipt of the freed and
rewritten ranges.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import replace
import logging
from pathlib import Path
import struct
import sys
from typing import TypedDict

from elftools.common.exceptions import ELFError
from elftools.elf.elffile import ELFFile
from elftools.elf.sections import SymbolTableSection

from binary.binary import Binary
from binary.elf import ELF
from binary.pe import PE
from binary.permissions import PermissionRange, format_permissions
from diagnostics import (
    CODEZIP_DEFAULTS, CODEZIP_WARNINGS, INTERIOR_CONTROL_FLOW, INVALID_FUNCTION_EXTENT, OUTLINING_UNSUPPORTED,
    OVERLAPPING_FUNCTIONS, OVERLAPPING_SEGMENTS, Diagnostics, WarningError, warning_help,
)
from gpu import BackendError, fail_on_fallback, prepare as prepare_cuda
from input_parser import ParseError, parse_re_file
from ir import Address, FreeSpace, Function
from isa import ISA_REGISTRY, MIPS32ISA
from isa.powerpc import PPC32ISA, PPC64ISA
from isa.powerpc.encoding import toc_prologue
from isa.x86_64 import X86ISA
from optimizers import function_remover, outliner
from parsers.alignment import join_alignment_gaps
from parsers.base import ParseResult
from recompiler.aarch64 import has_branch_protection
from recompiler.arm_target import A_PROFILE, application_mapping, bind_states, specialize_arm
from recompiler.target import (
    AARCH64, MIPS_TARGETS, PPC_MACHINES, PPC_TARGETS, X86_32, X86_64, Target, executable_target, powerpc_target,
)
from uplifter import FunctionExtentError, FunctionFallthroughError, Uplifter

LOGGER = logging.getLogger("codezip")


def overlapping_entries(parsed: ParseResult, warn: Callable[[str, str], None] | None = None) -> set[int]:
    """Find starts of overlapping function ranges, excluding gaps between fragments."""
    spans = [(f.start_address, f.start_address + f.length, f.name) for f in parsed.functions]
    spans.extend(parsed.skipped_ranges)
    spans.extend((lo, hi, split.function.name) for split in parsed.split_functions for lo, hi in split.hook_ranges)
    protected = set()
    # A nested range can end before the next range that overlaps its owner.
    widest = None
    for start, end, name in sorted(spans):
        if widest is not None and start < widest[1]:
            protected.update((widest[0], start))
            if warn is not None:
                warn(
                    f"function {name!r} [{start:#x}, {end:#x}) overlaps {widest[2]!r} "
                    f"[{widest[0]:#x}, {widest[1]:#x}). Excluding both from compaction",
                    OVERLAPPING_FUNCTIONS,
                )
        if widest is None or end > widest[1]:
            widest = start, end, name
    return protected


def _protected_interiors(
    uplifter: Uplifter, local_entries: dict[int, int], warn: Callable[[str, str], None] | None = None,
    *, include_interior: bool = False,
) -> set[int]:
    """Exclude functions with interior references and warn on confirmed transfers."""
    protected = set()
    isa = uplifter.isa
    for function in uplifter.function_map.values():
        start = function.start_address
        local = start
        if start in local_entries:
            # Both instructions use r2, so neither can be extracted or
            # reordered. The first operation of the body stays at start+8.
            if (not isinstance(isa, PPC64ISA) or local_entries[start] != 8
                    or start % 4 or function.length < 12
                    or not toc_prologue(uplifter.binary.read(start, 8), isa.byteorder)):
                protected.add(start)
            else:
                local = start + 8
        if start in uplifter.accessed_code or local in uplifter.accessed_code:
            protected.add(start)
        for ref in function.incoming_references:
            if ref.to.value in (start, local):
                continue
            if ref.to.value in uplifter.accessed_code:
                protected.add(start)
            confirmed = ref in uplifter.interior_control_flow
            if not (confirmed or include_interior or isa.track_interior_references):
                continue
            protected.add(start)
            if warn is not None and confirmed:
                warn(
                    f"external control flow from {ref.from_.value:#x} to {ref.to.value:#x} enters the interior "
                    f"of function {function.name!r} at {start:#x}. Excluding it from compaction",
                    INTERIOR_CONTROL_FLOW,
                )
                break
    return protected


def _has_arm_unwind(elf: ELFFile) -> bool:
    # EHABI index entries pair a PREL31 start with an unwind descriptor.
    # EXIDX_CANTUNWIND (1) describes code with no unwind recipe.
    indexes = [segment.data() for segment in elf.iter_segments() if segment["p_type"] == "PT_ARM_EXIDX"]
    if not indexes:
        section = elf.get_section_by_name(".ARM.exidx")
        if section is not None:
            indexes.append(section.data())
    return any(len(data) % 8 or any(recipe != 1 for _, recipe in struct.iter_unpack("<II", data))
               for data in indexes)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="codezip",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=warning_help(CODEZIP_WARNINGS),
        description=(
            "Modify a compiled binary to maximize unused space without "
            "changing its behaviour or layout."
        ),
    )
    parser.add_argument("binary", type=Path, help="input binary to optimize")
    parser.add_argument(
        "re_file",
        type=Path,
        help="function export from a reverse-engineering tool (YAML or Ghidra XML)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="where to write the modified binary (default: <binary>.codezip)",
    )
    parser.add_argument(
        "-r",
        "--receipt",
        type=Path,
        default=None,
        metavar="PATH",
        help="write a YAML receipt of freed and rewritten ranges to a file separate from the output binary",
    )
    parser.add_argument(
        "--isa",
        default=None,
        help="override the ISA named by the input export",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="log pipeline progress and pretty-print every uplifted function",
    )
    parser.add_argument(
        "--report-outline-matches",
        action="store_true",
        help=(
            "temporary: print every profitable outline match or explain why outlining was skipped, then exit "
            "with status 1 without writing an output binary"
        ),
    )
    return parser


def _configure_logging(verbose: bool) -> None:
    """Route codezip logs to stderr at the requested verbosity."""
    level = logging.DEBUG if verbose else logging.WARNING
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=level,
            format="%(levelname)s: %(message)s",
        )
    LOGGER.setLevel(level)


class _RangePermissions(TypedDict, total=False):
    permissions: str


class ReceiptRange(_RangePermissions):
    address: int
    length: int


Receipt = dict[str, list[ReceiptRange]]


def _receipt_data(
    freed: list[PermissionRange],
    modified_ranges: list[FreeSpace] | None = None,
) -> Receipt:
    receipt: Receipt = {
        "freed": [
            {"address": region.start, "length": region.size, "permissions": format_permissions(region.flags)}
            for region in sorted(freed, key=lambda item: item.start)
        ],
    }
    if modified_ranges:
        receipt["modified"] = [
            {"address": space.start.value, "length": space.size}
            for space in sorted(modified_ranges, key=lambda item: item.start.value)
        ]
    return receipt


def _render_receipt(
    freed: list[PermissionRange],
    modified_ranges: list[FreeSpace] | None = None,
) -> str:
    """Render freed and rewritten ranges as a YAML document."""
    lines: list[str] = []
    for label, ranges in _receipt_data(freed, modified_ranges).items():
        if not ranges:
            lines.append(f"{label}: []")
            continue
        lines.append(f"{label}:")
        for region in ranges:
            lines.append(f"  - address: {region['address']:#x}")
            lines.append(f"    length: {region['length']:#x}")
            if "permissions" in region:
                lines.append(f"    permissions: {region['permissions']}")
    return "\n".join(lines) + "\n"


def arm_export(image: ELF, parsed: ParseResult) -> ParseResult:
    parsed = image.normalize_export(parsed)
    with image.path.open("rb") as stream:
        elf = ELFFile(stream)
        target = executable_target(elf, arm_ranges=parsed.arm_ranges)
        if target.isa in A_PROFILE:
            parsed = bind_states(parsed, application_mapping(elf, parsed.arm_ranges))
    result = specialize_arm(parsed, target.isa)
    if result.isa != target.isa:
        raise ValueError(f"export selects {result.isa!r}, but ARM ELF uses {target.isa!r}")
    return result


def _elf_target(binary: ELF, parsed: ParseResult, isa: str) -> Target:
    """Check the decoder before using it to join ranges or lift functions."""
    with binary.path.open("rb") as stream:
        elf = ELFFile(stream)
        if binary.machine in PPC_MACHINES:
            target = powerpc_target(elf, compaction=True)
        elif binary.machine == "EM_RISCV":
            # Compaction needs the instruction width, not a compiler ABI.
            target = Target(f"riscv{elf.elfclass}", binary.machine, elf.elfclass)
        elif binary.machine == X86_64.machine:
            target = X86_64
        else:
            target = executable_target(elf, arm_ranges=parsed.arm_ranges)
        order = "little" if elf.little_endian else "big"
        if (isa, elf.elfclass, order) != (target.isa, target.bits, target.byteorder):
            raise ValueError(
                f"expected an ELF and function export for {target.isa}, got ISA {isa!r} "
                f"with {order}-endian ELF{elf.elfclass} {binary.machine}"
            )
        return target


def _same_destination(output: Path, receipt: Path) -> bool:
    try:
        return output.samefile(receipt)
    except FileNotFoundError:
        # Either destination may be new, including a dangling symlink's target.
        return output.resolve() == receipt.resolve()


def run_pipeline(
    args: argparse.Namespace, *, protected_entries: frozenset[int] = frozenset(),
    preserved_entries: frozenset[int] = frozenset(),
    preserved_ranges: Sequence[tuple[int, int]] = (),
    binary: Binary | None = None, parsed: ParseResult | None = None,
    diagnostics: Diagnostics | None = None,
    warn: Callable[[str, str], None] | None = None,
    warn_invalid_extent: Callable[[Function, FunctionExtentError], None] | None = None,
    outline_rewrites: list[outliner.FunctionRewrite] | None = None,
    in_memory_receipt: Receipt | None = None,
    report_space: bool = False,
    preserve_x87_pointer: bool = False,
) -> int:
    """Compact an image and write outputs, or fill a caller's in-memory receipt."""
    diagnostics = diagnostics or Diagnostics("codezip", overrides=CODEZIP_DEFAULTS.copy())
    warn = warn or diagnostics.warn
    _configure_logging(args.verbose)

    LOGGER.info("loading function export %s", args.re_file)
    if parsed is None:
        try:
            parsed = parse_re_file(str(args.re_file))
        except ParseError as exc:
            diagnostics.error("%s", exc)
            return 1
        except NotImplementedError as exc:
            detail = str(exc) or "parser is not implemented"
            diagnostics.error("cannot parse %s: %s", args.re_file, detail)
            return 1

    isa_name = args.isa or parsed.isa

    LOGGER.info("opening binary %s", args.binary)
    if binary is None:
        try:
            binary = Binary(args.binary)
        except (OSError, ValueError) as exc:
            diagnostics.error("cannot open binary %s: %s", args.binary, exc)
            return 1

    target = None
    scan_interior = isinstance(binary, PE) or isinstance(binary, ELF) and binary.position_independent
    outline_skip_reason = None
    unwind_ranges: Sequence[tuple[int, int]] = ()
    if isinstance(binary, (ELF, PE)):
        try:
            if isinstance(binary, PE):
                outline_skip_reason = "Codezip cannot update PE unwind and exception ranges"
                binary.require_rewritable()
                if binary.requires_new_sections:
                    raise ValueError("compaction is unsupported for this PE image")
                if isa_name != "x86_64":
                    raise ValueError(f"the PE image uses x86_64, but the export selects {isa_name!r}")
            if isinstance(binary, ELF) and binary.machine == "EM_ARM":
                parsed = arm_export(binary, parsed)
                if args.isa and args.isa != parsed.isa:
                    raise ValueError(f"--isa {args.isa} disagrees with ARM ELF profile {parsed.isa}")
                isa_name = parsed.isa
            if isinstance(binary, ELF):
                target = _elf_target(binary, parsed, isa_name)
            if parsed.isa != isa_name:
                parsed = replace(parsed, isa=isa_name)
            if not parsed.arm_mixed:
                parsed = join_alignment_gaps(binary.normalize_export(parsed), binary)
            metadata = binary.loader_metadata
            executable = binary.executable_file_ranges()
            for function in parsed.functions:
                start = function.start_address
                end = start + function.length
                if scan_interior and not any(lo <= start < end <= hi for lo, hi in executable):
                    raise ValueError(f"function {function.name!r} at {start:#x} is outside file-backed executable memory")
            protected_entries |= {
                f.start_address for f in parsed.functions
                if metadata.protects(f.start_address, f.start_address + f.length)
            }
        except (ELFError, ValueError) as exc:
            diagnostics.error("cannot use %s %s. %s", type(binary).__name__, args.binary, exc)
            return 1

    for warning in parsed.warnings:
        warn(*warning)
    LOGGER.info("parsed %d function(s) using ISA %s", len(parsed.functions), isa_name)
    local_entries: dict[int, int] = {}
    thumb_entries = set(parsed.thumb_entry_points)
    if isinstance(binary, ELF) and binary.machine not in ("EM_X86_64", "EM_RISCV"):
        assert target is not None
        try:
            with binary.path.open("rb") as stream:
                elf = ELFFile(stream)
                if binary.machine == "EM_PPC64":
                    if elf.header.e_flags == 2:
                        local_entries = binary.ppc64_local_entries
                    else:
                        protected_entries |= frozenset(binary.ppc64_local_entries)
                entry = elf.header.e_entry & (~1 if target.machine == "EM_ARM" else -1)
                if target.isa in A_PROFILE:
                    mapping = application_mapping(elf, parsed.arm_ranges)
                    for fn in parsed.functions:
                        fn.arm_state = mapping.state(fn.start_address, fn.length)
                if target.machine == "EM_ARM":
                    thumb_entries.update(binary.loader_metadata.targets)
                    thumb_entries.update(
                        symbol["st_value"] & ~1 for section in elf.iter_sections()
                        if isinstance(section, SymbolTableSection)
                        for symbol in section.iter_symbols() if symbol["st_shndx"] != "SHN_UNDEF"
                    )
                if target.machine == "EM_ARM" and _has_arm_unwind(elf):
                    outline_skip_reason = "ARM ELF has EHABI unwind data"
                if target.isa in (AARCH64.isa, X86_32.isa) or binary.machine in ("EM_MIPS", *PPC_MACHINES):
                    unwind = binary.unwind_info.coverage
                    if unwind is None:
                        outline_skip_reason = "unable to recover ELF unwind ranges"
                    elif target.isa == AARCH64.isa and has_branch_protection(elf):
                        outline_skip_reason = "AArch64 ELF has GNU branch protection properties"
                    unwind_ranges = unwind or ()
            for function in parsed.functions:
                start = function.start_address
                end = start + function.length
                if not any(lo <= start < end <= hi for lo, hi in executable):
                    raise ValueError(f"function {function.name!r} at {start:#x} is outside file-backed executable memory")
                if start <= entry < end:
                    protected_entries |= {start}
            ordered = sorted(parsed.functions, key=lambda function: function.start_address)
            for previous, current in zip(ordered, ordered[1:]):
                if current.start_address < previous.start_address + previous.length:
                    raise ValueError(f"function {current.name!r} overlaps {previous.name!r}")
        except (ELFError, OSError, ValueError) as exc:
            diagnostics.error("cannot use %s ELF %s. %s", target.isa, args.binary, exc)
            return 1

    if isa_name == X86_32.isa and any(
        start < 0 or start + length > 1 << 32 for start, length in binary.mapped_ranges()
    ):
        diagnostics.error("x86-32 mappings must fit in the 32-bit address space")
        return 1

    if fixed_target := PPC_TARGETS.get(isa_name) or MIPS_TARGETS.get(isa_name):
        limit = 1 << fixed_target.bits
        if any(start < 0 or start + size > limit for start, size in binary.mapped_ranges()):
            arch = "MIPS" if isa_name in MIPS_TARGETS else "PowerPC"
            diagnostics.error("%s mappings must fit in the %d-bit address space", arch, fixed_target.bits)
            return 1
    elif parsed.functions and isa_name in ISA_REGISTRY and ISA_REGISTRY[isa_name].supports_outlining:
        prepare_cuda()
    try:
        states = A_PROFILE if parsed.arm_mixed else (isa_name,)
        lifters = {state: Uplifter(state, binary, noreturn_entries=parsed.noreturn_entries) for state in states}
        uplifter = lifters[isa_name]
        if isinstance(uplifter.isa, X86ISA):
            uplifter.isa.preserve_x87_pointer = preserve_x87_pointer
        # Both scans must see every destination, including opposite-state interiors.
        for decoder in lifters.values():
            decoder.function_map = uplifter.function_map
            decoder.interior_control_flow = uplifter.interior_control_flow
            decoder.accessed_code = uplifter.accessed_code
    except (OSError, ValueError) as exc:
        diagnostics.error("cannot initialize ISA %r for %s (export %s). %s", isa_name, args.binary, args.re_file, exc)
        return 1

    protected_entries |= overlapping_entries(parsed, warn)
    functions = []
    ranges_to_preserve = [
        (max(start, base), min(end, base + size))
        for start, end in preserved_ranges
        for base, size in binary.mapped_ranges()
        if start < base + size and base < end
    ]
    if isinstance(binary, ELF) and binary.overlapping_loads:
        loads = ", ".join(
            f"{s.virtual_address:#x} (file [{s.file_offset:#x}, {s.file_offset + s.file_size:#x}))"
            for s in binary.overlapping_loads
        )
        warn(f"overlapping PT_LOAD file ranges in {binary.path}. Skipping segments at {loads}", OVERLAPPING_SEGMENTS)
        # Keep lifting and scanning both views. Either can reference live code
        # in a different segment, including through a resolved indirect call.
        ranges_to_preserve.extend(
            (s.virtual_address, s.virtual_address + s.memory_size) for s in binary.overlapping_loads
        )
    # A skipped ordinary extent has no verified terminator. The hook caller
    # already protects any continuation of a split function it lifted.
    fallthrough_targets = set()
    for function in parsed.functions:
        start = function.start_address
        end = start + function.length
        if start in preserved_entries or any(lo < end and start < hi for lo, hi in preserved_ranges):
            ranges_to_preserve.append((start, end))
            fallthrough_targets.add(end)
        else:
            functions.append(function)
    if isinstance(uplifter.isa, MIPS32ISA):
        protected_entries |= {f.start_address for f in functions if uplifter.isa.in_delay_slot(binary, f.start_address)}
    if isinstance(uplifter.isa, PPC32ISA):
        protected_entries |= {f.start_address for f in functions if uplifter.isa.in_prefixed_suffix(binary, f.start_address)}
    for state, decoder in lifters.items():
        decoder.isa.prepare_disassembly(binary, [f for f in functions if (f.arm_state or isa_name) == state])
    failures = 0
    rejected_ranges: list[tuple[int, int]] = []
    for function in functions:
        LOGGER.debug(
            "uplifting %s @ %#x (%#x bytes)",
            function.name,
            function.start_address,
            function.length,
        )
        try:
            lifters[function.arm_state or isa_name].uplift_function(function, require_terminator=True)
        except FunctionExtentError as exc:
            if isinstance(exc, FunctionFallthroughError):
                fallthrough_targets.add(exc.target)
            elif warn_invalid_extent is None:
                failures += 1
                diagnostics.error("failed to uplift %s at %#x in %s. %s", function.name, function.start_address, args.binary, exc)
                continue
            if warn_invalid_extent is None:
                warn(f"{exc}. Skipping this extent in {args.binary}", INVALID_FUNCTION_EXTENT)
            else:
                warn_invalid_extent(function, exc)
            rejected_ranges.append((function.start_address, exc.covered_end))
        except (ValueError, NotImplementedError) as exc:
            failures += 1
            diagnostics.error("failed to uplift %s at %#x in %s. %s", function.name, function.start_address, args.binary, exc)
        except Exception as exc:  # noqa: BLE001 - report every function
            if isinstance(exc, BackendError):
                fail_on_fallback(exc)
            failures += 1
            diagnostics.error("failed to uplift %s at %#x in %s. %s: %s", function.name, function.start_address, args.binary, type(exc).__name__, exc)

    uplifted = len(functions) - failures - len(rejected_ranges)
    LOGGER.info(
        "uplifted %d/%d function(s)", uplifted, len(functions)
    )

    if args.verbose:
        for function in functions:
            if not function.basic_blocks:
                continue
            print()
            function.pretty_print()

    if failures:
        diagnostics.error("failed to uplift %d function(s)", failures)
        return 1

    LOGGER.info("recovering cross-references")
    try:
        for decoder in lifters.values():
            decoder.build_xrefs(
                include_interior=scan_interior, include_interior_pointers=isinstance(binary, PE),
                thumb_entries=thumb_entries,
                arm_decoder=lifters["armv7a"].isa if parsed.arm_mixed else None,
            )
    except (ValueError, BackendError) as exc:
        if isinstance(exc, BackendError):
            fail_on_fallback(exc)
        diagnostics.error("failed to recover cross-references in %s using %s. %s", args.binary, isa_name, exc)
        return 1
    protected_entries |= _protected_interiors(uplifter, local_entries, warn, include_interior=scan_interior)
    ranges_to_preserve.extend(rejected_ranges)
    # Neither switch labels nor skipped bodies have a verified terminator.
    opaque_ranges = parsed.switch_case_ranges + [(lo, hi) for lo, hi, _ in parsed.skipped_ranges]
    if opaque_ranges:
        mapped_ranges = binary.mapped_ranges()
        ranges_to_preserve.extend(
            (max(start, base), min(end, base + size))
            for start, end in opaque_ranges
            for base, size in mapped_ranges
            if start < base + size and base < end
        )
        fallthrough_targets.update(end for _, end in opaque_ranges)
    try:
        for decoder in lifters.values():
            protected_entries |= decoder.entries_to_preserve(
                ranges_to_preserve, fallthrough_targets=fallthrough_targets,
            )
    except (ValueError, BackendError) as exc:
        if isinstance(exc, BackendError):
            fail_on_fallback(exc)
        diagnostics.error("failed to recover references from preserved code ranges in %s. %s", args.binary, exc)
        return 1

    xref_count = sum(
        len(function.incoming_references)
        for function in uplifter.function_map.values()
    )
    LOGGER.info("recovered %d incoming reference(s)", xref_count)

    LOGGER.info("removing unreferenced functions")
    free_space = function_remover.run_optimizer(
        binary, uplifter, uplifter.isa, protected_entries=protected_entries,
    )
    LOGGER.info("marked %d function(s) as free space", len(free_space))
    for space in free_space:
        LOGGER.debug(
            "free space %#x (%#x bytes): %s",
            space.start.value,
            space.size,
            space.diagnostic,
        )
    outline_entries = protected_entries | uplifter.self_accessed_entries
    outline_space = free_space
    unwind_space = []
    if unwind_ranges:
        def overlaps_unwind(start: int, length: int) -> bool:
            return any(start < end and first < start + length for first, end in unwind_ranges)

        outline_entries |= {
            function.start_address for function in uplifter.function_map.values()
            if overlaps_unwind(function.start_address, function.length)
        }
        outline_space = []
        for space in free_space:
            (unwind_space if overlaps_unwind(space.start.value, space.size) else outline_space).append(space)

    def warn_outlining(message: str) -> None:
        warn(message, OUTLINING_UNSUPPORTED)

    def outline(*, report: bool) -> outliner.ExtractionResult | None:
        combined = None
        for state, decoder in lifters.items():
            excluded = outline_entries
            if parsed.arm_mixed:
                excluded = excluded.union(
                    fn.start_address for fn in decoder.function_map.values() if fn.arm_state != state
                )
            if report:
                result = outliner.extract_instruction_regions(
                    binary, decoder, decoder.isa, protected_entries=excluded, warn=warn_outlining,
                )
            else:
                result = outliner.run_optimizer(
                    binary, decoder, decoder.isa, outline_space, protected_entries=excluded, warn=warn_outlining,
                )
            if result is None:
                continue
            if combined is None:
                combined = result
            else:
                combined.matches.extend(result.matches)
                combined.selected_matches.extend(result.selected_matches)
                combined.extracted_instructions.extend(result.extracted_instructions)
                combined.modified_ranges.extend(result.modified_ranges)
                combined.layouts.update(result.layouts)
        return combined

    if outline_skip_reason is not None:
        if args.report_outline_matches:
            print(f"outlining skipped: {outline_skip_reason}")
            return 1
        LOGGER.info("outlining skipped: %s", outline_skip_reason)
        outline_result = None
    elif args.report_outline_matches:
        LOGGER.info("searching for profitable outline matches")
        try:
            outline_result = outline(report=True)
        except (ValueError, NotImplementedError) as exc:
            diagnostics.error("cannot report outline matches in %s using %s. %s", args.binary, isa_name, exc)
            return 1
        if outline_result is None:
            print("outlining is not supported by this ISA")
        else:
            print(
                f"{len(outline_result.matches)} profitable basic-block "
                "match(es)"
            )
            for index, match in enumerate(outline_result.matches, start=1):
                print()
                print(f"match {index}:")
                for line in outliner.format_match(match):
                    print(line)
        return 1
    else:
        LOGGER.info("outlining repeated instruction regions")
        try:
            outline_result = outline(report=False)
        except (ValueError, NotImplementedError) as exc:
            diagnostics.error("outlining failed for %s using %s. %s", args.binary, isa_name, exc)
            return 1

    if outline_result is not None:
        LOGGER.info(
            "selected %d of %d outline match(es)",
            len(outline_result.selected_matches),
            len(outline_result.matches),
        )
        if outline_rewrites is not None:
            outline_rewrites.extend(outline_result.function_rewrites())
        if unwind_ranges:
            free_space = sorted((*outline_space, *unwind_space), key=lambda space: space.start.value)

    LOGGER.info("filling %d free space range(s) with 0xff", len(free_space))
    for space in free_space:
        try:
            binary.write(space.start.value, b"\xff" * space.size)
        except ValueError as exc:
            diagnostics.error("cannot fill %d freed bytes at %#x in %s. %s", space.size, space.start.value, args.binary, exc)
            return 1

    modified_ranges = outline_result.modified_ranges if outline_result is not None else []
    if isinstance(binary, PE) and free_space and binary.update_checksum():
        modified_ranges.append(FreeSpace(Address.absolute(binary.checksum_address), 4))
    freed = []
    if in_memory_receipt is not None or args.receipt is not None:
        freed = binary.permissions_for(
            (space.start.value, space.start.value + space.size) for space in free_space
        )
    if in_memory_receipt is not None:
        in_memory_receipt.clear()
        in_memory_receipt.update(_receipt_data(freed, modified_ranges))
    else:
        output = args.output
        if output is None:
            output = args.binary.with_name(args.binary.name + ".codezip")
        if args.receipt is not None and _same_destination(output, args.receipt):
            diagnostics.error("receipt and output binary must be different files (%s and %s)", args.receipt, output)
            return 1

        LOGGER.info("writing modified binary to %s", output)
        try:
            binary.write_to_disk(output)
        except OSError as exc:
            diagnostics.error("cannot write modified binary to %s. %s", output, exc)
            return 1

        if args.receipt is not None:
            LOGGER.info("writing receipt to %s", args.receipt)
            try:
                args.receipt.write_text(_render_receipt(freed, modified_ranges), encoding="utf-8")
            except OSError as exc:
                diagnostics.error("modified binary written to %s, but cannot write receipt to %s. %s", output, args.receipt, exc)
                return 1

    if report_space:
        remaining = sum(space.size for space in free_space)
        used = 0
        if outline_result is not None:
            used = sum(
                instruction.length
                for block in outline_result.extracted_instructions
                for instruction in block.instructions
            )
        print(
            f"codezip reclaimed {remaining + used:,} bytes, used {used:,} bytes for outlined code, "
            f"and left {remaining:,} bytes free in {len(free_space):,} ranges.",
            file=sys.stderr,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args, flags = parser.parse_known_args(argv)
    diagnostics = Diagnostics(parser.prog, overrides=CODEZIP_DEFAULTS.copy())
    remaining = diagnostics.configure(flags, CODEZIP_WARNINGS)
    if remaining:
        parser.error("unrecognized arguments: " + " ".join(remaining))
    try:
        return run_pipeline(args, diagnostics=diagnostics, report_space=True)
    except (WarningError, ValueError, OSError, ELFError, BackendError) as exc:
        diagnostics.error(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
