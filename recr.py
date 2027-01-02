#!/usr/bin/env python3
"""Compile C hooks and assembly patches or helpers and place them in a binary."""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence, Set
from contextlib import ExitStack, redirect_stdout
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from itertools import chain
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

from elftools.common.exceptions import ELFError
from elftools.elf.elffile import ELFFile
import yaml

from binary.binary import Binary
from binary.elf import ELF, reference_ranges
from binary.pe import PE
from binary.permissions import PermissionRange, format_permissions, parse_permissions
import cache
import codezip
import gpu
from diagnostics import (
    CODEZIP_DEFAULTS, CODEZIP_WARNINGS, GHIDRA_ENTRY_POINT_MISMATCH, GHIDRA_OVERLAY, INVALID_FUNCTION_EXTENT,
    OVERLAPPING_SEGMENTS, Diagnostics, Warning, WarningError, warning_help,
)
from input_parser import ParseError, ParseResult, parse_re_file
from ir import Address, AddressKind, FreeSpace, Function, Instruction, InstructionType
from isa import AArch64ISA, ArmISA
from isa.aarch64.encoding import (
    ADR, ADRP, address_constant, branch_immediate as a64_branch_immediate, data_immediate as a64_data_immediate,
)
from isa.armv7a import bx_pc, literal_displacement_limit, pc_offset as arm_pc_offset
from isa.cortex_m3.armv7a_alu import (
    needs_copy_search, pc_alu_period, pc_alu_sites, pc_copy_offset, pc_write, pc_write_branch_target, pc_write_sites,
)
from isa.cortex_m3.encoding import (
    adr_constant, branch_encoding as thumb_branch_encoding, it_mask, moves_pc, pc_data_displacement_range, pc_data_offset,
    pc_move_adr, signed_delta as arm_signed_delta,
)
from isa.isa import ISA
from isa.mips import MIPS32ISA, encoding as mips_enc
from isa.powerpc import PPC32ISA, encoding as ppc_enc
from isa.riscv import RISCV32ISA, RISCV64ISA
from isa.riscv.encoding import UPPER, may_disable_compressed, relocation_immediate
from isa.x86_64 import X86_64ISA, X86ISA
from optimizers.outliner import FunctionRewrite
from parsers.alignment import join_alignment_gaps
from parsers.base import SplitFunction
from parsers.ghidra_db import read_program
from parsers.ghidra_project import locate_database, project_directory
from parsers.yaml import EXTENSIONS as YAML_EXTENSIONS
from recompiler import (
    assembly_patches as assembly, compaction_cache, patch_arm, patch_sites, patch_x86, pe as pe_link, powerpc, powerpc_elfv1,
    riscv,
)
from recompiler.arm_target import A_PROFILE, ArmMapping, application_mapping, context_mapping
from recompiler.c_source import HOOK_PREFIX, HookScan, scan_hooks, template_prototypes
from recompiler.compiler import CompilerError, assemble_unit, compile_unit, discover_unit, import_header, link_extension
from recompiler.docs import documentation
from recompiler.exports import IDENTIFIER, Exports, read_exports
from recompiler.growth import Growth
from recompiler.inspection import Entry, Inspection, Rejection, inspect_interiors, select_entries
from recompiler.patchstream import build_patch_output, select_patch_ranges
from recompiler.placement import (
    Fragment, Object, Space, Symbol, extension_saves_x87_pointer, place, validate_relocations,
    x86_original_entries,
)
from recompiler.plan import BuildPlan, address_bounds
from recompiler.raw import FUNCTION_OUTSIDE_EXECUTABLE_RANGE, SKIP_SHORT_FUNCTIONS, RawInput, RawManifest, read_raw_input
from recompiler.target import PPC_MACHINES, Target, X86_MACHINES
from uplifter import FunctionExtentError, FunctionFallthroughError, Uplifter


__version__ = "14"

_ASSEMBLY_SUFFIX = ".re.s"
_SOURCE_SUFFIXES = (".re.c", _ASSEMBLY_SUFFIX)
_INSPECT_USAGE = "recr --inspect INPUT EXPORT SYMBOL ... [--json]"
_EXPORT_HELP = (
    "See recr --docs headless to import a binary, recr --docs project for saved programs "
    "or recr --docs ghidra for XML exports."
)

IGNORING_THUNK_FUNCTION = "ignoring-thunk-function"
GHIDRA_LABEL_NAME = "ghidra-label-name"
MISSING_PROTOTYPE = "missing-prototype"
UNDEFINED_TYPE = "undefined-type"
PARAMETER_STORAGE = "parameter-storage"
RAW_PIE = "raw-pie"
REPLACEMENT_REFERENCE = "replacement-reference"
NEW_SECTION = "new-section"
RECR_WARNINGS = {
    **CODEZIP_WARNINGS,
    NEW_SECTION: "placement needs an additional ELF or PE section (enabled by default)",
    FUNCTION_OUTSIDE_EXECUTABLE_RANGE: "a raw function falls outside executable regions",
    SKIP_SHORT_FUNCTIONS: "a raw function is shorter than the target instruction alignment",
    IGNORING_THUNK_FUNCTION: "a short hook candidate is ignored as a presumed thunk",
    GHIDRA_LABEL_NAME: "a saved data label clashes with a C keyword or import header macro (enabled by default)",
    MISSING_PROTOTYPE: "a missing Ghidra hook prototype is taken from source (enabled by default)",
    UNDEFINED_TYPE: "a Ghidra undefined type is treated as an unsigned integer (enabled by default)",
    PARAMETER_STORAGE: "a saved hook parameter location differs from the compiler ABI (enabled by default)",
    RAW_PIE: "a raw ELF extension requires a load-time relocation (enabled by default)",
    REPLACEMENT_REFERENCE: "a possible reference into a reclaimed hook body (enabled by default)",
}


@dataclass(frozen=True)
class Hook:
    name: str
    start: int
    instructions: tuple[Instruction, ...]
    landing_pad: bytes
    unwind: bytes = b""
    body_ranges: tuple[tuple[int, int], ...] = ()
    plt_slot: int | None = None
    preserved_ranges: tuple[tuple[int, int], ...] = ()
    direct: bool = False
    word_fetch: bool = False
    short: bool = False

    @property
    def resume(self) -> int:
        last = self.instructions[-1]
        return last.address + last.length

    @property
    def size(self) -> int:
        return self.resume - self.start


@dataclass(frozen=True)
class TrampolineWindow:
    size: int
    return_bounds: tuple[int, int]
    bounds: tuple[int, int]
    alignment: int
    residue: int
    allowed_starts: tuple[int, ...] | None = None


class HookError(ValueError):
    """A hook validation failure with a stable reason for diagnostics."""

    def __init__(self, reason: str, message: str, *, forceable: bool = False) -> None:
        super().__init__(message)
        self.reason = reason
        self.forceable = forceable


def _select_hook_function(
    name: str, exports: Exports, diagnostics: Diagnostics, *, at: int | None = None, template: bool = False,
) -> tuple[Function, Function | None]:
    errors = exports.overlay_errors.get(name)
    if errors and (at is None or at in errors):
        raise HookError(GHIDRA_OVERLAY, errors[at] if at is not None else next(iter(errors.values())))
    functions = exports.functions.get(name, [])
    thunk_targets = exports.thunk_targets

    def candidates() -> str:
        if not functions:
            return "Check the final component of the function name in the export and its executable mapping"
        entries = ", ".join(f"{f.name!r} at {f.start_address:#x} ({f.length} bytes)" for f in functions)
        return f"Candidates are {entries}"

    if at is not None:
        matches = [function for function in functions if function.start_address == at]
        if len(matches) != 1:
            raise HookError(
                "ambiguous-name" if matches else "unmatched-name",
                f"hook {name!r} must match exactly one original function at {at:#x}, found {len(matches)}. {candidates()}",
            )
        functions = matches
    if thunk_targets is not None:
        bodies = {}
        for function in functions:
            body = thunk_targets.get(function.start_address, function)
            if body is None:
                raise HookError(
                    "missing-thunk-target",
                    f"hook {name!r} at {function.start_address:#x} has no mapped Ghidra thunk target",
                )
            bodies[body.start_address] = body
        if len(bodies) == 1:
            return next(iter(bodies.values())), None
    elif len(functions) == 1:
        return functions[0], None
    elif len(functions) == 2:
        shorter, longer = sorted(functions, key=lambda function: function.length)
        if shorter.length < 8 and shorter.length < longer.length and shorter.start_address != longer.start_address:
            diagnostics.warn(
                f"ignoring presumed thunk {shorter.name!r} at {shorter.start_address:#x} "
                f"({shorter.length} bytes) for hook {name!r}. Choosing "
                f"{longer.name!r} at {longer.start_address:#x} ({longer.length} bytes)",
                IGNORING_THUNK_FUNCTION,
            )
            return longer, shorter
    detail = candidates()
    if functions and not template:
        detail += f". Use @@{name} and --hook-entry {name}=ADDRESS to select an entry"
    raise HookError(
        "ambiguous-name" if functions else "unmatched-name",
        f"hook {name!r} must match exactly one original function, found {len(functions)}. {detail}",
    )


def _thunk_imports(exports: Exports, selected: Mapping[str, Function], names: set[str]) -> dict[str, str]:
    """Route imports of a hooked body and its explicit aliases through one trampoline."""
    if not exports.thunk_targets:
        return {}
    hooks = {function.start_address: name for name, function in selected.items()}
    originals = {}
    for entry, body in exports.thunk_targets.items():
        if body is not None and body.start_address in hooks:
            originals[entry] = originals[body.start_address] = hooks[body.start_address]
    aliases = {}
    for name in (names & exports.functions.keys()) - exports.overlay_errors.keys():
        choices = {originals.get(entry) for entry in exports.addresses.get(name, ())}
        if len(choices) == 1 and None not in choices:
            hook, = choices
            if name not in selected or name == hook:
                aliases[name] = hook
    return aliases


def _hook_declaration(
    name: str, function: Function, exports: Exports, diagnostics: Diagnostics, *, manifest: bool, saved: bool = False,
) -> str | None:
    key = name, function.start_address
    convention = exports.unsupported_hook_conventions.get(key)
    if convention is not None:
        abi = "the Windows i386 C ABI" if exports.target.pe_image_base is not None else "the System V i386 ABI"
        raise HookError(
            "unsupported-calling-convention",
            f"hook {function.name!r} at {function.start_address:#x} has unsupported i386 calling "
            f"convention {convention!r}. Hooks require {abi}.",
        )
    declaration = exports.function_declarations.get(key)
    if declaration is not None:
        return declaration
    if manifest:
        raise HookError(
            "missing-prototype",
            f"raw manifest has no declaration for hook {name!r}. "
            "Add a C function prototype to its 'declaration' field.",
        )
    origin = "Saved Ghidra program" if saved else "Ghidra XML export"
    message = f"{origin} has no usable prototype for {function.name!r} at {function.start_address:#x}."
    if key in exports.missing_hook_prototypes:
        diagnostics.warn(
            f"{message} Using the source prototype for @{name}. Verify the ABI or use 'Commit Params/Return' in Ghidra.",
            MISSING_PROTOTYPE,
        )
        return None
    signature = exports.unsupported_hook_prototypes.get(key)
    detail = (
        f"Recr cannot translate the exported signature {signature!r} into a hook declaration."
        if signature else "Check the calling convention and types in Ghidra."
    )
    raise HookError("unsupported-prototype", f"{message} {detail}")


def _force_hook_hint(name: str) -> str:
    return f"Use @@{name} to override this check. This is risky if a jump or pointer needs the overwritten bytes."


def _split_hook_error(name: str, split: SplitFunction | None = None) -> HookError:
    detail = f" {split.join_error}." if split and split.join_error else ""
    hint = f"Use @@{name} to request a hook within its entry range"
    if split:
        ranges = split.hook_ranges
        if any(hi > lo for (_, hi), (lo, _) in zip(ranges, ranges[1:])):
            hint = "Even a forced hook requires non-overlapping ranges"
        elif not any(lo == split.function.start_address for lo, _ in ranges):
            hint = "Even a forced hook requires the entry at the start of a body range"
        elif ranges[0][0] != split.function.start_address:
            hint += ". Keep the earlier cold block in the function. See recr --docs troubleshooting"
    return HookError(
        "ghidra-noncontiguous-function",
        f"hook {name!r} has a non-contiguous Ghidra body.{detail} {hint}",
    )


def _warn_type_assumptions(
    label: str, assumptions: frozenset[tuple[str, str]], diagnostics: Diagnostics,
) -> None:
    if assumptions:
        substitutions = ", ".join(f"{original} as {replacement}" for original, replacement in sorted(assumptions))
        diagnostics.warn(f"{label} treats Ghidra {substitutions}. Verify the original ABI.", UNDEFINED_TYPE)


def _local_successors(instruction: Instruction, uplifter: Uplifter) -> Iterator[int]:
    if instruction.type is InstructionType.CALL:
        # A call can reach a different function between the ranges. Its
        # continuation may coincide with the callee and appear only once.
        if (continuation := uplifter.extent_fallthrough(instruction)) is not None:
            yield continuation
    else:
        yield from (target.value for target in instruction.flows_to if target.kind is AddressKind.ABSOLUTE)


def _split_preservation(
    function: Function, ranges: tuple[tuple[int, int], ...], uplifter: Uplifter, resume: int,
) -> tuple[tuple[int, int], ...]:
    """Keep forward gaps and any earlier gaps that could contain omitted code."""
    if not ranges:
        return ()
    entry = function.start_address
    first, end = ranges[0][0], ranges[-1][1]
    if first == entry:
        return ((first, end),)
    earlier = tuple((lo, hi) for lo, hi in ranges if lo < entry)
    # A path through omitted bytes could fall straight into the patched
    # entry without a branch for the image-wide reference scan to find.
    decoded = {i.address: i for block in function.basic_blocks for i in block.instructions}
    targets = {
        target for instruction in decoded.values() for target in _local_successors(instruction, uplifter)
        if first <= target < end and target not in decoded
    }
    seen: set[int] = set()
    while targets:
        address = targets.pop()
        if address in seen or address in decoded:
            continue
        seen.add(address)
        label = f"hook {function.name!r} at {entry:#x}"
        if any(lo <= address < hi for lo, hi in ranges):
            raise HookError("invalid-extent", f"{label} has gap flow to a non-instruction boundary at {address:#x}")
        try:
            instruction = uplifter.isa.disassemble(uplifter.binary, address)
        except (ValueError, NotImplementedError) as exc:
            raise HookError("invalid-extent", f"{label} cannot verify gap at {address:#x}. {exc}") from exc
        if isinstance(uplifter.isa, ArmISA) and uplifter.isa.thumb and it_mask(
            int.from_bytes(instruction.original_data, "little"), instruction.length,
        ):
            raise HookError("entry-control-flow", f"{label} cannot verify a Thumb IT block in a gap at {address:#x}")
        if address < entry < address + instruction.length:
            raise HookError("invalid-extent", f"{label} overlaps an instruction at {address:#x}")
        if uplifter.extent_fallthrough(instruction) == entry:
            raise HookError("entry-local-control-flow", f"{label} has a gap that falls through to the entry")
        for target in instruction.flows_to:
            if (target.kind is AddressKind.ABSOLUTE and entry <= target.value < resume
                    and not (instruction.type is InstructionType.CALL and target.value == entry)):
                raise HookError("entry-local-control-flow", f"{label} has flow from {address:#x} into its entry window")
        targets.update(target for target in _local_successors(instruction, uplifter) if first <= target < end)
    if seen or function.has_unk_local_reference():
        return ((first, end),)
    return (*earlier, (entry, end))


def _hook(
    name: str, function: Function, binary: Binary, uplifter: Uplifter, exports: Exports,
    switch_case_ranges: list[tuple[int, int]], *, force: bool,
    body_ranges: tuple[tuple[int, int], ...] = (), replay: bool = True,
) -> Hook:
    """Prefer a direct jump. Retry PE entries using a complete rel8 window."""
    def candidate(size: int) -> Hook:
        return _hook_window(name, function, binary, uplifter, exports, switch_case_ranges,
                            force=force, body_ranges=body_ranges, jump_size=size, replay=replay)

    try:
        return candidate(exports.target.jump_size)
    except HookError as error:
        if not isinstance(binary, PE) or error.reason not in {
            "short-entry-window", "entry-reference", "entry-symbol", "loader-overlap", "entry-control-flow",
            "entry-local-control-flow", "switch-case-overlap", "unwind",
        }:
            raise
        try:
            short = candidate(2)
        except HookError:
            raise error from None
        if short.size >= exports.target.jump_size:
            raise
        return replace(short, short=True)


def _hook_window(
    name: str, function: Function, binary: Binary, uplifter: Uplifter, exports: Exports,
    switch_case_ranges: list[tuple[int, int]], *, force: bool,
    body_ranges: tuple[tuple[int, int], ...], jump_size: int, replay: bool,
) -> Hook:
    target = exports.target
    if target.arm_mixed and function.arm_state:
        target = replace(target, isa=function.arm_state)
    entry = function.start_address
    label = f"hook {function.name!r} at {entry:#x}"
    guard = binary.guard_cf if isinstance(binary, PE) else None
    if isinstance(binary, PE) and (reason := binary.dynamic_relocations.unsupported):
        raise HookError("loader-overlap", f"{label} cannot verify the targets of PE dynamic relocations. {reason}")
    if isinstance(binary, ELF) and any(segment.contains(entry) for segment in binary.overlapping_loads):
        raise HookError(OVERLAPPING_SEGMENTS, f"{label} cannot patch a segment with overlapping PT_LOAD file ranges")
    limit = body_ranges[-1][1] if body_ranges else entry + function.length
    entry_limit = limit
    if body_ranges:
        if not force:
            raise _split_hook_error(name)
        if any(hi > next_lo for (_, hi), (next_lo, _) in zip(body_ranges, body_ranges[1:])):
            raise HookError("invalid-extent", f"{label} has an invalid extent. Ghidra body ranges overlap")
        entry_limit = next((hi for lo, hi in body_ranges if lo == entry), None)
        if entry_limit is None:
            raise HookError("invalid-extent", f"{label} requires the entry at the start of a body range")
        if entry % target.alignment:
            raise HookError("invalid-extent", f"{label} requires {target.alignment}-byte alignment")
    for lo, hi in body_ranges or ((entry, limit),):
        if not any(segment.flags & 1 and segment.start <= lo < hi <= segment.start + segment.size
                   for segment in exports.segments):
            message = (
                f"{label} has a range [{lo:#x}, {hi:#x}) outside file-backed executable memory"
                if body_ranges else
                f"{label} is not in file-backed executable memory. Its extent ends at {limit:#x} (exclusive)"
            )
            raise HookError("non-executable-extent", message)
    if isinstance(uplifter.isa, MIPS32ISA) and uplifter.isa.in_delay_slot(binary, entry):
        raise HookError("entry-control-flow", f"{label} may start in a MIPS delay slot")
    if isinstance(uplifter.isa, PPC32ISA) and uplifter.isa.in_prefixed_suffix(binary, entry):
        raise HookError("entry-control-flow", f"{label} may start in a PowerPC instruction suffix")
    pad = target.landing_pad
    if pad and binary.read(entry, min(entry_limit - entry, len(pad))) != pad:
        pad = b""
    if target.machine == "EM_RISCV" and "zicfilp" in uplifter.isa.extensions.names and entry_limit - entry >= 4:
        first = binary.read(entry, 4)
        if int.from_bytes(first, "little") & 0xfff == 0x17:
            pad = first
    start = entry + len(pad)
    if target.elfv1 and entry not in target.elfv1.by_entry:
        raise HookError("entry-control-flow", f"{label} lacks an ELFv1 function descriptor")
    if target.elfv2:
        # Global callers establish r2 from r12. Local callers already have
        # r2 and bypass those instructions. Both enter the same hook here.
        local = binary.ppc64_local_entries.get(entry, 0) if isinstance(binary, ELF) else 0
        prefix = binary.read(entry, min(8, entry_limit - entry))
        if powerpc.toc_prologue(prefix, target.byteorder) and local in (0, 8):
            start += 8
        elif local or int.from_bytes(prefix[:4], target.byteorder) >> 16 == 0x3C4C:
            raise HookError("entry-control-flow", f"{label} has an unsupported PowerPC64 global entry")
    if body_ranges and entry_limit - start < jump_size:
        raise HookError(
            "short-entry-window",
            f"{label} needs a {jump_size}-byte entry window within its entry range "
            f"[{entry:#x}, {entry_limit:#x})",
        )
    try:
        uplifter.uplift_function(function, require_terminator=not force, body_ranges=body_ranges)
    except FunctionFallthroughError as exc:
        raise HookError("extent-fallthrough", f"{exc}. {_force_hook_hint(name)}") from exc
    except ValueError as exc:
        raise HookError("invalid-extent" if isinstance(exc, FunctionExtentError) else "uplift", str(exc)) from exc
    entry_index = next(i for i, block in enumerate(function.basic_blocks) if block.start_location.value == entry)
    first_block = function.basic_blocks[entry_index].instructions
    # The decoded CET landing pad can include prefixes before or after F3.
    if not pad and isinstance(uplifter.isa, X86ISA) and uplifter.isa.is_landing_pad(first_block[0]):
        pad = first_block[0].original_data
        start = entry + len(pad)
    if isinstance(binary, PE):
        if pad and any(lo < start and entry < hi for lo, hi in binary.dynamic_relocations.ranges):
            raise HookError("loader-overlap", f"{label} has a DVRT fixup on its entry landing pad")
        # Keep verified NOPs in place and retain their length in the
        # trampoline so the unwind offsets remain relative to the entry.
        for lo, hi in sorted(binary.dynamic_relocations.inert_prefixes):
            if lo == start and hi <= entry_limit:
                pad += binary.read(lo, hi - lo)
                start = hi
    end = start
    stolen = []
    if not force and function.has_unk_local_reference():
        unresolved = {
            ref.from_.value for ref in function.outgoing_references if ref.to.kind is AddressKind.UNK_LOCAL
        }
        tail = first_block[-1]
        import_thunk = (
            isinstance(binary, PE) and unresolved == {start} and tail.address == start
            and tail.address + tail.length == limit and pe_link.import_tail_jump(binary, tail)
        )
        if not import_thunk:
            raise HookError(
                "unresolved-local-flow",
                f"{label} has unresolved local control flow from {min(unresolved):#x}. "
                f"The entry window cannot be verified. {_force_hook_hint(name)}"
            )
    # A compressed conditional branch can end the first block before there
    # is room for a JAL. Continue along its fallthrough to cover whole instructions.
    across_fallthrough = target.compressed or (force and target.thumb)
    blocks = function.basic_blocks[entry_index:] if across_fallthrough else [function.basic_blocks[entry_index]]
    for instruction in chain.from_iterable(block.instructions for block in blocks):
        if instruction.address < start:
            continue
        if instruction.address != end or end + instruction.length > entry_limit:
            break
        if isinstance(uplifter.isa, X86ISA) and uplifter.isa.is_landing_pad(instruction):
            raise HookError(
                "entry-control-flow",
                f"{label} cannot overwrite an ENDBR landing pad at {instruction.address:#x}",
            )
        if instruction.type is InstructionType.RET and target.machine in X86_MACHINES:
            data = instruction.original_data
            if data not in (b"\xc3", b"\xf3\xc3") and not (len(data) == 3 and data[0] == 0xc2):
                break
        branch = instruction.type is InstructionType.BRANCH
        direct = branch and instruction.flows_to and instruction.flows_to[0].kind is AddressKind.ABSOLUTE
        if target.thumb and (
            instruction.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT)
            or (branch and not direct)
            or instruction.context_dependent or instruction.thumb_ee
            or it_mask(int.from_bytes(instruction.original_data, "little"), instruction.length)
        ):
            raise HookError(
                "entry-control-flow",
                f"{label} cannot move Thumb control flow or an IT block at {instruction.address:#x}",
            )
        if (target.machine in ("EM_AARCH64", "EM_MIPS", *PPC_MACHINES) or target.isa == "armv7a") and (
            instruction.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT)
            or (branch and not direct)
            or instruction.context_dependent
            or isinstance(uplifter.isa, MIPS32ISA) and uplifter.isa.has_barrier(instruction)
        ):
            arch = {"EM_ARM": "ARM", "EM_MIPS": "MIPS", "EM_AARCH64": "AArch64"}.get(target.machine, "PowerPC")
            raise HookError(
                "entry-control-flow",
                f"{label} cannot move {arch} control flow or a context-dependent instruction at {instruction.address:#x}",
            )
        if isinstance(uplifter.isa, (RISCV32ISA, RISCV64ISA)) and uplifter.isa.is_semihosting_marker(instruction):
            raise HookError(
                "entry-control-flow",
                f"{label} cannot overwrite a RISC-V semihosting sequence at {instruction.address:#x}",
            )
        if isinstance(uplifter.isa, ArmISA) and uplifter.isa.accesses_system_state(instruction):
            raise HookError(
                "entry-control-flow",
                f"{label} cannot move ARM system state access at {instruction.address:#x} into a trampoline",
            )
        stolen.append(instruction)
        end += instruction.length
        if end - start >= jump_size:
            break
        if across_fallthrough and uplifter.isa.fallthrough_target(instruction) != end:
            break
    if end - start < jump_size:
        raise HookError(
            "short-entry-window",
            f"{label} has no {jump_size}-byte entry window. Only {end - start} usable bytes from {start:#x}",
        )
    targets = chain(exports.references, exports.local_jumps)
    reference = min((address for address in targets if start < address < end), default=None)
    window = f"[{start:#x}, {end:#x})"
    if guard:
        # A loader continuation can resume with a live frame even when its
        # address coincides with a function entry or an entry landing pad.
        resume = min((binary.image_base + rva for rva in chain(guard.continuations, guard.jump_entries)
                      if entry <= binary.image_base + rva < end), default=None)
        if resume is not None:
            raise HookError("entry-reference", f"{label} redirects a PE loader continuation at {resume:#x}")
    loader = None
    plt_slot = None
    plt = exports.plt_hooks.get((name, entry)) if force and isinstance(binary, ELF) else None
    if plt is not None and len(stolen) == 1 and (start, end) == (plt.jump, plt.end):
        instruction = stolen[0]
        raw = instruction.original_data
        if (instruction.type is InstructionType.BRANCH and raw[:2] == b"\xff\x25"
                and end + int.from_bytes(raw[2:], "little", signed=True) == plt.slot):
            plt_slot = plt.slot
    if isinstance(binary, (ELF, PE)):
        if isinstance(binary, PE):
            loader = binary.patch_metadata
            dynamic = binary.dynamic_relocations
            if dynamic.rf_records and any(lo < end and start < hi for lo, hi in dynamic.sites):
                raise HookError("loader-overlap", f"{label} overlaps PE loader bytes at a DVRT site in {window}")
            if any(entry <= address < end for address in dynamic.targets) or any(
                lo < end and start < hi for lo, hi in dynamic.accesses
            ):
                raise HookError("entry-reference", f"{label} intersects a DVRT reference in {window}")
        elif plt_slot is not None:
            loader = binary.loader_fixup_metadata
        else:
            loader = binary.loader_metadata
        if any(lo < end and start < hi for lo, hi in loader.ranges):
            raise HookError(
                "loader-overlap", f"{label} overlaps {type(binary).__name__} loader bytes in its entry window {window}",
            )
        reference = min((address for address in loader.targets if start < address < end), default=reference)
    case_address = min((
        max(entry, case_start) for case_start, case_end in switch_case_ranges
        if case_start < end and entry < case_end
    ), default=None)
    if case_address is not None:
        raise HookError(
            "switch-case-overlap",
            f"{label} overlaps a Ghidra switch case at {case_address:#x} in its entry span [{entry:#x}, {end:#x})",
        )
    if reference is not None:
        detail = exports.reference_description(reference, loader=loader is not None and reference in loader.targets)
        raise HookError(
            "entry-reference",
            f"hook {function.name!r} has a reference into its entry window {window} at {reference:#x}"
            + (f" ({detail})" if detail else ""),
        )
    for symbol, address_set in exports.addresses.items():
        address = min((candidate for candidate in address_set if start < candidate < end), default=None)
        if address is not None:
            raise HookError(
                "entry-symbol",
                f"hook {function.name!r} has a symbol inside its entry window {window}. {symbol!r} points to {address:#x}",
            )
    for block in function.basic_blocks:
        if (body_ranges and block.start_location.value < entry
                and uplifter.extent_fallthrough(block.instructions[-1]) == entry):
            raise HookError("entry-local-control-flow", f"{label} has an earlier fragment that falls through to the entry")
        for instruction in block.instructions:
            if isinstance(uplifter.isa, (ArmISA, AArch64ISA)):
                literal = patch_arm.literal_span(uplifter.isa, instruction)
                if literal and literal[0] < end and start < literal[1]:
                    verb = "writes" if patch_arm.literal_is_store(instruction) else "reads"
                    raise HookError("entry-reference", f"{label} {verb} a literal overlapping its entry window {window}")
            if instruction.type in (InstructionType.CALL, InstructionType.BRANCH):
                transfers = instruction.flows_to[:1]
            elif target.isa == "armv7a" and instruction.type is InstructionType.RET:
                # An exception return can restore either instruction state.
                # Test every explicit outcome, excluding predicate failure.
                transfers = instruction.flows_to
                if uplifter.isa.fallthrough_target(instruction) is not None:
                    transfers = transfers[:-1]
            else:
                continue
            for transfer in transfers:
                if transfer.kind is not AddressKind.ABSOLUTE:
                    continue
                destination = transfer.value
                if start < destination < end or (
                    instruction.type is not InstructionType.CALL and entry <= destination <= start
                ):
                    raise HookError(
                        "entry-local-control-flow",
                        f"{label} has control flow into its entry window {window} "
                        f"from instruction {instruction.address:#x} to {destination:#x} ({instruction.type.name.lower()})"
                    )
    try:
        unwind = b""
        if isinstance(binary, PE):
            unwind = pe_link.trampoline_unwind(binary, entry, stolen, replay=replay)
    except ValueError as exc:
        raise HookError("unwind", f"{label}. {exc}") from exc
    return Hook(name, start, tuple(stolen), pad, unwind, body_ranges, plt_slot,
                _split_preservation(function, body_ranges, uplifter, end))


def _verified_instruction_interiors(
    image: Binary, isa: ISA, parsed: ParseResult, exports: Exports, sources: set[int],
) -> set[int]:
    """Check whether scanner hits begin inside uniquely decoded x86 instructions."""
    known = exports.references | exports.local_jumps
    for addresses in exports.addresses.values():
        known.update(addresses)
    metadata = image.patch_metadata if isinstance(image, PE) else image.loader_metadata if isinstance(image, ELF) else None
    if metadata is not None:
        known.update(metadata.targets)
    plt_interiors = set()
    if isinstance(image, ELF) and exports.plt_hooks:
        known.update(function.start_address for function in parsed.functions)
        known.update(split.function.start_address for split in parsed.split_functions)
        fixup_ranges = image.loader_fixup_metadata.ranges
        plt_interiors = {
            address for stub in exports.plt_hooks.values()
            if not any(lo < stub.end and stub.jump < hi for lo, hi in fixup_ranges)
            for address in range(stub.jump + 1, stub.end)
            if not any(lo <= address < hi for lo, hi in parsed.switch_case_ranges)
        }
    sources = {
        source for source in sources - known
        if source in plt_interiors or metadata is None or not any(lo <= source < hi for lo, hi in metadata.ranges)
    }
    if not sources:
        return set()

    # Keep any address that could be an alternate entry into the same bytes,
    # including targets originating outside the exported function ranges.
    targets = frozenset(sources)
    executable = (
        image.executable_file_ranges() if isinstance(image, (ELF, PE))
        else [(start, start + size) for start, size in image.mapped_ranges()]
    )
    # A raw image can also take the address of an alternate instruction
    # start with LEA. The general x86-64 address scan omits raw mappings.
    scan_alternates = isa.iter_rip_references if isinstance(isa, X86_64ISA) else isa.iter_address_references
    for start, end in reference_ranges(image, executable):
        sources.difference_update(destination for _, destination in chain(
            isa.iter_control_flow_references(image, start, end, targets),
            scan_alternates(image, start, end, targets),
        ))
    if sources:
        targets = frozenset(sources)
        for start, end in reference_ranges(image):
            sources.difference_update(
                destination for _, destination in isa.iter_pointer_references(image, start, end, targets)
            )

    bodies = [
        (function, ((function.start_address, function.start_address + function.length),), ())
        for function in parsed.functions
    ]
    bodies.extend((split.function, split.ranges, split.ranges) for split in parsed.split_functions)
    interior = sources & plt_interiors
    sources -= interior
    owners: dict[int, list[int]] = {source: [] for source in sources}
    for index, (_, ranges, _) in enumerate(bodies):
        for source in sources:
            if any(lo <= source < hi for lo, hi in ranges):
                owners[source].append(index)
    uplifter = Uplifter(exports.target.isa, image, noreturn_entries=parsed.noreturn_entries)
    checked: dict[int, list[Instruction]] = {}
    for source, candidates in owners.items():
        if len(candidates) != 1:
            continue
        index, = candidates
        if index not in checked:
            function, ranges, split_ranges = bodies[index]
            decoded = replace(function, basic_blocks=[], incoming_references=[], outgoing_references=[])
            checked[index] = []
            try:
                uplifter.uplift_function(decoded, require_terminator=True, body_ranges=split_ranges)
            except (ValueError, NotImplementedError):
                continue
            if decoded.has_unk_local_reference():
                continue
            if split_ranges and any(
                ref.to.kind is AddressKind.ABSOLUTE
                and ranges[0][0] <= ref.to.value < ranges[-1][1]
                and not any(lo <= ref.to.value < hi for lo, hi in ranges)
                for ref in decoded.outgoing_references
            ):
                continue
            checked[index] = [instruction for block in decoded.basic_blocks for instruction in block.instructions]
        if any(insn.address < source < insn.address + insn.length for insn in checked[index]):
            interior.add(source)
    return interior


def _check_arm_hook_literals(
    hooks: Sequence[Hook], selected: Mapping[str, Function], lifters: Mapping[str, Uplifter],
) -> None:
    """An original or trampoline can access the first word of another hook."""
    windows = sorted((hook.start, hook.resume, hook.name) for hook in hooks)
    for name, function in selected.items():
        decoder = lifters[function.arm_state].isa
        for block in function.basic_blocks:
            for instruction in block.instructions:
                span = decoder.literal_span(instruction)
                if span is None:
                    continue
                lo, hi = span
                index = bisect_right(windows, hi - 1, key=lambda window: window[0]) - 1
                if index >= 0 and windows[index][1] > lo:
                    verb = "writes" if patch_arm.literal_is_store(instruction) else "reads"
                    raise ValueError(
                        f"hook {name!r} {verb} a literal overlapping the entry window of {windows[index][2]!r}"
                    )


def _arm_literal_mapping(image: Binary, mapping: ArmMapping | None) -> ArmMapping | None:
    """Use optional Cortex-M ELF mapping symbols to distinguish inline data from Thumb code."""
    if mapping is not None or not isinstance(image, ELF) or image.machine != "EM_ARM":
        return mapping
    with image.path.open("rb") as stream:
        try:
            markers = application_mapping(ELFFile(stream))
        except ValueError:
            # Stripped images and inconsistent markers require a conservative scan.
            return None
    return None if any(marker == "$a" for _, _, marker in markers.spans) else markers


_ARM_LITERAL_KINDS = {"literal load", "literal store"}


def _arm_reference_source(
    image: Binary, isa: ArmISA, source: int, size: int, mapping: ArmMapping | None,
) -> bool:
    """Outside verified instruction ranges either decoder can identify an omitted caller."""
    regions = image.permissions_for(((source, source + size),))
    if sum(region.size for region in regions if region.flags & 1) != size:
        return False
    if mapping is not None:
        first = bisect_right(mapping.spans, source, key=lambda span: span[1])
        stop = bisect_left(mapping.spans, source + size, key=lambda span: span[0])
        expected = "$t" if isa.thumb else "$a"
        if any(state != expected for _, _, state in mapping.spans[first:stop]):
            return False
    return True


def _entry_control_references(
    image: Binary, isa: ISA, start: int, end: int, targets: Set[int], mapping: ArmMapping | None,
) -> Iterator[tuple[int, int, str]]:
    for source, destination in isa.iter_control_flow_references(image, start, end, targets):
        if (isinstance(isa, ArmISA) and not isa.thumb
                and isa.decode_flows(image, source).type is InstructionType.RET):
            # B9.3.20 restores SPSR. Resuming at the first byte of a C
            # hook need not satisfy the calling convention of the hook.
            if _arm_reference_source(image, isa, source, 4, mapping):
                yield source, destination, "exception return"
        else:
            yield source, destination, "control flow"


def _arm_data_references(
    image: Binary, isa: ArmISA, start: int, end: int, halfwords: Set[int], targets: Set[int],
    mapping: ArmMapping | None,
) -> Iterator[tuple[int, int, str]]:
    """An executable literal access can read or overwrite a changed halfword."""
    for source, destination, access in isa.iter_data_references(image, start, end, halfwords):
        if not access:
            if destination in targets:
                yield source, destination, "address"
            continue
        instruction = isa.disassemble(image, source)
        if _arm_reference_source(image, isa, source, instruction.length, mapping):
            yield source, destination, "literal store" if patch_arm.literal_is_store(instruction) else "literal load"


def _hook_reference_errors(
    image: Binary, isa: ISA, target: Target, interior: Mapping[int, Sequence[Hook]],
    selected: dict[str, Function], forced: frozenset[str],
    parsed: ParseResult, exports: Exports, *, audit: bool = False, mapping: ArmMapping | None = None,
) -> Iterator[tuple[str, HookError]]:
    scan_interior = (target.position_independent or isinstance(image, PE)
                     or target.machine in ("EM_386", "EM_MIPS", *PPC_MACHINES))
    scan_extra = any(hook.body_ranges or hook.plt_slot is not None for hooks in interior.values() for hook in hooks)
    if interior and isinstance(image, PE) and isinstance(isa, X86ISA):
        destination = pe_link.rf_interior_reference(image, isa, exports, parsed.switch_case_ranges)
        if destination is not None:
            for name in {hook.name for group in interior.values() for hook in group}:
                yield name, HookError("entry-reference", f"reference to DVRT instruction interior at {destination:#x}")
            return
    if interior and isinstance(isa, X86_64ISA):
        # Scan the displaced instructions and all potential callers, even
        # in fixed-address images. A speculative start can drop a 67H
        # prefix and incorrectly treat an EIP-relative access as RIP-based.
        hits = list(patch_x86.rip_accesses(image, isa, interior.keys()))
        sources = {source for source, _, _ in hits}
        ignored = _verified_instruction_interiors(image, isa, parsed, exports, sources) if hits else set()
        for source, destination, access in hits:
            if source in ignored:
                continue
            for hook in interior[destination]:
                if destination >= hook.start:
                    yield hook.name, HookError(
                        "scanned-entry-reference",
                        f"hook {hook.name!r} has a PC-relative {access} at {source:#x} overlapping "
                        f"its entry window at {destination:#x}",
                    )
    if interior and isinstance(isa, AArch64ISA):
        # Calls and address materializations can still use the entry.
        # A literal load would see the replacement branch as data.
        executable = ((r.start, r.end) for r in image.file_backed_permissions() if r.flags & 1)
        for start, end in reference_ranges(image, executable):
            for source, destination in isa.iter_literal_references(image, start, end, interior.keys()):
                for hook in interior[destination]:
                    yield hook.name, HookError(
                        "scanned-entry-reference",
                        f"hook {hook.name!r} has a literal load at {source:#x} overlapping its entry window "
                        f"at {destination:#x}",
                    )
        if not scan_extra:
            return  # A single A64 word has no other aligned instruction starts.
    if not interior or not (target.machine == "EM_ARM" or scan_interior or scan_extra):
        return
    targets = frozenset(interior)
    if isinstance(isa, ArmISA) and not target.arm_mixed and not target.thumb:
        targets = frozenset(address for address in interior if address % target.alignment == 0)
    pointer_targets = frozenset(
        address for address, hooks in interior.items()
        if address in targets and any(hook.name not in forced and hook.start < address for hook in hooks)
    )
    if (isinstance(image, PE) or target.machine in ("EM_386", "EM_ARM", "EM_MIPS", *PPC_MACHINES)) and pointer_targets:
        for start, end in reference_ranges(image):
            for source, destination in isa.iter_pointer_references(image, start, end, pointer_targets):
                for hook in interior[destination]:
                    if hook.name not in forced and not hook.start <= source < hook.resume:
                        yield hook.name, HookError(
                            "possible-entry-pointer",
                            f"hook {hook.name!r} has a possible pointer from {source:#x}{exports.source_owner(source)} "
                            f"into its entry window at {destination:#x}. {_force_hook_hint(hook.name)}",
                            forceable=True,
                        )
    instruction_starts = {
        name: {instruction.address for block in function.basic_blocks for instruction in block.instructions}
        for name, function in selected.items()
    } if scan_interior or scan_extra else {}
    ranges = (
        image.executable_file_ranges()
        if isinstance(image, (ELF, PE)) and (scan_interior or scan_extra and target.machine != "EM_ARM")
        else [(start, start + size) for start, size in image.mapped_ranges()]
    )
    pending: list[tuple[str, int, str]] = []
    for start, end in reference_ranges(image, ranges):
        if isinstance(isa, ArmISA):
            addresses = _arm_data_references(image, isa, start, end, interior.keys(), targets, mapping)
        elif isinstance(isa, (MIPS32ISA, PPC32ISA)):
            addresses = ((s, d, "memory access" if access else "address")
                         for s, d, access in isa.iter_data_references(image, start, end, targets))
        else:
            addresses = ((s, d, "address") for s, d in isa.iter_address_references(image, start, end, targets))
        references = chain(addresses, _entry_control_references(image, isa, start, end, targets, mapping))
        for source, destination, kind in references:
            for hook in interior[destination]:
                if kind in _ARM_LITERAL_KINDS:
                    yield hook.name, HookError(
                        "scanned-entry-reference",
                        f"hook {hook.name!r} has a {kind} at {source:#x} overlapping its entry window "
                        f"at {destination:#x}",
                    )
                    continue
                if kind == "exception return":
                    yield hook.name, HookError(
                        "scanned-entry-reference",
                        f"hook {hook.name!r} has an exception return from {source:#x} into its entry window "
                        f"at {destination:#x}",
                    )
                    continue
                if isinstance(isa, ArmISA) and destination == hook.start and not hook.body_ranges:
                    continue
                if kind == "memory access" or (
                    target.machine in PPC_MACHINES and kind == "address" and destination > hook.start
                ):
                    yield hook.name, HookError(
                        "scanned-entry-reference",
                        f"hook {hook.name!r} has a reference from {source:#x} into its entry window "
                        f"at {destination:#x} ({kind})",
                    )
                    continue
                scan_hook = scan_interior or hook.body_ranges or hook.plt_slot is not None
                if not (scan_hook or target.machine == "EM_ARM"):
                    continue
                if scan_hook:
                    function = selected[hook.name]
                    entry = function.start_address
                    ranges = hook.body_ranges or ((entry, entry + function.length),)
                    in_body = any(lo <= source < hi for lo, hi in ranges)
                    if (in_body and source not in instruction_starts[hook.name]
                            and target.machine not in ("EM_MIPS", *PPC_MACHINES)):
                        continue
                    # Calls to the entry are valid. An omitted fragment that
                    # transfers back to it could unexpectedly re-enter the hook.
                    omitted = any(lo <= source < hi for lo, hi in hook.preserved_ranges) and not in_body
                    if target.machine == "EM_MIPS" and kind == "address" and in_body:
                        yield hook.name, HookError(
                            "scanned-entry-reference",
                            f"hook {hook.name!r} references its own entry window at {destination:#x} from {source:#x}",
                        )
                        continue
                    if destination <= hook.start and not omitted:
                        continue
                    if (source < entry and destination == entry and kind == "control flow"
                            and source in _instruction_starts({source}, parsed, image, isa)
                            and isa.decode_flows(image, source).type is InstructionType.CALL):
                        continue
                if not hook.start <= source < hook.resume:
                    message = (
                        f"hook {hook.name!r} has a reference from {source:#x} into its entry window at {destination:#x}"
                        f" ({kind}{exports.source_owner(source)})"
                    )
                    if target.machine in X86_MACHINES and (audit or hook.name in forced):
                        pending.append((hook.name, source, message))
                    else:
                        yield hook.name, HookError("scanned-entry-reference", message)
    if pending:
        interiors = _verified_instruction_interiors(image, isa, parsed, exports, {source for _, source, _ in pending})
        for name, source, message in pending:
            forceable = source in interiors
            if audit or not forceable:
                if forceable:
                    message += f". The scan starts inside a decoded instruction. {_force_hook_hint(name)}"
                yield name, HookError("scanned-entry-reference", message, forceable=forceable)


def _hook_reference_targets(hooks: Sequence[Hook], target: Target) -> dict[int, list[Hook]]:
    references: dict[int, list[Hook]] = {}
    for hook in hooks:
        alignment = 2 if target.machine == "EM_ARM" else target.alignment
        start = hook.start - len(hook.landing_pad) if hook.body_ranges else hook.start + alignment
        if target.machine in ("EM_ARM", "EM_AARCH64", "EM_MIPS", *PPC_MACHINES) or (
            target.machine == "EM_X86_64" and not hook.body_ranges
        ):
            start = hook.start
        for address in range(start, hook.resume, alignment):
            references.setdefault(address, []).append(hook)
    return references


def _resolved_hook_errors(
    image: Binary, hooks: Sequence[Hook], lifters: Mapping[str, Uplifter], selected: dict[str, Function],
    forced: frozenset[str], parsed: ParseResult, exports: Exports, mapping: ArmMapping | None,
) -> Iterator[tuple[str, HookError]]:
    """Apply the same per-state reference checks to inspection and builds."""
    target = exports.target
    for state, decoder in lifters.items():
        group = [hook for hook in hooks if (selected[hook.name].arm_state or target.isa) == state]
        if not group:
            continue
        current = replace(target, isa=state) if target.arm_mixed else target
        interior = _hook_reference_targets(group, current)
        if target.arm_mixed and interior:
            # Scan unlisted code too. A32 BLX can enter the second Thumb halfword.
            other = lifters["armv7a" if current.thumb else "armv7a_thumb"].isa
            for lo, size in image.mapped_ranges():
                addresses = _arm_data_references(image, other, lo, lo + size, interior.keys(), interior.keys(), mapping)
                flows = _entry_control_references(image, other, lo, lo + size, interior.keys(), mapping)
                for source, dest, kind in chain(addresses, flows):
                    for hook in interior[dest]:
                        if kind in _ARM_LITERAL_KINDS or kind == "exception return" or hook.start < dest:
                            mode = "Thumb" if current.thumb else "ARM"
                            yield hook.name, HookError(
                                "scanned-entry-reference",
                                f"interworking reference from {source:#x} into {mode} entry window "
                                f"at {dest:#x} ({kind})",
                            )
        yield from _hook_reference_errors(
            image, decoder.isa, current, interior, selected, forced, parsed, exports, mapping=mapping,
        )


def _check_entry_references(
    image: Binary, hooks: list[Hook], lifters: Mapping[str, Uplifter], selected: dict[str, Function],
    forced: frozenset[str], parsed: ParseResult, exports: Exports, mapping: ArmMapping | None,
) -> Iterator[tuple[str, HookError]]:
    """Retry PE windows rejected by the image-wide scan in one more batch."""
    errors = _resolved_hook_errors(image, hooks, lifters, selected, forced, parsed, exports, mapping)
    if not isinstance(image, PE):
        yield from errors
        return
    failures = {}
    for name, error in errors:
        failures.setdefault(name, error)
    retry = {}
    for index, hook in enumerate(hooks):
        if hook.short or hook.name not in failures:
            continue
        try:
            short = _hook_window(
                hook.name, selected[hook.name], image, lifters[exports.target.isa], exports,
                parsed.switch_case_ranges, force=hook.name in forced, body_ranges=hook.body_ranges,
                jump_size=2, replay=False,
            )
        except HookError:
            continue
        if short.resume < hook.resume:
            retry[index] = replace(short, short=True)
    if retry:
        rejected = {name for name, _ in _resolved_hook_errors(
            image, list(retry.values()), lifters, selected, forced, parsed, exports, mapping,
        )}
        for index, hook in retry.items():
            if hook.name not in rejected:
                hooks[index] = hook
                del failures[hook.name]
    yield from failures.items()


def _arm_alu_candidates(
    space: Space, size: int, bounds: tuple[int, int], near: int, period: int, excluded: Set[int],
    combined: list[tuple[int, int]],
) -> Iterator[int]:
    """Find ordinary and periodic placements alongside sparse A32 ALU fixups."""
    residue = near % period

    def candidates(ranges: Space) -> Iterator[int]:
        for _, first, last in ranges.spans(
            size, period, 5, bounds, residue=residue, excluded_starts=frozenset(excluded),
        ):
            if first < near < last:
                yield near
            for left, right in ((first, last), (last, first)):
                if not combined:
                    yield left
                elif (offset := pc_copy_offset(combined, left - near, right - near, period)) is not None:
                    yield near + offset

    yield from candidates(space)
    if space.growth is not None:
        # Growth.allocate bypasses file-offset compaction when given a
        # list of starts. Probe the same first address without reserving it.
        trial = copy(space.growth)
        trial.compact = False
        trial.sections = deepcopy(space.growth.sections)
        try:
            region = trial.allocate(size, period, 5, bounds=bounds, residue=residue)
        except ValueError:
            return  # The real allocation still checks the sparse sites and reports any failure.
        yield from candidates(Space([PermissionRange(region.start, min(1 << 32, bounds[1] + size), 5)]))


def _arm_window(
    hook: Hook, isa: ISA, size: int, bounds: tuple[int, int], space: Space | None, excluded: Set[int],
) -> tuple[int, int, set[int] | None]:
    """Intersect A32 literal bounds, branch ranges and disjoint ALU placements."""
    lower, upper = bounds
    base = hook.start - len(hook.landing_pad)
    sparse: set[int] | None = None
    alu: list[tuple[Instruction, set[int]]] = []
    combined = []
    branch_windows = []
    periods = {4}
    for instruction in hook.instructions:
        if instruction.type not in (InstructionType.PC_RELATIVE, InstructionType.BRANCH):
            continue
        word = int.from_bytes(instruction.original_data, "little")
        if bx_pc(word):
            # BX PC and MOV PC,PC have identical A32 targets and sites.
            word = (word & 0xF0000000) | 0x01A0F00F
        offset = arm_pc_offset(word)
        writes_pc = pc_write(word)
        if instruction.type is InstructionType.BRANCH and not writes_pc and offset is None:
            # The return jump keeps the trampoline near the original
            # PC even when a displaced branch crosses address zero.
            delta = arm_signed_delta(instruction.flows_to[0].value - instruction.address)
            lo, hi = isa.jump_displacement_range().sources(base + delta)
            lower, upper = max(lower, lo), min(upper, hi)
            continue
        if offset is not None and (distance := literal_displacement_limit(word)) is not None:
            lower = max(lower, base + offset - distance)
            upper = min(upper, base + offset + distance)
            continue
        sites = (pc_write_sites if writes_pc else pc_alu_sites)(word, instruction.address)
        period = pc_alu_period(word)
        if sites is None and (space is None or period == 4):
            continue
        starts = {(site - instruction.address + base) & 0xffffffff for site in sites or ()}
        if offset is not None and not writes_pc:
            # A data ADR that cannot become MOV/MVN/MOVW has only sparse offsets.
            sparse = starts if sparse is None else sparse & starts
            continue
        if writes_pc and (dest := pc_write_branch_target(word, instruction.address)) is not None:
            # A plain B can reach a known ARM-state destination even
            # from gaps in the set of encodable ADR displacements.
            delta = arm_signed_delta(dest - instruction.address)
            branch_windows.append(isa.jump_displacement_range().sources(base + delta))
        periods.add(period)
        if needs_copy_search(word, instruction.address):
            combined.append((word, instruction.address))
        alu.append((instruction, starts))
    if alu:
        # Include copies that lose the changed bits in a shift or mask.
        if sparse is None:
            sparse = set().union(*(starts for _, starts in alu))
            if space is not None:
                for lo, hi in branch_windows:
                    sparse.update(_arm_alu_candidates(
                        space, size, (max(lower, lo), min(upper, hi)), base, 4, excluded, [],
                    ))
                for period in periods:
                    sparse.update(_arm_alu_candidates(space, size, (lower, upper), base, period, excluded, combined))
        sparse = {at for at in sparse if all(
            at in starts or isa.can_encode(item, at + item.address - base) for item, starts in alu
        )}
    return lower, upper, sparse


def _trampoline_window(
    hook: Hook, isa: ISA, target: Target, space: Space | None = None, excluded: Set[int] = frozenset(),
) -> TrampolineWindow:
    return_offset = len(hook.landing_pad) + hook.size
    size = return_offset + target.jump_size
    lower, upper = isa.jump_displacement_range().sources(hook.resume)
    lower, upper = return_bounds = lower - return_offset, upper - return_offset
    alignment = 16 if target.guard_cf else target.alignment
    unchanged_base = hook.start - len(hook.landing_pad)
    sparse: set[int] | None = None
    if hook.plt_slot is not None:
        # The relocated tail jump must still read the same GOT slot via disp32.
        base = hook.plt_slot - return_offset
        lower = max(lower, base - ((1 << 31) - 1))
        upper = min(upper, base + (1 << 31))
    elif isinstance(isa, X86ISA) and (hook.direct or target.bits == 64):
        lo, hi = patch_x86.rip_bounds(hook.instructions, target, original=None if hook.direct else isa)
        # Bounds refer to the first displaced instruction. C hooks replay
        # the entire decoded ENDBR before that instruction.
        pad = len(hook.landing_pad)
        lower, upper = max(lower, lo - pad), min(upper, hi - pad)
    elif target.machine == "EM_RISCV":
        if hook.landing_pad or hook.word_fetch:
            alignment = 4
        for instruction in hook.instructions:
            word = int.from_bytes(instruction.original_data, "little")
            if may_disable_compressed(word):
                alignment = max(alignment, 4)
            immediate = relocation_immediate(word, instruction.length, target.bits)
            if immediate is None:
                continue
            if immediate is UPPER:
                alignment = UPPER.alignment
            if immediate.width < target.bits:
                # A return within JAL reach keeps the change of PC too small
                # for the signed displacement to wrap at XLEN.
                limit = 1 << (immediate.width - 1)
                base = unchanged_base + immediate.decode(word)
                lower = max(lower, base - (limit - immediate.alignment))
                upper = min(upper, base + limit)
    elif target.isa == "armv7a":
        lower, upper, sparse = _arm_window(hook, isa, size, (lower, upper), space, excluded)
    elif target.thumb:
        for instruction in hook.instructions:
            word = int.from_bytes(instruction.original_data, "little")
            bias = instruction.address - hook.start + 4
            if instruction.type is InstructionType.BRANCH:
                branch = thumb_branch_encoding(word, instruction.length)
                if branch is not None:
                    destination = instruction.address + 4 + branch.displacement(word)
                    lo, hi = branch.displacement_range.sources(destination)
                    lower = max(lower, lo - bias)
                    upper = min(upper, hi - bias)
                continue
            if instruction.type is not InstructionType.PC_RELATIVE:
                continue
            if moves_pc(word, instruction.length):
                adr = pc_move_adr(word, instruction.address)
                if adr is None:
                    # MOV with a high destination or an unaligned PC value
                    # cannot become a two-byte ADR.
                    sparse = set()
                    break
                word = adr
            offset = pc_data_offset(word, instruction.length)
            if offset is None:
                continue
            destination = ((instruction.address + 4) & ~3) + offset
            if adr_constant(word, instruction.length, destination & 0xFFFFFFFF) is not None:
                continue
            lo, hi = pc_data_displacement_range(word, instruction.length)
            # The PC used for literal loads and ADR is word-aligned.
            lower = max(lower, ((destination - hi + 3) & ~3) - bias)
            upper = min(upper, ((destination - lo) & ~3) + 3 - bias)
    elif target.machine == "EM_MIPS":
        for instruction in hook.instructions:
            if instruction.type is InstructionType.BRANCH:
                word = int.from_bytes(instruction.original_data[:4], target.byteorder)
                if word >> 26 == 2:
                    lo, hi = isa.jump_displacement_range().sources(instruction.flows_to[0].value)
                else:
                    # The return J keeps us near the original PC, even if
                    # the branch reaches across the address-space boundary.
                    destination = instruction.address + mips_enc.branch_offset(word)
                    lo, hi = destination - 131072, destination + 131068
                bias = instruction.address - hook.start
                lower, upper = max(lower, lo - bias), min(upper, hi - bias)
    elif target.machine in PPC_MACHINES:
        for instruction in hook.instructions:
            word = ppc_enc.instruction_word(instruction.original_data, target.byteorder)
            if instruction.type is InstructionType.PC_RELATIVE:
                if instruction.length == 4:
                    alignment = 65536
                if ppc_enc.data_address_bits(word, target.bits) == 64:
                    bounds = ppc_enc.ADDPCIS if instruction.length == 4 else ppc_enc.PREFIXED
                    lo, hi = bounds.sources(unchanged_base + ppc_enc.data_offset(word))
                    lower, upper = max(lower, lo), min(upper, hi)
            elif word >> 26 in (16, 18) and not word & 2:
                # Keep the target on the source side of any address wrap.
                lo, hi = ppc_enc.displacement_range(word).sources(unchanged_base + ppc_enc.branch_offset(word))
                lower, upper = max(lower, lo), min(upper, hi)
    elif target.machine == "EM_AARCH64":
        for instruction in hook.instructions:
            word = int.from_bytes(instruction.original_data, "little")
            immediate = a64_branch_immediate(word) or a64_data_immediate(word)
            if immediate is None:
                continue
            # Keep the operand on the same side of a possible 64-bit wrap
            # as the original PC. The return jump limits the move to 128 MiB.
            destination = immediate.base(instruction.address) + immediate.displacement(word)
            if (instruction.fixed_load_address and not target.position_independent
                    and address_constant(word, immediate.target(word, instruction.address)) is not None):
                continue
            if immediate is ADR and not destination & 4095:
                immediate = ADRP
            lo, hi = immediate.displacement_range.sources(destination)
            bias = instruction.address - hook.start
            lower = max(lower, lo - bias)
            upper = min(upper, hi - bias + (4095 if immediate.scale == 4096 else 0))
    residue = unchanged_base % alignment if alignment > target.alignment and not target.guard_cf else 0
    if residue % target.alignment:
        upper = lower - 1
    # Space and Growth apply the final bounds, alignment and image extent.
    allowed = None if sparse is None else tuple(sorted(sparse))
    return TrampolineWindow(size, return_bounds, (lower, upper), alignment, residue, allowed)


def _trampoline(
    hook: Hook, space: Space, isa: ISA, target: Target, excluded: Set[int] = frozenset(),
) -> Fragment:
    window = _trampoline_window(hook, isa, target, space, excluded)
    failure = None
    # Split the available spans before sampling their endpoints. A retry
    # can exclude both ends and still leave a usable interior address.
    tried = frozenset(excluded)
    candidates = space.candidates(
        window.size, window.alignment, 5, bounds=window.bounds, near=hook.start,
        endpoints=True, residue=window.residue, allowed_starts=window.allowed_starts, excluded_starts=tried,
    )
    prefixed = target.machine in PPC_MACHINES and hook.size == 8
    if prefixed:
        # Both endpoints can be at byte 60 of a fetch block. Any interior
        # eight-byte-aligned start avoids the forbidden prefix position.
        candidates = chain(candidates, space.candidates(
            window.size, 8, 5, bounds=window.bounds, near=hook.start, excluded_starts=tried,
        ))
    for index, address in candidates:
        try:
            fragment = _trampoline_at(hook, address, isa, target)
        except ValueError as exc:
            if failure is None:
                failure = exc
            continue
        fragment.permissions = space.take(index, address, window.size).flags
        return fragment
    if failure is None and (window.bounds != window.return_bounds or window.alignment != target.alignment):
        # A candidate that meets only the return constraints can explain
        # which entry instruction ruled out the remaining range.
        candidate = next(space.candidates(
            window.size, target.alignment, 5, bounds=window.return_bounds, near=hook.start, excluded_starts=tried,
        ), None)
        if candidate is not None:
            index, address = candidate
            try:
                fragment = _trampoline_at(hook, address, isa, target)
            except ValueError as exc:
                failure = exc
            else:
                fragment.permissions = space.take(index, address, window.size).flags
                return fragment
    if space.growth is not None:
        try:
            region = space.growth.allocate(
                window.size, 8 if prefixed else window.alignment, 5, bounds=window.bounds, residue=window.residue,
                allowed_starts=window.allowed_starts, excluded_starts=tried,
            )
            fragment = _trampoline_at(hook, region.start, isa, target)
            fragment.permissions = region.flags
            return fragment
        except ValueError as exc:
            failure = exc
    if failure is not None:
        raise HookError(
            "unencodable-trampoline", f"no encodable trampoline placement for hook {hook.name!r}. {failure}",
        ) from failure
    raise HookError(
        "insufficient-trampoline-space",
        f"insufficient cleared executable space for {hook.name!r} trampoline ({window.size} contiguous bytes) "
        f"within jump range of its return to {hook.resume:#x}. "
        f"The trampoline {space.describe_capacity(target.alignment, 5, window.return_bounds)}"
    )


def _place_assembly(
    extension: Object, space: Space, imports: dict[str, int], isa: ISA, target: Target,
    entries: dict[Symbol, int], thumb_imports: frozenset[str], lifters: dict[str, Uplifter],
    handlers: list[assembly.Handler], replays: list[Hook],
) -> tuple[Object, list[Fragment], list[Fragment]]:
    """Retry trampoline choices when a handler cannot reach its continuation."""
    failure = None
    # Try existing space first. A failed attempt may have split sections or
    # allocated overflow pages, so only commit a fully relocated layout.
    for growth in ([None, space.growth] if space.growth is not None else [None]):
        excluded: list[set[int]] = [set() for _ in handlers]
        # Bound the combinatorial search on fragmented images.
        for _ in range(128):
            trial = Space(space.ranges, copy(growth))
            if growth is not None:
                trial.growth.sections = deepcopy(growth.sections)
            trampolines = []
            bounds = {}
            addresses = {}
            try:
                for handler, replay in zip(handlers, replays, strict=True):
                    decoder = lifters[handler.target.isa].isa
                    fragment = _trampoline(replay, trial, decoder, handler.target, excluded[len(trampolines)])
                    trampolines.append(fragment)
                    addresses[replay.name] = fragment.address
                    bounds[handler.symbol] = handler.bounds(decoder, fragment.address)
                candidate = deepcopy(extension)
                placed = place(candidate, trial, imports | addresses, isa, target, hook_entries=entries,
                               thumb_imports=thumb_imports, handler_bounds=bounds)
                for handler, fragment in zip(handlers, trampolines, strict=True):
                    handler.validate(candidate, fragment.address)
            except ValueError as exc:
                if failure is None or len(trampolines) == len(handlers):
                    failure = exc
                if not trampolines:
                    break
                index = len(trampolines) - 1
                excluded[index].add(trampolines[index].address)
                if index + 1 < len(handlers):
                    excluded[index + 1].clear()
                continue
            space.ranges = trial.ranges
            if growth is not None:
                growth.sections = trial.growth.sections
            imports.update(addresses)
            return candidate, placed, trampolines
    raise ValueError(f"cannot place assembly patches. {failure}") from failure


def _imported_splits(
    exports: Exports, imports: Mapping[str, int], hooks: Sequence[Hook], free: Sequence[PermissionRange],
) -> list[SplitFunction]:
    """Protect actual fragments, including those below an imported entry."""
    entries = {address for entry in imports.values() for address in exports.import_path(entry)}
    splits = [split for split in exports.split_functions if split.function.start_address in entries]
    for split in splits:
        for lo, hi in split.hook_ranges:
            label = f"imported split function {split.function.name!r} in [{lo:#x}, {hi:#x})"
            for region in free:
                if region.start < hi and lo < region.end:
                    raise ValueError(f"freed range [{region.start:#x}, {region.end:#x}) overlaps {label}")
            for hook in hooks:
                if hook.start < hi and lo < hook.resume:
                    raise ValueError(f"hook {hook.name!r} at {hook.start:#x} overlaps {label}")
    return splits


def _freed_overlaps(
    free: list[PermissionRange], functions: list[Function], protected: frozenset[int], imports: dict[str, int],
) -> frozenset[int]:
    """Validate declared space and find function entries whose extents must be preserved."""
    def overlap(start: int, end: int) -> PermissionRange | None:
        index = bisect_right(free, start, key=lambda region: region.end)
        if index < len(free) and free[index].start < end:
            return free[index]
        return None

    overlapping_entries = set()
    for function in functions:
        entry = function.start_address
        region = overlap(entry, entry + function.length)
        if region is None:
            continue
        if entry in protected:
            raise ValueError(
                f"freed range [{region.start:#x}, {region.end:#x}) overlaps "
                f"protected function {function.name!r} at {entry:#x}"
            )
        overlapping_entries.add(entry)
    for name, address in imports.items():
        region = overlap(address, address + 1)
        if region is not None:
            raise ValueError(f"freed range [{region.start:#x}, {region.end:#x}) overlaps import {name!r} at {address:#x}")
    return frozenset(overlapping_entries)


def _instruction_starts(
    sources: set[int], parsed: ParseResult, image: Binary, isa: ISA,
) -> set[int]:
    """Locate scan sources by decoding from exported boundaries, never from a hit."""
    if not sources:
        return set()
    spans = [(f.start_address, f.start_address + f.length) for f in parsed.functions]
    spans.extend(r for s in parsed.split_functions for r in s.ranges)
    ordered = sorted(sources)
    starts = set()
    for start, end in spans:
        last = bisect_right(ordered, end - 1) - 1
        if last < 0 or ordered[last] < start:
            continue
        address = start
        while address <= ordered[last]:
            try:
                flow = isa.decode_flows(image, address)
            except (ValueError, NotImplementedError):
                break
            if address + flow.length > end:
                break
            if address in sources:
                starts.add(address)
            if isinstance(isa, (MIPS32ISA, PPC32ISA)) and flow.length == 8 and address + 4 in sources:
                starts.add(address + 4)
            address += flow.length
    return starts


def _replacement_tails(
    hooks: Sequence[Hook], selected: Mapping[str, Function], imports: Mapping[str, int],
    parsed: ParseResult, exports: Exports, image: Binary, isa: ISA, diagnostics: Diagnostics, *, verbose: bool,
    mapping: ArmMapping | None = None,
) -> dict[str, tuple[int, int]]:
    """Reclaim replacements, rejecting confirmed references and reporting uncertain ones."""
    if not hooks:
        return {}
    target = exports.target
    candidates = {}
    overlapping = codezip.overlapping_entries(parsed)
    reserved = list(parsed.switch_case_ranges)
    reserved.extend(span for hook in hooks for span in hook.preserved_ranges)
    addresses = exports.references.union(imports.values())
    if isinstance(image, (ELF, PE)):
        addresses.update(image.loader_metadata.targets)
    references = sorted(addresses)
    labels = sorted(set(chain.from_iterable(exports.addresses.values())))
    possible: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    marker = None
    if isinstance(isa, X86ISA):
        marker = isa.is_landing_pad
    elif isinstance(isa, (RISCV32ISA, RISCV64ISA)):
        marker = isa.is_semihosting_marker
    for hook in hooks:
        if hook.short or hook.name in imports or hook.body_ranges or hook.plt_slot is not None:
            continue
        function = selected[hook.name]
        # A debugger can read across a function boundary. An indirect
        # entry can reach code before its landing pad through a local branch.
        if marker is not None and any(
            item.address != function.start_address and marker(item)
            for block in function.basic_blocks for item in block.instructions
        ):
            continue
        start = hook.start + target.jump_size
        end = function.start_address + function.length
        if start >= end or function.start_address in overlapping:
            continue
        if isinstance(isa, (RISCV32ISA, RISCV64ISA)) and any(
            isa.semihosting_references(image, function.start_address, end)
        ):
            continue
        if any(lo < end and start < hi for lo, hi in reserved):
            continue
        index = bisect_left(references, start)
        if index < len(references) and references[index] < end:
            reference = references[index]
            loader = isinstance(image, (ELF, PE)) and reference in image.loader_metadata.targets
            details = [exports.reference_description(reference, loader=loader)]
            details.extend(f"import {name!r}" for name, address in imports.items() if address == reference)
            detail = ", ".join(filter(None, details))
            owner = f" in {function.name!r}" if function.name != hook.name else ""
            message = f"reference into replacement body of {hook.name!r} at {reference:#x}{owner}"
            raise ValueError(f"{message} ({detail})" if detail else message)
        if isinstance(image, (ELF, PE)) and image.loader_metadata.protects(start, end):
            continue
        # An unused exported label (for example a switch case) need not be
        # referenced from outside the function.
        first = bisect_left(labels, start)
        stop = bisect_left(labels, end, first)
        if first < stop:
            possible[hook.name]["symbol"].extend(f"{a:#x}" for a in labels[first:stop])
        candidates[hook.name] = (start, end)

    # Scan the original image once for all hooks, including locations absent
    # from the export. A local branch disappears with the replaced body.
    alignment = 2 if isinstance(isa, ArmISA) else target.alignment
    owners = {
        address: name for name, (start, end) in candidates.items()
        for address in range(start, end, alignment)
    }
    if not owners:
        return {}
    targets = frozenset(owners)
    if alignment != target.alignment:
        targets = frozenset(address for address in owners if address % target.alignment == 0)
    scanned = []
    # Fixed-address x86-64 images can also take a local label's address with LEA.
    scan_addresses = isa.iter_rip_references if isinstance(isa, X86_64ISA) else isa.iter_address_references
    for base, end in reference_ranges(image):
        if isinstance(isa, ArmISA):
            address_hits = _arm_data_references(image, isa, base, end, owners.keys(), targets, mapping)
        elif isinstance(isa, MIPS32ISA):
            address_hits = ((s, d, "memory access" if access else "address")
                            for s, d, access in isa.iter_data_references(image, base, end, targets))
        else:
            address_hits = ((s, d, "address") for s, d in scan_addresses(image, base, end, targets))
        for source, destination, kind in chain(
            ((s, d, "pointer") for s, d in isa.iter_pointer_references(image, base, end, targets)),
            address_hits,
            _entry_control_references(image, isa, base, end, targets, mapping),
        ):
            name = owners[destination]
            function = selected[name]
            if not function.start_address <= source < function.start_address + function.length:
                scanned.append((name, kind, source, destination))
    starts = _instruction_starts({s for _, k, s, _ in scanned if k != "pointer"}, parsed, image, isa)
    if isinstance(isa, AArch64ISA):
        # A direct literal load can observe a reclaimed word even when
        # the export omits its caller. Check only the executable hits.
        sources = {s for _, kind, s, _ in scanned if kind == "address" and s not in starts}
        for region in image.permissions_for((pc, pc + 4) for pc in sources):
            if region.flags & 1:
                starts.update(pc for pc, _ in isa.iter_literal_references(image, region.start, region.end, targets))
    for name, kind, source, destination in scanned:
        if kind in _ARM_LITERAL_KINDS or kind in ("exception return", "memory access") or (
            kind != "pointer" and source in starts
        ):
            owner = f" in {selected[name].name!r}" if selected[name].name != name else ""
            detail = f"{kind} from {source:#x}{exports.source_owner(source)} to {destination:#x}{owner}"
            raise ValueError(f"reference into replacement body of {name!r}: {detail}")
        possible[name][kind].append(f"{source:#x} -> {destination:#x}")
    for name, groups in possible.items():
        details = []
        for kind, hits in groups.items():
            summary = ", ".join(hits) if verbose or len(hits) == 1 else f"{hits[0]} and {len(hits)-1} more"
            details.append(f"{kind} ({summary})")
        diagnostics.warn(
            f"reclaiming replacement body of {name!r} despite possible references: " + ", ".join(details),
            REPLACEMENT_REFERENCE,
        )
    return candidates


def _check_trampoline_space(
    hooks: list[Hook], parsed: ParseResult, image: Binary, protected: frozenset[int], isa: ISA, target: Target,
    declared_free: list[PermissionRange],
    *, preserved_ranges: Sequence[tuple[int, int]] = (),
) -> None:
    if not hooks:
        return
    # Function removal and outlining only free bytes from unprotected
    # function extents. Xrefs and decode checks can shrink this upper bound.
    reclaimable = image.permissions_for(
        (function.start_address, function.start_address + function.length)
        for function in parsed.functions if function.start_address not in protected
        and not any(lo < function.start_address + function.length and function.start_address < hi
                    for lo, hi in preserved_ranges)
    )
    possible = Space(chain(declared_free, reclaimable))
    errors = [
        str(error) for hook in hooks
        if (error := _trampoline_space_error(hook, possible, isa, target)) is not None
    ]
    if errors:
        raise ValueError("\n  ".join(errors))


def _trampoline_space_error(hook: Hook, possible: Space, isa: ISA, target: Target) -> HookError | None:
    window = _trampoline_window(hook, isa, target, possible)
    for _, first, last in possible.spans(
        window.size, window.alignment, 5, window.bounds, residue=window.residue, allowed_starts=window.allowed_starts,
    ):
        if target.machine in PPC_MACHINES and hook.size == 8 and first == last and first % 64 == 60:
            continue
        return None
    lower, upper = window.bounds
    return HookError(
        "no-possible-trampoline-space",
        f"no possible trampoline placement for hook {hook.name!r} before compaction. "
        f"Needs {window.size} contiguous file-backed executable bytes in an unprotected function "
        f"or a manifest freed range, "
        f"starting in [{lower:#x}, {upper:#x}] at an address congruent to "
        f"{window.residue:#x} modulo {window.alignment:#x}",
    )




def _trampoline_at(hook: Hook, address: int, isa: ISA, target: Target) -> Fragment:
    # The fallback search may try addresses with only the target's
    # instruction alignment. LPAD always requires four-byte alignment.
    if target.machine == "EM_RISCV" and hook.landing_pad and address % 4:
        raise ValueError(f"LPAD trampoline at {address:#x} requires four-byte alignment")
    if hook.word_fetch and (address + len(hook.landing_pad) - hook.start) % 4:
        raise ValueError(f"trampoline at {address:#x} changes instruction alignment with misa.C disabled")
    data = bytearray(hook.landing_pad)
    for instruction in hook.instructions:
        destination = address + len(data)
        if instruction.fixed_load_address and target.position_independent:
            instruction = replace(instruction, fixed_load_address=False)
        location = (
            f"entry instruction of {hook.name!r} from {instruction.address:#x} to {destination:#x} "
            f"({instruction.original_data.hex(' ')})"
        )
        if not isa.can_encode(instruction, destination):
            try:
                isa.required_length(instruction, destination)
            except ValueError as exc:
                raise ValueError(f"cannot relocate {location}. {exc}") from exc
            raise ValueError(f"cannot relocate {location} with an encodable instruction")
        try:
            moved = isa.relocate_instruction(instruction, destination)
        except ValueError as exc:
            raise ValueError(f"cannot relocate {location}. {exc}") from exc
        if moved.length != instruction.length:
            raise ValueError(f"cannot relocate {location} in place. Its size changes from {instruction.length} to {moved.length} bytes")
        if hook.plt_slot is not None and (
            moved.original_data[:2] != b"\xff\x25"
            or destination + moved.length + int.from_bytes(moved.original_data[2:], "little", signed=True) != hook.plt_slot
        ):
            raise ValueError(f"cannot relocate {location} without preserving its GOT slot")
        data.extend(moved.original_data)
    try:
        data.extend(target.jump(address + len(data), hook.resume))
    except ValueError as exc:
        raise ValueError(f"trampoline return for hook {hook.name!r} at {hook.start:#x} failed. {exc}") from exc
    return Fragment(address, data)


def _lift_x87_candidate_owners(
    image: Binary, parsed: ParseResult, candidates: Set[int],
) -> Iterator[Function]:
    """Verify ordinary instruction boundaries in extents with possible saves."""
    addresses = sorted(candidates)
    lifter = Uplifter("x86_64", image, noreturn_entries=parsed.noreturn_entries)
    for function in parsed.functions:
        start = function.start_address
        index = bisect_left(addresses, start)
        if index == len(addresses) or addresses[index] >= start + function.length:
            continue
        decoded = replace(function, basic_blocks=[], incoming_references=[], outgoing_references=[])
        try:
            lifter.uplift_function(decoded, require_terminator=True)
        except (ValueError, NotImplementedError):
            continue  # An unverified extent cannot rule out the candidate.
        yield decoded


def _compact(
    options: argparse.Namespace, parsed: ParseResult, raw: RawInput | None,
    protected: frozenset[int], diagnostics: Diagnostics, hooks: list[Hook],
    *, preserved: frozenset[int], preserved_ranges: Sequence[tuple[int, int]] = (), backend: str | None = None,
    preserve_x87_pointer: bool = False,
) -> tuple[codezip.Receipt, list[FunctionRewrite]]:
    def warn_extent(start: int, covered_end: int, message: str) -> None:
        for hook in hooks:
            if hook.start < covered_end and start < hook.resume:
                raise ValueError(f"{message}. The rejected extent overlaps hook {hook.name!r}")
        diagnostics.warn(message, INVALID_FUNCTION_EXTENT)

    path = (
        compaction_cache.entry_path(raw, protected, preserved, preserved_ranges=preserved_ranges,
                                    preserve_x87_pointer=preserve_x87_pointer)
        if raw is not None and cache.PERSISTENT and not options.verbose else None
    )
    if raw is not None and path is not None:
        cached = compaction_cache.load(path)
        if cached is not None:
            for event in cached.warnings:
                if isinstance(event, Warning):
                    diagnostics.warn(*event)
                else:
                    warn_extent(*event)
            with gpu.require_backend(backend, scan=False):
                cached.apply(raw.binary)
            return cached.receipt, cached.rewrites

    events: list[compaction_cache.WarningEvent] = []

    def warn(message: str, option: str) -> None:
        diagnostics.warn(message, option)
        events.append(Warning(message, option))

    def warn_invalid_extent(function: Function, error: FunctionExtentError) -> None:
        event = function.start_address, error.covered_end, str(error)
        warn_extent(*event)
        events.append(event)

    rewrites: list[FunctionRewrite] = []
    receipt: codezip.Receipt | None = {} if raw is not None else None
    with gpu.require_backend(backend):
        if codezip.run_pipeline(
            options, protected_entries=protected, preserved_entries=preserved,
            preserved_ranges=preserved_ranges,
            binary=raw.binary if raw is not None else None,
            parsed=parsed, diagnostics=diagnostics, warn=warn, warn_invalid_extent=warn_invalid_extent,
            outline_rewrites=rewrites,
            in_memory_receipt=receipt,
            preserve_x87_pointer=preserve_x87_pointer,
        ):
            raise ValueError(f"codezip could not prepare {options.binary} using {options.re_file}. See the compaction errors above")
    if receipt is None:
        receipt = yaml.safe_load(options.receipt.read_text(encoding="utf-8"))
    if raw is not None and path is not None:
        compaction_cache.store(path, raw.binary, receipt, events, rewrites)
    return receipt, rewrites


def _read_source(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"cannot read hook source {path} as UTF-8. Invalid bytes at offset {exc.start:#x}") from exc


def _write_template(args: argparse.Namespace, exports: Exports, diagnostics: Diagnostics, raw: RawInput | None) -> None:
    sources = []
    hooks = {}
    for path in args.sources:
        if path.name.endswith(_ASSEMBLY_SUFFIX):
            continue
        rewritten, scan = scan_hooks(_read_source(path), template=True)
        sources.append((path, rewritten))
        hooks.update(dict.fromkeys(scan.names))
    # C declarations can depend on earlier imports, even when filters match in reverse order.
    available = dict.fromkeys(chain(exports.declarations, hooks))
    selected = set()
    errors = []
    manifest = args.re_file.suffix.lower() in YAML_EXTENSIONS
    for pattern in dict.fromkeys(args.symbols or ["*"]):
        matches = {name for name in available if fnmatchcase(name, pattern)}
        if not matches:
            known = exports.functions.keys() | exports.addresses.keys() | exports.overlay_errors.keys()
            names = sorted(name for name in known if fnmatchcase(name, pattern))
            # A broad glob over an untyped program can match thousands of functions.
            details = [
                exports.declaration_error(name, manifest=manifest or (raw is not None and name in raw.symbols))
                for name in names[:5]
            ]
            if len(names) > 5:
                details.append(f"Additional matches omitted ({len(names) - 5}). Narrow the filter to inspect them")
            reason = "\n  ".join(details) or "Check the symbol name and its mapping in the input"
            errors.append(f"no usable import declaration matches {pattern!r}. {reason}")
        selected.update(matches)
    if errors:
        raise ValueError("\n  ".join(errors))
    declarations = {}
    missing = set()
    for name in available:
        if name not in selected:
            continue
        if name in hooks:
            function, ignored = _select_hook_function(name, exports, diagnostics, template=True)
            # Several saved thunks can resolve to one hook body. Check each path to it.
            for candidate in exports.functions[name]:
                if candidate is not ignored and (error := exports.split_import_error(candidate.start_address)):
                    raise ValueError(f"cannot generate a declaration for hook {name!r}.\n  {error}")
            declaration = _hook_declaration(
                name, function, exports, diagnostics,
                manifest=manifest, saved=args.saved is not None,
            )
            if declaration is None:
                missing.add(name)
                continue
            assumptions = exports.hook_type_assumptions.get((name, function.start_address), frozenset())
        else:
            declaration = exports.declarations[name]
            imports = exports.import_type_assumptions
            assumptions = imports.get(name, imports.get(f"__imp_{name}", frozenset()))
        _warn_type_assumptions(f"import {name!r}", assumptions, diagnostics)
        declarations[name] = declaration
    if missing:
        declarations.update(template_prototypes(sources, missing))
    header = "#pragma once\n\n" + import_header(declarations)
    with TemporaryDirectory(prefix=".recr-", dir=args.output.parent) as directory:
        pending = Path(directory) / "imports.h"
        pending.write_text(header, encoding="utf-8")
        pending.replace(args.output)


def _read_image(
    args: argparse.Namespace, raw: RawInput | None, diagnostics: Diagnostics,
) -> tuple[Binary, ParseResult, Exports, int, ArmMapping | None]:
    mapping = None
    if raw is None:
        parsed = args.saved.parsed if args.saved else parse_re_file(str(args.re_file))
        image = Binary(args.binary)
        if not isinstance(image, (ELF, PE)):
            raise ValueError(f"expected ELF or PE input at {args.binary}")
        if isinstance(image, PE):
            image.require_rewritable()
        if isinstance(image, ELF) and image.machine == "EM_ARM":
            parsed = codezip.arm_export(image, parsed)
            if parsed.isa in A_PROFILE:
                with args.binary.open("rb") as stream:
                    mapping = application_mapping(ELFFile(stream), parsed.arm_ranges)
        bias = image.export_bias(parsed.image_base)
        parsed = image.normalize_export(parsed)
        if not mapping or not mapping.mixed:
            parsed = join_alignment_gaps(parsed, image)
        exports = read_exports(
            args.binary, args.re_file, parsed.functions, bias=bias, pe=image if isinstance(image, PE) else None,
            split_functions=parsed.split_functions, saved=args.saved, image=image, arm_ranges=parsed.arm_ranges,
            rejected_entries=parsed.rejected_ghidra_entries,
        )
        exports.reject_overlays(parsed, bias)
    else:
        parsed, exports, image = raw.parsed, raw.exports, raw.binary
        if parsed.arm_ranges:
            mapping = context_mapping(parsed.arm_ranges, parsed.isa)
        bias = 0
    # Report skipped entries before selection, including templates and inspections.
    if parsed.rejected_ghidra_entries or parsed.overlay_functions:
        for warning in parsed.warnings:
            if warning.option in (GHIDRA_ENTRY_POINT_MISMATCH, GHIDRA_OVERLAY):
                diagnostics.warn(*warning)
        parsed = replace(parsed, warnings=[
            w for w in parsed.warnings if w.option not in (GHIDRA_ENTRY_POINT_MISMATCH, GHIDRA_OVERLAY)
        ])
    target = exports.target
    if target.machine == "EM_MIPS" and args.backend == "cuda":
        raise ValueError("MIPS compaction does not support --cuda")
    if target.machine in PPC_MACHINES and args.backend == "cuda":
        raise ValueError(f"PowerPC compaction does not support --{args.backend}")
    mixed = mapping is not None and mapping.mixed
    if mixed:
        target = exports.target = replace(target, arm_mixed=True)
    isa_name = args.isa or parsed.isa
    if isa_name != target.isa and not (mixed and isa_name in A_PROFILE):
        selection = "--isa" if args.isa else str(args.re_file)
        raise ValueError(f"{selection} selects {isa_name!r}, but {args.binary} uses {target.isa!r}")
    return image, parsed, exports, bias, mapping


def _inspect(args: argparse.Namespace, raw: RawInput | None, diagnostics: Diagnostics) -> Inspection:
    image, parsed, exports, bias, mapping = _read_image(args, raw, diagnostics)
    manifest = args.re_file.suffix.lower() in YAML_EXTENSIONS
    report = Inspection(str(args.binary), str(args.re_file))
    interiors = select_entries(
        report, exports, args.symbols, bias=None if manifest else bias,
        manifest_symbols=frozenset(raw.symbols) if raw else frozenset(),
    )
    splits = {id(split.function): split for split in parsed.split_functions}
    diagnostics = Diagnostics("recr")
    target = exports.target
    candidates: list[tuple[Entry, Function, SplitFunction | None]] = []
    for row in report.entries:
        if row.kind not in ("function", "PLT") or row.normal_error:
            continue
        name = row.name
        try:
            # An address query identifies a candidate, but an ordinary @ hook
            # still has to select that same body by name alone.
            try:
                function, ignored = _select_hook_function(name, exports, diagnostics)
                if ignored is not None and ignored.start_address == row.address:
                    raise HookError("ignored-thunk", f"@{name} selects {function.start_address:#x}")
            except HookError as exc:
                row.normal_error = Rejection(exc.reason, str(exc))
                function, _ = _select_hook_function(name, exports, diagnostics, at=row.address)
                row.hook_entry = f"{name}={row.address:#x}"
            split = splits.get(id(function))
            prototype_entry = function
            if target.elfv2 and split is None:
                function = powerpc.hook_body(image, function, parsed.functions, target.byteorder)
            row.target = function.start_address
            row.ranges = split.hook_ranges if split else ((row.target, row.target + function.length),)
            if split and not row.normal_error:
                error = _split_hook_error(name, split)
                row.normal_error = Rejection(error.reason, str(error))
            row.hook_declaration = _hook_declaration(
                name, prototype_entry, exports, diagnostics, manifest=manifest, saved=args.saved is not None,
            )
            row.prototype = "recorded" if row.hook_declaration else "missing"
            candidates.append((row, function, split))
        except ValueError as exc:
            rejection = Rejection(exc.reason if isinstance(exc, HookError) else "global-entry", str(exc))
            if rejection.reason == "missing-prototype":
                row.prototype = "missing"
            elif rejection.reason in ("unsupported-prototype", "unsupported-calling-convention"):
                row.prototype = "unsupported"
            row.normal_error = row.normal_error or rejection
            row.forced_error = rejection

    if not candidates and not interiors:
        return report
    lifters = {
        state: Uplifter(state, image, noreturn_entries=parsed.noreturn_entries)
        for state in (A_PROFILE if target.arm_mixed else (target.isa,))
    }
    inspect_interiors(interiors, exports, splits, lifters)
    if not candidates:
        return report
    mapping = _arm_literal_mapping(image, mapping)
    # Batch image-wide reference scans. Recheck only rejected candidates
    # with the forced rules, including the forced entry window and PLT checks.
    for force in (False, True):
        selected = {}
        hooks = {}
        rows: dict[str, list[Entry]] = defaultdict(list)
        for row, function, split in candidates:
            if bool(row.normal_error) != force:
                continue
            key = row.hook_entry or row.name
            if key not in hooks:
                try:
                    state = function.arm_state or target.isa
                    if target.arm_mixed and args.isa and args.isa != state:
                        raise HookError("isa", f"--isa {args.isa} disagrees with the hook instruction state {state}")
                    hook = _hook(
                        row.name, function, image, lifters[state], exports, parsed.switch_case_ranges,
                        force=force, body_ranges=split.hook_ranges if split else (), replay=False,
                    )
                except HookError as exc:
                    if force:
                        row.forced_error = Rejection(exc.reason, str(exc))
                    else:
                        row.normal_error = Rejection(exc.reason, str(exc))
                    continue
                selected[key] = function
                hooks[key] = replace(hook, name=key)
            rows[key].append(row)
        failures = {}
        checked = list(hooks.values())
        for key, error in _check_entry_references(
            image, checked, lifters, selected, frozenset(hooks) if force else frozenset(), parsed, exports,
            mapping,
        ):
            failures.setdefault(key, Rejection(error.reason, str(error)))
        hooks.update((hook.name, hook) for hook in checked)
        for key, matches in rows.items():
            for row in matches:
                if key not in failures:
                    row.hook = "@@" if force else "@"
                    row.window = hooks[key].start, hooks[key].resume
                elif force:
                    row.forced_error = failures[key]
                else:
                    row.normal_error = failures[key]
    return report


@dataclass(frozen=True)
class _Unit:
    """Assembly inputs go straight to the driver and have no C source text or hooks."""

    path: Path
    directory: Path
    text: str | None = None
    scan: HookScan = HookScan()
    bindings: tuple[assembly.Binding, ...] = ()
    body: bytes | None = None


def _merge_hooks(units: list[_Unit]) -> tuple[dict[str, Path], frozenset[str], dict[str, Path]]:
    declared: dict[str, Path] = {}
    defined: dict[str, Path] = {}
    forced = set()
    for unit in units:
        for name in unit.scan.names:
            if name in declared and (name in forced) != (name in unit.scan.forced):
                raise ValueError(
                    f"cannot mix @{name} and @@{name} in {declared[name]} and {unit.path}. "
                    "Use the same marker for every declaration and definition"
                )
            declared.setdefault(name, unit.path)
        forced.update(unit.scan.forced)
        for name in unit.scan.definitions:
            if name in defined:
                marker = "@@" if name in forced else "@"
                raise ValueError(f"multiple definitions of hook {marker}{name} in {defined[name]} and {unit.path}")
            defined[name] = unit.path
    return declared, frozenset(forced), defined


def _manual_imports(
    objects: list[Path], overrides: list[set[str]], imports: set[str], exports: Exports, target: Target,
) -> set[str]:
    """Suppress inferred-type warnings only for imports used with explicit declarations."""
    if len(objects) == 1:
        return overrides[0]
    candidates = {
        name for name in imports & set.union(*overrides) if exports.import_type_assumptions.get(name)
    }
    manual = set()
    for obj, explicit in zip(objects, overrides, strict=True):
        if not candidates:
            break
        # Linking loses the origin of each reference. Only inspect individual
        # objects when a retained import has both a warning and an override.
        try:
            used = Object.read(obj, target).imports() & candidates
        except (ELFError, ValueError):
            # An unsupported section can have been discarded by the linker.
            # Keep the warning when we cannot establish the source of a use.
            return set()
        manual.update(used & explicit)
        candidates.difference_update(used - explicit)
    return manual & candidates


def _build(
    args: argparse.Namespace, flags: list[str], directory: Path, raw: RawInput | None,
    diagnostics: Diagnostics, plan: BuildPlan | None,
) -> None:
    image, parsed, exports, bias, mapping = _read_image(args, raw, diagnostics)
    for name, message in exports.skipped_data_labels.items():
        if not args.template or not args.symbols or any(fnmatchcase(name, pattern) for pattern in args.symbols):
            diagnostics.warn(message, GHIDRA_LABEL_NAME)
    target = exports.target
    mixed = target.arm_mixed
    if mixed:
        flags = ["-mlong-calls", "-fno-optimize-sibling-calls", *flags]
    if args.template:
        _write_template(args, exports, diagnostics, raw)
        return
    preserve_pe_sections = isinstance(image, PE) and image.requires_new_sections
    arch = "i686" if target.bits == 32 else "x86_64"
    compiler = args.cc or (
        os.environ.get("RECR_CFG_CC", f"clang --target={arch}-w64-windows-gnu") if target.guard_cf else target.compiler
    )
    units = []
    for index, path in enumerate(args.sources):
        work = directory / f"unit-{index}"
        work.mkdir()
        if path.name.endswith(_ASSEMBLY_SUFFIX):
            bindings, body = assembly.read_bindings(path)
            units.append(_Unit(path, work, bindings=bindings, body=body))
            continue
        text = _read_source(path)
        scan = discover_unit(path.resolve(), text, flags, compiler, work, target)
        units.append(_Unit(path, work, text, scan))
    declared, forced, defined = _merge_hooks(units)
    names = tuple(declared)
    hook_entries = dict(args.hook_entry)
    if len(hook_entries) != len(args.hook_entry):
        raise ValueError("--hook-entry must specify each hook name only once")
    if reserved := hook_entries.keys() - forced:
        raise ValueError(f"--hook-entry requires @@ for each selected hook. Found {', '.join(sorted(reserved))}")
    split_functions = {id(split.function): split for split in parsed.split_functions}
    selected: dict[str, Function] = {}
    exported_entries: dict[str, Function] = {}
    hook_errors: dict[str, str] = {}
    ignored_entries: dict[str, int] = {}
    declarations = dict(exports.declarations)
    for name in names:
        try:
            function, ignored = _select_hook_function(name, exports, diagnostics, at=hook_entries.get(name))
            if id(function) in split_functions and name not in forced:
                raise _split_hook_error(name, split_functions[id(function)])
            if exports.parameter_storage:
                for mismatch in exports.parameter_storage.mismatches(function, compiler, flags):
                    diagnostics.warn(f"hook {name!r} at {function.start_address:#x} {mismatch}", PARAMETER_STORAGE)
            declaration = _hook_declaration(
                name, function, exports, diagnostics,
                manifest=args.re_file.suffix.lower() in YAML_EXTENSIONS, saved=args.saved is not None,
            )
            if declaration is None:
                # A shared FUNCTION_DEF can describe a different entry with this name.
                declarations.pop(name, None)
            else:
                declarations[name] = declaration
            _warn_type_assumptions(
                f"hook {function.name!r} at {function.start_address:#x}",
                exports.hook_type_assumptions.get((name, function.start_address), frozenset()),
                diagnostics,
            )
            # Ghidra's aliases refer to the global entry even when the
            # PowerPC64 hook must be installed at a separate local entry.
            exported_entries[name] = function
            if target.elfv2 and id(function) not in split_functions:
                function = powerpc.hook_body(image, function, parsed.functions, target.byteorder)
        except ValueError as exc:
            hook_errors[name] = str(exc)
            continue
        selected[name] = function
        if ignored is not None:
            ignored_entries[name] = ignored.start_address
    hook_targets = {}
    for name, fn in selected.items():
        state = fn.arm_state or target.isa
        if mixed and args.isa and args.isa != state:
            raise ValueError(f"--isa {args.isa} disagrees with the hook instruction state {state}")
        hook_targets[name] = replace(target, isa=state) if mixed else target
    if hook_errors and not selected:
        raise ValueError("\n  ".join(hook_errors.values()))

    lifters = {
        state: Uplifter(state, image, noreturn_entries=parsed.noreturn_entries)
        for state in (A_PROFILE if mixed else (target.isa,))
    }
    isa = lifters[target.isa].isa
    hooks = []
    aliases: dict[int, list[str]] = {}
    for name, function in selected.items():
        split = split_functions.get(id(function))
        try:
            hook = _hook(
                name, function, image, lifters[hook_targets[name].isa], exports, parsed.switch_case_ranges,
                force=name in forced, body_ranges=split.hook_ranges if split is not None else (), replay=False,
            )
        except ValueError as exc:
            hook_errors[name] = str(exc)
            continue
        hooks.append(hook)
        aliases.setdefault(hook.start, []).append(name)
    errors = [hook_errors[name] for name in names if name in hook_errors]
    shared = ", ".join(f"{', '.join(group)} at {address:#x}" for address, group in aliases.items() if len(group) > 1)
    if shared:
        errors.append(f"multiple hooks alias the same function entry. Conflicting hooks are {shared}")
    if errors:
        raise ValueError("\n  ".join(errors))

    if mixed and len(hooks) > 1:
        _check_arm_hook_literals(hooks, selected, lifters)
    literal_mapping = _arm_literal_mapping(image, mapping) if hooks else None
    reference_error = next(_check_entry_references(
        image, hooks, lifters, selected, forced, parsed, exports, literal_mapping,
    ), None)
    if reference_error is not None:
        raise reference_error[1]
    bindings = tuple(binding for unit in units for binding in unit.bindings)
    sites = patch_sites.resolve(bindings, image, parsed, exports, lifters, {f.start_address for f in selected.values()})
    site_targets = {s.binding.handler: s.target for s in sites}
    replays = [Hook(s.binding.continuation, s.start, s.instructions, b"", direct=True) for s in sites]

    if isinstance(image, PE) and image.guard_cf is not None:
        guard = image.guard_cf
        if guard.dispatch:
            exports.addresses["__guard_dispatch_icall_fptr"] = {guard.dispatch}
    arm_states = {name: current.isa for name, current in hook_targets.items()} if mixed else None
    objects = []
    overrides = []
    for unit in units:
        shadowed: set[str] = set()
        if unit.text is None:
            obj = assemble_unit(
                unit.path.resolve(), flags, compiler, unit.directory, target,
                fatal_warnings=diagnostics.warnings_as_errors, assembly=unit.body,
            )
            if unit.bindings:
                assembly.definitions(obj, unit.bindings, target)
        else:
            obj = compile_unit(
                unit.path.resolve(), unit.text, names, declarations, flags, compiler, unit.directory, target,
                forced=forced, shadowed_imports=shadowed, arm_states=arm_states, expected=unit.scan,
            )
        objects.append(obj)
        overrides.append(shadowed)
    compiled = link_extension(
        objects, args.sources, names, flags, compiler, directory, target, fatal_warnings=diagnostics.warnings_as_errors,
        handlers=tuple(site_targets),
    )
    try:
        extension = Object.read(compiled, target)
    except (ELFError, OSError, ValueError) as exc:
        raise ValueError(f"cannot load compiled extension for {', '.join(map(str, args.sources))}. {exc}") from exc
    errors = []
    for name in names:
        hook = extension.symbols.get(HOOK_PREFIX + name)
        if hook is None or not extension.sections[hook.section].flags & 4 or target.machine == "EM_ARM" and hook.thumb != hook_targets[name].thumb:
            marker = "@@" if name in forced else "@"
            source = defined.get(name, declared[name])
            errors.append(f"{source} must define a function body for hook {name!r} using {marker}{name}")

    handlers = assembly.check_handlers(compiled, extension, bindings, site_targets) if bindings else []
    import_names = extension.imports() - {b.continuation for b in bindings}
    if preserve_pe_sections and not hooks and import_names:
        raise ValueError("standalone PE extensions cannot import symbols from the original image")
    shadowed_imports = _manual_imports(objects, overrides, import_names, exports, target)
    original_aliases = _thunk_imports(exports, exported_entries, import_names)
    imports = {}
    for name in sorted(import_names):
        try:
            if target.guard_cf and name == "__guard_dispatch_icall_fptr" and name not in exports.addresses:
                raise ValueError("the CFG image has no dispatch slot for extension indirect calls")
            function = selected.get(original_aliases.get(name, name))
            imports[name] = (
                function.start_address if function is not None and (
                    name in hook_entries or name in original_aliases or id(function) in split_functions
                )
                else exports.address(name, ignored_entry=ignored_entries.get(name))
            )
            if name not in selected and name not in shadowed_imports:
                _warn_type_assumptions(
                    f"import {name!r}", exports.import_type_assumptions.get(name, frozenset()), diagnostics,
                )
        except ValueError as exc:
            section, relocation = next(
                (section, relocation)
                for section in extension.sections.values() for relocation in section.relocations
                if relocation.symbol.name == name and relocation.symbol.section == "SHN_UNDEF"
            )
            site = relocation.describe(section, "import")
            errors.append(f"cannot resolve {site} using {args.re_file}. {exc}")
    if isinstance(isa, MIPS32ISA):
        # A direct call into the trampoline cannot supply the global
        # entry address in t9 for an abicalls prologue.
        for name, address in imports.items():
            for function in exports.functions.get(original_aliases.get(name, name), ()):
                if function.start_address == address and isa.requires_t9(image, function):
                    errors.append(f"MIPS import {name!r} requires the original entry address in $t9")
    if target.elfv2:
        for name, address in imports.items():
            if name in selected or name in original_aliases:
                continue
            # A REL24 call does not supply the global entry address in r12.
            # Without a proven common TOC we cannot bypass the setup either.
            if any(r.kind == powerpc.REL24 and r.symbol.name == name
                   for section in extension.sections.values() for r in section.relocations):
                if (isinstance(image, ELF) and address in image.ppc64_local_entries
                        or int.from_bytes(image.read(address, 4), target.byteorder) >> 16 == 0x3C4C):
                    errors.append(f"PowerPC64 import {name!r} requires a global entry and TOC setup")
    # Imports of hooked functions resolve to trampolines placed after compaction.
    for hook_name in original_aliases.values():
        imports[hook_name] = selected[hook_name].start_address

    if isinstance(image, PE):
        # Only linked imports (including thunk aliases) need replay. Recheck
        # those entries with the Windows unwind and relocation constraints.
        shortened = []
        for index, hook in enumerate(hooks):
            if hook.name not in imports:
                continue
            function = selected[hook.name]
            try:
                unwind = pe_link.trampoline_unwind(image, function.start_address, hook.instructions)
            except ValueError as exc:
                if hook.short or hook.instructions[0].length >= target.jump_size:
                    raise HookError("unwind", f"hook {hook.name!r} at {hook.start:#x}. {exc}") from exc
                hooks[index] = _hook(
                    hook.name, selected[hook.name], image, lifters[target.isa], exports,
                    parsed.switch_case_ranges, force=hook.name in forced, body_ranges=hook.body_ranges,
                )
                shortened.append(hooks[index])
            else:
                hooks[index] = replace(hook, unwind=unwind)
        if shortened:
            error = next(_resolved_hook_errors(
                image, shortened, lifters, selected, forced, parsed, exports, literal_mapping,
            ), None)
            if error is not None:
                raise error[1]

    word_sections: set[int] = set()
    word_entries: set[int] = set()
    if target.compressed:
        hook_sections = {
            fn.start_address: extension.symbols[HOOK_PREFIX + name].section for name, fn in selected.items()
            if HOOK_PREFIX + name in extension.symbols
        }
        handler_sections = {s.start: h.symbol.section for s, h in zip(sites, handlers, strict=True)}
        functions = [*parsed.functions, *(s.function for s in parsed.split_functions)]
        fetch, word_sections = riscv.extension_fetch(
            isa, image, functions, extension, imports, hook_sections, handler_sections,
        )
        if fetch.disabled:
            # A replacement can leave C disabled at an interior return PC.
            disabled = sorted(fetch.disabled)
            word_entries = {
                fn.start_address for fn in parsed.functions
                if bisect_left(disabled, fn.start_address) < bisect_left(disabled, fn.start_address + fn.length)
            }
            hooks = [replace(hook, word_fetch=fetch.requires_word_replay(hook.instructions)) for hook in hooks]
            replays = [replace(hook, word_fetch=fetch.requires_word_replay(hook.instructions)) for hook in replays]

    def bind_extension(obj: Object) -> None:
        if target.elfv1:
            powerpc_elfv1.bind_imports(obj, target.elfv1, imports, set(exports.functions), set(selected), original_aliases)
        if word_sections:
            riscv.check_word_fetch(obj, word_sections)

    bind_extension(extension)
    if plan is not None:
        plan.compiled(extension, target)
    fixed_imports = {
        name: address for name, address in imports.items() if name not in selected and name not in original_aliases
    }
    thumb_imports = {s.binding.continuation for s in sites if s.target.thumb}
    if target.machine == "EM_ARM":
        for name in imports.keys() & exports.functions.keys():
            state = target.isa
            if mapping:
                original = original_aliases.get(name, name)
                state = hook_targets[original].isa if original in hook_targets else mapping.state(imports[name])
            if state != "armv7a":
                thumb_imports.add(name)
    errors.extend(validate_relocations(extension, fixed_imports, target))
    if errors:
        raise ValueError("\n  ".join(errors))
    preserve_x87_pointer = False
    if isinstance(isa, X86ISA) and (hooks or not preserve_pe_sections):
        preserve_x87_pointer = extension_saves_x87_pointer(isa, extension, target)
        if not preserve_x87_pointer and not isinstance(isa, X86_64ISA):
            # IA-32 extensions use implicit relocation addends. Without
            # verified alternate entries, retain all original save candidates.
            isa.prepare_disassembly(image, ())
            preserve_x87_pointer = isa.image_saves_x87_pointer(image)
        elif not preserve_x87_pointer:
            # Imports of hooked originals still name their original entries
            # here. A relocation can select an alternate entry in bytes
            # that will later be copied into the trampoline.
            known_entries = chain(exports.references, exports.local_jumps,
                                  x86_original_entries(isa, extension, imports, target))
            preserve_x87_pointer = isa.image_saves_x87_pointer(
                image, known_entries=known_entries,
                verify=lambda candidates: _lift_x87_candidate_owners(image, parsed, candidates),
            )
        isa.preserve_x87_pointer = preserve_x87_pointer
    if raw is not None and target.machine in ("EM_X86_64", "EM_AARCH64", "EM_RISCV") and raw.is_dynamic_elf():
        # Raw mappings use fixed addresses. Check what the compiler actually emitted,
        # including any objects and libraries, against the ELF loader's requirements.
        fixups = validate_relocations(extension, fixed_imports, replace(target, position_independent=True))
        if fixups:
            flag = "-mcmodel=medany" if target.machine == "EM_RISCV" else "-fPIE"
            diagnostics.warn(
                f"{args.binary} is a PIE or shared object used as raw input. {fixups[0]}. "
                f"Raw mode cannot apply this fixup at runtime. Use the ELF input directly with a Ghidra "
                f"export or try compiling with -- {flag}",
                RAW_PIE,
            )
    protected = frozenset((
        *imports.values(), *word_entries, *(f.start_address for name in names for f in exports.functions[name]),
        *(f.start_address for f in exported_entries.values()),
        *(f.start_address for f in selected.values()), *(s.owner.start_address for s in sites),
    ))
    if raw is not None:
        protected |= raw.protected_entries
    if args.saved:
        protected |= args.saved.seed_references(parsed.functions, bias)
    splits = [split_functions[id(function)] for function in selected.values() if id(function) in split_functions]
    split_spans = [span for hook in hooks for span in hook.preserved_ranges]
    split_spans.extend((s.owner.start_address, s.owner.start_address + s.owner.length) for s in sites)
    owner_reads = patch_x86.referenced_ranges(sites, isa) if sites and isinstance(isa, X86ISA) else set()
    split_spans.extend(owner_reads)
    free = list(raw.freed or ()) if raw is not None else []
    for lo, hi in owner_reads:
        if any(region.start < hi and lo < region.end for region in free):
            raise ValueError(f"freed range overlaps data referenced by an assembly patch owner at {lo:#x}")
    for hook in hooks:
        for lo, hi in hook.preserved_ranges:
            for region in free:
                if region.start < hi and lo < region.end:
                    raise ValueError(
                        f"freed range [{region.start:#x}, {region.end:#x}) overlaps protected function "
                        f"{selected[hook.name].name!r} in [{lo:#x}, {hi:#x})"
                    )
        for lo, hi in hook.body_ranges:
            for other in hooks:
                if other is not hook and other.start < hi and lo < other.resume:
                    raise ValueError(f"hook {other.name!r} at {other.start:#x} overlaps split hook {hook.name!r}")
    imported_splits = _imported_splits(exports, fixed_imports, hooks, free)
    split_spans.extend(span for split in imported_splits for span in split.hook_ranges)
    if splits or imported_splits:
        diagnostics_to_remove = {split.warning for split in chain(splits, imported_splits)}
        parsed.warnings = [warning for warning in parsed.warnings if warning not in diagnostics_to_remove]
    fallthroughs = {
        function.start_address: continuation
        for name, function in selected.items()
        if name in forced and (
            continuation := lifters[hook_targets[name].isa].extent_fallthrough(function.basic_blocks[-1].instructions[-1])
        ) is not None
    }
    # Imported fragments have no lifted terminators. Any one can fall through.
    continuations = set(fallthroughs.values())
    continuations.update(end for split in imported_splits for _, end in split.hook_ranges)
    if continuations:
        protected |= {
            function.start_address for function in parsed.functions
            if any(
                function.start_address <= address < function.start_address + function.length
                for address in continuations
            )
        }
    skip_compaction = args.codezipless or preserve_pe_sections
    if skip_compaction:
        for warning in parsed.warnings:
            diagnostics.warn(*warning)
    preserved = _freed_overlaps(free, parsed.functions, protected, imports) if free else frozenset()
    originals = [hook for hook in hooks if hook.name in imports]
    if plan is not None:
        for hook in hooks:
            current = hook_targets[hook.name]
            decoder = lifters[current.isa].isa
            state = current.isa
            if current.machine == "EM_ARM":
                state = "thumb" if current.thumb else "arm"
            symbol = extension.symbols[HOOK_PREFIX + hook.name]
            plan.hooks.append(dict(
                name=hook.name, entry=exported_entries[hook.name].start_address, patch_address=hook.start,
                state=state, calls_original=hook.name in imports,
                section=extension.sections[symbol.section].name, offset=symbol.offset,
                destination_bounds=address_bounds(decoder.jump_displacement_range().destinations(hook.start), current.bits),
            ))
            if hook.short:
                plan.hooks[-1].update(relay_size=5, relay_bounds=address_bounds(
                    pe_link.relay_bounds(hook.start), current.bits, 5,
                ))
            if len(units) > 1 and hook.name in defined:
                plan.hooks[-1]["source"] = str(defined[hook.name])
        for hook in originals:
            current = hook_targets[hook.name]
            window = _trampoline_window(hook, lifters[current.isa].isa, current)
            plan.trampolines[hook.name] = dict(
                size=window.size, alignment=window.alignment, residue=window.residue,
                bounds=address_bounds(window.bounds, current.bits, window.size),
            )
        for site, replay, handler in zip(sites, replays, handlers, strict=True):
            window = _trampoline_window(replay, lifters[site.target.isa].isa, site.target)
            binding = site.binding
            plan.assembly_patches.append(dict(
                source=str(binding.path), line=binding.line, selector=binding.selector, owner=site.owner.name,
                requested_address=site.requested, patch_address=site.start, state=site.target.isa,
                handler=binding.handler, continuation=binding.continuation,
                section=extension.sections[handler.symbol.section].name, offset=handler.symbol.offset,
                size=replay.size, displaced_bytes=site.original.hex(" "), resume_address=site.end,
                instruction_lengths=[insn.length for insn in site.instructions],
                destination_bounds=address_bounds(
                    lifters[site.target.isa].isa.jump_displacement_range().destinations(site.start), site.target.bits,
                ),
                trampoline_size=window.size, trampoline_alignment=window.alignment, trampoline_residue=window.residue,
                trampoline_bounds=address_bounds(window.bounds, site.target.bits, window.size),
            ))
        if args.requirements:
            plan.success = True
            return
    original_bytes = image.image_bytes() if args.patchstream or args.yolopatchstream else None
    rewrites = []
    compaction_modified = []
    tails = {}
    if not skip_compaction:
        if not mixed:
            tails = _replacement_tails(
                hooks, selected, imports, parsed, exports, image, isa, diagnostics, verbose=args.verbose,
                mapping=literal_mapping,
            )
        if owner_reads:
            tails = {name: (a, b) for name, (a, b) in tails.items()
                     if not any(a < hi and lo < b for lo, hi in owner_reads)}
        if plan is not None:
            plan.replacements = {name: dict(address=lo, size=hi - lo) for name, (lo, hi) in tails.items()}
        reclaimed = image.permissions_for(tails.values())
        free.extend(reclaimed)
        # Keep accepted fallthrough extents out of compaction's strict uplift.
        preserved = preserved.union(fallthroughs)
        if raw is not None or original_bytes is not None:
            for state, decoder in lifters.items():
                group = [h for h in originals if hook_targets[h.name].isa == state]
                if group:
                    _check_trampoline_space(
                        group, parsed, image, protected | preserved, decoder.isa, hook_targets[group[0].name],
                        free, preserved_ranges=split_spans,
                    )
        compacted = directory / "compacted"
        receipt_path = directory / "codezip.yaml"
        output_args = [] if raw is not None else ["-o", str(compacted), "--receipt", str(receipt_path)]
        options = codezip.build_arg_parser().parse_args([
            str(args.binary), str(args.re_file), *output_args, *(["-v"] if args.verbose else []),
            "--isa", target.isa,
        ])
        receipt, rewrites = _compact(
            options, parsed, raw, protected, diagnostics, hooks,
            preserved=preserved, preserved_ranges=split_spans, backend=args.backend,
            preserve_x87_pointer=preserve_x87_pointer,
        )
        free.extend(
            PermissionRange(
                item["address"], item["address"] + item["length"],
                parse_permissions(item.get("permissions"), f"freed range at {item['address']:#x}"),
            )
            for item in receipt["freed"]
        )
        compaction_modified = receipt.get("modified", [])
        if raw is None:
            image = Binary(compacted)
        for region in reclaimed:
            image.write(region.start, b"\xff" * region.size)
    if plan is not None:
        plan.available(free)
    entries = {extension.symbols[HOOK_PREFIX + hook.name]: hook.start for hook in hooks}
    for site, replay, handler in zip(sites, replays, handlers, strict=True):
        if image.read(site.start, replay.size) != site.original:
            raise ValueError(f"{site.binding.label}: original bytes changed during compaction")
        entries[handler.symbol] = site.start

    # An unpadded JAL can contribute its upper parcel to the four bytes
    # a debugger reads before a nearby EBREAK. Check the retained suffix.
    excluded = {}
    if isinstance(isa, (RISCV32ISA, RISCV64ISA)):
        for hook in chain(hooks, replays):
            if hook.size == 4 and hook.name not in tails:
                excluded[hook.start] = isa.semihosting_jump_targets(image, hook.start)

    def layout(
        space: Space, extension: Object, imports: dict[str, int],
    ) -> tuple[Binary, Object, list[Fragment], list[Fragment], list[Fragment]]:
        for symbol, source in entries.items():
            if blocked := excluded.get(source):
                destinations = extension.sections[symbol.section].excluded_entries
                destinations[symbol.offset] = destinations.get(symbol.offset, frozenset()) | blocked
        relays = {}
        for index, hook in enumerate(hooks):
            if hook.short:
                relay = pe_link.allocate_relay(
                    image, selected[hook.name], hook.start, space, exports, isa, imports,
                )
                relays[hook.name] = relay
                entries[extension.symbols[HOOK_PREFIX + hook.name]] = relay
                if plan is not None:
                    plan.hooks[index].update(relay_address=relay, destination_bounds=address_bounds(
                        isa.jump_displacement_range().destinations(relay), target.bits,
                    ))
        trampolines = []
        trampoline_errors: list[str] = []
        for hook in originals:
            try:
                current = hook_targets[hook.name]
                trampoline = _trampoline(hook, space, lifters[current.isa].isa, current)
            except ValueError as exc:
                trampoline_errors.append(str(exc))
                continue
            if plan is not None:
                plan.trampolines[hook.name]["address"] = trampoline.address
            imports[hook.name] = trampoline.address
            trampolines.append(trampoline)
        if trampoline_errors:
            raise ValueError("\n  ".join(trampoline_errors))
        for alias, hook_name in original_aliases.items():
            imports[alias] = imports[hook_name]
        if handlers:
            extension, placed, fragments = _place_assembly(
                extension, space, imports, isa, target, entries, frozenset(thumb_imports), lifters, handlers, replays,
            )
            trampolines.extend(fragments)
        else:
            placed = place(
                extension, space, imports, isa, target, hook_entries=entries, thumb_imports=frozenset(thumb_imports),
            )
        patches = []
        for index, (site, handler) in enumerate(zip(sites, handlers, strict=True)):
            continuation = imports[site.binding.continuation]
            destination = extension.sections[handler.symbol.section].address(handler.symbol.offset)
            branch = site.target.jump(site.start, destination)
            padding = site.target.padding(site.end - site.start - site.target.jump_size)
            patches.append(Fragment(site.start, bytearray(branch + padding)))
            if plan is not None:
                plan.assembly_patches[index].update(handler_address=destination, trampoline_address=continuation)
        for hook in hooks:
            symbol = extension.symbols[HOOK_PREFIX + hook.name]
            destination = extension.sections[symbol.section].address(symbol.offset)
            try:
                current = hook_targets[hook.name]
                if hook.short:
                    relay = relays[hook.name]
                    patches.append(Fragment(relay, bytearray(current.jump(relay, destination))))
                    entry_jump = b"\xeb" + (relay - hook.start - 2).to_bytes(1, "little", signed=True)
                else:
                    entry_jump = current.jump(hook.start, destination)
                padding = b"" if hook.name in tails else current.padding(hook.size - len(entry_jump))
            except ValueError as exc:
                raise ValueError(f"entry jump for hook {hook.name!r} failed. {exc}") from exc
            patches.append(Fragment(hook.start, bytearray(entry_jump + padding)))

        if isinstance(image, PE):
            cfg_targets, cfg_imports = pe_link.cfg_references(image, extension, trampolines)
            tables, headers = pe_link.metadata_fragments(
                image, extension, space, [
                    (fragment, hook.unwind) for hook, fragment in zip(originals, trampolines, strict=True)
                ],
                cfg_targets, cfg_imports,
            )
            placed.extend(tables)
            patches.extend(headers)

        growth = space.growth
        result = growth.materialize(directory / "expanded") if growth and growth.sections else image
        return result, extension, trampolines, placed, patches

    growth = Growth(image) if isinstance(image, (PE, ELF)) and original_bytes is None else None
    if growth is not None and growth.compact:
        for section in extension.sections.values():
            growth.anticipate_alignment(section.permissions, section.placement_alignment(target))
    space = Space(free, growth)
    try:
        image, extension, trampolines, placed, patches = layout(space, extension, imports.copy())
    except ValueError:
        if growth is None or not growth.compact or not (growth.sections or handlers):
            raise
        # A later relocation can rule out an otherwise reachable compact
        # start. Retry from the unplaced object and the original free ranges.
        growth = Growth(image, compact=False)
        space = Space(free, growth)
        extension = Object.read(compiled, target)
        bind_extension(extension)
        image, extension, trampolines, placed, patches = layout(space, extension, imports)
    if growth is not None:
        for section in growth.sections.values():
            diagnostics.warn(
                f"insufficient cleared space, adding {section.name} with {format_permissions(section.flags)} "
                f"permissions at {section.start:#x} ({section.size} bytes)", NEW_SECTION,
            )

    for fragment in (*trampolines, *placed, *patches):
        try:
            image.write(fragment.address, fragment.data)
        except ValueError as exc:
            raise ValueError(
                f"cannot apply {len(fragment.data)} extension bytes at {fragment.address:#x} in {args.binary}. {exc}"
            ) from exc

    patch_output = None
    if isinstance(image, PE) and original_bytes is None and image.update_checksum():
        if not any(item["address"] == image.checksum_address for item in compaction_modified):
            compaction_modified.append({"address": image.checksum_address, "length": 4})
    if original_bytes is not None:
        ranges = select_patch_ranges(
            ((fragment.address, fragment.address + len(fragment.data))
             for fragment in (*trampolines, *placed, *patches) if fragment.data),
            rewrites,
        )
        include_checksums = args.patchstream is not None
        patch_output = build_patch_output(original_bytes, image, isa.pointer_size, ranges,
                                          include_checksums=include_checksums)
        if isinstance(image, PE) and image.update_checksum(patch_output.image):
            ranges.add((image.checksum_address, image.checksum_address + 4))
            patch_output = build_patch_output(original_bytes, image, isa.pointer_size, ranges,
                                              include_checksums=include_checksums)

    if plan is not None:
        plan.placed(space, extension)
        return

    destination = args.output
    try:
        with ExitStack() as stack:
            output_dir = stack.enter_context(TemporaryDirectory(prefix=".recr-", dir=args.output.parent))
            pending = Path(output_dir) / "output"
            if patch_output is None:
                image.write_to_disk(pending)
            else:
                pending.write_bytes(patch_output.image)
                shutil.copymode(args.binary, pending)
            outputs = [(pending, args.output)]
            if patch_output is not None:
                for patch_file, checked in ((args.patchstream, True), (args.yolopatchstream, False)):
                    if patch_file is None:
                        continue
                    destination = patch_file
                    patch_dir = stack.enter_context(TemporaryDirectory(prefix=".recr-", dir=destination.parent))
                    pending_patch = Path(patch_dir) / "patchstream"
                    pending_patch.write_bytes(patch_output.stream if checked else patch_output.diffs)
                    outputs.append((pending_patch, destination))
            for pending, destination in outputs:
                os.replace(pending, destination)
    except OSError as exc:
        raise ValueError(f"cannot write recr output to {destination}. {exc}") from exc
    if args.receipt is not None:
        if patch_output is None:
            freed = space.ranges
            modified = [
                FreeSpace(Address.absolute(entry["address"]), entry["length"])
                for entry in compaction_modified
            ]
            modified.extend(
                FreeSpace(Address.absolute(item.address), len(item.data))
                for item in (*trampolines, *placed, *patches)
            )
        else:
            freed = []
            modified = [
                FreeSpace(Address.absolute(address), length)
                for address, length in patch_output.changed_ranges
            ]
        try:
            args.receipt.write_text(codezip._render_receipt(freed, modified), encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"patched image written to {args.output}, but cannot write receipt to {args.receipt}. {exc}") from exc

    totals: dict[str, dict[str, int]] = {}
    for region in free:
        counts = totals.setdefault(format_permissions(region.flags), {"freed": 0, "used": 0})
        counts["freed"] += region.size
    if growth is not None:
        for section in growth.sections.values():
            counts = totals.setdefault(format_permissions(section.flags), {"freed": 0, "used": 0})
            counts["added"] = section.size
    for fragment in chain(trampolines, placed):
        totals[format_permissions(fragment.permissions)]["used"] += len(fragment.data)
    print(json.dumps(totals, sort_keys=True, separators=(",", ":")), file=sys.stderr)


def _hook_entry_argument(value: str) -> tuple[str, int]:
    name, separator, address = value.partition("=")
    try:
        entry = int(address, 0)
    except ValueError:
        entry = -1
    if not separator or not IDENTIFIER.fullmatch(name) or entry < 0:
        raise argparse.ArgumentTypeError("expected NAME=ADDRESS, for example transform=0x401000")
    return name, entry


class _ShowDocs(argparse.Action):
    def __call__(
        self, parser: argparse.ArgumentParser, namespace: argparse.Namespace,
        values: list[str], option_string: str | None = None,
    ) -> None:
        try:
            sys.stdout.write(documentation(values))
        except ValueError as exc:
            parser.error(str(exc))
        parser.exit()


def _check_writable_output(path: Path, *, replace: bool = True) -> None:
    # Binary and patch files are staged beside the destination. Receipts
    # are written in place, following any symlink to its target.
    try:
        entry = path.lstat() if replace else path.stat()
    except FileNotFoundError:
        # Preserve missing components such as missing/.. in a link target.
        target = path
        while not replace and target.is_symlink():
            link = os.readlink(target)
            if link.endswith(os.sep):
                raise ValueError(f"cannot write receipt to {path}. Link points to a directory")
            target = target.parent / link
        parent = target.parent
    else:
        if stat.S_ISDIR(entry.st_mode) or (stat.S_ISLNK(entry.st_mode) and path.is_dir()):
            raise ValueError(f"cannot write recr output to {path}. Destination is a directory")
        if not (stat.S_ISREG(entry.st_mode) or stat.S_ISLNK(entry.st_mode)):
            raise ValueError(f"cannot write recr output to {path}. Expected a regular file")
        if not replace:
            if not os.access(path, os.W_OK):
                raise ValueError(f"cannot write receipt to {path}. File is not writable")
            return
        parent = path.parent
        directory = parent.stat()
        if directory.st_mode & stat.S_ISVTX and os.geteuid() not in (0, directory.st_uid, entry.st_uid):
            raise ValueError(f"cannot replace recr output at {path} in sticky directory {parent}")
    if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
        raise ValueError(f"cannot write recr output to {path}. Expected a writable directory at {parent}")


def _check_project_output(project: Path, path: Path) -> None:
    # Replacing a symlink changes its directory entry, while writing through
    # one changes its target. Neither may be part of the source project.
    repositories = {project, project.resolve()}
    markers = {repo.with_suffix(".gpr") for repo in repositories if repo.suffix == ".rep"}
    markers |= {marker.resolve() for marker in markers}
    roots = repositories | {(project / "idata").resolve()}
    for destination in (Path(os.path.abspath(path)), path.parent.resolve() / path.name, path.resolve()):
        if destination in markers or any(destination.is_relative_to(root) for root in roots):
            raise ValueError(f"recr output must be separate from the Ghidra project. Received {path}")


def _extract_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="recr", description="Copy the latest saved Ghidra program database.")
    parser.add_argument("--extract-gbf", action="store_true", required=True)
    parser.add_argument("selector", metavar="PROGRAM@PROJECT.gpr")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("destination", type=Path, nargs="?", metavar="OUTPUT.gbf")
    output.add_argument("-o", "--output", type=Path, metavar="OUTPUT.gbf")
    return parser


def _extract_gbf(argv: list[str]) -> int:
    parser = _extract_parser()
    args = parser.parse_args(argv)
    destination = args.output or args.destination
    try:
        source = locate_database(args.selector)
        project = project_directory(args.selector.partition("@")[2])
        _check_project_output(project, destination)
        with TemporaryDirectory(prefix=".recr-", dir=destination.parent) as directory:
            pending = Path(directory) / "snapshot.gbf"
            shutil.copyfile(source, pending)
            pending.replace(destination)
    except (OSError, ParseError, ValueError) as exc:
        Diagnostics(parser.prog).error(str(exc))
        return 1
    return 0


def _is_export(path: Path, *, raw: bool) -> bool:
    """Only raw manifests allow a missing export path to name a symbol instead."""
    if path.suffix.lower() in (".xml", ".gbf"):
        return not raw or path.is_file()
    program, _, location = str(path).partition("@")
    if not program or not location:
        return False
    if not raw:
        return True
    try:
        project = project_directory(location)
    except ParseError:
        # A symbol can contain @~ followed by an unknown username.
        return False
    return project.with_suffix(".gpr").is_file() or (project / "idata" / "~index.dat").is_file()


def build_arg_parser(argv: Sequence[str] = ()) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="recr", description="Place .re.c hooks and .re.s assembly patches or helpers in a binary.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Header usage: recr --template INPUT [EXPORT] [REC ...] [SYMBOL ...] [-o api.h]\n"
        f"Inspect ELF or PE: {_INSPECT_USAGE}\n"
        "Inspect raw images: recr --inspect MANIFEST.yaml [EXPORT] SYMBOL ... [--json]\n"
        "Save the latest database: recr --extract-gbf PROGRAM@PROJECT.gpr OUTPUT.gbf\n\n"
        + warning_help(RECR_WARNINGS) + "\n\nPass additional GCC flags, objects, and static archives after --.",
    )
    parser.add_argument(
        "--docs", action=_ShowDocs, nargs="*", metavar="PAGE",
        help="list offline pages, show one or more by number or fuzzy name, or use 'all' for the full guide",
    )
    parser.add_argument("input", type=Path, metavar="INPUT", help="ELF or PE image, or raw-image YAML manifest")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true", help="check a build and print a JSON placement plan without writing outputs")
    modes.add_argument(
        "--requirements", action="store_true",
        help="compile and report JSON storage requirements and jump ranges without compaction or placement",
    )
    modes.add_argument(
        "--inspect", action="store_true",
        help="check symbols, hook entries and interior instruction boundaries by name, glob or address. "
             "See recr --docs inspect",
    )
    parser.add_argument("--json", action="store_true", help="print --inspect results as JSON")
    modes.add_argument(
        "--template", action="store_true",
        help="generate a C header, optionally supplying .re.c hook prototypes and filtering by names or globs",
    )
    parser.add_argument(
        "re_file", type=Path, nargs="?", metavar="EXPORT",
        help="Required for ELF and PE. Use .gbf for reproducible builds, PROGRAM@PROJECT.gpr for the latest save, "
             "or Ghidra XML. See recr --docs project",
    )
    if "--template" in argv or "--inspect" in argv:
        parser.add_argument("symbols", nargs="*", metavar="SYMBOL")
    else:
        parser.add_argument("sources", nargs="+", type=Path, metavar="REC",
                            help=".re.c sources and .re.s assembly patches or helpers, linked in command-line order")
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument(
        "-p", "--patchstream", type=Path, metavar="FILE",
        help="write virtual-address patches with CRC32 checks to FILE and apply the same changes to the output binary",
    )
    parser.add_argument(
        "--yolopatchstream", type=Path, metavar="FILE",
        help="write virtual-address patches without CRC32 checks to FILE and apply the same changes to the output binary",
    )
    parser.add_argument("-r", "--receipt", type=Path)
    parser.add_argument("--isa")
    parser.add_argument(
        "--hook-entry", action="append", default=[], type=_hook_entry_argument, metavar="NAME=ADDRESS",
        help="select an exact exported entry for an @@ hook using its link-time address",
    )
    parser.add_argument("--cc", default=None if "--inspect" in argv else os.environ.get("CC"),
                        help="compiler command (Clang for CFG PE, GCC otherwise)")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--cold-cache", action="store_true", help="build from scratch without reading or writing saved build caches")
    accelerators = parser.add_mutually_exclusive_group()
    for name in ("CUDA", "Vulkan"):
        accelerators.add_argument(
            f"--{name.lower()}", action="store_const", dest="backend", const=name.lower(),
            help=f"require a usable {name} backend and a {name} scan during fresh compaction",
        )
    parser.add_argument(
        "--codezipless", action="store_true",
        help="skip compaction and use only the raw manifest's 'freed' ranges",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    original_argv = argv.copy()
    flags: list[str] = []
    if "--" in argv:
        index = argv.index("--")
        argv, flags = argv[:index], argv[index + 1:]
    if "--extract-gbf" in argv:
        return _extract_gbf(original_argv)
    parser = build_arg_parser(argv)
    args, interspersed = parser.parse_known_intermixed_args(argv)
    if args.template and not hasattr(args, "symbols"):
        parser.error("spell out --template to generate a header")
    if args.inspect and not hasattr(args, "symbols"):
        parser.error("spell out --inspect to inspect symbols")
    if args.json and not args.inspect:
        parser.error("--json requires --inspect")
    if args.inspect and (interspersed or flags or args.cc is not None):
        parser.error("--inspect does not accept compiler arguments or unknown options")
    diagnostics = Diagnostics(parser.prog, overrides={
        **CODEZIP_DEFAULTS, MISSING_PROTOTYPE: True, UNDEFINED_TYPE: True, PARAMETER_STORAGE: True,
        RAW_PIE: True, REPLACEMENT_REFERENCE: True, NEW_SECTION: True, GHIDRA_LABEL_NAME: True,
    })
    compiler_flags = diagnostics.configure(interspersed, RECR_WARNINGS, forward_groups=not args.template) + flags
    if args.template and compiler_flags:
        parser.error(f"--template does not accept compiler arguments or unknown options: {' '.join(compiler_flags)}")
    is_raw = args.input.suffix.lower() in YAML_EXTENSIONS
    try:
        if (not (args.inspect or args.template) and args.re_file is not None
                and args.re_file.name.endswith(_SOURCE_SUFFIXES)):
            # With multiple sources argparse fills the optional export slot first.
            args.sources.insert(0, args.re_file)
            args.re_file = None
        if args.inspect or args.template:
            if args.inspect and (
                args.output or args.receipt or args.patchstream or args.yolopatchstream or args.hook_entry
                or args.backend or args.codezipless
            ):
                raise ValueError("--inspect is read-only. Omit output, hook entry and compaction options")
            if args.receipt or args.patchstream or args.yolopatchstream or args.hook_entry:
                raise ValueError("--template only writes a C header. Omit receipt, patch stream and hook entry options")
            if is_raw and args.re_file is not None and not _is_export(args.re_file, raw=True):
                args.symbols.insert(0, str(args.re_file))
                args.re_file = None
            if args.inspect:
                if not is_raw and (args.re_file is None or not _is_export(args.re_file, raw=False)):
                    raise ValueError(
                        "--inspect requires analysis metadata for ELF and PE inputs. "
                        "Supply a .gbf snapshot, PROGRAM@PROJECT.gpr or Ghidra XML before the first symbol.\n"
                        f"  {_INSPECT_USAGE}\n"
                        "  recr --inspect ./program program.gbf main\n"
                        + _EXPORT_HELP
                    )
                if not args.symbols or any(symbol.endswith(_SOURCE_SUFFIXES) for symbol in args.symbols):
                    raise ValueError("--inspect requires one or more symbol names, globs or addresses. Omit hook source")
            else:
                args.sources = []
                while args.symbols and args.symbols[0].endswith(_SOURCE_SUFFIXES):
                    args.sources.append(Path(args.symbols.pop(0)))
        if args.codezipless and args.backend:
            raise ValueError(f"--codezipless cannot be combined with --{args.backend}")
        if args.codezipless and not is_raw:
            raise ValueError("--codezipless requires a raw-image YAML manifest with a 'freed' list")
        building = not (args.inspect or args.template or args.plan or args.requirements)
        if building:
            for path in (args.patchstream, args.yolopatchstream):
                if path is not None:
                    _check_writable_output(path)
            if args.receipt is not None:
                _check_writable_output(args.receipt, replace=False)
        manifest = None
        if not args.inspect and args.output is None:
            if is_raw:
                manifest = RawManifest.load(args.input)
            binary = manifest.binary if manifest else args.input
            suffix = ".h" if args.template else ".recr"
            args.output = binary.with_name(binary.name + suffix)
        if building:
            _check_writable_output(args.output)
        if args.cold_cache and os.environ.get("_RECR_COLD_CACHE") != "1":
            with cache.cold_environment() as env:
                return subprocess.run([sys.executable, str(Path(__file__).resolve()), *original_argv], env=env).returncode
        if args.cold_cache:
            cache.PERSISTENT = False
        raw = None
        args.saved = None
        project = None
        if args.re_file is not None and args.re_file.suffix.lower() != ".xml":
            if args.re_file.suffix.lower() == ".gbf":
                # A database supplied directly may still live inside a project.
                project = next((
                    project_directory(str(p.parent))
                    for p in chain(args.re_file.absolute().parents, args.re_file.resolve().parents)
                    if p.name == "idata" and p.parent.suffix == ".rep"
                ), None)
            else:
                selector = str(args.re_file)
                if "@" not in selector:
                    raise ValueError(f"expected PROGRAM@PROJECT.gpr, a .gbf snapshot or Ghidra XML. Received {selector}")
                args.re_file = locate_database(selector)
                project = project_directory(selector.partition("@")[2])
            args.saved = read_program(args.re_file)
        if is_raw:
            try:
                raw = read_raw_input(
                    manifest or args.input, args.re_file, warn=diagnostics.warn,
                    codezipless=args.codezipless and not args.requirements, saved=args.saved,
                )
            except (OSError, ValueError) as exc:
                raise ValueError(f"cannot use raw manifest {args.input}. {exc}") from exc
            args.re_file = args.re_file or args.input
            args.binary = raw.binary.path
        else:
            if args.re_file is None:
                raise ValueError(
                    "an ELF or PE input requires a .gbf snapshot, PROGRAM@PROJECT.gpr or a typed Ghidra XML export. "
                    + _EXPORT_HELP
                )
            args.binary = args.input
            if args.saved:
                args.saved.check_binary(args.binary)
        if args.inspect:
            with redirect_stdout(sys.stderr):
                report = _inspect(args, raw, diagnostics)
            print(report.render(args.json))
            return 0
        inputs = {path.resolve() for path in (args.input, args.binary, args.re_file)}
        inputs.update(path.resolve() for path in args.sources)
        output = args.output.resolve()
        receipt = args.receipt.resolve() if args.receipt is not None else None
        if output in inputs:
            raise ValueError(f"recr output must use a separate path from the inputs. {args.output} resolves to an input file")
        # Receipt writes follow hard links in place, unlike the staged outputs.
        if receipt in inputs | {output} or (
            receipt is not None and receipt.exists()
            and any(path.is_file() and receipt.samefile(path) for path in inputs)
        ):
            raise ValueError(f"recr receipt must use a separate path from input and output files. {args.receipt} aliases one of them")
        destinations = inputs | {output, receipt}
        for patch_file in (args.patchstream, args.yolopatchstream):
            if patch_file is None:
                continue
            resolved = patch_file.resolve()
            if resolved in destinations:
                raise ValueError(
                    "recr patch stream must use a separate path from the inputs, output, receipt, and other patch stream. "
                    f"{patch_file} aliases one of them"
                )
            destinations.add(resolved)
        if project is not None:
            for path in (args.output, args.receipt, args.patchstream, args.yolopatchstream):
                if path:
                    _check_project_output(project, path)
        # Hook reference checks also scan the image outside compaction.
        with (
            gpu.use_backend(args.backend or "cuda", required=args.backend is not None),
            TemporaryDirectory(prefix="recr-") as directory,
        ):
            if args.plan or args.requirements:
                plan = BuildPlan()
                try:
                    with redirect_stdout(sys.stderr):
                        _build(args, compiler_flags, Path(directory), raw, diagnostics, plan)
                finally:
                    print(plan.render(requirements_only=args.requirements))
            else:
                _build(args, compiler_flags, Path(directory), raw, diagnostics, None)
    except CompilerError as exc:
        diagnostics.error(exc.summary)
        with redirect_stdout(sys.stderr if args.plan or args.requirements else sys.stdout):
            exc.report_output()
        return 1
    except (ValueError, OSError, ParseError, ELFError, ET.ParseError, WarningError, gpu.BackendError) as exc:
        diagnostics.error(str(exc))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
