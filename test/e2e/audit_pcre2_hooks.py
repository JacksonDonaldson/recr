"""Measure recr hook eligibility on Ghidra exports of pcre2test with committed prototypes."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from xml.etree.ElementTree import Element

from run_e2e import PCRE2_COMMIT, Target, _ghidra_export, _git_head, _layout, _sha256, _write_json
from run_recr_pcre2 import PE_ARCHES, _build, _pcre2test, _source

from test import mips_toolchain
from binary.binary import Binary
from binary.elf import ELF
from binary.pe import PE
from binary.permissions import PermissionRange
from diagnostics import Diagnostics, Warning
from ir import Function
from parsers.alignment import join_alignment_gaps
from parsers.ghidra_xml import _parse_hex, parse_with_program
from recr import (
    Hook, HookError, _hook, _hook_declaration, _hook_reference_errors, _select_hook_function,
    _hook_reference_targets, _split_hook_error, _trampoline,
)
from recompiler.exports import IDENTIFIER, Exports, read_exports
from recompiler.growth import Growth
from recompiler.placement import Space
from uplifter import Uplifter


# The audit uses a single decoder selected from the Ghidra processor.
ARCHES = ("x86_64", "x86", "riscv32", "riscv64", "cortex_m3", "aarch64", *mips_toolchain.TARGETS, *PE_ARCHES)
PROCESSORS = {"cortex_m3": "ARM:LE:32:Cortex", "riscv32": "RISCV:LE:32:default"}


@dataclass
class Entry:
    name: str
    address: int | None = None
    normal: HookError | None = None
    forced: HookError | None = None
    export_address: str | None = None
    hook_entry: str | None = None


def _select(function: Function, exports: Exports, diagnostics: Diagnostics, *, at: int | None = None) -> str:
    name = function.name.rpartition("::")[2]
    if not IDENTIFIER.fullmatch(name):
        raise HookError("invalid-hook-name", f"{function.name!r} has no final name usable in a .re.c hook")
    selected, _ = _select_hook_function(name, exports, diagnostics, at=at)
    if selected is not function:
        raise HookError(
            "ignored-thunk", f"{name!r} resolves to {selected.start_address:#x} instead of {function.start_address:#x}",
        )
    _hook_declaration(name, function, exports, diagnostics, manifest=False)
    return name


def _placement_error(
    hook: Hook, uplifter: Uplifter, exports: Exports, ranges: list[tuple[Function, list[PermissionRange]]],
    *, continuation: int | None,
) -> HookError | None:
    protected = {function.start_address for function in exports.functions[hook.name]}
    possible = Space(
        region for function, regions in ranges
        if function.start_address not in protected
        and not any(function.start_address < hi and lo < function.start_address + function.length
                    for lo, hi in hook.preserved_ranges)
        and not (
            continuation is not None
            and function.start_address <= continuation < function.start_address + function.length
        )
        for region in regions
    )
    possible.growth = Growth(uplifter.binary)
    try:
        _trampoline(hook, possible, uplifter.isa, exports.target)
    except HookError as exc:
        return exc
    return None


def _audit(binary: Path, xml: Path) -> list[Entry]:
    skipped: dict[Element, Warning] = {}
    parsed, program = parse_with_program(str(xml), skipped_functions=skipped)
    image = Binary(binary)
    if not isinstance(image, (ELF, PE)):
        raise ValueError(f"expected ELF or PE input at {binary}")
    if isinstance(image, PE):
        image.require_rewritable()
    bias = image.export_bias(parsed.image_base)
    parsed = join_alignment_gaps(image.normalize_export(parsed), image)
    exports = read_exports(
        binary, xml, parsed.functions, bias=bias, pe=image if isinstance(image, PE) else None,
        split_functions=parsed.split_functions, rejected_entries=parsed.rejected_ghidra_entries,
    )
    exports.reject_overlays(parsed, bias)
    target = exports.target
    if parsed.isa != target.isa:
        raise ValueError(f"{xml} describes {parsed.isa}, but {binary} uses {target.isa}")

    entries = []
    split_addresses = {}
    for node, (message, reason) in skipped.items():
        if reason == "ghidra-noncontiguous-function":
            address = node.attrib["ENTRY_POINT"]
            split_addresses[_parse_hex(address) - bias, node.get("NAME", "")] = address
            continue
        error = HookError(reason, message)
        entries.append(Entry(
            node.get("NAME") or "<unnamed>", normal=error, forced=error, export_address=node.get("ENTRY_POINT"),
        ))
    total = len(program.findall("FUNCTIONS/FUNCTION"))
    if not total or len(entries) + len(parsed.functions) + len(parsed.split_functions) != total:
        raise ValueError(f"unexpected Ghidra function record count in {xml}")

    diagnostics = Diagnostics("pcre2-hook-audit")
    uplifter = Uplifter(target.isa, image, noreturn_entries=parsed.noreturn_entries)
    selected: dict[str, Function] = {}
    hooks: dict[str, Hook] = {}
    candidates: dict[str, Entry] = {}
    split_functions = {id(split.function): split for split in parsed.split_functions}
    for function in (*parsed.functions, *(split.function for split in parsed.split_functions)):
        entry = Entry(function.name, function.start_address)
        split = split_functions.get(id(function))
        if split is not None:
            entry.normal = _split_hook_error(function.name.rpartition("::")[2], split)
            entry.export_address = split_addresses.get((function.start_address, function.name))
        entries.append(entry)
        try:
            name = _select(function, exports, diagnostics)
        except HookError as exc:
            entry.normal = entry.normal or exc
            if exc.reason not in ("ambiguous-name", "ignored-thunk"):
                entry.forced = exc
                continue
            try:
                name = _select(function, exports, diagnostics, at=function.start_address)
            except HookError as selected_error:
                entry.forced = selected_error
                continue
            entry.hook_entry = f"{name}={function.start_address:#x}"
        if entry.normal is None:
            try:
                hook = _hook(name, function, image, uplifter, exports, parsed.switch_case_ranges, force=False)
            except HookError as exc:
                entry.normal = exc
        if entry.normal is not None:
            try:
                hook = _hook(
                    name, function, image, uplifter, exports, parsed.switch_case_ranges,
                    force=True, body_ranges=split.hook_ranges if split is not None else (),
                )
            except HookError as forced_error:
                entry.forced = forced_error
                continue
        key = entry.hook_entry or name
        hooks[key] = hook
        selected[key] = function
        candidates[key] = entry

    # Scan each image once for all entry windows. Overlapping windows still
    # receive independent results because each represents a separate hook.
    interior = _hook_reference_targets([replace(hook, name=key) for key, hook in hooks.items()], target)
    forced_only = frozenset(name for name, entry in candidates.items() if entry.normal is not None)
    for name, error in _hook_reference_errors(
        image, uplifter.isa, target, interior, selected, forced_only, parsed, exports, audit=True,
    ):
        entry = candidates[name]
        if entry.normal is None:
            entry.normal = error
        if entry.forced is None and not error.forceable:
            entry.forced = error

    ranges = [
        (function, image.permissions_for([(function.start_address, function.start_address + function.length)]))
        for function in parsed.functions
    ]
    for name, entry in candidates.items():
        if entry.forced is not None:
            continue
        last = selected[name].basic_blocks[-1].instructions[-1]
        error = _placement_error(hooks[name], uplifter, exports, ranges, continuation=uplifter.isa.fallthrough_target(last))
        entry.forced = error
        if entry.normal is None:
            entry.normal = error
    return entries


def _error_record(error: HookError | None) -> dict[str, str] | None:
    return {"reason": error.reason, "diagnostic": str(error)} if error is not None else None


def _report(entries: list[Entry]) -> dict:
    def share(count: int) -> dict[str, int | float]:
        return {"count": count, "percent": round(100 * count / len(entries), 2)}

    report: dict = {"total": len(entries)}
    for mode in ("normal", "forced"):
        reasons = Counter(error.reason for entry in entries if (error := getattr(entry, mode)) is not None)
        report[mode] = {
            "hookable": share(len(entries) - sum(reasons.values())),
            "rejected": {reason: share(count) for reason, count in reasons.most_common()},
        }
    added = Counter(entry.normal.reason for entry in entries if entry.normal is not None and entry.forced is None)
    report["force_only"] = {
        **share(added.total()), "by_normal_reason": {reason: share(count) for reason, count in added.most_common()},
    }
    report["entries"] = [
        {"name": entry.name, "address": f"{entry.address:#x}" if entry.address is not None else None,
         "export_address": entry.export_address, "hook_entry": entry.hook_entry, "normal": _error_record(entry.normal),
         "forced": _error_record(entry.forced)}
        for entry in entries
    ]
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=ARCHES, action="append", help="audit this target (repeatable, defaults to all)")
    parser.add_argument("--reuse-builds", action="store_true", help="audit existing recr workload binaries without rebuilding")
    args = parser.parse_args()
    summary = {}
    for arch in dict.fromkeys(args.arch or ARCHES):
        if args.reuse_builds:
            layout = _layout(f"recr-pcre2/{arch}")
            binary = _pcre2test(layout, arch)
            if not binary.is_file() or _git_head(layout) != PCRE2_COMMIT:
                parser.error(f"no existing pinned {arch} binary at {binary}; run without --reuse-builds")
        else:
            layout = _source(arch)
            binary, _, _ = _build(layout, arch)
        xml = _ghidra_export(
            layout, Target(arch, None, "", None, None, True), binary.name,
            processor=PROCESSORS.get(arch), commit_prototypes=True,
        )
        print(f"Auditing {arch} using {xml}")
        entries = _audit(binary, xml)
        if any(entry.normal is None and entry.forced is not None for entry in entries):
            raise ValueError(f"{arch} rejected a normal hook in forced mode")
        report = _report(entries)
        report.update(
            binary_sha256=_sha256(binary), export_sha256=_sha256(xml),
            pcre2_commit=PCRE2_COMMIT, ghidra_prototypes="committed",
        )
        path = layout.results / "hook-audit.json"
        _write_json(path, report)
        summary[arch] = {key: value for key, value in report.items() if key != "entries"}
        print(f"{arch}: {report['total']} Ghidra function records")
        for label, key in (("@", "normal"), ("@@", "forced")):
            result = report[key]
            accepted = result["hookable"]
            print(f"  {label}: {accepted['count']} eligible ({accepted['percent']:.2f}%)")
            for reason, share in result["rejected"].items():
                print(f"    {reason}: {share['count']} ({share['percent']:.2f}%)")
        print(f"  Force only: {report['force_only']['count']}")
        print(f"  Report: {path}")
    summary_path = _layout("recr-pcre2").root / "hook-audit-summary.json"
    _write_json(summary_path, summary)
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
