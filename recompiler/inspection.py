"""Report exported symbols, hook checks and interior instruction boundaries for recr --inspect."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from fnmatch import fnmatchcase
import json
import re

from ir import Function
from parsers.base import SplitFunction
from recompiler.exports import Exports
from uplifter import Uplifter


GLOB_LIMIT = 50


@dataclass
class Rejection:
    reason: str
    diagnostic: str

    def brief(self) -> str:
        if self.reason == "ambiguous-name":
            return "ambiguous name"
        if self.reason == "ghidra-noncontiguous-function":
            return "split function"
        return self.diagnostic.partition(". Use @@")[0].partition(". The entry window cannot")[0]


@dataclass
class Entry:
    query: str
    name: str
    address: int | None
    ghidra_address: int | None
    kind: str
    declaration: str | None = None
    import_error: str | None = None
    target: int | None = None
    ranges: tuple[tuple[int, int], ...] = ()
    prototype: str | None = None
    hook_declaration: str | None = None
    hook: str | None = None
    hook_entry: str | None = None
    window: tuple[int, int] | None = None
    normal_error: Rejection | None = None
    forced_error: Rejection | None = None
    owner: str | None = None
    offset: int | None = None
    instruction_boundary: bool | None = None
    boundary_error: str | None = None

    def summary(self) -> str:
        if self.kind == "absent":
            return "No matching export"
        parts = []
        if self.kind == "interior":
            if self.instruction_boundary is None:
                parts.append(f"instruction boundary unknown ({self.boundary_error})")
            else:
                parts.append("instruction boundary" if self.instruction_boundary else "not an instruction boundary")
        if self.target is not None and self.target != self.address:
            parts.append(f"target {self.target:#x}")
        if self.ranges:
            parts.append(" ".join(f"[{lo:#x},{hi:#x})" for lo, hi in self.ranges))
        if self.prototype == "missing" and self.hook:
            parts.append("missing prototype, verify source ABI")
        if self.hook_entry and self.hook:
            parts.append(f"--hook-entry {self.hook_entry}")
        if self.normal_error:
            parts.append(self.normal_error.brief())
        if self.forced_error and self.forced_error != self.normal_error:
            parts.append(f"@@ rejected ({self.forced_error.brief()})")
        if self.kind == "symbol" and self.import_error:
            parts.append(self.import_error)
        declaration = self.hook_declaration or self.declaration
        if declaration:
            parts.append(declaration.splitlines()[-1])
        return "  ".join(parts)


@dataclass
class Inspection:
    binary: str
    metadata: str
    entries: list[Entry] = field(default_factory=list)
    omitted: dict[str, int] = field(default_factory=dict)

    def render(self, structured: bool) -> str:
        if structured:
            return json.dumps(asdict(self), indent=2)
        rows = [("Name", "Address", "Ghidra", "Kind", "Hook", "Finding")]
        for entry in self.entries:
            rows.append((
                f"{entry.owner}{entry.offset:+#x}" if entry.kind == "interior" else entry.name or entry.query,
                "-" if entry.address is None else hex(entry.address),
                "-" if entry.ghidra_address is None else hex(entry.ghidra_address),
                entry.kind, entry.hook or "-", entry.summary(),
            ))
        widths = [max(map(len, column)) for column in zip(*rows)]
        widths[-1] = 0
        lines = [f"{self.binary}  {self.metadata}"]
        lines.extend("  ".join(s.ljust(w) for s, w in zip(row, widths)).rstrip() for row in rows)
        lines.extend(f"{query!r} omitted {count} matches. Narrow the glob." for query, count in self.omitted.items())
        if any(entry.kind == "interior" for entry in self.entries):
            lines.append("Interior addresses do not select C hooks. Use --plan to check direct patches on ELF or raw images.")
        if any(entry.hook for entry in self.entries):
            lines.append("Entry checks only. Review @@ overrides and run --plan with your source to check placement.")
        return "\n".join(lines)


def select_entries(
    report: Inspection, exports: Exports, queries: list[str], *, bias: int | None, manifest_symbols: frozenset[str],
) -> list[tuple[Function, Entry]]:
    """Prefer exact exports and return unmatched interior addresses for decoding."""
    interiors = []
    unique_queries = dict.fromkeys(queries)
    numeric = {
        query: int(query, 16 if query.lower().startswith("0x") else 10)
        for query in unique_queries if re.fullmatch(r"0[xX][0-9a-fA-F]+|[0-9]+", query)
    }
    # Keep aliases only for requested addresses, including names resolved via __imp_.
    by_address: dict[int, list[str]] = {address: [] for address in numeric.values()}
    names = exports.addresses.keys() | exports.functions.keys() | exports.declarations.keys() | exports.overlay_errors.keys()
    addresses = {}
    for name in names:
        values = exports.addresses.get(name)
        if name in exports.overlay_errors:
            values = (values or set()) | exports.overlay_errors[name].keys()
        if not values and name in exports.declarations:
            values = exports.addresses.get(f"__imp_{name}")
        addresses[name] = values or {None}
        if by_address and values:
            for address in values:
                if address in by_address:
                    by_address[address].append(name)
    for query in unique_queries:
        if query in numeric:
            address = numeric[query]
            matches = sorted((name, address) for name in by_address[address])
            if not matches:
                owners = [f for f in exports.functions_at(address) if f.start_address != address]
                for owner in owners:
                    row = Entry(
                        query, "", address, address + bias if bias is not None else None, "interior",
                        owner=owner.name, offset=address - owner.start_address,
                    )
                    if len(owners) > 1:
                        row.boundary_error = "overlapping function bodies"
                    report.entries.append(row)
                    interiors.append((owner, row))
                if owners:
                    continue
        elif any(c in query for c in "*?["):
            matches = sorted(
                (name, address) for name in names if fnmatchcase(name, query) for address in addresses[name]
            )
            if len(matches) > GLOB_LIMIT:
                report.omitted[query] = len(matches) - GLOB_LIMIT
                matches = matches[:GLOB_LIMIT]
        else:
            matches = sorted((query, address) for address in addresses.get(query, ()))
        if not matches:
            report.entries.append(Entry(query, "", None, None, "absent"))
        for name, address in matches:
            ghidra = address + bias if address is not None and bias is not None else None
            kind = "symbol"
            function = any(f.start_address == address for f in exports.functions.get(name, ()))
            if (name, address) in exports.plt_hooks:
                kind = "PLT"
            elif function or address in exports.overlay_errors.get(name, {}):
                kind = "function"
            entry = Entry(query, name, address, ghidra, kind, exports.declarations.get(name))
            if entry.declaration is None:
                entry.import_error = exports.declaration_error(
                    name, manifest=bias is None or name in manifest_symbols,
                )
            if kind == "PLT" and not function and address not in exports.overlay_errors.get(name, {}):
                entry.normal_error = Rejection("unmatched-name", "No exported hook entry for this PLT stub")
            report.entries.append(entry)
    return interiors


def _instruction_starts(
    owner: Function, ranges: tuple[tuple[int, int], ...], split: SplitFunction | None,
    exports: Exports, lifter: Uplifter,
) -> set[int]:
    if any(hi > lo for (_, hi), (lo, _) in zip(ranges, ranges[1:])):
        raise ValueError("overlapping body ranges")
    for lo, hi in ranges:
        if not any(s.flags & 1 and s.start <= lo < hi <= s.start + s.size for s in exports.segments):
            raise ValueError("body outside file-backed executable memory")
    function = replace(owner)
    # A final fallthrough can rule out a patch without obscuring decoded boundaries.
    lifter.uplift_function(function, body_ranges=ranges if split else ())
    return {insn.address for block in function.basic_blocks for insn in block.instructions}


def inspect_interiors(
    interiors: list[tuple[Function, Entry]], exports: Exports, splits: dict[int, SplitFunction],
    lifters: dict[str, Uplifter],
) -> None:
    """Decode each owner once from its declared entry, never from the requested byte."""
    decoded: dict[int, set[int] | str] = {}
    for owner, row in interiors:
        key = id(owner)
        split = splits.get(key)
        start = owner.start_address
        row.ranges = split.hook_ranges if split else ((start, start + owner.length),)
        if row.boundary_error:
            continue
        if key not in decoded:
            lifter = lifters[owner.arm_state or exports.target.isa]
            try:
                decoded[key] = _instruction_starts(owner, row.ranges, split, exports, lifter)
            except (ValueError, NotImplementedError) as exc:
                decoded[key] = str(exc) or "instruction decoding is unsupported"
        starts = decoded[key]
        if isinstance(starts, str):
            row.boundary_error = starts
        else:
            row.instruction_boundary = row.address in starts
