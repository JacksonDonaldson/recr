"""Read program symbols, memory addresses and function bodies from a saved Ghidra database."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from enum import IntEnum
from hashlib import sha256
from pathlib import Path

from ir import Address, Function, Reference
from parsers.base import ParseError, ParseResult, SplitFunction
from parsers.gbf import Database
from parsers.ghidra_xml import is_switch_case, processor_isa


# Ghidra RefType values. These names are diagnostic only.
_REF_NAMES = {
    0: "fallthrough", 1: "unconditional jump", 2: "conditional jump", 3: "unconditional call",
    4: "conditional call", 5: "terminator", 6: "computed jump", 7: "conditional terminator",
    8: "computed call", 9: "indirection", 10: "call terminator", 11: "jump terminator",
    12: "conditional computed jump", 13: "conditional computed call", 14: "conditional call terminator",
    15: "computed call terminator", 100: "data reference", 101: "read", 102: "write", 103: "read/write",
    104: "indirect read", 105: "indirect write", 106: "indirect read/write", 107: "parameter",
}
_INCOMPLETE = (None, "incomplete Ghidra reference")


def _ref_name(kind: int | None) -> str:
    if kind is None:
        return "Ghidra reference"
    return _REF_NAMES.get(kind, f"Ghidra reference type {kind}")


class _Incoming(IntEnum):
    """The most restrictive incoming edge determines how a target can be used."""

    DIRECT = 0
    COMPUTED = 1
    PROTECTED = 2


@dataclass
class SavedProgram:
    database: Database
    parsed: ParseResult
    symbols: dict
    functions: dict
    signatures: dict[tuple[str, int], int]
    externals: dict[str, list[int]]
    labels: list[tuple[str, int, int | None]]
    references: set[int]
    local_jumps: set[int]
    digest: str
    reference_sources: dict[int, set[int | None]] = field(default_factory=dict)
    thunk_targets: dict[int, int] = field(default_factory=dict)
    language: str = ""
    # Direct jumps in initially contiguous bodies are already in local_jumps.
    # Keep other candidates until verified joins and the intended use are known.
    pending_jumps: dict[int, _Incoming] = field(default_factory=dict)
    reference_details: dict[int, list[tuple[int | None, str]]] = field(default_factory=dict)
    thunk_edges: dict[int, int] = field(default_factory=dict)

    def check_binary(self, binary: Path) -> None:
        if sha256(binary.read_bytes()).hexdigest() != self.digest:
            raise ParseError(f"Ghidra saved program SHA-256 does not match {binary}. Select the original input build")

    def local_jumps_for(self, functions: list[Function], bias: int, *, replacement: bool = False) -> set[int]:
        """Resolve jumps in saved coordinates using the final contiguous bodies."""
        local = self.local_jumps.copy()
        # Joining verified padding appends functions out of address order.
        ordered = sorted(functions, key=lambda f: f.start_address)
        starts = [f.start_address + bias for f in ordered]
        for target, kind in self.pending_jumps.items():
            # Switch destinations must remain protected when the original code survives.
            if kind == _Incoming.COMPUTED and not replacement:
                continue
            index = bisect_right(starts, target) - 1
            if index < 0:
                continue
            start = starts[index]
            function = ordered[index]
            end = start + function.length
            # A recorded jump from verified NOP padding contradicts the decode.
            if target < end and all(
                source is not None and start <= source < end
                and not any(lo <= source - bias < hi for lo, hi in function.alignment_gaps)
                for source in self.reference_sources[target]
            ):
                local.add(target)
        return local

    def seed_references(self, functions: list[Function], bias: int) -> frozenset[int]:
        """Seed the uplifter's incoming edges and protect interior destinations from outlining."""
        targets = sorted(self.references - self.local_jumps_for(functions, bias))
        interiors = set()
        for function in functions:
            start = function.start_address + bias
            lo = bisect_left(targets, start)
            hi = bisect_left(targets, start + function.length, lo)
            if lo == hi:
                continue
            known = set(function.incoming_references)
            for destination in targets[lo:hi]:
                if destination != start:
                    interiors.add(function.start_address)
                to = Address.absolute(destination - bias)
                for source in self.reference_sources.get(destination) or (None,):
                    origin = Address.unknown_nonlocal() if source is None else Address.absolute(source - bias)
                    ref = Reference(origin, to)
                    if ref not in known:
                        function.incoming_references.append(ref)
                        known.add(ref)
        return frozenset(interiors)


class _Addresses:
    def __init__(self, db: Database, base: int, bits: int):
        self.spaces = db.rows("ADDRESS MAP", (1,))
        self.overlays = {
            row["Overlay Space Name"]: row["Base Space Name"]
            for row in db.rows("Overlay Spaces", (0, 1)).values()
        } if db.has_table("Overlay Spaces") else {}
        self.mask = (1 << bits) - 1
        self.base = base

    def overlay(self, key: int) -> str | None:
        if key >> 60 in (1, 2):
            space = self.spaces[(key >> 32) & 0xfffffff]
            if not space["Deleted"] and space["Space Name"] in self.overlays:
                return space["Space Name"]
        return None

    def decode(self, key: int, *, include_overlays: bool = False) -> int | None:
        # AddressMapDB packs a kind, a segment index and a low 32-bit offset.
        kind = key >> 60
        if kind in (3, 4, 5, 6, 7, -1):
            return None
        if kind not in (1, 2):
            raise ParseError(f"unsupported Ghidra database address key {key:#x}")
        space = self.spaces[(key >> 32) & 0xfffffff]
        if space["Deleted"]:
            return None
        offset = (space["Segment"] << 32) + (key & 0xffffffff)
        # AddressMapDB adds the image base only in the default address space,
        # even when the overlay uses a relocatable (kind 2) key.
        if space["Space Name"] in self.overlays:
            return offset & self.mask if include_overlays else None
        if space["Space Name"].lower() != "ram":
            return None
        return (offset + (self.base if kind == 2 else 0)) & self.mask


def _qualified_name(symbols: dict, key: int) -> str:
    parts = []
    seen = set()
    while key:
        if key in seen:
            raise ParseError("circular Ghidra symbol namespace")
        seen.add(key)
        record = symbols[key]
        if record["Name"]:
            parts.append(record["Name"])
        key = record["Namespace"]
    return "::".join(reversed(parts))


def _incoming(
    db: Database, key: int, record: dict, addresses: _Addresses,
) -> tuple[list[tuple[int | None, str]], _Incoming]:
    """Read all sources, retaining jump eligibility only for complete inline lists."""
    data = record.get("Ref Data")
    count = record.get("Number of Refs", 0)
    if data is None:
        table = f"BigRefList_{key:x}"
        if not db.has_table(table):
            return [_INCOMPLETE], _Incoming.PROTECTED
        rows = db.rows(table, (1,))
        sources = [(addresses.decode(row["Address"]), _ref_name(row.get("Type"))) for row in rows.values()]
        if not rows or len(rows) != count:
            sources.append(_INCOMPLETE)
        # Keep out-of-line lists protected even when the sources are local.
        return sources, _Incoming.PROTECTED

    sources = []
    incoming = _Incoming.DIRECT
    offset = 0
    for _ in range(count):
        if offset + 11 > len(data):
            return [*sources, _INCOMPLETE], _Incoming.PROTECTED
        source = int.from_bytes(data[offset:offset + 8], "big", signed=True)
        flags, kind = data[offset + 8:offset + 10]
        sources.append((addresses.decode(source), _ref_name(kind)))
        # Ghidra's switch analyzer records primary and secondary computed
        # jumps (including conditional ones) with ANALYSIS provenance.
        if kind in (6, 12) and flags in (0x02, 0x20, 0x22):
            incoming = max(incoming, _Incoming.COMPUTED)
        elif flags != 2 or kind not in (1, 2):
            incoming = _Incoming.PROTECTED
        # RefListV0 appends a symbol ID, then one offset or shift value.
        offset += 11
        if flags & 0x08:
            offset += 8
        if flags & 0x14:
            offset += 8
    if not sources or offset != len(data):
        return [*sources, _INCOMPLETE], _Incoming.PROTECTED
    return sources, incoming


def _references(
    db: Database, addresses: _Addresses,
) -> tuple[dict[int, list[tuple[int | None, str]]], dict[int, _Incoming]]:
    incoming = defaultdict(list)
    kinds: dict[int, _Incoming] = {}
    for key, record in db.rows("TO REFS", (1,)).items():
        target = addresses.decode(key)
        if target is None:
            continue
        sources, kind = _incoming(db, key, record, addresses)
        incoming[target].extend(sources)
        # Absolute and image-relative records can name the same destination.
        kinds[target] = max(kinds.get(target, _Incoming.DIRECT), kind)
    return dict(incoming), {t: k for t, k in kinds.items() if k != _Incoming.PROTECTED}


def _data_types(db: Database, addresses: _Addresses) -> dict[int, int | None]:
    # Labels and data can encode the same RAM address with different keys.
    types: dict[int, int | None] = {}
    for key, record in db.rows("Data", (0,)).items():
        address = addresses.decode(key)
        type_id = record.get("Data Type ID")
        if address is None or type_id is None:
            continue
        if types.setdefault(address, type_id) != type_id:
            types[address] = None
    return types


def _arm_ranges(db: Database, addresses: _Addresses) -> tuple[tuple[int, int, str], ...]:
    table = "Range Map - Register_contextreg"
    if not db.has_table(table):
        return ()
    ranges = []
    for key, row in db.rows(table, (0,)).items():
        start, end = addresses.decode(key), addresses.decode(row["To"])
        if start is None and end is None:
            continue
        value = row["Value"]
        # RegisterValue stores a big-endian mask followed by its value.
        # ARM:LE:32:v7 defines TMode at context bit zero (the high bit).
        if start is None or end is None or start > end or not isinstance(value, bytes) or len(value) != 16:
            raise ParseError("invalid saved ARM context register range")
        if value[0] & 0x80:
            ranges.append((start, end + 1, "$t" if value[8] & 0x80 else "$a"))
    return tuple(ranges)


def _program(db: Database) -> SavedProgram:
    info = db.rows("Program", (0,))
    language = info["Language ID"]["Value"]
    isa = processor_isa({"LANGUAGE_PROVIDER": language})
    base = int(info["Image Offset"]["Value"], 16)
    parsed = ParseResult(isa, image_base=base)
    addresses = _Addresses(db, base, int(language.split(":")[2]))
    if isa == "armv7a":
        parsed.arm_ranges = _arm_ranges(db, addresses)
    properties = db.rows("Property Table", (0,))
    digest = properties.get("Program Information.Executable SHA256", {}).get("Value")
    if not digest:
        raise ParseError("Ghidra program has no executable SHA-256. Verify the build and use a Ghidra XML export")
    artificial = []
    for block in db.rows("Memory Blocks", (3,)).values():
        if (bank := addresses.overlay(block["Start Address"])) is not None:
            if addresses.overlays[bank].lower() == "ram":
                start = addresses.decode(block["Start Address"], include_overlays=True)
                if start is None or block["Length"] <= 0:
                    raise ParseError(f"invalid Ghidra overlay {bank!r} memory range")
                parsed.overlay_ranges.append((start, start + block["Length"], bank))
            continue
        start = addresses.decode(block["Start Address"])
        # 11.1 renamed Permissions to Flags and added ARTIFICIAL without
        # changing the table version. Even after a project upgrade, a
        # block from 11.0 can retain Permissions and identify EXTERNAL by name.
        legacy = "Permissions" in block
        flags = block["Permissions"] if legacy else block["Flags"]
        if start is not None and (flags & 0x10 or (legacy and block["Name"] == "EXTERNAL")):
            artificial.append((start, start + block["Length"]))

    bodies = defaultdict(list)
    overlay_bodies = {}
    for key, record in db.rows("Range Map - SCOPE ADDRESSES", (0,)).items():
        start = addresses.decode(key, include_overlays=True)
        end = addresses.decode(record["To"], include_overlays=True)
        if start is None and end is None:
            continue
        if start is None or end is None or end < start:
            raise ParseError("invalid Ghidra function body range")
        bank = addresses.overlay(key) or addresses.overlay(record["To"])
        if bank is not None:
            overlay_bodies[record["Value"]] = bank
            if addresses.overlays[bank].lower() != "ram":
                continue
            parsed.overlay_ranges.append((start, end + 1, bank))
        bodies[record["Value"]].append((start, end + 1))

    # GBF resolves the different sparse column positions by name.
    symbols = db.rows("Symbols", (3, 4, 5))
    functions = db.rows("Function Data", (3,))
    if addresses.overlays:
        for key, symbol in symbols.items():
            if key not in functions or symbol["Symbol Type"] != 5:
                continue
            address = symbol["Address"]
            bank = addresses.overlay(address)
            if bank is not None and addresses.overlays[bank].lower() == "ram":
                entry = addresses.decode(address, include_overlays=True)
                parsed.overlay_ranges.append((entry, entry + 1, bank))
    thunks = db.rows("Thunk Functions", (0,))
    thunk_targets = {}
    thunk_edges = {}
    overlay_thunk_refs = set()
    signatures = {}
    externals = defaultdict(list)
    entries = set()
    noreturn = set()
    for key in functions:
        symbol = symbols[key]
        if symbol["Symbol Type"] != 5:
            raise ParseError(f"invalid Ghidra function symbol {key}")
        if symbol["Address"] >> 60 == 5:
            externals[symbol["Name"]].append(key)
            continue
        entry = addresses.decode(symbol["Address"], include_overlays=True)
        if entry is None:
            raise ParseError(f"unsupported Ghidra address space for function {key}")
        entry_bank = addresses.overlay(symbol["Address"])
        if entry_bank is None and any(lo <= entry < hi for lo, hi in artificial):
            continue
        ranges = tuple(sorted(bodies[key]))
        name = _qualified_name(symbols, key) if symbol["Name"] else f"FUN_{entry:08x}"
        ram_entry = entry_bank is None or addresses.overlays[entry_bank].lower() == "ram"
        bank = entry_bank or overlay_bodies.get(key)
        target = key
        seen = set()
        while target in thunks:
            if target in seen:
                raise ParseError(f"circular Ghidra thunk chain at {entry:#x}")
            seen.add(target)
            target = thunks[target]["Linked Function ID"]
            if target not in functions:
                raise ParseError(f"missing Ghidra thunk target {target} at {entry:#x}")
            address = symbols[target]["Address"]
            target_bank = addresses.overlay(address)
            if target_bank is not None and addresses.overlays[target_bank].lower() != "ram":
                bank = bank or target_bank
            elif len(seen) == 1:
                direct = addresses.decode(address, include_overlays=True)
                if direct is not None:
                    if entry_bank is None:
                        thunk_edges[entry] = direct
                    else:
                        overlay_thunk_refs.add(direct)
        if not symbol["Name"] and symbols[target]["Address"] >> 60 == 5:
            name = "<EXTERNAL>::" + symbols[target]["Name"]
        if is_switch_case(name) and ram_entry:
            if not any(start <= entry < end for start, end in ranges):
                raise ParseError(f"Ghidra function {name!r} has no body at its entry {entry:#x}")
            parsed.switch_case_ranges.extend(ranges)
            continue
        if parsed.skip_overlay(name, entry, ranges, bank, ram_entry=ram_entry):
            continue
        # An external symbol supplies a prototype but has no patchable
        # address. Keep such calls on their local import stub.
        if target != key and symbols[target]["Address"] >> 60 != 5:
            destination = addresses.decode(symbols[target]["Address"], include_overlays=True)
            if destination is None:
                raise ParseError(f"unsupported Ghidra thunk target address space at {entry:#x}")
            thunk_targets[entry] = destination
        if not ranges:
            raise ParseError(f"Ghidra function {name!r} has no body at its entry {entry:#x}")
        if entry in entries:
            raise ParseError(f"duplicate Ghidra function entry {entry:#x}")
        function = parsed.ghidra_function(name, entry, ranges)
        if function is None:
            continue
        entries.add(entry)
        # FunctionDB delegates hasNoReturn() to the terminal thunk target.
        if functions[target].get("Flags", 0) & 0x04:
            noreturn.add(entry)
        signatures[name, entry] = target
        if len(ranges) == 1:
            parsed.functions.append(function)
        else:
            split = SplitFunction(function, ranges)
            parsed.split_functions.append(split)
            parsed.warnings.append(split.warning)

    parsed.noreturn_entries = frozenset(noreturn)
    parsed.functions.sort(key=lambda f: f.start_address)
    parsed.split_functions.sort(key=lambda s: s.function.start_address)
    data_types = _data_types(db, addresses)
    labels = []
    for record in symbols.values():
        if record["Symbol Type"] != 0 or not record["Name"]:
            continue
        address = addresses.decode(record["Address"])
        if address is not None:
            labels.append((record["Name"], address, data_types.get(address)))
    details, jumps = _references(db, addresses)
    # The binary scan may miss an indirect jump to an intermediate thunk.
    # Preserve each local hop, including chains ending at an external symbol.
    for entry, direct in thunk_edges.items():
        details.setdefault(direct, []).append((entry, "thunk"))
        jumps.pop(direct, None)
    for direct in overlay_thunk_refs:
        details.setdefault(direct, []).append((None, "thunk"))
        jumps.pop(direct, None)
    sources = {target: {source for source, _ in refs} for target, refs in details.items()}
    references = set(sources)
    if isa in ("cortex_m3", "armv7a"):
        parsed.generic_arm_language = True
        entries.update(parsed.rejected_ghidra_entries)
        entries.update(address for _, address, _ in labels)
        parsed.thumb_entry_points = frozenset(address & ~1 for address in entries | references)
    saved = SavedProgram(
        db, parsed, symbols, functions, signatures, externals, labels, references, set(), digest.lower(),
        reference_sources=sources, reference_details=details, thunk_targets=thunk_targets, thunk_edges=thunk_edges,
        language=language, pending_jumps=jumps,
    )
    saved.local_jumps = saved.local_jumps_for(parsed.functions, 0)
    for target in saved.local_jumps:
        del jumps[target]
    return saved


def read_program(path: Path) -> SavedProgram:
    try:
        return _program(Database(path))
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
        raise ParseError(f"invalid Ghidra database record in {path}. {exc}") from exc
