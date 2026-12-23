"""Read program symbols, memory addresses and function bodies from a saved Ghidra database."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from ir import Function
from parsers.base import UNKNOWN_FILE_OFFSET, ParseError, ParseResult, SplitFunction
from parsers.gbf import Database
from parsers.ghidra_xml import is_switch_case, processor_isa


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

    def check_binary(self, binary: Path) -> None:
        if sha256(binary.read_bytes()).hexdigest() != self.digest:
            raise ParseError(f"Ghidra saved program SHA-256 does not match {binary}. Select the original input build")


class _Addresses:
    def __init__(self, db: Database, base: int, bits: int):
        self.spaces = db.rows("ADDRESS MAP", (1,))
        self.mask = (1 << bits) - 1
        self.base = base

    def decode(self, key: int) -> int | None:
        # AddressMapDB packs a kind, a segment index and a low 32-bit offset.
        kind = key >> 60
        if kind in (3, 4, 5, 6, 7, -1):
            return None
        if kind not in (1, 2):
            raise ParseError(f"unsupported Ghidra database address key {key:#x}")
        space = self.spaces[(key >> 32) & 0xfffffff]
        if space["Deleted"] or space["Space Name"].lower() != "ram":
            return None
        offset = (space["Segment"] << 32) + (key & 0xffffffff)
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


def _local_jumps(record: dict, addresses: _Addresses, function: Function) -> bool:
    # A plain RefListV0 record has an eight-byte source, flags, type and
    # operand index. Only default primary direct jumps have this exact form.
    # Keep extended, user-defined, out-of-line and mixed lists protected.
    data = record.get("Ref Data")
    if not data or len(data) != 11 * record["Number of Refs"]:
        return False
    for offset in range(0, len(data), 11):
        if data[offset + 8:offset + 10] not in (b"\x02\x01", b"\x02\x02"):
            return False
        source = addresses.decode(int.from_bytes(data[offset:offset + 8], "big", signed=True))
        if source is None or not function.start_address <= source < function.start_address + function.length:
            return False
    return True


def _references(db: Database, addresses: _Addresses, functions: list[Function]) -> tuple[set[int], set[int]]:
    targets, protected = set(), set()
    starts = [f.start_address for f in functions]
    for key, record in db.rows("TO REFS", (1,)).items():
        target = addresses.decode(key)
        if target is None:
            continue
        targets.add(target)
        index = bisect_right(starts, target) - 1
        if (index < 0 or target >= starts[index] + functions[index].length
                or not _local_jumps(record, addresses, functions[index])):
            protected.add(target)
    return targets, targets - protected


def _program(db: Database) -> SavedProgram:
    info = db.rows("Program", (0,))
    language = info["Language ID"]["Value"]
    isa = processor_isa({"LANGUAGE_PROVIDER": language})
    base = int(info["Image Offset"]["Value"], 16)
    parsed = ParseResult(isa, image_base=base)
    addresses = _Addresses(db, base, int(language.split(":")[2]))
    properties = db.rows("Property Table", (0,))
    digest = properties.get("Program Information.Executable SHA256", {}).get("Value")
    if not digest:
        raise ParseError("Ghidra program has no executable SHA-256. Verify the build and use a Ghidra XML export")
    artificial = []
    for block in db.rows("Memory Blocks", (3,)).values():
        start = addresses.decode(block["Start Address"])
        # 11.1 renamed Permissions to Flags and added ARTIFICIAL without
        # changing the table version. Even after a project upgrade, a
        # block from 11.0 can retain Permissions and identify EXTERNAL by name.
        legacy = "Permissions" in block
        flags = block["Permissions"] if legacy else block["Flags"]
        if start is not None and (flags & 0x10 or (legacy and block["Name"] == "EXTERNAL")):
            artificial.append((start, start + block["Length"]))

    bodies = defaultdict(list)
    for key, record in db.rows("Range Map - SCOPE ADDRESSES", (0,)).items():
        start, end = addresses.decode(key), addresses.decode(record["To"])
        if start is None and end is None:
            continue
        if start is None or end is None or end < start:
            raise ParseError("invalid Ghidra function body range")
        bodies[record["Value"]].append((start, end + 1))

    # GBF resolves the different sparse column positions by name.
    symbols = db.rows("Symbols", (3, 4, 5))
    functions = db.rows("Function Data", (3,))
    thunks = db.rows("Thunk Functions", (0,))
    signatures = {}
    externals = defaultdict(list)
    entries = set()
    for key in functions:
        symbol = symbols[key]
        if symbol["Symbol Type"] != 5:
            raise ParseError(f"invalid Ghidra function symbol {key}")
        if symbol["Address"] >> 60 == 5:
            externals[symbol["Name"]].append(key)
            continue
        entry = addresses.decode(symbol["Address"])
        if entry is None:
            raise ParseError(f"unsupported Ghidra address space for function {key}")
        if any(lo <= entry < hi for lo, hi in artificial):
            continue
        target = key
        seen = set()
        while target in thunks:
            if target in seen:
                raise ParseError(f"circular Ghidra thunk chain at {entry:#x}")
            seen.add(target)
            target = thunks[target]["Linked Function ID"]
        if symbol["Name"]:
            name = _qualified_name(symbols, key)
        elif symbols[target]["Address"] >> 60 == 5:
            name = "<EXTERNAL>::" + symbols[target]["Name"]
        else:
            name = f"FUN_{entry:08x}"
        ranges = tuple(sorted(bodies[key]))
        if not any(start <= entry < end for start, end in ranges):
            raise ParseError(f"Ghidra function {name!r} has no body at its entry {entry:#x}")
        if is_switch_case(name):
            parsed.switch_case_ranges.extend(ranges)
            continue
        if entry in entries:
            raise ParseError(f"duplicate Ghidra function entry {entry:#x}")
        entries.add(entry)
        signatures[name, entry] = target
        function = Function(name, UNKNOWN_FILE_OFFSET, entry, ranges[-1][1] - entry)
        if len(ranges) == 1 and ranges[0][0] == entry:
            parsed.functions.append(function)
        else:
            split = SplitFunction(function, ranges)
            parsed.split_functions.append(split)
            parsed.warnings.append(split.warning)

    parsed.functions.sort(key=lambda f: f.start_address)
    parsed.split_functions.sort(key=lambda s: s.function.start_address)
    data = db.rows("Data", (0,))
    labels = []
    for record in symbols.values():
        if record["Symbol Type"] != 0 or not record["Name"]:
            continue
        address = addresses.decode(record["Address"])
        if address is not None:
            labels.append((record["Name"], address, data.get(record["Address"], {}).get("Data Type ID")))
    references, local_jumps = _references(db, addresses, parsed.functions)
    if isa == "cortex_m3":
        entries.update(address for _, address, _ in labels)
        parsed.thumb_entry_points = frozenset(address & ~1 for address in entries | references)
    return SavedProgram(db, parsed, symbols, functions, signatures, externals, labels, references, local_jumps, digest.lower())


def read_program(path: Path) -> SavedProgram:
    try:
        return _program(Database(path))
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
        raise ParseError(f"invalid Ghidra database record in {path}. {exc}") from exc
