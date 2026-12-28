"""Test address mapping and function selection independently of GBF storage."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from struct import pack

import pytest

from parsers import ghidra_db
from parsers.base import ParseError, UNKNOWN_FILE_OFFSET
from parsers.gbf import Database
from recompiler.database_exports import database_exports
from recompiler.exports import Segment
from recompiler.target import X86_64
from test.test_gbf import _blob, _file, _leaf


REL = 2 << 60
ABS = 1 << 60
BODY = "Range Map - SCOPE ADDRESSES"


class Tables(dict):
    def has_table(self, name):
        return name in self

    def rows(self, name, versions):
        return self[name]


@pytest.fixture
def tables(monkeypatch):
    tables = Tables({
        "Program": {"Language ID": {"Value": "x86:LE:64:default"}, "Image Offset": {"Value": "100000"}},
        "Property Table": {"Program Information.Executable SHA256": {"Value": sha256(b"in").hexdigest()}},
        "ADDRESS MAP": {0: {"Space Name": "ram", "Segment": 0, "Deleted": False},
                        1: {"Space Name": "ram", "Segment": 2, "Deleted": False}},
        "Memory Blocks": {1: {"Start Address": REL + 0x20, "Flags": 16, "Length": 4}},
        "Function Data": {1: {}, 2: {}},
        "Thunk Functions": {},
        "Symbols": {
            1: {"Name": "f", "Address": REL + 0x24, "Symbol Type": 5, "Namespace": 3},
            2: {"Name": "stub", "Address": REL + 0x23, "Symbol Type": 5, "Namespace": 0},
            3: {"Name": "ns", "Symbol Type": 3, "Namespace": 0},
            4: {"Name": "flag", "Address": ABS + 0x41, "Symbol Type": 0, "Namespace": 0},
        },
        BODY: {REL + 0x24: {"To": REL + 0x27, "Value": 1}},
        "Data": {ABS + 0x41: {"Data Type ID": 4}},
        "TO REFS": {REL + 0x35: {}, ABS + (1 << 32) + 3: {}, 5 << 60: {}},
    })
    monkeypatch.setattr(ghidra_db, "Database", lambda _: tables)
    return tables


def test_addresses(tables, tmp_path: Path) -> None:
    image = tmp_path / "image"
    saved = ghidra_db.read_program(image)
    assert saved.language == "x86:LE:64:default"
    assert not saved.parsed.noreturn_entries
    assert saved.parsed.isa == "x86_64" and saved.parsed.image_base == 0x100000
    fn, = saved.parsed.functions
    assert (fn.name, fn.start_address, fn.length, fn.file_offset) == ("ns::f", 0x100024, 4, UNKNOWN_FILE_OFFSET)
    assert saved.labels == [("flag", 0x41, 4)]
    assert saved.references == {0x100035, 0x200000003}
    image.write_bytes(b"in")
    saved.check_binary(image)
    image.write_bytes(b"im")
    with pytest.raises(ParseError, match="SHA-256"):
        saved.check_binary(image)


@pytest.mark.parametrize(("label", "data"), [
    (ABS + 0x100041, REL + 0x41),
    (REL + 0x41, ABS + 0x100041),
])
def test_mixed_label_addresses(tables, tmp_path: Path, label: int, data: int) -> None:
    tables["Symbols"][4]["Address"] = label
    tables["Data"] = {data: {"Data Type ID": 4}, data + 1: {"Data Type ID": 1}}
    tables["Built-in datatypes"] = {1: {"Name": "int"}, 4: {"Name": "string"}}
    for name in ("Calling Conventions", "Pointers", "Typedefs", "Arrays", "Composite Data Types", "Function Definitions"):
        tables[name] = {}
    saved = ghidra_db.read_program(tmp_path)
    assert saved.labels == [("flag", 0x100041, 4)]
    exports = database_exports(
        saved, [], [Segment(0x40, 16, 16, 4)], X86_64, bias=0x100000,
        split_functions=[], imports={}, plt_hooks={}, dll_imports={},
    )
    assert exports.address("flag") == 0x41
    assert exports.declarations["flag"] == "extern char flag[];"


@pytest.mark.parametrize(("data", "expected"), [
    ({}, None),
    ({REL + 0x42: {"Data Type ID": 4}}, None),
    ({REL + 0x41: {}}, None),
    ({REL + 0x41: {"Data Type ID": 4}, ABS + 0x100041: {"Data Type ID": 4}}, 4),
    ({REL + 0x41: {"Data Type ID": 4}, ABS + 0x100041: {"Data Type ID": 1}}, None),
])
def test_label_data_records(tables, tmp_path: Path, data: dict, expected: int | None) -> None:
    tables["Symbols"][4]["Address"] = ABS + 0x100041
    tables["Data"] = data
    assert ghidra_db.read_program(tmp_path).labels == [("flag", 0x100041, expected)]


@pytest.mark.parametrize("version", [2, 3, 4, 5, 6])
def test_symbol_versions(tables, tmp_path: Path, version: int) -> None:
    # A parameter from the 11.x, 12.0–12.1 and 12.2 Symbols layouts.
    columns = "Name;Address;Namespace;Symbol Type;"
    body = _blob(b"arg") + pack(">qqB", 6 << 60, 1, 6)
    if version == 3:
        columns += "String Data;Flags;Locator Hash;Primary;Datatype;Variable Offset;"
        types = bytes.fromhex("04030300040003030302 ff01 06070809")
        body += _blob(b"comment") + pack(">BBBqBi", 1, 2, 8, 42, 9, 0)
    else:
        columns += "Flags;Locator Hash;Primary;Datatype;Variable Offset;ExtOrigImportName;ExtProgAddr;Comment;LibPath;"
        types = bytes.fromhex("04030300000303030204040404 ff01 08090a0b0c050607")
        if version == 5:
            columns += "LibOrdinal;"
            types = bytes.fromhex("0403030000030303020404040402 ff01 08090a0b0c0d050607")
        body += pack(">BBBqBi", 1, 2, 7, 42, 8, 0)
    leaf = _leaf(1, pack(">q", 7), body)
    db = Database(_file(tmp_path / "db.1.gbf", leaf, name="Symbols", types=types, columns=columns, version=version))

    def rows(name, versions):
        if name == "Symbols":
            return {**tables[name], **db.rows(name, versions)}
        return tables[name]

    tables.rows = rows
    if version in (2, 6):
        with pytest.raises(ParseError, match=f"unsupported GBF table 'Symbols' version {version}"):
            ghidra_db.read_program(tmp_path)
        return
    saved = ghidra_db.read_program(tmp_path)
    param = saved.symbols[7]
    assert (param["Name"], param["Symbol Type"], param["Flags"]) == ("arg", 6, 1)
    assert param["Namespace"] == saved.signatures["ns::f", 0x100024]
    assert (param["Datatype"], param["Variable Offset"]) == (42, 0)


@pytest.mark.parametrize(("external", "ordinary"), [
    ({"Name": "EXTERNAL", "Permissions": 6}, {"Name": "text", "Permissions": 5}),
    ({"Name": "other", "Flags": 0x16}, {"Name": "EXTERNAL", "Flags": 5}),
])
def test_external_block_boundary(tables, tmp_path: Path, external: dict, ordinary: dict) -> None:
    tables["Memory Blocks"] = {
        1: {**external, "Start Address": REL + 0x20, "Length": 4},
        2: {**ordinary, "Start Address": REL + 0x24, "Length": 4},
    }
    saved = ghidra_db.read_program(tmp_path)
    assert saved.signatures == {("ns::f", 0x100024): 1}


def test_thumb_and_split(tables, tmp_path: Path) -> None:
    tables["Program"]["Language ID"]["Value"] = "ARM:LE:32:Cortex"
    tables[BODY][REL + 0x30] = {"To": REL + 0x31, "Value": 1}
    parsed = ghidra_db.read_program(tmp_path).parsed
    assert parsed.thumb_entry_points == {0x100024, 0x40, 0x100034, 2}
    assert not parsed.functions
    assert parsed.split_functions[0].ranges == ((0x100024, 0x100028), (0x100030, 0x100032))
    assert parsed.split_functions[0].function.length == 6
    tables["Symbols"][1]["Name"] = "caseD_a"
    parsed = ghidra_db.read_program(tmp_path).parsed
    assert parsed.switch_case_ranges == [(0x100024, 0x100028), (0x100030, 0x100032)]
    assert not parsed.functions and not parsed.split_functions


def test_saved_entry_in_later_range(tables, tmp_path: Path) -> None:
    tables[BODY][REL + 0x30] = {"To": REL + 0x31, "Value": 1}
    tables["Symbols"][1]["Address"] = REL + 0x30
    split, = ghidra_db.read_program(tmp_path).parsed.split_functions
    assert (split.function.start_address, split.function.length) == (0x100030, 6)


@pytest.mark.parametrize("offset", [0x23, 0x25])
def test_saved_skips_mismatched_entry(tables, tmp_path: Path, offset: int) -> None:
    tables["Program"]["Language ID"]["Value"] = "ARM:LE:32:Cortex"
    tables[BODY] = {REL + offset: {"To": REL + 0x27, "Value": 1}}
    tables["Function Data"][1]["Flags"] = 4
    saved = ghidra_db.read_program(tmp_path)
    assert not saved.parsed.functions and not saved.parsed.split_functions
    assert not saved.signatures and not saved.parsed.noreturn_entries
    assert 0x100024 in saved.parsed.thumb_entry_points
    warning, = saved.parsed.warnings
    assert warning.option == "ghidra-entry-point-mismatch" and "ns::f" in warning.message


def test_external_thunk(tables, tmp_path: Path) -> None:
    tables["Symbols"][2]["Address"] = 5 << 60
    tables["Symbols"][1]["Name"] = ""
    tables["Thunk Functions"][1] = {"Linked Function ID": 2}
    saved = ghidra_db.read_program(tmp_path)
    assert saved.signatures == {("<EXTERNAL>::stub", 0x100024): 2}
    assert saved.externals == {"stub": [2]}


@pytest.mark.parametrize(("table", "update", "error"), [
    ("Property Table", {}, "SHA-256"),
    ("Memory Blocks", {1: {"Start Address": REL}}, "invalid Ghidra database record"),
    ("TO REFS", {8: {}}, "address key"),
    ("ADDRESS MAP", {0: {"Deleted": True, "Space Name": "ram", "Segment": 0}}, "address space"),
    ("ADDRESS MAP", {0: {"Deleted": False, "Space Name": "overlay", "Segment": 0}}, "address space"),
    (BODY, {REL + 0x24: {"To": REL + 0x23, "Value": 1}}, "body range"),
    (BODY, {REL + 0x24: {"To": 5 << 60, "Value": 1}}, "body range"),
    (BODY, {}, "no body"),
    ("Symbols", {1: {"Symbol Type": 0}}, "function symbol"),
    ("Symbols", {1: {"Symbol Type": 5, "Address": REL + 0x24, "Name": "f", "Namespace": 1}}, "circular.*namespace"),
    ("Symbols", {}, "invalid Ghidra database record"),
    ("Thunk Functions", {1: {"Linked Function ID": 1}}, "circular.*thunk"),
])
def test_invalid_record(tables, tmp_path: Path, table: str, update: dict, error: str) -> None:
    tables[table] = update
    with pytest.raises(ParseError, match=error):
        ghidra_db.read_program(tmp_path)


def test_duplicate_entry(tables, tmp_path: Path) -> None:
    tables["Symbols"][2] = tables["Symbols"][1]
    tables[BODY][REL + 0x22] = {"To": REL + 0x25, "Value": 2}
    with pytest.raises(ParseError, match="duplicate Ghidra function entry"):
        ghidra_db.read_program(tmp_path)


def _jump(source: int, flags: int = 2, kind: int = 1) -> bytes:
    return source.to_bytes(8, "big") + bytes((flags, kind, 0))


@pytest.mark.parametrize(("data", "count", "local"), [
    (_jump(REL + 0x24), 1, True),
    (_jump(REL + 0x27, kind=2), 1, True),
    (_jump(REL + 0x24) + _jump(REL + 0x27), 2, True),
    (_jump(REL + 0x23), 1, False),
    (_jump(REL + 0x24) + _jump(REL + 0x28), 2, False),
    (_jump(REL + 0x24) + _jump(REL + 0x25, flags=3), 2, False),
    (_jump(REL + 0x25, kind=3), 1, False),
    (_jump(5 << 60), 1, False),
    (_jump(REL + 0x24), 2, False),
    (None, 1, False),
])
def test_local_jumps(tables, tmp_path: Path, data, count: int, local: bool) -> None:
    record = {"Ref Data": data, "Number of Refs": count}
    tables["TO REFS"] = {REL + 0x27: record, REL + 0x28: record, REL + 0x21: record}
    saved = ghidra_db.read_program(tmp_path)
    assert saved.references == {0x100021, 0x100027, 0x100028}
    assert saved.local_jumps == ({0x100027} if local else set())
    tables["TO REFS"][ABS + 0x100027] = {"Ref Data": None}
    assert not ghidra_db.read_program(tmp_path).local_jumps


def test_mixed_references(tables, tmp_path: Path) -> None:
    record = {"Ref Data": _jump(REL + 0x24), "Number of Refs": 1}
    tables["TO REFS"] = {ABS + 0x100027: {"Ref Data": None}, REL + 0x27: record}
    assert not ghidra_db.read_program(tmp_path).local_jumps


@pytest.mark.parametrize("flag", [0x04, 0x08, 0x10, 0x0c, 0x18])
def test_extended_references(tables, tmp_path: Path, flag: int) -> None:
    extra = b"\0" * (16 if flag in (0x0c, 0x18) else 8)
    data = _jump(REL + 0x24, 2 | flag) + extra + _jump(ABS + 0x40)
    tables["TO REFS"] = {
        REL + 0x26: {"Ref Data": data, "Number of Refs": 2},
        ABS + 0x100026: {"Ref Data": _jump(REL + 0x44), "Number of Refs": 1},
    }
    saved = ghidra_db.read_program(tmp_path)
    assert saved.reference_sources == {0x100026: {0x100024, 0x40, 0x100044}}
    assert not saved.local_jumps


def test_out_of_line_and_incomplete_sources(tables, tmp_path: Path) -> None:
    tables["TO REFS"] = {
        REL + 0x24: {"Ref Data": None, "Number of Refs": 2},
        REL + 0x25: {"Ref Data": None, "Number of Refs": 1},
        REL + 0x26: {"Ref Data": _jump(REL + 0x24) + b"x", "Number of Refs": 1},
        REL + 0x27: {"Ref Data": _jump(REL + 0x25), "Number of Refs": 2},
    }
    tables[f"BigRefList_{REL + 0x24:x}"] = {1: {"Address": ABS + 0x41, "Type": 101}, 2: {"Address": REL + 0x35}}
    saved = ghidra_db.read_program(tmp_path)
    assert saved.reference_details[0x100024] == [(0x41, "read"), (0x100035, "Ghidra reference")]
    assert saved.reference_details[0x100025] == [(None, "incomplete Ghidra reference")]
    assert saved.reference_sources == {
        0x100024: {0x41, 0x100035}, 0x100025: {None},
        0x100026: {0x100024, None}, 0x100027: {0x100025, None},
    }
    assert not saved.local_jumps
    tables[f"BigRefList_{REL + 0x24:x}"].pop(2)
    assert ghidra_db.read_program(tmp_path).reference_sources[0x100024] == {0x41, None}


def test_saved_arm_tmode(tables, tmp_path):
    from recompiler.arm_target import bind_states, context_mapping

    tables["Program"]["Language ID"]["Value"] = "ARM:LE:32:v7"
    path = tmp_path / "arm.gbf"
    assert not ghidra_db.read_program(path).parsed.arm_ranges
    mask = 1 << 63
    tables["Range Map - Register_contextreg"] = {
        REL + 0x24: {"To": REL + 0x27, "Value": pack(">QQ", mask, mask)},
        REL + 0x28: {"To": REL + 0x2b, "Value": pack(">QQ", mask, 0)},
        REL + 0x2c: {"To": REL + 0x2f, "Value": pack(">QQ", 1, mask)},
    }
    parsed = ghidra_db.read_program(path).parsed
    assert parsed.arm_ranges == ((0x100024, 0x100028, "$t"), (0x100028, 0x10002c, "$a"))
    bound = bind_states(parsed, context_mapping(parsed.arm_ranges, parsed.isa))
    assert bound.arm_mixed and bound.functions[0].arm_state == "armv7a_thumb"
    tables["Range Map - Register_contextreg"][REL + 0x24]["Value"] = bytes(15)
    with pytest.raises(ParseError, match="ARM context"):
        ghidra_db.read_program(path)


def test_overlay_block_length(tables, tmp_path: Path) -> None:
    tables["ADDRESS MAP"][2] = {"Space Name": "bank", "Segment": 0, "Deleted": False}
    tables["Overlay Spaces"] = {1: {"Overlay Space Name": "bank", "Base Space Name": "ram"}}
    tables["Memory Blocks"][4] = {"Start Address": ABS + (2 << 32), "Flags": 5, "Length": 0}
    with pytest.raises(ParseError, match="invalid Ghidra overlay 'bank'"):
        ghidra_db.read_program(tmp_path)
