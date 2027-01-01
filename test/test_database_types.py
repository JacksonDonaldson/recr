"""Check C declarations derived from saved Ghidra database records."""

from __future__ import annotations

from dataclasses import replace

import pytest

from ir import Function
from parsers.base import ParseResult, SplitFunction
from parsers.ghidra_db import SavedProgram
from recompiler.database_exports import database_exports
from recompiler.database_types import DatabaseTypes
from recompiler.exports import Segment
from recompiler.target import X86_32, X86_64, Target
from recompiler.x86 import PltHook


class _Tables:
    def has_table(self, name: str) -> bool:
        return False

    def rows(self, table: str, versions: tuple[int, ...]) -> dict:
        return {
            "Calling Conventions": {2: {"Name": "__stdcall"}, 3: {"Name": "__fastcall"}},
            "Built-in datatypes": {
                1: {"Name": "int"}, 2: {"Name": "void"}, 3: {"Name": "char"},
                4: {"Name": "string"}, 5: {"Name": "undefined4"}, 6: {"Name": "_onexit_t"},
            },
            "Pointers": {
                10: {"Data Type ID": 3, "Length": -1},
                11: {"Data Type ID": 1, "Length": 8},
                12: {"Data Type ID": 30, "Length": -1},
                13: {"Data Type ID": 40, "Length": -1},
                14: {"Data Type ID": -1, "Length": -1},
                15: {"Data Type ID": 41, "Length": -1},
                16: {"Data Type ID": 42, "Length": -1},
                17: {"Data Type ID": 43, "Length": -1},
                18: {"Data Type ID": 34, "Length": -1},
            },
            "Typedefs": {20: {"Data Type ID": 21}, 21: {"Data Type ID": 10}, 22: {"Data Type ID": 22}},
            "Arrays": {
                30: {"Data Type ID": 3, "Dimension": 14, "Length": -1},
                31: {"Data Type ID": 1, "Dimension": 0, "Length": -1},
                32: {"Data Type ID": 1, "Dimension": 4, "Length": 8},
                33: {"Data Type ID": 2, "Dimension": 4, "Length": -1},
                34: {"Data Type ID": 12, "Dimension": 4, "Length": -1},
            },
            "Composite Data Types": {
                40: {"Name": "Record", "Is Union": 0}, 41: {"Name": "Variant", "Is Union": 1},
                42: {"Name": "Record *", "Is Union": 0},
            },
            "Function Definitions": {43: {"Name": "Callback"}},
        }[table]


def _signature(
    *params: tuple[int | None, int | None], target: Target = X86_64,
    result: int = 1, flags: int = 0x30, convention: int = 0,
) -> DatabaseTypes:
    symbols = {
        key: {"Symbol Type": 6, "Namespace": 7, "Variable Offset": ordinal, "Datatype": type_id}
        for key, (ordinal, type_id) in enumerate(params)
    }
    symbols[100] = {"Symbol Type": 7, "Namespace": 7}
    symbols[101] = {"Symbol Type": 6, "Namespace": 8, "Variable Offset": 0, "Datatype": 1}
    functions = {7: {"Return DataType ID": result, "Flags": flags, "Calling Convention ID": convention}}
    return DatabaseTypes(_Tables(), target, symbols, functions)


def test_database_declarators() -> None:
    types = _signature((1, 1), (0, 20), result=2, convention=2)
    assert types.function(7, "f").render("f") == "void f(char *, int)"
    assert types.function(8, "f") is None
    for key, expected in {
        4: "char x[]", 11: "int * x", 12: "char (* x)[14]", 13: "struct Record * x", 14: "void * x",
        15: "union Variant * x", 17: "struct Callback * x", 18: "char (* (* x)[4])[14]", 30: "char x[14]",
    }.items():
        assert types.data(key).render("x") == expected
    assert types.data(13).tags == {"struct Record"}
    assert types.data(5).assumptions == {("undefined4", "uint32_t")}
    assert types.data(0).assumptions == {("undefined", "uint8_t")}
    assert _signature(target=X86_32).data(11) is None
    for key in (2, 16, 22, 31, 32, 33, 40, 43, 99):
        assert types.data(key) is None, key
    for key in range(100, 164):
        types.typedefs[key] = {"Data Type ID": key - 1 if key > 100 else 1}
    assert types.data(162).render() == "int"
    assert types.data(163) is None


def test_saved_scalar_typedef_and_qualified_void() -> None:
    types = _signature((0, 20), result=8)
    types.builtins[8] = {"Name": "long unsigned int"}
    types.builtins[9] = {"Name": "long long const unsigned"}
    types.pointers[10]["Data Type ID"] = 9
    assert types.function(7, "f").render("f") == "unsigned long f(const unsigned long long *)"
    types.builtins[9] = {"Name": "volatile void"}
    assert types.function(7, "f").render("f") == "unsigned long f(volatile void *)"
    assert types.data(9) is None
    types.functions[7]["Return DataType ID"] = 9
    assert types.function(7, "__addtf3") is None
    types.typedefs[21]["Data Type ID"] = 9
    assert types.function(7, "f") is None


@pytest.mark.parametrize("flags", [0, 0x10, 0x30, 0x40])
def test_database_committed_signatures(flags: int) -> None:
    assert _signature(flags=flags).function(7, "f").render("f") == "int f(void)"
    varargs = _signature((0, 10), flags=flags | 1)
    assert varargs.function(7, "printf").render("printf") == "int printf(char *, ...)"
    assert varargs.function(7, "printf", for_hook=False).render("printf") == "int printf(const char *, ...)"


@pytest.mark.parametrize("flags", [0x20, 0x50, 0x38, 0x31])
def test_database_rejects_unknown_custom_or_empty_varargs(flags: int) -> None:
    assert _signature(flags=flags).function(7, "f") is None


@pytest.mark.parametrize("params", [
    [(0, 1), (0, 1)], [(1, 1)], [(None, 1)], [(0, None)], [(0, 2)], [(0, 30)], [(0, 40)],
])
def test_database_rejects_incomplete_parameters(params: list[tuple[int | None, int | None]]) -> None:
    assert _signature(*params).function(7, "f") is None


def test_missing_prototype_excludes_unsupported_abi() -> None:
    types = _signature(flags=0x20, target=X86_32)
    assert types.missing_prototype(7, "f")
    assert not types.missing_prototype(7, "__atomic_load_16")
    assert not _signature(result=99).missing_prototype(7, "f")


def test_database_rejects_unsupported_abi() -> None:
    assert _signature(target=X86_32, convention=2).function(7, "f") is None
    assert _signature(convention=3).function(7, "f") is None
    windows = replace(X86_64, pe_image_base=0x140000000)
    assert _signature(target=windows, convention=3).function(7, "f") is not None
    windows32 = replace(X86_32, pe_image_base=0x400000)
    assert _signature((0, 1), target=windows32, convention=3).function(7, "f") is None
    assert not _signature(flags=0x20, target=windows32, convention=3).missing_prototype(7, "f")
    assert _signature(convention=99).function(7, "f") is None
    assert _signature(target=X86_32).function(7, "__atomic_load_16") is None
    assert _signature(result=2).function(7, "__addtf3") is None
    for result in (30, 40, 99):
        assert _signature(result=result).function(7, "f") is None


@pytest.mark.parametrize("pe", [False, True])
def test_saved_import_bindings(pe: bool) -> None:
    target = replace(X86_64, position_independent=True, pe_image_base=0x400000 if pe else None)
    fn = Function("ns::compute", -1, 0x100, 16)
    split = SplitFunction(Function("split", -1, 0x120, 8), ((0x120, 0x122), (0x124, 0x128)))
    types = _signature(result=5, target=target)
    saved = SavedProgram(
        database=_Tables(), parsed=ParseResult("x86_64"), symbols={}, functions=types.functions,
        signatures={("ns::compute", 0x1100): 7, ("split", 0x1120): 7},
        externals={"imported": [7], "many": [7], "unbound": [7], "bad-name": [7]},
        labels=[("data", 0x11ff, 1), ("outside", 0x1200, 1), ("bad-name", 0x1101, 1),
                ("ambiguous", 0x1190, 1), ("ambiguous", 0x1191, 1),
                ("conflict", 0x1180, 1), ("conflict", 0x1180, 3), ("unbound", 0x1192, None)],
        references={0x1102, 0x1103}, local_jumps={0x1103}, digest="",
    )
    bindings = {"imported": {0x170}, "many": {0x178, 0x180}, "bad-name": {0x188}}
    result = database_exports(
        saved, [fn, Function("invalid-name", -1, 0x130, 4)], [Segment(0x100, 256, 256, 5)], target,
        bias=0x1000, split_functions=[split], imports={} if pe else bindings, plt_hooks={},
        dll_imports=bindings if pe else {},
    )
    assert result.references == {0x102, 0x120} and result.local_jumps == {0x103}
    assert set(result.declarations) == {"compute", "data", "imported", "split"}
    assert result.address("compute") == 0x100 and result.address("data") == 0x1ff
    assert "conflicting declarations" in result.declaration_error("conflict", manifest=False)
    assert result.address("conflict") == 0x180
    assert ("split", 0x120) in result.function_declarations and result.address("split") == 0x120
    assert result.hook_type_assumptions["compute", 0x100] == {("undefined4", "uint32_t")}
    name = "__imp_imported" if pe else "imported"
    assert result.address(name) == 0x170
    assert result.import_type_assumptions[name] == {("undefined4", "uint32_t")}
    assert ("dllimport" in result.declarations["imported"]) == pe


def test_saved_label_names_in_import_header() -> None:
    keywords = {"int", "return", "_Atomic", "_Static_assert", "typeof"}
    macros = {"offsetof", "SIZE_MAX", "UINT_FAST16_MAX", "INT_LEAST8_MIN", "INTMAX_C", "UINT64_C", "WINT_MIN"}
    valid = {"return_value", "Switch", "null", "SIZE_MAXIMUM", "UINT_FAST16_MIN", "INT_LEAST8_C", "USE___UUIDOF"}
    saved = SavedProgram(
        database=_Tables(), parsed=ParseResult("x86_64"), symbols={}, functions={}, signatures={}, externals={},
        labels=[(name, 0x1100, 5) for name in sorted(keywords | macros | valid)] + [
            ("while", 0x1100, None), ("else", 0x1100, 99), ("if", 0x1104, 5),
            ("case", 0x1100, 5), ("case", 0x1101, 5),
        ],
        references=set(), local_jumps=set(), digest="",
    )
    exports = database_exports(
        saved, [], [Segment(0x100, 4, 4, 4)], X86_64, bias=0x1000, split_functions=[],
        imports={}, plt_hooks={}, dll_imports={},
    )
    assert set(exports.declarations) == set(exports.import_type_assumptions) == valid
    assert set(exports.skipped_data_labels) == keywords | macros
    for name in keywords | macros:
        assert exports.address(name) == 0x100
        assert ("C keyword" if name in keywords else "macro") in exports.declaration_error(name, manifest=False)


def test_saved_callback_label_name() -> None:
    saved = SavedProgram(
        database=_Tables(), parsed=ParseResult("x86_64"), symbols={}, functions={}, signatures={}, externals={},
        labels=[("switch", 0x100, 6), ("NULL", 0x100, 6), ("callback", 0x100, 6), ("USE___UUIDOF", 0x100, 1)],
        references=set(), local_jumps=set(), digest="",
    )
    exports = database_exports(
        saved, [], [Segment(0x100, 8, 8, 4)], replace(X86_64, pe_image_base=0x400000), bias=0,
        split_functions=[], imports={}, plt_hooks={}, dll_imports={},
    )
    assert exports.declarations == {"callback": "extern int (* callback)(void);"}
    assert set(exports.skipped_data_labels) == {"switch", "NULL", "USE___UUIDOF"}


def test_saved_plt_hooks() -> None:
    # 11.x may leave a verified PLT stub unnamed and store its signature
    # only on the external symbol. A named thunk already has an entry.
    functions = _signature(result=5).functions
    functions[8] = {**functions[7], "Return DataType ID": 1}
    named = Function("<EXTERNAL>::named", -1, 0x120, 16)
    saved = SavedProgram(
        database=_Tables(), parsed=ParseResult("x86_64"), symbols={}, functions=functions,
        signatures={(named.name, 0x120): 8},
        externals={"stub": [7], "named": [8], "conflict": [7, 8], "missing": [9], "unverified": [7]},
        labels=[], references=set(), local_jumps=set(), digest="",
    )
    imports = {name: {0x110 + 16 * i} for i, name in enumerate(saved.externals)}
    verified = {(name, addr): PltHook(addr + 4, addr + 0x100) for name, (addr,) in imports.items()
                if name != "unverified"}
    result = database_exports(
        saved, [named], [], X86_64, bias=0, split_functions=[], imports=imports, plt_hooks=verified, dll_imports={},
    )
    assert set(result.function_declarations) == {("stub", 0x110), ("named", 0x120)}
    assert result.functions["named"] == [named]
    stub, = result.functions["stub"]
    assert (stub.name, stub.start_address, stub.length) == ("<EXTERNAL>::stub", 0x110, 10)
    assert result.hook_type_assumptions["stub", 0x110] == {("undefined4", "uint32_t")}


class _StructTables(_Tables):
    def __init__(self):
        self.record = {
            "Name": "Record", "Is Union": 0, "Length": 8, "Alignment": 4,
            "Number Of Components": 2, "Pack": 0,
        }
        self.members = {
            3: {"Parent": 40, "Offset": 4, "Data Type ID": 1, "Field Name": "value", "Component Size": 4, "Ordinal": 1},
            9: {"Parent": 40, "Offset": 0, "Data Type ID": 3, "Field Name": "flag", "Component Size": 1, "Ordinal": 0},
        }

    def has_table(self, name):
        return name == "Component Data Types"

    def rows(self, table, versions):
        if table == "Component Data Types":
            assert versions == (0,)
            return self.members
        rows = super().rows(table, versions)
        if table == "Composite Data Types":
            rows[40] = self.record
        return rows


def _records(db: _StructTables, result: int = 40) -> DatabaseTypes:
    functions = {7: {"Return DataType ID": result, "Flags": 0x30, "Calling Convention ID": 0}}
    symbols = {1: {"Symbol Type": 6, "Namespace": 7, "Variable Offset": 0, "Datatype": 40}}
    return DatabaseTypes(db, X86_64, symbols, functions)


def test_saved_struct_components() -> None:
    db = _StructTables()
    types = _records(db)
    assert types.function(7, "read").render("read") == "struct Record read(struct Record)"
    definition, = types.data(13).definitions
    assert "char flag;" in definition and "int value;" in definition
    assert "offsetof(struct Record, value) == 4" in definition
    assert "sizeof(((struct Record *)0)->value) == 4" in definition
    db.record.update({"Pack": -1, "Alignment": 1, "Number Of Components": 5})
    db.members[3]["Ordinal"] = 4
    unpacked = _records(db)
    assert unpacked.data(40).record.alignment == 1
    assert unpacked.function(7, "read") is None
    assert _records(db, result=1).function(7, "read") is None
    assert "__recr_pad_1[3]" in unpacked.data(13).definitions[0]


@pytest.mark.parametrize("update", [
    {"Offset": 0}, {"Offset": 5}, {"Ordinal": 2}, {"Data Type ID": 40}, {"Data Type ID": 999},
    {"Component Size": 2}, {"Parent": 41}, {"Field Name": "flag"}, {"Field Name": None},
])
def test_saved_struct_bad_component(update: dict) -> None:
    db = _StructTables()
    db.members[3].update(update)
    types = _records(db)
    assert types.data(40) is None
    assert types.function(7, "read") is None
    assert types.data(13).tags == {"struct Record"} and not types.data(13).definitions


@pytest.mark.parametrize("update", [{"Number Of Components": 3}, {"Alignment": 3}, {"Length": 7}])
def test_saved_struct_bad_record(update: dict) -> None:
    db = _StructTables()
    db.record.update(update)
    types = _records(db)
    assert types.function(7, "read") is None
    assert not types.data(13).definitions


def test_saved_aggregate_alignment() -> None:
    db = _StructTables()
    db.record["Alignment"] = 1
    assert _records(db).function(7, "read") is None
    db.record["Alignment"] = 4
    types = _records(db)
    assert types.function(7, "read").render("read") == "struct Record read(struct Record)"
    db.record["Alignment"] = 1
    returned = _records(db)
    returned.parameters.clear()
    assert returned.function(7, "read") is None
