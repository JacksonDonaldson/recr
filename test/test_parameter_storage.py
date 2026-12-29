"""Compare saved Ghidra storage records with the ABI selected for a hook."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

import recr
from ir import Function
from parsers.base import ParseResult
from parsers.ghidra_db import SavedProgram, read_program
from parsers.ghidra_project import locate_database
from recompiler.database_types import DatabaseTypes
from recompiler.parameter_storage import ParameterStorage
from recompiler.target import AARCH64, CORTEX_M3, PPC32, PPC64, PPC64LE, X86_32, X86_64, Target, raw_target
from test.test_database_types import _StructTables
from test.test_recr_project import project, sample_elf


_WIN64 = replace(X86_64, pe_image_base=0x140000000)
_RV32 = raw_target("riscv32", {"march": "rv32im", "abi": "ilp32"})
_RV64 = raw_target("riscv64", {"march": "rv64gc", "abi": "lp64d"})
_VARIABLE = 6 << 60


class _StorageTables(_StructTables):
    def __init__(self, storage: str | None):
        super().__init__()
        self.storage = storage

    def has_table(self, name):
        return super().has_table(name) or name == "Variable Storage" and self.storage is not None

    def rows(self, table, versions):
        if table == "Variable Storage":
            assert versions == (2,)
            return {5: {"Storage": self.storage}}
        rows = super().rows(table, versions)
        if table == "Built-in datatypes":
            rows.update({6: {"Name": "double"}, 7: {"Name": "float"}})
        return rows


def _compare(
    target: Target, ids: list[int], storage: str | None, *, cc: str = "gcc", flags: tuple[str, ...] = (),
    address: int = _VARIABLE + 5, variadic: bool = False, language: str = "", builtin: str | None = None,
    result: int = 1,
) -> list[str]:
    db = _StorageTables(storage)
    function = Function("ns::f", -1, 0x100, 8)
    symbols = {
        i: {"Symbol Type": 6, "Namespace": 7, "Variable Offset": i, "Datatype": type_id,
            "Address": address if i == len(ids) - 1 else _VARIABLE + 1}
        for i, type_id in reversed(list(enumerate(ids)))
    }
    functions = {7: {"Return DataType ID": result, "Flags": 0x38 | variadic, "Calling Convention ID": 0}}
    types = DatabaseTypes(db, target, symbols, functions)
    if builtin is not None:
        types.builtins[8] = {"Name": builtin}
    saved = SavedProgram(
        database=db, parsed=ParseResult(target.isa), symbols=symbols, functions=functions,
        signatures={("ns::f", 0x1100): 7}, externals={}, labels=[], references=set(), local_jumps=set(), digest="",
        language=language,
    )
    return list(ParameterStorage(saved, types, 0x1000).mismatches(function, cc, list(flags)))


def test_struct_storage_is_not_scalar() -> None:
    stack = "Stack[0x8]:4"
    assert not _compare(X86_64, [40, 1], stack)
    assert not _compare(X86_64, [1], stack, result=40)
    warning, = _compare(X86_64, [13, 1], stack, result=13)
    assert "expects RSI" in warning


@pytest.mark.parametrize("name", [
    "long long", "long long int", "signed long long", "signed long long int",
    "unsigned long long", "unsigned long long int", "unsigned long int long", "const long long int",
    "long long unsigned", "const double", "volatile uint64_t", "const int64_t", "const qword", "volatile float8",
])
def test_i386_wide_storage(name: str) -> None:
    assert not _compare(X86_32, [8, 1], "Stack[0xc]:4", builtin=name)
    warning, = _compare(X86_32, [8, 1], "Stack[0x8]:4", builtin=name)
    assert "parameter 2" in warning and "expects Stack[0xc]" in warning


@pytest.mark.parametrize("name", ["unsigned long int", "long long int *"])
def test_i386_word_storage(name: str) -> None:
    assert not _compare(X86_32, [8, 1], "Stack[0x8]:4", builtin=name)
    warning, = _compare(X86_32, [8, 1], "Stack[0xc]:4", builtin=name)
    assert "parameter 2" in warning and "expects Stack[0x8]" in warning


@pytest.mark.parametrize("name", ["const long double", "double long", "volatile float16", "const float2"])
def test_unmodelled_scalar_stops_storage_check(name: str) -> None:
    assert not _compare(X86_32, [8, 1], "Stack[0x10]:4", builtin=name)


@pytest.mark.parametrize("name", ["volatile float", "const double", "const float4"])
def test_qualified_float_storage(name: str) -> None:
    assert not _compare(X86_64, [8], "register:00001200:8", builtin=name)
    assert not _compare(X86_64, [8, 1], "register:00000038:4", builtin=name)
    warning, = _compare(X86_64, [8], "register:00000038:8", builtin=name)
    assert "expects XMM0" in warning
    warning, = _compare(X86_64, [8], "register:00001200:8", builtin=name + " *")
    assert "expects RDI" in warning


def test_ppc_e500_storage() -> None:
    language = "PowerPC:BE:32:e500"
    assert not _compare(PPC32, [1], "register:0000001c:4", language=language)
    assert not _compare(PPC32, [1, 1], "register:00000024:4", language=language)
    warning, = _compare(PPC32, [1], "register:0000000c:4", language=language)
    assert "expects r3" in warning


@pytest.mark.parametrize(("target", "ids", "storage", "expected"), [
    (X86_32, [6, 1], "Stack[0xc]:4", "Stack[0xc]"),
    (X86_64, [10], "register:00000038:8", "RDI"),
    (X86_64, [1, 6, 7], "register:00001240:4", "XMM1"),
    (X86_64, [1] * 7, "Stack[0x8]:4", "Stack[0x8]"),
    (_WIN64, [6, 1], "register:00000010:4", "RDX"),
    (_WIN64, [1, 7], "register:00001240:4", "XMM1"),
    (_WIN64, [1] * 5, "Stack[0x28]:4", "Stack[0x28]"),
    (CORTEX_M3, [1, 7], "register:00000024:4", "r1"),
    (CORTEX_M3, [1] * 5, "Stack[0x0]:4", "Stack[0x0]"),
    (AARCH64, [7, 1], "register:00004000:4", "x0"),
    (AARCH64, [7, 1, 6], "register:00005020:8", "v1"),
    (_RV32, [7, 1], "register:0000202c:4", "a1"),
    (_RV64, [7, 1, 6], "register:00003058:8", "fa1"),
    (_RV64, [6] * 9, "register:00002050:8", "a0"),
    (PPC32, [1], "register:0000000c:4", "r3"),
    (PPC64, [1], "register:0000001c:4", "r3"),
    (PPC64LE, [6, 1], "register:00000020:4", "r4"),
    (PPC64LE, [6] * 9 + [1], "Stack[0x68]:4", "Stack[0x68]"),
    (PPC64, [1] * 9 + [7, 1], "Stack[0x74]:4", "Stack[0x70]"),
])
def test_scalar_storage(target: Target, ids: list[int], storage: str, expected: str) -> None:
    assert _compare(target, ids, storage) == []
    warning, = _compare(target, ids, "Stack[-0x4]:4")
    assert f"parameter {len(ids)}" in warning and f"expects {expected}." in warning


@pytest.mark.parametrize("storage", [
    None, "", "<UNASSIGNED>", "<BAD>", "register:bad-offset:4", "register:00000008:4,Stack[0x4]:4",
    "Stack[0x8]:0", "ram:00000008:4",
])
def test_unknown_parameter_storage(storage: str | None) -> None:
    assert _compare(X86_64, [1], storage) == []


def test_storage_context() -> None:
    assert not _compare(X86_64, [1], "Stack[0x8]:4", address=5)
    assert not _compare(X86_64, [1], "Stack[0x8]:4", address=_VARIABLE + 6)
    assert not _compare(X86_64, [999, 1], "Stack[0x8]:4")
    assert not _compare(X86_32, [1], "register:00000000:4", cc="gcc -mregparm=1")
    warning, = _compare(X86_32, [1, 1], "Stack[0x8]:4", cc="gcc -mregparm=2")
    assert "expects EDX" in warning
    assert not _compare(X86_32, [1, 1], "Stack[0x8]:4", cc="gcc -mregparm=2", variadic=True)
    assert not _compare(_RV64, [6], "register:00002050:8", flags=("-mabi=lp64",))
    assert not _compare(X86_64, [1], "register:00000008:4", cc="gcc -mabi=ms")
    warning, = _compare(X86_64, [1], "register:00000008:4", cc="gcc -mabi=ms", flags=("-mabi=sysv",))
    assert "expects RDI" in warning


def test_hook_storage_warning(project, sample_elf: Path, tmp_path: Path, capsys, monkeypatch) -> None:
    selector, _ = project
    saved = read_program(locate_database(selector))
    key = next(k for (name, _), k in saved.signatures.items() if name == "min_int")
    param = next(s for s in saved.symbols.values() if s["Symbol Type"] == 6 and s["Namespace"] == key
                 and s["Variable Offset"] == 0)
    rows = saved.database.rows
    assert rows("Variable Storage", (2,))[param["Address"] - _VARIABLE]["Storage"] == "<UNASSIGNED>"
    param["Address"] = _VARIABLE + 123
    location = "register:00000038:4"

    def storage(table, versions):
        if table == "Variable Storage":
            return {123: {"Storage": location}}
        return rows(table, versions)

    monkeypatch.setattr(saved.database, "rows", storage)
    monkeypatch.setattr(recr, "read_program", lambda path: saved)
    hook, binary, receipt = [tmp_path / name for name in ("hook.re.c", "out", "receipt")]
    hook.write_text("int @min_int(int a, int b) { return a; }")
    args = [str(sample_elf), selector, str(hook), "-o", str(binary), "-r", str(receipt)]
    assert recr.main(args) == 0
    assert "parameter-storage" not in capsys.readouterr().err
    location = "register:00000030:4"
    assert recr.main(args) == 0
    message = capsys.readouterr().err
    assert "hook 'min_int'" in message and "parameter 1" in message
    assert "register:00000030:4" in message and "expects RDI" in message and "[-Wparameter-storage]" in message
    assert recr.main([*args, "-Wno-parameter-storage", "-Werror"]) == 0
    assert "parameter-storage" not in capsys.readouterr().err
    binary.write_bytes(b"unchanged")
    receipt.write_bytes(b"previous")
    location = "Stack[0x8]:4"
    assert recr.main([*args, "-Werror=parameter-storage"]) == 1
    assert "[-Werror=parameter-storage]" in capsys.readouterr().err
    assert (binary.read_bytes(), receipt.read_bytes()) == (b"unchanged", b"previous")
    saved.functions[key]["Flags"] |= 8
    assert recr.main(args) == 1
    message = capsys.readouterr().err
    assert "[-Wparameter-storage]" in message and "no usable prototype" in message
