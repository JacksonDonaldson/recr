"""Check saved Ghidra thunk selection, patch sites and callable originals."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess

import pytest

import recr
from binary.binary import Binary
from diagnostics import Diagnostics
from ir import Function
from parsers import ghidra_db
from parsers.base import ParseError, ParseResult, SplitFunction
from recompiler.database_exports import database_exports
from recompiler.target import X86_64
from test.powerpc_toolchain import build, compiler, run
from test.test_database_types import _Tables
from test.test_recr_powerpc import _PROGRAM


class _Program(_Tables):
    def __init__(self, binary: Path) -> None:
        image = Binary(binary)
        entries = [image.symbol_address(name) for name in ("alias", "middle", "body", "other", "spare", "end")]
        self.alias, self.middle, self.body, self.other, _, _ = entries
        self.thunks = {1: {"Linked Function ID": 2}, 2: {"Linked Function ID": 3}}
        self.symbols = {}
        self.functions = {}
        self.ranges = {}
        names = ("alias", "middle", "body", "other", "spare")
        for key, (start, end, name) in enumerate(zip(entries, entries[1:], names), 1):
            self.symbols[key] = {"Name": name, "Namespace": 0, "Symbol Type": 5, "Address": (1 << 60) + start}
            self.functions[key] = {
                "Flags": 0x20 if key < 3 else 0x30, "Return DataType ID": 1, "Calling Convention ID": 0,
            }
            self.ranges[(1 << 60) + start] = {"To": (1 << 60) + end - 1, "Value": key}
        self.tables = {
            "Program": {"Language ID": {"Value": "x86:LE:64:default"}, "Image Offset": {"Value": "400000"}},
            "Property Table": {"Program Information.Executable SHA256": {"Value": sha256(binary.read_bytes()).hexdigest()}},
            "ADDRESS MAP": {0: {"Space Name": "ram", "Segment": 0, "Deleted": False}},
            "Memory Blocks": {}, "Function Data": self.functions, "Symbols": self.symbols,
            "Thunk Functions": self.thunks, "Range Map - SCOPE ADDRESSES": self.ranges,
            "Data": {}, "TO REFS": {},
        }

    def has_table(self, table: str) -> bool:
        return table in self.tables

    def rows(self, table: str, versions: tuple[int, ...]) -> dict:
        return self.tables[table] if table in self.tables else super().rows(table, versions)


@pytest.fixture
def program(tmp_path: Path, monkeypatch, request) -> _Program:
    assembly, binary = tmp_path / "input.s", tmp_path / "input"
    indirect = getattr(request, "param", False)
    source = """
        .text
        .global _start
    _start:
        call alias
        mov %eax, %ebx
        call middle
        add %eax, %ebx
        call body
        lea (%rbx,%rax), %edi
        mov $60, %eax
        syscall
        .fill 5, 1, 0xcc
    alias:
        jmp middle
    middle:
        jmp body
    body:
        mov $3, %eax
        ret
    other:
        .fill 10, 1, 0x90
        mov $9, %eax
        ret
    spare:
        .fill 128, 1, 0x90
        ret
    end:
    """
    if indirect:
        source = source.replace("call middle", "call alias").replace(
            "jmp middle", "mov $middle-1, %eax; inc %eax; jmp *%rax; .fill 4, 1, 0xcc",
        )
    assembly.write_text(source)
    subprocess.run(["gcc", "-nostdlib", "-no-pie", assembly, "-o", binary], check=True)
    program = _Program(binary)
    if indirect:
        program.ranges[(1 << 60) + program.alias]["To"] -= 4
    monkeypatch.setattr(ghidra_db, "Database", lambda path: program)
    monkeypatch.setattr(recr, "locate_database", lambda selector: tmp_path / "db.1.gbf")
    return program


def _build(tmp_path: Path, text: str, *options: str) -> int:
    source = tmp_path / "hooks.re.c"
    source.write_text(text)
    return recr.main([str(tmp_path / "input"), "input@saved.gpr", str(source), "-o", str(tmp_path / "out"),
                      "-r", str(tmp_path / "receipt"), *options])


@pytest.mark.parametrize("missing", [False, True])
def test_multiple_units_call_hook_and_original(program, tmp_path: Path, capsys, missing: bool) -> None:
    if missing:
        program.functions[4]["Flags"] = 0x20
    first, second, helpers = tmp_path / "a/hooks.re.c", tmp_path / "b/hooks.re.c", tmp_path / "helpers.re.c"
    for path, value in ((first, 1), (second, 2)):
        path.parent.mkdir()
        (path.parent / "local.h").write_text(f"#define VALUE {value}\n")
    (tmp_path / "common.h").write_text("int @@other(void);\nextern int count;\nint next(void);\n")
    first.write_text("""
        #include "local.h"
        #include "common.h"
        __attribute__((noinline)) static int adjust(void) { return VALUE; }
        int @body(void) {
            count = adjust();
            return other() + @other() + next();
        }
    """)
    second.write_text("""
        #include "local.h"
        #include "common.h"
        __attribute__((noinline)) static int adjust(void) { return VALUE; }
        #if ENABLE
        int @@other(void) { return adjust(); }
        #else
        int @body(void) { return 0; }
        #endif
    """)
    helpers.write_text("int count; int next(void) { return count + ENABLE; }")
    output = tmp_path / "out"
    args = [str(tmp_path / "input"), "input@saved.gpr", str(first), str(second), str(helpers),
            "--hook-entry", f"other={program.other:#x}", "-o", str(output), "--", "-I", str(tmp_path), "-DENABLE=1"]
    for mode in ("--requirements", "--plan"):
        assert recr.main([mode, *args]) == 0
        result = capsys.readouterr()
        assert result.err.count("[-Wmissing-prototype]") == int(missing)
        report = json.loads(result.out)
        assert [(h["name"], h["source"], h["calls_original"]) for h in report["hooks"]] == [
            ("other", str(second), True), ("body", str(first), False),
        ]
        assert list(report["trampolines"]) == ["other"]
        assert not output.exists()
    assert recr.main(args) == 0
    # Each of three calls to body returns 9 (original) + 2 (hook) + 2 (helper).
    assert subprocess.run([output], timeout=5).returncode == 39


def test_multiple_unit_template(program, tmp_path: Path, capsys) -> None:
    program.functions[3]["Flags"] = program.functions[4]["Flags"] = 0x20
    first, second, header = (tmp_path / name for name in ("a.re.c", "b.re.c", "api.h"))
    first.write_text("int @other(void); int @body(void) { return 3; }")
    second.write_text("int @other(void) { return 4; }")
    args = ["--template", str(tmp_path / "input"), "input@saved.gpr", str(first), str(second),
            "body", "oth*", "-o", str(header)]
    assert recr.main(args) == 0
    assert capsys.readouterr().err.count("[-Wmissing-prototype]") == 2
    text = header.read_text()
    assert text.count("other(") == 1 and "spare(" not in text
    assert text.index("extern int other(void);") < text.index("extern int body(void);")
    second.write_text("int @other(void) { return 4; } int @body(void) { return 5; }")
    assert recr.main(args) == 1
    error = capsys.readouterr().err
    assert "multiple definitions" in error and str(first) in error and str(second) in error
    assert header.read_text() == text


@pytest.mark.parametrize(("hook", "original", "same_name"), [
    ("alias", "alias", False), ("alias", "body", False), ("body", "middle", False),
    ("body", "body", True), ("alias", None, False),
])
def test_thunk_build(
    program, tmp_path: Path, hook: str, original: str | None, same_name: bool, capsys: pytest.CaptureFixture[str],
) -> None:
    if same_name:
        program.symbols[1]["Name"] = program.symbols[2]["Name"] = "body"
    result = f"{original}() + 1" if original else "4"
    source = f"int @{hook}(void) {{ return {result}; }}"
    assert _build(tmp_path, source, "--requirements") == 0
    report = json.loads(capsys.readouterr().out)
    resolved, = report["hooks"]
    assert resolved["name"] == hook and resolved["entry"] == program.body
    assert resolved["calls_original"] is (original is not None)
    assert list(report["trampolines"]) == ([hook] if original else [])
    assert _build(tmp_path, source, "-Werror=ignoring-thunk-function") == 0
    before, after = tmp_path / "input", tmp_path / "out"
    assert Binary(after).read(program.alias, 4) == Binary(before).read(program.alias, 4)
    assert Binary(after).read(program.body, 1) == b"\xe9"
    assert subprocess.run([before]).returncode == 9
    assert subprocess.run([after], timeout=5).returncode == 12


def test_skipped_thunk_target_cannot_be_imported(program, tmp_path: Path, capsys) -> None:
    entry = (1 << 60) + program.body
    program.ranges[entry + 1] = program.ranges.pop(entry)
    source = "extern int alias(void); int @other(void) { return alias(); }"
    assert _build(tmp_path, source, "--plan", "-Wno-ghidra-entry-point-mismatch") == 1
    assert "start of a body range" in capsys.readouterr().err


@pytest.mark.parametrize("member", ["middle", "body"])
def test_saved_thunk_overlay(program, tmp_path: Path, capsys, member: str) -> None:
    program.tables["ADDRESS MAP"][1] = {"Space Name": "bank", "Segment": 0, "Deleted": False}
    program.tables["Overlay Spaces"] = {1: {"Overlay Space Name": "bank", "Base Space Name": "ram"}}
    program.tables["Memory Blocks"][1] = {
        "Start Address": (1 << 60) + (1 << 32) + getattr(program, member), "Flags": 5, "Length": 1,
    }
    assert _build(tmp_path, "int @@alias(void) { return 8; }", "--plan") == 1
    assert "Ghidra overlay" in capsys.readouterr().err
    assert _build(tmp_path, "extern int alias(void); int @other(void) { return alias(); }") == 1
    assert "Ghidra overlay" in capsys.readouterr().err
    if member == "middle":
        assert _build(tmp_path, "extern int alias(void); int @body(void) { return alias(); }") == 1
        assert "Ghidra overlay" in capsys.readouterr().err


@pytest.mark.parametrize("space", ["ram", "OTHER"])
def test_saved_overlay_thunk_space(program, tmp_path: Path, capsys, space: str) -> None:
    program.tables["ADDRESS MAP"][1] = {"Space Name": "bank", "Segment": 0, "Deleted": False}
    program.tables["Overlay Spaces"] = {1: {"Overlay Space Name": "bank", "Base Space Name": space}}
    original = program.symbols[2]["Address"]
    program.symbols[2]["Address"] = bank = original + (1 << 32)
    program.ranges[bank] = {"Value": 2, "To": program.ranges.pop(original)["To"] + (1 << 32)}
    saved = ghidra_db.read_program(tmp_path)
    assert saved.reference_sources[program.body] == {None}
    assert (program.middle in saved.references) == (space == "ram")
    assert _build(tmp_path, "int @@alias(void) { return 8; }", "--plan") == 1
    assert "Ghidra overlay" in capsys.readouterr().err


def test_uncommitted_hook_uses_source_prototype(program, tmp_path: Path, capsys) -> None:
    program.functions[3].update({"Flags": 0x20, "Return DataType ID": 0})
    source = """
        typedef int Result;
        Result @@alias(/* { ; */
        #if 1
            void
        #else
            int unused
        #endif
        ) {
            return alias() + 1;
        }
    """
    assert _build(tmp_path, source) == 0
    message = capsys.readouterr().err
    assert f"Saved Ghidra program has no usable prototype for 'body' at {program.body:#x}" in message
    assert "source" in message and message.count("[-Wmissing-prototype]") == 1
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    assert subprocess.run([out], timeout=5).returncode == 12
    assert _build(tmp_path, source, "-Werror", "-Wno-missing-prototype") == 0
    assert "missing-prototype" not in capsys.readouterr().err
    before = out.read_bytes(), receipt.read_bytes()
    assert _build(tmp_path, source, "-Werror") == 1
    assert "[-Werror=missing-prototype]" in capsys.readouterr().err
    assert _build(tmp_path, "long alias(void); " + source) == 1
    assert "conflicting types" in capsys.readouterr().err
    assert (out.read_bytes(), receipt.read_bytes()) == before


def test_missing_prototype_with_system_macro(program, tmp_path: Path) -> None:
    program.functions[3].update({"Flags": 0x20, "Return DataType ID": 0})
    source = "#include <stdbool.h>\nbool @alias(bool a) { return !a; }\n"
    assert _build(tmp_path, source, "--plan") == 0


@pytest.mark.parametrize(("name", "reason"), [("switch", "C keyword"), ("NULL", "macro")])
def test_saved_data_label_name(program, tmp_path: Path, capsys, name: str, reason: str) -> None:
    address = program.alias - 5
    key = (1 << 60) + address
    program.tables["Data"][key] = {"Data Type ID": 1}
    for index, label in enumerate((name, "switch_value"), 10):
        program.symbols[index] = {"Name": label, "Address": key, "Symbol Type": 0, "Namespace": 0}

    source = "int @body(void) { return 4; }"
    assert _build(tmp_path, source) == 0
    message = capsys.readouterr().err
    assert message.count("[-Wghidra-label-name]") == 1
    assert f"'{name}' at {address:#x}" in message and reason in message
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    assert subprocess.run([out], timeout=5).returncode == 12
    before = out.read_bytes(), receipt.read_bytes()
    assert _build(tmp_path, source, "-Werror=ghidra-label-name") == 1
    assert "[-Werror=ghidra-label-name]" in capsys.readouterr().err
    assert (out.read_bytes(), receipt.read_bytes()) == before
    assert _build(tmp_path, source, "--plan", "-Wno-ghidra-label-name", "-Werror") == 0
    assert "ghidra-label-name" not in capsys.readouterr().err

    inputs = [str(tmp_path / "input"), "input@saved.gpr"]
    header = tmp_path / "api.h"
    template = ["--template", *inputs, "-o", str(header)]
    assert recr.main(template) == 0
    assert capsys.readouterr().err.count("[-Wghidra-label-name]") == 1
    contents = header.read_text()
    assert "extern int switch_value;" in contents and f"extern int {name};" not in contents
    assert recr.main([*template, name, "-Wno-ghidra-label-name"]) == 1
    assert reason in capsys.readouterr().err and header.read_text() == contents
    assert recr.main([*template, "switch_v*", "-Werror"]) == 0
    assert "extern int switch_value;" in header.read_text() and not capsys.readouterr().err
    assert recr.main(["--inspect", "--json", *inputs, name]) == 0
    entry, = json.loads(capsys.readouterr().out)["entries"]
    assert entry["address"] == address and entry["declaration"] is None
    assert reason in entry["import_error"]


def test_saved_label_with_raw_declaration(program, tmp_path: Path, capsys) -> None:
    address = program.alias - 5
    key = (1 << 60) + address
    program.tables["Data"][key] = {"Data Type ID": 1}
    program.symbols[10] = {"Name": "switch", "Address": key, "Symbol Type": 0, "Namespace": 0}
    binary, manifest, snapshot = (tmp_path / name for name in ("input", "raw.yaml", "input.gbf"))
    snapshot.touch()
    record: dict[str, int | str] = {"address": address}
    layout = {
        "binary": binary.name, "symbols": {"switch": record},
        "regions": [dict(start_address=0x400000, file_offset=0, length=binary.stat().st_size)],
    }
    args = ["--template", str(manifest), str(snapshot), "switch", "-Werror"]
    manifest.write_text(json.dumps(layout))
    assert recr.main(args) == 1
    assert "[-Werror=ghidra-label-name]" in capsys.readouterr().err
    declaration = 'extern int switch_value __asm__("switch");'
    record["declaration"] = declaration
    manifest.write_text(json.dumps(layout))
    assert recr.main(args) == 0
    assert declaration in (tmp_path / "input.h").read_text()


@pytest.mark.parametrize("declaration, prototype", [
    ("enum State { off = 3, on } @body(void)", "enum State body(void)"),
    ("enum State{off = 3, on}@body(void)", "enum State body(void)"),
    ("int (@body)(void)", "int (body)(void)"),
    ("int ((@@body))(void)", "int ((body))(void)"),
])
def test_hook_declarator_in_template_and_build(program, tmp_path: Path, declaration: str, prototype: str) -> None:
    program.functions[3]["Flags"] = 0x20
    source, header = tmp_path / "hooks.re.c", tmp_path / "api.h"
    # Exercise byte offsets and a call to the original both inside and after the hook.
    text = ('/* π */ ' + declaration + ' { return body() + 1; }\n'
            'int after(void) { return body(); }\n')
    source.write_text(text)
    assert _build(tmp_path, text) == 0
    assert subprocess.run([tmp_path / "out"], timeout=5).returncode == 12
    assert recr.main(["--template", str(tmp_path / "input"), "input@saved.gpr",
                      str(source), "body", "-o", str(header)]) == 0
    assert f"extern {prototype};" in header.read_text()
    assert "off" not in header.read_text()
    assert _build(tmp_path, '#include "api.h"\n' + text) == 0


@pytest.mark.parametrize("text, is_hook", [
    ("int helper(int @body(void));", False),
    ("int @body(int @other(void));", True),
    ("int @other(void); int @body(int a[sizeof(@other())]);", True),
    ("typedef int @body(void);", False),
    ("int (*@body)(void);", False),
    ("int @body(/* no parameters */);", True),
    ("int @body(int x,);", False),
    ("int @body(int x)", False),
    ("int @body(void) = 0;", False),
    ("void helper(void) { int @body(void); }", False),
    ("struct { int x; } @body(void);", True),
])
def test_template_requires_file_scope_function(program, tmp_path: Path, capsys, text: str, is_hook: bool) -> None:
    program.functions[3]["Flags"] = 0x20
    source, header = tmp_path / "hooks.re.c", tmp_path / "api.h"
    header.write_text("previous header")
    source.write_text(text)
    assert recr.main(["--template", str(tmp_path / "input"), "input@saved.gpr",
                      str(source), "body", "-o", str(header)]) == 1
    expected = "cannot extract a C prototype for @body" if is_hook else "no usable import declaration matches 'body'"
    assert expected in capsys.readouterr().err
    assert header.read_text() == "previous header"


def test_template_hook_returning_function_pointer(program, tmp_path: Path) -> None:
    program.functions[3]["Flags"] = 0x20
    source, header = tmp_path / "hooks.re.c", tmp_path / "api.h"
    source.write_text("static inline int (*(@body)(int a[static 2]))(double) { return 0; }")
    assert recr.main(["--template", str(tmp_path / "input"), "input@saved.gpr",
                      str(source), "body", "-o", str(header)]) == 0
    assert "extern int (*(body)(int a[static 2]))(double);" in header.read_text()
    subprocess.run(["gcc", "-Werror", "-x", "c", "-fsyntax-only", "-"], text=True, check=True,
                   cwd=tmp_path, input='#include "api.h"\nint call(int *a) { return body(a)(1.0); }')


@pytest.mark.parametrize("text", [
    "int helper(int @body(void));", "typedef int @body(void);", "int @body;", "int before@body;",
    "int helper(void) { return @body(); }",
])
def test_unrelated_markers_reach_compiler(program, tmp_path: Path, capsys, text: str) -> None:
    program.functions[3]["Flags"] = 0x20
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    out.write_bytes(b"previous")
    receipt.write_bytes(b"receipt")
    assert _build(tmp_path, text) == 1
    error = capsys.readouterr().err
    assert "stray '@' in program" in error and text in error
    assert "missing-prototype" not in error
    assert (tmp_path / "hooks.re.c").read_text() == text
    assert (out.read_bytes(), receipt.read_bytes()) == (b"previous", b"receipt")


def test_missing_hook_grouped_declarations(program, tmp_path: Path, capsys) -> None:
    program.functions[3]["Flags"] = program.functions[4]["Flags"] = 0x20
    source = """
        int @body(void), @other(void);
        static int sum(void) { return body() + other(); }
        int @body(void) { return sum(); }
        int @other(void) { return 0; }
    """
    assert _build(tmp_path, source) == 0
    assert capsys.readouterr().err.count("[-Wmissing-prototype]") == 2
    assert subprocess.run([tmp_path / "out"], timeout=5).returncode == 36


def test_template_source_prototypes(program, tmp_path: Path, capsys) -> None:
    program.functions[3]["Flags"] = program.functions[4]["Flags"] = 0x20
    header, source = tmp_path / "api.h", tmp_path / "hooks.re.c"
    args = ["--template", str(tmp_path / "input"), "input@saved.gpr"]
    assert recr.main([*args, "alias", "-o", str(header)]) == 1
    message = capsys.readouterr().err
    assert "prototype on @alias" in message and "hooks.re.c before the filters" in message
    assert "Commit Params/Return" in message and "recr --docs template" in message
    source.write_text("""
        #include "api.h"
        /* int @ignored(void) { } */
        static const char text[] = "@@ignored";
        int @alias(void), @other(void);
        int @@alias(/* { ; */ void) { return alias() + 1; }
        int @other(void) { return 0; }
        long @spare(long x) { return x; }
    """)
    args.extend([str(source), "-o", str(header)])
    assert recr.main(args) == 0
    assert capsys.readouterr().err.count("[-Wmissing-prototype]") == 2
    full = header.read_text()
    assert "extern int spare(void);" in full and "extern int other(void);" in full
    assert "return" not in full and "ignored" not in full and "__recr_hook_" not in full
    assert recr.main([*args, "ali*", "alias", "-Wno-missing-prototype"]) == 0
    assert not capsys.readouterr().err
    selected = header.read_text()
    assert selected.count("alias(") == 1 and "other" not in selected and "spare" not in selected
    subprocess.run(["gcc", "-Werror", "-x", "c", "-fsyntax-only", "-"], text=True, check=True,
                   cwd=tmp_path, input='#include "api.h"\nint check(void) { return alias(); }')
    assert recr.main([*args, "alias", "-Werror=missing-prototype"]) == 1
    assert "[-Werror=missing-prototype]" in capsys.readouterr().err
    program.functions[3]["Calling Convention ID"] = 3
    assert recr.main([*args, "alias"]) == 1
    assert "no usable prototype" in capsys.readouterr().err
    assert header.read_text() == selected


@pytest.mark.parametrize("hooks", [
    "int @other(void);\nint @alias(int values[sizeof(other())]);\n",
    "int @other(int *p);\nint @alias(int values[sizeof(other(0))]);\n"
    "int @other(int p[sizeof(alias(0))]) { return 0; }\n",
], ids=["declarations", "forward-declaration"])
def test_template_source_declaration_order(program, tmp_path: Path, hooks: str) -> None:
    program.functions[3]["Flags"] = program.functions[4]["Flags"] = 0x20
    source, header = tmp_path / "hooks.re.c", tmp_path / "api.h"
    source.write_text(hooks)
    args = ["--template", str(tmp_path / "input"), "input@saved.gpr", str(source), "-o", str(header)]
    assert recr.main([*args, "alias", "other"]) == 0
    subprocess.run(["gcc", "-Werror", "-x", "c", "-fsyntax-only", "-"], text=True, check=True,
                   cwd=tmp_path, input='#include "api.h"\nint check(int *p) { return alias(p); }')


def test_template_source_requires_prototype(program, tmp_path: Path, capsys) -> None:
    program.functions[3]["Flags"] = 0x20
    source = tmp_path / "hooks.re.c"
    source.write_text("int @body() { return 0; }")
    args = ["--template", str(tmp_path / "input"), "input@saved.gpr", str(source)]
    assert recr.main([*args, "spare"]) == 0
    assert not capsys.readouterr().err
    assert recr.main([*args, "body"]) == 1
    assert "prototype" in capsys.readouterr().err
    assert recr.main([*args, "-o", str(source)]) == 1
    assert "resolves to an input file" in capsys.readouterr().err
    assert source.read_text() == "int @body() { return 0; }"


def test_template_individual_declarators(program, tmp_path: Path, capsys) -> None:
    program.functions[3]["Flags"] = 0x20
    source, header = tmp_path / "hooks.re.c", tmp_path / "api.h"
    args = ["--template", str(tmp_path / "input"), "input@saved.gpr", str(source), "body", "-o", str(header)]
    source.write_text(
        "__attribute__((noinline)) extern int @body(int (*cb)(int, int)) { return cb(1, 2); }"
    )
    assert recr.main(args) == 0
    contents = header.read_text()
    assert "body(int (*cb)(int, int));" in contents
    subprocess.run(["gcc", "-Werror", "-x", "c", "-fsyntax-only", "-"], text=True, check=True,
                   cwd=tmp_path, input='#include "api.h"\nint call(void) { return body(0); }')
    source.write_text("#if 1\nint @body(void) { return 1; }\n#else\nlong @body(long x) { return x; }\n#endif")
    assert recr.main(args) == 1
    assert "multiple definitions" in capsys.readouterr().err
    source.write_text("int @body(void), helper(void);")
    assert recr.main(args) == 1
    assert "cannot extract a C prototype" in capsys.readouterr().err
    assert header.read_text() == contents


def test_missing_hook_requires_source_prototype(program, tmp_path: Path, capsys) -> None:
    program.functions[3]["Flags"] = 0x20
    source = "#define VALUE 4\nint @body(void) { int body = VALUE; return body; }"
    assert _build(tmp_path, source) == 0
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    assert subprocess.run([out], timeout=5).returncode == 12
    before = out.read_bytes(), receipt.read_bytes()
    assert _build(tmp_path, "int @body() { return body(1); }") == 1
    assert "strict-prototypes" in capsys.readouterr().err
    assert (out.read_bytes(), receipt.read_bytes()) == before


@pytest.mark.parametrize(("flags", "convention"), [(0x28, 0), (0x20, 3), (0x50, 0)])
def test_unavailable_hook_abi_still_rejected(program, tmp_path: Path, capsys, flags: int, convention: int) -> None:
    program.functions[3].update({"Flags": flags, "Calling Convention ID": convention})
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    out.write_bytes(b"previous")
    receipt.write_bytes(b"receipt")
    assert _build(tmp_path, "int @body(void) { return 4; }", "-Wno-missing-prototype") == 1
    assert "no usable prototype for 'body'" in capsys.readouterr().err
    assert (out.read_bytes(), receipt.read_bytes()) == (b"previous", b"receipt")


def test_thunk_entry_selection(program, tmp_path: Path, capsys) -> None:
    # Unrelated long function vs a short thunk. Size cannot disambiguate.
    program.symbols[4]["Name"] = "alias"
    hook = "int @@alias(void) { return alias() + 1; }"
    assert _build(tmp_path, hook) == 1
    assert "must match exactly one original function, found 2" in capsys.readouterr().err
    assert recr.main(["--template", str(tmp_path / "input"), "input@saved.gpr", str(tmp_path / "hooks.re.c")]) == 1
    template_error = capsys.readouterr().err
    assert "Candidates are" in template_error and "--hook-entry" not in template_error
    assert _build(tmp_path, hook, "--hook-entry", f"alias={program.alias:#x}") == 0
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    assert subprocess.run([out], timeout=5).returncode == 12
    before = out.read_bytes(), receipt.read_bytes()
    assert _build(tmp_path, hook, "--hook-entry", f"alias={program.alias + 1:#x}") == 1
    message = capsys.readouterr().err
    assert "must match exactly one original function at" in message
    assert f"at {program.alias:#x}" in message and f"at {program.other:#x}" in message
    assert (out.read_bytes(), receipt.read_bytes()) == before
    assert _build(tmp_path, hook, "--hook-entry", f"alias={program.other:#x}") == 0
    assert subprocess.run([out], timeout=5).returncode == 9
    assert out.read_bytes() != before[0]


def test_inspect_thunk_candidates(program, tmp_path: Path, capsys) -> None:
    args = ["--inspect", "--json", str(tmp_path / "input"), "input@saved.gpr", "alias"]
    assert recr.main(args) == 0
    entry, = json.loads(capsys.readouterr().out)["entries"]
    assert entry["target"] == program.body and entry["address"] == program.alias
    assert entry["hook"] == "@" and entry["window"][0] == program.body
    program.symbols[4]["Name"] = "alias"
    assert recr.main(args) == 0
    first, second = json.loads(capsys.readouterr().out)["entries"]
    assert first["target"] == program.body and second["target"] == program.other
    for row in (first, second):
        assert row["normal_error"]["reason"] == "ambiguous-name" and row["hook"] == "@@"
        assert row["hook_entry"] == f"alias={row['address']:#x}"


def test_thunk_refuses_duplicate_hooks_and_interior_reference(program, tmp_path: Path, capsys) -> None:
    hook = "int @alias(void) { return 4; }"
    program.tables["TO REFS"][(1 << 60) + program.body] = {"Ref Data": b""}
    assert _build(tmp_path, hook) == 0
    out, receipt = tmp_path / "out", tmp_path / "receipt"
    before = out.read_bytes(), receipt.read_bytes()
    assert _build(tmp_path, hook + "int @body(void) { return 5; }") == 1
    assert "multiple hooks alias the same function entry" in capsys.readouterr().err
    second = tmp_path / "second.re.c"
    second.write_text("int @body(void) { return 5; }")
    assert _build(tmp_path, hook, str(second)) == 1
    assert "multiple hooks alias the same function entry" in capsys.readouterr().err
    assert (out.read_bytes(), receipt.read_bytes()) == before
    program.tables["TO REFS"][(1 << 60) + program.body + 5] = {"Ref Data": b""}
    assert _build(tmp_path, hook) == 1
    error = capsys.readouterr().err
    assert "reference into replacement body of 'alias'" in error and "in 'body'" in error
    assert (out.read_bytes(), receipt.read_bytes()) == before
    program.tables["TO REFS"][(1 << 60) + program.body + 1] = {"Ref Data": b""}
    assert _build(tmp_path, hook) == 1
    assert "reference into its entry window" in capsys.readouterr().err
    assert (out.read_bytes(), receipt.read_bytes()) == before


def test_thunk_chain(program, tmp_path: Path) -> None:
    saved = ghidra_db.read_program(tmp_path)
    assert saved.thunk_targets == {program.alias: program.body, program.middle: program.body}
    assert saved.thunk_edges == {program.alias: program.middle, program.middle: program.body}
    assert saved.signatures["alias", program.alias] == 3
    program.symbols[3]["Address"] = 6 << 60
    with pytest.raises(ParseError, match="unsupported Ghidra thunk target address space"):
        ghidra_db.read_program(tmp_path)
    program.symbols[3]["Address"] = 5 << 60
    saved = ghidra_db.read_program(tmp_path)
    assert not saved.thunk_targets
    assert saved.thunk_edges == {program.alias: program.middle}
    assert saved.signatures["alias", program.alias] == 3


@pytest.mark.parametrize("program", [True], indirect=True)
def test_indirect_intermediate_thunk(program, tmp_path: Path) -> None:
    assert _build(tmp_path, "int @alias(void) { return 4; }") == 0
    before, after = tmp_path / "input", tmp_path / "out"
    assert Binary(after).read(program.middle, 2) == Binary(before).read(program.middle, 2)
    assert subprocess.run([after], timeout=5).returncode == 12
    saved = ghidra_db.read_program(before)
    assert saved.reference_sources == {program.middle: {program.alias}, program.body: {program.middle}}
    program.tables["ADDRESS MAP"][1] = {"Space Name": "bank", "Segment": 0, "Deleted": False}
    program.tables["Overlay Spaces"] = {1: {"Overlay Space Name": "bank", "Base Space Name": "ram"}}
    program.tables["Memory Blocks"][1] = {
        "Start Address": (1 << 60) + (1 << 32) + program.alias, "Flags": 5, "Length": 1,
    }
    assert ghidra_db.read_program(before).reference_sources == saved.reference_sources
    assert _build(tmp_path, "int @other(void) { return 4; }") == 0
    assert Binary(after).read(program.middle, 2) == Binary(before).read(program.middle, 2)
    assert subprocess.run([after], timeout=5).returncode == 9
    program.symbols[3]["Address"] = 5 << 60
    assert ghidra_db.read_program(before).reference_sources == {program.middle: {program.alias}}


@pytest.mark.parametrize("isa", ["ppc64", "ppc64le"])
def test_ppc_thunk_original(tmp_path: Path, monkeypatch, isa: str) -> None:
    source = _PROGRAM.replace("begin transform", """
        begin alias
        b transform
        end alias
        begin transform
        addis 2,12,1
        addi 2,2,-8
        .localentry transform,.-transform
    """)
    path = build(tmp_path, isa, source, "input")
    image = Binary(path)
    entry, alias, spare = (image.symbol_address(n) for n in ("transform", "alias", "spare"))
    functions = [
        Function("alias", -1, alias, 4), Function("transform", -1, entry, 8),
        Function(".transform", -1, entry + 8, 12), Function("spare", -1, spare, 516),
    ]
    saved = ghidra_db.SavedProgram(
        database=_Tables(), parsed=ParseResult(isa, functions),
        symbols={5: {"Symbol Type": 6, "Namespace": 1, "Variable Offset": 0, "Datatype": 1}},
        functions={1: {"Return DataType ID": 1, "Flags": 48, "Calling Convention ID": 0}},
        signatures={(f.name, f.start_address): 1 for f in functions}, externals={}, labels=[],
        references=set(), local_jumps=set(), digest=sha256(path.read_bytes()).hexdigest(),
        thunk_targets={alias: entry},
    )
    monkeypatch.setattr(recr, "read_program", lambda _: saved)
    monkeypatch.setattr(recr, "locate_database", lambda _: tmp_path / "db.1.gbf")
    text = "int @alias(int value) { return transform(value) + 7; }"
    assert _build(tmp_path, text, "--cc", shlex.join(compiler(isa))) == 0
    assert Binary(tmp_path / "out").read(entry, 8) == image.read(entry, 8)
    assert run(isa, tmp_path / "out") == run(isa, path) + 7


@pytest.mark.parametrize("flags", [0x20, 0x30])
def test_thunk_uses_target_abi_checks(program, tmp_path: Path, capsys, flags: int) -> None:
    program.functions[3]["Flags"] = flags
    program.symbols[3]["Name"] = "__addtf3"
    program.functions[3]["Return DataType ID"] = 2  # A void result for this helper is unsafe.
    assert _build(tmp_path, "void @alias(void) {}") == 1
    assert "no usable prototype for '__addtf3'" in capsys.readouterr().err


def test_thunk_import_preserves_unrelated_duplicates(program, tmp_path: Path, capsys) -> None:
    program.symbols[4]["Name"] = "middle"
    assert _build(tmp_path, "int middle(void); int @body(void) { return middle(); }") == 1
    detail = f"ambiguous exported symbol 'middle'. Candidate addresses are {program.middle:#x}, {program.other:#x}"
    assert detail in capsys.readouterr().err
    assert recr.main(["--template", str(tmp_path / "input"), "input@saved.gpr", "middle"]) == 1
    message = capsys.readouterr().err
    assert detail in message and "extern declaration" not in message


@pytest.mark.parametrize("committed", [True, False])
def test_saved_split_import(program, tmp_path: Path, capsys, committed: bool) -> None:
    cold = program.alias - 5
    program.ranges[(1 << 60) + cold] = {"To": (1 << 60) + cold + 4, "Value": 4}
    if not committed:
        program.functions[4]["Flags"] = 0x20
    header = tmp_path / "api.h"
    template = ["--template", str(tmp_path / "input"), "input@saved.gpr", "-o", str(header)]
    assert recr.main([*template, "oth*"]) == (0 if committed else 1)
    if committed:
        assert "extern int other(void);" in header.read_text()
    else:
        message = capsys.readouterr().err
        assert f"no committed prototype for 'other' at {program.other:#x}" in message
        assert "verify the ABI" in message and "extern declaration" in message and ".re.c file" in message
        assert "Omit this name from the template filters" in message and "For a hook template" in message
    source = ("" if committed else "extern int other(void); ") + "int @body(void) { return other(); }"
    assert _build(tmp_path, source, "--plan") == 0
    report = json.loads(capsys.readouterr().out)
    assert report["success"] and not report["trampolines"]
    assert _build(tmp_path, source) == 0
    assert subprocess.run([tmp_path / "out"], timeout=5).returncode == 27
    outputs = [tmp_path / "out", tmp_path / "receipt"]
    before = [path.read_bytes() for path in outputs]
    reason = f"first range starts at {cold:#x}, away from entry {program.other:#x}"
    assert _build(tmp_path, "int @other(void) { return 0; }") == 1
    message = capsys.readouterr().err
    assert reason in message and "Use @@other" in message
    assert "cold block" in message and "recr --docs troubleshooting" in message
    assert [path.read_bytes() for path in outputs] == before
    assert _build(tmp_path, "int @@other(void) { return other() + 1; } int @body(void) { return other(); }") == 0
    # A call to a hooked name from the extension resolves to its original.
    assert subprocess.run([tmp_path / "out"], timeout=5).returncode == 27


@pytest.mark.parametrize(("key", "name"), [(2, "alias"), (3, "alias"), (2, "body")])
def test_saved_split_thunk_import(program, tmp_path: Path, capsys, key: int, name: str) -> None:
    if name == "body":
        # The valid body and a same-named split thunk both select the same hook target.
        program.symbols[2]["Name"] = "body"
    cold = program.alias - 5
    program.ranges[(1 << 60) + cold] = {"To": (1 << 60) + cold + 4, "Value": key}
    source = "extern int alias(void); int @other(void) { return alias(); }"
    assert _build(tmp_path, source, "-Werror=ghidra-noncontiguous-function") == 0
    hook, header = tmp_path / "template.re.c", tmp_path / "api.h"
    hook.write_text(f"int @@{name}(void) {{ return 2; }}")
    template = ["--template", str(tmp_path / "input"), "input@saved.gpr", str(hook), f"{name}*", "-o", str(header)]
    assert recr.main(template) == 0
    assert f"extern int {name}(void);" in header.read_text()
    # Truncate the intermediate JMP or terminal MOV by one byte.
    start, size = (program.middle, 2) if key == 2 else (program.body, 5)
    program.ranges[(1 << 60) + start]["To"] = (1 << 60) + start + size - 2
    assert _build(tmp_path, source) == 1
    assert "first instruction extends past" in capsys.readouterr().err
    assert recr.main(template) == 1
    message = capsys.readouterr().err
    assert f"hook {name!r}" in message and f"at {start:#x}" in message and "first instruction extends past" in message


@pytest.mark.parametrize(("target", "message"), [(1, "circular"), (6, "missing Ghidra thunk target")])
def test_invalid_thunk_chain(program, tmp_path: Path, target: int, message: str) -> None:
    program.thunks[2]["Linked Function ID"] = target
    with pytest.raises(ParseError, match=message):
        ghidra_db.read_program(tmp_path)


def test_thunk_split_target_and_bias(program, tmp_path: Path) -> None:
    saved = ghidra_db.read_program(tmp_path)
    bias = 0x400000
    alias, middle, body, *_ = [replace(f, start_address=f.start_address - bias) for f in saved.parsed.functions]
    split = SplitFunction(body, ((body.start_address, body.start_address + 5), (0x2000, 0x2001)))
    for splits in ([split], []):
        exports = database_exports(saved, [alias, middle], [], X86_64, bias=bias, split_functions=splits,
                                   imports={}, plt_hooks={}, dll_imports={})
        if splits:
            selected, _ = recr._select_hook_function("alias", exports, Diagnostics("recr"))
            assert selected is body
            assert exports.function_declarations["alias", body.start_address] == "extern int alias(void);"
        else:
            with pytest.raises(recr.HookError, match="no mapped Ghidra thunk target"):
                recr._select_hook_function("alias", exports, Diagnostics("recr"))
