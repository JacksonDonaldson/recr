"""Check forwarded C diagnostics against the spelling of hooks in the source."""

from __future__ import annotations

from pathlib import Path
import re
import shutil

import pytest

from recompiler.compiler import CompilerError, compile_rec, discover_hooks
from recompiler.c_source import rewrite_hooks, source_prototypes
from recompiler.target import Target, X86_64


COMPILERS = ["gcc", pytest.param("clang", marks=pytest.mark.skipif(not shutil.which("clang"), reason="needs Clang"))]


def _compile(tmp_path: Path, compiler: str, text: str, *flags: str) -> None:
    source = tmp_path / "hooks.re.c"
    source.write_text(text + "\n")
    hooks, forced = discover_hooks(source, text, list(flags), compiler, tmp_path, X86_64)
    compile_rec(
        source, text, hooks, {"foo": "extern int foo(void);", "bar": "extern int bar(void);"},
        list(flags), compiler, tmp_path, X86_64, forced=forced,
    )


def _check_location(output: str, line: str, number: int, token: str, kind: str, *, last: bool = False) -> None:
    index = line.rindex(token) if last else line.index(token)
    message = f"hooks.re.c:{number}:{index + 1}: {kind}:"
    assert message in output
    _, excerpt, pointer = output.split(message, 1)[1].splitlines()[:3]
    assert re.sub(r"^\s*\d+ \| ", "", excerpt) == line
    assert re.sub(r"^\s*\| ", "", pointer).index("^") == index


@pytest.mark.parametrize("compiler", COMPILERS)
def test_multiple_hooks_and_preprocessing(tmp_path, capsys, compiler):
    line = "int @foo(void); int @@bar(void) { /* before */  int unused; return @foo(); }"
    _compile(tmp_path, compiler, "#define OTHER 1\n" + line, "-Wunused-variable")
    output = capsys.readouterr().err
    assert "__recr_hook_" not in output
    _check_location(output, line, 2, "unused", "warning")


@pytest.mark.parametrize("compiler", COMPILERS)
def test_error_and_note_on_hook_names(tmp_path, compiler):
    line = "long @@bar(void) { return 0; }"
    with pytest.raises(CompilerError) as exc:
        _compile(tmp_path, compiler, "int @foo(void);\n" + line)
    output = str(exc.value)
    assert "__recr_hook_" not in output
    assert re.search("error: .*'@@bar'", output)
    _check_location(output, line, 2, "@@bar", "error")
    assert "note:" in output
    assert "extern __typeof__(bar) @@bar;" in output
    if compiler == "gcc":
        assert len(re.findall(r"\^~~~~$", output, re.MULTILINE)) == 2


@pytest.mark.parametrize("compiler", COMPILERS)
def test_error_after_hook_call_and_note_before_it(tmp_path, compiler):
    line = "int @foo(void) { return @foo(42); } int @@bar(void);"
    with pytest.raises(CompilerError) as exc:
        _compile(tmp_path, compiler, line)
    output = str(exc.value)
    assert "__recr_hook_" not in output
    _check_location(output, line, 1, "@foo" if compiler == "gcc" else "42", "error", last=True)
    _check_location(output, line, 1, "@foo", "note")


def test_warning_with_tab_and_macro(tmp_path, capsys):
    line = "int @@bar(void) {\tTYPE  unused; return 1; }"
    _compile(tmp_path, "gcc", "#define TYPE unsigned long\nint @foo(void);\n" + line, "-Wunused-variable")
    output = capsys.readouterr().err
    _check_location(output, line.expandtabs(), 3, "unused", "warning")


def test_error_without_excerpt(tmp_path):
    line = "int @foo(void) { return unknown; } int @@bar(void);"
    with pytest.raises(CompilerError) as exc:
        _compile(tmp_path, "gcc", line, "-fno-diagnostics-show-caret")
    output = str(exc.value)
    assert "In function '@foo'" in output
    assert f"hooks.re.c:1:{line.index('unknown') + 1}: error:" in output
    assert line not in output


@pytest.mark.parametrize("compiler", COMPILERS)
def test_fixit_after_hook(tmp_path, compiler):
    line = "int @foo(void); int @@bar(void) { return 1 }"
    with pytest.raises(CompilerError) as exc:
        _compile(tmp_path, compiler, line, "-fdiagnostics-parseable-fixits")
    output = str(exc.value)
    _check_location(output, line, 1, " }", "error")
    column = line.index(" }") + 1
    assert f'{{1:{column}-1:{column}}}:";"' in output
    assert re.search(r"^(?:\s*\| )?" + " " * line.index(" }") + ";$", output, re.MULTILINE)


@pytest.mark.parametrize("compiler", COMPILERS)
def test_literals_and_unrelated_names(tmp_path, compiler):
    line = 'int @foo(void); int @@bar(void) { (void)"__recr_hook_bar"; return __recr_hook_bar_extra; }'
    with pytest.raises(CompilerError) as exc:
        _compile(tmp_path, compiler, line)
    output = str(exc.value)
    assert re.search("error: .*'__recr_hook_bar_extra'", output)
    _check_location(output, line, 1, "__recr_hook_bar_extra", "error")


def test_warning_before_hook_and_unrelated_header(tmp_path, capsys):
    line = "static int unused; int @foo(void); int @@bar(void) { return 7; }"
    header = "static int header_unused;"
    (tmp_path / "other.h").write_text(header + "\n")
    _compile(tmp_path, "gcc", '#include "other.h"\n' + line, "-Wunused-variable")
    output = capsys.readouterr().err
    _check_location(output, line, 2, "unused", "warning")
    assert f"other.h:1:{header.index('header_unused') + 1}: warning:" in output
    assert header in output


@pytest.mark.parametrize("flag", ["-fno-diagnostics-show-line-numbers", "-fno-show-column"])
def test_warning_with_reduced_gutter(tmp_path, capsys, flag):
    line = "int @foo(void); int @@bar(void) { int unused; return 7; }"
    _compile(tmp_path, "gcc", line, "-Wunused-variable", flag)
    output = capsys.readouterr().err
    assert "__recr_hook_" not in output
    excerpt, pointer = output.splitlines()[-2:]
    assert pointer.index("^") == excerpt.index("unused")


@pytest.mark.parametrize("compiler", COMPILERS)
def test_error_in_macro_after_hook(tmp_path, compiler):
    line = "int @foo(void) { return ERR; }"
    with pytest.raises(CompilerError) as exc:
        _compile(tmp_path, compiler, "#define ERR xyz\nint @@bar(void);\n" + line)
    _check_location(str(exc.value), line, 3, "ERR", "error")


@pytest.mark.parametrize("compiler", COMPILERS)
def test_warning_in_hook_body(tmp_path, capsys, compiler):
    line = "  int   unused; return 0;"
    _compile(tmp_path, compiler, f"int @foo(void); int @@bar(void) {{\n{line}\n}}", "-Wunused-variable")
    _check_location(capsys.readouterr().err, line, 2, "unused", "warning")


@pytest.mark.skipif(not shutil.which("clang"), reason="needs Clang")
def test_multiline_range(tmp_path):
    with pytest.raises(CompilerError) as exc:
        _compile(tmp_path, "clang", "int @@bar(void);\nint @foo(void) { return 1 +\n @foo; }", "-Werror")
    output = str(exc.value)
    assert "__recr_hook_" not in output
    assert re.search(r" @foo; }\n(?:\s*\| )? ~~~~\s*$", output, re.MULTILINE)


@pytest.mark.parametrize("compiler", COMPILERS)
@pytest.mark.parametrize("line, warning", [
    ("enum State { off, on } (@state)(void) { int unused; return state(); }", "-Wunused-variable"),
    ("int @state(int unused) { return 0; }", "-Wunused-parameter"),
])
def test_inferred_hook_preserves_locations(tmp_path, capsys, compiler, line, warning):
    source = tmp_path / "hooks.re.c"
    source.write_text(line + "\n")
    compile_rec(source, line, ("state",), {}, [warning], compiler, tmp_path, X86_64)
    _check_location(capsys.readouterr().err, line, 1, "unused", "warning")


@pytest.mark.parametrize("compiler", COMPILERS)
def test_inline_type_error_location(tmp_path, compiler):
    line = "enum State { off, on = BAD } @foo(void) { return on; }"
    source = tmp_path / "hooks.re.c"
    source.write_text(line + "\n")
    with pytest.raises(CompilerError) as exc:
        compile_rec(source, line, ("foo",), {}, [], compiler, tmp_path, X86_64)
    _check_location(str(exc.value), line, 1, "BAD", "error")


@pytest.mark.parametrize("compiler", COMPILERS)
def test_inferred_hook_scopes(tmp_path, compiler):
    text = """
        struct { int x; } @object(void) { return object(); }
        union Result {
            struct { int i; } nested;
            double d;
        } @result(void) { return result(); }
        int (*(@select)(int i))(double) { return select(i); }
        int @value(int value) { return value; }
        int @local(void) { int local = 4; return local; }
        int after(void);
        int after(void) { return object().x + select(1)(0) + value(2) + local(); }
    """
    source = tmp_path / "hooks.re.c"
    source.write_text(text)
    hooks = ("object", "result", "select", "value", "local")
    flags = ["-Werror", "-Wmissing-prototypes", "-Wnested-externs"]
    compile_rec(source, text, hooks, {}, flags, compiler, tmp_path, X86_64)


@pytest.mark.parametrize("compiler", COMPILERS)
def test_inferred_hook_rejects_redeclared_parameter(tmp_path, compiler):
    text = "int @foo(int a) { int a = 3; return a; }"
    source = tmp_path / "hooks.re.c"
    source.write_text(text)
    with pytest.raises(CompilerError, match="redefinition|redeclared"):
        compile_rec(source, text, ("foo",), {}, [], compiler, tmp_path, X86_64)


@pytest.mark.parametrize("compiler", COMPILERS)
def test_inferred_hook_type_specifiers(tmp_path, compiler):
    text = """
        __typeof__(1 + (int)sizeof(")")) @number(void) { return number(); }
        _Complex double @value(void) { return value(); }
        _Atomic(int) @counter(void) { return counter(); }
        __complex__ double @answer(void) { return answer(); }
        int @get(int * __attribute__((unused)) a) { return *a; }
        long __attribute__((unused)) int @result(void) { return 1; }
        #if defined(__BITINT_MAXWIDTH__)
        unsigned _BitInt(8) @byte(void) { return 1; }
        #endif
    """
    source = tmp_path / "hooks.re.c"
    source.write_text(text)
    hooks, _ = discover_hooks(source, text, [], compiler, tmp_path, X86_64)
    compile_rec(source, text, hooks, {}, [], compiler, tmp_path, X86_64)
    rewritten, names, _ = rewrite_hooks(text, template=True)
    prototypes = source_prototypes(rewritten, set(names))
    for line in text.splitlines():
        if "@" in line:
            signature = line.strip().split(" {")[0].replace("@", "")
            assert f"extern {signature};" in prototypes.values()


@pytest.mark.skipif(not shutil.which("arm-none-eabi-gcc"), reason="needs ARM GCC")
@pytest.mark.parametrize("line, declarations", [
    ("int @foo(void) { int unused; return 7; }", {"foo": "extern int foo(void);"}),
    ("enum State { off, on } (@foo)(void) { int unused; return foo(); }", {}),
])
def test_mixed_arm_attribute_preserves_locations(tmp_path, capsys, line, declarations):
    text = line + "\n/* unrelated line */\n"
    source = tmp_path / "hooks.re.c"
    source.write_text(text)
    target = Target("armv7a", "EM_ARM", 32, arm_mixed=True)
    compile_rec(
        source, text, ("foo",), declarations, ["-Wunused-variable"], target.compiler,
        tmp_path, target, arm_states={"foo": "armv7a_thumb"},
    )
    _check_location(capsys.readouterr().err, line, 1, "unused", "warning")
    assert '__attribute__((target("thumb")))' in (tmp_path / "extension.i").read_text()


@pytest.mark.parametrize("compiler", COMPILERS)
def test_static_assertion_message_is_preserved(tmp_path, compiler):
    line = '_Static_assert(0, "__recr_hook_foo"); int @foo(void) { return 2; }'
    with pytest.raises(CompilerError) as exc:
        _compile(tmp_path, compiler, line)
    assert re.search("error: .*__recr_hook_foo", str(exc.value))


def test_gcc_cropped_excerpt(tmp_path, capsys):
    line = "int @foo(void) { int unused; return 1; }"
    _compile(tmp_path, "gcc", line, "-Wunused-variable", "-fmessage-length=45")
    _check_location(capsys.readouterr().err, line, 1, "unused", "warning")
