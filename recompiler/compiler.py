"""Compile a .re.c translation unit into a statically linkable object."""

from __future__ import annotations

from collections.abc import Iterator
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from recompiler.target import Target


HOOK_PREFIX = "__recr_hook_"
_C_TOKENS = re.compile(
    r'/\*.*?\*/|//[^\n]*|"(?:\\[\s\S]|[^"\\])*"|'
    r"'(?:\\[\s\S]|[^'\\])*'|@(?P<force>@)?(?P<hook>[A-Za-z_][A-Za-z_0-9]*)",
    re.DOTALL,
)
_HOOK_TOKENS = re.compile(
    _C_TOKENS.pattern + rf"|^[ \t]*#(?:\\\n|[^\n])*|\b{HOOK_PREFIX}(?P<original>[A-Za-z_]\w*)\b|[{{}};]",
    re.DOTALL | re.MULTILINE,
)
_DECLARATION_TOKENS = re.compile(_C_TOKENS.pattern + r"|[(),=]|\b(?:extern|static|inline)\b", re.DOTALL)
_STRICT_PROTOTYPES = '#pragma GCC diagnostic push\n#pragma GCC diagnostic error "-Wstrict-prototypes"\n'
_DIAGNOSTIC = re.compile(
    r"^(?P<file>.+?):\d+(?::\d+)?: (?P<kind>error|warning|note): (?P<message>.*)$"
)
_CONFLICT = re.compile(
    r"(?:conflicting types for|(?:static|non-static) declaration of|)"
    r"\s*['‘]([A-Za-z_]\w*)['’](?: redeclared as different kind of symbol)?"
)


def _report_output(result: subprocess.CompletedProcess[str]) -> None:
    if result.stdout:
        sys.stdout.write(result.stdout)
    if result.stderr:
        sys.stderr.write(result.stderr)


class CompilerError(ValueError):
    """A failed compiler invocation with its original diagnostics."""

    def __init__(self, summary: str, result: subprocess.CompletedProcess[str]) -> None:
        self.summary = summary
        self.result = result
        detail = result.stderr.strip() or result.stdout.strip()
        super().__init__(f"{summary}\n{detail}" if detail else summary)

    def report_output(self) -> None:
        _report_output(self.result)


def rewrite_hooks(source: str) -> tuple[str, tuple[str, ...], frozenset[str]]:
    hooks: dict[str, None] = {}
    forced: set[str] = set()

    def replace(match: re.Match[str]) -> str:
        name = match["hook"]
        if name is None:
            return match[0]
        hooks[name] = None
        if match["force"]:
            forced.add(name)
        return HOOK_PREFIX + name

    rewritten = _C_TOKENS.sub(replace, source)
    return rewritten, tuple(hooks), frozenset(forced)


def _hook_declarators(
    rewritten: str, missing: set[str],
) -> Iterator[tuple[int, re.Match[str], list[str]]]:
    """Locate file-scope hook declarations and definitions before preprocessing."""
    depth = start = 0
    originals = []
    for match in _HOOK_TOKENS.finditer(rewritten):
        token = match[0]
        if token == "}":
            depth -= 1
        if depth == 0:
            if match["original"] in missing:
                originals.append(match["original"])
            elif token in ("{", ";") and originals:
                yield start, match, originals
                originals = []
            if token in (";", "}") or (not originals and token.lstrip().startswith("#")):
                start = match.end()
        if token == "{":
            depth += 1


def _source_prototype(signature: str, name: str) -> str | None:
    """Keep one function declarator, dropping comments and definition-only specifiers."""
    depth = copied = 0
    parts = []
    for match in _DECLARATION_TOKENS.finditer(signature):
        token = match[0]
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        elif not depth and token in (",", "="):
            # A grouped declaration or initializer could leak unrelated symbols.
            return None
        elif token.startswith("/") or (not depth and token in ("extern", "static", "inline")):
            parts.extend((signature[copied:match.start()], " "))
            copied = match.end()
    parts.append(signature[copied:])
    signature = "".join(parts).strip()
    before, _, after = signature.partition(HOOK_PREFIX + name)
    if depth or not before or not re.match(r"\s*\(\s*[^)\s]", after) or not signature.endswith(")"):
        return None
    return f"extern {before}{name}{after};"


def source_prototypes(rewritten: str, missing: set[str]) -> dict[str, str]:
    """Copy marked C prototypes into a header under the originals' names."""
    declarations = {}
    definitions = set()
    for start, end, names in _hook_declarators(rewritten, missing):
        if len(names) != 1:
            continue
        name, = names
        if end[0] == "{":
            if name in definitions:
                raise ValueError(f"cannot choose between multiple definitions of @{name} before preprocessing")
            definitions.add(name)
        elif name in declarations:
            continue
        signature = _source_prototype(rewritten[start:end.start()], name)
        if signature:
            declarations[name] = signature
    if absent := missing - declarations.keys():
        name = min(absent)
        raise ValueError(f"cannot extract a C prototype for @{name}. Use a separate declaration and (void) for no parameters")
    return declarations


def _declare_originals(rewritten: str, missing: set[str], visibility: str) -> str:
    """Let the C compiler derive an original's type from its hook declarator."""
    parts = []
    copied = 0
    for start, match, names in _hook_declarators(rewritten, missing):
        # Repeat just the declarator at file scope, after any local
        # includes and typedefs. Let C check the prototype and definition.
        signature = rewritten[start:match.start()]
        line = 1 + rewritten.count("\n", 0, start)
        parts.append(rewritten[copied:start])
        copied = start if match[0] == "{" else match.end()
        resume = line + rewritten.count("\n", start, copied)
        parts.append(
            f"\n{_STRICT_PROTOTYPES}#line {line}\n{signature};\n#pragma GCC diagnostic pop\n"
        )
        parts.extend(f"extern __typeof__({HOOK_PREFIX}{name}) {name}{visibility};\n" for name in names)
        parts.append(f"#line {resume}\n")
    parts.append(rewritten[copied:])
    return "".join(parts)


def _shadowed(stderr: str, header: Path, names: set[str], protected: set[str]) -> set[str]:
    found: set[str] = set()
    pending = None
    for line in stderr.splitlines():
        diagnostic = _DIAGNOSTIC.match(line)
        if diagnostic is None:
            continue
        kind = diagnostic["kind"]
        if kind == "error":
            match = _CONFLICT.match(diagnostic["message"])
            pending = match[1] if match else None
            if pending in protected:
                return set()
        elif kind == "warning":
            pending = None
        elif pending is not None and pending in names and diagnostic["file"] == str(header):
            found.add(pending)
    return found


def _coff_link_flags(flags: list[str]) -> tuple[list[str], list[str]]:
    """Separate Clang compile arguments from GNU driver link arguments."""
    compile_flags = []
    link_flags = []
    pending = compile_flags
    for flag in flags:
        if pending is link_flags:
            link_flags.append(flag)
            pending = compile_flags
        elif flag in ("-l", "-L", "-Xlinker"):
            link_flags.append(flag)
            pending = link_flags
        elif flag.startswith(("-l", "-L", "-Wl,")) or flag.lower().endswith((".a", ".o", ".obj", ".lib")):
            link_flags.append(flag)
        else:
            compile_flags.append(flag)
    if pending is link_flags:
        raise ValueError("missing argument for a COFF linker option")
    return compile_flags, link_flags


def _optional_import(declaration: str) -> str:
    # The import header includes symbols unrelated to the extension. A
    # compiler without an optional float type can still compile those uses.
    conditions = []
    if re.search(r"\b_Float16\b", declaration):
        conditions.append("defined(__FLT16_MANT_DIG__)")
    if re.search(r"\b__float128\b", declaration):
        conditions.append("(defined(__SIZEOF_FLOAT128__) || defined(__FLOAT128__))")
    if conditions:
        return f"#if {' && '.join(conditions)}\n{declaration}\n#endif"
    return declaration


def import_header(declarations: dict[str, str]) -> str:
    """Render the same import declarations for standalone and compiler headers."""
    return (
        "#include <stddef.h>\n#include <stdint.h>\ntypedef __PTRDIFF_TYPE__ ssize_t;\n"
        + "\n".join(_optional_import(declaration) for declaration in declarations.values()) + "\n"
    )


def compile_rec(
    source: Path, rewritten: str, hooks: tuple[str, ...],
    declarations: dict[str, str], flags: list[str], compiler: str, directory: Path,
    target: Target, *, shadowed_imports: set[str] | None = None,
    arm_states: dict[str, str] | None = None,
) -> Path:
    header = directory / "imports.h"
    translation_unit = directory / "extension.c"
    obj = directory / "extension.o"
    roots = ["-Wl,--gc-sections", *(f"-Wl,-u,{HOOK_PREFIX}{name}" for name in hooks)] if hooks else []
    try:
        driver = shlex.split(compiler)
    except ValueError as exc:
        raise ValueError(f"invalid GCC command {compiler!r}. {exc}. Check --cc or CC") from exc
    if not driver:
        raise ValueError(f"missing GCC executable for {target.isa}. Set --cc or CC to a compiler command")
    pe = target.pe_image_base is not None
    diagnostic_format = () if Path(driver[0]).name == "zig" else ("-fdiagnostics-format=text",)
    direct_pie = target.position_independent and target.machine in ("EM_X86_64", "EM_AARCH64")
    code_model = () if pe else (
        ("-fPIE",) if direct_pie
        else ("-fno-pie", "-fno-pic")
    )
    command = [
        *driver, *target.compiler_flags, "-std=gnu17", "-Os", *code_model,
        "-fno-builtin", "-fno-stack-protector",
        *(("-fasynchronous-unwind-tables",) if pe else ("-fno-asynchronous-unwind-tables", "-fno-unwind-tables")),
        "-fno-jump-tables", "-ffunction-sections",
        "-fdata-sections", "-fno-lto", "-Werror=implicit-function-declaration",
        "-iquote", str(source.parent), "-include", str(header), "-static",
        "-r", "-nostdlib", *([] if pe else ["-no-pie"]), *roots,
        str(translation_unit), *flags, *diagnostic_format, "-fdiagnostics-color=never", "-o", str(obj),
    ]
    link_command = None
    if target.guard_cf:
        compile_flags, link_flags = _coff_link_flags(flags)
        partial = directory / "guarded.o"
        command = [
            *driver, *target.compiler_flags, "-std=gnu17", "-Os", "-fno-builtin",
            "-fno-stack-protector", "-fasynchronous-unwind-tables", "-fno-jump-tables",
            "-ffunction-sections", "-fdata-sections", "-fno-lto",
            "-Werror=implicit-function-declaration", "-iquote", str(source.parent),
            "-include", str(header), *compile_flags, "-Xclang", "-cfguard",
            "-fno-optimize-sibling-calls", "-fno-color-diagnostics",
            "-c", str(translation_unit), "-o", str(partial),
        ]
        link_command = [
            target.compiler, "-r", "-nostdlib", *roots, str(partial), *link_flags, "-o", str(obj),
        ]
    protected = {*hooks, *(HOOK_PREFIX + name for name in hooks)}
    # The placed object binds imports directly to this image or its PLT.
    visibility = ' __attribute__((visibility("hidden")))' if not pe and direct_pie else ""
    if arm_states:
        # Keep a single translation unit so that static helpers and globals are shared.
        for start, match, names in reversed(list(_hook_declarators(rewritten, set(arm_states)))):
            if match[0] == "{":
                mode = "thumb" if arm_states[names[0]] == "armv7a_thumb" else "arm"
                attribute = f' __attribute__((target("{mode}"))) '
                rewritten = rewritten[:start] + attribute + rewritten[start:]
    if missing := set(hooks) - declarations.keys():
        rewritten = _declare_originals(rewritten, missing, visibility)
    translation_unit.write_text(f"#line 1 {json.dumps(str(source))}\n{rewritten}", encoding="utf-8")
    if visibility:
        declarations = {
            name: declaration.removesuffix(";") + visibility + ";"
            for name, declaration in declarations.items()
        }
    imported = {name: declaration for name, declaration in declarations.items() if name not in hooks}
    hook_declarations = "\n".join(
        f"{declarations[name]}\nextern __typeof__({name}) {HOOK_PREFIX}{name};"
        for name in hooks if name in declarations
    )
    while True:
        header.write_text(
            import_header(imported)
            + _STRICT_PROTOTYPES
            + hook_declarations + "\n#pragma GCC diagnostic pop\n",
            encoding="utf-8",
        )
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"},
            )
        except FileNotFoundError as exc:
            raise ValueError(f"{'Clang' if target.guard_cf else 'GCC'} executable {driver[0]!r} was not found for {target.isa}. Check PATH or --cc") from exc
        if result.returncode == 0:
            _report_output(result)
            if link_command is not None:
                result = subprocess.run(link_command, capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"})
                if result.returncode:
                    raise CompilerError(f"GNU COFF link failed for {source} (exit status {result.returncode}).", result)
                _report_output(result)
            return obj
        overridden = _shadowed(result.stderr, header, set(imported), protected)
        if not overridden:
            raise CompilerError(
                f"{'Clang' if target.guard_cf else 'GCC'} failed to compile or link {source} for {target.isa} "
                f"using {shlex.join(driver)} (exit status {result.returncode}).",
                result,
            )
        if shadowed_imports is not None:
            shadowed_imports.update(overridden)
        for name in overridden:
            del imported[name]
