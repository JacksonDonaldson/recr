"""Compile a .re.c translation unit into a statically linkable object."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from recompiler.compiler_diagnostics import source_diagnostics
from recompiler.target import Target


HOOK_PREFIX = "__recr_hook_"
_C_TOKENS = re.compile(
    r'/\*.*?\*/|//[^\n]*(?:(?<=\\)\n[^\n]*)*|"(?:\\[\s\S]|[^"\\])*"|'
    r"'(?:\\[\s\S]|[^'\\])*'|@(?P<force>@)?(?P<hook>[A-Za-z_][A-Za-z_0-9]*)",
    re.DOTALL,
)
_ACTIVE_TOKENS = re.compile(_C_TOKENS.pattern + r"|^[ \t]*#(?:\\\n|[^\n])*", re.DOTALL | re.MULTILINE)
_HOOK_TOKENS = re.compile(
    _ACTIVE_TOKENS.pattern + rf"|\b{HOOK_PREFIX}(?P<original>[A-Za-z_]\w*)\b|[{{}};]",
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


def rewrite_hooks(source: str, *, template: bool = False) -> tuple[str, tuple[str, ...], frozenset[str]]:
    """Resolve markers in active C, or gather names only for an unpreprocessed template."""
    hooks: dict[str, None] = {}
    forced: set[str] = set()

    def replace(match: re.Match[str]) -> str:
        name = match["hook"]
        if name is None:
            return match[0]
        if not template and name in hooks and bool(match["force"]) != (name in forced):
            raise ValueError(f"cannot mix @{name} and @@{name}. Use the same marker for every declaration and definition")
        hooks[name] = None
        if match["force"]:
            forced.add(name)
        return HOOK_PREFIX + name

    tokens = _C_TOKENS if template else _ACTIVE_TOKENS
    rewritten = tokens.sub(replace, source)
    return rewritten, tuple(hooks), frozenset(forced)


def _hook_declarators(
    rewritten: str, missing: set[str],
) -> Iterator[tuple[int, re.Match[str], list[str]]]:
    """Locate file-scope hook declarations and definitions."""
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
            if token in (";", "}"):
                start = match.end()
            elif not originals and token.lstrip().startswith("#"):
                # System macros can introduce line markers between the
                # return type and the hook name. Keep the whole signature.
                if not token.startswith("# ") or not rewritten[start:match.start()].strip():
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
        # A later definition may depend on symbols introduced after the forward declaration.
        if name in declarations:
            continue
        signature = _source_prototype(rewritten[start:end.start()], name)
        if signature:
            declarations[name] = signature
    if absent := missing - declarations.keys():
        name = min(absent)
        raise ValueError(f"cannot extract a C prototype for @{name}. Use a separate declaration and (void) for no parameters")
    return declarations


def _line_marker(source: str, position: int) -> str:
    """Resume a preprocessed translation unit at the original logical line."""
    marker = source.rfind("\n# ", 0, position) + 1
    match = re.match(r'# (\d+) ("(?:\\.|[^"\\])*")', source[marker:position])
    if not match:
        return ""
    line = int(match[1]) + source.count("\n", marker, position) - 1
    return f'# {line} {match[2]}\n'


def _declare_originals(rewritten: str, missing: set[str], visibility: str) -> str:
    """Let the C compiler derive an original's type from its hook declarator."""
    parts = []
    copied = 0
    for start, match, names in _hook_declarators(rewritten, missing):
        # Repeat just the declarator at file scope, after any local
        # includes and typedefs. Let C check the prototype and definition.
        signature = rewritten[start:match.start()]
        parts.append(rewritten[copied:start])
        copied = start if match[0] == "{" else match.end()
        parts.append(
            f"\n{_STRICT_PROTOTYPES}{_line_marker(rewritten, start)}{signature};\n#pragma GCC diagnostic pop\n"
        )
        parts.extend(f"extern __typeof__({HOOK_PREFIX}{name}) {name}{visibility};\n" for name in names)
        parts.append(_line_marker(rewritten, copied))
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


_LINK_OPTIONS_WITH_VALUE = {"-l", "-L", "-Xlinker", "-T", "-u"}
_PREPROCESS_OPTIONS_WITH_VALUE = {
    "-I", "-D", "-U", "-include", "-include-pch", "-imacros", "-isystem", "-iquote",
    "-idirafter", "-iprefix", "-iwithprefix", "-iwithprefixbefore", "-isystem-after",
    "-iwithsysroot", "-F", "-iframework", "-iframeworkwithsysroot", "-Xpreprocessor",
    "-MF", "-MT", "-MQ",
}
_DRIVER_OPTIONS_WITH_VALUE = {"-isysroot", "--sysroot", "-target", "-B"}
_OPTIONS_WITH_VALUE = _LINK_OPTIONS_WITH_VALUE | _PREPROCESS_OPTIONS_WITH_VALUE | _DRIVER_OPTIONS_WITH_VALUE | {
    "-resource-dir", "-ivfsoverlay", "-working-directory", "-Xclang", "-Xassembler", "-x", "-mllvm",
}
_PREPROCESS_PREFIXES = ("-Wp,", "-M", *_PREPROCESS_OPTIONS_WITH_VALUE)


@dataclass
class _DriverFlags:
    preprocess: list[str] = field(default_factory=list)
    compile: list[str] = field(default_factory=list)
    link: list[str] = field(default_factory=list)


def _split_flags(flags: list[str], *, separate_linker: bool = False) -> _DriverFlags:
    """Keep option values together when routing flags to each driver invocation."""
    result = _DriverFlags()
    arguments = iter(flags)
    for flag in arguments:
        option = [flag]
        if flag in _OPTIONS_WITH_VALUE:
            value = next(arguments, None)
            if value is None:
                raise ValueError(f"missing argument for {flag}")
            option.append(value)
        if (
            flag in _LINK_OPTIONS_WITH_VALUE or flag.startswith(("-l", "-L", "-Wl,", "-fuse-ld=", "-T"))
            or (flag.startswith("-u") and flag != "-undef")
            or (not flag.startswith("-") and flag.lower().endswith((".a", ".o", ".obj", ".lib")))
        ):
            result.link.extend(option)
            continue
        # Dump flags replace the C source needed for hook discovery.
        if flag not in ("-dD", "-dM", "-dN", "-dI", "-dU"):
            result.preprocess.extend(option)
        # The .i file already contains the selected headers and expanded macros.
        if flag == "-undef" or flag.startswith(_PREPROCESS_PREFIXES):
            continue
        # _shadowed needs the driver's default text diagnostics for the .i file.
        if flag.startswith("-fdiagnostics-format="):
            continue
        result.compile.extend(option)
        # A separate MinGW linker must not receive Clang's target options.
        if not separate_linker and (
            flag in _DRIVER_OPTIONS_WITH_VALUE or flag.startswith(("--sysroot=", "--target=", "-B", "-specs=", "--specs="))
            or (flag.startswith("-m") and flag != "-mllvm")
        ):
            result.link.extend(option)
    return result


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


def _driver(compiler: str, target: Target) -> list[str]:
    try:
        driver = shlex.split(compiler)
    except ValueError as exc:
        raise ValueError(f"invalid compiler command {compiler!r}. {exc}. Check --cc or CC") from exc
    if not driver:
        raise ValueError(f"missing compiler executable for {target.isa}. Set --cc or CC to a compiler command")
    return driver


def _compile_options(target: Target) -> list[str]:
    pe = target.pe_image_base is not None
    direct_pie = target.position_independent and target.machine in ("EM_X86_64", "EM_AARCH64")
    code_model = () if pe else (
        ("-fPIE",) if direct_pie
        else ("-fno-pie", "-fno-pic")
    )
    return [
        *(flag for flag in target.compiler_flags if not flag.startswith("-Wl,")),
        "-std=gnu17", "-Os", *code_model,
        "-fno-builtin", "-fno-stack-protector",
        *(("-fasynchronous-unwind-tables",) if pe else ("-fno-asynchronous-unwind-tables", "-fno-unwind-tables")),
        "-fno-jump-tables", "-ffunction-sections",
        "-fdata-sections", "-fno-lto", "-Werror=implicit-function-declaration",
    ]


def _run_compiler(command: list[str], target: Target, *, linking: bool = False) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"})
    except FileNotFoundError as exc:
        if linking and target.guard_cf:
            raise ValueError(f"MinGW linker driver {command[0]!r} was not found for {target.isa}. Check PATH") from exc
        raise ValueError(f"compiler executable {command[0]!r} was not found for {target.isa}. Check PATH or --cc") from exc


def _preprocess(
    source: Path, text: str, header: Path, flags: _DriverFlags, driver: list[str], target: Target, *, report: bool,
) -> tuple[str, tuple[str, ...], frozenset[str]]:
    translation_unit = header.parent / "extension.c"
    preprocessed = header.parent / "extension.i"
    translation_unit.write_text(f"#line 1 {json.dumps(str(source))}\n{text}", encoding="utf-8")
    command = [
        *driver, *_compile_options(target), "-iquote", str(source.parent), "-include", str(header), *flags.preprocess,
        "-E", str(translation_unit), "-o", str(preprocessed),
    ]
    result = _run_compiler(command, target)
    if result.returncode:
        raise CompilerError(f"failed to preprocess {source} for {target.isa} (exit status {result.returncode}).", result)
    if report:
        _report_output(result)
    return rewrite_hooks(preprocessed.read_text(encoding="utf-8"))


def discover_hooks(
    source: Path, text: str, flags: list[str], compiler: str, directory: Path, target: Target,
) -> tuple[tuple[str, ...], frozenset[str]]:
    """Select hooks before their names and types can be used to generate imports."""
    header = directory / "imports.h"
    header.write_text(import_header({}), encoding="utf-8")
    _, hooks, forced = _preprocess(
        source, text, header, _split_flags(flags), _driver(compiler, target), target, report=True,
    )
    return hooks, forced


def compile_rec(
    source: Path, text: str, hooks: tuple[str, ...],
    declarations: dict[str, str], flags: list[str], compiler: str, directory: Path,
    target: Target, *, forced: frozenset[str] = frozenset(), shadowed_imports: set[str] | None = None,
    arm_states: dict[str, str] | None = None,
) -> Path:
    header = directory / "imports.h"
    translation_unit = directory / "extension.i"
    obj = directory / "extension.o"
    roots = ["-Wl,--gc-sections", *(f"-Wl,-u,{HOOK_PREFIX}{name}" for name in hooks)] if hooks else []
    driver = _driver(compiler, target)
    stages = _split_flags(flags, separate_linker=target.guard_cf)
    pe = target.pe_image_base is not None
    direct_pie = target.position_independent and target.machine in ("EM_X86_64", "EM_AARCH64")
    # Link an object, since some cross drivers delegate .i linking to the host linker.
    partial = directory / "compiled.o"
    guard = ["-Xclang", "-cfguard", "-fno-optimize-sibling-calls"] if target.guard_cf else []
    command = [
        *driver, *_compile_options(target), *stages.compile, *guard, "-fdiagnostics-color=never",
        "-c", str(translation_unit), "-o", str(partial),
    ]
    linker = [target.compiler] if target.guard_cf else [*driver, *target.compiler_flags, "-static"]
    link_command = [
        *linker, "-r", "-nostdlib", *roots, str(partial), *stages.link, "-o", str(obj),
    ]
    protected = {*hooks, *(HOOK_PREFIX + name for name in hooks)}
    # The placed object binds imports directly to this image or its PLT.
    visibility = ' __attribute__((visibility("hidden")))' if not pe and direct_pie else ""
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
        # Compile exactly the active tokens checked here. Generated imports or
        # changes to an included file must never silently alter a hook decision.
        rewritten, active, active_forced = _preprocess(source, text, header, stages, driver, target, report=False)
        if (active, active_forced) != (hooks, forced):
            raise ValueError(f"hook declarations changed during preprocessing of {source}")
        if arm_states:
            # Keep a single translation unit so that static helpers and globals are shared.
            for start, match, names in reversed(list(_hook_declarators(rewritten, set(arm_states)))):
                if match[0] == "{":
                    mode = "thumb" if arm_states[names[0]] == "armv7a_thumb" else "arm"
                    attribute = f'\n__attribute__((target("{mode}")))\n' + _line_marker(rewritten, start)
                    rewritten = rewritten[:start] + attribute + rewritten[start:]
        if missing := set(hooks) - declarations.keys():
            rewritten = _declare_originals(rewritten, missing, visibility)
        translation_unit.write_text(rewritten, encoding="utf-8")
        result = _run_compiler(command, target)
        overridden = _shadowed(result.stderr, header, set(imported), protected) if result.returncode else set()
        if not overridden:
            result.stderr = source_diagnostics(
                result.stderr, source, text, rewritten, HOOK_PREFIX, hooks, forced, stages.compile,
            )
            if result.returncode == 0:
                _report_output(result)
                break
            raise CompilerError(
                f"failed to compile {source} for {target.isa} "
                f"using {shlex.join(driver)} (exit status {result.returncode}).",
                result,
            )
        if shadowed_imports is not None:
            shadowed_imports.update(overridden)
        for name in overridden:
            del imported[name]

    result = _run_compiler(link_command, target, linking=True)
    if result.returncode:
        raise CompilerError(
            f"link failed for {source} using {shlex.join(linker)} (exit status {result.returncode}).",
            result,
        )
    _report_output(result)
    return obj
