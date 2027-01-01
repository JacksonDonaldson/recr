"""Compile .re.c files, assemble .re.s helpers and link one extension object."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import groupby
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from recompiler.c_source import (
    Edit, HOOK_PREFIX, HookScan, apply_edits, hook_declarations, rewrite_hooks, scan_hooks, source_prototypes,
)
from recompiler.compiler_diagnostics import source_diagnostics
from recompiler.target import Target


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


def _line_marker(source: bytes, position: int, *, typedef: bool = False) -> bytes:
    """Resume a preprocessed translation unit at the original logical line."""
    marker = source.rfind(b"\n# ", 0, position) + 1
    match = re.match(rb'# (\d+) ("(?:\\.|[^"\\])*")', source[marker:position])
    if not match:
        return b""
    line = int(match[1]) + source.count(b"\n", marker, position) - 1
    filename = match[2][1:-1]
    if typedef:
        # Give the typedef and function distinct diagnostic coordinates
        # while letting GCC read the same source file for both excerpts.
        directory, sep, name = filename.rpartition(b"/")
        filename = directory + sep + b"./" + name
    return b'# %d "%s"\n' % (line, filename)


def _prepare_hooks(
    rewritten: str, missing: set[str], visibility: str, arm_states: dict[str, str],
) -> str:
    """Apply per-function ARM modes and infer file-scope declarations for originals."""
    if not missing and not arm_states:
        return rewritten
    source = rewritten.encode()
    edits = []
    declared = set()
    definitions = set()
    for _, group in groupby(hook_declarations(source, missing | arm_states.keys()), key=lambda hook: hook.declaration):
        # One declaration can introduce several functions.
        hooks = list(group)
        hook = hooks[0]
        start, end = hook.declaration.byte_range
        mode = b""
        if hook.body and hook.name in arm_states:
            definitions.add(hook.name)
            state = "thumb" if arm_states[hook.name] == "armv7a_thumb" else "arm"
            mode = f'__attribute__((target("{state}")))\n'.encode()

        names = [item.name for item in hooks if item.name in missing]
        if not names:
            if mode:
                edits.append(Edit(start, start, b"\n" + mode + _line_marker(source, start)))
            continue

        declared.update(names)
        stop = hook.body.start_byte if hook.body else end
        marker = _line_marker(source, start)
        prefix = b"\n" + _STRICT_PROTOTYPES.encode()
        signature = source[start:stop]
        if hook.body and (inline := hook.inline_type()):
            # An inline definition, even an anonymous one, must introduce
            # exactly one type shared by the forward declaration and the body.
            alias = f"__recr_return_{hook.name}".encode()
            prefix += _line_marker(source, inline.start_byte, typedef=True)
            prefix += b"typedef " + source[inline.start_byte:inline.end_byte] + b" " + alias + b";\n"
            signature = source[start:inline.start_byte] + alias + b" "
            if inline.start_point.row != inline.end_point.row:
                signature += b"\n" + _line_marker(source, inline.end_byte)
            signature += source[inline.end_byte:stop]
        prefix += mode + marker + signature + (b";" if hook.body else b"")
        prefix += b"\n#pragma GCC diagnostic pop\n"
        for name in names:
            prefix += f"extern __typeof__({HOOK_PREFIX}{name}) {name}{visibility};\n".encode()
        # Keep the user's parameter and local declarations in the same C scope.
        replacement = mode + marker + signature if hook.body else _line_marker(source, stop)
        edits.append(Edit(start, stop, prefix + replacement))
    if absent := (missing - declared) | (arm_states.keys() - definitions):
        raise ValueError(f"cannot identify a file-scope C hook for @{min(absent)}")
    return apply_edits(source, edits)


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


def _manual_structs(stderr: str, header: Path, declarations: dict[str, str]) -> set[str]:
    """Allow an extension or included header to supply a pointer's full definition."""
    if "redefinition of" not in stderr:
        return set()
    pending = None
    found = set()
    for line in stderr.splitlines():
        diagnostic = _DIAGNOSTIC.match(line)
        if diagnostic is None:
            continue
        if diagnostic["kind"] == "error":
            pending = re.match(
                r"redefinition of (?:struct or union )?['‘](?:struct )?(\w+)['’]", diagnostic["message"],
            )
        elif pending and diagnostic["kind"] == "note" and diagnostic["file"] == str(header):
            found.add(pending[1])
            pending = None

    # Keep compiler-checked definitions for every argument or result passed
    # by value. In generated declarations, the extern always comes last.
    for name, declaration in declarations.items():
        if not found:
            break
        prototype = declaration.rsplit("\n", 1)[-1]
        if f"{name}(" in prototype:
            found.difference_update(re.findall(r"\bstruct (\w+)\b(?!\s*\*)", prototype))
    return {f"__RECR_DEFINED_struct_{name}" for name in found}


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
    assemble: list[str] = field(default_factory=list)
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
        shared = (
            flag in _DRIVER_OPTIONS_WITH_VALUE
            or flag.startswith(("--sysroot=", "--target=", "-B", "-specs=", "--specs="))
            or (flag.startswith("-m") and flag != "-mllvm")
        )
        if (
            shared or flag.startswith(("-I", "-Wa,"))
            or flag in ("-Xassembler", "-fintegrated-as", "-fno-integrated-as")
            or flag.lower() in ("-fpic", "-fpie", "-fno-pic", "-fno-pie")
        ):
            result.assemble.extend(option)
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
        if shared and not separate_linker:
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
    seen = set()

    def unique(match: re.Match[str]) -> str:
        block = match[0]
        if block in seen:
            return ""
        seen.add(block)
        return block

    lines = ["#include <stddef.h>", "#include <stdint.h>", "typedef __PTRDIFF_TYPE__ ssize_t;"]
    for declaration in declarations.values():
        # Each declaration must stand alone for inspection and template filters.
        # Only unconditional definitions are available to all later imports.
        text = _optional_import(declaration)
        if text == declaration and "#ifndef __RECR_DEFINED_struct_" in text:
            text = re.sub(
                r"^struct \w+;\n|^#ifndef __RECR_DEFINED_struct_\w+\n.*?^#endif\n",
                unique, text, flags=re.MULTILINE | re.DOTALL,
            )
        lines.append(text)
    return "\n".join(lines) + "\n"


def _driver(compiler: str, target: Target) -> list[str]:
    try:
        driver = shlex.split(compiler)
    except ValueError as exc:
        raise ValueError(f"invalid compiler command {compiler!r}. {exc}. Check --cc or CC") from exc
    if not driver:
        raise ValueError(f"missing compiler executable for {target.isa}. Set --cc or CC to a compiler command")
    return driver


def _target_options(target: Target) -> list[str]:
    """Keep the C compiler and assembler on the same ABI and addressing model."""
    options = [flag for flag in target.compiler_flags if not flag.startswith("-Wl,")]
    if target.pe_image_base is None:
        # Even plain assembly can select GOT relocations for pseudo-instructions such as RISC-V la.
        direct_pie = target.position_independent and target.machine in ("EM_X86_64", "EM_AARCH64")
        options.extend(("-fPIE",) if direct_pie else ("-fno-pie", "-fno-pic"))
    return options


def _compile_options(target: Target) -> list[str]:
    windows_unwind = target.pe_image_base is not None and target.bits == 64
    # GCC -Os can emit calls to out-of-line ELFv1 register restore helpers.
    return [
        *_target_options(target), "-std=gnu17", "-O2" if target.elfv1 else "-Os",
        "-fno-builtin", "-fno-stack-protector",
        *(("-fasynchronous-unwind-tables",) if windows_unwind else ("-fno-asynchronous-unwind-tables", "-fno-unwind-tables")),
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
) -> tuple[str, HookScan]:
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
    try:
        return scan_hooks(preprocessed.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{source}: {exc}") from exc


def discover_unit(
    source: Path, text: str, flags: list[str], compiler: str, directory: Path, target: Target,
) -> HookScan:
    """Select hooks before their names and types can be used to generate imports."""
    header = directory / "imports.h"
    header.write_text(import_header({}), encoding="utf-8")
    _, hooks = _preprocess(
        source, text, header, _split_flags(flags), _driver(compiler, target), target, report=True,
    )
    return hooks


def discover_hooks(
    source: Path, text: str, flags: list[str], compiler: str, directory: Path, target: Target,
) -> tuple[tuple[str, ...], frozenset[str]]:
    """Return hook names and force selections for a standalone source."""
    scan = discover_unit(source, text, flags, compiler, directory, target)
    return scan.names, scan.forced


def compile_unit(
    source: Path, text: str, hooks: tuple[str, ...],
    declarations: dict[str, str], flags: list[str], compiler: str, directory: Path,
    target: Target, *, forced: frozenset[str] = frozenset(), shadowed_imports: set[str] | None = None,
    arm_states: dict[str, str] | None = None, expected: HookScan | None = None,
) -> Path:
    """Compile one source against the extension's complete set of selected imports."""
    header = directory / "imports.h"
    translation_unit = directory / "extension.i"
    driver = _driver(compiler, target)
    stages = _split_flags(flags, separate_linker=target.guard_cf)
    pe = target.pe_image_base is not None
    direct_pie = target.position_independent and target.machine in ("EM_X86_64", "EM_AARCH64")
    partial = directory / "compiled.o"
    guard = ["-Xclang", "-cfguard", "-fno-optimize-sibling-calls"] if target.guard_cf else []
    command = [
        *driver, *_compile_options(target), *stages.compile, *guard, "-fdiagnostics-color=never",
        "-c", str(translation_unit), "-o", str(partial),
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
    manual = set()
    while True:
        header.write_text(
            "".join(f"#define {macro}\n" for macro in sorted(manual))
            + import_header(imported)
            + _STRICT_PROTOTYPES
            + hook_declarations + "\n#pragma GCC diagnostic pop\n",
            encoding="utf-8",
        )
        # Compile exactly the active tokens checked here. Generated imports or
        # changes to an included file must never silently alter a hook decision.
        rewritten, active = _preprocess(source, text, header, stages, driver, target, report=False)
        if expected is None:
            changed = (active.names, active.forced) != (hooks, forced)
        else:
            changed = active != expected
        if changed:
            raise ValueError(f"hook declarations changed during preprocessing of {source}")
        modes = {name: arm_states[name] for name in active.definitions} if arm_states else {}
        rewritten = _prepare_hooks(rewritten, set(active.names) - declarations.keys(), visibility, modes)
        translation_unit.write_text(rewritten, encoding="utf-8")
        result = _run_compiler(command, target)
        if result.returncode and (extra := _manual_structs(result.stderr, header, declarations) - manual):
            manual.update(extra)
            continue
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

    return partial


def assemble_unit(
    source: Path, flags: list[str], compiler: str, directory: Path, target: Target, *, fatal_warnings: bool,
    assembly: bytes | None = None,
) -> Path:
    """Assemble a helper with the target driver, without C preprocessing or hook rewriting."""
    driver = _driver(compiler, target)
    options = _split_flags(flags).assemble
    if fatal_warnings:
        options.append("-Wa,--fatal-warnings")
    obj = directory / "compiled.o"
    unit = source
    if assembly is not None:
        unit = directory / "extension.s"
        unit.write_bytes(assembly)
    command = [
        *driver, *_target_options(target), *options, "-x", "assembler", "-c", str(unit), "-o", str(obj),
    ]
    result = _run_compiler(command, target)
    if assembly is not None:
        result.stderr = result.stderr.replace(str(unit), str(source))
    if result.returncode:
        raise CompilerError(
            f"failed to assemble {source} for {target.isa} "
            f"using {shlex.join(driver)} (exit status {result.returncode}).",
            result,
        )
    _report_output(result)
    return obj


def link_extension(
    objects: list[Path], sources: list[Path], hooks: tuple[str, ...], flags: list[str],
    compiler: str, directory: Path, target: Target, *, fatal_warnings: bool = False,
    handlers: tuple[str, ...] = (),
) -> Path:
    """Keep hook entry points live and resolve inter-unit references before placement."""
    obj = directory / "extension.o"
    names = [*(HOOK_PREFIX + name for name in hooks), *handlers]
    if target.pe_image_base is not None and target.bits == 32:
        names = ["_" + name for name in names]
    roots = ["-Wl,--gc-sections", *(f"-Wl,-u,{name}" for name in names)] if names else []
    stages = _split_flags(flags, separate_linker=target.guard_cf)
    if fatal_warnings:
        stages.link.append("-Wl,--fatal-warnings")
    if target.guard_cf:
        linker = [target.compiler, "-m32"] if target.bits == 32 else [target.compiler]
    else:
        linker = [*_driver(compiler, target), *target.compiler_flags, "-static"]
    link_command = [
        *linker, "-r", "-nostdlib", *roots, *map(str, objects), *stages.link, "-o", str(obj),
    ]
    result = _run_compiler(link_command, target, linking=True)
    if result.returncode:
        raise CompilerError(
            f"link failed for {', '.join(map(str, sources))} using {shlex.join(linker)} (exit status {result.returncode}).",
            result,
        )
    _report_output(result)
    return obj


def compile_rec(
    source: Path, text: str, hooks: tuple[str, ...],
    declarations: dict[str, str], flags: list[str], compiler: str, directory: Path,
    target: Target, *, forced: frozenset[str] = frozenset(), shadowed_imports: set[str] | None = None,
    arm_states: dict[str, str] | None = None,
) -> Path:
    """Compile and link a standalone translation unit."""
    obj = compile_unit(
        source, text, hooks, declarations, flags, compiler, directory, target, forced=forced,
        shadowed_imports=shadowed_imports, arm_states=arm_states,
    )
    return link_extension([obj], [source], hooks, flags, compiler, directory, target)
