"""Bind saved Ghidra database declarations to an input image."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from itertools import chain

from binary.binary import Binary
from ir import Function
from parsers.base import SplitFunction
from parsers.ghidra_db import SavedProgram
from recompiler import x86
from recompiler.c_scalars import TYPE_KEYWORDS
from recompiler.database_types import DatabaseTypes
from recompiler.exports import Exports, Segment, _declare
from recompiler.ghidra_types import CType, IDENTIFIER
from recompiler.parameter_storage import ParameterStorage
from recompiler.target import Target


# Templates must work without a target compiler. Match the GNU C17 dialect
# and the public macros from <stddef.h> and <stdint.h> in import_header().
_C_KEYWORDS = TYPE_KEYWORDS | {
    "auto", "break", "case", "continue", "default", "do", "else", "extern", "for", "goto", "if",
    "inline", "register", "return", "sizeof", "static", "switch", "typedef", "while",
    "_Alignas", "_Alignof", "_Generic", "_Noreturn", "_Static_assert", "_Thread_local",
    "_Accum", "_BitInt", "_Decimal32", "_Decimal64", "_Decimal128", "_Fract", "_Pragma", "_Sat",
    "asm", "typeof", "__auto_type", "__extension__", "__label__", "__thread",
} | {
    f"__{word}{suffix}" for suffix in ("", "__") for word in (
        "alignof", "asm", "attribute", "complex", "const", "imag", "inline", "real", "signed",
        "typeof", "typeof_unqual", "volatile",
    )
}
_WIDTHS = ("8", "16", "32", "64")
_INTEGER_TYPES = {"INTPTR", "INTMAX"} | {
    f"INT{kind}{width}" for kind in ("", "_FAST", "_LEAST") for width in _WIDTHS
}
_LIMIT_TYPES = _INTEGER_TYPES | {"PTRDIFF", "SIG_ATOMIC", "WCHAR", "WINT"}
_HEADER_MACROS = (
    {"NULL", "offsetof", "SIZE_MAX"}
    | {f"{name}_{limit}" for name in _LIMIT_TYPES for limit in ("MIN", "MAX")}
    | {f"U{name}_MAX" for name in _INTEGER_TYPES}
    | {f"{prefix}{width}_C" for prefix in ("INT", "UINT") for width in (*_WIDTHS, "MAX")}
)
_MINGW_HEADER_MACROS = (
    _HEADER_MACROS | {"errno", "UNALIGNED", "USE___UUIDOF", "DUMMYSTRUCTNAME", "DUMMYUNIONNAME"}
    | {f"DUMMYSTRUCTNAME{i}" for i in range(1, 6)}
    | {f"DUMMYUNIONNAME{i}" for i in range(1, 10)}
)


def database_exports(
    saved: SavedProgram, functions: list[Function], segments: list[Segment], target: Target,
    *, bias: int, split_functions: Sequence[SplitFunction], imports: dict[str, set[int]],
    plt_hooks: dict[tuple[str, int], x86.PltHook], dll_imports: dict[str, set[int]], image: Binary | None = None,
) -> Exports:
    types = DatabaseTypes(saved.database, target, saved.symbols, saved.functions)
    local_jumps = saved.local_jumps_for(functions, bias, replacement=True)
    references = {address - bias for address in saved.references - local_jumps}
    references.update(split.function.start_address for split in split_functions)
    result = Exports(defaultdict(list), defaultdict(set), {}, segments, references, target, plt_hooks=plt_hooks)
    result.bodies = functions
    result.split_functions = split_functions
    result.reference_details = {
        address - bias: [(source - bias if source is not None else None, kind) for source, kind in refs]
        for address, refs in saved.reference_details.items()
    }
    result.local_jumps = {address - bias for address in local_jumps}
    result.parameter_storage = ParameterStorage(saved, types, bias)
    prototypes: dict[str, set[CType]] = defaultdict(set)
    by_entry = {f.start_address: f for f in chain(functions, (s.function for s in split_functions))}
    result.thunk_targets = {
        entry - bias: by_entry.get(destination - bias) for entry, destination in saved.thunk_targets.items()
    }
    result.thunk_edges = {src - bias: dst - bias for src, dst in saved.thunk_edges.items()}
    for fn in by_entry.values():
        name = fn.name.rpartition("::")[2]
        if not IDENTIFIER.fullmatch(name):
            continue
        result.functions[name].append(fn)
        key = saved.signatures[fn.name, fn.start_address + bias]
        body = result.thunk_targets.get(fn.start_address, fn)
        # Runtime helpers have additional ABI checks based on the real name.
        target_name = body.name.rpartition("::")[2] if body is not None else name
        if body is not None and (hook := types.function(key, target_name)):
            entry = name, body.start_address
            result.function_declarations[entry] = _declare(name, hook)
            if hook.assumptions:
                result.hook_type_assumptions[entry] = hook.assumptions
        elif body is not None and types.missing_prototype(key, target_name):
            result.missing_hook_prototypes.add((name, body.start_address))
        result.addresses[name].add(fn.start_address)
        if declaration := types.function(key, target_name, for_hook=False):
            prototypes[name].add(declaration)

    macros = _MINGW_HEADER_MACROS if target.pe_image_base is not None else _HEADER_MACROS
    reserved_labels = {}
    for name, address, data_type in saved.labels:
        address -= bias
        if not IDENTIFIER.fullmatch(name) or not any(s.start <= address < s.start + s.memory_size for s in segments):
            continue
        result.addresses[name].add(address)
        if data_type is not None and (data := types.data(data_type)):
            prototypes[name].add(data)
            if name in _C_KEYWORDS:
                reserved_labels[name] = "a C keyword"
            elif name in macros:
                reserved_labels[name] = "a macro in the import header"
    for name, addresses in imports.items():
        result.addresses[name].update(addresses)
    external_types: dict[str, set[CType | None]] = defaultdict(set)
    plt_names = {name for name, _ in plt_hooks}
    for name, keys in saved.externals.items():
        if not IDENTIFIER.fullmatch(name) or name not in imports and name not in dll_imports:
            continue
        for key in keys:
            if name in plt_names:
                external_types[name].add(types.function(key, name))
            if declaration := types.function(key, name, for_hook=False):
                prototypes[name].add(declaration)
    for name, choices in prototypes.items():
        if len(choices) != 1:
            result.conflicting_declarations.add(name)
            continue
        declaration, = choices
        text = _declare(name, declaration)
        imported = name
        if not result.addresses[name] and len(dll_imports.get(name, ())) == 1:
            imported = f"__imp_{name}"
            result.addresses[imported].update(dll_imports[name])
            text = text.replace("extern ", "extern __attribute__((dllimport)) ", 1)
        elif len(result.addresses[name]) != 1:
            continue
        elif name in reserved_labels:
            address, = result.addresses[name]
            result.skipped_data_labels[name] = (
                f"skipping declaration for saved Ghidra data label {name!r} at {address:#x}. "
                f"The name is {reserved_labels[name]}. Rename the label in Ghidra to import it."
            )
            continue
        result.declarations[name] = text
        if declaration.assumptions:
            result.import_type_assumptions[imported] = declaration.assumptions
    result.reject_ghidra_entries(saved.parsed.rejected_ghidra_entries, bias)
    result.add_plt_hooks(external_types)
    result.validate_split_imports(image)
    return result
