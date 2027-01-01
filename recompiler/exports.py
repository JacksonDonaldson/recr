"""Read typed C symbols from Ghidra and classify available storage for recr."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import chain
from pathlib import Path
import re
from typing import TYPE_CHECKING
import xml.etree.ElementTree as ET

from elftools.common.exceptions import ELFError
from elftools.elf.elffile import ELFFile

from binary.binary import Binary
from binary.pe import PE
from ir import Function
from isa import create_isa
from parsers.base import UNKNOWN_FILE_OFFSET, ParseError, ParseResult, SplitFunction
from parsers.ghidra_db import SavedProgram
from parsers.ghidra_xml import _address_ranges, _parse_hex, is_switch_case, read_xml_root
from recompiler import aarch64, riscv, x86
from recompiler.c_scalars import TYPE_KEYWORDS
from recompiler.c_types import CType, IDENTIFIER
from recompiler.ghidra_types import GhidraTypes
from recompiler.source_owners import SourceOwners
from recompiler.target import X86_32, X86_64, X86_MACHINES, Target, executable_target

if TYPE_CHECKING:
    from recompiler.parameter_storage import ParameterStorage


_I386_UNSUPPORTED_CONVENTIONS = {
    "MSABI", "__cdeclf", "__cdecl16far", "__cdecl16near", "__fastcall",
    "__pascal", "__regcall", "__register", "__regparm1", "__regparm2", "__regparm3",
    "__stdcall", "__stdcall16far", "__stdcall16near", "__thiscall", "__vectorcall",
    "abi-internal", "abi0", "processEntry", "syscall",
}
_RUNTIME_VALUE_RESULT = re.compile(
    r"__(?:(?:add|sub|mul|div)[htx]f3|(?:mul|div)[hsdtx]c3|neg[htx]f2|powixf2|"
    r"fix(?:uns)?[htx]fti|"
    r"(?:ceil|cos|exp2?|fabs|floor|fmax|fmin|fmod|log(?:10|2)?|round|sin|sqrt|tan|trunc)x)"
)
_WIDE_ATOMIC = re.compile(r"__atomic_(?:compare_exchange|exchange|load|store|fetch_[a-z]+)_16")


@dataclass(frozen=True)
class Segment:
    start: int
    size: int
    memory_size: int
    flags: int


@dataclass
class Exports:
    functions: dict[str, list[Function]]
    addresses: dict[str, set[int]]
    declarations: dict[str, str]
    segments: list[Segment]
    references: set[int]
    target: Target = X86_64
    function_declarations: dict[tuple[str, int], str] = field(default_factory=dict)
    missing_hook_prototypes: set[tuple[str, int]] = field(default_factory=set)
    unsupported_hook_conventions: dict[tuple[str, int], str] = field(default_factory=dict)
    unsupported_hook_prototypes: dict[tuple[str, int], str] = field(default_factory=dict)
    hook_type_assumptions: dict[tuple[str, int], frozenset[tuple[str, str]]] = field(default_factory=dict)
    import_type_assumptions: dict[str, frozenset[tuple[str, str]]] = field(default_factory=dict)
    plt_hooks: dict[tuple[str, int], x86.PltHook] = field(default_factory=dict)
    # Only saved programs provide an explicit thunk table. A target can
    # be absent after filtering the program against the input mappings.
    thunk_targets: dict[int, Function | None] | None = None

    # A jump within one body disappears on full replacement, but
    # its destination must still be checked when patching the entry.
    local_jumps: set[int] = field(default_factory=set)
    parameter_storage: ParameterStorage | None = None

    reference_details: dict[int, list[tuple[int | None, str]]] = field(default_factory=dict)
    bodies: Sequence[Function] = ()
    split_functions: Sequence[SplitFunction] = ()
    conflicting_declarations: set[str] = field(default_factory=set)
    skipped_data_labels: dict[str, str] = field(default_factory=dict)
    split_import_errors: dict[int, str] = field(default_factory=dict)
    thunk_edges: dict[int, int] = field(default_factory=dict)
    overlay_errors: dict[str, dict[int, str]] = field(default_factory=dict)

    @cached_property
    def _source_owners(self) -> SourceOwners:
        return SourceOwners(self.bodies, self.split_functions)

    @cached_property
    def _split_entries(self) -> set[int]:
        return {s.function.start_address for s in self.split_functions}

    def functions_at(self, address: int) -> list[Function]:
        """Find all containing bodies without claiming gaps in split functions."""
        return self._source_owners.functions_at(address)

    def source_owner(self, source: int) -> str:
        names = [f.name for f in self.functions_at(source)]
        return " in " + ", ".join(map(repr, names)) if names else ""

    def reference_description(self, target: int, *, loader: bool = False) -> str:
        descriptions = []
        for source, kind in self.reference_details.get(target, ()):
            if source is None:
                descriptions.append(kind)
            else:
                descriptions.append(f"{kind} from {source:#x}{self.source_owner(source)}")
        if self.target.elfv1 and target in self.target.elfv1.by_entry:
            descriptions.append(f"ELFv1 descriptor at {self.target.elfv1.by_entry[target]:#x}")
        if loader:
            descriptions.append("loader reference")
        if target in self._split_entries:
            descriptions.append("split function entry")
        return ", ".join(dict.fromkeys(descriptions))

    def add_plt_hooks(self, external_types: dict[str, set[CType | None]]) -> None:
        """Bind verified stubs when Ghidra has no named thunk at the entry."""
        for (name, entry), stub in self.plt_hooks.items():
            if entry in self.split_import_errors:
                continue
            choices = external_types.get(name, ())
            if len(choices) != 1 or any(function.start_address == entry for function in self.functions[name]):
                continue
            declaration, = choices
            if declaration is None:
                continue
            self.functions[name].append(Function(f"<EXTERNAL>::{name}", UNKNOWN_FILE_OFFSET, entry, stub.end - entry))
            key = name, entry
            self.function_declarations[key] = _declare(name, declaration)
            if declaration.assumptions:
                self.hook_type_assumptions[key] = declaration.assumptions

    def validate_split_imports(self, image: Binary | None) -> None:
        """Check the exported entry independently of which fragment sorts first."""
        if not self.split_functions:
            return
        for split in self.split_functions:
            target = replace(self.target, isa=split.function.arm_state) if split.function.arm_state else self.target
            isa = None
            if image is not None:
                isa = create_isa(target.isa, march=image.riscv_march or image.mips_march, fr=image.mips_fr)
            entry = split.function.start_address
            ranges = split.hook_ranges
            reason = ""
            end = next((hi for lo, hi in ranges if lo == entry), None)
            if end is None:
                reason = "entry is not the start of a body range"
            elif any(hi > lo for (_, hi), (lo, _) in zip(ranges, ranges[1:])):
                reason = "body ranges overlap"
            elif entry % target.alignment:
                reason = f"entry requires {target.alignment}-byte alignment"
            elif not any(s.flags & 1 and s.start <= entry < end <= s.start + s.size for s in self.segments):
                reason = "entry range is outside file-backed executable memory"
            elif isa is not None and image is not None:
                try:
                    length = isa.decode_flows(image, entry).length
                except (ValueError, NotImplementedError) as exc:
                    reason = f"cannot decode the first instruction. {exc}"
                else:
                    if entry + length > end:
                        reason = (
                            f"The first instruction extends past the entry range ({entry:#x} through {end - 1:#x}). "
                            f"It needs {length} bytes, but the range contains only {end - entry}. "
                            "Check the function boundaries in Ghidra against the input binary."
                        )
            if reason:
                self.split_import_errors[entry] = (
                    f"cannot import split function {split.function.name!r} at {entry:#x}. {reason}"
                )

        self.filter_split_declarations()

    def reject_ghidra_entries(self, errors: dict[int, str], bias: int = 0) -> None:
        """Keep labels and thunks from reintroducing skipped function entries as imports."""
        if not errors:
            return
        accepted = {f.start_address for f in self.bodies}
        accepted.update(s.function.start_address for s in self.split_functions)
        self.split_import_errors.update(
            (address - bias, message) for address, message in errors.items() if address - bias not in accepted
        )
        self.filter_split_declarations()

    def reject_overlays(self, parsed: ParseResult, bias: int = 0) -> None:
        """Retain rejected names for diagnostics and prevent fallback to a same-named hook."""
        if not parsed.overlay_functions and not parsed.overlay_ranges:
            return
        rejected = {}
        for (qualified, address), message in parsed.overlay_functions.items():
            name = qualified.rpartition("::")[2]
            entry = address - bias
            self.overlay_errors.setdefault(name, {})[entry] = message
            if address in parsed.rejected_ghidra_entries:
                self.addresses.setdefault(name, set()).add(entry)
                rejected[entry] = message
        # PLT hooks can be synthesized independently of Ghidra function records.
        for (name, entry), stub in self.plt_hooks.items():
            if (bank := parsed.overlay_at(entry, stub.end)) is not None:
                rejected[entry] = f"PLT entry {name!r} at {entry:#x} intersects Ghidra overlay {bank!r}"
                self.overlay_errors.setdefault(name, {})[entry] = rejected[entry]
        self.split_import_errors.update(rejected)
        for name, functions in self.functions.items():
            for function in functions:
                entry = function.start_address
                for target in self.import_path(entry):
                    if target in rejected:
                        self.overlay_errors.setdefault(name, {})[entry] = rejected[target]
                        break
        for name in self.overlay_errors:
            self.declarations.pop(name, None)
        self.filter_split_declarations()

    def filter_split_declarations(self) -> None:
        """Labels and raw manifest aliases must respect rejected entries too."""
        if not self.split_import_errors:
            return
        for name, values in self.addresses.items():
            if len(values) == 1 and self.split_import_error(next(iter(values))):
                self.declarations.pop(name, None)

    def import_path(self, entry: int) -> Iterator[int]:
        """Ordinary calls execute each local thunk on the way to the body."""
        seen = set()
        while entry not in seen:
            yield entry
            if entry not in self.thunk_edges:
                break
            seen.add(entry)
            entry = self.thunk_edges[entry]

    def split_import_error(self, entry: int) -> str | None:
        for address in self.import_path(entry):
            if address in self.split_import_errors:
                return self.split_import_errors[address]
        return None

    def address(self, name: str, *, ignored_entry: int | None = None) -> int:
        if errors := self.overlay_errors.get(name):
            raise ValueError(next(iter(errors.values())))
        values = self.addresses.get(name, set())
        if ignored_entry is not None:
            values = values - {ignored_entry}
        if len(values) != 1:
            raise ValueError(self._address_error(name, values))
        entry, = values
        if error := self.split_import_error(entry):
            raise ValueError(error)
        return entry

    def _address_error(self, name: str, values: set[int]) -> str:
        if values:
            candidates = ", ".join(f"{address:#x}" for address in sorted(values))
            return f"ambiguous exported symbol {name!r}. Candidate addresses are {candidates}"
        return f"undefined exported symbol {name!r}. Check that it has an address in the export or raw manifest"

    def declaration_error(self, name: str, *, manifest: bool) -> str:
        """Explain why a known name has no reusable import declaration."""
        if errors := self.overlay_errors.get(name):
            return next(iter(errors.values()))
        values = self.addresses.get(name, set())
        if len(values) != 1:
            return self._address_error(name, values)
        address, = values
        if error := self.split_import_error(address):
            return error
        if name in self.skipped_data_labels:
            return self.skipped_data_labels[name]
        label = f"{name!r} at {address:#x}"
        if manifest:
            return f"Raw manifest has no declaration for {label}. Add a C declaration to its 'declaration' field"
        if name in self.conflicting_declarations:
            return f"Ghidra has conflicting declarations for {label}. Check the types recorded for this name"
        body = self.thunk_targets.get(address) if self.thunk_targets else None
        key = name, body.start_address if body is not None else address
        if key in self.missing_hook_prototypes:
            return (
                f"Ghidra has no committed prototype for {label}.\n"
                "    To call it, verify the ABI and add a matching extern declaration to your .re.c file. "
                "Omit this name from the template filters.\n"
                f"    For a hook template, put the prototype on @{name} and pass hooks.re.c before the filters.\n"
                "    In Ghidra, use Commit Params/Return and save. Refresh any snapshot or XML export. "
                "See recr --docs template"
            )
        if convention := self.unsupported_hook_conventions.get(key):
            return f"{label} uses unsupported i386 calling convention {convention!r}"
        if signature := self.unsupported_hook_prototypes.get(key):
            return f"Recr cannot translate the exported signature {signature!r} for {label}"
        if self.functions.get(name):
            return f"No usable prototype for {label}. Check the calling convention, parameter storage and types"
        return f"No usable declaration for {label}. Check the data type or import prototype in Ghidra"


def _formal_type(
    text: str, types: GhidraTypes, field: ET.Element | None, *storage: ET.Element | None,
) -> CType | None:
    # ABI lowering may change the storage type. Only borrow namespaces
    # from records that actually describe the formal spelling.
    namespaces = {
        node.get("DATATYPE_NAMESPACE") for node in storage
        if node is not None and node.get("DATATYPE_NAMESPACE") and text.split() == node.get("DATATYPE", "").split()
    }
    if len(namespaces) > 1:
        return None
    if not namespaces and field is not None and text.split() == field.get("DATATYPE", "").split():
        return types.resolve(text, field.get("DATATYPE_NAMESPACE"))
    return types.resolve(text, next(iter(namespaces), None))


def _declare(name: str, datatype: CType) -> str:
    forwards = "".join(f"{tag};\n" for tag in sorted(datatype.tags))
    definitions = "".join(f"{definition}\n" for definition in datatype.definitions)
    return f"{forwards}{definitions}extern {datatype.render(name)};"


def _riscv_receiver(
    function: ET.Element, target: Target, structures: dict[str, set[str]],
) -> str | None:
    receivers = function.findall("REGISTER_VAR[@NAME='this']")
    if target.machine != "EM_RISCV" or len(receivers) != 1 or receivers[0].get("REGISTER") != "a0":
        return None
    receiver = receivers[0]
    pointer = re.fullmatch(r"([A-Za-z_]\w*)\s*\*", receiver.get("DATATYPE", ""))
    if pointer is None or structures.get(pointer[1]) != {receiver.get("DATATYPE_NAMESPACE", "/")}:
        return None
    return pointer[1]


def _signature_match(name: str, text: str) -> re.Match[str] | None:
    return re.search(rf"\b(?:[A-Za-z_]\w*::)*{re.escape(name)}\s*\((.*)\)\s*$", text)


def _unsupported_convention(target: Target, signature_head: str) -> str | None:
    if target.machine == "EM_386":
        head = signature_head.rsplit(None, 1)
        if len(head) == 2 and head[1] in _I386_UNSUPPORTED_CONVENTIONS:
            return head[1]
    return None


def _parameters(text: str) -> list[str]:
    # Zig datatype names can contain nested parentheses and commas.
    parameters = []
    depth = start = 0
    for index, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                return []
        elif char == "," and depth == 0:
            parameters.append(text[start:index].strip())
            start = index + 1
    return [*parameters, text[start:].strip()] if depth == 0 else []


def _signature(
    name: str, function: ET.Element, definition: ET.Element | None,
    types: GhidraTypes, *, for_hook: bool = False, receiver: str | None = None,
) -> CType | None:
    # These runtime interfaces use a 128-bit integer by value, even when
    # Ghidra recovered only the pointer operands on a 32-bit target.
    if types.target.bits == 32 and _WIDE_ATOMIC.fullmatch(name):
        return None
    text = function.findtext("TYPEINFO_CMT", "").strip()
    match = _signature_match(name, text)
    fields = definition.findall("PARAMETER") if definition is not None else []
    result = definition.find("RETURN_TYPE") if definition is not None else None
    if match is not None:
        signature_head = text[:match.start()]
        if _unsupported_convention(types.target, signature_head):
            return None
        if "__thiscall" in signature_head.split() and receiver is None:
            return None
        # RETURN_TYPE describes storage after ABI lowering. The comment holds the formal signature.
        conventions = "stdcall|cdecl|thiscall"
        if types.target.pe_image_base is not None:
            conventions += "|fastcall"
        result_type = re.sub(rf"\s+__(?:{conventions})\s*$", "", signature_head)
        returned = _formal_type(result_type.strip(), types, result, function.find("RETURN_TYPE"))
    else:
        # A shared function datatype can supply a missing import prototype,
        # but must never override an entry or conceal an unsupported signature.
        if text or for_hook or result is None:
            return None
        returned = types.resolve(result.get("DATATYPE", ""), result.get("DATATYPE_NAMESPACE"))
    if returned is None or not returned.supported_value:
        return None
    # Auto-analysis can omit the indirect result of a compiler runtime helper.
    # A void prototype for a value-returning helper would shift its arguments.
    if returned.is_void and _RUNTIME_VALUE_RESULT.fullmatch(name):
        return None
    arguments = []
    if match is None:
        for parameter in fields:
            argument = types.resolve(parameter.get("DATATYPE", ""), parameter.get("DATATYPE_NAMESPACE"))
            if argument is None:
                return None
            arguments.append(argument)
    else:
        parameters = _parameters(match[1])
        if (
            not parameters or "" in parameters or ("void" in parameters and parameters != ["void"])
            or "..." in parameters[:-1] or (parameters == ["..."] and receiver is None)
        ):
            return None
        variables: dict[str, list[ET.Element]] = defaultdict(list)
        for node in chain(function.findall("REGISTER_VAR"), function.findall("STACK_FRAME/STACK_VAR")):
            variables[node.get("NAME", "")].append(node)
        for index, parameter in enumerate(parameters):
            if parameter in ("void", "..."):
                continue
            field = fields[index] if len(fields) == len(parameters) - (parameters[-1] == "...") else None
            argument = _formal_type(parameter, types, field)
            if argument is None and (identifier := re.search(r"[A-Za-z_]\w*$", parameter)):
                # A final type keyword cannot be the name of a parameter.
                if identifier[0] in TYPE_KEYWORDS:
                    return None
                spelling = parameter[:identifier.start()].strip()
                argument = _formal_type(spelling, types, field, *variables[identifier[0]])
                if argument is not None and argument.is_void:
                    return None
            if argument is None or (argument.is_void and (len(parameters) != 1 or argument.qualifiers[0])):
                return None
            arguments.append(argument)
    if re.search(r"\.\.\.\s*\)\s*$", text):
        arguments.append(CType("...{}"))
    if not for_hook and name == "printf" and [argument.render() for argument in arguments] == ["char *", "..."]:
        arguments[0] = CType.from_scalar("char", "const").pointer()
    if receiver is not None:
        # Ghidra omits the automatic receiver from TYPEINFO_CMT.
        record = types.structures.resolve(receiver, indirect=True)
        if record is None:
            return None
        arguments.insert(0, record.pointer())
    if any(not argument.supported_value for argument in arguments):
        return None
    return returned.function(arguments)


def read_exports(
    binary: Path, xml: Path, functions: list[Function], *, bias: int = 0,
    pe: PE | None = None, image: Binary | None = None, split_functions: Sequence[SplitFunction] = (),
    saved: SavedProgram | None = None, arm_ranges: tuple[tuple[int, int, str], ...] = (),
    rejected_entries: dict[int, str] | None = None,
) -> Exports:
    if pe is not None:
        target = replace(
            X86_32 if pe.bits == 32 else X86_64,
            position_independent=pe.position_independent, pe_image_base=pe.image_base,
            guard_cf=pe.guard_cf is not None,
        )
        segments = [Segment(s.address, s.file_size, s.size, s.flags) for s in pe.sections]
        return read_ghidra_exports(
            xml, functions, segments, target, bias=bias, saved=saved, image=pe,
            dll_imports=pe.imports[0], split_functions=split_functions, rejected_entries=rejected_entries,
        )
    with binary.open("rb") as stream:
        try:
            elf = ELFFile(stream)
            target = executable_target(elf, arm_ranges=arm_ranges)
            if target.machine == "EM_AARCH64":
                aarch64.require_rewritable(elf)
            plt_hooks = {}
            if target.machine in X86_MACHINES:
                imports = x86.plt_addresses(elf)
                plt_hooks = x86.plt_hooks(elf, imports)
            elif target.machine == "EM_RISCV":
                imports = riscv.plt_addresses(elf)
            elif target.machine == "EM_AARCH64":
                imports = aarch64.plt_addresses(elf)
            else:
                imports = {}
        except (ValueError, ELFError) as exc:
            raise ValueError(f"cannot use ELF input {binary}. {exc}") from exc
        segments = []
        for segment in elf.iter_segments():
            start = segment["p_vaddr"]
            if segment["p_type"] == "PT_LOAD":
                segments.append(Segment(start, segment["p_filesz"], segment["p_memsz"], segment["p_flags"]))
    if split_functions and image is None:
        image = Binary(binary)
    exports = read_ghidra_exports(
        xml, functions, segments, target, imports=imports, bias=bias, image=image,
        split_functions=split_functions, plt_hooks=plt_hooks, saved=saved, rejected_entries=rejected_entries,
    )
    if target.elfv1:
        # A descriptor is a confirmed entry even if Ghidra omitted the function.
        exports.references.update(target.elfv1.by_entry)
    return exports


def read_ghidra_exports(
    xml: Path, functions: list[Function], segments: list[Segment], target: Target,
    *, imports: dict[str, set[int]] | None = None,
    image: Binary | None = None, program: ET.Element | None = None, saved: SavedProgram | None = None,
    bias: int = 0, dll_imports: dict[str, set[int]] | None = None,
    split_functions: Sequence[SplitFunction] = (),
    plt_hooks: dict[tuple[str, int], x86.PltHook] | None = None,
    rejected_entries: dict[int, str] | None = None,
) -> Exports:
    imports = imports or {}
    dll_imports = dll_imports or {}
    plt_hooks = plt_hooks or {}
    if saved is not None:
        from recompiler.database_exports import database_exports

        try:
            return database_exports(
                saved, functions, segments, target, bias=bias, split_functions=split_functions,
                imports=imports, plt_hooks=plt_hooks, dll_imports=dll_imports, image=image,
            )
        except (KeyError, TypeError, AttributeError, IndexError) as exc:
            raise ParseError(f"invalid saved Ghidra declaration in {xml}. {exc}") from exc
    root = read_xml_root(xml) if program is None else program
    types = GhidraTypes(root, target)
    structures: dict[str, set[str]] = defaultdict(set)
    for structure in root.findall("DATATYPES/STRUCTURE"):
        structures[structure.get("NAME", "")].add(structure.get("NAMESPACE", "/"))
    definitions: dict[str, list[ET.Element]] = defaultdict(list)
    for definition in root.findall("DATATYPES/FUNCTION_DEF"):
        definitions[definition.get("NAME", "")].append(definition)

    def signature_for(
        name: str, node: ET.Element, *, for_hook: bool = False, receiver: str | None = None,
    ) -> CType | None:
        records = definitions.get(node.get("NAME", name))
        if not records and not node.findtext("TYPEINFO_CMT", "").strip():
            records = definitions.get(name)
        if not records:
            return _signature(name, node, None, types, for_hook=for_hook, receiver=receiver)
        # Prefer debug information, but never let XML order choose an ABI.
        dwarf = [record for record in records if record.get("NAMESPACE", "").startswith("/DWARF/")]
        choices = {
            _signature(name, node, record, types, for_hook=for_hook, receiver=receiver)
            for record in dwarf or records
        }
        return next(iter(choices)) if len(choices) == 1 else None

    rejected_entries = rejected_entries or {}
    nodes = []
    function_nodes = {}
    named_function_nodes = {}
    for node in root.findall("FUNCTIONS/FUNCTION"):
        if is_switch_case(node.get("NAME", "")):
            continue
        entry_point = node.get("ENTRY_POINT")
        if entry_point:
            if "::" in entry_point:
                continue
            try:
                entry = _parse_hex(entry_point)
            except ValueError as exc:
                raise ValueError(
                    f"invalid ENTRY_POINT {entry_point!r} for function {node.get('NAME', '<unnamed>')!r} in {xml}"
                ) from exc
            # A separate, valid record can share the skipped function's entry.
            if entry in rejected_entries:
                try:
                    ranges = _address_ranges(node)
                except ValueError:
                    continue
                if not any(start == entry for start, _ in ranges):
                    continue
            address = entry - bias
            function_nodes[address] = node
            named_function_nodes[address, node.get("NAME")] = node
        nodes.append(node)
    by_name: dict[str, list[Function]] = defaultdict(list)
    addresses: dict[str, set[int]] = defaultdict(set)
    prototypes: dict[str, dict[str, frozenset[tuple[str, str]]]] = defaultdict(dict)
    function_declarations: dict[tuple[str, int], str] = {}
    missing_hook_prototypes = set()
    unsupported_hook_conventions: dict[tuple[str, int], str] = {}
    unsupported_hook_prototypes: dict[tuple[str, int], str] = {}
    hook_type_assumptions = {}
    import_type_assumptions = {}

    def add_prototype(name: str, declaration: str, datatype: CType) -> None:
        choices = prototypes[name]
        choices[declaration] = choices.get(declaration, frozenset()) | datatype.assumptions

    for function in chain(functions, (split.function for split in split_functions)):
        name = function.name.rpartition("::")[2]
        if not IDENTIFIER.fullmatch(name):
            continue
        by_name[name].append(function)
        addresses[name].add(function.start_address)
        node = named_function_nodes.get((function.start_address, function.name), function_nodes.get(function.start_address))
        if node is None:
            raise ValueError(f"no typed entry for {function.name!r} at {function.start_address:#x} in {xml}")
        signature = node.findtext("TYPEINFO_CMT", "").strip()
        match = _signature_match(name, signature)
        signature_head = signature[:match.start()] if match is not None else signature.partition("(")[0]
        key = name, function.start_address
        if convention := _unsupported_convention(target, signature_head):
            unsupported_hook_conventions[key] = convention
            continue
        thiscall = "__thiscall" in signature_head.split()
        receiver = _riscv_receiver(node, target, structures) if thiscall else None
        hook_declaration = signature_for(name, node, for_hook=True, receiver=receiver)
        if hook_declaration:
            function_declarations[key] = _declare(name, hook_declaration)
            if hook_declaration.assumptions:
                hook_type_assumptions[key] = hook_declaration.assumptions
        elif signature:
            unsupported_hook_prototypes[key] = signature
        elif not _RUNTIME_VALUE_RESULT.fullmatch(name) and not (target.bits == 32 and _WIDE_ATOMIC.fullmatch(name)):
            # Keep the runtime helper ABI checks in _signature even when the formal type is absent.
            missing_hook_prototypes.add(key)
        declaration = hook_declaration if thiscall else signature_for(name, node)
        if declaration:
            add_prototype(name, _declare(name, declaration), declaration)

    external_types: dict[str, set[CType | None]] = defaultdict(set)
    plt_names = {name for name, _ in plt_hooks}
    for node in nodes:
        qualified = node.get("NAME", "")
        if not qualified.startswith("<EXTERNAL>::"):
            continue
        name = qualified.removeprefix("<EXTERNAL>::")
        if not IDENTIFIER.fullmatch(name) or name not in imports:
            continue
        declaration = signature_for(name, node)
        if declaration:
            add_prototype(name, _declare(name, declaration), declaration)
        if name in plt_names:
            external_types[name].add(signature_for(name, node, for_hook=True))

    data_types = {node.get("ADDRESS"): node for node in root.findall("DATA/DEFINED_DATA")}
    thumb_markers = {split.function.start_address + 1 for split in split_functions if split.thumb_entry_marker}
    for node in root.findall("SYMBOL_TABLE/SYMBOL"):
        name = node.get("NAME", "")
        raw_address = node.get("ADDRESS", "")
        if not IDENTIFIER.fullmatch(name) or raw_address.startswith("EXTERNAL:") or "::" in raw_address:
            continue
        try:
            address = _parse_hex(raw_address) - bias
        except ValueError:
            continue
        if address in thumb_markers and (address, name) in named_function_nodes and node.get("SOURCE_TYPE") == "IMPORTED":
            address -= 1
        if not any(s.start <= address < s.start + s.memory_size for s in segments):
            continue
        addresses[name].add(address)
        data = data_types.get(raw_address)
        if data is None or not (datatype := data.get("DATATYPE")):
            continue
        if datatype == "string":
            add_prototype(name, f"extern char {name}[];", CType.from_scalar("char"))
            continue
        array = re.fullmatch(r"(.+?)\s*((?:\[\d+\])+)", datatype)
        represented = types.resolve(array[1] if array else datatype, data.get("DATATYPE_NAMESPACE"))
        if represented:
            suffix = array[2] if array else ""
            add_prototype(name, _declare(name + suffix, represented), represented)
    for name, stubs in imports.items():
        addresses[name].update(stubs)
    declarations = {}
    for name, choices in prototypes.items():
        if len(choices) == 1 and len(addresses[name]) == 1:
            (declaration, assumptions), = choices.items()
            declarations[name] = declaration
            if assumptions:
                import_type_assumptions[name] = assumptions
    for node in nodes:
        qualified = node.get("NAME", "")
        namespace, _, name = qualified.rpartition("::")
        if not namespace or not IDENTIFIER.fullmatch(name) or name not in dll_imports or name in declarations:
            continue
        declaration = signature_for(name, node)
        if declaration and not addresses[name] and len(dll_imports[name]) == 1:
            import_name = f"__imp_{name}"
            addresses[import_name].update(dll_imports[name])
            declarations[name] = _declare(name, declaration).replace("extern ", "extern __attribute__((dllimport)) ", 1)
            if declaration.assumptions:
                import_type_assumptions[import_name] = declaration.assumptions
    reference_addresses = {split.function.start_address for split in split_functions}
    details = defaultdict(list)
    for node in root.findall("MARKUP/MEMORY_REFERENCE"):
        to_address = node.get("TO_ADDRESS")
        if to_address and "::" not in to_address:
            try:
                destination = _parse_hex(to_address) - bias
            except ValueError as exc:
                source = node.get("ADDRESS", "<unknown>")
                raise ValueError(f"invalid TO_ADDRESS {to_address!r} for the MEMORY_REFERENCE at {source!r} in {xml}") from exc
            reference_addresses.add(destination)
            try:
                source = node.get("ADDRESS", "")
                origin = None if "::" in source else _parse_hex(source) - bias
            except ValueError:
                origin = None
            details[destination].append((origin, "XML memory reference"))
    result = Exports(
        by_name, addresses, declarations, segments, reference_addresses, target,
        reference_details=dict(details), bodies=functions, split_functions=split_functions,
        conflicting_declarations={name for name, choices in prototypes.items() if len(choices) > 1},
        function_declarations=function_declarations,
        unsupported_hook_conventions=unsupported_hook_conventions,
        missing_hook_prototypes=missing_hook_prototypes,
        unsupported_hook_prototypes=unsupported_hook_prototypes,
        hook_type_assumptions=hook_type_assumptions,
        import_type_assumptions=import_type_assumptions,
        plt_hooks=plt_hooks,
    )
    result.reject_ghidra_entries(rejected_entries, bias)
    result.add_plt_hooks(external_types)
    result.validate_split_imports(image)
    return result
