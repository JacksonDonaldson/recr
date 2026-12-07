"""Read typed C symbols from Ghidra and classify available storage for recr."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from elftools.common.exceptions import ELFError
from elftools.elf.elffile import ELFFile

from binary.pe import PE
from ir import Function
from parsers.ghidra_xml import _parse_hex, is_switch_case
from recompiler import aarch64, riscv, x86
from recompiler.target import X86_64, X86_MACHINES, Target, executable_target


IDENTIFIER = re.compile(r"[A-Za-z_]\w*", re.ASCII)
_SCALAR = re.compile(
    r"(?:(?:const|volatile)\s+)*(?:void|_Bool|char|short|int|long|float|double|"
    r"unsigned|signed|u?int(?:8|16|32|64)_t|size_t|ssize_t|u?intptr_t)"
    r"(?:\s+(?:char|short|int|long|double))*"
    r"(?:\s*\*\s*(?:const\s*)?)*"
)
_TYPE_NAMES = {
    "bool": "_Bool", "byte": "unsigned char", "sbyte": "signed char",
    "uchar": "unsigned char", "ushort": "unsigned short", "uint": "unsigned int",
    "ulong": "unsigned long", "longlong": "long long",
    "ulonglong": "unsigned long long", "word": "uint16_t", "dword": "uint32_t",
    "qword": "uint64_t",
}
_I386_UNSUPPORTED_CONVENTIONS = {
    "MSABI", "__cdeclf", "__cdecl16far", "__cdecl16near", "__fastcall",
    "__pascal", "__regcall", "__register", "__regparm1", "__regparm2", "__regparm3",
    "__stdcall", "__stdcall16far", "__stdcall16near", "__thiscall", "__vectorcall",
    "abi-internal", "abi0", "processEntry", "syscall",
}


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
    relro: list[tuple[int, int]]
    references: set[int]
    target: Target = X86_64
    function_declarations: dict[tuple[str, int], str] = field(default_factory=dict)
    unsupported_hook_conventions: dict[tuple[str, int], str] = field(default_factory=dict)

    def address(self, name: str, *, ignored_entry: int | None = None) -> int:
        values = self.addresses.get(name, set())
        if ignored_entry is not None:
            values = values - {ignored_entry}
        if not values:
            raise ValueError(f"undefined exported symbol {name!r}. Check that it has an address in the export or raw manifest")
        if len(values) != 1:
            candidates = ", ".join(f"{address:#x}" for address in sorted(values))
            raise ValueError(f"ambiguous exported symbol {name!r}. Candidate addresses are {candidates}")
        return next(iter(values))


def _type(text: str, typedefs: dict[str, str]) -> str | None:
    tokens = re.findall(r"[A-Za-z_]\w*|\*|[^\s]", text)
    words = []
    for word in tokens:
        seen = set()
        while word in typedefs and word not in seen:
            seen.add(word)
            word = typedefs[word]
        words.append(_TYPE_NAMES.get(word, word))
    value = " ".join(words)
    return value if _SCALAR.fullmatch(value) else None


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


def _signature(
    name: str, function: ET.Element, definition: ET.Element | None,
    typedefs: dict[str, str], *, for_hook: bool = False, receiver: str | None = None,
) -> str | None:
    text = function.findtext("TYPEINFO_CMT", "")
    match = re.search(rf"\b(?:[A-Za-z_]\w*::)*{re.escape(name)}\s*\((.*)\)\s*$", text)
    if "__thiscall" in text.partition("(")[0].split() and receiver is None:
        return None
    if for_hook:
        if match is None:
            return None
        # RETURN_TYPE describes storage after ABI lowering. The comment holds the formal signature.
        result_type = re.sub(r"\s+__(?:stdcall|cdecl|thiscall)\s*$", "", text[:match.start()])
    else:
        metadata = definition if definition is not None else function
        result = metadata.find("RETURN_TYPE")
        if result is None:
            return None
        result_type = result.get("DATATYPE", "")
    returned = _type(result_type, typedefs)
    if returned is None:
        return None
    arguments = []
    if definition is not None:
        for parameter in definition.findall("PARAMETER"):
            argument = _type(parameter.get("DATATYPE", ""), typedefs)
            if argument is None:
                return None
            arguments.append(argument)
    else:
        if match is None:
            return None
        parameters = [parameter.strip() for parameter in match[1].split(",")]
        if for_hook and (
            "" in parameters or ("void" in parameters and parameters != ["void"])
            or "..." in parameters[:-1] or (parameters == ["..."] and receiver is None)
        ):
            return None
        for parameter in parameters:
            if not parameter or parameter in ("void", "..."):
                continue
            argument = _type(parameter, typedefs)
            if argument is None:
                argument = _type(re.sub(r"[A-Za-z_]\w*$", "", parameter).strip(), typedefs)
            if argument is None:
                return None
            arguments.append(argument)
    if re.search(r"\.\.\.\s*\)\s*$", text):
        arguments.append("...")
    if not for_hook and name == "printf" and arguments == ["char *", "..."]:
        arguments[0] = "const char *"
    if receiver is not None:
        # Ghidra omits the automatic receiver from TYPEINFO_CMT.
        arguments.insert(0, f"struct {receiver} *")
        return f"struct {receiver};\nextern {returned} {name}({', '.join(arguments)});"
    return f"extern {returned} {name}({', '.join(arguments) or 'void'});"


def read_exports(binary: Path, xml: Path, functions: list[Function], *, bias: int = 0,
                 pe: PE | None = None) -> Exports:
    if pe is not None:
        target = replace(
            X86_64, position_independent=pe.position_independent, pe_image_base=pe.image_base,
            guard_cf=pe.guard_cf is not None,
        )
        segments = [Segment(s.address, s.file_size, s.size, s.flags) for s in pe.sections]
        return read_ghidra_exports(xml, functions, segments, target, bias=bias, dll_imports=pe.imports[0])
    with binary.open("rb") as stream:
        try:
            elf = ELFFile(stream)
            target = executable_target(elf)
            if target.machine == "EM_AARCH64":
                aarch64.require_rewritable(elf)
        except (ValueError, ELFError) as exc:
            raise ValueError(f"cannot use ELF input {binary}. {exc}") from exc
        if target.machine in X86_MACHINES:
            imports = x86.plt_addresses(elf)
        elif target.machine == "EM_RISCV":
            imports = riscv.plt_addresses(elf)
        elif target.machine == "EM_AARCH64":
            imports = aarch64.plt_addresses(elf)
        else:
            imports = {}
        segments = []
        relro = []
        for segment in elf.iter_segments():
            start = segment["p_vaddr"]
            if segment["p_type"] == "PT_LOAD":
                segments.append(Segment(start, segment["p_filesz"], segment["p_memsz"], segment["p_flags"]))
            if segment["p_type"] == "PT_GNU_RELRO":
                relro.append((start, start + segment["p_memsz"]))
    return read_ghidra_exports(xml, functions, segments, target, imports=imports, relro=relro, bias=bias)


def read_ghidra_exports(
    xml: Path, functions: list[Function], segments: list[Segment], target: Target,
    *, imports: dict[str, set[int]] | None = None, relro: list[tuple[int, int]] | None = None,
    program: ET.Element | None = None,
    bias: int = 0, dll_imports: dict[str, set[int]] | None = None,
) -> Exports:
    imports = imports or {}
    dll_imports = dll_imports or {}
    root = ET.parse(xml).getroot() if program is None else program
    typedefs = {e.get("NAME", ""): e.get("DATATYPE", "") for e in root.findall("DATATYPES/TYPE_DEF")}
    structures: dict[str, set[str]] = defaultdict(set)
    for structure in root.findall("DATATYPES/STRUCTURE"):
        structures[structure.get("NAME", "")].add(structure.get("NAMESPACE", "/"))
    definitions = {}
    for definition in root.findall("DATATYPES/FUNCTION_DEF"):
        name = definition.get("NAME", "")
        if name not in definitions or definition.get("NAMESPACE", "").startswith("/DWARF/"):
            definitions[name] = definition
    function_nodes = {}
    for node in root.findall("FUNCTIONS/FUNCTION"):
        if is_switch_case(node.get("NAME", "")):
            continue
        entry_point = node.get("ENTRY_POINT")
        if entry_point:
            try:
                function_nodes[_parse_hex(entry_point) - bias] = node
            except ValueError as exc:
                raise ValueError(
                    f"invalid ENTRY_POINT {entry_point!r} for function {node.get('NAME', '<unnamed>')!r} in {xml}"
                ) from exc
    by_name: dict[str, list[Function]] = defaultdict(list)
    addresses: dict[str, set[int]] = defaultdict(set)
    prototypes: dict[str, set[str]] = defaultdict(set)
    function_declarations: dict[tuple[str, int], str] = {}
    unsupported_hook_conventions: dict[tuple[str, int], str] = {}
    for function in functions:
        name = function.name.rpartition("::")[2]
        if not IDENTIFIER.fullmatch(name):
            continue
        by_name[name].append(function)
        addresses[name].add(function.start_address)
        node = function_nodes.get(function.start_address)
        if node is None:
            raise ValueError(f"no typed entry for {function.name!r} at {function.start_address:#x} in {xml}")
        signature_head = node.findtext("TYPEINFO_CMT", "").partition("(")[0]
        head = signature_head.rsplit(None, 2)
        key = name, function.start_address
        if target.machine == "EM_386" and len(head) == 3 and head[1] in _I386_UNSUPPORTED_CONVENTIONS:
            unsupported_hook_conventions[key] = head[1]
            continue
        thiscall = "__thiscall" in signature_head.split()
        receiver = _riscv_receiver(node, target, structures) if thiscall else None
        # Named datatypes can be shared by multiple entries and omit variadic details.
        hook_declaration = _signature(name, node, None, typedefs, for_hook=True, receiver=receiver)
        if hook_declaration:
            function_declarations[key] = hook_declaration
        definition = definitions.get(function.name, definitions.get(name))
        declaration = hook_declaration if thiscall else _signature(name, node, definition, typedefs)
        if declaration:
            prototypes[name].add(declaration)

    for node in root.findall("FUNCTIONS/FUNCTION"):
        qualified = node.get("NAME", "")
        if not qualified.startswith("<EXTERNAL>::"):
            continue
        name = qualified.removeprefix("<EXTERNAL>::")
        if not IDENTIFIER.fullmatch(name) or name not in imports:
            continue
        declaration = _signature(name, node, definitions.get(name), typedefs)
        if declaration:
            prototypes[name].add(declaration)

    data_types = {
        node.get("ADDRESS"): node.get("DATATYPE", "")
        for node in root.findall("DATA/DEFINED_DATA")
    }
    for node in root.findall("SYMBOL_TABLE/SYMBOL"):
        name = node.get("NAME", "")
        raw_address = node.get("ADDRESS", "")
        if not IDENTIFIER.fullmatch(name) or raw_address.startswith("EXTERNAL:"):
            continue
        try:
            address = _parse_hex(raw_address) - bias
        except ValueError:
            continue
        if not any(s.start <= address < s.start + s.memory_size for s in segments):
            continue
        addresses[name].add(address)
        datatype = data_types.get(raw_address)
        if not datatype:
            continue
        if datatype == "string":
            prototypes[name].add(f"extern char {name}[];")
            continue
        array = re.fullmatch(r"(.+?)\s*((?:\[\d+\])+)", datatype)
        datatype = _type(array[1] if array else datatype, typedefs)
        if datatype:
            suffix = array[2] if array else ""
            prototypes[name].add(f"extern {datatype} {name}{suffix};")
    for name, stubs in imports.items():
        addresses[name].update(stubs)
    declarations = {
        name: next(iter(values)) for name, values in prototypes.items()
        if len(values) == 1 and len(addresses[name]) == 1
    }
    for node in root.findall("FUNCTIONS/FUNCTION"):
        qualified = node.get("NAME", "")
        namespace, _, name = qualified.rpartition("::")
        if not namespace or not IDENTIFIER.fullmatch(name) or name not in dll_imports or name in declarations:
            continue
        declaration = _signature(name, node, definitions.get(name), typedefs)
        if declaration and not addresses[name] and len(dll_imports[name]) == 1:
            addresses[f"__imp_{name}"].update(dll_imports[name])
            declarations[name] = declaration.replace("extern ", "extern __attribute__((dllimport)) ", 1)
    reference_addresses = set()
    for node in root.findall("MARKUP/MEMORY_REFERENCE"):
        to_address = node.get("TO_ADDRESS")
        if to_address:
            try:
                reference_addresses.add(_parse_hex(to_address) - bias)
            except ValueError as exc:
                source = node.get("ADDRESS", "<unknown>")
                raise ValueError(f"invalid TO_ADDRESS {to_address!r} for the MEMORY_REFERENCE at {source!r} in {xml}") from exc
    return Exports(
        by_name, addresses, declarations, segments, relro or [], reference_addresses, target,
        function_declarations=function_declarations,
        unsupported_hook_conventions=unsupported_hook_conventions,
    )
