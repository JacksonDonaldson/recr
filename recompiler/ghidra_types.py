"""Translate Ghidra datatypes into C declarators for recr extensions."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import re
import xml.etree.ElementTree as ET

from recompiler.c_scalars import QUALIFIERS, canonical_scalar
from recompiler.target import Target


IDENTIFIER = re.compile(r"[A-Za-z_]\w*", re.ASCII)
_TYPE_NAMES = {
    "bool": "_Bool", "byte": "unsigned char", "sbyte": "signed char",
    "uchar": "unsigned char", "ushort": "unsigned short", "uint": "unsigned int",
    "ulong": "unsigned long", "longlong": "long long", "ulonglong": "unsigned long long",
    "word": "uint16_t", "dword": "uint32_t", "qword": "uint64_t",
    "sword": "int16_t", "sdword": "int32_t", "sqword": "int64_t",
    "float4": "float", "float8": "double", "longdouble": "long double",
}
_CONFLICT_SUFFIX = re.compile(r"\.conflict\d*$")
_C_POINTER = re.compile(r"(?<![?\[])\*(?!\[)")
_ZIG_POINTER = re.compile(r"(?:\?(?:\*|\[\*(?::0)?\])|\[\*(?::0)?\])(?:align\(([1-9]\d*)\)_)?(.+)")
_ARRAY = re.compile(r"(.+?)\s*((?:\[[1-9]\d*\])+)")
_UNDEFINED_TYPES = {
    "undefined": "uint8_t", "undefined1": "uint8_t", "undefined2": "uint16_t",
    "undefined4": "uint32_t", "undefined8": "uint64_t",
}


@dataclass(frozen=True)
class CType:
    pattern: str
    tags: frozenset[str] = frozenset()
    assumptions: frozenset[tuple[str, str]] = frozenset()
    definitions: frozenset[str] = frozenset()
    postfix: bool = False
    scalar: str | None = None
    function_base: bool = False
    # The base type comes first, followed by one entry per pointer level.
    qualifiers: tuple[frozenset[str], ...] = (frozenset(),)

    @classmethod
    def from_scalar(cls, name: str, *qualifiers: str) -> CType:
        return cls(f"{name} {{}}", scalar=name, qualifiers=(frozenset(qualifiers),))

    @property
    def pointer_depth(self) -> int:
        return len(self.qualifiers) - 1

    @property
    def is_pointer(self) -> bool:
        return self.pointer_depth > 0

    @property
    def is_void(self) -> bool:
        return self.scalar == "void" and not self.is_pointer

    def render(self, declarator: str = "") -> str:
        # Merge all qualifiers on this level before embedding it in another declarator.
        text = " ".join(sorted(self.qualifiers[-1]))
        if text and self.is_pointer:
            declarator = f"{text} {declarator}".rstrip()
        elif text:
            return (text + " " + self.pattern.format(declarator)).strip()
        return self.pattern.format(declarator).strip()

    def pointer(self) -> CType:
        declarator = "(* {})" if self.postfix else "* {}"
        return replace(
            self, pattern=self.render(declarator), postfix=False, qualifiers=self.qualifiers + (frozenset(),),
        )

    def array(self, bounds: str) -> CType:
        # Bind the new bounds to the name, inside any existing pointer parentheses.
        return replace(self, pattern=self.pattern.format("{}" + bounds), postfix=True)

    def qualified(self, *words: str) -> CType | None:
        qualifiers = frozenset("restrict" if word.startswith("__restrict") else word for word in words)
        if "restrict" in qualifiers and (not self.is_pointer or (self.function_base and self.pointer_depth == 1)):
            return None
        return replace(self, qualifiers=(*self.qualifiers[:-1], self.qualifiers[-1] | qualifiers))

    def function(self, arguments: list[CType], *, pointer: bool = False) -> CType:
        args = ", ".join(argument.render() for argument in arguments) or "void"
        tags = self.tags.union(*(argument.tags for argument in arguments))
        assumptions = self.assumptions.union(*(argument.assumptions for argument in arguments))
        definitions = self.definitions.union(*(argument.definitions for argument in arguments))
        function = CType(
            self.render(f"{{}}({args})"), tags, assumptions=assumptions, definitions=definitions,
            postfix=True, function_base=True,
        )
        return function.pointer() if pointer else function


class GhidraTypes:
    def __init__(self, program: ET.Element | None, target: Target) -> None:
        self.target = target
        self.nodes: dict[str, list[ET.Element]] = defaultdict(list)
        if program is None:
            return
        for node in program.findall("DATATYPES/*"):
            if node.tag in ("TYPE_DEF", "STRUCTURE", "UNION", "FUNCTION_DEF", "ENUM"):
                self.nodes[node.get("NAME", "")].append(node)

    def resolve(
        self, text: str, namespace: str | None = None, *,
        indirect: bool = False, seen: frozenset[tuple[str, str | None, bool]] = frozenset(),
    ) -> CType | None:
        key = text, namespace, indirect
        if key in seen:
            return None
        seen = seen | {key}
        base, *pointers = (part.split() for part in _C_POINTER.split(text))
        qualifiers = [word for word in base if word in QUALIFIERS]
        name = " ".join(word for word in base if word not in QUALIFIERS)
        result = self._base(name, namespace, indirect or bool(pointers), seen)
        if result is not None and qualifiers:
            result = result.qualified(*qualifiers)
        for words in pointers:
            if result is None or any(word not in QUALIFIERS for word in words):
                return None
            result = result.pointer()
            if words:
                result = result.qualified(*words)
        return result

    def _base(
        self, name: str, namespace: str | None, indirect: bool, seen: frozenset[tuple[str, str | None, bool]],
    ) -> CType | None:
        # Ghidra can export names such as size_t both from DWARF and from an archive.
        # The compiler's own ABI types apply to these built-in C spellings.
        if scalar := canonical_scalar(name):
            return CType.from_scalar(scalar)
        plain_name = _CONFLICT_SUFFIX.sub("", name)
        if plain_name in ("__builtin_va_list", "__gnuc_va_list") or (
            plain_name == "__va_list" and self.target.machine in ("EM_ARM", "EM_AARCH64")
        ):
            return CType("__builtin_va_list {}")
        if self.target.pe_image_base is not None and (windows := self._windows_type(name)) is not None:
            return windows

        if match := _ZIG_POINTER.fullmatch(name):
            alignment, pointee = match.groups()
            if alignment is not None:
                alignment_value = int(alignment)
                if alignment_value & (alignment_value - 1):
                    return None
            # DWARF pointer aliases can omit pointee const and do not carry
            # Zig's alignment, sentinel, or nullability in a C declarator.
            pointee = "const " + pointee[6:] if pointee.startswith("const_") else pointee
            resolved = self.resolve(pointee, indirect=True, seen=seen)
            return resolved.pointer() if resolved is not None else None
        if indirect and (match := _ARRAY.fullmatch(name)):
            element = self.resolve(match[1], namespace, seen=seen)
            if element is not None and not element.is_void:
                return element.array(match[2])
            return None
        if indirect and re.fullmatch(r"(?:struct|union) [A-Za-z_]\w*", name, re.ASCII):
            return CType(f"{name} {{}}", frozenset({name}))

        candidates = self.nodes.get(name, ())
        exact = [node for node in candidates if node.get("NAMESPACE", "/") == namespace]
        # An exact typedef like /types/uint16 can mean 16 bits even though
        # Ghidra's root uint16 means 16 bytes.
        explicit_typedef = namespace not in (None, "", "/") and any(node.tag == "TYPE_DEF" for node in exact)
        if not explicit_typedef and (scalar := self._ghidra_scalar(name, namespace, indirect)):
            return scalar

        # DWARF pointer wrappers can be in a different category from their pointees.
        resolved = {self._node(node, indirect, seen) for node in exact or candidates}
        return next(iter(resolved)) if len(resolved) == 1 else None

    def _ghidra_scalar(self, name: str, namespace: str | None, indirect: bool) -> CType | None:
        if name in _TYPE_NAMES:
            return CType.from_scalar(_TYPE_NAMES[name])
        if name == "undefined" and indirect:
            return CType.from_scalar("void")
        if name in _UNDEFINED_TYPES and namespace in (None, "/"):
            scalar = _UNDEFINED_TYPES[name]
            return replace(CType.from_scalar(scalar), assumptions=frozenset({(name, scalar)}))
        if name in ("int16", "uint16"):
            if self.target.bits == 64 and self.target.pe_image_base is None:
                scalar = "__int128" if name == "int16" else "unsigned __int128"
                return CType.from_scalar(scalar)
            if indirect and self.target.machine in ("EM_386", "EM_RISCV"):
                tag = "struct recr_int128" if name == "int16" else "struct recr_uint128"
                return CType(f"{tag} {{}}", frozenset({tag}))
        if name == "float16":
            if self.target.machine in ("EM_RISCV", "EM_AARCH64"):
                return CType.from_scalar("long double")
            if self.target.machine in ("EM_386", "EM_X86_64") and self.target.pe_image_base is None:
                return CType.from_scalar("__float128")
        if name == "float2" and self.target.machine in ("EM_386", "EM_X86_64", "EM_RISCV", "EM_AARCH64"):
            return CType.from_scalar("_Float16")
        return None

    def _windows_type(self, name: str) -> CType | None:
        # Windows headers use long for DWORD even when producer debug info
        # describes it as unsigned int. Preserve the SDK's C type on LLP64.
        if name in ("DWORD", "PDWORD", "LPDWORD"):
            result = CType.from_scalar("unsigned long")
            return result if name == "DWORD" else result.pointer()
        if name == "__time64_t":
            return CType.from_scalar("long long")
        if name == "_onexit_t":
            return CType.from_scalar("int").function([], pointer=True)
        if name == "LPTOP_LEVEL_EXCEPTION_FILTER":
            tag = "struct _EXCEPTION_POINTERS"
            return CType.from_scalar("long").function([CType(f"{tag} {{}}", frozenset({tag})).pointer()], pointer=True)
        return None

    def _enum(self, node: ET.Element, name: str) -> CType | None:
        namespace = node.get("NAMESPACE")
        values = {entry.get("NAME"): entry.get("VALUE") for entry in node.findall("ENUM_ENTRY")}
        if name == "compiler_rt.comparef.Order" and namespace == "/DWARF/comparef.zig" and values == {
            "lt": "-0x1", "eq": "0x0", "gt": "0x1",
        }:
            scalar = {"0x4": "int32_t", "0x8": "int64_t"}.get(node.get("SIZE", ""))
            if scalar is not None:
                return CType.from_scalar(scalar)
        if (
            name == "mem.Alignment" and namespace == "/DWARF/mem.zig" and node.get("SIZE") == "0x1"
            and values and all(key == str(1 << index) and value == hex(index)
                               for index, (key, value) in enumerate(values.items()))
        ):
            return CType.from_scalar("uint8_t")
        if (
            self.target.pe_image_base is not None and name == "_EXCEPTION_DISPOSITION"
            and namespace == "/excpt.h" and node.get("SIZE") == "0x4"
            and values == {"ExceptionContinueExecution": "0x0", "ExceptionContinueSearch": "0x1",
                           "ExceptionNestedException": "0x2", "ExceptionCollidedUnwind": "0x3"}
        ):
            # The imported image may provide its own thunk for the handler.
            # Keep the SDK enum without applying dllimport to that thunk.
            header = (
                "#define __C_specific_handler __recr_sdk_C_specific_handler\n"
                "#include <excpt.h>\n#undef __C_specific_handler"
            )
            return CType("enum _EXCEPTION_DISPOSITION {}", definitions=frozenset({header}))
        return None

    def _record(self, node: ET.Element, name: str) -> CType | None:
        namespace = node.get("NAMESPACE")
        machine = self.target.machine
        if (
            name == "compiler_rt.f80__struct_0.Abi"
            and namespace == "/DWARF/compiler_rt.zig/compiler_rt.f80__struct_0"
            and machine in ("EM_AARCH64", "EM_RISCV")
        ):
            return _record(node, "recr_f80_abi", 16, 8, (
                ("mantissa", "u64", 0, 8, "uint64_t"),
                ("exponent", "u16", 8, 2, "uint16_t"),
            ))
        if name == "dd" and namespace == "/DWARF/fmal.c":
            if machine == "EM_386":
                return _pair(node, "recr_fmal_dd", "hi", "lo", "longdouble", "long double", 12, 4, 10)
            if machine in ("EM_AARCH64", "EM_RISCV"):
                return _pair(node, "recr_fmal_dd", "hi", "lo", "long double", "long double", 16, 16)
        if name == "c.div_t" and namespace == "/DWARF/c.zig":
            return _pair(node, "recr_div_t", "quot", "rem", "c_int", "int", 4, 4)
        if name == "c.imaxdiv_t" and namespace == "/DWARF/c.zig" and self.target.bits == 64:
            return _pair(node, "recr_imaxdiv_t", "quot", "rem", "i64", "intmax_t", 8, 8)
        for field, scalar, size in (("f16", "_Float16", 2), ("f32", "float", 4),
                                    ("f64", "double", 8), ("f128", "long double", 16)):
            wrapper = f"compiler_rt.complexAbi({field},compiler_rt.hardFloatAbi({field}))"
            if name == wrapper + ".Abi" and namespace == f"/DWARF/compiler_rt.zig/{wrapper}":
                if machine in ("EM_RISCV", "EM_AARCH64"):
                    return _pair(node, f"recr_complex_{field}", "real", "imag", field, scalar, size, size)
                break
        return None

    def _mingw_format_union(self, node: ET.Element, name: str) -> CType | None:
        namespace = "/DWARF/mingw_pformat.c"
        if self.target.pe_image_base is None or node.get("NAMESPACE") != namespace:
            return None
        if name == "__pformat_intarg_t":
            return _record(node, "recr_pformat_intarg", 16, 8, (
                ("__pformat_long_t", "long", 0, 4, "long"),
                ("__pformat_llong_t", "int64_t", 0, 8, "int64_t"),
                ("__pformat_ulong_t", "ulong", 0, 4, "unsigned long"),
                ("__pformat_ullong_t", "ulonglong", 0, 8, "unsigned long long"),
                ("__pformat_ushort_t", "wchar_t", 0, 2, "unsigned short"),
                ("__pformat_uchar_t", "uchar", 0, 1, "unsigned char"),
                ("__pformat_short_t", "short", 0, 2, "short"),
                ("__pformat_char_t", "char", 0, 1, "signed char"),
                ("__pformat_ptr_t", "void *", 0, 8, "void *"),
                ("__pformat_u128_t", "__uI128", 0, 16, "union { int64_t digits[2]; uint32_t digits32[4]; } {}"),
            ))
        if name == "__pformat_fpreg_t":
            member = node.find("MEMBER[@NAME='field_2']")
            if member is None:
                return None
            datatype = member.get("DATATYPE", "")
            if not re.fullmatch(r"anon_struct_16_2_[0-9a-f]+_for___pformat_fpreg_t_2", datatype):
                return None
            fields = (
                "struct { unsigned long long __pformat_fpreg_mantissa; "
                "short __pformat_fpreg_exponent; } {}"
            )
            return _record(node, "recr_pformat_fpreg", 16, 16, (
                ("__pformat_fpreg_double_t", "double", 0, 8, "double"),
                ("__pformat_fpreg_ldouble_t", "long double", 0, 16, "long double"),
                ("field_2", datatype, 0, 16, fields),
                ("__pformat_fpreg_bitmap", "wchar_t[5]", 0, 10, "unsigned short {}[5]"),
                ("__pformat_fpreg_bits", "ulong", 0, 4, "unsigned long"),
            ))
        return None

    def _node(self, node: ET.Element, indirect: bool, seen: frozenset[tuple[str, str | None, bool]]) -> CType | None:
        if node.tag == "TYPE_DEF":
            return self.resolve(
                node.get("DATATYPE", ""), node.get("DATATYPE_NAMESPACE"), indirect=indirect, seen=seen,
            )
        name = _CONFLICT_SUFFIX.sub("", node.get("NAME", ""))
        if node.tag == "ENUM":
            return self._enum(node, name)
        if node.tag == "STRUCTURE" and (record := self._record(node, name)) is not None:
            return record
        if node.tag == "UNION" and (record := self._mingw_format_union(node, name)) is not None:
            return record
        if not indirect:
            return None
        if (
            node.tag == "FUNCTION_DEF"
            and name == "_func_c_int_anyopaque_ptr_anyopaque_ptr_?ptranyopaque"
            and node.get("NAMESPACE", "").startswith("/DWARF/")
            and [field.get("DATATYPE") for field in node.findall("RETURN_TYPE") + node.findall("PARAMETER")]
            == ["c_int", "anyopaque *", "anyopaque *", "?*anyopaque"]
        ):
            void = CType.from_scalar("void")
            const_pointer = CType.from_scalar("void", "const").pointer()
            return CType.from_scalar("int").function([const_pointer, const_pointer, void.pointer()])
        if not IDENTIFIER.fullmatch(name):
            return None
        # FUNCTION_DEF does not export the callback's calling convention or
        # variadic flag. Preserve its pointer ABI without declaring it callable.
        tag = f"{'union' if node.tag == 'UNION' else 'struct'} {name}"
        return CType(f"{tag} {{}}", frozenset({tag}))


def _record(
    node: ET.Element, name: str, size: int, alignment: int, members: tuple[tuple[str, str, int, int, str], ...],
) -> CType | None:
    # Only synthesize complete types when a known C layout matches the export.
    # Ghidra lists padding as unnamed undefined bytes.
    entries = [member for member in node.findall("MEMBER")
               if member.get("NAME") or member.get("DATATYPE") != "undefined"]
    expected = [(field, datatype, hex(offset), hex(width)) for field, datatype, offset, width, _ in members]
    actual = [(member.get("NAME"), member.get("DATATYPE"), member.get("OFFSET"), member.get("SIZE"))
              for member in entries]
    if node.get("SIZE") != hex(size) or actual != expected:
        return None
    tag = f"{'union' if node.tag == 'UNION' else 'struct'} {name}"
    macro = f"__RECR_DEFINED_{name.upper()}"
    fields = " ".join(
        (scalar.replace("{}", field) if "{}" in scalar else f"{scalar} {field}") + ";"
        for field, _, _, _, scalar in members
    )
    layout = [f"sizeof({tag}) == {size}", f"_Alignof({tag}) == {alignment}"]
    layout.extend(f"offsetof({tag}, {field}) == {offset}" for field, _, offset, _, _ in members)
    assertion = " && ".join(layout)
    definition = (
        f"#ifndef {macro}\n#define {macro}\n{tag} {{ {fields} }};\n"
        f'_Static_assert({assertion}, "ABI layout of {tag}");\n#endif'
    )
    return CType(f"{tag} {{}}", definitions=frozenset({definition}))


def _pair(
    node: ET.Element, name: str, first: str, second: str, datatype: str, scalar: str,
    size: int, alignment: int, width: int | None = None,
) -> CType | None:
    width = size if width is None else width
    return _record(node, name, 2 * size, alignment, (
        (first, datatype, 0, width, scalar),
        (second, datatype, size, width, scalar),
    ))
