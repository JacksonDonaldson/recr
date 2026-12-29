"""Build checked C struct definitions from Ghidra member records."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from recompiler.c_types import C_KEYWORDS, CType, HEADER_MACROS, IDENTIFIER, Layout, MINGW_MACROS
from recompiler.target import Target


@dataclass(frozen=True)
class Member:
    name: str
    offset: int
    size: int
    datatype: CType | None  # None denotes an unnamed Ghidra padding byte.


@dataclass(frozen=True)
class Structure:
    size: int
    members: list[Member]
    alignment: int | None = None


_WIDTHS = {
    "_Bool": 1, "char": 1, "signed char": 1, "unsigned char": 1,
    "short": 2, "unsigned short": 2, "_Float16": 2,
    "int": 4, "unsigned int": 4, "float": 4,
    "long long": 8, "unsigned long long": 8, "double": 8, "intmax_t": 8,
    "__int128": 16, "unsigned __int128": 16, "__float128": 16,
    **{f"{prefix}int{n}_t": n // 8 for n in (8, 16, 32, 64) for prefix in ("", "u")},
}


def _layout(t: CType, target: Target) -> Layout | None:
    word = target.bits // 8
    if t.record is not None:
        return t.record
    if t.is_pointer or t.scalar in ("size_t", "ssize_t", "intptr_t", "uintptr_t", "ptrdiff_t"):
        return Layout(word, word)
    if t.scalar in ("long", "unsigned long"):
        width = 4 if target.pe_image_base is not None else word
    elif t.scalar == "wchar_t":
        width = 2 if target.pe_image_base is not None else 4
    elif t.scalar == "long double":
        if target.machine == "EM_386":
            return Layout(12, 4)
        if target.machine == "EM_ARM":
            return Layout(8, 8)
        if target.machine not in ("EM_X86_64", "EM_AARCH64", "EM_RISCV"):
            return None
        width = 16
    else:
        width = _WIDTHS.get(t.scalar)
        if width is None:
            return None
    return Layout(width, 4 if target.machine == "EM_386" and width == 8 else width)


def _align(offset: int, alignment: int) -> int:
    return (offset + alignment - 1) & -alignment


class Structures:
    """Resolve embedded records first, then follow pointers without recursing through cycles."""

    def __init__(self, target: Target) -> None:
        self.target = target
        self.reserved = C_KEYWORDS | (MINGW_MACROS if target.pe_image_base is not None else HEADER_MACROS)
        self._loaders: dict[str, Callable[[], Structure | None] | None] = {}
        self._cache: dict[str, CType | None] = {}
        self._active: dict[str, int] = {}

    def register(self, name: str, load: Callable[[], Structure | None] | None) -> None:
        # C has one tag namespace. A second record could silently change the
        # interpretation of a pointer from another Ghidra category.
        tag = f"struct {name}"
        self._loaders[tag] = None if tag in self._loaders else load

    def resolve(self, name: str, indirect: bool, depth: int = 1) -> CType | None:
        if not IDENTIFIER.fullmatch(name) or name in self.reserved:
            return None
        tag = f"struct {name}"
        opaque = CType(f"{tag} {{}}", frozenset({tag}))
        if self._active and indirect:
            return opaque
        result = self._definition(tag, depth)
        if result is None:
            return opaque if indirect else None
        if self._active:
            return result

        visited = {tag}
        pending = set(result.tags) - visited
        dependencies = []
        while pending:
            other = min(pending)
            pending.remove(other)
            visited.add(other)
            if dependency := self._definition(other):
                dependencies.append(dependency)
                pending.update(dependency.tags - visited)
        if dependencies:
            result = result.with_dependencies(*dependencies)
            if _conflicting_tags(result):
                return opaque if indirect else None
        return result

    def _definition(self, tag: str, depth: int = 1) -> CType | None:
        load = self._loaders.get(tag)
        # Include typedef and array chains between records in the depth limit.
        if load is None or tag in self._active:
            return None
        if tag in self._cache:
            return self._cache[tag]
        if sum(self._active.values()) + depth > 64:
            return None
        self._active[tag] = depth
        try:
            record = load()
            result = self._build(tag, record) if record else None
        finally:
            del self._active[tag]
        # An inner lookup may have run out of depth in this particular chain.
        if result is not None or not self._active:
            self._cache[tag] = result
        return result

    def _build(self, tag: str, record: Structure) -> CType | None:
        if not 0 < record.size < 1 << (self.target.bits - 1):
            return None
        names = set()
        fields = []
        end = cursor = 0
        alignment = 1
        natural = True
        for member in sorted(record.members, key=lambda m: m.offset):
            if member.size <= 0 or member.offset < end or member.offset + member.size > record.size:
                return None
            end = member.offset + member.size
            t = member.datatype
            if t is None:
                continue
            name = member.name
            if not IDENTIFIER.fullmatch(name) or name in self.reserved or name in names:
                return None
            layout = _layout(t, self.target)
            if layout is None or layout.size * t.elements != member.size:
                return None
            names.add(name)
            alignment = max(alignment, layout.alignment)
            natural &= layout.natural and _align(cursor, layout.alignment) == member.offset
            fields.append(member)
            cursor = end
        if not fields:
            return None
        natural &= _align(cursor, alignment) == record.size and record.alignment in (None, alignment)
        if not natural:
            # Byte gaps and packed fields are useful through pointers. Adding
            # artificial array members could change register classification.
            alignment = record.alignment if record.alignment is not None else 1
            if alignment <= 0 or alignment & (alignment - 1) or record.size % alignment:
                return None

        assertions = [f"sizeof({tag}) == {record.size}", f"_Alignof({tag}) == {alignment}"]
        body = []
        cursor = 0

        def pad(stop: int) -> None:
            if not natural and cursor < stop:
                label = f"__recr_pad_{cursor}"
                while label in names:
                    label += "_"
                body.append(f"    unsigned char {label}[{stop - cursor}];")

        for field in fields:
            pad(field.offset)
            body.append(f"    {field.datatype.render(field.name)};")
            assertions.extend((
                f"offsetof({tag}, {field.name}) == {field.offset}",
                f"sizeof((({tag} *)0)->{field.name}) == {field.size}",
            ))
            cursor = field.offset + field.size
        pad(record.size)
        attribute = "" if natural else f" __attribute__((__packed__, __aligned__({alignment})))"
        guard = "__RECR_DEFINED_" + tag.replace(" ", "_")
        checks = " &&\n    ".join(assertions)
        definition = "\n".join((
            f"#ifndef {guard}", f"#define {guard}", f"{tag} {{", *body, f"}}{attribute};",
            f'_Static_assert(\n    {checks},\n    "ABI layout of {tag}");', "#endif",
        ))
        result = CType(
            f"{tag} {{}}", frozenset({tag}), record=Layout(record.size, alignment, natural),
        ).with_dependencies(*(field.datatype for field in fields))
        if _conflicting_tags(result):
            return None
        return replace(result, definitions=(*result.definitions, definition))


def _conflicting_tags(t: CType) -> bool:
    return len({tag.partition(" ")[2] for tag in t.tags}) != len(t.tags)
