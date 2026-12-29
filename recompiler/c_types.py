"""Represent C declarators and the definitions needed by generated headers."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod
import re

from recompiler.c_scalars import TYPE_KEYWORDS


IDENTIFIER = re.compile(r"[A-Za-z_]\w*", re.ASCII)

# Templates must work without a target compiler. Match the GNU C17 dialect
# and the public macros from <stddef.h> and <stdint.h> in import_header().
C_KEYWORDS = TYPE_KEYWORDS | {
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
HEADER_MACROS = (
    {"NULL", "offsetof", "SIZE_MAX"}
    | {f"{name}_{limit}" for name in _LIMIT_TYPES for limit in ("MIN", "MAX")}
    | {f"U{name}_MAX" for name in _INTEGER_TYPES}
    | {f"{prefix}{width}_C" for prefix in ("INT", "UINT") for width in (*_WIDTHS, "MAX")}
)
MINGW_MACROS = (
    HEADER_MACROS | {"errno", "UNALIGNED", "USE___UUIDOF", "DUMMYSTRUCTNAME", "DUMMYUNIONNAME"}
    | {f"DUMMYSTRUCTNAME{i}" for i in range(1, 6)}
    | {f"DUMMYUNIONNAME{i}" for i in range(1, 10)}
)


@dataclass(frozen=True)
class Layout:
    size: int
    alignment: int
    natural: bool = True


@dataclass(frozen=True)
class CType:
    pattern: str
    tags: frozenset[str] = frozenset()
    assumptions: frozenset[tuple[str, str]] = frozenset()
    definitions: tuple[str, ...] = ()
    postfix: bool = False
    scalar: str | None = None
    function_base: bool = False
    # The base type comes first, followed by one entry per pointer level.
    qualifiers: tuple[frozenset[str], ...] = (frozenset(),)
    record: Layout | None = None
    elements: int = 1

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

    @property
    def supported_value(self) -> bool:
        return not self.postfix and (self.record is None or self.record.natural)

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
            record=None, elements=1,
        )

    def array(self, bounds: str) -> CType:
        # Bind the new bounds to the name, inside any existing pointer parentheses.
        dimensions = re.findall(r"\d+", bounds)
        count = prod(int(d) for d in dimensions) if all(len(d) <= 19 for d in dimensions) else 0
        return replace(self, pattern=self.pattern.format("{}" + bounds), postfix=True, elements=self.elements * count)

    def qualified(self, *words: str) -> CType | None:
        qualifiers = frozenset("restrict" if word.startswith("__restrict") else word for word in words)
        if "restrict" in qualifiers and (not self.is_pointer or (self.function_base and self.pointer_depth == 1)):
            return None
        return replace(self, qualifiers=(*self.qualifiers[:-1], self.qualifiers[-1] | qualifiers))

    def with_dependencies(self, *types: CType) -> CType:
        # Keep embedded records ahead of their owners, including in filtered headers.
        return replace(
            self,
            tags=self.tags.union(*(t.tags for t in types)),
            assumptions=self.assumptions.union(*(t.assumptions for t in types)),
            definitions=tuple(dict.fromkeys(d for t in (self, *types) for d in t.definitions)),
        )

    def function(self, arguments: list[CType], *, pointer: bool = False) -> CType:
        args = ", ".join(argument.render() for argument in arguments) or "void"
        function = CType(
            self.render(f"{{}}({args})"), postfix=True, function_base=True,
        ).with_dependencies(self, *arguments)
        return function.pointer() if pointer else function
