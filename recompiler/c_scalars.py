"""Canonicalize the C scalar type specifiers supported in Ghidra declarations."""

from __future__ import annotations


# C11 6.7.2 permits every ordering of each multiset of specifiers.
_SPELLINGS = {
    "void": (), "_Bool": (), "char": (), "signed char": (), "unsigned char": (),
    "short": ("short int", "signed short", "signed short int"),
    "unsigned short": ("unsigned short int",),
    "int": ("signed", "signed int"),
    "unsigned int": ("unsigned",),
    "long": ("long int", "signed long", "signed long int"),
    "unsigned long": ("unsigned long int",),
    "long long": ("long long int", "signed long long", "signed long long int"),
    "unsigned long long": ("unsigned long long int",),
    "float": (), "double": (), "long double": (),
}
_SCALARS = {
    tuple(sorted(spelling.split())): name
    for name, aliases in _SPELLINGS.items() for spelling in (name, *aliases)
}
QUALIFIERS = {"const", "volatile", "restrict", "__restrict", "__restrict__"}
TYPE_KEYWORDS = {word for words in _SCALARS for word in words} | QUALIFIERS | {
    "struct", "union", "enum", "_Atomic", "_Complex", "_Imaginary",
    "__int128", "__float128", "_Float16", "_Float32", "_Float64", "_Float128",
    "_Float32x", "_Float64x", "_Float128x",
}
_ABI_NAMES = {
    "int8_t", "int16_t", "int32_t", "int64_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "size_t", "ssize_t", "intptr_t", "uintptr_t", "ptrdiff_t", "wchar_t",
}


def canonical_scalar(name: str) -> str | None:
    if name in _ABI_NAMES:
        return name
    return _SCALARS.get(tuple(sorted(name.split())))
