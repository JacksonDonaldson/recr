"""Check scalar spellings in Ghidra declarations against target C compilers."""

from __future__ import annotations

from itertools import permutations
from shutil import which
import subprocess

import pytest

from recompiler.ghidra_types import GhidraTypes
from recompiler.target import X86_32, X86_64, Target


@pytest.mark.parametrize("cc", ["gcc", pytest.param("clang", marks=pytest.mark.skipif(
    not which("clang"), reason="Clang is unavailable",
))])
@pytest.mark.parametrize("target", [X86_32, X86_64])
def test_scalar_permutations(cc: str, target: Target) -> None:
    types = GhidraTypes(None, target)
    declarations = []
    for base in (
        "void", "_Bool", "char", "signed char", "unsigned char", "short", "int", "long", "long long",
        "unsigned short", "unsigned int", "unsigned long", "unsigned long long", "float", "double", "long double",
    ):
        spellings = [base]
        if base in ("short", "int", "long", "long long"):
            spellings.append("signed " + base)
        if base.endswith(("short", "long")):
            spellings += [name + " int" for name in spellings]
        if base.endswith("int"):
            spellings.append("unsigned" if base == "unsigned int" else "signed")
        for spelling in spellings:
            for words in sorted(set(permutations(spelling.split()))):
                original = " ".join(words)
                resolved = types.resolve(original)
                assert resolved is not None, original
                assert resolved.render() == base, original
                declarations.append(
                    f'_Static_assert(__builtin_types_compatible_p({original}, {resolved.render()}), "{original}");'
                )
    subprocess.run(
        [cc, f"-m{target.bits}", "-std=c11", "-pedantic-errors", "-fsyntax-only", "-x", "c", "-"],
        input="\n".join(declarations) + "\n", text=True, check=True,
    )


@pytest.mark.parametrize("name", [
    "unsigned float", "long long double", "long long long", "short long", "int int",
    "signed unsigned", "uint64_t int", "unsigned char int", "long restrict",
])
def test_invalid_scalar(name: str) -> None:
    assert GhidraTypes(None, X86_64).resolve(name) is None


def test_scalar_qualifiers_by_pointer_level() -> None:
    value = GhidraTypes(None, X86_64).resolve("long const unsigned * volatile * __restrict")
    assert value.render("p") == "const unsigned long * volatile * restrict p"
    assert value.scalar == "unsigned long" and value.pointer_depth == 2
    assert value.qualifiers == ({"const"}, {"volatile"}, {"restrict"})
