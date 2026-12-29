"""Compare explicit Ghidra parameter locations with recr's scalar calling conventions."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
import re
import shlex

from ir import Function
from parsers.ghidra_db import SavedProgram
from recompiler.c_types import CType
from recompiler.database_types import DatabaseTypes
from recompiler.target import Target


# Offsets are byte addresses in the Ghidra language's register space.
_X64 = {"RDI": 0x38, "RSI": 0x30, "RDX": 0x10, "RCX": 8, "R8": 0x80, "R9": 0x88}


@dataclass(frozen=True)
class _Location:
    register: str | None
    offset: int

    def __str__(self) -> str:
        return self.register or f"Stack[{self.offset:#x}]"


def _registers(prefix: str, count: int, start: int, stride: int, number: int = 0) -> list[_Location]:
    return [_Location(f"{prefix}{number + i}", start + stride * i) for i in range(count)]


def _locations(
    target: Target, args: list[tuple[dict, CType]], options: list[str], *, variadic: bool, language: str,
) -> Iterator[_Location]:
    """Stop where a parameter could affect later assignments in an unmodelled way."""
    unsupported = (
        "-msseregparm", "-mfloat-abi=hard", "-mcall-", "-msoft-float",
        "-mno-sse", "-mgeneral-regs-only", "-fplugin=", "@",
    )
    if any(flag.startswith(unsupported) for flag in options):
        return
    word = target.bits // 8
    windows = target.pe_image_base is not None
    abi = next((flag[6:] for flag in reversed(options) if flag.startswith("-mabi=")), None)
    integer, floating = [], []
    stack = 0
    if target.machine == "EM_X86_64":
        if abi and abi not in ("ms", "sysv"):
            return
        windows = abi == "ms" if abi else windows
        names = ("RCX", "RDX", "R8", "R9") if windows else tuple(_X64)
        integer = [_Location(name, _X64[name]) for name in names]
        floating = _registers("XMM", 4 if windows else 8, 0x1200, 64)
        stack = 40 if windows else 8
    elif target.machine == "EM_386":
        regparm = next((flag[10:] for flag in reversed(options) if flag.startswith("-mregparm=")), "0")
        if regparm not in ("0", "1", "2", "3"):
            return
        if not variadic:
            integer = [_Location("EAX", 0), _Location("EDX", 8), _Location("ECX", 4)][:int(regparm)]
        stack = 4
    elif target.machine == "EM_ARM":
        integer = _registers("r", 4, 0x20, 4)
    elif target.machine == "EM_AARCH64":
        integer = _registers("x", 8, 0x4000, 8)
        floating = _registers("v", 8, 0x5000, 32)
    elif target.machine == "EM_RISCV":
        if f"-mabi={abi}" not in target.compiler_flags:
            return
        integer = _registers("a", 8, 0x2000 + word * 10, word)
        floating = _registers("fa", 8, 0x3050, 8)
    elif target.machine in ("EM_PPC", "EM_PPC64"):
        # Ghidra models e500's 32-bit parameters in the low half of
        # eight-byte registers, unlike the ordinary PPC32 language.
        if language.lower().split(":")[:4] == ["powerpc", "be", "32", "e500"]:
            integer = _registers("r", 8, 0x1c, 8, 3)
        else:
            integer = _registers("r", 8, word * 3, word, 3)
        floating = _registers("f", 13 if word == 8 else 8, 0x4010 if target.byteorder == "big" else 0x4018, 16, 1)
        stack = 8
    else:
        return

    gp = fp = 0
    for i, (_, arg) in enumerate(args):
        if arg.record is not None:
            return  # Aggregate register classification depends on the members.
        name = None if arg.is_pointer else arg.scalar
        if name in ("long double", "__float128", "__int128", "unsigned __int128", "_Float16"):
            return
        is_float = name in ("float", "double")
        wide = name in ("double", "long long", "unsigned long long", "int64_t", "uint64_t")
        if target.machine == "EM_RISCV":
            # The hard-float ABI falls back to integer slots once fa0..fa7 are used.
            is_float = is_float and (target.flags & 6) >= (4 if wide else 2) and fp < len(floating)
        if target.machine == "EM_ARM":
            if is_float and not variadic and target.arm.float_abi == "hard":
                return  # VFP register allocation and backfilling are not modelled.
            is_float = False
        if windows:
            gp = fp = i
        elif target.machine == "EM_PPC64":
            # PPC64 assigns a doubleword slot even when the argument is
            # passed in a floating-point register beyond the eight GPRs.
            gp = i
            stack = (48 if target.elfv1 else 32) + i * word
        if is_float and fp < len(floating):
            yield floating[fp]
            fp += 1
            continue
        if wide and word == 4 and (target.machine != "EM_386" or integer):
            return  # multi-register or aligned doubleword
        if not is_float and gp < len(integer):
            yield integer[gp]
            gp += 1
            continue
        yield _Location(None, stack)
        stack += 8 if wide else word


def _different(storage: str, expected: _Location, target: Target) -> bool:
    if match := re.fullmatch(r"register:([0-9a-fA-F]{1,8}):([1-9][0-9]?)", storage):
        offset, size = int(match[1], 16), int(match[2])
        if target.byteorder == "big":
            # A narrow value occupies the low bytes of a big-endian register.
            width = 8 if expected.register and expected.register.startswith("f") else target.bits // 8
            offset -= max(0, width - size)
        return expected.register is None or offset != expected.offset
    if match := re.fullmatch(r"Stack\[(-?0x[0-9a-fA-F]{1,16})\]:([1-9][0-9]?)", storage):
        offset = int(match[1], 16)
        if target.byteorder == "big":
            offset -= max(0, target.bits // 8 - int(match[2]))
        return expected.register is not None or offset != expected.offset
    return False


@dataclass
class ParameterStorage:
    saved: SavedProgram
    types: DatabaseTypes
    bias: int

    @cached_property
    def _storage(self) -> dict:
        db = self.saved.database
        return db.rows("Variable Storage", (2,)) if db.has_table("Variable Storage") else {}

    def mismatches(self, function: Function, compiler: str, flags: list[str]) -> Iterator[str]:
        key = self.saved.signatures.get((function.name, function.start_address + self.bias))
        if key is None:
            return
        args = self.types.arguments(key)
        if not args:
            return
        result = self.types.data(self.saved.functions[key]["Return DataType ID"])
        if result and result.record is not None:
            return  # Hidden return storage may shift every explicit parameter.
        target = self.types.scalars.target
        options = [*shlex.split(compiler), *target.compiler_flags, *flags]
        variadic = bool(self.saved.functions[key]["Flags"] & 1)
        locations = _locations(target, args, options, variadic=variadic, language=self.saved.language)
        for i, ((param, _), expected) in enumerate(zip(args, locations), 1):
            address = param.get("Address")
            if not isinstance(address, int) or address >> 60 != 6:
                continue
            storage = self._storage.get(address & ((1 << 60) - 1), {}).get("Storage")
            if isinstance(storage, str) and _different(storage, expected, target):
                yield f"parameter {i} uses {storage} in Ghidra. The {target.isa} compiler ABI expects {expected}."
