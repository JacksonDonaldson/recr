"""Select ARM EABI instruction profiles, calling conventions and compiler options."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from elftools.elf.elffile import ELFFile
from elftools.elf.sections import SymbolTableSection


if TYPE_CHECKING:
    from parsers.base import ParseResult


M_PROFILE = ("cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33")
A_PROFILE = ("armv7a", "armv7a_thumb")
ARM_ISAS = M_PROFILE + A_PROFILE
_VFP = {3: "vfpv3", 4: "vfpv3-d16", 5: "vfpv4", 6: "vfpv4-d16"}
_DEFAULT_FP = {"cortex_m4": 6, "cortex_m7": 8, "cortex_m33": 8, "armv7a": 4, "armv7a_thumb": 4}


@dataclass(frozen=True)
class ArmABI:
    float_abi: str = "soft"
    fp: int = 0
    dsp: bool = True
    single_only: bool = False
    short_enums: bool = False

    def compiler_flags(self, isa: str) -> tuple[str, ...]:
        cpu = "-march=armv7-a" if isa in A_PROFILE else "-mcpu=" + isa.replace("_", "-")
        if not self.dsp and isa == "cortex_m33":
            cpu += "+nodsp"
        flags = [cpu, "-marm" if isa == "armv7a" else "-mthumb", f"-mfloat-abi={self.float_abi}"]
        if isa in A_PROFILE:
            flags.append("-fshort-enums" if self.short_enums else "-fno-short-enums")
        if self.fp:
            if isa in A_PROFILE:
                fpu = _VFP[self.fp]
            elif self.fp == 6:
                fpu = "fpv4-sp-d16"
            else:
                fpu = "fpv5-sp-d16" if isa == "cortex_m33" or self.single_only else "fpv5-d16"
            flags.append("-mfpu=" + fpu)
        return (*flags, "-ffreestanding")


def raw_arm_abi(isa: str, options: object) -> ArmABI:
    if options is None:
        return ArmABI()
    if not isinstance(options, dict) or options.keys() - {"float_abi", "dsp", "single_only"}:
        raise ValueError("'arm' accepts float_abi, dsp and single_only")
    abi = options.get("float_abi", "soft")
    if abi not in ("soft", "softfp", "hard") or isa == "cortex_m3" and abi != "soft":
        raise ValueError(f"unsupported arm.float_abi {abi!r} for {isa}")
    dsp = options.get("dsp", True)
    if not isinstance(dsp, bool) or "dsp" in options and isa != "cortex_m33":
        raise ValueError("arm.dsp must be a boolean for cortex_m33")
    single = options.get("single_only", False)
    if not isinstance(single, bool) or "single_only" in options and (isa != "cortex_m7" or abi == "soft"):
        raise ValueError("arm.single_only requires cortex_m7 with softfp or hard")
    return ArmABI(abi, 0 if abi == "soft" else _DEFAULT_FP[isa], dsp, single)


def _attributes(elf: ELFFile) -> dict:
    section = elf.get_section_by_name(".ARM.attributes")
    if not hasattr(section, "iter_subsections"):
        raise ValueError("missing .ARM.attributes")
    attrs = {}
    for subsection in section.iter_subsections():
        if subsection.header.vendor_name != "aeabi":
            continue
        for scope in subsection.iter_subsubsections():
            if scope.header.tag != "TAG_FILE":
                continue
            for attr in scope.iter_attributes():
                if attrs.setdefault(attr.tag, attr.value) != attr.value:
                    raise ValueError(f"conflicting ARM attribute {attr.tag}")
    return attrs


@dataclass(frozen=True)
class ArmMapping:
    """ARM ELF mapping symbols delimit A32, T32 and embedded data."""

    spans: tuple[tuple[int, int, str], ...]
    default: str
    mixed: bool

    def state(self, start: int, size: int = 1) -> str:
        index = bisect_right(self.spans, start, key=lambda span: span[0]) - 1
        if index >= 0:
            lo, hi, state = self.spans[index]
            if lo <= start < hi:
                if start + size <= hi and state != "$d":
                    if state == "$a" and start % 4 or start % 2:
                        raise ValueError(f"misaligned ARMv7-A entry at {start:#x}")
                    return "armv7a" if state == "$a" else "armv7a_thumb"
        raise ValueError(f"cannot verify ARM/Thumb state at {start:#x} for {size} bytes")


def context_mapping(ranges: tuple[tuple[int, int, str], ...], default: str) -> ArmMapping:
    spans = []
    for lo, hi, marker in sorted(ranges):
        if not 0 <= lo < hi <= 1 << 32:
            raise ValueError("invalid ARM/Thumb state range")
        if spans and spans[-1][1] >= lo:
            prev, end, state = spans[-1]
            if state == marker:
                spans[-1] = prev, max(end, hi), state
                continue
            if end > lo:
                raise ValueError(f"conflicting ARM/Thumb state at {lo:#x}")
        spans.append((lo, hi, marker))
    states = {marker for _, _, marker in spans}
    if len(states) == 1:
        default = "armv7a" if "$a" in states else "armv7a_thumb"
    return ArmMapping(tuple(spans), default, len(states) > 1)


def bind_states(parsed: ParseResult, mapping: ArmMapping) -> ParseResult:
    """Verify complete extents before dispatching any instruction decoder."""
    for fn in parsed.functions:
        fn.arm_state = mapping.state(fn.start_address, fn.length)
    for split in parsed.split_functions:
        fn = split.function
        fn.arm_state = mapping.state(fn.start_address)
        if any(mapping.state(lo, hi - lo) != fn.arm_state for lo, hi in split.hook_ranges):
            raise ValueError(f"split function {fn.name!r} crosses ARM/Thumb states")
    return replace(parsed, arm_mixed=mapping.mixed)


def application_mapping(elf: ELFFile, ranges: tuple[tuple[int, int, str], ...] = ()) -> ArmMapping:
    markers = {}
    functions = set()
    for section in elf.iter_sections():
        if not isinstance(section, SymbolTableSection):
            continue
        for symbol in section.iter_symbols():
            index = symbol["st_shndx"]
            if not isinstance(index, int):
                continue
            marker = symbol.name.split(".")[0]
            value = symbol["st_value"]
            if marker in ("$a", "$t", "$d"):
                if markers.setdefault((index, value), marker) != marker:
                    raise ValueError(f"conflicting ARM mapping symbols at {value:#x}")
            elif symbol["st_info"]["type"] == "STT_FUNC":
                functions.add(value)
    spans = []
    for (index, lo), marker in sorted(markers.items(), key=lambda pair: pair[0][1], reverse=True):
        section = elf.get_section(index)
        if not section["sh_flags"] & 4:
            continue
        end = section["sh_addr"] + section["sh_size"]
        hi = min(end, spans[-1][0]) if spans else end
        if not section["sh_addr"] <= lo < hi:
            raise ValueError(f"invalid ARM mapping symbol at {lo:#x}")
        spans.append((lo, hi, marker))
    states = {marker for _, _, marker in spans if marker != "$d"}
    default = "armv7a_thumb" if states == {"$t"} or elf.header.e_entry & 1 else "armv7a"
    if not states and not ranges:
        raise ValueError("ARMv7-A requires ARM/Thumb mapping symbols or explicit TMode ranges")
    if spans:
        mapping = ArmMapping(tuple(reversed(spans)), default, len(states) > 1)
        # Ghidra context can cover literal data. ELF data markers still exclude it.
        index = 0
        for start, end, marker in context_mapping(ranges, default).spans:
            while index < len(mapping.spans) and mapping.spans[index][1] <= start:
                index += 1
            for i in range(index, len(mapping.spans)):
                lo, hi, state = mapping.spans[i]
                if lo >= end:
                    break
                if state != "$d" and state != marker:
                    raise ValueError(f"ARM/Thumb state conflicts with TMode at {max(lo, start):#x}")
    else:
        mapping = context_mapping(ranges, default)
    if elf.header.e_entry:
        functions.add(elf.header.e_entry)
    for value in functions:
        if mapping.state(value & ~1) != ("armv7a_thumb" if value & 1 else "armv7a"):
            raise ValueError(f"ARM/Thumb state conflicts with function symbol at {value:#x}")
    return mapping


def elf_arm_abi(
    elf: ELFFile, *, object_isa: str | None = None, ranges: tuple[tuple[int, int, str], ...] = (),
) -> tuple[str, ArmABI]:
    flags = elf.header.e_flags
    if flags & 0xFFC00600 not in (0x05000000, 0x05000200, 0x05000400):
        raise ValueError("expected little-endian ARM EABI5 with consistent float ABI flags")
    attrs = _attributes(elf)
    arch, profile = attrs.get("TAG_CPU_ARCH"), attrs.get("TAG_CPU_ARCH_PROFILE")
    thumb = attrs.get("TAG_THUMB_ISA_USE")
    fp = attrs.get("TAG_FP_ARCH", 0)
    vfp = attrs.get("TAG_ABI_VFP_ARGS", 0)
    if (vfp not in (0, 1) or vfp and not fp or flags & 0x200 and vfp
            or flags & 0x400 and not vfp):
        raise ValueError("inconsistent ARM floating-point attributes and ABI flags")
    abi = "hard" if vfp else "softfp" if fp else "soft"
    if profile == ord("A") and arch == 10 and thumb == 2 and attrs.get("TAG_ARM_ISA_USE") == 1:
        if fp and fp not in _VFP:
            raise ValueError("unsupported ARMv7-A floating-point architecture")
        if object_isa and attrs.get("TAG_ADVANCED_SIMD_ARCH", 0):
            raise ValueError("ARMv7-A extension requires NEON")
        enums = attrs.get("TAG_ABI_ENUM_SIZE", 0)
        if enums not in (0, 1, 2, 3):
            raise ValueError("invalid ARM enum size")
        isa = object_isa if object_isa in A_PROFILE else application_mapping(elf, ranges).default
        return isa, ArmABI(abi, fp, short_enums=enums == 1)
    if profile != ord("M") or attrs.get("TAG_ARM_ISA_USE", 0) or attrs.get("TAG_ADVANCED_SIMD_ARCH", 0):
        raise ValueError("expected ARM M-profile Thumb or ARMv7-A ELF attributes")
    dsp = attrs.get("TAG_DSP_EXTENSION", 0)
    if dsp not in (0, 1):
        raise ValueError("invalid ARM DSP extension attribute")
    if object_isa in ("cortex_m4", "cortex_m33") and fp and attrs.get("TAG_ABI_HARDFP_USE") != 1:
        raise ValueError("extension requires double precision on a single-precision target")
    if arch == 10 and thumb == 2 and not fp and not dsp:
        return "cortex_m3", ArmABI()
    if arch == 13 and thumb == 2 and fp in (0, 6, 8):
        # M4 and M7 share the ARMv7E-M tag. Use the common subset unless FPv5 is required.
        single = fp == 8 and attrs.get("TAG_ABI_HARDFP_USE") == 1
        return ("cortex_m7" if fp == 8 else "cortex_m4"), ArmABI(abi, fp, single_only=single)
    if arch == 17 and thumb in (2, 3) and fp in (0, 8):
        return "cortex_m33", ArmABI(abi, fp, bool(dsp))
    raise ValueError("unsupported ARM profile, Thumb ISA or floating-point architecture")


def matches_arm_object(elf: ELFFile, isa: str, abi: ArmABI) -> bool:
    try:
        actual, actual_abi = elf_arm_abi(elf, object_isa=isa)
    except ValueError:
        return False
    return (actual == isa or actual == "cortex_m4" and isa == "cortex_m7") and actual_abi == abi


def specialize_arm(parsed: ParseResult, isa: str) -> ParseResult:
    """Resolve Ghidra's family language before lifting any alignment gaps."""
    if parsed.arm_mixed and parsed.isa in A_PROFILE and isa in A_PROFILE:
        return replace(parsed, isa=isa, generic_arm_language=False)
    if parsed.generic_arm_language and (
        parsed.isa == "cortex_m3" and isa in M_PROFILE or parsed.isa == "armv7a" and isa in A_PROFILE
    ):
        return replace(parsed, isa=isa, generic_arm_language=False)
    return parsed
