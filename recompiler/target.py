"""Executable ABI and machine encodings used by recr."""

from __future__ import annotations

from dataclasses import dataclass, replace
import re

from elftools.elf.elffile import ELFFile

from binary.elf import mips_fr_mode, riscv_arch
from isa.aarch64 import encoding as a64
from isa.armv7a import arm_jump
from isa.cortex_m3 import encoding as thumb
from isa.mips import encoding as mips
from isa.powerpc import encoding as ppc
from isa.riscv.encoding import JUMP
from isa.riscv.profile import extensions
from recompiler.arm_target import ARM_ISAS, ArmABI, elf_arm_abi, matches_arm_object, raw_arm_abi
from recompiler.powerpc_elfv1 import Descriptors, read_descriptors


PPC_MACHINES = ("EM_PPC", "EM_PPC64")
X86_MACHINES = ("EM_386", "EM_X86_64")


class LoadTimeRelocationError(ValueError):
    def __init__(self) -> None:
        super().__init__("requires a load-time relocation in a position-independent ELF")


@dataclass(frozen=True)
class Target:
    isa: str
    machine: str
    bits: int
    flags: int = 0
    march: str = ""
    position_independent: bool = False
    pe_image_base: int | None = None
    guard_cf: bool = False
    arm: ArmABI = ArmABI()
    arm_mixed: bool = False
    elfv1: Descriptors | None = None
    mips_fr: int | None = None

    @property
    def elfv2(self) -> bool:
        return self.machine == "EM_PPC64" and self.elfv1 is None

    @property
    def thumb(self) -> bool:
        return self.machine == "EM_ARM" and self.isa != "armv7a"

    @property
    def byteorder(self) -> str:
        return "big" if self.isa in ("ppc32", "ppc64", "mips32", "mips64") else "little"

    @property
    def compiler(self) -> str:
        if self.pe_image_base is not None:
            return "x86_64-w64-mingw32-gcc"
        if self.machine == "EM_MIPS":
            triple = "mips" + ("64" if self.bits == 64 else "") + ("el" if self.byteorder == "little" else "")
            return triple + ("-linux-gnuabi64-gcc" if self.bits == 64 else "-linux-gnu-gcc")
        return {
            "EM_PPC": "powerpc-linux-gnu-gcc",
            "EM_PPC64": "powerpc64le-linux-gnu-gcc" if self.byteorder == "little" else "powerpc64-linux-gnu-gcc",
            "EM_AARCH64": "aarch64-linux-gnu-gcc",
            "EM_386": "gcc", "EM_X86_64": "gcc", "EM_ARM": "arm-none-eabi-gcc", "EM_RISCV": "riscv64-linux-gnu-gcc",
        }[self.machine]

    @property
    def compressed(self) -> bool:
        return self.machine == "EM_RISCV" and bool(self.flags & 1)

    @property
    def alignment(self) -> int:
        if self.machine in X86_MACHINES:
            return 1
        return 2 if self.thumb or self.compressed else 4

    @property
    def jump_size(self) -> int:
        if self.machine == "EM_MIPS":
            return 8
        return 5 if self.machine in X86_MACHINES else 4

    @property
    def landing_pad(self) -> bytes:
        if self.machine in X86_MACHINES:
            return b"\xf3\x0f\x1e" + (b"\xfa" if self.bits == 64 else b"\xfb")
        return b""

    @property
    def compiler_flags(self) -> tuple[str, ...]:
        if self.machine in X86_MACHINES:
            return ("-m64",) if self.bits == 64 else ("-m32", "-ffreestanding")
        if self.machine == "EM_ARM":
            return self.arm.compiler_flags(self.isa)
        if self.machine == "EM_AARCH64":
            return ("-ffreestanding", "-mno-outline-atomics")
        if self.machine == "EM_MIPS":
            return (f"-march={self.march}", f"-mabi={self.bits}", "-mno-abicalls", "-G0", "-ffreestanding")
        if self.machine == "EM_PPC":
            return ("-m32", "-ffreestanding")
        if self.elfv1:
            endian = "-mlittle-endian" if self.byteorder == "little" else "-mbig-endian"
            return ("-m64", endian, "-mabi=elfv1", "-mtraceback=no", "-ffreestanding")
        if self.machine == "EM_PPC64":
            return ("-m64", "-mabi=elfv2", "-ffreestanding")
        float_abi = ("", "f", "d")[(self.flags & 6) >> 1]
        abi = ("lp64" if self.bits == 64 else "ilp32") + float_abi
        return (
            f"-march={self.march}", f"-mabi={abi}",
            "-mcmodel=medany" if self.position_independent else "-mcmodel=medlow",
            "-mno-relax", "-Wl,--no-relax", "-msmall-data-limit=0", "-ffreestanding",
        )

    def accepts_object(self, elf: ELFFile) -> bool:
        if (
            elf.header.e_type != "ET_REL" or elf.header.e_machine != self.machine
            or elf.elfclass != self.bits or elf.little_endian != (self.byteorder == "little")
        ):
            return False
        if self.machine == "EM_MIPS":
            return _mips_abi(elf) and elf.header.e_flags >> 28 <= self.flags >> 28
        if self.elfv1:
            return elf.header.e_flags in (0, 1)
        if self.elfv2:
            return elf.header.e_flags == self.flags and elf.get_section_by_name(".opd") is None
        if self.machine == "EM_PPC":
            return elf.header.e_flags == self.flags
        if self.machine in X86_MACHINES:
            return True
        if self.machine == "EM_ARM":
            return matches_arm_object(elf, self.isa, self.arm)
        if self.machine == "EM_AARCH64":
            return elf.header.e_flags == 0
        flags = elf.header.e_flags
        return flags & 14 == self.flags & 14 and (self.compressed or not flags & 1)

    def jump(self, source: int, destination: int) -> bytes:
        if self.machine == "EM_MIPS":
            return mips.encode(2 << 26, source, destination, self.bits).to_bytes(4, self.byteorder) + bytes(4)
        if self.machine in PPC_MACHINES:
            return ppc.encode(0x48000000, source, destination, self.bits).to_bytes(4, self.byteorder)
        if self.machine == "EM_AARCH64":
            return a64.jump(source, destination)
        if self.machine == "EM_ARM":
            if not self.thumb:
                return arm_jump(source, destination)
            try:
                return thumb.jump(source, destination)
            except ValueError as exc:
                raise ValueError(f"cannot encode Thumb B.W from {source:#x} to {destination:#x}. {exc}") from exc
        if self.machine == "EM_386":
            if not 0 <= source < 1 << 32 or not 0 <= destination < 1 << 32:
                raise ValueError(f"x86-32 jump from {source:#x} to {destination:#x} is outside the 32-bit address space")
            return b"\xe9" + ((destination - source - 5) & 0xFFFFFFFF).to_bytes(4, "little")
        try:
            if self.machine == "EM_RISCV":
                if source % self.alignment or destination % self.alignment:
                    raise ValueError(f"RISC-V JAL source and target must be {self.alignment}-byte aligned")
                return JUMP.encode(0x6F, destination - source).to_bytes(4, "little")
            return b"\xe9" + (destination - source - 5).to_bytes(4, "little", signed=True)
        except (OverflowError, ValueError) as exc:
            jump = "RISC-V JAL" if self.machine == "EM_RISCV" else "x86-64 rel32 JMP"
            if self.machine == "EM_RISCV":
                detail = str(exc)
            else:
                detail = f"displacement {destination - source - 5:+#x} exceeds the signed 32-bit range"
            raise ValueError(f"cannot encode jump from {source:#x} to {destination:#x} using {jump}. {detail}") from exc

    def padding(self, size: int) -> bytes:
        if self.machine in X86_MACHINES:
            return b"\x90" * size
        if self.machine == "EM_ARM":
            if not self.thumb:
                if size % 4:
                    raise ValueError(f"cannot emit {size} bytes of ARM hook padding")
                return bytes.fromhex("00f020e3") * (size // 4)
            if size % 2:
                raise ValueError(f"cannot emit {size} bytes of Thumb hook padding")
            return b"\x00\xbf" * (size // 2)
        if self.machine == "EM_AARCH64":
            if size % 4:
                raise ValueError(f"cannot emit {size} bytes of AArch64 hook padding")
            return a64.NOP * (size // 4)
        if self.machine == "EM_MIPS":
            if size % 4:
                raise ValueError(f"cannot emit {size} bytes of MIPS hook padding")
            return bytes(size)
        if self.machine in PPC_MACHINES:
            if size % 4:
                raise ValueError(f"cannot emit {size} bytes of PowerPC hook padding")
            return ppc.NOP.to_bytes(4, self.byteorder) * (size // 4)
        word, remainder = divmod(size, 4)
        if remainder and (remainder != 2 or not self.compressed):
            raise ValueError(f"cannot emit {size} bytes of RISC-V hook padding with {self.alignment}-byte alignment")
        return b"\x13\x00\x00\x00" * word + (b"\x01\x00" if remainder else b"")


X86_32 = Target("x86", "EM_386", 32)
X86_64 = Target("x86_64", "EM_X86_64", 64)
CORTEX_M3 = Target("cortex_m3", "EM_ARM", 32, 0x05000200)
MIPS_TARGETS = {
    name: Target(name, "EM_MIPS", bits, 0x70001000 if bits == 32 else 0x80000000, f"mips{bits}r2")
    for bits in (32, 64) for name in (f"mips{bits}", f"mips{bits}le")
}
PPC32 = Target("ppc32", "EM_PPC", 32)
PPC64 = Target("ppc64", "EM_PPC64", 64, 2)
PPC64LE = Target("ppc64le", "EM_PPC64", 64, 2)
PPC_TARGETS = {target.isa: target for target in (PPC32, PPC64, PPC64LE)}
AARCH64 = Target("aarch64", "EM_AARCH64", 64)


def arm_target(isa: str, abi: ArmABI = ArmABI()) -> Target:
    return Target(isa, "EM_ARM", 32, 0x05000400 if abi.float_abi == "hard" else 0x05000200, arm=abi)


def raw_target(isa: str, riscv: object, arm: object = None) -> Target:
    """Select an extension ABI for an image with no executable header."""
    if isa in MIPS_TARGETS:
        return MIPS_TARGETS[isa]
    if isa in PPC_TARGETS:
        return PPC_TARGETS[isa]
    if isa == X86_32.isa:
        return X86_32
    if isa == X86_64.isa:
        return X86_64
    if isa in ARM_ISAS:
        return arm_target(isa, raw_arm_abi(isa, arm))
    if isa == AARCH64.isa:
        return AARCH64
    if isa not in ("riscv32", "riscv64"):
        raise ValueError(f"unsupported raw image ISA {isa!r}")
    if not isinstance(riscv, dict):
        raise ValueError("a raw RISC-V image requires a 'riscv' mapping with 'march' and 'abi'")
    bits = int(isa[-2:])
    march = riscv.get("march")
    if not isinstance(march, str) or not re.fullmatch(rf"rv{bits}[ig][a-z0-9_]*", march):
        raise ValueError(f"'riscv.march' must be an RV{bits} GCC architecture string. Received {march!r}")
    base = "ilp32" if bits == 32 else "lp64"
    abis = (base, base + "f", base + "d")
    abi = riscv.get("abi")
    if abi not in abis:
        raise ValueError(f"'riscv.abi' must be one of {', '.join(abis)}. Received {abi!r}")
    flags = (abis.index(abi) << 1) | ("zca" in extensions(bits, march))
    return Target(isa, "EM_RISCV", bits, flags, march)


def powerpc_target(elf: ELFFile, *, compaction: bool = False) -> Target:
    machine, flags = elf.header.e_machine, elf.header.e_flags
    if elf.header.e_type != "ET_EXEC" or any(elf.iter_segments("PT_DYNAMIC")):
        raise ValueError("PowerPC requires a static non-PIE executable")
    if machine == "EM_PPC" and elf.elfclass == 32 and flags == 0 and not elf.little_endian:
        return PPC32
    if machine == "EM_PPC64" and elf.elfclass == 64:
        descriptors = elf.get_section_by_name(".opd") is not None
        target = PPC64LE if elf.little_endian else PPC64
        if flags == 2 and not descriptors:
            return target
        if flags in (0, 1) and descriptors:
            return target if compaction else replace(target, flags=1, elfv1=read_descriptors(elf))
        raise ValueError(f"PowerPC64 requires ELFv2 without .opd or ELFv1 with .opd. Received flags {flags:#x}")
    raise ValueError(f"unsupported PowerPC ELF class, byte order or ABI flags ({flags:#x})")


def _mips_abi(elf: ELFFile) -> bool:
    flags = elf.header.e_flags
    # NOREORDER and CPIC are also emitted for direct non-PIC calls.
    if flags & ~0xf0001005 or flags >> 28 not in ((5, 7) if elf.elfclass == 32 else (6, 8)):
        return False
    if elf.elfclass == 64 and flags & 0x1000:
        return False
    section = elf.get_section_by_name(".MIPS.abiflags")
    if section is None:
        return True
    data = section.data()
    return (len(data) == 24 and data[:2] == bytes(2) and data[2] == elf.elfclass
            and data[3] == (1 if flags >> 28 < 7 else 2)
            and data[4] == elf.elfclass // 32 and data[7] in (0, 1, 5)
            and data[8:16] == bytes(8))


def executable_target(elf: ELFFile, *, arm_ranges: tuple[tuple[int, int, str], ...] = ()) -> Target:
    if elf.header.e_machine == "EM_MIPS":
        if elf.header.e_type != "ET_EXEC" or any(elf.iter_segments("PT_DYNAMIC")):
            raise ValueError("MIPS requires a static non-PIE executable")
        if not _mips_abi(elf):
            raise ValueError(f"unsupported MIPS ISA or ABI flags {elf.header.e_flags:#x}. Expected O32 or N64")
        target = MIPS_TARGETS[f"mips{elf.elfclass}" + ("le" if elf.little_endian else "")]
        target = replace(target, mips_fr=mips_fr_mode(elf))
        if elf.header.e_flags >> 28 < 7:
            return replace(target, flags=elf.header.e_flags, march=f"mips{elf.elfclass}")
        return target
    if elf.header.e_machine in PPC_MACHINES:
        return powerpc_target(elf)
    pie = elf.header.e_type == "ET_DYN"
    if elf.header.e_type not in ("ET_EXEC", "ET_DYN") or not elf.little_endian:
        endian = "little-endian" if elf.little_endian else "big-endian"
        raise ValueError(
            f"recr requires a little-endian loadable ELF. Received a {endian} {elf.header.e_type} ELF"
        )
    if elf.header.e_machine == "EM_386" and elf.elfclass == 32:
        if pie:
            raise ValueError("position-independent x86-32 ELF is unsupported")
        return X86_32
    if elf.header.e_machine == "EM_X86_64" and elf.elfclass == 64:
        return replace(X86_64, position_independent=True) if pie else X86_64
    if elf.header.e_machine == "EM_AARCH64" and elf.elfclass == 64 and elf.header.e_flags == 0:
        return replace(AARCH64, position_independent=True) if pie else AARCH64
    if elf.header.e_machine == "EM_ARM" and elf.elfclass == 32:
        if pie:
            raise ValueError("position-independent ARM ELF is unsupported")
        return arm_target(*elf_arm_abi(elf, ranges=arm_ranges))
    if elf.header.e_machine != "EM_RISCV" or elf.elfclass not in (32, 64):
        raise ValueError(f"unsupported ELF ABI. Received ELF{elf.elfclass} {elf.header.e_machine} with flags {elf.header.e_flags:#x}")

    flags = elf.header.e_flags
    if flags & 8 or flags & 6 == 6:
        raise ValueError(f"unsupported RISC-V embedded or quad-float ABI (ELF flags {flags:#x})")
    bits = elf.elfclass
    march = riscv_arch(elf)
    if march is not None:
        names = extensions(bits, march)
        if "zca" in names:
            flags |= 1
        return Target(f"riscv{bits}", "EM_RISCV", bits, flags, march, pie)

    letters = ("", "f", "fd")[(flags & 6) >> 1]
    march = f"rv{bits}i{letters}{'c' if flags & 1 else ''}_zicsr"
    return Target(f"riscv{bits}", "EM_RISCV", bits, flags, march, pie)
