"""ARM firmware configurations shared by the PCRE2 corpus and hook tests."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

from elftools.elf.elffile import ELFFile

from recompiler.arm_target import application_mapping
from recompiler.target import executable_target


@dataclass(frozen=True)
class Profile:
    isa: str
    cpu: str
    abi: str = "soft"
    fpu: str = ""
    mixed: bool = False

    @property
    def cortex(self) -> bool:
        return self.isa.startswith("cortex_")

    @property
    def processor(self) -> str:
        return "ARM:LE:32:Cortex" if self.cortex else "ARM:LE:32:v7"

    @property
    def raw_abi(self) -> dict[str, str | bool]:
        if self.isa == "cortex_m7" and self.fpu == "fpv5-sp-d16":
            return {"float_abi": self.abi, "single_only": True}
        return {"float_abi": self.abi}

    @property
    def flags(self) -> tuple[str, ...]:
        cpu = f"-mcpu={self.cpu}" if self.cortex else "-march=armv7-a"
        state = "-marm" if self.isa == "armv7a" else "-mthumb"
        flags = (cpu, state, f"-mfloat-abi={self.abi}")
        if self.fpu:
            flags += (f"-mfpu={self.fpu}",)
        if self.cortex:
            flags += ("-mpure-code",)
        return flags

    def cmake_options(self) -> list[str]:
        if not self.mixed:
            return []
        return [f"-DCMAKE_PROJECT_INCLUDE={Path(__file__).with_name('arm_mixed.cmake')}"]

    def runtime(self, compiler: list[str]) -> list[str]:
        if self.isa != "armv7a":
            return []
        # The default v7 newlib multilib is built in Thumb state, even with
        # -marm. Select the ARM-state multilib with the same calling convention.
        arch = "armv4t" if self.abi == "soft" else "armv5te+fp"
        paths = []
        for library in ("libc.a", "libgcc.a"):
            path = subprocess.check_output([
                *compiler, f"-march={arch}", "-marm", f"-mfloat-abi={self.abi}", f"-print-file-name={library}",
            ], text=True).strip()
            paths.append(f"-L{Path(path).parent}")
        return paths

    def verify(self, binary: Path) -> None:
        with binary.open("rb") as stream:
            elf = ELFFile(stream)
            target = executable_target(elf)
            symbols = elf.get_section_by_name(".symtab")
            states = tuple(bool(symbols.get_symbol_by_name(name)[0]["st_value"] & 1)
                           for name in ("pcre2_match_8", "pcre2_dfa_match_8"))
            thumb = self.isa != "armv7a"
            expected = (thumb and not self.mixed, thumb)
            mixed = not self.cortex and application_mapping(elf).mixed
            # A soft M7 has the same ARMv7E-M attributes as an M4.
            isa = "cortex_m4" if self.isa == "cortex_m7" and not self.fpu else self.isa
            if (target.isa != isa or target.arm.float_abi != self.abi
                    or bool(elf.header.e_entry & 1) != thumb or states != expected or mixed != self.mixed
                    or self.fpu and f"-mfpu={self.fpu}" not in target.arm.compiler_flags(self.isa)):
                raise ValueError(f"{binary} has unexpected profile {target.isa}, ABI {target.arm}, "
                                 f"matcher states {states} or mixed state {mixed}")

    def machine(self):
        from unicorn import Uc, UC_ARCH_ARM, UC_MODE_ARM, UC_MODE_MCLASS, UC_MODE_THUMB, arm_const

        mode = UC_MODE_MCLASS | UC_MODE_THUMB if self.cortex else UC_MODE_ARM
        machine = Uc(UC_ARCH_ARM, mode)
        model = self.cpu.upper().replace("-", "_")
        machine.ctl_set_cpu_model(getattr(arm_const, "UC_CPU_ARM_" + model))
        if self.fpu:
            machine.reg_write(arm_const.UC_ARM_REG_C1_C0_2, 0xf << 20)
            machine.reg_write(arm_const.UC_ARM_REG_FPEXC, 1 << 30)
        machine.mem_map(0x08000000, 16 * 1024 * 1024)
        machine.mem_map(0x20000000, 32 * 1024 * 1024)
        return machine


PROFILES = {
    "cortex_m3": Profile("cortex_m3", "cortex-m3"),
    "cortex_m4": Profile("cortex_m4", "cortex-m4"),
    "cortex_m4f_softfp": Profile("cortex_m4", "cortex-m4", "softfp", "fpv4-sp-d16"),
    "cortex_m4f": Profile("cortex_m4", "cortex-m4", "hard", "fpv4-sp-d16"),
    "cortex_m7_soft": Profile("cortex_m7", "cortex-m7"),
    "cortex_m7_softfp": Profile("cortex_m7", "cortex-m7", "softfp", "fpv5-d16"),
    "cortex_m7": Profile("cortex_m7", "cortex-m7", "hard", "fpv5-d16"),
    "cortex_m7_sp_softfp": Profile("cortex_m7", "cortex-m7", "softfp", "fpv5-sp-d16"),
    "cortex_m7_sp_hard": Profile("cortex_m7", "cortex-m7", "hard", "fpv5-sp-d16"),
    "cortex_m33_soft": Profile("cortex_m33", "cortex-m33"),
    "cortex_m33_softfp": Profile("cortex_m33", "cortex-m33", "softfp", "fpv5-sp-d16"),
    "cortex_m33": Profile("cortex_m33", "cortex-m33", "hard", "fpv5-sp-d16"),
    **{
        state + ("" if abi == "soft" else "_" + abi): Profile(
            "armv7a" if state == "armv7a" else "armv7a_thumb", "cortex-a9",
            abi, "" if abi == "soft" else "vfpv3-d16", mixed=state == "armv7a_mixed",
        )
        for state in ("armv7a", "armv7a_thumb", "armv7a_mixed")
        for abi in ("soft", "softfp", "hard")
    },
}


def join_thumb_aliases(export: Path, firmware: Path) -> Path:
    """Rejoin a Thumb halfword exported as two one-byte aliases by Ghidra."""
    tree = ET.parse(export)
    functions = tree.find("FUNCTIONS")
    singles = {}
    for node in functions.findall("FUNCTION"):
        entry = int(node.get("ENTRY_POINT"), 16)
        ranges = node.findall("ADDRESS_RANGE")
        if (len(ranges) == 1 and int(ranges[0].get("START"), 16) == entry
                and int(ranges[0].get("END"), 16) == entry):
            singles[entry] = node
    changed = False
    with firmware.open("rb") as stream:
        symbols = ELFFile(stream).get_section_by_name(".symtab")
        for symbol in symbols.iter_symbols():
            tag = symbol["st_value"]
            if (symbol["st_info"]["type"] != "STT_FUNC" or symbol["st_size"] != 2
                    or not tag & 1 or tag not in singles or tag - 1 not in singles):
                continue
            even, odd = singles[tag - 1], singles[tag]
            if even.get("NAME") == odd.get("NAME") == symbol.name:
                even.find("ADDRESS_RANGE").set("END", odd.get("ENTRY_POINT"))
                functions.remove(singles.pop(tag))
                changed = True
    if changed:
        export = export.with_suffix(".joined.xml")
        tree.write(export, encoding="utf-8")
    return export


def arm_compiler(arch: str) -> str:
    return os.environ.get(f"{arch.upper()}_CC") or os.environ.get("ARM_CC", "arm-none-eabi-gcc")
