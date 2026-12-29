"""Build the route preview trial without sharing fixture sources."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
TASK = ROOT / "tests" / "trail"
DEFAULT = "x86_64"


@dataclass(frozen=True)
class Target:
    cc: str
    flags: str
    emulator: str

    def command(self, filename: str) -> list[str]:
        return [*self.emulator.split(), f"./{filename}"]


# Cortex-M code uses the Thumb-2 subset shared with A-profile Linux user
# mode. The ELF attributes and compiler flags still select the M-profile.
ARM = "arm-none-eabi-gcc"
QEMU_ARM = "qemu-arm -cpu cortex-a15"
TARGETS = {
    DEFAULT: Target("gcc", "-m64", ""),
    "x86": Target("gcc", "-m32 -fno-omit-frame-pointer", "qemu-i386"),
    "cortex_m3": Target(ARM, "-mcpu=cortex-m3 -mthumb -mfloat-abi=soft", QEMU_ARM),
    "cortex_m4": Target(ARM, "-mcpu=cortex-m4 -mthumb -mfloat-abi=soft", QEMU_ARM),
    "cortex_m4f": Target(ARM, "-mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16", QEMU_ARM),
    "cortex_m7": Target(ARM, "-mcpu=cortex-m7 -mthumb -mfloat-abi=hard -mfpu=fpv5-d16", QEMU_ARM),
    "cortex_m33": Target(ARM, "-mcpu=cortex-m33 -mthumb -mfloat-abi=hard -mfpu=fpv5-sp-d16", QEMU_ARM),
    "armv7a": Target(ARM, "-mcpu=cortex-a9 -marm -mfloat-abi=soft", QEMU_ARM),
    "armv7a_thumb": Target(ARM, "-mcpu=cortex-a9 -mthumb -mfloat-abi=soft", QEMU_ARM),
    "armv7a_mixed": Target(ARM, "-mcpu=cortex-a9 -mthumb -mfloat-abi=soft -DMIXED", QEMU_ARM),
    "aarch64": Target("aarch64-linux-gnu-gcc", "", "qemu-aarch64"),
    "riscv32": Target("riscv64-linux-gnu-gcc", "-march=rv32im -mabi=ilp32 -mno-relax", "qemu-riscv32"),
    "riscv64": Target("riscv64-linux-gnu-gcc", "-march=rv64im -mabi=lp64 -mno-relax", "qemu-riscv64"),
    "ppc32": Target("powerpc-linux-gnu-gcc", "-m32", "qemu-ppc"),
    "ppc64": Target("powerpc64-linux-gnu-gcc", "-mabi=elfv2 -mtraceback=no", "qemu-ppc64"),
    "ppc64le": Target("powerpc64le-linux-gnu-gcc", "-mabi=elfv2 -mtraceback=no", "qemu-ppc64le"),
}
for bits in (32, 64):
    for suffix in ("el", ""):
        cpu = ("mips64" if bits == 64 else "mips") + suffix
        abi = "gnuabi64" if bits == 64 else "gnu"
        TARGETS[f"mips{bits}{'le' if suffix else ''}"] = Target(
            f"{cpu}-linux-{abi}-gcc",
            f"-march=mips{bits}r2 -mabi={bits} -mno-abicalls -G0", f"qemu-{cpu}",
        )


def image() -> str:
    return subprocess.check_output([
        "podman", "build", "--quiet", "--layers", "--pull=missing", "--target", "trail",
        "--tag", "localhost/recr-usability-trail", str(ROOT / "image"),
    ], text=True).strip()


def staging(arch: str) -> Path:
    return TASK / "build" if arch == DEFAULT else ROOT / ".cache" / "trail" / arch


def build(arch: str, builder: str) -> None:
    target = TARGETS[arch]
    output = staging(arch) / "trail"
    output.parent.mkdir(parents=True, exist_ok=True)
    source = (TASK / "trail.c").read_bytes().replace(b'#include "machine.h"', (TASK / "machine.h").read_bytes())
    data = subprocess.check_output([
        "podman", "run", "--rm", "--network=none", "-i", builder, "sh", "-ec",
        '"$@" -x c - -o /tmp/trail; cat /tmp/trail', "build", target.cc, *target.flags.split(),
        *(["-Wl,-Ttext=0x400000"] if target.cc == ARM else []),
        *(["-mslow-flash-data"] if arch.startswith("cortex_") else []),
        "-O1", "-fno-jump-tables", "-ffreestanding", "-fno-stack-protector", "-fno-asynchronous-unwind-tables",
        "-fno-unwind-tables", "-fno-pic", "-no-pie", "-nostdlib", "-static", "-Wl,--build-id=none,-e,_start",
    ], input=source)
    output.write_bytes(data)
    output.chmod(0o755)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=[*TARGETS, "all"])
    parser.add_argument("--image")
    args = parser.parse_args()
    builder = args.image or image()
    for arch in TARGETS if args.arch == "all" else [args.arch]:
        build(arch, builder)
