"""Build and execute MIPS O32 and N64 fixtures."""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import shutil
import subprocess

from elftools.elf.elffile import ELFFile


TARGETS = {"mips32": "mips", "mips32le": "mipsel", "mips64": "mips64", "mips64le": "mips64el"}


def compiler(isa: str) -> list[str]:
    if command := os.environ.get(isa.upper() + "_CC"):
        return shlex.split(command)
    abi = "musleabihf" if "32" in isa else "muslabi64"
    return [os.environ.get("ZIG", "zig"), "cc", "-target", f"{TARGETS[isa]}-linux-{abi}"]


def emulator(isa: str) -> str:
    name = f"qemu-{TARGETS[isa]}"
    return os.environ.get(isa.upper() + "_QEMU") or shutil.which(name + "-static") or name


def run(name: str, binary: Path) -> int:
    return subprocess.run([emulator(name), binary.resolve()], cwd=binary.parent, timeout=15).returncode


def build(directory: Path, name: str, source: str, output: str, *options: str) -> Path:
    asm = directory / "fixture.s"
    asm.write_text(".text\n.set noreorder\n.set noat\n" + source)
    path = directory / output
    subprocess.run([*compiler(name), "-march=" + name[:6] + "r2", "-fno-pic", "-mno-abicalls",
                    "-nostdlib", "-static", asm, *options, "-o", path], check=True)
    return path


def assemble(directory: Path, name: str, source: str) -> bytes:
    obj = build(directory, name, source, "fixture.o", "-c")
    with obj.open("rb") as stream:
        return ELFFile(stream).get_section_by_name(".text").data()
