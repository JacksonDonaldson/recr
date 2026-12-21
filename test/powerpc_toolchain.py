"""Cross-assemble, link and execute PowerPC fixtures."""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import shutil
import subprocess

from elftools.elf.elffile import ELFFile


TARGETS = {"ppc32": "powerpc", "ppc64": "powerpc64", "ppc64le": "powerpc64le"}


def compiler(isa: str) -> list[str]:
    if command := os.environ.get(isa.upper() + "_CC"):
        return shlex.split(command)
    return [os.environ.get("ZIG", "zig"), "cc", "-target", TARGETS[isa] + "-linux-musl"]


def build(directory: Path, isa: str, source: str, name: str, *options: str) -> Path:
    assembly, output = directory / f"{name}.s", directory / name
    abi = "" if isa == "ppc32" else ".abiversion 2\n"
    assembly.write_text(abi + ".text\n" + source)
    subprocess.run([*compiler(isa), "-nostdlib", "-static", str(assembly), *options, "-o", str(output)], check=True)
    return output


def assemble(directory: Path, isa: str, source: str) -> bytes:
    path = build(directory, isa, source, "corpus.o", "-c")
    with path.open("rb") as stream:
        return ELFFile(stream).get_section_by_name(".text").data()


def emulator(isa: str) -> str:
    cpu = "ppc" if isa == "ppc32" else isa
    return os.environ.get(isa.upper() + "_QEMU") or shutil.which(f"qemu-{cpu}-static") or f"qemu-{cpu}"


def run(isa: str, path: Path) -> int:
    return subprocess.run([emulator(isa), path.resolve()], cwd=path.parent, timeout=15).returncode
