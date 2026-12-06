"""Independent AArch64 assembly, linking, and execution for test fixtures."""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import shutil
import subprocess

from elftools.elf.elffile import ELFFile


def compiler() -> list[str]:
    if command := os.environ.get("AARCH64_CC"):
        return shlex.split(command)
    return [os.environ.get("ZIG", "zig"), "cc", "-target", "aarch64-linux-musl"]


def build(directory: Path, source: str, name: str, *options: str) -> Path:
    assembly, output = directory / f"{name}.s", directory / name
    assembly.write_text(".arch armv8.5-a\n.arch_extension aes\n" + source)
    subprocess.run([
        *compiler(), "-nostdlib", str(assembly), *options, "-o", str(output),
    ], check=True)
    return output


def section(path: Path, name: str = ".text") -> bytes:
    with path.open("rb") as stream:
        return ELFFile(stream).get_section_by_name(name).data()


def run(path: Path) -> int:
    qemu = os.environ.get("AARCH64_QEMU") or shutil.which("qemu-aarch64-static") or "qemu-aarch64"
    return subprocess.run([qemu, path], timeout=10).returncode
