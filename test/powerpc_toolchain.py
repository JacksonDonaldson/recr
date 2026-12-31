"""Cross-assemble, link and execute PowerPC fixtures."""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import shutil
import subprocess

from elftools.elf.elffile import ELFFile

from recompiler.target import powerpc_target


TARGETS = {"ppc32": "powerpc", "ppc64": "powerpc64", "ppc64le": "powerpc64le"}
_OBJECT_HEADERS = {
    "ppc32": ("EM_PPC", 32, False, 0),
    "ppc64": ("EM_PPC64", 64, False, 2),
    "ppc64le": ("EM_PPC64", 64, True, 2),
}
ELFV1 = "ppc64_elfv1"
ELFV1_LE = "ppc64le_elfv1"
ELFV1_TARGETS = (ELFV1, ELFV1_LE)
PCRE2_TARGETS = (*TARGETS, *ELFV1_TARGETS)


def elfv1_flags(arch: str) -> tuple[str, ...]:
    extra = ("-mlittle-endian", "-mlong-double-64") if arch == ELFV1_LE else ()
    return (*extra, "-mabi=elfv1", "-mcpu=powerpc64", "-mtraceback=no")


def verify_abi(elf: ELFFile, name: str) -> None:
    target = powerpc_target(elf, compaction=True)
    actual = target.isa + ("_elfv1" if elf.get_section_by_name(".opd") is not None else "")
    if actual != name:
        raise ValueError(f"expected PowerPC target {name}, got {actual}")


def compiler(isa: str) -> list[str]:
    if command := os.environ.get(isa.upper() + "_CC"):
        return shlex.split(command)
    if isa == ELFV1_LE:
        return compiler(ELFV1)
    if isa == ELFV1:
        return ["powerpc64-linux-gnu-gcc"]
    abi = "musleabihf" if isa == "ppc32" else "musl"
    return [os.environ.get("ZIG", "zig"), "cc", "-target", f"{TARGETS[isa]}-linux-{abi}"]


def build(directory: Path, isa: str, source: str, name: str, *options: str) -> Path:
    assembly, output = directory / f"{name}.s", directory / name
    abi = "" if isa == "ppc32" else ".abiversion 2\n"
    assembly.write_text(abi + ".text\n" + source)
    subprocess.run([*compiler(isa), "-nostdlib", "-static", str(assembly), *options, "-o", str(output)], check=True)
    return output


def assemble(directory: Path, isa: str, source: str) -> bytes:
    path = build(directory, isa, source, "corpus.o", "-c")
    with path.open("rb") as stream:
        elf = ELFFile(stream)
        expected = _OBJECT_HEADERS[isa]
        actual = (elf.header.e_machine, elf.elfclass, elf.little_endian, elf.header.e_flags & 3)
        if actual != expected:
            raise ValueError(f"expected PowerPC object for {isa} {expected}, got {actual}")
        return elf.get_section_by_name(".text").data()


def emulator(isa: str) -> str:
    if isa in ELFV1_TARGETS:
        return os.environ.get(isa.upper() + "_QEMU") or emulator(isa.removesuffix("_elfv1"))
    cpu = "ppc" if isa == "ppc32" else isa
    return os.environ.get(isa.upper() + "_QEMU") or shutil.which(f"qemu-{cpu}-static") or f"qemu-{cpu}"


def run(isa: str, path: Path) -> int:
    return subprocess.run([emulator(isa), path.resolve()], cwd=path.parent, timeout=15).returncode
