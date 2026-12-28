"""Exercise the cross-compilers, emulators and headless exporter for install.sh."""

from __future__ import annotations

import os
from pathlib import Path
import shlex
import subprocess
import sys

from elftools.elf.elffile import ELFFile

from input_parser import ParseError, parse_re_file
from test import powerpc_toolchain
from test.e2e.outline_corpus import TARGETS, run_original, target_for


def check_ghidra(directory: Path) -> None:
    print("Checking headless Ghidra analysis and XML export", flush=True)
    xml = directory / "probe.xml"
    headless = Path(os.environ["GHIDRA_HOME"]) / "support/analyzeHeadless"
    result = subprocess.run([
        headless, directory, "check", "-import", directory / "probe",
        "-scriptPath", Path(__file__).parent / "ghidra_scripts",
        "-postScript", "ExportGhidraXml.java", xml,
        "-analysisTimeoutPerFile", "300", "-deleteProject",
    ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=360)
    # A failed postscript can leave analyzeHeadless with a successful exit code.
    try:
        result.check_returncode()
        export = parse_re_file(str(xml))
        if export.isa != "x86_64" or not any(fn.name == "main" for fn in export.functions):
            raise RuntimeError("Expected x86-64 main in Ghidra export")
    except (subprocess.CalledProcessError, ParseError, RuntimeError):
        print(result.stdout, file=sys.stderr)
        raise


def check_riscv64(directory: Path, runner: str) -> None:
    print("Checking RV64 Linux compiler, loader and libc", flush=True)
    compiler = shlex.split(os.environ["RISCV64_CC"])
    binary = directory / "rv64"
    subprocess.run([
        *compiler, "-march=rv64gc", "-mabi=lp64d", directory / "probe.c", "-o", binary,
    ], check=True)
    output = subprocess.check_output([runner, "-L", os.environ["RISCV64_SYSROOT"], binary], timeout=15)
    if output != b"recr\n":
        raise RuntimeError(f"Unexpected RV64 libc output from {runner}: {output!r}")


def check_elfv1(directory: Path, runner: str) -> None:
    print("Checking PPC64 ELFv1 compiler and static libc", flush=True)
    compiler = powerpc_toolchain.compiler(powerpc_toolchain.ELFV1)
    binary = directory / "ppc64-libc"
    subprocess.run([
        *compiler, "-mabi=elfv1", "-static", "-no-pie", directory / "probe.c", "-o", binary,
    ], check=True)
    with binary.open("rb") as stream:
        powerpc_toolchain.verify_abi(ELFFile(stream), powerpc_toolchain.ELFV1)
    output = subprocess.check_output([runner, binary], timeout=15)
    if output != b"recr\n":
        raise RuntimeError(f"Unexpected ELFv1 libc output from {runner}: {output!r}")


def check_setup(directory: Path) -> None:
    for name in TARGETS:
        target = target_for(name)
        print(f"Checking Zig and QEMU for {name}", flush=True)
        work = directory / name
        work.mkdir()
        _, runner, _ = run_original(work, name, target)
        if name == "riscv64":
            check_riscv64(directory, runner)
        if name == powerpc_toolchain.ELFV1:
            check_elfv1(directory, runner)
    check_ghidra(directory)


if __name__ == "__main__":
    try:
        check_setup(Path(sys.argv[1]).resolve())
    except (RuntimeError, ParseError, subprocess.SubprocessError) as exc:
        sys.exit(f"install.sh: {exc}")
