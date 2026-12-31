"""Select and check the six RISC-V Linux ABIs used for PCRE2."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
from tempfile import TemporaryDirectory

from elftools.elf.elffile import ELFFile


ABIS = {
    "riscv32": "ilp32d", "riscv32_ilp32": "ilp32", "riscv32_ilp32f": "ilp32f",
    "riscv64": "lp64d", "riscv64_lp64": "lp64", "riscv64_lp64f": "lp64f",
}


def verify_abi(elf: ELFFile, arch: str) -> None:
    """Check the linked ELF, including the float calling convention and RVE."""
    abi = ABIS[arch]
    expected = {"d": 4, "f": 2}.get(abi[-1], 0)
    if (elf["e_machine"] != "EM_RISCV" or not elf.little_endian
            or elf.elfclass != (32 if abi.startswith("ilp32") else 64)
            or elf["e_flags"] & 0xE != expected):
        raise ValueError(f"expected RISC-V {abi} ABI, got {elf['e_machine']} "
                         f"ELF{elf.elfclass} e_flags={elf['e_flags']:#x}")


def musl_compiler(arch: str) -> str:
    """Select a CPU whose Zig-built startup files match the requested ABI."""
    isa = arch.partition("_")[0]
    cc = [os.environ.get("ZIG", "zig"), "cc", "-target", f"{isa}-linux-musl"]
    abi = ABIS[arch]
    if not abi.endswith("d"):
        cpu = "baseline-d" if abi.endswith("f") else "baseline-d-f"
        cc.extend((f"-mcpu={cpu}", f"-mabi={abi}"))
    return shlex.join(cc)


def _zig_lib() -> Path:
    output = subprocess.check_output([os.environ.get("ZIG", "zig"), "env"], text=True)
    match = re.search(r'^\s*\.lib_dir = (".*"),$', output, re.MULTILINE)
    lib = json.loads(match[1]) if match else json.loads(output)["lib_dir"]
    return Path(lib).resolve()


@contextmanager
def build_env(arch: str) -> Iterator[dict[str, str] | None]:
    """Supply an isolated Zig musl tree for single-float setjmp and longjmp."""
    if not ABIS.get(arch, "").endswith("f"):
        yield None
        return
    # Zig's musl sources use double-precision saves for both hard-float
    # ABIs. Keep their slot offsets and preserve ABI_FLEN bits per register.
    prelude = "#ifdef __riscv_float_abi_single\n#define fsd fsw\n#define fld flw\n#endif\n"
    with TemporaryDirectory(prefix="pcre2-zig-") as root:
        source, dest = _zig_lib(), Path(root)
        for part in ("libc", "musl", "src", "setjmp", arch.partition("_")[0]):
            for path in source.iterdir():
                if path.name != part:
                    (dest / path.name).symlink_to(path)
            source, dest = source / part, dest / part
            dest.mkdir()
        for path in source.iterdir():
            if path.name in {"setjmp.S", "longjmp.S"}:
                (dest / path.name).write_text(prelude + path.read_text())
            else:
                (dest / path.name).symlink_to(path)
        yield dict(os.environ, ZIG_LIB_DIR=root)
