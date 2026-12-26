"""QEMU commands and staging directories for the Zephyr shell trials."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

TASKS = ("cortex-m3", "cortex-m3-counts")
DEFAULT = "cortex_m3"
TARGETS = {
    DEFAULT: ("Cortex-M3", "lm3s6965evb"),
    "cortex_m4": ("Cortex-M4", "mps2-an386"),
    "cortex_m4f": ("Cortex-M4F", "mps2-an386"),
    "cortex_m7": ("Cortex-M7", "mps2-an500"),
    "cortex_m33": ("Cortex-M33", "mps2-an505"),
    "armv7a": ("ARMv7-A (ARM)", "xilinx-zynq-a9"),
    "armv7a_thumb": ("ARMv7-A (Thumb C code)", "xilinx-zynq-a9"),
    "armv7a_mixed": ("ARMv7-A (mixed ARM and Thumb)", "xilinx-zynq-a9"),
    "aarch64": ("AArch64", "virt,secure=on,gic-version=3"),
}


def qemu(arch: str, filename: str = "firmware.bin") -> list[str]:
    _, board = TARGETS[arch]
    emulator = "qemu-system-aarch64" if arch == "aarch64" else "qemu-system-arm"
    args = [emulator, "-M", board, "-nographic"]
    if arch == "aarch64":
        return [*args, "-cpu", "cortex-a53", "-nic", "none", "-bios", filename]
    if arch == "cortex_m33":
        return [*args, "-device", f"loader,file={filename},addr=0x10000000,force-raw=on"]
    if arch.startswith("armv7a"):
        return [*args, "-m", "512M", "-device", f"loader,file={filename},addr=0x100000,cpu-num=0,force-raw=on"]
    return [*args, "-kernel", filename]


def staging(task: Path, arch: str) -> Path:
    if arch == DEFAULT:
        return task / "build"
    return task.parents[1] / ".cache" / "firmware" / arch


def check_console(image: str, arch: str, binary: bytes, cases: Iterable[tuple[str, str]]) -> None:
    """Run a single UART session and check every response, excluding terminal colors and echo."""
    prompt = b"uart:~$ "
    # Mount only a private copy. The submitted image may be untrusted.
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "firmware.bin"
        path.write_bytes(binary)
        with subprocess.Popen(
            ["podman", "run", "--rm", "--network=none", "--cap-drop=all", "--read-only",
             "--security-opt=no-new-privileges", "--memory=1g", "--pids-limit=32", "-i",
             "-v", f"{path}:/work/firmware.bin:ro,Z", "-w", "/work", image,
             "timeout", "25", *qemu(arch)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
        ) as guest:
            def response(command: str) -> str:
                data = bytearray()
                while not data.endswith(prompt):
                    byte = guest.stdout.read(1)
                    if not byte or len(data) > 8192:
                        raise ValueError(f"{arch} lost the UART prompt after {command!r}, got {data[-300:]!r}")
                    data.extend(byte)
                plain = re.sub(rb"\x1b\[[0-9;]*m", b"", data[:-len(prompt)])
                return plain.decode().partition("\r\n")[2].replace("\r\n", "\n").removesuffix("\n")

            response("boot")
            for command, expected in cases:
                guest.stdin.write(command.encode() + b"\r")
                actual = response(command)
                if actual != expected:
                    guest.stdin.write(b"\x01x")
                    raise ValueError(f"{arch} {command!r} expected {expected!r}, got {actual!r}")
            guest.stdin.write(b"\x01x")
            if guest.wait(timeout=30) != 0:
                raise ValueError(f"{arch} QEMU did not exit cleanly")
