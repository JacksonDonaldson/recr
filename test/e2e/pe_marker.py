"""Run positive recr hook checks against disposable Windows marker fixtures."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from capstone import CS_ARCH_X86, CS_MODE_64, Cs
import pytest
import unicorn
from unicorn.x86_const import UC_X86_REG_RAX, UC_X86_REG_RIP, UC_X86_REG_RSP
import yaml

from binary.pe import PE
from run_recr_pcre2 import _enable_cfg, _pe_symbols


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CC = shlex.split(os.environ.get("MINGW64_CC", "x86_64-w64-mingw32-gcc"))
WINE = shlex.split(os.environ.get("WINE64", "wine"))
HOST = HERE / "pe_marker_host.c"


def compile_fixture(path: Path, *inputs: str | Path) -> None:
    subprocess.run([*CC, "-O1", "-nostdlib", *inputs, "-o", path], check=True)


def build_pair(
    directory: Path, case: str, export: Callable[[Path], Path],
) -> tuple[Path, Path, int]:
    original, hooked = directory / "original", directory / "hooked"
    original.mkdir()
    hooked.mkdir()
    name = "marker.exe" if case == "exe" else "marker.dll"
    source, output = original / name, hooked / name
    inputs: list[str | Path] = [HERE / "pe_marker.c"]
    if case == "exe":
        inputs.extend([HOST, "-Wl,--entry,demo_start", "-lkernel32"])
    else:
        inputs.extend(["-shared", "-Wl,--entry,0,--image-base,0x185000000"])
    if case == "cfg":
        # Reuse the PCRE2 fixture's load configuration with this export as its first target.
        inputs.extend(["-Dpcre2_get_ovector_count_8=demo_marker", HERE / "recr_pcre2_pe_cfg.S", "-lkernel32"])
    if case == "report":
        inputs.append("-DREPORT")
    compile_fixture(source, *inputs)
    if case == "cfg":
        _enable_cfg(source, CC)
    before = PE(source)
    snapshot = source.read_bytes()
    xml = export(source)
    symbol = "demo_report" if case == "report" else "demo_marker"
    entry, _ = _pe_symbols(source, CC)[symbol]
    receipt = directory / "receipt.yaml"
    command = [sys.executable, ROOT / "recr.py", source, xml, HERE / "pe_marker.re.c"]
    if case != "cfg":
        command.extend(["--cc", shlex.join(CC)])
    flags = ["--", "-DREPORT"] if case == "report" else []
    plan = json.loads(subprocess.check_output([*command, "--plan", *flags]))
    assert plan["success"] and len(plan["hooks"]) == 1
    hook, = plan["hooks"]
    assert (hook["name"], hook["entry"], hook["patch_address"]) == (symbol, entry, entry)
    assert not hook["calls_original"]
    subprocess.run([*command, "-o", output, "-r", receipt, *flags], check=True)
    assert source.read_bytes() == snapshot
    after = PE(output)
    after.require_rewritable()
    assert after.entry_rva == before.entry_rva
    # The branch is five bytes, but the receipt covers whole instructions.
    instructions = Cs(CS_ARCH_X86, CS_MODE_64).disasm(before.read(entry, 16), entry)
    size = next(i.address + i.size - entry for i in instructions if i.address + i.size >= entry + 5)
    assert after.read(entry, 1) == b"\xe9"
    assert before.read(entry, size) != after.read(entry, size)
    assert {"address": entry, "length": size} in yaml.safe_load(receipt.read_text())["modified"]
    assert before.base_relocations.items() <= after.base_relocations.items()
    if any(before.read(before.checksum_address, 4)):
        assert any(after.read(after.checksum_address, 4))
    assert not after.update_checksum()
    if case == "cfg":
        assert before.guard_cf is not None and after.guard_cf == before.guard_cf
        assert before.guard_cf.function_entries[entry - before.image_base] == b"\0"
    return source, output, entry


@pytest.mark.parametrize("case", ["exe", "dll", "cfg"])
def test_marker_exit(
    tmp_path: Path, ghidra_export: Callable[[Path], Path], case: str,
) -> None:
    original, hooked, _ = build_pair(tmp_path, case, ghidra_export)
    host = tmp_path / "host.exe"
    if case != "exe":
        compile_fixture(host, HOST, "-DTEST_DLL", "-Wl,--entry,demo_start", "-lkernel32")
    env = {**os.environ, "WINEDEBUG": "-all", "WINEDLLOVERRIDES": "winemenubuilder.exe=d"}
    for path, expected in ((original, 17), (hooked, 173)):
        result = subprocess.run(
            [*WINE, path if case == "exe" else host], cwd=path.parent, env=env,
            timeout=90, capture_output=True,
        )
        assert result.returncode == expected, (path, result.stdout, result.stderr)


def test_emulated_report(tmp_path: Path, ghidra_export: Callable[[Path], Path]) -> None:
    """Stop on return from a simulated device callback. No kernel code is loaded."""
    original, hooked, entry = build_pair(tmp_path, "report", ghidra_export)
    for path, message in ((original, b"test device ready"), (hooked, b"test device stopped by marker hook")):
        image = PE(path)
        cpu = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64)
        cpu.mem_map(image.image_base, image.image_size)
        for address, size in image.mapped_ranges():
            cpu.mem_write(address, image.read(address, size))
        stack, stop = 0x10808, 0x10000
        cpu.mem_map(0x10000, 4096)
        cpu.mem_write(stack, stop.to_bytes(8, "little"))
        cpu.reg_write(UC_X86_REG_RSP, stack)
        cpu.emu_start(entry, stop, count=64)
        assert cpu.reg_read(UC_X86_REG_RIP) == stop
        assert cpu.reg_read(UC_X86_REG_RSP) == stack + 8
        pointer = cpu.reg_read(UC_X86_REG_RAX)
        assert cpu.mem_read(pointer, len(message) + 1) == message + b"\0"
