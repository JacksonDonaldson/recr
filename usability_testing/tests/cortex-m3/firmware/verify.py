"""Check the Zephyr target and record handler offsets for host-side review."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys

from elftools.elf.constants import SH_FLAGS
from elftools.elf.elffile import ELFFile


def verify(arch: str, base: int) -> None:
    cpu = arch.removeprefix("cortex_").removesuffix("f").upper()
    if arch.startswith("armv7a"):
        cpu = "A9"
    elif arch == "aarch64":
        cpu = "A53"
    config = Path("/build/zephyr/.config").read_text().splitlines()
    if f"CONFIG_CPU_CORTEX_{cpu}=y" not in config:
        raise ValueError(f"Expected Cortex-{cpu} for {arch}")

    data = Path("/firmware.bin").read_bytes()
    space = data
    offsets = {}
    with Path("/build/zephyr/zephyr.elf").open("rb") as stream:
        elf = ELFFile(stream)
        if (elf.elfclass == 64) != (arch == "aarch64"):
            raise ValueError(f"Wrong ELF class for {arch}")
        hard = arch in ("cortex_m4f", "cortex_m7", "cortex_m33")
        if bool(elf.header.e_flags & 0x400) != hard:
            raise ValueError(f"Wrong float ABI for {arch}")
        if cpu in ("A9", "A53"):
            text = elf.get_section_by_name("text")
            if not text["sh_flags"] & SH_FLAGS.SHF_EXECINSTR:
                raise ValueError(f"Non-executable text section for {arch}")
            start = text["sh_addr"] - base
            space = data[start:start + text["sh_size"]]
        symbols = elf.get_section_by_name(".symtab")
        for command in ("add", "remove", "execute", "show"):
            symbol, = symbols.get_symbol_by_name("cmd_dynamic_" + command)
            address = symbol["st_value"]
            thumb = arch.startswith("cortex_") or arch == "armv7a_thumb"
            if arch == "armv7a_mixed":
                thumb = command in ("add", "execute")
            if bool(address & 1) != thumb:
                raise ValueError(f"Wrong instruction state for {arch} dynamic {command}")
            offsets[command] = (address & ~1) - base

    if b"\xff" * 4096 not in space:
        raise ValueError(f"Missing 4 KiB extension space for {arch}")
    if min(offsets.values()) < 0 or max(offsets.values()) + 4 > len(data):
        raise ValueError(f"Invalid image layout for {arch}")
    Path("/handlers.json").write_text(json.dumps({"sha256": sha256(data).hexdigest(), "offsets": offsets}))


if __name__ == "__main__":
    verify(sys.argv[1], int(sys.argv[2], 0))
