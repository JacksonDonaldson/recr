"""Rebuild and validate packaged shader modules with Slang and SPIRV-Tools."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

_MODULES = {
    "scan": (
        "checkAddresses", "scanPointers", "scanRiscv", "scanThumb", "scanA32", "scanA64",
        "decodeRiscv", "decodeThumb", "decodeA32", "decodeA64",
    ),
    "mips": ("decodeMips", "scanMips"),
    "powerpc": ("scanPointersBE", "decodePpc", "scanPpc"),
    "decode": ("decodeRange", "riscvStates"),
    "outline": ("intersections", "conflicts", "stackSlots", "linkLiveness"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the packaged shaders are stale")
    parser.add_argument("modules", nargs="*", help="shader modules to build (default all)")
    args = parser.parse_args()
    root = Path(__file__).parent
    with TemporaryDirectory() as tmp:
        for module in args.modules or _MODULES:
            if module not in _MODULES:
                parser.error(f"unknown module {module!r}, choose from {', '.join(_MODULES)}")
            # SPIR-V 1.3 lacks complete per-entry-point buffer interfaces.
            # Use a single entry point per file for unambiguous validation.
            for entry in _MODULES[module]:
                output = Path(tmp) / (entry + ".spv")
                subprocess.run([
                    "slangc", module + ".slang", "-target", "spirv", "-profile", "spirv_1_3",
                    "-fvk-use-entrypoint-name", "-O2", "-entry", entry, "-o", str(output),
                ], cwd=root, check=True)
                subprocess.run(["spirv-val", "--target-env", "vulkan1.1", str(output)], check=True)
                packaged = root / output.name
                if not args.check:
                    packaged.write_bytes(output.read_bytes())
                elif output.read_bytes() != packaged.read_bytes():
                    parser.error(f"rebuild {packaged.name} with python -m gpu.vulkan.build")


if __name__ == "__main__":
    main()
