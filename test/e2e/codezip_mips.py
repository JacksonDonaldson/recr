"""Run the normal codezip CLI on the full MIPS export with optional required Vulkan scans."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import codezip
import gpu


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--vulkan", action="store_true")
    args, rest = parser.parse_known_args()
    with gpu.require_backend("vulkan" if args.vulkan else None):
        return codezip.main(rest)


if __name__ == "__main__":
    raise SystemExit(main())
