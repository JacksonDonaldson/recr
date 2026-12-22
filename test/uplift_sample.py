"""Uplift and pretty-print every function in the sample ELF.

Run directly from the project root:

    python test/uplift_sample.py

The script builds ``test/build/sample`` from ``test/sample.c`` when it is
missing or stale, runs headless Ghidra on that ELF, uplifts every parsed
function, and prints the resulting IR.  It exits nonzero if any function
cannot be uplifted.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from binary.binary import Binary
from input_parser import parse_re_file
from parsers.base import ParseResult
from uplifter import Uplifter

TEST_DIR = Path(__file__).resolve().parent
SAMPLE_ELF = TEST_DIR / "build" / "sample"


def uplift_sample(sample_elf: Path, sample_xml: Path) -> tuple[ParseResult, Binary, Uplifter]:
    """Uplift every function in a matching ELF and Ghidra export."""
    parsed = parse_re_file(str(sample_xml))
    binary = Binary(sample_elf)
    uplifter = Uplifter(parsed.isa, binary)
    for function in parsed.functions:
        uplifter.uplift_function(function)
    return parsed, binary, uplifter


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-pretty",
        action="store_true",
        help="uplift and summarize without printing the IR",
    )
    args = parser.parse_args(argv)

    with TemporaryDirectory() as project:
        xml = Path(project) / "sample.xml"
        subprocess.run([
            "make", "-C", str(TEST_DIR), "ghidra-xml",
            f"GHIDRA_PROJECT_DIR={project}", f"GHIDRA_XML={xml}",
        ], check=True, stdout=sys.stderr)
        parsed = parse_re_file(str(xml))
    binary = Binary(SAMPLE_ELF)
    uplifter = Uplifter(parsed.isa, binary)
    failures: list[tuple[str, Exception]] = []

    for function in parsed.functions:
        try:
            uplifter.uplift_function(function)
        except ValueError as exc:
            failures.append((function.name, exc))
        except Exception as exc:  # noqa: BLE001 - the harness reports all errors
            failures.append((function.name, exc))

    for message, option in parsed.warnings:
        print(f"{SAMPLE_ELF}: warning: {message} [-W{option}]", file=sys.stderr)

    uplifted = len(parsed.functions) - len(failures)
    print(
        f"uplifted {uplifted}/{len(parsed.functions)} functions "
        f"using {parsed.isa} from {SAMPLE_ELF}"
    )

    for name, exc in failures:
        print(f"failed {name}: {exc}", file=sys.stderr)

    if not args.no_pretty:
        for function in parsed.functions:
            if not function.basic_blocks:
                continue
            print()
            function.pretty_print()

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
