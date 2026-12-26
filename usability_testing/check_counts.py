"""Exercise a submitted dynamic command counter image in an isolated QEMU guest."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import firmware
import run


def cases(*, patched: bool) -> list[tuple[str, str]]:
    """Expected commands and complete replies in one shell session."""
    steps = []
    counts: dict[str, int] = {}

    def usage(name: str) -> str:
        return f" uses={counts[name]}" if patched else ""

    def add(name: str) -> None:
        steps.append((f"dynamic add {name}", "command added successfully"))
        counts[name] = 0

    def remove(name: str) -> None:
        steps.append((f"dynamic remove {name}", "command removed successfully"))
        del counts[name]

    def execute(name: str, keys: str | None = None) -> None:
        counts[name] += 1
        steps.append((f"dynamic execute {keys or name}", f"dynamic command: {name}{usage(name)}"))

    def show() -> None:
        rows = ["Dynamic command list:"]
        rows.extend(f"[{i:3}] {name}{usage(name)}" for i, name in enumerate(sorted(counts)))
        steps.append(("dynamic show", "\n".join(rows) if counts else "Please add some commands first."))

    show()
    add("Vega")
    show()
    execute("Vega")
    add("Ace")
    add("Mira")
    show()
    execute("Vega", "Ve\t")
    execute("Ace")
    steps.extend([
        ("dynamic add Vega", "duplicated command"),
        ("dynamic add not-ok", "bad command name - please use only alphanumerical characters"),
        ("dynamic execute vega", "execute: unknown parameter: vega"),
        ("dynamic remove vega", "did not find command: vega"),
    ])
    show()
    remove("Mira")
    show()
    remove("Vega")
    steps.append(("dynamic execute Vega", "execute: unknown parameter: Vega"))
    add("Vega")
    show()
    execute("Vega")
    remove("Ace")
    remove("Vega")
    show()

    # Fill the table in reverse order. Two long names differ only at the last byte.
    for i in reversed(range(18)):
        add(f"item{i:02}")
    prefix = "X" * 31
    add(prefix + "A")
    add(prefix + "B")
    execute(prefix + "B")
    steps.append(("dynamic add Extra", "command limit reached"))
    for _ in range(10):
        execute("item07")
    show()
    remove("item17")
    add("Extra")
    show()
    steps.append(("demo ping", "pong"))
    return steps


def original_image(binary: Path, arch: str | None) -> tuple[str, bytes]:
    manifest = binary.parent / "run.json"
    if manifest.is_file():
        record = json.loads(manifest.read_text())
        if record.get("test") != "cortex-m3-counts" or record.get("arch") not in firmware.TARGETS:
            raise ValueError("expected a dynamic command trial with a known architecture")
        if arch is not None and arch != record["arch"]:
            raise ValueError("--arch differs from the saved trial")
        original = (binary.parent / "inputs" / "firmware.bin").read_bytes()
        if sha256(original).hexdigest() != record["inputs"]["firmware.bin"]:
            raise ValueError("saved firmware does not match run.json")
        return record["arch"], original

    arch = arch or firmware.DEFAULT
    path, = run.build(run.TESTS / "cortex-m3-counts", arch)
    return arch, path.read_bytes()


def check_entries(original: bytes, patched: bytes, arch: str) -> None:
    """Require changes at each handler in the exact build being exercised."""
    if len(patched) != len(original):
        raise ValueError("submitted firmware size differs from the original")
    info = json.loads(subprocess.check_output([
        "make", "-s", "--no-print-directory", "-C", str(run.TESTS / "cortex-m3-counts"),
        f"ARCH={arch}", "handlers",
    ]))
    if sha256(original).hexdigest() != info["sha256"]:
        raise ValueError("the firmware builder does not match the original input")
    for name, start in info["offsets"].items():
        if original[start:start + 4] == patched[start:start + 4]:
            raise ValueError(f"dynamic {name} handler entry is unchanged")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--arch", choices=firmware.TARGETS, help="defaults to the saved trial or cortex_m3")
    args = parser.parse_args()
    steps = cases(patched=True)
    try:
        arch, original = original_image(args.binary, args.arch)
        patched = args.binary.read_bytes()
        check_entries(original, patched, arch)
        firmware.check_console(run.trial_image(), arch, patched, steps)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"PASS {arch}, four handler entries changed and {len(steps)} commands matched")


if __name__ == "__main__":
    main()
