"""Check verified byte savings against the minimum for each input ELF."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import struct
import sys

from elftools.elf.constants import SH_FLAGS
from elftools.elf.elffile import ELFFile


MINIMA = Path(__file__).with_name("compactness.json")


def add_raise_minima(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--raise-minima", action="store_true",
        help="record new builds and raise compactness minima after all checks pass",
    )


def input_id(binary: Path) -> str:
    """Identify the original code and data independently of debug paths."""
    digest = hashlib.sha256()
    with binary.open("rb") as stream:
        for section in ELFFile(stream).iter_sections():
            if not section["sh_flags"] & SH_FLAGS.SHF_ALLOC or section.name == ".note.gnu.build-id":
                continue
            digest.update(struct.pack(">QQQ", section["sh_addr"], section["sh_size"], section["sh_flags"]))
            if section["sh_type"] != "SHT_NOBITS":
                digest.update(section.data())
    return digest.hexdigest()


def check_compactness(results: dict[str, tuple[Path, int]], *, raise_minima: bool) -> None:
    """Compare all workloads before updating any of them."""
    measured = {key: (input_id(binary), freed) for key, (binary, freed) in results.items()}
    failures = []
    changes = 0
    # Parallel make targets share one file. Read it under the same lock as the update.
    with MINIMA.open("r+" if raise_minima else "r") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX if raise_minima else fcntl.LOCK_SH)
        minima = json.load(stream)
        for key, (build, actual) in measured.items():
            builds = minima.setdefault(key, {})
            minimum = builds.get(build)
            if minimum is None:
                message = f"{key} freed {actual} bytes on a new build ({build[:12]}). Record its minimum"
            elif actual < minimum:
                failures.append(f"{key} freed {actual} bytes, minimum {minimum} (lost {minimum - actual} bytes)")
                continue
            elif actual == minimum:
                continue
            else:
                message = (
                    f"{key} freed {actual} bytes (+{actual - minimum}). Raise the minimum from {minimum} to {actual}"
                )
            if not raise_minima:
                print(f"WARNING: {message} with --raise-minima", file=sys.stderr)
            builds[build] = actual
            changes += 1

        if failures:
            raise SystemExit("Compactness regression:\n  " + "\n  ".join(failures))
        if raise_minima and changes:
            stream.seek(0)
            stream.write(json.dumps(minima, indent=2, sort_keys=True) + "\n")
            stream.truncate()
            print(f"Updated {MINIMA} for {changes} build(s)")
