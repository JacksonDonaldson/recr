"""Cache raw-image compaction across edits to the recr extension."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import stat
import sys
from typing import TYPE_CHECKING

import cache
from diagnostics import Warning
from optimizers.outliner import FunctionRewrite
from recompiler.arm_target import ARM_ISAS

if TYPE_CHECKING:
    from binary.raw import RawBinary
    from codezip import Receipt
    from recompiler.raw import RawInput


WarningEvent = Warning | tuple[int, int, str]
_SOURCE_ROOT = Path(__file__).resolve().parent.parent


def _directory(uid: int) -> Path:
    return cache.CACHE_ROOT.with_name(f"codezip-recr-{uid}")


def entry_path(
    raw: RawInput, protected: frozenset[int], preserved: frozenset[int],
    *, preserved_ranges: Sequence[tuple[int, int]] = (), preserve_x87_pointer: bool = False,
) -> Path | None:
    uid = os.getuid()
    directory = _directory(uid)
    try:
        directory.mkdir(mode=0o700, exist_ok=True)
        info = directory.lstat()
    except OSError:
        return None
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != uid or info.st_mode & 0o077:
        return None

    binary = raw.binary
    digest = sha256(binary.image_bytes())
    metadata = (
        sys.implementation.cache_tag, raw.parsed.isa, binary.riscv_march, sorted(protected), sorted(preserved), raw.parsed.warnings,
        raw.parsed.arm_ranges, raw.parsed.arm_mixed, raw.parsed.skipped_ranges,
        [(f.name, f.start_address, f.file_offset, f.length, f.alignment_gaps, f.arm_state) for f in raw.parsed.functions],
        [(split.function.name, split.hook_ranges) for split in raw.parsed.split_functions],
        sorted((f.start_address, ref.to.value, ref.from_.kind.name, ref.from_.value)
               for f in raw.parsed.functions for ref in f.incoming_references),
        raw.parsed.switch_case_ranges, sorted(raw.parsed.thumb_entry_points),
        sorted(raw.parsed.noreturn_entries), sorted(preserved_ranges),
        [(r.start_address, r.file_offset, r.length, r.flags) for r in binary.regions],
        sorted(raw.symbols.items()), sorted(binary.entry_points), preserve_x87_pointer,
    )
    digest.update(json.dumps(metadata).encode())
    if raw.parsed.isa in ("aarch64", *ARM_ISAS, "ppc32", "ppc64", "ppc64le"):
        digest.update(version("capstone").encode())

    # Editable and installed builds both include these sources and decoder tables.
    sources = [_SOURCE_ROOT / name for name in ("codezip.py", "diagnostics.py", "ir.py", "recr.py", "uplifter.py")]
    for package in ("binary", "gpu", "isa", "optimizers", "recompiler"):
        sources.extend(
            path for path in (_SOURCE_ROOT / package).rglob("*")
            if path.suffix in (".py", ".sla", ".cu", ".c", ".spv")
        )
    try:
        for source in sorted(sources):
            digest.update(sha256(source.read_bytes()).digest())
    except OSError:
        return None
    return directory / f"{digest.hexdigest()}.json"


@dataclass
class Compaction:
    receipt: Receipt
    patches: list[tuple[int, str]]
    warnings: list[WarningEvent]
    rewrites: list[FunctionRewrite]

    def apply(self, binary: RawBinary) -> None:
        for address, data in self.patches:
            binary.write(address, bytes.fromhex(data))
        for region in self.receipt["freed"]:
            binary.write(region["address"], b"\xff" * region["length"])


def load(path: Path) -> Compaction | None:
    try:
        checksum, _, data = path.read_bytes().partition(b"\n")
    except OSError:
        return None
    if checksum != sha256(data).hexdigest().encode():
        return None
    entry = json.loads(data)
    return Compaction(
        entry["receipt"],
        [tuple(patch) for patch in entry["patches"]],
        [Warning(*event) if len(event) == 2 else tuple(event) for event in entry["warnings"]],
        [
            FunctionRewrite(
                item["start"], item["live_end"], item["original_end"],
                tuple((start, end) for start, end in item["shared_blocks"]),
                tuple((start, end) for start, end in item.get("gaps", ())),
            )
            for item in entry["rewrites"]
        ],
    )


def store(
    path: Path, binary: RawBinary, receipt: Receipt, warnings: list[WarningEvent],
    rewrites: list[FunctionRewrite],
) -> None:
    data = json.dumps({
        "receipt": receipt,
        "patches": [
            (region["address"], binary.read(region["address"], region["length"]).hex())
            for region in receipt.get("modified", [])
        ],
        "warnings": warnings,
        "rewrites": [asdict(rewrite) for rewrite in rewrites],
    }, separators=(",", ":")).encode()
    checksum = sha256(data).hexdigest().encode()
    try:
        cache.replace(path, lambda pending: pending.write_bytes(checksum + b"\n" + data))
    except OSError:
        # An unavailable cache does not prevent writing the recr output.
        pass
