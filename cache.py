"""Shared on-disk cache for codezip's derived, disposable data.

The compiled CUDA library and parsed SLEIGH specification live under one
root. Raw recr compaction uses a private per-user directory alongside it.
Entries are keyed by a content digest. Writers go through a temporary file
and an atomic rename so concurrent runs see only complete entries.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
from typing import Callable

CACHE_ROOT = Path(tempfile.gettempdir()) / "codezip-cuda"
PERSISTENT = True


@contextmanager
def cold_environment() -> Iterator[dict[str, str]]:
    """Isolate build caches for a fresh recr --cold-cache process."""
    with tempfile.TemporaryDirectory(prefix="recr-cold-") as directory:
        yield {
            **os.environ, "_RECR_COLD_CACHE": "1", "TMPDIR": directory,
            "CUDA_CACHE_DISABLE": "1", "CCACHE_DISABLE": "1",
            "SCCACHE_DIR": str(Path(directory) / "sccache"),
        }


def entry_path(namespace: str, key: str, suffix: str) -> Path:
    """Return the path of one cache entry."""
    return CACHE_ROOT / namespace / f"{key}{suffix}"


def replace(target: Path, writer: Callable[[Path], None]) -> None:
    """Fill ``target`` through a temporary file, then rename it into place."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        temporary = Path(directory) / target.name
        writer(temporary)
        os.replace(temporary, target)
