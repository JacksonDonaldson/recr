"""Read-only checks on the AMD64 Windows 10.0.28000.3779 function override tables."""

from __future__ import annotations

from hashlib import sha256
import os
from pathlib import Path

import pytest

from binary.pe import PE


@pytest.mark.parametrize("name,digest,table,sites,targets", [
    ("kernelbase.dll", "636548833cca0c4a5002c37a6fb4b90203e6a563bd3e43e4190d6e459e9e13eb",
     (0x40fe7c, 88), (0x1ad011,), (0x19dda0,)),
    ("combase.dll", "f220127d274df4836d310fd8e96fbd2e1b430adac6b1a7aa7b3291d752333f66",
     (0x37e684, 88), (0x270011,), (0x25b630,)),
    ("ntdll.dll", "1743cb95cc494ac9d77e2ece570dcd47350595f1b5907ff40022e9d275cd0483",
     (0x25e74c, 328), (0x172011, 0x172021, 0x172031),
     (0x12ece0, 0x1673a0, 0x167980, 0x168380, 0x168580, 0x168700, 0x1688c0, 0x168a00)),
], ids=["kernelbase", "combase", "ntdll"])
def test_windows_function_override(
    name: str, digest: str, table: tuple[int, int], sites: tuple[int, ...], targets: tuple[int, ...],
) -> None:
    path = Path(os.environ["RECR_DVRT_SAMPLES"]) / name
    assert sha256(path.read_bytes()).hexdigest() == digest
    image = PE(path)
    dynamic = image.dynamic_relocations
    assert not dynamic.unsupported
    base = image.image_base
    rva, size = table
    assert dynamic.table == (base + rva, base + rva + size)
    assert dynamic.sites == tuple((base + rva, base + rva + 4) for rva in sites)
    assert dynamic.targets == {base + rva for rva in targets}
    # These builds use a direct jump to each original function on disk.
    for (start, end), original in zip(dynamic.sites, targets):
        assert image.read(start - 1, 1) == b"\xe9"
        assert end + int.from_bytes(image.read(start, 4), "little", signed=True) == base + original
    assert dynamic.targets <= image.patch_metadata.targets
    assert set(dynamic.ranges) <= set(image.patch_metadata.ranges)
    with pytest.raises(ValueError, match="cannot rewrite signed PE"):
        image.require_rewritable()
