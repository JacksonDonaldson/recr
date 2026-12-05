"""Build and call the optional native RISC-V constant propagation scan."""

from __future__ import annotations

from collections.abc import Set
import ctypes
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from binary.binary import Binary


_SOURCE = Path(__file__).with_name("reference_scan.c")
_ReadMemory = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_uint64, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint64),
)


class _Reference(ctypes.Structure):
    _fields_ = [("address", ctypes.c_uint64), ("target", ctypes.c_uint64)]


class _Segment(ctypes.Structure):
    _fields_ = [(field, ctypes.c_uint64) for field in ("start", "file_offset", "file_size", "memory_size")]


class ImageCache:
    """Keep one immutable mapped image for the duration of reference recovery."""

    def __init__(self) -> None:
        self._cached: tuple[Binary, int, tuple[bytes, ctypes.Array] | None] | None = None

    def get(self, binary: Binary) -> tuple[bytes, ctypes.Array] | None:
        if not isinstance(binary, Binary):
            return None
        revision = binary.image_revision()
        cached = self._cached
        if cached is not None and cached[0] is binary and cached[1] == revision:
            return cached[2]
        image = self._mapped_image(binary)
        self._cached = binary, revision, image
        return image

    @staticmethod
    def _mapped_image(binary: Binary) -> tuple[bytes, ctypes.Array] | None:
        segments = sorted(binary.mapped_segments())
        # Overlapping ELF segments can depend on the latest read.
        if not segments or any(left[0] + left[3] > right[0] for left, right in zip(segments, segments[1:])):
            return None
        data = binary.image_bytes()
        limit = 1 << 64
        for start, offset, file_size, size in segments:
            if not (0 <= start < start + size <= limit and 0 <= offset < limit and 0 <= file_size <= size < limit):
                return None
            if file_size and offset + file_size > len(data):
                return None
        return data, (_Segment * len(segments))(*(_Segment(*segment) for segment in segments))


@lru_cache(maxsize=1)
def library() -> ctypes.CDLL | None:
    compiler = shutil.which("cc")
    if compiler is None:
        return None
    try:
        # A process that misses the compaction cache compiles this once.
        # Loading from a private directory also keeps executable code out of
        # the shared cache.
        with TemporaryDirectory(prefix="codezip-riscv-") as directory:
            path = Path(directory) / "references.so"
            subprocess.run(
                [compiler, "-std=c11", "-O3", "-shared", "-fPIC", "-o", path, _SOURCE],
                capture_output=True, check=True, timeout=30,
            )
            native = ctypes.CDLL(str(path))
    except (OSError, subprocess.SubprocessError):
        return None
    native.recr_riscv_references.argtypes = [
        ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint,
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.c_bool, ctypes.c_uint64,
        ctypes.c_char_p, ctypes.POINTER(_Segment), ctypes.c_size_t,
        _ReadMemory, ctypes.POINTER(ctypes.POINTER(_Reference)), ctypes.POINTER(ctypes.c_size_t),
    ]
    native.recr_riscv_references.restype = ctypes.c_int
    native.recr_riscv_free_references.argtypes = [ctypes.POINTER(_Reference)]
    native.recr_riscv_free_references.restype = None
    return native


@lru_cache(maxsize=2)
def _target_table(targets: frozenset[int], mask: int) -> ctypes.Array:
    entries = sorted(target for target in targets if 0 <= target <= mask)
    return (ctypes.c_uint64 * len(entries))(*entries)


def scan(
    binary: Binary, data: bytes, start: int, targets: Set[int], xlen: int, gp: int | None,
    image_cache: ImageCache | None = None,
) -> list[tuple[int, int]] | None:
    mask = (1 << xlen) - 1
    if not 0 <= start <= mask or start + len(data) > mask + 1:
        return None
    if gp is not None and not 0 <= gp <= mask:
        return None
    if not targets:
        return []
    native = library()
    if native is None:
        return None
    # Out-of-range targets cannot match a result from the reference scan.
    table = _target_table(frozenset(targets), mask)
    if not table:
        return []
    mapped = image_cache.get(binary) if image_cache is not None else None
    if mapped is None and image_cache is not None:
        # The Python walk preserves read order for mappings whose reads can
        # change which segment supplies the next value.
        return None
    image, segments = mapped if mapped is not None else (None, None)
    error: BaseException | None = None

    @_ReadMemory
    def read_memory(address: int, width: int, value) -> int:
        nonlocal error
        try:
            data = binary.read(address, width)
            if len(data) != width:
                return 0
            value[0] = int.from_bytes(data, "little")
        except ValueError:
            return 0
        except BaseException as exc:
            error = exc
            return -1
        return 1

    output = ctypes.POINTER(_Reference)()
    count = ctypes.c_size_t()
    complete = native.recr_riscv_references(
        data, len(data), start, xlen, table, len(table), gp is not None, gp or 0,
        image, segments, len(segments) if segments is not None else 0,
        read_memory, ctypes.byref(output), ctypes.byref(count),
    )
    if error is not None:
        raise error
    if not complete:
        # The native scan bounds its scratch space. The reference algorithm
        # handles unusual streams without a limit on a single instruction.
        return None
    try:
        hits = ctypes.cast(output, ctypes.POINTER(_Reference * count.value))
        return [(hit.address, hit.target) for hit in hits.contents] if count.value else []
    finally:
        native.recr_riscv_free_references(output)
