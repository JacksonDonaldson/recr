"""Select an accelerator per build and share batch and fallback rules."""

from __future__ import annotations

from array import array
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING

from gpu import backend as cuda
from gpu.backend import BackendError, Segment

if TYPE_CHECKING:
    from binary.binary import Binary


@dataclass
class _Run:
    name: str = "cuda"
    required: bool = False
    scanned: bool = False


_run = ContextVar("gpu_run", default=_Run())
_NAMES = {"cuda": "CUDA", "vulkan": "Vulkan"}


def backend_name() -> str:
    return _run.get().name


def scan_required() -> bool:
    """Return whether the current build still needs its first device scan."""
    run = _run.get()
    return run.required and not run.scanned


def _driver():
    if backend_name() == "vulkan":
        from gpu import vulkan
        return vulkan
    return cuda


@contextmanager
def use_backend(name: str, *, required: bool = False) -> Iterator[None]:
    """Scope backend selection to this build, including library callers and tests."""
    if name not in _NAMES:
        raise ValueError(f"unknown GPU backend {name!r}")
    token = _run.set(_Run(name, required))
    try:
        yield
    finally:
        _run.reset(token)


@contextmanager
def require_backend(name: str | None, *, scan: bool = True) -> Iterator[None]:
    """Check a fresh compaction's own scans, or just probe for a saved result."""
    if name is None:
        yield
        return
    with use_backend(name, required=True):
        if not scan:
            available()
        yield
        if scan and not _run.get().scanned:
            fail_on_fallback(build_error() or f"the build did not run a {_NAMES[name]} scan")


def require_cuda(enabled: bool):
    return require_backend("cuda" if enabled else None)


def fail_on_fallback(reason: str | Exception) -> None:
    """A required backend must never silently resume on the scalar path."""
    run = _run.get()
    if run.required:
        if isinstance(reason, BackendError):
            raise reason
        error = BackendError(f"--{run.name} requires {_NAMES[run.name]}. {reason}")
        if isinstance(reason, Exception):
            raise error from reason
        raise error


def prepare() -> None:
    if backend_name() == "cuda":
        cuda.prepare()


def build_pending() -> bool:
    return backend_name() == "cuda" and cuda.build_pending()


def library():
    return _driver().library()


def build_error() -> str | None:
    try:
        library()
    except BackendError as exc:
        return str(exc)
    return None


def available() -> bool:
    error = build_error()
    if error is None:
        return True
    fail_on_fallback(error)
    return False


def device_name() -> str | None:
    try:
        return library().device_name()
    except BackendError:
        return None


class Device:
    """Hold one binary revision and its reference targets on the selected device."""

    @classmethod
    def from_nonoverlapping_image(cls, binary: Binary, tables: array | None = None) -> Device:
        """Upload only images whose scalar and device mapping rules agree."""
        segments = sorted((Segment(*row) for row in binary.mapped_segments()),
                          key=lambda segment: segment.virtual_address)
        if any(left.virtual_address + left.memory_size > right.virtual_address
               for left, right in zip(segments, segments[1:])):
            raise BackendError("overlapping image mappings cannot be scanned on the device")
        return cls(tables, binary.image_bytes(), segments)

    def __init__(self, tables: array | None, image: bytes, segments: list[Segment]) -> None:
        if not segments:
            raise BackendError("an image needs at least one mapped segment")
        if any(segment.virtual_address + segment.memory_size >= 1 << 63 for segment in segments):
            raise BackendError("device image addresses must fit in signed 64 bits")
        self._lock = Lock()
        self._reference_targets: frozenset[int] | None = None
        self._backend = backend_name()
        self._image = _driver().Device(tables, image, segments)

    def _record_scan(self) -> None:
        run = _run.get()
        if run.required and self._backend == run.name:
            run.scanned = True

    def close(self) -> None:
        with self._lock:
            self._image.close()
            self._reference_targets = None

    def check_addresses(self, start: int, count: int) -> bytes:
        with self._lock:
            return self._image.check_addresses(start, count)

    def decode_range(
        self, start: int, count: int, avail: bytes, root: int, context: int, *, pointer_size: int = 8,
    ):
        with self._lock:
            result = self._image.decode_range(start, count, avail, root, context, pointer_size=pointer_size)
        if count > 0:
            self._record_scan()
        return result

    def riscv_states(self, start: int, size: int, root: int, context: int, recipes: int, xlen: int) -> bytes:
        if size < 2:
            return b""
        if start & 1:
            raise BackendError("RISC-V state decode requires an even start address")
        with self._lock:
            result = self._image.riscv_states(start, size, root, context, recipes, xlen)
        self._record_scan()
        return result

    def decode_riscv(self, start: int, parcels: int, pointer_size: int) -> bytes:
        if parcels <= 0:
            return b""
        if self._backend != "vulkan":
            raise BackendError("RISC-V range decode requires Vulkan")
        with self._lock:
            result = self._image.decode_riscv(start, parcels, pointer_size)
        self._record_scan()
        return result

    def decode_thumb(self, start: int, parcels: int) -> bytes:
        if parcels <= 0:
            return b""
        with self._lock:
            result = self._image.decode_thumb(start, parcels)
        self._record_scan()
        return result

    def decode_a32(self, start: int, count: int) -> bytes:
        if count <= 0:
            return b""
        with self._lock:
            result = self._image.decode_a32(start, count)
        self._record_scan()
        return result

    def decode_a64(self, start: int, count: int) -> bytes:
        if count <= 0:
            return b""
        with self._lock:
            result = self._image.decode_a64(start, count)
        self._record_scan()
        return result

    def decode_mips(self, start: int, count: int, *, big_endian: bool) -> bytes:
        if count <= 0:
            return b""
        if self._backend != "vulkan":
            raise BackendError("MIPS decode requires Vulkan")
        with self._lock:
            result = self._image.decode_mips(start, count, big_endian=big_endian)
        self._record_scan()
        return result

    def decode_ppc(self, start: int, count: int, *, big_endian: bool) -> bytes:
        if count <= 0:
            return b""
        if self._backend != "vulkan":
            raise BackendError("PowerPC decode requires Vulkan")
        with self._lock:
            result = self._image.decode_ppc(start, count, big_endian=big_endian)
        self._record_scan()
        return result

    def scan_pointers(
        self, start: int, count: int, entries: Collection[int], *, pointer_size: int = 8, big_endian: bool = False,
    ) -> list[tuple[int, int]]:
        """Return ``(address, target)`` for pointer readings of known entries."""
        return self._scan_references(start, count, entries, pointer_size, flow_isa=0, big_endian=big_endian)

    def scan_riscv_flow_candidates(
        self, start: int, count: int, entries: Collection[int], pointer_size: int,
    ) -> list[tuple[int, int]]:
        """Return ``(address, word)`` for parcels that could reference an entry."""
        return self._scan_references(start, count, entries, pointer_size, flow_isa=1)

    def scan_thumb_flow_candidates(
        self, start: int, count: int, entries: Collection[int],
    ) -> list[tuple[int, int]]:
        """Return Thumb parcel addresses and words that could reference an entry."""
        return self._scan_references(start, count, entries, 4, flow_isa=2)

    def scan_a64_flow_candidates(
        self, start: int, count: int, entries: Collection[int],
    ) -> list[tuple[int, int]]:
        """Return aligned A64 words that could reference an entry."""
        return self._scan_references(start, count, entries, 8, flow_isa=3)

    def scan_a32_flow_candidates(
        self, start: int, count: int, entries: Collection[int],
    ) -> list[tuple[int, int]]:
        """Return aligned A32 words that could reference an entry."""
        if self._backend != "vulkan":
            raise BackendError("A32 candidate scans require Vulkan")
        return self._scan_references(start, count, entries, 4, flow_isa=6)

    def scan_mips_flow_candidates(
        self, start: int, count: int, entries: Collection[int], pointer_size: int, *, big_endian: bool,
    ) -> list[tuple[int, int]]:
        """Return aligned MIPS words that could reference an entry."""
        if self._backend != "vulkan":
            raise BackendError("MIPS scans require Vulkan")
        return self._scan_references(start, count, entries, pointer_size, flow_isa=5, big_endian=big_endian)

    def scan_ppc_flow_candidates(
        self, start: int, count: int, entries: Collection[int], pointer_size: int, *, big_endian: bool,
    ) -> list[tuple[int, int]]:
        """Return aligned PowerPC words that could reference an entry."""
        return self._scan_references(start, count, entries, pointer_size, flow_isa=4, big_endian=big_endian)

    def _scan_references(
        self, start: int, count: int, entries: Collection[int], pointer_size: int, *,
        flow_isa: int, big_endian: bool = False,
    ) -> list[tuple[int, int]]:
        alignment = (1, 2, 2, 4, 4, 4, 4)[flow_isa]
        if count <= -start % alignment or not entries:
            return []
        if pointer_size not in (4, 8):
            raise BackendError("reference scans require a 4-byte or 8-byte pointer")
        immutable = entries if type(entries) is frozenset else None
        with self._lock:
            if immutable is None or immutable is not self._reference_targets:
                values = array("Q", sorted({entry for entry in entries if 0 <= entry < 1 << 64}))
                if not values:
                    return []
                self._image.set_reference_targets(values)
                self._reference_targets = immutable
            hits = self._image.scan_references(start, count, pointer_size, flow_isa, big_endian=big_endian)
        self._record_scan()
        return hits


class OutlineMatcher:
    def __init__(self, rows: array, row_count: int, max_anchors: int) -> None:
        self._handle = _driver().OutlineMatcher(rows, row_count, max_anchors)

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def intersections(self, anchors: array, call_length: int) -> Iterator[tuple[int, int, int]]:
        if self._handle is None:
            raise BackendError("outline matcher is closed")
        return self._handle.intersections(anchors, call_length)


def outline_intersections(
    rows: array, row_count: int, anchors: array, call_length: int,
) -> Iterator[tuple[int, int, int]]:
    """Run a standalone intersection batch."""
    if anchors:
        matcher = OutlineMatcher(rows, row_count, len(anchors))
        try:
            yield from matcher.intersections(anchors, call_length)
        finally:
            matcher.close()


def outline_conflicts(rows: array) -> tuple[int, ...]:
    return _driver().outline_conflicts(rows)


def outline_stack_slots(
    rows: array, orders: array, sites: array, *, pointer_size: int = 8,
) -> tuple[bool | None, ...]:
    return _driver().outline_stack_slots(rows, orders, sites, pointer_size=pointer_size)


def riscv_link_liveness(rows: array, offsets: array) -> bytes:
    return _driver().riscv_link_liveness(rows, offsets)
