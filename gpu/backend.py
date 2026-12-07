"""Probe, compile, and drive the optional CUDA backend.

The kernel library is compiled from :mod:`gpu.kernels` on first use and cached
in the system temporary directory, keyed by the source text and the compiler
version.  Everything here degrades to :class:`BackendError` when no compiler or
no device is available; callers fall back to the CPU path.
"""

from __future__ import annotations

from array import array
from collections.abc import Collection, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from threading import Lock, Thread
from typing import TYPE_CHECKING

import cache

if TYPE_CHECKING:
    from binary.binary import Binary

SOURCE = Path(__file__).with_name("kernels.cu")
CACHE_ROOT = cache.CACHE_ROOT
BUILD_TIMEOUT = 300

# Status bytes returned per address.
STATUS_UNDECODED = 0
STATUS_STRAIGHT = 1
STATUS_DEFER = 2
STATUS_FLOW = 3

# Flow-target kinds returned per address.
KIND_ABSOLUTE = 0
KIND_UNK_LOCAL = 1
KIND_UNK_NONLOCAL = 2
KIND_NONE = 3


class BackendError(RuntimeError):
    """Raised when the CUDA backend cannot be built or used."""


@dataclass
class _RequiredRun:
    scanned: bool = False


_required_run: ContextVar[_RequiredRun | None] = ContextVar("required_cuda_run", default=None)


@contextmanager
def require_cuda(enabled: bool) -> Iterator[None]:
    """Require a successful CUDA scan before returning from this build."""
    if not enabled:
        yield
        return
    run = _RequiredRun()
    token = _required_run.set(run)
    try:
        yield
        if not run.scanned:
            fail_on_fallback(build_error() or "the build did not run a CUDA scan")
    finally:
        _required_run.reset(token)


def fail_on_fallback(reason: str | Exception) -> None:
    """Report a failed CUDA path if the caller requested CUDA."""
    if _required_run.get() is not None:
        if isinstance(reason, BackendError):
            raise reason
        error = BackendError(f"--cuda requires CUDA. {reason}")
        if isinstance(reason, Exception):
            raise error from reason
        raise error


def _record_scan() -> None:
    run = _required_run.get()
    if run is not None:
        run.scanned = True


def _nvcc_version(nvcc: str) -> str:
    result = subprocess.run(
        [nvcc, "--version"], capture_output=True, text=True, check=False
    )
    return result.stdout or result.stderr


def _native_architecture(nvcc: str) -> str | None:
    """Use the CUDA device's machine code when nvcc supports its architecture."""
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    device = ctypes.c_int()
    major, minor = ctypes.c_int(), ctypes.c_int()
    if (driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), 0)
            or driver.cuDeviceComputeCapability(ctypes.byref(major), ctypes.byref(minor), device)):
        return None
    architecture = f"sm_{major.value}{minor.value}"
    supported = subprocess.run([nvcc, "--list-gpu-code"], capture_output=True, text=True, check=False)
    return architecture if architecture in supported.stdout.split() else None


def build_library() -> Path:
    """Compile the kernel library, reusing a cached build when possible."""
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise BackendError("nvcc was not found on PATH")

    architecture = _native_architecture(nvcc)
    digest = hashlib.sha256()
    digest.update(SOURCE.read_bytes())
    digest.update(_nvcc_version(nvcc).encode())
    if architecture is not None:
        digest.update(architecture.encode())
    output_dir = CACHE_ROOT / digest.hexdigest()[:20]
    output = output_dir / "libcodezip_cuda.so"
    if output.exists():
        return output

    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = output_dir / f".{os.getpid()}.so"
    command = [
        nvcc,
        *([f"--gpu-architecture={architecture}"] if architecture else []),
        "-O3",
        "-std=c++17",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        "-o",
        str(temporary),
        str(SOURCE),
        "-lcudart",
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=BUILD_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise BackendError(f"cannot run nvcc: {exc}") from exc
    if result.returncode != 0:
        temporary.unlink(missing_ok=True)
        detail = result.stderr.strip() or result.stdout.strip() or "nvcc produced no diagnostics"
        raise BackendError(f"{nvcc} failed to compile {SOURCE} (exit status {result.returncode}). {detail}")
    os.replace(temporary, output)
    return output


def _pointer(ctype, values) -> ctypes.Array:
    """Return a ctypes array that shares ``values``' buffer."""
    address, length = values.buffer_info()
    return ctypes.cast(address, ctypes.POINTER(ctype))


class Library:
    """The compiled kernel library with typed entry points."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lib = ctypes.CDLL(str(path))
        lib = self.lib

        lib.codezip_probe.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.codezip_probe.restype = ctypes.c_int
        lib.codezip_error.argtypes = [ctypes.c_int]
        lib.codezip_error.restype = ctypes.c_char_p

        lib.codezip_open.argtypes = [
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.codezip_open.restype = ctypes.c_int
        lib.codezip_close.argtypes = [ctypes.c_void_p]
        lib.codezip_close.restype = None

        lib.codezip_check_addresses.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.codezip_check_addresses.restype = ctypes.c_int

        lib.codezip_decode_range.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.codezip_decode_range.restype = ctypes.c_int

        lib.codezip_set_reference_targets.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
        ]
        lib.codezip_set_reference_targets.restype = ctypes.c_int

        lib.codezip_scan_references.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.codezip_scan_references.restype = ctypes.c_int
        lib.codezip_decode_thumb.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.codezip_decode_thumb.restype = ctypes.c_int
        lib.codezip_decode_a64.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.codezip_decode_a64.restype = ctypes.c_int

        lib.codezip_open_outline_matcher.argtypes = [
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.codezip_open_outline_matcher.restype = ctypes.c_int
        lib.codezip_close_outline_matcher.argtypes = [ctypes.c_void_p]
        lib.codezip_close_outline_matcher.restype = None
        lib.codezip_outline_intersections.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.codezip_outline_intersections.restype = ctypes.c_int

        lib.codezip_riscv_states.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int,
            ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.codezip_riscv_states.restype = ctypes.c_int

        lib.codezip_outline_conflicts.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.codezip_outline_conflicts.restype = ctypes.c_int

        lib.codezip_outline_stack_slots.argtypes = [
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.codezip_outline_stack_slots.restype = ctypes.c_int

        lib.codezip_riscv_link_liveness.argtypes = [
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int, ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.codezip_riscv_link_liveness.restype = ctypes.c_int

    def device_name(self) -> str | None:
        buffer = ctypes.create_string_buffer(256)
        count = self.lib.codezip_probe(buffer, len(buffer))
        if count <= 0:
            return None
        return buffer.value.decode("utf-8", "replace")

    def error(self, code: int) -> str:
        message = self.lib.codezip_error(code)
        return message.decode("utf-8", "replace") if message else str(code)


_library: Library | None = None
_library_error: str | None = None
_library_build: Future[Path] | None = None
_library_lock = Lock()


def prepare() -> None:
    """Start compiling the CUDA kernels while the pipeline does CPU work."""
    global _library_build
    with _library_lock:
        if _library_build is not None or _library is not None or _library_error is not None:
            return
        pending: Future[Path] = Future()
        _library_build = pending

        def build() -> None:
            try:
                pending.set_result(build_library())
            except Exception as exc:
                pending.set_exception(exc)

        Thread(target=build, name="codezip-cuda-build", daemon=True).start()


def library() -> Library:
    """Return the compiled library, building it on first use."""
    global _library, _library_error
    with _library_lock:
        if _library is not None:
            return _library
        if _library_error is not None:
            raise BackendError(_library_error)
        try:
            path = build_library() if _library_build is None else _library_build.result()
            try:
                candidate = Library(path)
            except (OSError, AttributeError) as exc:
                raise BackendError(f"cannot load the CUDA kernel library {path}. {exc}") from exc
            if candidate.device_name() is None:
                raise BackendError("no CUDA device is available")
        except BackendError as exc:
            _library_error = str(exc)
            raise
        except OSError as exc:
            _library_error = f"cannot prepare the CUDA kernel library. {exc}"
            raise BackendError(_library_error) from exc
        _library = candidate
        return candidate


def build_pending() -> bool:
    """Return whether the background CUDA build is still in progress."""
    return _library_build is not None and not _library_build.done()


def build_error() -> str | None:
    """Return why the backend is unavailable, or ``None`` if it is usable."""
    try:
        library()
    except BackendError as exc:
        return str(exc)
    return None


class OutlineMatcher:
    """Keep signatures and bounded scratch buffers on one CUDA device."""

    def __init__(self, rows: array, row_count: int, max_anchors: int) -> None:
        self._handle = ctypes.c_void_p()
        self._library = library()
        try:
            self._hits = (ctypes.c_uint64 * (max_anchors * row_count * 2))()
        except MemoryError as exc:
            raise BackendError("cannot allocate CUDA outline results on the host") from exc
        code = self._library.lib.codezip_open_outline_matcher(
            _pointer(ctypes.c_uint32, rows), len(rows), row_count, max_anchors, ctypes.byref(self._handle),
        )
        if code != 0:
            raise BackendError(f"CUDA outline table upload failed. {self._library.error(code)}")

    def close(self) -> None:
        if self._handle:
            self._library.lib.codezip_close_outline_matcher(self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        self.close()

    def intersections(self, anchors: array, call_length: int) -> Iterator[tuple[int, int, int]]:
        """Yield one batch of hits. Consume the batch before reusing its buffer."""
        if not anchors:
            return
        written = ctypes.c_int()
        code = self._library.lib.codezip_outline_intersections(
            self._handle, _pointer(ctypes.c_uint32, anchors), len(anchors), call_length,
            self._hits, ctypes.byref(written),
        )
        if code != 0:
            raise BackendError(f"CUDA outline matching failed. {self._library.error(code)}")
        for index in range(0, written.value * 2, 2):
            pair = self._hits[index]
            yield pair >> 32, pair & 0xffffffff, self._hits[index + 1]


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
    """Return masks of preceding instructions that each position cannot cross."""
    if not rows:
        return ()
    driver = library()
    count = len(rows) // 4
    out = (ctypes.c_uint64 * count)()
    code = driver.lib.codezip_outline_conflicts(_pointer(ctypes.c_uint64, rows), count, out)
    if code != 0:
        raise BackendError(f"CUDA outline dependency check failed. {driver.error(code)}")
    return tuple(out)


def outline_stack_slots(
    rows: array, orders: array, sites: array, *, pointer_size: int = 8,
) -> tuple[bool | None, ...]:
    """Return dead-slot verdicts, with None for walks deferred to the CPU."""
    if not sites:
        return ()
    driver = library()
    count = len(sites) // 8
    out = (ctypes.c_uint8 * count)()
    code = driver.lib.codezip_outline_stack_slots(
        _pointer(ctypes.c_int32, rows), len(rows),
        _pointer(ctypes.c_int32, orders), len(orders),
        _pointer(ctypes.c_int32, sites), count, pointer_size, out,
    )
    if code != 0:
        raise BackendError(f"CUDA outline stack check failed. {driver.error(code)}")
    return tuple(None if value == 2 else value == 1 for value in out)


def riscv_link_liveness(rows: array, offsets: array) -> bytes:
    """Solve batched RISC-V block graphs, returning 2 for deferred exits."""
    count = offsets[-1]
    if not count:
        return b""
    driver = library()
    out = (ctypes.c_uint8 * count)()
    code = driver.lib.codezip_riscv_link_liveness(
        _pointer(ctypes.c_int32, rows), count, _pointer(ctypes.c_int32, offsets), len(offsets) - 1, out,
    )
    if code != 0:
        raise BackendError(f"CUDA RISC-V link liveness failed. {driver.error(code)}")
    return bytes(out)


@dataclass(frozen=True)
class Segment:
    virtual_address: int
    file_offset: int
    file_size: int
    memory_size: int


class Device:
    """Decode tables and a binary image resident on one CUDA device."""

    @classmethod
    def from_nonoverlapping_image(cls, binary: Binary) -> Device:
        """Upload a table-free image whose scalar and CUDA mapping rules agree."""
        segments = sorted((Segment(*row) for row in binary.mapped_segments()),
                          key=lambda segment: segment.virtual_address)
        if any(left.virtual_address + left.memory_size > right.virtual_address
               for left, right in zip(segments, segments[1:])):
            raise BackendError("overlapping image mappings cannot be scanned with CUDA")
        return cls(None, binary.image_bytes(), segments)

    def __init__(
        self,
        tables: array | None,
        image: bytes,
        segments: list[Segment],
    ) -> None:
        self._scan_lock = Lock()
        self._reference_targets: frozenset[int] | None = None
        self._handle = ctypes.c_void_p()
        if not segments:
            raise BackendError("an image needs at least one mapped segment")
        if any(segment.virtual_address + segment.memory_size >= 1 << 63 for segment in segments):
            raise BackendError("CUDA image addresses must fit in signed 64 bits")
        self._library = library()
        self._tables = tables
        self._image = image
        self._segments = segments

        table_array = _pointer(ctypes.c_uint32, tables) if tables is not None else None
        image_array = ctypes.cast(
            ctypes.c_char_p(image), ctypes.POINTER(ctypes.c_uint8)
        )
        segment_array = (ctypes.c_int64 * (4 * len(segments)))()
        for index, segment in enumerate(segments):
            base = index * 4
            segment_array[base] = segment.virtual_address
            segment_array[base + 1] = segment.file_offset
            segment_array[base + 2] = segment.file_size
            segment_array[base + 3] = segment.memory_size

        code = self._library.lib.codezip_open(
            table_array,
            len(tables) if tables is not None else 0,
            image_array,
            len(image),
            segment_array,
            len(segments),
            ctypes.byref(self._handle),
        )
        if code != 0:
            raise BackendError(f"CUDA image upload failed for {len(image)} bytes in {len(segments)} mapped segments. {self._library.error(code)}")

    def close(self) -> None:
        with self._scan_lock:
            if self._handle:
                self._library.lib.codezip_close(self._handle)
                self._handle = ctypes.c_void_p()
            self._reference_targets = None

    def __del__(self) -> None:
        self.close()

    def check_addresses(self, start: int, count: int) -> bytes:
        """Return the contiguous mapped byte count after each address."""
        if count <= 0:
            return b""
        buffer = (ctypes.c_uint8 * count)()
        code = self._library.lib.codezip_check_addresses(
            self._handle, start, count, buffer
        )
        if code != 0:
            raise BackendError(f"CUDA address check failed for {count} addresses from {start:#x}. {self._library.error(code)}")
        return bytes(buffer)

    def decode_range(
        self,
        start: int,
        count: int,
        avail: bytes,
        root: int,
        context: int,
        *,
        pointer_size: int = 8,
    ):
        """Decode every address in one batch.

        Returns ``(status, types, lengths, targets, kinds)``.  ``targets`` holds
        two flow targets per address and ``kinds`` two kind bytes; unused slots
        are :data:`KIND_NONE`.
        """
        if count <= 0:
            return b"", b"", b"", (), b""
        availability = (ctypes.c_uint8 * count).from_buffer_copy(avail)
        status = (ctypes.c_uint8 * count)()
        types = (ctypes.c_uint8 * count)()
        length = (ctypes.c_uint16 * count)()
        targets = (ctypes.c_int64 * (count * 2))()
        kinds = (ctypes.c_uint8 * (count * 2))()
        code = self._library.lib.codezip_decode_range(
            self._handle,
            start,
            count,
            availability,
            root,
            context & 0xFFFFFFFF,
            (context >> 32) & 0xFFFFFFFF,
            pointer_size,
            status,
            types,
            length,
            targets,
            kinds,
        )
        if code != 0:
            raise BackendError(f"CUDA instruction decode failed for {count} addresses from {start:#x}. {self._library.error(code)}")
        _record_scan()
        return bytes(status), bytes(types), bytes(length), targets, bytes(kinds)

    def scan_pointers(
        self, start: int, count: int, entries: Collection[int], *, pointer_size: int = 8,
    ) -> list[tuple[int, int]]:
        """Return ``(address, target)`` for pointer readings of known entries."""
        return self._scan_references(start, count, entries, pointer_size, flow_isa=0)

    def riscv_states(
        self, start: int, size: int, root: int, context: int, recipes: int, xlen: int,
    ) -> bytes:
        """Return one packed scalar-state result per aligned parcel in a span."""
        count = size // 2
        if count <= 0:
            return b""
        effects = (ctypes.c_uint32 * count)()
        with self._scan_lock:
            code = self._library.lib.codezip_riscv_states(
                self._handle, start, size, root, context, recipes, xlen, effects,
            )
        if code != 0:
            raise BackendError(f"CUDA RISC-V state decode failed for {size} bytes from {start:#x}. {self._library.error(code)}")
        _record_scan()
        return bytes(effects)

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

    def decode_thumb(self, start: int, parcels: int) -> bytes:
        """Return a (word, width and kind, target) record per aligned Thumb parcel."""
        result = (ctypes.c_uint32 * (parcels * 3))()
        with self._scan_lock:
            code = self._library.lib.codezip_decode_thumb(self._handle, start, parcels, result)
        if code != 0:
            raise BackendError(f"CUDA Thumb decode failed from {start:#x}. {self._library.error(code)}")
        _record_scan()
        return bytes(result)

    def scan_a64_flow_candidates(
        self, start: int, count: int, entries: Collection[int],
    ) -> list[tuple[int, int]]:
        """Return aligned A64 words that could reference an entry."""
        return self._scan_references(start, count, entries, 8, flow_isa=3)

    def decode_a64(self, start: int, count: int) -> bytes:
        """Return a (word, kind, target) record per aligned A64 instruction."""
        result = (ctypes.c_uint64 * (2 * count))()
        with self._scan_lock:
            code = self._library.lib.codezip_decode_a64(self._handle, start, count, result)
        if code != 0:
            raise BackendError(f"CUDA AArch64 decode failed from {start:#x}. {self._library.error(code)}")
        _record_scan()
        return bytes(result)

    def _scan_references(
        self, start: int, count: int, entries: Collection[int], pointer_size: int, *,
        flow_isa: int,
    ) -> list[tuple[int, int]]:
        if count <= 0 or not entries:
            return []
        immutable = entries if type(entries) is frozenset else None
        hits = ctypes.POINTER(ctypes.c_uint64)()
        written = ctypes.c_int(0)
        with self._scan_lock:
            if immutable is None or immutable is not self._reference_targets:
                values = array("Q", sorted({entry for entry in entries if 0 <= entry < 1 << 64}))
                if not values:
                    return []
                code = self._library.lib.codezip_set_reference_targets(
                    self._handle, _pointer(ctypes.c_uint64, values), len(values),
                )
                if code != 0:
                    raise BackendError(f"CUDA reference target upload failed. {self._library.error(code)}")
                self._reference_targets = immutable
            code = self._library.lib.codezip_scan_references(
                self._handle, start, count, pointer_size, flow_isa, ctypes.byref(hits), ctypes.byref(written),
            )
            if code != 0:
                scan = ("pointer", "RISC-V flow", "Thumb flow", "AArch64 flow")[flow_isa]
                raise BackendError(f"CUDA {scan} scan failed for {count} addresses from {start:#x}. {self._library.error(code)}")
            _record_scan()
            return [(hits[index * 2], hits[index * 2 + 1]) for index in range(written.value)]
