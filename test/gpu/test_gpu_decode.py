"""The GPU scans and outliner must agree with the CPU implementations.

Compare decoded results and complete build artifacts on each backend.
"""

from __future__ import annotations

from array import array
from itertools import chain
from pathlib import Path
from random import Random
import shlex
from struct import pack_into
import subprocess
from threading import Event

from elftools.elf.elffile import ELFFile
import pytest

import cache
import gpu
import recr
from binary.binary import Binary
from binary.pe import PE
from binary.raw import RawBinary, Region
from ir import Address, AddressKind, BasicBlock, Function, Instruction, InstructionType, StateSpace, StateSpaceKind
from isa import create_isa
from isa.isa import ISA
from isa.x86_64 import X86_64ISA
from optimizers import outliner
from test.aarch64_toolchain import build as build_a64, section as section_a64
from test.binary.test_pe import OPTIONAL, pe_bytes, write_image
from test.isa.test_aarch64 import STATE_CASES as A64_STATE_CASES
from test.isa.test_cortex_m3 import assemble as assemble_thumb
from test.isa.test_x86_evex import EVEX, SAE
from test.optimizers.test_aarch64_outliner import BODY as A64_OUTLINE_BODY
from test.optimizers.test_cortex_m3_outliner import BODY as THUMB_OUTLINE_BODY
from test.optimizers.test_riscv_outliner import fixture_builder
from test.test_codezip import check_x86_64_live_callee
from test.test_recr import FIXTURES, check_load_overlap, input_image
from test.test_recr_raw import HOOK, Firmware, firmware
from uplifter import Uplifter


class _ImageBinary:
    """In-memory binary with one file-backed segment."""

    def __init__(self, data: bytes, base: int = 0) -> None:
        self.data = data
        self.base = base
        self._revision = 0

    def read(self, address: int, length: int) -> bytes:
        offset = address - self.base
        if offset < 0 or offset + length > len(self.data):
            raise ValueError(f"virtual address {address:#x} is not mapped")
        return self.data[offset : offset + length]

    def mapped_ranges(self) -> list[tuple[int, int]]:
        return [(self.base, len(self.data))]

    def mapped_segments(self) -> list[tuple[int, int, int, int]]:
        return [(self.base, 0, len(self.data), len(self.data))]

    def image_bytes(self) -> bytes:
        return self.data

    def image_revision(self) -> int:
        return self._revision


def _compare_builds(
    args: list[str], backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    *, check_native_riscv: bool = False,
) -> Path:
    # Neither run may reuse the other's saved raw compaction. The reference
    # build must also stay scalar on machines that have CUDA installed.
    monkeypatch.setattr(cache, "PERSISTENT", False)

    def build(name: str, options: list[str]) -> tuple[Path, ...]:
        paths = tuple(tmp_path / f"{name}.{part}" for part in ("bin", "yaml", "patch", "diff"))
        output, receipt, patch, diff = paths
        assert recr.main([
            *args, *options, "-o", str(output), "-r", str(receipt),
            "--patchstream", str(patch), "--yolopatchstream", str(diff),
        ]) == 0
        return paths

    with monkeypatch.context() as scalar:
        scalar.setattr(gpu, "available", lambda: False)
        if check_native_riscv:
            # RISC-V's address propagation pass has separate C and Python
            # implementations. Force both even on this small raw fixture.
            from isa.riscv import native_references, references

            scan = native_references.scan
            native_batches = []

            def record(*args):
                result = scan(*args)
                if result is not None:
                    native_batches.append(result)
                return result

            scalar.setattr(native_references, "scan", record)
            scalar.setattr(references, "_NATIVE_MIN_BYTES", 0)
            native = build("native", [])
            assert native_batches
            scalar.setattr(references, "_NATIVE_MIN_BYTES", 1 << 63)
        expected = build("cpu", [])
        if check_native_riscv:
            for cpu, compiled in zip(expected, native, strict=True):
                assert cpu.read_bytes() == compiled.read_bytes(), compiled.name
    actual = build(backend, [f"--{backend}"])
    for cpu, accelerated in zip(expected, actual, strict=True):
        assert cpu.read_bytes() == accelerated.read_bytes(), accelerated.name
    return actual[0]


def test_recr_runs_fresh_compaction_with_required_gpu(
    gpu_backend: str, input_image: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    binary, export = input_image
    args = [str(binary), str(export), str(FIXTURES / "sample.re.c")]
    output = _compare_builds(args, gpu_backend, tmp_path, monkeypatch)
    assert b"min_int just got called" in subprocess.check_output([output])


def test_x86_gpu_requires_unambiguous_elf_mappings(
    gpu_backend: str, input_image: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    check_load_overlap(input_image, tmp_path, capsys, backend=gpu_backend)


def test_raw_build_matches_cpu(
    gpu_backend: str, firmware: Firmware, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = [str(firmware.manifest), str(HOOK), "--cc", shlex.join(firmware.compiler)]
    output = _compare_builds(
        args, gpu_backend, tmp_path, monkeypatch, check_native_riscv=firmware.isa == "riscv64",
    )
    assert firmware.run(output, tmp_path / "hooked") == 24


def _decode_range(isa: X86_64ISA, binary, start: int, end: int):
    with gpu.require_backend(gpu.backend_name()):
        return list(isa.decode_range(binary, start, end))


def test_high_virtual_address_uses_cpu_pointer_scan(gpu_backend: str) -> None:
    base = 0xffff800000000000
    target = base + 8
    binary = _ImageBinary(target.to_bytes(8, "little") + b"\xc3", base)
    isa = X86_64ISA()
    assert list(isa.iter_pointer_references(binary, base, base + 9, {target})) == [(base, target)]


def test_signed_immediate_pointer_scan(gpu_backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # A full pointer can duplicate a signed reading. The final word stands alone.
    image = _ImageBinary(bytes.fromhex("ffffff7f 00000080 0a000081 ffffffff 00000080"))
    isa = X86_64ISA()
    targets = {0xFFFFFFFF7FFFFFFF, 0xFFFFFFFF80000000, 0xFFFFFFFF8100000A, 0xFFFFFFFFFFFFFFFF}
    expected = [
        (4, 0xFFFFFFFF80000000), (8, 0xFFFFFFFF8100000A),
        (12, 0xFFFFFFFFFFFFFFFF), (16, 0xFFFFFFFF80000000),
    ]
    with gpu.require_backend(gpu_backend):
        assert list(isa.iter_pointer_references(image, 0, 20, targets)) == expected
        assert not list(isa.iter_pointer_references(image, 4, 5, {(1 << 64) + 0x80000000}))
        assert list(isa.iter_pointer_references(image, 4, 5, targets | {0x80000000})) == [
            (4, 0x80000000), (4, 0xFFFFFFFF80000000),
        ]
        assert not list(create_isa("x86").iter_pointer_references(image, 0, 20, targets))

    def fail(*args, **kwargs):
        raise gpu.BackendError("simulated pointer scan failure")

    monkeypatch.setattr(gpu.Device, "scan_pointers", fail)
    assert list(isa.iter_pointer_references(image, 0, 20, targets)) == expected


def test_pe_rva_pointer_scan(
    gpu_backend: str, tmp_path: Path, pe_bytes: bytearray, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The first slot repeats a runtime function's exclusive end. The full
    # pointer in the next slot also encodes its own RVA in the low word.
    base = 1 << 32
    pack_into("<Q", pe_bytes, OPTIONAL + 24, base)
    pack_into("<IQII", pe_bytes, 0x5ec, 0x1016, base + 0x1060, 0x1050, 0x1051)
    image = PE(write_image(tmp_path, pe_bytes))
    isa = X86_64ISA()
    start, end = base + 0x2040, base + 0x2200
    targets = {base + rva for rva in (0x1016, 0x1050, 0x1051, 0x1060)}
    expected = [
        (base + 0x21ec, base + 0x1016), (base + 0x21f0, base + 0x1060),
        (base + 0x21f8, base + 0x1050), (base + 0x21fc, base + 0x1051),
    ]
    with gpu.require_backend(gpu_backend):
        assert list(isa.iter_pointer_references(image, start, end, targets)) == expected
        assert list(isa.iter_pointer_references(image, end - 4, end, targets | {0x1051})) == [
            (end - 4, 0x1051), (end - 4, base + 0x1051),
        ]

    def fail(*args, **kwargs):
        raise gpu.BackendError("simulated pointer scan failure")

    monkeypatch.setattr(gpu.Device, "scan_pointers", fail)
    assert list(isa.iter_pointer_references(image, start, end, targets)) == expected


@pytest.mark.parametrize("mode", ["x86_64", "riscv64", "cortex_m3", "aarch64"])
def test_device_cache_tracks_backend(mode: str, gpu_backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from gpu import backend as cuda, vulkan

    image = _ImageBinary(b"\0" * 8)
    isa = create_isa(mode)
    device = isa.device(image)
    assert device is not None
    other, driver = ("cuda", cuda) if gpu_backend == "vulkan" else ("vulkan", vulkan)
    # Switching backends on the same binary must invalidate the cached
    # device. Only the selected driver needs to be present.
    monkeypatch.setattr(driver, "library", object)
    monkeypatch.setattr(driver, "Device", lambda *args: object())
    with gpu.use_backend(other):
        replacement = isa.device(image)
        assert replacement is not None and replacement is not device
        with pytest.raises(gpu.BackendError, match="did not run"):
            with gpu.require_backend(other):
                assert device.scan_pointers(0, 1, {0}) == [(0, 0)]
    assert gpu.backend_name() == gpu_backend
    with gpu.require_backend(gpu_backend):
        assert isa.device(image).scan_pointers(0, 1, {0}) == [(0, 0)]


# Every Intel form is at most 8 bytes; the stride leaves a full window for each
# case so no case's decode can depend on the bytes of the case before it.
_INTEL_CASE_STRIDE = 16


def _intel_corpus_image(
    intel_cases: dict[str, dict[str, str]]
) -> tuple[bytes, dict[int, str]]:
    """Lay every corpus instruction out in one image, keyed by offset."""
    blob = bytearray()
    starts: dict[int, str] = {}
    for form, case in intel_cases.items():
        data = bytes.fromhex(case["old"])
        starts[len(blob)] = form
        blob.extend(data.ljust(_INTEL_CASE_STRIDE, b"\0"))
    return bytes(blob), starts


def _cpu_flow(isa: X86_64ISA, binary, address: int):
    try:
        return isa.decode_flows(binary, address)
    except ValueError:
        return None


def _compare_cpu(
    isa: X86_64ISA, binary, ranges: list[tuple[int, int]]
) -> int:
    checked = 0
    for start, size in ranges:
        flows = _decode_range(isa, binary, start, start + size)
        assert len(flows) == size
        for offset, flow in enumerate(flows):
            address = start + offset
            try:
                expected = isa.decode_flows(binary, address)
            except ValueError:
                expected = None
            assert flow == expected, f"mismatch at {address:#x}"
            checked += 1
    return checked


def test_decode_range_matches_cpu_on_sample(
    x86_64_isa: X86_64ISA, sample_elf: Path, gpu_backend: str
) -> None:
    binary = Binary(sample_elf)

    checked = _compare_cpu(
        x86_64_isa, binary, sorted(binary.mapped_ranges())
    )

    with sample_elf.open("rb") as stream:
        expected = sum(segment["p_memsz"] for segment in ELFFile(stream).iter_segments(type="PT_LOAD"))
    assert checked == expected > 0


def test_decode_range_matches_cpu_on_opcode_corpus(
    x86_64_isa: X86_64ISA, opcodes_binary: Path, gpu_backend: str
) -> None:
    data = opcodes_binary.read_bytes()
    binary = _ImageBinary(data, base=0x1000)

    checked = _compare_cpu(x86_64_isa, binary, [(0x1000, len(data))])

    assert checked == len(data) > 0


@pytest.mark.parametrize("pie", [False, True], ids=["fixed", "pie"])
@pytest.mark.parametrize("indirect", [False, True], ids=["direct", "lea"])
def test_x86_64_live_callee(tmp_path: Path, pie: bool, indirect: bool, gpu_backend: str) -> None:
    with gpu.require_backend(gpu_backend):
        check_x86_64_live_callee(tmp_path, pie, indirect, export_caller=True)


@pytest.mark.parametrize("mode", ["x86", "x86_64"])
def test_evex_immediate_on_device(mode: str, gpu_backend: str) -> None:
    isa = create_isa(mode)
    instructions = [bytes.fromhex(raw) for raw in (*EVEX.values(), *SAE.values())]
    # A SIB, disp32 and imm8 follow the opcode. End with a missing immediate.
    instructions.append(bytes.fromhex("62f3ed09278c8834120000c3"))
    data = b"".join(instructions) + instructions[0][:-1]
    image = _ImageBinary(data)
    device = isa.device(image)
    assert device is not None
    with gpu.require_backend(gpu_backend):
        status, _, lengths, _, _ = device.decode_range(
            0, len(data), device.check_addresses(0, len(data)), isa.tables().root,
            isa._sleigher.context, pointer_size=isa.pointer_size,
        )
    start = 0
    for instruction in instructions:
        assert status[start] == gpu.STATUS_STRAIGHT
        assert int.from_bytes(lengths[2 * start:2 * start + 2], "little") == len(instruction)
        start += len(instruction)
    assert status[start] == gpu.STATUS_UNDECODED


def test_decode_range_matches_cpu_at_every_intel_corpus_byte(
    x86_64_isa: X86_64ISA,
    intel_cases: dict[str, dict[str, str]],
    gpu_backend: str,
) -> None:
    data, starts = _intel_corpus_image(intel_cases)
    assert len(starts) == len(intel_cases)
    binary = _ImageBinary(data)
    assert x86_64_isa.device(binary) is not None

    flows = _decode_range(x86_64_isa, binary, 0, len(data))
    assert len(flows) == len(data)

    mismatches = []
    for address in range(len(data)):
        expected = _cpu_flow(x86_64_isa, binary, address)
        if flows[address] != expected:
            mismatches.append(
                (
                    address,
                    starts.get(address, "<mid-instruction>"),
                    expected,
                    flows[address],
                )
            )
            if len(mismatches) == 5:
                break

    assert not mismatches, mismatches


def test_decode_range_reports_undecodable_bytes(
    x86_64_isa: X86_64ISA, sample_elf: Path, gpu_backend: str
) -> None:
    binary = Binary(sample_elf)
    start = sorted(binary.mapped_ranges())[0][0]

    # 0x400001 is inside the ELF header and does not decode.
    flows = _decode_range(x86_64_isa, binary, start + 1, start + 2)

    assert flows == [None]


def test_check_addresses_never_exceeds_the_cpu_instruction_window(
    x86_64_isa: X86_64ISA, gpu_backend: str
) -> None:
    """The kernel must see exactly the bytes the CPU decoder can read."""
    data = b"\x90" * 64
    binary = _ImageBinary(data)
    device = x86_64_isa.device(binary)
    assert device is not None

    avail = device.check_addresses(0, len(data) + 1)

    expected = bytes(
        min(X86_64ISA._MAX_INSTRUCTION_LENGTH, len(data) - address)
        for address in range(len(data) + 1)
    )
    assert avail == expected


@pytest.mark.parametrize("code", ["c7f8faffffff", "66c7f8fbff"])
def test_xbegin_abort_edge_on_device(gpu_backend: str, code: str) -> None:
    data = bytes.fromhex(code)
    image = _ImageBinary(data, base=0x12340000)
    isa = X86_64ISA()
    with gpu.require_backend(gpu_backend):
        flow, = isa.decode_control_flow_range(image, image.base, image.base + 1)
    assert flow.type is InstructionType.BRANCH
    assert flow.flows_to == (Address.absolute(image.base), Address.absolute(image.base + len(data)))


def test_control_flow_range_matches_decode_range(
    x86_64_isa: X86_64ISA, sample_elf: Path, gpu_backend: str
) -> None:
    binary = Binary(sample_elf)
    start, size = sorted(binary.mapped_ranges())[0]

    decoded = {
        flow.address: flow
        for flow in _decode_range(x86_64_isa, binary, start, start + size)
        if flow is not None
    }
    control = list(
        x86_64_isa.decode_control_flow_range(binary, start, start + size)
    )

    assert control
    for flow in control:
        assert flow == decoded[flow.address]
        assert flow.type not in (
            InstructionType.ARITHMETIC,
            InstructionType.NOP,
        )
    expected = {
        address
        for address, flow in decoded.items()
        if flow.type
        not in (InstructionType.ARITHMETIC, InstructionType.NOP)
    }
    assert {flow.address for flow in control} == expected


def test_pointer_scan_matches_per_address_reads(
    x86_64_isa: X86_64ISA, sample_elf: Path, gpu_backend: str
) -> None:
    binary = Binary(sample_elf)
    targets = {0x401150, 0x401156, 0x40182B}

    for start, size in sorted(binary.mapped_ranges()):
        found = list(
            x86_64_isa.iter_pointer_references(
                binary, start, start + size, targets
            )
        )
        expected = []
        for address in range(start, start + size):
            for pointer in x86_64_isa.try_interpret_as_pointer(
                binary, address
            ):
                if (
                    pointer.kind is AddressKind.ABSOLUTE
                    and pointer.value in targets
                ):
                    expected.append((address, pointer.value))
        assert sorted(found) == sorted(expected)


def test_device_is_rebuilt_after_patching(
    x86_64_isa: X86_64ISA, sample_elf: Path, gpu_backend: str
) -> None:
    binary = Binary(sample_elf)
    start = sorted(binary.mapped_ranges())[0][0]
    address = start + 0x100

    original = _decode_range(x86_64_isa, binary, address, address + 1)[0]
    assert original is not None

    binary.write(address, b"\xcc")  # int3, one byte
    patched = _decode_range(x86_64_isa, binary, address, address + 1)[0]

    assert patched is not None
    assert patched.length == 1
    assert patched.address == address


def test_cpu_fallback_matches_gpu(
    x86_64_isa: X86_64ISA,
    sample_elf: Path,
    gpu_backend: str,
    monkeypatch,
) -> None:
    binary = Binary(sample_elf)
    ranges = sorted(binary.mapped_ranges())

    accelerated = [
        list(x86_64_isa.decode_range(binary, start, start + size))
        for start, size in ranges
    ]

    monkeypatch.setattr(gpu, "available", lambda: False)
    fallback = [
        list(x86_64_isa.decode_range(binary, start, start + size))
        for start, size in ranges
    ]

    assert accelerated == fallback


def test_pointer_scan_falls_back_without_gpu(
    x86_64_isa: X86_64ISA,
    sample_elf: Path,
    gpu_backend: str,
    monkeypatch,
) -> None:
    binary = Binary(sample_elf)
    start, size = sorted(binary.mapped_ranges())[0]
    targets = {0x401150, 0x401156}

    accelerated = list(
        x86_64_isa.iter_pointer_references(
            binary, start, start + size, targets
        )
    )
    monkeypatch.setattr(gpu, "available", lambda: False)
    fallback = list(
        x86_64_isa.iter_pointer_references(
            binary, start, start + size, targets
        )
    )

    assert accelerated == fallback


@pytest.mark.parametrize("xlen", [32, 64])
def test_riscv_control_flow_candidates_match_scalar(xlen: int, gpu_backend: str) -> None:
    isa = create_isa(f"riscv{xlen}")
    data = b"".join(parcel.to_bytes(2, "little") for parcel in range(1 << 16))
    # Use an odd image base but put every parcel on an even address.
    binary = _ImageBinary(b"\0" + data, 0x1001)
    end = binary.base + len(data)
    targets = {0, (1 << xlen) - 4, *range(binary.base + 1, end, 46)}
    device = isa.device(binary)
    assert device is not None
    for start, stop in ((binary.base, end + 1), (binary.base + 2, binary.base + 9)):
        expected = [
            hit for flow in ISA.decode_range(isa, binary, start, stop)
            if flow and flow.type not in (InstructionType.ARITHMETIC, InstructionType.NOP)
            for hit in flow.references(targets)
        ]
        with gpu.require_backend(gpu_backend):
            assert expected == list(isa.iter_control_flow_references(binary, start, stop, targets))
        assert isa.device(binary) is device


@pytest.mark.parametrize("xlen", [32, 64])
def test_riscv_gpu_reads_across_scan_end_and_validates_candidates(xlen: int, gpu_backend: str) -> None:
    isa = create_isa(f"riscv{xlen}")
    # A taken branch, a JALR with rs1=zero, a reserved branch, and a truncated JAL.
    binary = _ImageBinary(bytes.fromhex("63040000 6700d0ff 63240000 ef00"), 0x1000)
    far = (1 << xlen) - 4
    targets = {0x1008, 0x1010, far}
    device = isa.device(binary)
    assert device is not None
    assert (0x1008, 0x2463) in device.scan_riscv_flow_candidates(0x1000, 14, sorted(targets), xlen // 8)
    assert list(isa.iter_control_flow_references(binary, 0x1000, 0x1006, targets)) == [
        (0x1000, 0x1008), (0x1004, far),
    ]
    assert list(isa.iter_control_flow_references(binary, 0x1008, 0x100e, targets)) == []
    assert isa.device(binary) is device

    # Test the unfiltered batch too. A parcel announcing a longer instruction
    # must never emit a four-byte fallthrough candidate.
    data = bytes.fromhex("13000000 1f000000 0000")
    device = isa.device(_ImageBinary(data, 0x2000))
    assert device is not None
    assert device.scan_riscv_flow_candidates(0x2000, 1, {0x2004}, xlen // 8) == [(0x2000, 0x13)]
    assert device.scan_riscv_flow_candidates(0x2004, 1, {0x2008}, xlen // 8) == []


def test_rv32_gpu_control_flow_wraps_at_xlen(gpu_backend: str) -> None:
    isa = create_isa("riscv32")
    binary = _ImageBinary(bytes.fromhex("ef008000 13000000"), 0xfffffffc)
    device = isa.device(binary)
    assert device is not None
    assert list(isa.iter_control_flow_references(binary, 0xfffffffc, 0x100000004, {0, 4})) == [
        (0xfffffffc, 4), (0xfffffffc, 0),
    ]
    assert isa.device(binary) is device


def test_thumb_gpu_flow_matches_scalar_corpus(tmp_path: Path, gpu_backend: str, monkeypatch) -> None:
    payload = assemble_thumb(tmp_path, """
        cbz r0,.+130
        cbnz r7,.+68
        beq.w .+1048578
        blt.w .-1048572
        b.w .+16777218
        bl .-16777212
        bl .+4
        bx lr
        adr r2,.+12
        .inst.w 0xf2412d34
    """)
    parcels = b"".join(value.to_bytes(2, "little") for value in range(1 << 16))
    image = _ImageBinary(b"\xff" + parcels + payload + b"\x00\xf0", 0x08001001)
    ranges = [(image.base, image.base + len(image.data)),
              (image.base + len(parcels) + 1, image.base + len(image.data) - 3)]
    isa = create_isa("cortex_m3")
    monkeypatch.setattr(isa, "_VULKAN_MIN_BYTES", 0)
    assert isa.device(image) is not None
    launches = []
    decode = gpu.Device.decode_thumb
    scan = gpu.Device.scan_thumb_flow_candidates

    def decode_on_device(self, start, count):
        launches.append("decode")
        return decode(self, start, count)

    def scan_on_device(self, start, count, targets):
        launches.append("references")
        return scan(self, start, count, targets)

    monkeypatch.setattr(gpu.Device, "decode_thumb", decode_on_device)
    monkeypatch.setattr(gpu.Device, "scan_thumb_flow_candidates", scan_on_device)
    for start, end in ranges:
        expected = list(ISA.decode_range(isa, image, start, end))
        assert list(isa.decode_range(image, start, end)) == expected
        expected_control = [flow for flow in expected if flow is not None and flow.type not in (
            InstructionType.ARITHMETIC, InstructionType.NOP,
        )]
        assert list(isa.decode_control_flow_range(image, start, end)) == expected_control
        targets = frozenset(
            target.value for flow in expected_control for target in flow.flows_to
            if target.kind is AddressKind.ABSOLUTE
        )
        with monkeypatch.context() as cpu:
            cpu.setattr(gpu, "available", lambda: False)
            wanted = list(isa.iter_control_flow_references(image, start, end, targets))
        assert list(isa.iter_control_flow_references(image, start, end, targets)) == wanted
    assert launches == ["decode", "decode", "references"] * len(ranges)


def test_thumb_gpu_crosses_mappings_and_resumes_on_failure(
    tmp_path: Path, gpu_backend: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from isa.cortex_m3.encoding import jump

    base = 0x08001000
    target = base + 0x40
    path = tmp_path / "thumb.bin"
    path.write_bytes(jump(base + 2, target) + (target | 1).to_bytes(4, "little") + b"\x00\xf0")
    image = RawBinary(path, [
        Region(base + 2, 0, 3, 5), Region(base + 5, 3, 5, 5), Region(base + 12, 8, 2, 5),
    ])
    isa = create_isa("cortex_m3")
    monkeypatch.setattr(isa, "_RANGE_CHUNK", 5)
    monkeypatch.setattr(isa, "_VULKAN_MIN_BYTES", 0)
    device = isa.device(image)
    assert device is not None
    assert device.scan_thumb_flow_candidates(base + 2, 1, {target})
    assert list(isa.iter_control_flow_references(image, base + 2, base + 14, {target})) == [(base + 2, target)]
    assert list(isa.iter_pointer_references(image, base + 2, base + 14, {target})) == [(base + 6, target)]
    assert not list(isa.iter_pointer_references(image, base + 2, base + 14, {target | 1}))
    expected = list(ISA.decode_range(isa, image, base + 1, base + 14))
    assert list(isa.decode_range(image, base + 1, base + 14)) == expected

    decode = device.decode_thumb
    launches = []

    def fail_second(start, parcels):
        launches.append(start)
        if len(launches) == 2:
            raise gpu.BackendError("simulated Thumb GPU decode failure")
        return decode(start, parcels)

    monkeypatch.setattr(device, "decode_thumb", fail_second)
    assert list(isa.decode_range(image, base + 1, base + 14)) == expected
    assert len(launches) == 2
    assert isa.device(image) is None
    assert list(isa.iter_pointer_references(image, base + 2, base + 14, {target})) == [(base + 6, target)]


@pytest.mark.parametrize("name", ["cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33", "armv7a_thumb", "armv7a"])
def test_arm_gpu_outline_matcher(tmp_path: Path, gpu_backend: str, monkeypatch, name: str) -> None:
    if name == "armv7a":
        body = "\n".join(f"add r0,r0,#{i}" for i in range(10))
        code = assemble_thumb(tmp_path, f".arm\npush {{r4,lr}}\n{body}\npop {{r4,pc}}", "cortex-a9")
    else:
        code = assemble_thumb(tmp_path, f"push {{r4,lr}}\n{THUMB_OUTLINE_BODY}\npop {{r4,pc}}")
    image = _ImageBinary(code * 3, 0x08001000)
    uplifter = Uplifter(name, image)
    isa = uplifter.isa
    for index in range(3):
        offset = index * len(code)
        uplifter.uplift_function(Function(f"site_{index}", offset, image.base + offset, len(code)))
    index = outliner._build_instruction_index(list(uplifter.function_map.values()), isa)
    with monkeypatch.context() as cpu:
        cpu.setattr(gpu, "available", lambda: False)
        expected = list(outliner._find_indexed_matches(index, isa))
    assert expected
    scan = gpu.OutlineMatcher.intersections
    launches = []

    def record(self, anchors, call_length):
        launches.append(call_length)
        return scan(self, anchors, call_length)

    monkeypatch.setattr(outliner, "_GPU_MIN_SIGNATURES", 1)
    monkeypatch.setattr(gpu.OutlineMatcher, "intersections", record)
    assert list(outliner._find_indexed_matches(index, isa)) == expected
    assert launches and set(launches) == {4}


def test_a64_gpu_range_decoding_and_direct_references(tmp_path: Path, gpu_backend: str, monkeypatch) -> None:
    branches = """
        b .+4
        bl .+4
        b.eq .-8
        cbnz x0,.+8
        tbz w1,#16,.-16
        adr x2,.+7
        adrp x2,0
        ldr x5,.+32
        blr x4
        br x3
        ret
        .word 0
        .word 0xffffffff
    """
    corpus = "\n".join(case[0] for case in A64_STATE_CASES)
    data = section_a64(build_a64(tmp_path, branches + corpus, "gpu-a64"))
    rng = Random(64)
    data += b"".join(rng.getrandbits(32).to_bytes(4, "little") for _ in range(4096))
    image = _ImageBinary(b"\0" + data + b"\x00\x00\x00", 3)
    start, end = image.base, image.base + len(image.data)
    isa = create_isa("aarch64")
    assert isa.device(image) is not None
    launches = []
    decode = gpu.Device.decode_a64
    scan = gpu.Device.scan_a64_flow_candidates

    def decode_on_device(self, start, count):
        launches.append("decode")
        return decode(self, start, count)

    def scan_on_device(self, start, count, targets):
        launches.append("references")
        return scan(self, start, count, targets)

    monkeypatch.setattr(gpu.Device, "decode_a64", decode_on_device)
    monkeypatch.setattr(gpu.Device, "scan_a64_flow_candidates", scan_on_device)
    expected = list(ISA.decode_range(isa, image, start, end))
    assert list(isa.decode_range(image, start, end)) == expected
    flows = [flow for flow in expected if flow is not None and flow.type not in (
        InstructionType.ARITHMETIC, InstructionType.NOP,
    )]
    assert list(isa.decode_control_flow_range(image, start, end)) == flows
    targets = frozenset(target.value for flow in flows for target in flow.flows_to if target.kind is AddressKind.ABSOLUTE)
    with monkeypatch.context() as cpu:
        cpu.setattr(gpu, "available", lambda: False)
        references = list(isa.iter_control_flow_references(image, start, end, targets))
    assert (8, 12) in references  # BL to its own continuation.
    assert list(isa.iter_control_flow_references(image, start, end, targets)) == references
    assert launches == ["decode", "decode", "references"]


def test_a64_gpu_split_mappings_pointers_and_failed_decode(
    tmp_path: Path, gpu_backend: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = 0x400000
    target = 0x123456789ABCDEF0
    path = tmp_path / "a64-image"
    path.write_bytes(bytes.fromhex("08000014") + target.to_bytes(8, "little") + b"\x1f\x20\x03")
    image = RawBinary(path, [
        Region(base, 0, 2, 5), Region(base + 2, 2, 5, 5),
        Region(base + 7, 7, 5, 5), Region(base + 16, 12, 3, 5),
    ])
    isa = create_isa("aarch64")
    monkeypatch.setattr(isa, "_RANGE_CHUNK", 5)
    device = isa.device(image)
    assert device is not None
    assert list(isa.iter_control_flow_references(image, base, base + 1, {base + 32})) == [(base, base + 32)]
    targets = {target, target & 0xFFFFFFFF}
    pointers = [
        (base + 4, target & 0xFFFFFFFF), (base + 4, target),
    ]
    assert list(isa.iter_pointer_references(image, base, base + 19, targets)) == pointers
    with monkeypatch.context() as cpu:
        cpu.setattr(gpu, "available", lambda: False)
        assert list(isa.iter_pointer_references(image, base, base + 19, targets)) == pointers
    expected = list(ISA.decode_range(isa, image, base, base + 19))
    assert list(isa.decode_range(image, base, base + 19)) == expected

    decode = device.decode_a64
    launches = []

    def fail_second(start, count):
        launches.append(start)
        if len(launches) == 2:
            raise gpu.BackendError("simulated AArch64 GPU decode failure")
        return decode(start, count)

    monkeypatch.setattr(device, "decode_a64", fail_second)
    assert list(isa.decode_range(image, base, base + 19)) == expected
    assert len(launches) == 2
    assert isa.device(image) is None
    image.write(base + 4, b"\0")
    assert list(isa.iter_pointer_references(image, base, base + 19, targets)) == []
    assert isa.device(image) not in (None, device)


def test_a64_gpu_outline_matcher(tmp_path: Path, gpu_backend: str, monkeypatch) -> None:
    code = section_a64(build_a64(tmp_path, f"{A64_OUTLINE_BODY}\nret", "gpu-outline"))
    image = _ImageBinary(code * 3, 0x00400000)
    uplifter = Uplifter("aarch64", image)
    for index in range(3):
        offset = index * len(code)
        uplifter.uplift_function(Function(f"site_{index}", offset, image.base + offset, len(code)))
    isa = uplifter.isa
    index = outliner._build_instruction_index(list(uplifter.function_map.values()), isa)
    with monkeypatch.context() as cpu:
        cpu.setattr(gpu, "available", lambda: False)
        expected = list(outliner._find_indexed_matches(index, isa))
    assert expected
    scan = gpu.OutlineMatcher.intersections
    launches = []

    def launch(self, anchors, call_length):
        launches.append(call_length)
        return scan(self, anchors, call_length)

    monkeypatch.setattr(outliner, "_GPU_MIN_SIGNATURES", 1)
    monkeypatch.setattr(gpu.OutlineMatcher, "intersections", launch)
    assert list(outliner._find_indexed_matches(index, isa)) == expected
    assert launches and set(launches) == {4}


@pytest.mark.parametrize("xlen", [32, 64])
def test_riscv_gpu_pointer_widths_and_image_revision(xlen: int, gpu_backend: str) -> None:
    isa = create_isa(f"riscv{xlen}")
    wide = 0xfedcba9800002000
    binary = _ImageBinary(b"\x7f" + wide.to_bytes(8, "little") + b"\x00\x20\x00\x00", 0x1000)
    targets = {0x2000, wide}
    device = isa.device(binary)
    assert device is not None
    first = [(0x1001, 0x2000)]
    if xlen == 64:
        first.append((0x1001, wide))

    assert list(isa.iter_pointer_references(binary, 0x1000, 0x1002, targets)) == first
    assert list(isa.iter_pointer_references(binary, 0x1009, 0x100d, targets)) == [(0x1009, 0x2000)]
    assert isa.device(binary) is device

    binary.data = bytes(9) + binary.data[9:]
    binary._revision += 1
    assert list(isa.iter_pointer_references(binary, 0x1000, 0x1002, targets)) == []
    assert isa.device(binary) not in (None, device)


def test_riscv_gpu_crosses_adjacent_mappings_and_resumes_after_failure(
    tmp_path: Path, gpu_backend: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    isa = create_isa("riscv64")
    path = tmp_path / "image"
    path.write_bytes(bytes.fromhex("63040000 63040000 6304"))
    binary = RawBinary(path, [
        Region(0x1000, 0, 1, 5), Region(0x1001, 1, 7, 5), Region(0x100a, 8, 2, 5),
    ])
    device = isa.device(binary)
    assert device is not None
    monkeypatch.setattr(isa, "_RANGE_CHUNK", 4)
    assert list(isa.iter_control_flow_references(binary, 0x1000, 0x100c, {0x1008, 0x100c})) == [
        (0x1000, 0x1008), (0x1004, 0x100c), (0x1004, 0x1008),
    ]
    assert isa.device(binary) is device
    scan = device.scan_pointers

    def fail_second_batch(start, *args, **kwargs):
        if start == 0x1004:
            raise gpu.BackendError("simulated GPU launch failure")
        return scan(start, *args, **kwargs)

    monkeypatch.setattr(device, "scan_pointers", fail_second_batch)
    assert list(isa.iter_pointer_references(binary, 0x1000, 0x100c, {0x463})) == [
        (0x1000, 0x463), (0x1004, 0x463),
    ]
    assert isa.device(binary) is None


@pytest.mark.parametrize("build_fails", [False, True])
def test_cuda_preparation_starts_early_and_is_reused(
    monkeypatch: pytest.MonkeyPatch, build_fails: bool,
) -> None:
    backend = gpu.backend
    started = Event()
    complete = Event()
    attempts = []

    def build() -> Path:
        attempts.append(1)
        started.set()
        assert complete.wait(5)
        if build_fails:
            raise gpu.BackendError("simulated nvcc failure")
        return Path("compiled.so")

    class Driver:
        def __init__(self, path: Path) -> None:
            self.path = path

        def device_name(self) -> str:
            return "test CUDA device"

    monkeypatch.setattr(backend, "_library", None)
    monkeypatch.setattr(backend, "_library_error", None)
    monkeypatch.setattr(backend, "_library_build", None)
    monkeypatch.setattr(backend, "build_library", build)
    monkeypatch.setattr(backend, "Library", Driver)
    backend.prepare()
    try:
        assert started.wait(5)
        backend.prepare()
        assert not backend._library_build.done()
    finally:
        complete.set()
    if build_fails:
        assert backend.build_error() == "simulated nvcc failure"
        assert not gpu.available()
    else:
        assert backend.library().path == Path("compiled.so")
        assert backend.library().device_name() == "test CUDA device"
    assert attempts == [1]


def test_gpu_reuses_only_immutable_reference_targets(
    gpu_backend: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    base, first, second = 0x1000, 0x1337, 0x1777
    data = first.to_bytes(8, "little") + second.to_bytes(8, "little")
    device = gpu.Device(None, data, [gpu.Segment(base, 0, len(data), len(data))])
    upload = device._image.set_reference_targets
    uploads = []

    def record(entries):
        uploads.append(tuple(entries))
        return upload(entries)

    monkeypatch.setattr(device._image, "set_reference_targets", record)
    targets = frozenset((first, second))
    assert device.scan_pointers(base, 1, targets) == [(base, first)]
    assert device.scan_pointers(base + 8, 1, targets) == [(base + 8, second)]

    mutable = [first]
    assert device.scan_pointers(base, 1, mutable) == [(base, first)]
    mutable[:] = [second]
    assert device.scan_pointers(base, 1, mutable) == []
    assert device.scan_pointers(base + 8, 1, targets) == [(base + 8, second)]
    assert uploads == [(first, second), (first,), (second,), (first, second)]
    device.close()


@pytest.mark.parametrize("overlapping", [False, True])
def test_gpu_pointer_scan_preserves_segment_boundaries(gpu_backend: str, overlapping: bool) -> None:
    base = 0x1000
    data = bytes(range(1, 21))
    if overlapping:
        segments = [gpu.Segment(base + 2, 0, 2, 2), gpu.Segment(base, 4, 8, 8)]
        mapped = bytes.fromhex("0506 0102 090a 0b0c")
    else:
        segments = [gpu.Segment(base + offset, offset, 2, 2) for offset in range(0, len(data), 2)]
        mapped = data
    expected = {
        (base + offset, int.from_bytes(mapped[offset:offset + width], "little"))
        for width in (4, 8) for offset in range(len(mapped) - width + 1)
    }
    device = gpu.Device(None, data, segments)
    try:
        hits = device.scan_pointers(base, len(mapped), {target for _, target in expected})
        assert set(hits) == expected
    finally:
        device.close()



@pytest.mark.parametrize("mode", ["x86", "x86_64"])
@pytest.mark.parametrize("fail_second_batch", [False, True])
def test_gpu_outline_matches_preserve_cpu_order_and_groups(
    mode: str, gpu_backend: str, monkeypatch: pytest.MonkeyPatch,
    fail_second_batch: bool,
) -> None:
    # Duplicate signatures in different instruction orders, an anchor at the
    # 64-bit mask limit, and a wider signature that remains a candidate.
    isa = create_isa(mode)
    sequences = [
        (0, 1, 2), (2, 1, 0), (0, 1, 3), (0, 1, 4), (0,),
        tuple(range(64)), tuple(range(65)), (62, 63, 65), (65, 63, 62),
    ]
    functions = []
    for number, sequence in enumerate(sequences):
        code = b"".join(b"\xb8" + value.to_bytes(4, "little") for value in sequence)
        start = 0x1000 + number * 0x200
        image = _ImageBinary(code + b"\xc3", start)
        function = Function(f"f{number}", -1, start, len(image.data))
        instructions = [
            isa.disassemble(image, address)
            for address in range(start, start + len(code) + 1, 5)
        ]
        function.basic_blocks.append(BasicBlock(Address.absolute(start), function, instructions))
        functions.append(function)
    index = outliner._build_instruction_index(functions, isa)
    expected = [
        match for block in index.blocks
        for match in outliner.find_basic_block_matches(block, index, isa)
    ]
    assert any(match.encodings == {b"\xb8\x3e\0\0\0", b"\xb8\x3f\0\0\0"} for match in expected)

    monkeypatch.setattr(outliner, "_GPU_MIN_SIGNATURES", 1)
    monkeypatch.setattr(outliner, "_GPU_MAX_PAIRS_PER_BATCH", len(index.signatures) * 3)
    launches = []
    scan = gpu.OutlineMatcher.intersections
    opened = []
    initialize = gpu.OutlineMatcher.__init__

    def open_matcher(self, rows, row_count, max_anchors):
        initialize(self, rows, row_count, max_anchors)
        opened.append(self)

    def record(self, anchors, call_length):
        launches.append(tuple(anchors))
        if fail_second_batch and len(launches) == 2:
            raise gpu.BackendError("simulated GPU launch failure")
        return scan(self, anchors, call_length)

    monkeypatch.setattr(gpu.OutlineMatcher, "__init__", open_matcher)
    monkeypatch.setattr(gpu.OutlineMatcher, "intersections", record)
    def describe(matches):
        return [(tuple(block.containing_function.name for block in match.blocks),
                 tuple(inst.original_data.hex() for inst in match.common_instructions),
                 match.estimated_savings) for match in matches]

    actual = list(outliner._find_indexed_matches(index, isa))
    assert describe(actual) == describe(expected)
    assert len(launches) == (2 if fail_second_batch else 3)
    assert len(opened) == 1
    assert not opened[0]._handle


@pytest.mark.parametrize("xlen", [32, 64])
def test_riscv_gpu_scalar_instructions_match_cpu(xlen: int, gpu_backend: str) -> None:
    isa = create_isa(f"riscv{xlen}")
    cpu = create_isa(f"riscv{xlen}")
    random = Random(1984)
    words = (
        (random.getrandbits(32) & ~0x7f) | opcode
        for opcode in (0x03, 0x13, 0x17, 0x1b, 0x23, 0x33, 0x37, 0x3b, 0x63, 0x67)
        for _ in range(2048)
    )
    compressed = b"".join(word.to_bytes(2, "little") for word in range(1 << 16) if word & 3 != 3)
    jumps = ((random.getrandbits(32) & ~0xfff) | (link << 7) | 0x6f
             for link in (0, 1, 5) for _ in range(1024))
    jalr = (0x67 | (link << 7) | (base << 15) | (displacement << 20)
            for link in (1, 5) for base in range(32) for displacement in (0, 1, 0x7ff, 0x800))
    standard = b"".join(word.to_bytes(4, "little") for word in chain(words, jumps, jalr, (0x8067, 0x28067)))
    image = _ImageBinary(compressed + standard + b"\x13\0", 0x1000)
    isa.prepare_disassembly(image, [Function("code", 0, image.base, len(image.data))])
    base = image.base
    # Exercise the normal entry point, and require device results so an
    # accidental fall back to the scalar decoder cannot pass this test.
    isa.disassemble(image, base + 2)
    assert len(isa._state_batches) == 1
    batch, = isa._state_batches
    counts = [0, 0]
    branches = [0, 0]
    calls = [0, 0]
    indirect = [0, 0]
    returns = set()
    for address in range(base, base + len(image.data), 2):
        actual = batch.instruction(address, isa.address_mask, isa._state_spaces)
        if actual is not None:
            oracle = cpu.disassemble(image, address)
            assert actual == oracle, (actual.original_data.hex(), address)
            counts[actual.length == 4] += 1
            if actual.type is InstructionType.BRANCH:
                branches[actual.length == 4] += 1
            elif actual.type is InstructionType.CALL:
                calls[actual.length == 4] += 1
            elif actual.type is InstructionType.CALL_INDIRECT:
                indirect[actual.length == 4] += 1
            elif actual.type is InstructionType.RET:
                returns.add(actual.original_data)
    assert counts[0] > 10_000 and counts[1] > 4_000
    assert min(branches) > 1000
    assert calls[1] >= 2048
    assert indirect[0] >= 31 and indirect[1] >= 256
    if xlen == 32:
        assert calls[0] >= 2048
    assert set(map(bytes.fromhex, ("8280", "8282", "67800000", "67800200"))) <= returns
    with pytest.raises(ValueError):
        isa.disassemble(image, base + len(image.data) - 2)

    image.data = b"\x13\0\0\0" + image.data[4:]
    image._revision += 1
    assert isa.disassemble(image, base).type is InstructionType.NOP


def test_riscv_state_batch_waits_for_build_and_falls_back_on_failure(
    gpu_backend: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    isa = create_isa("riscv64")
    image = _ImageBinary(bytes.fromhex("13851500"), 0x1000)
    expected = isa.disassemble(image, image.base)
    attempts = []

    def fail(*args):
        attempts.append(1)
        raise gpu.BackendError("simulated GPU state batch failure")

    monkeypatch.setattr(isa, "_GPU_STATE_MIN_BYTES", 1)
    monkeypatch.setattr(gpu, "build_pending", lambda: True)
    monkeypatch.setattr(gpu.Device, "riscv_states", fail)
    isa.prepare_disassembly(image, [Function("code", 0, image.base, len(image.data))])
    assert isa.disassemble(image, image.base) == expected
    assert attempts == []

    monkeypatch.setattr(gpu, "build_pending", lambda: False)
    assert isa.disassemble(image, image.base) == expected
    assert isa.disassemble(image, image.base) == expected
    assert attempts == [1]


def test_gpu_outline_conflicts_match_cpu(gpu_backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    isa = X86_64ISA()
    states = [StateSpace(StateSpaceKind.REGISTER, name, 8) for name in ("rax", "rbx", "rcx", "rdx")]
    random = Random(1591)
    items = []
    for offset in range(64):
        instruction_type = InstructionType.BRANCH if offset in (3, 27) else InstructionType.ARITHMETIC
        items.append(Instruction(
            b"\x90", instruction_type, 1, offset,
            modifies=random.sample(states, offset % 2),
            depends_on=random.sample(states, offset % 3),
        ))
    items[3].modifies.extend(StateSpace(StateSpaceKind.REGISTER, f"clobber{i}", 8) for i in range(65))
    # Store a dword, load a byte and a dword to different registers, then store a byte.
    image = _ImageBinary(bytes.fromhex("c7002a000000 0fb610 8b18 c6002b"), 60)
    items[60:] = [isa.disassemble(image, pc) for pc in (60, 66, 69, 71)]
    block = BasicBlock(Address.absolute(0), instructions=items)
    index = outliner._InstructionIndex(blocks=[block], positions={id(block): 0})
    match = outliner.BasicBlockMatch((block,), (), frozenset(), 0, 0)
    monkeypatch.setattr(outliner, "_GPU_MIN_WINDOW_INSTRUCTIONS", 1)
    conflicts = outliner._prepare_window_conflicts([match] * 64, isa, index)[0]
    assert len(conflicts) == 64
    assert [mask >> 60 for mask in conflicts[60:]] == [0, 0b001, 0b001, 0b111]
    accepted = rejected = 0
    for first in range(len(items) - 1):
        for last in range(first + 1, len(items)):
            indices = [first, last]
            selected = [items[index] for index in indices]
            cpu = outliner._reorder_window(items, indices, selected, isa)
            assert outliner._reorder_window(items, indices, selected, isa, conflicts=conflicts) == cpu
            accepted += cpu is not None and last > first + 1
            rejected += cpu is None
    assert accepted and rejected

    def fail(rows):
        raise gpu.BackendError("simulated dependency batch failure")

    monkeypatch.setattr(gpu, "outline_conflicts", fail)
    assert outliner._prepare_window_conflicts([match] * 64, isa, index) == {}


def test_gpu_outline_stack_slots_match_cpu(
    gpu_backend: str, red_zone_object: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from test.optimizers.test_outliner import _load_red_zone_functions
    from uplifter import Uplifter

    isa = X86_64ISA()
    _, functions = _load_red_zone_functions(isa, red_zone_object)
    sites = [(function.basic_blocks[0], function.basic_blocks[0].instructions, 1, 5)
             for function in functions.values()]

    prefix = bytes.fromhex("48894424f0 90 4889da 31c9")
    for suffix, expected in (
        ("75f3 c3", True),                  # Back edge to the reordered call.
        ("7501 c3 488b4424f8 c3", False),   # One successor reads the slot.
        ("7501 c3 ebfe", True),             # Same stack state on a successor loop.
        ("894424f8 488b4424f8 c3", False),  # Partial write leaves the slot live.
        ("4883ec08 58 c3", False),          # POP reads the slot after SUB.
        ("50 58 c3", True),                 # PUSH overwrites the entire slot.
        ("eb00 488926 488b16 488b42f8 c3", False),  # Spill RSP in a successor.
        ("e800100000 eb00 488926 c3", True),  # A call kills the slot before the spill.
        ("488d4424f8 c3", False),           # LEA lets the stack address escape.
        ("48894424f8 488b4424f8 c3", True),  # Covering write kills the slot.
        ("90" * 257 + "c3", True),          # Instruction budget forces CPU fallback.
    ):
        data = prefix + bytes.fromhex(suffix)
        function = Function("stack_slot", -1, 0x1000, len(data))
        uplifter = Uplifter("x86_64", _ImageBinary(data, 0x1000))
        uplifter.isa = isa
        uplifter.uplift_function(function)
        block = function.basic_blocks[0]
        items = block.instructions
        reordered = [items[0], items[1], items[3], items[2], *items[4:]]
        site = (block, reordered, 1, 2)
        assert isa.can_outline_region(function, *site) is expected
        sites.append(site)

    expected = [isa.can_outline_region(site[0].containing_function, *site)
                for site in sites]
    actual_verdicts = []
    gpu_check = gpu.outline_stack_slots

    def record(rows, orders, requests, *, pointer_size):
        verdicts = gpu_check(rows, orders, requests, pointer_size=pointer_size)
        actual_verdicts.extend(verdicts)
        return verdicts

    monkeypatch.setattr(gpu, "outline_stack_slots", record)
    check = isa.outline_region_checker()
    assert check(sites) == expected
    assert set(actual_verdicts) == {True, False, None}

    def fail(*args, **kwargs):
        raise gpu.BackendError("simulated stack-slot batch failure")

    monkeypatch.setattr(gpu, "outline_stack_slots", fail)
    assert check(sites) == expected


def test_riscv_gpu_outline_link_liveness(
    gpu_backend: str, fixture_builder, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from isa.riscv.liveness import live_block_exits, solve_link_graph, summarize_link_graph

    names = tuple(f"subject_{i}" for i in range(8))
    functions_source = "\n".join(
        f"""
        {name}:
            add a0,a0,a1
            beq a1,zero,1f
            addi {"t0" if i % 2 == 0 else "a2"},zero,42
            j 2f
        1:  beq a2,zero,1b
            addi t0,zero,7
        2:  add a0,a0,t0
            ret
        {name}_end:
        """
        for i, name in enumerate(names)
    )
    # A long chain needs more rounds than the device budget, even though
    # threads can process several CFG rows each.
    chain = "\nlong_chain:\n" + "j 1f\n1:\n" * 130 + "add a0,a0,t0\nret\nlong_chain_end:\n"
    _, uplifter, functions = fixture_builder(functions_source + chain, (*names, "long_chain"))
    isa = uplifter.isa
    expected_exits = {}
    for name, function in functions.items():
        expected_exits[name] = live_block_exits(function, isa._definitely_writes_link)
        rows = summarize_link_graph(function, isa._definitely_writes_link)
        assert rows is not None
        assert isa._live_exit_masks(function, solve_link_graph(rows)) == expected_exits[name]

    launch = gpu.riscv_link_liveness
    batches = []

    def record(rows, offsets):
        results = launch(rows, offsets)
        batches.append((list(offsets), results))
        return results

    monkeypatch.setattr(gpu, "riscv_link_liveness", record)
    isa.prepare_outline_liveness(tuple(functions.values()))
    [(offsets, batch)] = batches
    assert len(offsets) == len(functions) + 1
    assert set(batch[:offsets[-2]]) == {0, 1}
    assert set(batch[offsets[-2]:]) == {2}

    def check():
        for name, function in functions.items():
            assert isa._outline_liveness[id(function)][1] == expected_exits[name]
        for i, name in enumerate(names):
            function = functions[name]
            block = function.basic_blocks[0]
            assert isa.can_outline_region(function, block, block.instructions, 0, 1) is (i % 2 == 0)

    check()

    def fail(*args):
        raise gpu.BackendError("simulated RISC-V liveness batch failure")

    monkeypatch.setattr(gpu, "riscv_link_liveness", fail)
    isa._outline_liveness.clear()
    isa.prepare_outline_liveness(tuple(functions.values()))
    check()


def test_x86_32_gpu_range_references_and_fallback(gpu_backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from test.isa.test_x86_32_isa import MALFORMED, STATE_CASES
    from test.isa.test_x86_manual import ADDITIONS, EXAMPLES

    isa = create_isa("x86")
    corpus = [bytes.fromhex(raw) for _, raw, *_ in STATE_CASES]
    corpus.extend(EXAMPLES[row.key].data for row in ADDITIONS)
    corpus.extend(bytes.fromhex(raw) for raw in MALFORMED)
    corpus.extend(bytes.fromhex(raw) for raw in (
        "e801000000", "66e90100", "660f850300", "67e2fd", "66c7f80100", "ffd0", "c3",
    ))
    data = b"".join(raw.ljust(16, b"\xcc") for raw in corpus)
    data += bytes.fromhex("78563412 eb00")
    base = (1 << 32) - len(data)
    binary = _ImageBinary(data, base)
    end = 1 << 32
    expected = [_cpu_flow(isa, binary, address) for address in range(base, end)]
    cpu_control = [
        flow for flow in expected if flow is not None
        and flow.type not in (InstructionType.ARITHMETIC, InstructionType.NOP)
    ]
    targets = {0, 0x12345678, base, *(flow.address for flow in cpu_control)}
    cpu_pointers = list(ISA.iter_pointer_references(isa, binary, base, end, targets))
    with gpu.require_backend(gpu_backend):
        assert list(isa.decode_range(binary, base, end)) == expected
    with gpu.require_backend(gpu_backend):
        assert list(isa.decode_control_flow_range(binary, base, end)) == cpu_control
    with gpu.require_backend(gpu_backend):
        assert list(isa.iter_pointer_references(binary, base, end, targets)) == cpu_pointers
    assert (end - 6, 0x12345678) in cpu_pointers

    def fail(*args, **kwargs):
        raise gpu.BackendError("simulated x86 GPU launch failure")

    monkeypatch.setattr(gpu.Device, "decode_range", fail)
    monkeypatch.setattr(gpu.Device, "scan_pointers", fail)
    assert list(isa.decode_range(binary, base, end)) == expected
    assert list(isa.decode_control_flow_range(binary, base, end)) == cpu_control
    assert list(isa.iter_pointer_references(binary, base, end, targets)) == cpu_pointers


def test_x86_32_gpu_stack_slots_match_cpu(gpu_backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    isa = create_isa("x86")
    cases = [
        ("894424fc 8b4424fc c3", True),   # The full four-byte slot is overwritten.
        ("66894424fc 8b4424fc c3", False),  # A partial store leaves the slot live.
        ("8b4424f8 c3", True),           # Four bytes immediately below the slot.
        ("8b4424fc c3", False),          # Reads the slot before any write.
        ("83ec04 58 c3", False),         # POP reads the slot after SUB.
    ]
    functions = []
    sites = []
    for index, (suffix, expected) in enumerate(cases):
        data = bytes.fromhex("894424f0 90 89da 31c9 " + suffix)
        address = 0x1000 + index * 0x100
        function = Function(f"slot_{index}", -1, address, len(data))
        uplifter = Uplifter("x86", _ImageBinary(data, address))
        uplifter.isa = isa
        uplifter.uplift_function(function)
        functions.append(function)
        block, = function.basic_blocks
        site = (block, block.instructions, 1, 3)
        assert isa.can_outline_region(function, *site) is expected
        sites.append(site)
    observed = []
    gpu_check = gpu.outline_stack_slots

    def record(rows, orders, requests, *, pointer_size):
        assert pointer_size == 4
        verdicts = gpu_check(rows, orders, requests, pointer_size=pointer_size)
        observed.extend(verdicts)
        return verdicts

    monkeypatch.setattr(gpu, "outline_stack_slots", record)
    check = isa.outline_region_checker()
    expected = [verdict for _, verdict in cases] * 4
    assert check(sites * 4) == expected
    assert observed == expected


def test_gpu_decode_handles_carry_truncation_and_deferred_forms(gpu_backend: str) -> None:
    # Near CALL crosses the low word, the JMP borrows it back. Thirteen
    # prefixes exhaust the bounded resolver. The final CALL is truncated.
    base = 0xfffffffc
    code = bytes.fromhex("e8 08000000 eb f8 c3") + b"\x66" * 13 + b"\x90\xe8\x12"
    image = _ImageBinary(code, base)
    isa = X86_64ISA()
    device = isa.device(image)
    assert device is not None
    n = len(code)
    with gpu.require_backend(gpu_backend):
        status, _, _, targets, kinds = device.decode_range(
            base, n, device.check_addresses(base, n), isa.tables().root, isa._sleigher.context,
        )
    assert status[0] == status[5] == status[7] == gpu.STATUS_FLOW
    assert list(targets[:2]) == [0x100000009, 0x100000001]
    assert targets[10] == base - 1
    assert kinds[14:16] == bytes([gpu.KIND_NONE] * 2)
    assert status[8] == gpu.STATUS_DEFER
    assert status[-2] == gpu.STATUS_UNDECODED
    assert _compare_cpu(isa, image, [(base, n)]) == n


@pytest.mark.parametrize(("base", "branch", "target"), [
    (0, "eb f0", -14),
    ((1 << 63) - 32, "eb 20", (1 << 63) + 2),
])
def test_x86_relative_targets_across_signed_limits(
    gpu_backend: str, base: int, branch: str, target: int,
) -> None:
    # Both displacements yield a packed target with its high bit set. Only
    # a backward branch near zero has a negative target in the scalar ISA.
    image = _ImageBinary(bytes.fromhex(branch), base)
    isa = X86_64ISA()
    expected = _cpu_flow(isa, image, base)
    assert expected.flows_to == (Address.absolute(target),)
    with gpu.require_backend(gpu_backend):
        assert list(isa.decode_control_flow_range(image, base, base + 1)) == [expected]


def test_gpu_pointer_scan_crosses_low_word_and_respects_holes(gpu_backend: str, monkeypatch) -> None:
    from gpu.vulkan import runtime

    # Force several dispatches with a shared atomic output counter.
    monkeypatch.setattr(runtime, "_MAX_GROUPS", 1)
    base = 0xffffffc0
    word = bytes.fromhex("12345678 fedcba98")
    image = word * 26
    segments = [
        gpu.Segment(base, 0, 63, 63), gpu.Segment(base + 63, 63, 65, 68),
        gpu.Segment(base + 132, 132, 76, 76),
    ]
    device = gpu.Device(None, image, segments)
    mapped = image[:128] + b"\0" * 3 + b"?" + image[132:]
    expected = {
        (base + i, int.from_bytes(mapped[i:i + width], "little"))
        for width in (4, 8) for i in range(len(image) - width + 1)
        if not i <= 131 < i + width
    }
    targets = {value for _, value in expected} | {0, int.from_bytes(word, "little")}
    with gpu.require_backend(gpu_backend):
        assert sorted(device.scan_pointers(base, len(image), targets)) == sorted(expected)
    assert device.check_addresses(base + 124, 10) == bytes([7, 6, 5, 4, 3, 2, 1, 0, 15, 15])


def test_gpu_high_bits_in_outline_masks(gpu_backend: str) -> None:
    rows = array("Q")
    for position in range(64):
        reads = 1 << 63 if position == 35 else 0
        writes = 1 << 63 if position in (32, 63) else 0
        rows.extend((position, int(position == 60), reads, writes))
    conflicts = gpu.outline_conflicts(rows)
    assert conflicts[35] == 1 << 32
    assert conflicts[60] == (1 << 60) - 1
    assert conflicts[63] == (1 << 32) | (1 << 35) | (1 << 60)


def test_gpu_liveness_workgroup_limits_and_convergence(gpu_backend: str, monkeypatch) -> None:
    from gpu.vulkan import runtime

    monkeypatch.setattr(runtime, "_MAX_GROUPS", 2)
    rows = array("i")
    offsets = array("i", [0])
    expected = bytearray()
    for size in (2, 63, 64, 65, 1024, 1025):
        # Across lanes, a single open exit is live on one side of a fork.
        # Its predecessor kills the incoming register, so only the exit and
        # the fork have live exits. Oversized graphs defer to the CPU.
        for i in range(size):
            rows.extend((2 if i == 0 else 0, int(i == size - 1), -1, size - 1 if i == 0 else -1))
            expected.append(2 if size > 1024 else int(i in (0, size - 1)))
        offsets.append(offsets[-1] + size)
    assert gpu.riscv_link_liveness(rows, offsets) == expected


def test_thumb_scan_does_not_carry_vector_predicates_between_addresses(gpu_backend: str) -> None:
    isa = create_isa("cortex_m3")
    image = _ImageBinary(bytes.fromhex("41fe899f 47b3 6c29 4830 ff48"), base=0x1000)
    end = image.base + len(image.data)
    expected = [_cpu_flow(create_isa("cortex_m3"), image, address) for address in range(image.base, end)]
    assert expected[6].type is InstructionType.ARITHMETIC
    assert expected[10].type is InstructionType.PC_RELATIVE
    with gpu.require_backend(gpu_backend):
        assert list(isa.decode_range(image, image.base, end)) == expected


def test_arm_state_gpu_flow_and_pointers(tmp_path, gpu_backend):
    data = assemble_thumb(tmp_path, ".arm\nb .+64\nbl .-16\nbne .+12\n.word 0xffffffff\n.word 0x1040\n", "cortex-a9")
    image = _ImageBinary(data, 0x1000)
    isa = create_isa("armv7a")
    start, end = 0xFFF, 0x1017
    expected = list(ISA.decode_range(isa, image, start, end))
    with gpu.require_backend(gpu_backend):
        assert list(isa.decode_range(image, start, end)) == expected
    with gpu.require_backend(gpu_backend):
        assert list(isa.iter_pointer_references(image, start, end, {0x1040})) == [(0x1010, 0x1040)]
    with gpu.require_backend(gpu_backend):
        assert list(isa.iter_control_flow_references(image, start, end, {0x1040, 0xFF4, 0x1014})) == [
            (0x1000, 0x1040), (0x1004, 0xFF4), (0x1008, 0x1014)]


@pytest.mark.parametrize("name", ["armv7a", "armv7a_thumb", "cortex_m3"])
def test_arm_reuses_encoded_pointer_targets(
    name: str, gpu_backend: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    isa = create_isa(name)
    base, first, second = 0x1000, 0x12345678, 0xabcdef00
    data = (first | 1).to_bytes(4, "little") + second.to_bytes(4, "little")
    image = _ImageBinary(data.ljust(8192, b"\xff"), base)
    device = isa.device(image)
    assert device is not None
    upload = device._image.set_reference_targets
    uploads = []

    def record(entries):
        uploads.append(tuple(entries))
        return upload(entries)

    monkeypatch.setattr(device._image, "set_reference_targets", record)

    def scan(targets: set[int] | frozenset[int]) -> list[tuple[int, int]]:
        with gpu.require_backend(gpu_backend):
            return list(isa.iter_pointer_references(image, base, base + len(image.data), targets))

    frozen = frozenset((first, second | 1, -2, 1 << 32))
    assert scan(frozen) == scan(frozen) == [(base, first)]
    assert uploads == [(first, first | 1)]
    mutable = {first}
    assert scan(mutable) == [(base, first)]
    mutable.clear()
    mutable.add(second)
    assert scan(mutable) == [(base + 4, second)]
    assert scan(frozen) == [(base, first)]
    assert scan(frozenset((second,))) == [(base + 4, second)]


@pytest.fixture
def vulkan_kernels(gpu_backend: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    if gpu_backend != "vulkan":
        pytest.skip("Vulkan shader dispatch")
    launches = []
    runtime = gpu.library()
    run = runtime.run

    def record(kernel, *args, **kwargs):
        result = run(kernel, *args, **kwargs)
        launches.append(kernel)
        return result

    monkeypatch.setattr(runtime, "run", record)
    return launches


@pytest.mark.parametrize("name,branch", [("armv7a", "000000ea"), ("armv7a_thumb", "02e0")])
def test_vulkan_small_arm_ranges(name: str, branch: str, vulkan_kernels: list[str]) -> None:
    isa = create_isa(name)
    base = 0x1000
    target = base + 8
    targets = frozenset((target,))
    # Both the branch and the unaligned pointer extend past the requested range.
    data = bytes.fromhex(branch).ljust(5, b"\xff") + (target | 1).to_bytes(4, "little")
    image = _ImageBinary(data.ljust(4096, b"\xff"), base)
    expected = list(ISA.decode_range(isa, image, base, base + 1))
    assert list(isa.decode_range(image, base, base + 1)) == expected
    assert list(isa.iter_control_flow_references(image, base, base + 1, targets)) == [(base, target)]
    assert list(isa.iter_pointer_references(image, base, base + 4095, targets)) == [(base + 5, target)]
    dense = targets.union(range(0x4000, 0x6000, 2))
    assert len(dense) == 4097
    assert list(isa.iter_pointer_references(image, base, base + 4096, dense)) == [(base + 5, target)]
    assert vulkan_kernels == []

    with gpu.require_backend("vulkan"):
        assert list(isa.iter_pointer_references(image, base + 5, base + 6, targets)) == [(base + 5, target)]
        assert list(isa.iter_pointer_references(image, base + 5, base + 6, targets)) == [(base + 5, target)]
        assert list(isa.decode_range(image, base, base + 1)) == expected
        assert list(isa.iter_control_flow_references(image, base, base + 1, targets)) == [(base, target)]
    assert vulkan_kernels == ["scanPointers"]
    assert list(isa.iter_pointer_references(image, base, base + 4096, targets)) == [(base + 5, target)]
    assert vulkan_kernels == ["scanPointers", "scanPointers"]


@pytest.mark.parametrize("name", ["armv7a", "riscv32", "riscv64"])
def test_vulkan_range_flows(name: str, vulkan_kernels: list[str]) -> None:
    isa = create_isa(name)
    if name == "armv7a":
        # All condition codes, BLX with both H bits and displacement limits.
        data = b"".join(
            (cond << 28 | op << 24 | imm).to_bytes(4, "little")
            for cond in range(16) for op in (10, 11) for imm in (0, 0x7fffff, 0x800000, 0xffffff)
        )
        data += bytes.fromhex("10ff2f11 1eff2fe1 00f020e3 04008fe2 3fff2fe1 ffffffff 0000ea")
        kernel = "decodeA32"
    else:
        # Every first parcel, including C.JAL vs C.ADDIW and reserved operands.
        data = b"".join(i.to_bytes(2, "little") for i in range(1 << 16))
        data += bytes.fromhex(
            "17050000 ef024000 6f030001 e310b5fe 6700d0ff 67800200 73000000 "
            "73002030 63240000 63340000 67100000 67900000 0280 0240 1f00 ef00"
        )
        kernel = "decodeRiscv"
    image = _ImageBinary(data, 0x1000)
    start, end = image.base - 1, image.base + len(data)
    expected = list(ISA.decode_range(isa, image, start, end))
    control = [f for f in expected if f and f.type not in (InstructionType.ARITHMETIC, InstructionType.NOP)]
    with gpu.require_backend("vulkan"):
        assert list(isa.decode_range(image, start, end)) == expected
    assert vulkan_kernels == [kernel]
    with gpu.require_backend("vulkan"):
        assert list(isa.decode_control_flow_range(image, start, end)) == control
    assert vulkan_kernels == [kernel, kernel]


@pytest.mark.parametrize("name", ["riscv32", "riscv64"])
@pytest.mark.parametrize("arch", ["i", "gc", "im_zce_zicfilp_zba", "gcv_zicond"])
def test_vulkan_riscv_extensions(name: str, arch: str, vulkan_kernels: list[str]) -> None:
    isa = create_isa(name, march="rv" + name[-2:] + arch)
    # The same parcels can be FP stores, returns, jump-table transfers or
    # unavailable. Include a direct jump that starts on a halfword boundary.
    data = bytes.fromhex(
        "42b8 42be 0ea0 02a1 17000000 33a5c520 33d5c50e 577488c1 0100 6f004000 8280"
    )
    image = _ImageBinary(data, 0x1000)
    start, end = image.base, image.base + len(data)
    expected = list(ISA.decode_range(isa, image, start, end))
    targets = set(range(start, end + 1, 2))
    references = [
        ref for flow in expected
        if flow and flow.type not in (InstructionType.ARITHMETIC, InstructionType.NOP)
        for ref in flow.references(targets)
    ]
    with gpu.require_backend("vulkan"):
        assert list(isa.decode_range(image, start, end)) == expected
        assert list(isa.iter_control_flow_references(image, start, end, targets)) == references
    assert vulkan_kernels == ["decodeRiscv", "scanRiscv"]


@pytest.mark.parametrize("name", ["riscv32", "riscv64"])
def test_vulkan_riscv_last_parcel(name: str, vulkan_kernels: list[str]) -> None:
    # All bytes are mapped. Only RV64 can read the second JAL parcel and
    # start new instructions beyond the 32-bit address space.
    isa = create_isa(name)
    start = 0xfffffffe
    image = _ImageBinary(bytes.fromhex("ef008000 01a0"), start)
    expected = list(ISA.decode_range(isa, image, start, start + 6))
    assert (expected[0] is None) == (name == "riscv32")
    with gpu.require_backend("vulkan"):
        assert list(isa.decode_range(image, start, start + 6)) == expected
    assert vulkan_kernels == ["decodeRiscv"]


@pytest.mark.parametrize("name,encodings", [
    ("armv7a", "000000ea 0000001a ffffffeb 000000fa 000000fb"),
    ("riscv32", "8525 01a0 01c0 63040000 ef024000 e700d0ff 17050000"),
    ("riscv64", "01a0 01c0 63040000 ef024000 e700d0ff 17050000"),
])
def test_vulkan_direct_flows_without_scalar_decode(
    name: str, encodings: str, vulkan_kernels: list[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    isa = create_isa(name)
    cpu = create_isa(name)
    base = 0xfffffffc

    def unexpected(data, address):
        pytest.fail(f"deferred {data.hex()} at {address:#x}")

    monkeypatch.setattr(isa, "_decode" if name == "armv7a" else "_resolve", unexpected)
    for encoding in encodings.split():
        image = _ImageBinary(bytes.fromhex(encoding), base)
        expected = cpu.decode_flows(image, base)
        with gpu.require_backend("vulkan"):
            assert list(isa.decode_control_flow_range(image, base, base + 1)) == [expected]
    assert len(vulkan_kernels) == len(encodings.split())


def test_vulkan_a32_scan_edges(vulkan_kernels: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    isa = create_isa("armv7a")
    # BNE, predicated BX, return, invalid BLX pc, BLX H=0/1, BL, BNE to its own continuation.
    image = _ImageBinary(bytes.fromhex(
        "1000001a 10ff2f11 1eff2f11 3fff2f11 000080fa ffff7ffb ffffffeb ffffff1a"
    ), 0x1000)
    start, end = 0xfff, 0x101d
    for targets, expected in (
        ({0x1048}, [(0x1000, 0x1048)]),
        ({0x1004, 0x1008, 0x100c, 0x1010}, [(0x1000, 0x1004), (0x1004, 0x1008)]),
        ({0xfe001018}, [(0x1010, 0xfe001018)]),
        ({0x200101a}, [(0x1014, 0x200101a)]),
        ({0x101c, 0x1020}, [(0x1018, 0x101c), (0x101c, 0x1020), (0x101c, 0x1020)]),
    ):
        with monkeypatch.context() as cpu:
            cpu.setattr(gpu, "available", lambda: False)
            assert list(isa.iter_control_flow_references(image, start, end, targets)) == expected
        vulkan_kernels.clear()
        with gpu.require_backend("vulkan"):
            assert list(isa.iter_control_flow_references(image, start, end, targets)) == expected
        assert vulkan_kernels == ["scanA32"]


@pytest.mark.parametrize("name,encoding,decode,scan", [
    ("armv7a", "0000001a", "decodeA32", "scanA32"),
    ("riscv32", "63040000", "decodeRiscv", "scanRiscv"),
    ("riscv64", "63040000", "decodeRiscv", "scanRiscv"),
])
@pytest.mark.parametrize("method", ["decode_range", "decode_control_flow_range", "iter_control_flow_references"])
def test_vulkan_range_mappings_and_resume(
    name: str, encoding: str, decode: str, scan: str, method: str, vulkan_kernels: list[str],
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Split the first branch across adjacent regions. The third crosses a
    # hole, and the last starts on the final byte of the requested range.
    base = 0xfffffff0
    path = tmp_path / "split.bin"
    branch = bytes.fromhex(encoding)
    path.write_bytes(branch * 2 + branch[:3] + branch)
    image = RawBinary(path, [
        Region(base, 0, 1, 5), Region(base + 1, 1, 10, 5), Region(base + 12, 11, 4, 5),
    ])
    isa = create_isa(name)
    monkeypatch.setattr(type(isa), "_RANGE_CHUNK", 5)
    if name == "armv7a":
        monkeypatch.setattr(isa, "_VULKAN_MIN_BYTES", 0)
    args = (image, base - 1, base + 13)
    kernel = decode
    if method == "iter_control_flow_references":
        args += ({base + 8, base + 12, 4, 0x100000004},)
        kernel = scan
    read = getattr(isa, method)
    with monkeypatch.context() as cpu:
        cpu.setattr(gpu, "available", lambda: False)
        expected = list(read(*args))
    assert expected
    with gpu.require_backend("vulkan"):
        assert list(read(*args)) == expected
    assert vulkan_kernels == [kernel] * 3

    runtime = gpu.library()
    run = runtime.run
    attempts = []

    def fail_second(shader, *args, **kwargs):
        attempts.append(shader)
        if len(attempts) == 2:
            raise gpu.BackendError("injected range failure")
        return run(shader, *args, **kwargs)

    monkeypatch.setattr(runtime, "run", fail_second)
    assert list(read(*args)) == expected
    assert attempts == [kernel, kernel]
    attempts.clear()
    with pytest.raises(gpu.BackendError, match="injected range failure"):
        with gpu.require_backend("vulkan"):
            list(getattr(create_isa(name), method)(*args))
