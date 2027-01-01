"""Check GPU scans and outlining against manual examples and the IR.

Also compare CPU and device scans at arbitrary offsets and in complete builds.
"""

from __future__ import annotations

from array import array
from collections import Counter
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
from isa.isa import DecodedFlow, ISA
from isa.x86_64 import X86_64ISA
from optimizers import outliner
from test.aarch64_toolchain import build as build_a64, section as section_a64
from test.binary.test_pe import OPTIONAL, pe_bytes, write_image
from test.gpu.flow_cases import (
    arm_branches, ia32_transfers, intel_flow, riscv_overlaps, riscv_parcels, thumb_payload, transfer_references,
)
from test.gpu.riscv_states import check_state, scalar_words
from test.isa.riscv_compressed import compressed_case
from test.isa.riscv_listing import scalar_listing
from test.isa.riscv_manual import parcel_references
from test.isa.test_aarch64 import STATE_CASES as A64_STATE_CASES
from test.isa.test_aarch64 import state_corpus_flow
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


def _decode_range(isa: ISA, binary, start: int, end: int):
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


def _cpu_flow(isa: ISA, binary, address: int) -> DecodedFlow | None:
    try:
        return isa.decode_flows(binary, address)
    except ValueError:
        return None


def _compare_cpu(
    isa: ISA, binary, ranges: list[tuple[int, int]], *, starts: dict[int, DecodedFlow] | None = None,
) -> int:
    """Verify known starts independently and compare arbitrary overlaps for parity."""
    checked = 0
    for start, size in ranges:
        flows = _decode_range(isa, binary, start, start + size)
        assert len(flows) == size
        for offset, flow in enumerate(flows):
            address = start + offset
            if starts is not None and address in starts:
                assert flow == starts[address], f"manual flow at {address:#x}"
            assert flow == _cpu_flow(isa, binary, address), f"mismatch at {address:#x}"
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
    from test.isa.test_opcodes import CASES, _expected_flows

    data = opcodes_binary.read_bytes()
    binary = _ImageBinary(data, base=0x1000)
    starts = {}
    offset = 0
    for name, length, kind, *_ in CASES:
        pc = binary.base + offset
        targets = _expected_flows(name, offset, length)
        starts[pc] = DecodedFlow(pc, length, kind, tuple(Address.absolute(binary.base + t.value) for t in targets))
        offset += length
    assert offset == len(data)
    checked = _compare_cpu(x86_64_isa, binary, [(binary.base, len(data))], starts=starts)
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


@pytest.mark.parametrize("mode", ["x86", "x86_64"])
def test_x86_vsib_operand_validation_on_device(mode: str, gpu_backend: str) -> None:
    # SDM VGATHERDPS, VPGATHERQQ, VSCATTERDPS and VPSCATTERQQ. Each
    # valid form is followed by an index alias or a forbidden k0 mask.
    isa = create_isa(mode)
    pairs = [
        ("c4e269920c9b", "c4e269920c8b"),
        ("c4e2e9910cdb", "c4e2e9910ccb"),
        ("6462f27d09920c9b", "6462f27d08920c9b"),
        ("62f27d09a20c9b", "62f27d08a20c9b"),
        ("62f2fd09a10cdb", "62f2fd08a10cdb"),
    ]
    if mode == "x86":
        pairs.append(("c4e221930c10", "c4e229930c10"))
    data = b"".join(bytes.fromhex(valid + invalid) for valid, invalid in pairs)
    image = _ImageBinary(data)
    with gpu.require_backend(gpu_backend):
        flows = list(isa.decode_range(image, 0, len(data)))
    pc = 0
    for valid, invalid in pairs:
        size = len(bytes.fromhex(valid))
        assert flows[pc] == DecodedFlow(pc, size, InstructionType.ARITHMETIC, (Address.absolute(pc + size),))
        pc += size
        assert flows[pc] is None, invalid
        pc += len(bytes.fromhex(invalid))


@pytest.mark.parametrize("base", [0x1000, 0x400000])
def test_x86_64_vendor_dependent_transfers_on_device(base: int, gpu_backend: str) -> None:
    # AMD APM vol. 1 table 3-9 permits a 16-bit operand size. Intel SDM
    # vol. 1 §6.4.7 fixes near transfers at 64 bits. Only the short form
    # with a low target and the effective REX.W form have one destination.
    parts = ["66e810000000", "666740e910000000", "660f8510000000", "66ffd0",
             "66ff2510000000", "66c20800", "66c3", "2e667510", "6648e910000000"]
    data = b"".join(map(bytes.fromhex, parts))
    image = _ImageBinary(data, base)
    isa = X86_64ISA()
    with gpu.require_backend(gpu_backend):
        flows = list(isa.decode_range(image, base, base + len(data)))
        control = {f.address: f for f in isa.decode_control_flow_range(image, base, base + len(data))}
    pc = base
    for part in parts:
        size = len(bytes.fromhex(part))
        expected = None
        if part == "2e667510" and base == 0x1000:
            expected = DecodedFlow(pc, 4, InstructionType.BRANCH, (Address.absolute(pc + 20), Address.absolute(pc + 4)))
        if part == "6648e910000000":
            expected = DecodedFlow(pc, 7, InstructionType.BRANCH, (Address.absolute(pc + 23),))
        assert flows[pc - base] == expected, part
        assert control.get(pc) == expected, part
        pc += size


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

    for address, flow in enumerate(flows):
        if address in starts:
            form = starts[address]
            assert flow == intel_flow(address, form, intel_cases[form]), form
        assert flow == _cpu_flow(x86_64_isa, binary, address), hex(address)


def test_decode_range_reports_undecodable_bytes(
    x86_64_isa: X86_64ISA, sample_elf: Path, gpu_backend: str
) -> None:
    binary = Binary(sample_elf)
    start = sorted(binary.mapped_ranges())[0][0]

    # SDM vol. 2A §2.2.1. In long mode the ELF signature would require
    # three successive REX prefixes. At most one is permitted.
    assert binary.read(start + 1, 3) == b"ELF"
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

    # SDM vol. 2A §2.1 limits an instruction to 15 bytes including prefixes.
    expected = bytes(min(15, len(data) - address) for address in range(len(data) + 1))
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
        expected = [(pc, dest) for pc in range(start + (start & 1), stop, 2)
                    for dest in parcel_references(binary.data[pc - binary.base:pc - binary.base + 4], pc, xlen)
                    if dest in targets]
        scalar = [hit for flow in ISA.decode_range(isa, binary, start, stop)
                  if flow and flow.type not in (InstructionType.ARITHMETIC, InstructionType.NOP)
                  for hit in flow.references(targets)]
        assert scalar == expected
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


@pytest.mark.parametrize("raw", ["ef008000", "13051500", "57048803"])
def test_rv32_gpu_rejects_a_partial_final_instruction(raw: str, gpu_backend: str) -> None:
    # JAL, ADDI and VADD require two 16-bit parcels even with IALIGN=16.
    # A host mapping past 4 GiB cannot supply the missing RV32 parcel.
    isa = create_isa("riscv32")
    address = 0xfffffffe
    binary = _ImageBinary(bytes.fromhex(raw), address)
    with gpu.require_backend(gpu_backend):
        assert isa.device(binary) is not None
        assert list(isa.decode_range(binary, address, address + 1)) == [None]
        assert not list(isa.iter_control_flow_references(binary, address, address + 1, {2, 6}))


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
        branch_start = image.base + 1 + len(parcels)
        payload_flows = list(thumb_payload(branch_start))
        payload_starts = {flow.address for flow in payload_flows}
        for flow in payload_flows:
            assert expected[flow.address - start] == flow
        assert expected[branch_start + 30 - start] is None  # MOVW SP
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
        assert [pair for pair in wanted if pair[0] in payload_starts] == transfer_references(payload_flows)
        assert list(isa.iter_control_flow_references(image, start, end, targets)) == wanted
    assert launches == ["decode", "decode", "references"] * len(ranges)


def test_thumb_gpu_crosses_mappings_and_resumes_on_failure(
    tmp_path: Path, gpu_backend: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = 0x08001000
    target = base + 0x40
    path = tmp_path / "thumb.bin"
    # DDI 0403E.e A7.7 B T4. S=0, J1=J2=1, imm11=29 adds 58 to PC+4.
    path.write_bytes(bytes.fromhex("00f0 1db8") + (target | 1).to_bytes(4, "little") + b"\x00\xf0")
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
    expected = [None] * 13
    expected[1] = DecodedFlow(base + 2, 4, InstructionType.BRANCH, (Address.absolute(target),))
    # The pointer also supplies two stand-alone Thumb shifts.
    for offset in (6, 8):
        expected[offset - 1] = DecodedFlow(base + offset, 2, InstructionType.ARITHMETIC,
                                           (Address.absolute(base + offset + 2),))
    assert list(ISA.decode_range(isa, image, base + 1, base + 14)) == expected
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
    # DDI 0602 branch, PC-relative, load literal and exception encodings.
    # A64 BL lists its target and return address even when they coincide.
    absolute = Address.absolute
    prefix = [
        (InstructionType.BRANCH, (absolute(8),)),
        (InstructionType.CALL, (absolute(12), absolute(12))),
        (InstructionType.BRANCH, (absolute(4), absolute(16))),
        (InstructionType.BRANCH, (absolute(24), absolute(20))),
        (InstructionType.BRANCH, (absolute(4), absolute(24))),
        (InstructionType.PC_RELATIVE, (absolute(28),)),
        (InstructionType.PC_RELATIVE, (absolute(32),)),
        (InstructionType.PC_RELATIVE, (absolute(36),)),
        (InstructionType.CALL_INDIRECT, (Address.unknown_nonlocal(), absolute(40))),
        (InstructionType.BRANCH, (Address.unknown_local(),)),
        (InstructionType.RET, ()),
        (InstructionType.CALL_INDIRECT, (Address.unknown_nonlocal(), absolute(52))),  # UDF
    ]
    first_random = 56 + 4 * len(A64_STATE_CASES)  # 0xffffffff at 52 is unallocated.
    expected = [None] * (first_random - start)
    for pc, (kind, successors) in enumerate(prefix, 1):
        expected[pc * 4 - start] = DecodedFlow(pc * 4, 4, kind, successors)
    for i, (assembly, *_) in enumerate(A64_STATE_CASES):
        pc = 56 + 4 * i
        expected[pc - start] = state_corpus_flow(assembly, pc)
    assert list(ISA.decode_range(isa, image, start, first_random)) == expected
    expected.extend(ISA.decode_range(isa, image, first_random, end))
    assert list(isa.decode_range(image, start, end)) == expected
    flows = [flow for flow in expected if flow is not None and flow.type not in (
        InstructionType.ARITHMETIC, InstructionType.NOP,
    )]
    assert list(isa.decode_control_flow_range(image, start, end)) == flows
    targets = frozenset(target.value for flow in flows for target in flow.flows_to if target.kind is AddressKind.ABSOLUTE)
    with monkeypatch.context() as cpu:
        cpu.setattr(gpu, "available", lambda: False)
        references = list(isa.iter_control_flow_references(image, start, end, targets))
    assert [pair for pair in references if pair[0] < first_random] == transfer_references(
        flow for flow in flows if flow.address < first_random
    )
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
    # DDI 0602. Of the two pointer words, 0x9abcdef0 has no encoding
    # in this profile and 0x12345678 encodes AND (immediate).
    expected = [None] * 19
    expected[0] = DecodedFlow(base, 4, InstructionType.BRANCH, (Address.absolute(base + 32),))
    expected[8] = DecodedFlow(base + 8, 4, InstructionType.ARITHMETIC, (Address.absolute(base + 12),))
    assert list(ISA.decode_range(isa, image, base, base + 19)) == expected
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
def test_riscv_gpu_scalar_instructions_match_cpu(xlen: int, gpu_backend: str, tmp_path: Path) -> None:
    isa = create_isa(f"riscv{xlen}")
    cpu = create_isa(f"riscv{xlen}")
    compressed = b"".join(word.to_bytes(2, "little") for word in range(1 << 16) if word & 3 != 3)
    words = list(scalar_words(xlen, tmp_path))
    standard = b"".join(raw for raw, _ in words)
    image = _ImageBinary(compressed + standard + b"\x13\0", 0x1000)
    isa.prepare_disassembly(image, [Function("code", 0, image.base, len(image.data))])
    base = image.base
    # Exercise the normal entry point, and require device results so an
    # accidental fall back to the scalar decoder cannot pass this test.
    isa.disassemble(image, base + 2)
    assert len(isa._state_batches) == 1
    batch, = isa._state_batches
    lengths = Counter()
    covered = Counter()
    returns = set()
    start = base + len(compressed)
    end = start + len(standard)
    for address in range(base, end, 2):
        actual = batch.instruction(address, isa.address_mask, isa._state_spaces)
        if address < start:
            raw = image.read(address, 2)
            case = compressed_case(xlen, int.from_bytes(raw, "little"))
        elif (address - start) % 4:
            # A high parcel can begin another instruction. Check batching
            # parity here without counting it toward any positive minimum.
            if actual is not None:
                assert actual == cpu.disassemble(image, address), (actual.original_data.hex(), address)
            continue
        else:
            raw, case = words[(address - start) // 4]
        if case is None:
            assert actual is None, (raw.hex(), address)
            try:
                isa.disassemble(image, address)
            except ValueError:
                continue
            pytest.fail(f"RV{xlen} accepted reserved word {raw.hex()} at {address:#x}")
        asm, expected = case
        if actual is None:
            # All sampled JAL calls and jumps and both ABI JALR links
            # must reach the device, including x0 bases and shared operands.
            assert not asm.startswith(("jal zero,", "jal ra,", "jal t0,", "jalr ra,", "jalr t0,")), asm
            # Check deferred forms, including floating point, through the public API.
            check_state(xlen, address, isa.disassemble(image, address), asm, expected)
            continue
        check_state(xlen, address, actual, asm, expected)
        assert actual == cpu.disassemble(image, address), (asm, address)
        lengths[len(raw)] += 1
        covered[asm.split()[0]] += 1
        if expected.kind is InstructionType.RET:
            returns.add(raw)
        if asm.startswith(("jal ", "jalr ")):
            covered[asm.split(",")[0]] += 1

    required = scalar_listing(xlen)["I"] - {"fence", "fence.tso", "ecall", "ebreak"}
    required.add("mul")
    if xlen == 64:
        required.add("mulw")
    assert required <= covered.keys(), sorted(required - covered.keys())
    assert lengths[2] > 10_000 and lengths[4] > 4_000
    assert min(covered[op] for op in ("c.j", "c.beqz", "c.bnez")) > 1000
    assert min(covered[op] for op in ("jal zero", "jal ra", "jal t0")) >= 1024
    assert covered["c.jalr"] >= 31
    assert min(covered["jalr ra"], covered["jalr t0"]) >= 128
    if xlen == 32:
        assert covered["c.jal"] >= 2048
    assert set(map(bytes.fromhex, ("8280", "8282", "67800000", "67800200"))) <= returns
    assert batch.instruction(end, isa.address_mask, isa._state_spaces) is None
    with pytest.raises(ValueError):
        isa.disassemble(image, end)

    image.data = b"\x13\0\0\0" + image.data[4:]
    image._revision += 1
    assert isa.disassemble(image, base).type is InstructionType.NOP


@pytest.mark.parametrize("xlen", [32, 64])
@pytest.mark.parametrize("lead", [b"", bytes.fromhex("1308"), bytes.fromhex("0720"), bytes.fromhex("1360")],
                         ids=["word", "split", "flw", "prefetch"])
def test_riscv_semihosting_batches(
    xlen: int, lead: bytes, gpu_backend: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RV32I §1.1.8. Adjacent markers matter even across cached decode batches."""
    isa = create_isa(f"riscv{xlen}", march=f"rv{xlen}gc_zicbop")
    image = _ImageBinary(lead + bytes.fromhex("1310f001 73001000 13507040 67800000"), 0x1000)
    monkeypatch.setattr(isa, "_GPU_STATE_MIN_BYTES", 1)
    monkeypatch.setattr(isa, "_RANGE_CHUNK", 8)
    isa.prepare_disassembly(image, [Function("call", 0, image.base, len(image.data))])
    # The first word can begin in ADDI, FLW or PREFETCH.R and finish in
    # C.ADDI4SPN. Device recipes cover ADDI and the underlying ORI hint.
    # FLW takes the host fallback path.
    offsets = (0, 4, 10) if lead else (0, 8)
    for offset in offsets:
        pc = image.base + offset
        marker = isa.disassemble(image, pc)
        batch = isa._state_batches[offset // 8]
        cached = batch.instruction(pc, isa.address_mask, isa._state_spaces)
        assert (cached is None) is (not offset and lead == bytes.fromhex("0720"))
        assert isa.can_encode(marker, pc) and isa.relocate_instruction(marker, pc) == marker
        assert marker.context_dependent and not isa.can_encode(marker, pc + 4)
    trap = len(lead) + 4
    image.data = image.data[:trap] + bytes.fromhex("73000000") + image.data[trap + 4:]
    image._revision += 1
    for offset in offsets:
        pc = image.base + offset
        hint = isa.disassemble(image, pc)
        assert hint.context_dependent is (not offset and lead == bytes.fromhex("1360"))
        assert isa.can_encode(hint, pc + 4)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("profile,width", [("if", 4), ("id", 8), ("iq", 16)])
def test_riscv_state_batch_fp_width(
    bits: int, profile: str, width: int, gpu_backend: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ABI arguments of JAL must alias each profile's complete FP registers."""
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}{profile}")
    image = _ImageBinary(bytes.fromhex("ef000004 5385c528"), 0x1000)
    monkeypatch.setattr(isa, "_GPU_STATE_MIN_BYTES", 1)
    isa.prepare_disassembly(image, [Function("caller", 0, image.base, len(image.data))])
    call = isa.disassemble(image, image.base)
    batch, = isa._state_batches
    assert batch.instruction(image.base, isa.address_mask, isa._state_spaces) is not None
    assert call.flows_to == [Address.absolute(0x1040), Address.absolute(0x1004)]
    inputs = {StateSpace(StateSpaceKind.REGISTER, f"fa{i}", width) for i in range(8)}
    assert {s for s in call.depends_on if s.name.startswith("f")} == inputs
    assert inputs <= set(call.modifies)
    # FMIN.S reads fa1 and fa2 and writes fa0 in all three profiles.
    minimum = isa.disassemble(image, image.base + 4)
    assert {s for s in minimum.depends_on if s.name.startswith("f")} == {
        StateSpace(StateSpaceKind.REGISTER, f"fa{i}", width) for i in (1, 2)
    }
    assert {s for s in minimum.modifies if s.name.startswith("f")} == {
        StateSpace(StateSpaceKind.REGISTER, "fa0", width)
    }


def test_riscv_state_batch_waits_for_build_and_falls_back_on_failure(
    gpu_backend: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    isa = create_isa("riscv64")
    image = _ImageBinary(bytes.fromhex("13851500"), 0x1000)
    # RV32I §1.1.4, ADDI x10,x11,1. Both register views are XLEN wide.
    expected = Instruction(
        image.data, InstructionType.ARITHMETIC, 4, image.base,
        depends_on=[StateSpace(StateSpaceKind.REGISTER, "a1", 8)],
        modifies=[StateSpace(StateSpaceKind.REGISTER, "a0", 8)],
        flows_to=[Address.absolute(image.base + 4)],
    )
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


@pytest.mark.parametrize("name", ["x86", "x86_64"])
@pytest.mark.parametrize("gap,last,blocked", [
    ("0faef0", "8b06", True), ("0faee8", "8b06", True), ("0faef8", "8906", True),
    ("0fa2", "8b06", True), ("0f22da", "8b06", True), ("bb03000000", "8b06", False),
    ("0f01d0", "660f6ec7", True), ("bb03000000", "660f6ec7", False),  # XGETBV and MOVD
    ("d92f", "d9fc", True), ("dfe0", "d9f8", True),  # FLDCW and FRNDINT, FNSTSW and FPREM
    ("0f77", "0f60c1", True), ("0f77", "660f60c1", False),  # EMMS and MM/XMM PUNPCKLBW
    ("0f77", "0f7f07", True), ("0f77", "d9e8", True),  # MM store and FLD1
    ("0f77", "660f2ac1", True), ("0f77", "660f2a03", False),  # CVTPI2PD mm/m64
    ("660f6eca", "f20fd6c1", True), ("660f6ec2", "f20fd6c1", False),  # MOVDQ2Q reads XMM1
    ("0fae17", "f30f58c1", True), ("f30f58dc", "f30f58c1", True), ("0f57d2", "f30f58c1", False),
])
def test_x86_ordering_conflicts(
    gpu_backend: str, name: str, gap: str, last: str, blocked: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SDM vol. 3A §10.2.5 and vol. 1 §§8.1, 10.2.3. Barriers and FP control/status."""
    isa = create_isa(name)
    items = []
    pc = 0x1000
    for raw in ("c70701000000", gap, last, *(["90"] * 5)):
        data = bytes.fromhex(raw)
        item = isa.disassemble(_ImageBinary(data, pc), pc)
        assert item.original_data == data
        items.append(item)
        pc += len(data)
    block = BasicBlock(Address.absolute(0x1000), instructions=items)
    index = outliner._InstructionIndex(blocks=[block], positions={id(block): 0})
    match = outliner.BasicBlockMatch((block,), (), frozenset(), 0, 0)
    monkeypatch.setattr(outliner, "_GPU_MIN_WINDOW_INSTRUCTIONS", 1)
    # This is a dependency dispatch without a separate instruction scan.
    with gpu.require_backend(gpu_backend, scan=False):
        masks = outliner._prepare_window_conflicts([match] * 64, isa, index)[0]
    assert bool(masks[2] & 2) is blocked
    for conflicts in (None, masks):
        plan = outliner._reorder_window(items, [0, 2], [items[0], items[2]], isa, conflicts=conflicts)
        assert (plan is None) is blocked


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


def test_gpu_stack_address_overrides(gpu_backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Intel SDM vol. 1 §§3.3.7, 3.7.4.1 and vol. 2 stack operations."""
    isa = X86_64ISA()
    sites, expected, submitted = [], [], []

    def add(before: str, after: str, safe: bool, *, walk: bool = True) -> None:
        # The prefix has one hex string per instruction. Reorder the NOP
        # and the following store in the proposed three-instruction window.
        start = len(before.split())
        data = bytes.fromhex(before + "90 48894708 48894710" + after + "c3")
        fn = Function("slot", -1, 0x1000, len(data))
        up = Uplifter("x86_64", _ImageBinary(data, 0x1000))
        up.isa = isa
        up.uplift_function(fn, require_terminator=True)
        block = fn.basic_blocks[0]
        order = block.instructions.copy()
        assert order[start].original_data == b"\x90"
        order[start], order[start + 1] = order[start + 1], order[start]
        site = (block, order, start, 3)
        assert isa.can_outline_region(fn, *site) is safe
        sites.append(site)
        expected.append(safe)
        if walk:
            submitted.append(safe)

    for store, load in (("48894424f8", "488b442410"), ("488945f8", "488b4510")):
        for prefix, flat in (("", True), ("36", True), ("64", False), ("65", False), ("67", False)):
            for before, after, safe, below in (
                ("48897c24f8", prefix + store + "488b4424f8", flat, True),
                ("", prefix + load, flat, not flat),
                ("", "eb00" + prefix + load, flat, not flat),
                ("", "48894424f8" + prefix + load, True, True),
            ):
                # Flat positive offsets alone need no walk.
                add("55 4889e5 " + before, after + "5d", safe, walk=below)

    # SDM vol. 2A CALL. The 67H form still pushes eight bytes. Force a
    # stack walk in both cases with an earlier store below RSP.
    for call in ("e800000000", "67e800000000"):
        for pop, safe in (("", True), ("58", False)):
            add(f"55 4889e5 48897c24f8 {call} {pop}", "488b45f8 50 c9", safe)

    # Even without a negative memory offset, SUB RSP,8 / POP, MOV RSP,RBP
    # or LEAVE can read the exact slot overwritten by an outline call.
    for before, after, safe in (
        ("e800000000 58", "4883ec08 58", False),
        ("6a2a 58", "4883c4f8 58", False),
        ("6a2a 58", "eb00 4883ec10 488b442408 4883c410", False),
        ("6a2a 58", "eb00 4883ec10 488b0424 4883c410", True),
        ("6a2a 58", "4883ec08 48c704242a000000 58", True),
        ("55 4889e5 59", "4889ec 58", False),
        ("55 4889e5 59", "c9", False),
    ):
        add(before, after, safe)

    # SDM POP 8F /0. POP RSP invalidates the stack state before
    # dispatch. The kernel checks frame changes and post-POP addresses.
    add("48c74424f005000000 68e04f0000", "8fc4 58 4883c408", False, walk=False)
    for before, after, safe in (
        ("55 4889e5 48c74424f005000000 68d84f0000", "8fc5 488b4500 5d", False),
        ("48897c24f8 6a2a", "418fc4 4489e0", True),
        ("48c74424f005000000 6a2a", "8f4424f0 488b4424f0", True),
        ("48c74424f005000000 6a2a", "8f4424f8 488b4424f0", False),
        ("6a0b 6a2a 58 59", "4883ec10 8f0424 58", True),
        ("6a2a 58", "4883ec08 8f4424f8 488b4424f8", False),
        ("6a2a 58", "4883ec08 8f4424f0 488b4424f0", False),
        ("55 4889e5 6a2a 58", "4883ec08 8f45f8 488b45f8 5d", False),
        ("6a2a 58", "4883ec0c 8f4424fc 4883c404 488b4424f8", False),
    ):
        add(before, after, safe)

    observed = []
    check = gpu.outline_stack_slots

    def record(rows, orders, requests, *, pointer_size):
        assert pointer_size == 8
        verdicts = check(rows, orders, requests, pointer_size=pointer_size)
        observed.extend(verdicts)
        return verdicts

    monkeypatch.setattr(gpu, "outline_stack_slots", record)
    with gpu.require_backend(gpu_backend, scan=False):
        assert isa.outline_region_checker()(sites) == expected
    assert observed == submitted  # Require real kernel decisions, including the untracked cases.


def test_gpu_outline_stack_slots_match_cpu(
    gpu_backend: str, red_zone_object: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from test.optimizers.test_outliner import _load_red_zone_functions
    from uplifter import Uplifter

    isa = X86_64ISA()
    _, functions = _load_red_zone_functions(isa, red_zone_object)
    # SDM CALL and the IR slot rule. In red_zone_outline.s each ordinary
    # window begins after one MOV. In leaf_winread, include the MOV in a
    # second window to distinguish reading [RSP-8] before and during it.
    helper = functions.pop("helper")
    assert [i.type for i in helper.basic_blocks[0].instructions] == [InstructionType.RET]
    pairs = {"leaf_ok": True, "leaf_read": False, "leaf_deep": True, "leaf_over": True,
             "leaf_call": True, "leaf_winread": True, "leaf_alias": False, "mixed_safe": True}
    decisions = {f"{stem}_{suffix}": safe for stem, safe in pairs.items() for suffix in ("a", "b")}
    decisions["mixed_unsafe"] = False
    assert functions.keys() == decisions.keys()
    sites, verdicts = [], []
    for name, safe in decisions.items():
        block, = functions[name].basic_blocks
        sites.append((block, block.instructions, 1, 5))
        verdicts.append(safe)
        if name.startswith("leaf_winread"):
            sites.append((block, block.instructions, 0, 6))
            verdicts.append(False)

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
        ("0f784424f8 488b4424f8 c3", False),  # VMfail leaves the old slot intact.
        ("0fc77c24f8 488b4424f8 c3", True),   # VMPTRST always stores eight bytes.
        ("0f01d4 c3", False),               # VMFUNC can change the translation of the next fetch.
        ("c4e27a4b4c24f8 488b4424f8 c3", False),  # TILESTORED width is dynamic.
        ("c4e27b4b4c0c10 c3", False),  # TILELOADD with negative stride can read the slot.
        ("c4e27b4b0c0a c3", True),  # No stack register supplies a tile row address.
        ("480f38f64424f8 488b4424f8 c3", False),  # WRSSQ cannot kill a normal slot.
        ("66fb 90 c3", False),              # STI protects the next instruction.
        ("b8fb000000 c3", True),            # FB inside an immediate.
        ("480fb203 c3", True),              # LSS has no interrupt shadow.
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
        sites.append(site)
        verdicts.append(expected)

    for site, safe in zip(sites, verdicts, strict=True):
        owner = site[0].containing_function
        assert isa.can_outline_region(owner, *site) is safe, (owner.name, site[2])
    actual_verdicts = []
    gpu_check = gpu.outline_stack_slots

    def record(rows, orders, requests, *, pointer_size):
        verdicts = gpu_check(rows, orders, requests, pointer_size=pointer_size)
        actual_verdicts.extend(verdicts)
        return verdicts

    monkeypatch.setattr(gpu, "outline_stack_slots", record)
    check = isa.outline_region_checker()
    assert check(sites) == verdicts
    assert set(actual_verdicts) == {True, False, None}

    def fail(*args, **kwargs):
        raise gpu.BackendError("simulated stack-slot batch failure")

    monkeypatch.setattr(gpu, "outline_stack_slots", fail)
    assert check(sites) == verdicts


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
    # Per ir.md, x0, sp, gp and tp are unavailable and RET keeps every
    # other register live. Only t0 (x5) dies on the BEQ loop's exit. It
    # dies on both paths from entry only in the even-numbered examples.
    all_links = sum(1 << n for n in range(32) if n not in (0, 2, 3, 4))
    without_t0 = all_links & ~(1 << 5)
    expected_exits = {}
    for i, name in enumerate(names):
        start = functions[name].start_address
        expected_exits[name] = {
            start: all_links if i % 2 else without_t0, start + 8: all_links,
            start + 16: without_t0, start + 20: all_links, start + 24: all_links,
        }
    start = functions["long_chain"].start_address
    expected_exits["long_chain"] = {start + 4 * i: all_links for i in range(131)}
    for name, function in functions.items():
        assert live_block_exits(function, isa._definitely_writes_link) == expected_exits[name]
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
    assert list(batch[:offsets[-2]]) == [live for i in range(len(names)) for live in (i % 2, 1, 0, 1, 1)]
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
    corpus.extend(EXAMPLES[row.key] for row in ADDITIONS)
    straight = len(corpus)
    corpus.extend(bytes.fromhex(raw) for raw in MALFORMED)
    first_transfer = len(corpus)
    corpus.extend(bytes.fromhex(raw) for raw in (
        "e801000000", "66e90100", "660f850300", "67e2fd", "66c7f80100", "ffd0", "c3",
    ))
    data = b"".join(raw.ljust(16, b"\xcc") for raw in corpus)
    data += bytes.fromhex("78563412 eb00")
    base = (1 << 32) - len(data)
    binary = _ImageBinary(data, base)
    end = 1 << 32
    # Padding can complete truncated instructions. Compare those starts
    # and arbitrary overlaps for parity, and require the manual result for
    # every complete instruction and the final wrapping JMP.
    scalar = [_cpu_flow(isa, binary, address) for address in range(base, end)]
    for index, raw in enumerate(corpus[:straight]):
        pc = base + 16 * index
        assert scalar[pc - base] == DecodedFlow(
            pc, len(raw), InstructionType.ARITHMETIC, (Address.absolute(pc + len(raw)),),
        )
    for flow in ia32_transfers(base + 16 * first_transfer):
        assert scalar[flow.address - base] == flow
    assert scalar[-2] == DecodedFlow(end - 2, 2, InstructionType.BRANCH, (Address.absolute(0),))
    cpu_control = [
        flow for flow in scalar if flow is not None
        and flow.type not in (InstructionType.ARITHMETIC, InstructionType.NOP)
    ]
    targets = {0, 0x12345678, base, *(flow.address for flow in cpu_control)}
    cpu_pointers = list(ISA.iter_pointer_references(isa, binary, base, end, targets))
    with gpu.require_backend(gpu_backend):
        assert list(isa.decode_range(binary, base, end)) == scalar
    with gpu.require_backend(gpu_backend):
        assert list(isa.decode_control_flow_range(binary, base, end)) == cpu_control
    with gpu.require_backend(gpu_backend):
        assert list(isa.iter_pointer_references(binary, base, end, targets)) == cpu_pointers
    assert (end - 6, 0x12345678) in cpu_pointers

    def fail(*args, **kwargs):
        raise gpu.BackendError("simulated x86 GPU launch failure")

    monkeypatch.setattr(gpu.Device, "decode_range", fail)
    monkeypatch.setattr(gpu.Device, "scan_pointers", fail)
    assert list(isa.decode_range(binary, base, end)) == scalar
    assert list(isa.decode_control_flow_range(binary, base, end)) == cpu_control
    assert list(isa.iter_pointer_references(binary, base, end, targets)) == cpu_pointers


def test_x86_32_gpu_stack_slots_match_cpu(gpu_backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    isa = create_isa("x86")
    cases = [
        ("894424fc 8b4424fc c3", True),   # The full four-byte slot is overwritten.
        ("0f784424fc 8b4424fc c3", False),  # VMREAD can fail without writing.
        ("0fc77c24f8 8b4424fc c3", True),   # VMPTRST writes a full qword even in IA-32.
        ("66894424fc 8b4424fc c3", False),  # A partial store leaves the slot live.
        ("8b4424f8 c3", True),           # Four bytes immediately below the slot.
        ("8b4424fc c3", False),          # Reads the slot before any write.
        ("83ec04 58 c3", False),         # POP reads the slot after SUB.
        ("b8fb000000 c3", True),         # FB inside an immediate.
        ("0fb403 c3", True),             # LFS leaves the stack segment alone.
    ]
    # Whole-function barriers must be rejected before dispatch to the device.
    blocked = [("66fb 90 c3", False), ("0fb203 c3", False), ("0f01d4 c3", False)]  # STI, LSS, VMFUNC
    functions = []
    sites = []
    for index, (suffix, expected) in enumerate(cases + blocked):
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
    assert check(sites * 4) == [verdict for _, verdict in cases + blocked] * 4
    assert observed == [verdict for _, verdict in cases] * 4


@pytest.mark.parametrize("name", ["x86", "x86_64"])
@pytest.mark.parametrize("suffix", ["ddb424f8ffffff", "d9bc24f8ffffff", "d9b424f8ffffff", "ddbc24f8ffffff",
                                    "dbe2", "dbe3", "dfe0"])
def test_x86_wait_instruction_boundaries(gpu_backend: str, name: str, suffix: str) -> None:
    """SDM vol. 2 WAIT. Only an unprefixed 9B and a complete FN* form a pair."""
    isa = create_isa(name)
    start = 0x1000
    raw = bytes.fromhex(suffix)
    for data, size in (
        (b"\x9b" + raw[:-1], 1), (b"\x9b" + raw, 1 + len(raw)),
        (b"\x67\x9b" + raw, 2), (raw, len(raw)), (raw[:-1], 0),
    ):
        image = _ImageBinary(data, start)
        flow = DecodedFlow(start, size, InstructionType.ARITHMETIC, (Address.absolute(start + size),))
        with gpu.require_backend(gpu_backend):
            assert list(isa.decode_range(image, start, start + 1)) == [flow if size else None], data.hex()
        with gpu.require_backend(gpu_backend):
            assert not list(isa.decode_control_flow_range(image, start, start + 1))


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
    (0, "eb f0", (1 << 64) - 14),
    (0x10, "eb de", (1 << 64) - 16),
    ((1 << 63) - 32, "eb 20", (1 << 63) + 2),
])
def test_x86_relative_targets_across_signed_limits(
    gpu_backend: str, base: int, branch: str, target: int,
) -> None:
    # Absolute targets use unsigned RIP, including a borrow through zero.
    image = _ImageBinary(bytes.fromhex(branch), base)
    isa = X86_64ISA()
    expected = DecodedFlow(base, 2, InstructionType.BRANCH, (Address.absolute(target),))
    assert _cpu_flow(isa, image, base) == expected
    with gpu.require_backend(gpu_backend):
        assert list(isa.decode_range(image, base, base + 1)) == [expected]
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
    # DDI 0403E.e A7.7. The initial MVE pattern is unavailable on M3.
    # At each halfword start use the standalone LDR, CBZ, CMP, ADD or
    # literal LDR interpretation, with CBZ using PC+4 + i:imm5:0.
    absolute = Address.absolute
    expected = [None] * len(image.data)
    for pc in (0x1002, 0x1006, 0x1008):
        expected[pc - image.base] = DecodedFlow(pc, 2, InstructionType.ARITHMETIC, (absolute(pc + 2),))
    expected[4] = DecodedFlow(0x1004, 2, InstructionType.BRANCH, (absolute(0x1058), absolute(0x1006)))
    expected[10] = DecodedFlow(0x100a, 2, InstructionType.PC_RELATIVE, (absolute(0x100c),))
    assert [_cpu_flow(create_isa("cortex_m3"), image, pc) for pc in range(image.base, end)] == expected
    with gpu.require_backend(gpu_backend):
        assert list(isa.decode_range(image, image.base, end)) == expected


def test_arm_state_gpu_flow_and_pointers(tmp_path, gpu_backend):
    data = assemble_thumb(tmp_path, ".arm\nb .+64\nbl .-16\nbne .+12\n.word 0xffffffff\n.word 0x1040\n", "cortex-a9")
    image = _ImageBinary(data, 0x1000)
    isa = create_isa("armv7a")
    start, end = 0xFFF, 0x1017
    # DDI 0406C.c A8.8. The assembly uses dot-relative operands.
    # 0xffffffff is unallocated. The pointer word is ANDEQ at +16.
    absolute = Address.absolute
    expected = [None] * (end - start)
    expected[1] = DecodedFlow(0x1000, 4, InstructionType.BRANCH, (absolute(0x1040),))
    expected[5] = DecodedFlow(0x1004, 4, InstructionType.CALL, (absolute(0xff4), absolute(0x1008)))
    expected[9] = DecodedFlow(0x1008, 4, InstructionType.BRANCH, (absolute(0x1014), absolute(0x100c)))
    expected[17] = DecodedFlow(0x1010, 4, InstructionType.ARITHMETIC, (absolute(0x1014),))
    assert list(ISA.decode_range(isa, image, start, end)) == expected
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
    # DDI 0406C.c A8.8.18. A32 uses PC+8, Thumb uses PC+4 plus four.
    expected = [DecodedFlow(base, len(bytes.fromhex(branch)), InstructionType.BRANCH, (Address.absolute(target),))]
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
    if name == "armv7a":
        assert expected == [None, *arm_branches(image.base)]
    else:
        for pc, flow in riscv_parcels(int(name[-2:]), image.base):
            assert expected[pc - start] == flow, hex(pc)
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
    expected = riscv_overlaps(int(name[-2:]), arch, start)
    assert list(ISA.decode_range(isa, image, start, end)) == expected
    targets = set(range(start, end + 1, 2))
    # The JAL x0 is the only direct transfer targeting the scanned range.
    references = [] if arch == "i" else [(start + 26, start + 30)]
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
    expected = [None] * 6
    if name == "riscv64":
        # JAL ra,+8, an overlapping C.ADDI4SPN and C.J +0 (C 2.0).
        expected[0] = DecodedFlow(start, 4, InstructionType.CALL,
                                  (Address.absolute(start + 8), Address.absolute(start + 4)))
        expected[2] = DecodedFlow(start + 2, 2, InstructionType.ARITHMETIC, (Address.absolute(start + 4),))
        expected[4] = DecodedFlow(start + 4, 2, InstructionType.BRANCH, (Address.absolute(start + 4),))
    assert list(ISA.decode_range(isa, image, start, start + 6)) == expected
    with gpu.require_backend("vulkan"):
        assert list(isa.decode_range(image, start, start + 6)) == expected
    assert vulkan_kernels == ["decodeRiscv"]


@pytest.mark.parametrize("name", ["armv7a", "riscv32", "riscv64"])
def test_vulkan_direct_flows_without_scalar_decode(
    name: str, vulkan_kernels: list[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    isa = create_isa(name)
    base = 0xfffffffc
    if name == "armv7a":
        # A32 B/BL/BLX immediate. PC+8 wraps to 4. H selects bit one.
        cases = {
            "000000ea": (InstructionType.BRANCH, (4,)),
            "0000001a": (InstructionType.BRANCH, (4, 0)),
            "ffffffeb": (InstructionType.CALL, (0, 0)),
            "000000fa": (InstructionType.CALL, (4, 0)),
            "000000fb": (InstructionType.CALL, (6, 0)),
        }
    else:
        # RV32I §1.1.5 and C 2.0. JALR clears bit zero. A JAL to its
        # own continuation has only one successor per ir.md.
        mask = (1 << (32 if name == "riscv32" else 64)) - 1
        after = (base + 4) & mask
        cases = {
            "01a0": (InstructionType.BRANCH, (base,)),
            "01c0": (InstructionType.BRANCH, (base, base + 2)),
            "63040000": (InstructionType.BRANCH, ((base + 8) & mask, after)),
            "ef024000": (InstructionType.CALL, (after,)),
            "e700d0ff": (InstructionType.CALL_INDIRECT, (-4 & mask, after)),
            "17050000": (InstructionType.PC_RELATIVE, (after,)),
        }
        if name == "riscv32":
            cases["8525"] = (InstructionType.CALL, ((base + 0x660) & mask, base + 2))

    def unexpected(data, address):
        pytest.fail(f"deferred {data.hex()} at {address:#x}")

    monkeypatch.setattr(isa, "_decode" if name == "armv7a" else "_resolve", unexpected)
    for encoding, (kind, targets) in cases.items():
        image = _ImageBinary(bytes.fromhex(encoding), base)
        expected = DecodedFlow(base, len(image.data), kind, tuple(Address.absolute(pc) for pc in targets))
        with gpu.require_backend("vulkan"):
            assert list(isa.decode_control_flow_range(image, base, base + 1)) == [expected]
    assert len(vulkan_kernels) == len(cases)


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
    # A32 BNE +0 uses PC+8. RV BEQ x0,x0,+8 has the same two successors.
    # Both upper RV parcels are zero, reserved by C.ADDI4SPN.
    mask = (1 << (64 if name == "riscv64" else 32)) - 1
    branches = [
        DecodedFlow(pc, 4, InstructionType.BRANCH, (Address.absolute((pc + 8) & mask),
                                                   Address.absolute((pc + 4) & mask)))
        for pc in (base, base + 4, base + 12)
    ]
    if method == "iter_control_flow_references":
        args += ({base + 8, base + 12, 4, 0x100000004},)
        kernel = scan
        expected = [(base, base + 8), (base + 4, base + 12), (base + 4, base + 8),
                    (base + 12, (base + 20) & mask)]
    elif method == "decode_control_flow_range":
        expected = branches
    else:
        expected = [None] * 14
        for branch in branches:
            expected[branch.address - (base - 1)] = branch
    read = getattr(isa, method)
    with monkeypatch.context() as cpu:
        cpu.setattr(gpu, "available", lambda: False)
        assert list(read(*args)) == expected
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
