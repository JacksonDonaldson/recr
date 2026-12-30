"""Check instruction starts in device batches against architectural flow rules.

Separate parity tests cover arbitrary byte offsets, including the middle
of an instruction. Here every selected start has a manual expectation.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import pytest

import gpu
from ir import Address
from ir import InstructionType as Kind
from isa import create_isa
from isa.isa import DecodedFlow, ISA
from test.gpu.test_gpu_decode import _ImageBinary
from test.isa import intel_encodings, intel_manual, powerpc_manual, riscv_manual
from test.isa import riscv_assembly as rv
from test.isa import test_aarch64_manual as a64
from test.isa import test_arm_manual as arm
from test.isa import test_powerpc_manual as power
from test.isa import test_rip_relative as rip
from test.isa import test_riscv_extensions as rv_ext
from test.isa import test_x86_evex as evex
from test.isa import test_x86_memory as memory
from test.isa import test_x86_mmx as mmx
from test.isa import test_x86_system_moves as system
from test.isa.manual_cases import BASE, Expectation, lines


def _check(isa: ISA, backend: str, rows: Iterable[tuple[str, Expectation]], stride: int) -> None:
    # Keep IA-32 rel16 examples well inside the same 64 KiB window.
    # Word-align literal bases and keep Power ISA prefixes off the last
    # four bytes of a 64-byte block. Also include each independent fixup.
    data = bytearray()
    expected = []
    for label, case in rows:
        placements = [(case.data, 0)]
        if case.relocation not in ("fixed", "="):
            placements.append((bytes.fromhex(case.relocation), case.move))
        for raw, delta in placements:
            address = BASE + 0x100 + len(data)
            origin = address - delta
            if isa.name.startswith("ppc") and label.split()[0] in ("ba", "bla", "bca", "bcla"):
                origin = BASE  # AA=1 names the absolute address in the assembly.
            targets = case.flows(address, origin=origin)
            expected.append((label, DecodedFlow(address, len(raw), case.kind, targets)))
            assert len(raw) <= stride
            data.extend(raw.ljust(stride, b"\0"))
        if len(data) >= 32768:
            _scan(isa, backend, data, expected, stride)
            data, expected = bytearray(), []
    if data:
        _scan(isa, backend, data, expected, stride)


def _scan(isa: ISA, backend: str, data: bytearray, expected: list[tuple[str, DecodedFlow]], stride: int) -> None:
    base = expected[0][1].address
    image = _ImageBinary(bytes(data), base)
    end = base + len(data)
    with gpu.require_backend(backend):
        flows = list(isa.decode_range(image, base, end))
    assert len(flows) == len(data)
    for (label, wanted), actual in zip(expected, flows[::stride], strict=True):
        assert actual == wanted, label
    with gpu.require_backend(backend):
        controls = [flow for flow in isa.decode_control_flow_range(image, base, end)
                    if (flow.address - base) % stride == 0]
    assert controls == [flow for _, flow in expected if flow.type not in (Kind.NOP, Kind.ARITHMETIC)]


@pytest.mark.parametrize("bits", [32, 64])
def test_intel_manual_range(gpu_backend: str, bits: int) -> None:
    isa = create_isa(intel_encodings.TARGETS[bits])
    _check(isa, gpu_backend, intel_manual.inventory(bits).items(), 16)


@pytest.mark.parametrize("bits", [32, 64])
def test_intel_modrm_nops(gpu_backend: str, bits: int) -> None:
    _check(create_isa(intel_encodings.TARGETS[bits]), gpu_backend, rip.modrm_nops(bits), 16)


@pytest.mark.parametrize("bits", [32, 64])
def test_intel_mmx_registers(gpu_backend: str, bits: int) -> None:
    """SDM vol. 2B register transfers and invalid ModR/M memory alternatives."""
    isa = create_isa(intel_encodings.TARGETS[bits])
    _check(isa, gpu_backend, (case for name in mmx.TRANSFERS for case in mmx.transfers(bits, name)), 16)
    invalid = [raw for name in mmx.REGISTER_ONLY for raw in mmx.invalid_memory_forms(name)]
    data = b"".join(raw.ljust(16, b"\x90") for raw in invalid)
    with gpu.require_backend(gpu_backend):
        flows = list(isa.decode_range(_ImageBinary(data, BASE), BASE, BASE + len(data)))
    assert flows[::16] == [None] * len(invalid)


def test_intel_gpr_address_overrides(gpu_backend: str) -> None:
    isa = create_isa("x86_64")
    _check(isa, gpu_backend, [*memory.gpr_address_overrides(), *memory.movsxd_words()], 16)
    # SDM vol. 2A §2.1.1 reserves 67H with register-only operands.
    invalid = ["67" + raw for raw, *_ in memory.GPR_REGISTERS] + list(memory.INVALID_GPR_SELECTORS)
    data = b"".join(bytes.fromhex(raw).ljust(16, b"\x90") for raw in invalid)
    with gpu.require_backend(gpu_backend):
        flows = list(isa.decode_range(_ImageBinary(data, BASE), BASE, BASE + len(data)))
    assert flows[::16] == [None] * len(invalid)


@pytest.mark.parametrize("bits", [32, 64])
def test_intel_evex_prefixes(gpu_backend: str, bits: int) -> None:
    isa = create_isa(intel_encodings.TARGETS[bits])
    _check(isa, gpu_backend, ((label, case) for label, case, _ in evex.vector_prefixes(bits)), 16)
    invalid = evex.invalid_evex_bytes(bits)
    data = b"".join(raw.ljust(16, b"\x90") for raw in invalid)
    with gpu.require_backend(gpu_backend):
        flows = list(isa.decode_range(_ImageBinary(data, BASE), BASE, BASE + len(data)))
    assert flows[::16] == [None] * len(invalid)


@pytest.mark.parametrize("bits", [32, 64])
def test_intel_system_moves_on_device(gpu_backend: str, bits: int) -> None:
    """SDM vol. 2B pp. 4-40–44. Reserved selectors are invalid even at instruction starts."""
    isa = create_isa(intel_encodings.TARGETS[bits])
    for options in system.PREFIXES[bits]:
        data = bytearray()
        expected = []
        for opcode in range(0x20, 0x24):
            for raw, _, _, valid in system.system_moves(bits, opcode, *options):
                address = BASE + len(data)
                next_pc = Address.absolute(address + len(raw))
                expected.append(DecodedFlow(address, len(raw), Kind.ARITHMETIC, (next_pc,)) if valid else None)
                data.extend(raw.ljust(16, b"\x90"))
        image = _ImageBinary(bytes(data), BASE)
        with gpu.require_backend(gpu_backend):
            flows = list(isa.decode_range(image, BASE, BASE + len(data)))
        assert flows[::16] == expected, options


@pytest.mark.parametrize("profile", arm.PROFILES)
def test_arm_manual_range(gpu_backend: str, profile: str, tmp_path: Path) -> None:
    rows = ((label, case) for label, case, _ in arm.assembled_cases(tmp_path, profile))
    _check(create_isa(arm.PROFILES[profile][0]), gpu_backend, rows, 4)


def test_aarch64_manual_range(gpu_backend: str, tmp_path: Path) -> None:
    original = set(a64.INDEX)
    rows = a64.INDEX + [r for r in a64.condition_variants() if r not in original]
    _check(create_isa("aarch64"), gpu_backend, a64.assembled_cases(tmp_path, rows), 4)


@pytest.mark.parametrize("bits", [32, 64])
def test_riscv_manual_range(gpu_backend: str, bits: int, tmp_path: Path) -> None:
    if gpu_backend != "vulkan":
        pytest.skip("RISC-V instruction range decoding on the device requires Vulkan")
    _check(create_isa(f"riscv{bits}"), gpu_backend, rv.assembled_cases(tmp_path, bits), 4)
    profiles = defaultdict(list)
    for arch, asm, pin in rv_ext._examples(bits):
        for label, data in riscv_manual.extension_variants(asm, pin):
            case = riscv_manual.extension_case(bits, arch, label, data)
            profiles[arch].append((label, case))
    for arch, cases in profiles.items():
        isa = create_isa(f"riscv{bits}", march=f"rv{bits}{arch}")
        _check(isa, gpu_backend, cases, 4)


@pytest.mark.parametrize("target", ["ppc32", "ppc64", "ppc64le"])
def test_powerpc_manual_range(gpu_backend: str, target: str) -> None:
    if gpu_backend != "vulkan":
        pytest.skip("PowerPC instruction range decoding on the device requires Vulkan")
    cases = []
    for line in lines("power31.txt"):
        _, _, width, raw, asm = line.split(maxsplit=4)
        if width == "both" or target != "ppc32":
            cases.append((asm, powerpc_manual.expectation(asm, raw, target)))
    for row in power.INDEX:
        if not row.wide or target != "ppc32":
            cases.append((row.assembly, powerpc_manual.expectation(
                row.assembly, power.WORDS[row.key], target, move=32,
            )))
    _check(create_isa(target), gpu_backend, cases, 8)
