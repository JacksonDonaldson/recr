"""EVEX instructions requiring local corrections to stock Ghidra."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from ir import Address, InstructionType
from isa import create_isa
from isa.sleigher import SlaSpec
from isa.x86_64.isa import X86ISA
from test.isa.test_x86_32_isa import Image

EVEX = {
    "vgetmantsd": "62f3ed0827cb01",
    "vgetmantss": "62f36d0827cb01",
    "vreducesd": "62f3ed0857cb01",
    "vreducess": "62f36d0857cb01",
    "vrndscaless": "62f36d080acb01",
}


@pytest.fixture(scope="module", params=["x86", "x86_64"])
def isa(request: pytest.FixtureRequest) -> X86ISA:
    return create_isa(request.param)


@pytest.fixture(scope="module")
def upstream(isa: X86ISA) -> SlaSpec:
    path = isa._sleigher.spec.path
    return SlaSpec(path.with_name("x86.sla" if isa.name == "x86" else "x86-64.sla"))


@pytest.mark.parametrize("mnemonic", EVEX)
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Ghidra 12.2 omits the EVEX imm8")
def test_pinned_sleigh_evex_length(isa: X86ISA, upstream: SlaSpec, mnemonic: str) -> None:
    data = bytes.fromhex(EVEX[mnemonic])
    resolved = upstream.resolve(data, isa._sleigher.context)
    assert resolved.length == len(data)


def assemble(tmp_path: Path, bits: int, origin: int, text: str) -> bytes:
    source, output = tmp_path / "case.asm", tmp_path / "case.bin"
    source.write_text(f"bits {bits}\norg {origin}\nvalue equ $$ + (0x5000 - {origin})\n{text}\n")
    subprocess.run(["nasm", "-f", "bin", source, "-o", output], check=True)
    return output.read_bytes()


@pytest.mark.parametrize("mnemonic", [*EVEX, "vrndscalesd"])
@pytest.mark.parametrize("memory", [False, True], ids=["register", "sib"])
def test_evex_immediate(isa: X86ISA, mnemonic: str, memory: bool, tmp_path: Path) -> None:
    bits = 32 if isa.name == "x86" else 64
    start, destination = 0x1000, 0x2000
    if memory:
        base, index = ("eax", "ecx") if bits == 32 else ("rax", "rcx")
        text = f"{mnemonic} xmm1{{k1}}, xmm2, [{base}+{index}*4+0x1234], 0xc3"
        reads = {"ZMM1", "ZMM2", "K1", base.upper(), index.upper(), "ram"}
    else:
        text = f"{mnemonic} xmm1, xmm2, xmm3, 1"
        reads = {"ZMM1", "ZMM2", "ZMM3"}
    data = assemble(tmp_path, bits, start, text)
    if not memory and mnemonic in EVEX:
        assert data == bytes.fromhex(EVEX[mnemonic])
    image = Image(data + b"\xc3", start)
    instruction = isa.disassemble(image, start)
    flow = isa.decode_flows(image, start)
    end = start + len(data)
    assert instruction.original_data == data
    assert instruction.length == flow.length == len(data)
    assert instruction.flows_to == list(flow.flows_to) == [Address.absolute(end)]
    assert isa.disassemble(image, end).type is InstructionType.RET
    assert {s.name for s in instruction.modifies} == {"ZMM1"}
    assert {s.name for s in instruction.depends_on} == reads
    for length in range(1, len(data)):
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError, match="cannot decode"):
                decode(Image(data[:length], start), start)
    assert isa.can_encode(instruction, destination)
    expected = assemble(tmp_path, bits, destination, text)
    relocated = isa.relocate_instruction(instruction, destination)
    assert relocated == isa.disassemble(Image(expected, destination), destination)


def test_evex_length_limit(isa: X86ISA) -> None:
    data = b"\x2e" * 3 + bytes.fromhex("62f3ed09278c8834120000c3")
    assert len(data) == 15
    for decode in (isa.disassemble, isa.decode_flows):
        assert decode(Image(data), 0x1000).length == 15
        with pytest.raises(ValueError, match="cannot decode"):
            decode(Image(b"\x2e" + data), 0x1000)


@pytest.mark.parametrize("mnemonic", EVEX)
def test_evex_rip_relative_imm8(x86_64_isa: X86ISA, mnemonic: str, tmp_path: Path) -> None:
    text = f"{mnemonic} xmm1, xmm2, [rel value], 0xa5"
    data = assemble(tmp_path, 64, 0x1000, text)
    instruction = x86_64_isa.disassemble(Image(data), 0x1000)
    assert instruction.original_data == data
    limit = 0x5000 + (1 << 31) - len(data)
    for destination in (0x2000, limit):
        assert x86_64_isa.can_encode(instruction, destination)
        moved = x86_64_isa.relocate_instruction(instruction, destination)
        assert moved.original_data == assemble(tmp_path, 64, destination, text)
        assert moved.flows_to == [Address.absolute(destination + len(data))]
    assert not x86_64_isa.can_encode(instruction, limit + 1)
    with pytest.raises(ValueError, match="cannot relocate"):
        x86_64_isa.relocate_instruction(instruction, limit + 1)


SAE = {
    "vexp2pd": "62f2fd18c8ca", "vexp2ps": "62f27d18c8ca",
    "vrcp28pd": "62f2fd18caca", "vrcp28ps": "62f27d18caca",
    "vrsqrt28pd": "62f2fd18ccca", "vrsqrt28ps": "62f27d18ccca",
}


@pytest.mark.parametrize("mnemonic", SAE)
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Ghidra 12.2 requires LL=2 even for SAE")
def test_stock_sae(isa: X86ISA, upstream: SlaSpec, mnemonic: str) -> None:
    assert upstream.resolve(bytes.fromhex(SAE[mnemonic]), isa._sleigher.context) is not None


@pytest.mark.parametrize("mnemonic", SAE)
def test_evex_sae(isa: X86ISA, mnemonic: str, tmp_path: Path) -> None:
    bits = 32 if isa.name == "x86" else 64
    data = assemble(tmp_path, bits, 0x1000, f"{mnemonic} zmm1, zmm2, {{sae}}")
    assert data.hex() == SAE[mnemonic]
    item = isa.disassemble(Image(data, 0x1000), 0x1000)
    assert isa._mnemonic(item).lower() == mnemonic
    assert {s.name for s in item.depends_on} == {"ZMM1", "ZMM2"}
    assert {s.name for s in item.modifies} == {"ZMM1"}
    # Without SAE this length is reserved. A memory operand at LL=0
    # cannot select a broadcast for these 512-bit-only instructions.
    invalid = [
        data[:3] + bytes([p2]) + data[4:] for p2 in (0x08, 0x10, 0x38, 0x98)
    ]
    invalid.extend((b"\xf0" + data, data[:-1] + b"\x0a", data[:2] + bytes([data[2] ^ 8]) + data[3:]))
    for raw in [*invalid, *(data[:n] for n in range(len(data)))]:
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(Image(raw, 0x1000), 0x1000)
