"""Intel SDM vol. 2A §§2.6–7, EVEX prefixes, immediate fields, masking and SAE."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
import subprocess

import pytest

from ir import Address, InstructionType
from isa import create_isa
from isa.sleigher import SlaSpec
from isa.x86_64.isa import X86ISA
from test.isa.manual_cases import BASE, Expectation, check_encoding, check_prefixes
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


# SDM vol. 2A Tables 2-30 and 2-49/50. The pp field inside EVEX
# selects the mandatory prefix. A legacy 66H cannot supply a missing
# pp=01 for VPCOMPRESSB or VPACKSSWB, or duplicate an encoded prefix.
INVALID_EVEX = (
    "6662f27c086303", "6662f17c0863c1",
    "f362f16c08580b", "6662f1ed08580b", "f362f16e08580b", "f262f1ef08580b",
    "666662f16c08580b", "66676662f17d086303", "666762f27c086303",
)

# Vol. 2A ADDPS, ADDPD, ADDSS and ADDSD. XMM1 <- XMM2 + [r/m=011].
# The four values of pp are none, 66H, F3H and F2H in that order.
ADDS = (
    ("VADDPS", "62f16c08", "c5e8", 16), ("VADDPD", "62f1ed08", "c5e9", 16),
    ("VADDSS", "62f16e08", "c5ea", 4), ("VADDSD", "62f1ef08", "c5eb", 8),
)


def invalid_evex_bytes(bits: int) -> list[bytes]:
    """SDM vol. 2A §2.7. A preceding REX, F2, F3 or 66 causes #UD."""
    prefixes = ["66", "f2", "f3", "6666", "666766", "6466", "6566", "6764f2", "6765f3", "f266", "66f3"]
    if bits == 64:
        prefixes.extend(f"{rex:02x}" for rex in range(0x40, 0x50))
    invalid = [*INVALID_EVEX, *(p + evex + "580b" for p in prefixes for _, evex, _, _ in ADDS)]
    return [bytes.fromhex(raw) for raw in dict.fromkeys(invalid)]


def vector_prefixes(bits: int) -> Iterator[tuple[str, Expectation, int]]:
    """Legal EVEX and VEX analogues, with SDM Tables 2-1 and 2-2 addressing."""
    yield "VPACKSSWB", Expectation(
        bytes.fromhex("62f17d0863c1"), InstructionType.ARITHMETIC, "+", "=", "ZMM0,ZMM1", "ZMM0",
    ), 0
    prefixes = ["", "64", "65", "67"]
    if bits == 64:
        prefixes.extend(("6467", "6765"))
    for prefix in prefixes:
        address = {"EBX" if bits == 32 else "RBX"}
        if bits == 32 and prefix == "67":
            address = {"EBP", "EDI", "SS"}  # [BP+DI]
        for segment, name in (("64", "FS"), ("65", "GS")):
            if segment in prefix:
                address.update((name, name + "_OFFSET"))
        yield "VPCOMPRESSB", Expectation(
            bytes.fromhex(prefix + "62f27d086303"), InstructionType.ARITHMETIC, "+", "=",
            ",".join(sorted(address | {"ZMM0"})), "ram",
        ), 16
        for name, evex, vex, width in ADDS:
            for encoding in (evex, vex):
                yield name, Expectation(
                    bytes.fromhex(prefix + encoding + "580b"), InstructionType.ARITHMETIC, "+", "=",
                    ",".join(sorted(address | {"ZMM2", "MXCSR", "ram"})), "MXCSR,ZMM1",
                ), width


@pytest.mark.parametrize("raw", INVALID_EVEX)
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Ghidra 12.2 accepts legacy prefixes before EVEX")
def test_stock_evex_prefix(isa: X86ISA, upstream: SlaSpec, raw: str) -> None:
    assert upstream.resolve(bytes.fromhex(raw), isa._sleigher.context) is None


@pytest.mark.parametrize("bits,raw", [
    (bits, data.hex()) for bits in (32, 64) for data in invalid_evex_bytes(bits)
])
def test_invalid_evex_prefix(bits: int, raw: str) -> None:
    decoder = create_isa("x86" if bits == 32 else "x86_64")
    data = bytes.fromhex(raw)
    image = Image(data, BASE)
    check_prefixes(decoder, raw, data)
    for decode in (decoder.disassemble, decoder.decode_flows):
        with pytest.raises(ValueError, match="cannot decode"):
            decode(image, BASE)
    assert list(decoder.decode_range(image, BASE, BASE + 1)) == [None]


def test_legal_vector_prefixes(isa: X86ISA) -> None:
    for label, case, width in vector_prefixes(32 if isa.name == "x86" else 64):
        check_encoding(isa, label, case.data, case)
        check_prefixes(isa, label, case.data)
        item = isa.disassemble(Image(case.data, BASE), BASE)
        assert isa._mnemonic(item) == label
        assert [s.size for s in (*item.depends_on, *item.modifies) if s.name == "ram"] == ([width] if width else [])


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
        reads = {"ZMM2", "ZMM3"}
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
    assert {s.name for s in instruction.modifies} == {"ZMM1", "MXCSR"}
    assert {s.name for s in instruction.depends_on} == reads | {"MXCSR"}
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
    assert {s.name for s in item.depends_on} == {"ZMM2"}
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
