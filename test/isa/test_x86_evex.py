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
from test.isa.intel_encodings import pins, rows_for
from test.isa.manual_cases import BASE, Expectation, check_encoding, check_placements, check_prefixes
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


def store_variants(bits: int) -> Iterator[tuple[str, str, Expectation, int]]:
    """Intel SDM vol. 2, VPCOMPRESS[BWDQ] and VMOVS[HSD], store opcodes."""
    base = "ebx" if bits == 32 else "rbx"
    # Map, W/vvvv/pp for register and memory destinations, opcode, scalar size.
    encodings = (
        ("VPCOMPRESSB", "f2", "7d", "7d", "63", 0),
        ("VPCOMPRESSW", "f2", "fd", "fd", "63", 0),
        ("VPCOMPRESSD", "f2", "7d", "7d", "8b", 0),
        ("VPCOMPRESSQ", "f2", "fd", "fd", "8b", 0),
        ("VMOVSH", "f5", "6e", "7e", "11", 2),
        ("VMOVSS", "f1", "6e", "7e", "11", 4),
        ("VMOVSD", "f1", "ef", "ff", "11", 8),
    )
    for name, opcode_map, reg, mem, opcode, scalar in encodings:
        for ll, vector in enumerate(("xmm",) if scalar else ("xmm", "ymm", "zmm")):
            for mask, p2 in (("", 8), ("{k1}", 9), ("{k1}{z}", 0x89)):
                reads = {"ZMM0", "K1"} if mask else {"ZMM0"}
                for memory in (False, True):
                    if memory and p2 & 128:
                        continue
                    inputs = reads.copy()
                    if memory:
                        inputs.add(base.upper())
                        operands = f"[{base}]{mask}, {vector}0"
                    else:
                        if p2 == 9:
                            inputs.add("ZMM1")
                        if scalar:
                            inputs.add("ZMM2")
                        operands = f"{vector}1{mask}, " + ("xmm2, " if scalar else "") + vector + "0"
                    raw = bytes.fromhex(f"62{opcode_map}{mem if memory else reg}{p2 | ll << 5:02x}{opcode}"
                                        + ("03" if memory else "c1"))
                    case = Expectation(raw, InstructionType.ARITHMETIC, "+", "=", ",".join(sorted(inputs)),
                                       "ram" if memory else "ZMM1")
                    yield name, f"{{evex}} {{store}} {name} {operands}", case, (scalar or 16 << ll) if memory else 0


def reserved_evex_fields(bits: int) -> Iterator[tuple[str, bytes]]:
    """SDM 325383-064US p. 3-4 and Table 2-35. Flip one reserved bit at a time."""
    indexed = pins(bits)
    forms = []
    for row in rows_for(bits):
        # NDS, NDD and DDS use vvvv. VSIB has a separate V' index bit.
        if (not row.opcode.startswith("EVEX.") or row.opcode.split(".")[1] in {"NDS", "NDD", "DDS"}
                or "GATHER" in row.form or "SCATTER" in row.form):
            continue
        move = row.form.startswith(("VMOV", "VCOMPRESS", "VPCOMPRESS", "VEXPAND", "VPEXPAND", "VPMOV"))
        forms.append((row.key, indexed[row.key], True, move))
    assert len(forms) == (470 if bits == 32 else 484)
    for name, asm, case, width in store_variants(bits):
        # VMOVSH/SS/SD carry a third operand only in the register form.
        forms.append((asm, case.data, bool(width) or name.startswith("VPCOMPRESS"), True))
    for label, data, reserved, move in forms:
        if reserved:
            assert data[2] & 0x78 == 0x78 and data[3] & 8
            for offset, bit in ((2, 8), (2, 16), (2, 32), (2, 64), (3, 8)):
                yield label, data[:offset] + bytes([data[offset] ^ bit]) + data[offset + 1:]
        if move:
            assert not data[3] & 16
            yield label, data[:3] + bytes([data[3] | 16]) + data[4:]


def invalid_evex_bytes(bits: int) -> list[bytes]:
    """SDM vol. 2A §2.7. Check both the preceding prefixes and the embedded mask."""
    prefixes = ["66", "f2", "f3", "6666", "666766", "6466", "6566", "6764f2", "6765f3", "f266", "66f3"]
    if bits == 64:
        prefixes.extend(f"{rex:02x}" for rex in range(0x40, 0x50))
    invalid = [*INVALID_EVEX, *(p + evex + "580b" for p in prefixes for _, evex, _, _ in ADDS)]
    # SDM 253666-086US Table 2-42. Zeroing requires a nonzero mask and
    # a vector register destination. Include all pp values, memory sources,
    # embedded rounding, and examples from the 0F38 and 0F3A maps.
    invalid.extend((
        "62f17c8858c1", "62f17cf858c1", "62f27d8863c1", "62f36d8827cb01",
        "62f17c891103", "62f17ca91103", "62f1fdc92903", "62f17dc97f03", "62f27d896303", "62f37d891d0301",
        "62f17c89c2c100", "62f17d8974c1", "62f27e8929c1",
        # VPMOVB2M and VCOMISS do not have a writemask.
        "62f27e0929c1", "62f17c092fc1",
    ))
    invalid.extend(
        prefix + evex[:6] + "8858" + modrm
        for _, evex, _, _ in ADDS for prefix in ("", "64", "67") for modrm in ("cb", "0b")
    )
    for _, _, case, width in store_variants(bits):
        if width and case.data[3] & 7:
            invalid.append((case.data[:3] + bytes([case.data[3] | 128]) + case.data[4:]).hex())
    return [bytes.fromhex(raw) for raw in dict.fromkeys(invalid)]


def vector_prefixes(bits: int) -> Iterator[tuple[str, Expectation, int]]:
    """Legal EVEX and VEX analogues, with SDM Tables 2-1 and 2-2 addressing."""
    for name, _, case, width in store_variants(bits):
        yield name, case, width
    # Encoding XMM0 as the third operand gives the same vvvv/V' bits
    # as the reserved pattern on the memory form. ModR/M must distinguish
    # the two before a memory-only constructor can hide a register form.
    for name, prefix in (("VMOVSS", "f17e"), ("VMOVSD", "f1ff"), ("VMOVSH", "f57e")):
        for opcode in ("10cb", "11d9"):
            for p2, reads in (("08", "ZMM0,ZMM3"), ("09", "K1,ZMM0,ZMM1,ZMM3"), ("89", "K1,ZMM0,ZMM3")):
                yield name, Expectation(bytes.fromhex("62" + prefix + p2 + opcode),
                                        InstructionType.ARITHMETIC, "+", "=", reads, "ZMM1"), 0
    for mask in range(8):
        for zero in range(2 if mask else 1):
            p2 = 8 | mask | (zero << 7)
            reads = {"MXCSR", "ZMM2", "ZMM3"}
            if mask:
                reads.add(f"K{mask}")
                if not zero:
                    reads.add("ZMM1")
            yield "VADDPS", Expectation(
                bytes.fromhex(f"62f16c{p2:02x}58cb"), InstructionType.ARITHMETIC, "+", "=",
                ",".join(sorted(reads)), "MXCSR,ZMM1",
            ), 0
    # Store-direction opcodes can still zero an inactive register lane.
    yield "VMOVDQA32", Expectation(
        bytes.fromhex("62f17dc97fc1"), InstructionType.ARITHMETIC, "+", "=", "K1,ZMM0", "ZMM1",
    ), 0
    yield "VPCMPEQB", Expectation(
        bytes.fromhex("62f17d0974c1"), InstructionType.ARITHMETIC, "+", "=", "K1,ZMM0,ZMM1", "K0",
    ), 0
    yield "VPMOVB2M", Expectation(
        bytes.fromhex("62f27e0829c1"), InstructionType.ARITHMETIC, "+", "=", "ZMM1", "K0",
    ), 0
    if bits == 32:
        # 62 /r with Mod != 11 is BOUND, even if its disp32 resembles EVEX.z.
        yield "BOUND", Expectation(
            bytes.fromhex("62817c8858c1"), InstructionType.ARITHMETIC, "+", "=", "EAX,ECX,ram", "-",
        ), 8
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


def test_reserved_evex_fields(isa: X86ISA) -> None:
    for label, data in reserved_evex_fields(32 if isa.name == "x86" else 64):
        image = Image(data, BASE)
        assert list(isa.decode_range(image, BASE, BASE + 1)) == [None], (label, data.hex())
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError, match="cannot decode"):
                decode(image, BASE)


def test_store_encodings(isa: X86ISA, tmp_path: Path) -> None:
    """Force opcode 11 even when the assembler prefers the load direction."""
    bits = 32 if isa.name == "x86" else 64
    rows = list(store_variants(bits))
    assert len({name for name, *_ in rows}) == 7
    check_placements((case for _, _, case, _ in rows), (75, 0, 0))
    source = ".intel_syntax noprefix\n" + "".join(asm + "\n" for _, asm, _, _ in rows)
    obj, raw = tmp_path / "stores.o", tmp_path / "stores.bin"
    subprocess.run(["as", f"--{bits}", "-o", obj], text=True, input=source, check=True)
    subprocess.run(["objcopy", "-O", "binary", "-j", ".text", obj, raw], check=True)
    assert raw.read_bytes() == b"".join(case.data for _, _, case, _ in rows)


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
