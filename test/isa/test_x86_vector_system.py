"""Intel SDM vol. 2A §§2.3, 2.7, GFNI, system instructions and vol. 2D ch. 8."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
import subprocess

import pytest

from binary.raw import RawBinary, Region
from ir import InstructionType as Kind
from isa import create_isa
from test.isa.intel_encodings import TARGETS
from test.isa.intel_extensions import state_names
from test.isa.intel_operands import native
from test.isa.intel_vector_system import PHI, invalid_fields, reserved_vex, system_cases, vector_cases
from test.isa.manual_cases import BASE, Expectation, Image, check_encoding, check_placements, check_prefixes


@pytest.mark.parametrize("bits", TARGETS)
def test_supplement_assembly(bits: int, tmp_path: Path) -> None:
    rows = [*system_cases(bits), *vector_cases(bits)]
    names = {label.removeprefix("{evex} ").split()[0] for label, _ in rows}
    assert len(names) == (13 if bits == 32 else 14)
    check_placements((case for _, case in rows), (46 if bits == 32 else 47, 0 if bits == 32 else 12, 1))
    lines, expected = [f"bits {bits}"], bytearray()
    for label, case in rows:
        lines.append(label)
        expected.extend(case.data)
        if "[rel" in label:
            lines.append(label.replace(f"$+{64 + len(case.data)}", f"$+{32 + len(case.data)}"))
            expected.extend(bytes.fromhex(case.relocation))
    src, out = tmp_path / "supplement.asm", tmp_path / "supplement.bin"
    src.write_text("\n".join(lines) + "\n")
    subprocess.run(["nasm", "-Werror", "-f", "bin", src, "-o", out], check=True)
    assert out.read_bytes() == expected


@pytest.mark.parametrize("bits,label,case", [
    (bits, label, case) for bits in TARGETS for label, case in (*system_cases(bits), *vector_cases(bits))
], ids=lambda x: x.data.hex() if isinstance(x, Expectation) else None)
def test_supplement(bits: int, label: str, case: Expectation) -> None:
    isa = create_isa(TARGETS[bits])
    raw = case.data
    name = label.removeprefix("{evex} ").split()[0]
    check_encoding(isa, label, raw, case)
    check_prefixes(isa, label, raw)
    image = Image(raw + b"\xc3", BASE)
    item = isa.disassemble(image, BASE)
    assert isa._mnemonic(item) == name
    assert item.original_data == raw and isa.decode_flows(image, BASE).length == len(raw)
    if "[" in label:
        width = 64 if "zmm" in label and name not in PHI else 32 if "ymm" in label else 16
        assert [s.size for s in item.depends_on if s.name == "ram" and s.size > 1] == [width]
    if not name.startswith(("V", "GF")):
        for ins in (item, replace(item, modifies=[], depends_on=[])):
            assert not isa.can_reorder_across(ins)
            assert not isa.is_outlinable(ins)
        assert isa._blocks_outlining(item) == (name == "WRMSRNS")


@pytest.mark.parametrize("label,case", [(s, c) for s, c in vector_cases(64) if "[rel" in s])
def test_relative_vector(label: str, case: Expectation, tmp_path: Path) -> None:
    isa = create_isa("x86_64")
    head = case.data[:-4]
    pc = BASE + (1 << 32)
    for prefix in (b"", b"\x67"):
        raw = prefix + case.data
        target = (BASE if prefix else pc) + len(raw) + 64
        path = tmp_path / "memory"
        path.write_bytes(raw + b"\xc3")
        binary = RawBinary(path, [Region(pc, 0, len(raw) + 1, 5)])
        assert list(isa.iter_rip_references(binary, pc, pc + 1, {target, target + 1})) == [(pc, target)]
        for delta, disp, beyond in ((64 + 2**31, "00000080", 1), (65 - 2**31, "ffffff7f", -1)):
            boundary = replace(case, data=raw, move=delta, relocation=(prefix + head).hex() + disp)
            check_encoding(isa, label, raw, boundary, origin=pc, rejected=[] if prefix else [pc + delta + beyond])
            if prefix:
                wrapped = "ffffff7f" if beyond == 1 else "00000080"
                check_encoding(isa, label, raw, replace(boundary, move=delta + beyond,
                                                       relocation=(prefix + head).hex() + wrapped), origin=pc)


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("name,opcode", PHI.items())
def test_phi_source_block(bits: int, name: str, opcode: str) -> None:
    isa = create_isa(TARGETS[bits])
    for source in range(16 if bits == 32 else 32):
        # SDM vol. 2D ch. 8. The containing four-register group is aligned down.
        length = 0 if name.endswith("SS") else 0x40
        prefix = bytes((0x62, 0xf2, 0x7f ^ ((source & 15) << 3), length | (0 if source & 16 else 8)))
        data = prefix + bytes.fromhex(opcode + "0b")
        first = source & (4 if bits == 32 else 28)
        reads = {native(bits, "BX"), "ram", "ZMM1", *(f"ZMM{i}" for i in range(first, first + 4))}
        writes = {"ZMM1"}
        if name.startswith("V4"):
            reads.add("MXCSR")
            writes.add("MXCSR")
        check_encoding(isa, name, data, Expectation(data, Kind.ARITHMETIC, "+", "=", state_names(reads), state_names(writes)))


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("raw", ["c4e229cfcb", "c4e22dcfcb", "62f22d08cfcb", "62f22d28cfcb", "62f22d48cfcb"])
def test_gfni_source_extension(bits: int, raw: str) -> None:
    # SDM vol. 2A Tables 2-28 and 2-41. IA-32 ignores the high bit of a vector source.
    data = bytes.fromhex(raw)
    reads = state_names({"ZMM2" if bits == 32 else "ZMM10", "ZMM3"})
    check_encoding(create_isa(TARGETS[bits]), "VGF2P8MULB", data,
                   Expectation(data, Kind.ARITHMETIC, "+", "=", reads, "ZMM1"))


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("cases", [invalid_fields, reserved_vex])
def test_bad_operands(bits: int, cases: Callable[[int], Iterator[bytes]]) -> None:
    isa = create_isa(TARGETS[bits])
    for data in cases(bits):
        for decode in (isa.disassemble, isa.decode_flows):
            try:
                decode(Image(data, BASE), BASE)
            except ValueError:
                continue
            pytest.fail(f"{bits}-bit {decode.__name__} accepted {data.hex()}")


@pytest.mark.parametrize("bits", TARGETS)
def test_prefix_neighbors(bits: int) -> None:
    """NP and F3 select different system operations. C5 can also start LDS."""
    isa = create_isa(TARGETS[bits])
    for raw, name in (("0f01ee", "RDPKRU"), ("0f09", "WBINVD"), ("0f01e8", "SERIALIZE"),
                      ("c5f877", "VZEROUPPER"), ("c4e17877", "VZEROUPPER"),
                      ("c5ea10cb", "VMOVSS"), ("c5fa100b", "VMOVSS"),
                      ("660f3acfcb03", "GF2P8AFFINEINVQB")):
        data = bytes.fromhex(raw)
        item = isa.disassemble(Image(data, BASE), BASE)
        assert item.original_data == data and isa._mnemonic(item) == name
        assert isa.can_encode(item, BASE + 32)
        assert isa.relocate_instruction(item, BASE + 32).original_data == data
    if bits == 32:
        data = bytes.fromhex("c5b077000000")
        assert isa._mnemonic(isa.disassemble(Image(data, BASE), BASE)) == "LDS"
    else:
        data = bytes.fromhex("f20f01c6")
        item = isa.disassemble(Image(data, BASE), BASE)
        assert isa._mnemonic(item) == "RDMSRLIST"
        assert not isa._changes_fetch(data)
        data = bytes.fromhex("f30f01c6")
        item = isa.disassemble(Image(data, BASE), BASE)
        assert isa._mnemonic(item) == "WRMSRLIST"
        assert not isa.can_encode(item, BASE + 32)
        assert isa._blocks_outlining(item)
