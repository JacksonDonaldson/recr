"""Check each Intel table row in each applicable mode, including repeated labels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess

import pytest

from isa import create_isa
from isa.sleigher import SlaSpec
from isa.sleigher.x86_sleigher import DEFAULT_SPEC_PATH
from test.isa.manual_cases import BASE, Image, check_encoding, check_names, goldens, lines
from test.isa.test_intel_manual import FORMS


@dataclass(frozen=True)
class Row:
    number: int
    mode: str
    form: str
    opcode: str
    assembly: str

    @property
    def key(self) -> str:
        return f"{self.number}/{self.form.split()[0]}"


def _row(line: str) -> Row:
    label, opcode, assembly = line.split(" | ")
    number, mode, form = label.split(maxsplit=2)
    return Row(int(number), mode, form, opcode, assembly)


INDEX = [_row(line) for line in lines("intel.txt")]
TARGETS = {32: "x86", 64: "x86_64"}


def _rows(bits: int) -> list[Row]:
    return [row for row in INDEX if row.mode in ("both", str(bits))]


def test_intel_mode_index() -> None:
    for bits, entries, labels, encodings, forms in (
        (32, 1290, 3202, 3244, 8811), (64, 1304, 3399, 3531, 9421),
    ):
        rows = _rows(bits)
        expected = goldens(TARGETS[bits])
        keys = {row.key for row in rows}
        for row in rows:
            if "/m" in row.form:
                memory = "[@" in row.assembly or row.number == 1216
                keys.add(row.key + ("/reg" if memory else "/mem"))
            if "{k" in row.form and "{k1}" not in row.assembly:
                keys.add(row.key + "/mask")
            if "{z}" in row.form:
                keys.add(row.key + "/zero")
            if "{sae}" in row.form:
                keys.add(row.key + "/sae")
            if "{er}" in row.form:
                keys.update(row.key + "/" + mode for mode in ("rn", "rd", "ru", "rz"))
            if "bcst" in row.form:
                keys.add(row.key + "/bcst")
        check_names(keys, set(expected))
        assert len(keys) == forms
        assert len({row.form.split()[0] for row in rows}) == entries
        assert len({row.form for row in rows}) == labels
        assert len(rows) == encodings
    assert [row.number for row in INDEX] == list(range(2, 3628))
    check_names({row.form for row in _rows(64) if row.number <= 3596}, set(FORMS) | {"LAHF", "SAHF"})
    # Account for the two spurious 32-bit validity flags in the transcription.
    assert {row.form for row in INDEX if row.number in (1594, 3592) and row.mode == "64"} == {
        "VPEXTRQ r64/m64,xmm2,imm8", "XSAVEOPT64 mem",
    }


@pytest.mark.parametrize("bits", TARGETS)
def test_intel_conditions(bits: int) -> None:
    # The CSV truncates the ends of all three tables. Check the complete
    # condition field independently, including synonymous spellings.
    aliases = "O NO B,C,NAE AE,NB,NC E,Z NE,NZ BE,NA A,NBE S NS P,PE NP,PO L,NGE GE,NL LE,NG G,NLE"
    expected = goldens(TARGETS[bits])
    table = {(r.form, r.opcode.startswith("REX +")): expected[r.key].data for r in _rows(bits)}
    for cc, group in enumerate(aliases.split()):
        for name in group.split(","):
            for width in ([16, 32] if bits == 32 else [16, 32, 64]):
                data = table[f"CMOV{name} r{width}, r/m{width}", False]
                assert data[-3:-1] == bytes([15, 0x40 + cc]), name
            for rex in ([False] if bits == 32 else [False, True]):
                data = table[f"SET{name} r/m8", rex]
                assert data[-3:-1] == bytes([15, 0x90 + cc]), name
            assert table[f"J{name} rel8", False][0] == 0x70 + cc, name
            for width in ([16, 32] if bits == 32 else [32]):
                data = table[f"J{name} rel{width}", False]
                assert data[-(width // 8 + 2):-(width // 8)] == bytes([15, 0x80 + cc]), name


def _check_opcode(row: Row, data: bytes) -> None:
    op = row.opcode.upper()
    if op.startswith(("VEX", "EVEX")):
        assert data[0] in ((0x62,) if op.startswith("EVEX") else (0xc4, 0xc5)), row
        i = {0x62: 4, 0xc4: 3, 0xc5: 2}[data[0]]
        assert data[i] == int(op.split()[1][:2], 16), row
        fields = op.split()[0].split(".")
        length = data[3] >> 5 & 3 if i == 4 else data[i - 1] >> 2 & 1
        for n, width in enumerate(("128", "256", "512")):
            if width in fields:
                assert length == n, row
        w = data[2] >> 7 if i != 2 else 0
        if "W0" in fields or "W1" in fields:
            assert f"W{w}" in fields, row
    elif "REX" in op:
        rex = next(b for b in data if b not in (0x66, 0xf2, 0xf3))
        assert 0x40 <= rex < 0x50, row
        if "REX.W" in op:
            assert rex & 8, row
        if "REX.R" in op:
            assert rex & 4, row


def _modrm_offset(data: bytes, bits: int) -> int:
    # Only called on the indexed r/m cases, all with a ModRM byte.
    i = 0
    while data[i] in (0x66, 0x67, 0xf2, 0xf3) or bits == 64 and 0x40 <= data[i] <= 0x4f:
        i += 1
    if data[i] in (0x62, 0xc4, 0xc5) and (bits == 64 or data[i + 1] >= 0xc0):
        return i + {0x62: 5, 0xc4: 4, 0xc5: 3}[data[i]]
    if data[i] == 0x0f:
        return i + (3 if data[i + 1] in (0x38, 0x3a) else 2)
    return i + 1


def _alternatives(bits: int, row: Row, data: bytes) -> dict[str, bytes]:
    if "/m" not in row.form:
        return {}
    # SDM vol. 2A, addressing forms. Use register 3 or [EBX]/[RBX],
    # preserving reg/opcode, immediate, and the exact opcode direction.
    i = _modrm_offset(data, bits)
    variant = bytearray(data)
    if data[i] < 0xc0:
        assert data[i] & 0xc7 == 3, row
        variant[i] |= 0xc0
        return {"reg": bytes(variant)}
    variant[i] = (data[i] & 0x38) | 3
    forms = {"mem": bytes(variant)}
    if "bcst" in row.form:
        assert data[0] == 0x62 and not data[3] & 0x10, row
        variant[3] |= 0x10
        forms["bcst"] = bytes(variant)
    return forms


def _decorators(row: Row, data: bytes, operands: dict[str, bytes]) -> dict[str, bytes]:
    if data[0] != 0x62 or not row.opcode.startswith("EVEX"):
        return {}

    def p2(raw: bytes, value: int) -> bytes:
        return raw[:3] + bytes([value]) + raw[4:]

    forms = {}
    if "{k" in row.form and data[3] & 7 == 0:
        forms["mask"] = p2(data, data[3] | 1)
    if "{z}" in row.form:
        # Zeroing requires a register destination, including store-direction
        # encodings whose first operand can also be a register.
        raw = operands["reg"] if "/m" in row.form.split(",")[0] and data[5] < 0xc0 else data
        forms["zero"] = p2(raw, raw[3] | 0x81)
    if "{sae}" in row.form or "{er}" in row.form:
        # With a register source, EVEX.b selects SAE or embedded rounding.
        # In the latter case L'L encodes RC in place of vector length.
        modes = ("sae",) if "{sae}" in row.form else ("rn", "rd", "ru", "rz")
        for rc, mode in enumerate(modes):
            forms[mode] = p2(data, (data[3] & 0x9f) | 0x10 | (rc << 5))
    return forms


def _verify_operands(path: Path, bits: int, examples: dict[str, bytes]) -> None:
    # Check that GNU binutils independently recognizes each alternate
    # encoding as a single instruction of exactly the expected length.
    path.write_bytes(b"".join(raw.ljust(16, b"\x90") for raw in examples.values()))
    machine = "i386" if bits == 32 else "i386:x86-64"
    listing = subprocess.check_output(
        ["objdump", "-b", "binary", "-m", machine, "--insn-width=16", "-D", "-Mintel", path], text=True,
    )
    records = {
        int(m[1], 16): (bytes.fromhex(m[2]), m[3])
        for m in re.finditer(r"^\s*([a-f0-9]+):\s*((?:[\da-f]{2} )+)\s*(.*)$", listing, re.M)
    }
    for i, (name, data) in enumerate(examples.items()):
        raw, text = records.get(16 * i, (None, "missing"))
        assert raw == data and "(bad)" not in text and ".byte" not in text, (name, text)


@pytest.mark.parametrize("bits", TARGETS)
def test_intel_manual_encodings(bits: int, tmp_path: Path) -> None:
    isa = create_isa(TARGETS[bits])
    expected = goldens(isa.name)
    rows = _rows(bits)
    # One length byte and up to 15 instruction bytes per slot. Relative
    # operands use NASM's $ so each case is independent of its slot number.
    source, output = tmp_path / "intel.asm", tmp_path / "intel.bin"
    program = [f"bits {bits}"]
    for row in rows:
        line = row.assembly.replace("@", "ebx" if bits == 32 else "rbx")
        if bits == 64 and "moffs" in row.form:
            line = line.replace("[0x", "[qword 0x")
        program.extend((f"db end{row.number} - $ - 1", line, f"end{row.number}:", "align 16, db 0"))
    source.write_text("\n".join(program) + "\n")
    subprocess.run(["nasm", "-f", "bin", source, "-o", output], check=True)
    data = output.read_bytes()
    assert len(data) == 16 * len(rows)
    alternatives = {}
    for i, row in enumerate(rows):
        slot = data[16 * i:16 * i + 16]
        raw = slot[1:1 + slot[0]]
        label = f"{row.number} {row.form} ({row.opcode})"
        _check_opcode(row, raw)
        check_encoding(isa, label, raw, expected[row.key])
        operands = _alternatives(bits, row, raw)
        operands.update(_decorators(row, raw, operands))
        for kind, alternate in operands.items():
            key = row.key + "/" + kind
            alternatives[key] = alternate
            check_encoding(isa, f"{label} {kind}", alternate, expected[key])
    _verify_operands(tmp_path / "alternatives.bin", bits, alternatives)


# All constructors added to stock Ghidra 12.2 by ia32.slaspec.
ADDITIONS = [
    row for row in _rows(32) if row.form.startswith(("CLFLUSHOPT ", "VSCATTERQ", "VPSCATTERQ"))
    or row.form.startswith("VSCATTERPF") and "vm64" in row.form
    or row.opcode.startswith("VEX") and row.form.startswith(("VFM", "VFNM", "VGATHERQ", "VPGATHERQ"))
]
EXAMPLES = goldens("x86")


@pytest.fixture(scope="module")
def upstream() -> SlaSpec:
    return SlaSpec(DEFAULT_SPEC_PATH.with_name("x86.sla"))


@pytest.mark.parametrize("row", ADDITIONS, ids=lambda r: r.key)
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Ghidra 12.2 omits these IA-32 constructors")
def test_stock_ia32_constructor(row: Row, upstream: SlaSpec) -> None:
    context = create_isa("x86")._sleigher.context
    assert upstream.resolve(EXAMPLES[row.key].data, context) is not None


def test_ia32_added_constructors() -> None:
    assert len(ADDITIONS) == 121
    isa = create_isa("x86")
    for row in ADDITIONS:
        data = EXAMPLES[row.key].data
        item = isa.disassemble(Image(data, BASE), BASE)
        assert isa._mnemonic(item).upper() == row.form.split()[0], row
        if row.form.startswith(("VFM", "VFNM")):
            assert {s.name for s in item.depends_on} == {"ZMM1", "ZMM2", "ZMM3"}, row
            assert {s.name for s in item.modifies} == {"ZMM1"}, row
            raw = EXAMPLES[row.key + "/mem"].data
            memory = isa.disassemble(Image(raw, BASE), BASE)
            assert {s.name for s in memory.depends_on} == {"EBX", "ZMM1", "ZMM2", "ram"}, row
            assert {s.name for s in memory.modifies} == {"ZMM1"}, row
        else:
            assert set(item.depends_on) == set(item.modifies) and "ram" in {s.name for s in item.modifies}, row
            assert not isa.is_outlinable(item) and not isa.can_encode(item, BASE + 32), row
        for n in range(len(data)):
            for decode in (isa.disassemble, isa.decode_flows):
                with pytest.raises(ValueError):
                    decode(Image(data[:n], BASE), BASE)


@pytest.mark.parametrize("raw", [
    "660faef8",  # CLFLUSHOPT with register operand
    "c4e2e9930ccb", "c4e2e9930cd3", "c4e2f1930cdb",  # gather registers must be distinct
    "c4e2a998cb", "c4e2a9930cdb",  # unavailable high vector registers
    "67c4e2e9930cdb", "6762f27d49c72cdb",  # VSIB requires a 32-bit effective address
    "c4e2e993cb", "c4e2e9930b",  # gather without VSIB
    "62f2fd09a1cb", "62f2fd09a10b",  # scatter without VSIB
    "62f2fd08a10cdb", "62f2fd89a10cdb", "62f2fd69a10cdb",  # k0, zeroing, reserved LL
    "62f2fd19a10cdb", "62f2f509a10cdb", "62f2fd01a10cdb",  # EVEX.b, vvvv, V'
    "f0660fae3b", "f0c4e2e998cb", "f0c4e2e9930cdb", "f062f2fd09a10cdb",  # LOCK
    # Both prefetch hints require LL=2 for single and double precision.
    "62f27d09c72cdb", "62f2fd09c72cdb", "62f27d09c734db", "62f2fd09c734db",
])
def test_ia32_invalid_operands(raw: str) -> None:
    isa = create_isa("x86")
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError):
            decode(Image(bytes.fromhex(raw), BASE), BASE)


@pytest.mark.parametrize("asm, encoding", [
    ("vfmadd132pd xmm1, xmm2, [ebx+esi*2+0x3412]", "c4e2e9988c7312340000"),
    ("vgatherqpd xmm1, [ebx+xmm3*8+0x3412], xmm2", "c4e2e9938cdb12340000"),
    ("vpscatterqq [ebx+xmm3*8+1016]{k1}, xmm1", "62f2fd09a14cdb7f"),
    ("clflushopt [ebx+esi*2+0x3412]", "660faebc7312340000"),
])
def test_ia32_sib_operands(tmp_path: Path, asm: str, encoding: str) -> None:
    isa = create_isa("x86")
    source, output = tmp_path / "sib.asm", tmp_path / "sib.bin"
    source.write_text("bits 32\n" + asm + "\n")
    subprocess.run(["nasm", "-f", "bin", source, "-o", output], check=True)
    raw = output.read_bytes()
    assert raw.hex() == encoding
    item = isa.disassemble(Image(raw, BASE), BASE)
    assert item.original_data == raw
    assert isa.decode_flows(Image(raw, BASE), BASE).length == len(raw)
    if asm.startswith("vfm"):
        assert {s.name for s in item.depends_on} == {"EBX", "ESI", "ZMM1", "ZMM2", "ram"}
    else:
        assert not isa.is_outlinable(item)
    for n in range(len(raw)):
        with pytest.raises(ValueError):
            isa.disassemble(Image(raw[:n], BASE), BASE)


@pytest.mark.parametrize("bits", TARGETS)
def test_intel_mpx_and_selector_state(bits: int) -> None:
    isa = create_isa(TARGETS[bits])
    expected = goldens(isa.name)
    for row in _rows(bits):
        if row.form.startswith(("BND", "PREFETCH")):
            item = isa.disassemble(Image(expected[row.key].data, BASE), BASE)
            assert isa._mnemonic(item).upper() == row.form.split()[0], row
            if row.form.startswith("BND"):
                assert item.depends_on and item.modifies, row
    store = isa.disassemble(Image(bytes.fromhex("660f1b13"), BASE), BASE)
    assert {s.name for s in store.modifies} == {"ram"}
    assert {s.name for s in store.depends_on} == (
        {"BND2_LB", "BND2_UB", "EBX"} if bits == 32 else {"BND2", "RBX"}
    )
    prefix = "E" if bits == 32 else "R"
    for selector in (4, 5):
        for modrm, reads in ((0xc0, {prefix + "AX"}), (3, {prefix + "BX", "ram"})):
            raw = bytes([15, 0, (selector << 3) | modrm])
            item = isa.disassemble(Image(raw, BASE), BASE)
            assert {s.name for s in item.depends_on} == reads
            assert {s.name for s in item.modifies} == {"flags"}


@pytest.mark.parametrize("bits, raw", [
    (64, "660f1b13"), (32, "0f180b"), (64, "0f180b"),
    (32, "0f0023"), (64, "0f0023"), (32, "0f002b"), (64, "0f002b"),
])
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Ghidra 12.2 NOP overlap or missing selector read")
def test_stock_operand_effects(bits: int, raw: str) -> None:
    isa = create_isa(TARGETS[bits])
    spec = SlaSpec(DEFAULT_SPEC_PATH.with_name("x86.sla" if bits == 32 else "x86-64.sla"))
    data = bytes.fromhex(raw)
    context = isa._sleigher.context
    resolved = spec.resolve(data, context)
    if raw in ("660f1b13", "0f180b"):
        assert spec.mnemonic(resolved) == ("BNDMOV" if raw == "660f1b13" else "PREFETCHT0")
    else:
        item = spec.make_instruction(data, BASE, resolved, context)
        assert "ram" in {s.name for s in item.depends_on}


@pytest.mark.parametrize("bits", TARGETS)
def test_mpx_register_fields(bits: int) -> None:
    isa = create_isa(TARGETS[bits])
    # Same ModRM fields with a different mandatory prefix can select
    # a memory-only operation, two bounds registers or a GPR source.
    for opcode, mnemonic in (
        ("0f1a", "BNDLDX"), ("0f1b", "BNDSTX"), ("f30f1b", "BNDMK"),
        ("660f1a", "BNDMOV"), ("660f1b", "BNDMOV"), ("f30f1a", "BNDCL"),
        ("f20f1a", "BNDCU"), ("f20f1b", "BNDCN"),
    ):
        for modrm in (0x1b, 0x23, 0xdb, 0xdc, 0xdf, 0xe3, 0xff):
            data = bytes.fromhex(opcode) + bytes([modrm])
            image = Image(data, BASE)
            register = modrm >= 0xc0
            if register and mnemonic in ("BNDLDX", "BNDSTX", "BNDMK"):
                expected = "NOP" if bits == 64 else None
            elif modrm & 0x20 or (register and mnemonic == "BNDMOV" and modrm & 4):
                expected = None
            else:
                expected = mnemonic
            if expected:
                assert isa._mnemonic(isa.disassemble(image, BASE)) == expected, data.hex()
                assert isa.decode_flows(image, BASE).length == len(data)
            else:
                for decode in (isa.disassemble, isa.decode_flows):
                    with pytest.raises(ValueError):
                        decode(image, BASE)


@pytest.mark.parametrize("raw", ["660f1a23", "660f1adf"])
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Stock MPX accepts unnamed bounds registers")
def test_stock_mpx_register_fields(upstream: SlaSpec, raw: str) -> None:
    context = create_isa("x86")._sleigher.context
    assert upstream.resolve(bytes.fromhex(raw), context) is None


@pytest.mark.parametrize("bits", TARGETS)
def test_register_nop_hints(bits: int) -> None:
    isa = create_isa(TARGETS[bits])
    opcodes = ["0f18", "660f18"]
    if bits == 64:
        opcodes.extend(("0f1a", "0f1b", "f30f1b"))
    for opcode in opcodes:
        data = bytes.fromhex(opcode + "c0")
        item = isa.disassemble(Image(data, BASE), BASE)
        assert isa._mnemonic(item) == "NOP" and not item.depends_on and not item.modifies
