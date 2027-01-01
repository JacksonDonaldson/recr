"""Check each Intel table row in each applicable mode, including repeated labels."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess

import pytest

from ir import Address, InstructionType
from isa import create_isa
from isa.isa import DecodedFlow
from isa.sleigher import SlaSpec
from isa.sleigher.x86_vsib import decode_vsib
from isa.sleigher.x86_sleigher import DEFAULT_SPEC_PATH
from test.isa.intel_encodings import INDEX, TARGETS, Row, assemble, pins, rows_for
from test.isa.intel_manual import expectation, inventory
from test.isa.intel_operands import CALLEE_SAVED, tracked, typed
from test.isa.intel_x87 import CONTROL
from test.isa.manual_cases import BASE, Image, check_encoding, check_names, check_placements
from test.isa.test_intel_manual import FORMS
from test.isa.test_x86_memory import check_intel_prefixes


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("override", [b"", b"\x67"])
@pytest.mark.parametrize("opcode", [0xfe, 0xff])
def test_group_4_and_5_selectors(bits: int, override: bytes, opcode: int) -> None:
    """SDM vol. 2D Table A-6, ModR/M.reg is mandatory even with LOCK or addr16."""
    isa = create_isa(TARGETS[bits])
    names = ["INC", "DEC"]
    if opcode == 0xff:
        names += ["CALL", "CALLF", "JMP", "JMPF", "PUSH"]
    for selector in range(8):
        for modrm in (0, 0x43, 0xc0):
            for lock in (b"", b"\xf0"):
                data = lock + override + bytes((opcode, modrm | selector << 3))
                if modrm == 0x43:
                    data += b"\x7f"
                image = Image(data, BASE)
                if (selector >= len(names) or modrm == 0xc0 and selector in (3, 5)
                        or lock and (modrm == 0xc0 or selector > 1)):
                    for decode in (isa.disassemble, isa.decode_flows):
                        with pytest.raises(ValueError):
                            decode(image, BASE)
                    continue
                next_pc = Address.absolute(BASE + len(data))
                kind, targets = InstructionType.ARITHMETIC, (next_pc,)
                if selector in (2, 3):
                    kind, targets = InstructionType.CALL, (Address.unknown_nonlocal(), next_pc)
                elif selector in (4, 5):
                    kind, targets = InstructionType.BRANCH, (Address.unknown_local(),)
                item = isa.disassemble(image, BASE)
                assert item.original_data == data and isa._mnemonic(item) == names[selector], data.hex()
                assert (item.type, tuple(item.flows_to)) == (kind, targets), data.hex()
                assert isa.decode_flows(image, BASE) == DecodedFlow(BASE, len(data), kind, targets)
                if selector >= 2:
                    assert not isa.is_outlinable(item), data.hex()


def test_ia32_address_override_indirect_jmp() -> None:
    """SDM vol. 2A Tables 2-1 and 2-2, JMP FF /4. 67H selects a 16-bit address."""
    isa = create_isa("x86")
    for rm, reads in enumerate((
        {"EBX", "ESI"}, {"EBX", "EDI"}, {"EBP", "ESI"}, {"EBP", "EDI"},
        {"ESI"}, {"EDI"}, set(), {"EBX"},
    )):
        data = bytes((0x67, 0xff, 0x20 + rm)) + (b"\x34\x12" if rm == 6 else b"")
        image = Image(data + b"\x90\xc3", BASE)
        item = isa.disassemble(image, BASE)
        assert item.original_data == data
        assert item.type is InstructionType.BRANCH and item.flows_to == [Address.unknown_local()]
        assert isa.decode_flows(image, BASE) == DecodedFlow(
            BASE, len(data), InstructionType.BRANCH, (Address.unknown_local(),),
        )
        assert not isa.is_outlinable(item)
        assert isa.can_encode(item, BASE + 32)
        assert isa.required_length(item, BASE + 32) == len(data)
        moved = isa.relocate_instruction(item, BASE + 32)
        for ins, address in ((item, BASE), (moved, BASE + 32)):
            assert ins.original_data == data and ins.length == len(data) and ins.address == address
            assert ins.type is InstructionType.BRANCH and ins.flows_to == [Address.unknown_local()]
            expected_reads = reads | {"ram", "SS" if "EBP" in reads else "DS"}
            assert {(s.kind, s.name) for s in ins.depends_on} == typed(expected_reads)
            assert {(s.kind, s.name) for s in ins.modifies} == typed(tracked(32) - CALLEE_SAVED[32])
        assert moved == isa.disassemble(Image(data, BASE + 32), BASE + 32)
        for n in range(len(data)):
            for decode in (isa.disassemble, isa.decode_flows):
                with pytest.raises(ValueError):
                    decode(Image(data[:n], BASE), BASE)


def test_intel_mode_index() -> None:
    for bits, entries, labels, encodings, forms in (
        (32, 1290, 3202, 3244, 8811), (64, 1304, 3399, 3531, 9421),
    ):
        rows = rows_for(bits)
        expected = pins(bits)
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
    check_names({row.form for row in rows_for(64) if row.number <= 3596}, set(FORMS) | {"LAHF", "SAHF"})
    # Account for the two spurious 32-bit validity flags in the transcription.
    assert {row.form for row in INDEX if row.number in (1594, 3592) and row.mode == "64"} == {
        "VPEXTRQ r64/m64,xmm2,imm8", "XSAVEOPT64 mem",
    }


@pytest.mark.parametrize("bits", TARGETS)
def test_intel_conditions(bits: int) -> None:
    # The CSV truncates the ends of all three tables. Check the complete
    # condition field independently, including synonymous spellings.
    aliases = "O NO B,C,NAE AE,NB,NC E,Z NE,NZ BE,NA A,NBE S NS P,PE NP,PO L,NGE GE,NL LE,NG G,NLE"
    expected = pins(bits)
    table = {(r.form, r.opcode.startswith("REX +")): expected[r.key] for r in rows_for(bits)}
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
    inputs, expected = assemble(bits, tmp_path), inventory(bits)
    check_names(set(expected), set(inputs))
    check_placements(expected.values(), (8687, 100, 24) if bits == 32 else (9330, 69, 22))
    by_line = {row.number: row for row in rows_for(bits)}
    alternatives = {}
    for key, raw in inputs.items():
        number, _, *variant = key.split("/")
        row = by_line[int(number)]
        label = f"{key} {row.form} ({row.opcode})"
        if variant:
            alternatives[key] = raw
        else:
            _check_opcode(row, raw)
        check_encoding(isa, label, raw, expected[key])
        check_intel_prefixes(isa, label, raw)
    _verify_operands(tmp_path / "alternatives.bin", bits, alternatives)


@pytest.mark.parametrize("bits", TARGETS)
def test_x87_observable_fip_inventory(bits: int) -> None:
    """SDM vol. 1 §8.1.8. FNSTENV exposes the preceding non-control x87 PC."""
    isa = create_isa(TARGETS[bits])
    names = {row.number: row.form.split()[0] for row in rows_for(bits)}
    writers = {n for n, name in names.items() if name.startswith("F")
               and name not in CONTROL | {"FXRSTOR", "FXSAVE", "FXRSTOR64", "FXSAVE64"}}
    count = 0
    for key, raw in pins(bits).items():
        if int(key.split("/")[0]) not in writers:
            continue
        count += 1
        image = Image(raw + bytes.fromhex("d933"), BASE)
        item = isa.disassemble(image, BASE)
        isa.disassemble(image, BASE + len(raw))
        assert isa.can_encode(item, BASE) and isa.required_length(item, BASE) == len(raw), key
        assert not isa.can_encode(item, BASE + 32), key
        assert not isa.can_reorder_across(item) and not isa.is_outlinable(item), key
        for encode in (isa.required_length, isa.relocate_instruction):
            with pytest.raises(ValueError):
                encode(item, BASE + 32)
    assert count == 133


# All constructors added to stock Ghidra 12.2 by ia32.slaspec.
ADDITIONS = [
    row for row in rows_for(32) if row.form.startswith(("CLFLUSHOPT ", "VSCATTERQ", "VPSCATTERQ"))
    or row.form.startswith("VSCATTERPF") and "vm64" in row.form
    or row.opcode.startswith("VEX") and row.form.startswith(("VFM", "VFNM", "VGATHERQ", "VPGATHERQ"))
]
EXAMPLES = pins(32)


@pytest.fixture(scope="module")
def upstream() -> SlaSpec:
    return SlaSpec(DEFAULT_SPEC_PATH.with_name("x86.sla"))


@pytest.mark.parametrize("row", ADDITIONS, ids=lambda r: r.key)
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Ghidra 12.2 omits these IA-32 constructors")
def test_stock_ia32_constructor(row: Row, upstream: SlaSpec) -> None:
    context = create_isa("x86")._sleigher.context
    assert upstream.resolve(EXAMPLES[row.key], context) is not None


def test_ia32_added_constructors() -> None:
    assert len(ADDITIONS) == 121
    isa = create_isa("x86")
    for row in ADDITIONS:
        data = EXAMPLES[row.key]
        item = isa.disassemble(Image(data, BASE), BASE)
        assert isa._mnemonic(item).upper() == row.form.split()[0], row
        if row.form.startswith(("VFM", "VFNM")):
            assert {s.name for s in item.depends_on} == {"MXCSR", "ZMM1", "ZMM2", "ZMM3"}, row
            assert {s.name for s in item.modifies} == {"MXCSR", "ZMM1"}, row
            raw = EXAMPLES[row.key + "/mem"]
            memory = isa.disassemble(Image(raw, BASE), BASE)
            assert {s.name for s in memory.depends_on} == {"MXCSR", "EBX", "ZMM1", "ZMM2", "ram"}, row
            assert {s.name for s in memory.modifies} == {"MXCSR", "ZMM1"}, row
        else:
            opaque = typed(tracked(32))
            assert {(s.kind, s.name) for s in item.depends_on} == opaque, row
            assert {(s.kind, s.name) for s in item.modifies} == opaque, row
            assert set(item.depends_on) == set(item.modifies), row  # Includes widths.
            assert not isa.is_outlinable(item) and not isa.can_reorder_across(item), row
            assert isa.can_encode(item, BASE + 32), row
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
    "62f2fd19a10cdb", "62f2f509a10cdb",  # EVEX.b, vvvv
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
        assert {s.name for s in item.depends_on} == {"MXCSR", "EBX", "ESI", "ZMM1", "ZMM2", "ram"}
    else:
        assert not isa.is_outlinable(item)
    for n in range(len(raw)):
        with pytest.raises(ValueError):
            isa.disassemble(Image(raw[:n], BASE), BASE)


@pytest.mark.parametrize("bits", TARGETS)
def test_intel_mpx_and_selector_state(bits: int) -> None:
    isa = create_isa(TARGETS[bits])
    expected = pins(bits)
    for row in rows_for(bits):
        if row.form.startswith(("BND", "PREFETCH")):
            item = isa.disassemble(Image(expected[row.key], BASE), BASE)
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


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("raw, address", [
    ("0f180b", ("BX",)), ("0f184b10", ("BX",)), ("0f0d4c8310", ("BX", "AX")),
    ("0f1f03", ()), ("0f1f4310", ()), ("0f1f448310", ()),
])
def test_memory_hints(bits: int, raw: str, address: tuple[str, ...]) -> None:
    """SDM PREFETCHh, PREFETCHW and NOP. Only prefetch consumes an address."""
    isa = create_isa(TARGETS[bits])
    data = bytes.fromhex(raw)
    item = isa.disassemble(Image(data, BASE), BASE)
    assert item.original_data == data
    assert not item.modifies
    assert {s.name for s in item.depends_on} == {("R" if bits == 64 else "E") + n for n in address}

# SDM vol. 2A-C, Operand Encoding, Operation and Flags Affected of the
# matching entries. These cases distinguish register selectors and masks
# even when a different encoding of the same mnemonic is correct.
_OPERAND_CASES = (
    "371/VCOMISD", "374/VCOMISS", "887/KSHIFTLD", "1235/VMOVSD/mask",
    "1550/PCMPESTRI", "1602/VPEXTRW/reg", "2654/VCVTPS2PH/mem",
    "2727/VEXPANDPS/mask", "2983/VGATHERDPS", "2989/VGATHERDPS",
    "3077/VPBROADCASTB/mask", "3119/VPCOMPRESSD/mask", "1107/VMOVDQA32/zero",
    "400/CVTPD2PI", "587/FINCSTP", "601/FLD", "641/FSTENV", "642/FNSTENV", "664/FUCOM", "2268/RDPKRU",
    "2437/SGDT", "2469/SIDT", "2470/SLDT", "2498/VSTMXCSR", "2507/STR",
    "598/FLD", "638/FSTP", "910/LDDQU", "1097/MOVDQ2Q", "1176/MOVMSKPD",
    "1236/VMOVSD/mask", "1259/VMOVSS/mask", "1384/PABSB", "1628/VPHSUBD", "1630/VPHSUBD",
    "2151/PUNPCKLDQ/mem", "2153/PUNPCKLQDQ", "2593/UNPCKLPD", "2656/VCVTPS2PH/mem",
    "2722/VEXP2PS/zero", "3023/VINSERTF128", "3201/VPERMT2PD/zero", "3311/VPMOVWB/mem",
)
_OPERAND_EXAMPLES = {
    32: (*_OPERAND_CASES, "176/BOUND"),
    64: (*_OPERAND_CASES, "2261/RDFSBASE", "2264/RDGSBASE", "2271/RDRAND", "1587/PEXT/mem"),
}


@pytest.mark.parametrize("bits,key", [(b, k) for b, keys in _OPERAND_EXAMPLES.items() for k in keys])
def test_intel_operand_roles(bits: int, key: str) -> None:
    row = INDEX[int(key.split("/")[0]) - 2]
    data = pins(bits)[key]
    case = expectation(bits, row.form, row.assembly, data, *key.split("/")[2:])
    check_encoding(create_isa(TARGETS[bits]), key, data, case)


@pytest.mark.parametrize("name,selector", [("MUL", 4), ("IMUL", 5), ("DIV", 6), ("IDIV", 7)])
@pytest.mark.parametrize("bits,size,opcode,displacement", [
    (bits, size, opcode, displacement) for bits in TARGETS for size, opcode, displacement in (
        ("byte", "f6", 3), ("word", "66f7", 3), ("dword", "f7", 0xf60000),
    )
] + [(64, "qword", "48f7", 3)])
def test_group3_implicit_accumulator(
    bits: int, name: str, selector: int, size: str, opcode: str, displacement: int, tmp_path: Path,
) -> None:
    """SDM vol. 2, one-operand MUL, IMUL, DIV and IDIV, including Flags Affected."""
    # Both displacements separate the opcode from the end of the instruction.
    # The disp32 even contains F6H, the opcode for the byte operation.
    width = {"byte": 1, "word": 2, "dword": 4, "qword": 8}[size]
    mod, length = (0x40, 1) if displacement == 3 else (0x80, 4)
    modrm = mod | (selector << 3) | 3
    data = bytes.fromhex(opcode) + bytes([modrm]) + displacement.to_bytes(length, "little")
    assembly = f"{name} {size} [@+{displacement}]"
    ax, bx, dx = ("EAX", "EBX", "EDX") if bits == 32 else ("RAX", "RBX", "RDX")
    source, output = tmp_path / "group3.asm", tmp_path / "group3.bin"
    source.write_text(f"bits {bits}\n{assembly.replace('@', bx)}\n")
    subprocess.run(["nasm", "-f", "bin", source, "-o", output], check=True)
    assert output.read_bytes() == data
    # The high half of a byte result is AH. Only division consumes both
    # halves of the pair. Undefined arithmetic flags still clobber flags.
    pair = {ax} if width == 1 else {ax, dx}
    inputs = pair if name in {"DIV", "IDIV"} else {ax}
    case = expectation(bits, f"{name} r/m{width * 8}", assembly, data)
    assert set(case.reads.split(",")) == inputs | {bx, "ram"}
    assert set(case.writes.split(",")) == pair | {"flags"}
    isa = create_isa(TARGETS[bits])
    check_encoding(isa, assembly, data, case)
    item = isa.disassemble(Image(data, BASE), BASE)
    assert [s.size for s in item.depends_on if s.name == "ram"] == [width]
    for n in range(len(data)):
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(Image(data[:n], BASE), BASE)


@pytest.mark.parametrize("bits,gpr,register,prefix", [
    (bits, "ECX" if bits == 32 else "RCX", register, "")
    for bits in TARGETS for register in ("CR0", "CR2", "CR3", "CR4", "DR0", "DR1", "DR2", "DR3", "DR6", "DR7")
] + [(64, "R9", "CR8", "45"), (64, "R9", "DR7", "41")])
@pytest.mark.parametrize("to_system", [True, False])
def test_mov_system_flags(bits: int, gpr: str, register: str, prefix: str, to_system: bool) -> None:
    """SDM vol. 2B pp. 4-40–43. Both directions leave arithmetic flags undefined."""
    # ModR/M.reg selects the control/debug register and r/m selects the
    # GPR. REX.R selects CR8 and REX.B extends the GPR index.
    opcode = (0x22 if to_system else 0x20) + int(register.startswith("DR"))
    modrm = 0xc1 | ((int(register[2:]) & 7) << 3)
    data = bytes.fromhex(prefix) + bytes([0x0f, opcode, modrm])
    src, dst = (gpr, register) if to_system else (register, gpr)
    assembly = f"MOV {dst}, {src}"
    case = expectation(bits, assembly, assembly, data)
    assert case.reads == src and set(case.writes.split(",")) == {dst, "flags"}
    isa = create_isa(TARGETS[bits])
    check_encoding(isa, assembly, data, case)
    for n in range(len(data)):
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(Image(data[:n], BASE), BASE)


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("opcode", range(0x20, 0x24))
def test_mov_immediate_preserves_flags(bits: int, opcode: int) -> None:
    """SDM vol. 2B MOV B8+rd does not affect flags, even with 0F 20–23 in imm32."""
    data = bytes([0xb8, 0x0f, opcode, 0xc1, 0])
    assembly = f"MOV eax, {int.from_bytes(data[1:], 'little')}"
    case = expectation(bits, assembly, assembly, data)
    assert case.reads == "-" and case.writes == ("EAX" if bits == 32 else "RAX")
    check_encoding(create_isa(TARGETS[bits]), assembly, data, case)


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("index", [None, *range(8)])
def test_fxch_stack_index(bits: int, index: int | None) -> None:
    """SDM vol. 2A FXCH. D9 C8+i exchanges ST(0) and ST(i) and clears C1."""
    assembly = "FXCH" if index is None else f"FXCH st{index}"
    other = 1 if index is None else index
    data = bytes([0xd9, 0xc8 + other])
    case = expectation(bits, "FXCH" if index is None else "FXCH ST(i)", assembly, data)
    inputs = {"ST0", f"ST{other}", "FPUStatusWord", "FPUTagWord"}
    assert set(case.reads.split(",")) == inputs | {"FPUControlWord"}
    assert set(case.writes.split(",")) == inputs | {
        "FPUInstructionPointer", "FPUDataPointer", "FPULastInstructionOpcode", "flags",
    }
    isa = create_isa(TARGETS[bits])
    check_encoding(isa, assembly, data, case)
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError):
            decode(Image(data[:1], BASE), BASE)


@pytest.mark.parametrize("raw", [
    "0fa2", "0fae23", "660fae3b", "c4e2e9930cdb",  # CPUID, XSAVE, CLFLUSHOPT, VGATHERQPD
    "dfe0", "9bdfe0", "dbe3", "9bdbe3", "d933", "9bd933",  # x87 controls
])
def test_ia32_observing_fip_is_distinct_from_recording_it(raw: str) -> None:
    """SDM vol. 1 §8.1.8. Only non-control x87 instructions record their PC."""
    isa = create_isa("x86")
    data = bytes.fromhex(raw)
    ins = isa.disassemble(Image(data, BASE), BASE)
    assert not isa.can_reorder_across(ins)
    assert not isa.is_outlinable(ins)
    assert isa.can_encode(ins, BASE + 32)
    assert isa.required_length(ins, BASE + 32) == len(data)
    assert isa.relocate_instruction(ins, BASE + 32) == isa.disassemble(Image(data, BASE + 32), BASE + 32)


@pytest.mark.parametrize("bits,raw", [
    (bits, raw) for bits in TARGETS for raw in (
        "cc", "cd80", "f1", "f4", "0fff03", "0fb9c0", "0f0b",
        "0f34", "0f35", "0faa", "0f01c1", "0f07",
    )
] + [(32, "ce"), (64, "0f05")])
def test_trap_and_opaque_transfer_positions(bits: int, raw: str) -> None:
    """SDM vol. 2 INT, UD, HLT and system transfers, including SYSCALL's RCX."""
    isa = create_isa(TARGETS[bits])
    data = bytes.fromhex(raw)
    item = isa.disassemble(Image(data, BASE), BASE)
    assert item.original_data == data and item.type is InstructionType.ARITHMETIC
    assert {(s.kind, s.name) for s in item.depends_on} == typed(tracked(bits))
    assert {(s.kind, s.name) for s in item.modifies} == typed(tracked(bits))
    for _ in range(2):
        assert isa.can_encode(item, BASE)
        assert not isa.can_reorder_across(item)
        assert not isa.is_outlinable(item)
        assert not isa.can_encode(item, BASE + 1)
        with pytest.raises(ValueError, match="cannot move"):
            isa.required_length(item, BASE + 1)
        with pytest.raises(ValueError, match="cannot move"):
            isa.relocate_instruction(item, BASE + 1)
        # A consumer rebuilding the IR may omit state effects. Placement
        # still has to honor the machine instruction's opaque transfer.
        item.modifies.clear()
        item.depends_on.clear()


@pytest.mark.parametrize("bits,raw,assembly", [
    (bits, raw, assembly) for bits in TARGETS for raw, assembly in (
        ("fb", "STI"), ("66fb", "STI"), ("67fb", "STI"), ("fa", "CLI"),
        ("8ed0", "MOV ss, ax"), ("8e13", "MOV ss, [@]"), ("8ed8", "MOV ds, ax"),
        ("0fb203", "LSS eax, [@]"), ("660fb203", "LSS ax, [@]"), ("0fb403", "LFS eax, [@]"),
        ("b8fb000000", "MOV eax, 0xfb"), ("b80fb20000", "MOV eax, 0xb20f"),
        ("660ffbc3", "PSUBQ xmm0, xmm3"),
    )
] + [
    (32, "17", "POP ss"), (32, "6617", "POP ss"), (64, "6641fb", "STI"),
    (64, "488ed0", "MOV ss, ax"), (64, "480fb203", "LSS rax, [@]"),
])
def test_interrupt_shadow_placement(bits: int, raw: str, assembly: str) -> None:
    """SDM vol. 3A §§7.8.1, 7.8.3. LSS explicitly leaves the next boundary unprotected."""
    isa = create_isa(TARGETS[bits])
    data = bytes.fromhex(raw)
    case = expectation(bits, assembly, assembly, data)
    check_encoding(isa, assembly, data, case)
    # In IA-32, LSS can change which stack a newly inserted CALL or RET accesses.
    eligible = case.relocation == "=" and not (bits == 32 and assembly.startswith("LSS "))
    item = isa.disassemble(Image(data, BASE), BASE)
    assert isa.can_reorder_across(item) is eligible
    assert isa.is_call_outlinable(item) is eligible
    assert isa.is_outlinable(item) is eligible


@pytest.mark.parametrize("bits", TARGETS)
def test_xabort_uses_the_xbegin_fallback(bits: int) -> None:
    """SDM XABORT. The abort address was supplied by XBEGIN. imm8 is status."""
    isa = create_isa(TARGETS[bits])
    data = bytes.fromhex("c6f880")
    item = isa.disassemble(Image(data, BASE), BASE)
    assert not isa.can_reorder_across(item)
    assert not isa.is_outlinable(item)
    assert isa.can_encode(item, BASE + 32)
    assert isa.required_length(item, BASE + 32) == len(data)
    assert isa.relocate_instruction(item, BASE + 32).original_data == data


@pytest.mark.parametrize("bits,dest,base", [(32, "ZMM1", "EBX"), (64, "ZMM17", "R11")])
def test_vsib_ia32_extension_bits(bits: int, dest: str, base: str) -> None:
    """SDM vol. 2A Tables 2-31, 2-32 and 2-39. IA-32 ignores R' and B."""
    isa = create_isa(TARGETS[bits])
    data = bytes.fromhex("62c27d09920c9b")
    item = isa.disassemble(Image(data, BASE), BASE)
    assert {s.name for s in item.depends_on} == {dest, "K1", base, "ZMM3", "ram"}
    assert {s.name for s in item.modifies} == {dest, "K1"}


@pytest.mark.parametrize("raw,mnemonic", [
    ("62f27d01920c9b", "VGATHERDPS"),
    ("62f27d01a20c9b", "VSCATTERDPS"),
    ("62f2fd01a10cdb", "VPSCATTERQQ"),
])
def test_ia32_vsib_ignores_v_prime(raw: str, mnemonic: str) -> None:
    """SDM Tables 2-32, 2-39. P[19] has no role in a 3-bit VSIB index."""
    isa = create_isa("x86")
    data = bytes.fromhex(raw)
    image = Image(data, BASE)
    item = isa.disassemble(image, BASE)
    assert isa._mnemonic(item) == mnemonic and item.original_data == data
    assert isa.decode_flows(image, BASE).length == len(data)
    reads = typed({"ZMM1", "K1", "ZMM3", "EBX", "ram"})
    writes = typed({"ZMM1", "K1"})
    if mnemonic != "VGATHERDPS":
        reads = writes = typed(tracked(32))
    assert {(s.kind, s.name) for s in item.depends_on} == reads
    assert {(s.kind, s.name) for s in item.modifies} == writes


@pytest.mark.parametrize("ia32,raw", [
    (True, "67c4e269920c9b"), (True, "c4e229920c9b"), (True, "62c27d09920c8b"),
    (False, "62f27d09920b00"), (False, "62f27d0992cc00"),
    (False, "62f27d09920c"), (False, "62f27d08920c9b"),
    (False, "62f27509920c9b"), (False, "62f27d19920c9b"),
    (False, "62f27d89920c9b"), (False, "62f27d69920c9b"),
    (False, "62f27d09920c8b"), (False, "c4e269920c93"),
])
def test_reserved_vsib_fields(ia32: bool, raw: str) -> None:
    """SDM Tables 2-8, 2-39, 2-40 and VGATHERDPS #UD. Check field validation too."""
    data = bytes.fromhex(raw)
    assert decode_vsib(data, ia32) is None
    isa = create_isa("x86" if ia32 else "x86_64")
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError):
            decode(Image(data, BASE), BASE)


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("raw,alias,outlinable", [
    ("62f27d49928ca410000000", True, False),   # [SP + ZMM4*4 + 16]
    ("62f27d49928ca510000000", True, False),   # [BP + ZMM4*4 + 16]
    ("62f27d49924ca410", True, False),         # [SP + ZMM4*4 + 16*4]
    ("62f27d49928c9c10000000", True, False),   # [SP + ZMM3*4 + 16]
    ("62f27d49a28ca410000000", True, False),   # VSCATTERDPS through SP
    ("62f27d49a28ca510000000", True, False),   # VSCATTERDPS through BP
    ("62f27d49928ca310000000", False, True),   # [BX + ZMM4*4 + 16]
    ("62f27d49928cab10000000", False, True),   # ZMM5 does not name BP
    ("62f27d49920ca510000000", False, True),   # No base, index ZMM4
])
def test_vsib_stack_alias(bits: int, raw: str, alias: bool, outlinable: bool) -> None:
    """SDM Table 2-31. A VSIB vector index can select any signed stack offset."""
    isa = create_isa(TARGETS[bits])
    data = bytes.fromhex(raw)
    item = isa.disassemble(Image(data, BASE), BASE)
    assert item.original_data == data
    assert isa._has_stack_alias(item) is alias
    assert isa.is_call_outlinable(item) is outlinable
    assert isa.is_outlinable(item) is outlinable
    if bits == 32 and alias:
        # IA-32 excludes indexed ESP and EBP operands from stack biasing.
        with pytest.raises(ValueError, match="indexed stack address"):
            isa.add_extra_stack_space(item, 4)
    elif not alias:
        assert isa.add_extra_stack_space(item, bits // 8).original_data == data


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("raw", [
    "c4e269920c93", "c4e269920c8b", "c4e271920c9b",  # VEX index/mask/destination overlap
    "62f27d08920c9b", "62f27d89920c9b", "62f27d09920c8b",  # EVEX k0, zero, overlap
    "62f27d09920b", "62f27d0992cb",  # missing VSIB
    "62f27d08a20c9b", "62f27d89a20c9b", "62f27d48c60c9b",  # scatter/prefetch k0 or zero
    "62f27d087a00",  # VPBROADCASTB 7A requires a GPR source
])
def test_invalid_vsib_and_register_source(bits: int, raw: str) -> None:
    """SDM vol. 2, gather/scatter #UD conditions and VPBROADCASTB 0F38 7A."""
    isa = create_isa(TARGETS[bits])
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError):
            decode(Image(bytes.fromhex(raw), BASE), BASE)


@pytest.mark.parametrize("asm,encoding,inputs,outputs", [
    ("vgatherdpd xmm17{k6}, [r10+xmm23*8]", "62c2fd06920cfa", "R10 ZMM23", "ZMM17 K6"),
    ("vgatherdps zmm26{k5}, [r12+zmm29*4]", "62027d459214ac", "R12 ZMM29", "ZMM26 K5"),
    ("vgatherdps zmm26{k5}, fs:[r12+zmm29*4]", "6462027d459214ac", "FS FS_OFFSET R12 ZMM29", "ZMM26 K5"),
    ("vgatherdps zmm26{k5}, [zmm29*4+128]", "62227d459214ad80000000", "ZMM29", "ZMM26 K5"),
    ("vpgatherqq ymm9, [r11+ymm12*4], ymm14", "c4028d910ca3", "R11 ZMM12", "ZMM9 ZMM14"),
    ("vpgatherqq ymm1, [rsp+ymm4*4], ymm6", "c4e2cd910ca4", "RSP ZMM4", "ZMM1 ZMM6"),
])
def test_gather_vsib_registers(
    tmp_path: Path, asm: str, encoding: str, inputs: str, outputs: str,
) -> None:
    """SDM §§2.3, 2.6. X and V' extend the vector index. B extends the base."""
    source, output = tmp_path / "gather.asm", tmp_path / "gather.bin"
    source.write_text("bits 64\n" + asm + "\n")
    subprocess.run(["nasm", "-f", "bin", source, "-o", output], check=True)
    raw = output.read_bytes()
    assert raw.hex() == encoding
    reads = set(inputs.split() + outputs.split()) | {"ram"}
    writes = set(outputs.split())
    isa = create_isa("x86_64")
    item = isa.disassemble(Image(raw, BASE), BASE)
    assert item.original_data == raw
    assert {s.name for s in item.depends_on} == reads
    assert {s.name for s in item.modifies} == writes
