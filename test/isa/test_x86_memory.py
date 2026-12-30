"""Check Intel SDM vol. 2 memory operands at [ESP-8] or [RSP-8].

The encoded register alternative and the memory operand often have
different sizes. A stack walk must use the latter to prove that a store
overwrites every byte of a temporary return slot.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
import re

import pytest

from ir import Address, InstructionType, StateSpace, StateSpaceKind
from isa import ISA, DecodedFlow, create_isa
from test.isa.intel_encodings import INDEX, TARGETS, modrm_offset, pins
from test.isa.intel_manual import expectation, expectation_for_operands
from test.isa.intel_operands import Operands, operands, tracked
from test.isa.intel_scalar import effects
from test.isa.manual_cases import BASE, Expectation, Image, check_encoding, check_prefixes


def _check_wait(isa: ISA, label: str, head: bytes, tail: bytes) -> None:
    image = Image(head + tail, BASE)
    control = StateSpace(StateSpaceKind.REGISTER, "FPUControlWord", 2)
    status = StateSpace(StateSpaceKind.REGISTER, "FPUStatusWord", 2)
    flags = StateSpace(StateSpaceKind.FLAG, "flags", 1)
    flow = DecodedFlow(BASE, len(head), InstructionType.ARITHMETIC, (Address.absolute(BASE + len(head)),))
    item = isa.disassemble(image, BASE)
    assert isa.decode_flows(image, BASE) == flow, label
    assert item.original_data == head and item.length == len(head), label
    assert item.type is flow.type and tuple(item.flows_to) == flow.flows_to, label
    assert set(item.depends_on) == {control, status}, label
    assert set(item.modifies) == {status, flags}, label


def check_intel_prefixes(isa: ISA, label: str, data: bytes) -> None:
    """SDM WAIT/FWAIT. A truncated successor leaves a complete 9B instruction."""
    if not data.startswith(b"\x9b") or len(data) == 1:
        check_prefixes(isa, label, data)
        return
    check_prefixes(isa, label, data[1:])
    for length in range(1, len(data)):
        _check_wait(isa, label, data[:1], data[1:length])


@pytest.mark.parametrize("bits,prefix", [(bits, p) for bits in TARGETS for p in ("66", "67", "64")] + [(64, "49")])
@pytest.mark.parametrize("number", [539, 589, 627, 640, 642, 645, 646])
def test_prefixed_wait(bits: int, prefix: str, number: int) -> None:
    """SDM vol. 2A §§2.1.1, 2.2.1. A prefix before 9B cannot change the FN* operands."""
    isa = create_isa(TARGETS[bits])
    row = INDEX[number - 2]
    head = bytes.fromhex(prefix + "9b")
    tail = pins(bits)[row.key]
    assert row.form.startswith("FN") and not tail.startswith(b"\x9b")
    for length in range(len(tail) + 1):
        _check_wait(isa, row.key, head, tail[:length])
    check_encoding(isa, "WAIT", head, expectation(bits, "WAIT", "WAIT", head))
    check_prefixes(isa, "WAIT", head)
    check_encoding(isa, row.key, tail, expectation(bits, row.form, row.assembly, tail))
    check_prefixes(isa, row.key, tail)


@pytest.mark.parametrize("bits", TARGETS)
def test_wait_at_offset(bits: int) -> None:
    """SDM vol. 2A FSAVE. Boundaries use the current instruction start."""
    decoder = create_isa(TARGETS[bits])._sleigher
    before = bytes.fromhex("b89bddb424")  # MOV EAX, imm32 containing a second 9B
    pair = bytes.fromhex("9bddb424f8ffffff")
    for raw, length in ((pair, 8), (pair[:-1], 1), (b"\x67" + pair, 2)):
        resolved = decoder.spec.resolve(before + raw, decoder.context, len(before))
        assert resolved is not None and resolved.length == length


@pytest.mark.parametrize("prefix,segment,flat", [
    ("", "", True), ("36", "SS", True), ("3e", "DS", True), ("26", "ES", True), ("2e", "CS", True),
    ("64", "FS", False), ("65", "GS", False), ("67", "", False),
    ("6467", "FS", False), ("6765", "GS", False),
    ("6664", "FS", False), ("6665", "GS", False), ("6667", "", False),
])
@pytest.mark.parametrize("raw,biased,base,offset,store", [
    ("48894424f8", "4889442400", "RSP", -8, True),
    ("488b842410000000", "488b842418000000", "RSP", 16, False),
    ("488b0424", "", "RSP", 0, False),
    ("488945f8", "488945f8", "RBP", -8, True),
    ("488b4510", "488b4510", "RBP", 16, False),
    ("49894424f8", "49894424f8", "R12", -8, True),  # REX.B, no stack base
])
def test_stack_address_overrides(
    prefix: str, segment: str, flat: bool, raw: str, biased: str, base: str, offset: int, store: bool,
) -> None:
    """SDM vol. 1 §§3.3.7, 3.7.4.1, vol. 2A §2.1.1 and MOV 89/8B."""
    isa = create_isa("x86_64")
    data = bytes.fromhex(prefix + raw)
    # The IR records explicit selectors. Only FS and GS can add a
    # segment base. REX.W selects the eight-byte operand even with 66H.
    reads = {base, "RAX" if store else "ram"}
    if segment:
        reads.add(segment)
    if segment in {"FS", "GS"}:
        reads.add(segment + "_OFFSET")
    expected = Expectation(
        data, InstructionType.ARITHMETIC, "+", "=", ",".join(sorted(reads)), "ram" if store else "RAX",
    )
    check_encoding(isa, data.hex(), data, expected)
    check_prefixes(isa, data.hex(), data)
    item = isa.disassemble(Image(data, BASE), BASE)
    # Biasing restores the offset modulo the address size even if the
    # slot proof cannot recover the resulting linear address.
    if biased:
        adjusted = bytes.fromhex(prefix + biased)
        assert isa.add_extra_stack_space(item, 8).original_data == adjusted
        check_encoding(isa, adjusted.hex(), adjusted, replace(expected, data=adjusted))
        check_prefixes(isa, adjusted.hex(), adjusted)
    else:
        with pytest.raises(ValueError, match="no displacement field"):
            isa.add_extra_stack_space(item, 8)
    stack = base in {"RSP", "RBP"}
    ranges = ([(base, offset, 8)] if flat else None) if stack else []
    assert isa._stack_memory_accesses(item) == ranges
    assert isa._stack_access(item).ranges == ranges
    assert isa._accesses_below_rsp(item, 0, 0) is (stack and (not flat or offset < 0))


@pytest.mark.parametrize("offset", [0x64, 0x65, 0x67])
def test_stack_address_prefix_bytes_in_operands(offset: int) -> None:
    """SDM MOV C7 /0. A displacement or immediate cannot override an address."""
    isa = create_isa("x86_64")
    data = bytes.fromhex("48c74424") + bytes([offset]) + bytes.fromhex("64656700")
    check_encoding(isa, data.hex(), data, Expectation(data, InstructionType.ARITHMETIC, "+", "=", "RSP", "ram"))
    check_prefixes(isa, data.hex(), data)
    item = isa.disassemble(Image(data, BASE), BASE)
    assert isa._stack_access(item).ranges == [("RSP", offset, 8)]
    assert not isa._accesses_below_rsp(item, 0, None)


@pytest.mark.parametrize("raw,base,offset,width", [
    ("8f0424", "RSP", 8, 8), ("8f4424f8", "RSP", 0, 8),
    ("8f4424f0", "RSP", -8, 8), ("8f8424f0ffffff", "RSP", -8, 8),
    ("668f4424f8", "RSP", -6, 2), ("66488f4424f8", "RSP", 0, 8),
    ("8f45f8", "RBP", -8, 8), ("418f4424f8", "R12", -8, 8),
])
def test_pop_memory_after_increment(raw: str, base: str, offset: int, width: int) -> None:
    """SDM vol. 2B POP 8F /0. Only the RSP base advances before the destination write."""
    isa = create_isa("x86_64")
    data = bytes.fromhex(raw)
    reads = ",".join(sorted({"RSP", base, "ram"}))
    case = Expectation(data, InstructionType.ARITHMETIC, "+", "=", reads, "RSP,ram")
    check_encoding(isa, raw, data, case)
    check_prefixes(isa, raw, data)
    item = isa.disassemble(Image(data, BASE), BASE)
    assert [s.size for s in item.modifies if s.name == "ram"] == [width]
    assert isa._stack_access(item).ranges == ([] if base == "R12" else [(base, offset, width)])
    assert isa._accesses_below_rsp(item, 0, 0) is (base != "R12" and offset < 0)
    assert isa._stack_effect(item, -32, -16) == ((-24, -16) if width == 8 else None)


@pytest.mark.parametrize("raw", ["8fc0", "8fc4", "8fc5", "8f4424f8", "668f4424f8"])
def test_pop_memory_ia32_stack_transfer(raw: str) -> None:
    """Keep IA-32's conservative transfer policy for both 8F /0 encodings."""
    isa = create_isa("x86")
    item = isa.disassemble(Image(bytes.fromhex(raw), BASE), BASE)
    assert isa._stack_effect(item, -32, -16) is None
    if raw.endswith("4424f8"):
        width = 2 if raw.startswith("66") else 4
        assert isa._stack_memory_accesses(item) == [("ESP", width - 8, width)]


def test_unknown_stack_address_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a prefix boundary even an apparent [RSP+16] is unproven."""
    isa = create_isa("x86_64")
    data = bytes.fromhex("64488b442410")  # MOV RAX,FS:[RSP+16], SDM vol. 1 §3.3.7
    item = isa.disassemble(Image(data, BASE), BASE)
    # Simulate the prefix parser being unable to classify a resolved operand.
    monkeypatch.setattr(isa, "_opcode_info", lambda _: None)
    assert isa._stack_memory_accesses(item) is None
    assert isa._accesses_below_rsp(item, 0, None)


def gpr_address_overrides() -> Iterator[tuple[str, Expectation]]:
    """SDM vol. 2A Tables 2-2, 2-3 and 2-28/29, vol. 2B MOVSXD and MULX."""
    # Map 0F38, L=0 and W=0. VEX.vvvv selects EAX on F3 and
    # ECX on F6. For 63 /r, 66H selects AX and a two-byte source.
    for operation, opcode, reg, writes in (
        ("BLSI EAX", "c4e278f3", 3, "RAX,flags"),
        ("BLSMSK EAX", "c4e278f3", 2, "RAX,flags"),
        ("BLSR EAX", "c4e278f3", 1, "RAX,flags"),
        ("MULX EAX,ECX", "c4e273f6", 0, "RAX,RCX"),
        ("MOVSXD RAX", "4863", 0, "RAX"),
        ("MOVSXD EAX", "63", 0, "RAX"),
        ("MOVSXD AX", "63", 0, "RAX"),
    ):
        inputs = {"RDX", "ram"} if operation.startswith("MULX") else {"ram"}
        size = "66" if operation == "MOVSXD AX" else ""
        for prefix, segment in (("67", ""), ("6467", "FS"), ("6765", "GS")):
            for base, modrm in (("SP", 0x84), ("BP", 0x85)):
                head = bytes.fromhex(size + prefix + opcode) + bytes([modrm | reg << 3])
                sib = b"\x24" if base == "SP" else b""
                data = head + sib + (16).to_bytes(4, "little")
                reads = inputs | {"R" + base}
                if segment:
                    reads.update({segment, segment + "_OFFSET"})
                label = f"{operation},{segment + ':' if segment else ''}[E{base}+16]"
                yield label, Expectation(data, InstructionType.ARITHMETIC, "+", "=", ",".join(sorted(reads)), writes)

        # SDM vol. 2A §2.2.1.6. Mod=00, r/m=101 addresses next EIP+16.
        # Moving by 32 bytes changes the displacement to -16.
        head = bytes.fromhex(size + "67" + opcode) + bytes([5 | reg << 3])
        moved = head + (-16).to_bytes(4, "little", signed=True)
        yield operation + ",[EIP+16]", Expectation(
            head + (16).to_bytes(4, "little"), InstructionType.ARITHMETIC, "+", moved.hex(),
            ",".join(sorted(inputs)), writes,
        )


@pytest.mark.parametrize("label,case", list(gpr_address_overrides()))
def test_gpr_address_overrides(label: str, case: Expectation) -> None:
    isa = create_isa("x86_64")
    check_encoding(isa, label, case.data, case)
    check_prefixes(isa, label, case.data)
    item = isa.disassemble(Image(case.data, BASE), BASE)
    assert isa._mnemonic(item) == label.split()[0]
    width = 2 if label.startswith("MOVSXD AX") else 4
    assert [s.size for s in item.depends_on if s.name == "ram"] == [width]
    if "[EIP" in label:
        assert isa._stack_access(item).ranges == []
        return
    assert isa._stack_access(item).ranges is None
    assert isa._accesses_below_rsp(item, 0, 0)
    displacement = 24 if "[ESP" in label else 16
    assert isa.add_extra_stack_space(item, 8).original_data == case.data[:-4] + displacement.to_bytes(4, "little")


def movsxd_words() -> Iterator[tuple[str, Expectation]]:
    """SDM 325383-064US vol. 2B p. 4-124. 66 63 /r transfers just the low word."""
    for operands, raw, reads, writes, move in (
        ("AX,CX", "6663c1", "RCX", "RAX", "="),
        ("R8W,R9W", "664563c1", "R9", "R8", "="),
        ("AX,[RSP+16]", "6663442410", "RSP,ram", "RAX", "="),
        ("R8W,[R12+16]", "664563442410", "R12,ram", "R8", "="),
        ("AX,[RIP+16]", "66630510000000", "ram", "RAX", "666305f0ffffff"),
    ):
        yield "MOVSXD " + operands, Expectation(
            bytes.fromhex(raw), InstructionType.ARITHMETIC, "+", move, reads, writes,
        )


@pytest.mark.parametrize("label,case", list(movsxd_words()))
def test_movsxd_word(label: str, case: Expectation) -> None:
    isa = create_isa("x86_64")
    check_encoding(isa, label, case.data, case)
    check_prefixes(isa, label, case.data)
    item = isa.disassemble(Image(case.data, BASE), BASE)
    assert isa._mnemonic(item) == "MOVSXD"
    assert [s.size for s in item.depends_on if s.name == "ram"] == ([2] if "[" in label else [])
    stack = "[RSP" in label
    assert isa._stack_access(item).ranges == ([("RSP", 16, 2)] if stack else [])
    assert not isa._accesses_below_rsp(item, 0, None)
    adjusted = bytes.fromhex("6663442418") if stack else case.data
    assert isa.add_extra_stack_space(item, 8).original_data == adjusted


@pytest.mark.parametrize("bits,raw,name,width,reads,writes", [
    # SDM ARPL 63 /r in IA-32 with 32-bit and 16-bit addressing.
    (32, "63442410", "ARPL", 2, "EAX,ESP,ram", "flags,ram"),
    (32, "6663442410", "ARPL", 2, "EAX,ESP,ram", "flags,ram"),
    (32, "676300", "ARPL", 2, "DS,EAX,EBX,ESI,ram", "flags,ram"),
    (32, "66676300", "ARPL", 2, "DS,EAX,EBX,ESI,ram", "flags,ram"),
    (32, "67c4e278f31b", "BLSI", 4, "EBP,EDI,SS,ram", "EAX,flags"),
    # Address and operand sizes are independent in long mode.
    (64, "63442410", "MOVSXD", 4, "RSP,ram", "RAX"),
    # SDM vol. 2A §2.2.1.2. REX.W takes precedence over 66H.
    (64, "664863442410", "MOVSXD", 4, "RSP,ram", "RAX"),
    (64, "66674863442410", "MOVSXD", 4, "RSP,ram", "RAX"),
    (64, "67c4e2f8f31b", "BLSI", 8, "RBX,ram", "RAX,flags"),
    (64, "67c4e2f3f603", "MULX", 8, "RBX,RDX,ram", "RAX,RCX"),
    # VEX.66.0F 63 selects VPACKSSWB, a different instruction map.
    (64, "67c5e9630b", "VPACKSSWB", 16, "RBX,ZMM2,ram", "ZMM1"),
])
def test_gpr_address_controls(bits: int, raw: str, name: str, width: int, reads: str, writes: str) -> None:
    isa = create_isa(TARGETS[bits])
    data = bytes.fromhex(raw)
    check_encoding(isa, raw, data, Expectation(data, InstructionType.ARITHMETIC, "+", "=", reads, writes))
    check_prefixes(isa, raw, data)
    item = isa.disassemble(Image(data, BASE), BASE)
    assert isa._mnemonic(item) == name
    assert [s.size for s in item.depends_on if s.name == "ram"] == [width]


INVALID_GPR_SELECTORS = (
    "67c4e278f303", "67c4e278f323",  # F3 extensions /0, /4 are reserved.
    "67c4e27cf31b", "67c4e277f603",  # SDM BLSI, MULX require VEX.L=0.
    "f0676303",                     # SDM MOVSXD and ARPL forbid LOCK.
    "f0666303", "f06663c1",
    "67c4e2786303",                 # No 0F38 63 in SDM Table A-4.
    # SDM vol. 2A §2.7. Legacy 66H cannot precede EVEX. Neither
    # 0F3A 63 operand can select the legacy 16-bit MOVSXD operation.
    "6662f37c086303", "6662f37c0863c1",
)


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("raw", INVALID_GPR_SELECTORS)
def test_invalid_gpr_address_selectors(bits: int, raw: str) -> None:
    isa = create_isa(TARGETS[bits])
    image = Image(bytes.fromhex(raw), BASE)
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError):
            decode(image, BASE)
    assert list(isa.decode_range(image, BASE, BASE + 1)) == [None]


GPR_REGISTERS = (
    ("c4e278f3d8", "BLSI", "RAX", "RAX,flags"),
    ("c4e278f3d0", "BLSMSK", "RAX", "RAX,flags"),
    ("c4e278f3c8", "BLSR", "RAX", "RAX,flags"),
    ("c4e273f6c0", "MULX", "RAX,RDX", "RAX,RCX"),
    ("4863c1", "MOVSXD", "RCX", "RAX"),
    ("63c1", "MOVSXD", "RCX", "RAX"),
    ("6663c1", "MOVSXD", "RCX", "RAX"),
)


@pytest.mark.parametrize("raw,name,reads,writes", GPR_REGISTERS)
def test_gpr_address_registers(raw: str, name: str, reads: str, writes: str) -> None:
    """SDM vol. 2A §2.1.1 reserves 67H on these register-only operands."""
    isa = create_isa("x86_64")
    data = bytes.fromhex(raw)
    check_encoding(isa, name, data, Expectation(data, InstructionType.ARITHMETIC, "+", "=", reads, writes))
    check_prefixes(isa, name, data)
    assert isa._mnemonic(isa.disassemble(Image(data, BASE), BASE)) == name
    for prefix in (b"\x67", b"\x64\x67", b"\x67\x65"):
        image = Image(prefix + data, BASE)
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(image, BASE)
        assert list(isa.decode_range(image, BASE, BASE + 1)) == [None]


def _width(op: Operands, form: str, broadcast: bool) -> int | None:
    # SDM vol. 2A §3.1.1.3. The mN field gives bits. This check covers
    # scalar and packed contiguous operands, independently of the number
    # of per-element reads used to implement a packed calculation.
    if form in {"LOCK", "XACQUIRE", "XRELEASE"}:
        return 1  # These examples prefix ADD byte [BX], 1.
    label = form.split(None, 1)[1].split(",")[op.args.index("MEM")].strip()
    if broadcast:
        if op.name == "VSQRTPD":
            # The transcription has m32bcst at VL=128 and 256. SDM
            # SQRTPD specifies m64bcst at all three vector lengths.
            return 8
        label = label.split("/")[-1].split("bcst")[0]
    if op.name in {"SGDT", "SIDT"}:
        return 2 + op.bits // 8  # Limit followed by the entire base.
    if op.name == "LDDQU":
        return 16
    if label == "m2byte":
        return 2
    compound = re.fullmatch(r"m(\d+)&(\d+)", label)
    if compound:
        return (int(compound[1]) + int(compound[2])) // 8
    if form == "MOV r/m64,Sreg":
        # 8C always stores a 16-bit segment selector to memory.
        return 2
    match = re.search(r"(?:^|[ /])m(8|16|32|64|80|128|256|512)(?:fp|int|bcd|dec)?(?=$|[ /{])", label)
    if match:
        return int(match[1]) // 8
    # The stack walk cannot infer a complete contiguous range for a far
    # pointer, a bounds table, a page invalidation or a state image.
    assert label in {"m16:16", "m16:32", "m16:64", "mib", "m14/28byte", "m94/108byte", "m512byte", "mem", "m"}, form
    return None


def _stack_operand(bits: int, data: bytes) -> bytes:
    # Tables 2-2 and 2-3. Replace [BX] with [SP-8] using disp32,
    # SIB scale=1, no scalar index and stack base. Keep reg/opcode.
    offset = modrm_offset(data, bits)
    assert data[offset] & 0xc7 == 3
    sib = bytes((data[offset] & 0x38 | 0x84, 0x24))
    return data[:offset] + sib + bytes.fromhex("f8ffffff") + data[offset + 1:]


@pytest.mark.parametrize("bits,total,exact,stores", [(32, 3225, 3186, 463), (64, 3517, 3465, 613)])
def test_static_memory_operands(bits: int, total: int, exact: int, stores: int) -> None:
    isa = create_isa(TARGETS[bits])
    checked = known = written = 0
    for key, data in pins(bits).items():
        number, _, *variant = key.split("/")
        row = INDEX[int(number) - 2]
        op = operands(bits, row.form, row.assembly, data, *variant)
        if op.address != {op.reg("BX")} or "MEM" not in op.args:
            continue
        # Change just the effective address. For example, CMPXCHG8B
        # still reads EBX for the replacement value (SDM vol. 2A).
        op = replace(op, address=frozenset({op.reg("SP")}))
        reads, writes = effects(op, data)
        if "ram" not in reads | writes or op.name in {"BNDCL", "BNDCN", "BNDCU", "UD0", "UD1"}:
            continue  # Address-only hints, bounds comparisons and #UD.
        width = _width(op, row.form, key.endswith("/bcst"))
        encoded = _stack_operand(bits, data)
        label = f"{key} {row.form} [{op.reg('SP')}-8]"
        check_encoding(isa, label, encoded, expectation_for_operands(op, encoded))
        check_intel_prefixes(isa, label, encoded)
        checked += 1
        ins = isa.disassemble(Image(encoded, BASE), BASE)
        assert ins.original_data == encoded, key
        ranges = isa._stack_memory_accesses(ins)
        if width is None or op.name in {"BT", "BTC", "BTR", "BTS"} and not op.args[1].isdigit():
            # SDM BT. A register bit offset can select another word.
            assert ranges is None, key
            continue
        # SDM POP calculates [SP-8] after the operand-sized increment.
        displacement = width - 8 if op.name == "POP" else -8
        assert ranges == [(op.reg("SP"), displacement, width)], (key, row.form, encoded.hex())
        known += 1
        # CALL and PUSH write the implicit stack slot and tail transfers
        # include ABI clobbers. Their explicit memory operand is a read.
        if ("ram" in writes and op.args[0] == "MEM" and reads != tracked(bits)
                and op.name not in {"CALL", "PUSH", "JMP"}):
            assert [s.size for s in ins.modifies if s.name == "ram"] == [width], key
            written += 1
    assert (checked, known, written) == (total, exact, stores)
