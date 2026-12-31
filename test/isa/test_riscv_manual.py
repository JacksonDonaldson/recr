"""RISC-V instruction listings by extension and XLEN."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from ir import Address, BasicBlock, Function, Instruction, InstructionType
from isa import create_isa
from isa.isa import DecodedFlow, ISA
from isa.sleigher import SlaSpec
from test.isa.manual_cases import BASE, Image, check_encoding, check_placements
from test.isa.riscv_assembly import assemble, assembled_cases, text_bytes
from test.isa.riscv_manual import extension_case, scalar_case
from uplifter import Uplifter


@pytest.mark.parametrize("xlen,base", [(32, "ilp32"), (64, "lp64")])
@pytest.mark.parametrize("suffix", ["", "f", "d"])
def test_riscv_manual_encodings(xlen: int, base: str, suffix: str, tmp_path: Path) -> None:
    isa = create_isa(f"riscv{xlen}")
    cases = list(assembled_cases(tmp_path, xlen, abi=base + suffix))
    check_placements((case for _, case in cases), (358, 16, 12) if xlen == 32 else (492, 15, 11))
    for label, case in cases:
        check_encoding(isa, label, case.data, case)


def _reject_link_move(isa: ISA, item: Instruction, destination: int) -> None:
    assert isa.can_encode(item, item.address)
    assert isa.required_length(item, item.address) == item.length
    assert isa.relocate_instruction(item, item.address) == item
    assert not isa.can_encode(item, destination)
    with pytest.raises(ValueError):
        isa.required_length(item, destination)
    with pytest.raises(ValueError):
        isa.relocate_instruction(item, destination)


@pytest.mark.parametrize("bits,encoding,link", [
    (32, "ef004000", "ra"), (32, "ef024000", "t0"), (32, "0920", "ra"),
    (64, "ef004000", "ra"), (64, "ef024000", "t0"),
])
def test_link_to_continuation_wraps(bits: int, encoding: str, link: str) -> None:
    """RV32I §1.1.4.1 permits obtaining the local PC with JAL +4."""
    isa = create_isa(f"riscv{bits}")
    raw = bytes.fromhex(encoding)
    pc = (1 << bits) - len(raw)
    image = Image(raw, pc)
    item = isa.disassemble(image, pc)
    assert link in {s.name for s in item.modifies}
    assert item.flows_to == [Address.absolute(0)]
    assert isa.decode_flows(image, pc) == DecodedFlow(pc, len(raw), InstructionType.CALL, tuple(item.flows_to))
    # Both possible moves would still reach address zero.
    for destination in (pc - 4, 4):
        _reject_link_move(isa, item, destination)


@pytest.mark.parametrize("bits,encoding,nearby", [
    (32, "ef000004", "ef008000"), (32, "ef020004", "ef028000"), (32, "8120", "1920"),
    (64, "ef000004", "ef008000"), (64, "ef020004", "ef028000"),
])
def test_move_call_onto_continuation(bits: int, encoding: str, nearby: str) -> None:
    """A direct call to PC+64 must not return to its own entry after a move."""
    isa = create_isa(f"riscv{bits}")
    raw = bytes.fromhex(encoding)
    for target in (0x1040, 1 << bits):
        pc = target - 64
        item = isa.disassemble(Image(raw, pc), pc)
        collision = target - len(raw)
        _reject_link_move(isa, item, collision)
        dest = collision - 4
        assert isa.can_encode(item, dest)
        assert isa.required_length(item, dest) == len(raw)
        moved = isa.relocate_instruction(item, dest)
        assert moved.original_data == bytes.fromhex(nearby)
        assert moved.flows_to == [Address.absolute(target % (1 << bits)), Address.absolute(dest + len(raw))]
        assert moved == isa.disassemble(Image(moved.original_data, dest), dest)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("link", [1, 5])
@pytest.mark.parametrize("immediate,target", [(260, 260), (261, 260), (1, 0), (-7, -8), (-2048, -2048)])
def test_jalr_zero_base_continuation(bits: int, link: int, immediate: int, target: int) -> None:
    """RV32I §1.1.5.1. JALR sign-extends the displacement then clears bit zero."""
    isa = create_isa(f"riscv{bits}")
    word = (immediate & 0xfff) << 20 | link << 7 | 0x67
    raw = word.to_bytes(4, "little")
    collision = (target - 4) % (1 << bits)
    callee = Address.absolute(target % (1 << bits))
    for pc, dest in ((collision, 0x3000), (0x3000, collision)):
        image = Image(raw, pc)
        item = isa.disassemble(image, pc)
        flows = (callee,) if pc == collision else (callee, Address.absolute(pc + 4))
        assert item.flows_to == list(flows)
        assert isa.decode_flows(image, pc) == DecodedFlow(pc, 4, InstructionType.CALL_INDIRECT, flows)
        _reject_link_move(isa, item, dest)

    # An adjacent placement preserves the target while moving the return.
    item = isa.disassemble(Image(raw, 0x3000), 0x3000)
    nearby = collision - 4
    assert isa.can_encode(item, nearby)
    assert isa.required_length(item, nearby) == 4
    moved = isa.relocate_instruction(item, nearby)
    assert moved.original_data == raw
    assert moved.flows_to == [callee, Address.absolute(collision)]
    assert moved == isa.disassemble(Image(raw, nearby), nearby)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("encoding,kind", [
    ("67005010", InstructionType.BRANCH),         # jalr zero,261(zero)
    ("e7005510", InstructionType.CALL_INDIRECT),  # jalr ra,261(a0)
    ("e7025510", InstructionType.CALL_INDIRECT),  # jalr t0,261(a0)
    ("8295", InstructionType.CALL_INDIRECT),      # c.jalr a1
])
def test_jalr_unlinked_or_unknown(bits: int, encoding: str, kind: InstructionType) -> None:
    isa = create_isa(f"riscv{bits}")
    raw = bytes.fromhex(encoding)
    # A wrapped continuation is zero. An unknown target also has a
    # zero placeholder in the IR, which does not prove a collision.
    last = (1 << bits) - len(raw)
    for pc, dest in ((0x100, 0x200), (0x200, 0x100), (last, 0x200), (0x200, last)):
        item = isa.disassemble(Image(raw, pc), pc)
        assert item.type is kind
        assert isa.can_encode(item, dest)
        assert isa.required_length(item, dest) == len(raw)
        moved = isa.relocate_instruction(item, dest)
        assert moved == isa.disassemble(Image(raw, dest), dest)
        if kind is InstructionType.BRANCH:
            assert moved.flows_to == [Address.absolute(0x104)]
        else:
            continuation = (dest + len(raw)) % (1 << bits)
            assert moved.flows_to == [Address.unknown_nonlocal(), Address.absolute(continuation)]


FENCES = {"fence.tso": 0x8330000F, "hfence.vvma": 0x22B50073, "hfence.gvma": 0x62B50073}


@pytest.mark.parametrize("xlen", [32, 64])
@pytest.mark.parametrize("mnemonic", FENCES)
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Ghidra 12.2 lacks these fence encodings")
def test_stock_riscv_fences(xlen: int, mnemonic: str) -> None:
    isa = create_isa(f"riscv{xlen}")
    filename = "riscv.ilp32d.sla" if xlen == 32 else "riscv.lp64d.sla"
    spec = SlaSpec(isa.spec.path.with_name(filename))
    assert spec.resolve(FENCES[mnemonic].to_bytes(4, "little"), isa.context) is not None


@pytest.mark.parametrize("xlen", [32, 64])
@pytest.mark.parametrize("mnemonic", FENCES)
def test_riscv_fence_operands(xlen: int, mnemonic: str) -> None:
    isa = create_isa(f"riscv{xlen}")
    word = FENCES[mnemonic]
    for value in ([word] if mnemonic == "fence.tso" else [word, word & ~0x1FF8000, word | 0x1FF8000]):
        data = value.to_bytes(4, "little")
        item = isa.disassemble(Image(data, BASE), BASE)
        assert isa.spec.mnemonic(isa.spec.resolve(data, isa.context)) == mnemonic
        assert item.modifies == item.depends_on
        assert {s.name for s in item.modifies} >= {"ram", "csreg", "ra", "v31"}
        assert not isa.is_outlinable(item) and not isa.can_reorder_across(item)
        check_encoding(isa, mnemonic, data, scalar_case(mnemonic, data, data))
    for bit in ((13, 14) if mnemonic == "fence.tso" else (7, 25, 28)):
        raw = (word ^ (1 << bit)).to_bytes(4, "little")
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(Image(raw, BASE), BASE)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("funct3", [0, 1], ids=["fence", "fence.i"])
def test_riscv_fence_fields(bits: int, funct3: int) -> None:
    """RV32I §1.1.7 Table 3 and Zifencei. Implementations ignore unused fields."""
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}i_zifencei")
    base = create_isa(f"riscv{bits}", march=f"rv{bits}i")
    # Flip every ignored bit and check the fields set together. Reserved
    # FENCE modes retain the two ordering masks and act as normal fences.
    template = 0x8330000F | funct3 << 12
    fields = [*range(7, 12), *range(15, 32)]
    words = {template ^ (1 << bit) for bit in fields}
    words.add(template | sum(1 << bit for bit in fields))
    words.update(mode << 28 | masks << 20 | funct3 << 12 | 0x0F
                 for mode in range(16) for masks in (0, 0x12, 0x33, 0xFF))
    for word in sorted(words):
        raw = word.to_bytes(4, "little")
        mnemonic = "fence.i" if funct3 else "fence.tso" if word >> 20 == 0x833 else "fence"
        label = f"{mnemonic} {word:#010x}"
        check_encoding(isa, label, raw, scalar_case(mnemonic, raw, raw))
        assert isa.spec.mnemonic(isa._resolve(raw, BASE)) == mnemonic, label
        item = isa.disassemble(Image(raw, BASE), BASE)
        assert not isa.can_reorder_across(item) and not isa.is_outlinable(item), label
        if funct3:
            for decode in (base.disassemble, base.decode_flows):
                with pytest.raises(ValueError, match="requires zifencei"):
                    decode(Image(raw, BASE), BASE)
            assert not base.can_encode(item, BASE + 4)
        else:
            check_encoding(base, label, raw, scalar_case(mnemonic, raw, raw))


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("op", ["csrrw", "csrrs", "csrrc", "csrrwi", "csrrsi", "csrrci"])
def test_misa_write_alignment(bits: int, op: str, tmp_path: Path) -> None:
    """Privileged §3.1.1 and Zicsr Table 1. Suppression observes the next PC."""
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}ic_zicsr")
    masks = [str(i) for i in range(32)] if op.endswith("i") else ["zero", "a1"]
    forms = [(csr, mask, f"{op} {rd},{csr},{mask}") for rd in ("zero", "a0")
             for csr in ("misa", "mscratch") for mask in masks]
    source = ".option norvc\n" + "".join(f"{asm}\n" for _, _, asm in forms)
    data = text_bytes(assemble(tmp_path, bits, source))
    assert len(data) == 4 * len(forms)
    for i, (csr, mask, asm) in enumerate(forms):
        raw = data[4 * i:4 * (i + 1)]
        # The C bit is the third letter in misa. CSRRS and CSRRSI only
        # set bits. An unknown GPR can supply either value.
        contains_c = mask.isnumeric() and int(mask) % 8 >= 4
        sensitive = csr == "misa" and (
            op == "csrrw" or (op == "csrrc" and mask != "zero")
            or (op == "csrrwi" and not contains_c)
            or (op == "csrrci" and contains_c)
        )
        expected = scalar_case(asm, raw, raw)
        for origin in (BASE, BASE + 2):
            changed = (origin ^ 2) + 8
            check_encoding(isa, asm, raw, replace(expected, move=4 if sensitive else changed - origin),
                           origin=origin, rejected=(changed, origin - 2) if sensitive else ())
            item = isa.disassemble(Image(raw, origin), origin)
            assert not isa.can_reorder_across(item) and not isa.is_outlinable(item), asm


@pytest.mark.parametrize("delta,encoding", [
    (-0x80000000, "17050080"), (0x7ffff000, "17f5ff7f"),
])
def test_auipc_rv64_signed_limits(delta: int, encoding: str) -> None:
    """RV64I AUIPC adds a sign-extended 32-bit U immediate to its PC."""
    isa = create_isa("riscv64")
    raw = bytes.fromhex("17050000")
    origin = 1 << 32
    destination = origin - delta
    limit = destination + (4096 if delta < 0 else -4096)
    expected = scalar_case("auipc a0,0", raw, bytes.fromhex(encoding))
    check_encoding(isa, "auipc a0,0", raw, replace(expected, move=-delta),
                   origin=origin, rejected=(limit, destination + 2, destination - 2))


@pytest.mark.parametrize("bits", [32, 64])
def test_auipc_discarded_result(bits: int) -> None:
    """RV32I §1.1.9 Table 4 reserves AUIPC x0 as a HINT. Zicfilp assigns it to LPAD."""
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}i")
    protected = create_isa(f"riscv{bits}", march=f"rv{bits}i_zicfilp")
    for immediate in (0, 1, 0x7FFFF, 0x80000, 0xFFFFF):
        raw = (immediate << 12 | 0x17).to_bytes(4, "little")
        hint = f"auipc zero,{immediate:#x}"
        pad = f"lpad {immediate:#x}"
        expected = scalar_case(hint, raw, raw)
        for delta in (4, 4096, -4096):
            check_encoding(isa, hint, raw, replace(expected, move=delta))
        check_encoding(protected, pad, raw, extension_case(bits, "i_zicfilp", pad, raw))
        for other, source in ((isa, protected), (protected, isa)):
            item = source.disassemble(Image(raw, BASE), BASE)
            assert not other.can_encode(item, BASE + 4)
            for encode in (other.required_length, other.relocate_instruction):
                with pytest.raises(ValueError, match="cannot reinterpret"):
                    encode(item, BASE + 4)
        for rd in (1, 31):
            # A genuine integer result keeps the low 12 bits of its PC.
            word = immediate << 12 | rd << 7 | 0x17
            item = isa.disassemble(Image(word.to_bytes(4, "little"), BASE), BASE)
            site = BASE - 4 if immediate == 0x80000 else BASE + 4
            assert not isa.can_encode(item, site)
            for encode in (isa.required_length, isa.relocate_instruction):
                with pytest.raises(ValueError, match="multiple of 0x1000"):
                    encode(item, site)


@pytest.mark.parametrize("bits", [32, 64])
def test_semihosting_jal_immediates(bits: int) -> None:
    """RV32I §§1.1.5, 1.1.8. Only JAL bits 15:12 are free in 6f ?0 13 10."""
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}ic")
    word_aligned = create_isa(f"riscv{bits}", march=f"rv{bits}i")
    suffix = bytes.fromhex("f001 73001000 13507040")
    # Bits 31, 30:21, 20 and 19:16 encode J[20]=0, J[10:1]=0x80,
    # J[11]=1 and J[19:16]=3. The low parcel supplies J[15:12].
    for pc in (BASE, BASE + 2):
        expected = {pc + 0x30900 + n * 4096 for n in range(16)}
        code = Image(suffix, pc + 4)
        assert isa.semihosting_jump_targets(code, pc) == expected
        assert not word_aligned.semihosting_jump_targets(code, pc)
        for n in range(len(suffix)):
            assert not isa.semihosting_jump_targets(Image(suffix[:n], pc + 4), pc)
            for bit in range(8):
                changed = bytearray(suffix)
                changed[n] ^= 1 << bit
                assert not isa.semihosting_jump_targets(Image(bytes(changed), pc + 4), pc)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("original,other,displacement,delta,plus4,plus6", [
    # JAL x0 and BEQ t1,ra. J[15:12] and B[4:1] are in the low parcel.
    ("6f001310", "6f101310", 0x30900, 0x1000, "6f004000", "6f006000"),
    ("63001310", "63011310", 0x100, 2, "63021300", "63031300"),
])
def test_semihosting_retarget(
    bits: int, original: str, other: str, displacement: int, delta: int, plus4: str, plus6: str,
) -> None:
    """RV32I §1.1.5, §1.1.8. Only the upper branch parcel is visible to EBREAK."""
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}ic")
    marker = bytes.fromhex(original)
    suffix = bytes.fromhex("f001 73001000 13507040")
    near = bytes.fromhex(plus4)
    for raw, allowed, expected, refused in (
        (marker, displacement + delta, bytes.fromhex(other), 4),
        (near, 6, bytes.fromhex(plus6), displacement),
    ):
        item = isa.disassemble(Image(raw + suffix, BASE), BASE)
        changed = isa.set_instruction_target(item, Address.absolute(BASE + allowed))
        assert changed.original_data == expected
        assert changed.flows_to[0] == Address.absolute(BASE + allowed)
        for branch in (item, changed):
            with pytest.raises(ValueError, match="semihosting"):
                isa.set_instruction_target(branch, Address.absolute(BASE + refused))
        assert item.original_data == raw
        if raw == near:
            # At a new site there is no neighboring breakpoint. Moving
            # two bytes down changes the displacement from +4 to +6.
            assert isa.can_encode(item, BASE - 2)
            relocated = isa.relocate_instruction(item, BASE - 2)
            assert relocated == isa.disassemble(Image(bytes.fromhex(plus6), BASE - 2), BASE - 2)
    # With SRAI by six there is no debugger marker to preserve.
    plain = isa.disassemble(Image(marker + suffix[:-2] + bytes.fromhex("6040"), BASE), BASE)
    assert isa.set_instruction_target(plain, Address.absolute(BASE + 4)).original_data == near
    # With IALIGN=32 the apparent EBREAK at PC+6 cannot be executed.
    aligned = create_isa(f"riscv{bits}", march=f"rv{bits}i")
    plain = aligned.disassemble(Image(near + suffix, BASE), BASE)
    function = Function("branch", 0, BASE, 4)
    function.basic_blocks.append(BasicBlock(Address.absolute(BASE), function, [plain]))
    assert aligned.tail_context(function)
    assert aligned.set_instruction_target(plain, Address.absolute(BASE + displacement)).original_data == marker


@pytest.mark.parametrize("bits", [32, 64])
def test_semihosting_exit_parcel(bits: int) -> None:
    """C 2.0 CL format. The last 16 bits of the exit shift can be an independent C.LW."""
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}ic")
    for entry in ("1310e001", "1310f001"):
        data = bytes.fromhex(f"{entry} 73001000 13507040")
        item = isa.disassemble(Image(data, BASE), BASE + 10)
        assert item.original_data == bytes.fromhex("7040") and item.length == 2
        assert {state.name for state in item.depends_on} == {"s0", "ram"}
        assert {state.name for state in item.modifies} == {"a2"}
        assert isa.can_encode(item, BASE + 10) and isa.relocate_instruction(item, BASE + 10) == item
        if entry == "1310f001":
            assert item.context_dependent and not isa.can_encode(item, BASE)
            for encode in (isa.required_length, isa.relocate_instruction):
                with pytest.raises(ValueError, match="semihosting"):
                    encode(item, BASE)
        else:
            assert not item.context_dependent and isa.can_encode(item, BASE)
            assert isa.relocate_instruction(item, BASE).original_data == bytes.fromhex("7040")


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("profile", ["i", "ic"])
def test_semihosting_external_references(bits: int, profile: str) -> None:
    """Semihosting 1.0 §1.1. The debugger can read either neighboring word across a boundary."""
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}{profile}")
    code = bytes.fromhex("1310f001 73001000 13507040")
    for gap in (0, 2):
        # A gap leaves one parcel of the marker on the same side as EBREAK.
        for start, end, observed in ((0, 4 - gap, 0), (8 + gap, 12, 8 + gap)):
            def references(data: bytes) -> list[tuple[int, int]]:
                return list(isa.semihosting_references(Image(data, BASE), BASE + start, BASE + end))

            expected = [(BASE + 4, BASE + observed)] if gap == 0 or profile == "ic" else []
            assert references(code) == expected
            for i in range(len(code)):
                changed = bytearray(code)
                changed[i] ^= 1
                assert references(bytes(changed)) == (expected if start <= i < end else [])
    image = Image(code, BASE)
    assert not list(isa.semihosting_references(image, BASE, BASE + 12))
    if profile == "ic":
        # Only C.ADDI4SPN belongs to this two-byte function.
        assert list(isa.semihosting_references(image, BASE + 2, BASE + 4)) == [(BASE + 4, BASE + 2)]


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("profile", ["i", "ic"])
def test_riscv_semihosting(bits: int, profile: str) -> None:
    """RV32I §§1.1.8–9. A debugger recognizes the exact three 32-bit words."""
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}{profile}")
    entry, trap, exit_ = (bytes.fromhex(raw) for raw in ("1310f001", "73001000", "13507040"))
    start = BASE + (2 if profile == "ic" else 0)
    for asm, raw in zip(("slli zero,zero,31", "ebreak", "srai zero,zero,7"), (entry, trap, exit_), strict=True):
        check_encoding(isa, asm, raw, scalar_case(asm, raw, raw))

    class Parcels(Image):
        # Map one parcel at a time, including when consecutive words wrap.
        def read(self, address: int, length: int) -> bytes:
            assert 0 <= address < (1 << bits) and address + length <= (1 << bits)
            if length > 2:
                raise ValueError("read crosses parcel boundary")
            if address < self.base:
                address += 1 << bits
            return super().read(address, length)

    image = Parcels(entry + trap + exit_, start)
    for pc in (start, start + 4, start + 8):
        item = isa.disassemble(image, pc)
        assert item.context_dependent
        assert not isa.is_outlinable(item) and not isa.can_reorder_across(item)
        assert isa.can_encode(item, pc) and isa.required_length(item, pc) == 4
        assert isa.relocate_instruction(item, pc) == item
        for destination in (pc - 4, pc + 4):
            assert not isa.can_encode(item, destination)
            for encode in (isa.required_length, isa.relocate_instruction):
                with pytest.raises(ValueError, match="semihosting"):
                    encode(item, destination)

    limit = 1 << bits
    for at in (limit - 8, limit - 4):
        wrapped = Parcels(entry + trap + exit_, at)
        assert all(isa.disassemble(wrapped, (at + pos) % limit).context_dependent for pos in (0, 4, 8))
        assert list(isa.semihosting_references(wrapped, at, at + 4)) == [((at + 4) % limit, at)]
        assert list(isa.semihosting_references(wrapped, (at + 8) % limit, (at + 12) % limit)) == [
            ((at + 4) % limit, (at + 8) % limit),
        ]
    if profile == "ic":
        # Each real instruction fits, but a debugger reading the marker at
        # EBREAK - 4 sees the last two bytes and the first two bytes of memory.
        for suffix in ("f001", "f101"):
            wrapped = Parcels(bytes.fromhex("1308 1310" + suffix) + trap + exit_, limit - 4)
            assert bool(isa.semihosting_jump_targets(wrapped, limit - 4)) == (suffix == "f001")
            for pc in (limit - 4, 0, 2, 6):
                item = isa.disassemble(wrapped, pc)
                fixed = suffix == "f001" or pc == 2
                assert item.context_dependent is fixed, pc
                assert isa.can_encode(item, pc) and isa.relocate_instruction(item, pc) == item
                assert isa.can_encode(item, BASE) is not fixed
                if fixed:
                    for encode in (isa.required_length, isa.relocate_instruction):
                        with pytest.raises(ValueError, match="semihosting"):
                            encode(item, BASE)
                else:
                    assert isa.relocate_instruction(item, BASE).original_data == item.original_data
            for decode in (isa.disassemble, isa.decode_flows):
                with pytest.raises(ValueError, match="crosses the address limit"):
                    decode(wrapped, limit - 2)

    # Change each word by one bit. Even between the right markers, an
    # ECALL or a compressed EBREAK cannot request semihosting.
    neighbors = [
        bytes.fromhex("1310e001") + trap + exit_,
        entry + bytes.fromhex("73000000") + exit_,
        entry + trap + bytes.fromhex("13506040"),
    ]
    if profile == "ic":
        neighbors.append(entry + bytes.fromhex("0290") + exit_)
    for neighbor in neighbors:
        for pc in (start, start + 4, start + len(neighbor) - 4):
            item = isa.disassemble(Image(neighbor, start), pc)
            # A trailing service marker makes the word before EBREAK
            # observable even if it currently encodes a different HINT.
            protected = pc == start + 4 and neighbor[4:] == trap + exit_
            assert item.context_dependent is protected
            if pc != start + 4:
                assert isa.is_outlinable(item) and isa.can_reorder_across(item)
                assert isa.can_encode(item, pc + 4)
                assert isa.relocate_instruction(item, pc + 4).original_data == item.original_data


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("marker,first,second", [
    ("1310f001", "addi a6,t1,257", "c.addi4spn a2,sp,204"),
    ("1310f101", "addi a6,t1,257", "c.addi gp,28"),
    ("1210f001", "addi a6,tp,257", "c.addi4spn a2,sp,204"),
])
def test_riscv_semihosting_split_entry(bits: int, marker: str, first: str, second: str) -> None:
    # The debugger reads a word at EBREAK - 4. This marker is part
    # ADDI a6,t1,257 and part C.ADDI4SPN a2,sp,204. Both instructions
    # must remain in place. A one-bit change in either parcel frees both.
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}ic")
    data = bytes.fromhex(f"1308 {marker} 73001000 13507040")
    image = Image(data, BASE)
    fixed = marker == "1310f001"
    for asm, delta, width in ((first, 0, 4), (second, 4, 2)):
        pc = BASE + delta
        raw = data[delta:delta + width]
        expected = scalar_case(asm, raw, raw)
        check_encoding(isa, asm, raw, expected)  # Each operand can move in isolation.
        item = isa.disassemble(image, pc)
        assert item.address == pc and item.original_data == raw
        assert item.type == expected.kind and tuple(item.flows_to) == expected.flows(pc)
        assert ",".join(sorted(s.name for s in item.depends_on)) == expected.reads
        assert ",".join(sorted(s.name for s in item.modifies)) == expected.writes
        assert item.context_dependent is fixed
        assert isa.can_encode(item, pc) and isa.required_length(item, pc) == width
        assert isa.relocate_instruction(item, pc) == item
        assert isa.can_encode(item, pc + 32) is not fixed
        if fixed:
            assert not isa.is_outlinable(item) and not isa.can_reorder_across(item)
            # The two parcels cannot describe this context with IALIGN=32.
            word_aligned = create_isa(f"riscv{bits}", march=f"rv{bits}i")
            assert not word_aligned.can_encode(item, pc)
            for encode in (isa.required_length, isa.relocate_instruction):
                with pytest.raises(ValueError, match="semihosting"):
                    encode(item, pc + 32)
        else:
            assert isa.required_length(item, pc + 32) == width
            moved = isa.relocate_instruction(item, pc + 32)
            assert moved.address == pc + 32 and moved.original_data == raw
            assert moved == isa.disassemble(Image(raw, pc + 32), pc + 32)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("arch,lead,assembly,intrinsic_context", [
    ("gc", "4300", "fmadd.s ft0,ft6,ft1,ft2,rne", False),
    ("gc", "0720", "flw ft0,257(t1)", False),
    ("gcv", "d701", "vminu.vv v3,v1,v6,v0.t", True),
    ("ic_zicbop", "1360", "prefetch.r 256(t1)", True),
])
def test_riscv_semihosting_extension(
    bits: int, arch: str, lead: str, assembly: str, intrinsic_context: bool,
) -> None:
    """RV32I §1.1.8 applies to the observed bytes regardless of the first opcode."""
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}{arch}")
    raw = bytes.fromhex(lead + "1310")
    case = (scalar_case(assembly, raw, raw) if arch == "gc"
            else extension_case(bits, arch, assembly, raw))
    check_encoding(isa, assembly, raw, case, profile=arch)
    for shift in (6, 7):
        # SRAI x0,x0,6 differs from the service exit marker by one bit.
        image = Image(raw + bytes.fromhex(f"f001 73001000 1350{shift << 4:02x}40"), BASE)
        item = isa.disassemble(image, BASE)
        assert item.original_data == raw and item.type == case.kind
        assert tuple(item.flows_to) == case.flows(BASE)
        assert (",".join(sorted(s.name for s in item.depends_on)) or "-") == case.reads
        assert (",".join(sorted(s.name for s in item.modifies)) or "-") == case.writes
        assert item.context_dependent is (shift == 7 or intrinsic_context)
        assert isa.can_encode(item, BASE) and isa.required_length(item, BASE) == 4
        assert isa.relocate_instruction(item, BASE) == item
        if arch == "ic_zicbop":
            # Without Zicbop the same bits denote an ordinary ORI hint.
            base = create_isa(f"riscv{bits}", march=f"rv{bits}ic")
            assert not base.can_encode(item, BASE)
            assert not isa.can_encode(base.disassemble(image, BASE), BASE)
        if shift == 7:
            assert not isa.can_encode(item, BASE + 32)
            assert not isa.is_outlinable(item) and not isa.can_reorder_across(item)
            for encode in (isa.required_length, isa.relocate_instruction):
                with pytest.raises(ValueError, match="semihosting"):
                    encode(item, BASE + 32)
        else:
            assert isa.can_encode(item, BASE + 32) and isa.required_length(item, BASE + 32) == 4
            moved = isa.relocate_instruction(item, BASE + 32)
            assert moved == isa.disassemble(Image(raw, BASE + 32), BASE + 32)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("cut", [4, 8])
def test_riscv_semihosting_body_ranges(bits: int, cut: int) -> None:
    # The debugger can observe the three adjacent words even when metadata
    # describes the two sides of the breakpoint as separate body ranges.
    image = Image(bytes.fromhex("1310f001 73001000 13507040 67800000"), BASE)
    function = Function("worker", 0, BASE, 16)
    lifter = Uplifter(f"riscv{bits}", image)
    ranges = ((BASE, BASE + cut), (BASE + cut, BASE + 16))
    lifter.uplift_function(function, body_ranges=ranges)
    flags = {i.address: i.context_dependent for block in function.basic_blocks for i in block.instructions}
    assert flags == {BASE: True, BASE + 4: True, BASE + 8: True, BASE + 12: False}


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("assembly,word", [
    ("wfi", 0x10500073), ("hlv.b a0,(a1)", 0x6005C573),
    ("hlvx.hu a0,(a1)", 0x6435C573), ("hsv.b a0,(a1)", 0x62A5C073),
])
def test_privileged_operands(bits: int, assembly: str, word: int) -> None:
    # Privileged ISA machine WFI and H virtual-machine load/store instructions.
    # WFI records the interrupted continuation. The H accesses consult hstatus.SPVP.
    isa = create_isa(f"riscv{bits}")
    data = word.to_bytes(4, "little")
    check_encoding(isa, assembly, data, scalar_case(assembly, data, data))
    item = isa.disassemble(Image(data, BASE), BASE)
    assert not isa.is_outlinable(item) and not isa.can_reorder_across(item)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("assembly,raw", [
    ("addi a0,a0,1", "13051500"), ("vadd.vv v8,v24,v16", "57048803"),
    ("c.addi a0,1", "0505"),
])
def test_riscv_final_parcel(bits: int, assembly: str, raw: str) -> None:
    # RV32I instruction parcels and C IALIGN=16. The continuation wraps.
    # The image cannot supply a second parcel outside the address space.
    isa = create_isa(f"riscv{bits}")
    data = bytes.fromhex(raw)
    last = (1 << bits) - len(data)
    item = isa.disassemble(Image(data, BASE), BASE)
    assert isa.can_encode(item, last), assembly
    assert isa.required_length(item, last) == len(data)
    moved = isa.relocate_instruction(item, last)
    assert moved.original_data == data and moved.flows_to == [Address.absolute(0)]
    assert moved == isa.disassemble(Image(data, last), last)
    assert isa.decode_flows(Image(data, last), last).flows_to == (Address.absolute(0),)
    bad = last + 2
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError):
            decode(Image(data, bad), bad)
    assert not isa.can_encode(item, bad)
    for encode in (isa.required_length, isa.relocate_instruction):
        with pytest.raises(ValueError):
            encode(item, bad)
