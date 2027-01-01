"""Operand and placement boundaries in DDI 0403E.e, 0406C.c, 0553A.e and 0602."""

from __future__ import annotations

from pathlib import Path

from capstone import CS_ARCH_ARM, CS_MODE_THUMB, Cs
import pytest
from unicorn import Uc, UC_ARCH_ARM, UC_MODE_THUMB, arm_const

from ir import Address, InstructionType as Kind
from isa import create_isa
from test.isa.manual_cases import BASE, Expectation, Image, check_encoding
from test.isa.test_arm_profiles import _assemble
from test.isa.test_armv7a_pc_write import _execute

_THUMB = ("cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33", "armv7a_thumb")


def _invalid(name: str, raw: bytes, pc: int = BASE) -> None:
    isa = create_isa(name)
    image = Image(raw, pc)
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError):
            decode(image, pc)
    assert list(isa.decode_range(image, pc, pc + 1)) == [None]
    assert not list(isa.decode_control_flow_range(image, pc, pc + 1))


@pytest.mark.parametrize("data", ["6de90201", "7de90201"])
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Capstone 6.0.0a11 flags pre-indexed SP")
def test_capstone_sp_pair(data: str) -> None:
    decoder = Cs(CS_ARCH_ARM, CS_MODE_THUMB)
    decoder.detail = True
    assert not next(decoder.disasm(bytes.fromhex(data), BASE, 1)).illegal


@pytest.mark.parametrize("name", _THUMB)
@pytest.mark.parametrize("load", [False, True])
def test_preindexed_sp_pair(name: str, load: bool, tmp_path: Path) -> None:
    """The writeback base may be SP. Neither transferred register may be SP or PC."""
    op = "ldrd" if load else "strd"
    reads, writes = ("mem,sp", "r0,r1,sp") if load else ("r0,r1,sp", "mem,sp")
    first = 0xE97D if load else 0xE96D
    for delta in (-1020, -8, 8, 1020):
        asm = f"{op} r0,r1,[sp,#{delta}]!"
        raw = _assemble(tmp_path, name, asm)
        pin = (first | (128 if delta > 0 else 0)).to_bytes(2, "little") + bytes((abs(delta) // 4, 1))
        check_encoding(create_isa(name), asm, raw, Expectation(pin, Kind.ARITHMETIC, "+", "=", reads, writes), rejected=[BASE + 1])
    for pair in (0xD1, 0x0D, 0xF1, 0x0F, 0x00):
        raw = first.to_bytes(2, "little") + bytes((2, pair))
        if pair or load:
            _invalid(name, raw)
        else:
            check_encoding(create_isa(name), "repeated store", raw, Expectation(raw, Kind.ARITHMETIC, "+", "=", "r0,sp", "mem,sp"))


@pytest.mark.parametrize("name", _THUMB)
def test_sp_shift(name: str) -> None:
    for first in (0x0D, 0x1D, 0xAD, 0xBD):
        for shift in range(4):
            for amount in (0, 1, 2, 3, 4, 31):
                raw = bytes((first, 0xEB, (amount & 3) << 6 | shift << 4 | 1, (amount >> 2) << 4 | 13))
                if shift or amount > 3:
                    _invalid(name, raw)
                else:
                    flags = ",xpsr" if first & 16 else ""
                    check_encoding(create_isa(name), "SP shift", raw, Expectation(
                        raw, Kind.ARITHMETIC, "+", "=", "r1,sp" + flags, "sp" + flags))
        # A different destination admits larger shifts.
        raw = bytes((first, 0xEB, 1, 0x10))
        assert create_isa(name).decode_flows(Image(raw, BASE), BASE).type is Kind.ARITHMETIC


@pytest.mark.parametrize("opcode", [0xE7E00051, 0xE7A00051])
def test_a32_extract_width(opcode: int) -> None:
    for start in range(32):
        raw = (opcode | (31 - start) << 16 | start << 7).to_bytes(4, "little")
        check_encoding(create_isa("armv7a"), "extract", raw, Expectation(raw, Kind.ARITHMETIC, "+", "=", "r1", "r0"))
        if start:
            _invalid("armv7a", (opcode | (32 - start) << 16 | start << 7).to_bytes(4, "little"))


def test_m33_nonsecure_sg(tmp_path: Path) -> None:
    data = _assemble(tmp_path, "cortex_m33", "sg")
    isa = create_isa("cortex_m33")
    check_encoding(isa, "sg", data, Expectation(bytes.fromhex("7fe97fe9"), Kind.NOP, "+", "=", "-", "-", move=2))
    for name in _THUMB:
        if name != isa.name:
            _invalid(name, data)
    image = Image(bytes.fromhex("08bf") + data, BASE)
    items = [isa.disassemble(image, pc) for pc in (BASE, BASE + 2)]
    isa.apply_decode_context(items)
    assert not items[1].depends_on and not items[1].modifies


@pytest.mark.parametrize("pc", [0x1000, 0xfffffff8, 0xfffffffc])
def test_bx_pc_targets(tmp_path: Path, pc: int) -> None:
    """DDI 0406C.c A8.8.27. Only the A32 form can keep the state using B."""
    for name, bias in (("armv7a", 8), ("armv7a_thumb", 4)):
        isa = create_isa(name)
        raw = _assemble(tmp_path, name, "bx pc")
        target = (pc + bias) & 0xffffffff
        image = Image(raw, pc)
        assert list(isa.iter_control_flow_references(image, pc, pc + 1, {target})) == [(pc, target)]
        assert not list(isa.iter_control_flow_references(image, pc, pc + 1, {target ^ 4}))
        reason = "A narrow branch cannot select ARM state" if isa.thumb else ""
        fixup = "fixed" if isa.thumb else "f8ffffea"
        check_encoding(isa, "bx pc", raw, Expectation(raw, Kind.BRANCH, str(bias), fixup, "pc", "pc",
                                                       reason, address_bits=32), origin=pc)
        if isa.thumb:
            _invalid(name, raw, pc + 2)


def test_a32_predicated_exchange(tmp_path: Path) -> None:
    isa = create_isa("armv7a")
    for cond in range(15):
        raw = ((cond << 28) | 0x012fff1f).to_bytes(4, "little")
        item = isa.disassemble(Image(raw, 0x1000), 0x1000)
        assert item.flows_to == list(map(Address.absolute, [0x1008] + [0x1004] * (cond < 14)))
        assert isa.can_encode(item, 0x1020)
        copy = isa.relocate_instruction(item, 0x1020)
        assert copy.original_data == (cond << 28 | 0x0afffff8).to_bytes(4, "little")
        assert copy.flows_to == list(map(Address.absolute, [0x1008] + [0x1024] * (cond < 14)))
        assert isa.set_instruction_target(item, Address.absolute(0x1040)).flows_to[0].value == 0x1040
    for asm in ("bx pc", "bxne pc"):
        for address, source in ((0x1000, asm), (0x1020, asm.replace("bx", "b").replace("pc", ".-24"))):
            for zero in (False, True):
                _execute(address, _assemble(tmp_path, isa.name, source), 0, address + 4 if zero and "ne" in asm else 0x1008, zero=zero)


@pytest.mark.parametrize("name", _THUMB)
def test_wide_adr_movw(tmp_path: Path, name: str) -> None:
    isa = create_isa(name)
    for src, delta, result in ((0x1000, 4, 0x1004), (0x1002, 0, 0x1000), (0xfffc, 3, 0xffff),
                               (0xfffffffc, 4, 0)):
        raw = _assemble(tmp_path, name, f"adr.w r8,.{delta:+d}")
        item = isa.disassemble(Image(raw, src), src)
        dest = 0x18002
        assert isa.can_encode(item, dest)
        assert isa.required_length(item, dest) == 4
        copy = isa.relocate_instruction(item, dest)
        assert copy.original_data == _assemble(tmp_path, name, f"movw r8,#{result}")
        assert copy == isa.disassemble(Image(copy.original_data, dest), dest)
        assert not copy.depends_on and copy.modifies == item.modifies
        for pc, code in ((src, raw), (dest, copy.original_data)):
            if pc >= 0xfffff000:
                continue
            cpu = Uc(UC_ARCH_ARM, UC_MODE_THUMB)
            cpu.mem_map(pc & ~4095, 8192)
            cpu.mem_write(pc, code)
            cpu.emu_start(pc | 1, 0, count=1)
            assert cpu.reg_read(arm_const.UC_ARM_REG_R8) == result
    for asm, address in (("adr.w r8,.+6", 0xfffc), ("ldr.w r8,[pc]", 0x1000)):
        raw = _assemble(tmp_path, name, asm)
        assert not isa.can_encode(isa.disassemble(Image(raw, address), address), 0x18002)


@pytest.mark.parametrize("name", _THUMB)
def test_reserved_sp_shift(name: str) -> None:
    for first in (0x0D, 0x1D, 0xAD, 0xBD):
        _invalid(name, bytes((first, 0xEB, 1, 0x8D)))


@pytest.mark.parametrize("raw", ["7847", "6847", "e847", "f847"])
def test_m33_exchange_register(raw: str) -> None:
    _invalid("cortex_m33", bytes.fromhex(raw))
    for name in _THUMB:
        assert create_isa(name).decode_flows(Image(bytes.fromhex("7047"), BASE), BASE).type is Kind.RET
    if raw != "f847":
        for name in _THUMB[:-2]:
            assert create_isa(name).decode_flows(Image(bytes.fromhex(raw), BASE), BASE)


@pytest.mark.parametrize("name", _THUMB)
def test_shifted_register_encoding(name: str) -> None:
    """The second halfword starts with (0) across the shifted-register table."""
    for low in (0x11, 0x31):  # PKH with T=1 is undefined, independently of tb.
        _invalid(name, bytes((0xc2, 0xea, low, 0)))
    for op in (0, 1, 2, 3, 4, 6, 8, 10, 11, 13, 14):
        for flags in (0, 1):
            if op == 6 and flags:
                continue
            first = (0xEA02 | op << 5 | flags << 4).to_bytes(2, "little")
            for low, high in ((1, 0), (0x4E, 0x7C)):
                raw = first + bytes((low, high))
                if op == 6 and name == "cortex_m3":
                    _invalid(name, raw)
                else:
                    isa = create_isa(name)
                    assert isa.disassemble(Image(raw, BASE), BASE).type is Kind.ARITHMETIC
                _invalid(name, first + bytes((low, high | 128)))


@pytest.mark.parametrize("name", _THUMB)
def test_add_sub_register_matrix(name: str) -> None:
    """Exercise aliasing, CMN/CMP, SP forms and the PC exclusions together."""
    isa = create_isa(name)
    regs = (0, 1, 7, 8, 12, 13, 14, 15)
    for op in (0, 16, 160, 176):
        for n in regs:
            for d in regs:
                for m in regs:
                    raw = bytes((op | n, 0xEB, m, d))
                    legal = (n != 15 and m not in (13, 15) and (d != 13 or n == 13)
                             and (d != 15 or bool(op & 16)))
                    try:
                        flow = isa.decode_flows(Image(raw, BASE), BASE)
                    except ValueError:
                        assert not legal, raw.hex()
                    else:
                        assert legal and flow.type is Kind.ARITHMETIC, raw.hex()


@pytest.mark.parametrize("name", _THUMB)
def test_wide_adr_modified(tmp_path: Path, name: str) -> None:
    isa = create_isa(name)
    for target, asm in ((0x10000, "mov.w r8,#0x10000"), (0x1010101, "mov.w r8,#0x1010101"),
                        (0x12001200, "mov.w r8,#0x12001200"), (0x80000000, "mov.w r8,#0x80000000"),
                        (0xffffff00, "mvn.w r8,#255"), (0xfffeffff, "mvn.w r8,#0x10000")):
        src = (target & ~3) - 4
        raw = _assemble(tmp_path, name, f"adr.w r8,.+{target-src}")
        item = isa.disassemble(Image(raw, src), src)
        dest = 0x18002
        assert isa.can_encode(item, dest) and isa.required_length(item, dest) == 4
        copy = isa.relocate_instruction(item, dest)
        assert copy.original_data == _assemble(tmp_path, name, asm)
        image = Image(copy.original_data, dest)
        assert copy == isa.disassemble(image, dest)
        assert not copy.depends_on and copy.modifies == item.modifies
        pointer = target & ~1
        assert (dest, pointer) in isa.iter_address_references(image, dest, dest + 4, {pointer})
        for pc, code in ((src, raw), (dest, copy.original_data)):
            cpu = Uc(UC_ARCH_ARM, UC_MODE_THUMB)
            cpu.mem_map(pc & ~4095, min(8192, (1 << 32) - (pc & ~4095)))
            cpu.mem_write(pc, code)
            cpu.reg_write(arm_const.UC_ARM_REG_APSR, 0xB0000000)
            cpu.emu_start(pc | 1, pc + 4, count=1)
            assert cpu.reg_read(arm_const.UC_ARM_REG_R8) == target
            assert cpu.reg_read(arm_const.UC_ARM_REG_APSR) & 0xF0000000 == 0xB0000000


def test_far_bx_pc(tmp_path: Path) -> None:
    isa = create_isa("armv7a")
    raw = _assemble(tmp_path, isa.name, "bxne pc")
    for src, site, asm in ((0xff8, 0x4000000, "movne pc,#0x1000"),
                           (0x3001234, 0x1001234, "addne pc,pc,#0x2000000"),
                           (0xfffffef8, 0x4000000, "mvnne pc,#255")):
        item = isa.disassemble(Image(raw, src), src)
        assert isa.can_encode(item, site) and isa.required_length(item, site) == 4
        moved = isa.relocate_instruction(item, site)
        assert moved.original_data == _assemble(tmp_path, isa.name, asm)
        assert moved == isa.disassemble(Image(moved.original_data, site), site)
        assert moved.flows_to == [Address.absolute(src + 8), Address.absolute(site + 4)]
        for pc, code in ((src, raw), (site, moved.original_data)):
            for zero in (True, False):
                _execute(pc, code, 1, pc + 4 if zero else src + 8, zero=zero)
        far = isa.disassemble(Image(raw, site), site)
        assert isa.set_instruction_target(far, Address.absolute(src + 8)) == moved
        for bad in (src + 9, src + 10, 1 << 32):
            with pytest.raises(ValueError):
                isa.set_instruction_target(far, Address.absolute(bad))
    src = 0x3001234
    item = isa.disassemble(Image(raw, src), src)
    assert not isa.can_encode(item, 0x1001230)


@pytest.mark.parametrize("name", _THUMB)
def test_thumb_modified_immediates(name: str) -> None:
    """ThumbExpandImm_C forbids a zero byte only for the three replication modes."""
    isa = create_isa(name)
    for op in (0, 1, 2, 3, 4, 8, 10, 11, 13, 14):
        for flags in (0, 1):
            n = 15 if op in (2, 3) else 2
            first = (0xf000 | op << 5 | flags << 4 | n).to_bytes(2, "little")
            for pattern in range(5):
                for byte in (0, 1):
                    raw = first + bytes((byte, pattern << 4))
                    if byte == 0 and 1 <= pattern <= 3:
                        _invalid(name, raw)
                    else:
                        assert isa.disassemble(Image(raw, BASE), BASE).type is Kind.ARITHMETIC


@pytest.mark.parametrize("name", _THUMB)
def test_logical_register_matrix(name: str) -> None:
    """DDI 0406C.c A6.3 shifted register table, including aliases and holes."""
    isa = create_isa(name)
    regs = (1, 13, 14, 15)
    for op in (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 14, 15):
        for s in (0, 1):
            for n in regs:
                for d in regs:
                    for m in regs:
                        first = (0xea00 | op << 5 | s << 4 | n).to_bytes(2, "little")
                        raw = first + bytes((m, d))
                        legal = (op not in (5, 7, 9, 12, 15) and m not in (13, 15)
                                 and (op != 6 or not s and name != "cortex_m3")
                                 and n != 13 and (n != 15 or op in (2, 3))
                                 and d != 13 and (d != 15 or s and op in (0, 4)))
                        if op == 2 and n == 15 and not s:  # MOV.W permits one SP operand.
                            legal = d != 15 and m != 15 and (d != 13 or m != 13)
                        try:
                            flow = isa.decode_flows(Image(raw, BASE), BASE)
                        except ValueError:
                            assert not legal, raw.hex()
                        else:
                            assert legal and flow.type is Kind.ARITHMETIC, raw.hex()


def test_a32_move_register_fields() -> None:
    """DDI 0406C.c A8.8.102 and .115 reserve Rn on MOV/MVN immediates."""
    isa = create_isa("armv7a")
    for opcode in (0xe3a00001, 0xe3e00001):
        for d in (0, 13, 14, 15):
            for n in range(16):
                word = opcode | n << 16 | d << 12
                # An ARM-state PC destination must be word aligned.
                if d == 15 and opcode == 0xe3e00001:
                    word |= 2
                data = word.to_bytes(4, "little")
                if n:
                    _invalid(isa.name, data)
                else:
                    assert isa.disassemble(Image(data, BASE), BASE).type is (Kind.BRANCH if d == 15 else Kind.ARITHMETIC)


@pytest.mark.parametrize("name", _THUMB)
def test_thumb_move_sp(name: str) -> None:
    for first in (0x4f, 0x5f):
        for d, m in ((13, 13), (13, 1), (1, 13)):
            raw = bytes((first, 0xea, m, d))
            if d == m or first == 0x5f:
                _invalid(name, raw)
            else:
                assert create_isa(name).disassemble(Image(raw, BASE), BASE).type is Kind.ARITHMETIC
            # LSR #32 is a different alias. Neither operand may be SP.
            _invalid(name, bytes((first, 0xea, m | 16, d)))


@pytest.mark.parametrize("name", _THUMB)
def test_thumb_mov_pc_pc(name: str) -> None:
    """MOV T1 branches without interworking, even two bytes past word alignment."""
    isa = create_isa(name)
    raw = bytes.fromhex("ff46")
    for pc in (0x1000, 0x1002, 0xfffffffc, 0xfffffffe):
        image = Image(raw, pc)
        target = (pc + 4) & 0xffffffff
        item = isa.disassemble(image, pc)
        assert item.type is Kind.BRANCH and item.flows_to == [Address.absolute(target)]
        assert isa.decode_flows(image, pc).flows_to == tuple(item.flows_to)
        assert {state.name for state in item.depends_on} == {state.name for state in item.modifies} == {"pc"}
        assert list(isa.iter_control_flow_references(image, pc, pc + 1, {target, 0})) == [(pc, target)]
        assert not list(isa.iter_address_references(image, pc, pc + 1, {target}))
        for delta in (-2048, -2046, 2, 2048, 2050):
            site = (pc + delta) & 0xffffffff
            legal = -2046 <= delta <= 2048
            assert isa.can_encode(item, site) == legal
            if legal:
                expected = (0xe000 | ((-delta // 2) & 2047)).to_bytes(2, "little")
                assert isa.required_length(item, site) == 2
                moved = isa.relocate_instruction(item, site)
                assert moved == isa.disassemble(Image(expected, site), site)
                assert moved.flows_to == item.flows_to
            else:
                with pytest.raises(ValueError):
                    isa.relocate_instruction(item, site)
        assert isa.set_instruction_target(item, Address.absolute(pc)).original_data.hex() == "fee7"
        with pytest.raises(ValueError):
            isa.set_instruction_target(item, Address.absolute(pc | 1))
    for pc in (0x1000, 0x1002):
        for site, code in ((pc, raw), (pc + 2, bytes.fromhex("ffe7"))):
            cpu = Uc(UC_ARCH_ARM, UC_MODE_THUMB)
            cpu.mem_map(0x1000, 4096)
            cpu.mem_write(site, code)
            cpu.emu_start(site | 1, 0, count=1)
            assert cpu.reg_read(arm_const.UC_ARM_REG_PC) == pc + 4
            assert cpu.reg_read(arm_const.UC_ARM_REG_CPSR) & 0x20


@pytest.mark.parametrize("name", _THUMB)
def test_thumb_mov_it(name: str) -> None:
    isa = create_isa(name)
    for mask, word, legal in ((8, 0x0008, False), (8, 0x003f, False), (8, 0x0048, True),
                              (8, 0x4608, True), (8, 0x46ff, True), (4, 0x46ff, False)):
        image = Image(bytes((mask, 0xbf)) + word.to_bytes(2, "little") + bytes.fromhex("00bf"), BASE)
        items = [isa.disassemble(image, pc) for pc in (BASE, BASE + 2, BASE + 4)]
        flow = isa.decode_flows(image, BASE + 2)
        if legal:
            isa.apply_decode_context(items)
            predicated, _ = isa.apply_flow_context(image, flow, mask)
            assert list(predicated.flows_to) == items[1].flows_to
            if word == 0x46ff:
                assert items[1].flows_to == [Address.absolute(BASE + 6), Address.absolute(BASE + 4)]
                assert not isa.can_encode(items[1], BASE + 4)
        else:
            with pytest.raises(ValueError, match="Thumb IT"):
                isa.apply_decode_context(items)
            with pytest.raises(ValueError, match="Thumb IT"):
                isa.apply_flow_context(image, flow, mask)
