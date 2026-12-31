"""A32 ALUWritePC branch targets and placement, DDI 0406C.c A2.3.2 and A5.2."""

from __future__ import annotations

from pathlib import Path

import pytest
from unicorn import Uc, UC_ARCH_ARM, UC_MODE_ARM, arm_const

from ir import Address, InstructionType as Kind
from isa import create_isa
from isa.cortex_m3.armv7a_alu import pc_write, pc_write_branch_target, pc_write_sites, pc_write_values
from isa.isa import DecodedFlow
from test.isa.manual_cases import Image, check_prefixes
from test.isa.test_arm_profiles import _assemble


# Source address 0x1000. Entries are raw ALU results with C clear and C set.
# A None means that the condition fails. Thumb destinations carry a low one.
CASES = [
    ("lsl pc,pc,#1", 0xE1A0F08F, 0x2004, "add pc,pc,#4", "pc", (0x2010, 0x2010)),
    ("mov pc,pc", 0xE1A0F00F, 0xFFC, "add pc,pc,#4", "pc", (0x1008, 0x1008)),
    ("rrx pc,pc", 0xE1A0F06F, 0xFF0, "eor pc,pc,pc,rrx", "pc xpsr", (0x804, 0x80000804)),
    ("movne pc,pc", 0x11A0F00F, 0x1020, "subne pc,pc,#32", "pc xpsr", (0x1008, 0x1008)),
    ("mov pc,#13", 0xE3A0F00D, 0x1020, "mov pc,#13", "", (13, 13)),
    ("mvn pc,#0", 0xE3E0F000, 0x1020, "mvn pc,#0", "", (0xFFFFFFFF, 0xFFFFFFFF)),
    ("orr pc,pc,#3", 0xE38FF003, 0x1004, "sub pc,pc,#1", "pc", (0x100B, 0x100B)),
    ("eorne pc,pc,#4", 0x122FF004, 0x1008, "subne pc,pc,#4", "pc xpsr", (0x100C, 0x100C)),
    ("and pc,pc,#255", 0xE20FF0FF, 0x1020, "mov pc,#8", "pc", (8, 8)),
    ("bic pc,pc,#4", 0xE3CFF004, 0x1004, "bic pc,pc,#4", "pc", (0x1008, 0x1008)),
    ("eor pc,pc,pc", 0xE02FF00F, 0x1020, "eor pc,pc,pc", "pc", (0, 0)),
    ("sub pc,r1,r1", 0xE041F001, 0x1020, "sub pc,r1,r1", "r1", (0, 0)),
    ("add pc,pc,r1,lsr #32", 0xE08FF021, 0xFFC, "add pc,pc,#4", "pc r1", (0x1008, 0x1008)),
    ("adc pc,pc,#0", 0xE2AFF000, 0xFFC, "adc pc,pc,#4", "pc xpsr", (0x1008, 0x1009)),
    ("sbc pc,pc,#0", 0xE2CFF000, 0x1004, "sbc pc,pc,#4", "pc xpsr", (0x1007, 0x1008)),
    ("rsc pc,pc,#0", 0xE2EFF000, 0x1004, "rsc pc,pc,#4", "pc xpsr", (0xFFFFEFF7, 0xFFFFEFF8)),
    ("adccs pc,pc,#0", 0x22AFF000, 0x1004, "subcs pc,pc,#3", "pc xpsr", (None, 0x1009)),
    ("adchi pc,pc,#0", 0x82AFF000, 0x1004, "subhi pc,pc,#3", "pc xpsr", (None, 0x1009)),
    ("adccc pc,pc,#0", 0x32AFF000, 0x1004, "subcc pc,pc,#4", "pc xpsr", (0x1008, None)),
]


def _execute(pc: int, raw: bytes, carry: int, expected: int, *, zero: bool = False, r1: int = 0x1234) -> None:
    cpu = Uc(UC_ARCH_ARM, UC_MODE_ARM)
    for page in {pc & ~4095, expected & ~4095}:
        cpu.mem_map(page, 4096)
    cpu.mem_write(pc, raw)
    flags = carry << 29 | int(zero) << 30
    cpu.reg_write(arm_const.UC_ARM_REG_CPSR, 0x10 | flags)
    cpu.reg_write(arm_const.UC_ARM_REG_R1, r1)
    cpu.emu_start(pc, pc + 4, count=1)
    assert cpu.reg_read(arm_const.UC_ARM_REG_PC) == expected & ~1
    assert cpu.reg_read(arm_const.UC_ARM_REG_CPSR) & 0xF0000020 == flags | (expected & 1) << 5


@pytest.mark.parametrize("source,word,site,replacement,reads,results", CASES)
def test_alu_write_pc(
    tmp_path: Path, source: str, word: int, site: int, replacement: str, reads: str,
    results: tuple[int | None, int | None],
) -> None:
    isa = create_isa("armv7a")
    start = 0x1000
    raw = _assemble(tmp_path, isa.name, source)
    assert raw == word.to_bytes(4, "little")
    check_prefixes(isa, source, raw)
    item = isa.disassemble(Image(raw, start), start)
    assert {s.name for s in item.depends_on} == set(reads.split())
    assert {s.name for s in item.modifies} == {"pc"}
    targets = list(dict.fromkeys(value & ~1 for value in results if value is not None))
    predicated = word >> 28 != 14
    for pc, code in ((start, raw), (site, _assemble(tmp_path, isa.name, replacement))):
        assert isa.can_encode(item, pc) and isa.required_length(item, pc) == 4
        moved = isa.relocate_instruction(item, pc)
        destinations = targets + ([pc + 4] if predicated else [])
        flow = DecodedFlow(pc, 4, Kind.BRANCH, tuple(map(Address.absolute, destinations)))
        assert moved.type is Kind.BRANCH and tuple(moved.flows_to) == flow.flows_to
        image = Image(code, pc)
        assert moved == isa.disassemble(image, pc)
        assert isa.decode_flows(image, pc) == flow
        assert list(isa.decode_range(image, pc, pc + 1)) == [flow]
        assert list(isa.decode_control_flow_range(image, pc, pc + 1)) == [flow]
        assert isa.fallthrough_target(moved) == (pc + 4 if predicated else None)
        assert not isa.is_outlinable(moved) and not isa.can_reorder_across(moved)
        choices = {pc + 4, start + 4, *targets, *(target | 1 for target in targets)}
        assert list(isa.iter_control_flow_references(image, pc, pc + 1, choices)) == [(pc, t) for t in destinations]
        assert not list(isa.iter_address_references(image, pc, pc + 1, choices))
        for carry, target in enumerate(results):
            _execute(pc, code, carry, pc + 4 if target is None else target)
            if word >> 28 in (1, 8):
                _execute(pc, code, carry, pc + 4, zero=True)


@pytest.mark.parametrize("word,targets", [
    (0xE1A0F06F, (0x804, 0x80000804)),  # RRX
    (0xE2CFF004, (0x1002, 0x1004)),  # SBC can explicitly target the next word.
    (0x12CFF004, (0x1002, 0x1004, 0x1004)),
    (0xE201F001, (0,)),  # AND pc,r1,#1 selects state but the address is fixed.
    (0xE08FF001, (None,)),  # ADD pc,pc,r1
    (0xE2AFF001, (None, 0x1008)),  # With C set the low pair is 10.
    (0x32AFF001, (0x1008, 0x1004)),  # CC excludes the invalid carry.
])
def test_alu_write_alternatives(word: int, targets: tuple[int | None, ...]) -> None:
    isa = create_isa("armv7a")
    image = Image(word.to_bytes(4, "little"), 0x1000)
    item = isa.disassemble(image, image.base)
    assert item.type is Kind.BRANCH
    assert item.flows_to == [Address.unknown_local() if v is None else Address.absolute(v) for v in targets]
    assert isa.fallthrough_target(item) == (0x1004 if word >> 28 != 14 else None)
    choices = {0, 0x1002, 0x1004, 0x1008, 0x804, 0x80000804}
    assert list(isa.iter_control_flow_references(image, 0x1000, 0x1001, choices)) == [
        (0x1000, t) for t in targets if t is not None
    ]
    if word != 0x32AFF001:
        with pytest.raises(ValueError):
            isa.set_instruction_target(item, Address.absolute(0x2000))


@pytest.mark.parametrize("word", [
    0xE3A0F00E, 0xE3E0F001, 0xE38FF002, 0xE1A0F12F, 0x22AFF001, 0x82AFF001,
])
def test_alu_write_invalid_target(word: int) -> None:
    """BXWritePC rejects a known ARM target with bit one set."""
    isa = create_isa("armv7a")
    image = Image(word.to_bytes(4, "little"), 0x1000)
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError):
            decode(image, image.base)
    assert list(isa.decode_range(image, image.base, image.base + 1)) == [None]
    assert not list(isa.iter_control_flow_references(image, 0x1000, 0x1001, {0, 2, 14, 0x402, 0x1004, 0x100A}))


def test_alu_write_retarget() -> None:
    isa = create_isa("armv7a")
    for word, state in ((0x11A0F00F, 0), (0x138FF003, 1)):
        item = isa.disassemble(Image(word.to_bytes(4, "little"), 0x1000), 0x1000)
        for address in (0x1010, 0x1012 if state else 0x2001004):
            target = Address.absolute(address)
            patched = isa.set_instruction_target(item, target)
            assert patched.type is Kind.BRANCH and patched.flows_to == [target, Address.absolute(0x1004)]
            _execute(0x1000, patched.original_data, 0, address | state)
            _execute(0x1000, patched.original_data, 1, 0x1004, zero=True)
        for invalid in (Address.unknown_local(), Address.absolute(0x1011), Address.absolute(1 << 32),
                        Address.absolute(0x200100C), Address.absolute(0x1414 if state else 0x1012)):
            with pytest.raises(ValueError):
                isa.set_instruction_target(item, invalid)


def test_alu_write_movement_limits() -> None:
    isa = create_isa("armv7a")
    item = isa.disassemble(Image(bytes.fromhex("0ff0a0e1"), 0x1000), 0x1000)
    for at in (0xFFFFFFFC, 0x400000):
        assert isa.can_encode(item, at)
        moved = isa.relocate_instruction(item, at)
        assert moved.flows_to == [Address.absolute(0x1008)]
    for at in (-4, 0x1002, 0x77443300, 1 << 32):
        assert not isa.can_encode(item, at)
        for action in (isa.required_length, isa.relocate_instruction):
            with pytest.raises(ValueError):
                action(item, at)
    wrapped = isa.disassemble(Image(bytes.fromhex("0ff0a0e1"), 0xFFFFFFFC), 0xFFFFFFFC)
    assert wrapped.flows_to == [Address.absolute(4)]
    assert isa.can_encode(wrapped, 0)
    assert isa.relocate_instruction(wrapped, 0).flows_to == wrapped.flows_to


def test_alu_write_mvn(tmp_path: Path) -> None:
    isa = create_isa("armv7a")
    raw = _assemble(tmp_path, isa.name, "mvnne pc,pc")
    item = isa.disassemble(Image(raw, 0x12FFF8), 0x12FFF8)
    assert isa.can_encode(item, 0x77443300)
    moved = isa.relocate_instruction(item, 0x77443300)
    assert moved.original_data == _assemble(tmp_path, isa.name, "mvnne pc,#0x130000")
    assert moved.flows_to == [Address.absolute(0xFFECFFFE), Address.absolute(0x77443304)]
    _execute(0x77443300, moved.original_data, 0, 0xFFECFFFF)


def test_alu_write_partially_known_target() -> None:
    # AND pc,r1,pc,RRX. A wrapped PC=0 gives zero when carry is
    # clear. With carry set the high bit of R1 selects the address.
    isa = create_isa("armv7a")
    image = Image(bytes.fromhex("6ff001e0"), 0xFFFFFFF8)
    item = isa.disassemble(image, image.base)
    assert item.flows_to == [Address.unknown_local(), Address.absolute(0)]
    assert list(isa.iter_control_flow_references(image, image.base, image.base + 1, {0})) == [(image.base, 0)]
    assert not isa.can_encode(item, 0x1000)


@pytest.mark.parametrize("opcode", [*range(8), 12, 13, 14, 15])
def test_alu_write_pc_operand_fields(opcode: int) -> None:
    """Use the equivalent Rd=R0 operation to observe the raw ALU result independently."""
    isa = create_isa("armv7a")
    cpu = Uc(UC_ARCH_ARM, UC_MODE_ARM)
    pcs = (0x1234, 0x81234564)
    for pc in pcs:
        cpu.mem_map(pc & ~4095, 4096)

    def observe(word: int, pc: int) -> tuple[int, int]:
        # Redirect the result before BXWritePC applies alignment or state.
        # The register forms use only PC inputs. R0 is never a source.
        cpu.mem_write(pc, (word & ~0xF000).to_bytes(4, "little"))
        cpu.ctl_remove_cache(pc, pc + 4)
        results = []
        for carry in (0, 1):
            cpu.reg_write(arm_const.UC_ARM_REG_CPSR, 0x10 | carry << 29)
            cpu.emu_start(pc, pc + 4, count=1)
            results.append(cpu.reg_read(arm_const.UC_ARM_REG_R0))
        return results[0], results[1]

    rn = 0 if opcode in (13, 15) else 15
    base = 0xE000F000 | opcode << 21 | rn << 16
    operands = [field << 5 | 15 for field in range(128)]
    operands.extend(0x2000000 | rotation << 8 | byte for rotation in range(16) for byte in (0, 1, 2, 3, 129, 255))
    for operand in operands:
        word = base | operand
        for pc, destination in (pcs, pcs[::-1]):
            results = observe(word, pc)
            image = Image(word.to_bytes(4, "little"), pc)
            valid = list(dict.fromkeys(value & ~1 for value in results if value & 3 != 2))
            if not valid:
                with pytest.raises(ValueError):
                    isa.disassemble(image, pc)
                continue
            item = isa.disassemble(image, pc)
            targets = [Address.absolute(value) for value in valid]
            if any(value & 3 == 2 for value in results):
                targets.insert(0, Address.unknown_local())
            assert item.type is Kind.BRANCH and item.flows_to == targets, (hex(word), hex(pc))
            assert list(isa.iter_control_flow_references(image, pc, pc + 1, set(valid))) == [(pc, t) for t in valid]
            if isa.can_encode(item, destination):
                moved = isa.relocate_instruction(item, destination)
                assert moved.type == item.type and moved.flows_to == targets
                code = int.from_bytes(moved.original_data, "little")
                # The two addresses are outside direct B reach of each other.
                if code >> 24 == 0xEA:
                    delta = ((code & 0xFFFFFF) ^ 0x800000) - 0x800000
                    assert results == ((destination + 8 + delta * 4) % 2**32,) * 2
                else:
                    assert observe(code, destination) == results, (hex(word), hex(code))


def test_alu_write_predicates() -> None:
    """A8.3.1. Only CS, HI and CC fix the carry on a taken path."""
    isa = create_isa("armv7a")
    for condition in range(15):
        word = (condition << 28 | 0x02CFF004).to_bytes(4, "little")
        image = Image(word, 0x1000)
        expected = [0x1004] if condition in (2, 8) else [0x1002] if condition == 3 else [0x1002, 0x1004]
        if condition != 14:
            expected.append(0x1004)
        branch = isa.disassemble(image, image.base)
        assert branch.flows_to == list(map(Address.absolute, expected))
        assert list(isa.iter_control_flow_references(image, 0x1000, 0x1001, {0x1002, 0x1004})) == [
            (0x1000, target) for target in expected
        ]


def test_alu_write_register_rebase(tmp_path: Path) -> None:
    """One input is variable. Preserve its contribution, including the state bit."""
    isa = create_isa("armv7a")
    raw = _assemble(tmp_path, isa.name, "add pc,pc,r1")
    item = isa.disassemble(Image(raw, 0x100), 0x100)
    assert isa.can_encode(item, 0x104)
    moved = isa.relocate_instruction(item, 0x104)
    assert moved.original_data == _assemble(tmp_path, isa.name, "add pc,r1,#264")
    assert moved.flows_to == [Address.unknown_local()]
    for pc, code in ((0x100, raw), (0x104, moved.original_data)):
        for r1 in (0, 1, 3, 4, 0xF12345):
            _execute(pc, code, 0, 0x108 + r1, r1=r1)
    # When the register selects only the state, the numerical address is
    # fixed. Replacing it by an unconditional branch would lose the state.
    raw = _assemble(tmp_path, isa.name, "and pc,r1,pc,lsr #12")
    item = isa.disassemble(Image(raw, 0x1000), 0x1000)
    assert item.flows_to == [Address.absolute(0)] and isa.can_encode(item, 0x2000)
    moved = isa.relocate_instruction(item, 0x2000)
    assert moved.original_data == _assemble(tmp_path, isa.name, "and pc,r1,#1")
    for r1 in (0, 1):
        _execute(0x1000, raw, 0, r1, r1=r1)
        _execute(0x2000, moved.original_data, 0, r1, r1=r1)
    # With one variable operand AND agrees at zero, ORR at all ones.
    for source in ("and pc,r1,pc", "orr pc,r1,pc", "rrx pc,pc"):
        raw = _assemble(tmp_path, isa.name, source)
        item = isa.disassemble(Image(raw, 0x1000), 0x1000)
        assert not isa.can_encode(item, 0x1020)
        with pytest.raises(ValueError):
            isa.relocate_instruction(item, 0x1020)


def test_alu_write_placements() -> None:
    """B requires one ARM result. ADR and ADC/SBC have gaps between rotated bytes."""
    for word in (0xF1A0F00F, 0xE1A0F11F, 0xE1B0F00F, 0xE1A0E00F, 0xE1A1F00F, 0xE300F000, 0xE310F000):
        assert not pc_write(word) and not pc_write_values(word, 0x1000)
    assert pc_write_branch_target(0xE1A0F08F, 0x1000) == 0x2010
    for word in (0xE38FF001, 0xE38FF002, 0xE2AFF000, 0xE08FF001, 0xE1A0F06F):
        assert pc_write_branch_target(word, 0x1000) is None
    for word in (0xE3A0F00D, 0xE02FF00F, 0xE08FF001, 0xE001F62F, 0xE0C1F001):
        assert pc_write_sites(word, 0x1000) is None
    assert pc_write_sites(0xE1A0F06F, 0x1000) == set()  # RRX requires a shift.
    sites = pc_write_sites(0xE1A0F00F, 0x400000)
    assert sites is not None and 0x400410 in sites and 0x40040C not in sites
    carry = pc_write_sites(0xE2AFF000, 0x400000)
    # ADC #1040, SBC #255 and RSC #1 give the original pair. SBC #1039 does not fit.
    assert carry is not None and {0x3FFBF0, 0x400100, 0xFFBFFFF0} <= carry and 0x400410 not in carry
