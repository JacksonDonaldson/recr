"""Check ARMv7-A ThumbEE transitions executed in ordinary Thumb state."""

from __future__ import annotations

from capstone import CS_ARCH_ARM, CS_MODE_THUMB, Cs
import pytest

from ir import Address
from isa import create_isa
from test.isa.armv7a_manual import thumbee_transitions
from test.isa.manual_cases import BASE, Expectation, Image, check_encoding, check_placements


@pytest.mark.parametrize("name,case", tuple(thumbee_transitions()))
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Capstone 6.0.0a11 omits DDI 0406C.c A9.3.1")
def test_capstone_transitions(name: str, case: Expectation) -> None:
    insn = next(Cs(CS_ARCH_ARM, CS_MODE_THUMB).disasm(case.data, BASE, 1), None)
    assert insn is not None and insn.mnemonic == name


def test_transition_inventory() -> None:
    isa = create_isa("armv7a_thumb")
    rows = list(thumbee_transitions())
    check_placements((case for _, case in rows), (1, 0, 1))
    for name, case in rows:
        check_encoding(isa, name, case.data, case)
        item = isa.disassemble(Image(case.data, BASE), BASE)
        assert item.context_dependent == (name == "enterx")
        assert isa.is_outlinable(item) == (name == "leavex")
        with pytest.raises(ValueError):
            isa.set_instruction_target(item, Address.absolute(BASE + 16))


@pytest.mark.parametrize("pc", [BASE + 2, 0xFFFFFFFC])
def test_transition_references(pc: int) -> None:
    isa = create_isa("armv7a_thumb")
    target = (pc + 4) & 0xFFFFFFFF
    for name, case in thumbee_transitions():
        image = Image(case.data, pc)
        item = isa.disassemble(image, pc)
        assert item.flows_to == [Address.absolute(target)]
        assert isa.decode_flows(image, pc).flows_to == tuple(item.flows_to)
        assert isa.fallthrough_target(item) == (target if name == "leavex" else None)
        refs = list(isa.iter_control_flow_references(image, pc, pc + 1, {target, pc + 4}))
        assert refs == ([(pc, target)] if name == "enterx" else [])
        assert not list(isa.iter_control_flow_references(image, pc, pc + 1, {target + 2}))


@pytest.mark.parametrize("name,case", tuple(thumbee_transitions()))
@pytest.mark.parametrize("prefix", ["08bf", "04bf 00bf", "04bf"])
def test_transition_inside_it(prefix: str, name: str, case: Expectation) -> None:
    isa = create_isa("armv7a_thumb")
    data = bytes.fromhex(prefix)
    image = Image(data + case.data, BASE)
    items = [isa.disassemble(image, BASE + off) for off in range(0, len(data) + 1, 2)]
    with pytest.raises(ValueError, match=f"{name.upper()} inside a Thumb IT block"):
        isa.apply_decode_context(items)


def test_transition_encodings() -> None:
    for profile in ("cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33", "armv7a_thumb"):
        isa = create_isa(profile)
        for _, case in thumbee_transitions():
            # Bits in parentheses in the T1 diagram must have their specified values.
            invalid = [bytes([case.data[0] ^ 1]) + case.data[1:], case.data[:3] + b"\x8e",
                       case.data[:2] + bytes([case.data[2] ^ 1]) + case.data[3:]]
            if isa.m_class:
                invalid.append(case.data)
            for raw in invalid:
                for decode in (isa.disassemble, isa.decode_flows):
                    with pytest.raises(ValueError):
                        decode(Image(raw, BASE), BASE)
        # Adjacent CLREX retains its exclusive monitor effect.
        item = isa.disassemble(Image(bytes.fromhex("bff32f8f"), BASE), BASE)
        assert "reservation" in {s.name for s in item.modifies}
