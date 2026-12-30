"""Intel SDM vol. 2 Opcode Summary and Operation tables for the original 64-bit corpus."""

from __future__ import annotations

from pathlib import Path

import pytest

from isa.isa import DecodedFlow
from isa.sleigher import X86Sleigher
from test.isa.intel_manual import kind, source_flows
from test.isa.intel_operands import operands, typed
from test.isa.intel_scalar import effects

FORMS_PATH = (
    Path(__file__).parents[2]
    / "isa"
    / "x86_64"
    / "test"
    / "intel_64bit_forms.txt"
)
NEW_ORIGIN = 0x20

FORMS = [
    line.strip()
    for line in FORMS_PATH.read_text(encoding="utf-8").splitlines()
    if line.strip()
]


@pytest.mark.parametrize("form", FORMS)
def test_intel_form(
    form: str,
    intel_cases: dict[str, dict[str, str]],
    sleigher: X86Sleigher,
) -> None:
    case = intel_cases[form]
    original = bytes.fromhex(case["old"])
    expected = bytes.fromhex(case["new"])

    instruction = sleigher.parse(original, address=0)
    assert instruction is not None
    relocated = sleigher.reassemble(instruction, NEW_ORIGIN)
    assert relocated is not None

    op = operands(64, form, case["assembly"], original)
    reads, writes = effects(op, original)
    for item, pc, data in ((instruction, 0, original), (relocated, NEW_ORIGIN, expected)):
        targets = source_flows(form, case["assembly"], pc, len(data))
        assert item.address == pc and item.original_data == data
        assert item.length == len(data) == len(original)
        assert item.type is kind(op)
        assert {(s.kind, s.name) for s in item.modifies} == typed(writes)
        assert {(s.kind, s.name) for s in item.depends_on} == typed(reads)
        assert item.flows_from == [] and item.flows_to == targets
        flow = sleigher.parse_flow(data, address=pc)
        assert flow == DecodedFlow(pc, len(data), kind(op), tuple(targets))


def test_intel_corpus_covers_every_form(
    intel_cases: dict[str, dict[str, str]]
) -> None:
    assert set(intel_cases) == set(FORMS)


def test_unknown_intel_operation_has_no_default() -> None:
    op = operands(64, "UNLISTED", "UNLISTED", b"\x90")
    with pytest.raises(ValueError, match="no SDM operation"):
        effects(op, b"\x90")


@pytest.mark.parametrize("family", ["VEX", "EVEX"])
def test_vsib_operands(intel_cases: dict[str, dict[str, str]], family: str) -> None:
    """SDM vol. 2 §2.3.12 and gather/scatter Exception Conditions."""
    for form, case in intel_cases.items():
        if "vm32" not in form and "vm64" not in form:
            continue
        data = bytes.fromhex(case["old"])
        if "{k" in form:
            if family == "EVEX":
                assert data[0] == 0x62 and data[3] & 7, form
                assert not data[3] & 0x80, form
        elif family == "VEX":
            assert data[0] == 0xc4
            dest, mask, index = (data[4] >> 3) & 7, (~data[2] >> 3) & 15, (data[5] >> 3) & 7
            assert len({dest, mask, index}) == 3, form
