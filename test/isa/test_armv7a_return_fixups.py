"""Independent checks of A32 exception return substitutions, DDI 0406C.c B9.3.20."""

from __future__ import annotations

from pathlib import Path

import pytest

from ir import Address, InstructionType
from isa import create_isa
from test.isa.manual_cases import BASE, Image
from test.isa.test_arm_profiles import _assemble


def _check_move(tmp_path: Path, source: str, expected: str, start: int, end: int) -> None:
    isa = create_isa("armv7a")
    raw = _assemble(tmp_path, isa.name, source)
    original = isa.disassemble(Image(raw, start), start)
    assert isa.can_encode(original, end) and isa.required_length(original, end) == 4
    relocated = isa.relocate_instruction(original, end)
    data = _assemble(tmp_path, isa.name, expected)
    assert relocated.original_data == data
    assert relocated == isa.disassemble(Image(data, end), end)
    assert relocated.type == original.type == InstructionType.RET
    assert {s.name for s in relocated.modifies} == {"system", "pc", "xpsr"}
    assert relocated.modifies == original.modifies
    reads = {"xpsr", "system"} | {reg for reg in ("pc", "r1", "sp", "lr") if reg in expected.split(",", 1)[1]}
    assert {s.name for s in relocated.depends_on} == reads
    assert not relocated.context_dependent and not isa.is_outlinable(relocated)
    # Only the predicate fallback moves. Explicit results survive even when targeting the next word.
    targets = list(original.flows_to)
    if raw[3] >> 4 != 14:
        assert targets.pop() == Address.absolute(start + 4)
        targets.append(Address.absolute(end + 4))
    assert relocated.flows_to == targets


@pytest.mark.parametrize("before,after,amount", [
    ("adds", "subs", 12), ("subs", "adds", 12),
    ("adcs", "sbcs", 11), ("sbcs", "adcs", 11),
    ("ands", "bics", 11), ("bics", "ands", 11),
    ("movs", "mvns", 11), ("mvns", "movs", 11),
])
@pytest.mark.parametrize("predicate,reg", [("", "r1"), ("ne", "sp")])
def test_wrapped_operand_fixup(
    tmp_path: Path, before: str, after: str, amount: int, predicate: str, reg: str,
) -> None:
    """At P = 0xffffffec the PC is -12. Its inverse is 12 and its complement is 11."""
    rn = "" if before in ("movs", "mvns") else f"{reg},"
    _check_move(tmp_path, f"{before}{predicate} pc,{rn}pc", f"{after}{predicate} pc,{rn}#{amount}",
                0xFFFFFFEC, BASE)


@pytest.mark.parametrize("before,after", [
    ("ands", "ands"), ("eors", "eors"), ("adds", "adds"), ("adcs", "adcs"),
    ("orrs", "orrs"), ("subs", "rsbs"), ("rsbs", "subs"), ("sbcs", "rscs"), ("rscs", "sbcs"),
])
@pytest.mark.parametrize("predicate,reg", [("", "r1"), ("cc", "lr")])
def test_commuted_return_fixup(tmp_path: Path, before: str, after: str, predicate: str, reg: str) -> None:
    """Rn = PC. Swapping operands can require reversing the subtraction, including borrow."""
    _check_move(tmp_path, f"{before}{predicate} pc,pc,{reg}", f"{after}{predicate} pc,{reg},#264",
                0x100, 0x104)


@pytest.mark.parametrize("source,moved,origin,at", [
    ("adcs pc,pc,#1", "sbcs pc,pc,#6", BASE, BASE + 8),
    ("sbcs pc,pc,#1", "adcs pc,pc,#6", BASE, BASE - 8),
    ("orrs pc,pc,#4", "subs pc,pc,#28", BASE, BASE + 32),
    ("bics pc,pc,#0", "adds pc,pc,#8", BASE, BASE - 8),
    ("ands pc,pc,#8", "movs pc,#8", BASE, BASE - 8),
    ("adds pc,pc,#0x140000", "eors pc,pc,pc,ror #17", BASE, BASE + 32),
    ("eorsne pc,pc,#0x450000", "rorsne pc,pc,#19", BASE, BASE + 32),
    ("adds pc,pc,r1", "subs pc,r1,#12", 0xFFFFFFEC, BASE),
    ("rscs pc,pc,r1", "adcs pc,r1,#11", 0xFFFFFFEC, BASE),
    ("adcs pc,pc,r1", "sbcs pc,r1,#11", 0xFFFFFFEC, BASE),
    ("adds pc,pc,r1", "adds pc,r1,pc,lsr #1", BASE, 2 * BASE + 8),
    ("adcs pc,pc,r1,lsl #1", "adcs pc,r1,r1", 0xFFFFFFF8, BASE),
    ("adcsne pc,pc,lr,lsl #1", "adcsne pc,lr,lr", 0xFFFFFFF8, 0x12345678),
    ("eors pc,r1,pc,asr #32", "mvns pc,r1", 0xFFFFFFEC, BASE),
    ("rsbs pc,r1,pc,asr #32", "mvns pc,r1", 0xFFFFFFEC, BASE),
])
def test_return_substitutions(tmp_path: Path, source: str, moved: str, origin: int, at: int) -> None:
    _check_move(tmp_path, source, moved, origin, at)


@pytest.mark.parametrize("source,origin,at", [
    ("bics pc,pc,r1", 0x100, 0x104),        # The complement applies to the second operand only.
    ("adds pc,pc,r1,lsl #1", 0x100, 0x104),  # Moving R1 to Rn would also discard the shift.
    ("adcs pc,r1,pc,rrx", 0x100, 0x104),   # Both uses of the incoming carry have to survive.
    ("sbcs pc,pc,r1", 0xFFFFFFEC, BASE),    # RSC needs the full -12, not its complement.
    ("rsbs pc,r1,pc", 0xFFFFFFEC, BASE),    # Negating operand2 alone changes the sign of R1.
    ("adds pc,r1,pc", 0xFFFFFBF4, BASE),    # -1028 is immediately outside the rotated-byte range.
    ("adcs pc,r1,pc", 0xFFFFFBF4, BASE),    # The complement 1027 is not encodable either.
    ("adcs pc,pc,r1,lsl #1", 0xFFFFFFF4, BASE),  # PC contributes -4 in addition to doubling R1.
    ("adcs pc,pc,r1,lsl #2", 0xFFFFFFF8, BASE),  # No arithmetic alias produces 4*R1+C.
    ("adcs pc,pc,r1,asr #1", 0xFFFFFFF8, BASE),  # Adding zero to R1 agrees at 0 and -1 only.
    ("sbcs pc,pc,r1,lsl #1", 0xFFFFFFF8, BASE),  # Negated doubling has no same-register alias.
])
def test_return_substitution_rejected(tmp_path: Path, source: str, origin: int, at: int) -> None:
    isa = create_isa("armv7a")
    item = isa.disassemble(Image(_assemble(tmp_path, isa.name, source), origin), origin)
    assert isa.can_encode(item, origin) and not isa.can_encode(item, at)
    for operation in (isa.required_length, isa.relocate_instruction):
        with pytest.raises(ValueError):
            operation(item, at)
