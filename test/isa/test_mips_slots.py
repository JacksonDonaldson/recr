"""MIPS Volume II delay-slot combinations and precise exception state."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from ir import Address, Function, InstructionType as Kind, Reference
from isa.isa import DecodedFlow
from isa.mips import MIPS32ISA
from test.isa.mips_cases import FIXED_REASON, LINK, MANUAL, TRAP, ManualForm, call_state, gprs, system_state
from test.isa.test_mips import BASE, Image, _check_encoding, _refuse, isa
from test.isa.test_mips_manual import _expected_flow
from test.mips_toolchain import assemble
from uplifter import FunctionFallthroughError, Uplifter


TRANSFERS = tuple(row for row in MANUAL if row.assembly.endswith(".+16")
                  or row.mnemonic in ("j", "jal", "jr", "jr.hb", "jalr", "jalr.hb"))
EXCEPTIONS = tuple(row for row in MANUAL if row.mnemonic in ("break", "syscall", "sdbbp"))


def _bundle(isa: MIPS32ISA, word: int, slot: int) -> bytes:
    return word.to_bytes(4, isa.byteorder) + slot.to_bytes(4, isa.byteorder)


def exception_flow(transfer: ManualForm, pc: int) -> DecodedFlow:
    flow = _expected_flow(transfer, pc)
    if flow.type is Kind.CALL_INDIRECT:
        return flow  # JALR already has an unknown nonlocal edge.
    return replace(flow, flows_to=(*flow.flows_to, Address.unknown_nonlocal()))


def test_exception_code_assembly(isa: MIPS32ISA, tmp_path: Path) -> None:
    """Check both 20-bit code limits in a slot, including BREAK's two assembler fields."""
    branch = next(row for row in TRANSFERS if row.mnemonic == "bnel")
    source = []
    expected = bytearray()
    for slot in EXCEPTIONS:
        for code in (0, 0xfffff):
            operands = f"{code >> 10},{code & 1023}" if slot.mnemonic == "break" else str(code)
            source.extend((branch.assembly, f"{slot.mnemonic} {operands}"))
            expected.extend(_bundle(isa, branch.word, slot.word | code << 6))
    assert assemble(tmp_path, isa.name, "\n".join(source)) == expected


@pytest.mark.parametrize("slot", EXCEPTIONS, ids=lambda row: row.mnemonic)
@pytest.mark.parametrize("code", (0, 0xfffff))
def test_exception_slots(isa: MIPS32ISA, slot: ManualForm, code: int) -> None:
    """Both extremes of the 20-bit exception code in each kind of delayed transfer."""
    assert len(TRANSFERS) == 32 and len(EXCEPTIONS) == 3
    state = system_state(isa.bits == 64)
    reason = FIXED_REASON[slot.mnemonic]
    for transfer in TRANSFERS:
        flow = exception_flow(transfer, BASE)
        image = Image(_bundle(isa, transfer.word, slot.word | code << 6))
        label = f"{transfer.assembly} / {slot.mnemonic} {code}"
        item = _check_encoding(isa, image, flow, state, state, label, reason=reason)
        assert not isa.is_outlinable(item) and not isa.can_reorder_across(item)
        standalone = _expected_flow(slot, BASE + 4)
        assert list(isa.decode_control_flow_range(image, BASE, BASE + 8)) == [flow, standalone]
        _check_encoding(isa, image, standalone, state, state, label, reason=reason)


@pytest.mark.parametrize("word,targets", [
    (0x03200008, (Address.unknown_local(),)),  # JR t9
    (0x03200009, (Address.unknown_local(),)),  # JALR zero,t9
    (0x10000001, (Address.absolute(BASE + 8),)),  # B .+8
    (0x08100002, (Address.absolute(BASE + 8),)),  # J .+8
    (0x10850001, (Address.absolute(BASE + 8), Address.absolute(BASE + 8))),
])
def test_slot_continuation(isa: MIPS32ISA, word: int, targets: tuple[Address, ...]) -> None:
    flow = DecodedFlow(BASE, 8, Kind.BRANCH, (*targets, Address.unknown_nonlocal()))
    state = system_state(isa.bits == 64)
    image = Image(_bundle(isa, word, 0x0000000c))
    _check_encoding(isa, image, flow, state, state, hex(word), reason=FIXED_REASON["syscall"])


@pytest.mark.parametrize("call", [0x0c100004, 0x04110003, 0x04130003], ids=["jal", "bal", "bgezall-zero"])
@pytest.mark.parametrize("slot", [0, 0x0c, 0x0d, 0x7000003f], ids=["nop", "syscall", "break", "sdbbp"])
def test_exception_call_extent(isa: MIPS32ISA, call: int, slot: int) -> None:
    # A handler may resume after the call even for a no-return callee.
    callee = BASE + 16
    image = Image(_bundle(isa, call, slot))
    up = Uplifter(isa.name, image, noreturn_entries=frozenset({callee}))
    fn = Function("entry", 0, BASE, 8)
    if not slot:
        up.uplift_function(fn, require_terminator=True)
        return
    with pytest.raises(FunctionFallthroughError):
        up.uplift_function(fn, require_terminator=True)
    up.uplift_function(fn)
    assert fn.outgoing_references == [
        Reference(Address.absolute(BASE), target)
        for target in (Address.absolute(callee), Address.absolute(BASE + 8), Address.unknown_nonlocal())
    ]


def test_annulled_slot_moves(isa: MIPS32ISA, tmp_path: Path) -> None:
    """BNEL with equal registers, BGTZL zero and BLTZL zero always skip the slot."""
    corpus = [(f"bnel ${r},${r}", {"pc", name} - {"zero"})
              for r, name in enumerate(gprs(isa.bits == 64))]
    corpus.extend([("bgtzl $0", {"pc"}), ("bltzl $0", {"pc"})])

    def source(delta: int) -> str:
        return "\n".join(f"{op},.{delta:+d}\nteq $0,$0" for op, _ in corpus)

    data = assemble(tmp_path, isa.name, source(16))
    assert len(data) == 8 * len(corpus)
    for delta in (12, -131068, 131072):
        reference = assemble(tmp_path, isa.name, source(delta))
        for i, (op, reads) in enumerate(corpus):
            pc = BASE + 8 * i
            flow = DecodedFlow(pc, 8, Kind.BRANCH, (Address.absolute(pc + 16), Address.absolute(pc + 8)))
            dest = pc + 16 - delta
            item = _check_encoding(isa, Image(data), flow, reads, {"pc"}, op, destination=dest,
                                   relocated=reference[8*i:8*i+8])
            assert not isa.is_outlinable(item) and not isa.can_reorder_across(item)
            if delta != 12:
                _refuse(isa, item, dest + (4 if delta < 0 else -4), "Signed branch displacement overflow.")


@pytest.mark.parametrize("word,reads,taken", [
    (0x14840003, {"a0"}, False),          # BNE a0,a0 is false but still executes the slot
    (0x1c000003, set(), False),           # BGTZ zero
    (0x04000003, set(), False),           # BLTZ zero
    (0x54850003, {"a0", "a1"}, False),   # BNEL a0,a1 may be taken
    (0x5c800003, {"a0"}, False),          # BGTZL a0
    (0x04820003, {"a0"}, False),          # BLTZL a0
    (0x50840003, {"a0"}, True),           # BEQL a0,a0 is always taken
    (0x50020003, {"v0"}, False),          # BEQL zero,v0 has the same rs/rt fields as BLTZL zero
    (0x50120003, {"s2"}, False),          # BEQL zero,s2 shares BLTZALL zero's fields
    (0x58000003, set(), True),            # BLEZL zero
    (0x04030003, set(), True),            # BGEZL zero
    (0x45020003, {"fcsr"}, False),        # BC1FL
    (0x49030003, {"cp2"}, False),         # BC2TL
])
def test_executable_trap_slot(isa: MIPS32ISA, word: int, reads: set[str], taken: bool) -> None:
    targets = (Address.absolute(BASE + 16),)
    if not taken:
        targets += (Address.absolute(BASE + 8),)
    flow = DecodedFlow(BASE, 8, Kind.BRANCH, targets)
    image = Image(_bundle(isa, word, 0x00c70034))  # TEQ a2,a3
    _check_encoding(isa, image, flow, reads | {"pc", "a2", "a3"}, {"pc"}, hex(word), reason=TRAP)


def test_annulled_slot_effects(isa: MIPS32ISA) -> None:
    targets = (Address.absolute(BASE + 16), Address.absolute(BASE + 8))
    args, volatile = call_state(isa.bits == 64)
    for slot in (0x24820005, 0xc0820000, 0x0000000f, 0x0000000c, 0x0000000d, 0x7000003f):
        image = Image(_bundle(isa, 0x54000003, slot))
        flow = DecodedFlow(BASE, 8, Kind.BRANCH, targets)
        _check_encoding(isa, image, flow, {"pc"}, {"pc"}, f"bnel $0,$0 / {slot:#x}",
                        destination=BASE + 4, relocated=_bundle(isa, 0x54000002, slot))
        # BLTZALL zero still writes ra even when the slot is annulled.
        call = Image(_bundle(isa, 0x04120003, slot))
        item = _check_encoding(isa, call, replace(flow, type=Kind.CALL), args | {"pc"}, volatile,
                               f"bltzall $0 / {slot:#x}", reason=LINK)
        assert isa.call_may_be_skipped(item)


def test_wrapped_exception_slot(isa: MIPS32ISA) -> None:
    pc = (1 << isa.bits) - 8
    targets = (Address.absolute(8), Address.absolute(0))
    flow = DecodedFlow(pc, 8, Kind.BRANCH, targets)
    slot = 0x7000003f
    _check_encoding(isa, Image(_bundle(isa, 0x54000003, slot), pc), flow, {"pc"}, {"pc"}, "bnel $0,$0",
                    destination=pc - 16, relocated=_bundle(isa, 0x54000007, slot))
    active = replace(flow, flows_to=(*targets, Address.unknown_nonlocal()))
    state = system_state(isa.bits == 64)
    _check_encoding(isa, Image(_bundle(isa, 0x54850003, slot), pc), active, state, state, "bnel $4,$5",
                    destination=pc - 16, reason=FIXED_REASON["sdbbp"])


def test_annulled_slot_legality(isa: MIPS32ISA) -> None:
    # A statically false condition cannot make a forbidden or malformed slot legal.
    for slot in (0x10000001, 0x03e00008, 0x42000018, 0x4200001f, 0x42000020, 0x00000140, 0x3c220001):
        image = Image(_bundle(isa, 0x54000003, slot))
        for decode in (isa.disassemble, isa.decode_flows):
            with pytest.raises(ValueError):
                decode(image, BASE)
        assert list(isa.decode_range(image, BASE, BASE + 1)) == [None]
        assert list(isa.decode_control_flow_range(image, BASE, BASE + 1)) == []
