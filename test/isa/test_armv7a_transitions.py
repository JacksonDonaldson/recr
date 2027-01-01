"""Check ARMv7-A ThumbEE instruction semantics, transitions and execution paths."""

from __future__ import annotations

from capstone import CS_ARCH_ARM, CS_MODE_THUMB, Cs
import pytest

from ir import Address, Function, InstructionType as Kind
from isa import create_isa
from test.isa.armv7a_manual import thumbee_transitions
from test.isa.manual_cases import BASE, Expectation, Image, check_encoding, check_placements
from uplifter import Uplifter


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


@pytest.mark.parametrize("raw,reads,writes,mode", [
    ("ffc0", "system", "pc,r8", "hb"), ("ffc2", "system", "pc", "hb"),
    ("ffc3", "pc,system", "lr,pc", "hbl"), ("ffc7", "pc,system", "lr,pc,r8", "hbl"),
    ("d1ca", "pc,r10,r9,system,xpsr", "lr,pc,xpsr", "check"),
    ("11c9", "mem,pc,r2,system,xpsr", "lr,pc,r1,xpsr", "check"),
    ("f9cb", "mem,pc,r10,system,xpsr", "lr,pc,r1,xpsr", "check"),
    ("f9cd", "mem,pc,r9,system,xpsr", "lr,pc,r1,xpsr", "check"),
    ("f9cf", "pc,r1,r9,system,xpsr", "lr,mem,pc,xpsr", "check"),
    ("d158", "mem,pc,r2,r3,system,xpsr", "lr,pc,r1,xpsr", "check"),
    ("d15a", "mem,pc,r2,r3,system,xpsr", "lr,pc,r1,xpsr", "check"),
    ("d15e", "mem,pc,r2,r3,system,xpsr", "lr,pc,r1,xpsr", "check"),
    ("d150", "pc,r1,r2,r3,system,xpsr", "lr,mem,pc,xpsr", "check"),
    ("d152", "pc,r1,r2,r3,system,xpsr", "lr,mem,pc,xpsr", "check"),
    ("b2ec030b", "fpscr,mem,pc,r2,system,xpsr", "d0,fpscr,lr,pc,r2,xpsr", "check"),
    ("a2ec030b", "d0,fpscr,pc,r2,system,xpsr", "fpscr,lr,mem,pc,r2,xpsr", "check"),
    ("2ded020b", "d0,fpscr,sp", "fpscr,mem,sp", "ordinary"),
    ("bdec020b", "fpscr,mem,sp", "d0,fpscr,sp", "ordinary"),
    ("0299", "mem,sp", "r1", "ordinary"), ("0121", "xpsr", "r1,xpsr", "ordinary"),
    ("bff31f8f", "-", "-", "nop"), ("bff30f8f", "pc,system,xpsr", "pc,system,xpsr", "leave"),
])
def test_thumbee_forms(raw: str, reads: str, writes: str, mode: str) -> None:
    """DDI 0406C.c A9.3–5 individual encoding diagrams and Operation sections."""
    thumb = create_isa("armv7a_thumb")
    isa = thumb.thumbee
    kind, edges, placement, reason = {
        "hb": (Kind.BRANCH, "*", "=", ""),
        "hbl": (Kind.CALL_INDIRECT, "*,+", "fixed", "Handler can observe the link"),
        "check": (Kind.BRANCH, "*,+", "fixed", "Check handler sees PC+4 in LR"),
        "ordinary": (Kind.ARITHMETIC, "+", "=", ""),
        "nop": (Kind.NOP, "+", "=", ""),
        "leave": (Kind.BRANCH, "4", "fixed", "Switches to ordinary Thumb"),
    }[mode]
    if mode == "hbl":
        inputs = {"r0", "r1", "r2", "r3", "mem", "fpscr", *(f"d{i}" for i in range(8))}
        reads = ",".join(sorted(inputs | {"sp", "pc", "system"}))
        writes = ",".join(sorted(inputs | set(writes.split(",")) | {"r12", "xpsr", "reservation",
                               *(f"d{i}" for i in range(16, 32))}))
    code = bytes.fromhex(raw)
    check_encoding(isa, raw, code, Expectation(code, kind, edges, placement, reads, writes, reason))
    item = isa.disassemble(Image(code, BASE), BASE)
    assert item.thumb_ee and not thumb.is_outlinable(item)
    assert thumb.can_encode(item, BASE + 2) == (placement == "=")
    if placement == "=":
        assert thumb.relocate_instruction(item, BASE + 2) == isa.disassemble(Image(code, BASE + 2), BASE + 2)


@pytest.mark.parametrize("raw", ["00c1", "87ca", "68ca", "78ca", "7847", "00f000e8",
                                  "def3008f", "bde900c0", "2de813c0"])
def test_thumbee_undefined(raw: str) -> None:
    isa = create_isa("armv7a_thumb").thumbee
    image = Image(bytes.fromhex(raw), BASE)
    for decode in (isa.disassemble, isa.decode_flows):
        with pytest.raises(ValueError):
            decode(image, BASE)


def test_thumbee_literal_boundary() -> None:
    isa = create_isa("armv7a_thumb").thumbee
    data = bytes.fromhex("0048")
    item = isa.disassemble(Image(data, 0xfffffff8), 0xfffffff8)
    assert isa.can_encode(item, 0xfffffff4)
    assert isa.relocate_instruction(item, 0xfffffff4).original_data == bytes.fromhex("0148")
    with pytest.raises(ValueError):
        isa.disassemble(Image(data, 0xfffffffc), 0xfffffffc)
    wrapping = isa.disassemble(Image(bytes.fromhex("0148"), 0xfffffff8), 0xfffffff8)
    assert not isa.can_encode(wrapping, 0xfffffffc)


def test_thumbee_paths() -> None:
    def lift(raw: str):
        data = bytes.fromhex(raw)
        fn = Function("ee", 0, BASE, len(data))
        Uplifter("armv7a_thumb", Image(data, BASE)).uplift_function(fn)
        return [i for b in fn.basic_blocks for i in b.instructions]

    items = lift("bff31f8f 04bf d1ca d158 bff30f8f 7047")
    assert [item.thumb_ee for item in items] == [False, True, True, True, True, False]
    decoder = create_isa("armv7a_thumb").thumbee
    state = 4  # ITT EQ
    for item in items[2:4]:
        assert item.context_dependent
        assert item.flows_to == [Address.unknown_nonlocal(), Address.absolute(item.address + 2)]
        image = Image(item.original_data, item.address)
        flow, state = decoder.apply_flow_context(image, decoder.decode_flows(image, item.address), state)
        assert flow.flows_to == tuple(item.flows_to)
    assert state == 0
    with pytest.raises(ValueError, match="control transfer before"):
        lift("bff31f8f 04bf ffc3 d158 bff30f8f 7047")
    with pytest.raises(ValueError, match="leaves the declared extent"):
        lift("bff31f8f 0121")
    with pytest.raises(ValueError, match="ThumbEE"):
        lift("01d0 bff31f8f 0121 bff30f8f 7047")


def test_thumbee_changed_transfers() -> None:
    thumb = create_isa("armv7a_thumb")
    isa = thumb.thumbee
    for raw, kind, edges, reads, writes, fixed in [
        ("c1f3008f", Kind.BRANCH, "?", "r1", "pc", False),  # BXJ r1
        ("cef3008f", Kind.RET, "-", "lr", "pc", False),     # BXJ lr
        ("d2e803f0", Kind.BRANCH, "*,?", "mem,pc,r2,r3,system,xpsr", "lr,pc,xpsr", True),  # TBB
        ("d2f800f0", Kind.BRANCH, "*,?", "mem,pc,r2,system,xpsr", "lr,pc,xpsr", True),  # LDR PC
    ]:
        code = bytes.fromhex(raw)
        check_encoding(isa, raw, code, Expectation(code, kind, edges, "fixed" if fixed else "=", reads, writes,
                                                   "Null handler sees the link" if fixed else ""))
        item = isa.disassemble(Image(code, BASE), BASE)
        assert isa.literal_span(item) is None
    for raw, expected in (("bff31f8f", []), ("bff30f8f", [(BASE, BASE + 4)])):
        image = Image(bytes.fromhex(raw), BASE)
        assert list(isa.iter_control_flow_references(image, BASE, BASE + 1, {BASE + 4})) == expected
    branch = isa.disassemble(Image(bytes.fromhex("00e0"), BASE), BASE)
    assert thumb.set_instruction_target(branch, Address.absolute(BASE + 8)).thumb_ee
    assert thumb.can_encode(branch, BASE + 2)
    assert thumb.relocate_instruction(branch, BASE + 2).original_data == bytes.fromhex("ffe7")


@pytest.mark.parametrize("prefix", ["0047", "7047"])
def test_thumbee_secondary_roots(prefix: str) -> None:
    """An unresolved branch or split body introduces additional CFG roots."""
    data = bytes.fromhex(prefix + " bff31f8f 01c1 bff30f8f 7047")
    fn = Function("ee", 0, BASE, len(data))
    ranges = ((BASE, BASE + len(data)),) if prefix == "7047" else ()
    with pytest.raises(ValueError, match="ThumbEE"):
        Uplifter("armv7a_thumb", Image(data, BASE)).uplift_function(fn, body_ranges=ranges)


def test_thumbee_same_register_check() -> None:
    isa = create_isa("armv7a_thumb").thumbee
    code = bytes.fromhex("12ca")  # CHKA r2,r2 always takes IndexCheck.
    check_encoding(isa, "CHKA r2,r2", code, Expectation(code, Kind.BRANCH, "*", "fixed",
                   "pc,r2,system,xpsr", "lr,pc,xpsr", "IndexCheck observes LR"))
    image = Image(bytes.fromhex("04bf") + code + bytes.fromhex("0121"), BASE)
    items = [isa.disassemble(image, BASE + i) for i in (0, 2, 4)]
    isa.apply_decode_context(items)
    assert items[1].flows_to == [Address.unknown_nonlocal(), Address.absolute(BASE + 4)]


def test_thumbee_checked_system_operation() -> None:
    isa = create_isa("armv7a_thumb").thumbee
    image = Image(bytes.fromhex("08bf 91ed035e"), BASE)  # IT EQ, LDC p14,c5,[r1,#12]
    items = [isa.disassemble(image, BASE + i) for i in (0, 2)]
    isa.apply_decode_context(items)
    assert items[1].flows_to == [Address.unknown_nonlocal(), Address.absolute(BASE + 6)]
    assert {"lr", "system", "xpsr"} <= {s.name for s in items[1].modifies}


@pytest.mark.parametrize("opcode", ["00c3", "00c4"])
def test_thumbee_handler_it(opcode: str) -> None:
    data = bytes.fromhex("bff31f8f 08bf " + opcode + " bff30f8f 7047")
    fn = Function("ee", 0, BASE, len(data))
    Uplifter("armv7a_thumb", Image(data, BASE)).uplift_function(fn)
    item = next(i for b in fn.basic_blocks for i in b.instructions if i.type is Kind.CALL_INDIRECT)
    assert item.context_dependent and "xpsr" in {state.name for state in item.modifies}


def test_thumbee_split_entry() -> None:
    data = bytes.fromhex("01e0 bff31f8f 0121 bff30f8f 7047")
    fn = Function("ee", 0, BASE, len(data))
    with pytest.raises(ValueError, match="ThumbEE"):
        Uplifter("armv7a_thumb", Image(data, BASE)).uplift_function(
            fn, body_ranges=((BASE, BASE + 2), (BASE + 2, BASE + len(data))))


def test_thumbee_split_root() -> None:
    data = bytes.fromhex("bff31f8f 0121 bff30f8f 7047")
    fn = Function("ee", 4, BASE + 4, len(data))
    with pytest.raises(ValueError, match="ordinary Thumb entry inside ThumbEE"):
        Uplifter("armv7a_thumb", Image(data, BASE)).uplift_function(
            fn, body_ranges=((BASE, BASE + len(data)),))


@pytest.mark.parametrize("branch,entered", [("00e0", False), ("ffe7", True)])
def test_thumbee_alignment_gap(branch: str, entered: bool) -> None:
    # ENTERX, B over or directly to the NOP, MOVS, LEAVEX, BX LR.
    code = bytes.fromhex(f"bff31f8f {branch} 00bf 0121 bff30f8f 7047")
    gap = ((BASE + 6, BASE + 8),)
    fn = Function("ee", 0, BASE, len(code), alignment_gaps=gap)
    Uplifter("armv7a_thumb", Image(code, BASE)).uplift_function(fn)
    items = {i.address: i for block in fn.basic_blocks for i in block.instructions}
    assert items[BASE + 6].thumb_ee == entered
    assert items[BASE + 8].thumb_ee and not items[BASE + 14].thumb_ee
    if not entered:
        # A declared gap must still pass instruction-level NOP validation.
        bad = code[:6] + bytes.fromhex("0020") + code[8:]
        with pytest.raises(ValueError, match="non-NOP"):
            Uplifter("armv7a_thumb", Image(bad, BASE)).uplift_function(fn)
        with pytest.raises(ValueError, match="conflicting Thumb"):
            Uplifter("armv7a_thumb", Image(code, BASE)).uplift_function(Function("ee", 0, BASE, len(code)))
