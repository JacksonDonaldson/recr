"""Instruction boundaries and malformed encodings, Intel SDM vol. 2A ch. 2.

§2.1 gives the 15-byte limit, §§2.2–2.3 and 2.6 the prefix fields.
The individual opcode tables specify required ModR/M and immediate
fields. 0F FF (UD0) also requires ModR/M in the pinned SDM.
"""

from __future__ import annotations

import random

import pytest

from ir import Address, InstructionType
from isa import create_isa
from isa.sleigher import X86Sleigher
from test.isa.intel_encodings import TARGETS, pins
from test.isa.intel_operands import typed
from test.isa.test_intel_manual import FORMS

INVALID = {
    "empty": b"",
    "lone-rex.w": b"\x48",
    "lone-rex": b"\x40",
    "lone-operand-size": b"\x66",
    "lone-address-size": b"\x67",
    "lone-lock": b"\xf0",
    "lone-repne": b"\xf2",
    "lone-rep": b"\xf3",
    "lone-cs": b"\x2e",
    "lone-ss": b"\x36",
    "lone-ds": b"\x3e",
    "lone-es": b"\x26",
    "lone-fs": b"\x64",
    "lone-gs": b"\x65",
    "lone-opcode-0f": b"\x0f",
    "truncated-ud0": b"\x0f\xff",
    "truncated-66-ud0": b"\x66\x0f\xff",
    "truncated-f3-ud0": b"\xf3\x0f\xff",
    "invalid-fxsave-modrm": bytes.fromhex("0faee0"),
    "invalid-ptwrite-modrm": bytes.fromhex("480faee0"),
    "truncated-add": bytes.fromhex("83c0"),
    "truncated-mov-imm": bytes.fromhex("b8010203"),
    "truncated-movabs": bytes.fromhex("48b801"),
    "truncated-ff": b"\xff",
    "truncated-jmp": b"\xe9\x00\x00",
    "truncated-call": b"\xe8\x00",
    "lone-vex": bytes.fromhex("c5"),
    "truncated-vex2": bytes.fromhex("c5f3"),
    "lone-evex": bytes.fromhex("62"),
    "truncated-evex": bytes.fromhex("62f3ed08"),
    "overlong-nop": b"\x66" * 15 + b"\x90",
    "overlong-immediate": b"\x2e" * 11 + bytes.fromhex("e900000000"),
}


def test_maximum_instruction_with_trailing_bytes(sleigher: X86Sleigher) -> None:
    data = b"\x66" * 14 + b"\x90\xc3"
    assert sleigher.parse(data).original_data == data[:15]
    assert sleigher.parse_flow(data).length == 15


@pytest.mark.parametrize(
    "data", INVALID.values(), ids=list(INVALID)
)
def test_invalid_bytes_are_rejected(
    data: bytes, sleigher: X86Sleigher
) -> None:
    assert sleigher.parse(data) is None


@pytest.mark.parametrize(
    "data", INVALID.values(), ids=list(INVALID)
)
def test_invalid_bytes_are_rejected_by_flow_decode(
    data: bytes, sleigher: X86Sleigher
) -> None:
    assert sleigher.parse_flow(data) is None


@pytest.mark.parametrize("bits", TARGETS)
def test_proper_prefixes_are_rejected(bits: int, intel_cases: dict[str, dict[str, str]]) -> None:
    sleigher = create_isa(TARGETS[bits])._sleigher
    encodings = dict(pins(bits))
    if bits == 64:
        encodings.update({form: bytes.fromhex(intel_cases[form]["old"]) for form in FORMS})
    prefixes: dict[bytes, list[str]] = {}
    for form, data in encodings.items():
        for length in range(1, len(data)):
            prefixes.setdefault(data[:length], []).append(form)

    for prefix, forms in prefixes.items():
        decoded = sleigher.parse(prefix)
        flow = sleigher.parse_flow(prefix)
        # FWAIT (0x9b) is a complete instruction that also appears before
        # some x87 forms. A truncated successor leaves standalone FWAIT.
        if prefix.startswith(b"\x9b"):
            assert decoded is not None and decoded.original_data == b"\x9b", (prefix.hex(), forms)
            assert flow is not None and decoded.length == flow.length == 1
        else:
            assert decoded is None and flow is None, (prefix.hex(), forms)


def test_random_mov_immediates_and_truncations(sleigher: X86Sleigher) -> None:
    """SDM MOV, REX.W + B8+rd io. REX.B extends the register selector."""
    rng = random.Random(0xC0DE21)
    names = ("RAX", "RCX", "RDX", "RBX", "RSP", "RBP", "RSI", "RDI", *(f"R{i}" for i in range(8, 16)))
    for selector, register in enumerate(names):
        opcode = bytes((0x48 | selector >> 3, 0xb8 | selector & 7))
        for size in range(1, 10):
            data = opcode + rng.randbytes(8)
            assert sleigher.parse(data[:size]) is None
            assert sleigher.parse_flow(data[:size]) is None
            complete = data + rng.randbytes(5)
            item = sleigher.parse(complete, address=0x4000)
            flow = sleigher.parse_flow(complete, address=0x4000)
            assert item is not None and flow is not None
            assert item.length == flow.length == 10 and item.original_data == data
            assert item.type is flow.type is InstructionType.ARITHMETIC
            assert item.flows_to == list(flow.flows_to) == [Address.absolute(0x400a)]
            assert not item.depends_on
            assert {(s.kind, s.name) for s in item.modifies} == typed({register})


def test_random_bytes_that_decode_are_self_consistent(
    sleigher: X86Sleigher,
) -> None:
    """Supplementary invariants for arbitrary buffers, with no validity prediction."""
    rng = random.Random(0xC0DE21)
    for _ in range(2000):
        data = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 16)))
        instruction = sleigher.parse(data)
        if instruction is None:
            continue
        assert 1 <= instruction.length <= 15
        assert instruction.length <= len(data)
        assert instruction.original_data == data[: instruction.length]
        if instruction.type is InstructionType.RET:
            assert instruction.flows_to == []
        else:
            assert instruction.flows_to
        again = sleigher.parse(instruction.original_data)
        assert again is not None
        assert again.length == instruction.length
