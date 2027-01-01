"""x86 flow and relocation from Intel SDM 325383-064US, vol. 2A/B.

For the long-mode 66H exception compare Intel vol. 1 §6.4.7 with AMD64
APM vol. 1 table 3-9 and vol. 3 §1.2.2. The target has no vendor setting.
"""

from __future__ import annotations

import pytest

from ir import Address, Instruction, InstructionType
from isa import X86_32ISA, X86_64ISA
from isa.isa import DecodedFlow
from isa.sleigher import X86Sleigher
from test.isa.intel_operands import ARGUMENTS, CALLEE_SAVED, tracked, typed
from test.isa.manual_cases import Image


def _parse(
    sleigher: X86Sleigher, data: bytes, address: int
) -> Instruction:
    instruction = sleigher.parse(data, address=address)
    assert instruction is not None
    assert instruction.original_data == data
    assert instruction.length == len(data)
    assert instruction.address == address
    assert instruction.flows_from == []
    return instruction


def _decode(
    sleigher: X86Sleigher, encoded: str, address: int
) -> Instruction:
    return _parse(sleigher, bytes.fromhex(encoded), address)


def _absolute(value: int) -> Address:
    return Address.absolute(value)


def test_fallthrough_flow_uses_instruction_length(
    sleigher: X86Sleigher,
) -> None:
    cases = [
        ("90", 0x1000, 1),
        ("83c020", 0x400000, 3),
        ("488b0510000000", 0x1000, 7),
        ("f30f100540000000", 0x2000, 8),
    ]

    for encoded, address, length in cases:
        instruction = _decode(sleigher, encoded, address)
        assert instruction.length == length
        assert instruction.flows_to == [
            _absolute(address + instruction.length)
        ]


UNCONDITIONAL_JUMPS = [
    ("jmp rel8 forward", "eb0f", 0x1000, 0x1011),
    ("jmp rel8 backward", "ebf1", 0x1000, 0x0FF3),
    ("jmp rel8 maximum", "eb7f", 0x1000, 0x1081),
    ("jmp rel8 minimum", "eb80", 0x1000, 0x0F82),
    ("jmp rel8 self", "ebfe", 0x7FFFFFFFFFFF00, 0x7FFFFFFFFFFF00),
    ("jmp rel8 next", "eb00", 0x1000, 0x1002),
    ("jmp rel32 zero", "e900000000", 0xDEADBEEF, 0xDEADBEF4),
    ("jmp rel32 negative", "e9ffffffff", 0xDEADBEEF, 0xDEADBEF3),
    ("jmp rel32 maximum", "e9ffffff7f", 0x200000000, 0x280000004),
    ("jmp rel32 minimum", "e900000080", 0x100000000, 0x80000005),
    ("jmp repne prefix", "f2e900000000", 0x1000, 0x1006),
    ("jmp address-size prefix", "67e900000000", 0x1000, 0x1006),
    ("66H in displacement", "67e966000000", 0x1000, 0x106c),
    ("jmp rex prefix", "48e900000000", 0x1000, 0x1006),
    ("jmp segment prefix", "2ee900000000", 0x1000, 0x1006),
    ("jmp rel8 high address", "eb0f", 0xFFFF800000000000, 0xFFFF800000000011),
    ("jmp rel32 high address", "e900000000", 0xFFFF800000000000, 0xFFFF800000000005),
]


@pytest.mark.parametrize(
    "name,encoded,address,target",
    UNCONDITIONAL_JUMPS,
    ids=[case[0] for case in UNCONDITIONAL_JUMPS],
)
def test_direct_unconditional_jump_targets(
    name: str,
    encoded: str,
    address: int,
    target: int,
    sleigher: X86Sleigher,
) -> None:
    instruction = _decode(sleigher, encoded, address)

    assert instruction.flows_to == [_absolute(target)], name


CONDITIONAL_BRANCHES = [
    ("xbegin rel32", "c7f855000000", 0x1000, 0x105b, 0x1006),
    ("xbegin rel16", "66c7f8faff", 0x10000, 0xffff, 0x10005),
    ("je rel8 forward", "7422", 0x1000, 0x1024, 0x1002),
    ("je rel8 backward", "74f0", 0x1000, 0x0FF2, 0x1002),
    ("jne rel32", "0f850a000000", 0x5000, 0x5010, 0x5006),
    ("loop rel8", "e2fe", 0x1000, 0x1000, 0x1002),
    ("jrcxz rel8", "e3fe", 0x1000, 0x1000, 0x1002),
    ("jecxz address-size prefix", "67e3fe", 0x1000, 0x1001, 0x1003),
    ("jcc address-size prefix", "670f840a000000", 0x1000, 0x1011, 0x1007),
    (
        "jne rel32 high address",
        "0f850a000000",
        0xFFFF800000000000,
        0xFFFF800000000010,
        0xFFFF800000000006,
    ),
]


@pytest.mark.parametrize(
    "name,encoded,address,target,fallthrough",
    CONDITIONAL_BRANCHES,
    ids=[case[0] for case in CONDITIONAL_BRANCHES],
)
def test_conditional_branch_has_target_and_fallthrough(
    name: str,
    encoded: str,
    address: int,
    target: int,
    fallthrough: int,
    sleigher: X86Sleigher,
) -> None:
    instruction = _decode(sleigher, encoded, address)

    assert instruction.type is InstructionType.BRANCH
    assert instruction.flows_to == [
        _absolute(target),
        _absolute(fallthrough),
    ], name


def test_conditional_branch_to_fallthrough_has_one_target(
    sleigher: X86Sleigher,
) -> None:
    instruction = _decode(sleigher, "7400", 0x1000)

    assert instruction.flows_to == [_absolute(0x1002)]


INDIRECT_JUMPS = [
    ("jmp rax", "ffe0"),
    ("jmp [rax]", "ff20"),
    ("jmp [rax+rcx+0x10]", "ff640810"),
    ("jmp [rip+0x10]", "ff2510000000"),
    ("jmp far [rax]", "ff28"),
    ("jmp far m16:16 [rax]", "66ff28"),
    ("jmp far [disp32]", "ff2c2500000000"),
    ("jmp rax with rex prefix", "40ffe0"),
    ("jmp rax with segment prefix", "2effe0"),
]


@pytest.mark.parametrize(
    "name,encoded",
    INDIRECT_JUMPS,
    ids=[case[0] for case in INDIRECT_JUMPS],
)
def test_indirect_jumps_are_unknown_local(
    name: str,
    encoded: str,
    sleigher: X86Sleigher,
) -> None:
    instruction = _decode(sleigher, encoded, 0x1000)

    assert instruction.flows_to == [Address.unknown_local()], name


DIRECT_CALLS = [
    ("call rel32", "e810000000", 0x4000, 0x4015, 0x4005),
    ("call rel32 backward", "e8f0ffffff", 0x4000, 0x3FF5, 0x4005),
    ("call repne prefix", "f2e810000000", 0x1000, 0x1016, 0x1006),
    (
        "call rel32 high address",
        "e810000000",
        0xFFFF800000000000,
        0xFFFF800000000015,
        0xFFFF800000000005,
    ),
]


@pytest.mark.parametrize(
    "name,encoded,address,target,fallthrough",
    DIRECT_CALLS,
    ids=[case[0] for case in DIRECT_CALLS],
)
def test_direct_call_has_target_and_fallthrough(
    name: str,
    encoded: str,
    address: int,
    target: int,
    fallthrough: int,
    sleigher: X86Sleigher,
) -> None:
    instruction = _decode(sleigher, encoded, address)

    assert instruction.flows_to == [
        _absolute(target),
        _absolute(fallthrough),
    ], name


INDIRECT_CALLS = [
    ("call rax", "ffd0", 2),
    ("call [rax]", "ff10", 2),
    ("call [rip+0x10]", "ff1510000000", 6),
    ("call far [rax]", "ff18", 2),
    ("call far m16:16 [rax]", "66ff18", 3),
    ("call far [rbx]", "ff1b", 2),
]


@pytest.mark.parametrize(
    "name,encoded,length",
    INDIRECT_CALLS,
    ids=[case[0] for case in INDIRECT_CALLS],
)
def test_indirect_call_has_unknown_target_and_fallthrough(
    name: str,
    encoded: str,
    length: int,
    sleigher: X86Sleigher,
) -> None:
    instruction = _decode(sleigher, encoded, 0x1000)

    assert instruction.length == length, name
    assert instruction.flows_to == [
        Address.unknown_nonlocal(),
        _absolute(0x1000 + length),
    ], name


RETURNS = [
    ("ret", "c3"),
    ("rep ret", "f3c3"),
    ("ret imm16", "c20800"),
    ("retf", "cb"),
    ("iret", "cf"),
    ("iretq", "48cf"),
]


@pytest.mark.parametrize(
    "name,encoded", RETURNS, ids=[case[0] for case in RETURNS]
)
def test_returns_have_no_flow_targets(
    name: str,
    encoded: str,
    sleigher: X86Sleigher,
) -> None:
    instruction = _decode(sleigher, encoded, 0x1000)

    assert instruction.flows_to == [], name


FLOW_ONLY_CASES = (
    [("90", 0x1000, InstructionType.NOP, (_absolute(0x1001),)),
     ("83c020", 0x400000, InstructionType.ARITHMETIC, (_absolute(0x400003),)),
     ("488b0510000000", 0x1000, InstructionType.ARITHMETIC, (_absolute(0x1007),))]
    + [(raw, pc, InstructionType.BRANCH, (_absolute(target),))
       for _, raw, pc, target in UNCONDITIONAL_JUMPS]
    + [(raw, pc, kind, (_absolute(target), _absolute(next_pc)))
       for kind, cases in ((InstructionType.BRANCH, CONDITIONAL_BRANCHES), (InstructionType.CALL, DIRECT_CALLS))
       for _, raw, pc, target, next_pc in cases]
    + [(raw, 0x1000, InstructionType.BRANCH, (Address.unknown_local(),)) for _, raw in INDIRECT_JUMPS]
    + [(raw, 0x1000, InstructionType.CALL, (Address.unknown_nonlocal(), _absolute(0x1000 + size)))
       for _, raw, size in INDIRECT_CALLS]
    + [(raw, 0x1000, InstructionType.RET, ()) for _, raw in RETURNS]
)


@pytest.mark.parametrize("encoded,address,kind,targets", FLOW_ONLY_CASES)
def test_flow_only_decode_reports_hand_checked_flows(
    encoded: str, address: int, kind: InstructionType, targets: tuple[Address, ...], sleigher: X86Sleigher,
) -> None:
    data = bytes.fromhex(encoded)
    item = _parse(sleigher, data, address)
    assert (item.type, tuple(item.flows_to)) == (kind, targets)
    assert sleigher.parse_flow(data, address) == DecodedFlow(address, len(data), kind, targets)


# SDM CALL, JMP and Jcc use rel32 or r/m64 in long mode. AMD allows
# rel16 or r/m16 and pops a word for RET when 66H is effective.
_NEAR = ("e8", "e9", *(f"0f{cc:02x}" for cc in range(0x80, 0x90)))
_SHORT = ("eb", "e0", "e1", "e2", "e3", *(f"{cc:02x}" for cc in range(0x70, 0x80)))
_INDIRECT = ("ffd0", "ffe0", "ff13", "ff23", "ff1520000000", "ff2520000000")
_HIGH = 0xFFFF800000010000


@pytest.mark.parametrize("encoding", [
    *(op + "1000" for op in _NEAR),
    *(op + "10000100" for op in _NEAR),
    *_INDIRECT, "c3", "c20800",
])
@pytest.mark.parametrize("prefix", ["66", "2e666740", "676641"])
def test_vendor_dependent_near_transfers(
    x86_64_isa: X86_64ISA, sleigher: X86Sleigher, prefix: str, encoding: str,
) -> None:
    data = bytes.fromhex(prefix + encoding)
    for pc in (0x1000, _HIGH):
        image = Image(data, pc)
        for decode in (x86_64_isa.disassemble, x86_64_isa.decode_flows):
            with pytest.raises(ValueError, match="66H.*Intel.*AMD"):
                decode(image, pc)
        assert sleigher.parse(data, pc) is None
        assert sleigher.parse_flow(data, pc) is None


@pytest.mark.parametrize("prefix", ["6666", "4866", "664867"])
def test_only_adjacent_rex_w_can_override_operand_size(
    x86_64_isa: X86_64ISA, prefix: str,
) -> None:
    data = bytes.fromhex(prefix + "e910000000")
    with pytest.raises(ValueError, match="66H.*Intel.*AMD"):
        x86_64_isa.decode_flows(Image(data, _HIGH), _HIGH)


@pytest.mark.parametrize("raw", ["66", "660f", "66ff"])
def test_incomplete_prefix_has_no_transfer(sleigher: X86Sleigher, raw: str) -> None:
    data = bytes.fromhex(raw)
    assert sleigher.parse(data, _HIGH) is None
    assert sleigher.parse_flow(data, _HIGH) is None


def test_ia32_jcc_operand_size_override() -> None:
    # SDM vol. 2A, Jcc. The taken IP wraps to 16 bits, while the
    # untaken path keeps the full next EIP. A missing rel16 is malformed.
    isa = X86_32ISA()
    pc = 0x8041000
    raw = bytes.fromhex("660f85ffff")
    targets = (_absolute(0x1004), _absolute(0x8041005))
    assert isa.decode_flows(Image(raw, pc), pc) == DecodedFlow(pc, 5, InstructionType.BRANCH, targets)
    with pytest.raises(ValueError, match="Available bytes"):
        isa.decode_flows(Image(raw[:-1], pc), pc)


@pytest.mark.parametrize("encoding,kind", [
    ("66e81000", InstructionType.CALL), ("66e90000", InstructionType.BRANCH),
    ("660f851000", InstructionType.BRANCH), ("66ffd0", InstructionType.CALL),
    ("66ff2530000000", InstructionType.BRANCH), ("66c3", InstructionType.RET),
    ("667420", InstructionType.BRANCH),
])
def test_vendor_dependent_instruction_cannot_be_reassembled(
    x86_64_isa: X86_64ISA, encoding: str, kind: InstructionType,
) -> None:
    # A caller can still hold an IR instruction decoded by an older table.
    data = bytes.fromhex(encoding)
    item = Instruction(data, kind, len(data), _HIGH)
    pc = _HIGH + 8
    assert not x86_64_isa.can_encode(item, pc)
    with pytest.raises(ValueError):
        x86_64_isa.required_length(item, pc)
    with pytest.raises(ValueError):
        x86_64_isa.relocate_instruction(item, pc)


def test_short_branch_66h_retarget_checks_original_and_replacement(x86_64_isa: X86_64ISA) -> None:
    pc = 0xfffd
    stale = Instruction(bytes.fromhex("66eb00"), InstructionType.BRANCH, 3, pc)
    with pytest.raises(ValueError, match="cannot be resolved"):
        x86_64_isa.set_instruction_target(stale, _absolute(0xffff))
    item = x86_64_isa.disassemble(Image(bytes.fromhex("66ebff"), pc), pc)
    changed = x86_64_isa.set_instruction_target(item, _absolute(0xfffe))
    assert changed.original_data == bytes.fromhex("66ebfe")
    assert changed.flows_to == [_absolute(0xfffe)]
    with pytest.raises(ValueError):
        x86_64_isa.set_instruction_target(item, _absolute(0x10000))


@pytest.mark.parametrize("declared,trailing", [(6, 0), (8, 1), (7, 9)])
def test_transfer_must_occupy_the_entire_instruction(
    x86_64_isa: X86_64ISA, declared: int, trailing: int,
) -> None:
    data = bytes.fromhex("6648e910000000") + b"\x90" * trailing
    item = Instruction(data, InstructionType.BRANCH, declared, _HIGH)
    dest = _HIGH + 8
    assert not x86_64_isa.can_encode(item, dest)
    with pytest.raises(ValueError):
        x86_64_isa.required_length(item, dest)
    with pytest.raises(ValueError):
        x86_64_isa.relocate_instruction(item, dest)
    with pytest.raises(ValueError):
        x86_64_isa.set_instruction_target(item, _absolute(dest))


def _check_transfer(
    isa: X86_64ISA, data: bytes, pc: int, kind: InstructionType, targets: tuple[Address, ...],
    reads: set[str], writes: set[str] | frozenset[str],
) -> Instruction:
    image = Image(data + b"\x90\xc3", pc)
    expected = DecodedFlow(pc, len(data), kind, targets)
    item = isa.disassemble(image, pc)
    assert item.original_data == data
    assert DecodedFlow(item.address, item.length, item.type, tuple(item.flows_to)) == expected
    assert isa.decode_flows(image, pc) == expected
    assert {(s.kind, s.name) for s in item.depends_on} == typed(reads)
    assert {(s.kind, s.name) for s in item.modifies} == typed(writes)
    assert not isa.is_outlinable(item)
    return item


def _check_transfer_move(isa: X86_64ISA, item: Instruction, expected: Instruction) -> None:
    dest = expected.address
    if item.type is InstructionType.CALL:
        # Preserve the prefix and displacement checks at the encoding layer.
        # The ISA must still refuse to change the pushed return address.
        assert isa._sleigher.reassemble(item, dest) == expected
        assert not isa.can_encode(item, dest)
        with pytest.raises(ValueError, match="CALL"):
            isa.required_length(item, dest)
        with pytest.raises(ValueError, match="CALL"):
            isa.relocate_instruction(item, dest)
    else:
        assert isa.can_encode(item, dest)
        assert isa.required_length(item, dest) == expected.length
        assert isa.relocate_instruction(item, dest) == expected


@pytest.mark.parametrize("opcode", [*_NEAR, *_SHORT])
def test_rex_w_overrides_66h_on_relative_transfers(x86_64_isa: X86_64ISA, opcode: str) -> None:
    # SDM §2.2.1.2, AMD APM vol. 3 §1.2.2. 67H selects ECX on LOOP
    # and JECXZ, leaving the branch base at the full next RIP.
    op = bytes.fromhex("666748" + opcode)
    size = 1 if opcode in _SHORT else 4
    following = len(op) + size
    target = _HIGH + following + 12
    kind = InstructionType.CALL if opcode == "e8" else InstructionType.BRANCH
    reads = set()
    writes = set()
    if opcode == "e8":
        reads, writes = ARGUMENTS[64], tracked(64) - CALLEE_SAVED[64]
    elif opcode in ("e0", "e1", "e2", "e3"):
        reads.add("RCX")
        if opcode in ("e0", "e1"):
            reads.add("flags")
        if opcode != "e3":
            writes.add("RCX")
    elif opcode not in ("e9", "eb"):
        reads.add("flags")

    def check(pc: int, distance: int) -> Instruction:
        data = op + distance.to_bytes(size, "little", signed=True)
        flows = (_absolute(target),)
        if opcode not in ("e9", "eb"):
            flows += (_absolute(pc + following),)
        return _check_transfer(x86_64_isa, data, pc, kind, flows, reads, writes)

    original = check(_HIGH, 12)
    for end in range(following):
        with pytest.raises(ValueError):
            x86_64_isa.decode_flows(Image(original.original_data[:end], _HIGH), _HIGH)
    limit = 1 << (8 * size - 1)
    for displacement in (-limit, -20, limit - 1):
        dest = target - following - displacement
        _check_transfer_move(x86_64_isa, original, check(dest, displacement))
    for displacement in (-limit - 1, limit):
        dest = target - following - displacement
        assert not x86_64_isa.can_encode(original, dest)
        with pytest.raises(ValueError):
            x86_64_isa.required_length(original, dest)
        with pytest.raises(ValueError):
            x86_64_isa.relocate_instruction(original, dest)


@pytest.mark.parametrize("encoding", [*_INDIRECT, "c3", "c20800"])
def test_rex_w_overrides_66h_on_indirect_transfers(x86_64_isa: X86_64ISA, encoding: str) -> None:
    data = bytes.fromhex("6648" + encoding)
    is_call = encoding.startswith(("ffd", "ff1"))
    is_ret = encoding.startswith("c")
    rip = len(encoding) > 6
    if is_ret:
        kind, reads = InstructionType.RET, {"RSP", "ram"}
    else:
        kind = InstructionType.CALL if is_call else InstructionType.BRANCH
        reads = {"ram"} if rip else {"RAX"} if data[3] >= 0xc0 else {"RBX", "ram"}
        if is_call:
            reads |= ARGUMENTS[64]
    writes = tracked(64) - CALLEE_SAVED[64]

    def check(pc: int, raw: bytes) -> Instruction:
        flows = () if is_ret else (Address.unknown_local(),)
        if is_call:
            flows = (Address.unknown_nonlocal(), _absolute(pc + len(data)))
        item = _check_transfer(x86_64_isa, raw, pc, kind, flows, reads, writes)
        if not is_ret and data[3] < 0xc0:
            assert 8 in {s.size for s in item.depends_on if s.name == "ram"}
        return item

    item = check(_HIGH, data)
    dest = _HIGH + 64
    expected = data[:-4] + bytes.fromhex("e0ffffff") if rip else data
    _check_transfer_move(x86_64_isa, item, check(dest, expected))


@pytest.mark.parametrize("opcode", _SHORT)
def test_short_branch_66h_checks_taken_address(x86_64_isa: X86_64ISA, opcode: str) -> None:
    # rel8 has the same width on both vendors. Truncating the taken RIP
    # to 16 bits is harmless exactly when that value already fits.
    for prefix in ("66", "676640"):
        op = bytes.fromhex(prefix + opcode)
        length = len(op) + 1
        for target, pc in ((0, 16), (0xffff, 0x10001)):
            raw = op + (target - pc - length).to_bytes(1, "little", signed=True)
            flows = (_absolute(target),)
            if opcode != "eb":
                flows += (_absolute(pc + length),)
            item = x86_64_isa.disassemble(Image(raw, pc), pc)
            assert tuple(item.flows_to) == flows
            assert x86_64_isa.decode_flows(Image(raw, pc), pc) == DecodedFlow(pc, length, InstructionType.BRANCH, flows)
            dest = pc + 8
            expected = op + (target - dest - length).to_bytes(1, "little", signed=True)
            assert x86_64_isa.can_encode(item, dest)
            assert x86_64_isa.required_length(item, dest) == length
            moved = x86_64_isa.relocate_instruction(item, dest)
            assert moved.original_data == expected
            assert moved == x86_64_isa.disassemble(Image(expected, dest), dest)
            for invalid in (pc + (1 << 16), pc + (-1 if target == 0 else 1)):
                for decode in (x86_64_isa.disassemble, x86_64_isa.decode_flows):
                    with pytest.raises(ValueError, match="66H.*Intel.*AMD"):
                        decode(Image(raw, invalid), invalid)
            with pytest.raises(ValueError):
                x86_64_isa.set_instruction_target(item, _absolute(-1 if target == 0 else 0x10000))


def test_reassemble_updates_fallthrough_flow(
    sleigher: X86Sleigher,
) -> None:
    instruction = _decode(sleigher, "83c020", 0x1000)

    relocated = sleigher.reassemble(instruction, 0x2000)

    assert relocated is not None
    assert relocated.flows_from == []
    assert relocated.flows_to == [_absolute(0x2003)]


def test_reassemble_preserves_direct_jump_target(
    sleigher: X86Sleigher,
) -> None:
    instruction = _decode(sleigher, "e910000000", 0x1000)
    assert instruction.flows_to == [_absolute(0x1015)]

    relocated = sleigher.reassemble(instruction, 0x2000)

    assert relocated is not None
    assert relocated.flows_from == []
    assert relocated.flows_to == [_absolute(0x1015)]


def test_reassemble_updates_conditional_branch_fallthrough(
    sleigher: X86Sleigher,
) -> None:
    instruction = _decode(sleigher, "7422", 0x1000)
    assert instruction.flows_to == [_absolute(0x1024), _absolute(0x1002)]

    relocated = sleigher.reassemble(instruction, 0x1008)

    assert relocated is not None
    assert relocated.flows_from == []
    assert relocated.flows_to == [_absolute(0x1024), _absolute(0x100A)]


def test_reassemble_updates_indirect_call_fallthrough(
    sleigher: X86Sleigher,
) -> None:
    instruction = _decode(sleigher, "ffd0", 0x1000)

    relocated = sleigher.reassemble(instruction, 0x2000)

    assert relocated is not None
    assert relocated.flows_from == []
    assert relocated.flows_to == [
        Address.unknown_nonlocal(),
        _absolute(0x2002),
    ]


def test_reassemble_preserves_indirect_jump_target_kind(
    sleigher: X86Sleigher,
) -> None:
    instruction = _decode(sleigher, "ffe0", 0x1000)

    relocated = sleigher.reassemble(instruction, 0x2000)

    assert relocated is not None
    assert relocated.flows_from == []
    assert relocated.flows_to == [Address.unknown_local()]
