"""Tests for function uplifting and Function.pretty_print."""

from __future__ import annotations

from elftools.elf.elffile import ELFFile
import pytest

from ir import (
    Address,
    AddressKind,
    Function,
    Instruction,
    InstructionType,
    Reference,
)
from uplifter import FunctionFallthroughError, Uplifter


@pytest.fixture(scope="module")
def cross_referenced_sample(uplifted_sample):
    """Return the uplifted sample after cross-reference recovery."""
    parsed, binary, uplifter = uplifted_sample
    uplifter.build_xrefs()
    return parsed, binary, uplifter


def _function(parsed, name: str) -> Function:
    return next(function for function in parsed.functions if function.name == name)


def _instructions(function: Function) -> list[Instruction]:
    return [
        instruction
        for block in function.basic_blocks
        for instruction in block.instructions
    ]


def _calls_to(parsed, caller: str, callee: str) -> list[Instruction]:
    """Identify direct calls by their encoded displacement, independently of the IR edges."""
    target = _function(parsed, callee).start_address
    return [
        ins for ins in _instructions(_function(parsed, caller))
        if ins.original_data == b"\xe8" + (target - ins.address - 5).to_bytes(4, "little", signed=True)
    ]


def test_every_sample_function_is_uplifted(uplifted_sample, sample_elf) -> None:
    parsed, _, uplifter = uplifted_sample

    # Startup functions vary with the linker and libc. Check all 37 C functions.
    with sample_elf.open("rb") as stream:
        symbols = ELFFile(stream).get_section_by_name(".symtab")
        functions = {
            (s.name, s["st_value"], s["st_size"]) for s in symbols.iter_symbols()
            if s["st_info"]["type"] == "STT_FUNC" and s["st_info"]["bind"] == "STB_GLOBAL"
            and s["st_size"] and not s.name.startswith("_")
        }
    assert len(functions) == 37
    assert functions <= {(f.name, f.start_address, f.length) for f in parsed.functions}
    assert len(uplifter.function_map) == len(parsed.functions)

    for function in parsed.functions:
        entry = Address.absolute(function.start_address)
        assert uplifter.function_map[entry] is function
        assert function.basic_blocks
        assert function.basic_blocks[0].start_location == entry


def test_basic_blocks_cover_the_function_extent(uplifted_sample) -> None:
    parsed, binary, _ = uplifted_sample

    for function in parsed.functions:
        instructions = _instructions(function)
        end = function.start_address + function.length

        assert instructions
        assert instructions[0].address == function.start_address
        assert sum(instruction.length for instruction in instructions) == (
            function.length
        )

        for instruction in instructions:
            assert instruction.address + instruction.length <= end
            assert instruction.original_data == binary.read(
                instruction.address, instruction.length
            )

        for previous, current in zip(instructions, instructions[1:]):
            assert current.address == previous.address + previous.length

        for block in function.basic_blocks:
            assert block.instructions
            assert block.containing_function is function
            assert block.start_location == Address.absolute(
                block.instructions[0].address
            )
            for previous, current in zip(
                block.instructions, block.instructions[1:]
            ):
                assert current.address == previous.address + previous.length


def test_flow_edges_and_outgoing_references_are_reciprocal(
    uplifted_sample,
) -> None:
    parsed, _, _ = uplifted_sample

    for function in parsed.functions:
        instructions = _instructions(function)
        by_address = {
            instruction.address: instruction for instruction in instructions
        }
        start = function.start_address
        end = start + function.length
        expected_outgoing: set[Reference] = set()

        for instruction in instructions:
            source = Address.absolute(instruction.address)
            for target in instruction.flows_to:
                if target.kind is AddressKind.ABSOLUTE and (
                    start <= target.value < end
                ):
                    assert target.value in by_address
                    assert source in by_address[target.value].flows_from
                else:
                    expected_outgoing.add(Reference(source, target))

        for instruction in instructions:
            for source in instruction.flows_from:
                assert source.kind is AddressKind.ABSOLUTE
                assert source.value in by_address
                assert Address.absolute(instruction.address) in by_address[
                    source.value
                ].flows_to

        assert len(function.outgoing_references) == len(
            set(function.outgoing_references)
        )
        assert set(function.outgoing_references) == expected_outgoing

        for reference in function.outgoing_references:
            assert reference.from_.kind is AddressKind.ABSOLUTE
            assert reference.from_.value in by_address


def test_branches_split_basic_blocks(uplifted_sample) -> None:
    parsed, _, _ = uplifted_sample
    function = _function(parsed, "divide_safe")

    entry, zero, divide, join = function.basic_blocks
    branch = entry.instructions[-1]
    assert branch.type is InstructionType.BRANCH
    assert branch.flows_to == [divide.start_location, zero.start_location]
    assert zero.start_location == Address.absolute(branch.address + branch.length)
    assert zero.instructions[-1].flows_to == [join.start_location]
    assert divide.instructions[-1].flows_to == [join.start_location]
    assert join.instructions[0].flows_from == [
        Address.absolute(zero.instructions[-1].address),
        Address.absolute(divide.instructions[-1].address),
    ]
    assert join.instructions[-1].type is InstructionType.RET


def test_calls_do_not_end_a_basic_block(uplifted_sample) -> None:
    parsed, _, _ = uplifted_sample
    call, = _calls_to(parsed, "main", "add")
    assert call.type is InstructionType.CALL
    block = next(b for b in _function(parsed, "main").basic_blocks if call in b.instructions)
    following = block.instructions[block.instructions.index(call) + 1]
    assert following.address == call.address + call.length


def test_outgoing_references_cover_calls_branches_and_fallthrough(
    uplifted_sample,
) -> None:
    parsed, _, _ = uplifted_sample

    start = _function(parsed, "_start")
    call, = (ins for ins in _instructions(start) if ins.type is InstructionType.CALL)
    assert Reference(Address.absolute(call.address), Address.unknown_nonlocal()) in start.outgoing_references
    last = _instructions(start)[-1]
    assert Reference(
        Address.absolute(last.address), Address.absolute(start.start_address + start.length)
    ) in start.outgoing_references

    printf = _function(parsed, "<EXTERNAL>::printf")
    jump = _instructions(printf)[-1]
    assert jump.type is InstructionType.BRANCH
    assert Reference(Address.absolute(jump.address), Address.unknown_local()) in printf.outgoing_references

    add = _function(parsed, "add")
    direct, = _calls_to(parsed, "main", "add")
    assert Reference(
        Address.absolute(direct.address), Address.absolute(add.start_address)
    ) in _function(parsed, "main").outgoing_references


class _CodeBinary:
    """Minimal in-memory binary for decoding a hand-authored function."""

    def __init__(self, base: int, data: bytes) -> None:
        self.base = base
        self.data = data

    def read(self, address: int, length: int) -> bytes:
        offset = address - self.base
        if offset < 0 or offset + length > len(self.data):
            raise ValueError(f"virtual address {address:#x} is not mapped")
        return self.data[offset : offset + length]

    def mapped_ranges(self) -> list[tuple[int, int]]:
        return [(self.base, len(self.data))]


@pytest.mark.parametrize(("code", "diagnostic"), [
    pytest.param("", "has no bytes", id="empty"),
    pytest.param("e8", "extends past the function end", id="truncated-call"),
    pytest.param("eb 01 90 c3", "unreachable from entry", id="jump-over-nop"),
])
def test_uplift_rejects_invalid_function_extents(code: str, diagnostic: str) -> None:
    data = bytes.fromhex(code)
    # Allow the decoder to read past the declared end of the truncated call.
    uplifter = Uplifter("x86_64", _CodeBinary(0x1000, data + bytes(4)))
    function = Function("fragment", -1, 0x1000, len(data))
    with pytest.raises(ValueError, match=diagnostic):
        uplifter.uplift_function(function)
    assert function.basic_blocks == []


@pytest.mark.parametrize(("isa_name", "encoded", "falls_through"), [
    pytest.param("x86_64", "c3", False, id="x86-return"),
    pytest.param("x86_64", "ffe0", False, id="x86-indirect-jump"),
    pytest.param("x86_64", "eb00", False, id="x86-jump-to-next"),
    pytest.param("x86_64", "7500", True, id="x86-conditional-to-next"),
    pytest.param("x86_64", "75fe", True, id="x86-conditional-loop"),
    pytest.param("x86_64", "e805000000", True, id="x86-returning-call"),
    pytest.param("riscv64", "6f004000", False, id="rv64-jump-to-next"),
    pytest.param("riscv64", "09a0", False, id="rv64-compressed-jump-to-next"),
    pytest.param("riscv64", "6302b500", True, id="rv64-conditional-to-next"),
    pytest.param("riscv32", "ef004000", True, id="rv32-returning-call"),
])
def test_require_terminator(isa_name: str, encoded: str, falls_through: bool) -> None:
    code = bytes.fromhex(encoded)
    entry = 0x1000
    uplifter = Uplifter(isa_name, _CodeBinary(entry, code))
    function = Function("fragment", -1, entry, len(code))

    if falls_through:
        with pytest.raises(FunctionFallthroughError, match="falls through") as error:
            uplifter.uplift_function(function, require_terminator=True)
        assert error.value.target == entry + len(code)
        assert Address.absolute(entry) not in uplifter.function_map
        assert not function.basic_blocks
    else:
        uplifter.uplift_function(function, require_terminator=True)
        assert uplifter.function_map[Address.absolute(entry)] is function


def test_fallthrough_targets_protect_half_open_extents() -> None:
    # A target can land inside an instruction or in more than one extent.
    code = bytes.fromhex("90 c3 b8 00 00 00 00 c3 c3 c3 c3")
    uplifter = Uplifter("x86_64", _CodeBinary(0x1000, code))
    for start, length in [(0x1008, 1), (0x1002, 6), (0x1000, 2), (0x1001, 1), (0x1009, 1), (0x100a, 1)]:
        uplifter.uplift_function(Function("fragment", -1, start, length))

    # Use an ordered set view so the input is reliably out of order.
    targets = dict.fromkeys([0x1009, 0x1004, 0x1001, 0x0fff]).keys()
    assert uplifter.entries_to_preserve([], fallthrough_targets=targets) == {
        0x1000, 0x1001, 0x1002, 0x1009,
    }


def test_unmatched_fallthrough_targets_avoid_quadratic_scan() -> None:
    comparisons = 0

    class Target(int):
        def __lt__(self, other: int) -> bool:
            nonlocal comparisons
            comparisons += 1
            return super().__lt__(other)

    count = 256
    uplifter = Uplifter("x86_64", _CodeBinary(0, b"\xc3" * (4 * count)))
    for i in range(count):
        uplifter.uplift_function(Function("fragment", -1, 4 * i, 1))
    targets = {Target(4 * i + 1) for i in range(count)}
    assert not uplifter.entries_to_preserve([], fallthrough_targets=targets)
    # Allow sorting and a logarithmic search per function without timing the test.
    assert comparisons < 4 * count * count.bit_length()


def test_preserved_ranges_protect_half_open_extents(monkeypatch) -> None:
    code = bytes.fromhex("90 c3 90 90 c3 c3 c3 c3 c3 c3 c3 90 90 c3 c3 c3")
    uplifter = Uplifter("x86_64", _CodeBinary(0, code))
    for start, length in [(11, 3), (0, 2), (2, 3), (3, 2), (14, 1), (15, 1)]:
        uplifter.uplift_function(Function("fragment", -1, start, length))
    for start in range(5, 11):
        uplifter.uplift_function(Function("fragment", -1, start, 1))

    scans = []
    decode = uplifter.isa.decode_control_flow_range

    def record_scan(binary, start: int, end: int):
        scans.append((start, end))
        return decode(binary, start, end)

    monkeypatch.setattr(uplifter.isa, "decode_control_flow_range", record_scan)
    ranges = [(12, 13), (7, 10), (4, 8), (5, 6), (12, 13), (13, 14), (15, 16)]
    assert uplifter.entries_to_preserve(ranges, fallthrough_targets={0}) == {
        0, 2, 3, 5, 6, 7, 8, 9, 11, 15,
    }
    assert scans == ranges


def test_disjoint_preserved_ranges_avoid_quadratic_scan() -> None:
    comparisons = 0

    class End(int):
        def __gt__(self, other: int) -> bool:
            nonlocal comparisons
            comparisons += 1
            return super().__gt__(other)

    count = 256
    uplifter = Uplifter("x86_64", _CodeBinary(0, b"\xc3" * (4 * count)))
    for i in range(count):
        uplifter.uplift_function(Function("fragment", -1, 4 * i, 1))
    ranges = [(4 * i + 1, End(4 * i + 2)) for i in range(count)]
    assert not uplifter.entries_to_preserve(ranges)
    assert comparisons < 4 * count * count.bit_length()


def test_predecessors_avoid_quadratic_scan(monkeypatch) -> None:
    comparisons = 0
    equal = Address.__eq__

    def counted_equal(left: Address, right: object) -> bool:
        nonlocal comparisons
        comparisons += 1
        return equal(left, right)

    # Every JE targets the RET.
    count = 256
    code = b"".join(
        b"\x0f\x84" + (6 * i).to_bytes(4, "little") for i in reversed(range(count))
    ) + b"\xc3"
    uplifter = Uplifter("x86_64", _CodeBinary(0, code))
    function = Function("branches", -1, 0, len(code))
    instructions = uplifter._decode_linear(function, 0, len(code))
    # Supply duplicate edges explicitly since the decoder can merge them.
    instructions[0].flows_to *= 2
    monkeypatch.setattr(Address, "__eq__", counted_equal)
    _, outgoing = uplifter._recover_flow(function, instructions, 0, len(code), set())

    assert not outgoing
    assert comparisons < 4 * count
    assert instructions[6].flows_from == [Address.absolute(0)]
    assert instructions[6 * count].flows_from == [Address.absolute(6 * i) for i in range(count)]


def test_outgoing_references_avoid_quadratic_scan(monkeypatch) -> None:
    comparisons = 0
    equal = Reference.__eq__

    def counted_equal(left: Reference, right: object) -> bool:
        nonlocal comparisons
        comparisons += 1
        return equal(left, right)

    count = 256
    code = b"\xff\xd0" * count
    uplifter = Uplifter("x86_64", _CodeBinary(0, code))
    function = Function("calls", -1, 0, len(code))
    instructions = uplifter._decode_linear(function, 0, len(code))
    # Repeat both the unknown call target and the out-of-function fallthrough.
    instructions[len(code) - 2].flows_to *= 2
    monkeypatch.setattr(Reference, "__eq__", counted_equal)
    _, outgoing = uplifter._recover_flow(function, instructions, 0, len(code), set())

    expected = [Reference(Address.absolute(2 * i), Address.unknown_nonlocal()) for i in range(count)]
    expected.append(Reference(Address.absolute(len(code) - 2), Address.absolute(len(code))))
    assert outgoing == expected
    assert comparisons < 4 * count


def test_uplift_accepts_case_bodies_after_an_indirect_switch_jump(
    monkeypatch, x86_64_isa
) -> None:
    # cmp edi, 2; ja default; mov eax, edi; jmp rax; (case body) ...
    code = bytes.fromhex(
        "83ff02"
        "770b"
        "8bc7"
        "ffe0"
        "90"
        "b82a000000"
        "c3"
        "b8ffffffff"
        "c3"
    )
    monkeypatch.setattr("uplifter.create_isa", lambda name: x86_64_isa)
    uplifter = Uplifter("x86_64", _CodeBinary(0x1000, code))
    function = Function(
        name="switch",
        file_offset=-1,
        start_address=0x1000,
        length=len(code),
    )

    uplifter.uplift_function(function)

    instructions = _instructions(function)
    assert [instruction.address for instruction in instructions] == [
        0x1000,
        0x1003,
        0x1005,
        0x1007,
        0x1009,
        0x100A,
        0x100F,
        0x1010,
        0x1015,
    ]
    assert [block.start_location for block in function.basic_blocks] == [
        Address.absolute(0x1000),
        Address.absolute(0x1005),
        Address.absolute(0x1009),
        Address.absolute(0x1010),
    ]

    indirect = instructions[3]
    assert indirect.type is InstructionType.BRANCH
    assert indirect.flows_to == [Address.unknown_local()]
    assert function.outgoing_references == [
        Reference(Address.absolute(0x1007), Address.unknown_local())
    ]
    assert function.has_unk_local_reference()


def test_sample_jump_table_function_is_uplifted(uplifted_sample) -> None:
    parsed, _, _ = uplifted_sample
    function = _function(parsed, "switch_dispatch")

    entry, dispatch, *cases, join = function.basic_blocks
    indirect = dispatch.instructions[-1]
    assert indirect.type is InstructionType.BRANCH
    assert function.has_unk_local_reference()
    assert function.outgoing_references == [
        Reference(Address.absolute(indirect.address), Address.unknown_local())
    ]

    # Seven case bodies and the default each get a separate block.
    assert len(cases) == 8
    assert entry.instructions[-1].flows_to == [cases[-1].start_location, dispatch.start_location]
    assert cases[0].start_location == Address.absolute(indirect.address + indirect.length)
    for case in cases:
        assert case.instructions[-1].flows_to == [join.start_location]
    assert join.instructions[-1].type is InstructionType.RET


def test_has_unk_local_reference_distinguishes_functions(
    uplifted_sample,
) -> None:
    parsed, _, _ = uplifted_sample

    assert _function(parsed, "<EXTERNAL>::printf").has_unk_local_reference()
    assert _function(parsed, "switch_dispatch").has_unk_local_reference()
    assert not _function(parsed, "add").has_unk_local_reference()


def test_uplift_rejects_flow_into_the_middle_of_an_instruction(
    monkeypatch, uplifted_sample
) -> None:
    _, binary, _ = uplifted_sample
    instructions = {
        0x1000: Instruction(
            original_data=b"\xeb\x00",
            type=InstructionType.BRANCH,
            length=2,
            address=0x1000,
            flows_to=[Address.absolute(0x1001)],
        ),
        0x1002: Instruction(
            original_data=b"\x90\x90",
            type=InstructionType.NOP,
            length=2,
            address=0x1002,
            flows_to=[Address.absolute(0x1004)],
        ),
    }

    uplifter = Uplifter("x86_64", binary)
    monkeypatch.setattr(uplifter.isa, "disassemble", lambda binary, address: instructions[address])
    function = Function(
        name="misaligned",
        file_offset=-1,
        start_address=0x1000,
        length=4,
    )

    with pytest.raises(ValueError, match="not an instruction boundary"):
        uplifter.uplift_function(function)
    assert Address.absolute(0x1000) not in uplifter.function_map


def test_pretty_print_writes_blocks_and_flow_details(
    capsys, uplifted_sample
) -> None:
    parsed, _, _ = uplifted_sample
    function = _function(parsed, "divide_safe")

    assert function.pretty_print() is None
    output = capsys.readouterr().out

    entry, zero, divide, _ = function.basic_blocks
    branch = entry.instructions[-1]
    address = function.start_address
    assert (
        f"function divide_safe @ {address:#x} "
        f"({function.length:#x} bytes, 4 blocks, {len(_instructions(function))} instructions)"
    ) in output
    assert (
        f"  block 0 @ {address:#x} ({len(entry.instructions)} instructions, "
        f"{zero.start_location.value - address:#x} bytes)"
    ) in output
    assert f"{branch.address:#x}  {branch.original_data.hex()}" in output
    assert "branch" in output
    assert f"to=[{divide.start_location.value:#x}, {zero.start_location.value:#x}]" in output
    assert f"from=[{zero.instructions[-1].address:#x}, {divide.instructions[-1].address:#x}]" in output


def test_pretty_print_renders_unknown_flow_kinds(
    capsys, uplifted_sample
) -> None:
    parsed, _, _ = uplifted_sample

    _function(parsed, "<EXTERNAL>::printf").pretty_print()
    assert "to=[UNK_LOCAL]" in capsys.readouterr().out

    start = _function(parsed, "_start")
    call, = (ins for ins in _instructions(start) if ins.type is InstructionType.CALL)
    start.pretty_print()
    assert f"to=[UNK_NONLOCAL, {call.address + call.length:#x}]" in capsys.readouterr().out


def test_pretty_print_summarizes_large_state_lists(
    capsys, uplifted_sample
) -> None:
    parsed, _, _ = uplifted_sample

    _function(parsed, "_init").pretty_print()
    output = capsys.readouterr().out

    # The conservative call and return sets include TILECFG and TMM0 through TMM7.
    assert "mod=161 states (RSP, ram, RAX, RCX, RDX, RSI, RDI, R8, ... +153)" in output
    assert "mod=161 states (RIP, RSP, RAX, RCX, RDX, RSI, RDI, R8, ... +153)" in output
    assert "TR_Attributes" not in output


def test_build_xrefs_records_direct_callers(cross_referenced_sample) -> None:
    parsed, _, _ = cross_referenced_sample

    for name, count in (("add", 1), ("divide_safe", 2)):
        target = _function(parsed, name)
        calls = _calls_to(parsed, "main", name)
        assert len(calls) == count
        for call in calls:
            assert Reference(
                Address.absolute(call.address), Address.absolute(target.start_address)
            ) in target.incoming_references


def test_build_xrefs_records_pointer_references(cross_referenced_sample) -> None:
    parsed, binary, _ = cross_referenced_sample
    frame_dummy = _function(parsed, "frame_dummy")
    slot = binary.symbol_address("__frame_dummy_init_array_entry")
    assert slot is not None
    assert binary.read(slot, 8) == frame_dummy.start_address.to_bytes(8, "little")
    assert Reference(
        Address.absolute(slot), Address.absolute(frame_dummy.start_address)
    ) in frame_dummy.incoming_references


def test_build_xrefs_records_32_bit_immediate_references(
    cross_referenced_sample,
) -> None:
    parsed, binary, _ = cross_referenced_sample
    main = _function(parsed, "main")
    start = _function(parsed, "_start")

    # The non-PIE startup stub loads main with a 32-bit immediate.
    code = binary.read(start.start_address, start.length)
    immediate = code.index(main.start_address.to_bytes(4, "little"))
    assert Reference(
        Address.absolute(start.start_address + immediate), Address.absolute(main.start_address)
    ) in main.incoming_references


def test_build_xrefs_ignores_fallthrough_edges() -> None:
    # Alignment padding falls through to the next function without calling it.
    binary = _CodeBinary(0x1000, bytes.fromhex("90 c3"))
    uplifter = Uplifter("x86_64", binary)
    target = Function("target", -1, 0x1001, 1)
    uplifter.uplift_function(target)
    uplifter.build_xrefs()
    assert not target.incoming_references


def test_build_xrefs_never_computes_state_effects(
    uplifted_sample, monkeypatch
) -> None:
    parsed, _, uplifter = uplifted_sample
    scanned = []
    decode_control_flow_range = uplifter.isa.decode_control_flow_range

    def record_range(binary, start, end):
        scanned.append((start, end))
        return decode_control_flow_range(binary, start, end)

    def disassemble(binary, address):
        raise AssertionError(
            "build_xrefs must not compute instruction state effects"
        )

    monkeypatch.setattr(uplifter.isa, "disassemble", disassemble)
    monkeypatch.setattr(
        uplifter.isa, "decode_control_flow_range", record_range
    )

    uplifter.build_xrefs()

    assert scanned
    add = _function(parsed, "add")
    call, = _calls_to(parsed, "main", "add")
    assert Reference(Address.absolute(call.address), Address.absolute(add.start_address)) in add.incoming_references


def test_build_xrefs_is_unique_and_idempotent(cross_referenced_sample) -> None:
    parsed, _, uplifter = cross_referenced_sample
    before = {
        function.start_address: list(function.incoming_references)
        for function in parsed.functions
    }

    uplifter.build_xrefs()

    for function in parsed.functions:
        references = function.incoming_references
        assert len(references) == len(set(references))
        assert references == before[function.start_address]


def test_pretty_print_renders_incoming_references(
    capsys, cross_referenced_sample
) -> None:
    parsed, _, _ = cross_referenced_sample

    add = _function(parsed, "add")
    add.pretty_print()
    output = capsys.readouterr().out

    assert "incoming references (2 references):" in output
    for caller in ("main", "mix_a"):
        call, = _calls_to(parsed, caller, "add")
        assert f"{call.address:#x} -> {add.start_address:#x}" in output

