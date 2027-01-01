"""Tests for the outlining optimizer."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from elftools.elf.elffile import ELFFile
import pytest

from binary.raw import RawBinary, Region
from ir import (
    Address,
    AddressKind,
    BasicBlock,
    FreeSpace,
    Function,
    Instruction,
    InstructionType,
    StateSpace,
    StateSpaceKind,
)
from isa import create_isa
from optimizers import function_remover, outliner
from uplifter import FunctionExtentError, Uplifter

RAX = StateSpace(StateSpaceKind.REGISTER, "RAX", 8)
R10 = StateSpace(StateSpaceKind.REGISTER, "R10", 8)
R11 = StateSpace(StateSpaceKind.REGISTER, "R11", 8)
R12 = StateSpace(StateSpaceKind.REGISTER, "R12", 8)


class _MemoryBinary:
    """A small writable address space for decoded synthetic functions."""

    def __init__(self, size: int = 0x4000) -> None:
        self.data = bytearray(size)

    def read(self, address: int, length: int) -> bytes:
        if address < 0 or address + length > len(self.data):
            raise ValueError(f"unmapped read at {address:#x}")
        return bytes(self.data[address : address + length])

    def write(self, address: int, data: bytes) -> None:
        if address < 0 or address + len(data) > len(self.data):
            raise ValueError(f"unmapped write at {address:#x}")
        self.data[address : address + len(data)] = data


def _decode_function(
    isa,
    binary: _MemoryBinary,
    name: str,
    start: int,
    code: bytes,
) -> Function:
    binary.write(start, code)
    function = Function(
        name=name,
        file_offset=-1,
        start_address=start,
        length=len(code),
    )
    instructions: list[Instruction] = []
    address = start
    while address < start + len(code):
        instruction = isa.disassemble(binary, address)
        instructions.append(instruction)
        address += instruction.length
    block = BasicBlock(
        start_location=Address.absolute(start),
        containing_function=function,
        instructions=instructions,
    )
    function.basic_blocks = [block]
    return function


def _make_synthetic(
    isa, *, with_free_space: bool = True
) -> tuple[_MemoryBinary, list[Function], SimpleNamespace, list[FreeSpace]]:
    binary = _MemoryBinary()
    sequence = bytes.fromhex("8b07" "0306" "0fafc0" "8902")
    code = sequence + b"\xc3"
    functions = [
        _decode_function(isa, binary, f"f{index}", start, code)
        for index, start in enumerate((0x1000, 0x1100, 0x1200))
    ]
    uplifter = SimpleNamespace(
        function_map={
            Address.absolute(function.start_address): function
            for function in functions
        }
    )
    free_space = (
        [FreeSpace(Address.absolute(0x3000), 0x100, "test free space")]
        if with_free_space
        else []
    )
    return binary, functions, uplifter, free_space


@pytest.fixture
def synthetic_case(x86_64_isa, call_outlining):
    binary, functions, uplifter, free_space = _make_synthetic(x86_64_isa)
    result = outliner.run_optimizer(
        binary, uplifter, x86_64_isa, free_space
    )
    assert result is not None
    return x86_64_isa, binary, functions, uplifter, free_space, result


def _load_red_zone_functions(
    isa, object_path, base: int = 0x1000
) -> tuple[_MemoryBinary, dict[str, Function]]:
    """Load the NASM fixture's functions from its ELF symbol table."""
    with object_path.open("rb") as stream:
        elf = ELFFile(stream)
        data = elf.get_section_by_name(".text").data()
        symbols = {
            symbol.name: symbol["st_value"]
            for symbol in elf.get_section_by_name(".symtab").iter_symbols()
            if symbol.name and symbol["st_info"]["type"] != "STT_FILE"
        }

    binary = _MemoryBinary(size=0x10000)
    binary.write(base, data)

    functions: dict[str, Function] = {}
    for name, end in symbols.items():
        if not name.endswith("_end"):
            continue
        function_name = name[: -len("_end")]
        start = symbols.get(function_name)
        if start is None or start >= end:
            continue
        functions[function_name] = _decode_function(
            isa,
            binary,
            function_name,
            base + start,
            data[start:end],
        )
    return binary, functions


@pytest.fixture(scope="module")
def red_zone_case(x86_64_isa, red_zone_object):
    binary, functions = _load_red_zone_functions(x86_64_isa, red_zone_object)
    original = bytes(binary.data)
    uplifter = SimpleNamespace(
        function_map={
            Address.absolute(function.start_address): function
            for function in functions.values()
        }
    )
    free_space = [
        FreeSpace(Address.absolute(0x3000), 0x1000, "test free space")
    ]
    result = outliner.run_optimizer(
        binary, uplifter, x86_64_isa, free_space
    )
    assert result is not None
    return binary, original, functions, result


def _selected_function_names(result) -> set[str]:
    return {
        block.containing_function.name
        for match in result.selected_matches
        for block in match.blocks
    }


@pytest.mark.parametrize("name,observer,listed,executable,blocked", [
    (name, *case) for name in ("x86", "x86_64") for case in (
        ("d937", True, True, True),
        ("66d97704", False, True, True),
        ("9bd9b700010000", True, True, True),
        ("d937", False, False, False),
        ("b8d9370000", True, True, False),  # MOV immediate
        ("d9f7", True, True, False),  # FINCSTP, register form
        ("d92f", True, True, False),  # FLDCW
        ("dd37", True, True, True),  # FNSAVE
        ("66dd7704", False, True, True),
        ("9bddb700010000", True, True, True),  # FSAVE
        ("dd37", False, False, False),
        ("dd27", False, True, False),  # FRSTOR
        ("0fae07", True, True, True),  # FXSAVE
        ("0fae4704", False, True, True),
        ("0fae07", False, False, False),
        ("0fae0f", False, True, False),  # FXRSTOR
        # SDM vol. 1 §13.5.1. Set EDX:EAX=1 to include the x87 component.
        *((f"b80100000031d2{rex}{op}", listed, True, True)
          for op in ("0fae27", "0fae37", "0fc727", "0fc72f")  # XSAVE, XSAVEOPT, XSAVEC, XSAVES
          for rex in (("", "48") if name == "x86_64" else ("",)) for listed in (False, True)),
        ("0fc71f", False, True, False),     # XRSTORS
        ("0fc7f0", True, True, False),      # RDRAND EAX
        ("0faee8", True, True, False),  # LFENCE, register form
    )
] + [
    ("x86_64", "490fae8700010000", True, True, True),  # FXSAVE64
    ("x86_64", "480fae0424", False, True, True),
    ("x86_64", "f30faec0", True, True, False),  # RDFSBASE, register form
    ("x86_64", "480fc727", False, False, False),  # Data outside executable ranges
    ("x86_64", "480fae2f", True, True, False),    # XRSTOR64
])
def test_x87_outlining_depends_on_environment_store(tmp_path, name, observer, listed, executable, blocked):
    code = bytes.fromhex("d9e8 d9eb d9e0 d9e1 d9fa d9e5 ddd8 ddd8 c3")
    data = bytearray(0x3000)
    functions = []
    for index in range(3):
        offset = index * 0x100
        data[offset:offset + len(code)] = code
        functions.append(Function(f"f{index}", -1, 0x1000 + offset, len(code)))
    extra = bytes.fromhex(observer + "c3")
    data[0x1000:0x1000 + len(extra)] = extra
    if listed:
        functions.append(Function("observer", -1, 0x2000, len(extra)))
    path = tmp_path / "image"
    path.write_bytes(data)
    binary = RawBinary(path, [
        Region(0x1000, 0, 0x1000, 5),
        Region(0x2000, 0x1000, 0x1000, 5 if executable else 4),
        Region(0x3000, 0x2000, 0x1000, 5),
    ])
    up = Uplifter(name, binary)
    up.isa.prepare_disassembly(binary, functions)
    for function in functions:
        up.uplift_function(function)
    ins = functions[0].basic_blocks[0].instructions[0]
    assert up.isa.is_outlinable(ins) is not blocked
    assert up.isa.can_reorder_across(ins) is not blocked
    assert up.isa.can_encode(ins, 0x1000)
    assert up.isa.can_encode(ins, 0x1001) is not blocked
    if blocked:
        with pytest.raises(ValueError):
            up.isa.required_length(ins, 0x1001)
        with pytest.raises(ValueError):
            up.isa.relocate_instruction(ins, 0x1001)
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(0x3000), 256, "test")])
    assert bool(result.selected_matches) is not blocked
    if blocked:
        assert binary.image_bytes() == data
    else:
        match, = result.selected_matches
        assert match.is_tail
        assert binary.read(0x1000, 1) == b"\xe9"


@pytest.mark.parametrize("name", ["x86", "x86_64"])
@pytest.mark.parametrize("prepare", [True, False])
@pytest.mark.parametrize("complete", [True, False])
@pytest.mark.parametrize("immediate", ["d937c390", "dd37c390", "0fae0790", "0fae3790", "0fc72790"])
def test_unlisted_x87_store_requires_verified_boundaries(tmp_path, name, prepare, complete, immediate):
    path = tmp_path / "image"
    # Split the apparent save inside MOV's immediate across executable mappings.
    path.write_bytes(bytes.fromhex(f"b8 {immediate} c3 d9e8 c3"))
    image = RawBinary(path, [Region(0x1000, 0, 2, 5), Region(0x1002, 2, 1, 5), Region(0x1003, 3, 6, 5)])
    up = Uplifter(name, image)
    prefix = Function("prefix", -1, 0x1000, 6 if complete else 1)
    good = Function("valid", -1, 0x1006, 3)
    if prepare:
        up.isa.prepare_disassembly(image, [prefix, good])
    if complete:
        up.uplift_function(prefix)
    else:
        with pytest.raises(FunctionExtentError):
            up.uplift_function(prefix)
    up.uplift_function(good)
    assert up.isa.is_outlinable(good.basic_blocks[0].instructions[0]) is complete


@pytest.mark.parametrize("tail,saved", [
    ("67d934", True), ("6766d934", True), ("67d92c", False), ("d934", False), ("6790d934", False),
])
def test_ia32_x87_save_at_mapping_end(tmp_path: Path, tail: str, saved: bool) -> None:
    # 67 D9 34 is FNSTENV [SI]. Without 67, the SIB would be missing.
    path = tmp_path / "image"
    data = bytes.fromhex("d9e8 c3" + tail)
    path.write_bytes(data)
    image = RawBinary(path, [Region(0x1000, 0, 4, 5), Region(0x1004, 4, len(data) - 4, 5)])
    isa = create_isa("x86")
    item = isa.disassemble(image, 0x1000)
    assert isa.can_encode(item, 0x1100) is not saved
    assert isa.contains_possible_x87_save(data) is saved


@pytest.mark.parametrize("name", ["x86", "x86_64"])
@pytest.mark.parametrize("observer,saves", [("d937c3", True), ("b8d937c390c3", False)])
def test_x87_previously_lifted_observer(tmp_path: Path, name: str, observer: str, saves: bool) -> None:
    path = tmp_path / "image"
    code = bytes.fromhex(observer)
    path.write_bytes(bytes.fromhex("d9e8 c3") + code)
    image = RawBinary(path, [Region(0x1000, 0, 3 + len(code), 5)])
    function = Function("observer", -1, 0x1003, len(code))
    Uplifter(name, image).uplift_function(function)
    isa = create_isa(name)
    isa.prepare_disassembly(image, [function])
    item = isa.disassemble(image, 0x1000)
    assert isa.image_saves_x87_pointer(image) is saves
    assert isa.can_encode(item, 0x1100) is not saves


@pytest.mark.parametrize("name", ["x86", "x86_64"])
def test_x87_image_revision(tmp_path: Path, name: str) -> None:
    path = tmp_path / "image"
    path.write_bytes(bytes.fromhex("d9e8 c3 9090 c3"))
    image = RawBinary(path, [Region(0x1000, 0, 6, 5)])
    isa = create_isa(name)
    item = isa.disassemble(image, 0x1000)
    assert isa.can_encode(item, 0x1100)
    image.write(0x1003, bytes.fromhex("d937"))
    assert not isa.can_encode(item, 0x1100)
    assert isa.image_saves_x87_pointer(image)
    image.write(0x1003, bytes.fromhex("9090"))
    assert not isa.image_saves_x87_pointer(image)
    assert isa.can_encode(isa.disassemble(image, 0x1000), 0x1100)


@pytest.mark.parametrize("name", ["x86", "x86_64"])
def test_x87_edited_instruction_boundaries(tmp_path: Path, name: str) -> None:
    path = tmp_path / "image"
    path.write_bytes(bytes.fromhex("90 d937 9090 c3 d9e8 c3"))
    image = RawBinary(path, [Region(0x1000, 0, 9, 5)])
    up = Uplifter(name, image)
    assert up.isa.image_saves_x87_pointer(image)
    # Replacing NOP with MOV EAX,imm32 turns the save into operand bytes.
    image.write(0x1000, b"\xb8")
    up.uplift_function(Function("prefix", -1, 0x1000, 6))
    item = up.isa.disassemble(image, 0x1006)
    assert up.isa.can_encode(item, 0x1100)
    image.write(0x1000, b"\x90")
    assert not up.isa.can_encode(item, 0x1100)


@pytest.mark.parametrize("name", ["x86", "x86_64"])
def test_x87_waiting_forms_and_image_scope(name):
    isa = create_isa(name)
    first, second = _MemoryBinary(), _MemoryBinary()
    first.write(0x1000, bytes.fromhex("9bd937 9bdbe3 d9e8"))
    second.write(0x1000, bytes.fromhex("d9e8"))
    for address in (0x1000, 0x1003, 0x1006):
        ins = isa.disassemble(first, address)
        assert not isa.is_outlinable(ins)
        # SDM vol. 1 §8.1.8. FSTENV and FINIT are control instructions.
        # Changing the PC of FLD1 changes the saved FIP.
        assert isa.can_encode(ins, 0x1100) is (address != 0x1006)
    assert isa.is_outlinable(isa.disassemble(second, 0x1000))


@pytest.mark.parametrize("encoding", [
    "f3480f1ec8", "f30f1ec9", "f3480faee8", "f30faee8", "f30f012f",
    "f30f01ea", "f30f01e8", "f30fae37", "0f38f60f", "480f38f60f",
    "660f38f50f", "66480f38f50f", "8ed0", "66418e12",
])
def test_x86_64_shadow_stack_and_ss_barriers(encoding):
    isa = create_isa("x86_64")
    binary = _MemoryBinary()
    binary.write(0x1000, bytes.fromhex(encoding))
    instruction = isa.disassemble(binary, 0x1000)
    assert not isa.is_outlinable(instruction)
    assert not isa.can_reorder_across(instruction)


@pytest.mark.parametrize("name", ["x86", "x86_64"])
def test_mpx_stack_lower_bound(name: str) -> None:
    isa = create_isa(name)
    binary = _MemoryBinary()
    for raw in ("f30f1b4c2408", "f30f1b4d08", "660f1b0b"):
        data = bytes.fromhex(raw)
        binary.write(0x1000, data)
        item = isa.disassemble(binary, 0x1000)
        assert not isa.is_call_outlinable(item)
        assert not isa.is_outlinable(item)
        if raw == "f30f1b4c2408":
            with pytest.raises(ValueError, match="lower bound"):
                isa.add_extra_stack_space(item, isa.pointer_size)
        else:
            assert isa.add_extra_stack_space(item, isa.pointer_size).original_data == data


@pytest.mark.parametrize("name", ["x86", "x86_64"])
@pytest.mark.parametrize(("suffix", "safe"), [("660f1b0b", False), ("0f180b", True)])
def test_mpx_blocks_whole_function(name: str, suffix: str, safe: bool) -> None:
    binary = _MemoryBinary()
    up = Uplifter(name, binary)
    move = bytes.fromhex(suffix)
    code = bytes.fromhex("890f 894f08 894f10 894f18 894f20 75") + bytes([len(move)]) + move + b"\x90\xc3"
    for index in range(3):
        start = 0x1000 + index * 0x100
        binary.write(start, code)
        fn = Function(f"f{index}", -1, start, len(code))
        up.uplift_function(fn)
    block = fn.basic_blocks[0]
    assert up.isa.tail_context(fn) is safe
    assert up.isa.can_outline_region(fn, block, block.instructions, 0, 5) is safe
    assert up.isa.contiguous_outline_limit(fn, block, 0, 5) == (5 if safe else 0)
    assert up.isa._check_outline_regions({}, [(block, block.instructions, 0, 5)]) == [safe]
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(0x3000), 256, "test")])
    assert bool(result.selected_matches) is safe


@pytest.mark.parametrize(("load", "safe"), [("8ed0", False), ("488e17", False), ("8ed8", True)])
def test_x86_64_mov_ss_blocks_whole_function(load, safe):
    binary = _MemoryBinary()
    up = Uplifter("x86_64", binary)
    move = bytes.fromhex(load)
    code = bytes.fromhex("48890f 48894f08 48894f10 75") + bytes([len(move)]) + move + b"\x90\xc3"
    for index in range(3):
        start = 0x1000 + index * 0x100
        binary.write(start, code)
        fn = Function(f"f{index}", -1, start, len(code))
        up.uplift_function(fn)
    block = fn.basic_blocks[0]
    assert up.isa.can_outline_region(fn, block, block.instructions, 0, 3) is safe
    assert up.isa._check_outline_regions({}, [(block, block.instructions, 0, 3)]) == [safe]
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(0x3000), 256, "test")])
    assert bool(result.selected_matches) is safe


def _check_x86_interrupt_paths(image: bytes, name: str, encoding: str) -> None:
    """Run the taken and fallthrough paths with IF initially clear."""
    import unicorn
    from unicorn import x86_const as x86

    if name == "x86":
        mode, sp, pc, width = unicorn.UC_MODE_32, x86.UC_X86_REG_ESP, x86.UC_X86_REG_EIP, 4
    else:
        mode, sp, pc, width = unicorn.UC_MODE_64, x86.UC_X86_REG_RSP, x86.UC_X86_REG_RIP, 8
    for fallthrough in (False, True):
        cpu = unicorn.Uc(unicorn.UC_ARCH_X86, mode)
        cpu.mem_map(0x1000, 0x4000)
        cpu.mem_write(0x1000, image)
        cpu.reg_write(sp, 0x4ff0)
        cpu.mem_write(0x4ff0, (0x4f00).to_bytes(width, "little"))
        # SDM vol. 3A §3.4.5. Selector 8 names a flat writable data segment.
        cpu.reg_write(x86.UC_X86_REG_GDTR, (0, 0x4000, 15, 0))
        cpu.mem_write(0x4008, bytes.fromhex("ffff00000093cf00"))
        cpu.reg_write(x86.UC_X86_REG_EAX, 8)
        cpu.reg_write(x86.UC_X86_REG_EDI, 0x4100)
        cpu.mem_write(0x4100, b"\x08\x00")
        cpu.reg_write(x86.UC_X86_REG_EBX, 0x4200)
        offset_size = 2 if encoding == "660fb203" else 4
        cpu.mem_write(0x4200, (0x5678).to_bytes(offset_size, "little") + b"\x08\x00")
        cpu.reg_write(x86.UC_X86_REG_ECX, 0x1234)
        cpu.reg_write(x86.UC_X86_REG_EFLAGS, 0x42 if fallthrough else 2)
        cpu.emu_start(0x1000, 0x4f00, count=24)
        assert cpu.reg_read(pc) == 0x4f00 and cpu.reg_read(sp) == 0x4ff0 + width
        enables = fallthrough and encoding in {"fb", "66fb", "48fb"}
        loads_ss = fallthrough and encoding in {"8ed0", "488e17", "0fb203", "660fb203"}
        assert bool(cpu.reg_read(x86.UC_X86_REG_EFLAGS) & 0x200) is enables
        assert cpu.reg_read(x86.UC_X86_REG_SS) == (8 if loads_ss else 0)
        for offset in range(0, 40, 8):
            assert cpu.mem_read(0x4100 + offset, 4) == bytes.fromhex("34120000")


@pytest.mark.parametrize("name,encoding,safe", [
    (name, encoding, safe) for name in ("x86", "x86_64") for encoding, safe in (
        ("fb", False), ("66fb", False), ("8ed0", False), ("8ed8", True),
        ("b8fb000000", True), ("b80fb20000", True), ("0fb403", True),
    )
] + [
    ("x86", "0fb203", False), ("x86", "660fb203", False),
    ("x86_64", "488e17", False), ("x86_64", "48fb", False), ("x86_64", "0fb203", True),
])
def test_x86_interrupt_and_stack_context(
    name: str, encoding: str, safe: bool, tmp_path: Path, call_outlining,
) -> None:
    """A call must never consume the shadow of STI or MOV SS (SDM vol. 3A §7.8)."""
    operation = bytes.fromhex(encoding)
    # JNZ can bypass the operation. Its protected successor starts a new block.
    prefix = bytes([0x75, len(operation)]) + operation
    body = bytes.fromhex("890f 894f08 894f10 894f18 894f20")
    code = prefix + body + b"\xc3"
    original = (code.ljust(0x100, b"\0") * 3).ljust(0x2100, b"\0")
    path = tmp_path / "interrupts.bin"
    path.write_bytes(original)
    binary = RawBinary(path, [Region(0x1000, 0, len(original), 5)])
    up = Uplifter(name, binary)
    for index in range(3):
        offset = index * 0x100
        fn = Function(f"f{index}", offset, 0x1000 + offset, len(code))
        up.uplift_function(fn, require_terminator=True)
    up.build_xrefs()
    _, _, block = fn.basic_blocks
    site = (block, block.instructions, 0, 5)
    assert up.isa.tail_context(fn) is safe
    assert up.isa.can_outline_region(fn, *site) is safe
    assert up.isa.contiguous_outline_limit(fn, block, 0, 5) == (5 if safe else 0)
    assert up.isa._check_outline_regions({}, [site]) == [safe]
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(0x3000), 256, "test")])
    rewritten = binary.image_bytes()
    for image in (original, rewritten):
        _check_x86_interrupt_paths(image, name, encoding)
    if not safe:
        assert not result.selected_matches and rewritten == original
        return
    match, = result.selected_matches
    assert not match.is_tail and binary.read(0x3000, len(body) + 1) == body + b"\xc3"
    for start in (0x1000, 0x1100, 0x1200):
        assert binary.read(start, len(prefix)) == prefix
        call = up.isa.decode_flows(binary, start + len(prefix))
        assert call.type is InstructionType.CALL
        assert call.flows_to == (Address.absolute(0x3000), Address.absolute(start + len(prefix) + 5))
        assert binary.read(start + len(prefix) + 5, 1) == b"\xc3"


@pytest.mark.parametrize(("prefix", "suffix", "safe"), [
    ("4889e2 48897c24f8", "488b42f8", False),  # RDX = RSP before the store.
    ("48897c24f8 488d5424f8", "488b02", False),  # RDX = RSP-8 after the store.
    ("4889e2 48897af8", "488b42f8", False),  # Both accesses use the alias.
    ("488d5424f8 48893a", "488b02", False),
    ("55 4889e5 4889ea 48897df8", "488b42f8 5d", False),  # Frame pointer.
    ("48897c24f8 488926", "488b16 488b42f8", False),  # Spill RSP into memory.
    ("4889f2 48897c24f8", "488b42f8", True),  # Unrelated register copy.
    ("55 4889e5 48897df8", "5d", True),  # Save the caller's frame pointer.
    ("f30f1efa 55 4889e5 48897df8", "5d", True),  # After ENDBR64.
    ("55 4889e5 55 5a 48897df8", "488b42f8 5d", False),  # Push this frame's RBP.
    ("55 4889e5 4883ec10 488d55e8 48893a", "488b02 c9", False),  # Below the frame.
    ("55 4889e5 4883ec10 488d55f8 48897de8", "488b42f0 c9", False),  # Negative offset from a local.
    ("55 4889e5 4883ec10 488d55f8 48897af0", "488b42f0 c9", False),  # Both through a local.
    ("55 4889e5 4883ec10 488d55f8 48893a 4883c410", "488b02 5d", False),  # Released local.
    ("55 4889e5 488d142df8ffffff 48893a", "488b02 5d", False),  # RBP as index.
    ("55 4889e5 31c0 48897c24f8", "488b4428f8 5d", False),  # [RAX+RBP-8].
    ("48c7c0f8ffffff 48897c24f8", "488b0404", False),  # [RSP+RAX].
    ("48897c24f8", "c4e26590448c10", False),  # A gather lane can read RSP-8.
    # SDM §§2.3.12, 2.6.2. VSIB index 4 names ZMM4. Lane -6 with
    # scale 4 and disp32=16 addresses RSP-8, the new call's return slot.
    ("48897c24f8", "62f27d49928ca410000000", False),
    ("48897c24f8", "62f27d49924ca410", False),  # disp8*N, lane -18
    ("55 4889e5 48897df8", "62f27d49928ca510000000 5d", False),
    ("48897c24f8", "62f27d49928ca310000000", True),  # RBX, no stack base
    # SDM §2.6.4. A zero opmask preserves every old byte. Only an
    # unconditional store covering the slot can justify a later load.
    ("48897c24f8", "62f1ff09118c24f8ffffff 488b4424f8", False),  # VMOVSD {k1}
    ("48897c24f8", "62f1ff08118c24f8ffffff 488b4424f8", True),   # VMOVSD
    ("48897c24f8", "62f17e097f8c24f0ffffff 488b4424f8", False),  # VMOVDQU32 {k1}
    ("48897c24f8", "62f17e087f8c24f0ffffff 488b4424f8", True),   # VMOVDQU32
    ("48897c24f8", "62f27d098a8c24f0ffffff 488b4424f8", False),  # VCOMPRESSPS {k1}
    ("48897c24f8", "c4e2692e4c24f0 488b4424f8", False),          # VMASKMOVPS
    ("48897c24f8", "c4e2698e4c24f0 488b4424f8", False),          # VPMASKMOVD
    # §2.6.5. The byte F8 encodes -64 or -128 here, leaving RSP-8 intact.
    ("48897c24f8", "62f1ff08114c24f8 488b4424f8", False),
    ("48897c24f8", "62f17e087f4c24f8 488b4424f8", False),
    # SDM EXTRACTPS m32, SLDT/SMSW m16. Even with a wide register
    # alternative the memory form overwrites only part of the slot.
    ("48897c24f8", "660f3a174c24f803 488b4424f8", False),
    ("48897c24f8", "480f004424f8 488b4424f8", False),
    ("48897c24f8", "480f016424f8 488b4424f8", False),
    ("48897c24f8", "48894424f8 488b4424f8", True),
    ("48897c24f8", "ff14d0", True),  # CALL [RAX+RDX*8] overwrites the slot.
    ("55 4889e5 4883ec10 48897df8", "488b45f8 c9", True),  # Direct allocated local.
])
@pytest.mark.parametrize("branch", ["", "eb00"], ids=["prefix", "predecessor"])
def test_red_zone_prefix_alias(prefix: str, suffix: str, safe: bool, branch: str) -> None:
    binary = _MemoryBinary()
    before = bytes.fromhex(prefix + branch)
    data = before + bytes.fromhex("48894708 48894710 48894718") + bytes.fromhex(suffix) + b"\xc3"
    binary.write(0x1000, data)
    fn = Function("slot", -1, 0x1000, len(data))
    up = Uplifter("x86_64", binary)
    up.uplift_function(fn, require_terminator=True)
    assert len(fn.basic_blocks) == (2 if branch else 1)
    block = fn.basic_blocks[-1]
    start = next(i for i, inst in enumerate(block.instructions) if inst.address == 0x1000 + len(before))
    assert up.isa.can_outline_region(fn, block, block.instructions, start, 3) is safe
    assert up.isa.contiguous_outline_limit(fn, block, start, start + 3) == (start + 3 if safe else start)
    assert up.isa._check_outline_regions({}, [(block, block.instructions, start, 3)]) == [safe]


@pytest.mark.parametrize("entry", ["55 5a 4889e5 e2f9", "f30f1efa 55 5a 4889e5 e2f5", "f30f1efa 55 5a 4889e5 e2f9"])
def test_red_zone_prefix_alias_on_prologue_back_edge(entry: str) -> None:
    # The second trip through PUSH RBP / POP RDX copies this frame's RSP.
    binary = _MemoryBinary()
    data = bytes.fromhex(entry + " 48897c24f8 48894708 48894710 48894718 488b42f8 c3")
    binary.write(0x1000, data)
    fn = Function("loop", -1, 0x1000, len(data))
    up = Uplifter("x86_64", binary)
    up.uplift_function(fn, require_terminator=True)
    block = fn.basic_blocks[-1]
    assert not up.isa.can_outline_region(fn, block, block.instructions, 1, 3)


@pytest.mark.parametrize(("prefix", "suffix", "safe"), [
    ("7404 4889e2 c3", "c3", True),  # The alias path returns separately.
    ("7405 4889e2 eb00", "488b42f8 c3", False),  # One predecessor has an alias.
    ("7407 4889e2 eb00 eb00", "488b42f8 c3", False),  # Through another block.
    ("7404 4889e2 c3 e8f7ffffff", "488b42f8 c3", False),  # Local call returns an alias.
    ("7404 4889e2 c3 488d05f5ffffff ffd0", "488b02 c3", False),  # Indirect local call.
    ("b801000000 e800000000 ffc8 7504 4889e2 c3", "488b02 c3", False),  # Call inside a block.
    ("", "eb00 488926 488b16 488b42f8 c3", False),  # Spill before slot dies.
    ("", "e800100000 eb00 488926 c3", True),  # Original call overwrites slot first.
])
def test_red_zone_alias_paths(prefix: str, suffix: str, safe: bool) -> None:
    binary = _MemoryBinary()
    before = bytes.fromhex(prefix + " 48897c24f8")
    data = before + bytes.fromhex("48894708 48894710 48894718 " + suffix)
    binary.write(0x1000, data)
    fn = Function("paths", -1, 0x1000, len(data))
    up = Uplifter("x86_64", binary)
    up.uplift_function(fn, require_terminator=True)
    block, start = next(
        (b, index) for b in fn.basic_blocks for index, inst in enumerate(b.instructions)
        if inst.address == 0x1000 + len(before)
    )
    site = block, block.instructions, start, 3
    assert up.isa.can_outline_region(fn, *site) is safe
    assert up.isa.contiguous_outline_limit(fn, block, start, start + 3) == (start + 3 if safe else start)
    assert up.isa._check_outline_regions({}, [site]) == [safe]


def test_red_zone_alias_requires_complete_entry_states() -> None:
    binary = _MemoryBinary()
    data = bytes.fromhex("7405 4889e2 eb00 48897c24f8 48894708 48894710 48894718 488b42f8 c3")
    binary.write(0x1000, data)
    fn = Function("missing_path", -1, 0x1000, len(data))
    up = Uplifter("x86_64", binary)
    up.uplift_function(fn, require_terminator=True)
    entry, alias, site = fn.basic_blocks
    # Simulate missing fallthrough metadata. The unvisited alias block can
    # still reach the site, so its absent entry state cannot prove safety.
    entry.instructions[-1].flows_to.remove(alias.start_location)
    assert not up.isa.can_outline_region(fn, site, site.instructions, 1, 3)


def test_red_zone_alias_cache_distinguishes_functions_at_same_address() -> None:
    binary = _MemoryBinary()
    up = Uplifter("x86_64", binary)
    for prefix, safe in [("4889f2", True), ("4889e2", False), ("4889f2", True)]:
        data = bytes.fromhex(prefix + " 48897af8 48894708 48894710 48894718 488b42f8 c3")
        fn = _decode_function(up.isa, binary, "same", 0x1000, data)
        block, = fn.basic_blocks
        assert up.isa.can_outline_region(fn, block, block.instructions, 2, 3) is safe


def test_red_zone_outliner_keeps_only_dead_slot_sites(red_zone_case) -> None:
    _, _, _, result = red_zone_case
    selected = _selected_function_names(result)

    assert selected == {
        "leaf_ok_a",
        "leaf_ok_b",
        "leaf_deep_a",
        "leaf_deep_b",
        "leaf_over_a",
        "leaf_over_b",
        "leaf_call_a",
        "leaf_call_b",
        "leaf_read_a",
        "leaf_read_b",
        "mixed_safe_a",
        "mixed_safe_b",
    }
    # A jump to a retained load and RET does not overwrite the live slot.
    for suffix in ("a", "b"):
        reader = "leaf_read_" + suffix
        tail, = [m for m in result.selected_matches
                 if any(b.containing_function.name == reader for b in m.blocks)]
        assert tail.is_tail and tail.common_length == 5
        assert {b.containing_function.name for b in tail.blocks} == {reader, "leaf_call_" + suffix}
    assert {"leaf_winread_a", "leaf_winread_b"}.isdisjoint(selected)
    assert {"leaf_alias_a", "leaf_alias_b"}.isdisjoint(selected)
    assert "mixed_unsafe" not in selected


def test_red_zone_outliner_drops_only_the_unsafe_mixed_site(
    red_zone_case,
) -> None:
    _, _, _, result = red_zone_case
    mixed = [
        match
        for match in result.selected_matches
        if any(
            block.containing_function.name.startswith("mixed_")
            for block in match.blocks
        )
    ]

    assert len(mixed) == 1
    assert mixed[0].block_count == 2
    assert {
        block.containing_function.name for block in mixed[0].blocks
    } == {"mixed_safe_a", "mixed_safe_b"}


def test_red_zone_outliner_leaves_unsafe_sites_unchanged(
    red_zone_case,
) -> None:
    binary, original, functions, _ = red_zone_case

    for name in (
        "leaf_read_a",
        "leaf_read_b",
        "leaf_winread_a",
        "leaf_winread_b",
        "leaf_alias_a",
        "leaf_alias_b",
        "mixed_unsafe",
    ):
        function = functions[name]
        start = function.start_address
        assert binary.read(start, function.length) == original[start:start + function.length]
        assert not any(
            instruction.type is InstructionType.OUTLINE_RESULT_CALL
            for block in function.basic_blocks
            for instruction in block.instructions
        )


@pytest.fixture(scope="module")
def sample_matches(uplifted_sample):
    """Return matches from the real sample without modifying it."""
    parsed, binary, uplifter = uplifted_sample
    uplifter.build_xrefs()
    function_remover.run_optimizer(binary, uplifter, uplifter.isa)
    result = outliner.extract_instruction_regions(
        binary, uplifter, uplifter.isa
    )
    assert result is not None
    return parsed, uplifter, result


def _instruction(
    *,
    modifies: tuple[StateSpace, ...] = (),
    depends_on: tuple[StateSpace, ...] = (),
    instruction_type: InstructionType = InstructionType.ARITHMETIC,
    flows_to: tuple[Address, ...] = (),
    address: int = 0x1000,
    length: int = 1,
) -> Instruction:
    return Instruction(
        original_data=b"\x90" * length,
        type=instruction_type,
        length=length,
        address=address,
        modifies=list(modifies),
        depends_on=list(depends_on),
        flows_to=list(flows_to),
    )


def test_generates_shared_block_and_calls(synthetic_case) -> None:
    isa, binary, functions, _, free_space, result = synthetic_case

    assert len(result.selected_matches) == 1
    match = result.selected_matches[0]
    assert match.block_count == 3
    assert {block.containing_function.name for block in match.blocks} == {
        "f0",
        "f1",
        "f2",
    }

    target = next(
        block
        for block in result.extracted_instructions
        if block.start_location.value == 0x3000
    )
    assert b"".join(
        instruction.original_data for instruction in target.instructions
    ) == bytes.fromhex("8b0703060fafc08902c3")

    for function in functions:
        instructions = function.basic_blocks[0].instructions
        assert [instruction.type for instruction in instructions] == [
            InstructionType.OUTLINE_RESULT_CALL,
            InstructionType.RET,
        ]
        call = instructions[0]
        assert call.address == function.start_address
        assert call.length == isa.call_instruction_length()
        assert call.flows_to[0] == Address.absolute(0x3000)
        assert call.flows_to[1] == Address.absolute(
            call.address + call.length
        )
        assert function.basic_blocks[0].used_for_outlining is True

    assert binary.data[0x1000:0x1006] == bytes.fromhex("e8fb1f0000c3")
    assert binary.data[0x1100:0x1106] == bytes.fromhex("e8fb1e0000c3")
    assert binary.data[0x1200:0x1206] == bytes.fromhex("e8fb1d0000c3")

    assert {
        (space.start.value, space.size) for space in free_space
    } == {
        (0x1006, 0x4),
        (0x1106, 0x4),
        (0x1206, 0x4),
        (0x300A, 0xF6),
    }
    assert result.free_space is free_space
    assert {
        (space.start.value, space.size)
        for space in result.modified_ranges
    } == {
        (0x1000, 0x6),
        (0x1100, 0x6),
        (0x1200, 0x6),
        (0x3000, 0xA),
    }


def test_default_outline_key_checks_relocation(monkeypatch) -> None:
    isa = create_isa("x86")
    item = isa._sleigher.parse(bytes.fromhex("b801000000"), 0x1000)
    assert item is not None and isa.is_call_outlinable(item)
    assert isa.outline_key(item) == item.original_data
    monkeypatch.setattr(isa, "can_encode", lambda instruction, address: address != 0)
    monkeypatch.setattr(isa, "relocate_instruction", lambda *args: pytest.fail("unchecked relocation"))
    assert isa.outline_key(item) is None


def test_rip_relative_match_key_preserves_operands(x86_64_isa) -> None:
    def key(pc: int, raw: str) -> bytes:
        item = x86_64_isa._sleigher.parse(bytes.fromhex(raw), pc)
        assert item is not None
        encoding = outliner._outlinable_encoding(x86_64_isa, item, None)
        assert encoding is not None
        return encoding

    # CMP byte [RIP + disp32], 1 has an immediate after its displacement.
    pc = 0x140000000
    cmp = key(pc, "803d 10000000 01")
    assert cmp == key(pc + 0x20, "803d f0ffffff 01")
    assert cmp != key(pc + 1, "803d 10000000 01")
    assert cmp != key(pc + (1 << 32), "803d 10000000 01")
    assert cmp != key(pc, "803d 10000000 02")
    assert cmp != key(pc, "8005 10000000 01")  # ADD
    # The decoder computes targets before 64-bit address wrapping.
    assert key(0, "803d e0ffffff 01") == key(1, "803d dfffffff 01")
    top = (1 << 64) - 16
    assert key(top, "803d 10000000 01") == key(top + 1, "803d 0f000000 01")


@pytest.mark.parametrize("extra", [0, 1], ids=["min-disp32", "out-of-range"])
def test_rip_relative_shared_body_reach(tmp_path, monkeypatch, extra: int) -> None:
    base = 0x140000000
    target = base + 0x40
    # The CALLs reach either placement. The first MOV is at the disp32 limit.
    shared = target + (1 << 31) - 7 + extra
    path = tmp_path / "image"
    path.write_bytes(bytes(0x300))
    binary = RawBinary(path, [Region(base, 0, 0x280, 5), Region(shared, 0x280, 15, 5)])
    up = Uplifter("x86_64", binary)
    sites = (base + 0x100, base + 0x200)
    for site in sites:
        code = (b"\x48\x8b\x05" + (target - site - 7).to_bytes(4, "little", signed=True)
                + b"\x48\x8b\x0d" + (target + 8 - site - 14).to_bytes(4, "little", signed=True) + b"\xc3")
        binary.write(site, code)
        up.uplift_function(Function(str(site), -1, site, len(code)))
    original = binary.image_bytes()
    space = [FreeSpace(Address.absolute(shared), 15)]
    checks = []
    can_encode = up.isa.can_encode

    def checked(item, address):
        checks.append(address)
        return can_encode(item, address)

    monkeypatch.setattr(up.isa, "can_encode", checked)
    result = outliner.run_optimizer(binary, up, up.isa, space)
    assert len(result.matches) == 1
    if extra:
        assert shared not in checks
        assert not result.selected_matches and not result.modified_ranges
        assert binary.image_bytes() == original
        assert space == [FreeSpace(Address.absolute(shared), 15)]
    else:
        assert shared in checks and shared + 7 in checks
        assert binary.read(shared, 15) == bytes.fromhex("488b05 00000080 488b0d 01000080 c3")
        for site in sites:
            assert up.isa.decode_flows(binary, site).flows_to == (Address.absolute(shared), Address.absolute(site + 5))
            assert binary.read(site + 5, 1) == b"\xc3"


@pytest.mark.parametrize("left,right", [(0, 0), (1, 1), (-1, 2), (2, -1)])
@pytest.mark.parametrize("tail", [False, True], ids=["call", "tail"])
@pytest.mark.parametrize("shared", [0x140000000, 0x100, 0xffffffffffffff00], ids=["ordinary", "low", "high"])
def test_x86_64_outline_interior_rel32_placement(tmp_path, left: int, right: int, tail: bool, shared: int) -> None:
    # Both transfers can reach just this address, at opposite signed rel32 limits.
    mask = (1 << 64) - 1
    sites = (shared - 0x80000004) & mask, (shared + 0x7ffffffb) & mask
    body = bytes.fromhex("83c01f 4883c410 5b 5d 5a 59 58 5e 5f" if tail else "488b07 488b4f08 488b5710 488b7718")
    path = tmp_path / "image"
    path.write_bytes(bytes(0x300))
    binary = RawBinary(path, [Region(pc, i * 0x100, 0x100, 5)
                              for i, pc in enumerate((sites[0], shared - 16, sites[1]))])
    up = Uplifter("x86_64", binary)
    for site, ending in zip(sites, ("31c0c3", "31c9c3")):
        code = body + bytes.fromhex("c3" if tail else ending)
        binary.write(site, code)
        up.uplift_function(Function(str(site), -1, site, len(code)))
    original = binary.image_bytes()
    size = len(body) + 1
    space = [FreeSpace(Address.absolute(shared - left), size + left + right)]
    result = outliner.run_optimizer(binary, up, up.isa, space)
    assert len(result.matches) == 1
    if left < 0 or right < 0:
        assert not result.selected_matches
        assert binary.image_bytes() == original
    else:
        assert len(result.selected_matches) == 1
        assert binary.read(shared, size) == body + b"\xc3"
        opcode = "e9" if tail else "e8"
        assert [binary.read(site, 5).hex() for site in sites] == [opcode + "ffffff7f", opcode + "00000080"]


@pytest.mark.parametrize("high_selector", [False, True])
def test_ia32_outline_preserves_vex_source_order(tmp_path, high_selector: bool) -> None:
    path = tmp_path / "image"
    path.write_bytes(bytes(0x600))
    binary = RawBinary(path, [Region(0x1000, 0, 0x600, 5)])
    up = Uplifter("x86", binary)
    add = bytes.fromhex("c4e12858cb" if high_selector else "c4e16858cb")
    for i in range(4):
        site = 0x1000 + i * 0x100
        source = bytes((0xc5, 0xf8, 0x28, 0xd4 + i))  # VMOVAPS XMM2, XMM[4+i]
        raw = bytes.fromhex("b811223344 b988776655") + source + add + bytes((0x89, 0x0f, 0x83, 0xc0, i + 1, 0xc3))
        binary.write(site, raw)
        up.uplift_function(Function(str(site), -1, site, len(raw)))
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(0x1500), 0x100)])
    assert result.selected_matches
    assert all(item.original_data != add for block in result.extracted_instructions for item in block.instructions)
    for site in range(0x1000, 0x1400, 0x100):
        assert binary.read(site + 9, len(add)) == add


@pytest.mark.usefixtures("call_outlining")
def test_extract_does_not_write_until_relink(x86_64_isa) -> None:
    binary, functions, uplifter, free_space = _make_synthetic(x86_64_isa)
    before = bytes(binary.data)

    result = outliner.extract_instruction_regions(
        binary, uplifter, x86_64_isa
    )

    assert result is not None
    assert result.matches
    assert result.selected_matches
    assert result.extracted_instructions
    assert result.basic_blocks_to_regenerate
    assert bytes(binary.data) == before
    assert {
        (space.start.value, space.size) for space in result.free_space
    } == {(0x1006, 4), (0x1106, 4), (0x1206, 4)}

    result = outliner.relink_in_instructions(
        binary, uplifter, x86_64_isa, result, free_space
    )

    assert result.selected_matches
    assert bytes(binary.data) != before
    assert {
        (space.start.value, space.size) for space in result.free_space
    } == {
        (0x1006, 4),
        (0x1106, 4),
        (0x1206, 4),
        (0x300A, 0xF6),
    }
    # ``relink_in_instructions`` returns the updated free space; the caller's
    # list is only replaced by ``run_optimizer``.
    assert free_space == [
        FreeSpace(Address.absolute(0x3000), 0x100, "test free space")
    ]


@pytest.mark.usefixtures("call_outlining")
def test_no_free_space_leaves_functions_unchanged(x86_64_isa) -> None:
    binary, functions, uplifter, free_space = _make_synthetic(
        x86_64_isa, with_free_space=False
    )

    result = outliner.run_optimizer(
        binary, uplifter, x86_64_isa, free_space
    )

    assert result is not None
    assert result.selected_matches == []
    assert free_space == []
    for function in functions:
        instructions = function.basic_blocks[0].instructions
        assert [instruction.type for instruction in instructions] == [
            InstructionType.ARITHMETIC,
            InstructionType.ARITHMETIC,
            InstructionType.ARITHMETIC,
            InstructionType.ARITHMETIC,
            InstructionType.RET,
        ]


@pytest.mark.parametrize("name", ["x86", "x86_64"])
@pytest.mark.parametrize("distance,second", [(123, False), (124, False), (127, False), (127, True)])
def test_short_branch_to_moving_label(name: str, distance: int, second: bool) -> None:
    """A rel8 and its target move back together, optionally across a second site."""
    import unicorn
    from unicorn import x86_const as x86

    binary = _MemoryBinary()
    up = Uplifter(name, binary)
    starts = (0x1000, 0x1100, 0x1200)
    # EAX = (EDI + ESI)**2. Skip the increment when zero.
    body = bytes.fromhex("89f8 01f0 0fafc0 85c0")
    # A second site shortens only the taken displacement. The return
    # label must still skip all the increments on the zero path.
    adds = bytes.fromhex("83c001 83c002 83c003") if second else bytes.fromhex("83c001")
    ending = b"\x90" * (distance - len(adds)) + b"\xc3"
    code = body + bytes((0x74, distance)) + adds + ending
    for start in starts:
        binary.write(start, code)
        up.uplift_function(Function(str(start), -1, start, len(code)), require_terminator=True)
    original = bytes(binary.data)
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(0x3000), 0x100)])
    # The three ADDs and one NOP form a ten-byte body plus a return.
    savings = sorted(match.estimated_savings for match in result.selected_matches)
    assert savings == ([2, 4] if second else [2])
    displacement = distance - 5 if second else distance
    shared = 0x300b if second else 0x3000
    for start in starts:
        assert binary.read(start + 5, 2) == bytes((0x74, displacement))
        flow = up.isa.decode_flows(binary, start + 5)
        assert flow.flows_to == (Address.absolute(start + 7 + displacement), Address.absolute(start + 7))
        assert up.isa.decode_flows(binary, start).flows_to == (Address.absolute(shared), Address.absolute(start + 5))
        if second:
            assert up.isa.decode_flows(binary, start + 7).flows_to == (
                Address.absolute(0x3000), Address.absolute(start + 12),
            )
        for data in (original, bytes(binary.data)):
            width = up.isa.pointer_size
            cpu = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64 if width == 8 else unicorn.UC_MODE_32)
            cpu.mem_map(0x1000, 0x3000)
            cpu.mem_write(0x1000, data[0x1000:])
            cpu.mem_write(0x2f00, (0x2f80).to_bytes(width, "little"))
            for value, expected in ((0, 0), (1, 7 if second else 2)):
                cpu.reg_write(x86.UC_X86_REG_ESP, 0x2f00)
                cpu.reg_write(x86.UC_X86_REG_EDI, value)
                cpu.emu_start(start, 0x2f80, count=160)
                assert cpu.reg_read(x86.UC_X86_REG_EIP) == 0x2f80
                assert cpu.reg_read(x86.UC_X86_REG_EAX) == expected


@pytest.mark.parametrize("name", ["x86", "x86_64"])
def test_short_branch_retry_scope(name: str) -> None:
    """Only a direct forward branch whose original label belongs to this function."""
    isa = create_isa(name)
    fn = Function("site", -1, 0x1000, 0x8a)
    image = _MemoryBinary()
    image.write(0x1009, b"\xeb\x7e")  # Last byte in the original extent.
    jump = isa.disassemble(image, 0x1009)
    assert outliner._can_defer_branch(isa, jump, fn)
    assert not outliner._can_defer_branch(create_isa("aarch64"), jump, fn)
    assert not outliner._can_defer_branch(isa, replace(jump, flows_to=[]), fn)
    unknown = Address(AddressKind.UNK_LOCAL, 0x1089)
    assert not outliner._can_defer_branch(isa, replace(jump, flows_to=[unknown]), fn)
    for data in ("eb7f", "ebfe", "e801000000"):  # External, self-loop and local CALL.
        image.write(0x1009, bytes.fromhex(data))
        assert not outliner._can_defer_branch(isa, isa.disassemble(image, 0x1009), fn)


@pytest.mark.parametrize("name", ["x86", "x86_64"])
@pytest.mark.parametrize("reason", ["encoding", "context", "width", "missing"])
def test_short_branch_requires_checked_move(monkeypatch, name: str, reason: str) -> None:
    binary = _MemoryBinary()
    up = Uplifter(name, binary)
    body = bytes.fromhex("89f8 01f0 0fafc0 85c0")
    code = body + b"\x74\x7f" + b"\x90" * 127 + b"\xc3"
    starts = (0x1000, 0x1100, 0x1200)
    for start in starts:
        binary.write(start, code)
        fn = Function(str(start), -1, start, len(code))
        up.uplift_function(fn, require_terminator=True)
        if reason == "context":
            fn.basic_blocks[0].instructions[-1].context_dependent = True
        if reason == "missing":
            # Simulate a layout that lost a label inside the extent.
            fn.basic_blocks[-1].instructions[0].address -= 1

    checks = set()
    can_encode = up.isa.can_encode
    relocate = up.isa.relocate_instruction

    def check_label(item, pc):
        if item.original_data == b"\x74\x7b" and pc == item.address - 4:
            checks.add((item.address, pc))
            if reason == "encoding":
                return False
        return can_encode(item, pc)

    def move(item, pc):
        if item.original_data == b"\x74\x7b" and pc == item.address - 4:
            assert (item.address, pc) in checks and reason != "encoding"
            if reason == "width":
                return replace(relocate(item, pc), length=6)
        return relocate(item, pc)

    monkeypatch.setattr(up.isa, "can_encode", check_label)
    monkeypatch.setattr(up.isa, "relocate_instruction", move)
    before = bytes(binary.data)
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(0x3000), 0x100)])
    assert bool(checks) == (reason in ("encoding", "width"))
    assert result.matches and not result.selected_matches
    assert not result.modified_ranges and bytes(binary.data) == before


@pytest.mark.parametrize("count", [2, 3])
def test_short_branch_retry_keeps_only_profitable_sites(count: int) -> None:
    binary = _MemoryBinary()
    up = Uplifter("x86_64", binary)
    body = bytes.fromhex("8b07 0306 0fafc0 85c0")
    starts = [0x1000 + 0x100 * i for i in range(count + 1)]
    for index, start in enumerate(starts):
        # Moving the first jump back four bytes would require rel8 = 128.
        code = body + (b"\xeb\x7c" if not index else b"\xeb\x7b")
        binary.write(start, code)
        up.uplift_function(Function(f"f{index}", -1, start, len(code)))
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(0x3000), 0x100)])
    assert binary.read(starts[0], 11) == body + b"\xeb\x7c"
    # A shared body costs ten bytes, and each successful site saves four.
    if count == 2:
        assert result.selected_matches == []
        for start in starts[1:]:
            assert binary.read(start, 11) == body + b"\xeb\x7b"
    else:
        match, = result.selected_matches
        assert [b.start_location.value for b in match.blocks] == starts[1:]
        assert match.estimated_savings == 2
        for start in starts[1:]:
            assert binary.read(start, 1) == b"\xe8"
            assert binary.read(start + 5, 2) == b"\xeb\x7f"


@pytest.mark.parametrize("count", [3, 4])
def test_short_branch_retry_charges_remaining_skips(count: int) -> None:
    binary = _MemoryBinary()
    up = Uplifter("x86_64", binary)
    body = bytes.fromhex("b801000000 b902000000")
    starts = [0x1000 + 0x100 * i for i in range(count + 1)]
    for index, start in enumerate(starts):
        # Shrinking the first site would require rel8 = 128. Every
        # remaining site needs a two-byte jump to preserve the call.
        code = body + (b"\xeb\x7b" if not index else bytes.fromhex("ffd7 c3"))
        binary.write(start, code)
        up.uplift_function(Function(f"f{index}", -1, start, len(code)))
    before = bytes(binary.data)
    space = [FreeSpace(Address.absolute(0x3000), 256)]
    result = outliner.run_optimizer(binary, up, up.isa, space)
    if count == 3:
        assert not result.selected_matches and bytes(binary.data) == before
    else:
        match, = result.selected_matches
        assert match.estimated_savings == sum(s.size for s in space) - 256 == 1
        assert binary.read(starts[0], 12) == body + b"\xeb\x7b"
        for start in starts[1:]:
            assert binary.read(start + 5, 2) == bytes.fromhex("eb03")
            assert binary.read(start + 10, 3) == bytes.fromhex("ffd7 c3")


def test_short_branch_out_of_range_drops_plan(caplog) -> None:
    # The shared window shrinks by four bytes.  The short jump at 0x1009
    # targets 0x1089, so its displacement grows from 0x7e to 0x82 and no
    # longer fits a rel8.  The plan must be dropped and the function left
    # untouched.
    code = bytes.fromhex("8b07" "0306" "0fafc0" "85c0" "eb7e")
    binary = _MemoryBinary()
    starts = (0x1000, 0x1100, 0x1200)
    for start in starts:
        binary.write(start, code)

    uplifter = Uplifter("x86_64", binary)
    for index, start in enumerate(starts):
        uplifter.uplift_function(
            Function(
                name=f"f{index}",
                file_offset=-1,
                start_address=start,
                length=len(code),
            )
        )

    before = {
        start: bytes(binary.data[start : start + len(code)])
        for start in starts
    }
    free_space = [
        FreeSpace(Address.absolute(0x3000), 0x100, "test free space")
    ]

    caplog.set_level(logging.DEBUG, logger="optimizers.outliner")
    result = outliner.run_optimizer(
        binary, uplifter, uplifter.isa, free_space
    )

    assert result is not None
    assert result.matches
    assert result.selected_matches == []
    assert result.extracted_instructions == []
    assert result.modified_ranges == []
    assert free_space == [
        FreeSpace(Address.absolute(0x3000), 0x100, "test free space")
    ]
    assert "cannot relocate" in caplog.text
    for start in starts:
        assert bytes(binary.data[start : start + len(code)]) == before[start]


def test_sample_red_zone_candidates_only_use_tail_branches(sample_matches) -> None:
    _, uplifter, result = sample_matches
    isa = uplifter.isa

    # A call would overwrite a live slot. The short jumps leave it intact.
    plans = [plan for plan in result.plans
             if any(isa.uses_red_zone(b.containing_function) for b in plan.match.blocks)]
    assert len(plans) == 3
    for plan in plans:
        assert plan.match.is_tail and plan.match.estimated_savings == 3
        replacement, = plan.replacements
        assert isa.is_tail_jump(replacement.call)


def test_sample_eligible_functions_include_red_zone(sample_matches) -> None:
    _, uplifter, _ = sample_matches
    isa = uplifter.isa
    names = {
        function.name
        for function in outliner._eligible_functions(uplifter, isa)
    }

    assert "main" in names
    assert "gcd" in names
    assert "mix_a" in names
    assert "mix_b" in names
    assert "mix_c" in names
    assert "add" in names
    assert "is_even" in names


def test_sample_outliner_selects_the_shared_mix_expression(
    sample_matches,
) -> None:
    _, _, result = sample_matches

    match, = [m for m in result.selected_matches if not m.is_tail]
    assert {block.containing_function.name for block in match.blocks} == {
        "mix_a",
        "mix_b",
        "mix_c",
    }
    assert match.common_length == 0xD
    # Each five-byte outline call and two-byte jump leave a six-byte
    # gap before MOV ESI,imm32 and the original call.
    assert match.estimated_savings == 4
    calls = [i for block in match.blocks for i in block.instructions if i.type is InstructionType.CALL]
    assert len(calls) == 3
    assert {(s.start.value, s.size) for s in result.free_space if s.size == 6} == {
        (call.address - 11, 6) for call in calls
    }


def test_find_basic_block_matches_is_limited_per_block(
    sample_matches,
) -> None:
    _, uplifter, _ = sample_matches
    isa = uplifter.isa
    functions = outliner._eligible_functions(uplifter, isa)
    index = outliner._build_instruction_index(functions, isa)

    for function in functions:
        for block in function.basic_blocks:
            matches = outliner.find_basic_block_matches(block, index, isa)
            assert len(matches) <= outliner._MAX_MATCHES_PER_BLOCK


def test_matching_keeps_full_intersections_and_skips_impossible_orders(
    x86_64_isa, monkeypatch,
) -> None:
    binary = _MemoryBinary()
    first, second, third = map(bytes.fromhex, ("b801000000", "b902000000", "ba03000000"))
    sequences = [
        first + second + third,
        first + third + second,
        first + third + second,
        first + third,
        first,
    ]
    functions = [
        _decode_function(
            x86_64_isa, binary, f"f{offset}", 0x1000 + 0x100 * offset, code + b"\xc3",
        )
        for offset, code in enumerate(sequences)
    ]
    blocks = [function.basic_blocks[0] for function in functions]
    index = outliner._build_instruction_index(functions, x86_64_isa)

    matches = outliner.find_basic_block_matches(blocks[0], index, x86_64_isa)
    assert len(matches) == 1
    match = matches[0]
    assert list(match.blocks) == blocks[:3]
    assert match.encodings == {first, second, third}
    assert match.estimated_savings == 14
    other_match, = outliner.find_basic_block_matches(blocks[1], index, x86_64_isa)
    assert other_match.blocks == match.blocks
    assert [item.original_data for item in other_match.common_instructions] == [first, third, second]

    attempted = []
    method = "convert_basic_block_to_given_instruction_order_and_minimize_instruction_distance"
    convert = getattr(outliner, method)

    def count_attempt(block, *args):
        attempted.append(block)
        return convert(block, *args)

    monkeypatch.setattr(outliner, method, count_attempt)
    plan = outliner.try_generate_replacement_bytes(match, x86_64_isa)
    assert plan is not None
    assert attempted == blocks[1:3]
    assert list(plan.match.blocks) == blocks[1:3]
    assert plan.match.estimated_savings == 4
    assert [item.original_data for item in plan.extracted_instructions] == [first, third, second]


@pytest.mark.usefixtures("call_outlining")
def test_subset_keeps_original_call_and_chooses_more_profitable_side(x86_64_isa):
    binary = _MemoryBinary()
    prefix = bytes.fromhex("b801000000 b902000000")
    call = bytes.fromhex("ffd7")  # call rdi
    body = bytes.fromhex("ba03000000 bb04000000 be05000000")
    code = prefix + call + body + b"\xc3"
    starts = [0x1000, 0x1100, 0x1200]
    functions = [_decode_function(x86_64_isa, binary, str(start), start, code) for start in starts]
    index = outliner._build_instruction_index(functions, x86_64_isa)
    match, = outliner.find_basic_block_matches(index.blocks[0], index, x86_64_isa)
    assert match.common_length == len(prefix + body)
    for indexed in (None, index):
        plan = outliner.try_generate_replacement_bytes(match, x86_64_isa, index=indexed)
        assert plan is not None
        assert plan.match.common_length == len(body) and plan.match.estimated_savings == 14
        assert b"".join(i.original_data for i in plan.match.common_instructions) == body
        assert plan.match.encodings == {body[i:i + 5] for i in range(0, len(body), 5)}

    up = SimpleNamespace(function_map={Address.absolute(f.start_address): f for f in functions})
    space = [FreeSpace(Address.absolute(0x3000), 100)]
    result = outliner.run_optimizer(binary, up, x86_64_isa, space)
    selected, = result.selected_matches
    shared, = result.extracted_instructions
    assert selected.common_length == len(body)
    assert binary.read(shared.start_location.value, 16) == body + b"\xc3"
    assert sum(slot.size for slot in space) == 114
    for start in starts:
        site = start + len(prefix + call)
        assert binary.read(start, site - start) == prefix + call
        assert x86_64_isa.decode_flows(binary, site).flows_to == (shared.start_location, Address.absolute(site + 5))
        assert binary.read(site + 5, 1) == b"\xc3"


def test_subset_rechecks_safety_and_profitability(x86_64_isa, monkeypatch):
    binary = _MemoryBinary()
    code = bytes.fromhex("b801000000 b902000000 ba03000000 bb04000000 c3")
    functions = [_decode_function(x86_64_isa, binary, str(i), 0x1000 + i * 64, code) for i in range(3)]
    index = outliner._build_instruction_index(functions, x86_64_isa)
    match, = outliner.find_basic_block_matches(index.blocks[0], index, x86_64_isa)
    unsafe = set()

    def safe(function, block, instructions, start, length):
        return id(block) not in unsafe and start == 1 and length == 2

    monkeypatch.setattr(x86_64_isa, "can_outline_region", safe)
    monkeypatch.setattr(x86_64_isa, "outline_region_checker", lambda: None)
    plan, = outliner._select_plans([match], x86_64_isa, index)
    assert plan.match.estimated_savings == 4
    assert all(r.window_start == 1 and len(r.removed_addresses) == 2 for r in plan.replacements)
    unsafe.add(id(index.blocks[-1]))
    # Two 10-byte sites cannot pay for two calls, the body and the return.
    assert not outliner._select_plans([match], x86_64_isa, index)


def test_subset_requires_same_order_and_physical_adjacency(x86_64_isa):
    binary = _MemoryBinary()
    a, b, c, d = (bytes([0xb8 + i]) + bytes(4) for i in range(4))
    functions = [
        _decode_function(x86_64_isa, binary, str(i), 0x1000 + i * 64, code + b"\xc3")
        for i, code in enumerate((a + b + c + d, d + a + b + c, d + c + b + a))
    ]
    index = outliner._build_instruction_index(functions, x86_64_isa)
    match, = outliner.find_basic_block_matches(index.blocks[0], index, x86_64_isa)
    plan, = outliner._select_plans([match], x86_64_isa, index)
    assert plan.match.blocks == tuple(index.blocks[:2])
    assert plan.match.estimated_savings == 4
    assert [i.original_data for i in plan.extracted_instructions] == [a, b, c]


@pytest.mark.parametrize("size,jump", [
    (11, None),  # Three sites only break even with a two-byte jump.
    (12, "eb05"),
    (134, "eb7f"),
    (135, "e97d000000"),
])
@pytest.mark.parametrize("arch", ["x86", "x86_64"])
def test_x86_outline_before_indirect_call_accounts_for_jump(arch, size, jump):
    binary = _MemoryBinary()
    up = Uplifter(arch, binary)
    body = b"".join(b"\xb8" + n.to_bytes(4, "little") for n in range(size // 5))
    body += {0: b"", 1: b"\x99", 2: b"\x89\xf9", 4: b"\x89\xf9\x89\xf3"}[size % 5]
    code = body + bytes.fromhex("ffd2 c3")
    for start in (0x1000, 0x1100, 0x1200):
        binary.write(start, code)
        up.uplift_function(Function(str(start), -1, start, len(code)))
    before = bytes(binary.data)
    space = [FreeSpace(Address.absolute(0x3000), 256)]
    result = outliner.run_optimizer(binary, up, up.isa, space)
    if jump is None:
        assert not result.selected_matches and bytes(binary.data) == before
        return
    match, = result.selected_matches
    gap_size = size - 5 - len(bytes.fromhex(jump))
    assert match.estimated_savings == sum(s.size for s in space) - 256 == gap_size * 3 - size - 1
    assert binary.read(0x3000, size + 1) == body + b"\xc3"
    for function in up.function_map.values():
        start = function.start_address
        prefix, suffix = function.basic_blocks
        call, skip = prefix.instructions
        assert suffix.containing_function is function
        assert call.flows_to == [Address.absolute(0x3000), Address.absolute(start + 5)]
        assert skip.original_data == bytes.fromhex(jump)
        assert skip.flows_from == [Address.absolute(start)]
        assert skip.flows_to == [suffix.start_location] == [Address.absolute(start + size)]
        assert suffix.instructions[0].flows_from == [Address.absolute(start + 5)]
        assert binary.read(start + size, 3) == code[-3:]
        assert (start + size - gap_size, gap_size) in {(s.start.value, s.size) for s in space}
        assert all(s.start.value + s.size <= start + size - gap_size or s.start.value >= start + size
                   for s in result.modified_ranges)


@pytest.mark.parametrize("isa", ["x86", "x86_64"])
@pytest.mark.parametrize("read_slot", [False, True])
def test_x86_skip_to_existing_block_checks_stack_and_preserves_branch(isa, read_slot):
    binary = _MemoryBinary()
    up = Uplifter(isa, binary)
    body = bytes.fromhex("b801000000 b902000000 bb03000000")
    # JZ and the fallthrough path both reach the same block containing CALL EDX or RDX.
    load = bytes.fromhex("8b4424fc" if isa == "x86" else "8b4424f8")
    suffix = (load if read_slot else b"") + bytes.fromhex("ffd2 c3")
    code = b"\x74\x0f" + body + suffix
    for start in (0x1000, 0x1100, 0x1200):
        binary.write(start, code)
        up.uplift_function(Function(str(start), -1, start, len(code)))
    before = bytes(binary.data)
    result = outliner.run_optimizer(binary, up, up.isa, [FreeSpace(Address.absolute(0x3000), 100)])
    if read_slot:
        assert not result.selected_matches and bytes(binary.data) == before
        return
    assert len(result.selected_matches) == 1
    for fn in up.function_map.values():
        start = fn.start_address
        branch, outlined, target = fn.basic_blocks
        assert binary.read(start, 2) == code[:2]
        assert binary.read(start + 17, len(suffix)) == suffix
        assert branch.instructions[0].flows_to == [target.start_location, outlined.start_location]
        assert outlined.instructions[-1].flows_to == [target.start_location]
        assert target.instructions[0].flows_from == [Address.absolute(start), Address.absolute(start + 7)]


@pytest.mark.parametrize("reject_jump", [False, True])
@pytest.mark.usefixtures("call_outlining")
def test_x86_subset_before_call_and_independent_tail(monkeypatch, reject_jump):
    binary = _MemoryBinary()
    up = Uplifter("x86", binary)
    # If the skip cannot be encoded the second block can still shrink.
    can_encode = up.isa.can_encode
    checked = set()

    def check_jump(instruction, address):
        if instruction.original_data == b"\xeb\x08":
            checked.add(address)
            if reject_jump:
                return False
        return can_encode(instruction, address)

    monkeypatch.setattr(up.isa, "can_encode", check_jump)
    prefix = bytes.fromhex("89f8 83ec20 b801000000 b902000000 bb03000000 ffd2 83c420 eb00")
    body = bytes.fromhex("be04000000 bf05000000")
    starts = (0x1000, 0x1100, 0x1200)
    for start in starts:
        code = prefix + body + b"\xc3"
        binary.write(start, code)
        up.uplift_function(Function(str(start), -1, start, len(code)))
    space = [FreeSpace(Address.absolute(0x3000), 64)]
    result = outliner.run_optimizer(binary, up, up.isa, space)
    assert starts[0] + 10 in checked
    assert len(result.selected_matches) == (1 if reject_jump else 2)
    shared = result.extracted_instructions[0]
    assert binary.read(shared.start_location.value, 11) == body + b"\xc3"
    for start in starts:
        if reject_jump:
            assert binary.read(start, len(prefix)) == prefix
        else:
            assert binary.read(start + 10, 2) == b"\xeb\x08"
            assert binary.read(start + 20, len(prefix) - 20) == prefix[20:]
        assert up.isa.decode_flows(binary, start + len(prefix)).flows_to[0] == shared.start_location


def test_match_cutoff_considers_ties_before_ranking_by_source_address(x86_64_isa, monkeypatch):
    binary = _MemoryBinary()
    first, second, third = map(bytes.fromhex, ("b801000000", "b902000000", "ba03000000"))
    sequences = (
        (0x2000, first + second + third),
        (0x3000, first + second),
        (0x3100, first + second),
        (0x1000, second + third),
        (0x1100, second + third),
    )
    functions = [
        _decode_function(x86_64_isa, binary, f"f{i}", address, code + b"\xc3")
        for i, (address, code) in enumerate(sequences)
    ]
    index = outliner._build_instruction_index(functions, x86_64_isa)
    anchor = functions[0].basic_blocks[0]
    best, other = outliner.find_basic_block_matches(anchor, index, x86_64_isa)
    assert best.estimated_savings == other.estimated_savings
    assert best.encodings == {second, third}

    monkeypatch.setattr(outliner, "_MAX_MATCHES_PER_BLOCK", 1)
    assert outliner.find_basic_block_matches(anchor, index, x86_64_isa) == [best]


def test_losing_deferred_match_builds_no_replacements(x86_64_isa, monkeypatch):
    binary = _MemoryBinary()
    body = bytes.fromhex("b801000000 b902000000 ba03000000 bb04000000 c3")
    functions = [
        _decode_function(x86_64_isa, binary, f"f{i}", 0x1000 + 0x100 * i, body)
        for i in range(4)
    ]
    index = outliner._build_instruction_index(functions, x86_64_isa)
    first, overlap, unsafe, last = index.blocks
    match, = outliner.find_basic_block_matches(first, index, x86_64_isa)
    deferred = replace(match, blocks=(first, overlap, unsafe))
    full = replace(match, blocks=(overlap, last))

    def can_outline(function, block, instructions, window_start, window_length):
        return block is not unsafe

    built = []
    make_replacement = outliner._make_replacement

    def record(block, *args):
        built.append(block)
        return make_replacement(block, *args)

    monkeypatch.setattr(x86_64_isa, "can_outline_region", can_outline)
    monkeypatch.setattr(x86_64_isa, "outline_region_checker", lambda: None)
    monkeypatch.setattr(outliner, "_make_replacement", record)
    plans = outliner._select_plans([deferred, full], x86_64_isa, index)
    assert [plan.match.blocks for plan in plans] == [(overlap, last)]
    assert built == [overlap, last]


def test_outline_uses_first_safe_template_across_interleaved_orders(x86_64_isa, monkeypatch):
    binary = _MemoryBinary()
    first, second, third = map(bytes.fromhex, ("b801000000", "b902000000", "ba03000000"))
    sequences = (first + second + third, third + first + second)
    functions = [
        _decode_function(x86_64_isa, binary, f"f{i}", 0x1000 + 0x100 * i, sequences[order] + b"\xc3")
        for i, order in enumerate((0, 1, 1, 0, 0))
    ]
    index = outliner._build_instruction_index(functions, x86_64_isa)
    match, = outliner.find_basic_block_matches(index.blocks[0], index, x86_64_isa)

    def can_outline(function, block, instructions, window_start, window_length):
        return block is not index.blocks[0]

    monkeypatch.setattr(x86_64_isa, "can_outline_region", can_outline)
    plan = outliner.try_generate_replacement_bytes(match, x86_64_isa, index=index)
    assert plan is not None
    assert plan.match.blocks == tuple(index.blocks[1:3])
    assert [instruction.original_data for instruction in plan.extracted_instructions] == [third, first, second]


def test_layout_retry_reuses_functions_unaffected_by_a_rejected_plan(x86_64_isa, monkeypatch):
    binary = _MemoryBinary()
    code = bytes.fromhex("8b0703060fafc08902c3")
    functions = [
        _decode_function(x86_64_isa, binary, f"f{i}", 0x1000 + 0x100 * i, code)
        for i in range(6)
    ]
    blocks = [function.basic_blocks[0] for function in functions]
    index = outliner._build_instruction_index(functions, x86_64_isa)
    match, = outliner.find_basic_block_matches(blocks[0], index, x86_64_isa)
    first = outliner.try_generate_replacement_bytes(
        replace(match, blocks=tuple(blocks[:3])), x86_64_isa,
    )
    second = outliner.try_generate_replacement_bytes(
        replace(match, blocks=tuple(blocks[3:])), x86_64_isa,
    )
    assert first is not None and second is not None

    layout = outliner._layout_function
    attempted = []

    def reject_last(function, replacements, isa):
        attempted.append(function)
        if function is functions[-1]:
            return None
        return layout(function, replacements, isa)

    monkeypatch.setattr(outliner, "_layout_function", reject_last)
    selected, layouts = outliner._layout_selected([first, second], x86_64_isa)
    assert selected == [first]
    assert layouts is not None
    assert [layout.function for layout in layouts.values()] == functions[:3]
    assert attempted == functions


def test_placement_checks_riscv_call_reach_before_relocating_body(monkeypatch):
    isa = create_isa("riscv64")
    binary = _MemoryBinary(0x202010)
    function = _decode_function(
        isa, binary, "source", 0x202000, bytes.fromhex("1305150067800000"),
    )
    block, = function.basic_blocks
    call = isa.make_call_instruction()
    call.address = block.start_location.value
    layout = outliner._BlockLayout(block, [call], call.address)
    match = outliner.BasicBlockMatch((block,), (), frozenset(), 4, 0)
    shared = BasicBlock(start_location=Address.absolute(0))
    plan = outliner._ReplacementPlan(match, [], shared, block.instructions[:1])
    relocated = []
    attempted = []
    relocate = outliner._relocate
    set_target = isa.set_instruction_target

    def record(isa, instruction, address):
        relocated.append(address)
        return relocate(isa, instruction, address)

    monkeypatch.setattr(outliner, "_relocate", record)

    def record_target(instruction, destination):
        attempted.append(destination.value)
        return set_target(instruction, destination)

    monkeypatch.setattr(isa, "set_instruction_target", record_target)
    last_reachable = call.address + (1 << 20) - 2
    for destination in (last_reachable + 2, last_reachable):
        placement = outliner._try_place(
            plan, [(layout, 0, call)], [FreeSpace(Address.absolute(destination), 8)], isa,
        )
        if destination > last_reachable:
            assert placement is None
            assert relocated == []
            assert attempted == []
        else:
            assert placement is not None
            assert placement.patches[0][2].flows_to[0] == Address.absolute(destination)
            assert relocated == [destination]
            assert attempted == [destination]


def test_unsupported_isa_returns_none() -> None:
    class UnsupportedISA:
        supports_outlining = False
        name = "unsupported"

    uplifter = SimpleNamespace(function_map={})

    assert (
        outliner.extract_instruction_regions(
            None, uplifter, UnsupportedISA()
        )
        is None
    )


def test_format_match_lists_shared_instructions_and_blocks(
    sample_matches,
) -> None:
    _, _, result = sample_matches
    match = result.matches[0]

    lines = outliner.format_match(match)
    text = "\n".join(lines)

    assert "shared instructions:" in text
    assert "source blocks:" in text
    for instruction in match.common_instructions:
        assert instruction.original_data.hex() in text
    for block in match.blocks:
        assert f"{block.start_location.value:#x}" in text


def test_can_swap_instruction_rejects_dependencies() -> None:
    first = _instruction(modifies=(RAX,), depends_on=(RAX,))
    reader = _instruction(depends_on=(RAX,))
    writer = _instruction(modifies=(RAX,))
    independent = _instruction(modifies=(R10,), depends_on=(R10,))

    assert outliner.can_swap_instruction([first], reader) is False
    assert outliner.can_swap_instruction([first], writer) is False
    assert outliner.can_swap_instruction([independent], reader) is True


def test_can_swap_instruction_distinguishes_memory_spaces() -> None:
    reader = _instruction(depends_on=(StateSpace(StateSpaceKind.MEMORY, "ram", 4),))
    group = [_instruction(modifies=(R10,)), reader]
    unknown_width = _instruction(modifies=(StateSpace(StateSpaceKind.MEMORY, "ram", 0),))
    csr = _instruction(modifies=(StateSpace(StateSpaceKind.MEMORY, "csreg", 1),))

    assert not outliner.can_swap_instruction(group, unknown_width)
    assert outliner.can_swap_instruction(group, csr)


def test_can_swap_instruction_rejects_control_transfer() -> None:
    independent = _instruction(modifies=(R10,))
    branch = _instruction(
        instruction_type=InstructionType.BRANCH,
        flows_to=(Address.absolute(0x2000),),
    )
    call = _instruction(instruction_type=InstructionType.CALL)

    assert outliner.can_swap_instruction([independent], branch) is False
    assert outliner.can_swap_instruction([branch], independent) is False
    assert outliner.can_swap_instruction([independent], call) is True


def test_convert_reorders_instructions_and_returns_window() -> None:
    before = _instruction(modifies=(R10,))
    first = _instruction(modifies=(R10,))
    middle = _instruction(modifies=(R11,))
    second = _instruction(modifies=(R12,))
    block = BasicBlock(
        start_location=Address.absolute(0x1000),
        instructions=[before, first, middle, second],
    )

    converted = (
        outliner.convert_basic_block_to_given_instruction_order_and_minimize_instruction_distance(
            block, [first, second], [first, second]
        )
    )

    assert converted is not None
    reordered, start = converted
    assert start == 1
    assert reordered.instructions == [before, first, second, middle]
    assert block.instructions == [before, first, middle, second]


def test_convert_fails_when_dependencies_block_reordering() -> None:
    first = _instruction(modifies=(RAX,))
    blocker = _instruction(modifies=(RAX,), depends_on=(RAX,))
    second = _instruction(modifies=(RAX,))
    block = BasicBlock(
        start_location=Address.absolute(0x1000),
        instructions=[first, blocker, second],
    )

    assert (
        outliner.convert_basic_block_to_given_instruction_order_and_minimize_instruction_distance(
            block, [first, second], [first, second]
        )
        is None
    )


def test_convert_checks_gaps_against_every_later_selected_instruction() -> None:
    first = _instruction(modifies=(R10,))
    gap = _instruction(modifies=(R11,))
    second = _instruction(modifies=(R12,))
    third = _instruction(depends_on=(R11,))
    block = BasicBlock(
        start_location=Address.absolute(0x1000),
        instructions=[first, gap, second, third],
    )
    convert = outliner.convert_basic_block_to_given_instruction_order_and_minimize_instruction_distance
    assert convert(block, [first, second], [first, second]) is not None
    assert convert(block, [first, second, third], [first, second, third]) is None
    assert convert(block, [first, second], [second, first]) is None


def test_find_indices_uses_instruction_identity() -> None:
    first = _instruction()
    second = _instruction()
    third = _instruction()
    block = BasicBlock(
        start_location=Address.absolute(0x1000),
        instructions=[first, second, third],
    )

    assert outliner.find_indices(block, [first, third]) == [0, 2]


def test_function_can_shrink_requires_a_non_fallthrough_terminator() -> None:
    ret = _instruction(
        instruction_type=InstructionType.RET,
        address=0x1000,
    )
    jump = _instruction(
        instruction_type=InstructionType.BRANCH,
        flows_to=(Address.absolute(0x2000),),
        address=0x1000,
        length=2,
    )
    conditional = _instruction(
        instruction_type=InstructionType.BRANCH,
        flows_to=(
            Address.absolute(0x2000),
            Address.absolute(0x1002),
        ),
        address=0x1000,
        length=2,
    )
    call = _instruction(
        instruction_type=InstructionType.CALL,
        address=0x1000,
    )

    def function_with(last: Instruction) -> Function:
        function = Function(
            name="f",
            file_offset=-1,
            start_address=0x1000,
            length=0x10,
        )
        function.basic_blocks = [
            BasicBlock(
                start_location=Address.absolute(0x1000),
                containing_function=function,
                instructions=[last],
            )
        ]
        return function

    assert outliner._function_can_shrink(function_with(ret)) is True
    assert outliner._function_can_shrink(function_with(jump)) is True
    assert outliner._function_can_shrink(function_with(conditional)) is False
    assert outliner._function_can_shrink(function_with(call)) is False


def test_uses_red_zone_tracks_rbp_relative_locals(x86_64_isa) -> None:
    binary = _MemoryBinary()

    no_frame = _decode_function(
        x86_64_isa,
        binary,
        "no_frame",
        0x1000,
        bytes.fromhex("55" "4889e5" "897dfc" "c3"),
    )
    frame = _decode_function(
        x86_64_isa,
        binary,
        "frame",
        0x1100,
        bytes.fromhex("55" "4889e5" "4883ec10" "897dfc" "c3"),
    )
    too_deep = _decode_function(
        x86_64_isa,
        binary,
        "too_deep",
        0x1200,
        bytes.fromhex("55" "4889e5" "4883ec10" "8b45e8" "c3"),
    )
    negative_rsp = _decode_function(
        x86_64_isa,
        binary,
        "negative_rsp",
        0x1300,
        bytes.fromhex("55" "4889e5" "4883ec10" "8b4424f8" "c3"),
    )
    positive_rsp = _decode_function(
        x86_64_isa,
        binary,
        "positive_rsp",
        0x1400,
        bytes.fromhex("55" "4889e5" "4883ec10" "8b442408" "c3"),
    )
    lea_rsp = _decode_function(
        x86_64_isa,
        binary,
        "lea_rsp",
        0x1500,
        bytes.fromhex("55" "4889e5" "488d4424f8" "c3"),
    )

    assert x86_64_isa.uses_red_zone(no_frame) is True
    assert x86_64_isa.uses_red_zone(frame) is False
    assert x86_64_isa.uses_red_zone(too_deep) is True
    assert x86_64_isa.uses_red_zone(negative_rsp) is True
    assert x86_64_isa.uses_red_zone(positive_rsp) is False
    assert x86_64_isa.uses_red_zone(lea_rsp) is False
