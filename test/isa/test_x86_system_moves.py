"""Intel SDM 325383-064US vol. 2B pp. 4-40–44, MOV to/from CRn and DRn."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import pytest

from ir import Address, InstructionType
from isa import create_isa
from isa.isa import DecodedFlow
from test.isa.intel_encodings import TARGETS
from test.isa.intel_manual import expectation
from test.isa.intel_operands import typed
from test.isa.manual_cases import BASE, MOVE, Image, check_encoding


# The default operand width applies even with 66H, 67H and REX.W.
# REX.B extends r/m, REX.R extends reg and REX.X has no index to extend.
PREFIXES = {
    32: (("", 0, 0), ("6667", 0, 0)),
    64: (("", 0, 0), ("6667", 0, 0), ("4b", 0, 8), ("6644", 8, 0), ("674d", 8, 8)),
}


def system_moves(
    bits: int, opcode: int, prefix: str, system_base: int, gpr_base: int,
) -> Iterator[tuple[bytes, str, str, bool]]:
    """The Mod field is ignored, including where r/m usually needs a SIB or displacement."""
    gprs = [("E" if bits == 32 else "R") + r for r in ("AX", "CX", "DX", "BX", "SP", "BP", "SI", "DI")]
    if gpr_base:
        gprs = [f"R{n}" for n in range(8, 16)]
    debug = opcode in (0x21, 0x23)
    for reg in range(8):
        number = system_base + reg
        special = ("DR" if debug else "CR") + str(number)
        valid = number < 8 if debug else number in (0, 2, 3, 4, 8)
        for mod in range(4):
            for rm, gpr in enumerate(gprs):
                data = bytes.fromhex(prefix) + bytes((0x0f, opcode, mod << 6 | reg << 3 | rm))
                yield data, special, gpr, valid


@pytest.mark.parametrize("bits,prefix,system_base,gpr_base", [
    (bits, *options) for bits, choices in PREFIXES.items() for options in choices
])
@pytest.mark.parametrize("opcode", range(0x20, 0x24))
def test_mov_system_selectors(bits: int, opcode: int, prefix: str, system_base: int, gpr_base: int) -> None:
    isa = create_isa(TARGETS[bits])
    for data, register, gpr, valid in system_moves(bits, opcode, prefix, system_base, gpr_base):
        image = Image(data + b"\x90" * 8, BASE)
        if not valid:
            for decode in (isa.disassemble, isa.decode_flows):
                with pytest.raises(ValueError):
                    decode(image, BASE)
            assert list(isa.decode_range(image, BASE, BASE + 1)) == [None], data.hex()
            continue
        item = isa.disassemble(image, BASE)
        assert item.original_data == data and isa._mnemonic(item) == "MOV", data.hex()
        next_pc = Address.absolute(BASE + len(data))
        assert item.type is InstructionType.ARITHMETIC and item.flows_to == [next_pc]
        wanted = DecodedFlow(BASE, len(data), InstructionType.ARITHMETIC, (next_pc,))
        assert isa.decode_flows(image, BASE) == wanted
        alias = {"DR4": "DR6", "DR5": "DR7"}
        actual = alias.get(register, register)
        src, dst = (actual, gpr) if opcode in (0x20, 0x21) else (gpr, actual)
        inputs = {src, "CR4"} if register in alias else {src}
        assert {(s.kind, s.name) for s in item.depends_on} == typed(inputs), data.hex()
        assert {(s.kind, s.name) for s in item.modifies} == typed({dst, "flags"}), data.hex()
        assert isa.can_encode(item, BASE + MOVE) is (register not in alias and dst not in {"CR0", "CR3", "CR4"})


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("opcode", range(0x20, 0x24))
def test_mov_system_lock_and_truncation(bits: int, opcode: int) -> None:
    isa = create_isa(TARGETS[bits])
    for prefix, _, _ in PREFIXES[bits]:
        data = bytes.fromhex(prefix) + bytes([0x0f, opcode, 0xc0])
        for invalid in (b"\xf0" + data, *(data[:n] for n in range(len(data)))):
            for decode in (isa.disassemble, isa.decode_flows):
                with pytest.raises(ValueError):
                    decode(Image(invalid, BASE), BASE)


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("number", [4, 5, 6, 7])
@pytest.mark.parametrize("write", [True, False])
def test_mov_debug_alias(bits: int, number: int, write: bool) -> None:
    """With CR4.DE set the DR4/DR5 spellings raise #UD. Otherwise they name DR6/DR7."""
    isa = create_isa(TARGETS[bits])
    data = bytes([0x0f, 0x23 if write else 0x21, 0xc0 | number << 3])
    ax = "EAX" if bits == 32 else "RAX"
    asm = f"MOV DR{number}, {ax}" if write else f"MOV {ax}, DR{number}"
    case = expectation(bits, asm, asm, data)
    fixed = number in (4, 5)
    assert (case.relocation == "fixed") is fixed
    check_encoding(isa, asm, data, case)
    item = isa.disassemble(Image(data, BASE), BASE)
    for ins in (item, replace(item, depends_on=[], modifies=[])):
        assert isa.can_encode(ins, BASE + MOVE) is not fixed
        assert isa.can_reorder_across(ins) is (not fixed and not write)
        assert isa.is_outlinable(ins) is (not fixed and not write)
        assert isa.is_call_outlinable(ins) is (not fixed and not write)
