"""State recipes for CUDA decoding of ordinary RISC-V scalar instructions."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from struct import Struct
from typing import TYPE_CHECKING

from ir import Address, Instruction, InstructionType, StateSpace, StateSpaceKind
from isa.riscv.sleigher import _GPRS, _RAM

if TYPE_CHECKING:
    from gpu import GpuTables
    from isa.riscv.sleigher import RISCVSlaSpec


def _field(shift: int = 0, width: int = 0, base: int = 0) -> int:
    return shift | width << 5 | base << 8


_RD, _RS1, _RS2 = _field(7, 5), _field(15, 5), _field(20, 5)
_CRD, _CRS2 = _field(7, 5), _field(2, 5)
_COMPACT1, _COMPACT2 = _field(7, 3, 8), _field(2, 3, 8)
_SP, _MEMORY = _field(base=2), _field(base=32)
_TYPES = (None, InstructionType.ARITHMETIC, InstructionType.PC_RELATIVE, InstructionType.NOP)
_RESULT = Struct("<I")


# Order follows the CPU SLEIGH decoder's first occurrence of each state in
# P-code. The device first resolves the entire constructor, including any
# register or immediate subtables. Zero is removed only after field selection.
_RECIPES: dict[str, tuple[int, int, int, int]] = {}
for mnemonics, write, first, second in (
    ("add sub slt sltu xor or and addw subw mul mulw", _RD, _RS1, _RS2),
    ("sll srl sra sllw srlw sraw", _RD, _RS2, _RS1),
    ("addi slti sltiu xori ori andi slli srli srai addiw slliw srliw sraiw", _RD, _RS1, 0),
    ("lb lh lw ld lbu lhu lwu", _RD, _RS1, _MEMORY),
    ("sb sh sw sd", _MEMORY, _RS1, _RS2),
    ("lui", _RD, 0, 0),
    ("c.add", _CRD, _CRD, _CRS2),
    ("c.addi c.addiw c.slli", _CRD, _CRD, 0),
    ("c.li c.lui", _CRD, 0, 0),
    ("c.mv", _CRD, _CRS2, 0),
    ("c.addi16sp", _SP, _SP, 0),
    ("c.addi4spn", _COMPACT2, _SP, 0),
    ("c.sub c.xor c.or c.and c.subw c.addw", _COMPACT1, _COMPACT1, _COMPACT2),
    ("c.srli c.srai c.andi", _COMPACT1, _COMPACT1, 0),
    ("c.lw c.ld", _COMPACT2, _COMPACT1, _MEMORY),
    ("c.lwsp c.ldsp", _CRD, _SP, _MEMORY),
    ("c.sw c.sd", _MEMORY, _COMPACT1, _COMPACT2),
    ("c.swsp c.sdsp", _MEMORY, _SP, _CRS2),
):
    _RECIPES.update((mnemonic, (1, write, first, second)) for mnemonic in mnemonics.split())
_RECIPES.update({"auipc": (2, _RD, 0, 0), "nop": (3, 0, 0, 0), "c.nop": (3, 0, 0, 0)})


@lru_cache(maxsize=2)
def state_tables(spec: RISCVSlaSpec) -> tuple[GpuTables, int]:
    from gpu import build_tables

    tables = build_tables(spec)
    recipes = len(tables.blob)
    root_id = tables.constructors[0].parent_id
    for constructor in tables.constructors:
        recipe = _RECIPES.get(constructor.printed_mnemonic) if constructor.parent_id == root_id else None
        tables.blob.extend(recipe or (0, 0, 0, 0))
    return tables, recipes


@lru_cache(maxsize=2)
def state_spaces(pointer_size: int) -> tuple[StateSpace, ...]:
    return (*[StateSpace(StateSpaceKind.REGISTER, name, pointer_size) for name in _GPRS], _RAM)


@dataclass(frozen=True)
class StateBatch:
    start: int
    data: bytes
    effects: bytes

    def instruction(self, address: int, address_mask: int, states: tuple[StateSpace, ...]) -> Instruction | None:
        offset = address - self.start
        if offset < 0 or offset & 1 or offset + 2 > len(self.data):
            return None
        packed, = _RESULT.unpack_from(self.effects, offset * 2)
        if not packed:
            return None
        length = packed & 7
        kind = _TYPES[(packed >> 3) & 7]
        assert kind is not None
        write = (packed >> 6) & 63
        return Instruction(
            original_data=self.data[offset:offset + length],
            length=length, type=kind, address=address,
            modifies=[states[write]] if write else [],
            depends_on=[states[state] for state in ((packed >> 12) & 63, packed >> 18) if state],
            flows_to=[Address.absolute((address + length) & address_mask)],
        )
