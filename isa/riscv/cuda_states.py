"""State recipes for CUDA decoding of ordinary RISC-V scalar instructions."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from struct import Struct
from typing import TYPE_CHECKING

from ir import Address, Instruction, InstructionType, StateSpace, StateSpaceKind
from isa.riscv.encoding import sign_extend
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
_CONDITIONAL_BRANCH, _DIRECT_JUMP, _DIRECT_CALL, _RETURN = 4, 5, 6, 7
_INDIRECT_CALL = 8  # Recipe ID. Device results share the call tag and carry a flag.
_RESULT = Struct("<I")
_Effects = tuple[tuple[StateSpace, ...], tuple[StateSpace, ...]]
_Transfer = tuple[int, int, int, int]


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
_RECIPES.update({
    "beq": (_CONDITIONAL_BRANCH, 0, _RS1, _RS2),
    "bne": (_CONDITIONAL_BRANCH, 0, _RS1, _RS2),
    "blt": (_CONDITIONAL_BRANCH, 0, _RS1, _RS2),
    "bge": (_CONDITIONAL_BRANCH, 0, _RS2, _RS1),
    "bltu": (_CONDITIONAL_BRANCH, 0, _RS1, _RS2),
    "bgeu": (_CONDITIONAL_BRANCH, 0, _RS2, _RS1),
    "c.beqz": (_CONDITIONAL_BRANCH, 0, _COMPACT1, 0),
    "c.bnez": (_CONDITIONAL_BRANCH, 0, _COMPACT1, 0),
    "j": (_DIRECT_JUMP, 0, 0, 0),
    "c.j": (_DIRECT_JUMP, 0, 0, 0),
    "jal": (_DIRECT_CALL, _RD, 0, 0),
    "c.jal": (_DIRECT_CALL, _field(base=1), 0, 0),
    "jalr": (_INDIRECT_CALL, _RD, _RS1, 0),
    "c.jalr": (_INDIRECT_CALL, _field(base=1), _CRD, 0),
    "ret": (_RETURN, _field(base=1), 0, 0),
    "jr": (_RETURN, _RS1, 0, 0),
    "c.jr": (_RETURN, _CRD, 0, 0),
})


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


@lru_cache(maxsize=2)
def transfer_effects(spec: RISCVSlaSpec, context: int) -> dict[_Transfer, _Effects]:
    """Share the SLEIGH ABI effects for each supported call and return form."""
    forms = [
        (_DIRECT_CALL, 1, 0, b"\xef\x00\x00\x00"),
        (_DIRECT_CALL, 5, 0, b"\xef\x02\x00\x00"),
        (_RETURN, 1, 0, b"\x67\x80\x00\x00"),
        (_RETURN, 5, 0, b"\x67\x80\x02\x00"),
        (_RETURN, 1, 0, b"\x82\x80"),
        (_RETURN, 5, 0, b"\x82\x82"),
    ]
    if spec.xlen == 32:
        forms.append((_DIRECT_CALL, 1, 0, b"\x01\x20"))
    for base in range(32):
        if base:
            forms.append((_INDIRECT_CALL, 1, base, (0x9002 | base << 7).to_bytes(2, "little")))
        for link in (1, 5):
            forms.append((_INDIRECT_CALL, link, base, (0x67 | link << 7 | base << 15).to_bytes(4, "little")))

    kinds = {
        _DIRECT_CALL: InstructionType.CALL,
        _INDIRECT_CALL: InstructionType.CALL_INDIRECT,
        _RETURN: InstructionType.RET,
    }
    effects = {}
    for recipe, link, base, data in forms:
        resolved = spec.resolve(data, context)
        if resolved is not None and resolved.length == len(data):
            instruction = spec.make_instruction(data, 0, resolved, context)
            if instruction.type is kinds[recipe]:
                effects[recipe, len(data), link, base] = tuple(instruction.modifies), tuple(instruction.depends_on)
    return effects


@dataclass(frozen=True)
class StateBatch:
    start: int
    data: bytes
    effects: bytes
    transfers: dict[_Transfer, _Effects]

    def instruction(self, address: int, address_mask: int, states: tuple[StateSpace, ...]) -> Instruction | None:
        offset = address - self.start
        if offset < 0 or offset & 1 or offset + 2 > len(self.data):
            return None
        packed, = _RESULT.unpack_from(self.effects, offset * 2)
        if not packed:
            return None
        length = packed & 7
        recipe = (packed >> 3) & 7
        fallthrough = (address + length) & address_mask
        if recipe in (_CONDITIONAL_BRANCH, _DIRECT_JUMP):
            conditional = recipe == _CONDITIONAL_BRANCH
            displacement = sign_extend(packed >> 18, 13) if conditional else sign_extend(packed >> 6, 21)
            target = (address + displacement) & address_mask
            flows = [Address.absolute(target)]
            if conditional and target != fallthrough:
                flows.append(Address.absolute(fallthrough))
            kind, modifies = InstructionType.BRANCH, []
            read_ids = ((packed >> 6) & 63, (packed >> 12) & 63) if conditional else ()
            depends_on = [states[state] for state in read_ids if state]
        elif recipe in (_DIRECT_CALL, _RETURN):
            if recipe == _DIRECT_CALL:
                link = 5 if packed & 0x80 else 1
                if packed & 0x40:
                    kind = InstructionType.CALL_INDIRECT
                    base = (packed >> 8) & 31
                    displacement = sign_extend(packed >> 13, 12)
                    target = Address.unknown_nonlocal() if base else Address.absolute(displacement & address_mask & ~1)
                    recipe = _INDIRECT_CALL
                else:
                    kind, base = InstructionType.CALL, 0
                    target = Address.absolute((address + sign_extend(packed >> 8, 21)) & address_mask)
                flows = [target]
                if target != Address.absolute(fallthrough):
                    flows.append(Address.absolute(fallthrough))
            else:
                kind, flows = InstructionType.RET, []
                link, base = (packed >> 6) & 31, 0
            effect = self.transfers.get((recipe, length, link, base))
            if effect is None:
                return None
            written_states, read_states = effect
            modifies, depends_on = list(written_states), list(read_states)
        else:
            kind = _TYPES[recipe]
            assert kind is not None
            write = (packed >> 6) & 63
            modifies = [states[write]] if write else []
            depends_on = [states[state] for state in ((packed >> 12) & 63, packed >> 18) if state]
            flows = [Address.absolute(fallthrough)]
        return Instruction(
            original_data=self.data[offset:offset + length],
            length=length, type=kind, address=address,
            modifies=modifies,
            depends_on=depends_on,
            flows_to=flows,
        )
