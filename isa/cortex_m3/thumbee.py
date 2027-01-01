"""ARMv7-A ThumbEE execution state (DDI 0406C.c A9)."""

from __future__ import annotations

from typing import TYPE_CHECKING, AbstractSet, Iterator

from capstone import arm

from ir import Address, AddressKind, Instruction, InstructionType as Kind
from isa.cortex_m3.armv7a_system import RFE, SRS
from isa.cortex_m3.isa import (
    ARMv7AThumbISA, _ADDRESS_MASK, _ENTERX, _FLAGS, _FP_MULTIPLE, _LEAVEX, _LR, _MEMORY, _PC, _REGISTERS, _SYSTEM, _state,
)
from isa.isa import ISA, DecodedFlow

if TYPE_CHECKING:
    from binary.binary import Binary


def _checked(item: Instruction) -> Instruction:
    # Both IndexCheck and NullCheck write (PC + 4) | 1 to LR, clear
    # ITSTATE, and branch via TEEHBR. The success path retains its edges.
    item.type = Kind.BRANCH
    item.flows_to.insert(0, Address.unknown_nonlocal())
    for states, extra in ((item.depends_on, (_PC, _SYSTEM, _FLAGS)), (item.modifies, (_LR, _PC, _FLAGS))):
        states.extend(s for s in extra if s not in states)
    item.context_dependent = True
    return item


def _narrow(isa: ARMv7AThumbISA, data: bytes, pc: int, word: int) -> Instruction:
    """A9.5 replaces the entire 16-bit LDM/STM space."""
    op = (word >> 8) & 15
    following = Address.absolute((pc + 2) & _ADDRESS_MASK)
    if op == 1:
        raise ValueError(f"undefined ThumbEE instruction at {pc:#x}")
    if op < 8:
        link = op >= 3
        item = Instruction(data, Kind.CALL_INDIRECT if link else Kind.BRANCH, 2, pc,
                           depends_on=[_SYSTEM], modifies=[_PC], flows_to=[Address.unknown_nonlocal()])
        if op == 0 or op >= 4:
            item.modifies.append(_REGISTERS[8])
        if link:
            depends, modifies = set(item.depends_on), set(item.modifies)
            isa._call_effects(depends, modifies)
            item.depends_on = sorted(depends, key=lambda state: state.name)
            item.modifies = sorted(modifies, key=lambda state: state.name)
            item.flows_to.append(following)
        return item
    item = Instruction(data, Kind.ARITHMETIC, 2, pc, flows_to=[following])
    if op == 10:  # CHKA
        n, m = ((word >> 4) & 8) | (word & 7), (word >> 3) & 15
        if n == 15 or m in (13, 15):
            raise ValueError(f"invalid ThumbEE CHKA at {pc:#x}")
        item.depends_on = [_REGISTERS[n]]
        if n == m:
            item.flows_to.clear()
        else:
            item.depends_on.append(_REGISTERS[m])
    else:
        # A9.5.5 E1-E3 and A9.5.6 E1 specify the base for each form.
        n = (word >> 3) & 7 if op < 10 else 10 if op == 11 else 9
        rt = _REGISTERS[word & 7]
        item.depends_on = [_REGISTERS[n], rt if op >= 14 else _MEMORY]
        item.modifies = [_MEMORY if op >= 14 else rt]
    return _checked(item)


class ThumbEEISA(ARMv7AThumbISA):
    """Decoder selected by ENTERX. Function entry metadata still specifies Thumb."""

    architecture = "ARMv7-A ThumbEE"
    supports_outlining = False
    in_thumbee = True

    def _decode(self, data: bytes, address: int):
        halfword = int.from_bytes(data[:2], "little")
        if halfword >> 12 == 12:
            return _narrow(self, data[:2], address, halfword)
        insn = super()._decode(data, address)
        if isinstance(insn, Instruction):
            word = int.from_bytes(insn.original_data, "little")
            if word == _ENTERX:
                return Instruction(data[:4], Kind.NOP, 4, address, flows_to=insn.flows_to)
            if word == _LEAVEX:
                return Instruction(data[:4], Kind.BRANCH, 4, address, flows_to=insn.flows_to,
                                   depends_on=[_PC, _SYSTEM, _FLAGS], modifies=[_PC, _SYSTEM, _FLAGS],
                                   context_dependent=True)
            raise ValueError(f"ThumbEE cannot enter ARM state at {address:#x}")
        if insn.id in RFE | SRS | {arm.ARM_INS_SUBS, arm.ARM_INS_ERET} or (
            insn.id == arm.ARM_INS_BLX and insn.operands[0].type == arm.ARM_OP_IMM
        ):
            raise ValueError(f"invalid ThumbEE state change at {address:#x}")
        if insn.id == arm.ARM_INS_BXJ:
            rm = _state(insn, insn.operands[0].reg)
            return Instruction(data[:4], Kind.RET if rm == _LR else Kind.BRANCH, 4, address,
                               depends_on=[rm], modifies=[_PC], flows_to=[] if rm == _LR else [Address.unknown_local()])
        if insn.id in _FP_MULTIPLE or insn.mnemonic.startswith(("ld", "st", "vld", "vst", "tbb", "tbh")):
            # A9.1.2 excludes SP (including PUSH/POP aliases) and PC from
            # handler transfers. A zero aligned PC is unpredictable.
            if insn.id in _FP_MULTIPLE and halfword & 15 == 13:
                return insn  # VPUSH and VPOP omit SP from their operand lists.
            base = next((op.mem.base for op in insn.operands if op.type == arm.ARM_OP_MEM), insn.operands[0].reg)
            if base == arm.ARM_REG_PC:
                if (address + 4) & 0xFFFFFFFC == 0:
                    raise ValueError(f"zero ThumbEE literal base at {address:#x}")
            elif base != arm.ARM_REG_SP:
                return _checked(super()._instruction(insn))
        return insn

    def _instruction(self, insn) -> Instruction:
        item = super()._instruction(insn)
        item.thumb_ee = True
        return item

    @staticmethod
    def apply_flow_context(binary: Binary, flow: DecodedFlow, itstate: int) -> tuple[DecodedFlow, int]:
        if itstate & 7 and flow.type in (Kind.BRANCH, Kind.RET, Kind.CALL, Kind.CALL_INDIRECT):
            following = Address.absolute((flow.address + flow.length) & _ADDRESS_MASK)
            check = flow.type is Kind.BRANCH and (
                flow.flows_to == (Address.unknown_nonlocal(), following)
                or flow.length == 2 and binary.read(flow.address, 2)[1] == 0xCA
            )
            if not check:
                raise ValueError(f"control transfer before the final instruction of a Thumb IT block at {flow.address:#x}")
        return ARMv7AThumbISA.apply_flow_context(binary, flow, itstate)

    def decode_range(self, binary: Binary, start: int, end: int) -> Iterator[DecodedFlow | None]:
        # Device straight-line classifications assume ordinary Thumb state.
        yield from ISA.decode_range(self, binary, start, end)

    def iter_control_flow_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        for flow in self.decode_control_flow_range(binary, start, end):
            if flow.type is Kind.BRANCH:
                yield from flow.references(targets)
            elif flow.type is Kind.CALL and flow.flows_to[0].value in targets:
                yield flow.address, flow.flows_to[0].value


def successor_mode(raw: bytes, ee: bool, itstate: int, pc: int) -> bool:
    word = int.from_bytes(raw, "little")
    if ee and len(raw) == 2 and word & 0xFF87 == 0x4780:
        # Unlike a handler call, BLX Rm can target arbitrary code, which
        # must also execute in ThumbEE (A9.1.1).
        raise ValueError(f"unresolved ThumbEE BLX register target at {pc:#x}")
    if word in (_ENTERX, _LEAVEX):
        if itstate:
            raise ValueError(f"ThumbEE transition inside a Thumb IT block at {pc:#x}")
        return word == _ENTERX
    return ee


def execution_modes(
    thumb: ARMv7AThumbISA, binary: Binary, start: int, end: int, alignment_gaps: tuple[tuple[int, int], ...],
) -> set[int]:
    """Follow both branches and IT skips. One instruction address must have one mode."""
    # Bound reads even for a malformed extent. Overlap the last halfword.
    enter = _ENTERX.to_bytes(4, "little")
    if not any(enter in binary.read(pc, min(end - pc, 65538)) for pc in range(start, end, 65536)):
        return set()
    pending: list[tuple[int, bool, int]] = []
    lengths: dict[int, int] = {}
    gaps = {lo: hi for lo, hi in alignment_gaps if start < lo < hi < end}
    root = start
    visited: set[tuple[int, int]] = set()
    modes: dict[int, bool] = {}
    while pending or root < end:
        if not pending:
            # A split function or unresolved local jump can make the first
            # unvisited instruction another CFG root. Validate it in Thumb.
            # A skipped alignment gap is not an ordinary Thumb entry.
            # Real edges are still followed. The uplifter verifies the NOPs.
            while root in lengths or root in gaps:
                root = gaps[root] if root in gaps else root + lengths[root]
            if root >= end:
                break
            pending.append((root, False, 0))
        pc, ee, itstate = pending.pop()
        if not start <= pc < end:
            if ee:
                raise ValueError(f"ThumbEE execution leaves the declared extent at {pc:#x}")
            continue
        if modes.setdefault(pc, ee) != ee:
            raise ValueError(f"conflicting Thumb and ThumbEE paths at {pc:#x}")
        if (pc, itstate) in visited:
            continue
        visited.add((pc, itstate))
        decoder = thumb.thumbee if ee else thumb
        item = decoder.disassemble(binary, pc)
        lengths[pc] = item.length
        mode = successor_mode(item.original_data, ee, itstate, pc)
        if ee and (item.type is Kind.RET or Address.unknown_local() in item.flows_to):
            raise ValueError(f"unresolved ThumbEE successor at {pc:#x}")
        flow, state = decoder.apply_flow_context(binary, decoder._flow(item), itstate)
        for edge in flow.flows_to:
            if edge.kind is AddressKind.ABSOLUTE:
                pending.append((edge.value, mode, state))
    return {pc for pc, ee in modes.items() if ee}
