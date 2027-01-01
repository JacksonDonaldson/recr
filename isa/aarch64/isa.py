"""A64 instruction decoding, state effects, and reference recovery."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from itertools import chain
from struct import Struct, iter_unpack
from typing import TYPE_CHECKING, AbstractSet, Iterator

from capstone import CS_ARCH_AARCH64, CS_MODE_LITTLE_ENDIAN, Cs, CsInsn, aarch64

import gpu
from ir import Address, AddressKind, Instruction, InstructionType, JumpRange, StateSpace, StateSpaceKind
from isa.aarch64 import system
from isa.aarch64.encoding import (
    ADDRESS_MASK, ADR, ADRP, BRANCH26, LITERAL, PAGE_MASK, address_constant, branch_immediate, check_address,
    data_immediate, jump, literal_span, load_store_scale, logical_move,
)
from isa.isa import DecodedFlow
from isa.link_liveness import LinkRegisterISA, TailOperation, arm_needs_outline_skip

if TYPE_CHECKING:
    from binary.binary import Binary
    from ir import Function


def _register(name: str, size: int = 8) -> StateSpace:
    return StateSpace(StateSpaceKind.REGISTER, name, size)


_X = tuple(_register(f"x{i}") for i in range(31))
_LINK = _X[30]
_V = tuple(_register(f"v{i}", 16) for i in range(32))
_SP = _register("sp")
_PC = _register("pc")
_FP = _register("fpstate")
_SYSTEM = _register("system")
_RESERVATION = _register("reservation")
_FLAGS = StateSpace(StateSpaceKind.FLAG, "nzcv", 4)
_MEMORY = StateSpace(StateSpaceKind.MEMORY, "mem", 0)
_OUTLINE_WRITES = frozenset((*_X[:30], _FLAGS))
_OUTLINE_READS = _OUTLINE_WRITES | {_SP}
_CALL_INPUTS = {*_X[:9], _X[18], *_V[:8], _SP, _MEMORY, _FP}
# AAPCS64 preserves only the low 64 bits of v8-v15.
_CALL_CLOBBERS = {*_X[:19], _X[30], *_V, _FLAGS, _MEMORY, _FP, _RESERVATION}
_ALL_STATE = {*_X, *_V, _SP, _PC, _FLAGS, _MEMORY, _FP, _SYSTEM, _RESERVATION}
_TRAPS = {
    aarch64.AARCH64_INS_BRK, aarch64.AARCH64_INS_HLT, aarch64.AARCH64_INS_UDF, aarch64.AARCH64_INS_DCPS1,
    aarch64.AARCH64_INS_DCPS2, aarch64.AARCH64_INS_DCPS3, aarch64.AARCH64_INS_SVC, aarch64.AARCH64_INS_HVC, aarch64.AARCH64_INS_SMC,
}
_EXCEPTION_RETURNS = {aarch64.AARCH64_INS_ERET, aarch64.AARCH64_INS_ERETAA, aarch64.AARCH64_INS_ERETAB, aarch64.AARCH64_INS_DRPS}
# Capstone also decodes later architectures and optional extensions outside
# the Armv8.5-A profile. HASNEONORSME includes ordinary Advanced SIMD.
_PROFILE_FEATURES = frozenset("""
    HASV8_0A HASV8_1A HASV8_2A HASV8_3A HASV8_4A HASV8_5A HASFPARMV8 HASNEON HASNEONORSME
    HASAES HASALTNZCV HASBTI HASCCDP HASCCIDX HASCCPP HASCOMPLXNUM HASCRC HASDIT HASDOTPROD
    HASEL2VMSA HASEL3 HASFLAGM HASFP16FML HASFRINT3264 HASFULLFP16 HASJS HASLOR HASLSE
    HASPAN HASPAN_RWV HASPAUTH HASPREDRES HASPSUAO HASRAS HASRCPC HASRCPC_IMMO HASRDM HASSB
    HASSEL2 HASSHA2 HASSHA3 HASSM4 HASSPE HASTLB_RMI HASTRACEV8_4 HASVH USENEGATIVEIMMEDIATES
""".split())
_UNSUPPORTED_GROUPS = {
    getattr(aarch64, name) for name in dir(aarch64)
    if name.startswith("AARCH64_FEATURE_") and name.removeprefix("AARCH64_FEATURE_") not in _PROFILE_FEATURES
}
_PAUTH_HINTS = {
    getattr(aarch64, name) for name in dir(aarch64)
    if name.startswith(("AARCH64_INS_ALIAS_PAC", "AARCH64_INS_ALIAS_AUT", "AARCH64_INS_ALIAS_XPAC"))
}
_PAUTH_GROUPS = {aarch64.AARCH64_FEATURE_HASPAUTH, aarch64.AARCH64_FEATURE_HASPAUTHLR}
_LOAD_PAIRS = {aarch64.AARCH64_INS_LDP, aarch64.AARCH64_INS_LDPSW, aarch64.AARCH64_INS_LDNP,
               aarch64.AARCH64_INS_LDXP, aarch64.AARCH64_INS_LDAXP}
_EXCLUSIVE_LOADS = ("ldxr", "ldaxr", "ldxp", "ldaxp")
_EXCLUSIVE_STORES = ("stxr", "stlxr", "stxp", "stlxp")
_ATOMIC_OPS = ("add", "clr", "eor", "set", "smax", "smin", "umax", "umin")
_ATOMIC_LOADS = tuple("ld" + op for op in _ATOMIC_OPS)
_ATOMIC_STORES = tuple("st" + op for op in _ATOMIC_OPS)
_STRUCTURE_TRANSFERS = ("ld1", "ld2", "ld3", "ld4", "st1", "st2", "st3", "st4")
_FLAGS_READ = {
    aarch64.AARCH64_INS_ADC, aarch64.AARCH64_INS_ADCS, aarch64.AARCH64_INS_SBC, aarch64.AARCH64_INS_SBCS,
    aarch64.AARCH64_INS_SETF8, aarch64.AARCH64_INS_SETF16,
}
_SELECTS = {
    aarch64.AARCH64_INS_CSEL, aarch64.AARCH64_INS_CSINC, aarch64.AARCH64_INS_CSINV,
    aarch64.AARCH64_INS_CSNEG, aarch64.AARCH64_INS_FCSEL,
}
_BL = 0x94000000
_RET = bytes.fromhex("c0035fd6")
_CALLS = (InstructionType.CALL, InstructionType.CALL_INDIRECT)
_STRAIGHT = (InstructionType.ARITHMETIC, InstructionType.NOP)
_GPU_ROW = Struct("<IIQ")
# Match A64Kind in gpu/kernels.cu.
_UNMAPPED, _DEFER, _ARITHMETIC, _NOP, _BRANCH, _CONDITIONAL, _CALL = range(7)


def _may_have_control_flow(word: int) -> bool:
    # UDF has a low imm16 and lies outside the branch and exception class.
    return word & 0x1C000000 == 0x14000000 or data_immediate(word) is not None or word <= 0xFFFF


class _WideMoves:
    """Retain every source because different sites can have different owners."""

    def __init__(self) -> None:
        self.seeds: dict[tuple[int | None, int], list[int]] = defaultdict(list)
        self.inserts: list[set[int]] = [set() for _ in range(4)]

    def record(self, address: int, word: int, *, include_seed: bool = True) -> int | None:
        """Return the complete value of a move that can also serve as a page base."""
        if word & 31 == 31:
            return None
        if word & 0x1F800000 != 0x12800000:
            if include_seed and (mask := logical_move(word)) is not None:
                self.seeds[None, mask].append(address)
                return mask
            return None
        shift = (word >> 21) & 3
        wide = bool(word & 0x80000000)
        if not wide and shift > 1:
            return None
        value = (word >> 5) & 0xFFFF
        opcode = (word >> 29) & 3
        if opcode == 3:
            self.inserts[shift].add(value)
        elif include_seed and opcode in (0, 2):  # MOVN / MOVZ
            seed = value << (16 * shift)
            if opcode == 0:
                seed ^= ADDRESS_MASK if wide else 0xFFFFFFFF
            self.seeds[shift, seed].append(address)
            return seed
        return None

    def references(self, targets: AbstractSet[int]) -> Iterator[tuple[int, int]]:
        for (_, value), sources in self.seeds.items():
            for target in {value, value & ~3} & targets:
                for source in sources:
                    yield source, target
        if not self.seeds or not any(self.inserts):
            return
        for target in targets:
            chunks = tuple((target >> (16 * index)) & 0xFFFF for index in range(4))
            for shift, value in enumerate(chunks):
                field = 0xFFFF << (16 * shift)
                for fill in (0, 0xFFFFFFFF, ADDRESS_MASK):
                    seed = (fill & ~field) | (value << (16 * shift))
                    if target == seed or target == seed & ~3:
                        continue  # Already reported the direct move.
                    sources = self.seeds.get((shift, seed))
                    if sources is not None and all(
                        (seed >> (16 * index)) & 0xFFFF == chunk or chunk in self.inserts[index]
                        for index, chunk in enumerate(chunks)
                    ):
                        for source in sources:
                            yield source, target


def _state(name: str | None) -> StateSpace | None:
    if not name or name in ("xzr", "wzr"):
        return None
    if name in ("sp", "wsp"):
        return _SP
    if name in ("fp", "lr"):
        return _X[29 if name == "fp" else 30]
    if name == "nzcv":
        return _FLAGS
    if name in ("fpcr", "fpsr"):
        return _FP
    if name[1:].isdigit():
        if name[0] in "xw":
            return _X[int(name[1:])]
        if name[0] in "bhsdqv":
            return _V[int(name[1:])]
    return _SYSTEM


def _has_writeback(insn: CsInsn) -> bool:
    if insn.mnemonic.startswith("cas"):
        return False
    if insn.mnemonic.startswith(_STRUCTURE_TRANSFERS):
        # Bit 23 selects post-index in both Advanced SIMD structure encodings.
        return bool(insn.bytes[2] & 0x80)
    # Capstone also sets writeback for read/write register operands such as MOVK.
    return insn.writeback and any(op.type == aarch64.AARCH64_OP_MEM for op in insn.operands)


def _memory_effects(insn: CsInsn, depends: set[StateSpace], modifies: set[StateSpace]) -> None:
    mnemonic = insn.mnemonic
    if mnemonic.startswith(("ld", "cas", "swp", *_ATOMIC_STORES, "prfm", "prfum")):
        depends.add(_MEMORY)
    if mnemonic.startswith(("st", "cas", "swp", *_ATOMIC_LOADS)):
        modifies.add(_MEMORY)
    if mnemonic.startswith(_EXCLUSIVE_LOADS + _EXCLUSIVE_STORES):
        modifies.add(_RESERVATION)
        if mnemonic.startswith("st"):
            depends.add(_RESERVATION)
    if insn.id == aarch64.AARCH64_INS_CLREX:
        modifies.add(_RESERVATION)
    operands = insn.operands
    for index, operand in enumerate(operands):
        if operand.type == aarch64.AARCH64_OP_MEM:
            if (base := _state(insn.reg_name(operand.mem.base))) is not None:
                depends.add(base)
                if _has_writeback(insn):
                    modifies.add(base)
                elif mnemonic.startswith(("cas", *_STRUCTURE_TRANSFERS)):
                    # A read/write memory operand alone never changes the address register.
                    # CAS results are restored separately if a compare register aliases it.
                    modifies.discard(base)
            if (index_state := _state(insn.reg_name(operand.mem.index))) is not None:
                depends.add(index_state)
            for post_index in operands[index + 1:]:
                if post_index.type == aarch64.AARCH64_OP_REG:
                    if (state := _state(insn.reg_name(post_index.reg))) is not None:
                        depends.add(state)
            break
        if operand.type == aarch64.AARCH64_OP_REG and operand.vector_index >= 0:
            if (state := _state(insn.reg_name(operand.reg))) is not None:
                depends.add(state)


def _correct_operand_access(insn: CsInsn, depends: set[StateSpace], modifies: set[StateSpace]) -> None:
    """Recover operand access for forms with incomplete Capstone metadata."""
    operands = insn.operands
    registers = [_state(insn.reg_name(op.reg)) for op in operands if op.type == aarch64.AARCH64_OP_REG]
    mnemonic = insn.mnemonic
    if mnemonic.startswith(_STRUCTURE_TRANSFERS):
        vectors = {reg for reg in registers if reg in _V}
        if mnemonic.startswith("ld"):
            modifies.update(vectors)
            if not any(op.vector_index >= 0 for op in operands):
                depends.difference_update(vectors)
        else:
            depends.update(vectors)
            modifies.difference_update(vectors)
    elif mnemonic.startswith("cas"):
        depends.update(reg for reg in registers if reg is not None)
        modifies.update(reg for reg in registers[:len(registers) // 2] if reg is not None)
    elif mnemonic.startswith(("swp", *_ATOMIC_LOADS, *_ATOMIC_STORES)):
        if registers[0] is not None:
            depends.add(registers[0])
        if len(registers) > 1 and registers[1] is not None:
            modifies.add(registers[1])


def _words(binary: Binary, start: int, end: int) -> Iterator[tuple[int, int]]:
    """Read aligned words, including a full instruction starting before end."""
    first = (max(0, start) + 3) & ~3
    end = min(end, ADDRESS_MASK + 1)
    if first >= end:
        return
    for base in range(first, end, 65536):
        limit = (min(base + 65536, end) + 3) & ~3
        try:
            data = binary.read(base, limit - base)
        except ValueError:
            for address in range(base, limit, 4):
                try:
                    word = int.from_bytes(binary.read(address, 4), "little")
                except ValueError:
                    continue
                yield address, word
        else:
            for index, (word,) in enumerate(iter_unpack("<I", data)):
                yield base + index * 4, word


def _read_words(span: tuple[int, int], targets: AbstractSet[int]) -> Iterator[int]:
    for pc in range(*span, 4):
        target = pc & ADDRESS_MASK
        if target in targets:
            yield target


def _uses_pauth(insn: CsInsn) -> bool:
    return insn.alias_id in _PAUTH_HINTS or bool(_PAUTH_GROUPS.intersection(insn.groups))


def _status_effects(insn: CsInsn, word: int, depends: set[StateSpace], modifies: set[StateSpace]) -> None:
    # Capstone reports flag updates for MSR PMOVSCLR/PMOVSSET. Only the
    # specific selectors below read or write NZCV on a system transfer.
    if insn.update_flags and insn.id not in (aarch64.AARCH64_INS_MRS, aarch64.AARCH64_INS_MSR):
        modifies.add(_FLAGS)
    if insn.id == aarch64.AARCH64_INS_RMIF:
        # Only a partial mask merges old and new NZCV.
        mask = word & 15
        if mask in (0, 15):
            depends.discard(_FLAGS)
        else:
            depends.add(_FLAGS)
        if not mask:
            modifies.discard(_FLAGS)
    elif insn.cc in (aarch64.AArch64CC_AL, aarch64.AArch64CC_NV):
        # Both codes always pass ConditionHolds. A compare still reads
        # both operands. A select takes Rn even when Rm aliases Rn.
        depends.discard(_FLAGS)
        if insn.id in _SELECTS:
            rn, rm = (word >> 5) & 31, (word >> 16) & 31
            registers = _V if insn.id == aarch64.AARCH64_INS_FCSEL else _X
            if rm != rn and rm < len(registers):
                depends.discard(registers[rm])
    elif insn.cc != aarch64.AArch64CC_Invalid or insn.id in _FLAGS_READ:
        depends.add(_FLAGS)

    op = insn.mnemonic
    # SIMD saturation accumulates FPSR.QC. FP data transfers and sign
    # operations in the Armv8.5-A profile do not perform FP arithmetic.
    if (op.startswith(("sq", "uq", "suqadd", "usqadd", "scvtf", "ucvtf"))
            or op.startswith("f") and op not in ("fmov", "fcsel", "fabs", "fneg")):
        depends.add(_FP)
        modifies.add(_FP)
    if insn.id in (aarch64.AARCH64_INS_MRS, aarch64.AARCH64_INS_MSR):
        sysreg = (word >> 5) & 0xFFFF
        state = _FLAGS if sysreg == 0xDA10 else _FP if sysreg in (0xDA20, 0xDA21) else _SYSTEM
        if insn.id == aarch64.AARCH64_INS_MRS:
            depends.add(state)
            if sysreg in system.CONSUMING_READS:
                modifies.add(_SYSTEM)
            elif sysreg in system.RANDOM:
                modifies.add(_FLAGS)
        else:
            if state is _FP:
                # MSR replaces only one of FPCR and FPSR in their shared view.
                depends.add(_FP)
            elif word & 0xFFFFF0FF in system.DAIF:
                depends.add(_SYSTEM)
            elif sysreg == 0xC210 or word & 0xFFFFF0FF == system.SPSEL:
                modifies.add(_SP)
            modifies.add(state)
    if op in ("wfe", "wfi", "sev", "sevl", "esb", "psb", "tsb"):
        depends.add(_SYSTEM)
        modifies.add(_SYSTEM)
    if op in ("dmb", "dsb", "isb", "sb", "sys", "sysl", "ic", "dc", "at", "tlbi"):
        depends.update((_SYSTEM, _MEMORY))
        modifies.update((_SYSTEM, _MEMORY))


def _unsafe_context(insn: CsInsn) -> bool:
    if insn.id == aarch64.AARCH64_INS_MRS:
        sysreg = (int.from_bytes(insn.bytes, "little") >> 5) & 0xFFFF
        return sysreg != 0xDE82 and sysreg not in system.STATUS  # TPIDR_EL0 or application status
    return (
        insn.id in _TRAPS | _EXCEPTION_RETURNS
        or insn.alias_id == aarch64.AARCH64_INS_ALIAS_BTI
        or insn.group(aarch64.AARCH64_GRP_PRIVILEGE)
        or _uses_pauth(insn)
        or insn.mnemonic.startswith(_EXCLUSIVE_LOADS + _EXCLUSIVE_STORES)
    )


def _movable_in_context(insn: CsInsn) -> bool:
    """Preserve the register bank, keys and privilege level. Hooks still reject these."""
    word = int.from_bytes(insn.bytes, "little")
    if insn.id == aarch64.AARCH64_INS_MRS:
        return (word >> 5) & 0xFFFF in system.MOVABLE_READS
    if insn.id == aarch64.AARCH64_INS_MSR:
        return (
            word & 0xFFF00000 == 0xD5100000 and (word >> 5) & 0xFFFF in system.MOVABLE_WRITES
            or word & 0xFFFFF0FF in system.MOVABLE_PSTATE
        )
    # Signed transfers and the PACIASP/PACIBSP landing pads stay fixed.
    # PACIA/PACIB with an SP modifier can also use the PC with FEAT_PAuth_LR.
    if insn.mnemonic in ("pacia", "pacib"):
        return (word >> 5) & 31 != 31
    return insn.mnemonic in {
        "xpaclri", "pacia1716", "pacib1716", "autia1716", "autib1716",
        "paciaz", "pacibz", "autiaz", "autibz", "autiasp", "autibsp",
        "pacga", "pacda", "pacdb", "autia", "autib", "autda", "autdb",
        "paciza", "pacizb", "pacdza", "pacdzb", "autiza", "autizb", "autdza", "autdzb",
        "xpaci", "xpacd", "ldraa", "ldrab",
    }


def _valid_operands(insn: CsInsn) -> bool:
    word = int.from_bytes(insn.bytes, "little")
    first, base, second, status = word & 31, (word >> 5) & 31, (word >> 10) & 31, (word >> 16) & 31
    if word >> 24 == 0xD5 and not system.valid_system_encoding(word):
        return False
    if insn.id in _LOAD_PAIRS and first == second:
        return False
    if insn.mnemonic.startswith(_EXCLUSIVE_STORES):
        return status != first and (not word & (1 << 21) or status != second) and (base == 31 or status != base)
    if _has_writeback(insn) and base != 31:
        operands = insn.operands
        # Integer destinations/sources must not alias the writeback base.
        if operands and operands[0].type == aarch64.AARCH64_OP_REG:
            registers = (first, second) if word & 0x3A000000 == 0x28000000 else (first,)
            if _state(insn.reg_name(operands[0].reg)) in _X and base in registers:
                return False
    return True


class AArch64ISA(LinkRegisterISA):
    name = "aarch64"
    pointer_size = 8
    track_interior_references = True
    supports_outlining = True
    _RANGE_CHUNK = 1 << 18

    def __init__(self) -> None:
        self._decoder = Cs(CS_ARCH_AARCH64, CS_MODE_LITTLE_ENDIAN)
        self._decoder.detail = True
        self._gpu_image: tuple[Binary, int, str, gpu.Device | None] | None = None

    def _decode(self, data: bytes, address: int) -> CsInsn:
        check_address(address)
        insn = next(self._decoder.disasm(data, address, count=1), None)
        if (insn is not None and not insn.illegal and insn.size == 4 and insn.bytes[3] & 0x1E != 0x04
                and not _UNSUPPORTED_GROUPS.intersection(insn.groups)
                and _valid_operands(insn)):
            return insn
        raise ValueError(f"invalid, unsupported, or truncated AArch64 instruction at {address:#x}")

    def _read(self, binary: Binary, address: int) -> CsInsn:
        check_address(address)
        return self._decode(binary.read(address, 4), address)

    @staticmethod
    def _flow(insn: CsInsn) -> DecodedFlow:
        address = insn.address
        next_address = Address.absolute((address + 4) & ADDRESS_MASK)
        word = int.from_bytes(insn.bytes, "little")
        immediate = branch_immediate(word)
        if immediate is not None:
            target = Address.absolute(immediate.target(word, address))
            if insn.id == aarch64.AARCH64_INS_BL:
                kind, flows = InstructionType.CALL, (target, next_address)
            elif immediate is BRANCH26 or word >> 24 == 0x54 and word & 0xE == 0xE:
                kind, flows = InstructionType.BRANCH, (target,)
            else:
                kind, flows = InstructionType.BRANCH, (target, next_address)
        elif insn.id in _TRAPS or insn.group(aarch64.AARCH64_GRP_CALL):
            kind, flows = InstructionType.CALL_INDIRECT, (Address.unknown_nonlocal(), next_address)
        elif insn.id in _EXCEPTION_RETURNS or insn.group(aarch64.AARCH64_GRP_RET):
            kind, flows = InstructionType.RET, ()
        elif insn.group(aarch64.AARCH64_GRP_JUMP):
            kind, flows = InstructionType.BRANCH, (Address.unknown_local(),)
        else:
            kind = InstructionType.ARITHMETIC
            if insn.alias_id == aarch64.AARCH64_INS_ALIAS_NOP:
                kind = InstructionType.NOP
            elif data_immediate(word) is not None:
                kind = InstructionType.PC_RELATIVE
            flows = (next_address,)
        return DecodedFlow(address, 4, kind, flows)

    def decode_flows(self, binary: Binary, address: int) -> DecodedFlow:
        return self._flow(self._read(binary, address))

    def _instruction(self, insn: CsInsn, *, fixed_load_address: bool = False) -> Instruction:
        flow = self._flow(insn)
        reads, writes = insn.regs_access()
        depends = {state for reg in reads if (state := _state(insn.reg_name(reg))) is not None}
        modifies = {state for reg in writes if (state := _state(insn.reg_name(reg))) is not None}
        word = int.from_bytes(insn.bytes, "little")
        _memory_effects(insn, depends, modifies)
        _correct_operand_access(insn, depends, modifies)
        if flow.type is InstructionType.BRANCH:
            # CBZ/CBNZ and TBZ/TBNZ test their register directly.
            depends.discard(_FLAGS)
        _status_effects(insn, word, depends, modifies)
        if insn.id == aarch64.AARCH64_INS_MOVK:
            if (state := _state(insn.reg_name(insn.operands[0].reg))) is not None:
                depends.add(state)
        if _uses_pauth(insn):
            depends.add(_SYSTEM)
        if flow.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT):
            depends.update(_CALL_INPUTS)
            modifies.update(_CALL_CLOBBERS)
        if flow.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT, InstructionType.BRANCH, InstructionType.RET):
            modifies.add(_PC)
        if branch_immediate(word) is not None or flow.type is InstructionType.PC_RELATIVE:
            depends.add(_PC)
        if insn.id == aarch64.AARCH64_INS_RET and not insn.operands:
            depends.add(_X[30])
        if insn.id in _TRAPS | _EXCEPTION_RETURNS:
            depends.update(_ALL_STATE)
            modifies.update(_ALL_STATE)
        order = lambda state: (state.kind.value, state.name)
        return Instruction(
            bytes(insn.bytes), flow.type, 4, insn.address, modifies=sorted(modifies, key=order),
            depends_on=sorted(depends, key=order), flows_to=list(flow.flows_to), context_dependent=_unsafe_context(insn),
            fixed_load_address=fixed_load_address and data_immediate(word) in (ADR, ADRP),
        )

    def disassemble(self, binary: Binary, address: int) -> Instruction:
        return self._instruction(self._read(binary, address),
                                 fixed_load_address=getattr(binary, "fixed_load_address", False))

    def fallthrough_target(self, instruction: Instruction) -> int | None:
        if instruction.type is InstructionType.BRANCH and len(instruction.flows_to) == 1:
            return None
        following = (instruction.address + 4) & ADDRESS_MASK
        return following if Address.absolute(following) in instruction.flows_to else None

    def jump_displacement_range(self) -> JumpRange:
        return BRANCH26.displacement_range

    def call_instruction_length(self) -> int:
        return 4

    def ret_instruction_length(self) -> int:
        return 4

    def make_call_instruction(self) -> Instruction:
        return Instruction(_BL.to_bytes(4, "little"), InstructionType.OUTLINE_RESULT_CALL, 4,
                           depends_on=[_PC], modifies=[_LINK, _PC])

    def make_return_instruction(self) -> Instruction:
        return self._instruction(self._decode(_RET, 0))

    def make_tail_branch(self) -> Instruction:
        return self._instruction(self._decode(jump(0, 0), 0))

    def is_tail_jump(self, item: Instruction) -> bool:
        return item.original_data[3] & 0xfc == 0x14

    def _tail_operation(self, instruction: Instruction) -> TailOperation | None:
        word = int.from_bytes(instruction.original_data, "little")
        # Unsigned-offset STR/LDR Wt or Xt, [sp, #imm], without writeback.
        if word & 0xBF8003E0 == 0xB90003E0 and word & 31 != 30:
            return TailOperation.STACK_ACCESS
        # LDP Xt,Xt2,[sp,#imm] with distinct destinations and no writeback.
        if word & 0xffc003e0 == 0xa94003e0 and word & 31 != word >> 10 & 31:
            return TailOperation.FRAME_RESTORE
        # LDP x29,x30,[sp],#positive
        if word & 0xFFE07FFF == 0xA8C07BFD and word & 0x1F8000:
            return TailOperation.FRAME_RESTORE
        return None

    def _needs_outline_skip(self, function: Function, resume: int) -> bool:
        return arm_needs_outline_skip(function, resume)

    def _encode_outline_skip(self, address: int, resume: int) -> Instruction:
        if resume <= address + 4:
            raise ValueError("no room for an AArch64 outline jump")
        return self._instruction(self._decode(jump(address, resume), address))

    def outline_call_target_bounds(self, first: int, last: int) -> tuple[int, int]:
        bounds = self.jump_displacement_range()
        return max(0, last + bounds.minimum), min(ADDRESS_MASK & ~3, first + bounds.maximum)

    def outline_call_target_intervals(self, first: int, last: int) -> tuple[tuple[int, int], ...]:
        bounds = self.jump_displacement_range()
        return ((max(0, first + bounds.minimum), min(ADDRESS_MASK & ~3, last + bounds.maximum)),)

    def is_call_outlinable(self, instruction: Instruction) -> bool:
        if (
            instruction.context_dependent or instruction.type not in _STRAIGHT
            or instruction.flows_to != [Address.absolute(instruction.address + 4)]
            or not _OUTLINE_READS.issuperset(instruction.depends_on)
            or not _OUTLINE_WRITES.issuperset(instruction.modifies)
        ):
            return False
        if instruction.type is InstructionType.NOP:
            return True
        word = int.from_bytes(instruction.original_data, "little")
        # Only nontrapping integer data-processing forms with modeled operands.
        return (
            word & 0x1F800000 in (0x11000000, 0x12000000, 0x12800000, 0x13000000, 0x13800000)
            or word & 0x1F000000 in (0x0A000000, 0x0B000000)
            or word & 0x1FE00000 in (0x1A000000, 0x1A800000, 0x1AC00000)
            or word & 0x1F000000 == 0x1B000000
        )

    def add_extra_stack_space(self, instruction: Instruction, pointer_size: int) -> Instruction:
        return instruction

    def _valid_outline_context(self, function: Function, by_address: dict[int, Instruction]) -> bool:
        moves = _WideMoves()
        limit = function.start_address + function.length
        for item in by_address.values():
            if (item.context_dependent
                    or _SYSTEM in item.depends_on or _SYSTEM in item.modifies
                    or _RESERVATION in item.depends_on
                    or _RESERVATION in item.modifies and item.type not in _CALLS):
                return False
            # A BL into the interior can materialize the link as data.
            if item.type is InstructionType.CALL and function.start_address < item.flows_to[0].value < limit:
                return False
            word = int.from_bytes(item.original_data, "little")
            if item.type is InstructionType.PC_RELATIVE:
                # ADRP needs its consumers to recover the final address.
                if data_immediate(word) is not ADR or function.start_address <= ADR.target(word, item.address) < limit:
                    return False
            moves.record(item.address, word)
        interior = set(by_address) - {function.start_address}
        if next(moves.references(interior), None) is not None:
            return False
        return True

    def _link_is_dead(self, instruction: Instruction) -> bool | None:
        if _LINK in instruction.depends_on:
            return False
        if instruction.type is InstructionType.RET or instruction.type in _CALLS:
            return True
        if _LINK in instruction.modifies:
            insn = self._decode(instruction.original_data, instruction.address)
            if insn.id in (aarch64.AARCH64_INS_LDP, aarch64.AARCH64_INS_LDR, aarch64.AARCH64_INS_MOVZ,
                           aarch64.AARCH64_INS_MOVN) or insn.alias_id == aarch64.AARCH64_INS_ALIAS_MOV:
                return True
        return None

    def _relocated_bytes(self, instruction: Instruction, address: int) -> bytes:
        check_address(address)
        if instruction.length != 4 or len(instruction.original_data) != 4:
            raise ValueError("AArch64 instructions are 4 bytes wide")
        if address == instruction.address:
            return instruction.original_data
        if instruction.context_dependent and not _movable_in_context(
            self._decode(instruction.original_data, instruction.address)
        ):
            raise ValueError("AArch64 instruction requires its original execution context")
        word = int.from_bytes(instruction.original_data, "little")
        if instruction.type is InstructionType.OUTLINE_RESULT_CALL and not instruction.flows_to:
            return instruction.original_data
        immediate = branch_immediate(word) or data_immediate(word)
        if immediate is not None:
            target = immediate.target(word, instruction.address)
            # BL .+4 exposes the calling PC through X30. Creating it would
            # also make a normal return jump back into the callee.
            if instruction.type is InstructionType.CALL and target in (
                (instruction.address + 4) & ADDRESS_MASK, (address + 4) & ADDRESS_MASK,
            ):
                raise ValueError("cannot move a BL to or from its continuation")
            if immediate is ADR and not target & 4095:
                # Prefer ADRP to an absolute constant whenever ADR loses reach.
                reach = ADR.displacement_range
                if not reach.minimum <= ADR.wrapped_offset(address, target) <= reach.maximum:
                    immediate = ADRP
                    word |= 0x80000000
            try:
                word = immediate.encode(word, address, target,
                                        wrap=instruction.type is not InstructionType.OUTLINE_RESULT_CALL)
            except ValueError:
                if not instruction.fixed_load_address or (constant := address_constant(word, target)) is None:
                    raise
                word = constant
        elif instruction.type is InstructionType.PC_RELATIVE:
            raise ValueError("unsupported AArch64 PC-relative instruction")
        return word.to_bytes(4, "little")

    def relocate_instruction(self, instruction: Instruction, new_base_address: int) -> Instruction:
        raw = self._relocated_bytes(instruction, new_base_address)
        if new_base_address == instruction.address:
            return replace(instruction, flows_from=[])
        if instruction.type is InstructionType.OUTLINE_RESULT_CALL:
            flows = list(self._flow(self._decode(raw, new_base_address)).flows_to) if instruction.flows_to else []
            return replace(instruction, original_data=raw, address=new_base_address, flows_from=[], flows_to=flows)
        return self._instruction(self._decode(raw, new_base_address),
                                 fixed_load_address=instruction.fixed_load_address)

    def set_instruction_target(self, instruction: Instruction, new_target_address: Address) -> Instruction:
        word = int.from_bytes(instruction.original_data, "little")
        immediate = branch_immediate(word)
        if immediate is None or new_target_address.kind is not AddressKind.ABSOLUTE or instruction.context_dependent:
            raise ValueError("expected an absolute target and a direct AArch64 branch or call")
        check_address(instruction.address)
        check_address(new_target_address.value)
        encoded = immediate.encode(word, instruction.address, new_target_address.value,
                                   wrap=instruction.type is not InstructionType.OUTLINE_RESULT_CALL)
        raw = encoded.to_bytes(4, "little")
        decoded = self._decode(raw, instruction.address)
        if instruction.type is InstructionType.OUTLINE_RESULT_CALL:
            return replace(instruction, original_data=raw, flows_from=[], flows_to=list(self._flow(decoded).flows_to))
        return self._instruction(decoded)

    def can_encode(self, instruction: Instruction, address: int) -> bool:
        try:
            self.required_length(instruction, address)
        except ValueError:
            return False
        return True

    def required_length(self, instruction: Instruction, address: int) -> int:
        return len(self._relocated_bytes(instruction, address))

    def try_interpret_as_pointer(self, binary: Binary, offset: int) -> set[Address]:
        pointers = set()
        for size in (8, 4):
            try:
                value = int.from_bytes(binary.read(offset, size), "little")
            except ValueError:
                continue
            pointers.add(Address.absolute(value))
        return pointers

    def device(self, binary: Binary) -> gpu.Device | None:
        if not hasattr(binary, "mapped_segments") or not gpu.available():
            return None
        revision = binary.image_revision()
        cached = self._gpu_image
        if cached is not None and cached[0] is binary and cached[1] == revision and cached[2] == gpu.backend_name():
            return cached[3]
        device = None
        try:
            device = gpu.Device.from_nonoverlapping_image(binary)
        except gpu.BackendError as exc:
            gpu.fail_on_fallback(exc)
        self._gpu_image = (binary, revision, gpu.backend_name(), device)
        return device

    def _gpu_failed(self, binary: Binary, error: gpu.BackendError) -> None:
        self._gpu_image = (binary, binary.image_revision(), gpu.backend_name(), None)
        gpu.fail_on_fallback(error)

    def _range_device(self, binary: Binary, start: int, end: int) -> gpu.Device | None:
        return self.device(binary) if 0 <= start < end <= (1 << 63) - 8 else None

    def _decoded_range(
        self, binary: Binary, start: int, end: int, *, control_only: bool,
    ) -> Iterator[DecodedFlow]:
        device = self._range_device(binary, start, end)
        if device is not None:
            while start < end:
                stop = min(start + self._RANGE_CHUNK, end)
                aligned = (start + 3) & ~3
                count = (stop - aligned + 3) // 4
                try:
                    rows = device.decode_a64(aligned, count) if count else b""
                except gpu.BackendError as exc:
                    self._gpu_failed(binary, exc)
                    break
                for index, (word, kind, target) in enumerate(_GPU_ROW.iter_unpack(rows)):
                    if kind == _UNMAPPED:
                        continue
                    if control_only and kind < _BRANCH and not (kind == _DEFER and _may_have_control_flow(word)):
                        continue
                    address = aligned + 4 * index
                    flow = self._batch_flow(address, word, kind, target)
                    if flow is not None and (not control_only or flow.type not in _STRAIGHT):
                        yield flow
                start = stop
        for address, word in _words(binary, start, end):
            if not control_only or _may_have_control_flow(word):
                flow = self._batch_flow(address, word, _DEFER, 0)
                if flow is not None and (not control_only or flow.type not in _STRAIGHT):
                    yield flow

    def _batch_flow(self, address: int, word: int, kind: int, target: int) -> DecodedFlow | None:
        next_address = Address.absolute((address + 4) & ADDRESS_MASK)
        if kind == _ARITHMETIC:
            return DecodedFlow(address, 4, InstructionType.ARITHMETIC, (next_address,))
        if kind == _NOP:
            return DecodedFlow(address, 4, InstructionType.NOP, (next_address,))
        try:
            decoded = self._decode(word.to_bytes(4, "little"), address)
        except ValueError:
            return None
        if kind >= _BRANCH:
            instruction_type = InstructionType.CALL if kind == _CALL else InstructionType.BRANCH
            flows = (Address.absolute(target),)
            if kind != _BRANCH:
                flows += (next_address,)
            return DecodedFlow(address, 4, instruction_type, flows)
        return self._flow(decoded)

    def decode_range(self, binary: Binary, start: int, end: int) -> Iterator[DecodedFlow | None]:
        for flow in self._decoded_range(binary, start, end, control_only=False):
            for _ in range(start, flow.address):
                yield None
            yield flow
            start = flow.address + 1
        for _ in range(start, end):
            yield None

    def decode_control_flow_range(self, binary: Binary, start: int, end: int) -> Iterator[DecodedFlow]:
        yield from self._decoded_range(binary, start, end, control_only=True)

    def iter_pointer_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        if not targets:
            return
        device = self._range_device(binary, start, end)
        if device is not None:
            entries = frozenset(targets)
            while start < end:
                count = min(self._RANGE_CHUNK, end - start)
                try:
                    hits = device.scan_pointers(start, count, entries, pointer_size=8)
                except gpu.BackendError as exc:
                    self._gpu_failed(binary, exc)
                    break
                yield from sorted(hits)
                start += count
        for address in range(start, end):
            matches = sorted(pointer.value for pointer in self.try_interpret_as_pointer(binary, address)
                             if pointer.value in targets)
            for target in matches:
                yield address, target

    def iter_control_flow_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        if not targets:
            return
        device = self._range_device(binary, start, end)
        if device is not None:
            entries = frozenset(targets)
            while start < end:
                count = min(self._RANGE_CHUNK, end - start)
                try:
                    hits = device.scan_a64_flow_candidates(start, count, entries)
                except gpu.BackendError as exc:
                    self._gpu_failed(binary, exc)
                    break
                for address, word in sorted(hits):
                    yield from self._flow_references(address, word, targets)
                start += count
        for address, word in _words(binary, start, end):
            immediate = branch_immediate(word)
            following = address + 4
            if (immediate is not None and (immediate.target(word, address) in targets or following in targets)
                    or following > ADDRESS_MASK and 0 in targets):
                yield from self._flow_references(address, word, targets)

    def _flow_references(self, address: int, word: int, targets: AbstractSet[int]) -> Iterator[tuple[int, int]]:
        flow = self._batch_flow(address, word, _DEFER, 0)
        if flow is None or flow.type in _STRAIGHT:
            return
        # The continuation can wrap to zero or equal the explicit callee.
        if flow.type is InstructionType.CALL:
            if (callee := flow.flows_to[0].value) in targets:
                yield address, callee
        elif flow.type is InstructionType.BRANCH:
            yield from flow.references(targets)

    def iter_literal_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        """Find each aligned word read as data, including the end of a SIMD load."""
        for address, word in _words(binary, start, end):
            span = literal_span(word, address)
            if span is not None:
                for target in _read_words(span, targets):
                    yield address, target

    def iter_address_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
        *, memory_references: set[tuple[int, int]] | None = None,
    ) -> Iterator[tuple[int, int]]:
        pages = defaultdict(list)
        for target in targets:
            pages[target & PAGE_MASK].append(target)
        # Associate page bases with low immediates independently of register
        # allocation and instruction order. A base can feed multiple consumers
        # or be copied across basic blocks.
        page_sources: dict[int, list[int]] = defaultdict(list)
        offsets = set()
        moves = _WideMoves()
        for address, word in chain(_words(binary, start, end), _words(binary, end, end + 4)):
            immediate = data_immediate(word)
            if immediate is ADRP and address < end and word & 31 != 31:
                page = ADRP.target(word, address)
                page_sources[page].append(address)
                if page in targets:
                    yield address, page
            elif immediate in (ADR, LITERAL) and address < end:
                span = literal_span(word, address)
                if span is not None:
                    for target in _read_words(span, targets):
                        if memory_references is not None:
                            memory_references.add((address, target))
                        yield address, target
                else:
                    target = immediate.target(word, address) & ~3
                    if target in targets:
                        yield address, target
            elif word & 0x3F800000 == 0x11000000:  # ADD/SUB (immediate), W or X
                offset = (word >> 10) & 0xFFF
                if word & 0x400000:
                    offset <<= 12
                if word & 0x40000000:
                    offset = -offset
                offsets.add((offset, ADDRESS_MASK if word & 0x80000000 else 0xFFFFFFFF))
            elif (scale := load_store_scale(word)) is not None:
                offset = ((word >> 10) & 0xFFF) << scale
                offsets.add((offset, ADDRESS_MASK))
            else:
                # A relocated ADRP can now be MOVZ, MOVN or ORR from ZR.
                value = moves.record(address, word, include_seed=address < end)
                if value is not None and not value & 4095:
                    page_sources[value].append(address)
        # A scaled load/store or a shifted ADD/SUB can extend beyond one page.
        offsets_by_page = defaultdict(set)
        for offset, mask in offsets:
            offsets_by_page[offset & PAGE_MASK, mask].add(offset & ~PAGE_MASK)
        for page, sources in page_sources.items():
            # A W write zero-extends the 32-bit result, even on a page carry.
            # Both widths can produce the same address below 4 GiB.
            matched = {page}  # The page itself is reported at its defining instruction.
            for (page_offset, mask), lows in offsets_by_page.items():
                for target in pages.get((page + page_offset) & mask, ()):
                    if target & ~PAGE_MASK in lows and target not in matched:
                        matched.add(target)
                        for source in sources:
                            yield source, target
        yield from moves.references(targets)
