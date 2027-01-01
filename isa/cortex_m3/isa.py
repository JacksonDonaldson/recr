"""Thumb-2 decoding, reference recovery, and fixed-width relocation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from functools import cached_property
from heapq import merge
from itertools import chain, pairwise
from struct import Struct
from typing import TYPE_CHECKING, AbstractSet, Iterator, Mapping, Sequence

from capstone import CS_ARCH_ARM, CS_MODE_MCLASS, CS_MODE_THUMB, Cs
from capstone import arm

import gpu
from binary.elf import reference_ranges
from ir import Address, AddressKind, Instruction, InstructionType, JumpRange, StateSpace, StateSpaceKind
from isa.cortex_m3.armv7a_cp14 import cp14_read_changes_state, unindexed_pc, valid_cp14
from isa.cortex_m3.armv7a_system import (
    PROCESSOR_MODES, RFE, SRS, a32_exception_return, cp15_write_effects, user_multiple, valid_cp15,
    valid_fp_status_transfer, valid_status_transfer, word32,
)
from isa.cortex_m3.encoding import (
    B16, B32, BC16, BC32, BL, BLX_REGISTER, CB, JUMP_RANGE, MOV_PC_PC, MOVT, MOVW, address_move, adr_constant, adr_offset,
    branch_encoding, check_address, dcc_literal, encode_pc_data, it_mask, jump, moves_pc, pc_data_offset,
    pc_move_adr, signed_delta,
)
from isa.isa import DecodedFlow, ISA
from isa.link_liveness import LinkRegisterISA, TailOperation, arm_needs_outline_skip

if TYPE_CHECKING:
    from binary.binary import Binary
    from ir import Function
    from isa.cortex_m3.thumbee import ThumbEEISA


_FLAGS = StateSpace(StateSpaceKind.FLAG, "xpsr", 4)
_MEMORY = StateSpace(StateSpaceKind.MEMORY, "mem", 0)
_SYSTEM = StateSpace(StateSpaceKind.REGISTER, "system", 4)
_RESERVATION = StateSpace(StateSpaceKind.REGISTER, "reservation", 4)
_TEST_TARGET = {arm.ARM_INS_TT, arm.ARM_INS_TTT}
_NO_M3_GROUPS = {
    arm.ARM_FEATURE_ISNOTMCLASS, arm.ARM_FEATURE_HASDSP, arm.ARM_FEATURE_HASV8,
    arm.ARM_FEATURE_HASVIRTUALIZATION,
    # HasV8MBaseline also labels v7-M instructions such as MOVW and CBZ.
    arm.ARM_FEATURE_HASV8MMAINLINE, arm.ARM_FEATURE_HASV8_1MMAINLINE,
    arm.ARM_FEATURE_HASTRUSTZONE, arm.ARM_FEATURE_HAS8MSECEXT, arm.ARM_FEATURE_HASACQUIRERELEASE,
    arm.ARM_FEATURE_HASNEON, arm.ARM_FEATURE_HASVFP2, arm.ARM_FEATURE_HASVFP3, arm.ARM_FEATURE_HASVFP4,
    arm.ARM_FEATURE_HASDPVFP, arm.ARM_FEATURE_HASFPARMV8, arm.ARM_FEATURE_HASCRC,
}
_FP_GROUPS = {
    arm.ARM_FEATURE_HASVFP2, arm.ARM_FEATURE_HASVFP3, arm.ARM_FEATURE_HASVFP4,
    arm.ARM_FEATURE_HASDPVFP, arm.ARM_FEATURE_HASFPARMV8, arm.ARM_FEATURE_HASFPREGS,
    arm.ARM_FEATURE_HASFPREGS16, arm.ARM_FEATURE_HASFPREGS64, arm.ARM_FEATURE_HASFP16,
}
_NO_M3_GROUPS.update(_FP_GROUPS)
_FP_STATUS = StateSpace(StateSpaceKind.REGISTER, "fpscr", 4)
_FP_REGS = tuple(StateSpace(StateSpaceKind.REGISTER, f"d{i}", 8) for i in range(32))
_FP_ARGUMENTS = {*_FP_REGS[:8], _FP_STATUS}
_NEON_LOADS = {arm.ARM_INS_VLD1, arm.ARM_INS_VLD2, arm.ARM_INS_VLD3, arm.ARM_INS_VLD4}
_NEON_STORES = {arm.ARM_INS_VST1, arm.ARM_INS_VST2, arm.ARM_INS_VST3, arm.ARM_INS_VST4}
_NEON_LISTS = _NEON_LOADS | _NEON_STORES | {arm.ARM_INS_VTBL, arm.ARM_INS_VTBX}
_FP_MULTIPLE_LOADS = {arm.ARM_INS_VLDMIA, arm.ARM_INS_VLDMDB, arm.ARM_INS_FLDMIAX, arm.ARM_INS_FLDMDBX}
_FP_MULTIPLE_STORES = {arm.ARM_INS_VSTMIA, arm.ARM_INS_VSTMDB, arm.ARM_INS_FSTMIAX, arm.ARM_INS_FSTMDBX}
_FP_MULTIPLE = _FP_MULTIPLE_LOADS | _FP_MULTIPLE_STORES
_EXCEPTIONS = {
    arm.ARM_INS_SVC, arm.ARM_INS_BKPT, arm.ARM_INS_UDF, arm.ARM_INS_HVC, arm.ARM_INS_SMC,
    arm.ARM_INS___BRKDIV0,  # Capstone's ID for the Thumb UDF #249 encoding.
}
_FLAG_READERS = {arm.ARM_INS_ADC, arm.ARM_INS_SBC, arm.ARM_INS_RSC, arm.ARM_INS_RRX, arm.ARM_INS_SEL}
_REGISTER_SHIFTS = {arm.ARM_SFT_ASR_REG, arm.ARM_SFT_LSL_REG, arm.ARM_SFT_LSR_REG, arm.ARM_SFT_ROR_REG}
_COMPARES = {arm.ARM_INS_CMP, arm.ARM_INS_CMN, arm.ARM_INS_TST}
_SATURATES = {arm.ARM_INS_SSAT, arm.ARM_INS_USAT, arm.ARM_INS_SSAT16, arm.ARM_INS_USAT16}
# DDI 0403E.e A7.7 and DDI 0406C.c A8.8. Parallel saturation does not
# set Q, and only the non-halving, non-saturating parallel forms set GE.
_DSP_FLAGS = _SATURATES | {
    arm.ARM_INS_QADD, arm.ARM_INS_QDADD, arm.ARM_INS_QDSUB, arm.ARM_INS_QSUB,
    arm.ARM_INS_SMLABB, arm.ARM_INS_SMLABT, arm.ARM_INS_SMLATB, arm.ARM_INS_SMLATT,
    arm.ARM_INS_SMLAD, arm.ARM_INS_SMLADX, arm.ARM_INS_SMLAWB, arm.ARM_INS_SMLAWT,
    arm.ARM_INS_SMLSD, arm.ARM_INS_SMLSDX, arm.ARM_INS_SMUAD, arm.ARM_INS_SMUADX,
    arm.ARM_INS_SADD16, arm.ARM_INS_SADD8, arm.ARM_INS_SSUB16, arm.ARM_INS_SSUB8,
    arm.ARM_INS_SASX, arm.ARM_INS_SSAX, arm.ARM_INS_UASX, arm.ARM_INS_USAX,
    arm.ARM_INS_UADD16, arm.ARM_INS_UADD8, arm.ARM_INS_USUB16, arm.ARM_INS_USUB8,
}
_LONG_MULTIPLIES = {
    arm.ARM_INS_SMULL, arm.ARM_INS_UMULL, arm.ARM_INS_SMLAL, arm.ARM_INS_UMLAL, arm.ARM_INS_UMAAL,
    arm.ARM_INS_SMLALBB, arm.ARM_INS_SMLALBT, arm.ARM_INS_SMLALTB, arm.ARM_INS_SMLALTT,
    arm.ARM_INS_SMLALD, arm.ARM_INS_SMLALDX, arm.ARM_INS_SMLSLD, arm.ARM_INS_SMLSLDX,
}
_SYSTEM_HINTS = {
    arm.ARM_INS_ALIAS_WFE, arm.ARM_INS_ALIAS_WFI, arm.ARM_INS_ALIAS_SEV, arm.ARM_INS_ALIAS_CSDB,
}
_DIRECT_BRANCHES = {arm.ARM_INS_B, arm.ARM_INS_BL, arm.ARM_INS_CBZ, arm.ARM_INS_CBNZ}
_TABLE_BRANCHES = {arm.ARM_INS_TBB, arm.ARM_INS_TBH}
_EXCLUSIVE_STORES = {
    arm.ARM_INS_STREX, arm.ARM_INS_STREXB, arm.ARM_INS_STREXH, arm.ARM_INS_STREXD,
    arm.ARM_INS_STLEX, arm.ARM_INS_STLEXB, arm.ARM_INS_STLEXH,
}
_SYNCHRONIZATION = _EXCLUSIVE_STORES | {
    arm.ARM_INS_LDREX, arm.ARM_INS_LDREXB, arm.ARM_INS_LDREXH, arm.ARM_INS_LDREXD,
    arm.ARM_INS_LDAEX, arm.ARM_INS_LDAEXB, arm.ARM_INS_LDAEXH,
    arm.ARM_INS_LDA, arm.ARM_INS_LDAB, arm.ARM_INS_LDAH, arm.ARM_INS_STL, arm.ARM_INS_STLB, arm.ARM_INS_STLH,
}
_MULTIPLE = {arm.ARM_INS_LDM, arm.ARM_INS_LDMDB, arm.ARM_INS_STM, arm.ARM_INS_STMDB}
_SINGLE_TRANSFER = {
    arm.ARM_INS_LDR, arm.ARM_INS_LDRB, arm.ARM_INS_LDRH, arm.ARM_INS_LDRSB, arm.ARM_INS_LDRSH,
    arm.ARM_INS_STR, arm.ARM_INS_STRB, arm.ARM_INS_STRH,
}
_SINGLE_WITH_UNPRIVILEGED = _SINGLE_TRANSFER | {
    arm.ARM_INS_LDRT, arm.ARM_INS_LDRBT, arm.ARM_INS_LDRHT, arm.ARM_INS_LDRSBT, arm.ARM_INS_LDRSHT,
    arm.ARM_INS_STRT, arm.ARM_INS_STRBT, arm.ARM_INS_STRHT,
}
_LITERAL_TRANSFERS = _SINGLE_TRANSFER | _FP_MULTIPLE | {
    arm.ARM_INS_LDRD, arm.ARM_INS_STRD, arm.ARM_INS_VLDR, arm.ARM_INS_VSTR,
    arm.ARM_INS_LDC, arm.ARM_INS_STC,
}
_SPECIAL_REGISTER_NUMBERS = {0, 1, 2, 3, 5, 6, 7, 8, 9, 16, 17, 18, 19, 20}
_SP_OR_PC = {arm.ARM_REG_SP, arm.ARM_REG_PC}
_COPROCESSOR = {
    arm.ARM_INS_CDP, arm.ARM_INS_CDP2, arm.ARM_INS_LDC, arm.ARM_INS_LDC2,
    arm.ARM_INS_LDCL, arm.ARM_INS_LDC2L, arm.ARM_INS_STC, arm.ARM_INS_STC2,
    arm.ARM_INS_STCL, arm.ARM_INS_STC2L, arm.ARM_INS_MCR, arm.ARM_INS_MCR2,
    arm.ARM_INS_MCRR, arm.ARM_INS_MCRR2, arm.ARM_INS_MRC, arm.ARM_INS_MRC2,
    arm.ARM_INS_MRRC, arm.ARM_INS_MRRC2,
}
_REGISTERS = {i: StateSpace(StateSpaceKind.REGISTER, f"r{i}", 4) for i in range(13)}
_REGISTERS.update({i: StateSpace(StateSpaceKind.REGISTER, name, 4) for i, name in enumerate(("sp", "lr", "pc"), 13)})
_CALLER_SAVED = {_REGISTERS[i] for i in (0, 1, 2, 3, 12, 14)}
_CALL_INPUTS = {_REGISTERS[i] for i in (0, 1, 2, 3, 13)}
_SP = _REGISTERS[13]
_LR = _REGISTERS[14]
_PC = _REGISTERS[15]
_SG = 0xE97FE97F
# DDI 0406C.c A9.3.1 T1, with the leading halfword in the low 16 bits.
_ENTERX = 0x8F1FF3BF
_LEAVEX = 0x8F0FF3BF
_ADDRESS_MASK = 0xFFFFFFFF
_SCAN_CHUNK = 1 << 18
_WORD = Struct("<I")
_GPU_FLOW = Struct("<III")
# Matches ThumbFlowKind in gpu/kernels.cu.
_GPU_FLOW_TYPES = (
    None, InstructionType.ARITHMETIC, InstructionType.NOP,
    InstructionType.BRANCH, InstructionType.BRANCH, InstructionType.CALL,
)


def _state(insn, reg: int) -> StateSpace:
    name = insn.reg_name(reg)
    aliases = {"sb": "r9", "sl": "r10", "fp": "r11", "ip": "r12"}
    name = aliases.get(name, name)
    if name.startswith(("s", "d")) and name[1:].isdigit():
        return _FP_REGS[int(name[1:]) // (2 if name[0] == "s" else 1)]
    if name.startswith("fpscr"):
        return _FP_STATUS
    if name.startswith("r") and name[1:].isdigit():
        return _REGISTERS[int(name[1:])]
    if name in ("sp", "lr", "pc"):
        return _REGISTERS[("sp", "lr", "pc").index(name) + 13]
    if name in ("apsr", "apsr_nzcv", "cpsr", "spsr", "itstate"):
        return _FLAGS
    return _SYSTEM


def _states(insn, registers: Sequence[int]) -> set[StateSpace]:
    result = set()
    for reg in registers:
        if arm.ARM_REG_Q0 <= reg <= arm.ARM_REG_Q15:
            # A2.6. Every Q register aliases two consecutive D registers.
            low = 2 * (reg - arm.ARM_REG_Q0)
            result.update((_FP_REGS[low], _FP_REGS[low + 1]))
        else:
            result.add(_state(insn, reg))
    return result


def _thumb32_prefix(halfword: int) -> bool:
    return halfword >> 11 >= 0b11101


def _scan_chunks(binary: Binary, start: int, end: int) -> Iterator[tuple[int, int, bytes]]:
    for address in range(start, end, _SCAN_CHUNK):
        stop = min(address + _SCAN_CHUNK, end)
        try:
            data = binary.read(address, stop - address)
        except ValueError:
            data = b""
        yield address, stop, data


def _scan_halfwords(binary: Binary, start: int, end: int) -> Iterator[tuple[int, int, int]]:
    for start, stop, data in _scan_chunks(binary, max(0, start), min(end, 1 << 32)):
        bulk_end = max(start, start + len(data) - 3)
        for address in range(start + (start & 1), bulk_end, 2):
            word, = _WORD.unpack_from(data, address - start)
            if _thumb32_prefix(word & 0xFFFF):
                yield address, word, 4
            else:
                yield address, word & 0xFFFF, 2
        for address in range(bulk_end + (bulk_end & 1), stop, 2):
            try:
                raw = binary.read(address, 2)
                if _thumb32_prefix(int.from_bytes(raw, "little")):
                    if address > _ADDRESS_MASK - 3:
                        continue
                    raw += binary.read(address + 2, 2)
            except ValueError:
                continue
            yield address, int.from_bytes(raw, "little"), len(raw)


def _is_return(insn) -> bool:
    operands = insn.operands
    if insn.id in RFE or insn.id == arm.ARM_INS_SUBS:  # T32 SUBS PC,LR,#imm, including ERET
        return True
    if insn.id == arm.ARM_INS_BX:
        return operands[0].reg == arm.ARM_REG_LR
    if insn.id == arm.ARM_INS_MOV:
        return operands[0].reg == arm.ARM_REG_PC and operands[1].reg == arm.ARM_REG_LR
    if insn.id == arm.ARM_INS_POP or insn.alias_id == arm.ARM_INS_ALIAS_POP:
        return any(op.reg == arm.ARM_REG_PC for op in operands)
    if insn.id == arm.ARM_INS_LDR and len(operands) >= 2 and operands[0].reg == arm.ARM_REG_PC:
        return insn.writeback and operands[1].type == arm.ARM_OP_MEM and operands[1].mem.base == arm.ARM_REG_SP
    return False


def _valid_cps(data: bytes, *, thumb: bool, m_class: bool) -> bool:
    """Check CPS operands after opcode selection (DDI 0406C.c B9.3.1–2)."""
    if len(data) == 2:
        return 1 <= data[0] & 7 <= (3 if m_class else 7)
    if m_class:
        return False
    word = int.from_bytes(data, "little")
    if thumb:
        imod, change_mode = (word >> 25) & 3, bool(word & (1 << 24))
        mode, mask = (word >> 16) & 31, (word >> 21) & 7
    else:
        imod, change_mode = (word >> 18) & 3, bool(word & (1 << 17))
        mode, mask = word & 31, (word >> 6) & 7
    if change_mode and mode not in PROCESSOR_MODES:
        return False
    return ((change_mode or mode == 0) and imod != 1 and (change_mode or imod != 0)
            and bool(mask) == (imod >= 2))


def _fp_instruction(insn) -> bool:
    # The deprecated FLDMX and FSTMX listings retain their pre-UAL names.
    return insn.mnemonic.startswith("v") or insn.id in _FP_MULTIPLE


def _fp_list_bytes(word: int) -> int:
    # DDI 0406C.c A8.8.50, .332 and .412. For a doubleword list the
    # odd low bit counts toward writeback but transfers no extra word.
    return 4 * (word & (0xFE if word & 0x100 else 0xFF))


def _valid_single_transfer(insn, thumb: bool) -> bool:
    """DDI 0406C.c A8.8.62–92, .203–209, .216–220. Include single-register PUSH and POP."""
    word = word32(insn.bytes, thumb)
    base, data = (word >> 16) & 15, (word >> 12) & 15
    # The aliases can omit the SP base from the operand list.
    if insn.writeback and base in (15, data):
        return False
    if thumb:
        return (insn.id == arm.ARM_INS_LDR or data not in (13, 15)
                or insn.id == arm.ARM_INS_STR and data == 13)
    if data == 15 and insn.id not in (arm.ARM_INS_LDR, arm.ARM_INS_STR, arm.ARM_INS_STRT):
        return False
    if word & 0x04000000:  # Word and byte transfers use bit 25 for register offsets.
        return not word & 0x02000000 or word & 15 != 15
    # The split encoding uses bit 22 for immediate offsets. In the register
    # form bits 11:8 are reserved and Rm cannot be PC.
    return bool(word & 0x400000) or not word & 0xF00 and word & 15 != 15


def _valid_common_operands(insn, *, thumb: bool, m_class: bool, v8m: bool = False) -> bool:
    if insn.size == 4:
        word = word32(insn.bytes, thumb)
        # T32 data processing (shifted register) reserves bit 15,
        # including the compare and move aliases.
        if thumb and word & 0xFE008000 == 0xEA008000:
            return False
        # ThumbExpandImm_C forbids a replicated zero byte (imm12
        # 0x100, 0x200 or 0x300). A plain zero is valid.
        if thumb and word & 0xFE00C0FF == 0xF0000000 and word & 0x3000:
            return False
        if thumb and word & 0xFFEF70F0 == 0xEA4F0000:
            # MOV (register) T3 permits one SP only when S is clear.
            d, m = (word >> 8) & 15, word & 15
            if word & 0x100000:
                return d not in (13, 15) and m not in (13, 15)
            return d != 15 and m != 15 and not (d == m == 13)
        # DDI 0403E.e A2.6, 0406C.c A2.9 and 0553A.e B3.35. Later
        # architectures reuse reserved CP8/9/12/13, e.g. for VLDR.16.
        # Neither A32 SVC nor the EF/FF Thumb SIMD space is a CP transfer.
        if word & 0x0F000000 in (0x0C000000, 0x0D000000, 0x0E000000):
            if (word >> 8) & 15 not in (10, 11) and insn.id not in _COPROCESSOR:
                return False
    if insn.size == 4 and insn.id in _SINGLE_WITH_UNPRIVILEGED:
        return _valid_single_transfer(insn, thumb)
    if v8m and insn.id in (arm.ARM_INS_BX, arm.ARM_INS_BLX):
        # DDI 0553A.e C2.4.22–23 excludes SP and PC in the register forms.
        return insn.operands[0].type == arm.ARM_OP_REG and insn.operands[0].reg not in _SP_OR_PC
    if insn.id == arm.ARM_INS_CPS:
        return _valid_cps(insn.bytes, thumb=thumb, m_class=m_class)
    if insn.id in RFE:
        # B9.3.13–14, D16.2.1. Capstone accepts reserved RFE and SMC bits.
        word = word32(insn.bytes, thumb)
        return not m_class and (word >> 16) & 15 != 15 and word & 0xFFFF == (0xC000 if thumb else 0x0A00)
    if insn.id == arm.ARM_INS_SMC:
        return not m_class and (not thumb or not word32(insn.bytes, thumb) & 0xFFF)
    if insn.id in SRS:
        # B9.3.15–16. The target must select a real mode other than Hyp.
        mode = word32(insn.bytes, thumb) & 31
        return not m_class and mode in PROCESSOR_MODES and mode != 26
    if insn.id in (arm.ARM_INS_MRS, arm.ARM_INS_MSR) and not m_class:
        return valid_status_transfer(insn, thumb)
    if insn.id in (arm.ARM_INS_VMRS, arm.ARM_INS_VMSR):
        return valid_fp_status_transfer(insn, thumb, m_class)
    if insn.id == arm.ARM_INS_BXJ:
        return not m_class and insn.operands[0].reg not in (_SP_OR_PC if thumb else {arm.ARM_REG_PC})
    if insn.id == arm.ARM_INS_PLDW:
        mem = insn.operands[0].mem
        # DDI 0553A.e C2.4.107–108 adds the W=1 hint in the Main Extension.
        return ((not m_class or v8m) and mem.base != arm.ARM_REG_PC
                and mem.index not in (_SP_OR_PC if thumb else {arm.ARM_REG_PC}))
    if insn.id in _SYNCHRONIZATION:
        # DDI 0406C.c A8.8.75–78, .212–215 and DDI 0553A.e C2.4.42–47,
        # .175–180. Capstone checks A32 pair alignment and supplies both
        # registers. T32 STREXD can store the same register twice.
        *registers, address = insn.operands
        forbidden = _SP_OR_PC if thumb else {arm.ARM_REG_PC}
        if address.mem.base == arm.ARM_REG_PC or any(op.reg in forbidden for op in registers):
            return False
        if insn.id in _EXCLUSIVE_STORES:
            status, *sources = registers
            return status.reg != address.mem.base and all(status.reg != op.reg for op in sources)
        return insn.id != arm.ARM_INS_LDREXD or registers[0].reg != registers[1].reg
    if insn.id in _LONG_MULTIPLIES:
        # A8.8.178–180, .183, .189, .255–257. Capstone already checks
        # Thumb SP operands, but accepts overlapping outputs in both states.
        low, high, *sources = insn.operands
        return low.reg != high.reg and all(op.reg != arm.ARM_REG_PC for op in (low, high, *sources))
    if insn.id in _COPROCESSOR:
        return not m_class and (valid_cp15(insn, thumb) or valid_cp14(insn, thumb))
    if insn.id in _FP_MULTIPLE:
        # VLDM/VSTM allow PC only for A32 increment-after without writeback.
        word = word32(insn.bytes, thumb)
        if (word >> 16) & 15 == 15 and (thumb or insn.writeback):
            return False
        if word & 0x101 == 0x101:  # Deprecated FLDMX/FSTMX cannot reach D16.
            first = ((word >> 18) & 16) | ((word >> 12) & 15)
            return first + _fp_list_bytes(word) // 8 <= 16
        return True
    if insn.id in _NEON_LISTS:
        # A8.8.320–331, .404–411 and .419. An overflowing list can
        # appear as D31 followed by D0 or by unrelated system registers.
        operands = insn.operands
        if insn.id in (arm.ARM_INS_VTBL, arm.ARM_INS_VTBX):
            registers = operands[1:-1]
        else:
            registers, address = operands[:-1], operands[-1]
            if address.mem.base == arm.ARM_REG_PC:
                return False
        return (registers[-1].reg <= arm.ARM_REG_D31
                and all(left.reg < right.reg for left, right in pairwise(registers)))
    if insn.id in (arm.ARM_INS_VMOV, arm.ARM_INS_VDUP):
        # A8.8.314, .341–345. Core registers exclude PC, plus SP in T32.
        word = word32(insn.bytes, thumb)
        if word & 0x0FF00000 == 0x0C500000 and (word >> 12) & 15 == (word >> 16) & 15:
            return False  # VMOV with two core destinations requires Rt != Rt2.
        forbidden = _SP_OR_PC if thumb else {arm.ARM_REG_PC}
        return all(op.reg not in forbidden for op in insn.operands if op.type == arm.ARM_OP_REG)
    return True


def _valid_operands(insn, *, m_class: bool) -> bool:
    """Check Thumb operand constraints Capstone leaves to the caller."""
    kind, operands = insn.id, insn.operands
    if kind == arm.ARM_INS_BLX:
        return operands[0].type == arm.ARM_OP_REG and operands[0].reg != arm.ARM_REG_PC
    if insn.size == 4 and kind in (arm.ARM_INS_ADD, arm.ARM_INS_SUB):
        word = word32(insn.bytes, True)
        if word & 0xFFEF0F00 in (0xEB0D0D00, 0xEBAD0D00):
            # ADD/SUB SP,SP,Rm admits only LSL #0..3.
            return not word & 0x7030
    if kind == arm.ARM_INS_IT:
        condition, mask = divmod(insn.bytes[0], 16)
        return condition < 14 or condition == 14 and mask.bit_count() == 1
    if kind == arm.ARM_INS_ADD and insn.size == 2:
        return not all(op.type == arm.ARM_OP_REG and op.reg == arm.ARM_REG_PC for op in operands[:2])
    if kind == arm.ARM_INS_MOVT or (
        insn.size == 4 and int.from_bytes(insn.bytes[:2], "little") & 0xFBF0 == MOVW
    ):
        return operands[0].reg not in _SP_OR_PC
    if kind == arm.ARM_INS_VSTR:
        return insn.bytes[0] & 15 != 15  # A8.8.413 permits PC only in A32.
    if kind in (arm.ARM_INS_LDRD, arm.ARM_INS_STRD):
        left, right, address = operands[:3]
        return (
            (left.reg != right.reg if kind == arm.ARM_INS_LDRD else address.mem.base != arm.ARM_REG_PC)
            and not _SP_OR_PC.intersection((left.reg, right.reg))
            and (not insn.writeback or address.mem.base not in (left.reg, right.reg, arm.ARM_REG_PC))
        )
    if kind in _MULTIPLE and insn.size == 4:
        # The PUSH/POP aliases omit SP from their operand list.
        base = insn.bytes[0] & 15
        registers = int.from_bytes(insn.bytes[2:], "little")
        return (
            base != 15 and registers.bit_count() >= 2 and not registers & (1 << 13)
            and (not insn.writeback or not registers & (1 << base))
            and registers & 0xC000 != 0xC000
        )
    if kind in (arm.ARM_INS_UBFX, arm.ARM_INS_SBFX):
        return operands[2].imm + operands[3].imm <= 32
    if kind in (arm.ARM_INS_BFI, arm.ARM_INS_BFC):
        # The encoded most-significant bit must be at or above the LSB.
        lsb = ((insn.bytes[3] >> 4) & 7) * 4 + (insn.bytes[2] >> 6)
        return lsb <= insn.bytes[2] & 31
    if m_class and kind in (arm.ARM_INS_MRS, arm.ARM_INS_MSR):
        return insn.bytes[2] in _SPECIAL_REGISTER_NUMBERS
    if kind in _TEST_TARGET:
        return operands[0].reg not in _SP_OR_PC and operands[1].reg != arm.ARM_REG_PC
    if kind in _TABLE_BRANCHES:
        return operands[0].mem.index not in _SP_OR_PC
    return kind != arm.ARM_INS_SG


def _a_profile_effects(
    insn, thumb: bool, flow: DecodedFlow, depends: set[StateSpace], modifies: set[StateSpace],
) -> bool:
    """Add banked and system state and report changes to the sequential execution context."""
    if insn.id in _COPROCESSOR:
        depends.add(_SYSTEM)
        word = word32(insn.bytes, thumb)
        if (word >> 8) & 15 == 14:
            if insn.id in (arm.ARM_INS_LDC, arm.ARM_INS_STC):
                # C8.3.3–4. Both update DCC status. Capstone interchanges
                # unindexed and post-indexed writeback, so use W directly.
                modifies.add(_SYSTEM)
                (depends if insn.id == arm.ARM_INS_LDC else modifies).add(_MEMORY)
                base = _REGISTERS[(word >> 16) & 15]
                if word & 0x200000:
                    modifies.add(base)
                else:
                    modifies.discard(base)
            elif insn.id == arm.ARM_INS_MCR or insn.id == arm.ARM_INS_MRC and cp14_read_changes_state(word):
                modifies.add(_SYSTEM)
            if _FLAGS in modifies:
                depends.add(_FLAGS)  # MRC APSR_nzcv preserves the remaining flags.
            return False
        if insn.id in (arm.ARM_INS_MCR, arm.ARM_INS_MCRR):
            modifies.add(_SYSTEM)
            orders_memory, changes_fetch = cp15_write_effects(insn, thumb)
            if orders_memory:
                depends.add(_MEMORY)
                modifies.add(_MEMORY)
            return changes_fetch
    elif insn.id in (arm.ARM_INS_MRS, arm.ARM_INS_MSR):
        write = insn.id == arm.ARM_INS_MSR
        if insn.group(arm.ARM_FEATURE_HASVIRTUALIZATION):
            # The explicit bank belongs to a different mode (B9.2).
            depends.add(_SYSTEM)
            if write:
                modifies.add(_SYSTEM)
            return False
        word = word32(insn.bytes, thumb)
        saved = (word >> (20 if thumb else 22)) & 1
        control = (word >> (8 if thumb else 16)) & 3
        depends.add(_FLAGS)
        if write:
            modifies.add(_FLAGS)
        # B9.3.8. The encoding also spelled MRS APSR can read the
        # privileged CPSR control fields, including E, I and F.
        if not write or saved or control:
            depends.add(_SYSTEM)
            if write:
                modifies.add(_SYSTEM)
        return write and not saved and bool(control & 1)  # CPSR.M can switch the active bank.
    elif insn.id == arm.ARM_INS_VMSR and (word32(insn.bytes, thumb) >> 16) & 15 != 1:
        depends.add(_SYSTEM)
        if (word32(insn.bytes, thumb) >> 16) & 15 == 0:
            modifies.discard(_SYSTEM)  # FPSID is read-only (B9.3.22).
    elif insn.id in SRS:
        # B9.3.15–16. SP is banked and can alias this mode's SP. Decoders
        # disagree about implicit SP effects, so use W from the instruction.
        depends.update((_LR, _SP, _FLAGS, _SYSTEM))
        modifies.discard(_SP)
        modifies.add(_MEMORY)
        if word32(insn.bytes, thumb) & 0x200000:
            modifies.update((_SP, _SYSTEM))
    elif insn.id == arm.ARM_INS_BXJ:
        depends.update((_FLAGS, _SYSTEM))
        modifies.update((_FLAGS, _SYSTEM))
    elif flow.type == InstructionType.RET:
        word = word32(insn.bytes, thumb)
        if insn.id in RFE or insn.id in (arm.ARM_INS_SUBS, arm.ARM_INS_ERET) or (
                not thumb and a32_exception_return(word)):
            # B9.3.3, .5, .13 and .19–20 restore CPSR with the return PC.
            depends.update((_FLAGS, _SYSTEM))
            modifies.update((_FLAGS, _SYSTEM))
            if insn.id in RFE:
                depends.add(_MEMORY)
                if word & 0x200000:
                    modifies.add(_REGISTERS[(word >> 16) & 15])
            elif insn.id in (arm.ARM_INS_SUBS, arm.ARM_INS_ERET):
                depends.add(_LR)  # ERET uses ELR_hyp in Hyp and LR in PL1.
    elif not thumb and user_multiple(int.from_bytes(insn.bytes, "little")):
        depends.add(_SYSTEM)
        if _MEMORY in depends:
            modifies.add(_SYSTEM)  # LDM into the User bank (B9.3.6).
    return False


class ArmISA(LinkRegisterISA):
    """Shared ARM state and Thumb-2 operations."""

    thumb = True
    m_class = True
    excluded = _NO_M3_GROUPS
    architecture = "ARMv7-M"
    pointer_size = 4
    track_interior_references = True
    supports_outlining = True
    _RANGE_CHUNK = _SCAN_CHUNK
    _VULKAN_MIN_BYTES = 4096

    def __init__(self) -> None:
        self._decoder = self._new_decoder()
        self._gpu_image: tuple[Binary, int, str, gpu.Device | None] | None = None
        self._pointer_targets: tuple[frozenset[int], frozenset[int]] | None = None

    @staticmethod
    def accesses_system_state(instruction: Instruction) -> bool:
        return _SYSTEM in instruction.depends_on or _SYSTEM in instruction.modifies

    @classmethod
    def _new_decoder(cls) -> Cs:
        decoder = Cs(CS_ARCH_ARM, CS_MODE_THUMB | (CS_MODE_MCLASS if cls.m_class else 0))
        decoder.detail = True
        return decoder

    def _decode(self, data: bytes, address: int):
        if len(data) >= 2:
            length = 4 if _thumb32_prefix(int.from_bytes(data[:2], "little")) else 2
            if len(data) >= length:
                # An IT decode mutates the handle. The uplifter applies IT context after decoding.
                word = int.from_bytes(data[:length], "little")
                if self.name == "cortex_m33" and word == _SG:
                    # The profile assumes Non-secure code memory (DDI 0553A.e).
                    return Instruction(data[:4], InstructionType.NOP, 4, address,
                                       flows_to=[Address.absolute((address + 4) & _ADDRESS_MASK)])
                if not self.m_class and word == 0x4778:  # BX PC enters ARM state.
                    if address & 3:
                        raise ValueError(f"unaligned Thumb BX PC at {address:#x}")
                    return Instruction(data[:2], InstructionType.BRANCH, 2, address,
                                       flows_to=[Address.absolute((address + 4) & _ADDRESS_MASK)],
                                       depends_on=[_PC], modifies=[_PC], context_dependent=True)
                if not self.m_class and word in (_ENTERX, _LEAVEX):
                    # Capstone omits these two instructions available in ordinary Thumb state.
                    following = Address.absolute((address + 4) & _ADDRESS_MASK)
                    if word == _LEAVEX:
                        return Instruction(data[:4], InstructionType.NOP, 4, address, flows_to=[following])
                    return Instruction(
                        data[:4], InstructionType.BRANCH, 4, address, flows_to=[following],
                        depends_on=[_PC, _SYSTEM, _FLAGS], modifies=[_PC, _SYSTEM, _FLAGS], context_dependent=True,
                    )
                decoder = self._new_decoder() if it_mask(word, length) else self._decoder
                insn = next(decoder.disasm(data[:length], address, 1), None)
                # Whole-image scans also encounter VPT/VPST encodings in
                # data. Their predicate must not affect the next address.
                if insn is not None and insn.id in (arm.ARM_INS_VPT, arm.ARM_INS_VPST):
                    self._decoder = self._new_decoder()
                if (
                    insn is not None and insn.size == length
                    # Capstone flags pre-indexed SP even when both transferred
                    # registers are valid. Check these operands below.
                    and (not insn.illegal or insn.id in (arm.ARM_INS_LDRD, arm.ARM_INS_STRD)
                         and word & 0xFF6F == 0xE96D)
                    and _valid_common_operands(insn, thumb=True, m_class=self.m_class, v8m=self.name == "cortex_m33")
                    # DDI 0553A.e C2.4.213. Capstone groups TT/TTT with
                    # TTA/TTAT, but only the alternate domain needs Secure state.
                    and (not self.excluded.intersection(insn.groups)
                         or self.name == "cortex_m33" and insn.id in _TEST_TARGET)
                ):
                    if insn.id == arm.ARM_INS_BLX and insn.operands[0].type != arm.ARM_OP_REG:
                        if not self.m_class:
                            return insn
                        raise ValueError(f"{self.architecture} cannot switch to ARM state at {address:#x}")
                    if _fp_instruction(insn) and (
                        self.name == "cortex_m3"
                        or not (_FP_GROUPS.intersection(insn.groups) or insn.group(arm.ARM_FEATURE_HASNEON))
                        or self.name in ("cortex_m4", "cortex_m33") and ".f64" in insn.mnemonic
                        or self.m_class and any(arm.ARM_REG_D16 <= r <= arm.ARM_REG_D31
                                                 for r in chain(*insn.regs_access()))
                    ):
                        raise ValueError(f"invalid {self.architecture} FP instruction at {address:#x}")
                    if (self.name == "cortex_m33" and insn.id in (arm.ARM_INS_MRS, arm.ARM_INS_MSR)
                            and insn.bytes[2] in (10, 11)):  # MSPLIM and PSPLIM
                        return insn
                    if _valid_operands(insn, m_class=self.m_class):
                        return insn
        raise ValueError(f"invalid or truncated {self.architecture} instruction at {address:#x}")

    def _read(self, binary: Binary, address: int):
        check_address(address)
        data = binary.read(address, 2)
        if _thumb32_prefix(int.from_bytes(data, "little")) and address <= 0xFFFFFFFC:
            data += binary.read(address + 2, 2)
        return self._decode(data, address)

    @staticmethod
    def _flow(insn) -> DecodedFlow:
        if isinstance(insn, Instruction):
            return DecodedFlow(insn.address, insn.length, insn.type, tuple(insn.flows_to))
        address = insn.address
        next_address = Address.absolute((address + insn.size) & 0xFFFFFFFF)
        word = int.from_bytes(insn.bytes, "little")
        branch = branch_encoding(word, insn.size)
        kind = InstructionType.ARITHMETIC
        if branch is MOV_PC_PC or branch is not None and insn.id in _DIRECT_BRANCHES:
            target = Address.absolute((address + 4 + branch.displacement(word)) & 0xFFFFFFFF)
            if insn.id == arm.ARM_INS_BL:
                kind, flows = InstructionType.CALL, (target, next_address)
            else:
                kind = InstructionType.BRANCH
                flows = (target, next_address) if branch in (BC16, BC32, CB) else (target,)
        elif insn.id == arm.ARM_INS_BLX and insn.operands[0].type == arm.ARM_OP_IMM:
            kind = InstructionType.CALL
            flows = (Address.absolute(insn.operands[0].imm & _ADDRESS_MASK), next_address)
        elif insn.id == arm.ARM_INS_BLX or insn.id in _EXCEPTIONS:
            kind, flows = InstructionType.CALL_INDIRECT, (Address.unknown_nonlocal(), next_address)
        elif _is_return(insn):
            kind, flows = InstructionType.RET, ()
        elif insn.group(arm.ARM_GRP_JUMP) or arm.ARM_REG_PC in insn.regs_access()[1]:
            kind, flows = InstructionType.BRANCH, (Address.unknown_local(),)
        else:
            flows = (next_address,)
            if insn.alias_id == arm.ARM_INS_ALIAS_NOP:
                kind = InstructionType.NOP
            elif pc_data_offset(word, insn.size) is not None or arm.ARM_REG_PC in insn.regs_access()[0]:
                kind = InstructionType.PC_RELATIVE
        return DecodedFlow(address, insn.size, kind, flows)

    def decode_flows(self, binary: Binary, address: int) -> DecodedFlow:
        return self._flow(self._read(binary, address))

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

    def _scan_device(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int] | None = None,
    ) -> gpu.Device | None:
        if not 0 <= start < end <= 1 << 32:
            return None
        # For small ranges, dispatch and preparing a target table can each
        # cost more than reading the range directly.
        if gpu.backend_name() == "vulkan" and not gpu.scan_required():
            if end - start < self._VULKAN_MIN_BYTES or targets is not None and end - start < len(targets):
                return None
        return self.device(binary)

    def _gpu_flow(self, address: int, word: int, info: int, target: int) -> DecodedFlow | None:
        length, kind = info & 255, info >> 8
        if not length:
            return None
        continuation = Address.absolute((address + length) & _ADDRESS_MASK)
        if kind in (1, 2):
            return DecodedFlow(address, length, _GPU_FLOW_TYPES[kind], (continuation,))
        try:
            decoded = self._decode(word.to_bytes(length, "little"), address)
        except ValueError:
            return None
        if kind and not isinstance(decoded, Instruction) and decoded.id in _DIRECT_BRANCHES:
            destinations = (Address.absolute(target),)
            if kind != 3:
                destinations += (continuation,)
            return DecodedFlow(address, length, _GPU_FLOW_TYPES[kind], destinations)
        return self._flow(decoded)

    def decode_range(self, binary: Binary, start: int, end: int) -> Iterator[DecodedFlow | None]:
        device = self._scan_device(binary, start, end)
        if device is not None:
            while start < end:
                stop = min(start + self._RANGE_CHUNK, end)
                aligned = start + (start & 1)
                parcels = (stop - aligned + 1) // 2
                try:
                    rows = device.decode_thumb(aligned, parcels) if parcels else b""
                except gpu.BackendError as exc:
                    self._gpu_failed(binary, exc)
                    break
                if aligned != start:
                    yield None
                for index, (word, info, target) in enumerate(_GPU_FLOW.iter_unpack(rows)):
                    address = aligned + 2 * index
                    yield self._gpu_flow(address, word, info, target)
                    if address + 1 < stop:
                        yield None
                start = stop
        yield from super().decode_range(binary, start, end)

    def _call_effects(self, depends: set[StateSpace], modifies: set[StateSpace]) -> None:
        if self.name != "cortex_m3":
            depends.update(_FP_ARGUMENTS)
            modifies.update(_FP_ARGUMENTS)
            if not self.m_class:
                modifies.update(_FP_REGS[16:])
        depends.update(_CALL_INPUTS | {_MEMORY, _PC})
        modifies.update(_CALLER_SAVED | {_FLAGS, _MEMORY, _RESERVATION})

    def _instruction(self, insn) -> Instruction:
        if isinstance(insn, Instruction):
            return insn
        flow = self._flow(insn)
        reads, writes = insn.regs_access()
        depends = _states(insn, reads)
        modifies = _states(insn, writes)
        operands = insn.operands
        if not self.thumb:
            # A8.4.2. Capstone stores Rs on the shifted operand but can
            # omit it from regs_access(), even when the shift reads LR.
            depends.update(_state(insn, op.shift.value) for op in operands if op.shift.type in _REGISTER_SHIFTS)
        if insn.id in (arm.ARM_INS_MOVT, arm.ARM_INS_SMLAL, arm.ARM_INS_UMLAL):
            count = 1 if insn.id == arm.ARM_INS_MOVT else 2
            depends.update(_state(insn, op.reg) for op in operands[:count])
        update_flags = insn.update_flags
        if insn.id == arm.ARM_INS_MSR:
            # Capstone reports a CPSR write for every MSR. Use SYSm below.
            update_flags = False
            modifies.discard(_FLAGS)
        elif self.thumb and insn.id in (arm.ARM_INS_ADC, arm.ARM_INS_SBC) and insn.size == 4:
            # The encoding's S bit determines whether ADC/SBC writes flags.
            update_flags = bool(insn.bytes[0] & 0x10)
            if not update_flags:
                modifies.discard(_FLAGS)
        elif insn.id in (arm.ARM_INS_VCMP, arm.ARM_INS_VCMPE, arm.ARM_INS_VMSR):
            update_flags = False  # FPSCR, not APSR.
        if insn.id in _SATURATES:
            depends.add(_state(insn, operands[2].reg))
        if update_flags or insn.id in _DSP_FLAGS:
            # Several forms only update some bits of xPSR.
            depends.add(_FLAGS)
            modifies.add(_FLAGS)
        if (
            insn.cc not in (arm.ARMCC_Invalid, arm.ARMCC_AL, arm.ARMCC_UNDEF) or insn.id in _FLAG_READERS
            or insn.alias_id == arm.ARM_INS_ALIAS_RRX
            or any(op.shift.type == arm.ARM_SFT_RRX for op in operands)
        ):
            depends.add(_FLAGS)
        mnemonic = insn.mnemonic
        if _fp_instruction(insn):
            depends.add(_FP_STATUS)
            modifies.add(_FP_STATUS)
            if insn.id == arm.ARM_INS_VLDR or insn.id in _FP_MULTIPLE_LOADS or insn.id in _NEON_LOADS:
                depends.add(_MEMORY)
            if insn.id == arm.ARM_INS_VSTR or insn.id in _FP_MULTIPLE_STORES or insn.id in _NEON_STORES:
                modifies.add(_MEMORY)
            # Dn is a partial write only when one of its two halves survives.
            singles = {r - arm.ARM_REG_S0 for r in writes if arm.ARM_REG_S0 <= r <= arm.ARM_REG_S31}
            depends.update(_FP_REGS[i // 2] for i in singles if i ^ 1 not in singles)
        if insn.group(arm.ARM_FEATURE_HASACQUIRERELEASE):
            depends.update((_MEMORY, _SYSTEM))
            modifies.add(_SYSTEM)
            if mnemonic.startswith("st"):
                modifies.add(_MEMORY)
            if "ex" in mnemonic:
                if mnemonic.startswith("st"):
                    depends.add(_RESERVATION)
                modifies.add(_RESERVATION)
        if mnemonic.startswith(("ldr", "ldm", "pop")) or insn.id in _TABLE_BRANCHES:
            depends.add(_MEMORY)
        if mnemonic.startswith(("str", "stm", "push")):
            modifies.add(_MEMORY)
        if insn.id in (arm.ARM_INS_SWP, arm.ARM_INS_SWPB):
            depends.add(_MEMORY)
            modifies.add(_MEMORY)
        if insn.id in (arm.ARM_INS_STRBT, arm.ARM_INS_STRHT):
            source = _state(insn, operands[0].reg)
            depends.add(source)
            modifies.discard(source)
        if insn.writeback and mnemonic.startswith(("ldm", "stm")):
            modifies.add(_state(insn, operands[0].reg))
        if mnemonic.startswith(("ldrex", "strex")) or insn.id == arm.ARM_INS_CLREX:
            if mnemonic.startswith("strex"):
                depends.add(_RESERVATION)
            modifies.add(_RESERVATION)
        if flow.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT):
            self._call_effects(depends, modifies)
        if flow.type in (InstructionType.BRANCH, InstructionType.RET, InstructionType.CALL, InstructionType.CALL_INDIRECT):
            modifies.add(_PC)
        if insn.id in _DIRECT_BRANCHES | _TABLE_BRANCHES or flow.type is InstructionType.PC_RELATIVE:
            depends.add(_PC)
        if insn.id in _EXCEPTIONS:
            depends.update(_REGISTERS.values())
            depends.update((_FLAGS, _MEMORY, _SYSTEM, _RESERVATION))
            if self.name != "cortex_m3":
                depends.update(_FP_REGS[:16] if self.m_class else _FP_REGS)
            modifies.update(depends)
        elif insn.id in _TEST_TARGET:
            depends.add(_SYSTEM)
        elif self.m_class and insn.id in (arm.ARM_INS_MRS, arm.ARM_INS_MSR):
            sysm = insn.bytes[2]
            state = _FLAGS if sysm < 8 else _SYSTEM
            depends.add(state)
            if insn.id == arm.ARM_INS_MSR:
                modifies.add(state)
                if sysm in (8, 9, 20):  # MSP, PSP, and CONTROL can change the active SP.
                    modifies.add(_SP)
            if sysm in (8, 9) or insn.id == arm.ARM_INS_MSR and sysm == 20:
                depends.add(_SP)
        elif (insn.id in (arm.ARM_INS_CPS, arm.ARM_INS_SETEND)
              or insn.alias_id in _SYSTEM_HINTS or insn.group(arm.ARM_FEATURE_HASDB)):
            depends.add(_SYSTEM)
            modifies.add(_SYSTEM)
            if insn.id in (arm.ARM_INS_DMB, arm.ARM_INS_DSB):
                depends.add(_MEMORY)
                modifies.add(_MEMORY)
        system_context = not self.m_class and _a_profile_effects(insn, self.thumb, flow, depends, modifies)
        context = (
            insn.id == arm.ARM_INS_BLX and operands[0].type == arm.ARM_OP_IMM
            or system_context
            or insn.id == arm.ARM_INS_CPS and insn.size == 4
            and (insn.bytes[3] & 1 if self.thumb else insn.bytes[2] & 2) != 0
        )
        order = lambda state: (state.kind.value, state.name)
        return Instruction(
            bytes(insn.bytes), flow.type, flow.length, flow.address,
            modifies=sorted(modifies, key=order), depends_on=sorted(depends, key=order),
            flows_to=list(flow.flows_to),
            context_dependent=context,
        )

    def disassemble(self, binary: Binary, address: int) -> Instruction:
        return self._instruction(self._read(binary, address))

    def literal_span(self, instruction: Instruction) -> tuple[int, int] | None:
        """Locate a PC-based memory operand that could access patched entry bytes."""
        if _PC not in instruction.depends_on or (
                _MEMORY not in instruction.depends_on and _MEMORY not in instruction.modifies):
            return None
        if instruction.thumb_ee and Address.unknown_nonlocal() in instruction.flows_to:
            return None  # Handler link reads PC independently of the memory address.
        return self._literal_span(self._decode(instruction.original_data, instruction.address))

    def _literal_span(self, insn) -> tuple[int, int] | None:
        if not self.thumb and unindexed_pc(int.from_bytes(insn.bytes, "little")):
            start = (insn.address + 8) & _ADDRESS_MASK
            return start, start + 4
        # A8.8.332 and .412 encode a base register instead of a memory operand.
        if insn.id in _FP_MULTIPLE and insn.operands[0].reg == arm.ARM_REG_PC:
            start = (insn.address + 8) & _ADDRESS_MASK
            return start, start + _fp_list_bytes(int.from_bytes(insn.bytes, "little"))
        for operand in insn.operands:
            if operand.type != arm.ARM_OP_MEM or operand.mem.base != arm.ARM_REG_PC or operand.mem.index:
                continue
            base = (insn.address + 4) & ~3 if self.thumb else insn.address + 8
            offset = -abs(operand.mem.disp) if operand.subtracted else operand.mem.disp
            start = (base + offset) & _ADDRESS_MASK
            size = 4
            if insn.id in (arm.ARM_INS_LDRD, arm.ARM_INS_STRD) or (
                    insn.id in (arm.ARM_INS_VLDR, arm.ARM_INS_VSTR) and insn.op_str.startswith("d")):
                size = 8
            elif insn.id in (arm.ARM_INS_LDRB, arm.ARM_INS_LDRSB, arm.ARM_INS_STRB):
                size = 1
            elif insn.id in (arm.ARM_INS_LDRH, arm.ARM_INS_LDRSH, arm.ARM_INS_STRH):
                size = 2
            return start, start + size
        return None

    def predicated_call(self, raw: bytes, itstate: int) -> bool:
        """Test the call's A32 predicate or the current Thumb IT condition."""
        return 0 < itstate < 0xE0 if self.thumb else raw[3] >> 4 < 14

    def call_may_be_skipped(self, instruction: Instruction) -> bool:
        # Only a predicate makes a direct call read the flags. IT AL and
        # unconditional BLX still require their original execution context.
        return _FLAGS in instruction.depends_on

    @staticmethod
    def apply_flow_context(binary: Binary, flow: DecodedFlow, itstate: int) -> tuple[DecodedFlow, int]:
        """Follow ITSTATE on one execution path through unlisted Thumb code."""
        if itstate:
            if flow.length == 2:
                word = int.from_bytes(binary.read(flow.address, 2), "little")
                if word < 64:
                    raise ValueError(f"MOVS inside a Thumb IT block at {flow.address:#x}")
                if itstate & 7 and word & 0xFF87 == 0x4687:
                    raise ValueError(f"write to PC before the final instruction of a Thumb IT block at {flow.address:#x}")
            if itstate < 0xE0 and flow.type in (InstructionType.BRANCH, InstructionType.RET):
                skipped = Address.absolute((flow.address + flow.length) & _ADDRESS_MASK)
                if flow.flows_to != (Address.unknown_nonlocal(), skipped):
                    flow = replace(flow, flows_to=(*flow.flows_to, skipped))
            # ITAdvance shifts the condition's low bit and mask once per
            # instruction, regardless of its width. A final slot clears ITSTATE.
            state = (itstate & 0xE0) | ((itstate << 1) & 0x1F) if itstate & 7 else 0
            return flow, state
        if flow.length == 2:
            word = int.from_bytes(binary.read(flow.address, 2), "little")
            if it_mask(word, 2):
                return flow, word & 255
        return flow, 0

    def apply_decode_context(self, instructions: Sequence[Instruction]) -> None:
        remaining = 0
        conditional = False
        for instruction in instructions:
            word = int.from_bytes(instruction.original_data, "little")
            mask = it_mask(word, instruction.length)
            if mask:
                if remaining:
                    raise ValueError(f"nested Thumb IT at {instruction.address:#x}")
                remaining = 5 - (mask & -mask).bit_length()
                conditional = (word >> 4) & 15 < 14
                continue
            if remaining:
                remaining -= 1
                # T2 MOVS is the zero-shift encoding. Unlike LSL #1..31,
                # it is prohibited even in the final IT slot.
                if instruction.length == 2 and word < 64:
                    raise ValueError(f"MOVS inside a Thumb IT block at {instruction.address:#x}")
                if word in (_ENTERX, _LEAVEX):
                    name = "ENTERX" if word == _ENTERX else "LEAVEX"
                    raise ValueError(f"{name} inside a Thumb IT block at {instruction.address:#x}")
                if _SYSTEM in instruction.modifies:
                    operation = self._decode(instruction.original_data, instruction.address)
                    if not isinstance(operation, Instruction) and operation.id in (
                        arm.ARM_INS_CPS, arm.ARM_INS_HVC, arm.ARM_INS_SETEND,
                    ):
                        raise ValueError(f"{operation.mnemonic.upper()} inside a Thumb IT block at {instruction.address:#x}")
                instruction.context_dependent = True
                if conditional and word != _SG and _FLAGS not in instruction.depends_on:
                    instruction.depends_on.append(_FLAGS)
                branch = branch_encoding(word, instruction.length)
                if branch in (BC16, BC32, CB):
                    raise ValueError(f"explicit conditional branch inside a Thumb IT block at {instruction.address:#x}")
                check = instruction.thumb_ee and instruction.type is InstructionType.BRANCH and (
                    Address.unknown_nonlocal() in instruction.flows_to and _FLAGS in instruction.modifies
                )
                continuation = Address.absolute((instruction.address + instruction.length) & _ADDRESS_MASK)
                if check and (continuation in instruction.flows_to or word >> 8 == 0xCA):
                    # A9.1.4 allows CHKA and checked transfers anywhere in IT
                    # except for loads to PC. CHKA Rn,Rn only falls through if skipped.
                    if conditional and continuation not in instruction.flows_to:
                        instruction.flows_to.append(continuation)
                    continue
                if (not check and instruction.length == 2 and _FLAGS in instruction.modifies
                        and instruction.type is not InstructionType.CALL_INDIRECT):
                    decoded = self._decode(instruction.original_data, instruction.address)
                    if decoded.update_flags and decoded.id not in _COMPARES:
                        # The narrow encodings with implicit S suppress it in IT.
                        instruction.modifies.remove(_FLAGS)
                if remaining and instruction.type in (
                    InstructionType.BRANCH, InstructionType.RET, InstructionType.CALL, InstructionType.CALL_INDIRECT,
                ):
                    raise ValueError(f"control transfer before the final instruction of a Thumb IT block at {instruction.address:#x}")
                if conditional and instruction.type in (InstructionType.BRANCH, InstructionType.RET):
                    instruction.flows_to.append(continuation)
        if remaining:
            raise ValueError("function ends inside a Thumb IT block")

    def fallthrough_target(self, instruction: Instruction) -> int | None:
        if instruction.type is InstructionType.BRANCH and len(instruction.flows_to) == 1:
            return None
        following = (instruction.address + instruction.length) & _ADDRESS_MASK
        return following if Address.absolute(following) in instruction.flows_to else None

    def jump_displacement_range(self) -> JumpRange:
        return JUMP_RANGE

    def call_instruction_length(self) -> int:
        return 4

    def ret_instruction_length(self) -> int:
        return 2

    def make_call_instruction(self) -> Instruction:
        return Instruction(BL.to_bytes(4, "little"), InstructionType.OUTLINE_RESULT_CALL, 4, 0,
                           depends_on=[_PC], modifies=[_LR, _PC])

    def make_return_instruction(self) -> Instruction:
        return self._instruction(self._decode(bytes.fromhex("7047"), 0))  # BX LR

    def make_tail_branch(self) -> Instruction:
        return self._instruction(self._decode(jump(0, 0), 0))

    def is_tail_return(self, item: Instruction) -> bool:
        word = int.from_bytes(item.original_data, "little")
        return (word == 0x4770 or word & 0xff00 == 0xbd00 and item.length == 2
                or word & 0xe000ffff == 0x8000e8bd)

    def is_tail_jump(self, item: Instruction) -> bool:
        word = int.from_bytes(item.original_data, "little")
        return (word & 0xf800 == 0xe000 if item.length == 2
                else word & 0xd000f800 == 0x9000f000)

    def short_tail_branch(self, ending: Sequence[Instruction]) -> Instruction:
        return self._instruction(self._decode(b"\x00\xe0", 0))

    def _tail_operation(self, instruction: Instruction) -> TailOperation | None:
        word = int.from_bytes(instruction.original_data, "little")
        if instruction.length == 2:
            if word & 0xF000 == 0x9000:  # STR/LDR Rt,[sp,#imm]
                return TailOperation.STACK_ACCESS
            # ADD sp,#imm, MOV sp,r7 and POP of low registers.
            if word & 0xFF80 == 0xB000 or word == 0x46BD or 0xBC00 < word <= 0xBCFF:
                return TailOperation.FRAME_RESTORE
        elif word & 0xFFFF in (0xF8CD, 0xF8DD) and word >> 28 < 13:
            return TailOperation.STACK_ACCESS
        elif word & 0xE000FFFF == 0x4000E8BD:  # POP.W {...,lr}
            return TailOperation.FRAME_RESTORE
        return None

    def _needs_outline_skip(self, function: Function, resume: int) -> bool:
        return arm_needs_outline_skip(function, resume)

    def _encode_outline_skip(self, address: int, resume: int) -> Instruction:
        check_address(address)
        check_address(resume)
        if resume <= address + 2:
            raise ValueError("no room for a Thumb outline jump")
        displacement = resume - (address + 4)
        if displacement <= B16.displacement_range.maximum:
            raw = B16.encode(0xE000, displacement)
        else:
            raw = jump(address, resume)
        return self._instruction(self._decode(raw, address))

    def outline_call_target_bounds(self, first: int, last: int) -> tuple[int, int]:
        return max(0, last + JUMP_RANGE.minimum), min(_ADDRESS_MASK - 1, first + JUMP_RANGE.maximum)

    def outline_call_target_intervals(self, first: int, last: int) -> tuple[tuple[int, int], ...]:
        return ((max(0, first + JUMP_RANGE.minimum), min(_ADDRESS_MASK - 1, last + JUMP_RANGE.maximum)),)

    def is_outlinable(self, instruction: Instruction) -> bool:
        return not instruction.thumb_ee and super().is_outlinable(instruction)

    def is_call_outlinable(self, instruction: Instruction) -> bool:
        if (
            instruction.context_dependent or instruction.thumb_ee
            or instruction.type not in (InstructionType.ARITHMETIC, InstructionType.NOP)
            or instruction.flows_to != [Address.absolute(instruction.address + instruction.length)]
        ):
            return False
        # Register-only, nontrapping Thumb data processing. In particular,
        # neither a faulting load nor a divide-by-zero trap can expose the new LR.
        if not {_LR, _PC, _SYSTEM, _RESERVATION, _MEMORY}.isdisjoint(
            (*instruction.depends_on, *instruction.modifies),
        ) or _SP in instruction.modifies:
            return False
        if instruction.type is InstructionType.NOP:
            return True
        word = int.from_bytes(instruction.original_data, "little")
        if instruction.length == 2:
            return word < 0x4800 or word & 0xFF00 in (0xB200, 0xBA00)
        first = word & 0xFFFF
        return (
            first & 0xFE00 == 0xEA00  # Shifted-register data processing.
            or first & 0xFA00 == 0xF000 and not word & (1 << 31)  # Modified immediate.
            or first & 0xFBF0 in (0xF200, MOVW, 0xF2A0, MOVT) and not word & (1 << 31)
        )

    def add_extra_stack_space(self, instruction: Instruction, pointer_size: int) -> Instruction:
        return instruction

    def _valid_outline_context(self, function: Function, by_address: dict[int, Instruction]) -> bool:
        low_halves: set[int] = set()
        high_halves: set[int] = set()
        limit = function.start_address + function.length
        for item in by_address.values():
            if (item.context_dependent or item.thumb_ee
                    or self.accesses_system_state(item)
                    or _RESERVATION in item.depends_on
                    or _RESERVATION in item.modifies and item.type not in (InstructionType.CALL, InstructionType.CALL_INDIRECT)):
                return False
            # A BL into the interior can materialize the link as data.
            if item.type is InstructionType.CALL and function.start_address < item.flows_to[0].value < limit:
                return False
            word = int.from_bytes(item.original_data, "little")
            if item.type is InstructionType.PC_RELATIVE:
                offset = adr_offset(word, item.length)
                if offset is None:
                    return False
                target = (((item.address + 4) & ~3) + offset) & _ADDRESS_MASK
                if function.start_address <= target < limit:
                    return False
            move = address_move(word, item.length)
            if move is not None:
                opcode, value = move
                if opcode == MOVT:
                    high_halves.add(value)
                else:
                    target = value & ~1
                    if target != function.start_address and target in by_address:
                        return False
                    low_halves.add(value & 0xFFFE)
        if high_halves and low_halves and any(
            address != function.start_address and address >> 16 in high_halves and address & 0xFFFE in low_halves
            for address in by_address
        ):
            return False

        return True

    @staticmethod
    def _link_is_dead(instruction: Instruction) -> bool | None:
        if _LR in instruction.depends_on:
            return False
        if instruction.type is InstructionType.RET:
            # A stack return has already consumed the saved return address.
            return True
        if _LR in instruction.modifies:
            word = int.from_bytes(instruction.original_data, "little")
            if instruction.type is InstructionType.CALL or word & 0xFF87 == BLX_REGISTER:
                return True
            # A wide POP/LDM can restore LR before a subsequent BX LR.
            if word & 0xFE50 == 0xE810:
                return True
            if instruction.length == 2 and word & 0xFF00 == 0x4600:  # MOV register
                return True
        return None

    def relocate_instruction(self, instruction: Instruction, new_base_address: int) -> Instruction:
        check_address(new_base_address)
        if new_base_address + instruction.length > (1 << 32):
            raise ValueError("Thumb instruction crosses the end of the address space")
        if new_base_address == instruction.address:
            return replace(instruction, flows_from=[])
        if instruction.context_dependent:
            raise ValueError("cannot relocate an instruction inside a Thumb IT block or changing execution state")
        if instruction.type is InstructionType.OUTLINE_RESULT_CALL:
            relocated = replace(instruction, address=new_base_address, flows_from=[])
            if instruction.flows_to:
                return self.set_instruction_target(relocated, instruction.flows_to[0])
            return relocated
        raw = instruction.original_data
        word = int.from_bytes(raw, "little")
        if word == BL:
            # BL .+4 can materialize PC through a subsequent read of LR.
            raise ValueError("Thumb BL to its continuation requires its original PC")
        branch = branch_encoding(word, instruction.length)
        if branch is not None:
            check_address(instruction.flows_to[0].value)
            displacement = signed_delta(instruction.flows_to[0].value - (new_base_address + 4))
            if instruction.type is InstructionType.CALL and displacement == 0:
                raise ValueError("cannot move a Thumb BL so its target becomes its continuation")
            raw = branch.encode(word, displacement)
        elif instruction.type is InstructionType.PC_RELATIVE or (
                instruction.type is InstructionType.BRANCH and _PC in instruction.depends_on):
            if moves_pc(word, instruction.length):
                adr = pc_move_adr(word, instruction.address)
                if adr is None:
                    raise ValueError("Thumb MOV from PC requires a low register and a word-aligned result for ADR")
                word = adr
            offset = pc_data_offset(word, instruction.length)
            if offset is None:
                raise ValueError("unsupported Thumb PC-relative instruction")
            old_pc = (instruction.address + 4) & ~3
            new_pc = (new_base_address + 4) & ~3
            target = (old_pc + offset) & _ADDRESS_MASK
            delta = signed_delta(target - new_pc)
            alternate = adr_constant(word, instruction.length, target) if abs(delta) > 4095 else None
            raw = alternate or encode_pc_data(word, instruction.length, delta)
        elif (
            instruction.type is InstructionType.CALL_INDIRECT or _PC in instruction.depends_on
            or it_mask(word, instruction.length)
        ):
            raise ValueError("Thumb instruction requires its original address or execution context")
        return self._instruction(self._decode(raw, new_base_address))

    def set_instruction_target(self, instruction: Instruction, new_target_address: Address) -> Instruction:
        word = int.from_bytes(instruction.original_data, "little")
        branch = branch_encoding(word, instruction.length)
        if new_target_address.kind is not AddressKind.ABSOLUTE or branch is None or instruction.context_dependent:
            raise ValueError("expected an absolute target and a direct Thumb branch or call")
        check_address(new_target_address.value)
        check_address(instruction.address)
        if instruction.address + instruction.length > 1 << 32:
            raise ValueError("Thumb instruction crosses the end of the address space")
        displacement = new_target_address.value - (instruction.address + 4)
        if instruction.type is not InstructionType.OUTLINE_RESULT_CALL:
            displacement = signed_delta(displacement)
        raw = branch.encode(word, displacement)
        patched = self._instruction(self._decode(raw, instruction.address))
        if instruction.type is InstructionType.OUTLINE_RESULT_CALL:
            return replace(instruction, original_data=raw, flows_from=[], flows_to=patched.flows_to)
        return patched

    def can_encode(self, instruction: Instruction, address: int) -> bool:
        try:
            self.required_length(instruction, address)
        except ValueError:
            return False
        return True

    def required_length(self, instruction: Instruction, address: int) -> int:
        return self.relocate_instruction(instruction, address).length

    def try_interpret_as_pointer(self, binary: Binary, offset: int) -> set[Address]:
        try:
            value = int.from_bytes(binary.read(offset, self.pointer_size), "little")
        except ValueError:
            return set()
        return {Address.absolute(value & ~1)}

    def _encoded_pointers(self, targets: AbstractSet[int]) -> frozenset[int]:
        # Reuse the same object so the device can keep its sorted table.
        cached = self._pointer_targets
        if cached is not None and cached[0] is targets:
            return cached[1]
        encoded = frozenset(
            pointer for target in targets if 0 <= target <= _ADDRESS_MASK and not target & 1
            for pointer in (target, target | 1)
        )
        if type(targets) is frozenset:
            self._pointer_targets = (targets, encoded)
        return encoded

    def iter_pointer_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        if not targets or start >= end:
            return
        device = self._scan_device(binary, start, end, targets)
        if device is not None:
            encoded = self._encoded_pointers(targets)
            while start < end:
                count = min(self._RANGE_CHUNK, end - start)
                try:
                    hits = device.scan_pointers(start, count, encoded, pointer_size=4)
                except gpu.BackendError as exc:
                    self._gpu_failed(binary, exc)
                    break
                for address, pointer in sorted(hits):
                    yield address, pointer & ~1
                start += count
        for position, stop, data in _scan_chunks(binary, start, end):
            limit = max(0, len(data) - 3)
            for offset in range(limit):
                pointer = _WORD.unpack_from(data, offset)[0] & ~1
                if pointer in targets:
                    yield position + offset, pointer
            yield from super().iter_pointer_references(binary, position + limit, stop, targets)

    def iter_control_flow_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        if not targets or start >= end:
            return
        device = self._scan_device(binary, start, end, targets)
        if device is not None:
            entries = frozenset(targets)
            while start < end:
                count = min(self._RANGE_CHUNK, end - start)
                try:
                    hits = device.scan_thumb_flow_candidates(start, count, entries)
                except gpu.BackendError as exc:
                    self._gpu_failed(binary, exc)
                    break
                for address, word in sorted(hits):
                    length = 4 if _thumb32_prefix(word & 0xFFFF) else 2
                    yield from self._flow_references(address, word, length, targets)
                start += count
        for address, word, length in _scan_halfwords(binary, start, end):
            branch = branch_encoding(word, length)
            continuation = address + length
            if (
                branch is not None and (address + 4 + branch.displacement(word)) & _ADDRESS_MASK in targets
                or branch in (BC16, BC32, CB) and continuation & _ADDRESS_MASK in targets
                or continuation > _ADDRESS_MASK and continuation & _ADDRESS_MASK in targets
            ):
                yield from self._flow_references(address, word, length, targets)

    def _flow_references(
        self, address: int, word: int, length: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        try:
            flow = self._flow(self._decode(word.to_bytes(length, "little"), address))
        except ValueError:
            return
        if flow.type is InstructionType.BRANCH:
            yield from flow.references(targets)
        elif flow.type is InstructionType.CALL and branch_encoding(word, length) == B32:
            # BL can explicitly target its own continuation, including
            # when it wraps to zero. The A-profile scan handles BLX.
            target = flow.flows_to[0].value
            if target in targets:
                yield address, target

    @staticmethod
    def _movt_candidates(binary: Binary, function: Function) -> Iterator[tuple[int, int]]:
        """Find unpredicated writes of both halves on a single fallthrough edge."""
        if any(ref.to.kind is not AddressKind.ABSOLUTE for ref in function.outgoing_references):
            return
        for block in function.basic_blocks:
            for low, high in pairwise(block.instructions):
                if low.length != 4 or high.length != 4 or low.context_dependent or high.context_dependent:
                    continue
                first = int.from_bytes(low.original_data, "little")
                second = int.from_bytes(high.original_data, "little")
                movw, movt = address_move(first, 4), address_move(second, 4)
                if (movw is None or movw[0] != MOVW or movt is None or movt[0] != MOVT
                        or low.modifies != high.modifies):
                    continue
                if (high.address != low.address + 4 or high.flows_from != [Address.absolute(low.address)]
                        or low.flows_to != [Address.absolute(high.address)]):
                    continue
                # An alternate decode can straddle MOVW. An IT up to three
                # wide instructions before MOVW can predicate it, even when
                # that IT lies outside the supplied function extent.
                if any(it_mask(word, length) or (at == low.address - 2 and length == 4)
                       for at, word, length in _scan_halfwords(binary, low.address - 14, low.address)):
                    continue
                yield high.address, movw[1] & ~1

    def movt_inputs(
        self, binary: Binary, functions: Sequence[Function], entries: AbstractSet[int],
        *, arm_decoder: ISA | None = None,
    ) -> dict[int, int]:
        """Restrict a MOVT only after checking alternate entries across the original image."""
        return self.thumb_reference_context(binary, functions, entries, arm_decoder=arm_decoder)[0]

    @staticmethod
    def _interior_halfwords(function: Function) -> Iterator[int]:
        """Find upper halfwords that cannot be reached by sequential Thumb execution."""
        if function.has_unk_local_reference():
            return
        for block in function.basic_blocks:
            for prior, item in pairwise(block.instructions):
                if item.length != 4 or prior.address + prior.length != item.address:
                    continue
                # A wide decode starting two bytes earlier could fall through
                # to this halfword without a direct incoming reference.
                if _thumb32_prefix(int.from_bytes(prior.original_data[-2:], "little")):
                    continue
                yield item.address + 2

    def thumb_reference_context(
        self, binary: Binary, functions: Sequence[Function], entries: AbstractSet[int],
        *, arm_decoder: ISA | None = None,
    ) -> tuple[dict[int, int], frozenset[int]]:
        """Check possible entries before refining MOVT inputs or ignoring interior loads."""
        candidates = {
            at: value for function in functions
            for at, value in self._movt_candidates(binary, function)
            if at not in entries and at - 2 not in entries
        }
        interior = {at for function in functions for at in self._interior_halfwords(function) if at not in entries}
        if not candidates and not interior:
            return {}, frozenset()

        # Entering the second half of MOVW can also bypass its register write.
        # Use the unrestricted scanner here so one proof never relies on another.
        targets = frozenset(address for at in candidates for address in (at - 2, at)).union(interior)
        for start, end in reference_ranges(binary):
            for decoder in (self, arm_decoder) if arm_decoder is not None else (self,):
                for _, dest in chain(
                    decoder.iter_pointer_references(binary, start, end, targets) if decoder is self else (),
                    decoder.iter_control_flow_references(binary, start, end, targets),
                    decoder.iter_address_references(binary, start, end, targets),
                ):
                    candidates.pop(dest, None)
                    candidates.pop(dest + 2, None)
                    interior.discard(dest)
        return candidates, frozenset(interior)

    def _pc_references(
        self, address: int, word: int, length: int, offset: int, targets: AbstractSet[int],
        *, address_only: bool = False, max_width: int = 8,
    ) -> Iterator[tuple[int, int, bool]]:
        """Report every halfword accessed, or the single address formed by an ADR or hint."""
        base = (address + 4) & ~3 if self.thumb else address + 8
        target = (base + offset) & _ADDRESS_MASK
        if address_only:
            # Retain the original conservative address match for a possible
            # pointer. Only an executable transfer accesses the rest of the span.
            if (target & ~1) in targets:
                yield address, target & ~1, False
            return
        # A32 register lists can transfer 128 bytes. Preserve odd starts
        # until after computing the upper bound of an unaligned access.
        if not any((at & _ADDRESS_MASK) in targets for at in range(target & ~1, target + max_width, 2)):
            return
        try:
            insn = self._decode(word.to_bytes(length, "little"), address)
        except ValueError:
            # The scan also visits data and starts within wide instructions.
            insn = None
        if insn is not None and insn.id in _LITERAL_TRANSFERS:
            span = self._literal_span(insn)
            if span is not None:
                for at in range(span[0] & ~1, span[1], 2):
                    if (halfword := at & _ADDRESS_MASK) in targets:
                        yield address, halfword, True
                return
        if (target & ~1) in targets:
            yield address, target & ~1, False

    def iter_literal_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        for source, target, access in self.iter_data_references(binary, start, end, targets):
            if access:
                yield source, target

    def iter_address_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
        *, movt_inputs: Mapping[int, int] | None = None, memory_references: set[tuple[int, int]] | None = None,
        excluded_literals: AbstractSet[int] = frozenset(),
    ) -> Iterator[tuple[int, int]]:
        for source, target, access in self.iter_data_references(
            binary, start, end, targets, movt_inputs=movt_inputs, excluded_literals=excluded_literals,
        ):
            if access and memory_references is not None:
                memory_references.add((source, target))
            yield source, target

    def iter_data_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
        *, movt_inputs: Mapping[int, int] | None = None,
        excluded_literals: AbstractSet[int] = frozenset(),
    ) -> Iterator[tuple[int, int, bool]]:
        # Match the low and high immediates separately. They can be scheduled
        # apart, copied between registers, or materialized on different paths.
        halves = defaultdict(set)
        for target in targets:
            halves[target & 0xFFFE].add(target)
        if not halves:
            return
        lows = defaultdict(list)
        highs: dict[int, int] = {}
        # A consecutive MOVT can start just beyond the mapping holding
        # the low write, even when that instruction straddles the boundary.
        for address, word, length in chain(
            _scan_halfwords(binary, start, end), _scan_halfwords(binary, end, end + 4),
        ):
            if address < end:
                offset = pc_data_offset(word, length)
                if moves_pc(word, length):
                    target = (address + 4) & _ADDRESS_MASK
                    if target in targets:
                        yield address, target, False
                elif offset is not None and not (self.m_class and dcc_literal(word)):
                    yield from self._pc_references(
                        address, word, length, offset, targets, address_only=address in excluded_literals,
                    )
            move = address_move(word, length)
            if move is not None:
                opcode, immediate = move
                if opcode != MOVT:
                    # A wide MOV can already contain a full 32-bit pointer.
                    value = immediate & ~1
                    if address < end and value & 0xFFFF in halves:
                        if value in targets:
                            yield address, value, False
                        lows[value & 0xFFFF].append((address, value))
                elif movt_inputs is not None and address in movt_inputs:
                    # Only this MOVT has a proven input. Its MOVW can still
                    # reach a later MOVT, even in another function.
                    target = immediate << 16 | movt_inputs[address]
                    if target in targets:
                        if start <= address - 4 < end:
                            yield address - 4, target, False
                        if address < end:
                            yield address, target, False
                else:
                    highs.setdefault(immediate, address)
        for low, sources in lows.items():
            for target in halves[low]:
                high = target >> 16
                if high not in highs:
                    continue
                for source, value in sources:
                    if value != target:
                        yield source, target, False
                if highs[high] < end:
                    yield highs[high], target, False


class CortexM3ISA(ArmISA):
    name = "cortex_m3"


class CortexM4ISA(ArmISA):
    name = "cortex_m4"
    architecture = "ARMv7E-M"
    excluded = (_NO_M3_GROUPS - _FP_GROUPS - {arm.ARM_FEATURE_HASDSP}) | {arm.ARM_FEATURE_HASFPARMV8}


class CortexM7ISA(CortexM4ISA):
    name = "cortex_m7"
    excluded = CortexM4ISA.excluded - {arm.ARM_FEATURE_HASFPARMV8}


class CortexM33ISA(CortexM7ISA):
    name = "cortex_m33"
    architecture = "ARMv8-M Mainline"
    excluded = CortexM7ISA.excluded - {arm.ARM_FEATURE_HASV8MMAINLINE, arm.ARM_FEATURE_HASACQUIRERELEASE}


class ARMv7AThumbISA(ArmISA):
    name = "armv7a_thumb"
    architecture = "ARMv7-A Thumb"
    in_thumbee = False
    m_class = False
    excluded = CortexM4ISA.excluded - {
        arm.ARM_FEATURE_ISNOTMCLASS, arm.ARM_FEATURE_HASNEON, arm.ARM_FEATURE_HASTRUSTZONE,
        arm.ARM_FEATURE_HASVIRTUALIZATION,
    }

    @staticmethod
    def enters_arm(binary: Binary, source: int, target: int) -> bool:
        """Only the taken edge of a predicated BX PC switches to ARM."""
        return target == (source + 4) & _ADDRESS_MASK and binary.read(source, 2) == b"\x78\x47"

    @cached_property
    def thumbee(self) -> ThumbEEISA:
        from isa.cortex_m3.thumbee import ThumbEEISA

        return ThumbEEISA()

    def relocate_instruction(self, instruction: Instruction, new_base_address: int) -> Instruction:
        if instruction.thumb_ee and not self.in_thumbee:
            return self.thumbee.relocate_instruction(instruction, new_base_address)
        return super().relocate_instruction(instruction, new_base_address)

    def set_instruction_target(self, instruction: Instruction, new_target_address: Address) -> Instruction:
        if instruction.thumb_ee and not self.in_thumbee:
            return self.thumbee.set_instruction_target(instruction, new_target_address)
        return super().set_instruction_target(instruction, new_target_address)

    @staticmethod
    def _exchanges(
        binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        # The M-profile scan omits BLX immediate and ENTERX. It already
        # reports a transfer to zero when the next address wraps.
        for address, word, length in _scan_halfwords(binary, start, end):
            if word == 0x4778 and not address & 3:
                target = (address + 4) & _ADDRESS_MASK
            elif word == _ENTERX and address + 4 <= _ADDRESS_MASK:
                target = address + 4
            elif length == 4 and word & 0xD001F800 == 0xC000F000:
                target = (((address + 4) & ~3) + B32.displacement(word)) & _ADDRESS_MASK
            else:
                continue
            if target in targets:
                yield address, target

    def iter_control_flow_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        exchanges = self._exchanges(binary, start, end, targets)
        yield from merge(super().iter_control_flow_references(binary, start, end, targets), exchanges)
