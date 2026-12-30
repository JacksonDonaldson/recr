"""ARM DDI 0406C.c CP14 register and data transfer encodings in ARM and Thumb state."""

from __future__ import annotations

from capstone import arm

from isa.cortex_m3.armv7a_system import word32


# Tables C6-1 to C6-4. Include the architected v7 and v7.1 Debug
# interfaces, including the extended breakpoint registers with virtualization.
_READ_ONLY = {0, 1, 128, 193, 197, 256, 1006, 1008, 1009, 1010}
_READ_WRITE = {5, 6, 7, 9, 10, 11, 32, 34, 35, 36, 194, 195, 196, 1000, 1001}
_DCC = {arm.ARM_INS_LDC, arm.ARM_INS_STC}


def _debug_number(word: int) -> int:
    # Figure C6-1. CRn, opc2 and CRm encode the register number.
    return ((word >> 16) & 15) << 7 | ((word >> 5) & 7) << 4 | (word & 15)


def valid_cp14(insn, thumb: bool) -> bool:
    """Reject unsupported interfaces and unpredictable register or addressing forms."""
    word = word32(insn.bytes, thumb)
    if (word >> 8) & 15 != 14:
        return False
    rt, crn = (word >> 12) & 15, (word >> 16) & 15
    if insn.id in _DCC:
        # A8.8.55–56 and .198. Only c5 transfers one word to/from the DCC.
        # PC permits no writeback. T32 permits only offset LDC with PC.
        if rt != 5:
            return False
        if crn != 15:
            return True
        return not word & 0x200000 and (not thumb or insn.id == arm.ARM_INS_LDC and bool(word & 0x1000000))
    if insn.id == arm.ARM_INS_MRRC:
        forbidden = (13, 15) if thumb else (15,)
        return rt not in forbidden and crn not in forbidden and rt != crn and word & 255 in (1, 2)
    if insn.id not in (arm.ARM_INS_MRC, arm.ARM_INS_MCR) or thumb and rt == 13:
        return False
    if rt == 15:
        return word & 0xFFFFFF == 0x10FE11  # MRC APSR_nzcv from DBGDSCRint only.
    read = insn.id == arm.ARM_INS_MRC
    op = (word >> 21) & 7
    if op == 0:
        reg = _debug_number(word)
        if reg in _READ_WRITE or 64 <= reg <= 127 or 144 <= reg <= 159:
            return True
        return reg in _READ_ONLY if read else reg == 192  # DBGOSLAR is write-only.
    # Tables A2-14 and A2-16. TEECR, TEEHBR and JIDR, JOSCR, JMCR.
    if word & 255 != 0x10:
        return False
    return op == 6 and crn < 2 or op == 7 and crn < 3 and (read or crn != 0)


def cp14_read_changes_state(word: int) -> bool:
    """MRC can consume DCC data, latch status, advance OS save or clear sticky status."""
    return not word & 0xE00000 and _debug_number(word) in (5, 34, 35, 194, 197)


def unindexed_pc(word: int) -> bool:
    """A32 LDC/STC with an option byte and the PC as the unmodified base."""
    return word & 0x0FEFFF00 == 0x0C8F5E00
