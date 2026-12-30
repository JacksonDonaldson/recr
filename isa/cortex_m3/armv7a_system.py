"""Shared ARMv7-A A32 and T32 system instruction encodings."""

from __future__ import annotations

from capstone import arm


PROCESSOR_MODES = {16, 17, 18, 19, 22, 23, 26, 27, 31}  # Table B1-1
RFE = {arm.ARM_INS_RFEDA, arm.ARM_INS_RFEDB, arm.ARM_INS_RFEIA, arm.ARM_INS_RFEIB}
SRS = {arm.ARM_INS_SRSDA, arm.ARM_INS_SRSDB, arm.ARM_INS_SRSIA, arm.ARM_INS_SRSIB}


def word32(data: bytes, thumb: bool) -> int:
    """Join a wide Thumb instruction's halfwords in architectural bit order."""
    value = int.from_bytes(data, "little")
    return ((value & 0xffff) << 16 | (value >> 16)) if thumb else value


# DDI 0406C.c B3.17.2. Keys are (CRn, opc1, CRm), values are the
# allocated opc2 values. Omit retired and implementation-specific spaces.
_CP15_RW = {
    (0, 2, 0): (0,), (0, 4, 0): (0, 5),
    (1, 0, 0): (0, 1, 2), (1, 0, 1): (0, 1, 2), (1, 4, 0): (0, 1), (1, 4, 1): (0, 1, 2, 3, 7),
    (2, 0, 0): (0, 1, 2), (2, 4, 0): (2,), (2, 4, 1): (2,),
    (3, 0, 0): (0,),
    (5, 0, 0): (0, 1), (5, 0, 1): (0, 1), (5, 4, 1): (0, 1), (5, 4, 2): (0,),
    (6, 0, 0): (0, 2), (6, 4, 0): (0, 2, 4),
    (7, 0, 4): (0,),
    (9, 0, 12): (0, 1, 2, 3, 5), (9, 0, 13): (0, 1, 2), (9, 0, 14): (0, 1, 2, 3),
    (10, 0, 2): (0, 1), (10, 0, 3): (0, 1), (10, 4, 2): (0, 1), (10, 4, 3): (0, 1),
    (12, 0, 0): (0, 1), (12, 4, 0): (0,),
    (13, 0, 0): (0, 1, 2, 3, 4), (13, 4, 0): (2,),
    (14, 0, 0): (0,), (14, 0, 1): (0,), (14, 0, 2): (0, 1), (14, 0, 3): (0, 1),
    (14, 4, 1): (0,), (14, 4, 2): (0, 1),
}
_CP15_RO = {
    (0, 0, 0): range(8), (0, 0, 1): range(8), (0, 0, 2): range(6), (0, 1, 0): (0, 1, 7),
    (9, 0, 12): (6, 7), (12, 0, 1): (0,),
}
_CP15_WO = {
    (7, 0, 1): (0, 6), (7, 0, 5): (0, 1, 4, 6, 7), (7, 0, 6): (1, 2),
    (7, 0, 8): range(8), (7, 4, 8): (0, 1), (7, 0, 10): (1, 2, 4, 5),
    (7, 0, 11): (1,), (7, 0, 14): (1, 2),
    (8, 0, 3): (0, 1, 2, 3), (8, 0, 5): (0, 1, 2), (8, 0, 6): (0, 1, 2),
    (8, 0, 7): (0, 1, 2, 3), (8, 4, 3): (0, 1, 4), (8, 4, 7): (0, 1, 4),
    (9, 0, 12): (4,),
}
_CP15_64 = {2: (0, 1, 4, 6), 7: (0,), 14: (0, 1, 2, 3, 4, 6)}


def valid_cp15(insn, thumb: bool) -> bool:
    """Check the CP15 transfer type, direction and registers before lifting."""
    if insn.id not in (arm.ARM_INS_MCR, arm.ARM_INS_MRC, arm.ARM_INS_MCRR, arm.ARM_INS_MRRC):
        return False
    word = word32(insn.bytes, thumb)
    rt, crm = (word >> 12) & 15, word & 15
    # A8.7 and B3.15.2. MRC to APSR_nzcv is unpredictable for CP15.
    forbidden = (13, 15) if thumb else (15,)
    if (word >> 8) & 15 != 15 or rt in forbidden:
        return False
    crn = (word >> 16) & 15
    if insn.id in (arm.ARM_INS_MCRR, arm.ARM_INS_MRRC):
        rt2, opc = crn, (word >> 4) & 15
        if rt2 in forbidden or opc not in _CP15_64.get(crm, ()):
            return False
        if insn.id == arm.ARM_INS_MRRC:
            return rt != rt2
        return crm != 14 or opc not in (0, 1)  # CNTPCT and CNTVCT are read-only.
    selector = crn, (word >> 21) & 7, crm
    opcode = (word >> 5) & 7
    other = _CP15_RO if insn.id == arm.ARM_INS_MRC else _CP15_WO
    return opcode in _CP15_RW.get(selector, ()) or opcode in other.get(selector, ())


def cp15_write_effects(insn, thumb: bool) -> tuple[bool, bool]:
    """Return whether a write orders memory and whether it can remap instruction fetch."""
    word = word32(insn.bytes, thumb)
    crm = word & 15
    if insn.id == arm.ARM_INS_MCRR:
        return False, crm == 2  # Long descriptor translation table base.
    crn, opc2 = (word >> 16) & 15, (word >> 5) & 7
    if crn == 7:
        # Cache, barrier and translation operations except PAR and CP15ISB.
        return (crm, opc2) not in ((4, 0), (5, 4)), False
    if crn == 8:
        # B4.2.2 Table B4-36. Data TLB operations also invalidate a
        # unified TLB, so any of these writes may affect instruction fetch.
        return True, True
    remaps = (
        crn in (2, 3, 10)  # Translation tables, domains or attributes.
        # B1.5.1 and B3.3.3. SCR.NS can switch the active bank of translation tables.
        or crn == 1 and (crm == 0 and opc2 < 2 or crm == 1 and opc2 == 0)  # S/ACTLR, SCR, HCR
        or crn == 13 and opc2 < 2  # FCSEIDR or CONTEXTIDR
    )
    return False, remaps


def user_multiple(word: int) -> bool:
    """A32 LDM/STM with S set, including LDM exception return (B9.3.5–6, .17)."""
    return word >> 28 != 15 and word & 0x0E400000 == 0x08400000


def a32_exception_return(word: int) -> bool:
    """Identify the exception-return forms sharing ordinary ALU and LDM opcodes."""
    if user_multiple(word):
        return word & 0x108000 == 0x108000
    return alu_exception_return(word)


def alu_exception_return(word: int) -> bool:
    """B9.3.20 A1/A2. S = 1 and Rd = PC, with a modified immediate or an immediate shift."""
    # A5.2.1, A5.2.3. Test and compare have no destination. MOV and
    # MVN have no first operand and require zero in the Rn field.
    return (word >> 28 != 15 and word & 0x0C10F000 == 0x0010F000
            and word & 0x01800000 != 0x01000000
            and ((word >> 21) & 15 not in (13, 15) or not word & 0xF0000)
            and (bool(word & 0x2000000) or not word & 16))


def valid_status_transfer(insn, thumb: bool) -> bool:
    """A-profile PSR and banked register transfers (B9.2.3 and B9.3.8–12)."""
    word = word32(insn.bytes, thumb)
    read = insn.id == arm.ARM_INS_MRS
    immediate = not thumb and not read and bool(word & 0x2000000)
    if not immediate:
        shift = (8 if read else 16) if thumb else (12 if read else 0)
        if (word >> shift) & 15 in ((13, 15) if thumb else (15,)):
            return False
    field = (word >> (8 if thumb and not read else 16)) & 15
    if insn.group(arm.ARM_FEATURE_HASVIRTUALIZATION):
        saved = (word >> (20 if thumb else 22)) & 1
        selector = field | ((word >> (0 if thumb else 4)) & 16)
        if saved:
            return selector in (14, 16, 18, 20, 22, 28, 30)
        return selector not in (7, 15, 24, 25, 26, 27)
    return read or field != 0


def valid_fp_status_transfer(insn, thumb: bool, m_class: bool) -> bool:
    """DDI 0406C.c B9.3.21–22 and DDI 0403E.e A7.7.246–247."""
    word = word32(insn.bytes, thumb)
    selector, rt = (word >> 16) & 15, (word >> 12) & 15
    read = insn.id == arm.ARM_INS_VMRS
    if thumb and rt == 13 or rt == 15 and not (read and selector == 1):
        return False
    if m_class:
        return selector == 1
    return selector in ((0, 1, 6, 7, 8) if read else (0, 1, 8))
