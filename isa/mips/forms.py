"""Validate classic MIPS words and identify operands without expanding ABI effects."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from functools import lru_cache

from isa.mips.encoding import delayed, exception_call


class Operand(Enum):
    HI = auto()
    LO = auto()
    PC = auto()
    CP0 = auto()
    CP2 = auto()
    FIR = auto()
    FCSR = auto()
    USERLOCAL = auto()
    MEMORY = auto()
    RESERVATION = auto()
    ARGUMENTS = auto()
    VOLATILE = auto()
    SYSTEM = auto()


# Numbered operands 0..31 are GPRs and 32..63 are floating-point registers.
Field = int | Operand


@dataclass(frozen=True, slots=True)
class Form:
    inputs: tuple[Field, ...]
    outputs: tuple[Field, ...] = ()
    fixed: bool = False
    pure: bool = False


@lru_cache(maxsize=16384)
def classify(word: int, wide: bool, release: int, fr: int | None) -> Form:
    op, s, t, d = word >> 26, word >> 21 & 31, word >> 16 & 31, word >> 11 & 31
    sa, fn = word >> 6 & 31, word & 63
    rs, rt, rd = s, t, d
    # Vol II Appendix A. Release 1 treats the rotate selector as a
    # don't-care in the corresponding shift. EHB aliases SSNOP there.
    fr1 = (op == 17 and (s in (21, 22) or s in (16, 17) and fn in (8, 9, 10, 11, 37, 38))
           or op == 19 and fn in (5, 13, 30, 38, 46, 54, 62))
    r2_fp = fr1 or op == 19 or op == 17 and s in (16, 17) and fn in (21, 22)
    if release == 1 and (
        op == 31 or op == 1 and t == 31 or op == 16 and s in (10, 11, 14)
        or op in (17, 18) and s in (3, 7) or op == 0 and fn in (8, 9) and sa
        or not wide and r2_fp
    ):
        raise ValueError(f"unsupported MIPS Release 1 instruction {word:#010x}")
    if fr == 0 and fr1:
        raise ValueError(f"MIPS instruction {word:#010x} requires FR=1")
    if exception_call(word):
        return Form((Operand.SYSTEM,), (Operand.SYSTEM,), fixed=True)
    if delayed(word):
        if op == 0 and not t and sa in (0, 16) and (fn == 9 and d != s or fn == 8 and not d):
            if fn == 9 and d:
                return Form((rs, Operand.PC, Operand.ARGUMENTS), (rd, Operand.VOLATILE), fixed=True)
            # A non-linking JR or JALR reads its entire target from rs.
            return Form((rs,), (Operand.PC,))
        if op == 17:  # BC1F, BC1T and their likely forms
            return Form((Operand.FCSR, Operand.PC), (Operand.PC,))
        if op == 18:  # BC2, including the branch-likely variants
            return Form((Operand.CP2, Operand.PC), (Operand.PC,))
        if op == 2:
            return Form((Operand.PC,), (Operand.PC,))
        if op == 3 or op == 1 and t >= 16 and s != 31:
            inputs = (Operand.PC, Operand.ARGUMENTS)
            return Form((*inputs, rs) if op == 1 else inputs, (Operand.VOLATILE,), fixed=True)
        if op in (4, 5, 20, 21):
            return Form((rs, rt, Operand.PC), (Operand.PC,))
        if op == 1 and t < 4 or op in (6, 7, 22, 23) and not t:
            return Form((rs, Operand.PC), (Operand.PC,))
    elif op == 0:
        if fn in (0, 2, 3) or wide and fn in (56, 58, 59, 60, 62, 63):
            if not s or s == 1 and fn in (2, 58, 62):
                if word == 0x140 and release == 2:  # PAUSE may save PC + 4 to EPC and deschedule.
                    return Form((Operand.RESERVATION, Operand.PC), (Operand.CP0,), fixed=True)
                if word in (0x40, 0xc0):  # SSNOP, EHB
                    return Form(())
                return Form((rt,), (rd,), pure=True)
        elif fn in (4, 6, 7) or wide and fn in (20, 22, 23):
            if not sa or sa == 1 and fn in (6, 22):
                return Form((rs, rt), (rd,), pure=True)
        elif fn == 15 and not (s or t or d):
            # SYNC orders memory operations, independent of its address.
            # Vendor and reserved stypes lack portable semantics.
            return Form((Operand.MEMORY,), (Operand.MEMORY,), fixed=sa not in (0, 4, 16, 17, 18, 19))
        elif fn == 1 and not sa and not (t & 2):  # MOVF / MOVT
            return Form((rs, rd, Operand.FCSR), (rd,))
        elif fn in (10, 11) and not sa:
            return Form((rs, rt, rd), (rd,))
        elif fn in (16, 18) and not (s or t or sa):
            return Form((Operand.HI if fn == 16 else Operand.LO,), (rd,))
        elif fn in (17, 19) and not (t or d or sa):
            return Form((rs,), (Operand.HI if fn == 17 else Operand.LO,))
        elif (24 <= fn <= 27 or wide and 28 <= fn <= 31) and not (d or sa):
            return Form((rs, rt), (Operand.HI, Operand.LO))
        elif not sa and (32 <= fn <= 39 or fn in (42, 43) or wide and 44 <= fn <= 47):
            return Form((rs, rt), (rd,), pure=fn not in (32, 34, 44, 46))
        elif fn in (48, 49, 50, 51, 52, 54):
            # TLT, TLTU and TNE are false on equal inputs. Unsigned
            # comparisons also cannot be less than the zero register.
            never = (rs == rt and fn in (50, 51, 54)) or (fn == 51 and not rt)
            return Form((rs, rt), fixed=not never)
    elif op == 1:
        if t in (8, 9, 10, 11, 12, 14):  # Immediate traps
            return Form((rs,), fixed=_may_trap(rs, t, word & 0xffff))
        if t == 31:  # SYNCI
            return Form((rs, Operand.MEMORY), (Operand.MEMORY,), fixed=True)
    elif op == 16:
        return _coprocessor_zero(word, wide, s, rt, rd, fn)
    elif op == 18:
        # The low 16 bits of a CP2 transfer are implementation-defined.
        if s in (0, 2, 3) or wide and s == 1:
            return Form((Operand.CP2,), (rt,), fixed=True)
        if s in (4, 6, 7) or wide and s == 5:
            return Form((rt, Operand.CP2), (Operand.CP2,), fixed=True)
        if s >= 16:  # Opaque coprocessor operation
            return Form((Operand.CP2, Operand.MEMORY), (Operand.CP2, Operand.MEMORY), fixed=True)
    elif op in (50, 54):
        return Form((rs, Operand.MEMORY, Operand.CP2), (Operand.CP2,), fixed=True)
    elif op in (58, 62):
        return Form((rs, Operand.CP2), (Operand.MEMORY,), fixed=True)
    elif op == 47 and t >> 2 in (1, 2, 3):  # CACHE tag and implementation-specific operations
        cp0, memory = Operand.CP0, Operand.MEMORY
        if t >> 2 == 1:  # Index Load Tag
            return Form((rs, memory), (cp0,), fixed=True)
        if t >> 2 == 2:  # Index Store Tag
            return Form((rs, memory, cp0), (memory,), fixed=True)
        return Form((rs, memory, cp0), (memory, cp0), fixed=True)
    elif op == 47:  # CACHE
        return Form((rs, Operand.MEMORY), (Operand.MEMORY,), fixed=True)
    elif op == 51 or op == 19 and fn == 15 and not sa:  # PREF, PREFX
        hint = t if op == 51 else d
        if hint in (0, 1, 4, 5, 6, 7) or hint >= 21:
            # PrepareForStore can zero a cache line on a miss. The remaining
            # unassigned hints have implementation-specific effects.
            fixed = hint >= 21 and hint != 25
            base = (rs,) if op == 51 else (rs, rt)
            return Form((*base, Operand.MEMORY), (Operand.MEMORY,), fixed=fixed)
    elif op == 15 and not s:
        return Form((), (rt,), pure=True)
    elif 8 <= op <= 14 or wide and op in (24, 25):
        return Form((rs,), (rt,), pure=op not in (8, 24))
    elif op == 28 and not sa:
        if fn == 2:
            return Form((rs, rt), (rd, Operand.HI, Operand.LO))
        if fn in (0, 1, 4, 5) and not d:
            return Form((rs, rt, Operand.HI, Operand.LO), (Operand.HI, Operand.LO))
        if t == d and (fn in (32, 33) or wide and fn in (36, 37)):
            return Form((rs,), (rd,), pure=True)
    elif op == 31:
        if fn == 32 and not s and sa in (2, 16, 24):
            return Form((rt,), (rd,), pure=True)
        if wide and fn == 36 and not s and sa in (2, 5):  # DSBH, DSHD
            return Form((rt,), (rd,), pure=True)
        if fn == 59 and not s and not sa:  # RDHWR, Volume II table 3.31
            if d == 29:
                return Form((Operand.USERLOCAL,), (rt,))
            if d <= 3 or d >= 30:
                # CPUNum and CC alias EBase and Count. Keep implementation-
                # defined registers in their original execution context.
                return Form((Operand.CP0,), (rt,), fixed=d >= 30)
        # DEXTM adds 32 to size, DEXTU to position. DEXT can
        # cross the low-word boundary without either adjustment.
        if (fn == 0 and d + sa < 32) or wide and (fn == 3 or fn in (1, 2) and d + sa < 32):
            return Form((rs,), (rt,), pure=True)
        # DINSM always ends in the upper word and starts in the lower.
        if (fn == 4 and sa <= d) or wide and (fn == 5 or fn in (6, 7) and sa <= d):
            return Form((rs, rt), (rt,), pure=True)
    elif op in (17, 19, 49, 53, 57, 61):
        try:
            reads, writes = _floating_point(wide, fr, word, op, s, t, d, sa, fn)
        except _OddDouble:
            if fr is not None:
                raise
            # One odd double selects single-register aliases for the entire word.
            reads, writes = _floating_point(wide, 1, word, op, s, t, d, sa, fn)
        # Vol II Fig. 2.23. Every CTC1 checks Cause.E unconditionally.
        # Only zeroing FEXR or FCSR necessarily clears all causes.
        trap = op == 17 and s == 6 and (t != 0 or d not in (26, 31))
        return Form(reads, writes, fixed=trap)
    elif op in (32, 33, 35, 36, 37) or wide and op in (39, 55):
        return Form((rs, Operand.MEMORY), (rt,))
    elif op in (34, 38) or wide and op in (26, 27):
        return Form((rs, rt, Operand.MEMORY), (rt,))
    elif op in (40, 41, 42, 43, 46) or wide and op in (44, 45, 63):
        return Form((rs, rt), (Operand.MEMORY,))
    elif op == 48 or wide and op == 52:
        return Form((rs, Operand.MEMORY), (rt, Operand.RESERVATION), fixed=True)
    elif op == 56 or wide and op == 60:
        return Form((rs, rt, Operand.RESERVATION), (rt, Operand.MEMORY, Operand.RESERVATION), fixed=True)
    raise ValueError(f"invalid or unsupported MIPS instruction {word:#010x}")


def _may_trap(rs: int, op: int, immediate: int) -> bool:
    if op == 11:  # TLTIU: no unsigned input can be less than zero.
        return immediate != 0
    if rs:
        return True
    # Only the sign and zero tests survive comparison with the zero GPR.
    if op == 8:  # TGEI
        return immediate == 0 or immediate >= 0x8000
    if op == 10:  # TLTI
        return 0 < immediate < 0x8000
    if op == 14:  # TNEI
        return immediate != 0
    return immediate == 0  # TGEIU and TEQI


def _coprocessor_zero(word: int, wide: bool, s: int, rt: int, rd: int, fn: int) -> Form:
    cp0 = Operand.CP0
    if (s in (0, 4) or wide and s in (1, 5)) and not (word & 0x7f8):
        selector = rd, word & 7
        # CP0 register 4, select 2 is also visible via RDHWR.
        control = (cp0, Operand.USERLOCAL) if selector == (4, 2) else (cp0,)
        if s < 4:
            # PRA rev 3.12 chs. 8–9. BadVAddr changes on exception entry,
            # which clears hazards. PRId, Config1 and Config3 are read-only
            # 32-bit registers. DMFC0 requires a 64-bit register (Vol II p. 150).
            # Keep reads ordered, including those that can move unchanged.
            movable = selector == (8, 0) or s == 0 and selector in {(15, 0), (16, 1), (16, 3)}
            return Form(control, (rt,), fixed=not movable)
        return Form((rt, cp0), control, fixed=True)
    if s == 11 and word & 0xffdf == 0x6000:  # DI, EI
        return Form((cp0,), (cp0, rt), fixed=True)
    if s in (10, 14) and not (word & 0x7ff):  # Shadow register sets
        # Previous and current sets may be the same. A write to a
        # different set preserves the current destination.
        if s == 10:
            return Form((cp0, rt), (rd,), fixed=bool(rt and rd))
        return Form((cp0, rt, rd), (cp0, rd), fixed=bool(rd))
    if word in (0x42000001, 0x42000002, 0x42000006, 0x42000008):  # TLB
        return Form((cp0, Operand.MEMORY), (cp0, Operand.MEMORY), fixed=True)
    if word == 0x42000018:  # ERET clears the LL bit.
        return Form((cp0,), (cp0, Operand.PC, Operand.RESERVATION), fixed=True)
    if word == 0x4200001f:  # DERET preserves it.
        return Form((cp0,), (cp0, Operand.PC), fixed=True)
    if s >= 16 and fn == 32:  # WAIT permits an implementation-specific code
        return Form((cp0,), (cp0,), fixed=True)
    raise ValueError(f"invalid or unsupported MIPS instruction {word:#010x}")


class _OddDouble(ValueError):
    """Only FR=1 can name an odd double operand."""


def _floating_point(
    wide: bool, fr: int | None, word: int, op: int, fmt: int, ft: int, fs: int, fd: int, fn: int,
) -> tuple[tuple[Field, ...], tuple[Field, ...]]:
    def fp(index: int, double: bool) -> tuple[int, ...]:
        if double and fr != 1:
            if index & 1:
                raise _OddDouble(f"odd MIPS O32 double register f{index}")
            return (32 + index, 33 + index)
        return (32 + index,)

    flags = Operand.FCSR
    if op in (49, 53, 57, 61):
        value = fp(ft, bool(op & 4))
        if op & 8:
            return (fmt, *value), (Operand.MEMORY,)
        return (fmt, Operand.MEMORY), value

    # Paired singles, long conversions and unaligned doubleword transfers
    # require FR=1, even on MIPS32. Each names one full physical FPR.
    a, b, dest = 32 + fs, 32 + ft, 32 + fd
    if op == 19:  # COP1X uses fmt as the base register or fourth FP operand.
        if fn == 5 and not fs:
            return (fmt, ft, Operand.MEMORY), (dest,)
        if fn == 13 and not fd:
            return (fmt, ft, a), (Operand.MEMORY,)
        if fn == 30:  # ALNV.PS takes a GPR byte selector.
            return (fmt, a, b), (dest,)
        if fn in (38, 46, 54, 62):
            return (32 + fmt, a, b, flags), (dest, flags)
        double = bool(fn & 1)
        if fn in (0, 1) and not fs:
            return (fmt, ft, Operand.MEMORY), fp(fd, double)
        if fn in (8, 9) and not fd:
            return (fmt, ft, *fp(fs, double)), (Operand.MEMORY,)
        if fn in (32, 33, 40, 41, 48, 49, 56, 57):
            return ((*fp(fmt, double), *fp(fs, double), *fp(ft, double), flags),
                    (*fp(fd, double), flags))
    elif fmt < 8 and not (fd or fn):
        rt = ft
        if fmt in (0, 4) or wide and fmt in (1, 5):
            value = fp(fs, False)
            return (value, (rt,)) if fmt < 4 else ((rt,), value)
        if fmt == 2 and fs == 0:  # CFC1 FIR (read-only)
            return (Operand.FIR,), (rt,)
        if fmt in (2, 6) and fs in (25, 26, 28, 31):
            if fmt == 2:
                return (flags,), (rt,)
            # FCCR, FEXR and FENR write disjoint views of FCSR.
            return ((rt,) if fs == 31 else (rt, flags)), (flags,)
        if fmt in (3, 7):
            # The high word aliases the adjacent O32 register in FR=0
            # and the parent FPR in FR=1. MTHC1 preserves its low word.
            high = fp(fs, True)
            if fmt == 3:
                return high, (rt,)
            return (rt, a), high
    elif fmt == 22:  # Paired single
        if fn >= 48 and not (fd & 7):  # Even FCC pair and two reserved bits
            return (a, b, flags), (flags,)
        if fn in (0, 1, 2):
            return (a, b, flags), (dest, flags)
        if fn in (44, 45, 46, 47):  # PLL, PLU, PUL, PUU
            return (a, b), (dest,)
        if fn == 17 and not (ft & 6):
            return (a, dest, flags), (dest,)
        if fn in (18, 19):
            return (a, dest, ft), (dest,)
        if not ft and fn in (5, 6, 7, 32, 40):
            if fn in (6, 32, 40):
                return (a,), (dest,)
            return (a, flags), (dest, flags)
    elif fmt in (16, 17):  # S or D
        if fmt == 16 and fn == 38:  # CVT.PS.S
            return (a, b), (dest,)
        if not ft and fn in (8, 9, 10, 11, 37):
            return (a, flags), (dest, flags)
        double = fmt == 17
        source = fp(fs, double)
        if fn >= 48 and not (fd & 3):  # C.cond, fd[4:2] selects FCC
            return (*source, *fp(ft, double), flags), (flags,)
        if fn in (0, 1, 2, 3):
            return (*source, *fp(ft, double), flags), (*fp(fd, double), flags)
        if (fn == 17 and not (ft & 2)) or fn in (18, 19):
            target = fp(fd, double)
            condition = flags if fn == 17 else ft
            return (*source, *target, condition), target
        if not ft:
            if fn == 6:  # MOV
                return source, fp(fd, double)
            if fn in (4, 5, 7, 21, 22):
                return (*source, flags), (*fp(fd, double), flags)
            if 12 <= fn <= 15 or fn == 36:
                return (*source, flags), (*fp(fd, False), flags)
            if fn == (32 if double else 33):
                return (*source, flags), (*fp(fd, not double), flags)
    elif fmt == 21 and not ft and fn in (32, 33):
        return (a, flags), (dest, flags)
    elif fmt == 20 and not ft and fn in (32, 33):
        return (*fp(fs, False), flags), (*fp(fd, fn == 33), flags)
    raise ValueError(f"invalid or unsupported MIPS floating-point instruction {word:#010x}")
