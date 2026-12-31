"""Validate classic PowerPC operands and recover canonical state effects."""

from __future__ import annotations

from enum import Enum, auto

from ir import StateSpace, StateSpaceKind
from isa.powerpc.encoding import NOP


# Indexed memory operations, keyed by extended opcode. The update forms
# modify RA even though it appears as an input in assembler syntax.
_LOAD_RESERVE = {20, 84}
_STORE_CONDITIONAL = {150, 214}
_LOAD = {23, 55, 87, 119, 279, 311, 343, 375, 534, 790, 21, 53, 341, 373, 532} | _LOAD_RESERVE
_STORE = {151, 183, 215, 247, 407, 439, 662, 918, 149, 181, 660} | _STORE_CONDITIONAL
_FLOAT_LOAD = {535, 567, 599, 631}
_FLOAT_STORE = {663, 695, 727, 759, 983}
_UPDATE = {55, 119, 311, 375, 53, 373, 183, 247, 439, 181, 567, 631, 695, 759}
_DOUBLE = {21, 53, 341, 373, 532, 84, 149, 181, 660, 214, 27, 58, 539, 794, 986, 570}
_BINARY = {8, 10, 11, 40, 75, 136, 138, 235, 266, 459, 491, 9, 73, 233, 457, 489}
_UNARY = {104, 200, 202, 232, 234}
_LOGICAL = {24, 28, 60, 124, 284, 316, 412, 444, 476, 536, 792, 27, 539, 794}
_COUNT = {26, 922, 954, 58, 986, 538, 570}
_CR_LOGIC = {33, 129, 193, 225, 257, 289, 417, 449}


class Form(Enum):
    NOP = auto()
    TRAP = auto()
    BRANCH = auto()
    IMMEDIATE = auto()
    COMPARE = auto()
    ROTATE = auto()
    LOGICAL_IMMEDIATE = auto()
    CONDITION = auto()
    BARRIER = auto()
    MULTIPLE = auto()
    MEMORY = auto()
    SELECT = auto()
    VSX_MEMORY = auto()
    VSX_LOGIC = auto()
    SPECIAL = auto()
    MOVE_CR = auto()
    ARITHMETIC = auto()
    LOGICAL = auto()
    FLOAT = auto()


def _memory_format(word: int) -> tuple[bool, bool, bool]:
    """Return load, floating-point and update bits for D, DS and X forms."""
    op, xo = word >> 26, word >> 1 & 1023
    if op == 31:
        return xo in _LOAD or xo in _FLOAT_LOAD, xo in _FLOAT_LOAD or xo in _FLOAT_STORE, xo in _UPDATE
    if op in (58, 62):
        return op == 58, False, word & 3 == 1
    return op in (32, 33, 34, 35, 40, 41, 42, 43, 48, 49, 50, 51), op >= 48, bool(op & 1)


def classify(word: int, wide: bool) -> Form:
    """Validate operand combinations for the classic instruction families."""
    op, xo = word >> 26, word >> 1 & 1023
    t, a, b = word >> 21 & 31, word >> 16 & 31, word >> 11 & 31
    if word == NOP:
        return Form.NOP
    if word == 0x63FF0000:  # EXSER (ori 31,31,0), Book III §9.2.1
        return Form.BARRIER
    if op in (3, 17) or op == 31 and xo == 4 or wide and (op == 2 or op == 31 and xo == 68):
        return Form.TRAP
    if op in (16, 18) or op == 19 and not word & 0xE000 and (xo == 16 or xo == 528 and t & 4):
        return Form.BRANCH
    if op in (7, 8, 12, 13, 14, 15):
        return Form.IMMEDIATE
    if op in (10, 11) or op == 31 and xo in (0, 32) and not word & 1:
        if not t & 2 and (wide or not t & 1):
            return Form.COMPARE
    if op in (20, 21, 23) or wide and op == 30:
        return Form.ROTATE
    if 24 <= op <= 29:
        return Form.LOGICAL_IMMEDIATE
    if op == 19 and xo in _CR_LOGIC | {0} and not word & 1:
        return Form.CONDITION
    if op == 19 and xo == 150 or op == 31 and xo in (598, 854):
        return Form.BARRIER
    if op in (46, 47):
        if op == 47 or a < t:
            return Form.MULTIPLE
    elif 32 <= op <= 55 or op in (58, 62) or op == 31 and xo in _LOAD | _STORE | _FLOAT_LOAD | _FLOAT_STORE:
        load, floating, update = _memory_format(word)
        if op == 31:
            # The low bit is an optional hint on lwarx and ldarx.
            invalid_bit = xo not in _LOAD_RESERVE and bool(word & 1) != (xo in _STORE_CONDITIONAL)
            if (not wide and xo in _DOUBLE) or invalid_bit:
                raise ValueError(f"invalid PowerPC indexed transfer {word:#010x}")
        if op in (58, 62) and (not wide or word & 3 > (2 if op == 58 else 1)):
            raise ValueError(f"invalid PowerPC DS-form transfer {word:#010x}")
        if not update or a and (not load or floating or t != a):
            return Form.MEMORY
    elif op == 31:
        if xo & 31 == 15 and not word & 1:
            return Form.SELECT
        if xo in (780, 844, 908, 972):
            return Form.VSX_MEMORY
        if xo in (339, 467) and not word & 1:
            return Form.SPECIAL
        if xo in (19, 144) and not word & 1:
            return Form.MOVE_CR
        code = xo & 511
        if code in _BINARY | _UNARY:
            if (not wide and code in (9, 73, 233, 457, 489)
                    or code in _UNARY and b or xo & 512 and code in (9, 11, 73, 75)):
                raise ValueError(f"invalid PowerPC arithmetic instruction {word:#010x}")
            return Form.ARITHMETIC
        if xo in _LOGICAL | _COUNT | {824, 826, 827}:
            if (wide or xo not in _DOUBLE | {826, 827}) and (xo not in _COUNT or not b):
                return Form.LOGICAL
    elif op == 60 and word & 0x7F8 in (0x410, 0x450, 0x490, 0x4D0, 0x510):
        return Form.VSX_LOGIC
    elif op in (59, 63):
        if (op == 63 and xo in (0, 12, 14, 15, 32, 40, 72, 136, 264, 814, 815, 846)
                or xo & 31 in (18, 20, 21, 22, 23, 24, 25, 26, 28, 29, 30, 31)):
            return Form.FLOAT
    raise ValueError(f"invalid or unsupported PowerPC instruction {word:#010x}")


# Book III Table 5.1. Accesses to saved exception state copy register
# contents, independently of the current instruction address. Exception
# returns and the instructions that implicitly save a PC remain fixed.
_SPR_TRANSFERS = {
    1: "xer", 3: "dscr", 8: "lr", 9: "ctr", 17: "dscr", 18: "dsisr", 19: "dar",
    26: "srr0", 27: "srr1", 256: "vrsave", 272: "sprg0", 273: "sprg1", 274: "sprg2",
    275: "sprg3", 304: "hsprg0", 305: "hsprg1", 306: "hdsisr", 307: "hdar",
    314: "hsrr0", 315: "hsrr1", 339: "heir", 496: "usprg0", 497: "usprg1",
    506: "usrr0", 507: "usrr1", 815: "tar", 816: "asdr",
}
# Read-only views and reads of controls whose writes can change access,
# execution, priority, event delivery or timekeeping (III Tables 13.1–2).
_SPR_READS = {
    13: "amr", 22: "dec", 29: "amr", 48: "pidr", 61: "iamr", 136: "ctrl", 153: "fscr",
    157: "uamor", 159: "pspb", 176: "dpdes", 180: "dawr0", 181: "dawr1", 186: "rpr",
    187: "ciabr", 188: "dawrx0", 189: "dawrx1", 190: "hfscr", 259: "sprg3",
    268: "tb", 269: "tb", 287: "pvr", 308: "spurr", 309: "purr", 310: "hdec",
    313: "hrmor", 318: "lpcr", 319: "lpidr", 336: "hmer", 337: "hmeer", 338: "pcr",
    349: "amor", 446: "tir", 455: "hdexcr", 464: "ptcr", 468: "hashkeyr", 469: "hashpkeyr",
    471: "hdexcr", 505: "urmor", 511: "smfctrl",
    769: "mmcr2", 782: "mmcr1", 785: "mmcr2", 798: "mmcr1", 800: "bescr", 801: "bescr",
    802: "bescr", 803: "bescr", 804: "ebbhr", 805: "ebbrr", 806: "bescr", 812: "dexcr",
    823: "psscr", 828: "dexcr", 849: "vtb", 855: "psscr", 896: "ppr", 898: "ppr", 1023: "pir",
}
# Write-only controls and registers that can observe a trampoline's
# extra branches, completed instructions and samples (III §§8.8, 10.2, 11).
_SPR_NAMES = _SPR_TRANSFERS | _SPR_READS | {
    28: "cfar", 152: "ctrl", 284: "tb", 285: "tb", 286: "tb", 848: "ic",
    736: "sier2", 737: "sier3", 752: "sier2", 753: "sier3", 768: "sier", 784: "sier",
    738: "mmcr3", 754: "mmcr3", 770: "mmcra", 786: "mmcra", 779: "mmcr0", 795: "mmcr0",
    780: "siar", 796: "siar",
    781: "sdar", 797: "sdar", **{base + n: f"pmc{n}" for base in (770, 786) for n in range(1, 7)},
}
_SPR_32 = {18, 48, 136, 152, 159, 188, 189, 256, 287, 306, 319, *range(771, 777), *range(787, 793), 1023}


def spr_requires_context(number: int, *, read: bool) -> bool:
    # Never infer placement for an unassigned direction or implementation-specific SPR.
    return number not in _SPR_TRANSFERS and not (read and number in _SPR_READS)


class State:
    def __init__(self, width: int) -> None:
        def register(name: str, size: int = width) -> StateSpace:
            return StateSpace(StateSpaceKind.REGISTER, name, size)

        self.gpr = tuple(register(f"r{i}") for i in range(32))
        self.wide = width == 8
        self.vsr = tuple(register(f"vs{i}", 16) for i in range(64)) if self.wide else ()
        self.fpr = self.vsr[:32] if self.wide else tuple(register(f"f{i}", 16) for i in range(32))
        # Keep the original scalar names and call ABI on PPC32. Vector and
        # floating-point operands referring to the same VSR must alias.
        self.vector = self.vsr or self.fpr + tuple(register(f"vs{i}", 16) for i in range(32, 64))
        self.pc, self.lr, self.ctr = register("pc"), register("lr"), register("ctr")
        self.cr = StateSpace(StateSpaceKind.FLAG, "cr", 4)
        self.xer = register("xer")
        self.ppr = register("ppr", 8)
        self.fpscr = register("fpscr", 4)
        self.memory = StateSpace(StateSpaceKind.MEMORY, "memory", 0)
        self.reservation = register("reservation")
        self.inputs = {*self.gpr[1:11], *self.fpr[1:14], self.cr, self.memory}
        self.inputs.update(self.vsr[34:46])
        self.clobbers = {
            self.gpr[0], *self.gpr[3:13], *self.fpr[:14], *self.vsr[14:52], self.lr, self.ctr,
            self.cr, self.xer, self.fpscr, self.memory, self.reservation,
        }

    def system_register(self, name: str) -> StateSpace:
        return StateSpace(StateSpaceKind.REGISTER, name, 4 if name in ("vrsave", "vscr") else self.pc.size)

    def spr(self, number: int) -> StateSpace:
        if number in (896, 898):  # Book II Fig. 3.1, PPR32 is the upper word.
            return self.ppr
        if number in (1, 8, 9):
            return {1: self.xer, 8: self.lr, 9: self.ctr}[number]
        name = _SPR_NAMES.get(number, f"spr{number}")
        return StateSpace(StateSpaceKind.REGISTER, name, 4 if number in _SPR_32 else self.pc.size)

    def effects(self, word: int, form: Form) -> tuple[list[StateSpace], list[StateSpace], bool]:
        op, xo = word >> 26, (word >> 1) & 1023
        t, a, b = word >> 21 & 31, word >> 16 & 31, word >> 11 & 31
        rt, ra, rb = self.gpr[t], self.gpr[a], self.gpr[b]
        reads, writes = set(), set()
        fixed = False
        record = False
        if form is Form.NOP:
            pass
        elif form is Form.TRAP:
            reads.update((*self.gpr, *self.fpr, *self.vsr, self.pc, self.system_register("msr"), *self.clobbers))
            writes.update(reads)
            # Book III §§4.3.1, 7.5. SCV saves the return address and MSR
            # in LR and CTR, already included in the ABI clobbers.
            if op != 17 or not word & 1:
                writes.update((self.spr(26), self.spr(27)))
            fixed = True
        elif form is Form.BRANCH:
            writes.add(self.pc)
            if op == 19:
                reads.add(self.spr(815) if xo == 560 else self.lr if xo == 16 else self.ctr)
            elif not word & 2:
                reads.add(self.pc)
            if op != 18:
                if not t & 16:
                    reads.add(self.cr)
                if not t & 4:
                    reads.add(self.ctr)
                    writes.add(self.ctr)
            if word & 1:
                reads.update(self.inputs)
                reads.add(self.pc)
                writes.update(self.clobbers)
                # BL/BCL can materialize the current PC in LR.
                fixed = True
        elif form is Form.IMMEDIATE:
            if a or op not in (14, 15):
                reads.add(ra)
            writes.add(rt)
            if op in (8, 12, 13):
                writes.add(self.xer)
            record = op == 13
        elif form is Form.COMPARE:
            reads.update((ra, self.xer))
            if op == 31:
                reads.add(rb)
            writes.add(self.cr)
        elif form is Form.ROTATE:
            reads.add(rt)
            if op == 20 or op == 30 and (word >> 2 & 7) == 3:
                reads.add(ra)
            if op == 23 or op == 30 and word & 16:
                reads.add(rb)
            writes.add(ra)
            record = bool(word & 1)
        elif form is Form.LOGICAL_IMMEDIATE:
            reads.add(rt)
            writes.add(ra)
            record = op >= 28
        elif form is Form.CONDITION:
            reads.add(self.cr)
            writes.add(self.cr)
        elif form is Form.BARRIER:
            reads.add(self.memory)
            writes.add(self.memory)
            fixed = True
        elif form is Form.MULTIPLE:
            if a:
                reads.add(ra)
            (writes if op == 46 else reads).update(self.gpr[t:])
            (reads if op == 46 else writes).add(self.memory)
        elif form is Form.MEMORY:
            load, floating, update = _memory_format(word)
            if op == 31:
                reads.add(rb)
                if xo in _LOAD_RESERVE or xo in _STORE_CONDITIONAL:
                    fixed = True
                    writes.add(self.reservation)
                    if not load:
                        reads.update((self.reservation, self.xer))
                        writes.add(self.cr)
            if update:
                writes.add(ra)
            if a:
                reads.add(ra)
            (writes if load else reads).add(self.fpr[t] if floating else rt)
            (reads if load else writes).add(self.memory)
        elif form is Form.SELECT:
            reads.update((rb, self.cr))
            if a:
                reads.add(ra)
            writes.add(rt)
        elif form is Form.VSX_MEMORY:
            load = xo in (780, 844)
            reads.add(rb)
            if a:
                reads.add(ra)
            (writes if load else reads).add(self.vector[t + 32 * (word & 1)])
            (reads if load else writes).add(self.memory)
        elif form is Form.VSX_LOGIC:
            reads.add(self.vector[a + 32 * (word >> 2 & 1)])
            reads.add(self.vector[b + 32 * (word >> 1 & 1)])
            writes.add(self.vector[t + 32 * (word & 1)])
        elif form is Form.SPECIAL:
            number = a + 32 * b
            if number == 158 and xo == 467:
                # Book III p. 1105. MTSPR 158 tests MSR.PR but ignores RS.
                return [self.system_register("msr")], [], False
            spr = self.spr(number)
            fixed = spr_requires_context(number, read=xo == 339)
            reads.add(spr if xo == 339 else rt)
            writes.add(rt if xo == 339 else spr)
            if xo == 467:
                # Book III §§4, 5.3–4, 11.4. Restricted views, partial writes
                # and denied priorities can retain bits of the full register.
                if number in (13, 29, 61, 284, 285, 286, 336, 769, 770, 779, 800, 801, 802, 803, 823, 896, 898):
                    reads.add(spr)
                if number in (13, 29, 61, 157):
                    reads.add(self.spr(349))  # AMOR masks privileged updates.
                if number == 13:
                    reads.add(self.spr(157))  # UAMOR masks problem-state updates.
        elif form is Form.MOVE_CR:
            if xo == 19:
                reads.add(self.cr)
                writes.add(rt)
            elif word >> 12 & 255:  # MTCRF with FXM=0 selects no fields.
                reads.add(rt)
                writes.add(self.cr)
        elif form is Form.ARITHMETIC:
            code = xo & 511
            reads.add(ra)
            if code in _BINARY:
                reads.add(rb)
            if code in (136, 138, 200, 202, 232, 234):
                reads.add(self.xer)
            if xo & 512 or code in (8, 10, 136, 138, 200, 202, 232, 234):
                writes.add(self.xer)
            writes.add(rt)
            record = bool(word & 1)
        elif form is Form.LOGICAL:
            reads.add(rt)
            if xo in _LOGICAL:
                reads.add(rb)
            if xo in (792, 794, 824, 826, 827):
                writes.add(self.xer)
            writes.add(ra)
            record = bool(word & 1)
            if t == a == b and not record:
                if xo == 444:  # Book II §§3.2, 4.3.3 and Book III Fig. 5.12
                    if t == 26:
                        reads.add(self.memory)  # MISO refers to preceding stores.
                    else:
                        # Even unassigned self-ORs may change priority.
                        writes.add(self.ppr)
                        # Only these selectors set PRI for every privilege level.
                        if t not in (31, 1, 6, 2, 5):
                            reads.add(self.ppr)
                elif xo == 28 and t in (0, 1):
                    # Book III §11.3 reserves these ANDs as PMU probes.
                    reads.add(self.pc)
                    fixed = True
        elif form is Form.FLOAT:
            code = xo & 31
            if op == 63 and xo in (0, 32):
                reads.update((self.fpr[a], self.fpr[b]))
                writes.add(self.cr)
            elif op == 63 and xo in (12, 14, 15, 40, 72, 136, 264, 814, 815, 846):
                reads.add(self.fpr[b])
                writes.add(self.fpr[t])
            elif code in (18, 20, 21, 22, 23, 24, 25, 26, 28, 29, 30, 31):
                if code not in (22, 24, 26):
                    reads.add(self.fpr[a])
                if code != 25:
                    reads.add(self.fpr[b])
                if code in (23, 25, 28, 29, 30, 31):
                    reads.add(self.fpr[word >> 6 & 31])
                writes.add(self.fpr[t])
            reads.add(self.fpscr)
            writes.add(self.fpscr)
            if word & 1:
                writes.add(self.cr)
        if record:
            reads.add(self.xer)
            writes.add(self.cr)
        return sorted(reads, key=lambda s: s.name), sorted(writes, key=lambda s: s.name), fixed
