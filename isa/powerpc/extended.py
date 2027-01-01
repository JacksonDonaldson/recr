"""Operand constraints, execution context and register effects for Power ISA."""

from __future__ import annotations

from typing import NamedTuple

from ir import StateSpace
from isa.powerpc import encoding as enc
from isa.powerpc.opcodes import Opcode, lookup
from isa.powerpc.state import Form, State, spr_requires_context


RETURNS = {"rfebb", "rfid", "hrfid", "urfid", "rfscv"}
_FIXED = RETURNS | {
    # Exception and resume state, including the saved instruction address.
    "scv", "hashchk", "hashchkp", "stop", "wait",
    # Paired operations and branch history cannot tolerate an inserted transfer.
    "lbarx", "lharx", "lqarx", "stbcx.", "sthcx.", "stqcx.",
    "copy", "paste.", "cpabort", "clrbhrb", "mfbhrbe",
    # Execution mode, instruction visibility, translation and synchronization.
    "mtmsr", "mtmsrd", "icbi", "msgsync", "slbia", "slbiag", "slbie",
    "slbieg", "slbmte", "slbsync", "tlbie", "tlbiel", "tlbsync",
}


def requires_context(word: int, name: str) -> bool:
    if name == "mftb":  # The phased-out encoding behaves as MFSPR.
        return spr_requires_context((word >> 16 & 31) + 32 * (word >> 11 & 31), read=True)
    return name in _FIXED or (name == "bctar" and bool(word & 1))


def is_noop(word: int, name: str) -> bool:
    if name in ("tw", "td", "twi", "tdi"):
        tests = word >> 21 & 31
        if not tests:
            return True
        if name in ("tw", "td"):
            # Equal registers can only trap on equality.
            return word >> 16 & 31 == word >> 11 & 31 and not tests & 4
        # An unsigned value cannot be less than zero or greater than all ones.
        return (tests, word & 0xffff) in ((2, 0), (1, 0xffff))
    if name == "wait":
        # Book II p. 1029. Only WC=2 defines a reserved PL as a no-op.
        return word >> 21 & 3 == 2 and bool(word & 0x30000)
    if name in ("mfspr", "mtspr", "mftb"):
        return 808 <= (word >> 16 & 31) + 32 * (word >> 11 & 31) <= 811
    return False


_ACCESS_SIZE = {
    "plbz": 1, "pstb": 1, "plha": 2, "plhz": 2, "psth": 2,
    "plwa": 4, "plwz": 4, "plfs": 4, "plxssp": 4, "pstw": 4, "pstfs": 4, "pstxssp": 4,
    "pld": 8, "plfd": 8, "plxsd": 8, "pstd": 8, "pstfd": 8, "pstxsd": 8,
    "plq": 16, "plxv": 16, "pstq": 16, "pstxv": 16, "plxvp": 32, "pstxvp": 32,
}

_INDEXED_SIZE = {
    name: width
    for width, names in (
        (1, "lbarx lbzcix lbzux lbzx lvebx lxsibzx lxvrbx stbcix stbcx. stbux stbx stvebx stxsibx stxvrbx"),
        (2, "lharx lhaux lhax lhbrx lhzcix lhzux lhzx lvehx lxsihzx lxvrhx "
            "sthbrx sthcix sthcx. sthux sthx stvehx stxsihx stxvrhx"),
        (4, "lfiwax lfiwzx lfsux lfsx lvewx lwarx lwaux lwax lwbrx lwzcix lwzux lwzx "
            "lxsiwax lxsiwzx lxsspx lxvrwx lxvwsx stfiwx stfsux stfsx stvewx stwbrx "
            "stwcix stwcx. stwux stwx stxsiwx stxsspx stxvrwx"),
        (8, "ldarx ldbrx ldcix ldux ldx lfdux lfdx lxsdx lxvdsx lxvrdx stdbrx stdcix "
            "stdcx. stdux stdx stfdux stfdx stxsdx stxvrdx"),
        (16, "lfdpx lqarx lvx lvxl lxvb16x lxvd2x lxvh8x lxvw4x lxvx stfdpx stqcx. "
             "stvx stvxl stxvb16x stxvd2x stxvh8x stxvw4x stxvx"),
        (32, "lxvpx stxvpx"),
        (127, "lswx stswx"),  # XER supplies a seven-bit count.
    )
    for name in names.split()
}


class XAccess(NamedTuple):
    width: int
    offset: int | None = None  # None selects RB as the index.
    alignment: int = 1
    update: bool = False
    requires_alignment: bool = False


def x_access(word: int, wide: bool) -> XAccess | None:
    """Distinguish RA+RB transfers from forms using the RB field for a count or selector."""
    try:
        name = lookup(word, wide).name
    except ValueError:
        return None
    b = word >> 11 & 31
    if name == "dcbz":
        # Book II §1.1 and Book III §6.7. The cache block size is unknown.
        # All possible aligned blocks fit in the smallest supported page.
        return XAccess(4096, alignment=4096)
    if name in ("copy", "paste."):
        return XAccess(128, alignment=128, requires_alignment=True)
    if name in ("lswi", "stswi"):
        return XAccess(b or 32, offset=0)
    if name in ("lxvl", "lxvll", "stxvl", "stxvll"):
        return XAccess(16, offset=0)  # RB limits the transfer to at most 16 bytes.
    if name in ("lwat", "ldat", "stwat", "stdat"):
        size = 4 if name in ("lwat", "stwat") else 8
        # Bounded decrement also reads the preceding element. Bounded
        # increment, increment-if-equal and twin stores use the next one.
        return XAccess(size * (2 if b in (24, 25, 28) else 1), offset=-size if b == 28 else 0)
    width = _INDEXED_SIZE.get(name)
    if width is None:
        return None
    alignment = 16 if name in ("lvx", "lvxl", "stvx", "stvxl") else 1
    return XAccess(width, alignment=alignment, update=name.endswith("ux"))


def displacement_form(name: str) -> bool:
    return name == "paddi" or name in _ACCESS_SIZE


def access_size(word: int) -> int:
    """Size in bytes for unprefixed D, DS and DQ memory operations."""
    op = word >> 26
    if op == 6:
        return 32
    if op in (46, 47):  # LMW, STMW
        return 4 * (32 - (word >> 21 & 31))
    if op == 56:
        return 16
    if op in (57, 61):
        return (16, 16, 8, 4)[word & 3]
    if op == 58:
        return 4 if word & 3 == 2 else 8
    if op == 62:
        return 16 if word & 3 == 2 else 8
    if 40 <= op <= 45:
        return 2
    if op in (34, 35, 38, 39):
        return 1
    return 8 if op in (50, 51, 54, 55) else 4


def _forbidden_suffix(word: int) -> bool:
    # PNOP permits even unassigned suffixes, but excludes transfers,
    # context synchronization (except ISYNC) and service processor attention.
    if word & 0xfc0007fe == 0x200:
        return True
    try:
        name = lookup(word, mode64=True).name
    except ValueError:
        return False
    return (name in RETURNS or name in ("b", "bc", "bclr", "bcctr", "bctar", "sc", "scv")
            or name in ("mtmsr", "mtmsrd") and not word & 0x10000)


def validate(word: int, opcode: Opcode) -> None:
    """Check constraints between operand fields that masks cannot express."""
    name = opcode.name
    t, a, b = word >> 21 & 31, word >> 16 & 31, word >> 11 & 31
    if name == "wait" and t & 3 == 3:
        raise ValueError("reserved PowerPC WAIT WC")
    if name in ("bclr", "bcctr", "bctar"):
        # Book I Figure 2.7 reserves BH=2 and BH=1 outside BCLR.
        hint = word >> 11 & 3
        if hint == 2 or hint == 1 and name != "bclr":
            raise ValueError("reserved PowerPC indirect branch hint")
    if name == "sc" and (word >> 5 & 127) > 2:  # Book I §2.6. SCV uses all 128 levels.
        raise ValueError("reserved PowerPC SC level")
    if displacement_form(name) and word & (1 << 52) and a:
        raise ValueError("PC-relative PowerPC instructions require RA=0")
    if name == "pnop" and _forbidden_suffix(word & 0xffffffff):
        raise ValueError("invalid PowerPC PNOP suffix")
    if name in ("lq", "plq", "lqarx") and (t == a or name == "lqarx" and t == b):
        raise ValueError("PowerPC quadword load overlaps address register")
    if name in ("mfocrf", "mtocrf") and (word >> 12 & 255).bit_count() != 1:
        raise ValueError("expected one PowerPC condition field")
    if (name == "darn" and a == 3) or (name == "addex" and word & 0x600):
        raise ValueError(f"reserved PowerPC {name} selector")
    if name in ("ldat", "lwat") and b not in (*range(9), 16, 24, 25, 28):
        raise ValueError("reserved PowerPC load atomic function")
    if name in ("stdat", "stwat") and b not in (*range(8), 24):
        raise ValueError("reserved PowerPC store atomic function")
    if name == "lswi" and (a - t) % 32 < ((b or 32) + 3) // 4:
        raise ValueError("PowerPC LSWI overlaps address register")
    if name == "lswx" and t in (a, b):
        raise ValueError("PowerPC LSWX overlaps address register")
    if name in ("hashst", "hashstp", "hashchk", "hashchkp") and not a:
        raise ValueError(f"PowerPC {name} requires a nonzero base")
    if name == "tlbiel" and a >> 2 == 3:
        raise ValueError("PowerPC TLBIEL does not support group invalidation")
    if opcode.reads is None:
        return
    operands = (opcode.reads + " " + opcode.writes).split()
    if (t & 1 and ("rp" in operands or "fpt" in operands)
            or a & 1 and ("fpa" in operands or "xap" in operands)
            or b & 1 and "fpb" in operands):
        raise ValueError(f"odd PowerPC register pair for {name}")
    if "acc" in operands and "xb" in operands:
        for source in (a + ((word & 4) << 3), b + ((word & 2) << 4)):
            if t <= source < t + 4:
                raise ValueError("PowerPC matrix input overlaps accumulator")


def prefixed_addresses(prefix: int, word: int, pc: int, mask: int,
                       values: dict[int, set[int]]) -> tuple[set[int], int]:
    """Return possible effective addresses and access width (zero for PADDI)."""
    if pc % 64 == 60:
        return set(), 0
    pair = prefix << 32 | word
    try:
        opcode = lookup(pair, mask > 0xffffffff)
        validate(pair, opcode)
    except ValueError:
        return set(), 0
    if not displacement_form(opcode.name):
        return set(), 0
    a = word >> 16 & 31
    bases = {0} if not a else values.get(a, set())
    if prefix & (1 << 20):
        bases = {pc}
    offset = enc.data_offset(pair)
    return {(base + offset) & mask for base in bases}, _ACCESS_SIZE.get(opcode.name, 0)


def effects(state: State, word: int, opcode: Opcode) -> tuple[list[StateSpace], list[StateSpace]]:
    """Resolve register fields in the suffix, or in the sole instruction word."""
    if opcode.name in ("hashchk", "hashchkp"):
        reads, writes, _ = state.effects(word, Form.TRAP)
        reads.append(state.spr(469 if opcode.name == "hashchkp" else 468))
        return sorted(reads, key=lambda r: r.name), writes
    if opcode.name in ("scv", "bctar"):
        form = Form.TRAP if opcode.name == "scv" else Form.BRANCH
        return state.effects(word, form)[:2]

    t, a, b, c = (word >> shift & 31 for shift in (21, 16, 11, 6))
    fields = {"t": t, "a": a, "b": b, "c": c}
    vector = state.vector

    def resolve(operands: str) -> list[StateSpace]:
        result: set[StateSpace] = set()
        for role in operands.split():
            if role == "base":
                if word & (1 << 52) and displacement_form(opcode.name):
                    result.add(state.pc)
                elif a:
                    result.add(state.gpr[a])
            elif role in ("record", "vrc", "rcxer"):
                if word & (1024 if role == "vrc" else 1):
                    result.add(state.xer if role == "rcxer" else state.cr)
            elif role == "spr":
                result.add(state.spr(a + 32 * b))
            elif role == "gprs":
                result.update(state.gpr)
            elif role == "string":
                result.update(state.gpr[(t + i) % 32] for i in range(((b or 32) + 3) // 4))
            elif role == "atomic":
                if b <= 8 or b == 16:
                    result.add(state.gpr[(t + 1) % 32])
                if b == 16:
                    result.add(state.gpr[(t + 2) % 32])
            elif role == "rp":
                result.update(state.gpr[t:t + 2])
            elif role == "acc":
                # Each accumulator overlays a group of four VSRs.
                result.update(vector[t:t + 4])
            elif role == "xp":
                first = (t & 30) + 32 * (t & 1)
                result.update(vector[first:first + 2])
            elif role == "xap":
                first = a + ((word & 4) << 3)
                result.update(vector[first:first + 2])
            elif role in ("dq", "px", "splat"):
                shift = {"dq": 3, "px": 26, "splat": 16}[role]
                result.add(vector[t + 32 * (word >> shift & 1)])
            elif role in ("fpt", "fpa", "fpb"):
                first = fields[role[-1]]
                result.update(state.fpr[first:first + 2])
            elif len(role) == 2 and role[0] in "rfvx" and role[1] in fields:
                index = fields[role[1]]
                if role[0] == "x":
                    shift = {"t": 0, "a": 2, "b": 1, "c": 3}[role[1]]
                    result.add(vector[index + 32 * (word >> shift & 1)])
                elif role[0] == "v":
                    result.add(vector[32 + index])
                else:
                    result.add((state.gpr if role[0] == "r" else state.fpr)[index])
            elif role in ("cr", "ctr", "fpscr", "lr", "memory", "pc", "reservation", "xer"):
                result.add(getattr(state, role))
            else:
                result.add(state.system_register(role))
        return sorted(result, key=lambda s: s.name)

    return resolve(opcode.reads or ""), resolve(opcode.writes)
