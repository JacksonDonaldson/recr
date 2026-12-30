"""ARM DDI 0406C.c CP14 register and memory transfers, independent of Capstone."""

from __future__ import annotations

from collections.abc import Iterator

from ir import InstructionType as Kind
from test.isa.armv7a_manual import encoded
from test.isa.manual_cases import Expectation, lines


def _registers() -> Iterator[tuple[str, str, int, int, int, int]]:
    for row in lines("armv7a_cp14.txt"):
        span, access, name = row.split()
        start, _, end = span.partition("-")
        for number in range(int(start), int(end or start) + 1):
            crn, rest = divmod(number, 128)
            opc2, crm = divmod(rest, 16)
            yield name + (str(crm) if end else ""), access, 0, crn, crm, opc2
    # Tables A2-14 and A2-16. These instructions execute in ARM or Thumb state.
    for opcode, names in ((6, ("TEECR", "TEEHBR")), (7, ("JIDR", "JOSCR", "JMCR"))):
        for crn, name in enumerate(names):
            yield name, "R" if name == "JIDR" else "RW", opcode, crn, 0, 0


def register_forms(profile: str) -> Iterator[tuple[str, str, Expectation]]:
    for name, access, op1, crn, crm, op2 in _registers():
        operands = f"p14,{op1},r2,c{crn},c{crm},{op2}"
        for action in access:
            write = action == "W"
            word = 0xEE002E10 if write else 0xEE102E10
            raw = encoded(profile, word | op1 << 21 | crn << 16 | op2 << 5 | crm)
            reads = "r2,system" if write else "system"
            writes = {"R": "r2", "W": "system", "S": "r2,system"}[action]
            yield name, ("mcr " if write else "mrc ") + operands, Expectation(
                raw, Kind.ARITHMETIC, "+", "=", reads, writes,
            )
    # C6-1. Only the top four flag bits are replaced.
    yield "DBGDSCRint", "mrc p14,0,APSR_nzcv,c0,c1,0", Expectation(
        encoded(profile, 0xEE10FE11), Kind.ARITHMETIC, "+", "=", "system,xpsr", "xpsr",
    )
    for name, crm in (("DBGDRAR", 1), ("DBGDSAR", 2)):
        yield name, f"mrrc p14,0,r2,r3,c{crm}", Expectation(
            encoded(profile, 0xEC532E00 | crm), Kind.ARITHMETIC, "+", "=", "system", "r2,r3",
        )


def memory_forms(profile: str) -> Iterator[tuple[str, str, Expectation]]:
    """A8.8.55–56, .198 and C8.3.3–4. Each DCC transfer accesses one word."""
    for op, name, load in (("ldc", "DBGDTRTXint", 0x100000), ("stc", "DBGDTRRXint", 0)):
        source = f"{op} p14,c5,"
        for address, word, base, writeback in (
            ("[r2,#12]", 0xED825E03, "r2", False), ("[sp,#-12]", 0xED0D5E03, "sp", False),
            ("[r2,#12]!", 0xEDA25E03, "r2", True), ("[sp,#-12]!", 0xED2D5E03, "sp", True),
            ("[sp],#12", 0xECAD5E03, "sp", True), ("[r2],#-12", 0xEC225E03, "r2", True),
            ("[r2],{41}", 0xEC825E29, "r2", False),
        ):
            reads = ("mem," if load else "") + base + ",system"
            writes = ("" if load else "mem,") + (base + "," if writeback else "") + "system"
            yield name, source + address, Expectation(
                encoded(profile, word | load), Kind.ARITHMETIC, "+", "=", reads, writes,
            )
        if not load and profile == "armv7a_thumb":
            continue
        reads, writes = ("mem,pc,system", "system") if load else ("pc,system", "mem,system")
        for disp, word, moved in ((12, 0xED8F5E03, 0xED0F5E05), (-12, 0xED0F5E03, 0xED0F5E0B)):
            yield name, source + f"[pc,#{disp}]", Expectation(
                encoded(profile, word | load), Kind.PC_RELATIVE, "+", encoded(profile, moved | load).hex(),
                reads, writes,
            )
        if profile == "armv7a":
            yield name, source + "[pc],{41}", Expectation(
                encoded(profile, 0xEC8F5E29 | load), Kind.PC_RELATIVE, "+", "fixed", reads, writes,
                "Unindexed PC addresses have no displacement. The low byte encodes a coprocessor option.",
            )


def cp14_forms(profile: str) -> Iterator[tuple[str, str, Expectation]]:
    yield from register_forms(profile)
    yield from memory_forms(profile)
