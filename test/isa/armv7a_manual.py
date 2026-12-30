"""ARMv7-A inventory helpers shared by CPU and device decode tests."""

from __future__ import annotations

from collections.abc import Iterator
import re

from ir import InstructionType
from test.isa.arm_manual import Effects
from test.isa.manual_cases import Expectation, lines


PROFILES = ("armv7a", "armv7a_thumb")


def encoded(profile: str, word: int) -> bytes:
    """Encode one 32-bit word with T32's leading halfword first."""
    if profile == "armv7a_thumb":
        word = (word >> 16) | (word & 65535) << 16
    return word.to_bytes(4, "little")


def thumbee_transitions() -> Iterator[tuple[str, Expectation]]:
    """DDI 0406C.c A9.3.1 T1 in Thumb state, with the ThumbEE extension."""
    state = "pc,system,xpsr"
    yield "enterx", Expectation(
        encoded("armv7a_thumb", 0xF3BF8F1F), InstructionType.BRANCH, "4", "fixed", state, state,
        "The next instruction must start at PC + 4 in ThumbEE state.",
    )
    yield "leavex", Expectation(encoded("armv7a_thumb", 0xF3BF8F0F), InstructionType.NOP, "+", "=", "-", "-")


def fp_legacy_forms(profile: str) -> Iterator[tuple[str, str, Expectation]]:
    """DDI 0406C.c A8.8.50 and DDI 0403E.e D2.3.1. An odd imm8 counts an extra word for writeback."""
    for load in (True, False):
        for mode, base, wb in (("ia", 1, False), ("ia", 1, True), ("db", 1, True),
                                ("ia", 13, True), ("db", 13, True)):
            for first, count in ((0, 1), (15, 1), (0, 16)):
                reg = "sp" if base == 13 else "r1"
                name = "fldm" if load else "fstm"
                registers = f"d{first}" if count == 1 else "d0-d15"
                source = f"{name}{mode}x {reg}{'!' if wb else ''},{{{registers}}}"
                word = 0xEC000B00 | (0x800000 if mode == "ia" else 0x1000000)
                word |= wb << 21 | load << 20 | base << 16 | first << 12 | (2 * count + 1)
                ds = {f"d{i}" for i in range(first, first + count)}
                rule = Effects({"fpscr", reg}, {"fpscr"})
                (rule.reads if load else rule.writes).add("mem")
                (rule.writes if load else rule.reads).update(ds)
                if wb:
                    rule.writes.add(reg)
                yield "A8.8.50", source, rule.expectation(encoded(profile, word), None)


def fp_pc_forms() -> Iterator[tuple[str, str, Expectation]]:
    """A8.8.332 and .412. A32 allows a PC base only in IA without writeback."""
    for load in (True, False):
        for cond, suffix in ((14, ""), (1, "ne")):
            for bank, first, count in (
                ("s", 0, 32), ("s", 31, 1), ("s", 1, 2), ("s", 0, 2), ("s", 0, 3),
                ("d", 0, 4), ("d", 16, 16), ("d", 31, 1), ("x", 0, 1), ("x", 0, 16),
            ):
                single = bank == "s"
                last = first + count - 1
                prefix = "s" if single else "d"
                registers = f"{prefix}{first}" + (f"-{prefix}{last}" if count > 1 else "")
                name = ("fldmiax" if load else "fstmiax") if bank == "x" else ("vldmia" if load else "vstmia")
                source = f"{name}{suffix} pc,{{{registers}}}"
                d, vd = (first % 2, first // 2) if single else divmod(first, 16)
                word = cond << 28 | 0x0C8F0A00 | d << 22 | load << 20 | vd << 12 | (not single) << 8
                imm = count if single else 2 * count + (bank == "x")
                rule = Effects({"pc", "fpscr"}, {"fpscr"}, InstructionType.PC_RELATIVE)
                if suffix:
                    rule.reads.add("xpsr")
                (rule.reads if load else rule.writes).add("mem")
                for reg in range(first, last + 1):
                    space = f"d{reg // 2 if single else reg}"
                    (rule.writes if load else rule.reads).add(space)
                    if load and single and not first <= reg ^ 1 <= last:
                        rule.reads.add(space)
                moved = None
                if count == 1:
                    rule.fixup = "A8.8.333 or .413 with a scaled offset of -32"
                    moved = encoded("armv7a", (word ^ 0x01800000) | 8)
                else:
                    rule.fixed = "The list starts at PC + 8 and the encoding has no address displacement."
                section = "A8.8.332" if load else "A8.8.412"
                yield section, source, rule.expectation(encoded("armv7a", word | imm), moved)


def cp15_selectors() -> Iterator[tuple[str, str, int, str]]:
    # The test operand registers are r2 and (for double transfers) r3.
    for line in lines("armv7a_cp15.txt"):
        crn, op1, crm, op2, access, *names = line.split()
        for index, name in enumerate(names):
            if crn == "-":
                assert len(names) == 1 and op2 == "-"
                word = 0xEC432F00 | int(op1) << 4 | int(crm)
                operands = f"p15,{op1},r2,r3,c{crm}"
            else:
                last = int(op2) + index
                assert 0 <= last < 8
                word = 0xEE002F10 | int(op1) << 21 | int(crn) << 16 | last << 5 | int(crm)
                operands = f"p15,{op1},r2,c{crn},c{crm},{last}"
            yield name, access, word, operands


def cp15_forms(profile: str) -> Iterator[tuple[str, str, Expectation]]:
    for name, access, word, operands in cp15_selectors():
        pair = ",r3," in operands
        regs = {"r2", "r3"} if pair else {"r2"}
        for operation in access:
            read = operation == "R"
            op = ("mrrc" if read else "mcrr") if pair else ("mrc" if read else "mcr")
            asm = f"{op} {operands}"
            raw = encoded(profile, word | (int(read) << 20))
            reads, writes = ({"system"}, regs) if read else (regs | {"system"}, {"system"})
            if operation in "MT":
                reads.add("mem")
                writes.add("mem")
            reason = "Changing instruction translation can unmap the relocated PC." if operation in "FT" else ""
            case = Expectation(raw, InstructionType.ARITHMETIC, "+", "fixed" if reason else "=",
                               ",".join(sorted(reads)), ",".join(sorted(writes)), reason)
            yield name, asm, case


def _registers(text: str) -> set[str]:
    result = set()
    for register in re.findall(r"[qdr]\d+|sp|lr", text):
        if register.startswith("q"):
            low = 2 * int(register[1:])
            result.update((f"d{low}", f"d{low + 1}"))
        else:
            result.add(register)
    return result


def neon_forms(profile: str) -> Iterator[tuple[str, str, Expectation]]:
    """Project the source operands onto D pairs, including lane merges and register lists."""
    for line in lines("armv7a_neon.txt"):
        section, access, arm, thumb, source = line.split(maxsplit=4)
        raw = bytes.fromhex(thumb if profile == "armv7a_thumb" else arm)
        op, operands = source.split()
        if operands.startswith("{"):
            vectors, address = operands.split("},")
            reads, writes = _registers(address), set()
            assert access in ("W", "A") if op.startswith("vld") else access == "R"
            if access == "R":
                reads.update(_registers(vectors))
                writes.add("mem")
            else:
                reads.add("mem")
                if access == "A":
                    reads.update(_registers(vectors))
                writes.update(_registers(vectors))
            if not address.endswith("]"):
                writes.update(_registers(address.split("]")[0]))
        else:
            assert access in ("W", "A", "P")
            destination, sources = operands.split(",", 1)
            reads = _registers(sources if access == "W" else operands)
            writes = _registers(operands if access == "P" else destination)
        reads.add("fpscr")
        writes.add("fpscr")
        case = Expectation(raw, InstructionType.ARITHMETIC, "+", "=",
                           ",".join(sorted(reads)), ",".join(sorted(writes)))
        yield section, source, case
