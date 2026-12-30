"""RV32GC and RV64GC from RISC-V 20260120, C 2.0 §§27.1.2–8.

Expand all three compressed quadrants using Table 4 and the instruction
format diagrams. These profiles have no Zc additions beyond C itself.
The psABI register names let the scalar manual rules handle the expansions.
"""

from __future__ import annotations

from dataclasses import replace

from test.isa.manual_cases import Expectation
from test.isa.riscv_manual import scalar_case


_X = ("zero ra sp gp tp t0 t1 t2 s0 s1 a0 a1 a2 a3 a4 a5 a6 a7 "
      "s2 s3 s4 s5 s6 s7 s8 s9 s10 s11 t3 t4 t5 t6").split()
_F = ("ft0 ft1 ft2 ft3 ft4 ft5 ft6 ft7 fs0 fs1 fa0 fa1 fa2 fa3 fa4 fa5 fa6 fa7 "
      "fs2 fs3 fs4 fs5 fs6 fs7 fs8 fs9 fs10 fs11 ft8 ft9 ft10 ft11").split()

# Encoded bit positions in decreasing order of immediate significance.
_CJ = (12, 8, 10, 9, 6, 7, 2, 11, 5, 4, 3)
_CB = (12, 6, 5, 2, 11, 10, 4, 3)
_CI = (12, 6, 5, 4, 3, 2)


def _bits(word: int, fields: tuple[int, ...], *, signed: bool = False) -> int:
    value = -1 if signed and word & (1 << fields[0]) else 0
    for bit in fields:
        value = 2 * value + ((word >> bit) & 1)
    return value


def _memory(bits: int, word: int) -> str | None:
    # §27.1.3. Stack offsets are CI/CSS. The other forms use CL/CS
    # and three-bit registers. The scaled offsets are always unsigned.
    stack = word & 3 == 2
    store = bool(word & 0x8000)
    fmt = word >> 13 & 3
    fp = fmt == 1 or (fmt == 3 and bits == 32)
    double = fmt == 1 or (fmt == 3 and bits == 64)
    if stack:
        base = "sp"
        if store:
            reg = word >> 2 & 31
            fields = (9, 8, 7, 12, 11, 10) if double else (8, 7, 12, 11, 10, 9)
        else:
            reg = word >> 7 & 31
            if reg == 0 and not fp:
                return None
            fields = (4, 3, 2, 12, 6, 5) if double else (3, 2, 12, 6, 5, 4)
    else:
        base = _X[8 + (word >> 7 & 7)]
        reg = 8 + (word >> 2 & 7)
        fields = (6, 5, 12, 11, 10) if double else (5, 12, 11, 10, 6)
    offset = _bits(word, fields) * (8 if double else 4)
    name = ("f" if fp else "") + ("s" if store else "l") + ("d" if double else "w")
    return f"c.{name}{'sp' if stack else ''} {(_F if fp else _X)[reg]},{offset}({base})"


def _assembly(bits: int, word: int) -> str | None:
    quadrant, op = word & 3, word >> 13
    rd, rs2 = word >> 7 & 31, word >> 2 & 31
    dest, source = _X[rd], _X[rs2]
    compact = _X[8 + (rd & 7)]
    other = _X[8 + (rs2 & 7)]
    imm = _bits(word, _CI, signed=True)
    if quadrant == 0:
        if op == 0:
            offset = 4 * _bits(word, (10, 9, 8, 7, 12, 11, 5, 6))
            return f"c.addi4spn {other},sp,{offset}" if offset else None
        return None if op == 4 else _memory(bits, word)
    if quadrant == 2:
        if op == 0:
            shamt = imm & 63
            return f"c.slli {dest},{shamt}" if shamt < bits else None
        if op != 4:
            return _memory(bits, word)
        # §27.1.4 and §27.1.5.6. CR overloads depend on *both* fields.
        if word & 0x1000:
            if rs2:
                return f"c.add {dest},{source}"
            return f"c.jalr {dest}" if rd else "c.ebreak"
        if rs2:
            return f"c.mv {dest},{source}"
        return f"c.jr {dest}" if rd else None
    assert quadrant == 1
    if op == 0:
        # §27.1.5.5 and Table 3. Only imm=0, rd=x0 is canonical NOP.
        # HINTs retain their computational form, even with a discarded rd.
        return "c.nop" if not rd and not imm else f"c.addi {dest},{imm}"
    if op == 1 and bits == 64:
        return f"c.addiw {dest},{imm}" if rd else None
    if op in (1, 5):
        jump = "c.jal" if op == 1 else "c.j"
        return f"{jump} .{2 * _bits(word, _CJ, signed=True):+d}"
    if op in (6, 7):
        branch = "c.beqz" if op == 6 else "c.bnez"
        return f"{branch} {compact},.{2 * _bits(word, _CB, signed=True):+d}"
    if op == 2:
        return f"c.li {dest},{imm}"
    if op == 3:
        if not imm:
            return None
        if rd == 2:
            return f"c.addi16sp sp,{16 * _bits(word, (12, 4, 3, 5, 2, 6), signed=True)}"
        return f"c.lui {dest},0x{imm & 0xfffff:x}"
    assert op == 4
    funct = word >> 10 & 3
    if funct < 2:
        shamt = imm & 63
        op_name = ("c.srli", "c.srai")[funct]
        return f"{op_name} {compact},{shamt}" if shamt < bits else None
    if funct == 2:
        return f"c.andi {compact},{imm}"
    name = ("sub", "xor", "or", "and", "subw", "addw", "", "")[(word >> 10 & 4) | (word >> 5 & 3)]
    if not name or bits == 32 and name.endswith("w"):
        return None
    return f"c.{name} {compact},{other}"


def compressed_case(bits: int, word: int) -> tuple[str, Expectation] | None:
    assembly = _assembly(bits, word)
    if assembly is None:
        return None
    raw = word.to_bytes(2, "little")
    mnemonic = assembly.split()[0]
    if mnemonic not in {"c.j", "c.jal", "c.beqz", "c.bnez"}:
        return assembly, scalar_case(assembly, raw, raw)
    # Choose a move toward the target so even both displacement limits
    # have a legal second placement. Reinsert every bit from the diagram.
    offset = int(assembly.rsplit(".", 1)[1])
    move = 2 if offset >= 0 else -2
    if mnemonic == "c.jal" and offset == 4:
        move = -2  # Moving forward would put the return address at the callee entry.
    fields = _CJ if mnemonic in {"c.j", "c.jal"} else _CB
    patched = word
    for bit, field in enumerate(reversed(fields), 1):
        patched &= ~(1 << field)
        patched |= ((offset - move) >> bit & 1) << field
    expected = scalar_case(assembly, raw, patched.to_bytes(2, "little"))
    return assembly, replace(expected, move=move)


def is_hint(word: int) -> bool:
    """Table 3, for a legal C encoding. HINTs can lack an assembler spelling."""
    quadrant, op = word & 3, word >> 13
    rd = word >> 7 & 31
    if quadrant == 1:
        if op == 0:
            return (rd == 0) != (_bits(word, _CI) == 0)
        if op in (2, 3):
            return rd == 0
        return op == 4 and not (word & 0x800) and not _bits(word, _CI)
    if quadrant == 2:
        if op == 0:
            return rd == 0 or not _bits(word, _CI)
        return op == 4 and rd == 0 and bool(word & 0x7c)
    return False
