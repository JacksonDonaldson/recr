"""Expand MIPS operands into canonical registers, memory and ABI call effects."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from ir import StateSpace, StateSpaceKind
from isa.mips.forms import Form, Operand, classify
from isa.mips.memory import access_width


@dataclass(frozen=True)
class Effects:
    reads: tuple[StateSpace, ...]
    writes: tuple[StateSpace, ...]
    fixed: bool = False
    pure: bool = False


class State:
    def __init__(self, width: int, release: int, fr: int | None) -> None:
        self.release = release
        self.fr = fr
        self.wide = width == 8
        middle = "a4 a5 a6 a7 t0 t1 t2 t3" if self.wide else "t0 t1 t2 t3 t4 t5 t6 t7"
        names = f"zero at v0 v1 a0 a1 a2 a3 {middle} s0 s1 s2 s3 s4 s5 s6 s7 t8 t9 k0 k1 gp sp fp ra hi lo pc"
        self.reg = tuple(StateSpace(StateSpaceKind.REGISTER, name, width) for name in names.split())
        self._ram = {n: StateSpace(StateSpaceKind.MEMORY, "memory", n) for n in (0, 1, 2, 4, 8)}
        self.memory = self._ram[0]
        self.reservation = StateSpace(StateSpaceKind.FLAG, "reservation", 1)
        self.ra, self.hi, self.lo, self.pc = self.reg[31:]
        self.fp = tuple(StateSpace(StateSpaceKind.REGISTER, f"f{i}", 8) for i in range(32))
        self.cp0 = StateSpace(StateSpaceKind.REGISTER, "cp0", width)
        self.cp2 = StateSpace(StateSpaceKind.REGISTER, "cp2", width)
        self.fir = StateSpace(StateSpaceKind.REGISTER, "fir", 4)
        self.fcsr = StateSpace(StateSpaceKind.FLAG, "fcsr", 4)
        self.userlocal = StateSpace(StateSpaceKind.REGISTER, "userlocal", width)
        self.volatile = (*self.reg[1:16], *self.reg[24:26], self.ra, self.hi, self.lo, self.pc,
                         *self.fp[:24 if self.wide else 20], self.fcsr, self.memory)
        self.arguments = (*self.reg[4:12 if self.wide else 8], self.reg[25], self.reg[28], self.reg[29],
                          *self.fp[12:20 if self.wide else 16], self.fcsr, self.memory)

        self._operands = {
            Operand.CP0: (self.cp0,), Operand.CP2: (self.cp2,),
            Operand.HI: (self.hi,), Operand.LO: (self.lo,), Operand.PC: (self.pc,),
            Operand.RESERVATION: (self.reservation,),
            Operand.FIR: (self.fir,), Operand.FCSR: (self.fcsr,), Operand.USERLOCAL: (self.userlocal,),
            Operand.ARGUMENTS: self.arguments, Operand.VOLATILE: self.volatile,
            Operand.SYSTEM: (*self.reg[1:], *self.fp, self.fcsr, self.userlocal, self.memory,
                             self.cp0, self.cp2, self.reservation),
        }

    def form(self, word: int) -> Form:
        return classify(word, self.wide, self.release, self.fr)

    def overwrites(self, word: int, index: int) -> bool:
        try:
            effects = self.effects(word)
        except ValueError:
            return False
        reg = self.reg[index]
        return not effects.fixed and reg in effects.writes and reg not in effects.reads

    @lru_cache(maxsize=16384)
    def effects(self, word: int) -> Effects:
        form = self.form(word)

        def resolve(fields: tuple[int | Operand, ...]) -> tuple[StateSpace, ...]:
            result = []
            for field in fields:
                if field is Operand.MEMORY:
                    result.append(self._ram[access_width(word)])
                elif isinstance(field, Operand):
                    result.extend(self._operands[field])
                elif field:
                    result.append(self.reg[field] if field < 32 else self.fp[field - 32])
            return tuple(dict.fromkeys(result))

        return Effects(resolve(form.inputs), resolve(form.outputs), form.fixed, form.pure)
