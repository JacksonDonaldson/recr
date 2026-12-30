"""x87 logical stack operations from Intel SDM vol. 1 §§8.1.2, 8.1.8–10.

Use the individual Operation pseudocode in vol. 2A (F2XM1 through
FYL2XP1). The IR exposes logical ST(i) registers rather than physical
register numbers. Pushing shifts old ST(0)..ST(6) up, popping shifts
old ST(1)..ST(7) down. The condition codes are folded into flags.
"""

from __future__ import annotations

from test.isa.intel_operands import Operands, registers

CONTROL = frozenset("""
    FCLEX FNCLEX FINIT FNINIT FLDCW FLDENV FNSTCW FSTCW FNSTSW FSTSW
    FNSTENV FSTENV FRSTOR FSAVE FNSAVE FWAIT WAIT
""".split())
_NO_WAIT = {"FNCLEX", "FNINIT", "FNSAVE", "FNSTCW", "FNSTENV", "FNSTSW"}
# Vol. 1 §8.1.8. The flat environment omits the deprecated CS/DS fields.
ENV = {
    "FPUControlWord", "FPUStatusWord", "FPUTagWord", "FPUInstructionPointer",
    "FPUDataPointer", "FPULastInstructionOpcode",
}
ST = registers("ST", 8)
PUSH = registers("ST", 7)


def x87(op: Operands) -> tuple[set[str], set[str]]:
    reads, writes = _operands(op)
    # Vol. 1 §§8.1.7 and 8.5.1.1. A source or push checks for an
    # empty or occupied slot. A result, pop or FFREE updates the
    # affected tags while preserving the others. FINCSTP/FDECSTP
    # only rotate TOP. The tags follow physical register numbers.
    if op.name not in CONTROL | {"FNOP", "FINCSTP", "FDECSTP"}:
        reads.add("FPUTagWord")
        if writes & ST or op.name == "FFREE":
            writes.add("FPUTagWord")
    # SDM vol. 2 FPU Flags Affected. Every covered x87 operation sets,
    # loads, clears or leaves undefined at least one of C0..C3. The IR
    # tracks both the flags alias and the containing status word. This
    # includes C1 after FADD and C2 and the quotient bits after FPREM.
    writes |= {"FPUStatusWord", "flags"}
    if op.name not in _NO_WAIT:
        # Check pending unmasked exceptions. The control word also
        # supplies precision and rounding (e.g. RC for FRNDINT).
        reads |= {"FPUStatusWord", "FPUControlWord"}
    elif op.name == "FNSTCW":
        # The store does not wait, but leaves C0..C3 undefined while
        # preserving the remainder of the status word.
        reads.add("FPUStatusWord")
    return reads, writes


def _operands(op: Operands) -> tuple[set[str], set[str]]:
    name, args = op.name, op.args
    values = op.states(*args)
    if name in {"WAIT", "FWAIT"}:
        return set(), set()
    if name == "FLDCW":
        return values, {"FPUControlWord"}
    if name in {"FNSTCW", "FSTCW"}:
        return {"FPUControlWord"}, values
    if name in {"FNSTSW", "FSTSW"}:
        return {"FPUStatusWord"}, values
    if name in {"FCLEX", "FNCLEX"}:
        return {"FPUStatusWord"}, {"FPUStatusWord"}
    if name in {"FINIT", "FNINIT"}:
        return set(), ENV | {"flags"}
    if name == "FRSTOR":
        return values, ENV | ST
    if name == "FLDENV":
        # Vol. 1 §8.1.7. Reclassify nonempty slots from the data
        # already in the FPU. FRSTOR supplies new data as well.
        return values | ST, set(ENV)
    if name in {"FNSTENV", "FSTENV"}:
        # Vol. 3A §14.2.1. Saving full tags can inspect each slot.
        return ENV | ST, values | {"FPUControlWord"}
    if name in {"FNSAVE", "FSAVE"}:
        return ENV | ST, values | ENV

    reads = {"ST0"}
    writes = {"FPUInstructionPointer"}
    # Vol. 1 §§8.1.8–10. A memory operand can update FDP. Without one
    # FDP is undefined. FOP can update on exceptions or in compatibility
    # mode. The remaining §8.3.11 controls only record their own FIP.
    if name not in {"FNOP", "FINCSTP", "FDECSTP", "FFREE"}:
        writes |= {"FPUDataPointer", "FPULastInstructionOpcode"}
    if name in {"FLD", "FILD", "FBLD", "FLD1", "FLDL2T", "FLDL2E", "FLDPI", "FLDLG2", "FLDLN2", "FLDZ",
                "FPTAN", "FSINCOS", "FXTRACT"}:
        return values | PUSH, writes | ST
    if name in {"FST", "FIST", "FSTP", "FISTP", "FISTTP", "FBSTP"}:
        writes.update(values)
        if name.endswith("P"):
            # FSTP ST(i) overwrites its destination before shifting.
            reads |= ST - values
            writes |= PUSH
    elif name in {"FADD", "FMUL", "FDIV", "FDIVR", "FSUB", "FSUBR", "FIADD", "FIMUL", "FIDIV", "FIDIVR",
                  "FISUB", "FISUBR", "FABS", "FCHS", "FCOS", "FSIN", "FSQRT", "F2XM1", "FRNDINT"}:
        reads |= values
        writes.add(args[0] if len(args) == 2 else "ST0")
    elif name in {"FADDP", "FMULP", "FDIVP", "FDIVRP", "FSUBP", "FSUBRP", "FYL2X", "FYL2XP1", "FPATAN"}:
        return set(ST), writes | PUSH
    elif name in {"FPREM", "FPREM1", "FSCALE"}:
        reads.add("ST1")
        writes.add("ST0")
    elif name in {"FCOM", "FCOMP", "FCOMPP", "FUCOM", "FUCOMP", "FUCOMPP", "FICOM", "FICOMP", "FTST", "FXAM",
                  "FCOMI", "FUCOMI", "FCOMIP", "FUCOMIP"}:
        if name not in {"FTST", "FXAM"}:
            reads |= values or {"ST1"}
        if name.endswith("P"):
            reads |= ST
            writes |= PUSH
    elif name in {"FCMOVB", "FCMOVBE", "FCMOVE", "FCMOVNB", "FCMOVNBE", "FCMOVNE", "FCMOVNU", "FCMOVU"}:
        reads = op.states(args[1], "flags")
        writes.add("ST0")
    elif name == "FXCH":
        # The implicit form exchanges with ST(1). C1 is cleared.
        reads |= values or {"ST1"}
        writes |= reads
    elif name in {"FDECSTP", "FINCSTP"}:
        # TOP wraps across the whole logical stack. C1 is cleared.
        return set(ST), writes | ST
    elif name == "FFREE":
        # ST(i) selects a tag. Its data is neither consumed nor changed.
        return set(), writes
    elif name == "FNOP":
        return set(), writes
    else:
        raise ValueError(f"no SDM x87 operation for {name}")
    return reads, writes
