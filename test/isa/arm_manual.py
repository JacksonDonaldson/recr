"""ARM instruction semantics for the GNU source in manual/arm.txt.

The index gives the exact DDI 0403E.e A7.7 and DDI 0406C.c A8.8 section
for each operation. M33 additions use DDI 0553A.e C2.4. Work from the
assembly operands, without disassembling the GNU bytes. Reassemble changes
to the PC operand at a word-aligned destination in test_arm_manual.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from ir import InstructionType
from test.isa.manual_cases import Expectation


@dataclass
class Effects:
    reads: set[str] = field(default_factory=set)
    writes: set[str] = field(default_factory=set)
    kind: InstructionType = InstructionType.ARITHMETIC
    targets: str = "+"
    fixup: str = ""
    fixed: str = ""
    move: int = 32
    context_dependent: bool = False

    def expectation(self, data: bytes, moved: bytes | None) -> Expectation:
        assert (moved is not None) == bool(self.fixup)
        assert not (self.fixed and self.fixup)
        relocation = moved.hex() if moved else "fixed" if self.fixed else "="
        return Expectation(data, self.kind, self.targets, relocation,
                           ",".join(sorted(self.reads)) or "-", ",".join(sorted(self.writes)) or "-",
                           self.fixed, self.move)

    def flags(self) -> None:
        # Every partial xPSR write preserves the other fields.
        self.reads.add("xpsr")
        self.writes.add("xpsr")


def _registers(operands: str) -> list[str]:
    """Include addressing registers and Rs in register-controlled shifts (A8.4.2)."""
    return re.findall(r"\b(?:r\d+|lr|sp|pc|[sd]\d+)\b", operands)


def _canonical(register: str) -> str:
    if re.fullmatch("s[0-9]+", register):
        return f"d{int(register[1:]) // 2}"
    return register


def _destinations(effect: Effects, registers: list[str]) -> None:
    # DDI 0403E.e A2.5. Each even/odd pair of singles aliases one D.
    for register in registers:
        canonical = _canonical(register)
        effect.writes.add(canonical)
        if canonical != register and f"s{int(register[1:]) ^ 1}" not in registers:
            effect.reads.add(canonical)


def _relative(effect: Effects, source: str) -> int:
    """A8.8.12, .18, .25, .29. GNU .+n names the target relative to the site."""
    prefix, dot, text = source.rpartition(".")
    assert dot and text.startswith(("+", "-")), source
    target = int(text)
    if source.startswith(("cbz ", "cbnz ")):
        # CBZ/CBNZ T1 only branch forwards from PC+4.
        effect.move = -32
    effect.fixup = f"{prefix}.{target - effect.move:+}"
    return target


def _call(effect: Effects, profile: str, exception: bool) -> None:
    # AAPCS32 §§6.1, 6.3, 6.5, 7.1.2 and ir.md. Unknown calls may read
    # arguments and memory, clobber volatile registers and lose reservations.
    args = {"r0", "r1", "r2", "r3"}
    effect.reads.update(args | {"sp", "pc", "mem"})
    effect.writes.update(args | {"r12", "lr", "pc", "xpsr", "mem", "reservation"})
    if profile != "m3":
        arguments = {"fpscr", *(f"d{i}" for i in range(8))}
        effect.reads.update(arguments)
        effect.writes.update(arguments)
        if profile in ("arm", "thumb"):
            effect.writes.update(f"d{i}" for i in range(16, 32))
    if exception:
        # A handler has access to the saved context, including nonvolatile state.
        effect.reads.update(effect.writes | {"system", *(f"r{i}" for i in range(4, 12))})
        if profile != "m3":
            effect.reads.update(f"d{i}" for i in range(8, 16))
        effect.writes.update(effect.reads)


_CONDITIONS = "eq ne cs cc mi pl vs vc hi ls ge lt gt le".split()
_TRANSFER = {base + cond: base for base in ("b", "bl", "bx", "blx") for cond in ("", *_CONDITIONS)}


def _control(effect: Effects, profile: str, source: str, op: str, operands: str) -> None:
    regs = _registers(operands)
    effect.reads.update(regs)
    effect.writes.add("pc")
    base = _TRANSFER.get(op, op)
    conditional = base != op
    if conditional:
        effect.reads.add("xpsr")
    if base in ("bl", "blx", "svc", "bkpt", "udf"):
        exception = base in ("svc", "bkpt", "udf")
        # A conditional call can fall through even if the target never
        # returns. An immediate BLX also switches instruction state.
        effect.context_dependent = conditional or base == "blx" and not regs
        _call(effect, profile, exception)
        if exception or regs:
            effect.kind, effect.targets = InstructionType.CALL_INDIRECT, "*,+"
            effect.fixed = ("The exception handler observes the exception PC." if exception else
                            "BLX changes LR and can switch instruction state.")
        else:
            effect.kind = InstructionType.CALL
            effect.targets = f"{int(operands[1:])},+"
            if profile == "arm" or base == "blx":
                effect.fixed = "Preserve the original A32 or interworking call's LR value (ir.md)."
            elif int(operands[1:]) == 4:
                effect.fixed = "BL to the next instruction can expose the original return address through LR."
            else:
                _relative(effect, source)
    elif base == "bx":
        if operands == "lr":
            effect.kind, effect.targets = InstructionType.RET, "+" if conditional else "-"
        else:
            effect.kind, effect.targets = InstructionType.BRANCH, "?,+" if conditional else "?"
    elif base in ("tbb", "tbh"):
        effect.reads.update(("mem", "pc"))
        effect.kind, effect.targets = InstructionType.BRANCH, "?"
        effect.fixed = "The table entries are branch offsets from this PC (A7.7.185)."
    else:
        assert base in ("b", "cbz", "cbnz")
        effect.kind = InstructionType.BRANCH
        effect.reads.add("pc")
        target = _relative(effect, source)
        effect.targets = str(target) + (",+" if conditional or base != "b" else "")


# A7.7.41–73, 94–101, 159–173, 235–236, 251–252, 258–259.
# A8.8.57–92, .126–133, .199–220, .229. DDI 0553A.e C2.4 LDA/STL.
_LOADS = set("ldr ldrb ldrh ldrd ldrsb ldrsh ldrt ldrbt ldrht ldrsbt ldrsht vldr".split())
_STORES = set("str strb strh strd strt strbt strht vstr".split())
_EXCLUSIVE = {base + size for base in ("ldrex", "strex", "ldaex", "stlex") for size in ("", "b", "h", "d")}
_ORDERED = {base + size for base in ("lda", "stl", "ldaex", "stlex") for size in ("", "b", "h")}
_MEMORY = _LOADS | _STORES | _EXCLUSIVE | _ORDERED | {"pld", "pli", "swp", "swpb"}
_MULTIPLE = {"pop", "push", "vpop", "vpush"} | {
    base + mode for base in ("ldm", "stm", "vldm", "vstm") for mode in ("ia", "db", "da", "ib")
}


def _multiple(effect: Effects, op: str, operands: str) -> None:
    before, opening, body = operands.partition("{")
    assert opening and body.endswith("}"), operands
    base = before.rstrip("!,") or "sp"
    effect.reads.add(base)
    if not before or "!" in before:
        effect.writes.add(base)
    regs = _registers(body)
    if "-" in body:
        lo, hi = regs
        assert lo[0] == hi[0]
        regs = [f"{lo[0]}{i}" for i in range(int(lo[1:]), int(hi[1:]) + 1)]
    if op.lstrip("v").startswith(("ldm", "pop")):
        effect.reads.add("mem")
        _destinations(effect, regs)
        if "pc" in regs:
            if op == "pop":
                effect.kind, effect.targets = InstructionType.RET, "-"
            else:
                effect.kind, effect.targets = InstructionType.BRANCH, "?"
    else:
        effect.reads.update(map(_canonical, regs))
        effect.writes.add("mem")


def _memory(effect: Effects, source: str, op: str, operands: str) -> None:
    before, opening, address = operands.partition("[")
    assert opening and "]" in address, source
    data = _registers(before)
    base, *indices = _registers(address)
    effect.reads.update((base, *indices))
    if "]!" in address or "]," in address:  # A8.5 pre/post-indexed writeback.
        effect.writes.add(base)
    if op in _ORDERED:
        effect.reads.update(("mem", "system"))
        effect.writes.add("system")
    if op in _EXCLUSIVE:
        effect.writes.add("reservation")
        if op.startswith("st"):
            effect.reads.add("reservation")
    if op.startswith(("ld", "vld")):
        effect.reads.add("mem")
        _destinations(effect, data)
        if "pc" in data:
            effect.kind, effect.targets = InstructionType.BRANCH, "?"
    elif op not in ("pld", "pli"):
        if op in _EXCLUSIVE or op.startswith("swp"):
            effect.writes.add(data.pop(0))
        if op.startswith("swp"):
            effect.reads.add("mem")
        effect.reads.update(map(_canonical, data))
        effect.writes.add("mem")
    if base == "pc":
        # Literal forms use PC+8 in ARM and Align(PC+4,4) in Thumb.
        # Both bases advance by exactly the move for a word-aligned delta.
        displacement = int(address.split("#")[1].removesuffix("]"))
        if displacement in (-1020, -4095):
            effect.move = -32
        effect.fixup = f"{source.split('#')[0]}#{displacement - effect.move}]"
        if effect.kind is not InstructionType.BRANCH:
            effect.kind = InstructionType.PC_RELATIVE


# Only the operations whose pseudocode writes APSR.GE or APSR.Q update
# those flags. In particular, parallel saturating and halving forms do not.
_GE = {s + op for s in ("s", "u") for op in ("add16", "add8", "sub16", "sub8", "asx", "sax")}
_Q = set("""
    qadd qdadd qdsub qsub smlabb smlabt smlatb smlatt smlad smladx smlawb smlawt
    smlsd smlsdx smuad smuadx ssat ssat16 usat usat16
""".split())
_LONG = set("smlal smlalbb smlalbt smlaltb smlaltt smlald smlaldx smlsld smlsldx smull umaal umlal umull".split())
_SETFLAGS = set("adc add and asr bic eor lsl lsr mla mov mul mvn orn orr ror rrx rsb rsc sbc sub".split())
_COMPARE = {"cmp", "cmn", "teq", "tst"}
_ALU = _GE | _Q | _LONG | _SETFLAGS | _COMPARE | set("""
    addw bfc bfi clz mls movt movw pkhbt pkhtb qadd16 qadd8 qasx qsax qsub16 qsub8
    rbit rev rev16 revsh sbfx sdiv sel shadd16 shadd8 shasx shsax shsub16 shsub8
    smmla smmlar smmls smmlsr smmul smmulr smulbb smulbt smultb smultt smulwb smulwt
    smusd smusdx subw sxtab sxtab16 sxtah sxtb sxtb16 sxth ubfx udiv uhadd16 uhadd8
    uhasx uhsax uhsub16 uhsub8 uqadd16 uqadd8 uqasx uqsax uqsub16 uqsub8 usad8 usada8
    uxtab uxtab16 uxtah uxtb uxtb16 uxth
""".split())


def _integer(effect: Effects, profile: str, op: str, operands: str) -> None:
    if op.startswith("mov") and op[3:] in _CONDITIONS:
        op = "mov"
        effect.reads.add("xpsr")
    if op.endswith("s") and op[:-1] in _SETFLAGS:
        op = op[:-1]
        effect.flags()
    assert op in _ALU, f"missing ARM operation rule for {op}"
    if op in _GE | _Q | _COMPARE:
        effect.flags()
    if op in ("adc", "sbc", "rsc", "rrx", "sel") or operands.endswith(",rrx"):
        effect.reads.add("xpsr")
    regs = _registers(operands)
    if op in _COMPARE:
        effect.reads.update(regs)
    elif op in _LONG:
        assert len(regs) == 4 and regs[0] != regs[1]
        effect.writes.update(regs[:2])
        effect.reads.update(regs[2:] if op in ("umull", "smull") else regs)
    else:
        rd, *sources = regs
        effect.writes.add(rd)
        effect.reads.update(sources)
        if op in ("bfc", "bfi", "movt") or (
            operands.count(",") == 1 and op in _SETFLAGS - {"mov", "mvn", "rrx"}
        ):
            effect.reads.add(rd)
        if rd == "pc":
            if op == "mov" and operands == "pc,lr":
                effect.kind, effect.targets = InstructionType.RET, "-"
            else:
                effect.kind, effect.targets = InstructionType.BRANCH, "?"
        if "pc" in effect.reads:
            if rd != "pc":
                effect.kind = InstructionType.PC_RELATIVE
            if op == "mov" and operands == "r0,pc":
                # A32 PC+8 and Thumb PC+4, word-aligned at the inventory base.
                effect.move = -4
                effect.fixup = "add r0,pc,#4" if profile == "arm" else "adr.n r0,.+8"
            elif op == "lsl" and operands == "r0,pc,#1":
                # (0x400000 + 8) << 1 = 0x800010 = 0x800004 + 8 + 4.
                effect.move = 0x400004
                effect.fixup = "add r0,pc,#4"
            elif op == "eor" and sources == ["pc", "pc"]:
                pass  # Both inputs are the same word, so the result is zero.
            elif op == "mov" and operands == "r9,pc" and profile != "arm":
                effect.fixed = "A narrow Thumb ADR can only write a low register."
            elif op == "add" and operands == "pc,r8" and profile != "arm":
                effect.fixed = "The narrow high-register ADD has no field for adjusting its PC input."
            else:
                raise AssertionError(f"missing PC relocation rule for {op} {operands}")


_FP_ALU = set("""
    vabs vadd vcvt vcvta vcvtb vcvtm vcvtn vcvtp vcvtr vcvtt vdiv vfma vfms vfnma vfnms
    vmaxnm vminnm vmla vmls vmul vneg vnmla vnmls vnmul vrinta vrintm vrintn vrintp
    vrintr vrintx vrintz vseleq vselge vselgt vselvs vsqrt vsub
""".split())


def _float(effect: Effects, op: str, operands: str) -> None:
    """A7.7.224–260. Integer flags and FPSCR are distinct even for compares."""
    regs = _registers(operands)
    if op in ("vcmp", "vcmpe", "vmsr"):
        effect.reads.update(map(_canonical, regs))
    elif op == "vmrs":
        if operands.startswith("apsr_nzcv,"):
            effect.flags()
        else:
            effect.writes.update(regs)
    elif op == "vmov":
        # With two core registers, transfer both in the specified direction.
        count = (2 if len(regs) == 4 or len(regs) == 3 and regs[0].startswith("r") else 1)
        _destinations(effect, regs[:count])
        if "[" in operands.split(",")[0]:  # Only one lane of Dd changes.
            effect.reads.add(regs[0])
        effect.reads.update(map(_canonical, regs[count:]))
    else:
        assert op in _FP_ALU, f"missing VFP rule for {op}"
        _destinations(effect, regs[:1])
        effect.reads.update(map(_canonical, regs[1:]))
        if op in ("vfma", "vfms", "vfnma", "vfnms", "vmla", "vmls", "vnmla", "vnmls"):
            effect.reads.add(_canonical(regs[0]))
        if op.startswith("vsel"):
            effect.reads.add("xpsr")


def _system(effect: Effects, op: str, operands: str) -> None:
    """DDI 0403E.e B5 and DDI 0406C.c B9.3. Special register accessibility is context-sensitive."""
    if op in ("mrs", "msr"):
        read = op == "mrs"
        name = operands.split(",")[int(read)]
        (effect.writes if read else effect.reads).update(_registers(operands))
        if name in ("apsr", "apsr_nzcvq", "iapsr", "eapsr", "xpsr", "ipsr", "epsr", "iepsr"):
            effect.reads.add("xpsr")
            if not read:
                effect.flags()
            return
        assert name in ("msp", "psp", "primask", "basepri", "basepri_max", "faultmask", "control",
                        "msplim", "psplim"), name
        if name in ("msp", "psp") or not read and name == "control":
            effect.reads.add("sp")
            if not read:
                effect.writes.add("sp")
        effect.reads.add("system")
        if not read:
            effect.writes.add("system")
        return
    if op in ("mrc", "mcr"):
        assert re.fullmatch(r"p15,0,r\d+,c1,c0,0", operands)
        effect.reads.add("system")
        if op == "mrc":
            effect.writes.update(_registers(operands))
        else:
            effect.reads.update(_registers(operands))
            effect.writes.add("system")
            effect.context_dependent = True
            effect.fixed = "Writing SCTLR can change translation and instruction fetch."
        return
    # These effects constrain execution order. The same operation in the
    # same context and order has no operand that depends on its address.
    if op in ("dmb", "dsb", "ssbb", "pssbb"):
        effect.reads.add("mem")
        effect.writes.add("mem")
    elif op in ("cps", "cpsid", "cpsie"):
        if "#" in operands:  # B9.3.1 T2 and B9.3.2 A1.
            effect.context_dependent = True
            effect.fixed = "Writing CPSR.M can switch the visible register bank."
    elif op not in ("setend", "wfe", "wfi", "sev", "isb", "csdb"):
        raise AssertionError(f"missing ARM system operation rule for {op}")
    effect.reads.add("system")
    effect.writes.add("system")


def effects(profile: str, source: str) -> Effects:
    """Select an explicit manual rule. Unknown operations cannot default to no effects."""
    spelling, _, operands = source.partition(" ")
    op = spelling.split(".")[0]
    effect = Effects()
    if op.startswith("v"):
        # ir.md conservatively aliases all FP status/control effects.
        effect.reads.add("fpscr")
        effect.writes.add("fpscr")
    if op in _TRANSFER or op in ("cbz", "cbnz", "tbb", "tbh", "svc", "bkpt", "udf"):
        _control(effect, profile, source, op, operands)
    elif op in _MULTIPLE:
        _multiple(effect, op, operands)
    elif op in _MEMORY:
        _memory(effect, source, op, operands)
    elif op.startswith("v"):
        _float(effect, op, operands)
    elif op == "adr":
        effect.kind = InstructionType.PC_RELATIVE
        effect.reads.add("pc")
        effect.writes.update(_registers(operands))
        _relative(effect, source)
    elif op == "it":
        effect.flags()
        effect.fixed = "An IT opener cannot move independently of its predicated instructions."
    elif op == "clrex":
        effect.writes.add("reservation")
    elif op in ("tt", "ttt"):
        rd, rn = operands.split(",")
        effect.reads.update((rn, "system"))
        effect.writes.add(rd)
    elif op == "nop":
        effect.kind = InstructionType.NOP
    elif op in ("dbg", "yield"):
        pass  # Hints have no architecturally visible register or memory effects.
    elif op in ("mrs", "msr", "mrc", "mcr", "cps", "cpsid", "cpsie", "setend", "wfe", "wfi", "sev",
                "dmb", "dsb", "ssbb", "pssbb", "isb", "csdb"):
        _system(effect, op, operands)
        if op == "mrs" and profile in ("arm", "thumb"):
            # B9.3.8. APSR and CPSR use the same encoding. At PL1 this also reads control bits.
            effect.reads.add("system")
    else:
        _integer(effect, profile, op, operands)
    return effect
