"""Hand-specified MIPS operand and state templates for the assembler corpus."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path


Case = tuple[str, set[str], set[str]]


@dataclass(frozen=True)
class ManualForm:
    page32: str
    page64: str
    abi: str
    word: int
    assembly: str

    @property
    def mnemonic(self) -> str:
        return self.assembly.split()[0]

    def supported(self, bits: int) -> bool:
        return self.abi == "both" or self.abi == "n64" and bits == 64


def _manual_forms() -> Iterator[ManualForm]:
    for line in Path(__file__).with_name("mips_manual.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            page32, page64, abi, word, assembly = line.split(maxsplit=4)
            yield ManualForm(page32, page64, abi, int(word, 16), assembly)


MANUAL = tuple(_manual_forms())


_GROUPS = [
    ("movf movt", "$2,$4,$fcc7", "v0 a0 fcsr", "v0"),
    ("rdhwr", "$2,$0", "cp0", "v0"),
    ("rdhwr", "$2,$29", "userlocal", "v0"),
    ("nop", "", "", ""),
    ("lui", "$2,17", "", "v0"),
    ("addi addiu andi ori xori slti sltiu", "$2,$4,17", "a0", "v0"),
    ("add addu sub subu and or xor nor slt sltu", "$2,$4,$5", "a0 a1", "v0"),
    ("sll srl sra rotr", "$2,$4,5", "a0", "v0"),
    ("sllv srlv srav rotrv", "$2,$4,$5", "a0 a1", "v0"),
    ("movn movz", "$2,$4,$5", "a0 a1 v0", "v0"),
    ("mult multu", "$4,$5", "a0 a1", "hi lo"),
    ("div divu", "$0,$4,$5", "a0 a1", "hi lo"),
    ("madd maddu msub msubu", "$4,$5", "a0 a1 hi lo", "hi lo"),
    ("mul", "$2,$4,$5", "a0 a1", "v0 hi lo"),
    ("clo clz seb seh wsbh", "$2,$4", "a0", "v0"),
    ("ext", "$2,$4,1,3", "a0", "v0"),
    ("ins", "$2,$4,1,3", "a0 v0", "v0"),
    ("mfhi", "$2", "hi", "v0"), ("mflo", "$2", "lo", "v0"),
    ("mthi", "$2", "v0", "hi"), ("mtlo", "$2", "v0", "lo"),
    ("lb lbu lh lhu lw", "$2,-8($sp)", "sp memory", "v0"),
    ("lwl lwr", "$2,-8($sp)", "sp v0 memory", "v0"),
    ("sb sh sw swl swr", "$2,-8($sp)", "v0 sp", "memory"),
    ("ll", "$2,4($4)", "a0 memory", "v0 reservation"),
    ("sc", "$2,4($4)", "a0 v0 reservation", "v0 reservation memory"),
    ("sync", "", "memory", "memory"),
    ("teq tne tge tgeu tlt tltu", "$4,$5", "a0 a1", ""),
    ("addiu", "$0,$0,3", "", ""),
]
_WIDE = [
    ("daddi daddiu", "$2,$4,17", "a0", "v0"),
    ("dadd daddu dsub dsubu", "$2,$4,$5", "a0 a1", "v0"),
    ("dsll dsrl dsra drotr dsll32 dsrl32 dsra32 drotr32", "$2,$4,5", "a0", "v0"),
    ("dsllv dsrlv dsrav drotrv", "$2,$4,$5", "a0 a1", "v0"),
    ("dmult dmultu", "$4,$5", "a0 a1", "hi lo"),
    ("ddiv ddivu", "$0,$4,$5", "a0 a1", "hi lo"),
    ("dext", "$2,$4,0,32", "a0", "v0"),
    ("dext", "$2,$4,31,1", "a0", "v0"),
    ("dextm", "$2,$4,1,63", "a0", "v0"),
    ("dextu", "$2,$4,32,32", "a0", "v0"),
    ("dins", "$2,$4,1,31", "a0 v0", "v0"),
    ("dinsm", "$2,$4,1,63", "a0 v0", "v0"),
    ("dinsu", "$2,$4,32,32", "a0 v0", "v0"),
    ("dsbh dshd", "$2,$4", "a0", "v0"),
    ("dclz dclo", "$2,$4", "a0", "v0"),
    ("lwu ld", "$2,-8($sp)", "sp memory", "v0"),
    ("ldl ldr", "$2,-8($sp)", "sp v0 memory", "v0"),
    ("sd sdl sdr", "$2,-8($sp)", "sp v0", "memory"),
    ("lld", "$2,8($4)", "a0 memory", "v0 reservation"),
    ("scd", "$2,8($4)", "a0 v0 reservation", "v0 reservation memory"),
]


def cases(wide: bool) -> Iterator[Case]:
    for names, operands, reads, writes in _GROUPS + (_WIDE if wide else []):
        for name in names.split():
            yield f"{name} {operands}", set(reads.split()), set(writes.split())


def fp_cases(wide: bool) -> Iterator[Case]:
    # Exercise each FCC, source/destination alias, zero, and the last FPR.
    flags = {"fcsr"}

    def registers(index: int, form: str) -> set[str]:
        words = 2 if not wide and form == "d" else 1
        return {f"f{index + i}" for i in range(words)}

    for cc, (dest, left, right, addend) in enumerate((
        (0, 2, 4, 6), (12, 12, 14, 16), (18, 24, 18, 28), (30, 28, 26, 30),
        (2, 0, 0, 0), (4, 30, 0, 12), (24, 26, 28, 30), (30, 30, 30, 30),
    )):
        if wide and cc % 2:
            dest, left, right, addend = dest + 1, left + 1, right + 1, addend + 1
        fd, fs, ft, fr = (f"f{i}" for i in (dest, left, right, addend))
        for name in ("mfc1", "dmfc1") if wide else ("mfc1",):
            yield f"{name} $4,${fs}", {fs}, {"a0"}
            yield f"{name.replace('fc', 'tc')} $4,${fs}", {"a0"}, {fs}
        high = {fs} if wide else {fs, f"f{left + 1}"}
        yield f"mfhc1 $4,${fs}", high, {"a0"}
        yield f"mthc1 $4,${fs}", {"a0", fs}, high
        for name in ("movf", "movt"):
            yield f"{name} $2,$4,$fcc{cc}", {"a0", "v0", "fcsr"}, {"v0"}
        for fmt in ("s", "d"):
            out, a, b, c = (registers(i, fmt) for i in (dest, left, right, addend))
            args = f"${fd},${fs}"
            kind = "w" if fmt == "s" else "d"
            off = (-32768, -16, -1, 0, 1, 4, 8, 32767)[cc]
            yield f"l{kind}c1 ${fd},{off}($4)", {"a0", "memory"}, out
            yield f"s{kind}c1 ${fd},{off}($4)", out | {"a0"}, {"memory"}
            yield f"l{kind}xc1 ${fd},$5($4)", {"a0", "a1", "memory"}, out
            yield f"s{kind}xc1 ${fd},$5($4)", out | {"a0", "a1"}, {"memory"}
            for name in ("add", "sub", "mul", "div"):
                yield f"{name}.{fmt} {args},${ft}", a | b | flags, out | flags
            for name in ("madd", "msub", "nmadd", "nmsub"):
                yield f"{name}.{fmt} ${fd},${fr},${fs},${ft}", a | b | c | flags, out | flags
            for name in ("sqrt", "recip", "rsqrt", "abs", "neg"):
                yield f"{name}.{fmt} {args}", a | flags, out | flags
            yield f"mov.{fmt} {args}", a, out
            for name in ("movf", "movt"):
                yield f"{name}.{fmt} {args},$fcc{cc}", a | out | flags, out
            for name in ("movn", "movz"):
                yield f"{name}.{fmt} {args},$4", a | out | {"a0"}, out
            for cond in "f un eq ueq olt ult ole ule sf ngle seq ngl lt nge le ngt".split():
                yield f"c.{cond}.{fmt} $fcc{cc},${fs},${ft}", a | b | flags, flags
            other = "s" if fmt == "d" else "d"
            yield f"cvt.{other}.{fmt} {args}", a | flags, registers(dest, other) | flags
            for integer in ("w", "l") if wide else ("w",):
                yield f"cvt.{fmt}.{integer} {args}", {fs} | flags, out | flags
                for name in ("round", "trunc", "ceil", "floor", "cvt"):
                    yield f"{name}.{integer}.{fmt} {args}", a | flags, {fd} | flags
    yield "cfc1 $2,$31", flags, {"v0"}
    yield "ctc1 $2,$31", {"v0"}, flags


def gprs(wide: bool) -> list[str]:
    # ABI names by register number, including the overlapping argument/temp bank.
    return (["zero", "at", "v0", "v1"]
            + [f"a{i}" for i in range(8 if wide else 4)]
            + [f"t{i}" for i in range(4 if wide else 8)]
            + [f"s{i}" for i in range(8)]
            + ["t8", "t9", "k0", "k1", "gp", "sp", "fp", "ra"])


def call_state(wide: bool) -> tuple[set[str], set[str]]:
    # O32 and N64 hard-float argument banks and volatile state (ir.md).
    names = gprs(wide)
    args = set(names[4:12 if wide else 8]) | {"t9", "gp", "sp", "memory", "fcsr"}
    args.update(f"f{i}" for i in range(12, 20 if wide else 16))
    clobbers = set(names[1:16]) | {"t8", "t9", "ra", "hi", "lo", "pc", "memory", "fcsr"}
    clobbers.update(f"f{i}" for i in range(24 if wide else 20))
    return args, clobbers


def system_state(wide: bool) -> set[str]:
    return set(gprs(wide)[1:]) | {
        "hi", "lo", "pc", "memory", "fcsr", "userlocal", "reservation", "cp0", "cp2",
    } | {f"f{i}" for i in range(32)}


def integer_edges(wide: bool) -> Iterator[Case]:
    for i, reg in enumerate(gprs(wide)):
        r = {reg} - {"zero"}
        for op in "addu subu slt and or xor nor".split():
            yield f"{op} ${i},${i},$0", r, r
        for op in ("movn", "movz"):
            yield f"{op} ${i},$0,$5", r | {"a1"}, r
        for op in ("sll", "srl", "sra", "rotr"):
            yield f"{op} ${i},$4,{31 - i}", {"a0"}, r
        for op in ("sllv", "srlv", "srav", "rotrv"):
            yield f"{op} $2,$4,${i}", {"a0"} | r, {"v0"}
        for op in ("lb", "lh", "lw", "lbu", "lhu"):
            yield f"{op} ${i},-32768(${i})", r | {"memory"}, r
        for op in ("sb", "sh", "sw"):
            yield f"{op} ${i},32767(${i})", r, {"memory"}
        yield f"mfc1 ${i},$f{i}", {f"f{i}"}, r
        yield f"mtc1 ${i},$f{i}", r, {f"f{i}"}
        if wide:
            for op in "dsll dsrl dsra drotr dsll32 dsrl32 dsra32 drotr32".split():
                yield f"{op} ${i},$4,{i}", {"a0"}, r
            yield f"ld ${i},-32768($5)", {"a1", "memory"}, r
            yield f"sd ${i},32767($5)", r | {"a1"}, {"memory"}
    for val in (-32768, -1, 0, 1, 32767):
        for op in ("addi", "addiu", "slti", "sltiu", *(("daddi", "daddiu") if wide else ())):
            yield f"{op} $2,$4,{val}", {"a0"}, {"v0"}
        for op in ("andi", "ori", "xori"):
            yield f"{op} $2,$4,{val & 0xffff}", {"a0"}, {"v0"}
        yield f"lui $2,{val & 0xffff}", set(), {"v0"}


def bitfields(wide: bool) -> Iterator[Case]:
    # Enumerate by the programmer-visible position and width, independently of
    # the encoded most-significant-bit/size fields and their 32-bit biases.
    for width in (32, 64) if wide else (32,):
        for pos in range(width):
            for size in range(1, width - pos + 1):
                extract, insert = "ext", "ins"
                if width == 64:
                    extract = "dextu" if pos >= 32 else "dextm" if size > 32 else "dext"
                    insert = "dinsu" if pos >= 32 else "dinsm" if pos + size > 32 else "dins"
                yield f"{extract} $2,$4,{pos},{size}", {"a0"}, {"v0"}
                yield f"{insert} $2,$4,{pos},{size}", {"a0", "v0"}, {"v0"}


def branches() -> Iterator[Case]:
    for op in ("beq", "bne", "beql", "bnel"):
        yield f"{op} $4,$5", {"a0", "a1", "pc"}, {"pc"}
    for op in "bgez bltz bgezl bltzl blez bgtz blezl bgtzl bltzal bgezal bltzall bgezall".split():
        yield f"{op} $4", {"a0", "pc"}, {"pc"}
    for op in ("bc1f", "bc1t", "bc1fl", "bc1tl"):
        for cc in range(8):
            yield f"{op} $fcc{cc}", {"fcsr", "pc"}, {"pc"}


# Volume II, section 3.2. The PS and L forms require FR=1 on both targets.
# The control transfers below include forms absent from LLVM's assembler.
LONG = set("ceil.l.d ceil.l.s cvt.d.l cvt.l.d cvt.l.s cvt.s.l floor.l.d floor.l.s "
           "round.l.d round.l.s trunc.l.d trunc.l.s".split())
_FP_GROUPS = [
    ("abs.ps neg.ps", "f2 fcsr", "f0 fcsr"),
    ("add.ps sub.ps mul.ps", "f2 f4 fcsr", "f0 fcsr"),
    ("madd.ps msub.ps nmadd.ps nmsub.ps", "f2 f4 f6 fcsr", "f0 fcsr"),
    ("alnv.ps", "f2 f4 a0", "f0"),
    ("pll.ps plu.ps pul.ps puu.ps cvt.ps.s", "f2 f4", "f0"),
    ("mov.ps cvt.s.pl cvt.s.pu", "f2", "f0"),
    ("movf.ps movt.ps", "f2 f0 fcsr", "f0"),
    ("movn.ps movz.ps", "f2 f0 a0", "f0"),
    ("luxc1", "a0 a1 memory", "f2"),
    ("suxc1", "a0 a1 f2", "memory"),
]
_CONTROL_GROUPS = [
    ("cache pref synci", "a0 memory", "memory"),
    ("prefx", "a0 a1 memory", "memory"),
    ("teqi tgei tgeiu tlti tltiu tnei", "a0", ""),
    ("rdpgpr", "cp0 a0", "v0"),
    ("mfc0 dmfc0", "cp0", "v0"),
    ("mtc0 dmtc0", "v0 cp0", "cp0"),
    ("wrpgpr", "a0 v0 cp0", "cp0 v0"),
    ("di ei", "cp0", "v0 cp0"),
    ("wait", "cp0", "cp0"),
    ("tlbp tlbr tlbwi tlbwr", "cp0 memory", "cp0 memory"),
    ("eret", "cp0", "cp0 pc reservation"),
    ("deret", "cp0", "cp0 pc"),
    ("mfc2 dmfc2 mfhc2 cfc2", "cp2", "v0"),
    ("mtc2 dmtc2 mthc2 ctc2", "cp2 v0", "cp2"),
    ("cop2", "cp2 memory", "cp2 memory"),
    ("ldc2 lwc2", "a0 memory cp2", "cp2"),
    ("sdc2 swc2", "a0 cp2", "memory"),
]
PAIRED = {name: (reads, writes) for names, reads, writes in _FP_GROUPS for name in names.split()}
PAIRED.update({f"c.{cond}.ps": ("f2 f4 fcsr", "fcsr")
               for cond in "f un eq ueq olt ult ole ule sf ngle seq ngl lt nge le ngt".split()})
CONTROL = {name: (reads, writes) for names, reads, writes in _CONTROL_GROUPS for name in names.split()}
EXTENDED = LONG | PAIRED.keys() | CONTROL.keys() | {"sdbbp", "bc2f", "bc2t", "bc2fl", "bc2tl"}


# These reasons apply to the operands in mips_manual.txt. In particular the
# register traps compare distinct inputs and the immediate traps read a0.
LINK = "The original link register value is PC + 8 and can be read as data."
TRAP = "A trap can expose the faulting PC in EPC to the exception handler."
_CONTEXT = [
    ("bal bgezal bgezall bltzal bltzall jal jalr jalr.hb", LINK),
    ("ctc1", "Cause.E or matching Cause and Enable bits can expose the CTC1 address through EPC."),
    ("teq teqi tge tgei tgeu tgeiu tlt tlti tltu tltiu tne tnei", TRAP),
    ("break syscall", "The handler uses EPC to locate the instruction and resume execution."),
    ("sdbbp", "The debug handler uses DEPC to retrieve the breakpoint code."),
    ("ll sc lld scd", "The reservation sequence must fit in a contiguous 2048-byte region."),
    ("pause", "Descheduling on LLBit records PC + 4 in EPC."),
    ("wait", "An interrupt can resume from the saved PC immediately after WAIT."),
    ("synci", "A move can put the instruction stream in the line invalidated before the barrier."),
    ("cache", "Index and tag operations depend on the cache state at the original fetch site."),
    ("di ei", "Changing interrupt delivery introduces an execution hazard before the next barrier."),
    ("mtc0", "Writing Status can change the translation and privilege used by the next fetch."),
    ("dmtc0", "Writing EPC creates an execution hazard before ERET."),
    ("rdpgpr wrpgpr", "Selecting the previous bank depends on the SRSCtl.PSS write hazard."),
    ("eret deret", "The return restores the saved exception PC and resolves instruction hazards."),
    ("tlbp tlbr tlbwi tlbwr", "The TLB sequence may change mappings used to fetch relocated code."),
    ("cop2 mfc2 mtc2 dmfc2 dmtc2 mfhc2 mthc2 cfc2 ctc2 lwc2 ldc2 swc2 sdc2",
     "The implementation defines CP2 register and operation semantics, including hazards."),
]
FIXED_REASON = {name: reason for names, reason in _CONTEXT for name in names.split()}


@cache
def _assembler_effects(wide: bool) -> dict[str, tuple[set[str], set[str]]]:
    effects = {line.strip(): (reads, writes) for line, reads, writes in (*cases(wide), *fp_cases(wide))}
    args, clobbers = call_state(wide)
    for line, reads, writes in branches():
        if line.split()[0] in ("bltzal", "bltzall", "bgezal", "bgezall"):
            reads, writes = reads | args, writes | clobbers
        effects[line + ",.+16"] = reads, writes
    effects.update({
        "b .+16": ({"pc"}, {"pc"}),
        "bal .+16": (args | {"pc"}, clobbers),
        "j 0x401234": ({"pc"}, {"pc"}),
        "jal 0x401234": (args | {"pc"}, clobbers),
        # Volume II, JALR and JALR.HB. The stored link is PC + 8.
        "jalr $31,$25": (args | {"pc", "t9"}, clobbers),
        "jalr.hb $31,$25": (args | {"pc", "t9"}, clobbers),
        "jr $31": ({"ra"}, {"pc"}),
        "jr.hb $31": ({"ra"}, {"pc"}),
        "ssnop": (set(), set()),
        "ehb": (set(), set()),
        "pause": ({"pc", "reservation"}, {"cp0"}),
    })
    return effects


def manual_effects(row: ManualForm, wide: bool) -> tuple[set[str], set[str]]:
    op = row.mnemonic
    if op in ("break", "syscall", "sdbbp"):
        system = system_state(wide)
        return system, system
    if op in ("bc2f", "bc2t", "bc2fl", "bc2tl"):
        return {"cp2", "pc"}, {"pc"}
    if op in LONG:
        return {"f2", "fcsr"}, {"f0", "fcsr"}
    if op in CONTROL or op in PAIRED:
        reads, writes = CONTROL[op] if op in CONTROL else PAIRED[op]
        return set(reads.split()), set(writes.split())
    return _assembler_effects(wide)[row.assembly]


# Vol II Appendices A and B, R2 additions (MD00086 pp. 285–294,
# MD00087 pp. 387–396). ROTR/V and DROTR/V/32 encode shifts in R1.
# EHB and PAUSE encode SSNOP and SLL in earlier implementations.
R2_ONLY = set("""
    di ei ext ins jalr.hb jr.hb mfhc1 mfhc2 mthc1 mthc2 rdhwr rdpgpr
    seb seh synci wrpgpr wsbh dext dextm dextu dins dinsm dinsu dsbh dshd
""".split())
R2_O32 = set("""
    lwxc1 ldxc1 swxc1 sdxc1 prefx recip.s recip.d rsqrt.s rsqrt.d
    madd.s madd.d msub.s msub.d nmadd.s nmadd.d nmsub.s nmsub.d
""".split())
FR_ONE = LONG | PAIRED.keys()


def available(row: ManualForm, bits: int, release: int, fr: int | None) -> bool:
    if not row.supported(bits) or fr == 0 and row.mnemonic in FR_ONE:
        return False
    if release == 1:
        return row.mnemonic not in R2_ONLY and (bits == 64 or row.mnemonic not in R2_O32 | FR_ONE)
    return True
