"""Read Power ISA v3.1C assembly fields, then project the operations onto the IR.

Each field list in power_fields.txt is transcribed from the instruction
page cited in power31.txt. The rules below use assembly operands, including
their order and register file, independently of the instruction's bits.
Classic examples use the same pages and the aliases in Appendix C.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from ir import InstructionType as Kind
from test.isa.manual_cases import BASE, Expectation, lines


TARGETS = ("ppc32", "ppc64", "ppc64le", "ppc64_elfv1", "ppc64le_elfv1")


@dataclass(frozen=True)
class Syntax:
    entry: str
    rule: str
    fields: tuple[str, ...]


def _syntax() -> dict[str, Syntax]:
    forms = {}
    for line in lines("power_fields.txt"):
        rule, fields, *entries = line.split()
        assert entries
        for entry in entries:
            syntax = Syntax(entry, rule, () if fields == "-" else tuple(fields.split(",")))
            names = [entry.partition("[")[0]]
            for option in re.findall(r"\[(.)\]", entry):
                names += [base + option for base in names]
            for name in names:
                assert name not in forms, name
                forms[name] = syntax
    return forms


FORMS = _syntax()


def _expand(assembly: str) -> tuple[str, list[str]]:
    """Appendix C, extended mnemonics and optional fields used by powerpc.txt."""
    name, _, arguments = assembly.partition(" ")
    args = arguments.split(",") if arguments else []
    if name in ("li", "lis"):
        return ("addi" if name == "li" else "addis"), [args[0], "0", args[1]]
    if name == "nop":
        return "ori", ["0", "0", "0"]
    if match := re.fullmatch(r"(cmpl?)([wd])(i?)", name):
        return match[1] + match[3], ["0", str(int(match[2] == "d")), *args]
    if match := re.fullmatch(r"(mf|mt)(xer|lr|ctr)", name):
        spr = {"xer": "1", "lr": "8", "ctr": "9"}[match[2]]
        return ("mfspr", [*args, spr]) if match[1] == "mf" else ("mtspr", [spr, *args])
    if name in ("sync", "lwsync", "ptesync") and not args:
        return "sync", [str(("sync", "lwsync", "ptesync").index(name)), "0"]
    if (name == "sc" and not args) or (name in ("bclr", "bclrl", "bcctr", "bcctrl") and len(args) == 2):
        args.append("0")
    return name, args


def _arguments(syntax: Syntax, args: list[str]) -> dict[str, int]:
    values = {}
    for role, value in zip(syntax.fields, args, strict=True):
        if role.endswith("(RA)"):
            match = re.fullmatch(r"(-?\d+)\((\d+)\)", value)
            assert match, value
            assert "RA" not in values
            values["RA"] = int(match[2])
            role, value = role.split("(")[0], match[1]
        if role == "target_addr":
            value = value.removeprefix(".")
        if match := re.fullmatch(r"4\*(\d)\+(lt|gt|eq|so)", value):
            value = str(4 * int(match[1]) + ("lt", "gt", "eq", "so").index(match[2]))
        assert role not in values, (syntax, role)
        values[role] = int(value)
    return values


def target_bytes(big_endian: str, target: str) -> bytes:
    """Book I §1.6. A prefix stays first even on little-endian processors."""
    assert target in TARGETS
    assert len(big_endian) in (8, 16)
    raw = bytes.fromhex(big_endian)
    if target.removesuffix("_elfv1") != "ppc64le":
        return raw
    return b"".join(raw[i:i + 4][::-1] for i in range(0, len(raw), 4))


def _vs(n: int, wide: bool) -> str:
    # Book I §§6.3, 7.2 and ir.md. VMX VRn is VSR[n+32].
    return ("vs" if wide or n >= 32 else "f") + str(n)


def _regs(role: str, value: int, wide: bool) -> set[str]:
    first = value + (32 if role.startswith("VR") else 0)
    count = 2 if role.endswith("p") else 1
    if role in ("AS", "AT"):
        first, count = 4 * value, 4
    if count > 1:
        assert first % count == 0, (role, value)
    return {f"r{i}" if role.startswith("R") else _vs(i, wide) for i in range(first, first + count)}


@dataclass
class Effects:
    reads: set[str] = field(default_factory=set)
    writes: set[str] = field(default_factory=set)
    kind: Kind = Kind.ARITHMETIC
    targets: str = "+"
    fixup: str = "="
    reason: str = ""

    def update(self, *names: str) -> None:
        self.reads.update(names)
        self.writes.update(names)


# Book I §1.6.3. These fields select control bits, special registers,
# constants, displacements, masks and options rather than GPRs or VSRs.
_SELECTORS = set("""
    BC BF BFA BI BO BT BA BB BH BHRBE CT CY D DCM DGM DCMX DM DRM EH FC FLM FXM
    IH IMM IMM8 IMM32 IX L LEV MB ME MP N NB PL PMSK PRS PS R RIC RM RMC S SC
    SH SHB SHW SI SIM SIX SP SPR ST TE TH TO U UI UIM W WC XMSK YMSK bm disp
    offset target_addr
""".split())
_ZERO_BASE = {"load", "store", "string", "multiple", "reservation", "atomic", "alignment", "cache", "copy", "select"}


def _explicit(syntax: Syntax, name: str, values: dict[str, int], wide: bool) -> Effects:
    """Book I §1.6.3. T fields are results. Logical operations target RA."""
    e = Effects()
    for role, value in values.items():
        if role in _SELECTORS:
            continue
        if not re.fullmatch(r"(?:(?:R|FR|VR|X)[TABCS]p?|AS|AT)", role):
            raise ValueError(f"unhandled Power ISA field {role} for {name}")
        if role == "RA" and value == 0 and (syntax.rule in _ZERO_BASE or name in ("addi", "addis", "paddi", "mtvsrdd")):
            continue
        target = role.removesuffix("p").endswith("T") or (
            role == "RA" and syntax.fields[:2] in (("RA", "RS"), ("RA", "XS"))
        )
        regs = _regs(role, value, wide)
        (e.writes if target else e.reads).update(regs)
    # Record forms and BF selectors replace one field. The other seven
    # fields share the same canonical entry and retain their input bits.
    if name.endswith(".") or "BF" in values and name != "mtfsfi":
        e.update("cr")
    return e


def _call(e: Effects, wide: bool) -> None:
    # System V PowerPC and 64-bit ELF ABIs, Function Calling Sequence
    # (register usage and parameter passing). Include SP, TOC, CR, memory
    # and the conservative union of FP argument registers for both ABIs.
    e.reads.update(("pc", "cr", "memory", *(f"r{i}" for i in range(1, 11))))
    e.reads.update(_vs(i, wide) for i in range(1, 14))
    if wide:
        e.reads.update(_vs(i, wide) for i in range(34, 46))
    e.writes.update(("pc", "lr", "ctr", "cr", "xer", "fpscr", "reservation", "memory", "r0"))
    e.writes.update(f"r{i}" for i in range(3, 13))
    e.writes.update(_vs(i, wide) for i in range(52 if wide else 14))
    e.reason = "Book I pp. 40–42, LK exposes CIA + 4 in LR"


def _branch(e: Effects, name: str, args: dict[str, int], target: str, move: int) -> None:
    # Book I §2.4, BO[0] and BO[2] disable the condition and count tests.
    bo = args.get("BO", 20)
    if not bo & 16:
        e.reads.add("cr")
    if not bo & 4:
        e.update("ctr")
    conditional = bo & 20 != 20
    link = name.removesuffix("a").endswith("l")
    e.kind = Kind.BRANCH
    e.writes.add("pc")
    if link:
        _call(e, target != "ppc32")
    if "target_addr" in args:
        e.kind = Kind.CALL if link else Kind.BRANCH
        absolute = name.endswith("a")
        offset = args["target_addr"] - (BASE if absolute else 0)
        e.targets = str(offset) + (",+" if conditional or link else "")
        if not absolute:
            e.reads.add("pc")
            if not link:
                # I- and B-form (Book I p. 40). Assemble from the fields,
                # retaining BO and BI and subtracting the change in CIA.
                displacement = offset - move
                assert displacement % 4 == 0
                if name == "b":
                    word = 18 << 26 | displacement & 0x03FFFFFC
                else:
                    word = 16 << 26 | bo << 21 | args["BI"] << 16 | displacement & 0xFFFC
                e.fixup = target_bytes(f"{word:08x}", target).hex()
    else:
        register = {"bclr": "lr", "bcctr": "ctr", "bctar": "tar"}[name.removesuffix("l")]
        e.reads.add(register)
        if link:
            e.kind, e.targets = Kind.CALL_INDIRECT, "*,+"
        elif register == "lr" and not conditional:
            e.kind, e.targets = Kind.RET, "-"
        else:
            e.targets = "?,+" if conditional else "?"


def _transfer(e: Effects, rule: str, name: str, args: dict[str, int]) -> None:
    # Book I §§3.3.1–7, 4.6.1–4, 6.7, 7.6.2.1. All widths alias memory.
    load = name.startswith(("l", "pl"))
    (e.reads if load else e.writes).add("memory")
    if name.endswith(("u", "ux")):
        e.writes.add(f"r{args['RA']}")
    if rule in ("multiple", "string"):
        start = args["RT" if load else "RS"]
        if rule == "multiple":
            count = 32 - start
        elif "NB" in args:
            count = ((args["NB"] or 32) + 3) // 4
        else:
            e.reads.add("xer")  # XER byte count can span the whole file.
            count = 32
        (e.writes if load else e.reads).update(f"r{(start + i) % 32}" for i in range(count))
    elif rule == "reservation":
        e.reason = "Book II §4.6, keep the reservation and conditional store sequence intact"
        e.writes.add("reservation")
        if not load:
            e.reads.update(("reservation", "xer"))  # CR0 includes XER.SO.
    elif rule == "atomic":
        # Book II pp. 1011–13, FC=0 is fetch-and-add or store-add.
        assert args["FC"] == 0
        e.update("memory")
        if load:
            e.reads.add(f"r{(args['RT'] + 1) % 32}")


def _integer(e: Effects, rule: str, name: str, args: dict[str, int]) -> None:
    # Book I §§3.3.8–16. CR0 includes XER.SO on an integer record.
    if name.endswith(".") or rule in ("compare", "extend", "xer"):
        e.reads.add("xer")
    if rule in ("carry", "extend") or name.removesuffix(".").endswith("o"):
        e.writes.add("xer")
    if name.removesuffix(".") in ("rlwimi", "rldimi"):
        e.reads.add(f"r{args['RA']}")
    if rule == "select":
        e.reads.add("cr")
    if name == "darn":
        e.update("rng")  # Book I p. 84. Order draws from the same generator.
    if name == "ori" and args["UI"] == 0 and args["RA"] == args["RS"]:
        if args["RA"] == 0:
            e.kind = Kind.NOP
            e.reads.clear()
            e.writes.clear()
        elif args["RA"] == 31:
            e.reads.clear()
            e.writes.clear()
            e.update("memory")
            e.reason = "Book III §9.2.1, EXSER serializes execution"
    if name in ("or", "and") and args["RA"] == args["RS"] == args["RB"]:
        # Book II §3.2 warns that even unassigned self-ORs may change
        # priority, apart from the MISO hint in §4.3.3.
        if name == "or":
            if args["RA"] == 26:
                e.reads.add("memory")
            else:
                e.writes.add("ppr")
                # Book III Fig. 5.12. Levels 1–4 are unrestricted and
                # level 5 falls back to medium. Higher priorities and
                # implementation-defined hints may leave PRI unchanged.
                if args["RA"] not in (31, 1, 6, 2, 5):
                    e.reads.add("ppr")
        elif args["RA"] in (0, 1):
            e.reads.add("pc")
            e.reason = "Book III §11.3, PMU probe at its sampled address"


def _trap(e: Effects, name: str, args: dict[str, int], wide: bool) -> None:
    # Book I pp. 45, 94–95, 120. TO selects signed LT/GT, EQ and
    # unsigned LT/GT. Test whether any selected comparison can hold.
    if "TO" in args:
        if "SI" in args:
            # A signed 16-bit immediate is strictly inside both signed
            # operand ranges. Only 0 and -1 reach an unsigned endpoint.
            possible = (True, True, True, args["SI"] != 0, args["SI"] != -1)
        else:
            different = args["RA"] != args["RB"]
            possible = (different, different, True, different, different)
        if not any(test and args["TO"] & (16 >> bit) for bit, test in enumerate(possible)):
            e.kind = Kind.NOP
            e.reads.clear()
            return
    if "LEV" in args:
        assert 0 <= args["LEV"] <= (2 if name == "sc" else 127)
    # Unknown handlers conservatively consume and replace general
    # registers and the call state.
    _call(e, wide)
    e.update("msr", *e.writes, *(f"r{i}" for i in range(32)), *(_vs(i, wide) for i in range(64 if wide else 32)))
    # Book III pp. 1084–85 and 1215–16. SCV saves the state in
    # LR and CTR. SC and program interrupts use the SRR pair.
    if name != "scv":
        e.writes.update(("srr0", "srr1"))
    e.kind, e.targets = Kind.CALL_INDIRECT, "*,+"
    e.reason = "A system call or trap exposes its faulting or return address to the handler"
    if name.startswith("hash"):
        e.reads.add("hashpkeyr" if name.endswith("p") else "hashkeyr")


def _pc_relative_words(example: str, disp: int) -> str:
    # Book I pp. 48, 73, 575 and 603. Retain the instruction and
    # transfer register from the indexed example. Set R=1, RA=0 and
    # concatenate the signed d0||d1 (or si0||si1) displacement.
    assert len(example) == 16 and -(1 << 33) <= disp < (1 << 33)
    prefix, suffix = int(example[:8], 16), int(example[8:], 16)
    high, low = divmod(disp % (1 << 34), 65536)
    prefix = prefix & ~0x3FFFF | 1 << 20 | high
    suffix = suffix & ~0x1FFFFF | low
    return f"{prefix:08x}{suffix:08x}"


def _floating(e: Effects, rule: str, name: str) -> None:
    # Conservatively order scalar FP, DFP and VSX calculations on FPSCR.
    # This includes exact conversions and scalar moves (Book I chs. 4–5
    # and §§7.6.2.3–11). VSX sign/bit manipulation belongs to the plain
    # VSX group. A fused multiply-add also consumes the old target.
    if rule == "vsx-fp" and re.match(r"x[sv]n?m(add|sub)", name):
        e.reads.update(e.writes)
    e.reads.add("fpscr")
    if name not in ("mffs", "mffs.", "mffsl"):
        e.writes.add("fpscr")


def _vector(e: Effects, rule: str, name: str) -> None:
    # Book I pp. 303–312, 400–401, 917, 919, 923. An insertion preserves
    # other fields. XXPERM[R] selects from XA concatenated with old XT.
    if name.startswith("vins") or name in (
        "vrlwmi", "vrldmi", "vrlqmi", "xxinsertw", "xxsplti32dx", "xxperm", "xxpermr",
    ):
        e.reads.update(e.writes)
    if rule == "saturate":
        e.update("vscr")  # Sticky SAT, Book I §6.3.2.
    elif rule == "vector-fp":
        e.reads.add("vscr")  # NJ controls denormals, Book I §6.6.
    elif rule == "vscr":
        (e.reads if name == "mfvscr" else e.writes).add("vscr")


def _matrix(e: Effects, rule: str, name: str, args: dict[str, int], wide: bool) -> None:
    # Book I pp. 876–906. ACC[n] is VSR[4n:4n+3]. Signs after GER
    # distinguish a fresh product from a sum with the old accumulator.
    if rule == "acc":
        if name == "xxmfacc":
            e.writes.update(e.reads)
        if name == "xxmtacc":
            e.reads.update(e.writes)
    elif name.endswith(("pp", "pn", "np", "nn")):
        e.reads.update(_regs("AT", args["AT"], wide))
    if rule == "mma-sat":
        e.update("vscr")
    elif rule == "mma-fp":
        e.update("fpscr")


def _system(e: Effects, rule: str, name: str) -> None:
    # Translation, doorbells and processor controls alias "system".
    # Changes to visibility or ordering also alias all of memory.
    if rule == "return":
        # Book II p. 1037 and III pp. 1085–87.
        sources = {"rfebb": ("ebbrr", "bescr"), "rfscv": ("lr", "ctr"),
                   "rfid": ("srr0", "srr1"), "hrfid": ("hsrr0", "hsrr1"), "urfid": ("usrr0", "usrr1")}
        e.kind, e.targets = Kind.RET, "-"
        e.reads.update(sources[name])
        e.update("msr")
        e.writes.add("pc")
        if name == "rfebb":
            e.writes.add("bescr")
        e.reason = "Exception return restores execution state and the saved instruction address"
    elif rule == "msr":
        e.reads.add("msr")
        if name != "mfmsr":
            e.writes.add("msr")
            e.reason = "Book III pp. 1108–09, execution mode or interrupt enable changes"
    elif rule == "sync":
        e.update("memory")
        if name in ("slbsync", "tlbsync", "msgsync"):
            e.update("system")
        e.reason = "Book II §4.6 and III chs. 6, 12, preserve the synchronization point"
    elif rule == "cache":
        e.update("memory")  # Book II §4.3, including cache-touch hints.
        if name == "icbi":
            e.reason = "Book II p. 991, ICBI changes instruction visibility"
    elif rule == "copy":
        e.writes.add("copy_buffer")
        if name == "copy":
            e.reads.add("memory")
        elif name == "paste.":
            e.reads.update(("copy_buffer", "xer"))
            e.writes.add("memory")
        e.reason = "Book II pp. 1007–08, preserve the stateful copy/paste sequence"
    elif rule == "history":
        (e.reads if name == "mfbhrbe" else e.writes).add("bhrb")
        e.reason = "Book II §7.2, an inserted transfer is observable through branch history"
    elif rule == "sleep":
        # Use the union of WAIT wake conditions (including lost
        # reservation) and allow STOP state loss on power transitions.
        e.update("system", "reservation" if name == "wait" else "msr")
        if name == "stop":
            e.writes.add("pc")
        e.reason = "Book II p. 1029 and III p. 1089, preserve the suspended thread's resume address"
    elif rule in ("slb", "tlb"):
        e.reads.add("system")
        if name == "slbfee.":
            e.reads.add("xer")
        if name not in ("slbfee.", "slbmfee", "slbmfev"):
            e.update("memory", "system")
            e.reason = "Book III ch. 6, changes address translation for subsequent instruction fetches"
    elif rule == "message":
        e.update("memory", "system")
    else:
        raise ValueError(f"unhandled Power ISA rule {rule} for {name}")


SPRS = {
    int(n): (state, read, write, inputs)
    for n, state, read, write, *inputs in (row.split() for row in lines("power_spr.txt"))
}
_SPR_REASONS = {
    "-": "III Table 5.1, this access direction is undefined and may require emulation",
    "reserved": "III pp. 1106–7, a reserved SPR access can trap or be emulated",
    "vendor": "III p. 1100, the implementation defines the behavior of this SPR",
    "pmu": "III Table 5.1 note 9, reserved for performance monitoring",
    "branch": "III §10.2, a trampoline branch can change the come-from address",
    "count": "III §8.8, a trampoline changes the number of completed instructions",
    "monitor": "III §11.4, additional instructions can affect samples, counters and implementation-defined state",
    "access": "III Table 13.1, changes address translation, access checks or watchpoints",
    "context": "III Table 13.2, changes instruction fetch or execution context",
    "event": "III §§5.4.4 and 7, changes interrupt delivery or the handler and return state",
    "timer": "III §8, alters timekeeping, accounting or interrupt timing",
    "priority": "III §§5.3.5–7, changes execution priority or its limits",
    "power": "III §4, changes power-saving and wake-up controls",
}


def _spr(e: Effects, number: int, write: bool) -> None:
    """Book III §5.4.4 and Book II p. 1032. MFTB behaves as MFSPR."""
    if number in SPRS:
        register, load, store, inputs = SPRS[number]
        placement = store if write else load
        if placement == "privileged":
            # III p. 1105. Only the privilege check is performed, RS is ignored.
            e.reads = set(inputs)
            return
        if write:
            e.reads.update(inputs)
    else:
        register = "-"
        if number in {777, 778, 783, 793, 794, 799}:
            placement = "pmu"
        elif number // 16 in (53, 55, 61, 63):  # Book III p. 1100
            placement = "vendor"
        else:
            placement = "reserved"
    if placement == "nop":
        e.kind = Kind.NOP
        e.reads.clear()
        e.writes.clear()
        return
    if placement != "=":
        e.reason = _SPR_REASONS[placement]
    if register == "-":
        register = f"spr{number}"
    (e.writes if write else e.reads).add(register)


def spr_cases(target: str) -> list[tuple[str, Expectation]]:
    """XFX fields from III pp. 1105–7 and II p. 1032, including reserved selectors."""
    cases = []
    for name, xo in (("mfspr", 339), ("mftb", 371), ("mtspr", 467)):
        for number in range(1024):
            high, low = divmod(number, 32)
            word = 31 << 26 | 4 << 21 | low << 16 | high << 11 | xo << 1
            assembly = f"mtspr {number},4" if name == "mtspr" else f"{name} 4,{number}"
            cases.append((assembly, expectation(assembly, f"{word:08x}", target)))
    return cases


def expectation(assembly: str, big_endian: str, target: str, *, move: int = 8) -> Expectation:
    """Compute a case from the manual form and its explicit operands."""
    name, operands = _expand(assembly)
    syntax = FORMS[name]
    args = _arguments(syntax, operands)
    rule = syntax.rule
    wide = target != "ppc32"
    e = _explicit(syntax, name, args, wide)
    if rule == "branch":
        _branch(e, name, args, target, move)
    elif rule == "trap":
        _trap(e, name, args, wide)
    elif rule == "nop":
        e.kind = Kind.NOP
    elif rule == "addpcis":
        # Book I p. 74. The NIA bias cancels on a one-unit change to D.
        e.kind, move = Kind.PC_RELATIVE, 65536
        e.reads.add("pc")
        d = args["D"] - 1
        d0, d1, d2 = (d >> 6) % 1024, (d >> 1) % 32, d % 2
        word = 19 << 26 | args["RT"] << 21 | d1 << 16 | d0 << 6 | 2 << 1 | d2
        e.fixup = target_bytes(f"{word:08x}", target).hex()
    elif rule in ("load", "store", "multiple", "string", "atomic", "reservation"):
        _transfer(e, rule, name, args)
    elif rule in ("integer", "logical", "carry", "extend", "compare", "byte-test", "select", "xer"):
        _integer(e, rule, name, args)
    elif rule == "hash":
        e.reads.add("hashpkeyr" if name.endswith("p") else "hashkeyr")
        e.writes.add("memory")
    elif rule == "cr":
        e.update("cr")
    elif rule == "cr-move":
        # Book I p. 129. MTCRF copies only the selected nibbles.
        if name in ("mtcrf", "mtocrf"):
            if not args["FXM"]:
                e.reads.clear()
            else:
                e.writes.add("cr")
                if args["FXM"] != 255:
                    e.reads.add("cr")
        else:
            e.reads.add("cr")
    elif rule == "spr":
        _spr(e, args["SPR"], name == "mtspr")
    elif rule in ("binary-fp", "decimal-fp", "fpscr", "vsx-fp"):
        _floating(e, rule, name)
    elif rule in ("vector", "vector-fp", "saturate", "vscr", "vsx"):
        _vector(e, rule, name)
    elif rule in ("acc", "mma", "mma-sat", "mma-fp"):
        _matrix(e, rule, name, args, wide)
    elif rule not in ("vsr-move", "alignment"):
        _system(e, rule, name)
    if rule in ("load", "store", "integer") and args.get("R"):
        assert args["RA"] == 0
        e.kind = Kind.PC_RELATIVE
        e.reads.add("pc")
        offset = args["SI" if name == "paddi" else "D"]
        big_endian = _pc_relative_words(big_endian, offset)
        e.fixup = target_bytes(_pc_relative_words(big_endian, offset - move), target).hex()
    return Expectation(target_bytes(big_endian, target), e.kind, e.targets, "fixed" if e.reason else e.fixup,
                       ",".join(sorted(e.reads)) or "-", ",".join(sorted(e.writes)) or "-", e.reason, move)
