"""Arm DDI 0602 A64 operation rules for the indexed Armv8.5-A operands.

The XML-derived fields identify implicit reads, partial writes, conditions
and status updates. The assembly supplies the actual operands. See ir.md
for aliasing and the conservative AAPCS64 call and exception projections.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import re

from ir import InstructionType as Kind
from test.isa.manual_cases import MOVE, Expectation, lines


def _bank(prefix: str, count: int) -> set[str]:
    return {f"{prefix}{i}" for i in range(count)}


# x8 carries an indirect result and x18 is platform-specific. No SIMD
# register has a full 128-bit preservation guarantee at a public interface.
_CALL_INPUTS = _bank("x", 9) | _bank("v", 8) | {"x18", "sp", "mem", "fpstate"}
_CALL_WRITES = _bank("x", 19) | _bank("v", 32) | {"pc", "x30", "nzcv", "mem", "fpstate", "reservation"}
_ALL = _CALL_WRITES | _bank("x", 31) | {"sp", "system"}
_BRANCHES = {"branch_imm", "condbranch", "compbranch", "testbranch"}
_RELATIVE = _BRANCHES | {"pcreladdr", "loadlit"}
_DATA = set("""
addsub_imm log_imm movewide bitfield extract dp_1src dp_2src dp_3src log_shift
addsub_shift addsub_ext addsub_carry rmif setf condcmp_reg condcmp_imm condsel
""".split())
_SYSTEM = {"systemmove", "systeminstrs", "pstate", "hints", "barriers"}
_MEMORY = {"asisdlse", "asisdlsep", "asisdlso", "asisdlsop", "comswap", "comswappr",
           "ldapstl_unscaled", "memop"}
_AUTH_BRANCH = "the signed control transfer requires its original link, key and branch-target context"
_EXCEPTION = "the exception or debug transfer can expose the instruction or return PC"
_EXCLUSIVE = "a move in isolation can break the linked exclusive access sequence"
_TRANSLATION = (
    "sctlr_", "tcr_", "ttbr0_", "ttbr1_", "mair_", "amair_", "hcr_", "scr_",
    "vttbr_", "vtcr_", "vsttbr_", "vstcr_", "dacr32_",
)
_DEBUG_CONTROL = (
    "dbgbcr", "dbgbvr", "dbgwcr", "dbgwvr", "mdscr_", "mdcr_", "oslar_", "osdlr_", "contextidr_",
)


def _register_constraint(name: str, write: bool) -> str:
    """Arm DDI 0595 (2019-06), register access descriptions, in unchanged processor context."""
    if name in {"dlr_el0", "dspsr_el0"}:
        return "DLR and DSPSR require instruction injection in Debug state"
    if not write:
        return ""
    if name.startswith(_TRANSLATION):
        return "the write can change translation or permissions of an instruction fetch"
    if name.startswith(_DEBUG_CONTROL):
        return "a debugger can match the new execution address or context immediately after this write"
    if name.startswith(("actlr_", "hacr_")):
        return "implementation-defined processor controls can change instruction execution"
    if name.startswith("rmr_"):
        return "a reset request can terminate execution in the original context"
    if name == "spsel":
        return "the write can change the active SP bank"
    return ""


@dataclass(frozen=True)
class Encoding:
    page: str
    group: str
    feature: str
    mask: int
    value: int
    excluded: tuple[int, ...]
    word: int
    assembly: str

    @property
    def key(self) -> str:
        return f"{self.page}/{self.value:08x}"

    @property
    def data(self) -> bytes:
        return self.word.to_bytes(4, "little")

    @property
    def move(self) -> int:
        return 4096 if self.page == "adrp" else MOVE

    @property
    def moved_assembly(self) -> str:
        if self.group not in _RELATIVE:
            return self.assembly
        # All examples use assembler byte offsets, including ADRP. Move
        # ADRP across a page so testing cannot pass with an untouched imm.
        prefix, offset = self.assembly.rsplit("#", 1)
        return f"{prefix}#{int(offset) - self.move}"

    def matches(self, word: int) -> bool:
        return word & self.mask == self.value and (
            not self.excluded or word & self.excluded[0] != self.excluded[1]
        )


def _row(line: str) -> Encoding:
    page, group, feature, mask, value, exclusion, word, assembly = line.split(maxsplit=7)
    excluded = () if exclusion == "-" else tuple(int(n, 16) for n in exclusion.split("/"))
    return Encoding(page, group, feature, int(mask, 16), int(value, 16), excluded, int(word, 16), assembly)


INDEX = [_row(line) for line in lines("aarch64.txt")]
_FIELDS = [line.split() for line in lines("aarch64_fields.txt")]
PAGE_COUNTS = {page: int(count) for page, count, *_ in _FIELDS}
ROLES = {page: frozenset(fields) for page, _, *fields in _FIELDS}


def _registers(text: str) -> list[str]:
    # Register lists preserve order for pairs, CASP, and status destinations.
    # Zero registers and immediates contribute no state.
    result = []
    for name in re.findall(r"\b(?:[xwvbhsdq]\d+|w?sp)\b", text):
        if name.endswith("sp"):
            result.append("sp")
        else:
            result.append(("x" if name[0] in "xw" else "v") + name[1:])
    return result


def _case(row: Encoding, reads: set[str], writes: set[str], kind: Kind = Kind.ARITHMETIC,
          targets: str = "+", *, fixup: bytes | None = None, reason: str = "") -> Expectation:
    relocation = "fixed" if reason else "=" if fixup is None else fixup.hex()
    return Expectation(row.data, kind, targets, relocation, ",".join(sorted(reads)) or "-",
                       ",".join(sorted(writes)) or "-", reason, row.move)


def _relative(row: Encoding, operands: str, moved: bytes) -> Expectation:
    registers = set(_registers(operands))
    if row.group == "pcreladdr":
        return _case(row, {"pc"}, registers, Kind.PC_RELATIVE, fixup=moved)
    if row.group == "loadlit":
        return _case(row, {"pc", "mem"}, registers, Kind.PC_RELATIVE, fixup=moved)
    target = str(int(operands.rsplit("#", 1)[1]))
    if row.page == "bl":
        return _case(row, _CALL_INPUTS | {"pc"}, _CALL_WRITES, Kind.CALL, target + ",+", fixup=moved)
    reads = {"pc"} | registers
    if row.group == "condbranch" and not row.assembly.startswith(("b.al ", "b.nv ")):
        reads.add("nzcv")
        target += ",+"
    if row.group in ("compbranch", "testbranch"):
        target += ",+"
    return _case(row, reads, {"pc"}, Kind.BRANCH, target, fixup=moved)


def _indirect(row: Encoding, operands: str) -> Expectation:
    if row.page in ("eret", "ereta", "drps"):
        return _case(row, _ALL, _ALL, Kind.RET, "-",
                     reason="exception return restores saved PC, privilege and execution state")
    reads = set(_registers(operands))
    reason = ""
    if row.feature == "PAuth":
        reads.add("system")
        reason = _AUTH_BRANCH
    if row.page in ("ret", "reta"):
        if not operands:
            reads.add("x30")
        if row.page == "reta":
            reads.add("sp")
        return _case(row, reads, {"pc"}, Kind.RET, "-", reason=reason)
    if row.page in ("blr", "blra"):
        return _case(row, reads | _CALL_INPUTS, _CALL_WRITES, Kind.CALL_INDIRECT, "*,+", reason=reason)
    assert row.page in ("br", "bra"), row
    return _case(row, reads, {"pc"}, Kind.BRANCH, "?", reason=reason)


def _system(row: Encoding, op: str, operands: str) -> Expectation:
    regs = set(_registers(operands))
    if op == "nop":
        return _case(row, set(), set(), Kind.NOP)
    if op == "bti":
        return _case(row, set(), set(), reason="BTI must remain at the protected indirect target")
    if row.feature == "PAuth":
        # The HINT aliases use implicit destinations. The SP signing forms
        # can also act as landing pads on guarded pages.
        if op.endswith("1716"):
            return _case(row, {"x17", "x16", "system"}, {"x17"})
        inputs = {"x30", "system"}
        if op.endswith("sp"):
            inputs.add("sp")
        reason = "implicit BTI landing pad at the signed entry" if op in ("paciasp", "pacibsp") else ""
        return _case(row, inputs, {"x30"}, reason=reason)
    if op == "clrex":
        return _case(row, set(), {"reservation"})
    if op in ("dmb", "dsb", "isb", "sb", "sys", "sysl"):
        # SYS/SYSL may perform address translation or cache maintenance.
        shared = {"system", "mem"}
        return _case(row, shared | (regs if op == "sys" else set()),
                     shared | (regs if op == "sysl" else set()))
    if op in ("cfinv", "axflag", "xaflag"):
        return _case(row, {"nzcv"}, {"nzcv"})
    if op in ("mrs", "msr"):
        sysreg = operands.lower().split(", ")[op == "mrs"]
        state = {"nzcv": "nzcv", "fpcr": "fpstate", "fpsr": "fpstate"}.get(sysreg, "system")
        reason = _register_constraint(sysreg, op == "msr")
        if op == "mrs":
            if sysreg in {"dbgdtr_el0", "dbgdtrrx_el0", "icc_iar0_el1", "icc_iar1_el1"}:
                regs.add("system")  # Consume DCC input or acknowledge a pending interrupt.
            if sysreg in {"rndr", "rndrrs"}:
                regs.add("nzcv")  # Random number generation reports success through NZCV.
            return _case(row, {state}, regs, reason=reason)
        if sysreg in {"daifset", "daifclr", "fpcr", "fpsr"}:
            # The selected fields replace only part of the shared state.
            regs.add(state)
        return _case(row, regs, {state, "sp"} if sysreg == "spsel" else {state}, reason=reason)
    if op in ("wfe", "wfi", "sev", "sevl", "psb", "tsb", "esb"):
        return _case(row, {"system"}, {"system"})
    assert op in ("yield", "hint", "csdb"), row
    return _case(row, set(), set())


def _memory(row: Encoding, op: str, operands: str) -> Expectation:
    # Split at the address bracket, not a preceding vector lane subscript.
    data, address = operands.split(", [", 1)
    address_regs = _registers(address)
    address_reads = set(address_regs)
    if row.group == "ldst_pac":
        address_reads.add("system")
    writeback = {address_regs[0]} if address.endswith("!") or "]," in address else set()
    regs = _registers(data)
    if row.group in ("comswap", "comswappr"):
        compare = set(regs[:2 if row.group == "comswappr" else 1])
        return _case(row, address_reads | set(regs) | {"mem"}, compare | {"mem"})
    if row.group == "memop" and not op.startswith("ldapr"):
        source, result = regs
        return _case(row, address_reads | {source, "mem"}, {result, "mem"})
    if row.group in ("ldstexclp", "ldstexclr"):
        if op.startswith("ld"):
            return _case(row, address_reads | {"mem"}, set(regs) | {"reservation"}, reason=_EXCLUSIVE)
        return _case(row, address_reads | set(regs[1:]) | {"reservation"},
                     {regs[0], "mem", "reservation"}, reason=_EXCLUSIVE)
    if op.startswith("st"):
        return _case(row, address_reads | set(regs), {"mem"} | writeback)
    assert op.startswith(("ld", "prf")), row
    if "}[" in data:
        address_reads.update(regs)  # A lane load preserves every other lane.
    return _case(row, address_reads | {"mem"}, writeback | set(regs))


def _data_processing(row: Encoding, op: str, operands: str) -> Expectation:
    fields = ROLES[row.page]
    # Compare and flag-setting operations have no explicit general destination.
    if row.group in ("condcmp_imm", "condcmp_reg", "floatcmp", "floatccmp", "rmif", "setf"):
        dest, sources = "", operands
    else:
        dest, _, sources = operands.partition(", ")
    rd = set(_registers(dest))
    reads = set(_registers(sources))
    writes = rd.copy()
    if fields & {"Xd", "Vd"} or (
        "Vpart" in fields and (op.endswith("2") or "[1]" in dest)
    ):
        reads.update(rd)
    if row.feature == "PAuth":
        reads.add("system")
    if "cond" in fields:
        # ConditionHolds makes both AL and NV unconditional. A select then
        # ignores the false input, while a compare still uses both inputs.
        if operands.endswith((", al", ", nv")):
            if row.group in ("condsel", "floatsel"):
                reads = set(_registers(sources.split(",")[0]))
        else:
            reads.add("nzcv")
    if row.group in ("setf", "addsub_carry"):
        reads.add("nzcv")  # SETF preserves C. ADC and SBC consume it.
    if "NZCV" in fields:
        writes.add("nzcv")
    if op == "rmif":
        mask = int(operands.split("#")[-1], 0)
        if not mask:
            writes.discard("nzcv")
        elif mask != 15:
            reads.add("nzcv")
    # Saturation sets cumulative FPSR.QC, preserving its previous value
    # otherwise. FPAbs and FPNeg use FPCR only with the later FEAT_AFP.
    if "QC" in fields or ("FPCR" in fields and op not in ("fabs", "fneg")):
        reads.add("fpstate")
        writes.add("fpstate")
    return _case(row, reads, writes)


def expectation(row: Encoding, moved: bytes) -> Expectation:
    op, _, operands = row.assembly.partition(" ")
    if row.group in _RELATIVE:
        return _relative(row, operands, moved)
    if row.group in ("exception", "reserved"):
        return _case(row, _ALL, _ALL, Kind.CALL_INDIRECT, "*,+", reason=_EXCEPTION)
    if row.group == "branch_reg":
        return _indirect(row, operands)
    if row.group in _SYSTEM:
        return _system(row, op, operands)
    if row.group in _MEMORY or row.group.startswith("ldst"):
        return _memory(row, op, operands)
    if row.group in _DATA or row.group.startswith(("asimd", "asisd", "float", "crypto")):
        return _data_processing(row, op, operands)
    raise AssertionError(f"missing A64 operation rule for {row.page}/{row.group}")


def system_registers(rt: int) -> Iterator[tuple[str, str, Expectation]]:
    """Build both directions from the named Armv8.5-A accessors and DDI 0602 encoding fields."""
    reg = "xzr" if rt == 31 else f"x{rt}"
    for line in lines("aarch64_registers.txt"):
        *fields, read, write = line.split()
        if read.startswith(("ZCR_", "ID_AA64ZFR")):
            continue  # The LP64 inventory excludes SVE.
        op0, op1, crn, crm, op2 = map(int, fields)
        numeric = f"S{op0}_{op1}_C{crn}_C{crm}_{op2}"
        selector = op0 << 19 | op1 << 16 | crn << 12 | crm << 8 | op2 << 5
        for op, name in (("mrs", read), ("msr", write)):
            if name == "-":
                continue
            base = 0xD5200000 if op == "mrs" else 0xD5000000
            operands = f"{reg}, {name}" if op == "mrs" else f"{name}, {reg}"
            asm = f"{op} {operands}"
            row = Encoding(op, "systemmove", "-", 0xFFF00000, base | 0x100000, (), base | selector | rt, asm)
            yield asm, asm.replace(name, numeric), _system(row, op, operands)
