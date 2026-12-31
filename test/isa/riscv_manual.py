"""RISC-V 20260120 operation rules for the operands in the two manual indexes.

Each rule takes assembler operands, never SLEIGH output or opcode tables.
The psABI and ir.md supply call effects, aliases and conservative barriers.
"""

from __future__ import annotations

from collections.abc import Iterator
import re

from ir import InstructionType as Kind
from test.isa.manual_cases import MOVE, Expectation, lines
from test.isa.riscv_listing import ZVBB, ZV_COMPOSITES, ZV_CRYPTO, vector_listing


def _bank(prefix: str, count: int) -> set[str]:
    return {f"{prefix}{i}" for i in range(count)}


# ILP32D/LP64D and the unknown-transfer policy in ir.md. Include all FP
# widths in a single bank and all aliases of fflags/frm in csreg.
_SAVED = {"gp", "tp", "sp"} | _bank("s", 12)
_GPRS = _SAVED | {"ra"} | _bank("t", 7) | _bank("a", 8)
_FPRS = _bank("fs", 12) | _bank("ft", 12) | _bank("fa", 8)
_VECTORS = _bank("v", 32)
_RESERVATION = {"RESERVE", "RESERVE_ADDRESS", "RESERVE_LENGTH"}
_ALL = _GPRS | _FPRS | _VECTORS | _RESERVATION | {"csreg", "ram"}
_VOLATILE = _ALL - _SAVED
_ARGUMENTS = {"gp", "tp", "sp", "ram", "csreg"} | _bank("a", 8) | _bank("fa", 8)

# RV32I §§1.1.4–6, RV64I, M and B. The compressed instructions in the
# second group expand with rd in the rs1 position (C, integer operations).
_DESTINATION = set("""
lui addi slti sltiu xori ori andi slli srli srai add sub sll slt sltu xor srl sra or and
addiw slliw srliw sraiw addw subw sllw srlw sraw
mul mulh mulhsu mulhu div divu rem remu mulw divw divuw remw remuw
sh1add sh2add sh3add add.uw sh1add.uw sh2add.uw sh3add.uw slli.uw
andn orn xnor max maxu min minu rol ror clz ctz cpop sext.b sext.h zext.h orc.b rev8
rori clzw ctzw cpopw rolw rorw roriw clmul clmulh clmulr
bclr bext binv bset bclri bexti binvi bseti
c.li c.lui c.mv c.addi4spn czero.eqz czero.nez
""".split())
_IN_PLACE = set("""
c.addi c.addiw c.addi16sp c.andi c.slli c.srli c.srai c.sub c.xor c.or c.and
c.subw c.addw c.add c.zext.b c.sext.b c.zext.h c.sext.h c.zext.w c.not c.mul
""".split())
_LOADS = set("lb lh lw ld lbu lhu lwu flh flw fld flq".split())
_STORES = set("sb sh sw sd fsh fsw fsd fsq".split())
_BRANCHES = set("beq bne blt bge bltu bgeu c.beqz c.bnez".split())
_FENCES = {"fence", "fence.tso", "fence.i", "sfence.vma", "hfence.vvma", "hfence.gvma"}
# F/D, Q, Zfh, Zfa and Zfbfmin. Arithmetic, conversions and comparisons
# conservatively alias the sticky exception flags and rounding mode. Sign
# injection, raw transfers, classification and constant loads do not.
_FP_STATUS = set("""
fmadd fmsub fnmadd fnmsub fadd fsub fmul fdiv fsqrt fmin fmax fminm fmaxm
fcvt fcvtmod feq flt fle fleq fltq fround froundnx
""".split())
_FP_PLAIN = {"fclass", "fmv", "fmvh", "fmvp", "fli", "fsgnj", "fsgnjn", "fsgnjx"}


def _registers(operands: str) -> set[str]:
    # Also finds base registers in displacement(rs1). x0 has no IR state.
    return set(re.findall(r"\b\w+\b", operands)) & (_GPRS | _FPRS)


def _names(states: set[str]) -> str:
    return ",".join(sorted(states)) or "-"


def _case(data: bytes, reads: set[str], writes: set[str], kind: Kind = Kind.ARITHMETIC,
          targets: str = "+", *, reason: str = "", fixup: bytes | None = None,
          move: int = MOVE) -> Expectation:
    relocation = "fixed" if reason else "=" if fixup is None else fixup.hex()
    # ir.md lists coincident RISC-V branch targets and continuations once.
    return Expectation(data, kind, targets, relocation, _names(reads), _names(writes), reason, move,
                       unique_targets=True)


def moved_assembly(assembly: str) -> str:
    """Re-express the same target at a different PC for the GNU assembler."""
    if assembly.startswith("auipc zero,"):
        return assembly  # RV32I Table 4. The immediate is a HINT payload.
    if assembly.startswith("auipc "):
        # U-type adds a sign-extended multiple of 4096 to the instruction PC.
        prefix, immediate = assembly.split(",")
        return f"{prefix},{(int(immediate, 0) - 1) & 0xfffff:#x}"
    if ".+" in assembly:
        prefix, offset = assembly.split(".+")
        return f"{prefix}.{int(offset) - MOVE:+d}"
    return assembly


def scalar_case(assembly: str, data: bytes, moved: bytes) -> Expectation:
    """Project a scalar instruction from its assembly syntax into the IR."""
    mnemonic, _, operands = assembly.partition(" ")
    op = mnemonic.split(".")[0]
    dest, _, sources = operands.partition(",")
    rd = _registers(dest)
    src = _registers(sources)
    regs = rd | src
    if mnemonic in _DESTINATION or op in _FP_PLAIN:
        return _case(data, src, rd)
    if mnemonic in _IN_PLACE:
        return _case(data, regs, rd)
    if op in _FP_STATUS:
        return _case(data, src | {"csreg"}, rd | {"csreg"})
    if mnemonic == "c.nop":
        return _case(data, set(), set(), Kind.NOP)
    if mnemonic == "auipc":
        if dest == "zero":
            return _case(data, set(), set(), Kind.PC_RELATIVE)
        return _case(data, set(), rd, Kind.PC_RELATIVE, fixup=moved, move=4096)
    if mnemonic.removeprefix("c.").removesuffix("sp") in _LOADS:
        return _case(data, src | {"ram"}, rd)
    if mnemonic.removeprefix("c.").removesuffix("sp") in _STORES:
        return _case(data, regs, {"ram"})

    # RV32I §1.1.5 and C control transfers. Only the continuation moves.
    if mnemonic in _BRANCHES | {"jal", "c.j", "c.jal"}:
        target = str(int(operands.rsplit(".", 1)[1]))
        if mnemonic in _BRANCHES:
            return _case(data, regs, set(), Kind.BRANCH, target + ",+", fixup=moved)
        if mnemonic == "c.jal" or dest in ("ra", "t0"):
            if int(target) == len(data):
                return _case(data, _ARGUMENTS, _VOLATILE, Kind.CALL, target + ",+",
                             reason="a link to the next instruction can materialize the local PC")
            return _case(data, _ARGUMENTS, _VOLATILE, Kind.CALL, target + ",+", fixup=moved)
        if mnemonic == "jal" and dest != "zero":
            return _case(data, set(), rd, Kind.BRANCH, target,
                         reason="the non-ABI link destination exposes PC+4 as data")
        return _case(data, set(), set(), Kind.BRANCH, target, fixup=moved)
    if mnemonic in ("jalr", "c.jr", "c.jalr"):
        base = src if mnemonic == "jalr" else rd
        if mnemonic == "c.jalr" or (mnemonic == "jalr" and dest in ("ra", "t0")):
            return _case(data, _ARGUMENTS | base, _VOLATILE, Kind.CALL_INDIRECT, "*,+")
        if mnemonic == "jalr" and dest != "zero":
            return _case(data, base, _VOLATILE | rd, Kind.BRANCH, "?",
                         reason="the non-ABI link destination exposes PC+4 as data")
        if (mnemonic == "c.jr" and dest in ("ra", "t0")) or sources in ("0(ra)", "0(t0)"):
            return _case(data, base, _VOLATILE, Kind.RET, "-")
        return _case(data, base, _VOLATILE, Kind.BRANCH, "?")

    # Zicsr, Table 1. Suppressing the destination suppresses a CSRRW read.
    # A zero register or zero immediate mask suppresses a CSRRS/CSRRC write.
    if mnemonic in ("csrrw", "csrrwi", "csrrs", "csrrsi", "csrrc", "csrrci"):
        swap = mnemonic.startswith("csrrw")
        mask = operands.split(",")[2]
        read = {"csreg"} if not swap or dest != "zero" else set()
        write = {"csreg"} if swap or mask not in ("zero", "0") else set()
        return _case(data, src | read, rd | write)

    # A, Zalrsc and Zaamo. aq/rl constrain ordering without changing operands.
    if op == "lr":
        return _case(data, src | {"ram"}, rd | _RESERVATION)
    if op == "sc":
        return _case(data, src | _RESERVATION, rd | {"ram"} | _RESERVATION)
    if op in {f"amo{o}" for o in ("add", "swap", "xor", "and", "or", "min", "max", "minu", "maxu")}:
        return _case(data, src | {"ram"}, rd | {"ram"})

    # Privileged ISA, machine traps, returns, wait and hypervisor memory
    # operations. Unmodelled exception/ordering state uses the full IR barrier.
    if mnemonic in ("ecall", "ebreak", "c.ebreak"):
        return _case(data, _ALL, _ALL, Kind.CALL_INDIRECT, "*,+",
                     reason="the exception records the trapping PC in xepc or dpc")
    if mnemonic in ("sret", "mret", "dret"):
        return _case(data, _ALL, _ALL, Kind.RET, "-",
                     reason="return must execute in the original privilege or debug context")
    if mnemonic == "wfi":
        return _case(data, _ALL, _ALL, reason="a pending interrupt records the WFI resume PC")
    if mnemonic in _FENCES:
        return _case(data, _ALL, _ALL)
    if op in ("hlv", "hlvx"):
        return _case(data, src | {"csreg", "ram"}, rd)
    if op == "hsv":
        return _case(data, regs | {"csreg"}, {"ram"})
    raise AssertionError(f"missing RISC-V operation rule for {assembly}")


def parcel_references(data: bytes, pc: int, bits: int) -> tuple[int, ...]:
    """RV32I §1.1.5 and C 2.0 control flow from a possible instruction start.

    The bit lists read each signed immediate from the most significant
    bit down to bit one. A call's continuation is not a cross-reference.
    """
    word = int.from_bytes(data, "little")

    def offset(*positions: int) -> int:
        value = -((word >> positions[0]) & 1)
        for bit in positions[1:]:
            value = 2 * value + ((word >> bit) & 1)
        return 2 * value

    length = 4 if word & 3 == 3 else 2
    if len(data) < length:
        return ()
    next_pc = pc + length
    opcode = word & 127
    rd = (word >> 7) & 31
    compressed = word & 0xe003
    conditional = call = False
    if opcode == 0x63 and (word >> 12) & 7 in (0, 1, 4, 5, 6, 7):
        target = pc + offset(31, 7, *range(30, 24, -1), *range(11, 7, -1))
        conditional = True
    elif opcode == 0x6f:
        target = pc + offset(31, *range(19, 11, -1), 20, *range(30, 20, -1))
        call = rd in (1, 5)
    elif word & 0xff07f == 0x67:
        # JALR with rs1=x0. Bit zero of the signed immediate is discarded.
        target = offset(*range(31, 20, -1))
        call = rd in (1, 5)
    elif compressed in (0xc001, 0xe001):  # C.BEQZ and C.BNEZ
        target = pc + offset(12, 6, 5, 2, 11, 10, 4, 3)
        conditional = True
    elif compressed == 0xa001 or (compressed == 0x2001 and bits == 32):
        target = pc + offset(12, 8, 10, 9, 6, 7, 2, 11, 5, 4, 3)
        call = compressed == 0x2001
    else:
        return ()
    target %= 1 << bits
    if call and target == next_pc:
        return ()
    return (target, next_pc) if conditional and target != next_pc else (target,)


def _vector_case(mnemonic: str, operands: str, data: bytes) -> Expectation:
    """V §§3–8 and 10–17, vector crypto §31, Zvfbfmin and Zvfbfwma.

    Scalar operands keep their ABI names. vtype, vl, vstart, masks and the
    tail policy are dynamic, so the IR keeps the vector bank live even on
    a partial destination. Successful vector execution resets vstart.
    """
    first, _, rest = operands.partition(",")
    src, rd = _registers(rest), _registers(first)
    status = {"csreg"}
    if mnemonic in ("vsetvl", "vsetvli", "vsetivli"):
        return _case(data, status | src, status | rd)
    reads = _VECTORS | status | src
    if "(" in operands:
        if mnemonic.startswith("vs"):
            return _case(data, reads, status | {"ram"})
        assert mnemonic.startswith("vl"), mnemonic
        reads.add("ram")
    if rd:
        assert mnemonic in ("vmv.x.s", "vfmv.f.s", "vcpop.m", "vfirst.m"), mnemonic
        return _case(data, reads, status | rd)
    assert first.startswith("v"), operands
    return _case(data, reads, status | _VECTORS)


def _pair(reg: str) -> set[str]:
    # Zilsd §34.1.3 and Zacas. Inventory pairs start within one ABI bank.
    if reg == "zero":
        return set()
    prefix, index = reg[0], int(reg[1:])
    assert prefix in ("a", "s") and index in (0, 8), reg
    return {reg, f"{prefix}{index + 1}"}


def extension_variants(assembly: str, data: bytes) -> Iterator[tuple[str, bytes]]:
    """Expand selector fields using their architectural positions before assembly."""
    mnemonic, separator, operands = assembly.partition(" ")
    word = int.from_bytes(data, "little")
    if mnemonic in ZVBB or mnemonic in ZV_CRYPTO["zvbc"]:
        # OP-V integer immediates occupy vs1. VROR adds bit 26 on both XLENs.
        shifts = {"vror.vi": 64, "vwsll.vi": 32}.get(mnemonic, 1)
        for n in range(shifts):
            label = assembly if shifts == 1 else f"{assembly.rsplit(',', 1)[0]},{n}"
            shifted = word | (n & 31) << 15 | (n >> 5) << 26
            yield label, shifted.to_bytes(4, "little")
            yield label + ",v0.t", (shifted & ~(1 << 25)).to_bytes(4, "little")
    elif mnemonic in ("vaeskf1.vi", "vaeskf2.vi", "vsm3c.vi", "vsm4k.vi"):
        # §§31.3.5–6, 23 and 25 include remapped and ignored immediate bits.
        for n in range(32):
            yield f"{assembly.rsplit(',', 1)[0]},{n}", (word | n << 15).to_bytes(4, "little")
    elif mnemonic in ("mop.r.0", "mop.rr.0"):
        # Zimop §9.1, split n across bit 30, bits 27:26 and (R only) 21:20.
        single = mnemonic == "mop.r.0"
        for n in range(32 if single else 8):
            top = n >> 2 if single else n
            selector = (top >> 2) << 30 | (top & 3) << 26
            if single:
                selector |= (n & 3) << 20
            yield f"{mnemonic[:-1]}{n} {operands}", (word | selector).to_bytes(4, "little")
    elif mnemonic == "c.mop.5":
        # Zcmop table 1. Only the odd numbers through 15 are allocated.
        assert word == 0x6281
        for n in range(1, 16, 2):
            yield f"c.mop.{n}", (0x6001 | n << 7).to_bytes(2, "little")
    elif mnemonic.startswith(("amo", "ssamoswap.")):
        # Zabha, Zacas and Zicfiss retain A's release and acquire bits.
        for code, suffix in enumerate(("", ".rl", ".aq", ".aqrl")):
            yield mnemonic + suffix + separator + operands, (word | code << 25).to_bytes(4, "little")
    elif operands.endswith(",rne"):
        for code, mode in zip((0, 1, 2, 3, 4, 7), ("rne", "rtz", "rdn", "rup", "rmm", "dyn"), strict=True):
            yield assembly[:-3] + mode, (word | code << 12).to_bytes(4, "little")
    else:
        yield assembly, data


def vector_crypto_cases(extension: str) -> list[tuple[str, bytes, bool]]:
    """§31.2 includes no additional encodings for the latency-only Zvkt."""
    enabled = ZV_COMPOSITES.get(extension, {extension})
    names = set().union(*(ZV_CRYPTO.get(ext, set()) for ext in enabled))
    rows = {}
    for line in lines("riscv_extensions.txt"):
        width, arch, raw, asm = line.split(" ", 3)
        if arch.removeprefix("i_") not in ZV_CRYPTO:
            continue
        assert width == "both"
        for label, data in extension_variants(asm, bytes.fromhex(raw)):
            rows[label] = (label, data, label.split()[0] in names)
    assert len(rows) == 153  # Zvknha and Zvknhb share three encodings.
    return list(rows.values())


def extension_case(bits: int, arch: str, assembly: str, data: bytes) -> Expectation:
    """Operation and placement rules for the supplemental profiles."""
    mnemonic, _, operands = assembly.partition(" ")
    dest, _, sources = operands.partition(",")
    rd, src = _registers(dest), _registers(sources)
    if mnemonic.startswith("v"):
        mask, value = vector_listing(bits)[mnemonic]
        assert int.from_bytes(data, "little") & mask == value, assembly
        return _vector_case(mnemonic, operands, data)
    if "zilsd" in arch:
        # RV32 uncompressed and compressed transfers share pair semantics.
        if mnemonic in ("ld", "c.ld", "c.ldsp"):
            return _case(data, src | {"ram"}, _pair(dest))
        assert mnemonic in ("sd", "c.sd", "c.sdsp")
        return _case(data, src | _pair(dest), {"ram"})
    if mnemonic.startswith("amocas."):
        # The compare value in rd is consumed before the original memory
        # value replaces it. The double-XLEN forms use two register pairs.
        value, base = sources.split(",")
        pair = mnemonic.split(".")[1] == ("d" if bits == 32 else "q")
        compare = _pair(dest) if pair else rd
        update = _pair(value) if pair else _registers(value)
        return _case(data, _registers(base) | compare | update | {"ram"}, compare | {"ram"})
    if arch == "i_zalasr":
        # Zalasr §§16.1.2–3. The required ordering annotation adds no operand.
        if mnemonic.startswith("l"):
            return _case(data, src | {"ram"}, rd)
        assert mnemonic.startswith("s")
        return _case(data, rd | src, {"ram"})
    if mnemonic.startswith("wrs."):
        return _case(data, _RESERVATION, set(),
                     reason="Zawrs follows WFI interrupt-resume rules, exposing the next PC")

    # Zcmp §§28.1.13, Zcmt §§28.1.14. The register moves have no stack,
    # PC or table effect. A failed PUSH/POP restarts the multi-access sequence.
    if mnemonic == "cm.mvsa01":
        return _case(data, {"a0", "a1"}, rd | src)
    if mnemonic == "cm.mva01s":
        return _case(data, rd | src, {"a0", "a1"})
    if mnemonic in ("cm.push", "cm.pop", "cm.popret", "cm.popretz"):
        reason = "the multi-access sequence restarts at the saved xEPC after a partial fault"
        saved = _registers(operands) | {"sp"}
        stack = {"ram", "sp"}
        if mnemonic == "cm.push":
            return _case(data, saved, stack, reason=reason)
        if mnemonic == "cm.pop":
            return _case(data, stack, saved, reason=reason)
        if mnemonic == "cm.popretz":
            saved.add("a0")
        return _case(data, stack, saved, Kind.RET, "-", reason=reason)
    if mnemonic == "cm.jt":
        return _case(data, {"ram", "csreg"}, set(), Kind.BRANCH, "?",
                     reason="a fault on the second instruction fetch records the table jump PC")
    if mnemonic == "cm.jalt":
        return _case(data, _ALL, _VOLATILE, Kind.CALL_INDIRECT, "*,+",
                     reason="the table fetch can trap with the jump PC and the link exposes PC+2")

    # CMO and Svinval. Conservative RAM aliases include cache maintenance.
    if mnemonic.startswith("prefetch."):
        return _case(data, rd, set())
    if mnemonic.startswith("cbo."):
        return _case(data, rd | {"ram"}, {"ram"})
    if mnemonic in ("sinval.vma", "hinval.vvma", "hinval.gvma", "sfence.w.inval", "sfence.inval.ir"):
        affected = {"csreg", "ram"}
        return _case(data, rd | src | affected, affected)
    if mnemonic == "mnret":
        return _case(data, {"csreg"}, {"csreg"}, Kind.RET, "-",
                     reason="the NMI return must execute in its interrupted machine context")
    if mnemonic.startswith(("ntl.", "c.ntl.")):
        return _case(data, set(), set(), reason="Zihintntl applies only to the immediately following instruction")
    if mnemonic == "pause" or mnemonic.startswith("c.mop."):
        return _case(data, set(), set())
    if mnemonic.startswith("mop."):
        # Zimop §9.1 defines no syntactic dependency on rs1 or rs2.
        return _case(data, set(), rd)

    # CFI §§33.1–2. The SSP and landing-pad state alias the CSR bank.
    if mnemonic == "lpad":
        return _case(data, {"t2", "csreg"}, {"csreg"},
                     reason="the landing pad must remain at the indirect transfer target")
    if mnemonic == "ssrdp":
        return _case(data, {"csreg"}, rd)
    if mnemonic.startswith("ssamoswap."):
        return _case(data, src | {"ram"}, rd | {"ram"})
    if mnemonic in ("sspush", "c.sspush"):
        return _case(data, rd | {"csreg"}, {"csreg", "ram"})
    if mnemonic in ("sspopchk", "c.sspopchk"):
        return _case(data, rd | {"csreg", "ram"}, {"csreg"},
                     reason="a failed return-address check raises a software-check trap at this PC")

    return scalar_case(assembly, data, data)
