"""Project Intel SDM vol. 2A–2C scalar Operation and Flags Affected into ir.md.

The instruction name selects the manual's entry, including its aliases.
Each function returns the input and output states. An address register is
read even for a pure store. Only a memory source reads the RAM value.
"""

from __future__ import annotations

import re

from test.isa.intel_encodings import modrm_offset
from test.isa.intel_operands import ARGUMENTS, CALLEE_SAVED, Operands, tracked
from test.isa.intel_vector import vector
from test.isa.intel_x87 import x87

CONDITIONS = frozenset("A AE B BE C E G GE L LE NA NAE NB NBE NC NE NG NGE NL NLE NO NP NS NZ O P PE PO S Z".split())
COUNT_BRANCH = {"JCXZ", "JECXZ", "JRCXZ"}
LOOPS = {"LOOP", "LOOPE", "LOOPNE"}
BRANCHES = {"J" + cc for cc in CONDITIONS} | COUNT_BRANCH | LOOPS | {"JMP", "XBEGIN"}
RETURNS = {"RET", "RETF", "IRET", "IRETD", "IRETQ"}
TRAPS = {"HLT", "INT", "INT3", "INTO", "RSM", "SYSCALL", "SYSENTER", "SYSEXIT", "SYSRET",
         "UD0", "UD1", "UD2", "XABORT"}
# Opaque side effects per the IR's system/transaction/userop policy.
# Their unrepresented state (e.g. I/O or cache state) is a reorder barrier.
SYSTEM = frozenset("""
    CLFLUSH CLFLUSHOPT CLWB CPUID INVLPG INVPCID LGDT LIDT LLDT LTR MONITOR MWAIT
    OUT OUTSB OUTSW OUTSD PTWRITE RDTSCP SWAPGS VLDMXCSR WRMSR WRPKRU WRFSBASE WRGSBASE XEND
    FXRSTOR FXRSTOR64 FXSAVE FXSAVE64 XRSTOR XRSTOR64 XRSTORS XRSTORS64
    XSAVE XSAVE64 XSAVEC XSAVEC64 XSAVEOPT XSAVEOPT64 XSAVES XSAVES64
""".split())


def _string(op: Operands) -> tuple[set[str], set[str]]:
    # Vol. 2A CMPS, INS, LODS and vol. 2B MOVS, SCAS, STOS.
    # DF determines both index updates. The destination is always ES:DI.
    stem = op.name[:-1]
    reads, writes = {"flags"}, set()
    if stem in {"LODS", "MOVS", "CMPS"}:
        reads |= op.states("SI", "MEM")
        writes.add(op.reg("SI"))
    if stem in {"INS", "STOS", "SCAS", "MOVS", "CMPS"}:
        reads.add(op.reg("DI"))
        if not op.wide:
            reads.add("ES")
        writes.add(op.reg("DI"))
    if stem in {"SCAS", "STOS"}:
        reads.add(op.reg("AX"))
    if stem in {"SCAS", "CMPS"}:
        reads.add("ram")
        writes.add("flags")
    if stem == "LODS":
        writes.add(op.reg("AX"))
    if stem == "INS":
        reads.add(op.reg("DX"))
    if stem in {"INS", "MOVS", "STOS"}:
        writes.add("ram")
    return reads, writes


def _control(op: Operands) -> tuple[set[str], set[str]]:
    name, args = op.name, op.args
    volatile = set(tracked(op.bits) - CALLEE_SAVED[op.bits])
    if name == "CALL":
        reads = ARGUMENTS[op.bits] | op.states(*args)
        if op.far:
            reads.add("CS")
        return reads, volatile
    if name in RETURNS:
        return op.states("SP", "MEM"), volatile
    if name == "JMP":
        return (op.states(*args), volatile) if args[0] == "MEM" or not args[0].startswith(("$", "0X")) or ":" in args[0] else (set(), set())
    if name == "XBEGIN":
        # XBEGIN's deferred abort can restore the pre-transaction context.
        return set(tracked(op.bits)), set(tracked(op.bits))
    if name in LOOPS:
        return op.states("CX") | ({"flags"} if name != "LOOP" else set()), op.states("CX")
    if name in COUNT_BRANCH:
        return op.states("CX"), set()
    return {"flags"}, set()


def _stack(op: Operands) -> tuple[set[str], set[str]]:
    name, args = op.name, op.args
    if name == "ENTER":
        regs = op.states("SP", "BP")
        # Only nesting levels >= 2 have prior frame pointers to copy.
        return regs | ({"ram"} if int(args[1]) > 1 else set()), regs | {"ram"}
    if name == "LEAVE":
        return op.states("BP", "MEM"), op.states("SP", "BP")
    values = op.states(*args)
    if name in {"POPA", "POPAD", "PUSHA", "PUSHAD"}:
        values = op.states("AX", "BX", "CX", "DX", "SI", "DI", "BP")
    if name.startswith("POPF"):
        # Only writable bits are restored.
        return op.states("SP", "MEM", "flags"), op.states("SP", "flags")
    if name.startswith("PUSHF"):
        values = {"flags"}
    if name.startswith("PUSH"):
        return values | op.states("SP"), op.states("SP", "MEM")
    return op.states("SP", "MEM"), values | op.states("SP")


def _operation(op: Operands, data: bytes) -> tuple[set[str], set[str]]:
    n, a = op.name, op.args
    if n in BRANCHES or n in RETURNS or n == "CALL":
        return _control(op)
    if n in TRAPS or n in SYSTEM:
        return set(tracked(op.bits)), set(tracked(op.bits))
    if n in {"NOP", "PAUSE"}:
        return set(), set()
    if n in {"LFENCE", "SFENCE", "MFENCE", "INVD", "WBINVD"}:
        # SDM vol. 3A §§10.2.5, 10.3. Ordering and cache effects have no
        # register operand. test_x86_ordering checks the separate barrier.
        return set(), set()
    if n.startswith("F") or n == "WAIT":
        return x87(op)
    if not a and re.fullmatch("(CMPS|MOVS|LODS|STOS|SCAS|INS)[BWDQ]", n):
        return _string(op)
    if n in {"ENTER", "LEAVE", "POPA", "POPAD", "PUSHA", "PUSHAD", "POP", "PUSH",
             "POPF", "POPFD", "POPFQ", "PUSHF", "PUSHFD", "PUSHFQ"}:
        return _stack(op)

    inputs = op.states(*a)
    sources = op.states(*a[1:])
    dest = op.states(*a[:1])
    if n in {"AAA", "AAS", "DAA", "DAS", "AAM", "AAD"}:
        return op.states("AX") | (set() if n in {"AAM", "AAD"} else {"flags"}), op.states("AX", "flags")
    if n in {"ADC", "ADCX", "ADOX", "SBB", "RCL", "RCR"}:
        return inputs | {"flags"}, dest | {"flags"}
    if n in {"ADD", "AND", "OR", "XOR", "SUB", "NEG", "INC", "DEC", "ARPL", "BTC", "BTR", "BTS",
             "ROL", "ROR", "SHL", "SAL", "SHR", "SAR", "SHLD", "SHRD"}:
        return inputs, dest | {"flags"}
    if n in {"BSF", "BSR", "LAR", "LSL", "LZCNT", "TZCNT", "POPCNT", "ANDN", "BEXTR",
             "BLSI", "BLSMSK", "BLSR", "BZHI"}:
        return sources, dest | {"flags"}
    if n in {"BT", "CMP", "TEST", "VERR", "VERW"}:
        return inputs, {"flags"}
    if n in {"BSWAP", "NOT", "CRC32"}:
        return inputs, dest
    if n in {"XCHG", "XADD"}:
        return inputs, inputs | ({"flags"} if n == "XADD" else set())
    if n == "CMPXCHG":
        return inputs | op.states("AX"), dest | op.states("AX", "flags")
    if n in {"CMPXCHG8B", "CMPXCHG16B"}:
        return op.states("AX", "BX", "CX", "DX", "MEM"), op.states("AX", "DX", "MEM", "flags")
    if n == "MOV" and any(re.fullmatch(r"(?:CR|DR)\d+", arg) for arg in a):
        # SDM vol. 2B pp. 4-41, 4-43. Both directions leave OF, SF, ZF,
        # AF, PF and CF undefined, including moves involving CR8.
        aliases = {"DR4": "DR6", "DR5": "DR7"}
        if inputs & aliases.keys():
            dst, src = (aliases.get(reg, reg) for reg in a)
            return op.states(src, "CR4"), op.states(dst, "flags")
        return sources, dest | {"flags"}
    if n in {"MOV", "MOVSX", "MOVSXD", "MOVZX", "MOVBE", "PDEP", "PEXT", "RORX", "SARX", "SHLX", "SHRX", "IN"}:
        return sources, dest
    if n == "LEA":
        return set(), dest
    if n in {"LDS", "LES", "LSS", "LFS", "LGS"}:
        return sources, dest | {n[1:]}
    if n == "XLATB":
        return op.states("BX", "AX", "MEM"), op.states("AX")
    if n in {"CBW", "CWDE", "CDQE"}:
        return op.states("AX"), op.states("AX")
    if n in {"CWD", "CDQ", "CQO"}:
        return op.states("AX"), op.states("DX")
    if n == "IMUL" and len(a) > 1:
        return inputs if len(a) == 2 else sources, dest | {"flags"}
    if n == "MULX":
        return op.states("DX", a[2]), op.states(*a[:2])
    if n in {"IDIV", "DIV", "IMUL", "MUL"}:
        # SDM group 3. F6 uses AH:AL, F7 uses the DX:AX pair at the
        # selected width. ModR/M can be followed by a SIB and displacement.
        opcode = data[modrm_offset(data, op.bits) - 1]
        assert opcode in (0xf6, 0xf7)
        pair = op.states("AX")
        if opcode == 0xf7:
            pair.add(op.reg("DX"))
        # Division leaves the arithmetic flags undefined. Multiplication
        # defines CF and OF and leaves the other arithmetic flags undefined.
        implicit = pair if n in {"IDIV", "DIV"} else op.states("AX")
        return inputs | implicit, pair | {"flags"}
    if n.startswith("CMOV") and n[4:] in CONDITIONS:
        # A false condition in long mode still zero-extends the previous
        # low dword of a 32-bit destination (SDM vol. 2A CMOVcc Operation).
        if op.wide and a[0].startswith("E"):
            sources |= dest
        return sources | {"flags"}, dest
    if n.startswith("SET") and n[3:] in CONDITIONS:
        return {"flags"}, dest
    if n == "LAHF":
        return {"flags"}, op.states("AX")
    if n == "SAHF":
        return op.states("AX"), {"flags"}
    if n == "CMC":
        return {"flags"}, {"flags"}
    if n in {"STC", "STD", "STI", "STAC", "CLC", "CLD", "CLI", "CLAC", "XTEST"}:
        return set(), {"flags"}

    # Vol. 2A BND*, BOUND. Both halves of BNDi alias the whole register.
    if n in {"BNDCL", "BNDCU", "BNDCN"}:
        return set(tracked(op.bits)), set(tracked(op.bits))
    if n in {"BNDLDX", "BNDSTX"}:
        return sources | {"ram", "CS", "BNDCFGU", "BNDCFGS"}, dest | {"BNDSTATUS"}
    if n == "BNDMOV":
        return sources, dest
    if n == "BNDMK":
        return set(), dest
    if n == "BOUND":
        return inputs, set()
    if n in {"PREFETCHT0", "PREFETCHT1", "PREFETCHT2", "PREFETCHNTA", "PREFETCHW", "PREFETCHWT1"}:
        # The hint may be ignored and performs no architectural load.
        return set(), set()
    if n in {"SGDT", "SIDT", "SLDT", "STR"}:
        return {n[1:] + "R" if n != "STR" else "TR"}, dest
    if n in {"LMSW", "CLTS"}:
        return inputs | {"CR0"}, {"CR0"}
    if n == "SMSW":
        return {"CR0"}, dest
    if n == "EMMS":
        # Vol. 3A Table 14-2 and §14.5.1. Check pending #MF, reset
        # TOP, and empty every tag without overwriting the data.
        return {"FPUControlWord", "FPUStatusWord"}, {"FPUTagWord", "FPUStatusWord"}
    if n == "LDMXCSR":
        return inputs, {"MXCSR"}
    if n in {"STMXCSR", "VSTMXCSR"}:
        return {"MXCSR"}, dest
    if n in {"RDFSBASE", "RDGSBASE"}:
        return {n[2:4] + "_OFFSET"}, dest
    if n == "XSETBV":
        return op.states("AX", "CX", "DX"), {"XCR0"}
    if n in {"RDMSR", "RDPMC", "RDTSC", "RDPKRU", "XGETBV"}:
        source = op.states("CX") if n != "RDTSC" else set()
        if n == "XGETBV":
            source.add("XCR0")
        return source, op.states("AX", "DX")
    if n in {"RDRAND", "RDSEED"}:
        return set(), dest | {"flags"}
    if n == "RDPID":
        return set(), dest
    return vector(op)


def effects(op: Operands, data: bytes) -> tuple[set[str], set[str]]:
    reads, writes = _operation(op, data)
    if op.name != "NOP":
        reads |= op.address
    # SDM Flags Affected for the single and double shifts and rotates.
    # The IR conservatively groups counts by opcode. CL and imm8 forms
    # include zero after masking, so the group admits an unchanged flags
    # result even when this example uses imm8=3. D0/D1 always count one.
    if (op.name in {"SHLD", "SHRD"}
            or op.name in {"ROL", "ROR", "SAL", "SAR", "SHL", "SHR"} and op.args[-1] != "1"):
        reads.add("flags")
    assert (reads | writes) <= tracked(op.bits), (op, (reads | writes) - tracked(op.bits))
    return reads, writes
