"""ARMv7-M Thumb forms and expected effects in the project's state model.

Instruction families follow Arm DDI 0337H table 3-1 and DDI 0403E chapter A7.
GNU as supplies the bytes. The expected sets below come from the instruction
semantics, with xPSR, system control, and memory each treated as one state.
"""

from dataclasses import dataclass

from ir import InstructionType


@dataclass(frozen=True)
class Case:
    asm: str
    reads: str = ""
    writes: str = ""
    kind: InstructionType = InstructionType.ARITHMETIC
    target: int | None = None  # Relative to the first byte of the instruction.
    flags: bool = False


def _alu():
    # Narrow three-register and three-operand immediate encodings.
    for mnemonic in ("adds", "subs"):
        for dest in range(8):
            for left in range(8):
                for right in range(8):
                    yield Case(f"{mnemonic}.n r{dest},r{left},r{right}", f"r{left} r{right}", f"r{dest}", flags=True)
                for value in (0, 7):
                    yield Case(f"{mnemonic}.n r{dest},r{left},#{value}", f"r{left}", f"r{dest}", flags=True)
            for value in (8, 127, 255):
                yield Case(f"{mnemonic}.n r{dest},#{value}", f"r{dest}", f"r{dest}", flags=True)

    narrow = "ands eors lsls lsrs asrs adcs sbcs rors orrs muls bics".split()
    for mnemonic in narrow:
        for dest in range(8):
            for source in range(8):
                yield Case(f"{mnemonic}.n r{dest},r{source}", f"r{dest} r{source}", f"r{dest}", flags=True)
    for mnemonic in ("cmn", "cmp", "tst"):
        for left in range(8):
            for right in range(8):
                yield Case(f"{mnemonic}.n r{left},r{right}", f"r{left} r{right}", flags=True)
    for dest in range(8):
        for value in (0, 1, 127, 128, 255):
            yield Case(f"movs.n r{dest},#{value}", "", f"r{dest}", flags=True)
            yield Case(f"cmp.n r{dest},#{value}", f"r{dest}", flags=True)
        for source in range(8):
            yield Case(f"movs.n r{dest},r{source}", f"r{source}", f"r{dest}", flags=True)
            yield Case(f"mvns.n r{dest},r{source}", f"r{source}", f"r{dest}", flags=True)
            yield Case(f"rsbs.n r{dest},r{source},#0", f"r{source}", f"r{dest}", flags=True)

    for mnemonic in ("add", "sub", "adc", "sbc", "rsb", "and", "bic", "eor", "orr", "orn"):
        carry = " xpsr" if mnemonic in ("adc", "sbc") else ""
        for update in (False, True):
            opcode = mnemonic + ("s" if update else "") + ".w"
            for operand in ("r10", "r10,lsl #31", "r10,lsr #32", "r10,asr #32", "r10,ror #31", "r10,rrx"):
                flags = carry or (" xpsr" if operand.endswith("rrx") else "")
                yield Case(f"{opcode} r12,r8,{operand}", "r8 r10" + flags, "r12", flags=update)
            for value in (0, 255, 0xFE00, 0x80000000, 0x00FF00FF, 0xFF00FF00, 0xFFFFFFFF):
                yield Case(f"{opcode} r11,r9,#{value:#x}", "r9" + carry, "r11", flags=update)
    for mnemonic in ("cmp", "cmn", "tst", "teq"):
        for operand in ("r10", "r10,lsr #32", "r10,rrx", "#0x80000000"):
            reads = "r8" if operand.startswith("#") else "r8 r10"
            yield Case(f"{mnemonic}.w r8,{operand}", reads, flags=True)
    for mnemonic in ("mov", "mvn", "movs", "mvns"):
        for operand in ("r10", "r10,lsr #32", "r10,rrx", "#0xFF00FF00"):
            reads = "" if operand.startswith("#") else "r10"
            if operand.endswith("rrx"):
                reads += " xpsr"
            yield Case(f"{mnemonic}.w r8,{operand}", reads, "r8", flags=mnemonic.endswith("s"))

    for mnemonic, right in (("lsl", 31), ("lsr", 32), ("asr", 32), ("ror", 31)):
        for value in (1, 16, right):
            if mnemonic != "ror":
                for dest in range(8):
                    for source in (0, 7):
                        yield Case(f"{mnemonic}s.n r{dest},r{source},#{value}", f"r{source}", f"r{dest}", flags=True)
            yield Case(f"{mnemonic}.w r8,r9,#{value}", "r9", "r8")
            yield Case(f"{mnemonic}s.w r8,r9,#{value}", "r9", "r8", flags=True)
        yield Case(f"{mnemonic}.w r8,r9,r10", "r9 r10", "r8")
        yield Case(f"{mnemonic}s.w r8,r9,r10", "r9 r10", "r8", flags=True)

    for dest in ("r0", "r7", "r8", "r9", "r10", "r11", "r12", "lr"):
        for value in (0, 1, 0x8000, 0xFFFF):
            yield Case(f"movw {dest},#{value}", "", dest)
            yield Case(f"movt {dest},#{value}", dest, dest)
    for mnemonic in ("addw", "subw"):
        for source in ("r8", "sp"):
            for value in (0, 2048, 4095):
                yield Case(f"{mnemonic} r12,{source},#{value}", source, "r12")

    yield from (
        Case("add.n r8,r9", "r8 r9", "r8"), Case("add.n sp,r7", "sp r7", "sp"),
        Case("add.n r7,sp", "r7 sp", "r7"), Case("add.n r2,sp,#1020", "sp", "r2"),
        Case("add.n sp,sp,#508", "sp", "sp"), Case("sub.n sp,sp,#508", "sp", "sp"),
        Case("add.w sp,sp,r10,lsl #3", "sp r10", "sp"), Case("sub.w sp,sp,r10", "sp r10", "sp"),
        Case("cmp.n r12,lr", "r12 lr", flags=True), Case("mov.n r9,sp", "sp", "r9"),
        Case("mov.n r9,pc", "pc", "r9", InstructionType.PC_RELATIVE),
        Case("rrx r8,r9", "r9 xpsr", "r8"), Case("rrxs r8,r9", "r9", "r8", flags=True),
        Case("mul.w r8,r9,r10", "r9 r10", "r8"),
        Case("mla r8,r9,r10,r11", "r9 r10 r11", "r8"),
        Case("mls r8,r9,r10,r11", "r9 r10 r11", "r8"),
    )
    for mnemonic in ("sdiv", "udiv"):
        yield Case(f"{mnemonic} r8,r9,r10", "r9 r10", "r8")
    for mnemonic in ("smull", "umull", "smlal", "umlal"):
        reads = "r9 r10" if mnemonic.endswith("mull") else "r8 r11 r9 r10"
        yield Case(f"{mnemonic} r8,r11,r9,r10", reads, "r8 r11")


def _bits():
    for mnemonic in ("rev", "rev16", "revsh", "sxtb", "sxth", "uxtb", "uxth"):
        for dest in (0, 7):
            for source in range(8):
                yield Case(f"{mnemonic}.n r{dest},r{source}", f"r{source}", f"r{dest}")
        yield Case(f"{mnemonic}.w r8,r9", "r9", "r8")
    for mnemonic in ("sxtb", "sxth", "uxtb", "uxth"):
        for rotation in (8, 16, 24):
            yield Case(f"{mnemonic}.w r8,r9,ror #{rotation}", "r9", "r8")
    for mnemonic in ("clz", "rbit"):
        yield Case(f"{mnemonic} r8,r9", "r9", "r8")
    for mnemonic in ("ssat", "usat"):
        for value in (1, 16, 31):
            for shift in ("", ",lsl #31", ",asr #31"):
                yield Case(f"{mnemonic} r8,#{value},r9{shift}", "r9", "r8", flags=True)
    for lsb, width in ((0, 1), (0, 32), (8, 16), (31, 1)):
        for mnemonic in ("ubfx", "sbfx", "bfi"):
            reads = "r8 r9" if mnemonic == "bfi" else "r9"
            yield Case(f"{mnemonic} r8,r9,#{lsb},#{width}", reads, "r8")
        yield Case(f"bfc r8,#{lsb},#{width}", "r8", "r8")


def _memory():
    scales = {
        "ldr": 4, "ldrh": 2, "ldrb": 1, "ldrsb": 0, "ldrsh": 0,
        "str": 4, "strh": 2, "strb": 1,
    }
    for mnemonic, scale in scales.items():
        load = mnemonic.startswith("ld")
        for data in range(8):
            for base in range(8):
                operands = "r0", "r7"
                if scale:
                    operands += tuple(f"#{value * scale}" for value in (0, 1, 31))
                for offset in operands:
                    reads = f"r{base}" + (f" {offset}" if offset.startswith("r") else "")
                    reads += " mem" if load else f" r{data}"
                    yield Case(f"{mnemonic}.n r{data},[r{base},{offset}]", reads, f"r{data}" if load else "mem")
        for base in ("r9", "sp"):
            for address, index, writeback in (
                (f"[{base},#4095]", "", False),
                (f"[{base},#-255]", "", False),
                (f"[{base},#255]!", "", True),
                (f"[{base},#-255]!", "", True),
                (f"[{base}],#255", "", True),
                (f"[{base}],#-255", "", True),
                (f"[{base},r10,lsl #3]", " r10", False),
            ):
                reads = base + index + (" mem" if load else " r8")
                writes = ("r8" if load else "mem") + (" " + base if writeback else "")
                yield Case(f"{mnemonic}.w r8,{address}", reads, writes)
        yield Case(f"{mnemonic}t r8,[r9,#255]", "r9 mem" if load else "r9 r8", "r8" if load else "mem")

    pc = InstructionType.PC_RELATIVE
    for mnemonic in ("ldr", "ldrh", "ldrb", "ldrsh", "ldrsb"):
        for imm in (-4095, -4, 0, 4, 4095):
            yield Case(f"{mnemonic}.w r8,[pc,#{imm}]", "pc mem", "r8", pc)
    for mnemonic in ("pld", "pli"):
        yield Case(f"{mnemonic} [r9,#4095]", "r9")
        yield Case(f"{mnemonic} [r9,#-255]", "r9")
        yield Case(f"{mnemonic} [r9,r10,lsl #3]", "r9 r10")
        yield Case(f"{mnemonic} [pc,#-4095]", "pc", kind=pc)
        yield Case(f"{mnemonic} [pc,#4095]", "pc", kind=pc)
    yield from (
        Case("ldr.n r7,[pc,#1020]", "pc mem", "r7", pc),
        Case("ldr.n r7,[sp,#1020]", "sp mem", "r7"),
        Case("str.n r7,[sp,#1020]", "sp r7", "mem"),
        Case("ldrd r8,r10,[pc,#-1020]", "pc mem", "r8 r10", pc),
        Case("adr.n r7,.+64", "pc", "r7", pc),
        Case("adr.w r8,.+259", "pc", "r8", pc),
        Case("adr.w r8,.-256", "pc", "r8", pc),
    )

    for mnemonic in ("ldrd", "strd"):
        load = mnemonic == "ldrd"
        for address, writeback in (("[r9,#1020]", False), ("[r9,#-1020]!", True), ("[r9],#1020", True)):
            reads = "r9 mem" if load else "r9 r8 r10"
            writes = ("r8 r10" if load else "mem") + (" r9" if writeback else "")
            yield Case(f"{mnemonic} r8,r10,{address}", reads, writes)
    for suffix, address in (("", "[r9,#1020]"), ("b", "[r9]"), ("h", "[r9]")):
        yield Case(f"ldrex{suffix} r8,{address}", "r9 mem", "r8 reservation")
        yield Case(f"strex{suffix} r12,r8,{address}", "r9 r8 reservation", "r12 mem reservation")
    yield Case("clrex", "", "reservation")

    yield from (
        Case("ldmia.n r2!,{r0,r1,r3}", "r2 mem", "r0 r1 r2 r3"),
        Case("ldmia.n r2,{r0,r2,r3}", "r2 mem", "r0 r2 r3"),
        Case("stmia.n r2!,{r0,r1,r3}", "r0 r1 r2 r3", "r2 mem"),
        Case("stmia.n r0!,{r0,r1,r3}", "r0 r1 r3", "r0 mem"),
        Case("push.n {r0,r7,lr}", "r0 r7 lr sp", "sp mem"),
        Case("pop.n {r0,r7}", "sp mem", "sp r0 r7"),
        Case("push.w {r8,lr}", "r8 lr sp", "sp mem"),
        Case("pop.w {r8,lr}", "sp mem", "sp r8 lr"),
        Case("push.w {r8}", "r8 sp", "sp mem"),
        Case("pop.w {r8}", "sp mem", "sp r8"),
    )
    for mnemonic in ("ldmia", "ldmdb", "stmia", "stmdb"):
        load = mnemonic.startswith("ld")
        for writeback in (False, True):
            mark = "!" if writeback else ""
            reads = "r9 mem" if load else "r9 r8 r12 lr"
            writes = ("r8 r12 lr" if load else "mem") + (" r9" if writeback else "")
            yield Case(f"{mnemonic}.w r9{mark},{{r8,r12,lr}}", reads, writes)


def _control():
    branch, call = InstructionType.BRANCH, InstructionType.CALL
    indirect_call, ret = InstructionType.CALL_INDIRECT, InstructionType.RET
    for width in ("n", "w"):
        for condition in "eq ne cs cc mi pl vs vc hi ls ge lt gt le".split():
            yield Case(f"b{condition}.{width} .+64", "pc xpsr", "pc", branch, 64)
        yield Case(f"b.{width} .+64", "pc", "pc", branch, 64)
        yield Case(f"b.{width} .+{2 if width == 'n' else 4}", "pc", "pc", branch, 2 if width == "n" else 4)
    for value in (0, 7):
        for mnemonic in ("cbz", "cbnz"):
            yield Case(f"{mnemonic} r{value},.+4", f"r{value} pc", "pc", branch, 4)
    call_reads = "r0 r1 r2 r3 sp pc mem"
    call_writes = "r0 r1 r2 r3 r12 lr pc xpsr mem reservation"
    yield from (
        Case("bl .+64", call_reads, call_writes, call, 64),
        Case("bl .+4", call_reads, call_writes, call, 4),
        Case("blx r10", call_reads + " r10", call_writes, indirect_call),
        Case("bx r12", "r12", "pc", branch), Case("bx lr", "lr", "pc", ret),
        Case("mov.n pc,lr", "lr", "pc", ret), Case("mov.n pc,r8", "r8", "pc", branch),
        Case("add.n pc,r8", "pc r8", "pc", branch),
        Case("pop.n {r7,pc}", "sp mem", "r7 sp pc", ret),
        Case("pop.w {r8,pc}", "sp mem", "r8 sp pc", ret),
        Case("pop.w {pc}", "sp mem", "sp pc", ret),
        Case("ldr.w pc,[r10,#4]", "r10 mem", "pc", branch),
        Case("ldr.w pc,[pc,#4]", "pc mem", "pc", branch),
        Case("ldmia.w r9!,{r10,pc}", "r9 mem", "r9 r10 pc", branch),
        Case("tbb [pc,r5]", "pc r5 mem", "pc", branch),
        Case("tbh [r9,r5,lsl #1]", "pc r9 r5 mem", "pc", branch),
        Case("nop.n", kind=InstructionType.NOP), Case("nop.w", kind=InstructionType.NOP),
        Case("yield.n"), Case("yield.w"),
        Case("wfe.n", "system", "system"), Case("wfe.w", "system", "system"),
        Case("wfi.n", "system", "system"), Case("wfi.w", "system", "system"),
        Case("sev.n", "system", "system"), Case("sev.w", "system", "system"),
        Case("dmb sy", "mem system", "mem system"), Case("dsb sy", "mem system", "mem system"),
        Case("isb sy", "system", "system"),
    )
    all_state = " ".join(f"r{i}" for i in range(13)) + " sp lr pc xpsr mem reservation system"
    for asm in ("svc #3", "bkpt #255", "udf.n #255", "udf.w #65535"):
        yield Case(asm, all_state, all_state, indirect_call)
    for cps in ("cpsie", "cpsid"):
        for mask in ("i", "f", "if"):
            yield Case(f"{cps} {mask}", "system", "system")
    for sysreg in ("apsr", "iapsr", "eapsr", "xpsr", "ipsr", "epsr", "iepsr"):
        yield Case(f"mrs r8,{sysreg}", "xpsr", "r8")
    for sysreg in ("msp", "psp", "primask", "basepri", "basepri_max", "faultmask", "control"):
        stack = " sp" if sysreg in ("msp", "psp", "control") else ""
        yield Case(f"mrs r8,{sysreg}", "system" + (" sp" if sysreg in ("msp", "psp") else ""), "r8")
        yield Case(f"msr {sysreg},r8", "system r8" + stack, "system" + stack)
    yield Case("msr apsr_nzcvq,r8", "r8 xpsr", "xpsr")


GROUPS = {
    "alu": tuple(_alu()),
    "bits": tuple(_bits()),
    "memory": tuple(_memory()),
    "control": tuple(_control()),
}
