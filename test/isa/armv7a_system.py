"""Independent ARM DDI 0406C.c B9.2–B9.3 and A8.8 system instruction forms."""

from __future__ import annotations

from collections.abc import Iterator

from ir import InstructionType as Kind
from test.isa.arm_manual import Effects, effects
from test.isa.armv7a_manual import encoded
from test.isa.manual_cases import BASE, Expectation


# B9-1 and B9-2. R == 0 selects a banked GPR, R == 1 selects an SPSR.
BANKED = {
    **{i: f"r{i + 8}_usr" for i in range(5)}, 5: "sp_usr", 6: "lr_usr",
    **{i: f"r{i}_fiq" for i in range(8, 13)}, 13: "sp_fiq", 14: "lr_fiq",
    16: "lr_irq", 17: "sp_irq", 18: "lr_svc", 19: "sp_svc", 20: "lr_abt", 21: "sp_abt",
    22: "lr_und", 23: "sp_und", 28: "lr_mon", 29: "sp_mon", 30: "elr_hyp", 31: "sp_hyp",
}
SAVED = {14: "spsr_fiq", 16: "spsr_irq", 18: "spsr_svc", 20: "spsr_abt", 22: "spsr_und",
         28: "spsr_mon", 30: "spsr_hyp"}
SRS_MODES = {16, 17, 18, 19, 22, 23, 27, 31}
Form = tuple[str, str, Expectation]


def exception_return(reads: str, writes: str = "", *, conditional: bool = False) -> Effects:
    """B9.3.3, .5, .13, .19–20. Restoring CPSR also restores processor state."""
    return Effects(set(reads.split()) | {"system", "xpsr"}, set(writes.split()) | {"system", "xpsr", "pc"},
                   Kind.RET, "+" if conditional else "-")


def immediate_returns() -> Iterator[tuple[str, str, Expectation]]:
    """B9.3.20 A1 and A2.3.2. Pin the arithmetic results before BranchWritePC alignment."""
    for asm, raw, fixup, moved, results in (
        ("ands pc,pc,#40",   0xE21FF028, "ands pc,pc,#8",    0xE21FF008, (8,)),
        ("eors pc,pc,#17",   0xE23FF011, "eors pc,pc,#49",   0xE23FF031, (BASE + 25,)),
        ("subs pc,pc,#16",   0xE25FF010, "subs pc,pc,#48",   0xE25FF030, (BASE - 8,)),
        ("subs pc,pc,#2",    0xE25FF002, "subs pc,pc,#34",   0xE25FF022, (BASE + 6,)),
        ("subsne pc,pc,#4",  0x125FF004, "subsne pc,pc,#36", 0x125FF024, (BASE + 4,)),
        ("rsbs pc,pc,#20",   0xE27FF014, "rsbs pc,pc,#52",   0xE27FF034, (0xFFC0000C,)),
        ("adds pc,pc,#16",   0xE29FF010, "subs pc,pc,#16",   0xE25FF010, (BASE + 24,)),
        ("addsne pc,pc,#18", 0x129FF012, "subsne pc,pc,#14", 0x125FF00E, (BASE + 26,)),
        ("adds pc,pc,#19",   0xE29FF013, "subs pc,pc,#13",   0xE25FF00D, (BASE + 27,)),
        ("adcs pc,pc,#47",   0xE2BFF02F, "adcs pc,pc,#15",   0xE2BFF00F, (BASE + 55, BASE + 56)),
        ("adcscs pc,pc,#47", 0x22BFF02F, "adcscs pc,pc,#15", 0x22BFF00F, (BASE + 56,)),
        ("adcscc pc,pc,#47", 0x32BFF02F, "adcscc pc,pc,#15", 0x32BFF00F, (BASE + 55,)),
        ("adcshi pc,pc,#47", 0x82BFF02F, "adcshi pc,pc,#15", 0x82BFF00F, (BASE + 56,)),
        ("adcsls pc,pc,#47", 0x92BFF02F, "adcsls pc,pc,#15", 0x92BFF00F, (BASE + 55, BASE + 56)),
        ("sbcs pc,pc,#4",    0xE2DFF004, "sbcs pc,pc,#36",   0xE2DFF024, (BASE + 3, BASE + 4)),
        ("rscs pc,pc,#20",   0xE2FFF014, "rscs pc,pc,#52",   0xE2FFF034, (0xFFC0000B, 0xFFC0000C)),
        ("orrs pc,pc,#4",    0xE39FF004, "orrs pc,pc,#8",    0xE39FF008, (BASE + 12,)),
        ("bics pc,pc,#8",    0xE3DFF008, "bics pc,pc,#40",   0xE3DFF028, (BASE,)),
        ("ands pc,r2,#0",    0xE212F000, "",                 None,       (0,)),
        ("movs pc,#12",      0xE3B0F00C, "",                 None,       (12,)),
        ("mvns pc,#12",      0xE3F0F00C, "",                 None,       (0xFFFFFFF3,)),
    ):
        # The predicate reads the incoming CPSR. The target state instead comes from SPSR.
        sources = "pc" if ",pc," in asm else "r2" if ",r2," in asm else ""
        rule = exception_return(sources)
        targets = dict.fromkeys(str((value & -step) - BASE) for value in results for step in (4, 2))
        rule.targets = ",".join(targets) + (",+" if raw >> 28 < 14 else "")
        rule.fixup = fixup
        if asm.startswith("orrs"):
            rule.move = -4
        yield asm, fixup, rule.expectation(encoded("armv7a", raw), encoded("armv7a", moved) if moved else None)


def register_returns() -> Iterator[tuple[str, str, Expectation]]:
    """B9.3.20 A2. Enumerate raw results at BASE before restoring the instruction state."""
    pc = BASE + 8
    for asm, raw, reads, results, move, fixup, moved in (
        # Rn and Rm both read the same PC. A different shift or an immediate can restore the old result.
        ("ands pc,pc,pc", 0xE01FF00F, "pc", (pc,), 32, "bics pc,pc,#32", 0xE3DFF020),
        ("eors pc,pc,pc", 0xE03FF00F, "pc", (0,), 32, "", None),
        ("subs pc,pc,pc", 0xE05FF00F, "pc", (0,), 32, "", None),
        ("rsbs pc,pc,pc", 0xE07FF00F, "pc", (0,), 32, "", None),
        ("adds pc,pc,pc", 0xE09FF00F, "pc", (2 * pc,), 8, "adds pc,pc,#4194304", 0xE29FF501),
        ("adcsne pc,pc,pc", 0x10BFF00F, "pc", (2 * pc, 2 * pc + 1), 8, "adcsne pc,pc,#4194304", 0x12BFF501),
        ("sbcs pc,pc,pc", 0xE0DFF00F, "pc", (0xFFFFFFFF, 0), 32, "", None),
        ("rscs pc,pc,pc", 0xE0FFF00F, "pc", (0xFFFFFFFF, 0), 32, "", None),
        ("orrs pc,pc,pc", 0xE19FF00F, "pc", (pc,), -8, "orrs pc,pc,#8", 0xE39FF008),
        ("movs pc,pc", 0xE1B0F00F, "pc", (pc,), pc, "lsrs pc,pc,#1", 0xE1B0F0AF),
        ("bics pc,pc,pc", 0xE1DFF00F, "pc", (0,), 32, "", None),
        ("mvns pc,pc", 0xE1F0F00F, "pc", (0xFFBFFFF7,), pc, "mvns pc,pc,lsr #1", 0xE1F0F0AF),
        # Equal unshifted operands cancel for these six operations.
        ("eors pc,r1,r1", 0xE031F001, "r1", (0,), 32, "", None),
        ("subs pc,sp,sp", 0xE05DF00D, "sp", (0,), 32, "", None),
        ("rsbs pc,lr,lr", 0xE07EF00E, "lr", (0,), 32, "", None),
        ("sbcs pc,r1,r1", 0xE0D1F001, "r1", (0xFFFFFFFF, 0), 32, "", None),
        ("sbcscs pc,r1,r1", 0x20D1F001, "r1", (0,), 32, "", None),
        ("sbcscc pc,r1,r1", 0x30D1F001, "r1", (0xFFFFFFFF,), 32, "", None),
        ("rscshi pc,r1,r1", 0x80F1F001, "r1", (0,), 32, "", None),
        ("bics pc,r1,r1", 0xE1D1F001, "r1", (0,), 32, "", None),
        # A8.4.2. LSR #32 zeroes every bit. ASR #32 replicates the sign.
        ("lsrs pc,r1,#32", 0xE1B0F021, "r1", (0,), 32, "", None),
        ("mvns pc,r1,lsr #32", 0xE1F0F021, "r1", (0xFFFFFFFF,), 32, "", None),
        ("ands pc,r1,r2,lsr #32", 0xE011F022, "r1 r2", (0,), 32, "", None),
        ("ands pc,pc,r1,lsr #30", 0xE01FFF21, "pc r1", (0,), 32, "", None),
        ("ands pc,r1,pc,lsl #30", 0xE011FF0F, "pc r1", (0,), 32, "", None),
        ("lsls pc,pc,#30", 0xE1B0FF0F, "pc", (0,), 32, "", None),
        ("lsrs pc,pc,#8", 0xE1B0F42F, "pc", (0x4000,), 32, "", None),
        ("asrs pc,pc,#32", 0xE1B0F04F, "pc", (0,), 32, "", None),
        ("rors pc,pc,#4", 0xE1B0F26F, "pc", (0x80040000,), 32, "fixed", None),
        # RRX and AddWithCarry use the same incoming C, not independently chosen carries.
        ("rrxs pc,pc", 0xE1B0F06F, "pc", (0x200004, 0x80200004), 32, "fixed", None),
        ("rrxscs pc,pc", 0x21B0F06F, "pc", (0x80200004,), 32, "fixed", None),
        ("rrxscc pc,pc", 0x31B0F06F, "pc", (0x200004,), 32, "fixed", None),
        ("adcs pc,pc,pc,rrx", 0xE0BFF06F, "pc", (0x60000C, 0x8060000D), 32, "fixed", None),
        ("sbcs pc,pc,pc,rrx", 0xE0DFF06F, "pc", (0x200003, 0x80200004), 32, "fixed", None),
        ("rscs pc,pc,pc,rrx", 0xE0FFF06F, "pc", (0xFFDFFFFB, 0x7FDFFFFC), 32, "fixed", None),
        # Dynamic results can move when the PC bits changed by the move do not affect the result.
        ("rrxs pc,sp", 0xE1B0F06D, "sp", (), 32, "", None),
        ("adds pc,r1,pc,lsr #8", 0xE091F42F, "pc r1", (), 32, "", None),
        ("ands pc,pc,r1,lsl #8", 0xE01FF401, "pc r1", (), 32, "", None),
        ("eors pc,pc,r1,lsl #8", 0xE03FF401, "pc r1", (), 32, "fixed", None),
    ):
        rule = exception_return(reads)
        targets = dict.fromkeys(str((value & -step) - BASE) for value in results for step in (4, 2))
        rule.targets = ",".join(targets) or "-"
        if raw >> 28 < 14:
            rule.targets += ",+"
        rule.move = move
        if fixup == "fixed":
            rule.fixed = "No equivalent shift or modified immediate preserves the result for both carries."
        else:
            rule.fixup = fixup
        yield asm, rule.fixup, rule.expectation(encoded("armv7a", raw), encoded("armv7a", moved) if moved else None)


def exception_transfers(profile: str) -> Iterator[Form]:
    thumb = profile == "armv7a_thumb"
    modes = {"db": 0, "ia": 3} if thumb else {"da": 0, "ia": 1, "db": 2, "ib": 3}
    for name, pu in modes.items():
        for writeback in (0, 1):
            bits = pu << 23 | writeback << 21
            wb = "!" if writeback else ""
            for base, reg in ((13, "sp"), (3, "r3")):
                raw = encoded(profile, (0xE810C000 if thumb else 0xF8100A00) | bits | base << 16)
                rule = exception_return(f"mem {reg}", reg if writeback else "")
                yield "B9.3.13", f"rfe{name} {reg}{wb}", rule.expectation(raw, None)
            for mode in sorted(SRS_MODES):
                raw = encoded(profile, (0xE80DC000 if thumb else 0xF84D0500) | bits | mode)
                rule = Effects({"lr", "sp", "system", "xpsr"}, {"mem"})
                if writeback:
                    rule.writes.update(("sp", "system"))
                yield "B9.3.15" if thumb else "B9.3.16", f"srs{name} sp{wb},#{mode}", rule.expectation(raw, None)
    for condition, prefix in (("", 14), ("ne", 1)):
        if condition and thumb:
            continue
        raw = encoded(profile, 0xF3DE8F00 if thumb else prefix << 28 | 0x0160006E)
        rule = exception_return("lr", conditional=bool(condition))
        yield "B9.3.3", "eret" + condition, rule.expectation(raw, None)
    if thumb:
        for imm in (0, 1, 4, 255):
            raw = encoded(profile, 0xF3DE8F00 | imm)
            yield "B9.3.19", f"subs pc,lr,#{imm}", exception_return("lr").expectation(raw, None)
        return
    for asm, _, case in immediate_returns():
        yield "B9.3.20", asm, case
    for asm, _, case in register_returns():
        yield "B9.3.20", asm, case
    # B9.3.20 data processing with a dynamic result, excluding the four test/compare opcodes.
    for opcode, name in enumerate("and eor sub rsb add adc sbc rsc - - - - orr mov bic mvn".split()):
        if name == "-":
            continue
        unary = name in ("mov", "mvn")
        for immediate in (False, True):
            if unary and immediate:
                continue  # Covered in immediate_returns().
            operand = "#12" if immediate else "r1,lsl #3"
            sources = "" if unary else "lr"
            raw = encoded(profile, 0xE010F000 | opcode << 21 | (0 if unary else 14 << 16)
                          | (0x0200000C if immediate else 0x181))
            rule = exception_return(sources + ("" if immediate else " r1"))
            asm = f"{name}s pc," + ("" if unary else "lr,") + operand
            yield "B9.3.20", asm, rule.expectation(raw, None)
    for asm, word, reads in (
        ("movs pc,lr", 0xE1B0F00E, "lr"), ("movsne pc,lr", 0x11B0F00E, "lr"),
        ("lsrs pc,lr,#1", 0xE1B0F0AE, "lr"), ("asrs pc,lr,#1", 0xE1B0F0CE, "lr"),
        ("rors pc,lr,#1", 0xE1B0F0EE, "lr"), ("rrxs pc,lr", 0xE1B0F06E, "lr"),
        ("eors pc,pc,r1", 0xE03FF001, "pc r1"),
    ):
        rule = exception_return(reads, conditional=word >> 28 != 14)
        if "pc" in rule.reads:
            rule.fixed = "The result combines the original PC and a register with no adjustable displacement."
        yield "B9.3.20", asm, rule.expectation(encoded(profile, word), None)


def user_transfers() -> Iterator[Form]:
    """B9.3.5–6 and .17. The caret selects a return or a User bank transfer."""
    for pu, addressing in enumerate(("da", "ia", "db", "ib")):
        for cond, prefix in (("", 14), ("ne", 1)):
            word = prefix << 28 | 0x084D0003 | pu << 23
            for wb in (0, 1):
                raw = encoded("armv7a", word | 1 << 20 | wb << 21 | 1 << 15)
                rule = exception_return("mem sp", "r0 r1 sp" if wb else "r0 r1", conditional=bool(cond))
                asm = f"ldm{addressing}{cond} sp{'!' if wb else ''},{{r0,r1,pc}}^"
                yield "B9.3.5", asm, rule.expectation(raw, None)
            for load in (False, True):
                raw = encoded("armv7a", word | load << 20 | 1 << 14)
                if load:
                    rule = Effects({"mem", "system", "sp"}, {"r0", "r1", "lr", "system"})
                else:
                    rule = Effects({"r0", "r1", "lr", "sp", "system"}, {"mem"})
                if cond:
                    rule.reads.add("xpsr")
                asm = f"{'ldm' if load else 'stm'}{addressing}{cond} sp,{{r0,r1,lr}}^"
                yield "B9.3.6" if load else "B9.3.17", asm, rule.expectation(raw, None)


def banked_word(profile: str, read: bool, saved: bool, selector: int, core: int = 2) -> int:
    high, low = divmod(selector, 16)
    if profile == "armv7a_thumb":
        return (0xF3E08020 | core << 8 | low << 16 if read else 0xF3808020 | core << 16 | low << 8
                ) | saved << 20 | high << 4
    return (0xE1000200 | core << 12 if read else 0xE120F200 | core) | saved << 22 | low << 16 | high << 8


def status_transfers(profile: str) -> Iterator[Form]:
    thumb = profile == "armv7a_thumb"
    for saved, registers in ((False, BANKED), (True, SAVED)):
        for selector, name in registers.items():
            for read in (False, True):
                raw = encoded(profile, banked_word(profile, read, saved, selector))
                asm = f"mrs r2,{name}" if read else f"msr {name},r2"
                rule = Effects({"system"}, {"r2"}) if read else Effects({"system", "r2"}, {"system"})
                yield "B9.3.9" if read else "B9.3.10", asm, rule.expectation(raw, None)
        saved_bit = int(saved) << (20 if thumb else 22)
        name = "spsr" if saved else "cpsr"
        raw = encoded(profile, (0xF3EF8200 if thumb else 0xE10F2000) | saved_bit)
        rule = Effects({"xpsr", "system"}, {"r2"})
        yield "B9.3.8", f"mrs r2,{name}", rule.expectation(raw, None)
        for mask in range(1, 16):
            fields = "".join(c for n, c in enumerate("cxsf") if mask & (1 << n))
            for immediate in ((False,) if thumb else (False, True)):
                if thumb:
                    word = 0xF3828000 | mask << 8
                else:
                    word = (0xE320F001 if immediate else 0xE120F002) | mask << 16
                raw = encoded(profile, word | saved_bit)
                asm = f"msr {name}_{fields}," + ("#1" if immediate else "r2")
                rule = Effects({"xpsr"} if immediate else {"xpsr", "r2"}, {"xpsr"})
                if saved or mask & 3:
                    rule.reads.add("system")
                    rule.writes.add("system")
                if not saved and mask & 1:
                    rule.fixed = "Writing CPSR.M changes the active register bank."
                yield "B9.3.11" if immediate else "B9.3.12", asm, rule.expectation(raw, None)
    for selector, name in ((0, "fpsid"), (1, "fpscr"), (6, "mvfr1"), (7, "mvfr0"), (8, "fpexc")):
        for read in ((True,) if name.startswith("mvfr") else (True, False)):
            raw = encoded(profile, 0xEEE02A10 | selector << 16 | read << 20)
            asm = f"vmrs r2,{name}" if read else f"vmsr {name},r2"
            rule = Effects({"fpscr"}, {"fpscr"})
            (rule.writes if read else rule.reads).add("r2")
            if selector != 1:
                rule.reads.add("system")
                if not read and name == "fpexc":
                    rule.writes.add("system")
            yield "B9.3.21" if read else "B9.3.22", asm, rule.expectation(raw, None)


def special_forms(profile: str) -> Iterator[Form]:
    thumb = profile == "armv7a_thumb"
    for source, a32, t32 in (
        ("hvc #0", 0xE1400070, 0xF7E08000), ("hvc #0x1234", 0xE1412374, 0xF7E18234),
        ("hvc #65535", 0xE14FFF7F, 0xF7EF8FFF), ("smc #0", 0xE1600070, 0xF7F08000),
        ("smc #15", 0xE160007F, 0xF7FF8000), ("smcne #4", 0x11600074, 0),
    ):
        if thumb and not t32:
            continue
        raw = encoded(profile, t32 if thumb else a32)
        rule = effects("thumb" if thumb else "arm", "svc #1")
        yield "B9.3.4" if source.startswith("hvc") else "B9.3.14", source, rule.expectation(raw, None)
    for source, a32, t32 in (
        ("pldw [r2,#12]", 0xF592F00C, 0xF8B2F00C), ("pldw [r2,#-16]", 0xF512F010, 0xF832FC10),
        ("pldw [r2,r3,lsl #2]", 0xF792F103, 0xF832F023),
    ):
        raw = encoded(profile, t32 if thumb else a32)
        rule = Effects({"r2", "r3"} if "r3" in source else {"r2"}, set())
        yield "A8.8.128" if "r3" in source else "A8.8.126", source, rule.expectation(raw, None)
    raw = encoded(profile, 0xF3C48F00 if thumb else 0xE12FFF24)
    rule = Effects({"r4", "system", "xpsr"}, {"pc", "system", "xpsr"}, Kind.BRANCH, "?")
    yield "A8.8.28", "bxj r4", rule.expectation(raw, None)


def system_forms(profile: str) -> Iterator[Form]:
    yield from exception_transfers(profile)
    yield from status_transfers(profile)
    if profile == "armv7a":
        yield from user_transfers()
    yield from special_forms(profile)
