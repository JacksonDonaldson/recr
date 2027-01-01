"""Manual flow targets for mixed-width device scans at known instruction starts."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence

from ir import Address, AddressKind, InstructionType as Kind
from isa.isa import DecodedFlow
from test.isa.intel_manual import kind as intel_kind, source_flows
from test.isa.intel_operands import operands
from test.isa.riscv_compressed import compressed_case


def intel_flow(pc: int, form: str, case: dict[str, str]) -> DecodedFlow:
    """Intel SDM vol. 2. The original fixture assembles each line at zero."""
    data = bytes.fromhex(case["old"])
    assembly = case["assembly"]
    op = operands(64, form, assembly, data)
    targets = source_flows(form, assembly, 0, len(data))
    return DecodedFlow(pc, len(data), intel_kind(op), tuple(
        Address.absolute(pc + t.value) if t.kind is AddressKind.ABSOLUTE else t for t in targets
    ))


def ia32_transfers(pc: int) -> Iterator[DecodedFlow]:
    """SDM vol. 2, 16-bit IP truncation for near JMP/Jcc, full EIP for XBEGIN."""
    absolute = Address.absolute
    yield DecodedFlow(pc, 5, Kind.CALL, (absolute(pc + 6), absolute(pc + 5)))
    pc += 16
    yield DecodedFlow(pc, 4, Kind.BRANCH, (absolute((pc + 5) & 0xffff),))
    pc += 16
    yield DecodedFlow(pc, 5, Kind.BRANCH, (absolute((pc + 8) & 0xffff), absolute(pc + 5)))
    pc += 16
    yield DecodedFlow(pc, 3, Kind.BRANCH, (absolute(pc), absolute(pc + 3)))  # LOOP with CX
    pc += 16
    yield DecodedFlow(pc, 5, Kind.BRANCH, (absolute(pc + 6), absolute(pc + 5)))
    pc += 16
    yield DecodedFlow(pc, 2, Kind.CALL, (Address.unknown_nonlocal(), absolute(pc + 2)))
    yield DecodedFlow(pc + 16, 1, Kind.RET, ())


def thumb_payload(pc: int) -> Iterator[DecodedFlow]:
    """DDI 0403E.e A7.7, the dot-relative operands in the branch-limit payload."""
    for kind, size, distance, resumes in (
        (Kind.BRANCH, 2, 130, True), (Kind.BRANCH, 2, 68, True),
        (Kind.BRANCH, 4, 1048578, True), (Kind.BRANCH, 4, -1048572, True),
        (Kind.BRANCH, 4, 16777218, False), (Kind.CALL, 4, -16777212, True),
        (Kind.CALL, 4, 4, True),
    ):
        targets = (Address.absolute(pc + distance),)
        if resumes:
            targets += (Address.absolute(pc + size),)
        yield DecodedFlow(pc, size, kind, targets)
        pc += size
    yield DecodedFlow(pc, 2, Kind.RET, ())  # BX LR
    yield DecodedFlow(pc + 2, 4, Kind.PC_RELATIVE, (Address.absolute(pc + 6),))  # ADR.W
    # MOVW SP is UNPREDICTABLE on this profile and has no accepted start.


def arm_branches(base: int) -> list[DecodedFlow | None]:
    """DDI 0406C.c A8.8.18 and A8.8.25, B, BL, BLX immediate and BX."""
    expected: list[DecodedFlow | None] = []
    for condition in range(16):
        for link in range(2):
            for offset in (0, 33554428, -33554432, -4):
                # In the unconditional encoding space, the link field
                # becomes H and BLX adds it as bit one of the destination.
                pc = base + len(expected)
                exchange = condition == 15
                kind = Kind.CALL if link or exchange else Kind.BRANCH
                target = (pc + 8 + offset + (2 * link if exchange else 0)) % (1 << 32)
                targets = (Address.absolute(target),)
                if condition != 14 or link:
                    targets += (Address.absolute(pc + 4),)
                expected.extend((DecodedFlow(pc, 4, kind, targets), None, None, None))
    pc = base + len(expected)
    # BXNE r0, BX lr, NOP, ADR, invalid BLX pc, unallocated word and
    # an incomplete final instruction.
    expected.extend([None] * 27)
    index = pc - base
    expected[index] = DecodedFlow(pc, 4, Kind.BRANCH, (Address.unknown_local(), Address.absolute(pc + 4)))
    expected[index + 4] = DecodedFlow(pc + 4, 4, Kind.RET, ())
    expected[index + 8] = DecodedFlow(pc + 8, 4, Kind.NOP, (Address.absolute(pc + 12),))
    expected[index + 12] = DecodedFlow(pc + 12, 4, Kind.PC_RELATIVE, (Address.absolute(pc + 16),))
    return expected


def riscv_parcels(bits: int, base: int) -> Iterator[tuple[int, DecodedFlow | None]]:
    """C 2.0 for all short parcels, then the known RV32I, RV64I and privileged suffix."""
    for word in range(1 << 16):
        if word & 3 == 3:
            continue  # The next unrelated value supplies part of a longer instruction.
        pc = base + word * 2
        case = compressed_case(bits, word)
        if case is None:
            yield pc, None
        else:
            _, expected = case
            yield pc, DecodedFlow(pc, 2, expected.kind, expected.flows(pc, origin=pc))
    pc = base + (1 << 17)
    absolute = Address.absolute
    yield pc, DecodedFlow(pc, 4, Kind.PC_RELATIVE, (absolute(pc + 4),))  # AUIPC
    yield pc + 4, DecodedFlow(pc + 4, 4, Kind.CALL, (absolute(pc + 8),))  # JAL t0,.+4
    yield pc + 8, DecodedFlow(pc + 8, 4, Kind.BRANCH, (absolute(pc + 24),))  # JAL t1,.+16
    yield pc + 12, DecodedFlow(pc + 12, 4, Kind.BRANCH, (absolute(pc - 20), absolute(pc + 16)))  # BNE
    yield pc + 16, DecodedFlow(pc + 16, 4, Kind.BRANCH, (absolute((1 << bits) - 4),))  # JALR x0,-3(x0)
    yield pc + 20, DecodedFlow(pc + 20, 4, Kind.RET, ())  # JALR x0,0(t0)
    yield pc + 24, DecodedFlow(pc + 24, 4, Kind.CALL_INDIRECT, (Address.unknown_nonlocal(), absolute(pc + 28)))
    yield pc + 28, DecodedFlow(pc + 28, 4, Kind.RET, ())  # MRET
    for offset in (32, 36, 40, 44, 48, 50, 52, 54):
        yield pc + offset, None  # Reserved operands, longer length or missing final parcel.


def riscv_overlaps(bits: int, arch: str, base: int) -> list[DecodedFlow | None]:
    """Zce, Zicfilp, Zba, Zicond and V interpretations, including overlapping parcels."""
    expected: list[DecodedFlow | None] = [None] * 32

    def sequential(offset: int, length: int, kind: Kind = Kind.ARITHMETIC) -> None:
        pc = base + offset
        expected[offset] = DecodedFlow(pc, length, kind, (Address.absolute(pc + length),))

    if arch == "im_zce_zicfilp_zba":
        sequential(0, 2)  # CM.PUSH
        expected[2] = DecodedFlow(base + 2, 2, Kind.RET, ())  # CM.POPRET
        expected[4] = DecodedFlow(base + 4, 2, Kind.BRANCH, (Address.unknown_local(),))  # CM.JT
        expected[6] = DecodedFlow(base + 6, 2, Kind.CALL_INDIRECT,
                                  (Address.unknown_nonlocal(), Address.absolute(base + 8)))  # CM.JALT
        sequential(8, 4)  # LPAD
        sequential(12, 4)  # SH1ADD
    else:
        sequential(8, 4, Kind.PC_RELATIVE)  # AUIPC x0
        if arch == "i":
            return expected  # IALIGN=32 excludes the JAL at +26.
        for offset in (0, 2, 4, 6):
            sequential(offset, 2)  # C.FSDSP
        if arch == "gcv_zicond":
            sequential(16, 4)  # CZERO.EQZ
            sequential(20, 4)  # VSETIVLI
    if bits == 32:
        expected[14] = DecodedFlow(base + 14, 2, Kind.CALL,
                                   (Address.absolute(base + 14 + 224), Address.absolute(base + 16)))  # C.JAL
    else:
        sequential(14, 2)  # C.ADDIW
    for offset in (18, 22, 28):
        sequential(offset, 2)  # C.ADDI, C.SW and C.ADDI4SPN
    sequential(24, 2, Kind.NOP)
    expected[26] = DecodedFlow(base + 26, 4, Kind.BRANCH, (Address.absolute(base + 30),))
    expected[30] = DecodedFlow(base + 30, 2, Kind.RET, ())
    return expected


def word_range(words: Iterable[DecodedFlow | None]) -> list[DecodedFlow | None]:
    """Include the three unaligned starts after each MIPS or PowerPC word."""
    return [entry for word in words for entry in (word, None, None, None)]


def transfer_references(flows: Iterable[DecodedFlow]) -> list[tuple[int, int]]:
    """IR references in these programs include both branch edges and the explicit call target."""
    references = []
    for flow in flows:
        if flow.type in (Kind.BRANCH, Kind.CALL):
            # BL .+4 and BAL .+8 name the continuation as their explicit target.
            targets = flow.flows_to if flow.type is Kind.BRANCH else flow.flows_to[:1]
            references.extend((flow.address, t.value) for t in targets if t.kind is AddressKind.ABSOLUTE)
    return references


def _sequential(pc: int, kind: Kind = Kind.ARITHMETIC, size: int = 4) -> DecodedFlow:
    return DecodedFlow(pc, size, kind, (Address.absolute(pc + size),))


def _straight_line(base: int, lines: Sequence[str]) -> Iterator[DecodedFlow]:
    # The two assembler inventories consist of single-word operations and NOP.
    for i, line in enumerate(lines):
        yield _sequential(base + i * 4, Kind.NOP if line.strip() == "nop" else Kind.ARITHMETIC)


def _indirect_call(pc: int, size: int = 4) -> DecodedFlow:
    return DecodedFlow(pc, size, Kind.CALL_INDIRECT, (Address.unknown_nonlocal(), Address.absolute(pc + size)))


def mips_words(base: int, lines: Sequence[str]) -> Iterator[DecodedFlow | None]:
    """MIPS32 rev. 2.62 and MIPS64 rev. 2.50, Vol II §3.2, including independent slot entries."""
    yield from _straight_line(base, lines)
    pc = base + 4 * len(lines)
    absolute = Address.absolute
    # BC1F and BC1TL (pp. 56, 62 / 50, 56). Even an annulled slot
    # belongs to the bundle, with both continuations at PC + 8.
    yield DecodedFlow(pc, 8, Kind.BRANCH, (absolute(pc + 16), absolute(pc + 8)))
    yield _sequential(pc + 4)  # ADD.D
    yield DecodedFlow(pc + 8, 8, Kind.BRANCH, (absolute(pc), absolute(pc + 16)))
    yield _sequential(pc + 12)  # MOV.S
    pc += 16
    # B, BNE (pp. 54, 84 / 48, 85). Signed word limits from the slot.
    yield DecodedFlow(pc, 8, Kind.BRANCH, (absolute(pc + 4 - 32768 * 4),))
    yield _sequential(pc + 4, Kind.NOP)
    yield DecodedFlow(pc + 8, 8, Kind.BRANCH, (absolute(pc + 12 + 32767 * 4), absolute(pc + 16)))
    yield _sequential(pc + 12)  # ADDIU
    # JAL, JR ra, JALR t9 (pp. 129–135 / 188–195), BAL (p. 55 / 49).
    region = (pc + 20) & ~0x0fffffff
    yield DecodedFlow(pc + 16, 8, Kind.CALL, (absolute(region + 0x100), absolute(pc + 24)))
    yield _sequential(pc + 20, Kind.NOP)
    yield DecodedFlow(pc + 24, 8, Kind.RET, ())
    yield _sequential(pc + 28, Kind.NOP)
    yield _indirect_call(pc + 32, 8)
    yield _sequential(pc + 36, Kind.NOP)
    yield DecodedFlow(pc + 40, 8, Kind.CALL, (absolute(pc + 48), absolute(pc + 48)))
    yield _sequential(pc + 44, Kind.NOP)
    yield None  # JR with J in its slot
    yield None  # J with JALX in its slot
    yield None  # JALX requires an ASE outside the profile (Tables A.2 / A-2).
    yield _indirect_call(pc + 60)  # SYSCALL, pp. 257 / 354
    yield None  # BLEZ requires rt=0 (pp. 77 / 76).
    yield _sequential(pc + 68, Kind.NOP)
    yield None  # J lacks a complete delay slot.


def powerpc_words(bits: int, base: int, lines: Sequence[str]) -> Iterator[DecodedFlow | None]:
    """Power ISA v3.1C, Books I–III, including independent entry at each suffix."""
    absolute = Address.absolute
    # Book I §§1.8, 2.4 and pp. 73–74, 132. PADDI uses R=1 and RA=0.
    yield _sequential(base, Kind.PC_RELATIVE, 8)
    yield _sequential(base + 4)  # ADDI
    yield _sequential(base + 8, Kind.NOP, 8)  # PNOP
    yield None  # The all-zero suffix is illegal on its own.
    yield _sequential(base + 16, Kind.PC_RELATIVE)  # ADDPCIS
    yield DecodedFlow(base + 20, 4, Kind.BRANCH, (Address.unknown_local(), absolute(base + 24)))  # BCTAR
    yield _indirect_call(base + 24)  # BCTARL
    # Book II p. 1037, Book III pp. 1084–87, 1099 and Book I p. 120.
    yield DecodedFlow(base + 28, 4, Kind.RET, ())  # RFEBB
    for offset in (32, 36, 40, 44):  # RFID, HRFID, URFID, RFSCV
        yield DecodedFlow(base + offset, 4, Kind.RET, ())
    yield _indirect_call(base + 48)  # SCV 0
    for offset in (52, 56):  # HASHCHK and HASHCHKP can trap.
        yield _indirect_call(base + offset)

    yield from _straight_line(base + 60, lines)
    pc = base + 60 + 4 * len(lines)
    # Book I §2.4. B and BC use CIA, with signed 26- and 16-bit byte
    # limits. AA=1 sign-extends the displacement as an absolute address.
    yield DecodedFlow(pc, 4, Kind.CALL, (absolute(pc + 4), absolute(pc + 4)))  # BL
    yield DecodedFlow(pc + 4, 4, Kind.BRANCH, (absolute((pc + 4 - 33554432) % (1 << bits)),))
    yield DecodedFlow(pc + 8, 4, Kind.BRANCH, (absolute(pc + 8 + 33554428),))
    yield DecodedFlow(pc + 12, 4, Kind.BRANCH, (absolute(pc + 12 - 32768), absolute(pc + 16)))
    yield DecodedFlow(pc + 16, 4, Kind.BRANCH, (absolute(pc + 16 + 32764), absolute(pc + 20)))
    yield DecodedFlow(pc + 20, 4, Kind.CALL, (absolute(256), absolute(pc + 24)))  # BLA
    yield DecodedFlow(pc + 24, 4, Kind.BRANCH, (absolute(256), absolute(pc + 28)))  # BCA
    yield DecodedFlow(pc + 28, 4, Kind.CALL, (absolute(pc + 24), absolute(pc + 32)))  # BCL
    for offset in (32, 36):  # BCLR and BCCTR, BO=12
        yield DecodedFlow(pc + offset, 4, Kind.BRANCH, (Address.unknown_local(), absolute(pc + offset + 4)))
    yield DecodedFlow(pc + 40, 4, Kind.RET, ())  # BLR
    for offset in (44, 48, 52, 56, 60):  # BLRL, BCTRL, SC, TW, TWI (Book I pp. 41, 45, 94)
        yield _indirect_call(pc + offset)
    for offset in (64, 68):  # TDI, TD (Book I p. 95)
        yield _indirect_call(pc + offset)
    minus_four = absolute((1 << bits) - 4)
    yield DecodedFlow(pc + 72, 4, Kind.BRANCH, (minus_four,))  # BA
    yield DecodedFlow(pc + 76, 4, Kind.BRANCH, (minus_four, absolute(pc + 80)))  # BCA
    yield None  # BCCTR cannot decrement CTR (BO[2]=0).
    yield None  # BCLR has reserved bits 16–18 set.
    yield None  # All zero.
    yield _sequential(pc + 92, Kind.NOP)  # Book I §1.8.3, reserved no-op.
    yield _sequential(pc + 96, Kind.NOP)  # Book II p. 1029, WAIT with WC=2 and PL=1.
    yield None  # Book I Figure 2.7 reserves BCCTR BH=1.
