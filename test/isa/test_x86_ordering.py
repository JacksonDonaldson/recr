"""Ordering and movement are distinct properties in the Intel SDM and ir.md."""

from __future__ import annotations

from dataclasses import replace

import pytest

from ir import InstructionType, StateSpace, StateSpaceKind
from isa import create_isa
from test.isa.intel_encodings import TARGETS
from test.isa.intel_manual import expectation
from test.isa.manual_cases import BASE, MOVE, Expectation, Image, check_encoding, check_prefixes


# Intel SDM vol. 3A §§10.2.5, 10.3 and vol. 2, corresponding Opcode tables.
# These encodings use no PC-relative operands. Serializing instructions may
# have unrelated or even empty register effects.
ORDERED = {
    "lfence": "0faee8", "mfence": "0faef0", "sfence": "0faef8",
    "lock-add": "f00107", "xacquire-lock-add": "f2f00107",
    "xchg-byte": "8607", "xchg-dword": "8707",
    "in": "e401", "out": "e601", "in-dx": "ed", "out-dx": "ef",
    "in-eax": "e501", "out-eax": "e701", "in-al-dx": "ec", "out-al-dx": "ee",
    "ins": "6c", "outs": "6f", "rep-ins": "f36d", "rep-outs": "f36e",
    "invd": "0f08", "invept": "660f388007", "invlpg": "0f013f", "invvpid": "660f388107",
    "lgdt": "0f0117", "lidt": "0f011f", "lldt": "0f00d0", "ltr": "0f00d8",
    "mov-cr2": "0f22d0", "mov-from-cr0": "0f20c0", "mov-dr0": "0f23c0",
    "wbinvd": "0f09", "cpuid": "0fa2", "iret": "cf", "serialize": "0f01e8",
    # Vol. 2. Keep cache, protection, translation, timing, and transaction
    # effects in order even where they fall short of full serialization.
    "clflush": "0fae3f", "clflushopt": "660fae3f", "clwb": "660fae37",
    "invpcid": "660f388207", "xsetbv": "0f01d1", "xgetbv": "0f01d0", "clts": "0f06", "lmsw": "0f01f0",
    "wrpkru": "0f01ef", "rdtsc": "0f31", "rdtscp": "0f01f9", "rdpmc": "0f33",
    "xend": "0f01d5",
    # CET operations can consume, expose or change shadow stack state.
    "incsspd": "f30faee8", "rstorssp": "f30f0128", "saveprevssp": "f30f01ea",
    "wrssd": "0f38f607", "wrussd": "660f38f507", "setssbsy": "f30f01e8", "clrssbsy": "f30fae37",
    # Vol. 1 §§8.1.8, 10.2.3. Keep x87 and SIMD control/status transfers
    # in place relative to arithmetic, even in a context with no FIP save.
    "ldmxcsr": "0fae17", "stmxcsr": "0fae1f", "vldmxcsr": "c5f8ae17", "vstmxcsr": "c5f8ae1f",
    "fldcw": "d92f", "fnstcw": "d93f", "fstcw": "9bd93f", "fnstsw": "dfe0", "fstsw": "9bdfe0",
    "fninit": "dbe3", "finit": "9bdbe3", "fnclex": "dbe2", "fclex": "9bdbe2", "wait": "9b",
    "fldenv": "d927", "frstor": "dd27", "fnstenv": "d937", "fstenv": "9bd937",
    "fnsave": "dd37", "fsave": "9bdd37",
}

# SDM vol. 3A ch. 5. A MOV to CR0, CR3 or CR4 can change address
# translation. WRMSR's ECX is unknown and can select IA32_EFER.NXE.
FIXED = {
    "mov-cr0": "0f22c0", "mov-cr3": "0f22da", "mov-cr4": "0f22e0",
    "prefix-mov-cr3": "660f22da", "wrmsr": "0f30", "rsm": "0faa",
}


@pytest.mark.parametrize("bits,opcode", [(32, "0f1efb"), (64, "0f1efa")])
@pytest.mark.parametrize("prefix", ["f3", "2ef3", "f32e", "66f3", "f367", "64f3", "f3f3"])
def test_intel_indirect_landing_pad(bits: int, opcode: str, prefix: str) -> None:
    """Intel SDM vol. 2A, ENDBR32/64. The indirect target must still start with this instruction."""
    isa = create_isa(TARGETS[bits])
    name = f"ENDBR{bits}"
    # Keep a decoded landing pad in place even with redundant prefixes.
    # These examples make no claim that all CPUs accept a repeated prefix.
    data = bytes.fromhex(prefix + opcode)
    case = Expectation(data, InstructionType.ARITHMETIC, "+", "fixed", "-", "-",
                       "CET indirect branch tracking requires the landing pad at the original target")
    check_encoding(isa, name, data, case)
    check_prefixes(isa, name, data)
    item = isa.disassemble(Image(data, BASE), BASE)
    assert isa.is_landing_pad(item)
    assert not isa.can_reorder_across(item) and not isa.is_outlinable(item)


@pytest.mark.parametrize("bits,opcode", [(32, "0f1efa"), (64, "0f1efb")])
@pytest.mark.parametrize("prefix", ["f3", "2ef3"])
def test_intel_inactive_landing_pad(bits: int, opcode: str, prefix: str) -> None:
    """SDM vol. 2A ENDBR32/64. The other mode has no branch-tracking effect."""
    isa = create_isa(TARGETS[bits])
    raw = bytes.fromhex(prefix + opcode)
    item = isa.disassemble(Image(raw, BASE), BASE)
    assert item.original_data == raw and not item.depends_on and not item.modifies
    assert not isa.is_landing_pad(item) and isa.can_reorder_across(item)
    assert isa.can_encode(item, BASE + MOVE) and isa.required_length(item, BASE + MOVE) == len(raw)
    moved = isa.relocate_instruction(item, BASE + MOVE)
    assert moved.address == BASE + MOVE and moved.original_data == raw


@pytest.mark.parametrize("bits,immediate", [(32, "f30f1efb"), (64, "f30f1efa")])
def test_landing_pad_bytes_in_mov(bits: int, immediate: str) -> None:
    """SDM vol. 2B, B8+rd. The four bytes are an immediate operand."""
    isa = create_isa(TARGETS[bits])
    raw = bytes.fromhex("b8" + immediate)
    expected = Expectation(raw, InstructionType.ARITHMETIC, "+", "=", "-", "EAX" if bits == 32 else "RAX")
    check_encoding(isa, "mov eax,imm32", raw, expected)
    assert isa.can_reorder_across(isa.disassemble(Image(raw, BASE), BASE))


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("operation", [*ORDERED, *FIXED])
def test_intel_ordering_barrier(bits: int, operation: str) -> None:
    isa = create_isa(TARGETS[bits])
    data = bytes.fromhex((ORDERED | FIXED)[operation])
    item = isa.disassemble(Image(data, BASE), BASE)
    assert item.original_data == data
    if operation in {"lfence", "mfence", "sfence", "invd", "wbinvd"}:
        assert not item.depends_on and not item.modifies
    for ins in (item, replace(item, depends_on=[], modifies=[])):
        assert not isa.can_reorder_across(ins)
        assert not isa.is_call_outlinable(ins)
        assert not isa.is_outlinable(ins)
        assert isa.can_encode(ins, BASE)
        assert isa.required_length(ins, BASE) == len(data)
        if operation in FIXED:
            assert not isa.can_encode(ins, BASE + MOVE)
            with pytest.raises(ValueError, match="cannot move"):
                isa.required_length(ins, BASE + MOVE)
            with pytest.raises(ValueError, match="cannot move"):
                isa.relocate_instruction(ins, BASE + MOVE)
        else:
            assert isa.can_encode(ins, BASE + MOVE)
            assert isa.required_length(ins, BASE + MOVE) == len(data)
            assert isa.relocate_instruction(ins, BASE + MOVE).original_data == data


@pytest.mark.parametrize("bits,raw", [
    (bits, raw) for bits in TARGETS for raw in (
        "0107", "86d8", "87d8", "f390", "b8f00faef0", "b8000f22da", "b800000f30", "0f21c0",
        "0f57c1", "f30f58c1",
    )
] + [(64, "440f22c0"), (64, "440f20c0"), (64, "d8c1")])
def test_nearby_instructions_can_still_move(bits: int, raw: str) -> None:
    """Vol. 2 XCHG, MOV CR* note 1 (CR8), PAUSE and SSE data operations."""
    isa = create_isa(TARGETS[bits])
    data = bytes.fromhex(raw)
    item = isa.disassemble(Image(data, BASE), BASE)
    assert item.original_data == data
    assert isa.can_reorder_across(item)
    assert isa.is_call_outlinable(item)
    assert isa.is_outlinable(item)
    assert isa.can_encode(item, BASE + MOVE)
    assert isa.relocate_instruction(item, BASE + MOVE).original_data == data


MXCSR_CASES = (
    ("f30f58c1", True, True),           # ADDSS
    ("f20fc2c103", True, True),         # CMPSD (floating-point comparison)
    ("a7", False, False),               # CMPSD (string)
    ("c5f8c2c103", True, True),         # VCMPPS
    ("62f16c48c2cb02", True, True),     # VCMPPS into a mask
    ("62f16c18c2cb02", True, False),    # VCMPPS {sae}
    ("62f36d481fcb02", False, False),   # VPCMPD
    ("c4e2e998cb", True, True),         # VFMADD132PD
    ("62f1744858c2", True, True),       # VADDPS
    ("62f1741858c2", True, False),      # VADDPS {rn-sae}
    ("62f174585807", True, True),       # VADDPS [EDI/RDI]{1to16}
    ("6762f174585807", True, True),
    ("0f57c1", False, False),           # XORPS
    ("0f53c1", False, False),           # RCPPS ignores DAZ and RC
    ("62f27d484cc1", True, False),      # VRCP14PS observes DAZ and FTZ
    ("62f2fd484ec1", True, False),      # VRSQRT14PD observes DAZ
    ("62f37d4866ca02", True, False),    # VFPCLASSPS observes DAZ
    ("62f27d18c8ca", False, False),     # VEXP2PS {sae} ignores DAZ and FTZ
    ("62f27d4813c1", True, True),       # VCVTPH2PS may signal Invalid
    ("62f27d1813c1", False, False),     # VCVTPH2PS {sae}
    ("f30fe6c1", False, False),         # CVTDQ2PD exact conversion
    ("660f2ac1", False, False),         # CVTPI2PD exact conversion
    ("f20f2ac1", False, False),         # CVTSI2SD, 32-bit integer input
    ("c5f32ac0", False, False),         # VCVTSI2SD, 32-bit integer input
    ("62f17c185bc1", False, False),     # VCVTDQ2PS {rn-sae}
    ("62f1fe18e6c1", False, False),     # VCVTQQ2PD {rn-sae}
    ("62f1fc185bc1", False, False),     # VCVTQQ2PS {rn-sae}
    ("62f176187bc1", False, False),     # VCVTUSI2SS {rn-sae}
    # SDM vol. 2C 326018-093, VADDPH, VFMADDCPH and VCVTNEPS2BF16.
    ("62f5744858c2", True, True),
    ("62f6764856c2", True, True),
    ("62f27e4872c1", False, False),
)


@pytest.mark.parametrize("bits,raw,read,write", [
    (bits, *case) for bits in TARGETS for case in MXCSR_CASES
] + [
    (64, "f2480f2ac0", True, True),      # CVTSI2SD can round a 64-bit integer
    (64, "c4e1f32ac0", True, True),      # VCVTSI2SD with VEX.W
    (64, "62f1f7182ac0", False, False),  # VCVTSI2SD {rn-sae}
])
def test_mxcsr_access(bits: int, raw: str, read: bool, write: bool) -> None:
    """SDM vol. 1 §10.2.3 and Table 15-4, vol. 2A §2.6, SIMD Exceptions."""
    isa = create_isa(TARGETS[bits])
    data = bytes.fromhex(raw)
    item = isa.disassemble(Image(data, BASE), BASE)
    assert item.original_data == data
    mxcsr = StateSpace(StateSpaceKind.REGISTER, "MXCSR", 4)
    assert [s for s in item.depends_on if s.name == "MXCSR"] == ([mxcsr] if read else [])
    assert [s for s in item.modifies if s.name == "MXCSR"] == ([mxcsr] if write else [])


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("raw,sources,destinations", [
    ("d9f8", "ST0 ST1", "ST0"),  # FPREM
    ("d9f5", "ST0 ST1", "ST0"),  # FPREM1
    ("d8c1", "ST0 ST1", "ST0"),  # FADD ST(0),ST(1)
    ("dcc3", "ST0 ST3", "ST3"),  # FADD ST(3),ST(0)
    ("d9fc", "ST0", "ST0"),      # FRNDINT
    ("d9fa", "ST0", "ST0"),      # FSQRT
    ("d9e4", "ST0", ""),         # FTST
    ("dbf1", "ST0 ST1", ""),     # FCOMI
    ("d9d0", "", ""),            # FNOP leaves C0..C3 undefined
])
def test_x87_status_and_rounding(bits: int, raw: str, sources: str, destinations: str) -> None:
    """SDM vol. 1 §§8.1.3–4 and vol. 2A FPU Flags Affected, including C1."""
    isa = create_isa(TARGETS[bits])
    data = bytes.fromhex(raw)
    item = isa.disassemble(Image(data, BASE), BASE)
    status = StateSpace(StateSpaceKind.REGISTER, "FPUStatusWord", 2)
    control = StateSpace(StateSpaceKind.REGISTER, "FPUControlWord", 2)
    assert item.original_data == data
    reads = set(sources.split()) | {status.name, control.name}
    writes = set(destinations.split()) | {
        "FPUInstructionPointer", status.name, "flags",
    }
    if raw != "d9d0":  # SDM vol. 2A FNOP updates FIP alone.
        writes |= {"FPUDataPointer", "FPULastInstructionOpcode"}
    if sources:
        reads.add("FPUTagWord")
    if destinations:
        writes.add("FPUTagWord")
    assert {s.name for s in item.depends_on} == reads
    assert {s.name for s in item.modifies} == writes
    # FLDCW [EBX/RBX] supplies RC, PC and exception masks. FNSTSW AX observes
    # the resulting condition codes, including the partial reduction bit.
    before = isa.disassemble(Image(bytes.fromhex("d92b"), BASE - 2), BASE - 2)
    after = isa.disassemble(Image(bytes.fromhex("dfe0"), BASE + 2), BASE + 2)
    assert control in before.modifies and control in item.depends_on
    assert status in item.depends_on and status in item.modifies and status in after.depends_on
    assert StateSpace(StateSpaceKind.FLAG, "flags", 1) in item.modifies


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("raw,assembly,action", [
    ("d903", "FLD dword [@]", "record"),
    ("dd13", "FST qword [@]", "record"),
    ("d803", "FADD dword [@]", "record"),
    ("d8c1", "FADD st0, st1", "record"),
    ("d9e8", "FLD1", "record"),
    ("d9d0", "FNOP", "fip"),
    ("d9f7", "FINCSTP", "fip"),
    ("d9f6", "FDECSTP", "fip"),
    ("ddc1", "FFREE st1", "fip"),
    ("d933", "FNSTENV [@]", "save"),
    ("9bd933", "FSTENV [@]", "save"),
    ("dd33", "FNSAVE [@]", "save-reset"),
    ("9bdd33", "FSAVE [@]", "save-reset"),
    ("d923", "FLDENV [@]", "restore"),
    ("dd23", "FRSTOR [@]", "restore"),
    ("dbe3", "FNINIT", "reset"),
    ("9bdbe3", "FINIT", "reset"),
    ("d92b", "FLDCW [@]", "keep"),
    ("dfe0", "FNSTSW ax", "keep"),
    ("9b", "WAIT", "keep"),
    ("0f77", "EMMS", "keep"),
    ("0f6f03", "MOVQ mm0, [@]", "keep"),
])
def test_x87_saved_pointers(bits: int, raw: str, assembly: str, action: str) -> None:
    """SDM vol. 1 §§8.1.8–10 and 8.3.11. Check the three saved fields independently."""
    data = bytes.fromhex(raw)
    case = expectation(bits, assembly, assembly, data)
    fields = {"FPUInstructionPointer", "FPUDataPointer", "FPULastInstructionOpcode"}
    reads = fields if action in {"save", "save-reset"} else set()
    writes = fields if action in {"record", "save-reset", "reset", "restore"} else set()
    if action == "fip":
        writes = {"FPUInstructionPointer"}
    assert fields.intersection(case.reads.split(",")) == reads
    assert fields.intersection(case.writes.split(",")) == writes
    # IA-32 preserves every self-FIP. The isolated Intel 64 case has no
    # later instruction that saves the environment.
    fixed = bits == 32 and action in {"record", "fip"}
    assert case.relocation == ("fixed" if fixed else "=")
    isa = create_isa(TARGETS[bits])
    check_encoding(isa, assembly, data, case)
    if data[0] != 0x9b:
        check_prefixes(isa, assembly, data)


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("raw,reads_old", [
    ("dbe3", set()),              # FNINIT fully resets the environment
    ("9bdbe3", {"FPUControlWord", "FPUStatusWord"}),  # FINIT first waits
    ("dbe2", {"FPUStatusWord"}),  # FNCLEX preserves TOP
    ("9bdbe2", {"FPUControlWord", "FPUStatusWord"}),
    ("dfe0", {"FPUStatusWord"}),  # FNSTSW AX
    ("9bdfe0", {"FPUControlWord", "FPUStatusWord"}),
    ("dd3b", {"FPUStatusWord"}),  # FNSTSW [EBX/RBX]
    ("9bdd3b", {"FPUControlWord", "FPUStatusWord"}),
    ("9b", {"FPUControlWord", "FPUStatusWord"}),  # WAIT
])
def test_x87_pending_exceptions(bits: int, raw: str, reads_old: set[str]) -> None:
    """SDM vol. 2 WAIT and FN forms. Waiting checks pending unmasked exceptions."""
    isa = create_isa(TARGETS[bits])
    data = bytes.fromhex(raw)
    item = isa.disassemble(Image(data, BASE), BASE)
    assert item.original_data == data
    assert {s.name for s in item.depends_on if s.name.startswith("FPU")} == reads_old
    assert {"FPUStatusWord", "flags"} <= {s.name for s in item.modifies}


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("raw,assembly,transition", [
    ("0f77", "EMMS", True),
    ("0f60c1", "PUNPCKLBW mm0, mm1", True),
    ("660f60c1", "PUNPCKLBW xmm0, xmm1", False),
    ("0f6fc1", "MOVQ mm0, mm1", True),
    ("f30f7ec1", "MOVQ xmm0, xmm1", False),
    ("0f6f3b", "MOVQ mm7, [@]", True),
    ("0f7f3b", "MOVQ [@], mm7", True),
    ("0f6ec1", "MOVD mm0, ecx", True),
    ("0f7ec1", "MOVD ecx, mm0", True),
    ("0ff7c1", "MASKMOVQ mm0, mm1", True),
    ("f20fd6c1", "MOVDQ2Q mm0, xmm1", True),
    ("f30fd6c1", "MOVQ2DQ xmm0, mm1", True),
    ("0f2ac1", "CVTPI2PS xmm0, mm1", True),
    ("0f2a03", "CVTPI2PS xmm0, [@]", False),
    ("660f2ac1", "CVTPI2PD xmm0, mm1", True),
    ("660f2a03", "CVTPI2PD xmm0, [@]", False),
    ("660f2d03", "CVTPD2PI mm0, [@]", True),
    ("c5f877", "VZEROUPPER", False),  # VEX.0F 77 does not mean EMMS
])
def test_mmx_transition(bits: int, raw: str, assembly: str, transition: bool) -> None:
    """SDM vol. 3A Table 14-2 and §14.5.1. TOP changes even for a store."""
    data = bytes.fromhex(raw)
    case = expectation(bits, assembly, assembly, data)
    assert {r for r in case.reads.split(",") if r.startswith("FPU")} == (
        {"FPUStatusWord", "FPUControlWord"} if transition else set()
    )
    assert {r for r in case.writes.split(",") if r.startswith("FPU")} == (
        {"FPUStatusWord", "FPUTagWord"} if transition else set()
    )
    assert case.relocation == "="
    isa = create_isa(TARGETS[bits])
    check_encoding(isa, assembly, data, case)
    check_prefixes(isa, assembly, data)


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("raw,assembly,tag_access", [
    ("d9e8", "FLD1", "rw"),        # Check for overflow, then push.
    ("d9e5", "FXAM", "r"),         # Distinguish empty from nonempty.
    ("d8d1", "FCOM st1", "r"),
    ("d8d9", "FCOMP st1", "rw"),   # Compare, then pop.
    ("ded9", "FCOMPP", "rw"),
    ("d913", "FST dword [@]", "r"),
    ("dd13", "FST qword [@]", "r"),
    ("ddd1", "FST st1", "rw"),
    ("d91b", "FSTP dword [@]", "rw"),
    ("ddc1", "FFREE st1", "rw"),
    ("d9f6", "FDECSTP", ""),
    ("d9f7", "FINCSTP", ""),
    ("dbe3", "FNINIT", "w"),
    ("dd23", "FRSTOR [@]", "w"),
    ("d923", "FLDENV [@]", "w"),
    ("d933", "FNSTENV [@]", "r"),
    ("9bd933", "FSTENV [@]", "r"),
    ("dd33", "FNSAVE [@]", "rw"),
    ("dfe0", "FNSTSW ax", ""),
])
def test_x87_tag_word(bits: int, raw: str, assembly: str, tag_access: str) -> None:
    """SDM vol. 1 §§8.1.7 and 8.5.1.1, vol. 2A FFREE and Operation for each form."""
    data = bytes.fromhex(raw)
    case = expectation(bits, assembly, assembly, data)
    assert ("FPUTagWord" in case.reads.split(",")) == ("r" in tag_access)
    assert ("FPUTagWord" in case.writes.split(",")) == ("w" in tag_access)
    stack_inputs = {r for r in case.reads.split(",") if r.startswith("ST")}
    if assembly.startswith(("FLDENV", "FSTENV", "FNSTENV", "FNSAVE")):
        assert stack_inputs == {f"ST{i}" for i in range(8)}
    if assembly.startswith(("FFREE", "FRSTOR")):
        assert not stack_inputs
    check_encoding(create_isa(TARGETS[bits]), assembly, data, case)
