"""Intel SDM examples for the local changes to Ghidra 12.2 x86 tables.

Use the original specification only as a second subject under test.
Each assertion checks a property of the named SDM operation. A stock
failure cannot make a different result in the packaged tables acceptable.
"""

from __future__ import annotations

import pytest

from isa import create_isa
from isa.sleigher import SlaSpec
from isa.sleigher.x86_sleigher import DEFAULT_SPEC_PATH
from test.isa.intel_encodings import TARGETS, pins
from test.isa.manual_cases import BASE, Expectation
from test.isa.test_x86_memory import gpr_address_overrides, movsxd_words


@pytest.fixture(scope="module", params=[
    "packaged",
    pytest.param("stock", marks=pytest.mark.xfail(
        strict=True, raises=AssertionError, reason="Ghidra 12.2 x86 operand omissions and selector errors",
    )),
])
def specs(request: pytest.FixtureRequest) -> dict[int, tuple[SlaSpec, int]]:
    result = {}
    for bits, arch in TARGETS.items():
        decoder = create_isa(arch)._sleigher
        spec = decoder.spec
        if request.param == "stock":
            spec = SlaSpec(DEFAULT_SPEC_PATH.with_name("x86.sla" if bits == 32 else "x86-64.sla"))
        result[bits] = spec, decoder.context
    return result


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("raw", [
    "fe38", "ff38",  # SDM Table A-6. No /7 selector in groups 4 or 5.
    "0f20c8", "0f22e8",  # MOV cannot select CR1 or CR5.
    # Vol. 2B MOVDQ2Q, MOVQ2DQ, PEXTRW 0F C5 and MASKMOVDQU require Mod=11B.
    "f20fd603", "f30fd603", "0fc50303", "660fc50303", "660ff703",
    "62f27d087a00",  # VPBROADCASTB, 7A requires a GPR source.
    "62f27d08920c9b",  # VGATHERDPS, EVEX k0 is reserved.
    "62f17c8858c1", "62f17c891103", "62f17dc97f03",  # EVEX.z with K0 or a memory destination.
    "62f17c89c2c100", "62f27e0929c1",  # A mask result cannot zero. VPMOVB2M has no writemask.
    "62f26d0963c1", "62f17d016fc1", "62f56e091103",  # Reserved EVEX.vvvv and V'.
    "62f27d1963c1", "62f57e191103",  # VPCOMPRESSB and VMOVSH have no EVEX.b modifier.
    "660f01d4", "f20fc733", "660fc73b", "f30fc73b",  # NP VMX and register-only RDPID.
    "660f78030100", "f20f7903",  # EXTRQ and INSERTQ require registers.
    "c5f077", "c5f477", "c5f010c1", "c5f128c1",  # Reserved VEX.vvvv.
    "62f26d58cfcb", "62f26d68cfcb",  # VGF2P8MULB, EVEX.b and L'L.
])
def test_reserved_selectors(specs, bits: int, raw: str) -> None:
    spec, context = specs[bits]
    assert spec.resolve(bytes.fromhex(raw), context) is None


@pytest.mark.parametrize("raw", ["f30f01ee", "62f26d40cfcb"])
def test_ia32_reserved_selectors(specs, raw: str) -> None:
    """CLUI and VGF2P8MULB with encoded V'=0 require long mode."""
    spec, context = specs[32]
    assert spec.resolve(bytes.fromhex(raw), context) is None


@pytest.mark.parametrize("bits", TARGETS)
def test_vmread_status(specs, bits: int) -> None:
    """SDM vol. 3C §§31.2–3. VMREAD writes CF, PF, AF, ZF, SF and OF."""
    spec, context = specs[bits]
    data = bytes.fromhex("0f78c1")
    resolved = spec.resolve(data, context)
    assert resolved is not None
    item = spec.make_instruction(data, BASE, resolved, context)
    assert "flags" in {s.name for s in item.modifies}


@pytest.mark.parametrize("bits,inputs", [(32, {"EAX", "ECX"}), (64, {"RAX", "RCX"})])
def test_vmfunc_inputs(specs, bits: int, inputs: set[str]) -> None:
    """SDM vol. 3C §26.5.6.3. EPTP switching uses a function number and a list index."""
    spec, context = specs[bits]
    data = bytes.fromhex("0f01d4")
    resolved = spec.resolve(data, context)
    assert resolved is not None
    item = spec.make_instruction(data, BASE, resolved, context)
    assert {s.name for s in item.depends_on if s.name != "ram"} == inputs
    assert not item.modifies


@pytest.mark.parametrize("raw", ["440f20c8", "440f22c8", "440f21c0", "440f23c0"])
def test_rex_r_is_reserved_except_cr8(specs, raw: str) -> None:
    """SDM vol. 2B pp. 4-40–44. REX.R may select CR8 only."""
    spec, context = specs[64]
    assert spec.resolve(bytes.fromhex(raw), context) is None


@pytest.mark.parametrize("bits", TARGETS)
def test_movdq2q_direction(specs, bits: int) -> None:
    """SDM vol. 2B p. 4-75. ModR/M.reg selects MM0 and r/m selects XMM1."""
    spec, context = specs[bits]
    data = bytes.fromhex("f20fd6c1")
    resolved = spec.resolve(data, context)
    assert resolved is not None and resolved.length == len(data)
    item = spec.make_instruction(data, BASE, resolved, context)
    assert "ZMM1" in {s.name for s in item.depends_on}
    assert "MM0" in {s.name for s in item.modifies}


@pytest.mark.parametrize("bits,raw,reg", [
    (32, "0f21e0", "DR6"), (64, "0f21e8", "DR7"),
    (64, "0f2304", "RSP"), (64, "670f21c0", "DR0"), (64, "670f23c0", "RAX"),
])
def test_debug_register_alias_and_addressing(specs, bits: int, raw: str, reg: str) -> None:
    """SDM vol. 2B p. 4-43. Mod and address width do not select a memory operand."""
    spec, context = specs[bits]
    data = bytes.fromhex(raw)
    resolved = spec.resolve(data, context)
    assert resolved is not None and resolved.length == len(data)
    item = spec.make_instruction(data, BASE, resolved, context)
    assert reg in {s.name for s in item.depends_on}


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("head,tail", [
    ("9b", "ddb4"),      # FSAVE missing the SIB and disp32
    ("9b", "d97c24"),    # FSTCW missing disp8
    ("9b", "d9b42401"),  # FSTENV with partial disp32
    ("9b", "ddbc24"),    # FSTSW missing disp32
    ("679b", "ddb424f8ffffff"),  # The address-size override belongs to WAIT
    ("669b", "dbe2"), ("669b", "dbe3"), ("669b", "dfe0"),
])
def test_wait_boundary(specs, bits: int, head: str, tail: str) -> None:
    """SDM vol. 2 §§2.1.1, WAIT, FCLEX, FINIT and FSAVE through FSTSW."""
    spec, context = specs[bits]
    data = bytes.fromhex(head + tail)
    resolved = spec.resolve(data, context)
    assert resolved is not None
    assert resolved.length == len(bytes.fromhex(head))
    assert spec.mnemonic(resolved) == "WAIT"


def test_address_override_indirect_jump(specs) -> None:
    """SDM JMP FF /4 and Table 2-1. The destination is loaded from [BP+DI]."""
    spec, context = specs[32]
    resolved = spec.resolve(bytes.fromhex("67ff23"), context)
    assert resolved is not None and spec.mnemonic(resolved) == "JMP"


def test_address_override_lea(specs) -> None:
    """SDM §2.2.1.6. Next EIP plus disp32, which begins at byte 4."""
    spec, context = specs[64]
    data = bytes.fromhex("67488d0555000000")
    resolved = spec.resolve(data, context)
    assert spec.relative_target(resolved, data, BASE) == (BASE + 8 + 0x55, 4, 4)


@pytest.mark.parametrize("label,case", [*gpr_address_overrides(), *movsxd_words()])
def test_gpr_address_overrides(specs, label: str, case: Expectation) -> None:
    """SDM vol. 2A §§2.1.1, 2.2.1 and vol. 2B MOVSXD. Prefixes retain long mode."""
    spec, context = specs[64]
    resolved = spec.resolve(case.data, context)
    assert resolved is not None and resolved.length == len(case.data)
    assert spec.mnemonic(resolved) == label.split()[0]
    if label.startswith("MOVSXD "):
        # The IR merges AX, EAX and RAX. Check both explicit operands
        # before that merge, in the order shown in the SDM opcode table.
        while not resolved.constructor.printed_mnemonic:
            resolved = next(op.resolved for op in resolved.operands if op.resolved is not None)
        widths = []
        for kind, index in resolved.constructor.print_pieces:
            if kind == "operand":
                loc = spec._location_for_operand(resolved.operands[index], case.data, resolved.context, BASE)
                assert loc is not None
                widths.append(loc.size)
        dest = label.split()[1].split(",")[0]
        assert widths == {"AX": [2, 2], "R8W": [2, 2], "EAX": [4, 4], "RAX": [8, 4]}[dest]


@pytest.mark.parametrize("mode", [1, 2])
def test_movsxd_word_excludes_vector_maps(mode: int) -> None:
    """SDM vol. 2B MOVSXD is a legacy opcode, never a VEX or EVEX operation."""
    # Test the selector independently of the earlier prefix rejection.
    spec = create_isa("x86_64")._sleigher.spec
    context = spec.build_context({"longMode": 1, "addrsize": 2, "opsize": 0,
                                  "vexMode": mode, "vexMMMMM": 3, "instrPhase": 1})
    for modrm in (0x03, 0xc1):
        assert spec.resolve(bytes([0x63, modrm]), context) is None


def test_evex_prefix_preloaded_width() -> None:
    """SDM vol. 2A §2.7 forbids 66H before EVEX for any operand size."""
    # Exercise the second 66H constructor directly. Normal instruction
    # entry in the long-mode backend starts with a 32-bit operand size.
    spec = create_isa("x86_64")._sleigher.spec
    context = spec.build_context({"longMode": 1, "addrsize": 2, "opsize": 2})
    assert spec.resolve(bytes.fromhex("6662f27c086303"), context) is None


@pytest.mark.parametrize("opsize", [0, 1])
def test_arpl_in_compatibility_mode(opsize: int) -> None:
    """SDM ARPL and MOVSXD. The same address size can occur in different modes."""
    spec = create_isa("x86_64")._sleigher.spec
    context = spec.build_context({"longMode": 0, "addrsize": 1, "opsize": opsize})
    data = bytes.fromhex("6303")
    resolved = spec.resolve(data, context)
    assert resolved is not None and resolved.length == 2
    assert spec.mnemonic(resolved) == "ARPL"
    # ARPL wins ties in the stock decision order. A second matching
    # MOVSXD constructor would make the mode choice depend on that order.
    table = spec.root_subtable
    assert table is not None and table.decision is not None
    pending = [table.decision]
    while pending:
        node = pending.pop()
        pending.extend(node.children)
        for pattern, index in node.pairs:
            if table.constructors[index].printed_mnemonic == "MOVSXD":
                assert not pattern.match(data, context, 0)


@pytest.mark.parametrize("bits,raw,registers", [
    (64, "660f3882442410", {"RSP", "RAX"}),
    (64, "67660f38824504", {"RBP", "RAX"}),
    (32, "67660f38824604", {"EBP", "EAX"}),
])
def test_invalidation_type(specs, bits: int, raw: str, registers: set[str]) -> None:
    """SDM INVPCID. Address size affects the descriptor, mode selects the type register."""
    spec, context = specs[bits]
    data = bytes.fromhex(raw)
    resolved = spec.resolve(data, context)
    assert resolved is not None
    # INVPCID's hidden TLB effects cover all IR state. Inspect only the
    # explicit address and selector used by the stack-bias analysis.
    assert {
        state.name for op in resolved.operands
        for state in spec._register_states_for_operand(op, data, resolved.context)
    } == registers


# Vol. 2 Operand Encoding and Operation, and vol. 1 §§8.1.8–10 for FIP, FDP and FOP.
# Use one decisive operand per bug so unrelated extra conservative states
# cannot hide a fix in a later external release.
@pytest.mark.parametrize("bits,key,field,register", [
    (32, "69/ADDSS", "input", "MXCSR"),
    (32, "176/BOUND", "input", "ram"),
    (32, "527/FADD", "output", "FPUDataPointer"),
    (32, "621/FPREM", "output", "FPUStatusWord"),
    (64, "65/VADDPS/bcst", "output", "MXCSR"),
    (64, "347/VCMPPS", "output", "MXCSR"),
    (64, "371/VCOMISD", "output", "flags"),
    (64, "374/VCOMISS", "output", "flags"),
    (64, "400/CVTPD2PI", "output", "FPUTagWord"),
    (64, "493/DIV", "output", "flags"),
    (64, "518/EMMS", "output", "FPUStatusWord"),
    (64, "529/FADD", "output", "FPULastInstructionOpcode"),
    (64, "529/FADD", "output", "FPUStatusWord"),
    (64, "579/FFREE", "unused", "ST1"),
    (64, "587/FINCSTP", "output", "FPUStatusWord"),
    (64, "598/FLD", "unused", "ST7"),
    (64, "598/FLD", "output", "FPUDataPointer"),
    (64, "601/FLD", "output", "FPUInstructionPointer"),
    (64, "602/FLD1", "input", "FPUTagWord"),
    (64, "610/FLDENV", "input", "ST0"),
    (64, "622/FPREM1", "output", "flags"),
    (64, "624/FRNDINT", "input", "FPUControlWord"),
    (64, "633/FST", "output", "FPULastInstructionOpcode"),
    (64, "641/FSTENV", "output", "FPUControlWord"),
    (64, "642/FNSTENV", "output", "FPUControlWord"),
    (64, "664/FUCOM", "output", "FPUInstructionPointer"),
    (64, "670/FXCH", "output", "FPUStatusWord"),
    (64, "695/IDIV", "output", "flags"),
    (64, "887/KSHIFTLD", "input", "K2"),
    (64, "910/LDDQU", "unused", "ZMM1"),
    (64, "1036/MOV", "output", "flags"),
    (64, "1040/MOV", "output", "flags"),
    (64, "1042/MOV", "output", "flags"),
    (64, "1044/MOV", "output", "flags"),
    (64, "1097/MOVDQ2Q", "unused", "MM1"),
    (64, "1176/MOVMSKPD", "unused", "RAX"),
    (64, "1235/VMOVSD/mask", "output", "ZMM1"),
    (64, "1236/VMOVSD/mask", "unused", "ram"),
    (64, "1384/PABSB", "unused", "ZMM1"),
    (64, "1550/PCMPESTRI", "output", "flags"),
    (64, "1587/PEXT/mem", "unused", "RAX"),
    (64, "1602/VPEXTRW/reg", "output", "RBX"),
    (64, "1628/VPHSUBD", "unused", "ZMM1"),
    (64, "1630/VPHSUBD", "unused", "ZMM1"),
    (64, "2147/PUNPCKLBW", "output", "FPUTagWord"),
    (64, "2151/PUNPCKLDQ/mem", "input", "MM1"),
    (64, "2153/PUNPCKLQDQ", "input", "ZMM1"),
    (64, "2261/RDFSBASE", "input", "FS_OFFSET"),
    (64, "2264/RDGSBASE", "input", "GS_OFFSET"),
    (64, "2268/RDPKRU", "output", "RDX"),
    (64, "2271/RDRAND", "unused", "RSI"),
    (64, "2437/SGDT", "input", "GDTR"),
    (64, "2469/SIDT", "input", "IDTR"),
    (64, "2470/SLDT", "input", "LDTR"),
    (64, "2498/VSTMXCSR", "input", "MXCSR"),
    (64, "2507/STR", "input", "TR"),
    (64, "2593/UNPCKLPD", "input", "ZMM1"),
    (64, "2654/VCVTPS2PH/mem", "output", "ram"),
    (64, "2722/VEXP2PS/zero", "unused", "ZMM1"),
    (64, "2727/VEXPANDPS/mask", "input", "K1"),
    (64, "2983/VGATHERDPS", "output", "K1"),
    (64, "2989/VGATHERDPS", "input", "ram"),
    (64, "3023/VINSERTF128", "unused", "ZMM1"),
    (64, "3077/VPBROADCASTB/mask", "input", "RAX"),
    (64, "3119/VPCOMPRESSD/mask", "input", "ZMM1"),
    (64, "3436/VRCP14PS", "input", "MXCSR"),
])
def test_sdm_operand(specs, bits: int, key: str, field: str, register: str) -> None:
    spec, context = specs[bits]
    data = pins(bits)[key]
    resolved = spec.resolve(data, context)
    if resolved is None or resolved.length != len(data):
        pytest.fail(f"unexpected instruction boundary for {key}")
    item = spec.make_instruction(data, BASE, resolved, context)
    direction = item.modifies if field == "output" else item.depends_on
    assert (register in {s.name for s in direction}) == (field != "unused")


def test_register_merge_in_store_direction(specs) -> None:
    """SDM VMOVDQA32 7F /r. XMM3{k1} merges inactive lanes from XMM3."""
    spec, context = specs[64]
    data = bytes.fromhex("62f17d097fcb")
    resolved = spec.resolve(data, context)
    item = spec.make_instruction(data, BASE, resolved, context)
    assert {s.name for s in item.modifies} == {"ZMM3"}
    assert {s.name for s in item.depends_on} == {"ZMM1", "ZMM3", "K1"}


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("raw", ["62f27d0963c1", "62f2fd0963c1", "62f57e091103"])
def test_compress_merge_and_scalar_store(specs, bits: int, raw: str) -> None:
    """Merging reads the old register, a masked memory store never reads the old data."""
    spec, context = specs[bits]
    data = bytes.fromhex(raw)
    resolved = spec.resolve(data, context)
    assert resolved is not None
    item = spec.make_instruction(data, BASE, resolved, context)
    previous = ("EBX" if bits == 32 else "RBX") if data[-1] == 3 else "ZMM1"
    assert {s.name for s in item.depends_on} == {"ZMM0", previous, "K1"}


@pytest.mark.parametrize("bits,raw,width,store", [
    (32, "0fc73b", 8, True), (64, "0fc73b", 8, True),  # VMPTRST stores a pointer.
    (64, "660f3a174c24f803", 4, True),  # EXTRACTPS reg/m32
    (64, "480f004424f8", 2, True),  # SLDT r64/m16
    (64, "480f016424f8", 2, True),  # SMSW r64/m16
    (32, "0f004424fc", 2, True),  # SLDT r32/m16
    (32, "0f016424fc", 2, True),  # SMSW r32/m16
    (32, "0f024424f8", 2, False),  # LAR r32/m16
    (64, "480f034424f8", 2, False),  # LSL r32/m16
    (64, "480fc34424f8", 8, True),  # MOVNTI m64
    (32, "660f3a164c24f803", 4, True),  # PEXTRD m32
    (32, "66624424fa", 4, False),  # BOUND AX, m16&16
    (32, "624424f8", 8, False),  # BOUND EAX, m32&32
    (32, "660f014424fa", 6, True),  # SGDT with 16-bit operand size
    (32, "0f014c24fa", 6, True),  # SIDT m16&32
    (64, "0f014424f6", 10, True),  # SGDT m16&64
    (64, "660f014c24f6", 10, True),  # SIDT in 64-bit mode
])
def test_memory_operand_width(specs, bits: int, raw: str, width: int, store: bool) -> None:
    """SDM vol. 2 Operand Encoding. The explicit memory operand is mN."""
    spec, context = specs[bits]
    data = bytes.fromhex(raw)
    resolved = spec.resolve(data, context)
    item = spec.make_instruction(data, BASE, resolved, context)
    states = item.modifies if store else item.depends_on
    assert [s.size for s in states if s.name == "ram"] == [width]


@pytest.mark.parametrize("bits,raw,name", [
    (64, "67660f388003", "INVEPT"), (64, "67660f388103", "INVVPID"),
    (32, "0f01cf", "ENCLS"), (32, "0f01c0", "ENCLV"), (32, "0f01d7", "ENCLU"),
    (32, "f30f1ec8", "RDSSPD"), (64, "f30f1ec8", "RDSSPD"),
    (64, "0f38f903", "MOVDIRI"), (64, "c4e2784900", "LDTILECFG"),
    (64, "c4e26b5ec1", "TDPBSSD"), (64, "c4e26a5cc1", "TDPBF16PS"), (64, "c4e26b5cc1", "TDPFP16PS"),
    (32, "660f01cc", "TDCALL"), (64, "660f01cc", "TDCALL"), (64, "660f01cd", "SEAMRET"),
    (64, "660f01ce", "SEAMOPS"), (64, "660f01cf", "SEAMCALL"),
    (32, "0f01c6", "WRMSRNS"), (32, "67660f38824604", "INVPCID"), (64, "f30f01ee", "CLUI"),
    *((bits, raw, name) for bits in TARGETS for raw, name in (
        ("660f38cfc1", "GF2P8MULB"), ("c4e271cfc2", "VGF2P8MULB"), ("c4e26dcfcb", "VGF2P8MULB"),
        ("f20f01e8", "XSUSLDTRK"), ("f20f01e9", "XRESLDTRK"), ("f30f09", "WBNOINVD"),
        ("62f25f489a03", "V4FMADDPS"), ("62f25f485203", "VP4DPWSSD"),
    )),
])
def test_extension_constructor(specs, bits: int, raw: str, name: str) -> None:
    spec, context = specs[bits]
    data = bytes.fromhex(raw)
    resolved = spec.resolve(data, context)
    assert resolved is not None and resolved.length == len(data)
    assert spec.mnemonic(resolved) == name


@pytest.mark.parametrize("bits", TARGETS)
@pytest.mark.parametrize("raw", [
    "8ec8", "8e08", "8e30", "8cf8", "0fc7c8", "0f38f6c0", "660f38f5c0", "f30fae28",
])
def test_prohibited_segment_exchange_and_shadow_forms(specs, bits: int, raw: str) -> None:
    spec, context = specs[bits]
    assert spec.resolve(bytes.fromhex(raw), context) is None


@pytest.mark.parametrize("raw", ["f3410faee8", "f3490faee8"])
def test_incssp_register_extension(specs, raw: str) -> None:
    spec, context = specs[64]
    data = bytes.fromhex(raw)
    resolved = spec.resolve(data, context)
    assert resolved is not None
    item = spec.make_instruction(data, BASE, resolved, context)
    assert {s.name for s in item.depends_on} == {"CR4", "R8", "SSP", "ram"}
