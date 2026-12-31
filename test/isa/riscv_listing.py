"""Independent RISC-V International 20260120 instruction listings.

Expand the mnemonic families and V encoding tables separately from the
assembler examples. A substitute operation in the same group must not be
able to satisfy an entry count or inherit an unrelated operand rule.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import cache

from test.isa.manual_cases import lines


def _family(ops: str, suffixes: str) -> set[str]:
    return {f"{op}.{suffix}" for op in ops.split() for suffix in suffixes.split()}


_AMOS = "amoswap amoadd amoxor amoand amoor amomin amomax amominu amomaxu"


def _fp(xlen: int, precision: str) -> set[str]:
    operations = _family("""
        fmadd fmsub fnmsub fnmadd fadd fsub fmul fdiv fsqrt fsgnj fsgnjn fsgnjx
        fmin fmax feq flt fle fclass
    """, precision)
    others = "w wu" if xlen == 32 else "w wu l lu"
    for name in others.split():
        operations.update((f"fcvt.{precision}.{name}", f"fcvt.{name}.{precision}"))
    mem = "w" if precision == "s" else precision
    operations.update((f"fl{mem}", f"fs{mem}"))
    if precision in ("s", "h") or (precision == "d" and xlen == 64):
        operations.update((f"fmv.x.{mem}", f"fmv.{mem}.x"))
    return operations


def scalar_listing(xlen: int) -> dict[str, set[str]]:
    """RV32/64G, C quadrants 0–2, B, S/M and H listings, plus debug DRET."""
    groups = {
        "I": set("""
            lui auipc jal jalr beq bne blt bge bltu bgeu lb lh lw lbu lhu sb sh sw
            addi slti sltiu xori ori andi slli srli srai add sub sll slt sltu xor srl sra or and
            fence fence.tso ecall ebreak
        """.split()),
        "Zicsr": set("csrrw csrrs csrrc csrrwi csrrsi csrrci".split()),
        "Zifencei": {"fence.i"},
        "M": set("mul mulh mulhsu mulhu div divu rem remu".split()),
        "A": _family("lr sc " + _AMOS, "w d" if xlen == 64 else "w"),
        "F": _fp(xlen, "s"),
        "D": _fp(xlen, "d") | {"fcvt.s.d", "fcvt.d.s"},
        "C": _family("c", """
            addi4spn fld lw fsd sw nop addi li addi16sp lui srli srai andi sub xor or and j
            beqz bnez slli fldsp lwsp jr mv ebreak jalr add fsdsp swsp
        """),
        "Zba": set("sh1add sh2add sh3add".split()),
        "Zbb": set("andn orn xnor clz ctz cpop max maxu min minu sext.b sext.h zext.h rol ror rori orc.b rev8".split()),
        "Zbc": set("clmul clmulh clmulr".split()),
        "Zbs": set("bclr bclri bext bexti binv binvi bset bseti".split()),
        "Priv": {"sret", "mret", "wfi", "sfence.vma", "dret"},
        "H": (_family("hlv", "b bu h hu w") | _family("hlvx", "hu wu")
              | _family("hsv", "b h w") | {"hfence.vvma", "hfence.gvma"}),
    }
    if xlen == 32:
        groups["C"] |= _family("c", "flw fsw jal flwsp fswsp")
    else:
        groups["I"].update("lwu ld sd addiw slliw srliw sraiw addw subw sllw srlw sraw".split())
        groups["M"].update("mulw divw divuw remw remuw".split())
        groups["C"] |= _family("c", "ld sd addiw subw addw ldsp sdsp")
        groups["Zba"].update("add.uw sh1add.uw sh2add.uw sh3add.uw slli.uw".split())
        groups["Zbb"].update("clzw ctzw cpopw rolw rorw roriw".split())
        groups["H"].update(("hlv.wu", "hlv.d", "hsv.d"))
    return groups


# Vector bit-manipulation 1.0. Zvkb is a proper subset of Zvbb.
ZVKB = _family("vandn vrol vror", "vv vx") | {"vbrev8.v", "vrev8.v", "vror.vi"}
ZVBB = ZVKB | _family("vwsll", "vv vx vi") | {"vbrev.v", "vclz.v", "vctz.v", "vcpop.v"}
# Vector crypto 1.0 §§31.2.2, 31.2.4–8. Zvknha and Zvknhb share
# encodings. The latter also permits SEW=64 at execution time.
ZV_CRYPTO = {
    "zvbc": _family("vclmul vclmulh", "vv vx"),
    "zvkg": {"vghsh.vv", "vgmul.vv"},
    "zvkned": _family("vaesdf vaesdm vaesef vaesem", "vv vs") | {"vaesz.vs", "vaeskf1.vi", "vaeskf2.vi"},
    "zvknha": _family("vsha2ms vsha2ch vsha2cl", "vv"),
    "zvknhb": _family("vsha2ms vsha2ch vsha2cl", "vv"),
    "zvksed": {"vsm4k.vi", "vsm4r.vv", "vsm4r.vs"},
    "zvksh": {"vsm3c.vi", "vsm3me.vv"},
}
ZV_COMPOSITES = {
    "zvkn": {"zvkned", "zvknhb"},
    "zvknc": {"zvkned", "zvknhb", "zvbc"},
    "zvkng": {"zvkned", "zvknhb", "zvkg"},
    "zvks": {"zvksed", "zvksh"},
    "zvksc": {"zvksed", "zvksh", "zvbc"},
    "zvksg": {"zvksed", "zvksh", "zvkg"},
}
# Vector crypto §§31.2.9–14. Each group includes Zvkb. The flag selects
# the profiles that also require support for 64-bit vector elements.
ZVKB_COMPOSITES = (
    ("zvkn", True), ("zvknc", True), ("zvkng", True),
    ("zvks", False), ("zvksc", True), ("zvksg", False),
)

# Vector crypto §31.2. Individual extensions imply a minimum integer
# element width. Combining one with Zvbb or Zvkb keeps the wider width.
ZVE_PROFILES = (
    ("zvbc", 64), ("zvknhb", 64), ("zvkg", 32), ("zvkned", 32),
    ("zvknha", 32), ("zvksed", 32), ("zvksh", 32), ("zvkt", 32),
    ("zvbb_zvbc", 64), ("zvkb_zvknhb", 64), ("zvbb_zvkg", 32), ("zvkb_zvknha", 32),
)


def _mask_variants(rows: Iterable[tuple[str, str, bool]]) -> list[tuple[str, bytes, bool]]:
    result = []
    for label, encoding, legal in rows:
        raw = bytes.fromhex(encoding)
        masked = (int.from_bytes(raw, "little") & ~(1 << 25)).to_bytes(4, "little")
        assert raw != masked
        result.extend(((label, raw, legal), (label + ",v0.t", masked, legal)))
    return result


def zve_cases(bits: int, extensions: str, width: int) -> list[tuple[str, bytes, bool]]:
    """V Table 19 and §§11.3, 18.2. Check every V pin under the implied Zve profile."""
    names = extensions.split("_")
    result = []
    masked = {"vadd.vv", "vle32.v", "vzext.vf4", "vle64.v", "vse64.v", "vzext.vf8", "vfadd.vv"}
    controls = []
    for line in lines("riscv_extensions.txt"):
        xlen, group, encoding, label = line.split(" ", 3)
        if group != "gcv" or xlen not in ("both", str(bits)):
            continue
        op = label.split()[0]
        # VFIRST.M operates on a mask. An unsupported VTYPE immediate
        # sets vill, so inspect the mnemonic for EEW, never the operands.
        fp = op != "vfirst.m" and op.startswith(("vf", "vmf"))
        wide = "64" in op or op in ("vzext.vf8", "vsext.vf8")
        legal = not fp and (width == 64 or not wide)
        result.append((label, bytes.fromhex(encoding), legal))
        if op in masked:
            controls.append((label, encoding, legal))
    assert len(result) == (371 if bits == 32 else 375)
    expected = 259 if width == 32 else (270 if bits == 32 else 274)
    assert sum(legal for _, _, legal in result) == expected
    assert len(controls) == len(masked)
    result.extend(_mask_variants(controls)[1::2])
    result.extend(_mask_variants((
        ("vandn.vv v8,v24,v16", "57048807", "zvkb" in names or "zvbb" in names),
        ("vwsll.vv v8,v24,v16", "570488d7", "zvbb" in names),
    )))
    return result


# V §§30.1.13, 30.1.14.4 and 30.1.18.2–5. Enumerate the operations
# which have at least one supported combination of operand widths.
_FP32 = {"vfadd.vv", "vfadd.vf", "vfredosum.vs", "vfcvt.f.x.v"}
_FP32 |= set("""
    vfwcvt.f.x.v vfwcvt.f.xu.v vfncvt.x.f.w vfncvt.xu.f.w
    vfncvt.rtz.x.f.w vfncvt.rtz.xu.f.w
""".split())  # int16 and FP32
_FP32_INT64 = _FP32 | set("""
    vfwcvt.x.f.v vfwcvt.xu.f.v vfwcvt.rtz.x.f.v vfwcvt.rtz.xu.f.v
    vfncvt.f.x.w vfncvt.f.xu.w
""".split())  # Also available with FP16 and int32 under Zvfh.
_FP_CONVERT = {"vfwcvt.f.f.v", "vfncvt.f.f.w"}
_FP_PAIR = (_FP32_INT64 | _FP_CONVERT | {"vfncvt.rod.f.f.w", "vfwredosum.vs", "vfwredusum.vs"}
            | _family("vfwadd vfwsub", "vv vf wv wf")
            | _family("vfwmul vfwmacc vfwnmacc vfwmsac vfwnmsac", "vv vf"))
_BF_CONVERT = {"vfwcvtbf16.f.f.v", "vfncvtbf16.f.f.w"}
_BF16 = _BF_CONVERT | {"vfwmaccbf16.vv", "vfwmaccbf16.vf"}
VECTOR_FP_PROFILES = {
    "i_zve64x": set(), "i_zve32f": _FP32, "i_zfh_zve32f": _FP32,
    "i_zve64f": _FP32_INT64, "i_zve32f_zve64x": _FP32_INT64, "id_zve64f": _FP32_INT64,
    "i_zvfhmin": _FP32 | _FP_CONVERT, "i_zvfhmin_zve64x": _FP32_INT64 | _FP_CONVERT,
    "i_zvfh": _FP_PAIR, "i_zve64d": _FP_PAIR, "gcv": _FP_PAIR,
    "i_zvfbfmin": _FP32 | _BF_CONVERT, "i_zvfbfwma": _FP32 | _BF16,
}


def vector_fp_cases(arch: str) -> list[tuple[str, bytes, bool]]:
    """All 35 width-changing V forms, four single-width and four BF16 controls."""
    selected = _FP_PAIR | _BF16
    rows = []
    for line in lines("riscv_extensions.txt"):
        width, group, encoding, assembly = line.split(" ", 3)
        op = assembly.split()[0]
        if op not in selected:
            continue
        assert width == "both" and group.startswith("gcv")
        rows.append((assembly, encoding, op in VECTOR_FP_PROFILES[arch]))
    result = _mask_variants(rows)
    assert len(result) == 86 and {asm.split()[0] for asm, _, _ in result} == selected
    return result


# V §§30.1.11–17 and 30.1.20, tables 20–27, plus BF16 and Zvbb selectors.
# The first two groups select vs2. All other groups select vs1.
_UNARY = {
    "VRXUNARY0": {0: "vmv.s.x"},
    "VRFUNARY0": {0: "vfmv.s.f"},
    "VWXUNARY0": {0: "vmv.x.s", 16: "vcpop.m", 17: "vfirst.m"},
    "VWFUNARY0": {0: "vfmv.f.s"},
    "VXUNARY0": {
        2: "vzext.vf8", 3: "vsext.vf8", 4: "vzext.vf4", 5: "vsext.vf4", 6: "vzext.vf2", 7: "vsext.vf2",
        8: "vbrev8.v", 9: "vrev8.v", 10: "vbrev.v", 12: "vclz.v", 13: "vctz.v", 14: "vcpop.v",
    },
    "VFUNARY0": {
        0: "vfcvt.xu.f.v", 1: "vfcvt.x.f.v", 2: "vfcvt.f.xu.v", 3: "vfcvt.f.x.v",
        6: "vfcvt.rtz.xu.f.v", 7: "vfcvt.rtz.x.f.v",
        8: "vfwcvt.xu.f.v", 9: "vfwcvt.x.f.v", 10: "vfwcvt.f.xu.v", 11: "vfwcvt.f.x.v",
        12: "vfwcvt.f.f.v", 13: "vfwcvtbf16.f.f.v", 14: "vfwcvt.rtz.xu.f.v", 15: "vfwcvt.rtz.x.f.v",
        16: "vfncvt.xu.f.w", 17: "vfncvt.x.f.w", 18: "vfncvt.f.xu.w", 19: "vfncvt.f.x.w",
        20: "vfncvt.f.f.w", 21: "vfncvt.rod.f.f.w", 22: "vfncvt.rtz.xu.f.w", 23: "vfncvt.rtz.x.f.w",
        29: "vfncvtbf16.f.f.w",
    },
    "VFUNARY1": {0: "vfsqrt.v", 4: "vfrsqrt7.v", 5: "vfrec7.v", 16: "vfclass.v"},
    "VMUNARY0": {1: "vmsbf.m", 2: "vmsof.m", 3: "vmsif.m", 16: "viota.m", 17: "vid.v"},
}
_FUNCT3 = ({"v": 0, "x": 4, "i": 3}, {"v": 2, "x": 6}, {"v": 1, "f": 5})
_VM = 1 << 25


def _arithmetic(op: str, mode: str, f3: int, f6: int) -> dict[str, tuple[int, int]]:
    mask = 0xFC00707F
    value = f6 << 26 | f3 << 12 | 0x57
    if op in _UNARY:
        shift = 20 if op.startswith("VR") else 15
        return {name: (mask | 31 << shift, value | field << shift) for field, name in _UNARY[op].items()}
    if op == "vmvr":
        return {f"vmv{n}r.v": (mask | _VM | 31 << 15, value | _VM | (n - 1) << 15) for n in (1, 2, 4, 8)}
    if op in ("vmerge", "vfmerge"):
        copy = "vfmv" if mode == "f" else "vmv"
        return {f"{op}.v{mode}m": (mask | _VM, value),
                f"{copy}.v.{mode}": (mask | _VM | 31 << 20, value | _VM)}
    if op in ("vadc", "vsbc", "vmadc", "vmsbc"):
        names = {f"{op}.v{mode}m": (mask | _VM, value)}
        if op in ("vmadc", "vmsbc"):
            names[f"{op}.v{mode}"] = mask | _VM, value | _VM
        return names
    if "red" in op:
        suffix = ".vs"
    elif f3 == 2 and 0x18 <= f6 <= 0x1F:
        suffix = ".mm"
    elif op == "vcompress":
        suffix = ".vm"
    elif op.endswith(".w"):
        suffix = mode
    elif op.startswith(("vnsrl", "vnsra", "vnclip")):
        suffix = ".w" + mode
    else:
        suffix = ".v" + mode
    return {op + suffix: (mask, value)}


@cache
def vector_listing(xlen: int) -> dict[str, tuple[int, int]]:
    """Mnemonic to mask and value for V, vector BF16 and vector crypto."""
    # V §§30.1.6–7. Configuration has funct3=111. Unit-stride loads
    # and stores select lumop/sumop. Other modes use the field for rs2/vs2.
    forms = {
        "vsetvli": (0x8000707F, 0x00007057), "vsetivli": (0xC000707F, 0xC0007057),
        "vsetvl": (0xFE00707F, 0x80007057),
    }
    for prefix, opcode in (("vl", 7), ("vs", 39)):
        for eew, width in ((8, 0), (16, 5), (32, 6), (64, 7)):
            base = width << 12 | opcode
            forms[f"{prefix}e{eew}.v"] = 0xFDF0707F, base
            forms[f"{prefix}se{eew}.v"] = 0xFC00707F, base | 2 << 26
            if eew <= xlen:
                for order, mop in (("u", 1), ("o", 3)):
                    forms[f"{prefix}{order}xei{eew}.v"] = 0xFC00707F, base | mop << 26
            if prefix == "vl":
                forms[f"vle{eew}ff.v"] = 0xFDF0707F, base | 16 << 20
            if prefix == "vl" or eew == 8:
                for count in (1, 2, 4, 8):
                    name = f"vl{count}re{eew}.v" if prefix == "vl" else f"vs{count}r.v"
                    forms[name] = 0xFFF0707F, (count - 1) << 29 | _VM | 8 << 20 | base
        forms[prefix + "m.v"] = 0xFFF0707F, _VM | 11 << 20 | opcode

    rows = lines("riscv_vector.txt")
    assert len(rows) == 64
    for code, line in enumerate(rows):
        field, *groups = line.split()
        assert int(field, 16) == code
        for group, columns in zip(groups, _FUNCT3, strict=True):
            if group == "-":
                continue
            for entry in group.split(","):
                op, modes = entry.split(":")
                for mode in modes:
                    family = _arithmetic(op, mode, columns[mode], code)
                    assert not forms.keys() & family.keys(), entry
                    forms.update(family)
    for mode in "vf":
        forms.update(_arithmetic("vfwmaccbf16", mode, _FUNCT3[2][mode], 0x3B))
    # Vector crypto 1.0, OP-V encoding table. Bit 26 holds uimm[5]
    # in VROR.VI, allowing the shift count to span two funct6 rows.
    for op, code in (("vandn", 0x01), ("vror", 0x14), ("vrol", 0x15), ("vwsll", 0x35)):
        for mode in ("vxi" if op == "vwsll" else "vx"):
            forms.update(_arithmetic(op, mode, _FUNCT3[0][mode], code))
    forms["vror.vi"] = 0xF800707F, 0x50003057
    assert ZVBB <= forms.keys()
    # OP-V uses a variable vm for Zvbc. OP-VE fixes bit 25 for
    # element groups and uses a vs1 selector in two funct6 rows.
    for code, op in ((12, "vclmul"), (13, "vclmulh")):
        for suffix, column in (("vv", 2), ("vx", 6)):
            forms[f"{op}.{suffix}"] = 0xFC00707F, code << 26 | column << 12 | 0x57
    for code, name in (
        (0x20, "vsm3me.vv"), (0x21, "vsm4k.vi"), (0x22, "vaeskf1.vi"),
        (0x2A, "vaeskf2.vi"), (0x2B, "vsm3c.vi"), (0x2C, "vghsh.vv"),
        (0x2D, "vsha2ms.vv"), (0x2E, "vsha2ch.vv"), (0x2F, "vsha2cl.vv"),
    ):
        forms[name] = 0xFE00707F, code << 26 | _VM | 0x2077
    for selector, op in ((0, "vaesdm"), (1, "vaesdf"), (2, "vaesem"), (3, "vaesef"),
                         (7, "vaesz"), (16, "vsm4r"), (17, "vgmul")):
        for code, suffix in ((0x28, "vv"), (0x29, "vs")):
            if (op, suffix) not in {("vaesz", "vv"), ("vgmul", "vs")}:
                forms[f"{op}.{suffix}"] = 0xFE0FF07F, code << 26 | _VM | selector << 15 | 0x2077
    return forms


def supplement_listing(xlen: int) -> dict[str, set[str]]:
    """Base forms before expanding the MOP selectors, rounding and ordering fields."""
    fp = _fp(xlen, "h") | _fp(xlen, "q")
    for dest, source in ("sq", "dq", "sh", "dh", "qh"):
        fp.update((f"fcvt.{dest}.{source}", f"fcvt.{source}.{dest}"))
    fp |= _family("fli fminm fmaxm fround froundnx fleq fltq", "s d h q")
    fp.add("fcvtmod.w.d")
    if xlen == 32:
        fp.update(("fmvh.x.d", "fmvp.d.x"))
    else:
        fp.update(("fmvh.x.q", "fmvp.q.x"))
    vector = set(vector_listing(xlen))
    bf16 = {op for op in vector if "bf16" in op}
    groups = {
        "gq_zfh_zfa": fp,
        "g_zfbfmin": {"fcvt.bf16.s", "fcvt.s.bf16"},
        "gcv": (vector - bf16 - ZVBB).difference(*ZV_CRYPTO.values()),
        **{f"i_{ext}": names for ext, names in ZV_CRYPTO.items()},
        "i_zvbb": ZVBB,
        "i_zvkb": ZVKB,
        "gcv_zvfbfmin_zvfbfwma": bf16,
        "i_zicond": {"czero.eqz", "czero.nez"},
        "ia_zabha_zacas": _family(_AMOS, "b h") | _family("amocas", "b h w d"),
        "ia_zawrs": {"wrs.nto", "wrs.sto"},
        "i_zicbom": _family("cbo", "inval flush clean"),
        "i_zicboz": {"cbo.zero"},
        "i_zicbop": _family("prefetch", "i r w"),
        "ic_zihintntl": _family("ntl c.ntl", "p1 pall s1 all"),
        "i_zihintpause": {"pause"},
        "i_zimop": {"mop.r.0", "mop.rr.0"},
        "i_zca_zcmop": {"c.mop.5"},
        "i_zicfilp": {"lpad"},
        "gc_zimop_zcmop_zicfiss": {"ssrdp", "sspush", "sspopchk", "c.sspush", "c.sspopchk", "ssamoswap.w"},
        "im_zca_zcb_zba_zbb": _family("c", "lbu lhu lh sb sh zext.b sext.b zext.h sext.h not mul"),
        "im_zca_zcmp": _family("cm", "push pop popret popretz mvsa01 mva01s"),
        "im_zicsr_zca_zcmt": {"cm.jt", "cm.jalt"},
        "ih_svinval": {"sinval.vma", "sfence.w.inval", "sfence.inval.ir", "hinval.vvma", "hinval.gvma"},
        "i_smrnmi": {"mnret"},
        "i_zalasr": _family("lb lh lw", "aq aqrl") | _family("sb sh sw", "rl aqrl"),
    }
    if xlen == 32:
        groups["i_zilsd"] = {"ld", "sd"}
        groups["i_zca_zilsd_zclsd"] = _family("c", "ld ldsp sd sdsp")
    else:
        groups["ia_zabha_zacas"].add("amocas.q")
        groups["im_zca_zcb_zba_zbb"].add("c.zext.w")
        groups["gc_zimop_zcmop_zicfiss"].add("ssamoswap.d")
        groups["i_zalasr"].update(("ld.aq", "ld.aqrl", "sd.rl", "sd.aqrl"))
    return groups
