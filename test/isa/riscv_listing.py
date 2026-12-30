"""Independent RISC-V International 20260120 instruction listings.

Expand the mnemonic families and V encoding tables separately from the
assembler examples. A substitute operation in the same group must not be
able to satisfy an entry count or inherit an unrelated operand rule.
"""

from __future__ import annotations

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


# V §§30.1.11–17 and 30.1.20, tables 20–27, plus the BF16 selector slots.
# The first two groups select vs2. All other groups select vs1.
_UNARY = {
    "VRXUNARY0": {0: "vmv.s.x"},
    "VRFUNARY0": {0: "vfmv.s.f"},
    "VWXUNARY0": {0: "vmv.x.s", 16: "vcpop.m", 17: "vfirst.m"},
    "VWFUNARY0": {0: "vfmv.f.s"},
    "VXUNARY0": {2: "vzext.vf8", 3: "vsext.vf8", 4: "vzext.vf4", 5: "vsext.vf4", 6: "vzext.vf2", 7: "vsext.vf2"},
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
    """Mnemonic to mask and value for the profile's V and vector BF16 forms."""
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
        "gcv": vector - bf16,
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
