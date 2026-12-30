"""Intel SDM vol. 2A–2C, MMX/SSE/VEX/EVEX Operation and Operand Encoding tables.

Each group names the mnemonics whose Operation has the indicated operand
roles. Use the architectural source roles first, then fold register aliases
and add the IR's conservative lane, mask and MXCSR dependencies.
"""

from __future__ import annotations

import re

from test.isa.intel_operands import Operands, registers, tracked

# Legacy two-source destructive operations. Corresponding VEX.NDS and
# EVEX.NDS operations have a separate first source (vol. 2A §§2.3, 2.6).
_BINARY = frozenset("""
    ADDPD ADDPS ADDSD ADDSS ADDSUBPD ADDSUBPS ANDPD ANDPS ANDNPD ANDNPS
    AESDEC AESDECLAST AESENC AESENCLAST BLENDPD BLENDPS BLENDVPD BLENDVPS
    CMPPD CMPPS CMPSD CMPSS DIVPD DIVPS DIVSD DIVSS DPPD DPPS
    HADDPD HADDPS HSUBPD HSUBPS INSERTPS MAXPD MAXPS MAXSD MAXSS
    MINPD MINPS MINSD MINSS MPSADBW MULPD MULPS MULSD MULSS ORPD ORPS
    PACKSSDW PACKSSWB PACKUSDW PACKUSWB PADDB PADDD PADDQ PADDSB PADDSW
    PADDUSB PADDUSW PADDW PALIGNR PAND PANDN PAVGB PAVGW PBLENDVB PBLENDW
    PCLMULQDQ PCMPEQB PCMPEQD PCMPEQQ PCMPEQW PCMPGTB PCMPGTD PCMPGTQ PCMPGTW
    PHADDD PHADDSW PHADDW PHSUBD PHSUBSW PHSUBW PINSRB PINSRD PINSRQ PINSRW
    PMADDUBSW PMADDWD PMAXSB PMAXSD PMAXSW PMAXUB PMAXUD PMAXUW PMINSB PMINSD
    PMINSW PMINUB PMINUD PMINUW PMULDQ PMULHRSW PMULHUW PMULHW PMULLD PMULLW
    PMULUDQ POR PSADBW PSHUFB PSIGNB PSIGND PSIGNW PSLLD PSLLDQ PSLLQ PSLLW
    PSRAD PSRAW PSRLD PSRLDQ PSRLQ PSRLW PSUBB PSUBD PSUBQ PSUBSB PSUBSW
    PSUBUSB PSUBUSW PSUBW PUNPCKHBW PUNPCKHDQ PUNPCKHQDQ PUNPCKHWD PUNPCKLBW
    PUNPCKLDQ PUNPCKLQDQ PUNPCKLWD PXOR SHA1MSG1 SHA1MSG2 SHA1NEXTE SHA1RNDS4
    SHA256MSG1 SHA256MSG2 SHA256RNDS2 SHUFPD SHUFPS SUBPD SUBPS SUBSD SUBSS
    UNPCKHPD UNPCKHPS UNPCKLPD UNPCKLPS XORPD XORPS
""".split())

# First operand receives a result. This includes memory destinations.
_RESULT = frozenset("""
    AESIMC AESKEYGENASSIST CVTDQ2PD CVTDQ2PS CVTPD2DQ CVTPD2PI CVTPD2PS
    CVTPI2PD CVTPI2PS CVTPS2DQ CVTPS2PD CVTPS2PI CVTSD2SI CVTSD2SS CVTSI2SD
    CVTSI2SS CVTSS2SD CVTSS2SI CVTTPD2DQ CVTTPD2PI CVTTPS2DQ CVTTPS2PI
    CVTTSD2SI CVTTSS2SI EXTRACTPS LDDQU MOVAPD MOVAPS MOVBE MOVD MOVDDUP
    MOVDQ2Q MOVDQA MOVDQU MOVHLPS MOVHPD MOVHPS MOVLHPS MOVLPD MOVLPS
    MOVMSKPD MOVMSKPS MOVNTDQ MOVNTDQA MOVNTI MOVNTPD MOVNTPS MOVNTQ
    MOVQ MOVQ2DQ MOVSD MOVSHDUP MOVSLDUP MOVSS MOVUPD MOVUPS PABSB PABSD
    PABSW PEXTRB PEXTRD PEXTRQ PEXTRW PHMINPOSUW PMOVMSKB PMOVSXBD PMOVSXBQ
    PMOVSXBW PMOVSXDQ PMOVSXWD PMOVSXWQ PMOVZXBD PMOVZXBQ PMOVZXBW PMOVZXDQ
    PMOVZXWD PMOVZXWQ PSHUFD PSHUFHW PSHUFLW PSHUFW RCPPS RCPSS ROUNDPD
    ROUNDPS ROUNDSD ROUNDSS RSQRTPS RSQRTSS SQRTPD SQRTPS SQRTSD SQRTSS
""".split())

# VEX/EVEX result operations with no legacy spelling. In the SDM operand
# encoding tables this includes non-destructive sources and destinations.
_VECTOR_RESULT = frozenset("""
    VALIGND VALIGNQ VBLENDMPD VBLENDMPS VBROADCASTF128 VBROADCASTF32X2
    VBROADCASTF32X4 VBROADCASTF64X2 VBROADCASTI128 VBROADCASTI32X4 VBROADCASTI32X8
    VBROADCASTI32X2 VBROADCASTI64X2 VBROADCASTI64X4 VBROADCASTSD VBROADCASTSS
    VCOMPRESSPD VCOMPRESSPS VCVTPD2QQ VCVTPD2UDQ VCVTPD2UQQ VCVTPH2PS VCVTPS2PH
    VCVTPS2QQ VCVTPS2UDQ VCVTPS2UQQ VCVTQQ2PD VCVTQQ2PS VCVTSD2USI VCVTSS2USI
    VCVTTPD2QQ VCVTTPD2UDQ VCVTTPD2UQQ VCVTTPS2QQ VCVTTPS2UDQ VCVTTPS2UQQ
    VCVTTSD2USI VCVTTSS2USI VCVTUDQ2PD VCVTUDQ2PS VCVTUQQ2PD VCVTUQQ2PS
    VCVTUSI2SD VCVTUSI2SS VDBPSADBW VEXP2PD VEXP2PS VEXPANDPD VEXPANDPS
    VEXTRACTF128 VEXTRACTF32X4 VEXTRACTF64X4 VEXTRACTI128 VEXTRACTI32X4 VEXTRACTI64X4
    VFPCLASSPD VFPCLASSPS VFPCLASSSD VFPCLASSSS VGETEXPPD VGETEXPPS VGETEXPSD
    VGETEXPSS VGETMANTPD VGETMANTPS VGETMANTSD VGETMANTSS VINSERTF128 VINSERTI128
    VMASKMOVPD VMASKMOVPS VMOVDQA32 VMOVDQA64 VMOVDQU16 VMOVDQU32 VMOVDQU64 VMOVDQU8
    VPANDD VPANDND VPANDNQ VPANDQ VPBLENDD VPBLENDMB VPBLENDMD VPBLENDMQ VPBLENDMW
    VPBROADCASTB VPBROADCASTD VPBROADCASTMB2Q VPBROADCASTMW2D VPBROADCASTQ VPBROADCASTW
    VPCMPB VPCMPD VPCMPQ VPCMPUB VPCMPUD VPCMPUQ VPCMPUW VPCMPW VPCOMPRESSD VPCOMPRESSQ
    VPCONFLICTD VPCONFLICTQ VPERM2F128 VPERM2I128 VPERMD VPERMILPD VPERMILPS VPERMPD
    VPERMPS VPERMQ VPERMW VPEXPANDD VPEXPANDQ VPLZCNTD VPLZCNTQ VPMASKMOVD VPMASKMOVQ
    VPMAXUQ VPMINSQ VPMINUQ VPMOVB2M VPMOVD2M VPMOVDB VPMOVDW VPMOVM2B VPMOVM2D VPMOVM2Q
    VPMOVM2W VPMOVQ2M VPMOVQB VPMOVQD VPMOVQW VPMOVSDB VPMOVSDW VPMOVSQB VPMOVSQD VPMOVSQW
    VPMOVSWB VPMOVUSDB VPMOVUSDW VPMOVUSQB VPMOVUSQD VPMOVUSQW VPMOVUSWB VPMOVW2M VPMOVWB
    VPMULLQ VPORD VPORQ VPROLD VPROLQ VPROLVD VPROLVQ VPRORD VPRORQ VPRORVD VPRORVQ VPSLLVD
    VPSLLVQ VPSLLVW VPSRAQ VPSRAVD VPSRAVQ VPSRAVW VPSRLVD VPSRLVQ VPSRLVW VPTESTMB
    VPTESTMD VPTESTMQ VPTESTMW VPTESTNMB VPTESTNMD VPTESTNMQ VPTESTNMW VPXORD VPXORQ
    VRANGEPD VRANGEPS VRANGESD VRANGESS VRCP14PD VRCP14PS VRCP14SD VRCP14SS VRCP28PD
    VRCP28PS VRCP28SD VRCP28SS VREDUCEPD VREDUCEPS VREDUCESD VREDUCESS VRNDSCALEPD
    VRNDSCALEPS VRNDSCALESD VRNDSCALESS VRSQRT14PD VRSQRT14PS VRSQRT14SD VRSQRT14SS
    VRSQRT28PD VRSQRT28PS VRSQRT28SD VRSQRT28SS VSCALEFPD VSCALEFPS VSCALEFSD VSCALEFSS
    VSHUFF32X4 VSHUFF64X2 VSHUFI32X4 VSHUFI64X2
""".split())


# Vol. 2, SIMD Floating-Point Exceptions for each operation. The listed
# conversions can raise Invalid, Denormal, Precision or a range exception.
# Dword integer to binary64 is exact. RCPPS/SS and RSQRTPS/SS are
# approximations that ignore MXCSR and never raise SIMD exceptions.
_FP_STATUS = frozenset("""
    ADDPD ADDPS ADDSD ADDSS ADDSUBPD ADDSUBPS DIVPD DIVPS DIVSD DIVSS
    CMPPD CMPPS CMPSD CMPSS COMISD COMISS UCOMISD UCOMISS DPPD DPPS
    HADDPD HADDPS HSUBPD HSUBPS MAXPD MAXPS MAXSD MAXSS MINPD MINPS MINSD MINSS
    MULPD MULPS MULSD MULSS ROUNDPD ROUNDPS ROUNDSD ROUNDSS SQRTPD SQRTPS SQRTSD SQRTSS
    SUBPD SUBPS SUBSD SUBSS CVTDQ2PS CVTPD2DQ CVTPD2PI CVTPD2PS CVTPI2PS CVTPS2DQ
    CVTPS2PD CVTPS2PI CVTSD2SI CVTSD2SS CVTSI2SS CVTSS2SD CVTSS2SI CVTTPD2DQ
    CVTTPD2PI CVTTPS2DQ CVTTPS2PI CVTTSD2SI CVTTSS2SI CVTPD2QQ CVTPD2UDQ CVTPD2UQQ
    CVTPH2PS CVTPS2PH CVTPS2QQ CVTPS2UDQ CVTPS2UQQ CVTQQ2PD CVTQQ2PS CVTSD2USI
    CVTSS2USI CVTTPD2QQ CVTTPD2UDQ CVTTPD2UQQ CVTTPS2QQ CVTTPS2UDQ CVTTPS2UQQ
    CVTTSD2USI CVTTSS2USI CVTUDQ2PS CVTUQQ2PD CVTUQQ2PS CVTUSI2SS EXP2PD EXP2PS
""".split())


def _mxcsr(op: Operands) -> tuple[bool, bool]:
    """MXCSR control and sticky flags, SDM vol. 1 §10.2.3 and Table 15-4."""
    kind = op.name.removeprefix("V")
    if re.fullmatch("(FPCLASS|RCP14|RSQRT14)[PS][DS]", kind):
        return True, False  # DAZ and, for VRCP14, FTZ. No exceptions.
    if kind in {"CVTSI2SD", "CVTUSI2SD"}:
        if "m64" not in op.form and not op.args[-1].startswith("R"):
            return False, False
    elif kind not in _FP_STATUS and not re.fullmatch(
        r"(F(N?M)(ADD|SUB|ADDSUB|SUBADD)(132|213|231)|FIXUPIMM|GETEXP|GETMANT|"
        r"RANGE|RCP28|REDUCE|RNDSCALE|RSQRT28|SCALEF)[PS][DS]", kind,
    ):
        return False, False
    # Embedded rounding implies SAE. DAZ/FTZ can still affect FP operands.
    # The ER approximations ignore DAZ/FTZ. Converting an integer or
    # widening a half with SAE also has no remaining MXCSR dependency.
    if op.sae and (kind.startswith(("EXP2", "RCP28", "RSQRT28"))
                   or kind == "CVTPH2PS" or re.fullmatch("CVTU?(DQ|QQ|SI)2[PS][SD]", kind)):
        return False, False
    return True, not op.sae


def vector(op: Operands) -> tuple[set[str], set[str]]:
    reads, writes = _vector_data(op)
    # Vol. 3A Table 14-2 and §14.5.1. Even a source-only MM operand
    # resets TOP and marks all tags valid. CVTPI2PD/PS xmm,m64 do
    # neither. The selected operand matters, not the mm/m64 label.
    if any(re.fullmatch(r"MM[0-7]", arg) for arg in op.args):
        reads |= {"FPUControlWord", "FPUStatusWord"}
        writes |= {"FPUStatusWord", "FPUTagWord"}
    control, status = _mxcsr(op)
    if control:
        reads.add("MXCSR")
    if status:
        writes.add("MXCSR")
    return reads, writes


def _vector_data(op: Operands) -> tuple[set[str], set[str]]:
    name, args = op.name, op.args
    kind = name.removeprefix("V")
    if name in {"VZEROALL", "VZEROUPPER"}:
        return set(), registers("ZMM", 16 if op.wide else 8)
    if (kind in {"COMISD", "COMISS", "UCOMISD", "UCOMISS", "PTEST", "TESTPD", "TESTPS"}
            or re.fullmatch(r"K(?:OR)?TEST[BWDQ]", name)):
        return op.states(*args), {"flags"}
    if re.fullmatch("PCMP[EI]STR[IM]", kind):
        # Explicit lengths from EDX:EAX. The result is an index or a mask.
        source = op.states(*args)
        if "ESTR" in kind:
            source |= op.states("EAX", "EDX")
        return source, op.states("flags", "ECX" if kind.endswith("I") else "XMM0")
    if kind in {"MASKMOVDQU", "MASKMOVQ"}:
        return op.states(*args, "DI"), {"ram"}
    if re.fullmatch(r"V(?:P?SCATTER|GATHERPF[01]|SCATTERPF[01])[DQ](?:PS|PD|D|Q)", name):
        # Side effects on noncontiguous addresses, masks and partial faults
        # are opaque to this IR. See SDM §2.3.12 and VSCATTER* Operation.
        return set(tracked(op.bits)), set(tracked(op.bits))
    if re.fullmatch(r"VP?GATHER[DQ](?:PS|PD|D|Q)", name):
        # A fault can leave destinations and mask partially updated.
        if not op.wide and not op.evex and "GATHERQ" in name:
            # The IA-32 extension models these VEX operations as opaque.
            return set(tracked(op.bits)), set(tracked(op.bits))
        source = op.states(*args)
        mask = f"K{op.mask}" if op.evex else args[2]
        return source | op.states(mask), op.states(args[0], mask)
    if re.fullmatch(r"K(?:(?:ADD|ANDN?|MOV|NOT|OR|SHIFTL|SHIFTR|XNOR|XOR)[BWDQ]|UNPCK(?:BW|WD|DQ))", name):
        return op.states(*args[1:]), op.states(args[0])

    # FMA3, VPERMI2/T2, VFIXUPIMM and VPTERNLOG all consume the old
    # destination for data, independently of AVX-512 merge masking.
    destructive = name in _BINARY or bool(re.fullmatch(
        r"VF(?:NM|M)(?:ADD|SUB|ADDSUB|SUBADD)(?:132|213|231)(?:P[DS]|S[DS])"
        r"|VPERM[IT]2(?:D|Q|W|PS|PD)|VFIXUPIMM[PS][DS]|VPTERNLOG[DQ]", name,
    ))
    if not (destructive or kind in _BINARY or kind in _RESULT or name in _VECTOR_RESULT):
        raise ValueError(f"no SDM operation for {name} {args}")
    reads = op.states(*(args if destructive else args[1:]))
    writes = op.states(args[0])
    if name in {"BLENDVPD", "BLENDVPS", "PBLENDVB", "SHA256RNDS2"}:
        reads.add("ZMM0")
    if op.mask:
        reads.add(f"K{op.mask}")
        # Vol. 2A §2.6. EVEX merging preserves masked-off result elements.
        # Zero masking and mask destinations clear them. A masked store
        # skips disabled elements without loading them.
        if not op.zero and args[0] != "MEM" and not args[0].startswith("K"):
            reads |= writes
    return reads, writes
