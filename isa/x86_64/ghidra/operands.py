"""Correct operand selectors and missing state in Ghidra 12.2 x86 sources.

Run only on the temporary source copy in build.sh. Check replacement
counts so changes to the pinned input cannot silently drop a correction.
The references are to the matching Intel SDM vol. 2 Operand Encoding and
Operation tables. These tables feed static IR state, not an emulator.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import re
import sys


def patch(source: str, pattern: str, replacement: str | Callable[[re.Match[str]], str], count: int = 1) -> str:
    result, found = re.subn(pattern, replacement, source, flags=re.MULTILINE)
    if found != count:
        raise ValueError(f"expected {count} matches for {pattern!r}, got {found}")
    return result


def memory_widths(source: str) -> str:
    # BOUND reads both adjacent limits. A descriptor operand comprises
    # a 16-bit limit plus its full base in both operand-size forms.
    source = patch(source, r"^:BOUND Reg(16|32),[^}]+\}", lambda m:
                   m[0].replace("m" + m[1], "m" + str(2 * int(m[1]))), 2)
    source = patch(source, r"^m80:", 'm48: "fword ptr" Mem is Mem { export *:6 Mem; }\nm80:')
    source = patch(source, r"^:[LS][GI]DT (m16|m32|m64) [^}]+\}", lambda m:
                   m[0].replace(m[1], "m80" if m[1] == "m64" else "m48"), 12)
    # The memory alternative of SLDT and SMSW always stores m16, even
    # when the register alternative would zero-extend to 32 or 64 bits.
    source = patch(source, r"^:S(?:LDT|MSW) rm(?:32|64) [^}]+\}",
                   lambda m: m[0].replace("; rm", "; mod=3 & rm").replace("rm", "Rmr").replace(" ...", ""), 4)
    source = patch(source, r"^:S(?:LDT|MSW) rm16 [^}]+\}",
                   lambda m: m[0] + "\n" + m[0].replace("rm16", "m16").replace("opsize=0", "opsize!=0"), 2)
    # EXTRACTPS stores exactly one 32-bit element. The rm32 constructor
    # already handles zero-extension for the register form.
    source = patch(source, r"^:EXTRACTPS rm64,.*$", "")
    # LAR and LSL take r32/m16, PINSRB takes r32/m8.
    source = patch(source, r"^:(?:LAR|LSL) Reg(?:32|64),rm32 [^}]+\}", lambda m:
                   m[0].replace("; rm32 &", "; mod=3 & rm32 &").replace("rm32", "Rmr32").replace(" ...", "") + "\n" +
                   m[0].replace("rm32", "m16").replace("= m16 &", "= zext(m16) &")
                   .replace("zext( m16 & 0xffff00 )", "zext(m16) & 0xffff00"), 4)
    source = patch(source, r"^:PINSRB XmmReg, rm32,[^}]+\}", lambda m:
                   m[0].replace("... & rm32;", "& mod=3 & rm32;").replace("rm32", "Rmr32") + "\n" +
                   m[0].replace("rm32:1", "m8").replace("rm32", "m8"))
    # MOV Sreg, r/m64 uses the low selector of the indicated operand.
    source = patch(source, r"^:MOV Sreg,m16 .*", lambda m:
                   m[0] + "\n@ifdef IA64\n" + m[0].replace("m16", "m64")
                   .replace("is vexMode", "is $(LONGMODE_ON) & opsize=2 & vexMode")
                   .replace("Sreg = m64;", "Sreg = m64:2;") + "\n@endif")
    # An untyped *Mem hides the width of an otherwise precise store.
    def typed_store(match: re.Match[str]) -> str:
        target = {"PEXTRB": "m8", "PEXTRD": "m32", "PEXTRQ": "m64"}.get(
            match[1], "m64" if "Reg64" in match[0] else "m32",
        )
        return match[0].replace("*Mem", target).replace("Mem", target)

    return patch(source, r"^:(MOVNTI|MOVDIRI|PEXTR[BDQ]) Mem,[^}]+\}", typed_store, 7)


def system_move(match: re.Match[str]) -> str:
    """SDM vol. 2B pp. 4-40–44. MOV ignores Mod and the address size."""
    line = match[0]
    if "debugreg_x" in line:
        return ""  # REX.R is reserved for debug registers.
    if "creg_x" in line:
        return line.replace("& creg_x", "& creg_x & reg_opcode=0")  # CR8 only
    # The base constructors must not match reserved extended selectors.
    line = line.replace("vexMode=0", "vexMode=0 & rexRprefix=0")
    if "creg" in line:
        return line.replace("& creg ", "& creg & (reg_opcode=0 | reg_opcode=2 | reg_opcode=3 | reg_opcode=4) ")
    return line.replace("bit64=1 & ", "").replace(" & mod=3", "")


def vmx(source: str) -> str:
    """SDM 326019-079US §§26.5.6, 31.2–3. Keep status separate from data."""
    # NP excludes F2, F3 and 66, including repeated 66. With memory
    # operands the same group selects VMPTRLD, VMCLEAR or VMXON.
    source = patch(source, r"^(:VM(?:READ|WRITE|PTRLD|PTRST|FUNC) .*?vexMode=0)", r"\1 & legacyMandatory=0", 9)
    source = patch(source, r"^(:VMXON .*?)\$\(PRE_F3\)", r"\1mandover=2", 2)
    source = patch(source, r"^(:(?:INVEPT|INVVPID|VMCLEAR) .*?)\$\(PRE_66\)", r"\1mandover=1", 6)
    # The F3 0F C7 /7 and AMD 66/F2 0F 78/79 alternatives are register-only.
    source = patch(source, r"^(:RDPID .*; )reg_opcode=7", r"\1mod=3 & reg_opcode=7", 2)
    source = patch(source, r"^(:(?:EXTRQ|INSERTQ) .*; byte=0x7[89]; )", r"\1mod=3 & ", 4)
    # bit64 aliases addrsize. 67H still uses a full-width type register.
    source = patch(source, r"^(:INV(?:EPT|VPID) Reg64, .*) & bit64=1", r"\1", 2)
    # A result varnode avoids turning an explicit status or data result
    # into an opaque userop. CF represents the single IR flag space.
    source = patch(source, r"^(:INV(?:EPT|VPID) .*\{ )", r"\1CF = ", 4)
    source = patch(source, r"^define pcodeop vmread;", "define pcodeop vm_status;\n" + r"\g<0>")
    source = patch(source, r"^(:VMREAD .*\{ .*)\}", r"\1CF = vm_status(); }", 2)
    source = patch(source, r"^:VMWRITE .*", lambda m: m[0]
                   .replace(" & check_Reg32_dest ...", "").replace(" build check_Reg32_dest;", "")
                   .replace("{ vmwrite(", "{ CF = vmwrite("), 2)
    source = patch(source, r"vmptrst\(m64\);", "m64 = vmptrst(); CF = 0;", 2)
    return patch(source, r"vmfunc\(EAX\);", "local entry:8 = vmfunc(EAX, ECX);")


def mpx(source: str) -> str:
    """Intel SDM vol. 2A, BND* operand encoding and #UD conditions."""
    # No 16-bit addressing. Only BND0 through BND3 exist. REX.B may
    # extend a GPR, but never the second bounds register in BNDMOV.
    source = patch(source, r"^(:BND.*?vexMode=0)", r"\1 & addrsize!=0 & rexRprefix=0", 26)
    source = patch(source, r"^(:BND.*?byte=0x1[AB]; .*?)bnd1 ",
                   r"\1(reg_opcode_hb=0 & bnd1) ", 26)
    source = patch(source, r"^(:BNDMOV .*?)& bnd2 \{", r"\1& rexBprefix=0 & r_m<4 & bnd2 {", 4)
    # Separate memory forms from the register NOP encodings. Only the
    # unprefixed opcodes select the bounds table operations.
    source = patch(source, r"^(:BND.*Mem.*?)reg_opcode_hb=0", r"\1mod!=3 & reg_opcode_hb=0", 12)
    source = patch(source, r"^(:BND(?:LDX|STX).*?vexMode=0)", r"\1 & $(PRE_NO)", 4)
    source = patch(source, r"^(:BND(?:LDX|STX).*LONGMODE_ON.*?mod!=3)", r"\1 & (mod!=0 | r_m!=5)", 2)
    # Keep the non-SIB base separate from the SIB and RIP/EIP cases.
    source = patch(source, r"^(bndmk_addr64: .*?is mod=0) & Rmr64", r"\1 & r_m!=4 & r_m!=5 & Rmr64")
    # A zero disp8 must not select the indexed constructor for [base+0].
    return patch(source, r"^bndmk_addr64: \[Base64 \+ simm8_64\].*", r"""\g<0>
bndmk_addr64: [Base64] is mod=1 & r_m=4; rexXprefix=0 & index64=4 & Base64; simm8=0 { export Base64; }""")


def scalar(source: str) -> str:
    # SDM vol. 2A §2.7. A preceding 66H, F2H or F3H causes #UD for
    # every EVEX.pp value. AMX and NP constructors exclude these bytes
    # too. Record presence separately because Ghidra
    # toggles the operand-size bit on each 66H. REX already ends prefix
    # parsing. Segment and address-size overrides remain legal.
    source = patch(source, r"reservedHigh=\(48,63\)", "legacyMandatory=(48,48)\n  reservedHigh=(49,63)")
    # SDM vol. 2A §2.3.5.6. IA-32 ignores bit 3 of a used VEX.vvvv
    # selector in C4 encodings and imm8[7] for the /is4 blend mask.
    # Keep all four bits in the context, since
    # constructors with reserved vvvv must still check all of them.
    def vex_vector_aliases(match: re.Match[str]) -> str:
        fields, registers = match.groups()
        low = " ".join(registers.split()[:8])
        return f"@ifdef IA64\n{match[0]}\n@else\nattach variables [ {fields} ] [ {low} {low} ];\n@endif"

    source = patch(source, r"^(:\^instruction is .*over=0x(?:66|f[23])[^;]*; instruction +\[)",
                   r"\1 legacyMandatory=1;", 4)
    source = patch(source, r"mandover & byte=0x62;", "legacyMandatory=0 & byte=0x62;", 8)
    # SDM vol. 2A Table 2-42. EVEX.z requires a nonzero writemask.
    # Constrain the EVEX prefix itself, leaving IA-32 BOUND untouched.
    source = patch(source, r"evex_z & evex_lp", "(evex_z=0 | evex_aaa!=0) & evex_z & evex_lp", 8)
    source = vmx(source)
    # AMX uses a three-bit tile name in the low bits of inverted VEX.vvvv.
    source = patch(source, r"  vexVVVV_ZmmReg=", "  tileV=(26,28)\n  vexVVVV_ZmmReg=")
    # SDM vol. 2A Table 2-41. IA-32 ignores vvvv[3] on vector sources
    # and requires encoded V'=1. Only two groups of four registers exist.
    source = patch(source, r"  evexV5=", """@ifdef IA64
  quadBase=(24,26)
@else
  quadBase=(26,26)
  gfSource=(26,28)
@endif
  evexV5=""")
    source = patch(source, r"^attach variables \[ vexVVVV_ZmmReg \]", r"""@ifdef IA64
@define EVEX_VECTOR_SOURCE "vexMode=2"
@else
@define EVEX_VECTOR_SOURCE "vexMode=2 & evexVp=0"
attach variables [ gfSource ] [ ZMM0 ZMM1 ZMM2 ZMM3 ZMM4 ZMM5 ZMM6 ZMM7 ];
@endif
\g<0>""")
    source = patch(source, r"^attach variables \[ (vexVVVV_[XYZ]mmReg[^]]*) \] \[ ([^]]+) \];",
                   vex_vector_aliases, 3)
    source = patch(source, r"^(attach variables \[ vexVVVV_r32 \] \[ EAX +ECX +EDX +EBX +ESP +EBP +ESI +EDI) +(?:_ +){7}_ \];",
                   r"\1 EAX ECX EDX EBX ESP EBP ESI EDI ];")
    # ENQCMD/ENQCMDS use the address size for both operands. REX.W
    # and the operand-size attribute do not select the destination width.
    def enqueue(match: re.Match[str]) -> str:
        line, name, size = match[0], *match.groups()
        prefix = "mandover=4" if name == "ENQCMD" else "mandover=2"
        line = line.replace("$(PRE_F2)" if name == "ENQCMD" else "$(PRE_F3)",
                            f"lockprefx=0 & vexMode=0 & {prefix}")
        line = line.replace("opsize=1", "addrsize=1").replace("opsize=2", "addrsize=2")
        if size == "32":
            return line + "\n" + line.replace("Reg32", "Reg16").replace("addrsize=1", "addrsize=0")
        return line

    source = patch(source, r"^:(ENQCMDS?) Reg(32|64), m512 .*", enqueue, 4)
    source = patch(source, r"^define token modrm \(8\)", r"\g<0>\n  tileD=(3,5) tileM=(0,2)")
    # SDM MOVDIRI. The default in both modes is m32, with REX.W
    # promoting the transfer to m64. No register destination exists.
    source = patch(source, r"^(:MOVDIRI Mem,Reg32 .*is )\$\(LONGMODE_OFF\)", r"\1rexWprefix=0")
    source = patch(source, r"^(:MOVDIRI .*is .*?vexMode=0)", r"\1 & legacyMandatory=0", 2)
    # CMPXCHG8B/16B require memory. MOV cannot load CS, though 8C /1
    # may still read it. Apply before widening the REX.W memory form.
    source = patch(source, r"^:bad_CMPXCHG8B [^}]+\}", "")
    source = patch(source, r"^(:MOV Sreg,[^;]+; [^{]+)Sreg", r"\1(reg_opcode<6 & reg_opcode!=1 & Sreg)", 4)
    source = patch(source, r"^(:MOV \w+,Sreg[^;]+; [^{]+)Sreg", r"\1(reg_opcode<6 & Sreg)", 4)
    source = patch(source, r"^:MOV .*; byte=0x2[0-3];.*$", system_move, 12)
    # DR4 and DR5 access DR6 and DR7 when CR4.DE is clear. The backend
    # also records the dependency on CR4 and preserves the possible #UD PC.
    source = patch(source, r"^(attach variables \[ debugreg \].*) DR4 DR5 ", r"\1 DR6 DR7 ")
    # INVPCID type = ModR/M.reg. Mode selects its width, independently
    # of the address size used for the descriptor (including 67H).
    source = patch(source, r"^:INVPCID .*$", lambda m: re.sub(r"\br(32|64)\b", r"Reg\1", m[0])
                   .replace("addrsize=1", "$(LONGMODE_OFF)").replace("addrsize=2 & ", ""), 2)
    # F3 selects CLUI in long mode. UIF is outside the IR, like the
    # hidden cache state of WBNOINVD. Preserve its ordering in the ISA.
    source = patch(source, r"^(:RDPKRU +is vexMode=0)", r"\1 & prefix_f3=0")
    source = patch(source, r"^(:CLUI +is .*?)\$\(PRE_F3\)(.*)\{ clearui\(\); \}", r"\1vexMode=0 & mandover=2\2{}")
    source = patch(source, r"^(:WRMSRNS +is .*?)\$\(PRE_NO\)", r"\1legacyMandatory=0")
    # Both the tested register and memory bounds participate in #BR.
    source = patch(source, r"^:BOUND Reg16", r"define pcodeop bound_check;\n:BOUND Reg16")
    source = patch(source, r"^(:BOUND Reg(\d+).*)\{ \}",
                   r"\1{ local valid:1 = bound_check(Reg\2, m\2); }", 2)
    # Read descriptor and segment state, and the implicit input to RDPKRU.
    for function, register in (
        ("GlobalDescriptorTableRegister", "GDTR"), ("InterruptDescriptorTableRegister", "IDTR"),
        ("LocalDescriptorTableRegister", "LDTR"), ("TaskRegister", "TR"),
    ):
        source = patch(source, rf"{function}\(\);", f"{function}({register});", 3)
    source = patch(source, r"readfsbase\(\);", "readfsbase(FS_OFFSET);", 2)
    source = patch(source, r"readgsbase\(\);", "readgsbase(GS_OFFSET);", 2)
    source = patch(source, r"rdpkru_u32\(\);", "rdpkru_u32(ECX); EDX = 0;")
    # Vol. 1 §8.1.8, FLD ST(i) and FUCOM ST(1) both record FIP.
    source = patch(source, r"^(:FLD freg.*\{)", r"\1 FPUInstructionPointer = inst_start;")
    source = patch(source, r"^(:FUCOM +is .*\n\{)", r"\1 FPUInstructionPointer = inst_start;")
    # F[N]STENV masks all exceptions after the store.
    source = patch(source, r"^(:FN?STENV [^}]+)\}", r"\1  FPUControlWord = FPUControlWord | 0x3f;\n}", 2)
    # FINCSTP, like FDECSTP, clears C1.
    source = patch(source, r"^(:FINCSTP [^}]+)\}", r"\1  FPUStatusWord = FPUStatusWord & 0xfdff; C1 = 0;\n}")
    # A push replaces the bottom of the stack. A rotation through old
    # ST(7), followed by an unconditional ST(0) write, adds a false input.
    source = patch(source, r"fdec\(\);\s*ST0 = ([^;]+);", r"local loaded:10 = \1; fpushv(loaded);", 6)
    # SDM vol. 2B MOVDQ2Q. ModR/M.reg selects MM, r/m selects XMM.
    # The reverse transfer, PEXTRW 0F C5 and MASKMOVDQU likewise
    # require register operands. PEXTRW 0F 3A 15 can store to memory.
    source = patch(source, r"^:MOVDQ2Q .*", lambda m:
                   m[0].replace("mmxreg2", "mmxreg1").replace("XmmReg1", "XmmReg2"))
    source = patch(source, r"^(:(?:MOVDQ2Q|MOVQ2DQ|PEXTRW|MASKMOVDQU) .*byte=0x(?:D6|C5|F7)(?: & maskMovDI)?;) ",
                   r"\1 mod=3 & ", 5)
    # SDM vol. 2 Operand Encoding marks operand 1 write-only here.
    # Scalar SSE results leave the lanes above the low element untouched.
    unary = (r"lddqu|movntdqa|movdq2q|movmskp[ds]|pabs[bdw]|pmov[sz]x\w+|"
             r"pshuf(?:hw|lw|w)|rcp[ps]s|round[ps][ds]|rsqrt[ps]s|sqrtp[ds]")
    source = patch(source, rf"(\b(\w+)\s*=\s*(?:{unary})\()\s*\2,\s*", r"\1", 64)
    source = patch(source, r"\b(XmmReg1?) = ((?:rcpss|rsqrtss|roundss)\()", r"\1[0,32] = \2", 6)
    source = patch(source, r"\b(XmmReg1?) = (roundsd\()", r"\1[0,64] = \2", 2)
    # In the destructive interleaves the low half of operand 1 supplies
    # the first result element even when its lane happens to stay put.
    source = patch(source, r"^:(?:PUNPCKLDQ +mmxreg|PUNPCKLQDQ |UNPCKLPD )[^}]+",
                   lambda m: re.sub(r"#\s+([^;]+;) superfluous", r"    \1", m[0]), 6)
    return memory_widths(source)


def avx(source: str) -> str:
    source = patch(source, r"vstmxcsr_avx\(  \);", "MXCSR;")
    # Only 0F 3A 15 selects its destination from r/m. 0F C5 uses reg.
    source = patch(source, r"^:VPEXTRW Reg32, XmmReg1,[^}]+",
                   lambda m: m[0].replace("Reg32", "Rmr32"))
    # Both paths define the complete result. Keep the intermediate lanes
    # local so the join cannot be mistaken for a read of the old destination.
    source = patch(source, r"^:VINSERTF128 [^}]+", lambda m: m[0]
                   .replace("local ext:1", "local result:32;\n\tlocal ext:1")
                   .replace("YmmReg1[", "result[").replace("zext(YmmReg1)", "zext(result)"))
    # XmmReg2_m64 exports a temporary in the memory form. Write m64
    # directly so this is a store, preserving the register alternative.
    return patch(source, r"^:VCVTPS2PH XmmReg2_m64,[^}]+\}",
                 lambda m: m[0].replace("XmmReg2_m64", "m64") + "\n" +
                 m[0].replace("XmmReg2_m64", "XmmReg2")
                 .replace("XmmReg1 ... & XmmReg2", "XmmReg1 & mod=3 & XmmReg2"))


def broadcast(match: re.Match[str]) -> str:
    # 0F38 7A-7C require a GPR source in r/m. Only Q uses a 64-bit source.
    body, kind = match[0], match[1]
    reg = "Rmr64" if kind == "Q" else "Rmr32"
    body = body.replace("  is ", f", {reg} is ").replace("\n[", f" & mod=3 & {reg}\n[")
    body = body.replace("(  )", f"( {reg} )")
    return body.replace("local tmp:16 =", "XmmMask = XmmReg1;\n\tXmmResult =").replace("zext(tmp)", "zext(XmmResult)")


def masked_move(match: re.Match[str]) -> str:
    # A masked store-direction encoding may have a register destination.
    # Carry the previous destination into merge masking, just as on loads.
    prefix, dest, name, src = match.groups()
    return (f"{prefix}\t{name}Result = {src};\n\t{name}Mask = {dest};\n"
            f"\tbuild {prefix.split('^')[1].split(',')[0]};\n\t{dest} = {name}Result;\n}}")


def masked_store(source: str, count: int) -> str:
    # The memory alternative must lose to its register twin on mod=3
    # before selecting the memory subtable. Otherwise the added EVEX.z
    # test can hide the register constructor in the decision tree.
    return patch(source, r"^(:\S+ m\d+.*OpMask.* is )(\$\(EVEX_.*; byte=0x..; )",
                 r"\1evexZ=0 & \2mod!=3 ... & ", count)


def evex_fields(source: str, unused: int, moves: int) -> str:
    # SDM vol. 2A p. 3-4. The context stores inverted V'/vvvv. VSIB
    # uses V' to extend the index even when vvvv is reserved.
    source = patch(source, r"^(:(?!VP?(?:GATHER|SCATTER))\S+ (?!.*(?:evexV|vexVVVV)).* is "
                   r"\$\(EVEX_NONE\) & )", r"\1evexV5=0 & ", unused)
    # Data movement has no embedded broadcast, rounding or SAE.
    return patch(source, r"^(:V(?:MOV|P?COMPRESS|P?EXPAND|PMOV)\S* .* is \$\(EVEX_NONE\) & )",
                 r"\1evexB=0 & ", moves)


def evex(source: str) -> str:
    source = evex_fields(source, 622, 234)
    source = patch(source, r"^(:VMOVS[HSD] XmmReg1\^XmmOpMask, m\d+ +is .*; byte=0x10; )",
                   r"\1mod!=3 ... & ", 3)
    # SDM vol. 2A Table 2-42. A constructor with no OpMask operand
    # reserves aaa. A mask result or memory destination cannot zero.
    source = patch(source, r"^(:\S+ (?!.*OpMask).* is )(?=\$\(EVEX_)", r"\1evexAAA=0 & ", 146)
    source = patch(source, r"^(:\S+ KReg_reg.*OpMask.* is )(?=\$\(EVEX_)", r"\1evexZ=0 & ", 99)
    # Both "m128^XmmOpMask" and "m512 ZmmOpMask" occur in this file.
    source = masked_store(source, 49)
    # A store-direction r/m operand can still zero a register result.
    source = patch(source, r"^(:\S+ [XYZ]mmReg2_m\d+\^.* is .*; byte=0x..; )",
                   r"\1((mod!=3 & evexZ=0) | mod=3) ... & ", 22)
    for kind, width in (("d", 64), ("s", 32)):
        # Both inputs of VCOMIS[S/D] are read. The sole result is flags.
        source = patch(source, rf"local tmp:16 = vcomis{kind}_avx512f\([^)]+\);\n\s+ZmmReg1 = zext\(tmp\);",
                       f"fucompe(XmmReg1[0,{width}], XmmReg2_m{width}[0,{width}]);")
    source = patch(source, r"^:VMOVSD XmmReg2\^[^}]+", lambda m: m[0].replace("ZmmReg1", "ZmmReg2"))
    source = patch(source, r"^:VMOVSD m64\^[^}]+", lambda m: m[0]
                   .replace("local tmp:8 = m64;", "local tmp:8 = XmmResult[0,64];")
                   .replace("XmmMask = XmmReg1;", "XmmMask = zext(m64);"))
    source = patch(source, r"^:VMOVSH m16\^[^}]+", lambda m: m[0]
                   .replace("local mask = m16;", "XmmMask = zext(m16);")
                   .replace(", mask);", ", XmmMask[0,16]);"))
    source = patch(source, r"(vexp2p[sd]_avx512er\() ZmmReg1,", r"\1", 2)
    # The first table is a real input even when EVEX.z disables merging.
    source = patch(source, r"(vpermt2pd_avx512f\() evexV5_([XYZ]mm)Reg,",
                   r"\1 \2Reg1, evexV5_\2Reg,", 3)
    source = patch(source, r"vexpandps_avx512vl\( YmmReg2_m256 \)", "vexpandps_avx512vl(YmmReg2_m256, YmmOpMask)")
    source = patch(source, r"^:VPBROADCAST([BWDQ]) .+OpMask\d+  is .*byte=0x7[ABC];[^}]+", broadcast, 12)
    source = patch(source, r"^(:VPCOMPRESS[BW] ([XYZ]mm)Reg2\^[^}]+\{\n)"
                   r"(\s+\2Result = vpcompress[bw]_avx512_vbmi2\( \2Reg1, \2OpMask) \);",
                   r"\1\t\2Mask = \2Reg2;\n\3, \2Mask );", 6)
    source = patch(source, r"^:VPCOMPRESS[DQ] [XY]mmReg2\^[^}]+",
                   lambda m: re.sub(r"mmMask = ([XY])mmReg1", r"mmMask = \1mmReg2",
                                    m[0].replace("mmReg2 = vpcompress", "mmResult = vpcompress")), 4)
    return patch(source, r"^(:VMOVDQ[AU]\d+ .*byte=0x7F;[^{]+\{\n)\s+(([XYZ]mm)Reg2_m\d+) = \w+\( (\w+) \);\n\}",
                 masked_move, 18)


def cet(source: str) -> str:
    # RDSSP has priority over the generic 0F 1E NOP. With shadow
    # stacks disabled the old destination survives. RDSSP and INCSSP
    # both require a register, extended by REX.B.
    source = patch(source, r"^:RDSSPD r32 is vexMode=0",
                   r"define pcodeop read_ssp;\n:RDSSPD r32 is vexMode=0 & (opsize=0 | opsize=1)")
    source = patch(source, r"^(:INCSSP[DQ] .+; )reg_opcode=5", r"\1mod=3 & reg_opcode=5", 2)
    source = patch(source, r"^:(?:RD|INC)SSP[DQ] r(32|64) [^}]+\}",
                   lambda m: m[0].replace("r" + m[1], "Rmr" + m[1]), 4)
    source = patch(source, r"(Rmr(?:32|64)) = SSP(?::4)?;", r"\1 = read_ssp(CR4, SSP, \1);", 2)
    # Token operations read CR4.CET. Only RSTORSSP and SAVEPREVSSP
    # consume the old SSP. Keep both sides of each explicit m64 update
    # and give the implicit operations a result instead of an opaque call.
    source = patch(source, r"^(:SAVEPREVSSP .*\{)[^}]+",
                   r"\1\n    SSP = ShadowStackPush8B(CR4, SSP, CF);\n")
    source = patch(source, r"^(:RSTORSSP .*\{)[^}]+",
                   r"define pcodeop previous_ssp;\n\1\n    local token:8 = m64;\n"
                   r"    m64 = previous_ssp(CR4, SSP);\n    SSP = (token - 8) & ~0x7;\n")
    source = patch(source, r"markShadowStackBusy\(IA32_PL0_SSP\)", "markShadowStackBusy(CR4, IA32_PL0_SSP)")
    source = patch(source, r"clearShadowStackBusy\(m64\);", "m64 = clearShadowStackBusy(CR4, m64);")
    # WRSS and WRUSS only write memory. The 66/F3 alternatives
    # to WRSS are ADCX and ADOX. CR4.CET controls the access.
    source = patch(source, r"^(:WRSS[DQ] .+vexMode=0)", r"\1 & legacyMandatory=0", 2)
    source = patch(source, r"^(:WRUSS[DQ] .+)\$\(PRE_66\)", r"\1mandover=1", 2)
    source = patch(source, r"^:WRU?SS[DQ] rm(32|64),[^}]+\}",
                   lambda m: m[0].replace("rm" + m[1], "m" + m[1]), 4)
    return patch(source, r"(writeTo(?:User)?ShadowStack)\((m\d+), (Reg\d+)\);",
                 r"\2 = \1(CR4, \3);", 4)


def gfni(source: str) -> str:
    # Only the affine transforms carry imm8. Legacy MULB keeps the
    # upper lanes. VEX/EVEX define the full parent register.
    def multiply(match: re.Match[str]) -> str:
        body = match[0].replace(", imm8 is", " is").replace("; imm8", "").replace(", imm8:1", "")
        if body.startswith(":GF"):
            return body.replace("\tZmmReg1 = zext(XmmReg1);", "")
        return body.replace("vgf2p8affineqb_avx", "vgf2p8mulb_avx")

    source = patch(source, r"^:V?GF2P8MULB .*imm8 is [^}]+", multiply, 3)
    source = patch(source, r"^(:VGF2P8MULB .* is )\$\(EVEX_NONE\) & \$\(E?VEX_L(128|256|512)\)",
                   lambda m: m[1] + "$(EVEX_VECTOR_SOURCE) & evexB=0 & evexL=" + {"128": "0", "256": "1", "512": "2"}[m[2]], 3)

    def vector_source(match: re.Match[str]) -> str:
        ia32 = patch(match[0], r"(?:vexVVVV|evexV5)_[XYZ]mmReg", "gfSource", 3)
        return f"@ifdef IA64\n{match[0]}\n@else\n{ia32}\n@endif"

    return patch(source, r"^:VGF2P8MULB [^}]+\}", vector_source, 5)


def main(directory: Path) -> None:
    # SDM §2.3.5.6. Match the complemented field only when the
    # constructor has no vvvv operand. Three-mask operations use vex1VVV.
    for file, count in (("avx", 139), ("avx_manual", 31), ("avx2", 31), ("avx2_manual", 1),
                        ("avx512_manual", 36), ("ia", 2), ("bmi2", 2)):
        path = directory / (file + ".sinc")
        path.write_text(patch(path.read_text(), r"^(:[^\n]*? is .*?\$\(VEX_NONE\))(?!.*VVV)",
                              r"\1 & vexVVVV=0", count))
    path = directory / "gfni.sinc"
    path.write_text(gfni(path.read_text()))
    for file, transform in (("ia", scalar), ("mpx", mpx), ("cet", cet), ("avx", avx), ("avx2", str), ("avx512", evex)):
        path = directory / (file + ".sinc")
        source = transform(path.read_text())
        if file in {"ia", "avx"}:
            # PCMP[E/I]STR[I/M] always clear AF and PF. Both alias flags.
            source = patch(source, r"^(:V?PCMP[EI]STR[IM] .*\{|\:V?PCMP[EI]STR[IM] .*\n\{)",
                           r"\1 AF = 0; PF = 0;", 12 if file == "ia" else 6)
        if file in {"avx", "avx2"}:
            source = patch(source, r"(vphsub(?:w|d|sw)_avx2?\() [XY]mmReg1,", r"\1", 3)
        path.write_text(source)
    path = directory / "bmi2.sinc"
    # PEXT r32 zero-extends the result, never the incoming register.
    path.write_text(patch(path.read_text(), r"build check_Reg32_dest;\n  Reg32 = resultTmp;",
                          r"Reg32 = resultTmp;\n  build check_Reg32_dest;"))
    path = directory / "rdrand.sinc"
    path.write_text(patch(path.read_text(), "check_Reg32_dest", "check_Rmr32_dest", 2))
    path = directory / "avx512_manual.sinc"
    source = patch(path.read_text(), r"KReg_reg\[0,32\] << imm8", "KReg_rm[0,32] << imm8")
    source = evex_fields(source, 114, 108)
    # The VPMOV* and VCVTPS2PH memory destinations also forbid zeroing.
    path.write_text(masked_store(source, 57))
    path = directory / "sgx.sinc"
    path.write_text(patch(path.read_text(), r"^(:ENCL[SUV] +is vexMode=0)",
                          r"\1 & $(PRE_NO) & legacyMandatory=0", 3))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
