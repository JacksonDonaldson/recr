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
        target = {"PEXTRB": "m8", "PEXTRD": "m32", "PEXTRQ": "m64",
                  "MOVNTI": "m64" if "Reg64" in match[0] else "m32"}[match[1]]
        return match[0].replace("*Mem", target).replace("Mem", target)

    return patch(source, r"^:(MOVNTI|PEXTR[BDQ]) Mem,[^}]+\}", typed_store, 5)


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


def scalar(source: str) -> str:
    # SDM vol. 2A §2.7. A preceding 66H, F2H or F3H causes #UD for
    # every EVEX.pp value. Record presence separately because Ghidra
    # toggles the operand-size bit on each 66H. REX already ends prefix
    # parsing. Segment and address-size overrides remain legal.
    source = patch(source, r"reservedHigh=\(48,63\)", "legacyBeforeEVEX=(48,48)\n  reservedHigh=(49,63)")
    source = patch(source, r"^(:\^instruction is .*over=0x(?:66|f[23])[^;]*; instruction +\[)",
                   r"\1 legacyBeforeEVEX=1;", 4)
    source = patch(source, r"mandover & byte=0x62;", "legacyBeforeEVEX=0 & byte=0x62;", 8)
    source = patch(source, r"^:MOV .*; byte=0x2[0-3];.*$", system_move, 12)
    # DR4 and DR5 access DR6 and DR7 when CR4.DE is clear. The backend
    # also records the dependency on CR4 and preserves the possible #UD PC.
    source = patch(source, r"^(attach variables \[ debugreg \].*) DR4 DR5 ", r"\1 DR6 DR7 ")
    # INVPCID type = ModR/M.reg, not the r/m field used for the descriptor.
    source = patch(source, r"^:INVPCID .*$", lambda m: re.sub(r"\br(32|64)\b", r"Reg\1", m[0]), 2)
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


def evex(source: str) -> str:
    for kind, width in (("d", 64), ("s", 32)):
        # Both inputs of VCOMIS[S/D] are read. The sole result is flags.
        source = patch(source, rf"local tmp:16 = vcomis{kind}_avx512f\([^)]+\);\n\s+ZmmReg1 = zext\(tmp\);",
                       f"fucompe(XmmReg1[0,{width}], XmmReg2_m{width}[0,{width}]);")
    source = patch(source, r"^:VMOVSD XmmReg2\^[^}]+", lambda m: m[0].replace("ZmmReg1", "ZmmReg2"))
    source = patch(source, r"^:VMOVSD m64\^[^}]+", lambda m: m[0]
                   .replace("local tmp:8 = m64;", "local tmp:8 = XmmResult[0,64];")
                   .replace("XmmMask = XmmReg1;", "XmmMask = zext(m64);"))
    source = patch(source, r"(vexp2p[sd]_avx512er\() ZmmReg1,", r"\1", 2)
    # The first table is a real input even when EVEX.z disables merging.
    source = patch(source, r"(vpermt2pd_avx512f\() evexV5_([XYZ]mm)Reg,",
                   r"\1 \2Reg1, evexV5_\2Reg,", 3)
    source = patch(source, r"vexpandps_avx512vl\( YmmReg2_m256 \)", "vexpandps_avx512vl(YmmReg2_m256, YmmOpMask)")
    source = patch(source, r"^:VPBROADCAST([BWDQ]) .+OpMask\d+  is .*byte=0x7[ABC];[^}]+", broadcast, 12)
    source = patch(source, r"^:VPCOMPRESS[DQ] [XY]mmReg2\^[^}]+",
                   lambda m: re.sub(r"mmMask = ([XY])mmReg1", r"mmMask = \1mmReg2",
                                    m[0].replace("mmReg2 = vpcompress", "mmResult = vpcompress")), 4)
    return patch(source, r"^(:VMOVDQ[AU]\d+ .*byte=0x7F;[^{]+\{\n)\s+(([XYZ]mm)Reg2_m\d+) = \w+\( (\w+) \);\n\}",
                 masked_move, 18)


def main(directory: Path) -> None:
    for file, transform in (("ia", scalar), ("avx", avx), ("avx2", str), ("avx512", evex)):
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
    path.write_text(patch(path.read_text(), r"KReg_reg\[0,32\] << imm8", "KReg_rm[0,32] << imm8"))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
