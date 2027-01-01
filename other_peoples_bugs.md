# External tool bugs affecting the test corpora

## Ghidra base and local builds

The base is [Ghidra 12.2](https://github.com/NationalSecurityAgency/ghidra/releases/tag/Ghidra_12.2_build).
Tests check the four original tables against the Intel SDM or RISC-V
manuals. Known upstream defects are strict expected failures, so an
unexpected pass also requires review. The decoder loads the separate
production tables below. The source wrappers include the corresponding
original top-level specifications.

| Stock table | Production table | Source and changes |
| --- | --- | --- |
| `x86.sla` | `ia32.sla` | [IA-32](isa/x86_64/ghidra/ia32.slaspec), [121 additions](#ghidra-122-ia-32-constructors) and [shared changes](#ghidra-122-x86-changes-shared-by-both-modes) |
| `x86-64.sla` | `intel64.sla` | [Intel 64](isa/x86_64/ghidra/intel64.slaspec) and [shared changes](#ghidra-122-x86-changes-shared-by-both-modes) |
| `riscv.ilp32d.sla` | `rv32.sla` | [RV32](isa/riscv/ghidra/rv32.slaspec) and [fences](#fence-encodings) |
| `riscv.lp64d.sla` | `rv64.sla` | [RV64](isa/riscv/ghidra/rv64.slaspec) and [fences](#fence-encodings) |

The [EVEX immediate correction](#ghidra-122-sleigh-missing-evex-immediate),
[x86 interpretation and relocation checks](#x86-runtime-checks) and
[RISC-V state and control-flow corrections](#state-and-control-flow)
run in Python after loading the tables. Rebuilding the tables alone
does not apply those corrections.

## Ghidra 12.2 IA-32 constructors

The [local IA-32 source](isa/x86_64/ghidra/ia32.slaspec) includes the stock
`x86.slaspec` and adds the following constructors. The [Intel inventory
tests](test/isa/test_x86_manual.py) assemble and decode all 121 affected
rows. Separate strict expected failures exercise the same bytes against
the unmodified `x86.sla`.

| Stock source | IA-32 addition | Example bytes |
| --- | --- | --- |
| `fma.sinc` included only for x86-64 | Include the same 96 VEX FMA forms with VEX enabled and LOCK disabled | VFMADD132PD `c4 e2 e9 98 cb` |
| `clwb.sinc` long-mode guard | CLFLUSHOPT with a memory operand | `66 0f ae 3b` |
| `avx2_manual.sinc` long-mode guard | Both vector lengths of VEX VGATHERQPS, VGATHERQPD, VPGATHERQD and VPGATHERQQ | VGATHERQPD `c4 e2 e9 93 0c db` |
| `avx512.sinc` long-mode guard | All three lengths of EVEX VSCATTERQPS, VSCATTERQPD, VPSCATTERQD and VPSCATTERQQ | VPSCATTERQQ `62 f2 fd 09 a1 0c db` |
| `avx512.sinc` long-mode guard | EVEX VSCATTERPF0QPS, VSCATTERPF0QPD, VSCATTERPF1QPS and VSCATTERPF1QPD | VSCATTERPF0QPS `62 f2 7d 49 c7 2c db` |

A 64-bit VSIB index element can contribute to a 32-bit effective address.
The new gather and scatter constructors use Ghidra's 32-bit VSIB tables.
The new VEX forms restrict register selectors to 0–7. Gather requires
distinct destination, mask and index registers. Scatter requires a nonzero
mask, zero EVEX.b and EVEX.z, and reserved vvvv. IA-32 ignores V′, R′
and B for these VSIB addresses (Intel SDM vol. 2A Tables 2-32 and 2-39). These memory
operations and CLFLUSHOPT use a resultless P-code userop. This conservatively
marks all tracked state as read and written. They retain an ordering
barrier while remaining relocatable. FMA retains the original P-code.

The stock IA-32 tables also lack JMP FF /4 for a 16-bit address with a
32-bit destination. `67 ff 23` must load the jump target from [BP+DI]
(SDM vol. 2A Table 2-1 and JMP). Stock INC consumed the same bytes.

## Ghidra 12.2 x86 changes shared by both modes

[The rebuild script](isa/x86_64/ghidra/build.sh) copies stock language
sources to a temporary directory. It applies the patches below before
compiling [IA-32](isa/x86_64/ghidra/ia32.slaspec) and
[Intel 64](isa/x86_64/ghidra/intel64.slaspec).

- Stock SLEIGH can consume an incomplete x87 instruction after WAIT.
  For `9b dd b4`, FSAVE is missing its SIB and disp32. The first byte
  still encodes WAIT. In IA-32, `67 9b dd b4 24 f8 ff ff ff` consumes
  six bytes in stock SLEIGH. It should consume the two-byte WAIT followed
  by a seven-byte FNSAVE with the default address size. See Intel SDM
  vol. 2A §2.1.1 and FSAVE/FNSAVE, and vol. 2C WAIT/FWAIT. The
  [scalar resolver](isa/sleigher/x86_sleigher.py) handles these
  boundaries for FCLEX, FINIT, FSAVE, FSTCW, FSTENV and FSTSW. The
  [paired tests](test/isa/test_x86_sleigh.py) exercise stock and
  packaged resolution. The [device tests](test/gpu/test_gpu_decode.py)
  check scans that delegate the same constructors to the CPU.
- Stock `ia.sinc` lets a preceding 66H supply the mandatory prefix of
  [VPCOMPRESSB](https://cdrdv2-public.intel.com/782156/325383-sdm-vol-2abcd.pdf#page=1921)
  in `66 62 f2 7c 08 63 03` and VPACKSSWB in `66 62 f1 7c 08 63 c1`.
  Both require pp=01 inside EVEX. [Intel SDM vol. 2A Tables 2-49
  and 2-50](https://cdrdv2-public.intel.com/789575/253666-sdm-vol-2a.pdf#page=92)
  require #UD for a preceding 66H, F2H, F3H or REX. REX already ends
  prefix parsing in long mode. The [local rules](isa/x86_64/ghidra/operands.py)
  record the presence of the other three prefixes separately, so even
  repeated 66H bytes cannot cancel. The [EVEX tests](test/isa/test_x86_evex.py)
  and [device tests](test/gpu/test_manual_flows.py) also check all four
  pp values with legal 67H, FS and GS overrides in both modes.
- Stock accepts `62 f1 7c 88 58 c1` as VADDPS even though EVEX.z is set
  and EVEX.aaa is zero. [SDM vol. 2A Table 2-42](https://cdrdv2-public.intel.com/843847/253666-sdm-vol-2a-dec-24.pdf#page=74)
  requires #UD. The shared prefix enforces this rule. Per-instruction
  rules also reject unsupported masks and zeroing of memory or opmask
  results. The tests include register and memory forms of store opcodes.
- Stock Ghidra 12.2 accepts `62 f2 6d 09 63 c1` with an unused vvvv field
  and `62 f2 7d 19 63 c1` with EVEX.b set. The valid VPCOMPRESSB encoding
  `62 f2 7d 09 63 c1` also needs the old XMM1 for merging. VMOVSH
  `62 f5 7e 09 11 03` stores the enabled element without reading memory.
  See [Intel SDM 325383-064US, p. 3-4 and Table 2-35](https://kib.kiev.ua/x86docs/Intel/SDMs/325383-064.pdf)
  for the reserved fields and the [paired specification tests](test/isa/test_x86_sleigh.py)
  for the original and rebuilt tables. The memory-only patterns check
  ModR/M before selecting operands so the register alternatives stay reachable.
- The generic NOP patterns cover 0F 18–1F. They win over PREFETCHNTA
  and PREFETCHT0/T1/T2 in both modes and over the MPX constructors
  in long mode. For example, `0f 18 0b` is PREFETCHT0 and
  `66 0f 1b 13` stores BND2 to [RBX] in long mode. The stock NOP
  has no memory write. Removing 18, 1A and 1B from the generic
  patterns lets the specific constructors determine the effects.
  [Register hints](isa/x86_64/ghidra/hints.sinc) keep the previous NOP
  behavior of 0F 18 register forms and the long-mode 0F 1A, 0F 1B
  and F3 0F 1B register forms where the specific instructions need memory.
- The bounds register tables in `ia.sinc` leave slots 4–7 unnamed.
  The stock `mpx.sinc` constructors still match those slots. For example,
  `66 0f 1a 23` selects register 4 in ModRM.reg and `66 0f 1a df` selects
  register 7 in ModRM.r/m. The local rules constrain ModRM.reg to BND0–3
  and apply the same limit to ModRM.r/m only on register BNDMOV forms.
  BNDCL `f3 0f 1a df` can still compare BND3 with EDI or RDI.
  The memory-only constructors explicitly require ModRM.mod ≠ 3 so the
  long-mode register hints still resolve. BNDLDX and BNDSTX additionally
  require no mandatory prefix. This distinguishes BNDLDX `0f 1a 1b` from
  BNDMOV `66 0f 1a 1b` and BNDCL `f3 0f 1a 1b`.
  The [operand tests](test/isa/test_x86_manual.py) check both fields,
  including strict expected failures against stock IA-32.
  The [outliner tests](test/optimizers/test_outliner.py) also guard
  against adding a transfer that clears bounds registers or biasing
  the displacement of `f3 0f 1b 4c 24 08`. BNDMK takes its lower bound
  directly from ESP or RSP and its upper bound from the effective address.
- The MOV rules in `ia.sinc` accept reserved control and debug registers.
  Examples include CR1 `0f 20 c8`, CR5 `0f 22 e8`, CR9 `44 0f 20 c8`
  and DR8 `44 0f 23 c0`. The 64-bit rules reject legal register transfers
  `0f 23 04` and `67 0f 21 c0` based on Mod or address size. Both modes
  treat DR4 and DR5 as independent registers in `0f 21 e0` and `0f 21 e8`.
  SDM vol. 2B pp. 4-40–44 gives the valid selectors, ignores Mod and
  makes DR4 and DR5 aliases when CR4.DE is clear. The
  [stock and packaged tests](test/isa/test_x86_sleigh.py) check each rule.
- In `ia.sinc`, `bit64` overlaps the high bit of `addrsize`. A 67H prefix
  clears it while the CPU stays in long mode. Stock rejects `BLSI EAX,[ESP+16]`
  (`67 c4 e2 78 f3 9c 24 10 00 00 00`) and `MOVSXD RAX,[EBP+16]`
  (`67 48 63 85 10 00 00 00`). The first error also affects
  BLSMSK, BLSR and MULX with a 32-bit VEX destination. The
  [Intel 64 rules](isa/x86_64/ghidra/intel64.slaspec) add the
  32-bit address cases for these instructions and for MOVSXD with a
  32- or 64-bit destination. They cover memory operands only. [SDM vol. 2A
  §2.1.1](https://cdrdv2-public.intel.com/843829/325383-sdm-vol-2abcd-dec-24.pdf#page=32)
  marks 67H on these register-only forms as reserved. IA-32 retains ARPL at
  63 /r. See [SDM vol. 2A Tables 2-28 and 2-29](https://cdrdv2-public.intel.com/843829/325383-sdm-vol-2abcd-dec-24.pdf#page=65)
  and [vol. 2B MOVSXD](https://cdrdv2-public.intel.com/774492/325383-sdm-vol-2abcd.pdf#page=860).
  [Memory tests](test/isa/test_x86_memory.py) cover ESP and EBP with
  and without FS or GS and check the displacement when moving an
  EIP-relative operand.
- Stock also omits the 16-bit MOVSXD form in long mode. [SDM vol. 2B
  p. 4-124](https://cdrdv2-public.intel.com/774492/325383-sdm-vol-2abcd.pdf#page=860)
  discourages using MOVSXD without REX.W but defines `66 63 /r`. For example,
  `66 63 c1` copies CX into AX, preserving the upper bits of RAX, and
  `66 63 44 24 10` reads two bytes at RSP+16. The local constructors
  also cover EIP-relative `66 67 63 05 10 00 00 00`. REX.W takes precedence
  over 66H and selects a four-byte source with a 64-bit destination.
  [Paired tests](test/isa/test_x86_sleigh.py) check both operand widths.
  [Device tests](test/gpu/test_manual_flows.py) check instruction boundaries
  for all three widths, including the host fallback for 66H.
- The VERR and VERW userops omit the selector argument. Both `0f 00 23`
  and `0f 00 2b` should read memory through EBX or RBX and update ZF.
  Passing `rm16` to each userop also restores the register dependencies
  for `0f 00 e0` and `0f 00 e8`.
- The `lockable.sinc` INC memory constructors omit the opcode extension.
  The local tables constrain INC to /0 and reject `fe 38` and `ff 38`
  (reserved /7 in SDM vol. 2D Table A-6).
- Stock `ia.sinc` reverses the register fields of MOVDQ2Q. For
  `f2 0f d6 c1` the destination is MM0 and the source is XMM1
  (SDM 325383-064US vol. 2B p. 4-75, Operand Encoding). The
  [selector tests](test/isa/test_x86_mmx.py) follow vol. 2A §2.2.1.2
  and use REX.B to extend the r/m source to XMM9, despite the mention
  of REX.R in the MOVDQ2Q description. MOVQ2DQ uses REX.R for its
  XMM destination. Both require Mod=11B. Stock also accepts memory
  selectors for PEXTRW `0f c5`, PEXTRW `66 0f c5` and MASKMOVDQU
  `66 0f f7`. The latter's implicit memory destination leaves both
  explicit operands in registers. PEXTRW `66 0f 3a 15` permits a
  memory destination.

[Operand corrections](isa/x86_64/ghidra/operands.py) apply only to the
temporary copy. [Paired tests](test/isa/test_x86_sleigh.py) check the
packaged and stock tables against the same SDM Operand Encoding, Operation
and Flags Affected entries. The [NASM bytes](test/isa/manual/intel.bytes)
are indexed by table row and operand alternative. The following are
representative Ghidra 12.2 failures.

| Operation and bytes | Required effect missing or incorrect in stock P-code |
| --- | --- |
| GF2P8MULB `66 0f 38 cf c1`, VGF2P8MULB `c4 e2 71 cf c2`, `c4 e2 6d cf cb` | Stop after ModR/M. Stock consumes a spurious imm8, including a following RET. The affine opcode in map 0F 3A does have imm8 |
| VGF2P8MULB `62 f2 6d 58 cf cb`, `62 f2 6d 68 cf cb` | Reject EVEX.b and reserved vector length 11 |
| IA-32 VGF2P8MULB `62 f2 2d 48 cf cb`, `62 f2 6d 40 cf cb` | The first reads ZMM2. Reject the second because encoded V′ is zero |
| VZEROUPPER `c5 f0 77`, VZEROALL `c5 f4 77`, VMOVUPS `c5 f0 10 c1`, VMOVAPD `c5 f1 28 c1` | Reject an unused VEX.vvvv field with any bit clear |
| WBNOINVD `f3 0f 09`, CLUI `f3 0f 01 ee` | F3 distinguishes WBNOINVD from WBINVD and long-mode CLUI from RDPKRU. CLUI is unavailable in protected mode |
| INVPCID `67 66 0f 38 82 46 04`, WRMSRNS `0f 01 c6` | Accept both in IA-32, including the BP-relative descriptor |
| XSUSLDTRK `f2 0f 01 e8`, XRESLDTRK `f2 0f 01 e9`, V4FMADDPS `62 f2 5f 48 9a 03`, VP4DPWSSD `62 f2 5f 48 52 03` | Missing constructors in both modes. [NASM 3.02 and SDM checks](test/isa/manual/README.md#intel) cover the other Xeon Phi forms too |
| BOUND `62 03`, INVPCID `66 0f 38 82 44 24 10` | Read the bounds and index, or use ModR/M.reg for the invalidation type |
| BOUND `62 44 24 f8`, LGDT `0f 01 14 24`, SGDT `0f 01 04 24` | Count both bounds and both descriptor fields. LIDT and SIDT have the same 6-byte or 10-byte layout as LGDT and SGDT |
| SGDT `0f 01 03`, SIDT `0f 01 0b`, SLDT `66 0f 00 c0`, STR `66 0f 00 c8` | Read the corresponding descriptor register |
| SLDT `48 0f 00 44 24 f8`, SMSW `48 0f 01 64 24 f8`, EXTRACTPS `66 0f 3a 17 4c 24 f8 03` | Store m16, m16 and m32. The register alternative's size can overstate the actual overwrite |
| LAR `0f 02 44 24 f8`, LSL `48 0f 03 44 24 f8`, PINSRB `66 0f 3a 20 4c 24 f8 03` | Select m16 or m8 even with an r32 register alternative |
| MOV `48 8e 5c 24 f8`, MOVNTI `48 0f c3 44 24 f8`, PEXTRD `66 0f 3a 16 4c 24 f8 03` | Model the indicated r/m64 source, m64 store or m32 store. MOV loads only the low selector |
| RDFSBASE `f3 0f ae c0`, RDGSBASE `f3 48 0f ae c8`, RDPKRU `0f 01 ee` | Read FS/GS base or ECX. RDPKRU clears EDX |
| RDRAND `0f c7 f0`, PEXT `c4 e2 72 f5 03` | Zero-extend the actual result in EAX |
| FLD `d9 c1`, FUCOM `dd e1`, FNSTENV `d9 33`, FSTENV `9b d9 33` | Record FIP on the first two. Mask exceptions after saving the environment |
| FINCSTP `d9 f7`, FLD `d9 03` | Clear C1 or push without consuming old ST(7) |
| PCMPESTRI `66 0f 3a 61 ca 03`, VCOMISD `62 f1 fd 08 2f ca` | Update flags. VCOMISD reads both operands |
| MOVMSKPD `66 0f 50 c1`, PABSB `66 0f 38 1c ca`, VPHSUBD `c4 e2 69 06 cb` | Operand 1 is write-only. Similar extra inputs occurred in unary SSE, MMX and vector conversions |
| UNPCKLPD `66 0f 14 ca`, PUNPCKLQDQ `66 0f 6c ca` | Retain the input supplying the low element |
| KSHIFTLD `c4 e3 79 33 ca 03`, VPEXTRW `c4 e3 79 15 d3 03` | Read K2 or write EBX using the correct register field |
| VCVTPS2PH `c4 e3 79 1d 13 03`, VSTMXCSR `c5 f8 ae 1b` | Write memory or read MXCSR |
| VPBROADCASTB `62 f2 7d 09 7a c8`, VEXPANDPS `62 f2 7d 29 88 ca` | Read EAX for 7A, which requires a register source. Read K1 for VEXPANDPS |
| VMOVSD `62 f1 ef 09 11 d9`, VPCOMPRESSD `62 f2 7d 09 8b d1`, VMOVDQA32 `62 f1 7d 09 7f cb` | Use the r/m destination and preserve inactive lanes on merge masking |
| VPERMT2PD `62 f2 ed c9 7f cb`, VEXP2PS `62 f2 7d c9 c8 ca` | Table 1 is a source even with zero masking. Exponentiation has only one data source |
| VINSERTF128 `c4 e3 6d 18 cb 03` | Assemble the result from both sources without consuming the prior destination |

[Six shared SAE constructors](isa/x86_64/ghidra/sae.sinc) cover the
register forms of VEXP2PD/PS, VRCP28PD/PS and VRSQRT28PD/PS. The original
`avx512.sinc` requires EVEX.L'L = 2. NASM uses EVEX.L'L = 0 and EVEX.b = 1
for suppress-all-exceptions. For ZMM1 and ZMM2 the bytes are
`62 f2 fd 18 c8 ca` (VEXP2PD), `62 f2 fd 18 ca ca` (VRCP28PD) and
`62 f2 fd 18 cc ca` (VRSQRT28PD). Replacing FD with 7D selects PS.
The added constructors require register operands, disallow zeroing with
k0, reserve vvvv and V′, and preserve the stock mask handling and P-code userops. The [EVEX tests](test/isa/test_x86_evex.py)
and [operand tests](test/isa/test_x86_manual.py) distinguish the original
specifications from the production results.

The [stock constructor checks](test/isa/test_x86_sleigh.py) and
[extension matrix](test/isa/test_x86_extensions.py) also cover these
Ghidra 12.2 issues, using the [Intel SDM 325462-090US](https://cdrdv2-public.intel.com/874240/325462-090-sdm-vol-1-2abcd-3abcd-4.pdf)
and [TDX 343754-002, chapter 2](https://cdrdv2-public.intel.com/733582/intel-tdx-cpu-architectural-specification.pdf#page=25).

| Stock bytes and behavior | Local correction |
| --- | --- |
| VMREAD `0f 78 c1` omits status. VMPTRST `0f c7 3b` reads memory. VMFUNC `0f 01 d4` omits the list index. | Model status separately from data, make VMPTRST an eight-byte store and include the ECX selector and EPTP-list read. See [SDM vol. 3C ch. 31](https://cdrdv2-public.intel.com/774497/326019-sdm-vol-3c.pdf#page=167). |
| Stock accepts reserved VMX prefixes, memory RDPID `f3 0f c7 3b` and memory EXTRQ `66 0f 78 03 01 00`. It misses long-mode INVEPT with 67H. | Constrain the VMX prefix selectors, require register operands for RDPID, EXTRQ and INSERTQ, and keep native type registers for INVEPT and INVVPID with 32-bit addressing. |
| `0f 01 cf`, `0f 01 c0` and `0f 01 d7` lack IA-32 SGX constructors | Decode ENCLS, ENCLV and ENCLU in both modes. Treat their dynamic leaves as opaque. |
| Stock misses `66 0f 01 cc` through `66 0f 01 cf` or selects ENCLS for the last form | Distinguish TDCALL from long-mode SEAMRET, SEAMOPS and SEAMCALL. GNU as checks these opcodes. |
| `f3 0f 1e c8` selects NOP | Give RDSSPD priority. Use REX.B for both RDSSP widths and preserve the old destination when CET is inactive. |
| `f3 41 0f ae e8` reads EAX. `f3 0f ae 28` selects a register despite Mod=00. `0f 38 f6 c0` and `66 0f 38 f5 c0` allow a register destination | Use REX.B and require a register for INCSSP. Require a memory destination for WRSS and WRUSS. |
| `0f 38 f9 03` only decodes in IA-32 | Allow a dword MOVDIRI store in long mode and keep REX.W for qwords. |
| `8e c8` and `8e 08` load CS. `8e 30` and `8c f8` select absent segment registers. `0f c7 c8` selects a compatibility pseudo-instruction | Reject both MOV-to-CS alternatives and segment selectors 6 and 7. Require memory for CMPXCHG8B and CMPXCHG16B. |
| `c4 e2 78 49 00`, `c4 e2 6b 5e c1`, `c4 e2 6a 5c c1` and `c4 e2 6b 5c c1` lack AMX constructors | Add [AMX tile, INT8, BF16 and FP16 constructors](isa/x86_64/ghidra/amx.sinc), including the operand restrictions in SDM vol. 2A Table 1-67. |

Capstone 6.0.0a11 also rejects all 13 [AMX examples](test/isa/intel_extensions.py),
including the RIP-relative LDTILECFG `c4 e2 78 49 05 00 00 00 80` and
STTILECFG `c4 e2 79 49 05 00 00 00 80` variants. It rejects TDCALL,
SEAMRET and SEAMOPS and reports SEAMCALL as ENCLS. The
[replay tests](test/test_patch_x86.py) check these results, the AMX-only
SLEIGH displacement fallback and both signed boundaries.

To rebuild `ia32.sla` and `intel64.sla`, set `GHIDRA_HOME` to a stock
Ghidra 12.2 installation, make JDK 25 available and run
`isa/x86_64/ghidra/build.sh` from the repository root. Both stock binaries
remain unchanged. The following correction also applies to both rebuilt
tables at load time.

## Ghidra 12.2 SLEIGH: missing EVEX immediate

Affected forms:

- `VGETMANTSD xmm1 {k1}{z}, xmm2, xmm3/m64{sae}, imm8`
- `VGETMANTSS xmm1 {k1}{z}, xmm2, xmm3/m32{sae}, imm8`
- `VREDUCESD xmm1 {k1}{z}, xmm2, xmm3/m64{sae}, imm8/r`
- `VREDUCESS xmm1 {k1}{z}, xmm2, xmm3/m32{sae}, imm8`
- `VRNDSCALESS xmm1 {k1}{z}, xmm2, xmm3/m32{sae}, imm8`

In both `x86.sla` and `x86-64.sla`, the pinned constructors end after the
register or memory operand and omit the trailing `imm8`. NASM encodes
`VGETMANTSD xmm1, xmm2, xmm3, 1` as seven bytes:

```text
62 f3 ed 08 27 cb 01
```

The SLEIGH decoder resolves only six bytes:

```text
62 f3 ed 08 27 cb
```

That leaves the final byte to be misread as a separate instruction.
[X86Spec](isa/sleigher/x86_sleigher.py) restores the missing operand using
the `imm8` definition from `VRNDSCALESD`. It starts after the register or
memory operand, including any SIB byte and displacement. Both CPU and GPU
decoders use the corrected tables. The pinned files and cached parse stay
unchanged.

The [EVEX tests](test/isa/test_x86_evex.py) check the corrected instructions
against NASM in both modes. Separate strict `xfail` checks read the original
specifications so an upstream fix flags the corresponding workaround for
removal.

## x86 runtime checks

- In long mode the address-size override on `67 48 8d 05 55 00 00 00`
  makes the LEA relative to the next EIP. The original constructor uses
  an absolute displacement. The [local table](isa/x86_64/ghidra/intel64.slaspec)
  and [reassembler](isa/sleigher/x86_sleigher.py) preserve the zero-extended
  32-bit effective address, including across wraparound.
  [Relocation tests](test/isa/test_x86_64_isa.py) cover loads, stores, LEA
  and an absolute SIB control.
- Stock VGATHERDPS `62 f2 7d 09 92 0c 9b` loses the mask write and
  vector index. `c4 e2 69 92 0c 9b` loses the memory read. The
  [VSIB validator](isa/sleigher/x86_vsib.py) checks selectors and masks,
  including the high index bits in long mode. The
  [stack checks](isa/x86_64/isa.py) recognize index 4 in
  `62 f2 7d 49 92 8c a4 10 00 00 00` as ZMM4. Any signed lane may
  select the temporary return slot.
- In Ghidra 12.2 `ia.sinc`, DIV `f7 f0` and IDIV `f7 f8` compute the
  quotient and remainder without a flag write. The SDM vol. 2 Flags
  Affected entries leave six arithmetic flags undefined, so the
  [x86 decoder](isa/sleigher/x86_sleigher.py) must model a clobber when
  checking reordering. The same omission applies to MOV to or from
  control and debug registers (`0f 20 c0`, `44 0f 22 c0`, `0f 21 c0`,
  `0f 23 c0`, SDM vol. 2B pp. 4-41 and 4-43).
  FXCH `d9 c9` omits the C1 clear specified by the
  FPU Flags Affected entry. The [paired tests](test/isa/test_x86_sleigh.py)
  check the flag and status-word writes against the SDM.
- The x87 P-code for FPREM `d9 f8`, FPREM1 `d9 f5` and FADD `d8 c1`
  leaves out status updates observable with FNSTSW AX. FRNDINT `d9 fc`
  needs the rounding mode from the control word. The
  [x87 reader](isa/sleigher/README.md#x87-control-and-status) tracks both
  words and the shared flags. See the [paired SDM cases](test/isa/test_x86_sleigh.py)
  and [execution tests](test/optimizers/test_x86_barriers.py).
- FADD `d8 03`, FLD `d9 03` and FST `dd 13` can set the data
  pointer and last opcode read by FNSTENV `d9 33`. The
  [x87 reader](isa/sleigher/README.md#saved-x87-pointers-and-opcode)
  adds the missing writes, including the possible opcode update for
  register-only arithmetic such as FADD `d8 c1`.
- Stock P-code misses the tag write of PUNPCKLBW `0f 60 c9` and
  CVTPD2PI `66 0f 2d c9`, and the TOP reset of EMMS `0f 77`.
  The [MMX and x87 rules](isa/sleigher/README.md#mmx-and-x87-tags)
  also account for FLD1 `d9 e8` checking occupancy, FLDENV `d9 23`
  classifying existing slots and FFREE `dd c1` selecting a tag
  without reading the value in ST(1).
- The long-mode NOP rule still covers RDSSPD `f3 0f 1e c9`.
  [The x86-64 outliner](isa/x86_64/isa.py) checks this opcode directly
  to preserve shadow-stack reads. The [barrier tests](test/optimizers/test_outliner.py)
  exercise it alongside RDSSPQ.
- The stock specifications omit implicit MXCSR dependencies for SIMD
  arithmetic such as ADDSS. The [x86 decoder](isa/sleigher/x86_sleigher.py)
  models floating-point control and sticky exceptions, including
  [EVEX suppression](test/isa/test_x86_ordering.py). The
  [paired tests](test/isa/test_x86_sleigh.py) check ADDSS, VADDPS,
  VCMPPS and VRCP14PS against Intel SDM vol. 1 §10.2.3 and the vol. 2
  SIMD Floating-Point Exceptions entries.
- XBEGIN uses a P-code userop for its abort target. The
  [x86 decoder](isa/sleigher/x86_sleigher.py) records both possible
  successors. For `c7 f8 55 00 00 00` at 0x1000 the [flow tests](test/isa/test_flows.py)
  expect 0x105b and 0x1006.
- The [SLEIGH reader](isa/sleigher/sla.py) conservatively models traps
  and system transfers with incomplete effects, resultless userops and
  CPUID with its implicit inputs. See the [state tests](test/isa/test_state_audit.py)
  for examples of both opaque and precisely modeled userops.

## Resolved: NASM 2.16.01 PTWRITE prefix

NASM 2.16.01 emitted `PTWRITE r64/m64` and `PTWRITE r32/m32` without the
mandatory `F3` prefix:

```text
PTWRITE rax  ->  48 0f ae e0
PTWRITE eax  ->     0f ae e0
```

The cause was `x86/insns.dat` using the `np` ("no prefix") marker instead of
`f3`. The first byte sequence is not a valid PTWRITE: `48 0f ae e0` has ModRM
`mod=11` for an `0F AE /0` opcode and no matching constructor.

This was fixed upstream in commit `24275695ff2d952f754570391a2e141aa8a7305e`
(`x86/insns.dat: PTWRITE requires the F3 prefix`) and first released in NASM
2.16.02. The corpus is now generated with NASM 3.02, which emits
`f3 48 0f ae e0` and `f3 0f ae e0`. Both decode and reassemble correctly.

## Ghidra 12.2 RISC-V SLEIGH

### Fence encodings

The stock `riscv.ilp32d.sla` and `riscv.lp64d.sla` reject these three
instructions in the [unprivileged](https://docs.riscv.org/reference/isa/v20260120/unpriv/rv-32-64g.html)
and [privileged](https://docs.riscv.org/reference/isa/v20260120/priv/priv-insns.html)
instruction listings. GNU as assembles the same bytes at both word sizes.

| Instruction | Bytes | Stock source |
| --- | --- | --- |
| `fence.tso` | `0f 00 30 83` | `riscv.rv32i.sinc` accepts only FENCE with fm = 0 |
| `hfence.vvma a0,a1` | `73 00 b5 22` | `riscv.priv.sinc` lacks funct7 = 0x11 |
| `hfence.gvma a0,a1` | `73 00 b5 62` | `riscv.priv.sinc` lacks funct7 = 0x31 |

[The added constructors](isa/riscv/ghidra/fences.sinc) fix the FENCE.TSO
word and allow both HFENCE source registers to vary. They use SLEIGH
`unimpl` to request opaque state and prevent movement. The [RISC-V
tests](test/isa/test_riscv_manual.py) exercise the production versions
and keep separate strict expected failures for the unmodified binaries.

Rebuild both production specifications with Ghidra 12.2 and JDK 25.

```bash
dir=$(mktemp -d)
cp "$GHIDRA_HOME"/Ghidra/Processors/RISCV/data/languages/{*.sinc,riscv.*.slaspec} "$dir"
cp isa/riscv/ghidra/{rv*.slaspec,fences.sinc} "$dir"
for bits in 32 64; do
    "$GHIDRA_HOME/support/sleigh" "$dir/rv$bits.slaspec"
    cp "$dir/rv$bits.sla" isa/riscv/ghidra/
done
```

### State and control flow

GNU binutils 2.42 assembles `fclass.s a0,fa1` as `53 95 05 e0`.
Ghidra's `riscv.rv32f.sinc` emits a copy of `fa1` into a unique P-code
temporary. Its template has no write to `a0`, which must receive the
classification mask. The RV32 and RV64 backends explicitly record that
destination. `test_pinned_ghidra_fclass_models_destination` checks the original
template and remains a strict expected failure.

GNU binutils 2.42 encodes `c.jalr a1` as `82 95`. Ghidra's
`riscv.rvc.sinc` calls through the unmasked source register. The RISC-V
compressed instruction inherits JALR's bit-zero clearing, so a source value
of `0x8013` must transfer to `0x8012`. The address scanner applies the mask.
`test_pinned_ghidra_compressed_jalr_masks_target` checks the original template
and remains a strict expected failure.

## Resolved in Capstone 6.0.0 Alpha 11: AArch64 ADDS immediate destination access

Zig 0.17.1 assembles these 32-bit register forms with distinct source and
destination registers:

```text
adds w0, w1, #4095          20 fc 3f 31
adds w0, w1, #4095, lsl #12 20 fc 7f 31
```

For each word, Capstone 5.0.7 `regs_access()` reports reads of `w0` and `w1`
and a write to `nzcv`. `ADDS` reads `w1` and writes `w0` and `nzcv`.
Capstone 5.0.9 produces the same result. The AArch64 state check passes on
6.0.0 Alpha 11 with the expected canonical read of `x1` and writes to
`x0` and `nzcv`.

## Resolved in Capstone 6.0.0 Alpha 11: AArch64 ST1 lane offset access

Zig 0.17.1 assembles the first and last lanes for each element size as follows.

```text
st1 {v0.b}[0], [x5], x6   a0 00 86 0d
st1 {v0.b}[15], [x5], x6  a0 1c 86 4d
st1 {v0.h}[0], [x5], x6   a0 40 86 0d
st1 {v0.h}[7], [x5], x6   a0 58 86 4d
st1 {v0.s}[0], [x5], x6   a0 80 86 0d
st1 {v0.s}[3], [x5], x6   a0 90 86 4d
st1 {v0.d}[0], [x5], x6   a0 84 86 0d
st1 {v0.d}[1], [x5], x6   a0 84 86 4d
```

Capstone 5.0.7 `regs_access()` reports reads of `v0`, `x5`, and `x6`, with
writes to both `x5` and `x6`. The post-index operation reads `x6` and adds
it to `x5`, so it writes the memory destination and `x5`. Capstone 5.0.9
produces the same result. All eight AArch64 state checks pass on 6.0.0
Alpha 11.

## Capstone 6.0.0 Alpha 11 ARM and Thumb coprocessor writeback

GNU Arm assembler 2.45 and DDI 0406C.c A8.8.55 and .198 agree on
the following P=0 encodings. Bit W distinguishes the two addressing modes.

| Source | A32 bytes | Thumb bytes | W |
| --- | --- | --- | --- |
| `ldc p14,c5,[r2],{41}` | `29 5e 92 ec` | `92 ec 29 5e` | 0 |
| `stc p14,c5,[r2],#4` | `01 5e a2 ec` | `a2 ec 01 5e` | 1 |

Capstone reports R2 writeback on the first transfer and omits it on
the second, in both `writeback` and `regs_access()`. For an unindexed
PC base this can look like a branch. The [CP14 tests](test/isa/test_armv7a_cp14.py)
check the upstream behavior separately and require the backend to use W.

## Capstone 6.0.0 Alpha 11 AArch64 performance monitor flags

The MSR encodings `60 9c 1b d5` and `60 9e 1b d5` write X0 to
PMOVSCLR_EL0 and PMOVSSET_EL0. Arm DDI 0595 (2019-06) defines their
effects on the performance monitor overflow bits. Capstone sets
`update_flags` on both. The [system register tests](test/isa/test_aarch64_manual.py)
check the raw report and require the backend to leave NZCV unchanged.

## Capstone 6.0.0 Alpha 11 A32 immediate shifts

GNU Arm assembler 2.45 emits `8f 00 a0 e1` for `lsl r0,pc,#1` and
`8d 00 a0 e1` for `lsl r0,sp,#1`. DDI 0406C.c A5.2.1 and A8.8.94
define both deprecated operands. Capstone sets `illegal` on both.
The [PC operand tests](test/isa/test_arm_pc_alu.py) check this report
and exercise all 128 shift fields for PC and SP in the backend.

GNU Arm assembler 2.45 emits `6f f0 b0 e1` for `rrxs pc,pc` and
`6d f0 b0 e1` for `rrxs pc,sp`. DDI 0406C.c B9.3.20 A2 deprecates
both operand choices and defines their operation in exception modes.
Capstone decodes the registers but sets `illegal` for both instructions.
The [return tests](test/isa/test_armv7a_exception_return.py) check these
flags separately from the backend and exercise every immediate shift
field for both source registers.

## GNU Arm assembler 2.45 Cortex-M33 PLDW

DDI 0553A.e C2.4.107–108 defines the register and both immediate
encodings of PLDW for the Armv8-M Main Extension. With
`-mcpu=cortex-m33`, GNU as rejects all three mnemonics. Clang 23.1.8
targeting arm-none-eabi requires the Multiprocessing Extension for them.
The same Thumb encodings assemble with GNU as for Cortex-A9.

| Source | Thumb bytes |
| --- | --- |
| `pldw [r2,#12]` | `b2 f8 0c f0` |
| `pldw [r2,#-16]` | `32 f8 10 fc` |
| `pldw [r2,r3,lsl #2]` | `32 f8 23 f0` |

The [profile tests](test/isa/test_arm_profile_boundaries.py) check
the GNU mnemonic separately and assemble the instruction diagrams
through `.inst.w` on M33.

## Capstone 6.0.0 Alpha 11 Thumb doubleword SP writeback

The Thumb detail decoder marks `strd r0,r1,[sp,#-8]!` (`6d e9 02 01`)
and `ldrd r0,r1,[sp,#-8]!` (`7d e9 02 01`) illegal. In DDI 0406C.c
A8.8.72 and A8.8.210, SP is a valid writeback base for these operands.
The [decoder tests](test/isa/test_arm_review.py) pin the stock decoder
result and compare the backend with GNU as for both offset directions.

GNU Arm assembler 2.45 emits `6d e9 04 45` for `strd r4,r5,[sp,#-16]!`
and `ed e9 04 45` for `strd r4,r5,[sp,#16]!`. Capstone reports SP
writeback correctly but sets `illegal` on both pre-indexed stores.
It accepts the corresponding post-indexed stores.

The negative offset occurs in newlib's `strcmp` in the Cortex-M4 and M7
PCRE2 builds. Unicorn's M4 and M7 models both decremented SP by 16 and
stored R4 and R5 at the new SP. The [transfer tests](test/isa/test_armv7a_transfers.py)
check Capstone's flag separately from the backend's operand checks,
state effects and relocation.

## Capstone 6.0.0 Alpha 11 ThumbEE transitions in Thumb state

DDI 0406C.c A9.3.1 T1 defines ENTERX (`bf f3 1f 8f`) and LEAVEX
(`bf f3 0f 8f`). They are valid in ordinary Thumb state on processors
implementing the ThumbEE extension. Capstone's ARM Thumb decoder returns
no instruction for either byte sequence. GNU Arm assembler 2.45 targeting
Cortex-A15 and Clang 23.1.8 targeting armv7a-none-eabi also reject both
mnemonics. The [transition cases](test/isa/test_armv7a_transitions.py)
derive the two halfwords from the encoding diagram and check the stock
decoder separately from the backend.

## Capstone 6.0.0 Alpha 11 Thumb MSR state

GNU Arm assembler 2.42 emits `88 f3 08 88` for `msr msp,r8`.
Capstone reports a CPSR write and sets `update_flags` for this encoding.
The Cortex-M3 decoder uses the encoded SYSm field to distinguish writes
to system registers from writes to APSR. The exact state corpus covers both.
