# External tool bugs affecting the test corpora

## Ghidra base and local builds

The base is [Ghidra 12.2](https://github.com/NationalSecurityAgency/ghidra/releases/tag/Ghidra_12.2_build).
Keep the four original tables for upstream regression tests. The decoder
loads the separate production tables below. The source wrappers include
the corresponding original top-level specifications.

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
mask, zero EVEX.b and EVEX.z, and reserved vvvv and V′ fields. These memory
operations and CLFLUSHOPT use a resultless P-code userop. This conservatively
marks all tracked state as read and written and keeps them at their original
addresses. FMA retains the original P-code.

## Ghidra 12.2 x86 changes shared by both modes

[The rebuild script](isa/x86_64/ghidra/build.sh) copies stock language
sources to a temporary directory. It adjusts `ia.sinc` and `mpx.sinc` before
compiling [IA-32](isa/x86_64/ghidra/ia32.slaspec) and
[Intel 64](isa/x86_64/ghidra/intel64.slaspec).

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
- The VERR and VERW userops omit the selector argument. Both `0f 00 23`
  and `0f 00 2b` should read memory through EBX or RBX and update ZF.
  Passing `rm16` to each userop also restores the register dependencies
  for `0f 00 e0` and `0f 00 e8`.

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
  an absolute displacement. [The reassembler](isa/sleigher/x86_sleigher.py)
  keeps this form at its original PC. [Relocation tests](test/isa/test_x86_64_isa.py)
  also check that an absolute SIB form can move.
- The long-mode NOP rule still covers RDSSPD `f3 0f 1e c9`.
  [The x86-64 outliner](isa/x86_64/isa.py) checks this opcode directly
  to preserve shadow-stack reads. The [barrier tests](test/optimizers/test_outliner.py)
  exercise it alongside RDSSPQ.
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

## Capstone 6.0.0 Alpha 11 Thumb MSR state

GNU Arm assembler 2.42 emits `88 f3 08 88` for `msr msp,r8`.
Capstone reports a CPSR write and sets `update_flags` for this encoding.
The Cortex-M3 decoder uses the encoded SYSm field to distinguish writes
to system registers from writes to APSR. The exact state corpus covers both.
