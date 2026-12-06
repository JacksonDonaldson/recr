# External tool bugs affecting the test corpora

The x86-64 coverage suite keeps five Intel-corpus entries as strict `xfail`
because the pinned Ghidra 12.2 SLEIGH specification disagrees with the
assembler. The cause is external to codezip.

## Ghidra 12.2 SLEIGH: missing EVEX immediate

Affected forms:

- `VGETMANTSD xmm1 {k1}{z}, xmm2, xmm3/m64{sae}, imm8`
- `VGETMANTSS xmm1 {k1}{z}, xmm2, xmm3/m32{sae}, imm8`
- `VREDUCESD xmm1 {k1}{z}, xmm2, xmm3/m64{sae}, imm8/r`
- `VREDUCESS xmm1 {k1}{z}, xmm2, xmm3/m32{sae}, imm8`
- `VRNDSCALESS xmm1 {k1}{z}, xmm2, xmm3/m32{sae}, imm8`

The pinned `x86-64.sla` constructor for each form ends after the ModRM byte and
does not consume the trailing `imm8`. For example, NASM encodes
`VGETMANTSD xmm1, xmm2, xmm3, 1` as seven bytes:

```text
62 f3 ed 08 27 cb 01
```

The SLEIGH decoder resolves only six bytes:

```text
62 f3 ed 08 27 cb
```

That leaves the final byte to be misread as a separate instruction, so these
forms cannot be safely decoded until the specification is updated or a targeted
workaround is added. The tests remain strict `xfail` so they start passing as
soon as the pinned specification is replaced.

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
`f3 48 0f ae e0` and `f3 0f ae e0`; both decode and reassemble correctly, so no
PTWRITE entries remain in `test/isa/known_gaps.py`.

## Why keep the Ghidra entries failing

The corpus test compares the decoder against NASM's original and relocated
encodings. Keeping the five entries as strict `xfail` preserves the evidence
and makes the recovery condition explicit: remove the corresponding entry from
`test/isa/known_gaps.py` when the specification is fixed.

## Ghidra 12.2 RISC-V SLEIGH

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
