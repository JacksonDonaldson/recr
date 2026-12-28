# Manual instruction inventories

Run `python -m pytest -q test/isa -k manual` in the project test environment.
The checked-in text indexes define the cases independently of the decoder.
The tests expand grouped rows, check fixed totals, compare the resulting
names with the golden keys and assemble each target. A missing assembler
fails the test. Each row below counts grouped manual entries separately
from the concrete cases checked on each applicable target.

| Target | Manual entries | Concrete cases | Test |
| --- | ---: | ---: | --- |
| IA-32 | 1,290 | 8,811 | [Intel](../test_x86_manual.py) |
| Intel 64 | 1,304 | 9,421 | [Intel](../test_x86_manual.py) |
| RV32 | 203 | 374 | [RISC-V](../test_riscv_manual.py) |
| RV64 | 257 | 507 | [RISC-V](../test_riscv_manual.py) |
| Cortex-M3 | 146 | 326 | [Thumb](../test_arm_manual.py) |
| Cortex-M4 | 215 | 416 | [Thumb](../test_arm_manual.py) |
| Cortex-M4F | 245 | 485 | [Thumb](../test_arm_manual.py) |
| Cortex-M7 | 252 | 569 | [Thumb](../test_arm_manual.py) |
| Cortex-M33 | 265 | 522 | [Thumb](../test_arm_manual.py) |
| ARMv7-A Thumb | 246 | 504 | [Thumb](../test_arm_manual.py) |
| ARMv7-A A32 | 266 | 460 | [A32](../test_arm_manual.py) |
| A64 LP64 | 631 | 1,536 encoding rows plus 390 condition variants | [A64](../test_aarch64_manual.py) |
| MIPS32 O32, both byte orders | 200 | 293 each | [MIPS](../test_mips_manual.py) |
| MIPS64 N64, both byte orders | 246 | 339 each plus PAUSE | [MIPS](../test_mips_manual.py) |
| Power ISA v3.1C, native PPC32 | 1,085 | 1,273 | [Appendix H](../test_powerpc_manual_31.py) |
| Power ISA v3.1C, PPC64 BE ELFv1 and ELFv2, LE ELFv2 | 1,184 | 1,406 each | [Appendix H](../test_powerpc_manual_31.py) |
| Additional classic PPC32 operand tests | 162 | 325 | [PowerPC](../test_powerpc_manual.py) |
| Additional classic PPC64 operand tests | 209 | 404 each | [PowerPC](../test_powerpc_manual.py) |

The existing [MIPS inventory](../mips_manual.txt) has its own tests.
See [MIPS Volume II editions and counts](../../../isa/mips/README.md#instruction-inventory)
for the shared PAUSE encoding and the 47 N64-only forms.

For the other targets and classic PowerPC operand tests, the [shared checks](../manual_cases.py) compare the exact bytes, full
instruction, flow-only decode, state names, and relocation by 32 bytes.
A moved instruction must also decode at its destination. In the golden
files, `+` means fallthrough, `?` and `*` mean unknown local and nonlocal
destinations, and integers are offsets from the original PC (0x400000).
`=` preserves the bytes. `fixed` requires both a negative encoding check
and a relocation error for this move, including when the displacement
would be out of range. An `@N` references a repeated state set.

The bytes come from the assembly or encoding tables described below.
The state and relocation columns are regression snapshots of the IR.
Keep the separate hand-written state and relocation tests when updating
these snapshots. Review changes to individual rows against the manual and
those tests. Expected failures on stock Ghidra run separately from all
positive decoder checks. See [local specification changes](../../../other_peoples_bugs.md).

## Intel

The [index](intel.txt) uses the opcode and operand tables of the
[Intel 64 and IA-32 SDM, volume 2, October 2017, 325383-064](https://kib.kiev.ua/x86docs/Intel/SDMs/325383-064.pdf)
as represented in the project's [x86-csv snapshot](https://github.com/GregoryComer/x86-csv/blob/c638bbbaa17f0c81abaa7e84a968335c985542fa/x86.csv).
The scope includes 3,595 rows of that transcription, including system
instructions, plus 31 rows from the SDM condition tables. Separate VMX, SMX and SGX leaf tables and additions after
the snapshot are outside this count. The first field is the CSV line
number through 3596. Rows 3597–3627 complete CMOVcc, SETcc and Jcc.
The test checks all 16 condition codes and 30 names for each family,
including aliases such as P/PE and NP/PO. An entry is a mnemonic, retaining named aliases and condition
spellings. Distinct opcode rows can share an operand label or bytes.

| Mode | Source rows marked valid | Corrections | Rows including supplements | Distinct labels |
| --- | ---: | --- | ---: | ---: |
| 32 | 3,228 | Add ARPL (140), remove VPEXTRQ (1594) and XSAVEOPT64 (3592) | 3,244 | 3,202 |
| 64 | 3,498 | Add LAHF (907) and SAHF (2300) with LAHF-SAHF support | 3,531 | 3,399 |

ARPL is a protected-mode instruction. VPEXTRQ needs a 64-bit destination
and XSAVEOPT64 needs REX.W. The original [Intel 64 corpus](../../../isa/x86_64/test/intel_64bit_forms.txt)
has 3,377 unique labels. The test compares that exact set plus LAHF and
SAHF against the CSV portion of the index.

NASM uses EBX or RBX for `@`. The `db` rows pin the listed SDM bytes where
NASM chooses another opcode direction, prefix or width, or lacks a spelling
in that mode. For each combined register/memory label the test also builds
the other ModRM form with register number 3. EVEX broadcast rows get a
third form with EVEX.b set on memory. The EVEX rows also exercise
writemasks, zeroing, SAE and all four rounding modes where listed.
Each optional modifier is tested separately. GNU objdump independently checks
the instruction boundaries of those alternatives. The tests preserve
individual short, near, far and conditional transfers. Prefix-only entries
use a complete instruction carrying that prefix.

## RISC-V

The [index](riscv.txt) follows the ratified 20260120 editions of the
[RV32/64G listings](https://docs.riscv.org/reference/isa/v20260120/unpriv/rv-32-64g.html),
[C 2.0](https://docs.riscv.org/reference/isa/v20260120/unpriv/c-st-ext.html),
[B 1.0](https://docs.riscv.org/reference/isa/v20260120/unpriv/b-st-ext.html)
and [privileged listings](https://docs.riscv.org/reference/isa/v20260120/priv/priv-insns.html).
The scalar scope is I, M, A, F, D, Zicsr, Zifencei, C, Zba, Zbb, Zbc and
Zbs. Include S/M returns, WFI, SFENCE.VMA, debug DRET and H loads, stores
and fences. The ILP32D and LP64D specifications have 64-bit FP registers.
The scalar totals exclude the supplemental inventory, embedded ABIs,
draft and vendor instructions.

Each mnemonic counts once per XLEN. `both` means the same source is
assembled separately on each target. `ORDER` selects all four aq/rl
combinations and `RM` selects the five static rounding modes and dynamic
rounding. Exact widening conversions use the assembler's fixed encoding.
The index includes zero-register CSR variants and the distinct jump,
call and return uses of JAL and JALR. The tests disable compression on
ordinary rows, enable it explicitly on C rows, and link with relaxation
disabled. C.JAL and compressed single-precision transfers are RV32-only.
RV64 adds C.ADDIW, C.ADDW, C.SUBW and compressed doubleword transfers.

The [supplemental inventory](riscv_extensions.txt) records GNU assembly,
independently assembled bytes, expected state and relocation policy. Its
[tests](../test_riscv_extensions.py) exercise 553 RV32 and 562 RV64 cases,
including 371 and 375 base [V 1.0](https://docs.riscv.org/reference/isa/v20260120/unpriv/v-st-ext.html)
forms respectively. RV32 excludes four indexed transfers with 64-bit indices.
Masked, segment and ordering fields can represent additional variants.
The totals count representative encodings and do not enumerate every
operand combination. The tests reassemble V with GNU binutils and the
whole supplement with binutils 2.47 or newer.

The supplement covers [Zc](https://docs.riscv.org/reference/isa/v20260120/unpriv/zc.html),
Zilsd/Zclsd, Zicond, Zabha/Zacas, Zawrs, cache operations, Q, Zfh, Zfa,
scalar and vector BF16, Zihintntl, PAUSE, MOPs, Zicfilp, Zicfiss, Svinval
and Smrnmi. Separate tests exercise Zfinx register mappings and widening
rounding modes. The supplemental decoder uses the
[RISC-V International opcode files](https://github.com/riscv/riscv-opcodes/tree/a97ddb2afb310d34f681ef0e41845a4130b5decb/extensions)
under [BSD-3-Clause](../../../LICENSE-riscv-opcodes). Regenerate from that
checkout with the following command from the repository root.

```sh
python test/isa/manual/generate_riscv.py /path/to/riscv-opcodes > isa/riscv/opcodes.py
```

## ARM and Thumb

The [index](arm.txt) pairs numbered entries in
[Arm DDI 0403E.e, A7.7](https://seneca-bsa.github.io/Lab-Manual/SEP600/DDI0403E_e_armv7m_arm.pdf)
and [Arm DDI 0406C.c, A8.8](https://www.macs.hw.ac.uk/~hwloidl/Courses/F28HS/Docu/DDI0406C_C_arm_architecture_reference_manual.pdf).
M33 additions use the names in
[Arm DDI 0553A.e, C2.4](https://kib.kiev.ua/x86docs/ARM/ARMARMv8m/DDI0553A_e_armv8m_arm.pdf).
A dash marks an inapplicable section. The profile matrix selects the
following groups before invoking GNU as for each CPU and FPU.

| Group | Applicability |
| --- | --- |
| t | Shared Thumb, including narrow and wide encodings, IT predicates and branches |
| m | M-profile hints, barriers and special registers |
| dsp | Thumb DSP and parallel arithmetic on M4 and later and ARMv7-A |
| fp, dp | Single-precision and transfer forms, then double-precision arithmetic |
| v5, v5d | FPv5 single and double additions |
| m33 | Acquire/release and MSPLIM/PSPLIM reads and writes |
| at, a | A-profile Thumb additions and A32 forms respectively |

The M7 profile includes 252 of 263 A7.7 entries. Generic coprocessor
instructions (22, 39–40, 72–73, 80–81, 158) are outside the backend.
CPY, shifted MOV and NEG (30, 78, 87) are aliases of MOV, shifts and RSB.
The M3 test reconciles 306 examples with the original 5,695-case
[Thumb corpus](../cortex_m3_cases.py) and names the 20 supplements.
M4 and M4F share one decoder. Float calling conventions do not change
the instruction set. The single-precision assemblers reject the scalar
VMOV spelling for A7.7.241–242, so those profiles use the encoding diagram
and the same bytes assembled for M7.

ARMv7-A uses the integer, DSP and scalar VFPv4 subset. A32 and Thumb have
separate assembled cases and include BLX immediate, BLX register and BX.
A32 covers both H values in BLX and the conditional branch and call
spellings. The scope excludes NEON, generic coprocessor transfers,
Jazelle, ThumbEE, virtualization and exception-mode state changes,
multiprocessor PLDW and M-profile security transitions.

## AArch64

The [A64 index](aarch64.txt) uses the Base and SIMD&FP encoding tables
from [Arm DDI 0602, 2026-03_rel](https://www.scs.stanford.edu/~zyedidia/arm64/encodingindex.html).
It records the instruction page, encoding class, feature, fixed-bit
mask and value, excluded pattern and assembly. Count each page once
and each allocated encoding row separately, including UDF and XAR.
Aliases map to the underlying encoding. The scope is the Armv8.5-A
profile and optional features enumerated in the test's per-feature
totals. SVE, SME, later revisions and unlisted optional extensions are
excluded. The additional condition test expands the 26 conditional
rows to all 16 condition codes. LLVM assembles PSB CSYNC as HINT #17.
The original assembled state and relative cases map to 643 distinct
rows, choosing the most specific match for named hints.

## PowerPC

[Power ISA v3.1C](https://openpower.foundation/specifications/isa/),
May 26, 2024, [Appendix H, Table H.1](https://wiki.raptorcs.com/w/images/5/5f/OPF_PowerISA_v3.1C.pdf#page=1462)
lists 1,184 instructions across Books I, II and III. The
[index](power31.txt) records the book and page, grouped mnemonic,
profile, big-endian words and assembly. It expands the bracketed
record, link, absolute, round-to-odd and exact variants. Separate overflow
rows remain separate. These totals count the manual's entries and
mnemonic variants, not every possible combination of operand bits.
The native PPC32 profile preserves the existing integer width restrictions.
The `64` marker describes the backend profile. A 64-bit processor running
in 32-bit mode can still execute many of those instructions.

The [test](../test_powerpc_manual_31.py) checks the exact inventory against
the decoder names and checks for overlapping patterns. GNU as assembles
all rows in Power10 mode with `-many`. MFTB uses `.machine ppc` to preserve
the original encoding. For little-endian LMW, STMW, LSWI, LSWX, STSWI and
STSWX, GNU as rejects the mnemonic. The test uses the big-endian-verified
word with `.long`. Prefixed instructions reverse each word independently.
The [state groups](power31.states) pin register effects and relocation
as regression snapshots. The test relocates 1,353 of 1,406 PPC64 rows
and 1,235 of 1,273 PPC32 rows, decodes each at the destination and moves
it back. Every fixed row must reject a move. These totals describe the
indexed operands. Other operands can change relocation eligibility. GNU as
independently encodes ADDPCIS and the 25 PC-relative prefixed forms
at both original and relocated displacements, including signed limits.
The [Power10 tests](../../test_recr_powerpc.py) execute PADDI, PNOP and
POPCNTD under QEMU before and after compaction and call relocated PLBZ
and PADDI through hook trampolines in both PPC64 byte orders. The inventory
does not execute every instruction.

The [classic index](powerpc.txt) follows the mnemonic and instruction format
tables in [Power ISA v3.0B, Books I and II](https://openpowerfoundation.org/specifications/isa/)
for additional operand coverage of the original instruction families.
It counts primary instructions once. LI, LIS, NOP, width-specific compares,
LR/CTR/XER transfers and synchronization spellings map to their parent
entries. `rc` expands the record bit, `oe` crosses it with overflow enable,
and `lk` expands linking transfers. BO cases exercise CR and CTR tests,
their combinations and unconditional branches. Load-reserve tests include
both hints. The test maps the original assembler table and names its
supplements. Zig assembles System V and ELFv2. GNU as independently
assembles big-endian ELFv1. Both PPC64 byte orders share one big-endian
golden, with each word reversed for little-endian execution.
