# Manual instruction inventories

Start with the architecture's instruction index, encoding diagrams and
operation descriptions. Derive the inputs, outputs, control flow and
placement rule from the operands and implicit effects. Use the target ABI
and [IR contract](../../../ir.md) to combine aliases and describe calls,
memory and status registers. Assemblers supply bytes. The expected effects
and placement decisions must be independent of the decoder and encoder.
The [import check](../test_manual_cases.py) loads the operand models in a
fresh Python process with ISA backends, GPU support, Capstone and Unicorn
unavailable. Keep backend calls in the tests that consume those models.

Run `python -m pytest -q test/isa` in the [test environment](../../setup.md).
The [device tests](../../gpu/test_manual_flows.py) and
[MIPS device tests](../../gpu/test_mips.py) also check the manual targets
at instruction starts. The [handwritten programs](../../gpu/flow_cases.py)
include MIPS delay slots and PowerPC transfers in both byte orders.
Run `python -m pytest -q test/gpu --gpu-backend=vulkan`
to require a device. Comparisons between the CPU and GPU at arbitrary byte
offsets check consistency. Strict expected failures for
[stock specifications](../../../other_peoples_bugs.md) run separately
from the required positive checks on the packaged decoder.

## Coverage by profile

Entries count grouped manual instructions, pages or selector values.
Cases expand their encodings and operands. **Copy** retains the original
bytes at a different PC. **Fixup** requires a different encoding of the
same length. **Fixed** requires a reason to stay at the original PC.
These decisions apply to the tested operands and context.

Numbers are per configuration. **Runs** counts the instruction profiles,
states, ABIs and byte orders that each row checks separately. The total
multiplies each placement count by its runs. It includes repeated encodings
and fixed, unassigned selectors. Reassembling a row for another calling
convention without repeating the decoder checks does not add a run.

| Target | Runs | Entries | Cases | Copy | Fixup | Fixed | Test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| IA-32 | 1 | 1,290 | 8,811 | 8,687 | 100 | 24 | [Intel](../test_x86_manual.py) |
| Intel 64 | 1 | 1,304 | 9,421 | 9,330 | 69 | 22 | [Intel](../test_x86_manual.py) |
| IA-32 supplement | 1 | 13 | 13 | 11 | 0 | 2 | [Extensions](../test_x86_extensions.py) |
| Intel 64 supplement | 1 | 33 | 42 | 30 | 8 | 4 | [Extensions](../test_x86_extensions.py) |
| IA-32 VMX and SMX | 1 | 14 | 16 | 11 | 0 | 5 | [VMX](../test_x86_extensions.py) |
| Intel 64 VMX and SMX | 1 | 14 | 24 | 11 | 8 | 5 | [VMX](../test_x86_extensions.py) |
| IA-32 vector and system | 1 | 13 | 47 | 46 | 0 | 1 | [Vector and system](../test_x86_vector_system.py) |
| Intel 64 vector and system | 1 | 14 | 60 | 47 | 12 | 1 | [Vector and system](../test_x86_vector_system.py) |
| EVEX store opcodes, IA-32 and Intel 64 | 2 | 7 | 75 | 75 | 0 | 0 | [EVEX](../test_x86_evex.py) |
| RV32 scalar, ILP32, ILP32F and ILP32D | 3 | 203 | 386 | 358 | 16 | 12 | [RISC-V](../test_riscv_manual.py) |
| RV64 scalar, LP64, LP64F and LP64D | 3 | 257 | 518 | 492 | 15 | 11 | [RISC-V](../test_riscv_manual.py) |
| RV32 supplement | 1 | 616 | 1,389 | 1,368 | 0 | 21 | [Extensions](../test_riscv_extensions.py) |
| RV64 supplement | 1 | 629 | 1,438 | 1,417 | 0 | 21 | [Extensions](../test_riscv_extensions.py) |
| Cortex-M3 | 1 | 146 | 332 | 262 | 47 | 23 | [Thumb](../test_arm_manual.py) |
| Cortex-M4 | 1 | 215 | 422 | 352 | 47 | 23 | [Thumb](../test_arm_manual.py) |
| Cortex-M4F, softfp and hard | 2 | 245 | 491 | 419 | 49 | 23 | [Thumb](../test_arm_manual.py) |
| Cortex-M7, soft | 1 | 215 | 422 | 352 | 47 | 23 | [Thumb](../test_arm_manual.py) |
| Cortex-M7 single, softfp and hard | 2 | 251 | 512 | 440 | 49 | 23 | [Thumb](../test_arm_manual.py) |
| Cortex-M7 double, softfp and hard | 2 | 252 | 575 | 503 | 49 | 23 | [Thumb](../test_arm_manual.py) |
| Cortex-M33, soft | 1 | 231 | 440 | 370 | 47 | 23 | [Thumb](../test_arm_manual.py) |
| Cortex-M33, softfp and hard | 2 | 267 | 530 | 458 | 49 | 23 | [Thumb](../test_arm_manual.py) |
| Cortex-M33 PLDW | 1 | 2 | 8 | 8 | 0 | 0 | [Main Extension](../test_arm_profile_boundaries.py) |
| ARMv7-A Thumb, soft | 1 | 217 | 430 | 355 | 47 | 28 | [Thumb](../test_arm_manual.py) |
| ARMv7-A Thumb, softfp and hard | 2 | 248 | 537 | 460 | 49 | 28 | [Thumb](../test_arm_manual.py) |
| ARMv7-A A32, soft | 1 | 237 | 377 | 310 | 28 | 39 | [A32](../test_arm_manual.py) |
| ARMv7-A A32, softfp and hard | 2 | 268 | 484 | 415 | 30 | 39 | [A32](../test_arm_manual.py) |
| ARMv7-A CP14, A32 | 1 | 112 | 233 | 227 | 4 | 2 | [CP14](../test_armv7a_cp14.py) |
| ARMv7-A CP14, Thumb | 1 | 112 | 229 | 227 | 2 | 0 | [CP14](../test_armv7a_cp14.py) |
| ARMv7-A CP15, each of A32 and Thumb | 2 | 159 | 241 | 195 | 0 | 46 | [CP15](../test_armv7a_cp15.py) |
| Legacy FP transfers, each of A32, Thumb, M4F, M7 and M33 | 5 | 1 | 30 | 30 | 0 | 0 | [FP transfers](../test_armv7a_fp_transfers.py) |
| ARMv7-A PC-based FP lists, A32 | 1 | 2 | 40 | 0 | 12 | 28 | [FP transfers](../test_armv7a_fp_transfers.py) |
| ARMv7-A Advanced SIMD, each of A32 and Thumb | 2 | 127 | 1,296 | 1,296 | 0 | 0 | [NEON](../test_armv7a_neon.py) |
| ARMv7-A system, A32 | 1 | 19 | 349 | 294 | 24 | 31 | [System](../test_armv7a_system.py) |
| ARMv7-A system, Thumb | 1 | 15 | 160 | 147 | 0 | 13 | [System](../test_armv7a_system.py) |
| ARMv7-A ThumbEE transitions in Thumb state | 1 | 2 | 2 | 1 | 0 | 1 | [Transitions](../test_armv7a_transitions.py) |
| A64 LP64 | 1 | 631 | 1,926 | 1,842 | 33 | 51 | [A64](../test_aarch64_manual.py) |
| A64 MRS and MSR register selectors | 1 | 558 | 3,051 | 2,709 | 0 | 342 | [System](../test_aarch64_manual.py) |
| MIPS32 R1 O32, FR=0 | 2 | 157 | 207 | 143 | 21 | 43 | [MIPS](../test_mips_manual.py) |
| MIPS32 R2 O32, FR=0 | 2 | 185 | 241 | 168 | 21 | 52 | [MIPS](../test_mips_manual.py) |
| MIPS32 R2 O32, FR=1 | 2 | 200 | 293 | 220 | 21 | 52 | [MIPS](../test_mips_manual.py) |
| MIPS32 R2 O32, unspecified FR | 2 | 200 | 293 | 220 | 21 | 52 | [MIPS](../test_mips_manual.py) |
| MIPS64 R1 N64 | 2 | 221 | 315 | 246 | 21 | 48 | [MIPS](../test_mips_manual.py) |
| MIPS64 R2 N64 | 2 | 246 | 340 | 262 | 21 | 57 | [MIPS](../test_mips_manual.py) |
| MIPS32 CP0, either byte order | 2 | 256 | 512 | 4 | 0 | 508 | [CP0](../test_mips_cp0.py) |
| MIPS64 CP0, either byte order | 2 | 256 | 1,024 | 5 | 0 | 1,019 | [CP0](../test_mips_cp0.py) |
| Power ISA v3.1C, PPC32 mode | 1 | 1,182 | 1,404 | 1,350 | 3 | 51 | [Appendix H](../test_powerpc_manual_31.py) |
| Power ISA v3.1C, PPC64 ELFv1 and ELFv2, BE and LE | 4 | 1,184 | 1,406 | 1,350 | 3 | 53 | [Appendix H](../test_powerpc_manual_31.py) |
| Classic PPC32 operands | 1 | 165 | 331 | 278 | 10 | 43 | [PowerPC](../test_powerpc_manual.py) |
| Classic PPC64 operands, each ABI and byte order above | 4 | 209 | 404 | 346 | 10 | 48 | [PowerPC](../test_powerpc_manual.py) |
| Power ISA special-register selectors, all five configurations | 5 | 1,024 | 3,072 | 210 | 0 | 2,862 | [SPR](../test_powerpc_manual_31.py) |
| **Total** | — | — | 72,811 | 51,634 | 1,495 | 19,682 | [Totals](../test_manual_cases.py) |

The counts exclude other operand sweeps, range and alignment boundaries,
malformed inputs and repeat checks on the device.

The [shared checks](../manual_cases.py) compare instruction bytes, length,
kind, successors, state reads and writes. They test each incomplete prefix,
allowing a shorter complete instruction where specified by the manual.
Both decode paths must agree with the manual at the original PC and at
the destination. Each case checks
`can_encode`, `required_length` and `relocate_instruction` at both addresses.
Choose a reachable destination for a fixup, such as a page move for AUIPC.
A range error cannot justify classifying an instruction as fixed. Every
fixed case must encode at its original PC and refuse all three operations
at the test destination.

The [MIPS inventory](../mips_manual.txt) uses separate
[operand and delay-slot rules](../mips_cases.py) and the same placement
checks. The [Volume II editions](../../../isa/mips/README.md#instruction-inventory)
explain the shared PAUSE encoding, the 47 N64-only forms and why the N64
case count includes one instruction from the newer MIPS32 edition.
The [profile matrix](../test_mips_manual.py) checks Release 1 and Release 2
in both byte orders. A reused encoding counts under its earlier operation
in Release 1. The O32 rows distinguish paired FPRs, individual FPRs and
the conservative union of their aliases when the mode is unspecified.
The [delay-slot tests](../test_mips_slots.py) also check the three
exception instructions with all 32 delayed transfers and compare moves
of always-annulled slots against independent assembly.
The [CP0 cases](../test_mips_cp0.py) expand all 256 register/select
pairs for each transfer direction and applicable width. The [privileged
architecture rules](../../../isa/mips/README.md) permit MFC0 of BadVAddr,
PRId, Config1 and Config3 in order. N64 adds DMFC0 of BadVAddr. The other
cases cover execution hazards, time-dependent state and unknown selectors.
Separate tests vary the destination GPR, the delay slot and the replay PC.

## Intel

The [index](intel.txt) uses the opcode and operand tables of the
[Intel 64 and IA-32 SDM, volume 2, October 2017, 325383-064](https://kib.kiev.ua/x86docs/Intel/SDMs/325383-064.pdf)
as represented in the pinned [x86-csv transcription](https://github.com/GregoryComer/x86-csv/blob/c638bbbaa17f0c81abaa7e84a968335c985542fa/x86.csv).
The scope includes 3,595 rows of that transcription, including system
instructions, plus 31 rows from the SDM condition tables. Separate VMX,
SMX and SGX leaf tables and subsequent additions are outside this count.
The first field is the CSV line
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

[Encoding checks](../intel_encodings.py) match the examples to
[independent bytes](intel.bytes). The [Intel rules](../intel_manual.py)
combine the SDM's explicit [operands](../intel_operands.py) with the
[scalar](../intel_scalar.py), [vector](../intel_vector.py) and
[x87](../intel_x87.py) operations. Relative transfers preserve the absolute
destination. Both modes pin calls because the callee can read the
return address as data. Each encoding is tested in isolation, with no
later x87 environment save.

The [extension inventory](../intel_extensions.py) follows the
[Intel SDM 325462-090US](https://cdrdv2-public.intel.com/874240/325462-090-sdm-vol-1-2abcd-3abcd-4.pdf)
volumes 1–3 and [Intel TDX 343754-002, chapter 2](https://cdrdv2-public.intel.com/733582/intel-tdx-cpu-architectural-specification.pdf#page=25).
Each SGX and TDX instruction has a single opcode row. The processor
chooses a leaf at run time. ENCLU can supply the continuation PC as data.
TDCALL and the SEAMCALL and SEAMRET transfers switch VM contexts. These
cases stay fixed. The ENCLS, ENCLV and SEAMOPS management operations
can move. GNU as checks the TDX bytes in both applicable modes. NASM
checks the SGX, shadow-stack, MOVDIRI and AMX rows, including eight
RIP-relative fixups assembled at both positions. The token cases track
SSP, CR4, memory widths, flags and the IA-32 alignment hole.

The [additional x86 operand cases](../test_x86_operand_regressions.py)
cover the four scalar Key Locker operations in Intel SDM vol. 2A and
all six AVX-VNNI-INT8 instructions in
[Intel's extension reference](https://cdrdv2-public.intel.com/671368/architecture-instruction-set-extensions-programming-reference.pdf#page=94).
NASM checks their register and memory forms and both positions of the
RIP-relative forms. Both modes distinguish ENQCMD and ENQCMDS source
reads from their possible device writes. The operand cases also distinguish
the IA-32 and Intel 64 VEX.vvvv and /is4 blend mask rules, including
the effect on instruction reordering. MPX cases cover legacy register
NOPs, extended selectors, address size and rejection of PC-relative
BNDMK, BNDLDX and BNDSTX.

The [VMX and SMX supplement](../intel_extensions.py) adds the 13 VMX
instructions in [SDM 326019-079US §§26.5.6 and 31](https://cdrdv2-public.intel.com/774497/326019-sdm-vol-3c.pdf#page=167)
and GETSEC from volume 2. It distinguishes VMREAD conditional writes,
implicit flag results, VMCS state and an EPTP change by VMFUNC. GETSEC
has one dynamically selected opcode. The tests use static effects for
privileged operations and reassemble RIP-relative fixups independently.

The [vector and system inventory](../intel_vector_system.py) uses
[SDM 253666-089US](https://cdrdv2-public.intel.com/868140/253666-089-sdm-vol-2a.pdf#page=542)
for GF2P8MULB and INVPCID, [325462-090US](https://cdrdv2-public.intel.com/874240/325462-090-sdm-vol-1-2abcd-3abcd-4.pdf#page=853)
for CLUI and [334569-093US](https://cdrdv2-public.intel.com/929356/334569-093-sdm-vol-2d.pdf)
for WBNOINVD, WRMSRNS, TSXLDTRK and the six Xeon Phi operations in chapter 8.
NASM checks the register, memory and masked cases and both positions of
each RIP-relative example. Additional cases vary the source within each
four-register group, check [IA-32 source extensions](https://cdrdv2-public.intel.com/868140/253666-089-sdm-vol-2a.pdf#page=74)
and EIP wrapping, and mutate reserved VEX.vvvv bits in 216 IA-32 and
226 Intel 64 rows (vol. 2A §2.3.5.6).

The [EVEX cases](../test_x86_evex.py) use GNU as to force the store
direction for VPCOMPRESSB/W/D/Q and VMOVSH/SS/SD with registers or memory.
They check unmasked, merge and legal zeroing results. The tests also flip
each reserved vvvv/V′ bit in 470 IA-32 and 484 Intel 64 index rows,
using the NDS, NDD and DDS operand markers in volume 2A, p. 3-4.
VSIB uses V′ for its index and has separate tests. Additional controls
exercise EVEX.b and check the ModR/M alternatives with XMM0 as a source.

The 13 AMX rows cover AMX-TILE, INT8, BF16 and FP16 in long mode.
Separate sweeps check every register triple against the distinct-tile
rule in vol. 2A Table 1-67, valid and reserved VEX fields, required SIB
addressing, stride registers and the limits of RIP- and EIP-relative
addressing. The [Vulkan cases](../../gpu/test_x86_extensions.py) use
the same flow expectations at the original and relocated encodings.

The [NOP cases](../test_rip_relative.py) cover 12 IA-32 and 14 Intel 64
encodings of [0F 1F /0](https://cdrdv2-public.intel.com/782151/253667-sdm-vol-2b.pdf#page=167).
Near and distant moves must keep the bytes unchanged. LEA and prefetch
controls exercise real address dependencies. The [split section cases](../../test_recr.py)
check that a local branch or a separate executable section cannot hide
an observable x87 instruction pointer.

[Intel SDM vol. 3A, October 2024, 253668-085US, §§7.8.1–7.8.3](https://cdrdv2-public.intel.com/835754/253668-sdm-vol-3a.pdf#page=205)
explains the protected successor of STI, MOV to SS and POP SS. A
single-instruction move cannot guarantee that successor. LSS can move.
MOV to CR0, CR3 or CR4 and WRMSR can change address translation or
execution permissions for the next instruction (vol. 3A ch. 5).
The [ordering cases](../test_x86_ordering.py) distinguish these fixed
instructions from movable fences and check SIMD rounding and exception
state against vol. 1 §10.2.3 and vol. 2 SIMD Floating-Point Exceptions.
For x87, vol. 2A FPU Flags Affected supplies the status-word effects and
vol. 2C WAIT explains the unmasked exception check on waiting forms.
The [MMX transition cases](../test_x86_ordering.py) derive the x87 tag
and TOP effects from [vol. 3A §§14.2, 14.5.1 and table 14-2](https://cdrdv2-public.intel.com/835754/253668-sdm-vol-3a.pdf#page=483).
The [register selector cases](../test_x86_mmx.py) vary MMX and XMM
independently to expose reversed source and destination fields.
The [near CALL tests](../test_x86_64_isa.py) apply vol. 2A CALL to
the pushed RIP, including moves that would change CET shadow-stack behavior.
The [stack tests](../../optimizers/test_x86_barriers.py) exercise POP
with both register encodings and a memory destination. The
[device tests](../../gpu/test_gpu_decode.py) check the red-zone examples
against the eight-byte return slot and both Intel corpora at their
assembled starts.
The extra FP16 and BF16 examples follow the
[later vol. 2C entries](https://cdrdv2-public.intel.com/929355/326018-093-sdm-vol-2c.pdf).
Additional tests exercise the saved instruction pointer and the
[Intel and AMD prefix rules](../../../isa/x86_64/README.md).
The [CET placement cases](../test_x86_ordering.py) keep
[ENDBR32 and ENDBR64](https://cdrdv2-public.intel.com/782156/325383-sdm-vol-2abcd.pdf#page=456)
at their original indirect targets in the respective modes. Extra
prefixes on a decoded landing pad retain this restriction. A MOV with
the same bytes in an immediate remains movable. The
[hook tests](../../test_patch_x86.py) exercise an indirect call into
a replaced function, including a branch back to code before the pad.

The [EVEX cases](../test_x86_evex.py) check the exception conditions
in [vol. 2A §2.7, including Table 2-50](https://cdrdv2-public.intel.com/782156/325383-sdm-vol-2abcd.pdf)
for all four values of EVEX.pp. An earlier 66H, F2H, F3H or long-mode
REX makes the encoding invalid. Memory operands with 67H, FS and GS
provide positive controls on both CPU and [device](../../gpu/test_manual_flows.py).

The [stack operand tests](../test_x86_memory.py) substitute
`[ESP-8]` or `[RSP-8]` in 3,225 IA-32 and 3,517 Intel 64 forms. They
check the exact byte range on 3,186 and 3,465 forms respectively and a
conservative unknown range for the rest. They check explicit store
widths in 463 and 613 cases. Packed loads can use several memory reads
for a single operand. The [stack adjustment tests](../test_stack_space.py)
exercise another 2,720 Intel 64 addressing variants, including near and
far Group 5 transfers and VSIB. An incomplete successor after `9B`
leaves a standalone WAIT. A prefix before WAIT cannot change the
following FN instruction (vol. 2A §2.1.1 and FSAVE/FNSAVE).

The same tests check address truncation and FS/GS segment bases
(vol. 1 §§3.3.7 and 3.7.4.1). For BLSI, BLSMSK, BLSR, MULX and
all three MOVSXD widths, 42 additional 67H memory operands use ESP
or EBP with and without a segment override. Seven EIP-relative examples
require new displacements. Five additional [word MOVSXD](https://cdrdv2-public.intel.com/774492/325383-sdm-vol-2abcd.pdf#page=860)
examples cover registers, base addressing and a RIP-relative operand.
Register-only controls check the reserved prefix rule in vol. 2A §2.1.1.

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
JAL through ra or t0 and RV32 C.JAL can materialize the PC when the
callee is the next instruction. The relocation tests also check moves
that would create such a call and JALR through ra or t0 with a zero
base, including low-bit clearing and XLEN wraparound. JAL with rd set
to zero and C.J use ordinary displacement fixups.

The [compressed tests](../test_riscv_compressed.py) independently expand
all 49,152 short encodings for each GC profile using the [C 2.0 field
diagrams and Tables 3–4](https://docs.riscv.org/reference/isa/v20260120/unpriv/c-st-ext.html).
GNU as and ld verify every non-HINT encoding and every displaced jump
and branch. HINTs are included in the copy counts. C.EBREAK stays fixed.
The [device tests](../../gpu/test_gpu_decode.py) check flow and rejection
at the start of each short encoding.

| Profile | Copy | Of which HINTs | Fixup | Fixed | Reserved or custom |
| --- | ---: | ---: | ---: | ---: | ---: |
| RV32GC | 37,014 | 362 | 8,191 | 2 | 3,945 |
| RV64GC | 40,598 | 394 | 6,144 | 1 | 2,409 |

The [scalar device tests](../../gpu/test_gpu_decode.py) combine the
[assembled inventory](../riscv_assembly.py) with sampled 32-bit words.
The [operand rules](../../gpu/riscv_states.py) match each word to a
manual row and recover the signed immediates and register fields.
GNU as and ld check the resulting assembly. Each known start must
produce the expected state and successors or fail as reserved, including
cases deferred to the CPU. The checks also require device results for
the selected scalar families.

The [supplemental inventory](riscv_extensions.txt) records XLEN, profile,
bytes and GNU assembly. Its [tests](../test_riscv_extensions.py) expand
618 RV32 and 631 RV64 examples with ordering, rounding and MOP variants,
including 371 and 375 base [V 1.0](https://docs.riscv.org/reference/isa/v20260120/unpriv/v-st-ext.html)
forms respectively. RV32 excludes four indexed transfers with 64-bit indices.
Both widths include 16 [Zvbb](https://docs.riscv.org/reference/isa/v20250508/unpriv/vector-crypto.html)
forms and the nine forms available under Zvkb alone. Tests expand masked
and unmasked operations and every immediate of VROR.VI and VWSLL.VI.
The [Vector Crypto instruction tables](https://docs.riscv.org/reference/isa/v20250508/unpriv/vector-crypto.html)
add 25 distinct forms under Zvbc, Zvkg, Zvkned, Zvknha, Zvknhb, Zvksed
and Zvksh. Three forms appear under both Zvknha and Zvknhb. The 28 rows
expand to 156 cases per XLEN, including immediate and mask variants.
Zvkt adds no opcode. Zvkn, Zvknc, Zvkng, Zvks, Zvksc and Zvksg enable
their constituent instructions, including the Zvkb subset.
The dependency tests check V instructions under the eight individual
extensions that imply Zve32x or Zve64x, including versioned profiles.
The tests distinguish a Zve32x profile from one with Zve64x for
VSEXT.VF8 and VZEXT.VF8, whose smallest result width is 64 bits.
Separate [width tests](../test_riscv_extensions.py) check the available
floating-point and integer width pairs for widening and narrowing,
including Zvfhmin and Zvfh with and without 64-bit elements.
Masked, segment and ordering fields can represent additional variants.
The totals count representative encodings and do not enumerate every
operand combination. The tests reassemble V with GNU binutils and the
whole supplement with binutils 2.47 or newer.

The [manual listings](../riscv_listing.py) independently expand the
mnemonics per profile, including the [V function table](riscv_vector.txt).
The [operand rules](../riscv_manual.py) model scalar, compressed and
supplemental operations. They distinguish privilege and restart constraints
from ordinary ordering barriers. The scalar relocation tests reassemble
branches and address calculations with adjusted displacements. AUIPC
writing x0 is a HINT outside Zicfilp. Separate tests cover the LPAD
interpretation and the exact [semihosting sequence around EBREAK](https://docs.riscv.org/reference/semihosting/v1.0/binary-interface.html).
An entry marker can start in the second parcel of ADDI, FMADD.S, FLW,
VMINU.VV or PREFETCH.R and end in C.ADDI4SPN. The [split marker
cases](../test_riscv_manual.py) verify the original PC and distinguish
an exact match from a one-bit change in the exit shift. They also derive
the 16 JAL displacements that can create a service marker before a
breakpoint. They check retargeting in both directions, a separate C.LW
entry into the exit word and reads across function and address-space
boundaries. The [placement tests](../../test_recr_riscv.py) cover
neighboring valid destinations, split sections, ELF growth and a raw
image where only the excluded address fits.

The scalar inventory checks the linked ABI for all three float calling
conventions at each XLEN. The [alignment cases](../test_riscv_manual.py)
combine the [`misa` write rule](https://docs.riscv.org/reference/isa/v20250508/priv/machine.html)
with the [Zicsr read and write conditions](https://docs.riscv.org/reference/isa/v20250508/unpriv/zicsr.html).
Each width has 408 examples at both halfword positions, including
`mscratch` as a control. Moving a potential clear of C by two bytes
could change whether the processor suppresses the write.

The supplement covers [Zc](https://docs.riscv.org/reference/isa/v20260120/unpriv/zc.html),
Zilsd/Zclsd, Zicond, Zabha/Zacas, [Zalasr](https://docs.riscv.org/reference/isa/v20260120/unpriv/zalasr.html),
Zawrs, cache operations, Q, Zfh, Zfa,
scalar and vector BF16, Zihintntl, PAUSE, MOPs, Zicfilp, Zicfiss, Svinval
and Smrnmi. Separate tests exercise
[Zfinx and related register mappings](https://docs.riscv.org/reference/isa/v20260120/unpriv/zfinx.html),
FP register widths across profiles and widening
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
| m33 | Acquire/release, MSPLIM/PSPLIM reads and writes, TT and TTT |
| at, a | A-profile Thumb additions and A32 forms respectively |

The M7 profile includes 252 of 263 A7.7 entries. Generic coprocessor
instructions (22, 39–40, 72–73, 80–81, 158) are outside the backend.
CPY, shifted MOV and NEG (30, 78, 87) are aliases of MOV, shifts and RSB.
The M3 test reconciles 311 examples with the original 5,695-case
[Thumb corpus](../cortex_m3_cases.py) and names the 21 supplements.
M4 and M4F share one decoder. Float calling conventions do not change
the instruction set. The tests check the GNU object attributes for
soft, softfp and hard-float builds and separate single- and double-precision
FPv5 on M7. The single-precision assemblers reject the scalar
VMOV spelling for A7.7.241–242, so those profiles use the encoding diagram
and the same bytes assembled for M7.

The [M33 boundary tests](../test_arm_profile_boundaries.py) check PLDW
from DDI 0553A.e C2.4.107–108 in immediate and register forms. GNU as
rejects the M33 mnemonic, so they independently assemble the T32 mnemonic
on ARMv7-A and the diagram words on M33. TT and TTT are available in the
selected Non-secure state. The [profile restrictions](../../../isa/cortex_m3/README.md)
cite the coprocessor assignments, Security Extension and execution states.

ARMv7-A includes integer, DSP, scalar VFPv4 and Advanced SIMD. A32 and Thumb have
separate assembled cases and include BLX immediate, BLX register and BX.
A32 covers both H values in BLX and the conditional branch and call
spellings. The [section headings](arm_sections.txt) check the assignment
of each numbered entry to a profile and mnemonic. The [operand rules](../arm_manual.py)
cover implicit inputs such as register shifts, partial writes, predicates,
APSR flags and the special CP15 SCTLR selector. DDI 0406C.c B9.3.1–2
supplies the mask and mode constraints for CPS. GNU as also assembles
each adjusted PC-relative operand. The synchronization tests check
exclusive and acquire/release register combinations against A7.7.52–54
and 167–169, A8.8.75–78 and 212–215, and C2.4.42–47 and 175–180
in the respective manuals above. No vendor coprocessor is selected.
DDI 0406C.c A2.10 requires ThumbEE and A2.11 permits trivial Jazelle.
The [ThumbEE checks](../test_armv7a_transitions.py) cover both transition
directions, the changed register transfers and handler instructions in
A9.4–5. A [separate execution model](../test_thumbee_execution.py)
checks 2,560 scaled transfers and all 4,096 halfwords in the reassigned
LDM/STM space, including invalid encodings. The model does not run
handler bodies or emulate memory faults. The
[ARM operand and placement cases](../test_arm_review.py) include SP
pair writeback, shifted-register aliases and reserved bits, modified
immediates, extract widths, far BX PC, wide ADR and SG in Non-secure
code memory on M33. [A64 tests](../test_aarch64_manual.py) check
the width and lane fields of wide moves, and ADR and ADRP with and
without a fixed load address. These additional operand
and execution-state checks are separate from the inventory counts.

Additional [A32 data](../test_arm_pc_alu.py) and
[branch](../test_armv7a_pc_write.py) tests vary PC operands, immediate
rotations, predicates, shifter carry and instruction state. These
operand sweeps are separate from the inventory totals above. The
[placement matrix](../../test_trampoline_placements.py) checks narrowed
and expanded free ranges for the same instruction bytes.

The [CP14 inventory](armv7a_cp14.txt) follows DDI 0406C.c C6-1 to C6-4.
The [model](../armv7a_cp14.py) expands numbered Debug registers,
allowed access directions, the APSR_nzcv operand, double-register reads,
and LDC/STC addressing modes. It adds the control registers in A2-14
and A2-16. Selector tests include all 32-bit and 64-bit register selectors
in both directions, with separate checks for the operand restrictions.
The [CP15 inventory](armv7a_cp15.txt) follows DDI 0406C.c B3.17.2.
Each selector contributes one case per permitted direction. The
[Advanced SIMD inventory](armv7a_neon.txt) covers the relevant sections
of A8.8.277–423. It records both A32 and T32 bytes. Immediate aliases
and register permutations yield 1,296 cases with 1,288 distinct encodings
per state. The tests check the bytes against GNU as and derive D-register
dependencies from the written operands, including Q pairs and partial lanes.
The [system cases](../armv7a_system.py) exercise status and banked
register transfers, exception returns, SRS, privileged calls and system
hints from DDI 0406C.c B9.3 and A8.8. A32 and T32 have different
addressing modes and register constraints. The [A32 return tests](../test_armv7a_exception_return.py)
check B9.3.20 immediate and shifted register results for each possible
carry and restored instruction state, including targets that alias the
next address. For the
[ThumbEE transitions](../test_armv7a_transitions.py), A9.3.1 T1 supplies
the bits directly. The tests check Thumb state before the transition,
including the IT restriction, next address and placement.
The [FP cases](../armv7a_manual.py) include the legacy FLDMX/FSTMX
transfers in A8.8.50 and the A32 PC-based lists from A8.8.332 and .412.
Single-register lists can move using a VLDR/VSTR fixup. Longer lists
require the original PC.

The [literal read tests](../test_arm_literals.py) use the operand widths
of LDRB, LDRH, LDRSB, LDRSH, LDR, LDRD and VLDR to identify all halfwords
a load reads. They cover odd byte addresses, wraparound, and a function
whose first word supplies the second result of LDRD. PLD and PLI are
address references without a result loaded from memory.
The [transfer tests](../test_armv7a_transfers.py) check A32 PC-relative
stores, Thumb writeback restrictions and the LR value of a Thumb BL to
the next instruction.
The [PC arithmetic cases](../test_arm_pc_alu.py) compare register
results and flags under both incoming carries. They invert every
12-bit A32 immediate field, retaining each alias's carry behavior.
For shifts of a second PC operand they execute each placement with
both carries and check both search directions against the valid copies.
Some fixes replace an A32 PC read with a constant or a narrow Thumb MOV with ADR.
The [comparison tests](../test_arm_comparisons.py) check copies with
different discarded results and reject changes to individual flags.
For each of TST, TEQ, CMP and CMN with a variable register they specify
the first safe shift counts for a pair of PCs, check every shift field
and execute all shifted values when at most six independent bits remain.
Unicorn evaluates all candidate PCs in short ranges for comparison
with the forward and reverse placement searches.
The [placement tests](../../test_recr_arm.py) exercise sparse and periodic
solutions when neither end of the range can encode the value.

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
rows to all 16 condition codes, adding 390 cases to the 1,536 index rows.
LLVM assembles PSB CSYNC as HINT #17.
The original assembled state and relative cases map to 643 distinct
rows, choosing the most specific match for named hints.

The [system register inventory](aarch64_registers.txt) follows
[Arm DDI 0595, 2019-06](https://developer.arm.com/-/media/Files/ATG/Beta10/SysReg_xml_v85A-2019-06.tar.gz).
Of 563 selectors, five belong to SVE. The remaining 550 read directions
and 467 write directions each use X0, X30 and XZR. The tests also
check the 99 absent directions separately. See the [selector rules
and regeneration instructions](../../../isa/aarch64/README.md#system-registers).
The BL cases cover both creating and removing a call to the next PC,
including a continuation that wraps to zero.

The [operand model](../aarch64_manual.py) combines assembly with
[fields](aarch64_fields.txt) extracted from the Execute pseudocode. These
identify destination reads, partial SIMD writes, conditions and status
effects. LLVM assembles both placements. Separate tests cover
[MSR](https://www.scs.stanford.edu/~zyedidia/arm64/msr_reg.html) writes
to [FPCR](https://support.arm.com/documentation/ddi0601/2025-12/AArch64-Registers/FPCR--Floating-point-Control-Register?lang=en)
and [FPSR](https://support.arm.com/documentation/ddi0601/2024-03/AArch64-Registers/FPSR--Floating-point-Status-Register?lang=en)
and the words read by [SIMD and FP literal loads](https://www.scs.stanford.edu/~zyedidia/arm64/ldr_lit_fpsimd.html).
To check the source page counts
and reproduce the field list, extract the
[Arm XML archive](https://developer.arm.com/-/cdn-downloads/permalink/Exploration-Tools-A64-ISA/ISA_A64/ISA_A64_xml_A_profile-2026-03.tar.gz)
and pass the directory containing `encodingindex.xml`.

```sh
python test/isa/manual/aarch64_fields.py /path/to/XML > test/isa/manual/aarch64_fields.txt
```

## PowerPC

[Power ISA v3.1C](https://openpower.foundation/specifications/isa/),
May 26, 2024, [Appendix H, Table H.1](https://wiki.raptorcs.com/w/images/5/5f/OPF_PowerISA_v3.1C.pdf#page=1462)
lists 1,184 instructions across Books I, II and III. The
[index](power31.txt) records the book and page, grouped mnemonic,
profile, big-endian words and assembly. It expands the bracketed
record, link, absolute, round-to-odd and exact variants. Separate overflow
rows remain separate. These totals count the manual's entries and
mnemonic variants, not every possible combination of operand bits.
The `64` marker applies to TLBIE and TLBIEL, which Book III Appendix E
restricts to 64-bit execution mode. The other entries also run in the 32-bit
test corpus. Separate [operand cases](../test_powerpc_review.py) cover the
unnamed reserved no-ops, WAIT no-op encodings and historical branch hints.

The [test](../test_powerpc_manual_31.py) checks the exact inventory against
the decoder names and checks for overlapping patterns. GNU as assembles
all rows in Power10 mode with `-many`. MFTB uses `.machine ppc` to preserve
the original encoding. For little-endian LMW, STMW, LSWI, LSWX, STSWI and
STSWX, GNU as rejects the mnemonic. The test uses the big-endian-verified
word with `.long`. Prefixed instructions reverse each word independently.
The [operand fields](power_fields.txt) name the fields from each cited page.
The [manual rules](../powerpc_manual.py) interpret the assembly operands,
record and link bits, register aliases and implicit state. The test
relocates 1,353 of 1,406 PPC64 rows and 1,353 of 1,404 PPC32 rows,
decodes each at the destination and moves
it back. Every fixed row must reject a move. These totals describe the
indexed operands. Other operands can change relocation eligibility. GNU as
independently encodes ADDPCIS and the 25 PC-relative prefixed forms
at both original and relocated displacements, including signed limits.
The [Power10 tests](../../test_recr_powerpc.py) execute PADDI, PNOP and
POPCNTD under QEMU before and after compaction and call relocated PLBZ
and PADDI through hook trampolines in both PPC64 byte orders. The inventory
does not execute every instruction.

The [special-register inventory](power_spr.txt) assigns separate read
and write rules for the 124 named selectors in Book III Table 5.1.
Each configuration checks all 1,024 selector values, including holes,
for MFSPR, MFTB and MTSPR. The movable counts are 89, 89 and 32,
respectively. GNU as supports MFTB for TBR 268 and 269. For the rest
the tests check the MFSPR encoding and change the differing XO bit
according to Book II, p. 1032.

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
assembles ELFv1 in both byte orders. Both PPC64 byte orders share the same
[instruction words](powerpc.words). Little-endian execution reverses the
bytes in each word.
