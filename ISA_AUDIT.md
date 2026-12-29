# ISA implementation audit

**All 18 [registered backends](isa/__init__.py#L17) produced at least one
change in observable program behavior after compaction.** Codezip reported
success in each case. The first priority is to prevent removal of reachable
code and changes to live data, including data stored in executable bytes.

The review used revision `1f7e424`. The audited ISA, uplifter, optimizer and
codezip sources and their tests were unchanged at `78bc08e`. These findings
describe behavior at the time of review. They do not establish when a defect
was introduced.

The criteria were the [rewriting constraints](AGENTS.md#non-negotiable-constraints),
the [IR contract](ir.md) and the [ISA implementation guide](isa/README.md).
Some defects affect several backends through shared code. The table lists
the targets on which each failure was reproduced.

## Rewriting failures

| Finding | Affected targets | Observed before → after |
| --- | --- | --- |
| [1. Overlapping memory operations](#1-overlapping-memory-operations) | `x86`, `x86_64` | 42 → 0 |
| [2. Live stack slot](#2-live-stack-slot) | `x86_64` | 43 → 75 |
| [3. Calls into function interiors](#3-calls-into-function-interiors) | `x86_64`, `riscv32`, `riscv64` | 42 → SIGILL |
| [4. Alternate Thumb entries](#4-alternate-thumb-entries) | `cortex_m3`, `cortex_m4`, `cortex_m7`, `cortex_m33`, `armv7a_thumb` | 7 → SIGILL |
| [5. Code read as data](#5-code-read-as-data) | All five Thumb targets, `armv7a`, `aarch64`, `mips32`, `mips32le`, `mips64`, `mips64le` | 32-bit Arm 2 → 8, A64 0 → 10, MIPS 0 → 73 |
| [6. PowerPC branch joins](#6-powerpc-branch-joins) | `ppc32`, `ppc64`, `ppc64le` | 42 → 255 |
| [7. A32 address construction](#7-a32-address-construction) | `armv7a` | 27 → SIGILL |
| [8. Raw RIP-relative references](#8-raw-rip-relative-references) | `x86_64` | Six live bytes replaced with `ff` |

Numbers in the table are process exit values. SIGILL means the rewritten
program executed an illegal instruction. Finding 8 was verified by inspecting
the raw image and receipt. The other seven findings were verified by execution.

### 1. Overlapping memory operations

The [SLEIGH state lookup](isa/sleigher/sla.py#L2462) includes the access
width in the memory state. [StateSpace equality](ir.py#L66) therefore
distinguishes a four-byte store from a one-byte load. The
[outliner](optimizers/outliner.py#L1238) treats those states as disjoint
even when the operands use exactly the same address.

In both modes, the original function stored 42 through EAX or RAX and
then loaded the low byte through the same pointer. Compaction moved the
load into a shared body called before the store. The load read zero.
Separate Unicorn runs of the three functions changed their return values
from 42, 86 and 132 to 0, 0 and 0.

To reproduce, place three functions at `0x410140`, `0x410240` and
`0x410340`. Use these bytes with `(NN, MM)` equal to `(2a, 01)`,
`(2b, 02)` and `(2c, 03)`, respectively.

```text
83c101 83c202 83c103 83c204 c700 NN000000 0fb610
83c105 83c106 83c107 83c108 6bc2 MM c3
```

Point EAX at a separate zeroed word for each call. Call the second,
third and first functions in that order and exit with the last result.
An unused function of 127 NOPs and a RET at `0x410440` provides space.

**Fixed.** The [outliner](optimizers/outliner.py#L1215) now groups memory
dependencies by address space in scalar and batched checks. Access widths
remain available for stack analysis. When only some sites can share the
full sequence, the remaining sites can still share a contiguous subset.
The [x86 execution tests](test/optimizers/test_memory_order.py) check
emitted order, return values and final memory for both load/store orders,
overlapping stores and independent loads. The
[GPU test](test/gpu/test_gpu_decode.py#L1124) checks the conflict masks.

### 2. Live stack slot

The [x86-64 stack check](isa/x86_64/isa.py#L720) can skip the return-slot
walk when it sees no explicit access below the current RSP. A later stack
adjustment can expose a saved value at the new RSP.

Use the layout from finding 1 with RDI set to 42 and these three bodies,
varying `NN` from 01 through 03.

```text
57 4883c408 83c101 83c202 83c603 83c104 83c205 83c606
4883ec08 58 4883c0 NN c3
```

The function pushes RDI, adds eight to RSP, performs arithmetic, subtracts
eight from RSP and pops RAX. The inserted call at `0x410145` overwrote the
saved 42 with its return address `0x41014a`. Adding one yielded an exit
byte of 75. Forcing the existing full walk rejected the unsafe site.

**Correction.** Follow later stack adjustments on every continuation until
the slot is proven dead. [IA-32 already requests this walk](isa/x86_32.py#L245).
Include a control that overwrites the slot before reading it.

### 3. Calls into function interiors

For fixed-address ELFs, [codezip](codezip.py#L305) leaves interior scanning
to each backend. On these three targets, the [uplifter](uplifter.py#L251)
can discover a reference while checking a candidate ending and
[discard it before registering an incoming reference](uplifter.py#L305).
The [function remover](optimizers/function_remover.py#L30) then releases
the enclosing function.

In a stripped, fixed-address executable, export only `live` at `0x410120`
and `unused` at `0x410150`. Start `live` with four bytes of NOPs, then
return 42. From `0x410000`, issue `call live+4` or `jal ra,live+4`.
Disable RISC-V compression and relaxation for this example. The decoder
reported the correct target `0x410124`. The receipt nevertheless freed
both functions, including all 10 bytes of `live` on x86-64 or all 12 bytes
on RISC-V. Calling `live` directly preserved 42 and freed only `unused`.

**Resolved for confirmed control flow.** Codezip now warns and preserves
the whole function before removal and outlining. The [regression tests](test/test_interior_control_flow.py)
exercise the stripped executables above, external jumps, resolved RISC-V
calls and a live function with an otherwise profitable outline.

### 4. Alternate Thumb entries

The [uplifter](uplifter.py#L259) registers the second halfword of a wide
instruction as a possible entry only when [codezip supplies a mixed-state
decoder](codezip.py#L507). An all-Thumb image can also enter that halfword.

At `0x0800100c`, emit `.inst.w 0xf2402007` followed by `bx lr`. A BL from
`0x08001000` to `0x0800100e` executes `movs r0,#7` and returns. All five
Thumb targets decoded the direct destination but freed the entire six-byte
function. The rewritten programs hit SIGILL.

**Correction.** Protect independently reachable halfwords in pure Thumb
and mixed-state images. Check the receipt and the original bytes at both
the primary and alternate entries.

### 5. Code read as data

Only PowerPC currently supplies the [accessed-code set](uplifter.py#L271)
to the address scanner. An ordinary reference to a function entry keeps
the function live, but the [protection check](codezip.py#L91) and
[tail matcher](optimizers/tail_merger.py#L172) can still allow a branch
to replace the first word. A data load observes the replacement bytes.

- **Arm and AArch64.** Create three identical leaf functions, each adding
  the constants 2 through 10 to R0 or X0 and returning. Use PC-relative
  LDRs to read their entry words and exit with the low byte of the first
  word. Tail sharing changed two entries. All six 32-bit Arm targets
  changed from 2 to 8. AArch64 changed from 0 to 10.
- **MIPS word reads.** Place identical 40-byte functions at `0x800120`
  and `0x800180`. Each has eight ADDIU instructions followed by JR RA
  and a NOP slot. Load both entry words and XOR them. The result changed
  from 0 to 73 on all four targets.
- **MIPS byte reads.** Replace the two loads with `lbu $4,0x121($8)`
  using `$8 = 0x800000`. The [scanner](isa/mips/__init__.py#L309) checks
  the exact effective address against instruction starts. It missed the
  byte at entry + 1 and freed the whole function. The byte changed from
  66 on big-endian targets or 0 on little-endian targets to 255.

**Correction.** Distinguish control transfers from data accesses and
protect every instruction overlapped by a known access span during both
removal and outlining. Test reads at the entry, within a word and across
instruction boundaries.

### 6. PowerPC branch joins

At a forward branch target, the original scanner restored candidates
saved for register loads. A second LIS replaced the previous value even
when the taken branch bypassed that instruction.

```asm
li    3,0
cmpwi 3,0
lis   12,0x81
beq   .+8
lis   12,0x82
addi  12,12,0x120
lwz   3,0(12)
```

The branch is taken. The scanner kept `0x820120` and freed `0x810120`,
where the first instruction was `li 3,42`. The loaded word's low byte
changed from 42 to 255 on all three PowerPC targets. A raw variant using
MTCTR and BCTR also lost the taken destination, `0x12345678`, while
preserving `0x12355678`.

**Fixed.** The [PowerPC scanner](isa/powerpc/__init__.py#L401) merges
tracked register values at forward branch targets before evaluating the
consumer. The [execution tests](test/test_recr_powerpc.py#L131) exercise both
outcomes with LWZ and MTCTR/BCTR on all three targets. They check that
both destinations stay intact and only the spare function is reclaimed.

### 7. A32 address construction

The [A32 scanner](isa/armv7a.py#L270) tests an immediate MOV as a complete
address. Only MOVW contributes a candidate low half for MOVT.

```asm
mov  r3,#128
movt r3,#0x800
blx  r3
```

This sequence calls `0x08000080`. The live eight-byte function returns 27.
Codezip freed it alongside the unused function at `0x08000088`, producing
SIGILL on the call.

**Fixed.** The [A32 scanner](isa/armv7a.py) now considers immediate MOV
and MVN values as possible low halves for MOVT. The
[execution test](test/test_recr_arm.py) checks BLX and BX with ARM and
Thumb destinations. Each compacted image still returns 27 and only the
eight bytes at `0x08000088` are reclaimed.

### 8. Raw RIP-relative references

The [ordinary x86-64 address scan](isa/x86_64/isa.py#L450) handles ELF
and PE. The [additional raw scan](uplifter.py#L295) checks candidate
endings with an empty set of regular references.

In a raw executable region, protect the entry at `0x401100` and give it
the bytes `48 8d 05 f9 00 00 00 ff e0`. The LEA computes `0x401200`
and the indirect jump transfers there. The receipt marked the six-byte
target free and its bytes changed from `b8 2a 00 00 00 c3` to six
`ff` bytes. The equivalent fixed-address ELF preserved the target.

**Correction.** Include executable raw mappings in ordinary RIP-relative
reference recovery, even when no ending is eligible for sharing.
