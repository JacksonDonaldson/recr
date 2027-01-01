# Instruction edge cases

Codezip prioritizes real compiler-generated functions. This tracker records
reproduced failures that depend on unusual instruction sequences or on how
a program observes its own code. A synthetic example establishes what can
go wrong. Its frequency in compiler output is a separate question.

The results below come from the linked reviews at their recorded revisions.
Keep the original disposition when copying a case. Revisit it if a compiler
or a real binary exhibits the trigger, and record the toolchain, flags and
relevant instructions.

## Live stack slot after adjusting RSP

**x86-64 · [ISA audit #2](ISA_AUDIT.md#2-live-stack-slot) · Exit 43 → 75**

With RDI set to 42, the function saves that value, moves RSP past it, then
brings the same slot back to the top of the stack without writing it again.

```asm
push rdi
add  rsp, 8
; repeated arithmetic on ECX, EDX and ESI
sub  rsp, 8
pop  rax
add  rax, 1
ret
```

During the arithmetic, 42 is still live at `[rsp-8]`. The later `pop` reads
it at `[rsp]`, so the [red-zone check](isa/x86_64/isa.py#L720) sees no
explicit access below the current RSP and skips the full stack walk.
Codezip inserted a call at `0x410145` that wrote `0x41014a` over 42.
The low byte after adding one was `0x4b` (75). Forcing the full walk
rejected the site. A full overwrite before the read would make the old
value dead.

To reproduce, place these bytes at `0x410140`, `0x410240` and `0x410340`,
with `NN` set to `01`, `02` and `03` respectively. Supply 127 NOPs and a RET
as an unused function at `0x410440`. Call the second, third and first
functions in that order and exit with the last result.

```text
57 4883c408 83c101 83c202 83c603 83c104 83c205 83c606
4883ec08 58 4883c0 NN c3
```

Neither GCC 16.2 nor Clang 23.1 emitted this exact push/add and sub/pop
pattern for [sample.c](test/sample.c) at `-O0`, `-O1`, `-O2`, `-O3`,
`-Os` or `-Oz`. Both emitted direct `[rsp-8]` accesses for a separate
volatile local at `-O2`. That ordinary red-zone usage already triggers
the walk.

## Outlining moves a call whose callee reads the return address

**x86-64 · x86 ISA review #1 · `70217b4`**

Three callers at `0x1000`, `0x1100` and `0x1200` run the same 18 bytes of
arithmetic, call a helper at `0x2000` and return. The helper copies its
return address into RAX before returning normally.

```asm
; Each caller
add ecx, 1
add edx, 2
add esi, 3
add ecx, 4
add edx, 5
add esi, 6
call helper
ret

helper:
mov rax, [rsp]
ret
```

Give the outliner 256 free bytes at `0x3000`. It replaces the arithmetic
with a five-byte call to the shared routine. In the first caller, the
original call to the helper moves from `0x1012` to `0x1005`. Unicorn
reported these values in RAX on return from the first caller.

| Call to the helper | Before outlining | After outlining |
| --- | --- | --- |
| `call rel32` | `0x1017` | `0x100a` |
| `call rdi` with RDI set to `0x2000` | `0x1014` | `0x1007` |

**Fixed.** Both x86 modes now keep original calls in place. The
[regression test](test/optimizers/test_x86_barriers.py) runs both forms
before and after outlining. A short jump at `0x1005` skips 11 reclaimed
bytes to reach the original call at `0x1012`. RAX still holds `0x1017`
or `0x1014`, respectively. The three callers save 14 bytes after paying
for the jumps and the shared routine. See also the
[AArch64 case](#a-callee-reports-the-numeric-return-address).

## Alternate Thumb entries

**Cortex-M3, M4, M7, M33 and ARMv7-A Thumb · [ISA audit #4](ISA_AUDIT.md#4-alternate-thumb-entries) · Exit 7 → SIGILL**

In a Thumb-only image, place `40 f2 07 20 70 47` at `0x0800100c`. The
declared entry decodes as `movw r0, #0x207` followed by `bx lr`. A `bl`
at `0x08001000` calls `0x0800100e`, where the second halfword of the
`movw` decodes on its own as `movs r0, #7`. Both paths share the same
`bx lr`. Only the alternate entry runs in this example.

In the audit, Codezip decoded the call target but only registered such
halfwords as possible entries in mixed ARM/Thumb images. It reclaimed
all six bytes on all five targets.

At `58c108e`, Codezip followed the direct call from the ELF entry point,
warned about the interior target and preserved all six bytes. On all five
targets, the receipt listed only an unused two-byte function at
`0x08001020`, and QEMU returned 7 before and after compaction.

## Code read as data

**Arm, Thumb, AArch64 and MIPS · [ISA audit #5](ISA_AUDIT.md#5-code-read-as-data)**

Like [BUGS2 #102](#a-local-pointer-reads-a-moved-instruction), these
synthetic probes depend on the original instruction bytes. A branch to a
shared tail can preserve the function's return value while changing the
word a load reads at its entry.

- **Arm, Thumb and AArch64.** Three identical leaf functions add 2 through 10 to
  R0 and return. PC-relative `ldr` instructions read their entry words.
  Tail sharing replaced two entries with branches. The low byte of the
  first word changed from 2 to 8 on all six 32-bit targets. The AArch64
  version using X0 changed from 0 to 10.
- **MIPS word reads.** Two identical functions at `0x800120` and `0x800180`
  each contain eight `addiu` instructions, `jr $ra` and a delay-slot `nop`.
  The XOR of their entry words gave exit 0 before compaction and 73
  afterward on MIPS32 and MIPS64 in both byte orders.
- **MIPS byte read.** With `$8 = 0x800000`, `lbu $4,0x121($8)` reads the
  byte at `entry + 1`. The scanner matched only instruction starts,
  so Codezip reclaimed the whole function. The byte changed from 66
  (big-endian) or 0 (little-endian) to 255.

Clang 23.1.8 with `--target=mips-linux-gnu -O2` emitted `lbu $2, 1($4)`
when C explicitly read `((const unsigned char *)f)[1]` through a function
pointer. [GCC 15.2's Arm FDPIC unwinder](https://github.com/gcc-mirror/gcc/blob/releases/gcc-15.2.0/libgcc/unwind-arm-common.inc#L212-L224)
reads the handler's first instruction to identify the signal frame layout.
These examples show where instruction reads occur. Only the audit probes
demonstrated a change after compaction.

## WONTFIX instruction cases

### A jump enters another function at its final instruction

**x86-64 · [BUGS2 #20, direct branch](BUGS2.md#20--wontfix--29b1610--a-direct-branch-into-a-function-interior-fails-to-keep-it-live)**

In a sectionless fixed-address ELF, put `eb 01 90 c3` at `0x401000`,
followed by a pointer to that entry. Export two adjacent two-byte functions.
The first jumps over the second function's NOP directly to its RET at
`0x401003`. That jump is the only external reference to the second
function. Codezip decoded the jump, recorded no incoming reference and
wrote `eb 01 ff ff`, erasing the live RET.

Codezip now protects the whole function for a confirmed external branch
or call, including the [audit #3 example](ISA_AUDIT.md#3-calls-into-function-interiors).

### A local pointer reads a moved instruction

**x86-32 · [BUGS2 #102](BUGS2.md#102--wontfix--ae20839--outlining-leaves-an-x86-32-callpop-pointer-aimed-at-reclaimed-bytes) · Exit 144 → 255**

Three functions use `call next`, `pop edx` and `add edx,tail-next` to
form a pointer to their own `tail`. After repeated arithmetic, a conditional
jump targets `tail` and `movzx eax,byte [edx]` reads its NOP as data.
The scanner found the pointer. Outlining moved the first tail from
`0x804904e` to `0x804902a` and updated the jump alone. Under QEMU the
stale pointer read `ff` in place of `90`. The unusual dependency is the
read of the function's own instruction byte. The call/pop idiom alone
does not trigger the failure.

### A callee reports the numeric return address

**AArch64 · [BUGS2 #76](BUGS2.md#76--wontfix--1af6129--aarch64-outlining-changes-the-return-address-observed-by-a-callee) · Exit 200 → 172**

Three callers save X29 and X30, run the [repeated arithmetic](test/optimizers/test_aarch64_outliner.py#L16),
call a helper with `bl`, restore the registers and return. The helper
returns X30 in X0. Moving the last `bl` changed the link address from
`0x10101c8` to `0x10101ac`, changing the exit byte under QEMU.
The old X30 was dead, but the program consumed the new address as data.
This observation is possible from C. Clang 23.1 for AArch64 emitted
`mov x0, x30` for a helper returning `__builtin_return_address(0)` at
`-O2`. The probe specifically depends on the address's numeric value.

### An alternate entry falls through to a jump inside a MOV

**x86-32 · [BUGS2 #92](BUGS2.md#92--wontfix--c26d574--a-forced-x86-hook-overlooks-fallthrough-from-a-declared-alternate-entry) · recr only**

In a raw image, `b8 90 eb 0d 00 c3` at `0x1000` decodes as MOV and RET.
A declared entry at `0x1001` instead executes a NOP and the jump at
`0x1002` to `0x1011`. With `--codezipless`, a forced `@@fn` hook at
`0x1010` replaced the destination with part of its jump displacement.
The ordinary hook was rejected. Declaring the alternate entry directly
at `0x1002` also caused the forced hook to be rejected.

## Related WONTFIX cases involving layout

These probes use ordinary instructions. Their triggers depend on how the
image or function boundaries are described.

| Source | Trigger and observed result |
| --- | --- |
| [BUGS2 #115](BUGS2.md#115--wontfix--e9094cd--joining-split-ghidra-ranges-exposes-a-live-fragment-to-removal) · x86-64 ELF | A call targets `0x401013`, the second fragment of a split function. Joining the fragments across a one-byte NOP made the target interior as in #20. Codezip cleared all nine bytes, including the callee. |
| [BUGS2 #69](BUGS2.md#69--wontfix--56e342f--a-pie-reference-instruction-crossing-adjacent-mappings-is-missed) · x86-64 PIE | An executable mapping ends after the first two bytes of a RIP-relative LEA at `0xffe`. The next mapping contains the rest and an indirect jump. Scanning them separately lost the target at `0x1119`. QEMU went from exit 42 to SIGILL. |
| [BUGS2 #43](BUGS2.md#43--wontfix--0f5ad98--skipping-a-raw-function-drops-protection-for-its-mapped-bytes) · x86-64 raw | An outer function spans two regions split after the first byte of `90 90 c3`. An inner function covers the last two bytes. Skipping the outer extent left the inner one reclaimable. Execution from the declared entry falls through into `90 ff ff`. |

The first review's [two #20 cases](BUGS.md#20--29b1610--two-live-targets-can-be-reported-as-free)
are [deferred](BUGS.md#L76). One treats a call's own continuation as
a separate target when the caller is missing from the export. The other
forms a callee address with RIP-relative LEA, related to audit #8.
Neither carries a WONTFIX label.

## Proposed moves from the ISA audit

This tracker includes the [stack slot](#live-stack-slot-after-adjusting-rsp),
[alternate Thumb entries](#alternate-thumb-entries) and
[instruction byte reads](#code-read-as-data) from the audit. The
general issue of protecting every instruction overlapped by a data read
remains open in [#5](ISA_AUDIT.md#5-code-read-as-data).

| Finding | Recommendation | Reason |
| --- | --- | --- |
| [#3 Calls into function interiors](ISA_AUDIT.md#3-calls-into-function-interiors) | Keep as a regression | The original call skips four bytes of entry padding. A call to a joined fragment can have the same effect, as in BUGS2 #115. Codezip now protects confirmed external transfers. |
| [#1 Overlapping memory operations](ISA_AUDIT.md#1-overlapping-memory-operations) | Keep | GCC 16.2 at `-O2` emitted a 32-bit store and a byte load through the same address for volatile C accesses. |
| [#6 PowerPC branch joins](ISA_AUDIT.md#6-powerpc-branch-joins) | Keep | Clang 23.1 at `-O2` emitted two paths loading different high halves with LIS and a shared ORI before an indirect call. The audit also loses a branch destination independently of reading code as data. |
| [#7 A32 address construction](ISA_AUDIT.md#7-a32-address-construction) | Keep | Arm GCC 15.2 at `-march=armv7-a -marm -O2` emitted the exact `mov r3,#128`, `movt r3,#2048`, `blx r3` sequence for a C call to `0x08000080` followed by adding one to the result. |
| [#8 Raw RIP-relative references](ISA_AUDIT.md#8-raw-rip-relative-references) | Keep | GCC 16.2 at `-O2 -fPIE` used RIP-relative LEA to take a function address. The audit lost the reference in a raw image even when the instruction fit in one mapping, unlike BUGS2 #69. |

The compiler checks establish the instruction patterns only. The linked
reviews supply the evidence of changed output after rewriting.
