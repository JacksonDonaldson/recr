# CPU outlining audit

Run the complete audit from the project root, or select one build.

```sh
make -C test e2e-outline-audit
make -C test e2e-outline-audit ARCH=ppc64_elfv1
make -C test e2e-outline-audit ARCH=ppc64le_elfv1
make -C test e2e-outline-audit ARCH=cortex_m7_sp_hard
```

The [runner](audit_outlining.py) uses Zig and QEMU user mode. Set `ZIG`
or the uppercased target or ISA name followed by `_QEMU` to override a tool.
The emulator names are `qemu-i386`, `qemu-x86_64`, `qemu-arm`, `qemu-aarch64`,
`qemu-riscv32`, `qemu-riscv64`, `qemu-mips`, `qemu-mipsel`, `qemu-mips64`,
`qemu-mips64el`, `qemu-ppc`, `qemu-ppc64` and `qemu-ppc64le`.
The runner tries the static variants first. It writes sources, input and
rewritten ELFs and `results.json` under `test/build/outline-audit/<target>/`.
After verifying the rewritten images, the audit checks the
[net byte minimum](README.md#compactness-minima) for each target. Use
`RAISE_MINIMA=1` to record gains for the selected targets.

## ABI coverage

The [target list](outline_corpus.py) includes every registered ISA and
18 additional ABI configurations. Existing `ARCH` names still work.

- Cortex-M3 runs soft float. Cortex-M4, M7, M33, ARMv7-A ARM and
  ARMv7-A Thumb use soft float by default. Append `_softfp` or `_hard`
  for the other float configurations. On M7 these select FPv5 double.
  Use `_sp_softfp` or `_sp_hard` for FPv5 single. The
  [firmware checks](README.md#arm-pcre2-firmware) also cover mixed state.
- `riscv32` and `riscv64` use ILP32D and LP64D. Select the integer or
  single-float ABI with `riscv32_ilp32`, `riscv32_ilp32f`,
  `riscv64_lp64` or `riscv64_lp64f`.
- `ppc64` and `ppc64le` use ELFv2. Big-endian `ppc64_elfv1` and
  little-endian `ppc64le_elfv1` use Zig assembly output and GNU
  `powerpc64-linux-gnu-as` and `powerpc64-linux-gnu-ld`. The driver
  calls through function descriptors. The audit reads the first word of
  each descriptor in ELF byte order, lifts the code at that address and
  checks that the complete `.opd` section is unchanged.

The runner checks each ARM, RISC-V and PowerPC ELF before execution. ARM and
RISC-V C cases pass an unsigned integer, a float and a double across
compilation units. The runner independently computes the nine expected
result words for each input using the arguments' bit patterns.

## What counts

The [generator](outline_corpus.py) places the same eight arithmetic
instructions in three functions per family. Labels mark the exact window.
One family interleaves stack traffic. Each positive family has a negative
variant that makes the overwritten stack slot or link register observable.
A bare leaf is itself a negative control where returning requires the
incoming link register. On x86 the return address already lives on the
stack. RISC-V can use any eligible register that is dead at every site.

All functions are lifted together for cross-reference recovery. The
RISC-V analysis also receives the lifted `noop` callee so it can check
the actual return path. The callee is outside the measured families. Each
family then competes for its own 256 bytes of nearby executable space
so other families cannot consume its placement. The runner exercises
the shared CPU outliner directly, with interior-reference and PPC64 local
entry protection. Function removal contributes no space. The audit does
not exercise CLI format checks, Ghidra, loader or unwind policy, or GPU
backends. Cortex-M images run Thumb code in QEMU user mode.

- **Positive windows** count all sites sharing the complete marked sequence,
  including the retained copy. The denominator includes deliberately difficult cases such
  as barriers and calls that must stay at their original address. A miss
  can represent a necessary restriction. The sizes of these synthetic
  families have no relationship to their frequency in production binaries.
- **Accepted** counts positive windows independently passing
  `is_outlinable` and either the call or suffix checks in their original order.
  Layout, matching and profitability can still prevent extraction.
- **Live checked** counts negative windows that cannot safely take a call.
  They may share a tail through a non-linking jump. The runner verifies
  original bytes at the shared target and at surviving instructions. Every emitted call
  must reach its assigned body and continuation. A tail branch must have
  a single target containing the exact original suffix. The runner checks fixed
  instructions, file size, and output words from three inputs under QEMU.
  Fixed instructions include original x86-32, x86-64, RISC-V, MIPS and PowerPC calls, PowerPC
  barriers and TOC setup, recursive ARM calls and ARM PC-relative data.
- **C rewrites** count functions with any extraction out of nine C
  functions per target. Each set of three uses `-O2`, `-Os` or `-Os -fPIC`.
  The independent `compiler_candidates` scan looks for profitable identical
  contiguous runs in eligible functions passing the ISA checks before layout.
  It charges each site for a required jump over reclaimed space.
  Compiler output can change with the toolchain.
- **Net bytes** equal the increase in free space across all families,
  including compiled cases and independent extractions in negative controls.
  The runner adds unused tails and skipped ranges, then subtracts shared
  bodies and returns. New calls and jumps occupy live bytes.

The JSON records protection reasons, eligible functions, functions in
profitable matches, window checks, pre-placement plans, actual rewrites,
complete windows and shared bodies. A match can cover more or less than
the marked window. Use the rejection stage and the disassembly together
when diagnosing a miss. `required_families` guards successful assembly
cases against regression. Extend it as additional families start passing.

## Results with tail sharing

Zig 0.17.1 generated 3,822 measured functions. All 36 rewritten
images reproduced the original outputs under QEMU. Each row shows
per-image counts. Grouped targets had identical results.

| Targets | Full windows | Accepted | Live checked | C rewrites | Net bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| x86 | 42/42 | 42 | 42/42 | 1/9 | 1,301 |
| x86_64 | 42/42 | 42 | 42/42 | 9/9 | 1,513 |
| riscv32, riscv32_ilp32f | 87/87 | 87 | 90/90 | 9/9 | 1,880 |
| riscv32_ilp32, riscv64 | 87/87 | 87 | 90/90 | 9/9 | 1,916 |
| riscv64_lp64, riscv64_lp64f | 87/87 | 87 | 90/90 | 9/9 | 1,880 |
| cortex_m3, cortex_m4, cortex_m4_softfp, cortex_m4_hard | 39/39 | 39 | 42/42 | 7/9 | 1,070 |
| cortex_m7, cortex_m7_softfp, cortex_m7_sp_softfp | 39/39 | 39 | 42/42 | 7/9 | 1,070 |
| cortex_m7_hard, cortex_m7_sp_hard | 39/39 | 39 | 42/42 | 9/9 | 1,090 |
| cortex_m33, cortex_m33_softfp | 39/39 | 39 | 42/42 | 9/9 | 1,066 |
| cortex_m33_hard | 39/39 | 39 | 42/42 | 6/9 | 1,060 |
| armv7a, armv7a_softfp, armv7a_hard | 39/39 | 39 | 42/42 | 9/9 | 1,256 |
| armv7a_thumb, armv7a_thumb_softfp | 39/39 | 39 | 42/42 | 9/9 | 1,066 |
| armv7a_thumb_hard | 39/39 | 39 | 42/42 | 6/9 | 1,060 |
| aarch64 | 39/39 | 39 | 42/42 | 9/9 | 1,156 |
| mips32, mips32le | 39/39 | 39 | 42/42 | 9/9 | 1,104 |
| mips64, mips64le | 39/39 | 39 | 42/42 | 9/9 | 1,160 |
| ppc32 | 39/39 | 39 | 42/42 | 6/9 | 1,352 |
| ppc64, ppc64le, ppc64_elfv1, ppc64le_elfv1 | 39/39 | 39 | 42/42 | 9/9 | 1,428 |

Of 3,800 functions in profitable matches, 2,765 were rewritten using
1,157 shared bodies. The outliner retained 627 of those bodies in place.
Net savings totaled 46,736 bytes. All 1,698 positive windows shared
their complete sequence and all 1,800 live controls passed. The compiler
scan identified 296 candidates and the outliner rewrote 293 C functions.

### What changed

A tail branch leaves the caller's return address and registers intact.
It can therefore share arithmetic and restores even when the original
return needs a live link. A branch to a retained ending also avoids the
cost of allocating another copy. The audit charges only the sites that
actually change and any separately placed code.

On each RISC-V build the 45 `live_return_*` controls also return `t0` to an unlifted caller.
The other 45 controls read it locally. Both sets read `ra` before a
possible restore. The audit checks the call destination, the register
encoded in the shared return, the marked instructions and QEMU output.

All nine C samples per RISC-V target now share code even though they
return without overwriting `t0` after calling `bump`. The previous audit
with a fixed `t0` rewrote none. The [RISC-V CLI tests](../optimizers/test_riscv_outliner.py)
exercise both `t0` and `t6`, including calls through pointers loaded
from memory, conditional overwrites and reads after nested returns.

On PowerPC, `before` and `between` retain the original calls at their
original addresses. The `context` family leaves SYNC in place.

The ARM and PowerPC `stack` cases use a non-linking branch to the same
sequence of arithmetic, stack accesses, frame restore and return. This
preserves the stack pointer and link register at each access. The
[stack tests](../optimizers/test_stack_tails.py) also check mismatched
offsets, reach, encoding failures and competition with a larger subset.

All 18 PPC64 ELFv2 C functions have a local entry eight bytes past a verified
TOC setup. The
[ELFv2 CLI test](../test_recr_powerpc.py) exercises global and local
calls with distinct TOC values and checks three protected variants.

### Earlier improvements

The clearest reproducer is `direct` versus `varied`. With identical
setup on x86 and RISC-V, the full match includes instructions on both
sides of a call. Reordering them together would cross the call. Varying
argument setup on x86 or frame sizes on RISC-V used to make the difference
between success and failure. Both variants now extract the arithmetic.

After the normal selection pass, the outliner tries contiguous subsets of
failed intersections on unclaimed blocks. It uses the index's first
occurrence of each canonical encoding in each block. A gap ends the run.
It ranks candidates by savings after safety checks and preserves priority
for original plans during layout retries and placement. Further layout
or reach failures can still reject a plan.

On x86-32, subset selection alone extracted 33 of 42 windows and saved
390 bytes. In `before` and `between`, a jump over reclaimed bytes keeps
the later call at its original PC. These six sites saved another 52 bytes
after paying for the jumps and shared code. Tracking the push and pop in
`context` allowed the last three windows and saved another 32 bytes.

On Cortex-M3 and AArch64, the `recursive` family calls the fixed entry
and `context` uses ADR to form the address of another function. Keeping
these instructions in place allowed six more windows on each target and
saved 100 bytes on Cortex-M3 and 96 bytes on AArch64. Separate
[CLI tests](../optimizers/test_arm_outliner.py) use the incoming link and
ADR result in a recursive computation and check that calls into the
interior and ADRs pointing inside the function prevent rewriting.

### Remaining restrictions

- **x86 and RISC-V** also scan for alternate entries and data references
  into a proposed ending. A possible reference from an alternative decoding
  can rule out a match.
- **x86-32** rejects call matches with unpaired calls to the next
  instruction or partial stack operations.
- **RISC-V call outlining** requires a known eligible entry for proofs about a direct
  or statically resolved callee. A possible read of the outline link or
  a path that returns it from the rewritten function blocks extraction.
- **ARM and PowerPC** share selected stack accesses in identical endings
  of terminal blocks. ARM still excludes
  literal accesses and AArch64 ADRP. PowerPC still excludes traps,
  reservations and unrecognized ELFv2 entry layouts.

See [TODO.md](../../TODO.md) for follow-up work. The corpus covers a
subset of ABI and execution environments.
