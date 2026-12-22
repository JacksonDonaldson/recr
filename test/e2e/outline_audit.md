# CPU outlining audit

Run the complete audit from the project root, or select a registered ISA.

```sh
make -C test e2e-outline-audit
make -C test e2e-outline-audit ARCH=ppc64le
```

The [runner](audit_outlining.py) uses Zig and QEMU user mode. Set `ZIG`
or the uppercased ISA name followed by `_QEMU` to override a tool.
The emulator names are `qemu-i386`, `qemu-x86_64`, `qemu-arm`, `qemu-aarch64`,
`qemu-riscv32`, `qemu-riscv64`, `qemu-ppc`, `qemu-ppc64` and `qemu-ppc64le`.
The runner tries the static variants first. It writes sources, input and
rewritten ELFs and `results.json` under `test/build/outline-audit/<isa>/`.

## What counts

The [generator](outline_corpus.py) places the same eight arithmetic
instructions in three functions per family. Labels mark the exact window.
One family interleaves stack traffic. Each positive family has a negative
variant that makes the overwritten stack slot or link register observable.
A bare leaf is itself a negative control where returning requires the
incoming link register. On x86 the return address already lives on the
stack. RISC-V outlines with t0 and leaves ra untouched.

All functions are lifted together for cross-reference recovery. Each
family then competes for its own 256 bytes of nearby executable space
so other families cannot consume its placement. The runner exercises
the shared CPU outliner directly, with interior-reference and PPC64 local
entry protection. Function removal contributes no space. The audit does
not exercise CLI format checks, Ghidra, loader or unwind policy, CUDA,
or every ABI. For example, PPC64 uses ELFv2 and the Cortex-M3 build
runs Thumb code in QEMU user mode.

- **Positive windows** count only complete extractions of the marked
  sequence. The denominator includes deliberately difficult cases such
  as barriers and calls that must stay at their original address. A miss
  can represent a necessary restriction. The sizes of these synthetic
  families have no relationship to their frequency in production binaries.
- **Accepted** counts positive windows independently passing
  `is_outlinable` and either the call or suffix checks in their original order.
  Layout, matching and profitability can still prevent extraction.
- **Unsafe** counts marked negative windows verified intact. A separate
  epilogue in the same function can still be outlined. Every emitted call
  must reach its assigned body and continuation. A tail branch must have
  a single target containing the exact original suffix. The runner checks fixed
  instructions, file size, and output words from three inputs under QEMU.
  Fixed instructions include original x86-32 and PowerPC calls, PowerPC
  barriers and TOC setup, recursive ARM calls and ARM PC-relative data.
- **C rewrites** count functions with any extraction out of nine C
  functions per target. Each set of three uses `-O2`, `-Os` or `-Os -fPIC`.
  The independent `compiler_candidates` scan looks for profitable identical
  contiguous runs in eligible functions passing the ISA checks before layout.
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

## Results with PowerPC call preservation, shared endings and ELFv2 entries

Zig 0.17.1 built the same 834 functions before and after these changes.
All nine rewritten images reproduced the original outputs. The baseline
includes subset selection and fixed call sites on x86-32 and ARM.

| Target | Windows before | Windows after | Accepted | Unsafe intact | C rewrites after | Bytes before | Bytes after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| x86 | 42/42 | 42/42 | 42 | 42/42 | 0/9 | 474 | 474 |
| x86_64 | 42/42 | 42/42 | 42 | 42/42 | 9/9 | 556 | 556 |
| riscv32 | 39/45 | 39/45 | 39 | 45/45 | 9/9 | 1,036 | 1,036 |
| riscv64 | 39/45 | 39/45 | 39 | 45/45 | 9/9 | 1,036 | 1,036 |
| cortex_m3 | 36/39 | 39/39 | 39 | 42/42 | 7/9 | 688 | 746 |
| aarch64 | 36/39 | 39/39 | 39 | 42/42 | 9/9 | 792 | 860 |
| ppc32 | 27/39 | 39/39 | 39 | 42/42 | 6/9 | 528 | 732 |
| ppc64 | 27/39 | 39/39 | 39 | 42/42 | 9/9 | 448 | 796 |
| ppc64le | 27/39 | 39/39 | 39 | 42/42 | 9/9 | 448 | 796 |

The number of functions in profitable matches increased from 810 to 828,
actual rewrites from 397 to 442, shared bodies from 137 to 152, and net
savings from 6,006 to 7,032 bytes. Complete extractions rose from 315 to
357 of 369 positive windows. All 384 unsafe windows stayed intact. The
compiler scan identified 67 candidates, up from 49. All 67 were rewritten.

### What changed

On PowerPC, `before` and `between` retain the original calls at their
original addresses. The `context` family leaves SYNC in place. Together
these recover nine more full windows and 120 bytes per target.

The ARM and PowerPC `stack` cases use a non-linking branch to the same
sequence of arithmetic, stack accesses, frame restore and return. This
preserves the stack pointer and link register at each access. The
[stack tests](../optimizers/test_stack_tails.py) also check mismatched
offsets, reach, encoding failures and competition with a larger subset.

All 18 PPC64 C functions have a local entry eight bytes past a verified
TOC setup. Allowing those entries saved 144 bytes per byte order. The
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

- **x86-32** rejects unpaired calls to the next instruction and partial
  stack operations. The compiler scan found no qualifying runs in its
  nine C functions.
- **RISC-V** keeps t0 live before an ordinary call because its callee
  might inspect it.
- **ARM and PowerPC** share stack accesses only in identical endings of
  single-block functions with a supported return. ARM still excludes
  literal accesses and AArch64 ADRP. PowerPC still excludes traps,
  reservations and unrecognized ELFv2 entry layouts.

See [TODO.md](../../TODO.md) for follow-up work. The corpus covers a
subset of ABI and execution environments.
