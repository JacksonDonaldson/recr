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
- **Accepted** counts positive windows independently passing both
  `is_outlinable` and `can_outline_region` in their original order.
  Layout, matching and profitability can still prevent extraction.
- **Unsafe** counts marked negative windows verified intact. A separate
  epilogue in the same function can still be outlined. Every emitted call
  must reach its assigned body and continuation. The runner checks fixed
  instructions, file size, and output words from three inputs under QEMU.
  Fixed instructions include original x86-32 calls, recursive ARM calls
  and ARM PC-relative data instructions.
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

## Results with subset selection and fixed call sites

Zig 0.17.1 built the same 834 functions before and after these changes.
All nine rewritten images reproduced the original outputs. The comparison
counts complete marked windows and net bytes across all families.

| Target | Windows before | Windows after | Accepted | Unsafe intact | C rewrites after | Bytes before | Bytes after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| x86 | 15/42 | 42/42 | 42 | 42/42 | 0/9 | 178 | 474 |
| x86_64 | 15/42 | 42/42 | 42 | 42/42 | 9/9 | 168 | 556 |
| riscv32 | 30/45 | 39/45 | 39 | 45/45 | 9/9 | 704 | 1,036 |
| riscv64 | 30/45 | 39/45 | 39 | 45/45 | 9/9 | 704 | 1,036 |
| cortex_m3 | 30/39 | 36/39 | 36 | 42/42 | 7/9 | 536 | 688 |
| aarch64 | 30/39 | 36/39 | 36 | 42/42 | 9/9 | 616 | 792 |
| ppc32 | 27/39 | 27/39 | 27 | 42/42 | 6/9 | 512 | 528 |
| ppc64 | 27/39 | 27/39 | 27 | 42/42 | 0/9 | 432 | 448 |
| ppc64le | 27/39 | 27/39 | 27 | 42/42 | 0/9 | 432 | 448 |

Both runs found 810 eligible functions in profitable matches. The number
of functions rewritten increased from 259 to 397, the number of shared
bodies from 91 to 137, and net savings from 4,282 to 6,006 bytes. Complete
extractions increased from 231 to 315, covering all 315 positive windows
that now pass the ISA checks. The compiler scan found candidates in 49 functions.
Rewrites in those groups increased from 16 to 49.

### What changed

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
- **Cortex-M3 and AArch64** still exclude stack loads and stores from
  shared bodies. A memory fault could expose the temporary link value.
  The ADR exception excludes literal accesses and AArch64 ADRP.
- **PowerPC** extracts arithmetic following a direct, indirect or recursive
  call with LR saved on the stack. Later calls must remain pinned.
  SYNC excludes an entire function, and stack traffic cannot enter a
  shared body. All 18 PPC64 C functions had ELFv2 local entries and were
  protected before matching.

See [TODO.md](../../TODO.md) for follow-up work. The corpus covers a
subset of ABI and execution environments.
