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
- **C rewrites** count functions with any extraction out of nine C
  functions per target. Each set of three uses `-O2`, `-Os` or `-Os -fPIC`.
  The independent `compiler_candidates` scan looks for profitable identical
  contiguous runs in eligible functions passing the ISA checks before layout.
  Compiler output can change with the toolchain.
- **Net bytes** equal the increase in free space across all families,
  including compiled cases and independent extractions in negative controls.
  The runner cross-checks this against the sum of shortened tails minus
  shared bodies and returns. The cost of each new call is already in the
  regenerated function length.

The JSON records protection reasons, eligible functions, functions in
profitable matches, window checks, pre-placement plans, actual rewrites,
complete windows and shared bodies. A match can cover more or less than
the marked window. Use the rejection stage and the disassembly together
when diagnosing a miss. `required_families` guards successful assembly
cases against regression. Extend it as additional families start passing.

## Initial results

With Zig 0.17.1, all nine rewritten images reproduced the original outputs.
No backend meets the full [effectiveness requirement](../../isa/README.md#outlining-effectiveness-and-coverage)
yet. The corpus found missed opportunities and covers only a subset of ABI
and execution environments.

| Target | Positive windows extracted | Accepted | Unsafe intact | C rewrites | Net bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| x86 | 15/42 | 39 | 42/42 | 0/9 | 178 |
| x86_64 | 15/42 | 42 | 42/42 | 0/9 | 168 |
| riscv32 | 30/45 | 39 | 45/45 | 0/9 | 704 |
| riscv64 | 30/45 | 39 | 45/45 | 0/9 | 704 |
| cortex_m3 | 30/39 | 30 | 42/42 | 4/9 | 536 |
| aarch64 | 30/39 | 30 | 42/42 | 6/9 | 616 |
| ppc32 | 27/39 | 27 | 42/42 | 6/9 | 512 |
| ppc64 | 27/39 | 27 | 42/42 | 0/9 | 432 |
| ppc64le | 27/39 | 27 | 42/42 | 0/9 | 432 |

There were 834 functions. Of those, 810 were eligible and appeared in
matches. All 259 functions selected for rewriting passed placement. The
91 shared bodies saved 4,282 bytes overall. Of 300 positive windows accepted
by the ISA checks, 231 were extracted. The C scan found candidate runs in
49 functions and the optimizer rewrote 16.

### Where opportunities were lost

- **x86 and RISC-V** account for all 69 accepted positive windows left
  unextracted. The clearest reproducer is `direct` versus `varied`.
  With identical setup, the matcher includes instructions on both sides
  of a call and cannot gather them into a legal window. With varied
  argument setup on x86 or varied frame sizes on RISC-V, the same eight
  arithmetic instructions are extracted at all three sites. The shared
  matcher should try profitable contiguous subsets when the full match
  fails. On RISC-V an ordinary call *after* the candidate also keeps t0
  live because its callee might inspect it.
- **Cortex-M3 and AArch64** handle direct and indirect calls both before
  and after the arithmetic. They reject recursion to the fixed entry
  under the general intra-function call rule. They also exclude functions
  containing ADR and windows containing stack loads and stores. A memory
  fault could expose the temporary link value. Both missed the C cases
  at `-O2` even though the contiguous scan found candidates.
- **PowerPC** extracts arithmetic following a direct, indirect or recursive
  call with LR saved on the stack. A later call would move during compaction
  and remains pinned. The SYNC case is excluded function-wide, and stack
  traffic cannot enter the shared body. PPC32 rewrote the `-O2` and `-Os`
  C groups. All 18 PPC64 C functions across the two byte orders had ELFv2
  local entries, which were protected before matching. Rewriting these
  would require preserving global and local entry behavior.
