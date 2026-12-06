# Contributing to codezip

## Read first

Read the non-negotiable constraints below for any rewriting change. Choose
additional references according to the work.

- For pipeline design or module responsibilities, consult `plan.txt`.
- For IR or ISA work, read the normative contract in `ir.md`. Update
  `ir.py` and `ir.md` together when the contract changes.
- For Ghidra XML work, read `parsers/ghidra_xml.py` and the parser conventions below.

## Workflow

Before implementation, inspect the affected code and tests and write a brief
plan. Proceed when the requirements are clear. Ask before editing if a choice
would change the requested behavior, scope, or compatibility guarantees.

When asked whether an ISA's tests match the x86-64 baseline, audit the coverage
and close concrete test gaps in the same turn unless the user explicitly asks
for an assessment only. Add the missing tests, run the affected suites and the
ISA's documented end-to-end target, and report any remaining gaps or execution
blockers.

Before committing, verify the staged change set, not just the working tree.
Untracked conftest files, fixtures, or tests are not part of the commit; run the
suite against a clean checkout of the index when a change spans several files.

For changes that can affect freed bytes (including outlining, function removal,
placement, and stack analysis), compare the proposed code with the revision
immediately before the change. For an uncommitted patch on `HEAD`, the baseline
is `HEAD`. For a series of commits, use the parent of its first commit.

1. Use the cached `pcre2test` and `pcre2grep` binaries under
   `test/build/e2e/x86_64/baseline/` and their matching `results/<name>.xml`
   exports under `test/build/e2e/x86_64/`. Run `make -C test e2e` first if
   the fixtures are missing.
2. Create a detached worktree at the baseline revision. In each checkout run
   `python codezip.py <binary> <xml> -o <output> --receipt <receipt>` for
   each binary. Pass the same absolute input paths to both runs and use
   separate output and receipt paths.
3. Sum the lengths in each receipt's `freed:` section. Record the baseline
   revision and each binary's before/after totals in the change description.

Update “Current state” when a listed capability, restriction, test target,
stub, or accepted baseline changes.

## Non-negotiable constraints

- Binary semantics must not change.
- Function entry points and extents must not move. Instructions may move within a function. Never append data to the binary.
- Functions must not grow. Reject any relocation that cannot be encoded at its new address.
- No instruction may be relocated without an `isa.can_encode` check.
- `BasicBlock` owns its instructions; `Function` owns its basic blocks.
- `flows_from` / `flows_to` contain absolute addresses, not block-relative addresses.
- Every instruction that can be outlined must return `True` from
  `isa.is_outlinable(instruction)`.

When in doubt, be conservative: reject an optimization rather than risk changing behavior.

## Decoder implementation checklist

### Every ISA

- Ship every new ISA with test coverage comparable to x86-64 in breadth and
  depth. Use `test/isa/test_intel_manual.py`, `test/isa/test_malformed.py`,
  and the x86-64 state and relocation tests as the baseline. Include a
  corpus spanning the supported instruction forms, exact expected state
  effects across the corpus, control-flow checks, systematic rejection of
  malformed and truncated encodings, and relocation checks against an
  independent assembler where available. Judge parity by the instruction
  forms and behaviors exercised, regardless of how pytest groups the cases.
- Maintain an explicit inventory of supported instruction forms and operand
  variants. Check corpus coverage against the inventory and document any
  exclusions.
- Ship a runnable end-to-end workload for every new ISA. Use the x86-64 and
  RV64 pcre2 checks as the baseline. Build and run a substantial workload on
  the target hardware or a suitable emulator before and after rewriting,
  compare its observable results, and verify the freed and modified ranges
  against the receipt. Expose the check as a documented test target.
- Canonicalize registers at the parser/IR boundary according to `ir.md`.
  Keep a corpus-wide state-effect golden and hand-check representative cases.
  Derive expectations from independent tools or hand-computed cases.
- Test invalid operand combinations across encoding families and truncation at
  every byte boundary. Account for any shorter encoding that is itself a valid
  instruction.
- Verify relocation preserves instruction length and absolute targets, and
  rejects displacements outside the encoding range. Check applicable
  relocation forms at their encoding boundaries against an independent
  assembler where available.
- Validate external fixtures before declaring an upstream bug. Record the tool,
  version, exact bytes, and evidence in `other_peoples_bugs.md`, and keep the
  test strict `xfail` until the external cause is fixed.
- Never let missing NASM, make, or other tooling skip silently. Fixture build
  and execution failures are test failures.
- Add the failure-path test in the same change as the feature. A decoder change
  without malformed-input coverage is incomplete.

### x86-64

- Check partial registers, SIMD/AVX, x87, mask registers, memory operands,
  segments, and control flow. Keep subregisters such as `AL`, `AH`, and
  `XMM0_Qa` out of independent machine state.
- Reject lone prefixes, invalid ModRM combinations, and every proper prefix
  in the valid-instruction corpus except standalone `FWAIT`.
- Include RIP-relative loads and stores in relocation tests.

### SLEIGH backends

- Treat spec-format data as untrusted. Enumerate every constant kind and
  selector; unknown values must raise `SlaError`, not return `None`. Silent
  `None` returns hide missing P-code writes and varnode locations.
- Context is constructor-local. After applying context changes, store the
  updated value on the resolved constructor and use it for nested operand
  resolution, varnode lookup, and state recovery. Never reuse the root context
  for nested constructors.
- A constructor with an unresolved required subtable operand is not a valid
  decode. Reject it instead of accepting a prefix-sized partial instruction.

## Layout

| Path | Responsibility |
| --- | --- |
| `codezip.py` | CLI and pipeline orchestration |
| `recr.py`, `recompiler/` | Compile and place .rec extensions and function hooks |
| `input_parser.py` | Select and run an input parser |
| `parsers/` | YAML and Ghidra XML exports |
| `ir.py` | IR data model |
| `cache.py` | Shared on-disk cache root for the CUDA build and SLA parse |
| `uplifter.py` | Bytes → instructions → basic blocks → CFG |
| `isa/` | ISA interface, SLEIGH support, and x86-64, RISC-V, Cortex-M3, and AArch64 backends |
| `gpu/` | Optional CUDA backend for range scans and outline matching |
| `optimizers/` | Function removal and outlining |
| `binary/` | ELF, PE, and raw binary access |
| `test/` | Grouped pytest suites, sample C input, NASM fixtures, Ghidra export |
| `test/e2e/` | Opt-in codezip and recr workloads for supported targets |

## Current state

Run the listed pcre2 targets with `make -C test <target>`.

| Target and formats | Codezip compaction | recr hooks and placement limits | End-to-end targets |
| --- | --- | --- | --- |
| x86-64 ELF and raw | Function removal and outlining, optional CUDA | Fixed-width entry jumps and trampolines. Dynamic ELF calls use existing PLT entries. | `e2e`, `e2e-recr` |
| Little-endian RV32 ELF and raw | Function removal and outlining, optional CUDA | Fixed-width jumps must reach their targets. Raw manifests declare the ISA and ABI. | `e2e-riscv32`, `e2e-recr` |
| Little-endian RV64 ELF and raw | Same as RV32 | Same hook and placement limits as RV32. | `e2e-riscv`, `e2e-recr` |
| Cortex-M3 soft-float ELF and raw | CPU function removal only | Thumb B.W hooks require contiguous extension sections. Entry windows containing IT blocks or control transfers are rejected. | `e2e-cortex-m3`, `e2e-recr` |
| Little-endian AArch64 LP64 ELF and raw | CPU function removal only | A64 B hooks require contiguous extension sections. GNU branch protection properties and context-dependent entry instructions are rejected. | `e2e-aarch64`, `e2e-recr ARCH=aarch64` |
| AMD64 PE32+ EXE and DLL | Function removal outside protected loader and unwind ranges | Unsigned native images, including classic CFG. COFF sections and replacement tables require contiguous cleared space. CFG extensions use Windows-targeted Clang. | `e2e-recr-pe`, `e2e-recr-pe-cfg` |

- x86-64, RISC-V, and AArch64 support dynamic ELF executables, PIE, and shared
  objects. Extension fixups requiring new loader relocations are rejected.
- Raw writes and placement use file-backed regions. Writable extension data
  requires writable space. Raw `recr --codezipless` uses manifest-provided
  free ranges. ELF, PE, and raw builds support receipts and replayable patch streams.
- PE rejects CLR images and load configuration features outside classic CFG.
- Verification passes remain stubs.
- Accepted x86-64 pcre2 freed-byte baseline: `pcre2test` 519 bytes in 60
  ranges and `pcre2grep` 2161 bytes in 51 ranges (2680 bytes total).

## Setup and checks

```sh
python -m pip install -e '.[test]'
python -m pytest -q
```

CUDA acceleration is optional for the CLI. The GPU tests require `nvcc`
and access to a CUDA device. The backend loads the shared library built from
`gpu/kernels.cu` using `ctypes`. Both the kernel build and
the parsed SLEIGH specification are cached under the system temporary
directory (`codezip-cuda/`); delete that directory to force a rebuild or a
fresh parse.

Use NASM 2.16.02 or newer. The corpus is generated with NASM 3.02; NASM
2.16.01 emits PTWRITE without the mandatory `F3` prefix (see
`other_peoples_bugs.md`).

The RISC-V decoder tests require `binutils-riscv64-linux-gnu`, which can
assemble and link both RV32 and RV64 fixtures.
The RISC-V recompilation tests also require the cross GCC, QEMU for both word
sizes, and the RV64 sysroot. The tests accept `RISCV64_CC`, `RISCV64_QEMU`,
`RISCV32_QEMU`, and `RISCV64_SYSROOT` overrides.
The ARM decoders use Capstone 6.0.0 Alpha 11, pinned while the v6 API is in
prerelease. The Cortex-M3 tests use GCC and GNU binutils from the
`arm-none-eabi` toolchain and QEMU user mode (`qemu-arm-static` or `qemu-arm`).
The AArch64 tests use Zig and QEMU user mode (`qemu-aarch64-static` or
`qemu-aarch64`). Set `AARCH64_CC` to use a different cross-compiler or
`AARCH64_QEMU` to override the emulator.

Build and run the sample ELF:

```sh
make -C test
./test/build/sample
```

Regenerate the Ghidra XML export:

```sh
make -C test ghidra-xml
# writes test/build/sample_ghidra.xml
```

Ghidra 12.2 requires JDK 25. On the current development machine:

- Ghidra: `~/opt/ghidra`
- JDK 25: `~/opt/jdk-25`
- `JAVA_HOME_OVERRIDE` is set in Ghidra's `support/launch.properties`

Override `GHIDRA_HOME` on the make command line if Ghidra lives elsewhere.

Run the opt-in end-to-end pcre2 check (Ghidra, network on first run, about
4 minutes):

```sh
make -C test e2e
# writes test/build/e2e/x86_64/results/summary.json
```

Run the RV64 end-to-end check with `riscv64-linux-gnu-gcc`, QEMU, and the
matching sysroot. The runner accepts `RISCV64_CC`, `RISCV64_QEMU`, and
`RISCV64_SYSROOT` overrides. The RV32 check uses Zig's static musl target and
QEMU and accepts `ZIG` and `RISCV32_QEMU` overrides.

```sh
make -C test e2e-riscv
# writes test/build/e2e/riscv64/results/summary.json
make -C test e2e-riscv32
# writes test/build/e2e/riscv32/results/summary.json
make -C test e2e-aarch64
# writes test/build/e2e/aarch64/results/summary.json
```

## Parser conventions

- Ghidra XML provides virtual addresses, not original file offsets. Use
  `UNKNOWN_FILE_OFFSET` for `Function.file_offset`; `Binary` resolves offsets later.
- When the export supplies artificial address ranges, skip functions whose
  entries fall in those ranges. Preserve entries outside them even when named
  `<EXTERNAL>::...`, since real PLT stubs can have that prefix. When the export
  supplies no artificial ranges, use the prefix to identify entries to skip.
- Multi-range functions are currently skipped with a warning. Only add support
  after the IR has a way to represent function chunks.
- Parsers return `ParseResult`; they do not print or modify the binary.
- Raise `ParseError` for invalid input. `is_supported` must return `False`
  instead of raising.
- Keep parser tests pinned to exact fixture metadata so regressions are visible.

## Code style

- Python 3.10+ with type hints.
- Use `from __future__ import annotations`.
- Prefer dataclasses and small, focused modules.
- Follow the existing import and naming style.
- Module docstrings should say what the module does, not restate the design
  document or the author's reasoning.
- Keep comments for non-obvious constraints, not for narration.
- Add Python dependencies only when necessary. Declare runtime requirements in
  `pyproject.toml` under `project.dependencies` and test-only requirements
  under `project.optional-dependencies.test`. Mirror additions, removals,
  and version changes for both groups in `requirements.txt`.
- Do not add defensive handling for exceptional I/O or environment failures.
  It is fine to let `OSError` and similar exceptions propagate unhandled; catch
  only errors that are expected and can be reported meaningfully.

## Tests

- Use pytest.
- Add tests for new behavior and failure paths.
- Inspect which optional records each consumer receives from pinned exports.
  Supplement sections that are absent or empty with populated fixtures that
  follow the export format. Cover absent and incomplete records where they
  have distinct behavior.
- Assert both the data extracted from optional records and the configuration
  passed through to the next stage, such as the ISA and ABI. Run regression
  tests against the old code to verify that they reproduce the reported failure.
- Exercise metadata that governs safe rewriting through the CLI. Include a
  permitted boundary and a nearby rejected value. Check the diagnostic and
  the contents of any existing binary and receipt after rejection.
- Use `tmp_path` for malformed or temporary inputs; do not write into the repo.
- Do not use blanket module-level skips. Mark individual pending tests.
- If `test/sample.c` changes, rebuild it and regenerate the Ghidra and
  equivalent YAML fixtures, including the RV64 Ghidra metadata used by recr.
- Generated fixtures must not contain machine-specific paths, usernames, or
  timestamps. Sanitize them before committing.
- Run the full suite before finishing:

```sh
python -m pytest -q
```

## Documentation

- Keep the main `README.md` high-level. Do not add incidental build logs or
  environment notes there; put those in `test/Makefile`, this file, or
  module-level documentation.
- Update `plan.txt` only for intentional design changes.
- Update `ir.md` for any IR or ISA contract change.
- Do not claim an oracle, cross-check, or coverage number in documentation
  unless a test actually exercises it.

## Definition of done

- [ ] Relevant tests added or updated
- [ ] Full test suite passes
- [ ] No change to binary semantics or layout constraints
- [ ] Encoding/relocation failures are rejected, not assumed safe
- [ ] IR and ISA docs updated if their contract changed
- [ ] `AGENTS.md` "Current state" is accurate and concise
- [ ] No machine-specific data committed
