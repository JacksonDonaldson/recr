# ISA implementation guide

Read the rewriting constraints in [AGENTS.md](../AGENTS.md) and the normative
[IR and ISA contract](../ir.md). Add new backends to `ISA_REGISTRY` in
`isa/__init__.py` so the CLI can select them.

See the backend instruction inventories and rewriting limits.
[x86-32](x86_32.md), [Cortex-M and ARMv7-A](cortex_m3/README.md), [AArch64](aarch64/README.md), [MIPS](mips/README.md), and [PowerPC](powerpc/README.md).

## Decoder implementation

### Every ISA

- Ship every new ISA with test coverage comparable to x86-64 in breadth and
  depth. Use `test/isa/test_intel_manual.py`, `test/isa/test_malformed.py`,
  and the x86-64 state and relocation tests as the baseline. Include a
  corpus spanning the supported instruction forms, exact expected state
  effects across the corpus, control-flow checks, systematic rejection of
  malformed and truncated encodings, and relocation checks against an
  independent assembler where available. Judge parity by the instruction
  forms and behaviors exercised, regardless of how pytest groups the cases.
- Implement and test every instruction form in the requested ISA scope.
  Complete the [manual coverage audit](#manual-coverage-audit) before
  shipping a new backend.
- Canonicalize registers at the parser/IR boundary according to `ir.md`.
  Keep a corpus-wide state-effect golden and hand-check representative cases.
  Derive expectations from independent tools or hand-computed cases.
- Test invalid operand combinations across encoding families and truncation at
  every byte boundary. Account for any shorter encoding that is itself a valid
  instruction.
- Test relocation across the instruction corpus. Move each relocatable
  position-independent case to a different address. Check that `can_encode`
  accepts the move, the bytes, length, and state effects stay the same, and
  any fallthrough follows the relocated instruction. Exercise address
  alignments that affect relocation. For cases that require their original
  address or execution context, check that `can_encode` returns `False` and
  `relocate_instruction` rejects the move.
- For each supported PC-relative relocation form, verify that the relocated
  encoding preserves instruction length and the absolute branch or operand
  target. Check the encoding boundaries against an independent assembler
  where available and verify rejection just outside the encodable range.
- Validate external fixtures before declaring an upstream bug. Record the tool,
  version, exact bytes, and evidence in `other_peoples_bugs.md`, and keep the
  test strict `xfail` until the external cause is fixed.
- Never let missing NASM, make, or other tooling skip silently. Fixture build
  and execution failures are test failures.
- Add the failure-path test in the same change as the feature. A decoder change
  without malformed-input coverage is incomplete.

### Manual coverage audit

1. Before implementing the decoder, identify the requested ISA revisions,
   modes and extensions. Cite the authoritative instruction manuals and
   editions. Build a checked-in inventory from their instruction indexes
   and encoding tables, independently of the decoder, assembler and
   instructions observed in pcre2.
2. Map each manual entry to its concrete forms and applicable targets.
   Expand grouped formats, condition codes and operand variants. Include
   privileged, system, floating-point and coprocessor instructions within
   scope. Record aliases and explain any exclusions by reference to the
   requested scope.
3. Test at least one independently verified encoding of every form on each
   applicable word size, ABI and byte order. If the default assembler lacks
   a mnemonic, use another assembler or pin bytes verified against the
   manual. Check full and flow-only decoding, state effects and relocation
   behavior. Instructions that must stay fixed still need a successful
   decode and a test that rejects moving them.
4. Make the suite fail if a manual entry lacks a case or an in-scope form
   fails to decode. Check the inventory against the manual entry and form
   totals per target. Report missing and rejected forms by name. A skip,
   expected failure or rejection test cannot satisfy positive coverage.

See the [MIPS inventory](../test/isa/mips_manual.txt) and its
[decoder tests](../test/isa/test_mips_manual.py) for an example.
The [remaining manual inventories](../test/isa/manual/README.md) list
editions, scope, entry totals, concrete forms and the tests for each target.

### x86-64

- Check partial registers, SIMD/AVX, x87, mask registers, memory operands,
  segments, and control flow. Keep subregisters such as `AL`, `AH`, and
  `XMM0_Qa` out of independent machine state.
- Reject lone prefixes, invalid ModRM combinations, and every proper prefix
  in the valid-instruction corpus except standalone `FWAIT`.
- Include RIP-relative loads and stores in relocation tests.

### SLEIGH backends

- Treat spec-format data as untrusted. Enumerate every constant kind and
  selector. Raise `SlaError` for unknown values. Silent `None` returns hide
  missing P-code writes and varnode locations.
- Context is constructor-local. After applying context changes, store the
  updated value on the resolved constructor and use it for nested operand
  resolution, varnode lookup, and state recovery. Never reuse the root context
  for nested constructors.
- Reject a constructor with an unresolved required subtable operand to prevent
  a prefix-sized partial decode.

## Cross-reference recovery

Every new ISA backend must recover references through the regular
`codezip` pipeline so function removal and outlining account for live targets.

- Scan mapped ranges for encoded pointers and direct branches and calls. Honor
  the ISA's instruction alignment, supported pointer encodings, and address
  normalization rules. Include references to instruction addresses inside
  functions where the ISA and binary format support them.
- Implement `iter_address_references` for common address constructions emitted
  by the supported toolchains. Cover both single-instruction forms such as
  x86-64 RIP-relative `LEA` and multi-instruction forms such as RISC-V
  `AUIPC` or `LUI` followed by `ADDI`, and AArch64 `ADRP` followed by
  `ADD`. Document the supported forms and their limits.
- Test the recovered source and target addresses, including applicable mapping
  boundaries. Through the CLI, show that a function referenced only by an
  address construction remains live and that the optimizer still reclaims an
  unreferenced function.

## Vulkan coverage

Every new ISA backend must support Vulkan-accelerated pointer and direct
control-flow scans and exercise the shared Vulkan outline matcher with its
instruction encodings. CUDA support is optional.

- Batch flow-only decoding on Vulkan through `decode_range` and
  `decode_control_flow_range`. Match scalar results for instruction addresses,
  lengths, types, flow targets, and undecodable bytes where applicable.
- On ISAs where an outline call pushes a return address, batch the safety
  checks for the overwritten stack slot across candidate sites on Vulkan. Match
  the scalar `can_outline_region` verdicts for both accepted and rejected sites.
- Use the scalar implementation as the reference. Vulkan may identify candidates
  for CPU validation. Address-construction analysis may run on the CPU.
  Preserve CPU fallback for ordinary runs when Vulkan is unavailable or work
  cannot be completed on the device.
- Follow the [Vulkan build guide](../gpu/vulkan/README.md#rebuild-and-test)
  to regenerate and commit affected SPIR-V modules when shaders change.
- Run `python -m pytest -q test/gpu --gpu-backend=vulkan`. Verify that the
  Vulkan shaders execute and compare flow-only decode results, recovered
  references, outline matches, and all device site-safety verdicts with
  their CPU equivalents. Include malformed encodings, mapping boundaries,
  and CPU fallback. Use the [GPU parity tests](../test/gpu/test_gpu_decode.py)
  as the baseline.

## Function outlining

Every new ISA backend must implement function outlining through the
[shared outliner](../optimizers/outliner.py). Set `supports_outlining = True`
once the backend implements the following behavior.

- Emit a direct call placeholder of type `OUTLINE_RESULT_CALL` with
  `make_call_instruction` and a matching return with `make_return_instruction`.
  Report their encoded sizes through `call_instruction_length` and
  `ret_instruction_length` for profitability checks. Preserve the call's
  length and validate displacement and alignment when `set_instruction_target`
  patches it. The optional `outline_call_target_bounds` and
  `outline_call_target_intervals` hooks can narrow the placement search.
- Use `is_outlinable` to admit only safe straight-line instructions and
  `can_reorder_across` to mark architecture-specific barriers. Check the
  call's effects on the reordered window and its control-flow paths in
  `can_outline_region`. Prove that any register or stack slot the call
  overwrites is dead where it is overwritten or that its value is preserved.
- For instructions that can move only in a shared ending, restrict
  `is_call_outlinable` and `can_reorder_across`. Opt in with `tail_context`.
  Check returns and non-linking jumps in `is_tail_return` and `is_tail_jump`.
  The latter must recognize the branch emitted by `make_tail_branch`
  and any optional `short_tail_branch`. Preserve the link and stack state.
  Check the effects of faults as well as successful execution. The
  [stack tests](../test/optimizers/test_stack_tails.py) verify the branch,
  exact suffix bytes, register effects and rejection paths.
- Use `add_extra_stack_space` to preserve effective addresses if the call
  changes the stack pointer. It can return the instruction directly when the
  stack pointer is unaffected. Reject an adjustment that changes instruction
  length or semantics.
- Test a profitable rewrite that emits calls to a shared body and returns to
  each continuation. Test rejection of unsafe instruction sequences, live
  call-clobbered state, and placements that cannot be encoded. Use the
  [x86-64 tests](../test/optimizers/test_outliner.py) and
  [RV32/RV64 tests](../test/optimizers/test_riscv_outliner.py) as examples.

## Outlining effectiveness and coverage

Maximize net bytes reclaimed subject to the rewriting constraints in
[AGENTS.md](../AGENTS.md). Check for both unsafe rewrites and missed safe,
profitable opportunities. Apply each restriction at the narrowest scope
that preserves semantics. An instruction that must stay at its original
address can still permit outlining elsewhere in the function. Justify
function-wide exclusions with the specific hazard they prevent.

### Generate representative functions

Generate a reproducible corpus for each supported word size, byte order and
ABI. Plant repeated sequences with enough copies and reachable free space
to make extraction profitable. Vary the surrounding code independently of
the sequence. Include these families where applicable.

- Leaf and non-leaf functions, frameless functions, small and large frames,
  and return addresses saved in a register or on the stack.
- Direct, indirect and recursive calls, with candidates before, between and
  after existing calls.
- Conditional paths, loops, multiple returns and shared epilogues.
- Stack-relative loads, stores and address calculations, position-independent
  code, ABI-specific register use and context-dependent instructions outside
  the candidate.
- Compiler-generated functions at multiple optimization levels including
  size optimization. Inspect the emitted instructions to verify that the
  intended opportunities survived compilation.

### Test combinations of safety assumptions

For each optimization that relies on register liveness, stack state,
control flow or cross-function analysis, list the assumptions that make
the rewrite safe. Generate cases that vary each assumption independently
and exercise interactions between them.

For interprocedural analysis, generate complete chains in which a caller
invokes the function containing the candidate and that function invokes
a callee. For each supported ISA variant, test every applicable combination
of the following three dimensions.

- How the caller enters the candidate function.
- How the candidate function calls its callee.
- Where the overwritten state is observed. Cover reads in the candidate,
  in the callee, in the caller after return and after multiple returns.

Vary the two calls independently. Include direct, register-indirect,
memory-indirect, multi-instruction and compressed forms where supported.
Exercise both relaxed and unrelaxed encodings. Also vary whether each path
preserves the value, overwrites it unconditionally or conditionally, or
reads it before writing. Include known and unresolved targets, protected
functions, recursion, address-taken functions, entries missing from the
metadata and multiple callers with conflicting liveness requirements.

Make the observed value affect the program's output, even for state that
compilers rarely preserve across calls. For example, on RV32 and RV64,
have the candidate set `t0` before the repeated sequence and call a helper
that preserves it. Have the outer caller read `t0` after returning, then
repeat with an overwrite before the read. Exercise `jal`, an unrelaxed
`auipc` plus `jalr` pair and a call through a register as incoming calls.

Check the linked instructions against the intended call forms. Verify
that the analysis encounters each expected control-flow category at the
intended call site. Report and fail on missing coverage, including cases
where the linker changed an encoding or the analysis missed an incoming
call. Define the expected cases independently of the backend's results.

### Verify both outcomes

For each applicable family and call-chain combination, pair a known-safe,
profitable case with a nearby unsafe case. State the expected outcome
independently of the backend. Exercise reference recovery, matching,
safety checks, placement and rewriting together. Assert that the intended
sites actually call a shared body, that continuations and fixed instructions
are preserved and that rejected sites remain intact. Compare observable
results before and after rewriting on hardware or under emulation. A
successful outline in one family cannot stand in for another.

### Audit missed opportunities

Extend the [generated CPU audit](../test/e2e/outline_audit.md) when adding a
backend. Run `make -C test e2e-outline-audit` across the registry.

Report eligible functions, candidate sites discovered, sites passing
safety checks, sites actually rewritten, shared bodies and net bytes
reclaimed by target and family. Count shared body and return costs once
and include call and padding costs. Separate space obtained by removing
functions. Record rejection reasons by stage, including candidates lost
before matching. Use the known planted sites as a denominator so an
overly restrictive filter cannot hide misses.

Investigate families with zero or unexpectedly low success. Reduce missed
opportunities to regression tests, improve the implementation when safety
can be proved, and document any remaining restrictions or untested cases.
Keep correctness checks mandatory regardless of the measured savings.

## End-to-end checks and coverage audits

- Ship and run a documented [pcre2 end-to-end test](../test/e2e/README.md)
  for every new ISA, covering each supported word size, ABI and byte order.
  Use the pinned release and the x86-64 and RV64 runners as the baseline.
  Export functions with Ghidra, compact both `pcre2test` and `pcre2grep`,
  and run the upstream suite and grep corpus on hardware or under emulation
  before and after rewriting. Verify equivalent results, check the freed
  and modified ranges against each receipt and record compactness minima
  for each binary. For bare-metal targets, run the pinned pcre2 library
  in firmware with the Cortex-M3 workload as the baseline.
- Include a verified successful outline. A focused fixture can demonstrate
  the rewrite alongside the required pcre2 test. Keep synthetic spare
  functions out of the pcre2 compaction measurements.
- When asked whether an ISA's tests match the x86-64 baseline, audit the
  coverage and close concrete test gaps in the same turn unless the user
  explicitly asks for an assessment only. Add the missing tests, run the
  affected suites and the ISA's documented end-to-end target, and report any
  remaining gaps or execution blockers.
