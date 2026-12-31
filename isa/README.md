# ISA implementation guide

Read the rewriting constraints in [AGENTS.md](../AGENTS.md) and the normative
[IR and ISA contract](../ir.md). Add new backends to `ISA_REGISTRY` in
`isa/__init__.py` so the CLI can select them.

See the backend instruction inventories and rewriting limits.
[x86-32](x86_32.md), [x86-64](x86_64/README.md), [Cortex-M and ARMv7-A](cortex_m3/README.md),
[AArch64](aarch64/README.md), [RISC-V](riscv/README.md),
[MIPS](mips/README.md) and [PowerPC](powerpc/README.md).

## Required instruction coverage

**Every ISA implementation must decode the full instruction set and
relocate every instruction that can safely move. Subset-only implementations
are prohibited.** This applies to new backends and extensions to existing
backends. Complete decoding and relocation together.

Use the full architecture reference for each target revision and mode.
Include the extension and system manuals needed to complete the inventory.
An application programming guide, a compiler's output, a decoder library
or a passing workload cannot define the instruction set. Document which
forms the architecture excludes from each target and cite the relevant
manual sections. Tool limitations and missing implementations are coverage
gaps. Report them by name and keep the implementation open until resolved.

Decoding, relocation and outlining are separate decisions. Decode a valid
instruction even when it must execute in place. Implement relocation when
the instruction can move, even when it cannot enter a shared body or a
hook trampoline. Apply each restriction to the narrowest affected operand,
destination or execution context. Never use `context_dependent` to defer
relocation work. A family-wide restriction requires a reason that applies
to every form and operand in that family.

## Decoder implementation

### Every ISA

- Ship every new ISA with test coverage comparable to x86-64 in breadth and
  depth. Use `test/isa/test_intel_manual.py`, `test/isa/test_malformed.py`,
  and the x86-64 state and relocation tests as the baseline. Include a
  corpus spanning all applicable instruction forms, exact expected state
  effects across the corpus, control-flow checks, systematic rejection of
  malformed and truncated encodings, and relocation checks against an
  independent assembler where available. Judge parity by the instruction
  forms and behaviors exercised, regardless of how pytest groups the cases.
- Complete the [manual coverage audit](#manual-coverage-audit) for both
  decoding and relocation before shipping a backend or adding a family.
- Derive instruction expectations from the cited manual's operands,
  implicit effects and operation, applying the ABI and the register aliases
  in `ir.md`. Check every form. Never record the decoder's own results
  or use its tables, predicates or relocation decisions as expectations.
  Assemblers can supply instruction bytes at both addresses. Emulation,
  round trips and agreement between implementations provide extra checks.
- Test invalid operand combinations across encoding families and truncation at
  every byte boundary. Account for any shorter encoding that is itself a valid
  instruction.
- Validate external fixtures before declaring an upstream bug. Record the tool,
  version, exact bytes, and evidence in `other_peoples_bugs.md`, and keep the
  test strict `xfail` until the external cause is fixed.
- Never let missing NASM, make, or other tooling skip silently. Fixture build
  and execution failures are test failures.
- Add the failure-path test in the same change as the feature. A decoder change
  without malformed-input coverage is incomplete.

### Manual coverage audit

1. Identify the ISA revisions, modes and extensions. Cite the authoritative
   instruction manuals and editions. Build a checked-in inventory from their
   instruction indexes and encoding tables, independently of the decoder,
   assembler and instructions observed in pcre2.
2. Map each manual entry to its concrete forms and applicable targets.
   Expand grouped formats, condition codes and operand variants. Include
   privileged, system, floating-point, vector, coprocessor and multiword
   instructions. Record aliases. Split cases where operand values change
   state effects, control flow or relocation eligibility.
3. Test at least one independently verified encoding of every form on each
   applicable word size, ABI and byte order. If the default assembler lacks
   a mnemonic, use another assembler or pin bytes verified against the
   manual. Check full and flow-only decoding, state effects and
   [relocation](#relocation). Record an independent expectation for each
   form. Identify unchanged encodings, encodings that require fixups and
   instructions that require their original context. Give a concrete
   architectural or rewriting constraint for each fixed case.
4. Check manual entry and form totals per target. Fail on missing cases,
   rejected valid encodings, missing relocation expectations and unexpected
   refusals to move. Report the affected forms by name. A skip, expected
   failure, same-address round trip or rejection test cannot satisfy a
   required positive move.

See the [MIPS inventory](../test/isa/mips_manual.txt) and its
[decoder tests](../test/isa/test_mips_manual.py) for an example.
The [remaining manual inventories](../test/isa/manual/README.md) list
editions, scope, entry totals, concrete forms and the tests for each target.

### Test one change in behavior at a time

For each form, list the fields and execution conditions used by the
manual's operation and exception rules. Partition their values by observable
behavior. A mnemonic count alone misses changes within a form.

| Vary | Compare |
| --- | --- |
| Modifiers and operands | A valid encoding against a reserved combination differing in one field. Include zero, aliasing and disjoint registers, mask selection and operand direction. |
| System register or extension selector | Same opcode, different selector. Check implicit reads and writes, ordering, traps, effects on instruction fetch and whether execution can expose the PC. |
| Source and destination PC | Both sides of each range and alignment boundary, including address wrap. Move a call onto its continuation and move an existing call away from that condition. |
| Surrounding code | Keep the subject bytes fixed and vary the predecessor, successor, entry points, observed link or live state. Exercise interactions between conditions. |
| Target configuration | Change one of ISA state, extension set, width, ABI or byte order. Verify the object attributes and linked binary for each build. |

Write the expected bytes, state, flow and placement for both cases before
consulting the implementation. Use [`check_encoding`](../test/isa/manual_cases.py)
with `origin`, a real `move` and nearby `rejected` addresses to check each
encoder entry point against the same decoded instruction. Test both directions
when the old and new PCs can independently change an outcome. For example,
move a RISC-V [`misa` write](../test/isa/test_riscv_manual.py) between the
two halfword positions in a word, then keep the addresses and change the
mask so the write cannot disable compressed instructions.

Give the expectation an explicit `address_bits` when the target, continuation
or placement wraps. The [same conditional-branch check](../test/isa/test_manual_cases.py)
runs at the last instruction before zero on five targets. The shared
helper assumes identical physical inputs and outputs. When a fixup replaces
a PC read with an immediate, check both sets of inputs separately and
compare the computed values and flags, as in the [ARM PC tests](../test/isa/test_arm_pc_alu.py).

Confirm each distinction in the consumer that depends on it. For
example, leave exactly one usable interior address for a trampoline, then
shrink the space by one alignment unit. Check the chosen address, bytes,
diagnostic and unchanged outputs on rejection. Disable each safety check
in isolation and confirm the expected case fails. If it still passes,
look for an earlier rejection or a fixture that never reached the check.
For instructions that change execution mode, follow every reachable
successor through branches, bridges and returns. A jump can bypass the
instruction that grew during layout and still land at a shifted address.

For placement, specify the legal starts in a small range independently.
Try each start alone, then widen the range and exclude every subset of
previously tried starts. With all other constraints unchanged, adding
space must preserve any existing solution. The [three-slot placement
test](../test/test_trampoline_placements.py) checks both the relocated
bytes and this property across the registered ISA families.

### Relocation

- Test an actual move for every movable case. Check `can_encode` before
  relocating. Verify `required_length`, decode the result at its new PC
  and compare state effects, targets and fallthrough. Position-independent
  instructions must retain their bytes. Preserve instruction width and
  reject changes that would violate the layout contract.
- Implement fixups for every movable PC-relative branch, address calculation
  and memory operand. Preserve the absolute target using the architectural PC
  base, scale, signed range, address width and byte order. Check both
  displacement limits against independent encodings and reject the nearest
  unencodable values. Exercise legal and illegal alignments, split fields,
  multiword fetch boundaries and address wrapping where applicable.
- For a genuinely fixed instruction, verify successful decoding and encoding
  at its original address. Verify that `can_encode` returns `False` and
  `required_length` and `relocate_instruction` reject an unsafe move. Include
  the nearest movable operand or context when one exists.
- Carry placement constraints through to the outliner and hook planner.
  Exercise valid interior placements when both ends of a range fail.
  Protect independent entries into multiword instructions and code bytes
  accessed as data. Run representative rewritten code under emulation or
  on hardware and verify that an impossible placement leaves outputs intact.

The [Power ISA inventory tests](../test/isa/test_powerpc_manual_31.py)
exercise these distinctions across word sizes, byte orders and ABIs.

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

The uplifter checks external control flow independently of the pointer and
address scans. It uses lifted control-flow edges and follows executable
instructions from known entry points through callers missing from the export.
These starting points include the ELF entry and initialization and termination
routines, the PE entry and TLS callbacks, and raw manifest `entry_points`.
Test that a reachable continuation into a listed function keeps it live.
Cover ordinary fallthrough, calls that can skip a non-returning callee,
and nearby unreachable bytes that should stay reclaimable.
Mixed ARM/Thumb images require a lifted caller with a verified state.

An external transfer into a function's interior triggers one
`-Winterior-control-flow` warning per function and excludes the whole
function from removal and outlining. The verified PowerPC ELFv2 local entry
remains eligible. A pointer or a possible branch decoded inside another
instruction cannot trigger this warning. Existing conservative scans can
still protect a function without a warning.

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
- Check device flows at known instruction starts against the same independent
  manual cases as the CPU. Also compare the two paths at arbitrary offsets
  and on malformed data to check batching and fallback. Vulkan may identify candidates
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
  Override `outline_body_starts` when instruction alignment or fetch
  boundaries can rule out both ends of a usable range.
- Use `is_outlinable` to admit only safe straight-line instructions and
  `can_reorder_across` to mark architecture-specific barriers. Check the
  call's effects on the reordered window and its control-flow paths in
  `can_outline_region`. Prove that any register or stack slot the call
  overwrites is dead where it is overwritten or that its value is preserved.
- Give all RAM accesses in a backend the same memory space name. The
  outliner assumes accesses in that space can overlap at any width. It
  preserves their order whenever either access writes. Keep widths in the
  IR for stack analysis and use distinct names for independent spaces
  such as RISC-V RAM and CSRs.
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

### Shared match selection

The outliner assigns blocks to successful full matches first. For failed
matches it tries profitable contiguous subsets, scoring intervals with
indexed stack or link checks, successor paths and the actual cost of
skipping reclaimed bytes. The winning subset must pass the same ISA,
layout and placement checks as a full match.

All outlining targets can share terminal sequences in single-block and
multi-block functions. The matcher compares disjoint subgroups with the
common ending and with competing calls. It can retain one copy or place a
new shared body. Non-linking branches preserve stack and link state.
Supported exits include exact returns and direct jumps out of the function.
x86 and RISC-V check for references into candidate endings.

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

Investigate families with zero or unexpectedly low success. Turn missed
opportunities into tests with independently justified expectations, improve the implementation when safety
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
