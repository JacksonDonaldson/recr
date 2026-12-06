# Contributing to codezip

## Read first

1. `plan.txt` — project goals, planned passes, and module responsibilities.
2. `ir.md` — the normative IR data model and ISA encoding contract.
3. `parsers/ghidra_xml.py` — the first fully implemented pipeline stage.

If a change affects the IR or ISA contract, update `ir.py` and `ir.md` together.

## Workflow

Before implementing a change, look around the repository, write an
implementation plan, and ask any questions that come up. Settle the plan and
open questions before editing code.

Before committing, verify the staged change set, not just the working tree.
Untracked conftest files, fixtures, or tests are not part of the commit; run the
suite against a clean checkout of the index when a change spans several files.

When a change can alter the number of freed bytes (outlining, function removal,
free-space placement, or stack analysis), measure the same cached pcre2 inputs
before and after. Use `test/build/e2e/x86_64/pcre2/{pcre2test,pcre2grep}` with
the matching `test/build/e2e/x86_64/results/<name>.xml`, run
`python codezip.py <binary> <xml> -o <output> --receipt <receipt>`, and sum the
lengths in the receipt's `freed:` section. To measure the old code, create a
detached worktree at the parent commit and run the same command there. If the
cached fixtures are missing, run `make -C test e2e` first. Record the result in
the "Current state" breakdown.

At the end of every run, update the "Current state" section below so it matches
the repository. Keep it concise: record what is implemented, what is still a
stub, and any essential constraints. Do not add task logs, changelogs, or
transient notes.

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

- Ship every new ISA with test coverage comparable to x86-64 in breadth and
  depth. Use `test/isa/test_intel_manual.py`, `test/isa/test_malformed.py`,
  and the x86-64 state and relocation tests as the baseline. Include a
  corpus spanning the supported instruction forms, exact expected state
  effects across the corpus, control-flow checks, systematic rejection of
  malformed and truncated encodings, and relocation checks against an
  independent assembler where available. Judge parity by the instruction
  forms and behaviors exercised, regardless of how pytest groups the cases.
- Ship a runnable end-to-end workload for every new ISA. Use the x86-64 and
  RV64 pcre2 checks as the baseline. Build and run a substantial workload on
  the target hardware or a suitable emulator before and after rewriting,
  compare its observable results, and verify the freed and modified ranges
  against the receipt. Expose the check as a documented test target.
- Treat spec-format data as untrusted. Enumerate every constant kind and
  selector; unknown values must raise `SlaError`, not return `None`. Silent
  `None` returns hide missing P-code writes and varnode locations.
- Context is constructor-local. After applying context changes, store the
  updated value on the resolved constructor and use it for nested operand
  resolution, varnode lookup, and state recovery. Never reuse the root context
  for nested constructors.
- A constructor with an unresolved required subtable operand is not a valid
  decode. Reject it instead of accepting a prefix-sized partial instruction.
- Canonicalize registers at the parser/IR boundary exactly as `ir.md`
  specifies. Never leak `AL`, `AH`, `XMM0_Qa`, or other SLEIGH sub-varnodes as
  independent machine state.
- Test state effects, not only lengths and bytes. Cover partial registers,
  SIMD/AVX, x87, mask registers, memory addressing, segments, and control flow;
  keep a corpus-wide golden and hand-check representative cases.
- Test the negative space: lone prefixes, truncated encodings, invalid ModRM
  combinations, and every proper prefix of a valid instruction must be
  rejected. `FWAIT` is the documented exception because it is a standalone
  instruction.
- Verify relocation invariants directly: the absolute target before and after
  relocation must match, length must not change, and out-of-range displacements
  must be rejected. Include RIP-relative loads and stores.
- Do not derive expected values only from the implementation. Use an
  independent oracle or hand-computed cases, especially for state effects.
- Validate external fixtures before declaring an upstream bug. Record the tool,
  version, exact bytes, and evidence in `other_peoples_bugs.md`, and keep the
  test strict `xfail` until the external cause is fixed.
- Never let missing NASM, make, or other tooling skip silently. Fixture build
  and execution failures are test failures.
- Add the failure-path test in the same change as the feature. A decoder change
  without malformed-input coverage is incomplete.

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
| `isa/` | ISA interface and x86-64 backend |
| `gpu/` | Optional CUDA backend for range scans and outline matching |
| `optimizers/` | Function removal and outlining |
| `binary/` | ELF, PE, and raw binary access |
| `test/` | Grouped pytest suites, sample C input, NASM fixtures, Ghidra export |
| `test/e2e/` | Opt-in pcre2 end-to-end codezip check and RISC-V baseline |

## Current state

Implemented:

- `make -C test e2e-recr` runs upstream `pcre2test` on x86-64, RV32, RV64,
  and Cortex-M3. It checks state shared by two matcher hooks, original calls,
  function and data imports, object and archive linking, unchanged upstream
  control output, and receipt and patch-stream replay. Cortex-M3 also checks
  raw compaction and manifest-provided free space. `make -C test e2e-recr-pe`
  runs the same workload under Wine for a fixed-base EXE, an ASLR EXE, and a
  DLL loaded away from its preferred base. It also checks codezip receipts,
  Windows API imports, PE checksums, and loader lookup of the hook's unwind
  record.
- Codezip and recr support unsigned AMD64 PE32+ executables and DLLs.
  Codezip reclaims unreferenced code outside loader and unwind ranges and
  skips PE outlining. Recr uses MinGW-w64 COFF objects and archives, calls
  typed Windows API imports through the existing IAT, and rebuilds exception
  and base relocation tables in reclaimed space when required. PE exports,
  receipts and patch streams are normalized to the preferred image base.
  COFF sections and replacement tables require contiguous cleared space.
  Classic Control Flow Guard preserves existing guard slots, target tables,
  and suppression flags. Recr uses Windows-targeted Clang for CFG extensions,
  verifies that indirect transfers use the dispatch slot or original IAT, and
  registers address-taken extension functions and trampolines in read-only
  space. `make -C test e2e-recr-pe-cfg` exercises the guarded trampoline after
  rebasing under Wine and checks suppression, receipts, and replay. Signed,
  CLR, and load configuration features outside classic CFG are rejected.
- Cortex-M3 support for little-endian ARMv7-M soft-float ELF and raw firmware.
  `isa: cortex_m3` or Ghidra's `ARM:LE:32:Cortex` selects the Thumb backend.
  The CPU decoder models IT blocks and recovers direct branches, vector
  pointers, and addresses assembled by MOVW/MOVT. Recr uses
  `arm-none-eabi-gcc`, fixed-width B.W hooks, tagged Thumb function pointers,
  and contiguous extension sections. Entry windows containing IT blocks
  or control transfers are rejected. Cortex-M3 outlining and CUDA are
  unavailable. GNU binutils and QEMU user-mode tests cover relocations,
  ELF and raw hooks, and 32-bit patch stream replay.
  The 5,695-instruction GNU-assembled corpus checks exact state and control flow,
  proper prefixes, and byte-range decoding. Additional tests cover malformed
  operand combinations, Thumb IT effects, and fixed-width relocation at
  GNU assembler encoding limits.
  Ghidra's one-byte Thumb-tagged duplicates of even entries are ignored.
- `pyproject.toml` defines the `recr` distribution for editable and wheel installs.
  The distribution and `recr --version` use the same integer version from `recr.py`.
  It provides the `codezip` and `recr` commands and bundles the x86-64 and RISC-V
  SLEIGH tables and the optional CUDA and RISC-V C sources. The project code is
  available under MIT or the Unlicense. The distribution includes the Apache
  2.0 license and notice for the bundled Ghidra tables.
- `recr` compiles .rec hooks for x86-64, RV32, and RV64 ELF with typed
  Ghidra XML. Hooks match the final component of Ghidra function names. When
  exactly two distinct entries match and one is both shorter and under eight
  bytes, recr selects the longer entry and warns with `ignoring-thunk-function`.
  Both entries stay protected. Other ambiguous hook names are rejected.
  It retains original functions used by the extension, places code and data
  in codezip receipt ranges, and installs fixed-width entry jumps and original
  call trampolines. GCC checks each hook against the selected original's
  prototype, which also declares the original for calls from the extension.
  The prototype comes from the Ghidra function entry or the raw manifest.
  Ghidra `string` data imports are declared as C character arrays.
  RISC-V `__thiscall` entries use the exported `this` structure pointer in
  `a0` as the first C parameter and retain the variadic marker.
  Missing Ghidra prototypes trigger a diagnostic with instructions to commit
  the return and parameter details before re-exporting. Recr rejects hooks
  with a Ghidra memory reference into the interior of the overwritten entry window.
  Code can span disjoint ranges.
  Writable data requires writable cleared space. GCC accepts flags, objects,
  and static libraries.
  Recr reports hook metadata and entry-window errors together before GCC.
  After compilation it collects missing hook bodies, unresolved imports,
  unsupported fixups, missing RISC-V PC-relative anchors, and out-of-range
  fixed absolute relocations before compaction. RISC-V placement checks JAL
  reach, relinks ELF immediates, and keeps
  AUIPC/JALR call pairs together. The RISC-V tests run the RV64 sample and
  execute hooked RV64 and RV32 ELF fixtures under QEMU.
  Recr constrains trampoline returns, hook entries, and split-section
  continuation jumps to the ISA's fixed-width jump range before allocation.
  An upper bound from unprotected file-backed function extents rejects
  impossible trampoline placements before compaction. The trampoline search
  checks RISC-V PC-relative reach and finds interior slots with the required
  `AUIPC` address congruence. Candidates pass relocation checks before consuming
  space. Recr reports trampoline placement failures together and also
  collects final ELF fixup failures after assigning section addresses.
  Recr compacts raw images in memory and reads the freed and modified ranges
  directly from the compaction pass. Validation and placement errors
  leave the output, receipt, and patch stream untouched.
  Successful builds report available, used, and unused placement bytes on
  stderr. Patch-stream usage counts the trampolines included in the output.
  Relocation errors identify the section offset, symbol, and encoding limit
  when known. Placement errors report permissions, alignment, and available
  cleared space. Hook errors identify conflicting entries or reference addresses.
  During compaction, unreachable decoded instructions and instructions crossing
  a declared function end warn with `invalid-function-extent`. Recr excludes
  those ranges, protects overlapping functions and recovered reference targets,
  and requires valid hook extents. Standalone codezip rejects those two extent
  errors. Both CLIs warn and skip functions whose final instruction can fall
  through, protecting any function that contains the continuation address.
  Returns and unconditional jumps, including tail jumps to the next address,
  pass the termination check. Recr applies `invalid-function-extent` to this
  warning and rejects a hook targeting such an extent.
  `--patchstream FILE` (`-p FILE`) writes an additional output for ELF, PE,
  and raw images. The output binary applies the same changes as replaying the stream
  on the original image. These include extension writes and the function
  rewrites and shared blocks needed to reclaim their space. The receipt lists
  these modified ranges and reports no cleared ranges in this mode.
  Each stream record stores the address and byte count as little-endian ISA
  words, followed by the changed bytes. A single all-`0xff` address word
  terminates the stream.
- `recr <manifest.yaml> [<functions.xml>] <hooks.rec>` also accepts static
  raw images. The manifest names the image, gives disjoint virtual regions
  with permissions, and lists entry points to preserve. Regions without a
  `file_offset` allow Ghidra data imports. Only file-backed regions are
  scanned, patched, or used for placement.
  `recr --codezipless` takes placement space from the raw manifest's
  `freed` list of virtual addresses and byte lengths. It skips compaction
  and leaves unused bytes intact. Ranges must be disjoint and file-backed.
  Non-verbose raw builds reuse completed compaction from a private per-user
  temporary cache keyed by the input bytes, mappings, function metadata,
  protected addresses, and implementation. Warnings are rechecked on reuse.
  `recr --cold-cache` starts a fresh process, bypasses saved compaction and
  SLEIGH state, and rebuilds CUDA in a disposable directory with its driver
  cache disabled.
  `recr --cuda` requires a usable backend and a completed CUDA scan during
  fresh compaction. CUDA failures abort the build. Saved raw compaction can
  be reused after checking CUDA availability.
  Functions and C declarations come from the manifest or one parsed Ghidra export.
  Functions shorter than the target's instruction alignment or extending
  outside one file-backed executable region are skipped with warnings. Recr
  accepts `-Wno-skip-short-functions` and `-Wno-function-outside-executable-range`
  alongside `-Wall` and `-Werror` before `--`. RISC-V raw images declare
  their architecture and ABI. Native x86-64 and QEMU RV64 tests build static
  fixtures, patch the raw bytes, and execute them at their mapped addresses
  using both metadata sources.
- Ghidra XML parsing (`parsers/ghidra_xml.py`) and parser dispatch with
  `ParseError` handling; tests are pinned to a real Ghidra 12.2 export.  The
  parser accepts address-space-qualified values such as `ram:00011220`, which
  Ghidra 12.2 emits for RISC-V. The generic little-endian RISC-V languages
  select the RV32 or RV64 implementation. The parser skips multi-range bodies
  and starts single-range bodies at the exported entry, omitting any bytes
  before it. If the export marks no memory sections as artificial, the parser
  skips functions named in the `<EXTERNAL>` namespace.
  Ghidra `caseD_<hex>` pseudo-functions in any namespace and `default` entries
  in generated switch namespaces are excluded from compaction and hook
  selection. Their declared ranges protect overlapping functions and possible
  continuations during compaction. Hook entry spans that overlap these ranges
  are rejected.
- YAML parsing (`parsers/yaml.py`) validates function records from `.yaml`
  and `.yml` exports. A paired sample fixture matches the Ghidra function
  records, rewritten ELF, and receipt.
- ELF access (`binary/elf.py`) using `pyelftools`: `PT_LOAD` virtual-to-file
  mapping, reads with BSS zero-fill, in-memory patching via
  `write(address, data)`, `write_to_disk(path)` (metadata fixups are currently
  a no-op), and `mapped_ranges()` for enumerating loadable virtual-address
  ranges. `mapped_segments()`, `image_bytes()`, and `image_revision()` expose
  the file image that the CUDA backend uploads. `write` rejects unmapped and
  non-file-backed ranges and never touches the input file. `Binary(path)` routes
  ELF or PE by magic bytes. Raw images use the explicit `RawBinary` mapping
  backend. Raw reads can span adjacent virtual regions,
  writes stay within one region, and unmapped file bytes are preserved.
- Codezip and recr support x86-64 and RISC-V dynamically linked executables,
  PIE, and shared objects. They use ELF link-time addresses for receipts
  and patch streams, translating Ghidra's image base for `ET_DYN` input.
  Compaction protects loader entry points, dynamic exports, PLT stubs,
  and executable code affected by dynamic relocations, including RELR.
  PIE reference recovery also checks for external references into a function
  body. Recr uses existing PLT entries for shared-library calls and rejects
  extension fixups that would need new loader relocations. Tests execute
  native dynamic executables, PIE, and a shared object before and after
  compaction and hooking. QEMU runs RV64 dynamic PIE and RV32 PIE. The RV32
  test also verifies the patch stream by replaying it.
- ELF tests (`test/binary/test_elf.py`) build `test/build/sample` with `make`
  when missing or stale, then verify Ghidra-derived `main` bytes and ELF
  mapping. Fixture-build failures are test failures, not skips.
- x86-64 package (`isa/x86_64/`) contains the pinned Ghidra 12.2 SLEIGH files
  and NASM fixtures. `X86_64ISA` decodes through the SLEIGH backend, exposes
  `is_outlinable` and `add_extra_stack_space`, and delegates relocation to the
  SLEIGH backend. `decode_flows` returns only address, length, type, and
  `flows_to`, skipping the state-effect analysis that dominates decode cost;
  its reported fields match `disassemble`. RSP-relative operands are shifted
  by the outline call;
  RBP-relative operands are left unchanged because RBP is callee-saved. Forms
  with no displacement field, disp8 overflow, RSP value use, and EVEX
  compressed disp8 (including after legacy prefixes) are conservatively
  rejected. Trap and control-transfer mnemonics that the decoder classifies as
  arithmetic are rejected explicitly, as are `ENDBR32`/`ENDBR64` so a CET
  indirect-branch target keeps its mark. Fallthrough detection is relative to
  the instruction's own address, not its predecessor. `disassemble` clamps its
  read to the mapped range so instructions at the end of a segment still
  decode.
  `try_interpret_as_pointer` reads the bytes at an offset as both
  little-endian 64-bit and 32-bit addresses and returns every readable value,
  which lets xref recovery find immediates such as `_start`'s
  `mov rdi, main`. NASM-generated tests cover every Intel
  memory form in the corpus across RSP/ESP/RBP/SIB and disp8/disp32 variants.
  `set_instruction_target` repatches relative displacement fields and rejects
  targets that do not fit. `make_call_instruction` and
  `make_return_instruction` synthesize the outline call and return.
  `uses_red_zone` tracks symbolic RSP/RBP offsets through the CFG, so
  RBP-relative locals in a function that never subtracts from RSP are treated
  as red-zone accesses. `can_outline_region` uses the same analysis to allow a
  red-zone function when the outline call's `[rsp-8, rsp)` return-address slot
  is dead on every path: the moved window must not touch it, and no path may
  read it before a covering store, a call or push at the same stack depth, or a
  return. Unmodeled stack updates, unknown RBP state, indirect flows, calls at
  a different stack depth, RSP/RBP aliases, and sites whose stack pointer is
  not pointer-aligned are rejected. The planning pass caches red-zone
  verdicts and block-entry states, shares decoded stack effects between the
  CPU and CUDA, and packs each participating function's CFG once. CUDA
  walks batches of reordered successor paths. The CPU checks small batches,
  unsupported walks, and walks that exceed the device's traversal limits.
  The outliner preserves greedy match order, drops unsafe source sites, and
  recomputes the match's savings.
- `isa/riscv/` implements little-endian RV32 and RV64 with Ghidra 12.2 SLEIGH.
  It decodes standard and compressed instructions, tracks ABI register, RAM,
  CSR and reservation state, relocates direct branches and calls, and
  preserves AUIPC results when the new displacement fits. Missing P-code
  yields opaque effects. The mapped-image scan recovers pointers assembled
  across instructions, including GP-relative references. The direct-flow scan
  checks candidate destinations against known entries before decoding them
  with SLEIGH. It also decodes parcels whose fallthrough is a known entry.
  RV32 and RV64 use CUDA for raw pointers and direct-flow candidate scans
  when available. SLEIGH validates the candidates on the CPU, which also
  tracks addresses assembled across instructions. A C scanner propagates
  constants through both parcel lengths in large ranges. It reads disjoint
  image mappings from a snapshot of the current revision. The Python scan
  handles overlapping mappings, excess alternatives, and systems without a
  host C compiler.
  During large uplifts, CUDA resolves SLEIGH constructors and recovers the
  ordered state effects of common scalar instructions and the flow of direct
  branches, link-register calls, and returns. The CPU decoder
  handles other forms, unresolved encodings, and images without CUDA.
  State batches apply to one image revision. Uplift continues on the CPU
  while the CUDA compiler runs.
  Outlining uses the alternate link register t0 without adjusting the stack.
  The outliner summarizes basic-block transfers and batches upcoming CFGs
  on CUDA. The CPU solves small or deferred graphs, falls back to
  instruction-level analysis for interior edges, and checks each reordered
  suffix. Functions with LR/SC are excluded. GNU binutils fixtures check
  state, malformed input, relocation, link liveness, and exact CLI output.
- `isa/sleigher/` parses the packed `.sla` directly: address spaces, symbols,
  constructors, decision trees, context changes, and P-code templates. The
  x86-64 decoder recovers modified and source register/flag/memory states,
  fills `flows_to` (fallthrough, direct branch/call targets, `UNK_LOCAL` for
  indirect branches, `UNK_NONLOCAL` for indirect calls, none for returns),
  propagates constructor context into nested operands, and canonicalizes
  subregisters to their root register (GPR to 64-bit, vector to ZMM, MM, ST).
  `flows_from` is left for the code-flow recovery pass.  Reassembly refreshes
  fallthrough targets while preserving absolute branch and call targets.
  x87 condition codes map to the flag state, SLEIGH scratch registers are
  excluded, and opaque userops conservatively clobber all tracked state.
  Unknown transfers (calls, returns, and indirect branches) depend on the
  System V AMD64 argument state where applicable and clobber every tracked
  state space except callee-saved RBX, RBP, R12-R15. Traps and system transfers
  that the pinned specification decodes as arithmetic (`INT`, `INT3`, `HLT`,
  `UD0`-`UD2`, `RSM`, system-call and virtualization instructions) conservatively
  clobber and depend on every tracked state, so dependency analysis cannot
  reorder code across them.
  Constructor resolution and state effects are cached per (instruction bytes,
  context); state spaces name register, flag, and memory classes and never
  carry an address, so the state-effect cache is address-independent.
  The parsed specification is also cached on disk between runs, keyed by a
  SHA-256 of the raw `.sla` bytes; the entry records the digest of `sla.py`
  itself, so a changed parser reparses and overwrites the entry. Identical
  P-code templates are hash-consed during the parse, which keeps the cached
  state compact.
  Tests cover an opcode matrix, hand-authored state-effect categories for
  partial registers/SIMD/x87/memory/segments, a committed state-effect golden
  for every decodable Intel form, hand-coded audit regressions, malformed or
  truncated byte rejection, and RIP-relative relocation. Reassembly preserves absolute targets by repatching
  relative displacement fields and is checked against NASM at a relocated
  origin. Five Intel forms are strict xfail for the external bug documented in
  `other_peoples_bugs.md`: EVEX forms missing an immediate in Ghidra 12.2
  SLEIGH.
- `uplifter.py` implements `Uplifter.uplift_function`: a strict linear decode of
  the declared extent, code-flow recovery from the entry that fills
  `flows_from` and `outgoing_references`, and basic-block construction where
  branches and returns end blocks and calls fall through. Decode overruns,
  in-function targets that are not instruction boundaries, and instructions
  unreachable from the entry are rejected, except that a reachable unresolved
  local flow (such as an indirect switch jump) lets the remaining decoded bytes
  become additional entry regions. Those functions keep an `UNK_LOCAL`
  outgoing reference, and `Function.has_unk_local_reference()` reports it so
  CFG-dependent passes can skip them. `Function.pretty_print()` renders the
  result, including incoming and outgoing references, to stdout.
  `test/uplift_sample.py` uplifts and prints every sample function;
  `test/test_uplifter.py` covers the sample, the sample's real GCC jump-table
  switch (`switch_dispatch`), a hand-authored indirect-jump case, and
  rejection paths.
- `Uplifter.build_xrefs()` scans every mapped virtual address for 64-bit and
  32-bit values and successfully decoded control-flow instructions that target a
  known function entry, then records unique incoming references. The
  instruction scan uses the ISA's flow-only decode, so it does not compute
  state effects. Ordinary fallthrough edges are not cross-references. It uses
  `ISA.iter_pointer_references` and `ISA.decode_control_flow_range`. The x86-64
  backend batches both scans on the GPU when available. RISC-V batches the
  pointer scan and filters direct-flow candidates on the GPU. The GPU keeps
  the current immutable reference target set and scratch buffers resident
  between range scans. Ordered disjoint mappings use contiguous device reads.
  The RISC-V CPU fallback reads mapped ranges in bulk, with scalar lookahead
  at range boundaries.
- `gpu/` is an optional CUDA backend. `gpu.available()` probes for `nvcc`
  and a device. Codezip starts preparing the kernel library before it loads
  SLEIGH and uplifts functions, overlapping first-run compilation with CPU
  work. The compiler emits native machine code when it supports the CUDA
  device's architecture. The library is cached in the system temporary
  directory by source text, compiler version, and native target.
  Without a compiler or device every caller falls back to the CPU path. The
  x86-64 kernel is a table interpreter over a flattened copy of the parsed SLEIGH
  spec (`gpu/tables.py`): decision-tree matching, constructor matching, operand
  layout, context ops, expression evaluation, nested-subtable recursion, and
  P-code opcode aggregation all run one thread per address. It also builds the
  flow targets, so no address is handed back to Python. A second kernel does
  address checking (contiguous mapped bytes after an address). Both ISAs share
  a pointer scan with their native widths. The RISC-V flow kernel tests aligned
  standard and compressed parcels against known targets and sends matching
  words to SLEIGH for validation. Images with overlapping or high virtual
  mappings use the RISC-V CPU scan. `test/gpu/` compares x86-64 decoding at
  every mapped address against the per-address CPU decoder, and compares the
  whole Intel form corpus instruction by instruction (and at every byte of the
  concatenated corpus). It checks RV32 and RV64 flow parity across all first
  parcels, pointer widths, mapping boundaries, image revisions, and CPU
  resumption after a failed batch. It compares CUDA scalar instructions
  against the CPU, including ordered state effects and malformed encodings.
  It also checks outline match order, instruction dependencies, and fallbacks
  after compiler and batch failures. The GPU suite requires a usable device.
- `optimizers/function_remover.py` implements `run_optimizer`: any function with
  no incoming references is dropped from the uplifter's function map and its
  whole declared extent is reported as one `FreeSpace` block with a diagnostic.
  The pass only reports ranges; the pipeline fills them.
  `test/optimizers/test_function_remover.py` covers the detection,
  preservation of referenced functions, exact free-space extents,
  and idempotence; the sample's `unreferenced_function` is the live fixture.
- `optimizers/outliner.py` implements the full outlining pass.
  `extract_instruction_regions` matches regions, generates replacement bytes,
  and regenerates the affected functions; `relink_in_instructions` places the
  shared blocks and rewrites the source call sites. It indexes outlinable
  instructions by position-invariant bytes (each instruction is re-linked to
  address zero first), groups blocks that share the same instruction set, and
  estimates net free-space savings after the inserted call, the stored shared
  block, and its return. The CPU search starts with rare encodings and computes
  intersections once per distinct encoding set among an anchor's candidate
  blocks. Large, sufficiently dense indexes use CUDA in bounded batches to
  intersect each eligible anchor signature with other signatures. The
  signature table and scratch buffers stay on the GPU for the matching pass.
  The kernel returns intersections longer than a call. Anchors with more than
  64 unique encodings and unfinished batches after a CUDA failure use the CPU
  search.
  Both paths use the same profitability, ordering, and safety checks. The
  matcher ranks candidates before expanding their source lists, then keeps
  up to 10 per source block and deduplicates them globally. The pass reuses
  canonical encodings for matching and planning. Functions with an unresolved local reference or
  an implicit fallthrough from their last instruction are skipped. Red-zone
  functions are eligible: each candidate source site is checked with `can_outline_region`,
  sites that are unsafe or cannot be reordered are dropped from the match, and
  the savings are recomputed. Candidates with dropped sites are deferred
  until full matches have claimed their blocks. Planning reuses the filtered
  instruction order across equivalent sites and caches validated windows.
  RISC-V planning groups the cached safe sites by instruction order. The pass
  builds replacement instructions after a candidate claims its sites. Block
  reordering indexes instruction positions and checks dependencies and
  control transfers while making the selected window contiguous. For large
  batches of blocks reused across matches, CUDA computes masks of earlier
  instructions each selected instruction cannot cross. The CPU uses those
  masks to test windows and applies the ISA-specific outline safety checks.
  Selected matches are applied greedily without overlapping source blocks.
  Function regeneration relocates every instruction, repatches branch targets,
  rejects any instruction that would grow, and drops the plans for a function
  if it cannot be regenerated. RISC-V caches the encoding checks for
  position-independent instructions and the flow shapes of decoded constructors.
  Retries reuse layouts and recorded call sites for functions with the same
  replacements. RISC-V placement filters addresses by displacement bounds
  when the address space cannot wrap. Relinking stops if no remaining plan
  can share a target anywhere within reach of its source extents. Placement checks
  call reach before relocating a shared block into the smallest compatible
  free range. RSP-relative instructions
  are biased for the call, and source calls are patched to the target. Freed
  function tails and modified live-code ranges are reported separately. The
  sample's `mix_a`/`mix_b`/`mix_c` chain shares a straight-line expression;
  those functions call helpers, so they allocate frames instead of using the
  red zone, and the sample exercises a selected match and freed function tails.
  `test/optimizers/red_zone_outline.s` covers dead slots, post-window reads,
  deeper slots, covering writes and calls, reads inside the window, register
  aliases, and dropping only the unsafe site.
  The temporary `--report-outline-matches` CLI option remains a dry run that
  prints candidates and exits 1 without writing.
- `codezip.py` parses the export, opens the binary, uplifts every function,
  recovers cross-references, runs the unreferenced-function pass, runs the
  outliner, fills every remaining free range with `0xff`, and writes the
  modified binary to `--output` (default `<binary>.codezip`). `--receipt PATH`
  also writes a YAML receipt with `freed` and `modified` ranges.
  Successful CLI runs report reclaimed bytes, outlining usage, and remaining
  free space on stderr.
  `-v/--verbose` logs pipeline progress, parser warnings, free-space results,
  outline selections, and per-function results, and pretty-prints every
  uplifted function. `test/test_codezip.py` covers the CLI flags, verbose
  output, receipt contents, output bytes, and exit codes.
  CLI input, decode, and write errors identify the affected file and retain
  parser locations or decoder details where available.
- End-to-end check (`test/e2e/run_e2e.py`, `make -C test e2e`) builds pinned
  pcre2 10.49 with `-O0 -g3 -fno-pie ...`, exports its
  functions with Ghidra, codezips `pcre2test` and `pcre2grep`, and requires
  pcre2's `make check` to pass before and after. It also extracts patterns and
  subjects from pcre2's `testdata` and runs them through `pcre2grep` in plain
  and UTF modes to exercise the statically linked library; curated cases in
  `test/e2e/survivor_cases.json` cover rare subject escapes, compile-error
  paths, and default line-output paths. The corpus is filtered against a
  reference binary and cached under `test/build/e2e/x86_64/grep-corpus/`. The
  check is opt-in, needs Ghidra and network access, and records the freed
  ranges and byte count under `test/build/e2e/<arch>/results/`. The verifier
  requires freed ranges to be `0xff` and allows other changes only inside the
  receipt's `modified` ranges. The built `pcre2test`/`pcre2grep` binaries are
  cached in `test/build/e2e/<arch>/baseline/`, and Ghidra exports are reused
  when their binary and script hashes match, so only changed inputs are
  rebuilt or re-exported.
  The standalone freed-byte breakdown is `pcre2test` 519 bytes in 60 ranges
  and `pcre2grep` 2161 bytes in 51 ranges (2680 bytes total), the same counts
  before and after CUDA stack-slot checking, table reuse, the RISC-V build
  optimizations, `recr --cuda` and `recr --codezipless` support, Cortex-M3
  support, dynamic ELF and PIE support, PE support, and PE CFG support. Both images and
  receipts match byte for byte across the CPU and CUDA outlining paths. Before
  fallthrough extents were skipped, the counts were 515 and 2146 bytes (2661 total).
  The pre-red-zone baseline was 360 and 2105 bytes (2465 total).
  Switch jump tables are uplifted conservatively as unresolved local flow, so
  the build does not disable them.
- `make -C test e2e-riscv` runs the full pcre2 check on RV64 under QEMU,
  including receipt verification, the original and rewritten `make check`,
  and the plain and UTF corpus. RV64 frees 1640 bytes in 177 ranges from
  `pcre2test` and 2652 bytes in 90 ranges from `pcre2grep` (4292 total).
  The RISC-V build optimizations preserve both images and receipts byte for byte.
  CPU and CUDA paths for scanning, scalar decoding, and outlining produce
  byte-identical images and receipts for both RV64 inputs, including with
  CUDA link-register liveness enabled.
  Before fallthrough extents were skipped, `pcre2grep` freed 2654 bytes in
  91 ranges (4294 total).
  The RV64 pre-outlining counts were 112 and 2056 bytes (2168 total).
- `make -C test e2e-cortex-m3` builds pinned pcre2 as ARMv7-M firmware,
  checks 8,558 plain and UTF cases against a native build, and runs the
  workload before and after codezip under Unicorn's Cortex-M3 model.
  Both ARM result streams match byte for byte. Ghidra exports the firmware,
  and receipt checks account for 2380 freed bytes in 53 ranges.
- Mutation sensitivity check (`test/e2e/mutation_check.py`, `make -C test
  e2e-mutation`, native x86-64 only) flips random bytes in the cached
  codezipped binaries and runs the matching pcre2 test script, plus the
  library corpus for `pcre2grep`. It
  defaults to one executable byte per trial, 20 trials per binary, and a 40%
  minimum detection rate; `--region`, `--flips`, and `--trials` adjust the
  measurement. Per-trial logs and `mutation.json` go under
  `test/build/e2e/x86_64/`. The bulk corpus raises single-byte detection for
  `pcre2grep` from roughly 22% to 52% before survivor triage. The 178 curated
  cases in `test/e2e/survivor_cases.json` come from three triaged samples:
  they catch 38 of 57 flips in the first, 18 of 42 in the second, and 122 of
  346 in the third (eight seeds of 100 trials). The 267 remaining mutations
  are equivalent, unreachable internal-error/UTF paths, or need a library API
  that `pcre2grep` does not expose. Those cannot be killed by an output-based
  CLI test, so 90% remains out of reach.

Still stubs:

- Verification passes

Do not assume an unimplemented module works. Add tests as each stub is filled in.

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
The Cortex-M3 tests use GCC and GNU binutils from the `arm-none-eabi` toolchain
and QEMU user mode (`qemu-arm-static` or `qemu-arm`).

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

Run the RISC-V end-to-end check with `riscv64-linux-gnu-gcc`, QEMU, and the
matching sysroot. The runner accepts `RISCV64_CC`, `RISCV64_QEMU`, and
`RISCV64_SYSROOT` overrides.

```sh
make -C test e2e-riscv
# writes test/build/e2e/riscv64/results/summary.json
```

## Parser conventions

- Ghidra XML provides virtual addresses, not original file offsets. Use
  `UNKNOWN_FILE_OFFSET` for `Function.file_offset`; `Binary` resolves offsets later.
- Skip functions in Ghidra's artificial `EXTERNAL` memory block.
- Do not skip a function solely because its name starts with `<EXTERNAL>::`;
  Ghidra also uses that prefix for real PLT stubs.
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
- Avoid new dependencies unless they are necessary; update `requirements.txt`.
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
