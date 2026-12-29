# Contributing to codezip

## Read first

Read the non-negotiable constraints below for any rewriting change. Choose
additional references according to the work.

- For pipeline design or module responsibilities, consult `plan.txt`.
- For IR or ISA work, read the normative contract in `ir.md`. Update
  `ir.py` and `ir.md` together when the contract changes.
- For ISA implementation and coverage audits, follow the
  [ISA implementation guide](isa/README.md).
- For Ghidra XML work, read `parsers/ghidra_xml.py` and the parser conventions below.
- For reverse engineering in Ghidra, **find and use a trusted local Ghidra
  MCP server first**. If none is available, prefer setting up
  [bethington/ghidra-mcp](https://github.com/bethington/ghidra-mcp)
  before writing custom analysis scripts. See `recr --docs mcp`.
  Builds from existing metadata work offline without a server.

## Workflow

Before implementation, inspect the affected code and tests and write a brief
plan. Proceed when the requirements are clear. Ask before editing if a choice
would change the requested behavior, scope, or compatibility guarantees.

Before committing, verify the staged change set, not just the working tree.
Untracked conftest files, fixtures, or tests are not part of the commit; run the
suite against a clean checkout of the index when a change spans several files.

Update “Current state” when a listed capability, restriction, test target,
or stub changes.

At the end of every feature implementation, request an independent review
from a new subagent with clean context (`fork_turns="none"`). Give the reviewer
the requirements and the changes to inspect. Evaluate the findings, fix
confirmed issues and rerun affected tests before reporting completion.

## Non-negotiable constraints

- Binary semantics must not change.
- Function entry points and extents must not move. Instructions may move within a function. Only recr may grow an ELF or PE output to accommodate extension placement when cleared space runs out. Codezip, raw images and patch streams stay fixed-size.
- Functions must not grow. Reject any relocation that cannot be encoded at its new address.
- No instruction may be relocated without an `isa.can_encode` check.
- `BasicBlock` owns its instructions; `Function` owns its basic blocks.
- `flows_from` / `flows_to` contain absolute addresses, not block-relative addresses.
- Every instruction that can be outlined must return `True` from
  `isa.is_outlinable(instruction)`.

When in doubt, be conservative: reject an optimization rather than risk changing behavior.

## Layout

| Path | Responsibility |
| --- | --- |
| `codezip.py` | CLI and pipeline orchestration |
| `recr.py`, `recompiler/` | Compile and place .re.c extensions and function hooks |
| `input_parser.py` | Select and run an input parser |
| `parsers/` | YAML, Ghidra XML and saved Ghidra programs |
| `ir.py` | IR data model |
| `cache.py` | Shared on-disk cache root for the CUDA build and SLA parse |
| `uplifter.py` | Bytes → instructions → basic blocks → CFG |
| `isa/` | ISA interface, SLEIGH support, and x86, RISC-V, Cortex-M, ARMv7-A, AArch64, MIPS, and PowerPC backends |
| `gpu/` | Optional CUDA and Vulkan backends for range scans and outline matching |
| `optimizers/` | Function removal and outlining |
| `binary/` | ELF, PE, and raw binary access |
| `test/` | Grouped pytest suites, sample C input, NASM fixtures, Ghidra export |
| `test/e2e/` | Opt-in codezip and recr workloads for supported targets |

## Current state

Run the listed end-to-end targets with `make -C test <target>`.

| Target and formats | Codezip compaction | recr hooks and placement limits | End-to-end targets |
| --- | --- | --- | --- |
| x86-32 non-PIE ELF and raw | Function removal and outlining, optional CUDA or Vulkan. Outlining preserves call addresses by jumping over reclaimed bytes and excludes functions with MOV to SS or POP SS. | System V i386, checked entry trampolines, and contiguous extension sections. Trampolines cannot relocate MOV to SS or POP SS. Dynamic ELF calls use existing absolute PLT stubs. | `e2e-x86`, `e2e-recr ARCH=x86` |
| x86-64 ELF and raw | Function removal and outlining, optional CUDA or Vulkan | Fixed-width entry jumps and trampolines. Dynamic ELF calls use existing PLT entries, and verified import stubs accept `@@` hooks. | `e2e`, `e2e-recr` |
| Little-endian RV32 ELF and raw | Function removal and outlining around fixed calls, including proven JALR and C.JALR targets. Each shared call body uses one proven dead link register. All registers are live at returns. Optional CUDA or Vulkan. | Fixed-width jumps must reach their targets. Compressed entry windows may span a conditional branch and its fallthrough. Raw manifests declare the ISA and ABI. C and Zc extensions enable two-byte alignment. | `e2e-riscv32`, `e2e-recr` |
| Little-endian RV64 ELF and raw | Same as RV32 | Same hook and placement limits as RV32. Absolute `HI20` relocations accept high addresses reachable with a sign-extended LUI and signed 12-bit offset. | `e2e-riscv`, `e2e-recr` |
| Cortex-M3 soft-float ELF and raw | Function removal and LR-safe Thumb outlining, optional CUDA or Vulkan | Thumb B.W hooks require contiguous extension sections. Direct branches and returns can be relocated. Calls, indirect branches, and IT blocks are rejected in entry windows. | `e2e-cortex-m3`, `e2e-recr` |
| Cortex-M4/M4F, M7 and M33 non-PIE ELF and raw | Thumb-2 removal and LR-safe outlining as on M3 | Soft, softfp or hard float. M33 excludes TrustZone transitions. | `e2e-recr-arm`, `e2e-arm-pcre2` |
| ARMv7-A little-endian non-PIE ELF and raw | ARM and Thumb share reference scans and free space. Outlining stays within each state. | Simultaneous ARM and Thumb hooks with interworking. A32 `R_ARM_CALL` accepts BL and immediate BLX. Verify each function using ELF mapping symbols, Ghidra TMode ranges or raw function states. | `e2e-recr-arm`, `e2e-arm-pcre2` |
| Little-endian AArch64 LP64 ELF and raw | Function removal and X30-safe A64 outlining, optional CUDA or Vulkan | A64 B hooks require contiguous extension sections. Direct branches and returns can be relocated. GNU branch protection properties and context-dependent entry instructions are rejected. | `e2e-aarch64`, `e2e-recr ARCH=aarch64` |
| MIPS32 O32 and MIPS64 N64, both byte orders, static non-PIC ELF and raw | Classic integer, floating-point, privileged and coprocessor decoding, function removal and link-safe outlining with indivisible delay slots, optional Vulkan | Eight-byte J and NOP hooks, contiguous sections, direct transfers within the PC + 4 region. | `e2e-mips-pcre2`, `e2e-recr-mips-pcre2`, `e2e-mips`, `e2e-recr-mips` |
| Big-endian PPC32 and either byte order PPC64, static non-PIE ELF and raw | Function removal and LR-safe outlining around fixed calls and synchronization barriers, optional Vulkan. Load-reserve instructions with either hint exclude the function from outlining. ELFv2 supports verified eight-byte TOC setup. Big-endian ELFv1 descriptors preserve code. | System V PPC32 and ELFv2 PPC64. Four-byte B hooks, contiguous extension sections, no new TOC. | `e2e-powerpc-pcre2`, `e2e-powerpc`, `e2e-recr-powerpc` |
| AMD64 PE32+ EXE and DLL | Function removal outside protected loader and unwind ranges. Pointer scans recognize absolute addresses and 32-bit RVAs. | Unsigned native images, including classic CFG and leaf IAT thunks. COFF sections and replacement tables require contiguous space. CFG extensions use Windows-targeted Clang. | `e2e-recr-pe`, `e2e-recr-pe-cfg` |

- Codezip checks the selected decoder, including `--isa`, against the ELF
  machine, word size and byte order before joining function ranges.
  ELF reference scans skip validated plain `.eh_frame` records. Records
  with personality pointers, exception data or DWARF expressions are
  still scanned. Unwind coverage continues to constrain outlining.
- x86-64, RISC-V, and AArch64 support dynamic ELF executables, PIE, and shared
  objects. Extension fixups requiring new loader relocations are rejected.
- After attempting reclaimed space, recr can add ELF or PE sections for
  extension data, code, trampolines and PE loader tables. `-Wnew-section`
  warns once per added permission group by default. Raw builds and builds
  requesting patch streams keep a fixed image size.
- The `--vulkan` and `--cuda` options require a device scan on fresh
  compaction and check availability on cache hits. MIPS and PowerPC accept
  `--vulkan` and reject `--cuda`. `--codezipless` excludes both options.
  ARM and Thumb reuse immutable pointer targets. After the required scan,
  Vulkan leaves small ARM and Thumb ranges to the CPU.
  Vulkan batches range decoding and direct control-flow scans for
  ARMv7-A in both states, RV32 and RV64.
- Codezip and recr reject overlapping ELF `PT_LOAD` virtual memory ranges,
  including zero fill. When disjoint loads share file bytes, both tools
  enable `-Woverlapping-segments` by default and preserve every affected
  segment during compaction. Recr rejects hooks and ELF header changes
  that would modify those segments. Adjacent ranges are allowed.
- Codezip supports in-place binary output. The receipt must use a separate
  file from the output binary, including when the output path defaults to
  `<binary>.codezip`.
- Where overlapping function ranges are accepted, compaction skips every
  affected function, including replacement body reuse. Split functions
  protect their individual fragments without reserving unrelated gaps.
- Recr allocates trampolines only for originals imported by the extension.
  With compaction enabled, recr reuses contiguous replacement bodies
  after the landing pad and entry jump except on mixed ARM/Thumb images.
  Confirmed interior references
  stop reclamation with an error. Uncertain matches warn by default.
- Raw writes and placement use file-backed regions. Raw manifests can declare
  free ranges with explicit permissions. Normal builds combine them with
  reclaimed space and protect overlapping functions from compaction.
  `--codezipless` uses only the declared ranges. Recr uses range permissions
  when placing sections and trampolines. ELF, PE, and raw receipts record
  freed-range permissions, and all three formats support replayable patch streams
  with CRC32 checks by default. `--yolopatchstream` writes the original diff-only
  format and can be used alongside `--patchstream`.
- Before building, recr checks that it can write the binary, requested patch
  streams and receipt. A later I/O failure can still leave partial outputs.
- PE rejects CLR images and load configuration features outside classic CFG.
- Builds, plans and requirements reports discover hooks after target C
  preprocessing. All active declarations and the definition of a hook must
  use the same marker. Recr compiles and links separately regardless of
  the compiler executable name. Template extraction still reads source directly.
  Both paths use Tree-sitter C to locate file-scope hook declarators,
  including parenthesized names and inline return types. Templates refer
  to named aggregate and enum types by tag. Only function declarations
  and definitions register hooks or select forced mode. Marked references
  to declared hooks remain valid. Other markers pass through unchanged.
- `.re.c` hooks marked `@@` can override fallthrough past the declared function
  extent, unresolved local flow, and heuristic pointer matches. After
  rejoining verified alignment gaps, recr can import a split Ghidra function
  at a checked entry starting any range and preserves its fragments.
  Hooking one requires `@@` and a complete patch within the entry range.
  Split hooks preserve forward gaps and earlier gaps with possible local
  flow. Hooks using `@@`
  can select an exact exported entry with `--hook-entry`. On x86 they can
  discard entry-reference scan hits verified to start inside another instruction.
- Thumb compaction recognizes immediate MOV, MOVS and MOVW as low-half
  sources for MOVT. For adjacent MOVW/MOVT pairs in lifted code, unresolved
  transfers or possible entries that bypass MOVW keep the conservative scan.
  See [Thumb reference recovery](isa/cortex_m3/README.md).
- Thumb forced hooks can rejoin a Ghidra entry halfword split by its
  Thumb address marker and can cover a narrow conditional branch and its
  fallthrough within a verified entry range.
- Ghidra hook declarations resolve typedef chains, target-specific scalars,
  Windows typedefs, Zig pointer spellings, pointers to arrays and opaque
  types, and known Zig and C aggregates whose layouts match the export.
  XML and saved programs generate checked definitions of named structs
  for templates, imports and hooks, including nested structs, arrays
  and recursive pointers. Natural layouts support by-value calls and
  returns. Explicit gaps and packed layouts support pointer and data
  access. Unsupported layouts retain forward declarations for pointers.
  XML and saved programs normalize equivalent C scalar spellings and
  preserve qualifiers at each pointer level. Arrays of pointers to arrays
  retain both sets of bounds through typedefs. Parameter storage checks
  use the resolved scalar type and pointer depth.
  XML imports and hooks use the entry's formal signature and prefer exact
  non-root typedefs over Ghidra scalar names while preserving compiler and
  Windows ABI types. A function datatype can supply a missing import signature.
- The [manual instruction inventories](test/isa/manual/README.md) cover both
  x86 modes, RV32 and RV64, Cortex-M, ARMv7-A, A64 and Power ISA v3.1C.
  Both PPC64 byte orders decode the full Appendix H inventory. PPC32
  uses the native-width profile. Relocation preserves ADDPCIS and
  PC-relative prefixed targets. Eight-byte instructions cannot straddle
  a 64-byte boundary. Hooks and compaction protect separate suffix entries.
  [Local Ghidra additions](other_peoples_bugs.md) cover IA-32 VEX FMA,
  CLFLUSHOPT and 64-bit-index gathers and scatters, plus RISC-V FENCE.TSO
  and HFENCE. The x86 specifications also correct MPX, prefetch, VERR,
  VERW and six AVX-512ER SAE forms. Both x86 modes exclude functions
  using MPX from outlining and reject stack-relative BNDMK adjustments.
  Thumb FP profiles recognize VCVTB and VCVTT conversions.
- Both x86 modes account for the trailing immediate on VGETMANTSD, VGETMANTSS,
  VREDUCESD, VREDUCESS and VRNDSCALESS in CPU and GPU decoding.
- On x86-32, the reference scan tracks consecutive ADD and LEA uses of
  the same base register after a call/pop sequence or PC thunk.
- RV32 and RV64 select extensions from ELF attributes and flags or raw
  `riscv.march`. [RISC-V profiles](isa/riscv/README.md#architecture-selection)
  distinguish compressed integer and FP encodings, including Zcmp returns,
  Zcmt transfers and RV32 Zclsd. Vector instructions stay fixed. Zicfilp
  hooks preserve an entry LPAD.
- On RV32 and RV64, the reference scan combines `__global_pointer$` with
  GP values from adjacent AUIPC/ADDI and LUI/ADDI pairs across all mapped
  scan ranges. It tracks logical right shifts by immediate counts with
  SRLI, C.SRLI and, on RV64, SRLIW. Both scanners follow Zba shifted
  additions and RV64 unsigned-word forms. Calls resolved through those
  shifts or Zba keep unknown effects for outlining. Only calls that write `ra` can use a
  callee's return summary for outlining.
- For intact x86-64 ELF and raw hook sections, recr intersects entry jump
  reach with PC-relative relocation ranges for imports, absolute symbols
  and previously placed contiguous sections.
- On x86-64, RIP-relative references to function entries keep those functions
  live in fixed-address ELF, position-independent ELF and PE images.
  Pointer scans check full 64-bit addresses and both zero-extended and
  sign-extended 32-bit values. Escaped or indexed stack addresses block
  outlining in their blocks and downstream blocks. Local or unresolved calls
  in such functions exclude the entire function. Call-based matches still
  need a dead return slot.
  A leading PUSH RBP, optionally after ENDBR64, can save the caller's
  frame pointer when the prologue has no back edge. Call-based outlining
  matches RIP-relative operands by absolute target, even above 2 GiB.
  EIP-relative LEA must stay at its original address. If one function
  cannot be relocated, other checked x86-64 sites can still share the
  body when profitable.
  Functions loading SS with MOV are excluded from outlining. Shadow stack
  instructions cannot enter shared bodies. FNSTENV, FSTENV, FNSAVE, FSAVE,
  FXSAVE or FXSAVE64 in executable code pins x87 instructions at their
  original addresses throughout the image.
- MIPS reference scans follow SLL address calculations in both byte orders
  and sign-extend the 32-bit result on MIPS64. The scan retains the original
  base across in-place SLL and index additions or ORs, up to 4,096 values.
- PowerPC reference scans track ADDPCIS, PADDI and prefixed displacement
  loads and stores. PADDI and PNOP retain both paths through the suffix,
  up to 4,096 merged addresses per register. PPC64 reference scans follow `addis r2,r12,imm` using both the tracked
  values of r12 and the possible ELFv2 global entry address.
- The shared outliner tries profitable contiguous subsets of failed
  matches after assigning blocks to successful full matches. It scores
  intervals using indexed stack or link checks, including successor paths,
  and actual skip costs. The winning subset passes the same ISA safety,
  layout and placement checks as full matches.
- AArch64 reference scans pair ADRP with immediate ADD/SUB in W or X
  registers and zero-extend 32-bit results.
- 32-bit ARM and AArch64 can outline around recursive BLs to the entry
  and ADRs targeting addresses outside the function. Both stay at their
  original PCs. Calls into the function interior exclude it from outlining.
- All outlining targets can share terminal sequences in single-block and
  multi-block functions. Non-linking branches preserve stack and link state.
  The matcher compares disjoint subgroups against their common ending and
  competing calls. It can keep an existing copy or allocate a shared body.
  Supported exits include exact returns and direct jumps outside the function.
  x86 and RISC-V check for references into candidate endings. RISC-V
  emits C.J only when the matched ending contains compressed code. If a
  retained RISC-V ending moves during layout, placement can retry with
  another checked copy.
- `e2e-outline-audit` measures CPU outlining by function family on all
  registered ISAs, including ARM and RISC-V float ABIs and PPC64 ELFv1.
  It needs Zig, QEMU user mode and GNU PPC64 binutils. Use `ARCH=ppc32`
  to select one target. See [the audit guide](test/e2e/outline_audit.md).
- The outlining audit and codezip end-to-end targets check
  [compactness minima](test/e2e/README.md#compactness-minima) per input build.
  Regressions fail. Improvements and new builds warn by default. Always
  raise the minimum for every verified increase. Run the affected target
  with `RAISE_MINIMA=1` and review the changes to `test/e2e/compactness.json`.
- `e2e-arm-pcre2` runs the PCRE2 firmware and recr workloads on Cortex-M3,
  M4/M4F, M7, M33 and ARMv7-A in ARM, Thumb and mixed states. The 21
  builds cover soft, softfp and hard float where supported, including
  single- and double-precision M7. The target needs
  newlib, arm-none-eabi GCC, Unicorn 2 and Ghidra. See the
  [ARM PCRE2 targets](test/e2e/README.md#arm-pcre2-firmware).
- The [Zephyr shell trials](usability_testing/README.md#build-the-other-arm-variants)
  use raw firmware and QEMU serial I/O on nine ARM configurations. In
  `usability_testing/`, build them with `make -C tests/cortex-m3 variants`.
  The `cortex-m3` trial modifies ping. `cortex-m3-counts` requires four
  cooperating hooks and has a separate `check_counts.py` checker.
- `e2e-hook-audit` reports `@` and `@@` eligibility and rejection reasons for
  Ghidra's auto-analyzed recr pcre2test builds after committing decompiler
  prototypes.
- The Ghidra XML parser skips external entries before checking switch
  label bodies or identifying Thumb aliases.
- Codezip and recr preserve functions in Ghidra overlays and functions
  with any fragment intersecting a RAM overlay. Recr rejects imports and
  hooks for them, including `@@`, with XML, GBF and saved projects.
  Use `-Wghidra-overlay` to report skipped functions.
- Codezip and recr warnings have individual `-W` switches. Both enable
  `-Woverlapping-functions` by default when compaction preserves overlapping
  function ranges. Both also enable `-Wghidra-entry-point-mismatch` by default.
  Both skip functions whose entry does not start a body range and preserve
  their fragments during compaction. For saved programs, declared raw free
  space must also avoid those fragments. Split sizes sum all ranges until
  verified alignment gaps are joined.
  Recr enables
  `-Wundefined-type` by default when a hook or import uses an unsigned integer
  for a Ghidra undefined type. It also enables `-Wraw-pie` for load-time
  fixups in raw builds of x86-64, AArch64 and RISC-V PIEs and shared
  objects and `-Wreplacement-reference` for uncertain matches in reclaimed
  hook bodies. With saved programs, `-Wparameter-storage` warns by default
  about known differences between hook parameter locations and the compiler ABI.
  Recr skips declarations for saved data labels that match C keywords or
  known import header macros and enables `-Wghidra-label-name` by default.
  Their addresses remain available to `--inspect`.
  When a Ghidra hook prototype is missing, recr enables `-Wmissing-prototype`
  by default and uses the source hook type to declare the original. Unsupported
  signatures remain errors. Other tool warnings are opt-in.
  Compiler diagnostics show the original `@` and `@@` markers and map
  locations on rewritten lines back to matching source tokens.
  Recr forwards compiler and linker diagnostics and supports `-Werror`.
- Parsed SLEIGH tables are reused within a process and cached on disk across
  runs. `--cold-cache` starts a fresh process and bypasses the saved caches.
- `recr --docs` lists offline pages. Select a number, approximate name or `all`.
- Recr accepts `PROGRAM@PROJECT.gpr` for local programs saved by Ghidra
  11.0 through 12.2 with a matching executable SHA-256. It reads the project
  index, journal and latest numbered GBF directly in Python.
  `recr --extract-gbf PROGRAM@PROJECT.gpr OUTPUT.gbf` copies the latest save.
  Recr also accepts a standalone `.gbf` wherever a project selector is used.
  Compaction merges saved references with scanned references after joining
  alignment gaps. Whole-body replacement ignores targets reached only by
  verified local direct or computed jumps. Entry checks retain those targets.
  Hooks follow explicit local thunk chains to their terminal functions.
  A final unconditional direct call to a Ghidra No Return function, including
  through a saved thunk, can end an extent. Join errors identify the failing
  gap or instruction. Reference errors include known sources, kinds and owners.
- `recr --inspect` reports exported symbols, address translations, prototypes
  and individual hook entry checks as a table or JSON. Use names, address
  queries or bounded globs. It skips hook compilation and placement.
  For raw manifests, `--inspect` and `--template` recognize optional metadata
  only when the export file or Ghidra project exists.
- `recr --template` preserves import declaration order with or without name
  or glob filters. A `.re.c` file before the filters supplies missing Ghidra hook
  prototypes. Unmatched filters are reported together. Templates check split
  entries even when a hook file supplies the prototype, including entries
  along saved thunk chains. Templates, plans and builds explain invalid
  split entries and list ambiguous addresses.
  `--requirements` measures compiled sections and trampolines before
  placement. `--plan` checks actual placement. Both report resolved hooks
  as JSON without writing build outputs. See `recr --docs raw-arm` for
  mixed ARM/Thumb manifests.
- Verification passes remain stubs.

## Setup and checks

See the [test setup guide](test/setup.md) for non-GPU dependencies on
x86-64 Fedora, Debian and Ubuntu. Use `./install.sh --check` to verify the
installed tools. Source the environment in each shell before testing.

```sh
./install.sh
source .venv/test-env
python -m pytest -q --ignore=test/gpu
```

Use `python -m pytest -q` to include the GPU suite. It selects CUDA if
`nvcc` is on `PATH`, otherwise Vulkan. Run
`python -m pytest -q test/gpu --gpu-backend=vulkan` to select Vulkan
explicitly. Add `--gpu-backend=cuda` to exercise both. Recr tries CUDA by
default and falls back to the CPU. Use `--vulkan` or `--cuda` to require a
backend. Vulkan needs a Vulkan 1.1 loader and compute driver. Rebuild the
[packaged shaders](gpu/vulkan/README.md) after editing Slang sources.

CUDA needs `nvcc` and a CUDA device. The backend loads the shared library
built from `gpu/kernels.cu` using `ctypes`. Both the kernel build and
the parsed SLEIGH specification are cached under the system temporary
directory (`codezip-cuda/`). Remove that directory to force a rebuild or a
fresh parse. Tests of the raw compaction cache use a separate temporary
directory and share the parsed SLEIGH tables.

The x86-32 hook tests use GCC with `-m32` and GNU binutils with ELF32 support.
The pcre2 targets build with Zig and run with `qemu-i386-static` or `qemu-i386`.
Set `X86_CC` to override the pcre2 compiler and `X86_QEMU` to override QEMU.

Use NASM 2.16.02 or newer. The corpus is generated with NASM 3.02; NASM
2.16.01 emits PTWRITE without the mandatory `F3` prefix (see
`other_peoples_bugs.md`).

The RISC-V decoder tests require `binutils-riscv64-linux-gnu`, which can
assemble and link both RV32 and RV64 fixtures.
The RISC-V recompilation tests also require the cross GCC, QEMU for both word
sizes, and the RV64 sysroot. The tests accept `RISCV64_CC`, `RISCV64_QEMU`,
`RISCV32_QEMU`, and `RISCV64_SYSROOT` overrides.
The ARM decoders use Capstone 6.0.0 Alpha 11, pinned while the v6 API is in
prerelease. The 32-bit ARM tests use GCC and GNU binutils from the
`arm-none-eabi` toolchain and QEMU user mode (`qemu-arm-static` or `qemu-arm`).
The AArch64 tests use Zig and QEMU user mode (`qemu-aarch64-static` or
`qemu-aarch64`). Set `AARCH64_CC` to use a different cross-compiler or
`AARCH64_QEMU` to override the emulator.

MIPS tests use Zig and QEMU user mode for mips, mipsel, mips64 and
mips64el. Set `MIPS_AS=mips64-linux-gnu-as` to assemble the entire manual
corpus with GNU binutils. Run `make -C test e2e-mips-pcre2 VULKAN=1` for pinned pcre2
compaction and `make -C test e2e-recr-mips-pcre2 VULKAN=1` for the matcher
hooks. The separate `e2e-mips` and `e2e-recr-mips` graph tests check shared
outline calls and a hook from a headless Ghidra export.

PowerPC tests need Zig and QEMU user mode for ppc, ppc64 and ppc64le.
The PPC64 dispatch test uses QEMU's `power10` CPU. The manual inventory
needs `powerpc64-linux-gnu-as` with Power10 support. ELFv1 also uses
`powerpc64-linux-gnu-ld`. Run
`make -C test e2e-powerpc` to execute the graph workload on all three targets.
Run `make -C test e2e-powerpc-pcre2` for all four PCRE2 builds. The ELFv1
build uses `PPC64_ELFV1_CC` with static glibc. The runner decodes all
exported function ranges, including split functions and runtime code,
then selects complete PCRE2 functions for compaction using DWARF extents.
Add `VULKAN=1` to require Vulkan scans.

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

Use the session `sample_xml` fixture with `sample_elf`. The extended x86-64
and RV64 recr samples each get their own headless Ghidra analysis. Pytest
keeps the exports in temporary directories. Set `GHIDRA_HOME` to override
the default `~/opt/ghidra` installation. Parser tests use pinned exports.

Ghidra 12.2 requires JDK 25. The installer records both `GHIDRA_HOME`
and `JAVA_HOME` in `.venv/test-env`.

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
- Rejoin Ghidra ranges separated only by verified alignment NOPs as soon
  as image mappings and addresses are available. Keep remaining split
  functions in hook metadata with their original ranges and out of compaction.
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

- Run tests on the host outside the Codex sandbox by default. Request host
  execution up front for pytest, `./install.sh --check`, and end-to-end targets.
  The sandbox can block Wine's local sockets and Podman's user namespaces.
- Always report test failures and setup errors to the user, including
  pre-existing failures and failures that pass on retry. Identify the
  affected tests, the known cause if available, and the outcome of any rerun.
- Use pytest.
- Add tests for new behavior and failure paths.
- For every change to rewriting safety, follow the ISA guide's
  [coverage requirements](isa/README.md#test-combinations-of-safety-assumptions).
- Use mutation testing for each new or changed safety check. Disable one
  check at a time in an isolated copy and verify that a regression test fails
  for the expected reason. Restore the check and verify that the test
  passes. Report which test caught each mutation and any assumptions the
  tests could not verify independently.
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
  equivalent YAML fixtures, including the RV64 Ghidra metadata.
- Generated fixtures must not contain machine-specific paths, usernames, or
  timestamps. Sanitize them before committing.
- Run tests for the affected behavior. Run the full suite with
  `python -m pytest -q` when the scope of the change or the risk of regressions
  warrants broader coverage.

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
- [ ] Independent clean-context review completed for feature implementations
- [ ] No change to binary semantics or layout constraints
- [ ] Encoding/relocation failures are rejected, not assumed safe
- [ ] IR and ISA docs updated if their contract changed
- [ ] `AGENTS.md` "Current state" is accurate and concise
- [ ] No machine-specific data committed
