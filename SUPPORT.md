# Supported targets

The ELF targets below also accept raw images. Codezip supports function
removal and outlining on those targets. For PE it supports function removal
outside protected loader and unwind ranges. See the [test targets by
architecture](test/e2e/README.md#targets-by-architecture) to exercise a backend.

| Architecture and image | Codezip constraints | recr hooks and placement |
| --- | --- | --- |
| [x86-32](isa/x86_32.md), non-PIE ELF | Preserves call addresses and ENCLU. Tracks eight-byte CET shadow-stack tokens. Explicit shadow-stack operations exclude call-based outlines. Functions with STI, MOV to SS, POP SS or LSS cannot be outlined. XBEGIN uses the full EIP for its fallback. | System V i386, contiguous sections, existing absolute PLT stubs. Entry trampolines cannot relocate STI, MOV to SS or POP SS. |
| [x86-64](isa/x86_64/README.md), ELF | Preserves original call addresses. Checks stack aliases and the return slot for outline calls. Supports AMX palette 1 and CET shadow-stack tokens. Explicit shadow-stack operations exclude call-based outlines. Functions with STI or MOV to SS cannot be outlined. | Entry trampolines cannot relocate calls. Original RIP-relative references wrap at 64 bits. C hooks check relative memory overlap and tile configuration reach, including ENDBR padding. STI, MOV to SS and ENCLU stay fixed. Dynamic calls use existing PLT entries. Verified import stubs accept `@@`. |
| [RV32 and RV64](isa/riscv/README.md), little-endian ELF | Checks vector width pairs and enabled Zv profiles, including composite extensions. Calls that expose the continuation as data stay fixed. NTL hints prevent outlining. Each shared call body needs one dead link register across all sites. All registers are live at returns. | Fixed-width jumps must reach. Writes that can clear `misa.C` must preserve PC modulo four. Compressed entry windows can span a conditional branch and fallthrough. Raw manifests declare ISA and ABI. |
| [Cortex-M3](isa/cortex_m3/README.md), soft-float ELF | Thumb outlining preserves live LR values. MOV from PC to a low register can use a same-width ADR within range. | Thumb B.W hooks need contiguous sections. Entry windows allow direct branches and returns but exclude calls, indirect branches and IT blocks. |
| [Cortex-M4/M4F, M7 and M33](isa/cortex_m3/README.md#additional-profiles), non-PIE ELF | Thumb-2 with the same LR checks as M3. M33 assumes Non-secure code memory only and includes SG as a NOP, TT, TTT and PLDW. | Soft, softfp or hard float where supported. M33 excludes TrustZone transitions. |
| [ARMv7-A](isa/cortex_m3/README.md#additional-profiles), little-endian non-PIE ELF | A32 and Thumb support Advanced SIMD, CP14 Debug and CP15 transfers. A32 PC arithmetic can use equivalent fixed-width immediates. Both states share reference scans and free space. Each state outlines separately. ENTERX selects ThumbEE on verified paths within a function or unlisted code. | Mixed hooks support interworking. System state accesses cannot enter trampolines. Verify state using ELF mapping symbols, Ghidra TMode ranges or raw function states. |
| [AArch64](isa/aarch64/README.md), little-endian LP64 ELF | Armv8.5-A with [selected features](test/isa/manual/README.md#aarch64). A64 outlining preserves live X30 values. BL cannot move onto or away from a call to the next instruction. System register placement depends on selector and direction. | B hooks need contiguous sections. Direct branches and returns can move. GNU branch protection properties and context-dependent entry instructions prevent hooking. |
| [MIPS32 O32 and MIPS64 N64](isa/mips/README.md), either byte order, static non-PIC ELF | Release 1 and 2 decoding with FPR mode checks. Selected CP0 reads and standard barriers can move in order. Delay slots stay attached. Reachable exception instructions and potentially trapping CTC1 writes fix the bundle in place. Loads and stores protect code bytes. | Eight-byte J and NOP hooks, contiguous sections and direct transfers within the PC + 4 region. A branch can move with a provably annulled slot. Hooks cannot displace active barriers or overwrite code read as data. |
| [PPC32](isa/powerpc/README.md) big-endian and [PPC64](isa/powerpc/README.md) either byte order, static non-PIE ELF | Original linking branches and synchronization instructions stay fixed. Special-register transfers use per-selector read and write rules. Load-reserve instructions with either hint exclude the function. Supports verified ELFv2 TOC setup and protects code referenced by ELFv1 descriptors in either byte order. | System V PPC32, ELFv2 PPC64 and ELFv1 PPC64 with a single TOC and 24-byte descriptors. Four-byte B hooks, contiguous sections, no new TOC. |
| [AMD64 PE32+](README.md#windows-pe-images), GUI and console EXE and DLL with classic CFG or without CFG | Pointer scans recognize absolute addresses and 32-bit RVAs. | Unsigned images and leaf IAT thunks. COFF sections and replacement tables need contiguous space. CFG extensions require Windows-targeted Clang. CLR is unsupported. |
| [i386 PE32, native subsystem, nonempty DVRT and AMD64 EHCONT or retpoline images](recompiler/faq.md#windows-pe) | No compaction. | C hooks with extension placement in new sections. i386 requires the Windows C calling convention and stack-neutral replay. PE hooks support short relays, DVRT function overrides, v1 symbols 3–5 and [verifiable v2 RF prologues and epilogues](recompiler/faq.md#pe-hooks-that-require-new-sections). CFG table additions and fixed-size patch streams are unsupported. |

## Direct assembly patches

All ELF and raw ISAs above support [direct assembly patches](recompiler/assembly_patches.md)
at verified function entries and interior instruction boundaries. Assembly
patches require straight-line code, an unambiguous owner, a reachable
successor and a private replay trampoline. The checks are stricter than
for C entry hooks. ELF unwind coverage must be known and clear of the
window. ARM EHABI unwind recipes exclude the image. PE supports assembly
helpers called by C hooks only. See the [execution tests](test/assembly_patches.md).

## Image and function boundaries

- x86-64, RISC-V and AArch64 support dynamic ELF executables, PIE and
  shared objects. Extension fixups requiring new loader relocations fail.
- Codezip checks the decoder, including an explicit `--isa`, against the ELF
  machine, word size and byte order before joining function ranges.
  Reference scans skip validated plain `.eh_frame` records. They still scan
  records with personality pointers, exception data or DWARF expressions.
  Unwind coverage independently constrains outlining.
- Both tools reject overlapping ELF `PT_LOAD` virtual ranges, including
  zero fill. Adjacent ranges are valid. When disjoint loads share file
  bytes, both tools preserve every affected segment and warn by default
  with `-Woverlapping-segments`. Recr rejects hooks and ELF header changes
  that would modify those segments.
- Where overlapping function ranges are accepted, both tools preserve all
  affected functions, including during replacement body reuse. They enable
  `-Woverlapping-functions` by default. See [Ghidra range handling](parsers/README.md#function-ranges)
  for split bodies, invalid entries and overlays.
- Codezip can write in place. Its receipt must be separate from the output
  binary even when the latter defaults to `<binary>.codezip`. Verification
  passes remain stubs. See [recr placement and outputs](recompiler/README.md#placement-and-outputs)
  for image growth, raw ranges and patch streams.

## Acceleration and instruction coverage

Recr tries CUDA and falls back to the CPU on supported targets. MIPS and
PowerPC support Vulkan and reject CUDA. Explicit `--vulkan` or `--cuda`
requires a device scan on fresh compaction and an availability check on
cache hits. Neither option works with `--codezipless`. See the
[Vulkan guide](gpu/vulkan/README.md) and [test setup](test/setup.md#additional-checks).

The [manual inventories](test/isa/manual/README.md) give sources, profile
limits and counts of byte-preserving moves, fixups and required refusals.
Each case checks control flow and state against the manual and the IR.

Both x86 modes allow x87 arithmetic to move when no environment save
can expose its instruction address. [Recr checks both inputs](recompiler/README.md)
before moving original instructions into trampolines or shared code.

On both x86 targets MOV with DR4 or DR5 stays fixed because CR4.DE can
cause an invalid-opcode exception. MOV to CR0, CR3 or CR4, WRMSR,
WRMSRNS and VMFUNC stay fixed and exclude the containing function from
outlining. The same applies to WRMSRLIST in long mode. These instructions
can change the mapping or permissions of the next instruction fetch.
VMX operations retain their order. VMREAD writes the destination only on
success. Both modes check reserved EVEX fields and mask combinations,
including opcodes with distinct register and memory destinations.
On generic [x86-64](isa/x86_64/README.md),
a reachable `66H` near transfer whose meaning differs between Intel and AMD
stops rewriting.

On all targets a placement must preserve execution context as well as
instruction length. Successful relocation alone does not establish hook
or outline safety.
See [local specification corrections](other_peoples_bugs.md)
for x86 and RISC-V decoder changes and the [ISA guide](isa/README.md#function-outlining)
for shared outlining behavior.
