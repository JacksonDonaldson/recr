# PowerPC

| YAML ISA | Ghidra language | Pointer size | Byte order |
| --- | --- | --- | --- |
| `ppc32` | `PowerPC:BE:32:default` | 4 | Big |
| `ppc64` | `PowerPC:BE:64:default` | 8 | Big |
| `ppc64le` | `PowerPC:LE:64:default` | 8 | Little |

Ghidra can also select `PowerPC:BE:32:e500` or either native-width
`PowerPC:*:64:A2ALT` variant for these ELF files. The same instruction
and ABI limits apply. In particular, SPE-specific opcodes are unsupported.

Use aligned, contiguous code ranges. Exclude inline data, alignment gaps
and PPC64 traceback tables from function extents. Both tools accept raw
images and static, non-PIE executables. PPC64 ELFv1 in either byte order requires
an `.opd` section and ELF flags 0 or 1. Export function instruction
addresses. Descriptor words supply references to their code. Raw images
use PPC32 System V or PPC64 ELFv2. PowerPC scans default to the CPU.

Use `recr --vulkan` for [Vulkan acceleration](../../gpu/vulkan/README.md).
The device scans pointers in target byte order, classifies aligned words
and finds possible branch references. The CPU validates candidates with
the Power ISA patterns and operand checks, tracks address constructions
and verifies outline safety. Large outline batches use the shared Vulkan
matcher. PowerPC does not support `--cuda`.

## Instruction inventory

The [Power ISA v3.1C manual](https://openpower.foundation/specifications/isa/)
covers the user, virtual environment and operating environment instructions
in Books I, II and III. The [decoder table](opcodes.py) covers every entry
in Appendix H, Table H.1. The [manual tests](../../test/isa/manual/README.md#powerpc)
assemble examples for all 1,184 entries, including the 64 prefixed entries.
This edition excludes removed instructions and implementation-specific
extensions such as VLE and SPE.

Both PPC64 byte orders use the full table. PPC32 uses the 32-bit Power ISA
execution mode with 32-bit effective addresses and 64-bit general-purpose
registers. Book III Appendix E restricts TLBIE and TLBIEL to 64-bit mode.
Book I §1.8.3 also defines four unnamed no-op opcodes outside Appendix H.
SC accepts levels
0–2 and SCV accepts all 128 values of LEV (Book I §2.6).
The decoder recognizes privileged and optional instructions independently
of which facilities a particular processor or operating system enables.
It checks opcode masks, reserved fields and operand combinations such as
update bases, quadword register pairs and matrix accumulator overlap.
It does not simulate privilege, facility availability or runtime exceptions.
For example, it can identify the legacy string and multiple-word
instructions in little-endian code even when executing them would trap.

Instructions start on four-byte boundaries. An opcode-1 prefix and its
suffix form one eight-byte instruction within one 64-byte block. Each word
uses target byte order. Range scans also examine the suffix as a possible
independent entry. Truncated, unknown or invalid encodings in declared
functions stop rewriting.

VSX, vector, floating-point and accumulator operands use overlapping
register state. Some system, cache and floating-point effects are
conservative. Traps and system calls include machine state. SC and program
interrupts save the return context in SRR0 and SRR1. SCV uses LR and CTR.
The [Appendix H tests](../../test/isa/test_powerpc_manual_31.py) derive
dependencies, control flow and placement from the manual's
[assembly fields](../../test/isa/manual/power_fields.txt) and
[operation rules](../../test/isa/powerpc_manual.py). They check relocation
for every indexed variant, including all 64 prefixed entries.
The classic and Appendix H inventories run on PPC32 System V and
PPC64 ELFv1 and ELFv2 in both byte orders. For ELFv1, GNU as sets
`.abiversion 1`. Tests check the machine, word size, byte order and ABI
flags of both Zig and GNU objects before using their instruction bytes.

## References and relocation

Pointer scans read native and 32-bit values at every byte in target order.
Control-flow scans inspect aligned words. The address scan tracks LI/LIS,
ADDI/ADDIS, ORI/ORIS, MR, displacement loads and stores, link-address
materialization with MFLR, and PPC64 SLDI by 32 and standard ELFv2 TOC
setup. It also follows ADDPCIS, PADDI and prefixed displacement loads
and stores. These use the next instruction address for ADDPCIS and the
prefix address for PC-relative prefixed forms. For PPC64
`addis r2,r12,imm`, it considers both the tracked values
of r12 and the instruction address supplied in r12 on entry to an ELFv2
function.

At each forward direct branch target the scan merges general register and
link register values from the incoming branches and fallthrough before
processing the target instruction. For example, a branch that skips a
second LIS leaves both possible bases for a following ADDI and LWZ or
indirect jump. Unconditional jumps and returns end the fallthrough path.
The scan follows incoming return addresses through MFLR for later address
calculations and memory accesses. Saving the return address in a callee
does not by itself create a separate entry into the caller.
A separate linear scan keeps conservative references for unresolved control
flow. It can restore earlier values after scalar displacement loads at a
branch target or control transfer. Neither scan carries values across
unmapped gaps. The scan does not revisit backward branch targets.

The scan checks indexed accesses from tracked base and index values and
follows base updates. It uses the maximum span for string and variable-length
vector transfers with unknown counts. COPY and PASTE. access 128 bytes at a 128-byte-aligned
address. With an unknown cache block size, DCBZ protects the aligned 4 KiB
page containing the tracked address. Book II §1.1 limits cache blocks to the
minimum page size. For PADDI, PNOP and update-form
suffixes it retains both the prefixed and standalone results. The scan
stops with an error if a branch or prefix merge produces more than 4,096
candidates or an indexed access exceeds 4,096 combinations.
Repeatedly feeding r2 back into r12 can grow the set
by one address per ADDIS without a prefix merge. Long chains of these
can take quadratic time. A scan can complete a split prefix and read one
adjacent consumer across a mapping boundary.
The scan does not evaluate arbitrary data flow, jump tables, or values
loaded from memory.

Relative B reaches offsets from −33,554,432 to +33,554,428 bytes. Relative
BC reaches −32,768 to +32,764. Both use the instruction address and require
four-byte alignment. Absolute branches keep their sign-extended destination.
Original relative branches can preserve targets across native address
wraparound. Synthesized jumps and calls use linear placement bounds.
Ordinary link instructions stay at their original PC because code may use
the link value as data. Traps, barriers and reservation operations also
require their original context.

ADDPCIS adds a signed 16-bit value shifted left by 16 to the address of
the next word. A destination must have the same low 16 bits as the source.
PC-relative PADDI and prefixed loads and stores use the address of the
prefix. Their signed 34-bit byte displacement spans the low 18 bits of
the prefix and the low 16 bits of the suffix. Relocation preserves the
full 64-bit register result of PADDI and ADDPCIS in either mode. Prefixed
loads and stores preserve the mode's effective address. Relocation rejects
unrepresentable displacements and keeps both words in a single 64-byte block. The second word can also
be entered separately. Compaction and hooks protect these alternate
entries and check the span of displacement loads and stores through
known bases. Branches through LR, CTR or TAR ignore the low two bits.
Moves that depend on a sequential address beyond the address space fail.

Other operations that require their original context include exception
returns, wait and stop, copy/paste sequences, branch history,
changes to instruction visibility, translation or execution mode, and
synchronization. WAIT with WC=2 and PL=1–3 is a movable no-op (Book II
p. 1029). Trap comparisons whose operands preclude every selected condition
are also no-ops. Historical a/t/z prediction bits retain their semantics under Book I p. 39.
Reserved BH values are rejected under Figure 2.7.

### Special-purpose registers

The [selector inventory](../../test/isa/manual/power_spr.txt) follows
Book III Table 5.1. It gives separate placement rules for reads and writes.
Each move assumes the same privilege, facilities and register state.
For example, `mfspr 4,26` (`7c9a02a6`) reads the saved SRR0 value and
retains its bytes at a new PC. An exception return through SRR0 stays
fixed. Transfers of ordinary saved state, scratch registers and data
stream controls can move in either direction. Reads of translation and
priority controls can move even where changing them would affect execution.
Register transfers with special state stay out of shared arithmetic bodies.

CFAR, the instruction counter, performance samples and event counters can
observe an added branch or instruction. These accesses and writes that
alter execution, translation, interrupt delivery, timekeeping, monitoring
or priority stay fixed (Book III §§8.8, 10.2, 11.4 and Tables 13.1–2).
Undefined directions, unassigned selectors and implementation-specific
accesses also stay fixed. SPRs 808–811 are unconditional no-ops. MTSPR 158
checks MSR.PR and can interrupt in problem state (Book III pp. 1105–7).
It can move in an unchanged privilege context. Its MSR dependency rules
out reordering and call outlining.

The [selector test](../../test/isa/test_powerpc_manual_31.py) checks
all 1,024 selectors for MFSPR, MTSPR and the phased-out MFTB encoding.
MFTB behaves as MFSPR (Book II p. 1032). GNU as accepts the old mnemonic
only for TBR 268 and 269. The test checks the other encodings against
independently assembled MFSPR words with the one differing XO bit.
Vulkan tests check both range decoders on the same inputs. The
[hook tests](../../test/test_recr_powerpc.py) execute the user SPRG3 view
on PPC64 under QEMU and check privileged SRR0 trampolines by inspecting
the relocated instruction and its return branch.

All eight condition fields alias `cr`. A record form, comparison or
partial field mask preserves the other fields, so it reads and writes
`cr`. MTCRF with FXM=255 replaces the entire register. FXM=0 leaves
it untouched. MTOCRF requires exactly one selected field (Book I p. 129).

PPR and PPR32 share the 64-bit `ppr` state. A non-recording
`or Rx,Rx,Rx` may change priority even when the register has no assigned
priority level. The exception is `or 26,26,26` (MISO), which refers to
preceding stores. An MTSPR to either view, a high or very high priority
request, or an unassigned self-OR may retain the old priority. A denied
medium-high request selects medium (Book III §§5.3.5, 5.4.3).
These instructions cannot move across other operations
or enter shared bodies. EXSER (`ori 31,31,0`) and the PMU probes
`and 0,0,0` and `and 1,1,1` retain their addresses. See Book II §§3.1–2,
4.3.3 and Book III §§5.4.3, 9.2.1, 11.3.

## Outlining

The BL and BLR form shares straight-line integer operations independent
of r1, r2, r13, memory and special registers. Every continuation must
overwrite LR before reading it.
For example, a non-leaf function can save LR on the stack, make a direct
or indirect call, run shared arithmetic, then reload the saved value
and restore LR with MTLR. The stack frame and original call stay intact.

An outline call before an existing link branch, SYNC, ISYNC, EIEIO,
ADDPCIS or a prefixed instruction returns to a B over the reclaimed
bytes. This preserves the original
instruction PCs and ordering. A branch through LR still reads the old
link before replacing it. Direct calls into the function interior, traps
and reservation instructions exclude the function. Address recovery
follows link values through MFLR until another link branch or MTLR
replaces LR.

In single-block functions ending in BLR, a non-linking B can share
identical endings with displacement-based LWZ/STW or PPC64 LD/STD
accesses through r1. The shared ending may include the r0 reload,
positive stack adjustment and MTLR r0. Every access retains its original
offset, order and register state, including LR on a fault.

Codezip accepts an ELFv2 local entry at +8 when the two global entry
words are `addis r2,r12,...` and `addi r2,r2,...`. Both instructions
stay in place. Local callers keep their own r2. Other local offsets,
unrecognized prologues, additional interior references and runtime
unwind coverage prevent outlining.

## Extensions

Each section must fit in one range. Hook jumps and trampoline returns use
B. A trampoline copies a whole instruction, including both words at a
prefixed entry. The hook fills the second word with a NOP and resumes
after the suffix. Placement uses the displacement range and required
address residue of the stolen instruction. It may be a direct branch
or BLR. Recr rejects calls,
indirect jumps and context-dependent instructions in the entry window.
For the standard ELFv2 `addis r2,r12,...` and `addi r2,r2,...` prologue,
the hook is installed at the local entry after both words. The original
TOC setup remains intact for global callers. If Ghidra exports the
eight-byte global entry and the immediately following `.name` body
separately, recr uses the declaration from `name` and patches `.name`.

Supported fixups are ADDR16, ADDR32, REL14, REL24 and REL32, plus
ADDR16_LO/HI/HA on PPC32 and ADDR64/REL64 on PPC64. PPC64 extension
code must work with the existing TOC. On ELFv2, recr recognizes paired
REL16_HA/LO fixups for the standard eight-byte global entry and preserves
the image's r2. Other ELFv2 TOC fixups and direct calls to imports requiring
global entry setup are rejected.

### ELFv1 extensions

Use a PPC64 GCC with ELFv1 support, for example `--cc powerpc64-linux-gnu-gcc`.
Recr selects `-mbig-endian` or `-mlittle-endian` from the executable,
passes `-mabi=elfv1 -mtraceback=no` and defaults to `-O2` to avoid
out-of-line register restore helpers. For each hook and function import, the input
must contain one [ELFv1 descriptor](https://refspecs.linuxfoundation.org/ELF/ppc64/PPC-elf64abi.pdf#page=24)
for the exported code address. Recr requires aligned 24-byte records
with a single shared TOC base and zero environment words. Overlapping
descriptors, multiple TOCs and static chains are unsupported. Data imports
must point into allocated non-executable sections because GCC can emit
the same relocation for a data pointer and a function pointer.

Recr patches the first instruction and leaves the input descriptors intact.
A second descriptor pointing inside the displaced instructions or the body
of a full replacement prevents reclaiming those bytes, even if the export
omits that entry.

Direct branches target code. A pointer to an unhooked import uses its existing
descriptor. Taking the address of an original creates a descriptor for its
trampoline. The extension's own `.opd` entries use ADDR64 for code and TOC
for the existing r2 value. TOC16_HA, TOC16_LO and TOC16_LO_DS resolve
relative to that same base. The extension's TOC slots and data must be
reachable with those instructions.

## End-to-end checks

Run `make -C test e2e-powerpc-pcre2` for [PCRE2 on all five ELF targets](../../test/e2e/README.md#powerpc-pcre2).
Run `make -C test e2e-recr-powerpc-pcre2` to hook both matchers and verify
patch replay on those targets. To check little-endian ELFv1 separately,
use `make -C test e2e-ppc64le-elfv1` for PCRE2 and
`make -C test e2e-outline-audit ARCH=ppc64le_elfv1` for the
[generated outlining audit](../../test/e2e/outline_audit.md).
Use `make -C test e2e-powerpc` for the graph workload and
`make -C test e2e-recr-powerpc` to include a Ghidra hook. Compiler and emulator
overrides are listed in the [test guide](../../test/e2e/README.md).
