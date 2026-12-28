# Classic PowerPC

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
images and static, non-PIE executables. Codezip also accepts big-endian
ELFv1 executables with an `.opd` section. Export the instruction addresses
of those functions. The descriptor words supply references to their code.
Recr requires PPC32 System V or PPC64 ELFv2. PowerPC scans default to the CPU.

Use `recr --vulkan` for [Vulkan acceleration](../../gpu/vulkan/README.md).
The device scans pointers in target byte order, classifies aligned words
and finds possible branch references. The CPU validates candidates with
Capstone and the PowerPC operand checks, tracks address constructions
and verifies outline safety. Large outline batches use the shared Vulkan
matcher. PowerPC does not support `--cuda`.

## Instruction inventory

The [assembler corpus](../../test/isa/test_powerpc.py) lists the mnemonics,
operand variants and expected state effects. The decoder checks four-byte
Capstone decodes against the supported forms and the target word size.

- Integer constants, add/subtract with carry and overflow variants, multiply,
  divide, negate, logical operations, comparisons, count and sign extension,
  immediate and register shifts, rotate/mask and insert, and integer select.
- D-form and indexed byte, halfword, word and floating-point transfers,
  update and byte-reverse variants, LMW/STMW, and on PPC64, DS-form and
  indexed doubleword and sign-extending word transfers.
- Scalar floating-point arithmetic, fused operations, comparisons, moves and
  conversions. PPC64 also accepts indexed LXVW4X, LXVD2X, STXVW4X, STXVD2X
  and XXLAND, XXLANDC, XXLOR, XXLXOR and XXLNOR.
- CR logic and transfers, LR, CTR and XER moves, direct B and BC including
  absolute and link variants, BCLR, BCCTR, traps and SC. LWARX and PPC64
  LDARX accept both hint values. Reservation pairs and SYNC, ISYNC and
  EIEIO are barriers.

Other forms, including VLE, prefixed instructions and processor-specific
system registers, are outside this subset. A failed decode in a declared
function stops rewriting.

## References and relocation

Pointer scans read native and 32-bit values at every byte in target order.
Control-flow scans inspect aligned words. The address scan tracks LI/LIS,
ADDI/ADDIS, ORI/ORIS, MR, displacement loads and stores, link-address
materialization with MFLR, and PPC64 SLDI by 32 and standard ELFv2 TOC
setup. For PPC64 `addis r2,r12,imm`, it considers both the tracked values
of r12 and the instruction address supplied in r12 on entry to an ELFv2
function. It follows all results of the latest constant construction in
each register across intervening instructions within a scanned range.
Repeatedly feeding r2 back into r12 can grow the set by one address per
ADDIS. The scan keeps every candidate, so long chains can take quadratic
time. A final ADDI, ORI or ORIS may be in the next adjacent mapping.
The scan does not evaluate arbitrary data flow, jump tables, or values
loaded from memory.

Relative B reaches offsets from −33,554,432 to +33,554,428 bytes. Relative
BC reaches −32,768 to +32,764. Both use the instruction address and require
four-byte alignment. Absolute branches keep their sign-extended destination.
Ordinary link instructions stay at their original PC because code may use
the link value as data. Traps, barriers and reservation operations also
require their original context.

## Outlining

The BL and BLR form shares straight-line integer operations independent
of r1, r2, r13, memory and special registers. Every continuation must
overwrite LR before reading it.
For example, a non-leaf function can save LR on the stack, make a direct
or indirect call, run shared arithmetic, then reload the saved value
and restore LR with MTLR. The stack frame and original call stay intact.

An outline call before an existing link branch, SYNC, ISYNC or EIEIO
returns to a B over the reclaimed bytes. This preserves the original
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
B. The stolen word may be a direct branch or BLR. Recr rejects calls,
indirect jumps and context-dependent instructions in the entry window.
For the standard ELFv2 `addis r2,r12,...` and `addi r2,r2,...` prologue,
the hook is installed at the local entry after both words. The original
TOC setup remains intact for global callers. If Ghidra exports the
eight-byte global entry and the immediately following `.name` body
separately, recr uses the declaration from `name` and patches `.name`.

Supported fixups are ADDR16, ADDR32, REL14, REL24 and REL32, plus
ADDR16_LO/HI/HA on PPC32 and ADDR64/REL64 on PPC64. PPC64 extension
code must be independent of a new TOC. Recr recognizes the paired
REL16_HA/LO fixups for the standard eight-byte global entry and preserves
the image's r2. Other TOC fixups and direct calls to imports requiring
global entry setup are rejected.

Run `make -C test e2e-powerpc` for the QEMU workload and
`make -C test e2e-recr-powerpc` to include a Ghidra hook. Compiler and emulator
overrides are listed in the [test guide](../../test/e2e/README.md).
