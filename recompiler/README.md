# How recr builds an extension

[recr.py](../recr.py) coordinates import discovery, compilation, compaction,
placement and output. See the [offline guide](faq.md) for command examples
and the [support matrix](../SUPPORT.md) for architecture limits.

## Inputs and reports

Recr can read XML or a [saved Ghidra program](faq.md#saved-projects-and-databases)
without launching Ghidra. For `PROGRAM@PROJECT.gpr`, it reads the index and
journal and opens the latest numbered GBF. Recr accepts local saves from
Ghidra 11.0 through 12.2 with a matching executable SHA-256. A standalone
`.gbf` from `--extract-gbf` supplies the same metadata as that save.

| Mode | What it checks |
| --- | --- |
| [`--inspect`](faq.md#inspect-symbols) | Reports symbols, address translations, prototypes and individual entry checks as a table or JSON. Unmatched interior addresses show the containing function, offset and decoded instruction boundary. Skips compilation and placement. |
| [`--template`](faq.md#template-headers) | Preserves import order with or without name or glob filters. Reports unmatched filters together. Any `.re.c` files before the filters can supply missing hook prototypes. |
| [`--requirements`](faq.md#storage-requirements) | Compiles and measures sections and trampolines before placement. |
| [`--plan`](faq.md#build-plans) | Also checks actual placement. |

The last two modes report resolved hooks as JSON without writing build
outputs. With raw manifests, inspection and template generation recognize
optional metadata only when the export or project exists.

## Declarations and compilation

Recr accepts [multiple source files](faq.md#multiple-source-files). It
discovers hooks in each `.re.c` translation unit and checks names, markers
and entry addresses across the entire build. The target compiler driver
assembles [`.re.s` helpers](faq.md#assembly-helpers) directly, skipping C
preprocessing, generated headers and hook discovery. Recr links the C and
assembly objects in command-line order. The linked object's imports determine
which originals need trampolines.

For [direct assembly patches](assembly_patches.md), `assembly_patches.py`
reads bindings before the assembler runs and validates the linked handlers.
`patch_sites.py` checks each site against the original program. The
`patch_*.py` backends check the instruction windows and transfers for each
ISA. Every direct patch retains its owner and gets a replay trampoline.

Builds, plans and requirements reports use target-preprocessed C. Templates
read the source directly. Both paths use [Tree-sitter C](c_source.py)
to find file-scope function declarators, including parenthesized names and
inline return types. Only declarations and definitions of functions register
hooks or select forced mode. Active hook declarations and the definition
must agree on `@` or `@@`. Marked references to declared hooks remain valid.
Other markers pass through unchanged. Templates use tags for named aggregates
and enums.

The [XML reader](ghidra_types.py) and [saved program reader](database_types.py)
share scalar conversion and [struct layout checks](structures.py) for
imports, hooks and templates.
Resolution follows typedef chains, normalizes equivalent scalar spellings
and handles target and Windows types, Zig pointer spellings and opaque
pointees. It preserves qualifiers at each pointer level and both sets of
bounds in arrays of pointers to arrays. Parameter storage checks use the
resolved scalar type and pointer depth. XML uses the entry's formal
signature and prefers exact non-root typedefs over Ghidra scalar names
while retaining compiler and Windows ABI types. A function datatype
can supply a missing import signature.

Checked layouts include C and Zig aggregates, nested structs, arrays and
recursive pointers. Natural layouts allow by-value calls and returns.
Explicit gaps and packed layouts allow pointer and data access. Unsupported
layouts retain forward declarations for pointers. A missing hook prototype
can fall back to the source type with a warning. Unsupported signatures fail.

[Compilation](compiler.py) and linking run separately regardless of the
compiler executable name. [Diagnostics](compiler_diagnostics.py) restore
source markers and map rewritten locations to matching source tokens.
Recr forwards compiler and linker diagnostics and supports `-Werror`.
See the [warning options and defaults](faq.md#warnings).

## Entry checks

After [joining verified alignment gaps](../parsers/README.md#function-ranges),
recr combines saved and scanned references. It follows explicit local thunk
chains to their terminal functions. A final unconditional direct call to a
Ghidra No Return function, including through a saved thunk, can end an extent.
Join errors identify the gap or instruction. Reference errors include known
sources, kinds and owners.

Recr can import a split function at a checked entry starting any range.
A hook requires `@@` and a complete patch within that range. Recr preserves all
fragments, forward gaps and earlier gaps with possible local flow. Templates
check split entries even with source-supplied prototypes and along saved
thunk chains. Templates, plans and builds explain invalid split entries and
list ambiguous addresses.

[Forced hooks](faq.md#understand-forced-hooks) can override fallthrough past
the extent, unresolved local flow and heuristic pointer matches.
`--hook-entry` selects an exact exported entry with `@@`. On x86, forced
hooks can discard scan hits proven to start inside another instruction.

On x86, C hooks and direct assembly patches preserve the complete
mode-matching ENDBR instruction at an entry, including extra prefixes.
The jump must fit after the pad. When a C hook imports the
original, its trampoline starts with a copy of the pad. A second ENDBR
inside the jump window blocks the hook, even with `@@`. A later pad
prevents reuse of the replacement body because its callers may branch
back to earlier instructions.

PE C hooks try a five-byte jump first. When only a shorter window is safe,
recr checks whole instructions for a two-byte jump and reserves a five-byte
relay within signed eight-bit reach. It scans the smaller window again when
reference or replay checks change the choice. Relays use cleared executable
space, a verified alignment gap in the same function or reachable new
executable space. Recr keeps the rest of a short-jump replacement out of
the placement pool.

`binary/pe_dvrt.py` resolves the dynamic relocation table and reserves its
fixup sites. For function overrides, it adds all original and candidate
entry addresses to loader metadata and reserves the REL32 fields.
For v2 Return Flow Guard records, `binary/pe_rf.py` collects
the targets and memory ranges of both forms at their execution addresses.
The entry and relay checks use their union. A reference into the middle
of an instruction in either form invalidates the analysis. See
[PE entry restrictions](faq.md#pe-hooks-that-require-new-sections)
for the supported layouts and the distinction between replacement and replay.

On RISC-V, a debugger recognizes a semihosting call by reading the
words on both sides of EBREAK. The hook must preserve an existing
sequence, even across function boundaries. With compressed instructions,
the end of a new JAL can complete the entry marker before an ordinary
breakpoint. Placement excludes just those [jump destinations](../isa/riscv/README.md#semihosting)
and tries another aligned position. The same checks apply to hooks
that do not call the original. A body containing the marker stays
unavailable for reuse.

An entry instruction that can clear [`misa.C`](../isa/riscv/README.md)
must retain its position modulo four. The trampoline search preserves
that residue, including for a write after a compressed instruction.
Compiled RISC-V sections preserve such writes' section-relative positions
modulo four. A split can require a new fragment after a compressed branch
expands. Bridge destinations must remain word-aligned when an earlier
write can increase IALIGN.

The [RISC-V fetch analysis](../isa/riscv/README.md#decoding-and-relocation)
tracks direct calls, tail jumps and returns between the original functions.
It checks the actual site for an interior assembly patch. When control can
enter a handler or hook, or return from an import, with C disabled, the
connected executable sections must use only four-byte instructions.
Use an uncompressed compiler profile or assembler `.option norvc` for
those sections. Recr aligns their fragments and any affected replay,
including a call's return to a trampoline jump. Direct assembly handlers
cannot write `misa` before their private continuation. The straight-line
handler check excludes those instructions.

For compiled code, relocations connect sections in both directions
because callers and callees can each pass on a change to IALIGN.
Data sections can carry imported addresses, including pointer tables.
They participate in this search without acquiring instruction alignment
requirements. An effective write preserves word positions across linked
code and protects original callees reached through imports from compaction.
A replacement can return with C disabled even when it imports nothing.
Recr protects the original caller containing that continuation as well.
Disconnected sections retain their normal alignment. Assembly authors
must align the entry labels themselves and use legal instructions while
C is disabled.

On ARM and AArch64, inspection and builds check the full width of direct
literal loads, including loads in executable ranges outside the supplied
function list. Reading any byte of an entry window blocks both `@` and
`@@`. A call or ADR to that entry remains valid. An external literal read
also prevents reuse of the replacement body. In mixed ARM/Thumb images
both instruction states can read either kind of entry. Verified state
ranges and ELF mapping symbols distinguish code from inline data.
An assembly patch cannot start in ThumbEE. A site after LEAVEX
can use an ordinary Thumb handler, subject to the usual restrictions.
The exclusive sequence check includes ThumbEE loads and stores with
null-check handler edges.

Trampolines can materialize a wide Thumb ADR with MOVW, MOV.W or
MVN.W. A32 BX PC can use a predicated ALU write beyond B reach.
For AArch64 ADR and ADRP, a single MOVZ, MOVN or ORR is available only
when the original operand has a fixed load address and the target
is position dependent. See the [AArch64 load policy](../isa/aarch64/README.md).

On ARMv7-A an A32 exception return can resume at an exact entry
without making a call. Recr checks each known return target, including
the first byte of the window, for every possible incoming carry and
restored ARM or Thumb alignment. An overlap blocks both `@` and `@@`.
A confirmed exception return from outside the function also prevents
reuse of the replaced body, even when the handler is absent from the export.
See the [ARM](../isa/cortex_m3/README.md) and
[AArch64](../isa/aarch64/README.md) reference rules.

## Placement and outputs

Only imported originals need trampolines. Compaction can reuse a contiguous
replacement body after the landing pad and entry jump except in mixed
ARM/Thumb images. For whole-body replacement, recr ignores targets reached
only by verified local direct or computed jumps. Entry checks retain those
targets. Other confirmed interior references block reuse. Uncertain matches
warn by default.

[Placement](placement.py) checks permissions, alignment and reach. Raw
writes and placement require file-backed ranges. Normal raw builds combine
declared free ranges with reclaimed space and protect overlapping functions.
`--codezipless` uses only declared ranges. When existing space runs out,
recr can [add ELF or PE sections](faq.md#what-space-can-recr-use) for code,
data, trampolines and PE loader tables. Raw images and builds requesting
either patch stream stay fixed-size.

When a handler requires a different replay address, placement removes
previously tried starts before choosing the nearest address and range
endpoints. A span can still contain a usable interior start after both
ends have been tried. The same exclusion applies to new sections.

An x86 entry trampoline cannot replay an original direct or indirect
call at a new address. The callee could observe a different return PC.
An indirect call in an unlinked x86-64 object has no original PC. Recr
checks its encoding at its first assigned address.

When splitting x86-64 ELF code, recr treats a direct `CALL` as unlinked only
if one `R_X86_64_PC32` or `R_X86_64_PLT32` relocation covers the entire
displacement and no other relocation touches the instruction. The final
displacement must be nonzero and fit a signed 32-bit field. A local
`CALL` to the next instruction keeps its section intact. Recr checks
the original target using the addend and the same-section symbol,
including relocations against the section itself.

In both x86 modes an x87 environment save in either input can observe an
instruction address recorded by the other. Recr checks the original binary
and the extension before compaction, trampoline placement or section
splitting. IA-32 uses contiguous extension sections and conservatively
keeps possible save encodings in executable bytes of either input, including
operands that an extension might enter through a relocation.

On x86-64, exported reference targets, manifest entries and resolved extension
relocations can identify alternate entries into the original image. For a
possible save inside an ELF operand, the extension scan
follows alternate entries from control flow, symbols, hooks, relocations
and RIP-relative operands. A reachable save or an unresolved path in that
section keeps operations that record their own x87 PC intact. The COFF
scan conservatively retains possible save encodings in executable sections.
The raw compaction cache key includes whether either input can save the
x87 pointer. Control instructions that leave the pointer unchanged can
still move. See the [x87 movement rules](../isa/x86_64/README.md#ordering-and-relocation-in-both-x86-modes).

For ELF growth, recr places each permission group on fresh virtual pages.
It chooses the start address to match the next usable file offset modulo
the load alignment. The larger program header table gets a separate
read-only mapping using the same rule. This keeps the file compact even
on targets with 64 KiB pages. Recr preserves zero-filled tails on read-only
file pages and accounts for over-aligned sections when placing trampolines.
If a later relocation fails, recr retries placement from the original free
ranges with page-aligned section starts.

Recr checks output paths for writability before building. A later I/O failure
can still leave partial outputs. [Receipts and patch streams](faq.md#receipts-and-patch-streams)
support ELF, PE and raw images. Receipts record freed-range permissions.
`--patchstream` includes CRC32 checks. `--yolopatchstream` writes the
original diff-only format. A build can produce both.
