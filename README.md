# codezip

Modify an already-compiled binary to maximize unused space without changing
its semantics or its overall layout. Function entry points and extents stay
fixed. Instructions may move within a function. Codezip never appends data.

## Status

The input parsers, ELF and PE backends, function uplifter,
cross-reference recovery, unreferenced-function free-space detection, and CLI
wiring through writing the modified binary are implemented. The pipeline fills
every freed range with `0xff`, writes the result to the output path, and can
write a YAML receipt of freed and rewritten ranges. The outliner finds
profitable basic-block matches, extracts them into free space, replaces source
sites with calls or branches to shared endings, and regenerates the affected
functions. Verification is still a stub, so the written binary is
unverified. See the [support matrix](SUPPORT.md) for supported targets,
format restrictions and links to the ISA guides.

## Planned pipeline

1. **Parse** a reverse-engineering tool export (YAML or Ghidra XML) into
   function records.
2. **Uplift** each function into instructions, basic blocks, cross-references,
   and a control-flow graph.
3. **Optimize**:
   - remove unreferenced functions and fill their bytes with `0xff`;
   - outline repeated instruction regions aggressively.

The CLI runs both optimizations before writing the modified binary.

## Layout

| Path | Purpose |
| --- | --- |
| `codezip.py` | CLI orchestrator driving parse → uplift → optimize → write |
| `recr.py`, [`recompiler/`](recompiler/README.md) | Compile and place C extensions and function hooks |
| `cache.py` | On-disk cache for CUDA builds and parsed SLEIGH tables |
| `gpu/` | Optional CUDA and Vulkan range scans and outline matching |
| `input_parser.py` | Parser selection and entry point |
| [`parsers/`](parsers/README.md) | Parser conventions, Ghidra ranges and saved programs |
| `parsers/yaml.py` | YAML function export parser |
| `parsers/ghidra_xml.py` | Ghidra XML function export parser |
| `parsers/base.py` | Shared `ParseResult` type |
| `ir.py` | IR data model: `Address`, `StateSpace`, `Instruction`, `BasicBlock`, `Function`, `Reference`, `FreeSpace` |
| `ir.md` | Normative IR and ISA contract |
| `uplifter.py` | Function → IR conversion and cross-reference recovery |
| `isa/isa.py` | ISA superclass and encoding contract |
| [`isa/README.md`](isa/README.md) | ISA implementation guide |
| `isa/sleigher/` | Direct parser/interpreter for compiled SLEIGH `.sla` files |
| `isa/x86_32.py`, `isa/x86_64/`, `isa/riscv/` | x86-32, x86-64, RV32, and RV64 backends with pinned SLEIGH specs |
| `isa/cortex_m3/` | Thumb-2 backends for Cortex-M and ARMv7-A |
| `isa/armv7a.py` | ARMv7-A ARM-state backend |
| `isa/mips/` | Classic MIPS32 and MIPS64 backends |
| `isa/powerpc/` | Classic PPC32 and PPC64 backends |
| `isa/aarch64/` | Little-endian AArch64 backend |
| `optimizers/function_remover.py` | Unreferenced-function removal |
| `optimizers/outliner.py` | Repeated-region outlining |
| `binary/binary.py` | Binary file interface and format routing |
| `binary/elf.py` | ELF backend |
| `binary/pe.py` | AMD64 PE32+ and i386 PE32 backend |
| `binary/raw.py` | Explicit virtual-to-file mappings for raw images |
| `test/` | Grouped pytest suites, sample C input, NASM fixtures, and Ghidra exports |
| [`test/e2e/`](test/e2e/README.md#targets-by-architecture) | End-to-end targets for codezip and recr |

## Input formats

YAML exports use `.yaml` or `.yml`. Use integer scalars for addresses, offsets,
and lengths. Use `-1` when the file offset is unknown. Extra top-level fields
are ignored.

```yaml
isa: x86_64
functions:
  main:
    start_address: 0x401020
    file_offset: 0x1020
    length: 0x40
```

Ghidra XML: see `test/fixtures/sample_ghidra.xml`. Ghidra exports virtual
addresses; the active `Binary` implementation maps them to file offsets.

## Usage

Install from the repository with Python 3.10 or newer.

```sh
python -m pip install .
codezip ./a.out ./functions.xml -o ./a.out.codezip
```

The wheel includes Bash, Zsh and Fish completions for both `codezip` and
`recr`. See [shell completion](test/setup.md#shell-completion) for shell
discovery and editable installs (`python -m pip install -e .`).

Add `-v` or `--verbose` to log pipeline progress and pretty-print every
uplifted function. The command writes the modified binary to `-o` (default:
`<binary>.codezip`). Verification is not implemented yet.

The temporary `--report-outline-matches` option prints every profitable
basic-block match or explains why Codezip skipped outlining. It exits with
status 1 without writing an output binary or receipt.

Pass `--receipt PATH` to also write a YAML receipt of the freed ranges and the
live code ranges rewritten by outlining. Freed ranges record their runtime
permissions, including ELF RELRO restrictions.

```yaml
freed:
  - address: 0x4010a0
    length: 0x5
    permissions: rx
modified:
  - address: 0x401156
    length: 0x9
```

## Recompilation with recr

**Prefer a pinned `.gbf` snapshot for reproducible builds.** Track it
alongside your hook source so each revision identifies the exact analysis
it used. During active analysis, use `PROGRAM@PROJECT.gpr` to follow the
latest save. Both inputs provide the same cross-references, thunk links
and recorded parameter locations for a given save.

**Agents doing reverse engineering in Ghidra should look for and use a
trusted local Ghidra MCP server first.** If none is configured, we
recommend setting up [bethington/ghidra-mcp](https://github.com/bethington/ghidra-mcp).
See [MCP for agents](recompiler/faq.md#mcp-for-agents) or run
`recr --docs mcp` for setup and how to save the results for recr.

### Offline documentation

Run `recr --docs` for a numbered overview of the [offline guide](recompiler/faq.md).
Select one or more pages by number or approximate name. Pages appear in
the order requested. Quote multiword names when combining pages. If two
names form a recognized phrase, use numbers to request them separately.
For example, `raw arm` selects the ARM workflow and `8 20` shows both the
raw firmware and ARM workflow pages.

```sh
recr --docs 1
recr --docs project
recr --docs 3 6 9 21
recr --docs headless "Inspect symbols" assembly
recr --docs all
```

### Pin a Ghidra database for reproducible builds

Save the program in Ghidra, then extract the database once. Keep the
snapshot in version control or archive it and record its SHA-256 with
the build. Extract again only when you want to adopt a new save.

```sh
recr --extract-gbf bin/program@analysis.gpr program.gbf
recr --inspect ./program program.gbf min_int 'global_*'
recr --template ./program program.gbf min_int 'global_*' -o api.h
recr --requirements ./program program.gbf hooks.re.c
recr --plan ./program program.gbf hooks.re.c
recr ./program program.gbf hooks.re.c -o ./patched
```

To build [multiple source files](recompiler/faq.md#multiple-source-files),
list C and assembly files together, as in
`recr program program.gbf hooks.re.c helper.re.s -o patched`.
Recr builds each file separately and links them into one extension.
On ELF and raw images, a `.re.s` file can also install a
[direct assembly patch](recompiler/assembly_patches.md) at a symbol or
instruction address without a C hook.

Use `--inspect` before writing C to check names, addresses, prototypes
and individual hook entries. It includes untyped symbols and explains
rejections. Add `--json` for structured results. See `recr --docs inspect`.

The optional header contains reusable C declarations. Omit the filters for
all usable imports. To supply missing Ghidra prototypes from marked hooks,
run `recr --template ./program program.gbf hooks.re.c -o api.h`.
See `recr --docs template` for filters and how to commit prototypes in bulk.
`--requirements` measures extension storage before placement. `--plan`
checks actual placement. Both report resolved hooks as JSON without
writing build outputs. For raw ARM images, see `recr --docs raw-arm`.
Recr reads the snapshot without the project, Ghidra or Java.

### Follow the latest save during analysis

Replace the snapshot with a program name or its project path followed
by `@` and the local project location. Each run reads the latest save.

```sh
recr ./program bin/program@analysis.gpr hooks.re.c -o ./patched
```

The reader supports local databases from Ghidra 11.0 through 12.2.
For both inputs, recr checks the original binary against Ghidra's
recorded SHA-256. See `recr --docs project` for details.

### Build from XML

Use XML when a saved database is unavailable or unsupported.
Export the matching binary from Ghidra using
**File → Export Program → XML**.
See `recr --docs ghidra` for instructions on reviewing function signatures.

```sh
recr ./program functions.xml hooks.re.c -o ./patched
```

Reuse the XML when only the hook source changes.

### Writing hooks

`recr` compiles a C extension for an x86-32, x86-64, RV32, RV64, Cortex-M, ARMv7-A, AArch64, MIPS, or PowerPC ELF using a
saved Ghidra program or typed XML export. On x86-64, RISC-V, and AArch64, both `codezip` and `recr` accept
statically and dynamically linked executables, including PIE, and shared objects.
They translate Ghidra's PIE image base to ELF link-time addresses, which are
also the addresses printed in receipts and written to patch streams.
Use named imports in C. Casting a link-time address to a pointer can
crash a rebased program even when the build succeeds. See `recr --docs pie`.

Prefix a function definition with `@` to hook the
original function. After preprocessing, all declarations and the definition
of a given hook must agree on `@` or `@@`.
Use the final component of a qualified Ghidra name, such as
`@AppVprintf` for `main_app::AppVprintf`. A hook name usually identifies one
function. For saved Ghidra programs, recr follows explicit local thunk chains
and hooks the underlying function. With XML, when exactly two entries match
and the shorter is under 8 bytes, recr selects the longer entry. Use
`-Wignoring-thunk-function` to report the presumed thunk. Calling the hook name
normally from the extension invokes the selected original through a trampoline.
If the compiled extension never references the original, recr skips the
trampoline. With compaction enabled, recr automatically checks whether it
can reuse the body after the entry jump while keeping any landing pad.
Keep the full function extent. Mixed ARM/Thumb builds preserve replacement
bodies and can use other compacted space or declared raw ranges.
Confirmed references into space being reclaimed stop the build. Uncertain
matches produce a `-Wreplacement-reference` warning and recr reuses the
whole body after the jump. Use `-v` to see every match or
`-Werror=replacement-reference` to stop on uncertain matches too.
See [space and trampolines](recompiler/faq.md#space-and-trampolines).
C definitions in the extension take precedence over other imported names.

Use `@@AppVprintf` to override fallthrough past the declared function extent,
unresolved local control flow, or a possible pointer found by scanning the
image. Verify that the overwritten entry bytes are safe to replace first.
The patched program can misbehave if a jump or pointer needs those bytes.
Recr and codezip automatically rejoin Ghidra ranges separated only by
verified alignment NOPs. If a function still has multiple ranges, use
`@@` and leave enough room for the entry patch entirely within the first
range. Recr preserves the other ranges and intervening bytes during compaction.
When several records share a hook name, use `@@` with
`--hook-entry NAME=ADDRESS` to select the exact exported entry. Use the
link-time address for ELF PIE and the preferred virtual address for PE.
Calls to that name from the extension use the selected original's trampoline.
For `@@` on x86, recr can discard a scanner match that starts inside a
verified instruction and has no evidence of an alternate entry there.

On x86-64 ELF, `@@` can hook calls through a verified import PLT entry.
If Ghidra names only the external symbol, recr needs its saved prototype
to associate it with the unnamed stub. Calling the import from its hook
uses the original GOT slot through a trampoline, preserving lazy and eager
binding. Calls that bypass the executable's PLT bypass the hook.

```sh
recr ./a.out a.out.gbf ./hooks.re.c -o ./a.out.recr -- -Iinclude -Llib -lexample
```

On success, the final line on stderr is a JSON object keyed by permissions.
`freed` counts bytes available before placement and `used` counts all bytes
placed. When recr adds a section, `added` gives its size including internal
alignment padding.

```json
{"rw":{"freed":64,"used":4},"rx":{"freed":1024,"used":180}}
```

Use `recr --cold-cache` for a fresh build with saved compaction, SLEIGH, and
CUDA caches bypassed. Any rebuilt CUDA library stays in a temporary directory.

Use `recr --vulkan` or `recr --cuda` to require a particular compute backend.
With neither option, recr tries CUDA and falls back to the CPU. Vulkan uses
the system Vulkan 1.1 loader and a compatible compute driver. Its
[precompiled shaders](gpu/vulkan/README.md) work offline without a shader
compiler or extra Python packages.

Fresh compaction must complete a scan on the requested backend. A failed
device operation stops the build. Small batches and unsupported instruction
forms still run on the CPU. Reusing saved raw-image compaction checks
availability and skips compaction. Add `--cold-cache` to require a fresh scan.

Codezip and recr reject ELF files whose `PT_LOAD` segments overlap in
virtual memory, including zero-filled bytes. Adjacent segments are valid.

Use `-p FILE` or `--patchstream FILE` to also save a binary patch stream for an
ELF, PE, or raw image. The stream contains the extension and the rewrites it
needs to use reclaimed space. Use `--yolopatchstream FILE` to write only the diff
section in the original format. Supply both options with separate paths to
save both formats in one run. The output binary is byte-for-byte identical to
the original with either stream applied. If you also request a receipt,
`modified` lists the stream's changed ranges and `freed` is empty.

With `--patchstream`, a checksum section precedes the diff section. Each
checksum record contains a virtual address, a byte count, and a four-byte
little-endian CRC32 of the original bytes at that address. Each diff record
contains the same virtual address and byte count followed by the replacement
bytes. Before applying the diffs, verify that both sections cover the same
ranges and that every CRC32 matches the input image.
Addresses and counts are unsigned little-endian words, 4 bytes on 32-bit
targets and 8 bytes on 64-bit targets, including big-endian PowerPC images. Records cover contiguous
changed bytes within a file-backed mapping. An all-`0xff` address word terminates
each section.

Codezip and recr report diagnostics in GCC style. Both warn by default
about overlapping functions, ELF load segments that share file bytes,
Ghidra entries that do not start a body range and confirmed external
calls or branches into function interiors (`-Winterior-control-flow`).
Silencing the warning leaves the whole function protected from removal
and outlining. See the
[warning defaults](recompiler/faq.md#warnings) or run `recr --docs warnings`.
Use `-WNAME` to enable a warning, `-Wno-NAME` to disable it, and
`-Wall` to enable the warning group. Individual settings override the group.
`-Werror` makes enabled warnings fatal. See each command's `--help` for the
warning names and promotion options.

Recr displays compiler and linker diagnostics with their original source
locations and warning names when available. Recr also passes the group flags
such as `-Wall` and `-Werror` to the compiler. A recr-level `-Werror` also
makes linker warnings fatal. Pass compiler-only flags, object files, and
static libraries after `--`. Calls can use
shared-library functions through their existing PLT entries. Recr resolves
Ghidra typedef chains and generates C definitions for named structs from
XML, GBF snapshots and saved projects. To see the types used by a function,
generate a header with `recr --template ./program program.gbf get_health -o api.h`.
Recr supplies the same definitions automatically in a hook. For example,
if Ghidra records a `Player` with an integer field named `health`, you can write

```c
int @get_health(const struct Player *player) {
    return player->health;
}
```

Recr checks member widths, offsets, total size and alignment. Naturally
laid out structs can be passed and returned by value. Packed structs and
structs needing explicit padding arrays support field access through
pointers or imported data. Incomplete or unsupported structs stay opaque
behind pointers. See `recr --docs structs` for details.

Callback pointers use an incomplete C `struct` tag
named after the exported function datatype. Cast them to the callback's
C type before calling them. Ghidra `string` data is declared as C `char[]`.
On position-independent ELF inputs, extension references must remain valid at any
load address. Recr rejects fixups that would require new ELF loader relocations,
such as static pointer initializers that store addresses of functions or data
in the image.

Each hook must match the original function's ABI. Recr uses the selected
Ghidra entry's prototype to check the hook and declare the original for
calls from the extension. If Ghidra has no committed prototype or the XML
omits it, recr warns and trusts the hook's C prototype for both functions.
Verify the return type, parameters and calling convention against the binary.
Use `-Werror=missing-prototype` to require a Ghidra prototype. Unsupported
signatures still fail. To save a prototype, select **Commit Params/Return**
in Ghidra's Decompiler, save the program and refresh the snapshot or XML.

Never write or modify Ghidra XML by hand or synthesize it with a script.
Make corrections in Ghidra and re-export. Supply a C
declaration for other imports with missing or unsupported type metadata.
Recr treats Ghidra's 1-, 2-, 4-, and 8-byte undefined types as the
corresponding fixed-width unsigned C integers. It warns when a selected hook
or a referenced import uses this assumption. Verify the original ABI.
Use `-Werror=undefined-type` to reject these assumptions or
`-Wno-undefined-type` to silence the warning.

Recr translates Zig pointer spellings into C declarators, preserving pointer
depth and pointee `const`. Use `_Float16` for half precision with a compiler
that supports it on the target. GCC on x86-32 requires `-msse2`. Quad precision
uses `__float128` on x86 ELF and `long double` on AArch64 and RISC-V.

On x86-32 and RV32, pointers to 128-bit integers use the opaque tags
`struct recr_int128` and `struct recr_uint128`. For recognized aggregate
layouts, the generated header provides `struct recr_f80_abi`,
`struct recr_complex_f16`, `struct recr_complex_f32`,
`struct recr_complex_f64`, `struct recr_complex_f128`,
`struct recr_div_t`, `struct recr_imaxdiv_t`, and `struct recr_fmal_dd`
as needed by the exported signatures.
MinGW formatting prototypes can also use `union recr_pformat_intarg`
and `union recr_pformat_fpreg` for the known by-value union layouts.

For RISC-V `__thiscall` functions, Ghidra must export `this` in `a0` as a
pointer to a named structure. Declare that pointer as the first C parameter
in the hook. A variadic hook can read arguments with `<stdarg.h>`. When it
calls the original, supply the variadic arguments explicitly. Pass a
`va_list` to a function declared to receive one.

Recr tries reclaimed space first, including splitting code on supported targets.
If more space is needed, recr grows ELF and PE outputs with sections such as
`.text2` (rx), `.rodata2` (r) and `.data2` (rw). Each added permission group
triggers one `-Wnew-section` warning. Use `-Werror=new-section` to require a
fixed-size output. Jump and relocation limits still apply. Raw images and
builds requesting either patch stream always require existing space.

RISC-V builds default to `riscv64-linux-gnu-gcc`. Use `--cc` to select a
different cross-compiler. Hook and fragment jumps must reach their targets
with a single `JAL` so they leave registers intact. The RV64 sample and both
RISC-V hook tests run under QEMU in `test/test_recr_riscv.py`.

### Windows PE images

Both tools accept unsigned AMD64 PE32+ executables and DLLs with fixed or
relocatable image bases. Addresses in receipts and patch streams use the PE
preferred image base, even when Ghidra analyzed the binary at a different base.

```sh
codezip app.exe functions.xml -o app.compacted.exe --receipt app.yaml
recr app.exe app.gbf hooks.re.c -o app.recr.exe -r app.recr.yaml
make -C test e2e-recr-pe
```

Recr uses `x86_64-w64-mingw32-gcc` by default and accepts matching COFF objects
and static archives after `--`. Typed Windows API functions already in the
image's import address table can be called from the extension. Recr installs
Windows unwind records for placed code and trampolines and adds 64-bit base
relocations for linked absolute pointers in relocatable images.
Leaf import thunks can be hooked when their entry jumps through an existing
import address table slot.

PE compaction reclaims unreferenced code outside existing Windows unwind and
loader ranges. PE outlining is disabled. Recr needs contiguous space
for each COFF section and for any rebuilt loader table. Mutable extension data
requires writable space. Both tools reject embedded signatures and CLR images.

Recr can also install C hooks in supported i386 PE32, native-subsystem
and AMD64 images with exception continuation or retpoline metadata.
Extension code, data and trampolines go in new sections. See the
[Windows PE guide](recompiler/faq.md#windows-pe) for entry restrictions.

For classic AMD64 CFG images, codezip preserves existing guard targets and metadata.
Recr compiles the extension with Windows-targeted Clang
(`clang --target=x86_64-w64-windows-gnu`) and links its COFF inputs using
MinGW-w64. Use `--cc` or `RECR_CFG_CC` to select the Clang command. Indirect
transfers in placed code must use a RIP-relative call or jump through the
image's existing CFG dispatch slot or IAT. Recr validates linked objects and
archives against the same rule. It registers new address-taken function entries and trampolines,
keeps the original per-entry suppression flags, and updates the address-taken
IAT table for images that advertise export suppression information. New guard
tables need contiguous read-only space.

```sh
make -C test e2e-recr-pe-cfg
```

### Raw firmware images

For a statically linked raw image, pass a `.yaml` or `.yml` manifest and
one or more `.re.c` files. Relative binary paths are resolved from the manifest directory.
The default output is `<binary>.recr`. With a snapshot or project, omit
`isa` and `functions` from the manifest and keep the memory mappings.

```sh
recr ./firmware.yaml firmware.gbf ./hooks.re.c -o ./firmware.patched.bin
```

For a standalone manifest, include the function records as shown below.

```sh
recr ./firmware.yaml ./hooks.re.c -o ./firmware.patched.bin
```

```yaml
binary: firmware.bin
isa: x86_64
regions:
  - {start_address: 0x400000, file_offset: 0x10, length: 0x70}
  - {start_address: 0x410000, file_offset: 0x80, length: 0x100, permissions: rwx}
  - {start_address: 0x420000, file_offset: 0x180, length: 0x10, permissions: rw}
  - {start_address: 0x420010, length: 0x100, permissions: rw}
entry_points: [0x400000]
functions:
  _start: {start_address: 0x400000, length: 0x20}
  transform:
    start_address: 0x400020
    length: 0x10
    declaration: "extern int transform(int value);"
  spare: {start_address: 0x410000, length: 0x100}
symbols:
  counter: {address: 0x420000, declaration: "extern int counter;"}
```

Give each region a virtual start and byte length. Provide `file_offset` for
file-backed regions. Omit it for runtime-only memory such as BSS. Recr can
resolve Ghidra data symbols in those regions. Scanning, hook placement, and
binary writes are limited to file-backed regions. Regions may appear in any
order and must be disjoint in virtual memory and, where backed, in the file.
Permissions default to `rx`. Include file-backed data regions containing
pointers so codezip can scan them for live functions. List reset, interrupt,
and other entry addresses that firmware can reach from outside the mapped
image under `entry_points` so codezip preserves their functions. Codezip
also follows direct control flow from those addresses to find calls and
branches into other functions, even when the caller has no function record.
In mixed ARM/Thumb images this check requires a lifted caller with a
verified instruction state.

Use `functions` to identify hooks and give codezip the extents it can analyze
for reclaimable space. Give every hooked function its original C prototype in
`declaration` when the manifest supplies the function records. Recr skips
functions whose full extent falls outside a single file-backed executable
region. Enable `-Wfunction-outside-executable-range` to report these skips.
Recr also skips functions shorter than the target's instruction alignment.
Enable `-Wskip-short-functions` to report these skips. Recr derives the file
offset of each retained function from the mapping. With a saved program
or XML export, omit `functions`. Ghidra supplies the types and normally the
ISA. For generic ARM languages, set the Cortex-M profile or the single
ARMv7-A instruction state in `isa` when the export lacks that information.
Mixed ARMv7-A exports need complete TMode coverage. See `recr --docs raw-arm`.

`symbols` binds additional names to fixed virtual addresses.
An optional `declaration` supplies the C declaration implicitly visible in
each `.re.c` file. Raw RISC-V manifests must include the original architecture
and ABI, for example `riscv: {march: rv64gc, abi: lp64d}` with `isa: riscv64`.

Pass PIE executables and shared objects directly as ELF inputs. Raw mode
assumes fixed addresses. For x86-64, AArch64 and RISC-V ELF files supplied
through raw manifests, `-Wraw-pie` warns by default if a compiled extension
needs a load-time relocation. Use `-Werror=raw-pie` to reject the build or
`-Wno-raw-pie` to silence the warning.

#### Using existing free space

Add a top-level `freed` list to the raw manifest to supply existing unused
space for the extension. Use the same virtual addresses, byte lengths, and
permissions as a codezip receipt.

```yaml
freed:
  - address: 0x410000
    length: 0x100
    permissions: rx
```

```sh
recr ./firmware.yaml ./hooks.re.c -o ./firmware.patched.bin
recr --codezipless ./firmware.yaml ./hooks.re.c -o ./firmware.patched.bin
```

Each range must fit in one file-backed region, and the ranges must be
disjoint. Set `permissions` to the available access flags in `rwx` order
or to `none` for a range that cannot be used. These flags must be supported
by the backing region and can restrict placement within it. Recr requires
`rx` for code and trampolines, `rw` for writable data, and `r` for
read-only data. Supply ranges that are safe to overwrite. Normal builds
combine the declared ranges with space reclaimed by codezip. Codezip skips
removal and outlining for every function whose extent overlaps a declared
range. Recr can use the declared bytes within those extents and preserves
any unused bytes in the declared ranges. Use `--codezipless` to skip
compaction and place the extension using only the declared ranges. Hook
metadata can come from a saved program or XML in either mode. Both
`--cuda` and `--vulkan` require compaction and exclude `--codezipless`.

### Cortex-M firmware

Use the Ghidra language `ARM:LE:32:Cortex` for little-endian Thumb-2.
Recr selects the profile and float ABI from non-PIE ELF attributes.
M4 and M7 share the ARMv7E-M tag. Recr targets their common subset unless
FPv5 identifies an M7. M33 support excludes TrustZone transitions.

| Raw YAML `isa` | Architecture | `arm.float_abi` |
| --- | --- | --- |
| `cortex_m3` | ARMv7-M | `soft` |
| `cortex_m4` | ARMv7E-M, including M4F | `soft`, `softfp`, `hard` |
| `cortex_m7` | ARMv7E-M with optional FPv5 | `soft`, `softfp`, `hard` |
| `cortex_m33` | ARMv8-M Mainline | `soft`, `softfp`, `hard` |

Raw manifests default to soft float. For M4F firmware that passes floats
in VFP registers, use the following settings.

```yaml
isa: cortex_m4
arm:
  float_abi: hard
```

Use `arm.single_only: true` for a single-precision M7 FPU and `arm.dsp: false`
for an M33 without DSP. Recr uses `arm-none-eabi-gcc`. Function records use
even code addresses. Raw `entry_points` also accept tagged Thumb pointers.

Codezip reclaims unreferenced function extents and outlines repeated Thumb
instructions when the link register is dead at the continuation. It can
also branch to identical function endings while preserving LR. CUDA and Vulkan can
accelerate reference scanning and outline matching. List externally
reachable and application-specific indirect entry points in raw manifests,
and include the mapped region containing the interrupt vector table.
Provide contiguous code extents that exclude embedded literal pools.
Each extension section needs one contiguous range. Hook jumps use Thumb `B.W` within its
encoding range. Recr can relocate checked direct branches and ordinary
returns from an entry window. Calls, indirect branches, and IT blocks
remain ineligible.

### ARMv7-A

Use Ghidra language `ARM:LE:32:v7` for little-endian non-PIE ELF32
executables, including Linux EABI programs. Recr can hook ARM and Thumb
functions in the same or separate `.re.c` files. It checks ELF mapping symbols (`$a`, `$t`,
`$d`) against any Ghidra TMode ranges. For a stripped executable, keep
the EABI attributes and supply complete TMode ranges in the export or saved
program. Omit `--isa` when hooking both states.

For single-state raw images use `isa: armv7a` or `isa: armv7a_thumb`. For a
mixed raw image, supply Ghidra TMode ranges or set `state` on every function.
This example shows the function records in a raw manifest.

```yaml
isa: armv7a
functions:
  decode:
    state: arm
    start_address: 0x1000
    length: 32
    declaration: "int decode(int x);"
  transform:
    state: thumb
    start_address: 0x1020
    length: 18
    declaration: "int transform(int x);"
```

Use the same `arm.float_abi` options as M4. Function addresses are even
and ARM entries are word aligned. Each function must execute in a single
state. Both states can reuse reclaimed space. Raw images and patch streams
require enough space within the original image.
See [ARM instruction coverage](isa/cortex_m3/README.md).

### x86-32

Use `isa: x86` in YAML or export `x86:LE:32:default` from Ghidra. Codezip and
recr accept non-PIE Linux ELF32 executables and flat raw images. Recr compiles
System V i386 extensions with `gcc -m32`. See the
[x86-32 instruction inventory and rewriting limits](isa/x86_32.md).

### AArch64

Use `isa: aarch64` in YAML or the Ghidra language `AARCH64:LE:64:v8A`.
Both tools accept little-endian LP64 ELF and raw images. Codezip reclaims
unreferenced functions and outlines repeated instructions when the old X30
value is dead. It can also share identical endings with a non-linking
branch. CUDA and Vulkan can accelerate reference scans and outline matching.
Recr defaults to `aarch64-linux-gnu-gcc`,
places each extension section in a contiguous range, and uses a single
`B` instruction for each hook entry and trampoline return. Direct branches
and ordinary returns are eligible when they can be encoded at the trampoline.
Recr rejects ELF branch protection properties and entry instructions that
depend on their original execution context. The decoder supports Advanced
SIMD. See the [AArch64 instruction inventory and rewriting limits](isa/aarch64/README.md).

### MIPS

Use `mips32` or `mips32le` for O32 and `mips64` or `mips64le` for N64.
The `le` suffix selects little-endian. All four support static non-PIC
ELF and raw images, callable originals and delay-slot-aware compaction.
Scans default to the CPU. Use `--vulkan` for GPU acceleration. See the
[MIPS inventory and ABI limits](isa/mips/README.md) for compiler examples
and the eight-byte hook requirements.

### PowerPC

Use `ppc32` for big-endian PowerPC, `ppc64` for big-endian PowerPC64,
or `ppc64le` for little-endian PowerPC64. All three support raw images
and static non-PIE ELF. Use `recr --vulkan` to accelerate scans and outline
matching. PowerPC defaults to CPU scans and rejects `--cuda`.
Recr supports callable originals on System V PPC32 and both byte orders
of PPC64 ELFv2 and ELFv1. ELFv1 requires a shared TOC. See the
[PowerPC inventory and ABI limits](isa/powerpc/README.md).
Run `make -C test e2e-powerpc` to check all three targets under QEMU.

## Development

On x86-64 Fedora, Debian or Ubuntu, see the [test setup guide](test/setup.md)
for dependencies and end-to-end checks. To run the non-GPU tests:

```sh
./install.sh
source .venv/test-env
python -m pytest -q --ignore=test/gpu
```

To uplift and pretty-print every function in the sample input:

```sh
python test/uplift_sample.py
```

An opt-in end-to-end check builds pinned pcre2, rewrites its test executables
with codezip, re-runs pcre2's suite, and runs pcre2's pattern corpus through
`pcre2grep` to exercise its statically linked library (requires Ghidra and
network access, about 4 minutes):

```sh
make -C test e2e
```

The full check also runs on x86-32, RV32, RV64, and AArch64 under QEMU.

```sh
make -C test e2e-x86
make -C test e2e-riscv
make -C test e2e-riscv32
make -C test e2e-aarch64
```

The Cortex-M3 check compares native pcre2 results with the same bare-metal
workload before and after codezip in a Cortex-M3 emulator.

```sh
make -C test e2e-cortex-m3
```

Run the stateful `recr` hook check against upstream `pcre2test` on x86-32, x86-64,
RV32, RV64, Cortex-M3, and AArch64 ELF and on AMD64 Windows PE. See the [end-to-end test prerequisites](test/e2e/README.md#recr-hooks-in-upstream-pcre2test).

```sh
make -C test e2e-recr
make -C test e2e-recr-pe
```

To check that the suite would notice a corrupted rewrite, run the mutation
sensitivity check after it:

```sh
make -C test e2e-mutation
```

## License

You can use the original project code under either the [MIT License](LICENSE)
or the [Unlicense](UNLICENSE). The bundled Ghidra 12.2 processor specifications
are distributed under the [Apache License 2.0](LICENSE-Ghidra) with the
[Ghidra attribution notice](NOTICE-Ghidra).
