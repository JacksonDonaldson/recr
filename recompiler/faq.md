# recr offline guide

## Getting started

Import an ELF or PE with analyzeHeadless and pin a .gbf for reproducible builds.

**Agents doing reverse engineering in Ghidra should find and use a trusted
local Ghidra MCP server first.** If none is available, set up
[bethington/ghidra-mcp](https://github.com/bethington/ghidra-mcp)
before writing custom Ghidra scripts. See `recr --docs mcp`. Skip setup
if the existing analysis already gives you what you need.

### Choose your inputs

**Prefer a pinned `.gbf` snapshot for reproducible builds.** Extract it
once with `--extract-gbf` and track it with your hook source. Later saves
in Ghidra won't change the analysis used by that build.

When you want each run to pick up the latest save, pass
`PROGRAM@PROJECT.gpr` in place of the snapshot. Both inputs check the
original binary's SHA-256 and provide the same cross-references, thunk
links and recorded parameter locations for a given save. See
`recr --docs project`.

Use a typed XML export if the database is unavailable or unsupported.
See `recr --docs xml`. Recr reads all three formats without Java or a
running Ghidra. For a raw image, also supply a YAML manifest for the
memory map. See `recr --docs raw` or `recr --docs raw-arm` for ARM.

Install recr in a Python 3.10+ environment and make a target C compiler
available. Check the installed version and its options with
`recr --version` and `recr --help`. The guide works offline.

### Start with just an ELF or PE image

With Ghidra's `support` directory on `PATH`, import `./program` into a
fresh local project. Create the parent directory first. Wait for
`analyzeHeadless` to finish analysis and report a successful save.

```sh
mkdir -p analysis
analyzeHeadless "$PWD/analysis" project -import "$PWD/program"
recr --extract-gbf program@analysis/project.gpr program.gbf
recr --inspect ./program program.gbf min_int
```

Before `@`, use the program name inside Ghidra (`program`). After `@`,
use the path to the project marker on disk. The snapshot is enough for
subsequent builds. Replace `min_int` with your symbol or use `'*'` to
list up to 50 matches. See `recr --docs assembly` for a patch inside a
function.

### First build

For a C hook, check that Ghidra found `int min_int(int, int)` and
recovered the right signature. Generate a header to review the C
declaration from the snapshot.

```sh
recr --template ./program program.gbf min_int -o api.h
```

Inspection checks the entry before you write a hook. Use
`recr --docs inspect` for address queries, globs and JSON output.

If the Decompiler shows a signature but the template cannot find it,
see `recr --docs template` for how to commit prototypes in Ghidra or
generate the header from a marked hook.

Save this replacement as `hooks.re.c` to return zero for equal arguments
and the smaller value otherwise.

```c
int @min_int(int a, int b)
{
    if (a == b)
        return 0;
    return a < b ? a : b;
}
```

```sh
recr --requirements ./program program.gbf hooks.re.c
recr --plan ./program program.gbf hooks.re.c
recr ./program program.gbf hooks.re.c -o ./patched -r receipt.yaml
```

The first command measures the compiled extension. The second checks
placement. Both print JSON without writing build outputs.
The last command writes a patched copy and a receipt. Without `-o`, the default is the
binary's name with `.recr` appended. Use distinct paths for every input,
output, receipt and patch stream. Check that the new behavior works with
equal arguments and that both orders of unequal arguments still work.

After editing the C file, rerun the build with the same snapshot.
To adopt corrections from Ghidra, save the program and rerun
`--extract-gbf` before rebuilding. If the original binary changes,
analyze the new binary and extract a matching snapshot. To call the
original function, see `recr --docs hooks`.

## Ghidra XML

Use XML when a saved Ghidra database is unavailable or unsupported.

See `recr --docs project` to pin a `.gbf` for reproducible builds or
follow the latest save with `PROGRAM@PROJECT.gpr`.

Use only the actual XML exported by Ghidra. Once you have the export,
recr reads it without Java or a running Ghidra.

### Review or correct a project

1. Import the same binary in Ghidra with its correct processor, byte order
   and compiler settings. For firmware, set up the memory map and load
   addresses yourself. Allow analysis to finish.
2. Locate the target in the listing. On a stripped build the symbol may
   have a generated name, or the function may be missing. Verify the
   entry against its callers and check the body ranges before defining
   or renaming it. Keep separate ranges when the intervening bytes
   belong to something else.
3. Check the return type, parameter order, pointer widths and calling
   convention. In the Decompiler, use **Commit Params/Return** to save an
   inferred prototype. Correct wrong guesses in the function signature.
   Review functions that the extension calls as well as those it hooks.
4. Export the whole program using **File → Export Program** and select
   **XML**. Keep functions, symbols, data types, memory blocks, references
   and relocation information. Save the project for later corrections.
5. Pass the exported XML directly to recr.

```sh
recr ./program functions.xml hooks.re.c -o ./patched
```

### Verify the analysis

Use the Ghidra listing and decompiler to check callers, function boundaries
and signatures. Agents should use a local Ghidra MCP server for this work.
See `recr --docs mcp` for setup. Export the XML again after any corrections.

Addresses in the export are virtual addresses in Ghidra's image. Recr
translates the image base for ELF PIE and PE. Use link-time ELF addresses
or preferred PE addresses when reading a receipt or selecting an entry.

If the name, type or extent is wrong, fix it in Ghidra and export again.
Never hand-edit or synthesize the XML. For missing prototypes and split
functions, see `recr --docs troubleshooting`.

## Writing hooks

Write a .re.c hook that calls the original function or replaces it entirely.

### Keep the change local

Find the smallest function that handles the behavior you want to change.
For a new command-line option, trace option parsing and the computation
separately. Check how the program passes the selected mode to the worker.
Aim to keep existing handling of input files, formats, errors and exit
codes. Replacing main makes the extension responsible for every path
through main, including runs without the new option.

### Call through to the original

Prefix the definition with @ in a file named `hooks.re.c`. Match the
exported prototype. The plain name inside the extension reaches the
original through a trampoline. Here only the equal-argument case changes.

```c
int @min_int(int a, int b)
{
    if (a == b)
        return 0;
    return min_int(a, b);
}
```

A trampoline runs the instructions displaced by the entry jump and
resumes the original body. Calling the original or taking its address
can require one. If the compiled extension never references the original,
recr skips that trampoline and considers reusing the body. Existing calls
to the original entry still reach the hook. See `recr --docs space`.

### Select the intended function

Use the last part of a qualified name, for example `@transform` for
`codec::transform`. With a project or snapshot, recr follows explicit local
thunk chains and hooks the underlying function. Entries that converge on
one body count as one target. For XML, when exactly two entries match
and the shorter one is under eight bytes, recr selects the longer one. Enable
`-Wignoring-thunk-function` to see that choice.

If several entries match, inspect the addresses. With an independently
verified entry you can use an @@ definition together with
`--hook-entry transform=0x401000`. The address must match an exported
entry. With a project or snapshot, recr selects the named entry first, then
follows its thunk chain. Calls from the extension use the selected original.

### Understand forced hooks

Use the same marker on every active declaration and definition of a hook.
For example, `int @read_value(void);` conflicts with a definition of
`int @@read_value(void)`. An ordinary call to `read_value()` still calls
the original. To call the hook itself, use `@read_value()`. You can also
take its address with `&@read_value`. Only a file-scope function declaration
or definition registers a hook or selects forced mode. Recr leaves other
markers, including those in variable names, for the compiler to diagnose.

Builds, `--plan` and `--requirements` use the target C preprocessor to select
hooks. Inactive branches, comments and unused macros contribute no hooks.
Pass the same compiler and flags to each command so that the same branches
are active. `--template` reads source directly and cannot validate this rule.

@@ can override specific objections about fallthrough, unresolved local
control flow or a possible pointer to entry bytes. It also permits
certain split functions and verified x86-64 ELF import stubs. First check
every route into the bytes that the entry jump will replace. An indirect
jump or another entry can still depend on them. Leave @ in place while
investigating a diagnostic. @@ cannot make a short entry longer, create
space or encode a relocation that is out of reach.

## Prototypes and imports

Match C types and call functions already available in the image.

### Hooks and other names

Recr checks each hook against the prototype on its selected Ghidra entry.
If the saved signature is uncommitted or the XML omits it, recr warns
and trusts your hook's C prototype. You can still call the original by
its plain name inside the hook and after its definition. For an earlier
call, put a forward declaration like `int @min_int(int, int);` before
the caller. Use `(void)` for functions with no parameters. If you also
use `--template`, write the marked name directly in the source so that
template extraction can find it without macro expansion.
Parentheses around a hook name are allowed. When the hook defines
its return type inline, the compiler derives the original function type
from the hook itself.

Check the ABI yourself when the prototype is missing. Recr still rejects
unsupported Ghidra signatures. Compiler helpers that require a verified
return type still need a Ghidra prototype. Hooks using only a raw
manifest require a declaration in that manifest.
Pass `hooks.re.c` before the filters in `recr --template` to include the
same fallback in a header. See `recr --docs template`.

For XML imports, recr uses the function entry's signature (`TYPEINFO_CMT`).
The entry's return, register and stack records take precedence when
they identify a formal type's namespace. A matching `FUNCTION_DEF`
can supply missing namespaces or fill in a missing import signature.
It cannot replace an unsupported signature. If equally preferred type
records still imply different declarations, recr leaves the declaration
unresolved. A type record has no callable address of its own.

For a different function you only call, provide a matching C declaration
if the export lacks a usable one. Recr still needs an address for it.
A C definition in your extension takes precedence over an imported name.

On dynamic ELF, check whether the binary already imports the function
through a supported PLT entry. On PE, check the import address table.
A header alone cannot add a new dynamic dependency. Additional object
files and static archives must match the target and fit in the image.

### Ghidra overlays

Two banks can have different code at the same address. Recr rejects hooks
and imports for overlay functions and for ordinary functions whose entry or
any body fragment intersects a RAM overlay. This applies to XML, standalone
GBF files and saved projects. Neither `@@` nor `--hook-entry` selects a bank.
Use `--inspect` to see which bank affects a function. Use `-Wghidra-overlay`
to list functions skipped during a build.

Compaction preserves the affected fragments. Keep declared raw free space
outside RAM overlays and the skipped functions. Unloaded sections such as
`.debug_info::OTHER` do not reserve RAM.

### Call a split function

Use the plain function name for a call or function pointer. A helper
with a cold block below its entry can still be called. For example, if
Ghidra records ranges at 0x28aa and 0x92d0 and the entry is 0x92d0,
recr resolves the call to 0x92d0. No entry patch or trampoline is needed.
Use `--template` to check the recorded prototype. If it is missing,
verify the ABI against callers and supply an ordinary C declaration.

Recr skips a function if its entry does not start one of its body ranges.
The warning `-Wghidra-entry-point-mismatch` is enabled by default. Use
`-Werror=ghidra-entry-point-mismatch` to stop the build in that case.
When comparing same-named hook candidates, recr counts all fragments of
a split function, including any before the entry, and excludes the gaps.

Recr checks that the ranges do not overlap and that the entry range
is file-backed and executable. The entry must meet the ISA alignment
and its first instruction must decode within that range. Verify the
entry against the binary's call sites.
These checks cannot establish that Ghidra picked the intended function.
Recr protects the imported fragments individually and keeps possible
fallthrough targets alive during compaction. For a saved Ghidra thunk
chain, these checks apply to each split function along the way.
A raw free range may occupy an unused gap but must stay clear of every
fragment. With saved programs this also applies to fragments skipped
because the entry does not start a body range.

### Check the ABI

Recr follows Ghidra typedefs and translates pointer types, including
Zig pointer spellings. Recr writes equivalent C scalar types in a common
form. For example, `long unsigned int` becomes `unsigned long`. Parameter
location checks ignore top-level qualifiers such as `const` and `volatile`.
Generated declarations preserve qualifiers on the value and each pointer.
When XML specifies a non-root datatype namespace,
an exact typedef takes precedence over a Ghidra scalar name. For example,
`/types/uint16` can alias `ushort` even though Ghidra's built-in `uint16`
is 16 bytes wide. An exact struct record also takes precedence over a
scalar alias. Compiler and Windows ABI typedefs retain their usual meanings.
A Ghidra string datum is declared as a C char array. Callback pointers
may use an incomplete struct tag named after the exported function data
type. Cast to the correct function pointer type before calling.

Ghidra's undefined types of size 1, 2, 4 or 8 bytes become unsigned
integers of that width. Verify signedness, pointer semantics and register
use before relying on a guessed type. Use `-Werror=undefined-type` to
stop when a selected hook or referenced import depends on this assumption.

For a variadic hook, read arguments with stdarg.h. To call the original,
pass its arguments explicitly. A va_list works with a function that
expects one. For RISC-V __thiscall, the export must place this in a0 as
a pointer to a named structure. Make it the first C parameter.

### Struct fields and layouts

Use `recr --template ./program program.gbf get_health -o api.h` to see the
declarations for a function. Recr generates the same struct definitions
when compiling your hook, including structs reached through pointers,
arrays, embedded structs and typedefs. Use the C tag shown in the header.
For example, given a `Player` with an integer `health` field, a hook can use
the field directly.

```c
int @get_health(const struct Player *p) {
    return p->health;
}
```

XML and saved programs supply the field names, types, offsets and sizes.
Saved programs also supply alignment. For XML, recr infers natural alignment
from the target ABI when the layout matches. The compiler checks the struct
size, alignment and each member's width and offset with `_Static_assert`.
Only natural layouts with supported members can be passed or returned
by value. Recr can expose packed fields and explicit gaps in pointed-to
structs and imported data using byte padding. Padding added as a C member
can affect which registers carry a value.

The saved-program parameter location check stops at the first by-value
struct argument. It skips signatures returning a struct because hidden
return storage can shift the arguments.

If a struct has no members, conflicting tags, bit-fields, overlapping
members or types that recr cannot translate, a pointer can still use a
forward declaration. Supply your own definition for an opaque tag if
you have verified the layout. Existing definitions for pointer-only
parameters can also come from your hook or its headers. A recorded
unsupported by-value signature stops the hook build. Pointers to unions
normally use forward declarations.

## Space and trampolines

Estimate what fits and diagnose placement or relocation failures.

### What space can recr use?

Normal builds compact the image automatically. If a hook completely
replaces a function, recr can also reuse its remaining bytes after the
landing pad and entry jump. Keep the full function extent in the export.
No manual freed range is needed for that reuse. Mixed ARM/Thumb images
preserve replacement bodies and use other compacted space or declared
raw ranges.

When existing space cannot accommodate an extension section, a trampoline
or a rebuilt PE loader table, recr can grow ELF and PE outputs. It groups
overflow by permission, starting with `.text2` for rx, `.rodata2` for r and
`.data2` for rw. If a name is taken, numbering continues with 3. The
original virtual addresses stay fixed. Branch reach, relocation and
loader limits can still prevent placement.

ELF growth keeps different permissions on separate virtual pages. To
reduce file padding, recr matches each new mapping's offset within its
page to the next usable file offset. Section alignment and branch reach
can still require padding. The output also includes updated ELF tables.

Raw images and builds with `--patchstream` or `--yolopatchstream` stay
fixed-size. The streams only address existing mappings. Omit both stream
options to let recr add sections.

Recr checks alignment NOPs between Ghidra ranges. When it can verify
every gap and decode the whole function, it can rejoin the ranges.
For forced split hooks it preserves the fragments and gaps from the
entry to the highest range end. Earlier fragments are protected
individually unless a branch, fallthrough or unresolved local transfer
could reach omitted code there. In that case recr preserves the full span.
For ordinary calls it protects the actual body ranges.
A startup routine, interrupt handler
or callback may run without any call from main. Never replace one with
an empty hook merely to make room.

### Read a space diagnostic

A trampoline that needs 18 contiguous bytes cannot fit in two ranges
of six and three bytes. Check the **largest usable range**, required
permissions, alignment and jump reach. Even a large range elsewhere
may be out of reach. A call to the original also requires that the
displaced instructions can be relocated. Consider another entry point
in the program's normal call path if the prologue cannot be relocated.

Executable code and trampolines require rx, mutable objects require rw,
and constants require readable storage. Some targets can split code into
fragments. Each data section and each PE COFF section needs a contiguous
range. A large help string, lookup table or writable buffer can dominate
the size even when the hook itself is tiny.

For an intact x86-64 hook section in an ELF or raw image, recr checks
which aligned starts the entry jump can reach. It narrows that range
so PC-relative references can reach imports, absolute symbols and
sections already placed in one piece. References to sections placed
later can still fail during final relocation.

Use `recr --requirements` with your build inputs to measure sections
and trampolines before choosing free ranges. See `recr --docs requirements`.
First remove unused dependencies and share behavior with existing
functions. Compare the compiled section sizes and the reported limits.
A complete replacement can save a trampoline but must implement the
original behavior for all unmodified paths. See `recr --docs raw` for
declaring independently verified free space in raw firmware.

### Before reusing a body

A confirmed branch from another function, Ghidra memory reference or
loader relocation into reclaimed bytes stops the build even with @@.
A possible pointer, label or unconfirmed instruction boundary can be
a false positive. Recr warns and proceeds by default. Inspect all hits
with `-v` or use `-Werror=replacement-reference` to stop until you
resolve the uncertainty. A real reference can break the patched program.

## ELF and PIE

Use link-time addresses, existing imports and position-independent code.

Pass an ELF executable or shared object directly to recr. For PIE and
shared objects, Ghidra may display a different image base from the
linker. Recr translates the exported addresses. Receipts, patch streams
and `--hook-entry` use link-time virtual addresses. File offsets and
addresses observed after loading at a randomized base can differ.

```sh
recr ./program program.gbf hooks.re.c -o ./patched
recr ./libexample.so libexample.gbf hooks.re.c -o ./libpatched.so
```

Dynamic executables, PIE and shared objects are supported on x86-64,
AArch64 and RISC-V. Recr chooses the position-independent compilation
model for the target.

### Which address do I use?

Suppose the lowest ELF `PT_LOAD` virtual address is zero and Ghidra's
image base is `0x100000`. For this image, subtract `0x100000` from a
Ghidra address to get the link-time address. In general the difference
is Ghidra's image base minus the lowest `PT_LOAD` virtual address.

| Where | Address of the same function |
| --- | --- |
| Ghidra listing and MCP | `0x104ae0` |
| Receipt or `--hook-entry` | `0x4ae0` |
| Running process | Loader's load bias plus `0x4ae0` |

Recr translates the metadata automatically. Leave Ghidra's generated
name intact, for example `@FUN_00104ae0`. Use `--hook-entry` only to
select a verified entry for an `@@` hook. See `recr --docs hooks`.

### Import a global by name

**Never cast a link-time address to a pointer in a PIE hook.** A literal
such as `*(int *)0x8020` can compile and pass `--plan` because the
compiler can emit the number without a relocation. The access can crash
or read unrelated memory when the loader moves the image.

Suppose the original program has an `int` global named `adjustment`.
Verify its location, type and width in Ghidra. Define the data and give
it a unique label if needed. Save, refresh the snapshot and check that
`recr --template ./program program.gbf adjustment -o api.h` produces
`extern int adjustment;`. Recr supplies the declaration to the hook.

```c
int @target(int n, int unused)
{
    return target(n, unused) + adjustment;
}
```

Use `&adjustment` inside the function if you need its address. If the
template cannot resolve the global, check the saved data definition and
label before proceeding.

### Fix “requires a load-time relocation”

A static table such as `static const char *const names[] = {"off", "on"};`
can require the loader to adjust each pointer. Recr rejects fixups that
need new loader relocations. For a pair of strings, select the address
at run time instead.

```c
static const char *state_name(int enabled)
{
    return enabled ? "on" : "off";
}
```

Run `--plan` with the final compiler flags. Then build and exercise the
changed paths in separate launches with address randomization enabled.
Planning checks the compiled relocations. Only execution exercises
the actual memory accesses.

### Check import and raw image limits

On x86-64 ELF, @@ can select a verified import PLT entry. If Ghidra
names only the external symbol, recr needs a usable prototype on that
symbol to identify the unnamed stub. Calling the original uses its GOT
slot through a trampoline. This preserves lazy and eager binding. Calls
that bypass the executable's PLT also bypass the hook. Check how the
callers actually reach the function before selecting the stub.

Raw manifests assume fixed addresses. If you see `-Wraw-pie`, check
whether the original ELF can be used directly. A raw patch may fail
after the loader rebases it. Use `-Werror=raw-pie` to reject such builds.

## Windows PE

Build Windows extensions with MinGW or CFG-aware Clang.

Use an unsigned i386 PE32 or AMD64 PE32+ image and its saved program,
GBF snapshot or typed XML export.

```sh
recr app.exe app.gbf hooks.re.c -o app-patched.exe -r app.yaml
```

Fixed and relocatable image bases are supported. Use preferred virtual
addresses for receipts, patch streams and entry selection. Embedded signatures
and CLR programs are unsupported. Recr does not check external catalogs,
sign outputs or establish that Windows will load a modified driver.

The default compiler is x86_64-w64-mingw32-gcc. Pass matching COFF objects
and static archives after `--`. Calls can use Windows APIs with supported
calling conventions and encodings through the import address table (IAT).
AMD64 leaf thunks that jump through an existing IAT slot can serve as hooks.

Recr installs unwind records and adds base relocations for linked
absolute pointers in relocatable images. Compaction protects loader and
unwind ranges. Pointer scans also check 32-bit offsets from the image base
(RVAs). An unrelated value that matches a code RVA can keep a function
live or block an ordinary `@` hook if it points inside the entry window.
PE outlining is disabled. Each COFF section and rebuilt
table needs contiguous space with appropriate permissions.

For CFG images, use Windows-targeted Clang and the MinGW-w64 linker.
Select Clang with `--cc` or RECR_CFG_CC. Indirect calls and jumps must
use the existing CFG dispatch slot or IAT via RIP-relative addressing.
The same check applies to linked objects and archives. New guard tables
need contiguous read-only space. Check available space for those tables
as well as code when diagnosing a placement failure.

### PE hooks that require new sections

On i386 PE32, native-subsystem images, images with a nonempty dynamic
value relocation table (DVRT) and supported AMD64 images with EH
continuation or retpoline flags, recr uses new sections for extension
code, data and trampolines. Function entry addresses stay fixed. The hook
can call the original through a trampoline. Compaction, fixed-size patch
streams and additions to the CFG tables are unavailable for these images.
On i386, hooks require the Windows C calling convention. Calling the
original also requires a stack-neutral entry window. Recr preserves bytes
listed in the x86 lock prefix table, EH continuations and CFG long-jump
targets, including continuations at the function entry.

PE C hooks prefer a five-byte jump. If only two to four bytes can be
displaced safely, recr needs a five-byte executable relay within -128
to +127 bytes of the end of the two-byte jump. A verified alignment gap
inside the same function can supply this space if loader metadata and
references leave it unused. Arbitrary padding is ineligible.
`--inspect` checks replacement entry windows. After linking, recr checks
trampoline eligibility for each imported original. `--requirements` reports
`relay_size` and inclusive `relay_bounds` when needed. Use `--plan` to
verify placement and see `relay_address`.

Recr locates the DVRT by VA or by section number and offset, with or
without CFG. For version 1 it reserves the import, indirect and switch
transfer sequences (symbols 3, 4 and 5), including loader padding. The
reservation is conservative at page offset zero and for indirect transfers.

Recr also reads [function overrides (symbol 7)](https://github.com/microsoft/win32metadata/blob/main/generation/WinSDK/RecompiledIdlHeaders/um/winnt.h#L21208-L21243)
in version 1 records and in ungrouped, unflagged version 2 records with
the fixed header. It reserves each four-byte REL32 field and protects
the original entry and every alternative, including shared targets.
Windows still chooses the implementation. Recr checks the boundaries
of the decision graphs and leaves their contents intact. An unrelated
hook can proceed without knowing which implementation Windows will use.
An unknown relocation type or malformed record prevents hooks even with
`@@`. The signed-image restriction still applies.

For version 2, recr reads ungrouped, unflagged Return Flow Guard records
on both i386 and AMD64. An unrelated hook can coexist with a state-changing
substitution. The hook and any relay must leave the table, fixups and
referenced bytes intact.

- For prologues (symbol 1), recr decodes the original and replacement
  instructions at each fixup address. The entry jump can follow a
  protected prefix only if both forms consist entirely of verified NOPs.
- For epilogues (symbol 2), recr reads the branch descriptors, values
  and packed selectors. It reserves the entire site and its continuation.
  For a return or direct branch it checks the declared operand layout.
  The [Windows header](https://github.com/microsoft/win32metadata/blob/main/generation/WinSDK/RecompiledIdlHeaders/um/winnt.h#L21096-L21151)
  does not specify the verifier code or selector numbering. Recr considers
  both zero-based and one-based selectors and all positions of the transfer
  within the site. It never emits a verifier.

An unresolved transfer, unbounded memory access or possible alternate
instruction stream prevents hooks even with `@@`. For example, recr
rejects segmented memory operands and checks Ghidra switch labels
against instruction boundaries in both forms. The existing load
configuration restrictions still apply, including unsupported RF guard
flags and failure-routine fields.
Standalone extensions can still preserve opaque version 1 payloads.

To add code without activating it, use a self-contained source file
without hooks or imports and a matching XML export.

```sh
echo 'int probe(void) { return 42; }' > probe.re.c
recr app.dll app.xml probe.re.c -o expanded.dll -r expanded.yaml
```

For CFG builds, the default Clang target is `i686-w64-windows-gnu` on
PE32 and `x86_64-w64-windows-gnu` on PE32+. The MinGW-w64 driver must
support `-m32` and the i386 PE linker emulation for 32-bit builds.
Recr validates the CFG tables, including protected exception targets,
and preserves the original loader slots. Unsupported flags and unrecognized
nonzero load configuration fields still stop the build.

## Raw firmware

Map file regions, declare external entries and supply known free ranges.

Use a .yaml or .yml manifest for a fixed-address raw image. For a mixed
ARM/Thumb example and a short workflow, run `recr --docs raw-arm`. Relative
binary paths are resolved from the manifest directory. This example
assumes the stated addresses, sizes and free space have been verified
for a particular image. Replace them with your own measurements.

```yaml
binary: firmware.bin
isa: x86_64
regions:
  - {start_address: 0x400000, file_offset: 0, length: 0x1000, permissions: rx}
  - {start_address: 0x410000, file_offset: 0x1000, length: 0x100, permissions: rw}
  - {start_address: 0x420000, length: 0x100, permissions: rw}
entry_points: [0x400000]
functions:
  _start: {start_address: 0x400000, length: 0x20}
  transform:
    start_address: 0x400020
    length: 0x10
    declaration: "extern int transform(int value);"
symbols:
  counter: {address: 0x420000, declaration: "extern int counter;"}
freed:
  - {address: 0x400e00, length: 0x200, permissions: rx}
```

```sh
recr --requirements firmware.yaml hooks.re.c
recr firmware.yaml hooks.re.c -o patched.bin
recr --codezipless firmware.yaml hooks.re.c -o patched.bin
```

### Describe the entire mapping

Regions must be disjoint in virtual memory and in the file. Omit
file_offset for runtime-only memory such as BSS. Recr can resolve
symbols there, but scans, placement and binary writes require file
backing. Permissions default to rx. Include data regions containing
pointers and interrupt vectors. List reset, interrupt and other entry
addresses reached externally so compaction can preserve those functions.

Provide original C declarations for hooks. Additional symbols may
provide declarations for use in the extension. A function must fit in a
single executable file-backed region and meet the target's instruction
alignment. Use `-Wfunction-outside-executable-range` and
`-Wskip-short-functions` to see skips. For RISC-V, include the original
architecture and ABI, for example `riscv: {march: rv64gc, abi: lp64d}`.

With a saved program, GBF snapshot or matching Ghidra XML export, omit
`functions` from the manifest. Ghidra supplies the functions and types.
Keep the mappings and target-specific ABI information. You can usually
omit `isa`. For Ghidra's generic Cortex language, specify the profile
if it differs from the default `cortex_m3`. For generic ARMv7-A without
TMode coverage, specify `armv7a` or `armv7a_thumb` for single-state
images. Mixed ARMv7-A exports need complete TMode coverage.

```sh
recr firmware.yaml firmware.gbf hooks.re.c -o patched.bin
```

### Decide whether to compact

The optional freed list declares existing unused bytes. Each range
must fit in one file-backed region, have compatible permissions and
be disjoint from other free ranges. Specify permissions in rwx order.
They can restrict what fits within a region.

Normal builds combine those ranges with recovered space. Compaction
preserves functions overlapping declared ranges, and placement can use
the declared bytes. With `--codezipless`, only the declared ranges are
available. This option requires a raw manifest and excludes `--cuda` and `--vulkan`.
You can omit `freed` while measuring with `--requirements`, even with
`--codezipless`. A plan or build with `--codezipless` needs the list.
Verify that nothing uses those bytes before declaring them free.

## Compilers and targets

Select a compiler and target ABI, add .re.s assembly patches or helpers, or link extra objects.

Use `--cc` to choose a compiler command. CC can also set the default.
Versioned compiler names such as `zig-0.17` work with `--cc`.
Pass compiler-only flags, object files and static archives after `--`.
Use a toolchain and libraries built for the target ABI.

```sh
recr ./program program.gbf hooks.re.c -o ./patched -- -Iinclude helper.o
recr --cc aarch64-linux-gnu-gcc ./program program.gbf hooks.re.c -o ./patched
```

If the ELF linker adds an unsupported `.note.gnu.build-id` section to
the extension, pass `-- -Wl,--build-id=none` to disable it for that link.

### Multiple source files

Pass `.re.c` files and any `.re.s` assembly helpers before `--`. Each C file
is a separate translation unit with its own macros, local includes and
`static` symbols. Files containing only helpers are fine. Recr uses the
same compiler driver for every file and links their objects in command-line
order, followed by any extra link inputs. The resulting extension shares
one placement plan and one set of trampolines.

```sh
recr --requirements ./program program.gbf network.re.c logging.re.c
recr --plan ./program program.gbf network.re.c logging.re.c
recr ./program program.gbf network.re.c logging.re.c -o patched
recr firmware.yaml src/*.re.c -o firmware.patched.bin -- -Iinclude helpers.a
```

Define each hook once. To call a replacement defined in another file,
put a marked prototype such as `int @receive(int fd);` in a shared header
and include it in both files. Use the same marker on every declaration
and the definition. A call to `@receive(fd)` runs the replacement.
A call to `receive(fd)` runs the original, even from a different file.
Keep that plain name free of global definitions throughout the extension.
A helper or library defining `receive` can satisfy the call at link time.

Every C file gets the generated imports. When Ghidra lacks a prototype,
recr infers the original's type locally from a marked declaration or
definition. Share the declaration and its required types across all
files that use it. The linker cannot check C types across files.

### Assembly helpers

Export a global symbol in `helper.re.s` and declare its C prototype in
`hooks.re.c`. Match the target's calling convention. This x86-64 System V
example adds five to the original result.

```asm
.text
.globl add_five
.type add_five, @function
add_five:
    lea 5(%rdi), %eax
    ret
.size add_five, .-add_five
.section .note.GNU-stack,"",@progbits
```

```c
extern int add_five(int);

int @min_int(int a, int b) {
    return add_five(min_int(a, b));
}
```

```sh
recr program program.gbf hooks.re.c helper.re.s -o patched
```

Builds, `--requirements` and `--plan` assemble lowercase `.re.s` files with
the selected target driver. Use its assembler syntax and relocations that
recr supports for the target. Pass assembler options after `--`, for example
`-I include` for an assembler `.include` directive or `-Wa,OPTION`.
Recr skips C preprocessing and generated imports for these files. Keep
`@` and `@@` hook declarations in C. You can pass the same source list
to `--template`, which reads only the C files.

### Direct assembly patches

In an ELF or raw build, put bindings at the top of a `.re.s` file to run
assembly **before** the instructions at a function entry or interior site.
For example, this x86-64 handler increments the first integer argument.

```asm
@{min_int} -> adjust_min

.section .text.adjust_min,"ax",@progbits
.globl adjust_min
.type adjust_min,@function
adjust_min:
    lea 1(%rdi), %edi
    jmp __recr_resume_adjust_min
.size adjust_min, .-adjust_min
.section .note.GNU-stack,"",@progbits
```

```sh
recr --plan program program.gbf patches.re.s
recr program program.gbf hooks.re.c patches.re.s -o patched
```

The left side can also use a mapped virtual address. For example,
`@{0x401230} -> adjust_min expect "48 89 43 08 85 c0"` checks the entire
displaced window. Use `--plan` to see `assembly_patches`, including the
actual site, displaced bytes, handler, trampoline and successor.

Use a separate executable section for each handler. Preserve all live state
except the intended change. A handler runs without a call frame and ends
with one direct jump to `__recr_resume_<handler>`. That jump runs the
displaced instructions once and resumes at the next untouched instruction.
Use `jmp` on x86, `j` on RISC-V, `b.w` in Thumb, `b` in ARM, AArch64 and
PowerPC, or `j` followed by `nop` in MIPS noreorder mode. Recr checks the
assembled body, instruction boundaries, references, unwind coverage and
placement. A C hook and a direct patch cannot share a function. Direct
patches are unavailable for PE. Run `recr --docs assembly` for the
[full guide](assembly_patches.md), including instruction and metadata
restrictions.

### Target checklist

- **x86-64** uses the native System V toolchain for ELF. For PE see
  `recr --docs windows`. Entry jumps and trampoline relocations have
  limited reach.
- **x86-32** uses System V i386 and GCC with -m32. Use a non-PIE
  executable or a fixed raw image. The YAML ISA name is x86.
- **RV32 and RV64** use little-endian RISC-V. The default compiler is
  riscv64-linux-gnu-gcc. Hook and fragment jumps must reach with a
  single JAL. Check the architecture extensions and floating-point ABI.
- **Cortex-M3, M4, M7 and M33** use arm-none-eabi-gcc for little-endian Thumb-2.
  Use cortex_m3, cortex_m4, cortex_m7 or cortex_m33 in raw manifests.
  Set arm.float_abi to soft (default), softfp or hard to match the firmware.
  M3 requires soft float. M33 excludes TrustZone transitions.
  Function records use even code addresses. Raw entry_points
  can also use Thumb pointers. Keep literal pools out of code extents.
  B.W must reach the hook. Calls, indirect branches and IT blocks in the
  entry window can prevent relocation.
- **ARMv7-A** supports little-endian non-PIE ELF and raw images. Use
  armv7a or armv7a_thumb for a single state. For mixed binaries, omit
  the CLI override `--isa`. A standalone YAML manifest still needs
  `isa: armv7a` and a `state` of `arm` or `thumb` on each function.
  Alternatively supply ELF mapping symbols or complete Ghidra TMode
  ranges. See `recr --docs raw-arm`. One extension can
  hook and call functions in both states. Each function must stay in
  one state across its entire extent, including split ranges.
- **AArch64** uses little-endian LP64 and aarch64-linux-gnu-gcc. A single
  B must reach the entry target and trampoline return. ELF branch
  protection properties and context-dependent instructions can prevent
  patching.
- **MIPS** supports static non-PIC ELF and raw images. Select mips32 or
  mips32le for O32 and mips64 or mips64le for N64. The le suffix selects
  little-endian. An entry needs eight bytes for J and its NOP delay slot.
  Both jumps and calls must reach within the 256 MiB region of PC + 4.
  For example, use `--cc "zig cc -target mipsel-linux-musl"` for mips32le.
- **PowerPC** uses static non-PIE ELF or raw images. Use ppc32 for
  big-endian System V and ppc64 or ppc64le for 64-bit hooks. In either
  byte order an .opd table with ELF flags 0 or 1 selects ELFv1. Supply code addresses
  for hooks and function imports. Recr needs four-byte branches and a
  single existing TOC for ELFv1. Raw PPC64 images use ELFv2.

On 32-bit ARM, AArch64, MIPS and PowerPC, budget one contiguous range per
extension section. An ISA override cannot change the input binary's ABI.

## Troubleshooting

Trace rejection messages back to the analysis, entry, compiler or layout.

### No matching function or ambiguous name

Run `recr --inspect ./program program.gbf NAME` on the same inputs.
Use an exact link-time address in place of NAME to find generated names.

Check the exact binary and the function records in Ghidra. Use the final
component of a qualified name. A stripped binary may have a generated
name. A data label or an external record in an artificial block may
have no code at that address. Check the actual caller, then correct
the Ghidra project and save it. Refresh your snapshot with
`--extract-gbf` or export the XML again. For duplicate names, see `recr --docs hooks`.

### No usable prototype

Check the prototype on the selected entry itself. Use **Commit
Params/Return** in the Decompiler, review the types and save the program.
Refresh your snapshot with `--extract-gbf` or export the XML again.
For unsupported signatures, check the convention, argument types and
aggregate layouts. If only the prototype is missing, recr uses the hook's
source prototype and issues `-Wmissing-prototype`. Use
`-Werror=missing-prototype` to require a prototype in Ghidra.

### Non-contiguous body, unresolved flow or short entry

Recr first attempts to rejoin verified alignment gaps. Use the reported
gap or instruction address to check the remaining ranges in Ghidra.
Use `@@` for a genuine split. The entry can be at the start of any body range.
The ranges must be disjoint and executable. The entire patch must fit
in the entry range after any landing pad. A branch from another fragment
into the patch can still prevent hooking. Use the plain name to call the
original through a trampoline. Ordinary `@` hooks still reject split bodies.

For example, with a cold block at 0x28aa and an x86-64 entry at 0x92d0,
recr keeps the four-byte `endbr64` and starts the patch at 0x92d4.
Leave both ranges in Ghidra. Do not widen the function to cover the gap.

An x86 `je` to a distant block containing `call abort`
can still use the parent's stack frame. The jump pushes no return
address. Keep the conditional branch and both ranges in Ghidra. Mark
`abort` **No Return** if verified. That describes the callee and leaves
the parent's other path free to return. Do not turn the branch into a
call or declare a separate tail-called function just to make the ranges
contiguous. A separate function needs independent evidence of an entry
with the expected calling convention and stack state.

When the final instruction is a call, check whether the callee can
return. If it never returns, mark it **No Return** in Ghidra and save
the program. Recr follows explicit thunk chains, including import stubs,
and accepts unconditional direct calls to marked entries. Use a saved
project or GBF snapshot for this check. XML lacks the flag. Conditional
calls can still fall through and unresolved calls still need a continuation.

For unresolved branches, inspect indirect transfers and possible
alternate entries before considering @@. If there is too little room
for the entry jump, choose another function. If only relocation fails,
check whether the extension actually needs a callable original.

### Insufficient cleared space

Identify what failed to fit. A trampoline requires reachable executable
bytes. A string needs contiguous readable storage. Writable globals
need writable space. Check the largest range after alignment and reach
constraints. Total bytes freed can be misleading. See `recr --docs space`.

### Compiler or linker error

For PIE pointer tables, load-time relocations or a crash after a
successful build, see `recr --docs pie`.

Check the first source diagnostic and verify target flags and library
formats. A missing declaration, unresolved address and unsupported
relocation are different failures. Check the type, symbol availability
and target's addressing rules in that order. When comparing attempts,
keep the original binary, exact `.gbf` or XML, source and command.

## Warnings

Control diagnostics and distinguish uncertain matches from hard errors.

Recr enables these warnings by default.

- `-Wghidra-entry-point-mismatch` means the exported entry starts none
  of the function's body ranges. Codezip and recr both warn and preserve
  the fragments. Check the entry and body ranges in Ghidra.
- `-Winterior-control-flow` identifies a confirmed call or branch from
  outside a function to an address inside its body. Codezip and recr report
  the source, target and function. Both preserve the entire function during
  compaction even with `-Wno-interior-control-flow`.
- `-Woverlapping-functions` identifies intersecting function ranges that
  compaction preserves. Check the reported names and address ranges in
  Ghidra. Codezip also enables this warning by default.
- `-Woverlapping-segments` lists ELF `PT_LOAD` segments that map some of the
  same file bytes at different virtual addresses. Codezip and recr scan
  these segments for references and skip them entirely when reclaiming
  space. Other segments remain eligible. Recr rejects hooks and ELF header
  changes that would write to a skipped segment, even with `@@` or
  `-Wno-overlapping-segments`. Overlapping virtual ranges remain an error.
- `-Wnew-section` reports each added permission group with its section
  name, address and size. Use `-Werror=new-section` to reject growth.
- `-Wmissing-prototype` means recr trusts the hook's source prototype
  because Ghidra has none for that entry. Verify the calling convention,
  return type and arguments before running the patched binary.
- `-Wundefined-type` indicates an unsigned integer assumption for a
  Ghidra undefined type used by a hook or import. Check the actual ABI.
- `-Wparameter-storage` reports a known difference between a saved
  parameter location and the compiler ABI for a hook. See
  `recr --docs project` for the checks and their limits.
- `-Wghidra-label-name` reports a saved Ghidra data label omitted from
  the import header because its name is a C keyword such as `switch` or
  a known macro from `<stddef.h>` or `<stdint.h>` such as `NULL` or
  `SIZE_MAX`. For PE targets this includes MinGW macros. Use `--inspect`
  to check the address. To import the label,
  rename it in Ghidra and save the program. Silencing the warning keeps
  the declaration out of the header.
- `-Wraw-pie` identifies load-time fixups in raw builds of x86-64,
  AArch64 or RISC-V PIEs and shared objects. Prefer direct ELF input.
- `-Wreplacement-reference` identifies possible references into a
  body being reused. Recr can still use those bytes. Review each hit
  with `-v` before relying on the result.

Use `-WNAME` to enable a warning, `-Wno-NAME` to silence one and
`-Werror=NAME` to promote a specific warning. Individual settings
override group settings. See `recr --help` for the full list.

```sh
recr -v -Werror=replacement-reference ./program program.gbf hooks.re.c -o ./patched
```

`-Wall` enables the warning group. Recr forwards group flags such as
`-Wall` and `-Werror` to the compiler. A recr-level `-Werror` also makes
assembler and linker warnings fatal. Put compiler-only flags after `--`.
Silencing a warning changes the report, leaving any underlying uncertainty in place.
Confirmed references into reclaimed bytes still stop the build.

## Receipts and patch streams

Read space totals, inspect modified ranges and save replayable patches.

On success, the last line of stderr summarizes space by permission.
For example, this build placed 180 bytes in 1,024 available executable
bytes and four bytes in 64 available writable bytes.

```json
{"rw":{"freed":64,"used":4},"rx":{"freed":1024,"used":180}}
```

The JSON freed count measures available space **before** placement.
When an output grows, `added` counts bytes in the new section including
internal padding. It excludes file alignment and loader headers. The
`used` count includes payloads placed in both old and new space.
Use `-r receipt.yaml` for the remaining free ranges and modifications.
Addresses are virtual and lengths are in bytes. Free ranges include
permissions. Receipts describe placed ranges, excluding structural changes
such as new section headers. They contain no patch bytes.

```sh
recr ./program program.gbf hooks.re.c -o ./patched -r receipt.yaml -p changes.bin
```

`-p` or `--patchstream` saves changes to the original, including the
compaction rewrites needed for placement. The output binary is still
written. When a stream is requested the receipt records changed ranges
under modified and leaves freed empty.

Before building, recr checks that it can create or replace the binary
and each requested patch stream, and create or write the receipt.
It writes the files separately. If permissions change or the disk fills
up during the build, some files may already have been updated.

### Stream layout

The first section contains checksums and the second contains diffs.
Each record starts with a virtual address and byte count. These fields
are unsigned little-endian words, four bytes on 32-bit targets and
eight on 64-bit targets, even for big-endian images. An all-0xff address
word ends each section.

A checksum record then contains a four-byte little-endian CRC32 of the
original range. A diff record contains the replacement bytes. Before
writing anything, check both sections cover identical file-backed ranges
and verify every checksum against the original. Compare the replayed
file byte for byte with the patched output.

`--yolopatchstream FILE` writes only the legacy diff section and omits
the input checks. You can request both formats with different paths.

## Testing and reproducible builds

Track the exact .gbf used by each build, rebuild from source and compare behavior.

### Keep the original and the analysis together

Prefer a pinned `.gbf` for builds you need to reproduce or audit. Run
`recr --extract-gbf program@analysis.gpr program.gbf` once. Keep
`program.gbf` in version control with the hook source, or archive it
and record its location and SHA-256 with the build. A project selector
follows later saves. Keep extraction out of the build rule and refresh
the snapshot only when adopting a new save.

Keep the original binary and its checksum. Record the versions of recr,
Ghidra and the compiler, along with any flags. If the original binary
changes, analyze the new build and extract a matching snapshot.
If you use XML, preserve the exact export for each build.

```make
RECR ?= recr
PROGRAM ?= ./program

patched: $(PROGRAM) program.gbf hooks.re.c
	$(RECR) $(PROGRAM) program.gbf hooks.re.c -o $@ -r receipt.yaml
```

Use `--cold-cache` to rebuild in a fresh process
without saved compaction, SLEIGH or CUDA caches. It leaves the snapshot
unchanged. Use `--cuda` or `--vulkan` to require a particular backend. Add
`--cold-cache` for a fresh scan. Vulkan needs a Vulkan 1.1 compute driver
and loader. The shaders ship with recr and work offline. The default tries
CUDA and falls back to the CPU. MIPS and PowerPC default to CPU scans,
support `--vulkan` and reject `--cuda`.

### Exercise both old and new paths

Compare stdout, stderr and exit codes of the original and patched
program with the same inputs, environment and locale. For tools that
modify files, compare those files in isolated directories too.
Test the requested behavior separately against known results.

For a line counter, include empty input, blank lines, tabs, final lines
without a newline, pipes, files, multiple operands and invalid options.
Check option combinations, non-ASCII text and locale changes. Exercise
startup and shutdown as well as the code path that calls the hook.

Rebuild from the saved inputs in a clean directory. Repeat the checks
against that result. A successful build and a matching file size leave
behavior unverified.

## Saved projects and databases

Pin a .gbf with --extract-gbf for reproducible builds or follow the latest save.

If you only have the binary, run `recr --docs headless` for the commands
to create a project, import the image and extract a snapshot.

For live reverse engineering, agents should use a local Ghidra MCP
server. See `recr --docs mcp`. Save the program before reading it here.

### Choose a program

Use the name shown in Ghidra's project window. The part after the first
`@` names the project on disk. The following forms all work when the
program named `program` lives under `bin` and has a unique basename.

```sh
recr ./program program@analysis.gpr hooks.re.c
recr ./program bin/program@analysis.rep hooks.re.c
recr ./program "/bin/program@/work/My Project/analysis" hooks.re.c
```

Names are case-sensitive. For duplicate basenames, use the exact project
path. A leading slash selects from the root, so `/program@analysis.gpr`
selects only the root entry. For a program name containing `@`, use XML.
With a raw manifest, keep the binary and mappings in YAML and omit its
function records. For example, run
`recr firmware.yaml firmware.bin@analysis.gpr hooks.re.c`.

### What gets read

Save the program first. Recr reads the local version 1 project index and
journal under `.rep/idata`, checks the selected item's properties and opens
the highest numbered `db.N.gbf`. Timestamps, undo files and recovery files
do not select a version. Recr never starts Ghidra or Java for this input,
locks the project or saves changes. Avoid saving concurrently with a build.
Unsaved edits and a remote server's newer versions are invisible.

### Extract a standalone database

Save the program in Ghidra and wait for the save to finish. Choose a
destination outside the project. The following commands copy the latest
saved database and use that exact file for each build step.

```sh
recr --extract-gbf bin/program@analysis.gpr program.gbf
recr --template ./program program.gbf min_int -o api.h
recr --plan ./program program.gbf hooks.re.c
recr ./program program.gbf hooks.re.c -o ./patched
```

You can also specify the destination with `-o program.gbf`. Extraction
copies the database byte for byte and replaces an existing destination
only after the copy completes. It needs no original binary or hook
source. Keep the `.gbf` extension so recr recognizes the file as input.

Recr reads a standalone `.gbf` without consulting the project. It uses
the same cross-references, thunk links and parameter locations as the
saved program. For raw firmware, use
`recr firmware.yaml firmware.gbf hooks.re.c -o patched.bin`.

The input file must match the executable SHA-256 recorded at import. If
the check fails, find the exact original file or analyze the intended build.
The digest identifies the input file. It cannot detect manual edits to
program memory inside Ghidra. Check the memory map and any edits yourself.

### Thunks and parameter locations

If `alias` forwards through a second thunk to `body`, a hook on `alias`
patches `body`. Calls that enter `body` directly also reach the hook.
Calling the original through an unambiguous alias from the extension uses
the same trampoline. Two hooks on the same body conflict. External symbols
have no local body, so import hooks still require a suitable local stub.

When Ghidra saves an explicit register or stack slot for a scalar or pointer
parameter, recr compares it with the expected location for the compiler's
target ABI. For example, a first integer parameter in RSI instead of RDI
on System V AMD64 triggers `-Wparameter-storage`. Check the prototype,
calling convention and compiler flags. Use `-Werror=parameter-storage` to
stop on a mismatch.

Ghidra often leaves dynamic storage unassigned. Recr skips unknown
locations and layouts it cannot model, including compound storage.
Silencing the warning does not enable unsupported custom storage.

### Cross-references and free space

Recr combines the saved database's incoming references with its binary
scan. Either can keep a function live. A saved reference to an interior
address also protects the function from outlining. A destination whose
source is unavailable stays protected. The database can therefore leave
less free space than an XML export of the same program.

Local direct jumps still protect the hook entry window. They disappear
with a fully replaced body when all references to that destination are
proven local jumps. Other references can prevent reclaiming the body.
Raw manifest free ranges must avoid saved reference destinations and
referenced functions.

### If a declaration or hook is missing

Inspect the function and callers in Ghidra or through a trusted Ghidra
MCP server. Check the ABI and use **Commit Params/Return** for inferred
signatures, then save. If you use a snapshot, rerun `--extract-gbf`
to include the corrections. Use `--template` with an exact name to check
the available C declaration. See `recr --docs template` for committing
signatures in bulk and supplying missing prototypes from a hook file.

The reader supports local programs saved by Ghidra 11.0 through 12.2.
It expects ordinary RAM addresses and checks table versions before use.
Newer releases may work if they retain the same formats. Recr skips
declarations with custom parameter storage or a by-value layout or
calling convention it cannot translate.
Review the diagnostic and the references in Ghidra before changing a hook.

For unsupported schemas, packed projects, server-only programs or missing
digest metadata, export XML from the reviewed project as described in
`recr --docs ghidra`. Keep the exact XML used for the build.

## Template headers

Generate a C header from imports and optionally supply missing hook prototypes from .re.c files.

```sh
recr --template ./program program.gbf -o api.h
recr --template ./program program.gbf min_int 'global_*' -o selected.h
recr --template ./program program.gbf hooks.re.c min_int -o selected.h
recr --template ./program program.gbf network.re.c logging.re.c 'net_*' -o api.h
recr --template firmware.yaml original counter -o firmware.h
```

### How recr chooses declarations

Recr matches symbols in the saved program, snapshot or XML to the input
image and translates usable types into C. A raw manifest can also supply
declarations directly. With no source file or filters, the header contains
all unambiguous imports, including data. For example, a saved prototype
can produce `extern int min_int(int, int);`.

Supply case-sensitive names or shell patterns after the inputs. Quote
patterns so the shell leaves them intact. Use the final component of a
qualified symbol. Each filter must match a usable declaration. Overlapping
matches appear once. Filters preserve import declaration order. If a raw
symbol uses an earlier declaration in `sizeof`, include both symbols in the
selection. Recr appends missing prototypes from the source in declaration order.
A failed selection leaves an existing header untouched.
Recr reports all unmatched filters together. For a broad filter it shows
up to five matching names and why their declarations were unavailable.
Use `recr --docs inspect` to look up symbols even when they have no
usable declaration. Multiple candidate addresses
mean the name is ambiguous. Conflicting declarations can occur even when
the address is unique.
Omit `-o` to append `.h` to the binary's filename. For a raw manifest
this uses the referenced binary.

### Why a function can be missing

The Decompiler can infer parameters and a return type while displaying a
function. Saving the program alone can leave that guess uncommitted.
Recr reads the recorded types on disk and does not run the decompiler.
First check that Ghidra defined a function at the right entry and that
the name matches. Committing types cannot create a missing function.

If recr reports a unique address and a missing prototype, choose how you
want to use the function.

- **Call it from another hook.** Verify the ABI and put a matching
  declaration such as `extern int min_int(int, int);` in your `.re.c` file.
  Omit that name from the template filters. Recr can resolve the call
  using the exported address.
- **Generate a hook template.** Put the prototype on `@min_int` and pass
  the hook file before the filters as shown below.

To generate the declaration from Ghidra alone, commit the prototype.

- **One function.** Check the signature against its callers, then
  right-click in the Decompiler and choose **Commit Params/Return**.
  Edit the signature if the inferred types are wrong.
- **Whole program.** After correcting function boundaries and applying
  known library types, clear any selection and run **Analysis → One Shot →
  Decompiler Parameter ID**. This built-in analyzer follows the call tree
  and commits inferred signatures. Work on a copy and review important
  entries. A bad guess can propagate to callers and become fixed in the
  database. See [Ghidra’s analyzer guide](https://ghidra.re/ghidra_docs/GhidraClass/Advanced/improvingDisassemblyAndDecompilation.pdf#page=36).

Save the program. A project selector reads the latest save. For a pinned
input, extract a fresh snapshot or export the XML again, then check the
declaration without supplying a hook file.

```sh
recr --extract-gbf program@analysis.gpr program.gbf
recr --template ./program program.gbf min_int -o selected.h
```

### Supply a missing prototype from a hook

If you know the original ABI, put the hook in `hooks.re.c`. The header
can be generated before the first build, even if the source includes it.

```c
#include "selected.h"

int @min_int(int a, int b)
{
    return min_int(a, b) + 1;
}
```

```sh
recr --template ./program program.gbf hooks.re.c min_int -o selected.h
recr --plan ./program program.gbf hooks.re.c
```

Pass all `.re.c` files before any filters. For selected `@` and `@@` hooks,
recr uses the original entry's prototype when available. If it is missing,
recr warns with `-Wmissing-prototype` and copies the hook signature under
the original name, here `extern int min_int(int a, int b);`. Check the
return type, arguments and calling convention against the binary.
Use `-Werror=missing-prototype` to require a recorded prototype.
Unsupported signatures still fail. A raw manifest used alone still needs
its own hook declarations. Recr does not copy ordinary `extern`
declarations from the source into the template.

For a split function, the entry range must contain the entire first
instruction. Recr checks this even when you supply an `@` or `@@` hook,
including for each function in a saved thunk chain. If the instruction
crosses the range boundary, check the function body in Ghidra against
the binary, save any corrections and refresh your XML or snapshot.

Template generation reads the listed files in order without running the
C preprocessor. It cannot see declarations in included headers.
Write each marked prototype separately and use `(void)` for no parameters.
Recr uses the first usable declaration of each inferred hook, even if a
later definition spells the signature differently. Keep declarations
consistent across conditional branches.
Keep one definition per inferred hook, even across `#if` branches.
Make any required typedefs, tags and macros visible before including the
header. For an inline definition such as
`enum State { off, on } @state(void)`, the template uses
`extern enum State state(void);`. Give anonymous return types a tag or
a separate typedef when generating a header. Recr does not copy function
bodies or local type definitions into it. Regenerate it after changing
signatures or inputs. Use `--plan` to check C types, hook entry safety
and placement.

## Build plans

Check real compilation and placement, including space limits, before writing outputs.

```sh
recr --plan ./program program.gbf hooks.re.c > plan.json
recr --plan ./program program.gbf hooks.re.c -- -Os
recr --plan firmware.yaml hooks.re.c --codezipless
```

Pass the same inputs, compiler flags and placement options you will use
for the build. Recr runs the compiler and the normal checks, including
compaction when enabled. It uses temporary files and normal caches. It
leaves the destination binary, receipt and patch streams untouched.
Remove `--plan` to run the build and write those files.

Read JSON from stdout and diagnostics from stderr. Addresses and sizes
are integers in bytes. Check the exit status before using the result.
Use `--requirements` first if you still need to identify free space.

- `success` indicates that placement and the requested build checks passed.
- `hooks` gives the resolved entries, instruction states, original
  references and jump ranges. Compare these with your function table.
  For multi-file builds, `--plan` and `--requirements` also report
  `source` for each hook defined in a supplied translation unit.
  A valid address can still have the wrong name in a manifest.
- `requirements` summarizes the unplaced extension by permission.
  See `recr --docs requirements` for field definitions.
- `sections` lists compiled sizes, alignments, permissions and, on success,
  the addresses and sizes of the fragments placed.
- `space` groups available bytes by permission. Compare each section with
  `largest`, the largest individual free range before placement. A large
  total can still fail because of alignment or branch reach.
- `trampolines` gives sizes and assigned addresses for originals referenced
  by the compiled extension.
- `replacements` lists the reusable portions of fully replaced functions.

On failure a partial plan shows how far the build reached. Input and
option errors can occur before a plan exists. A successful plan cannot
verify runtime behavior. Test the finished program separately.

## MCP for agents

Use a local Ghidra MCP server for reverse engineering, then save the program for recr.

**Check your MCP client's configured servers and search its tools for
Ghidra before writing a script.** Reuse a trusted local server if one
is available. If you need to set one up, we recommend
[bethington/ghidra-mcp v7.2.0](https://github.com/bethington/ghidra-mcp/releases/tag/v7.2.0)
for Ghidra 12.2. It supports GUI and headless analysis, including
defining missing functions, correcting prototypes and saving the program.
Recr itself reads saved files offline.

### Connect to a local server

Choose one setup. Work on a copy when an upgrade or analysis edits could
change a shared project.

- **Desktop with Ghidra 12.2 and JDK 25.** Download the extension ZIP and
  bridge wheel from the same release. In the project window, install the
  ZIP via **File → Install Extensions**. Restart Ghidra and enable
  **GhidraMCPPlugin** in that window under **File → Configure → Utility →
  Configure**. Save the tool configuration when prompted on exit.
  Open the program in Ghidra.
  Run `uv tool install ./ghidra_mcp_bridge-7.2.0-py3-none-any.whl`.
  Register the absolute path returned by `command -v bridge-mcp-ghidra`
  as your MCP client's stdio command. The extension must match the exact
  Ghidra version. See the [installation guide](https://github.com/bethington/ghidra-mcp/blob/v7.2.0/docs/INSTALL_GUI.md).
- **Headless.** Follow the [Docker guide](https://github.com/bethington/ghidra-mcp/blob/v7.2.0/docker/README.md)
  for the same release. Before starting Compose, bind both published
  ports to `127.0.0.1`, mount the binary directory read-only and share
  a writable project directory with recr. Keep the `.gpr` and its
  `.rep` directory together. Connect the MCP client to
  `http://127.0.0.1:8081/mcp` using Streamable HTTP with the stack's
  `GHIDRA_MCP_AUTH_TOKEN` as a bearer token. Port 8089 serves the Ghidra
  API. Use `open_project` and `open_program` for an existing project or
  `create_project` and `import_file` for a fresh import. Use container
  paths in these tools and host paths in recr.

### Verify the target and save the analysis

1. Reconnect the client. Use `list_open_programs` and `get_metadata` to
   confirm the program and image base. If a tool is missing, try
   `search_tools` and `load_tool_group` before assuming it is unavailable.
2. Let analysis finish. Use `find_functions` to narrow the search. Call
   `get_functions` with `fields=decompiled_code,signature,callers,xrefs`
   for the candidates. Check the signature against the callers.
   A name like `FUN_00104ae0` works directly in a hook. If only the
   prototype is missing, verify the ABI and supply it in the marked C
   definition. See `recr --docs template`.
3. If a function really is missing, verify its entry and extent before
   using `create_function`. Use `set_function_prototype` for a verified
   signature. Review changes and run `save_program`. Wait for the save to
   finish before extracting a snapshot.

For example, after saving `program` in `analysis.gpr` with a confirmed
prototype for `min_int`, check what recr can read.

```sh
recr --extract-gbf program@analysis.gpr program.gbf
recr --inspect ./program program.gbf min_int
recr --template ./program program.gbf min_int -o api.h
```

An older snapshot can still match the binary's SHA-256. Extract again
after adopting edits. If MCP is unavailable, use Ghidra's CodeBrowser
or `analyzeHeadless` and follow the same save and extraction steps.

## Inspect symbols

Use --inspect to check exported symbols, hook entries and interior instruction boundaries.

For an ELF or PE image, supply analysis metadata between the binary and
the first query. Use a `.gbf` snapshot, a saved program selected with
`PROGRAM@PROJECT.gpr`, or a Ghidra XML export. A raw YAML manifest can
supply its own symbols and functions.

```sh
recr --inspect ./program program.gbf 0x4ae0 main read 'global_*'
recr --inspect ./program program@analysis.gpr min_int --json
recr --inspect ./program functions.xml min_int
recr --inspect firmware.yaml original counter
```

After a raw manifest, `--inspect` and `--template` treat the next argument
as metadata only if it names an existing `.xml` or `.gbf` file or selects
a project with a `.gpr` marker or a saved project index. For example,
`recr --inspect firmware.yaml read.xml` looks up the symbol `read.xml`
when there is no such file in the working directory.

Supply one or more case-sensitive names, quoted shell patterns or exact
addresses in decimal or `0x` hexadecimal. Use the final component of a
qualified name. Each glob shows up to 50 matches in name and address
order and reports how many were omitted. Exact queries have no such limit.

Use ELF link-time, PE preferred or raw mapped addresses. For example,
if Ghidra loaded a zero-based PIE at `0x100000`, query `0x4ae0` for
Ghidra's `0x104ae0`. See `recr --docs pie`.

### Look inside a function

An exact export takes precedence. If a numeric query has no exact match
but falls inside a function, the table shows the function name and byte
offset from its entry, such as `summarize+0x4c`. The hook column stays
empty. Query the entry itself to check a C hook.

Recr decodes the containing body to check whether the address starts an
instruction. A MIPS branch and its delay slot form one instruction for
this check. Split functions own only their declared ranges. A fragment
before the entry has a negative offset. Overlapping owners appear on
separate rows with an unknown boundary.

An instruction boundary alone cannot establish whether a direct patch
fits. For ELF and raw images, use `--plan` with your `.re.s` source to
check displaced bytes, references and placement. See `recr --docs assembly`.

### Read the table

- **Name and kind** identify a function, a verified PLT entry, another
  symbol, an interior address or an absent match. A label alone cannot define a hook.
  If a name is absent, check the selected save and refresh stale
  snapshots before editing Ghidra. Generated function names work as-is.
- **Address and Ghidra** show the address used by recr and its counterpart
  in Ghidra. A standalone raw manifest has no Ghidra column value.
  A separate target identifies the body reached through a saved thunk.
  Each body range includes its start and excludes its end.
- **Hook** shows `@` when the ordinary entry checks pass. `@@` means
  only the forced checks passed. Review the reason and all paths into
  the entry window before using an override. An ambiguous name can
  require an explicit `--hook-entry` as well. A dash means no passing
  hook was found. See `recr --docs hooks`.
- **Prototype** can be missing even for a passing entry. Verify the ABI
  and write a matching marked definition or commit the type in Ghidra.
  Unsupported prototypes and missing raw manifest declarations block
  hooking. See `recr --docs template` for import declarations.

Inspection checks each candidate independently. It skips hook compilation,
compaction, trampoline placement and output generation. Reference scans
can still build and cache optional CUDA or RISC-V helpers. Use `--template`
for a reusable header and `--plan` to check the actual combination of
hooks, compiler flags, references and available space.

### Use JSON in an agent or script

Add `--json` to write one object to stdout. It identifies the binary and
metadata file, lists `entries` in query order and records omitted counts
by pattern in `omitted`. Addresses are integers. Each entry includes its
`query`, `name`, `kind`, `address`, `ghidra_address`, resolved `target`
and `ranges`. Check `declaration` and `import_error` for ordinary imports.
For a hook, check `prototype`, `hook_declaration`, `hook`, `hook_entry`
and the half-open patch `window`. Fields without a value are null or
empty. Each populated `normal_error` or `forced_error` provides a short
`reason` and the full `diagnostic`.

An `interior` row keeps the queried `address` and reports the containing
function in `owner`, the signed byte `offset` from its entry and the
body `ranges`. The `name` field is empty. `instruction_boundary` is true
at a decoded instruction start, false inside an instruction and null
when the boundary is unknown. In that case `boundary_error` explains why.

A successful report exits zero even when individual queries are absent
or rejected. Check each result. Invalid inputs or options fail the
command and write diagnostics to stderr.

## Storage requirements

Measure compiled sections, original trampolines and branch reach before choosing space.

```sh
recr --requirements firmware.yaml hooks.re.c
recr --requirements ./program program.gbf hooks.re.c -- -Os
```

Use the same inputs, compiler flags and extra objects as the build. A raw
manifest needs the image map and function metadata. You can omit `freed`
even with `--codezipless`. If you supply free ranges, recr still validates
the declarations. Output, receipt and patch stream files stay untouched.

Recr checks the hook entries, compiles the extension, resolves imports
and calculates the trampoline windows. It stops before compaction, growth
or placement. A zero exit status and `success: true` mean that measurement
finished. Run `--plan` to check whether everything actually fits.

### Read the JSON

- `requirements` groups the payload by required permissions. Each group
  reports `size` in bytes including any trampolines, `largest` for the
  largest intact section or trampoline, and `alignment` for the strictest
  alignment in the group. Count zero-initialized storage as writable data.
- `sections` gives each section's name, size, permissions, compiler
  `alignment` and effective `placement_alignment` for intact placement.
- `hooks` gives each `name`, resolved function `entry`, actual jump site
  `patch_address` and instruction `state` (`arm` or `thumb` for 32-bit
  ARM, otherwise the ISA name). `calls_original` means the compiled
  extension references the original, including by address or alias.
  `destination_bounds` applies to the hook symbol at `offset` in its
  compiled `section`. A preserved landing pad or PowerPC64 TOC setup
  can move the jump site past the exported entry.
- `trampolines` lists only the originals the extension needs. Recr first
  searches within `bounds` for starts satisfying
  `start % alignment == residue`. It can try a fallback within return
  jump reach if no such candidate exists. Every placement must pass the
  relocation checks. The trampoline size includes the return jump.

Addresses are integer virtual addresses. Bounds are inclusive and express
branch constraints. Instruction alignment, other relocations and available
mappings can further restrict placement. The totals exclude in-place entry
patches, placement padding, bridges between split fragments, image growth
overhead and PE loader tables. Splittable sections can sometimes fit in
smaller pieces. The totals describe demand before any space is reclaimed.

The report goes to stdout and diagnostics go to stderr. On failure the
report can be partial. Invalid inputs can fail before a report exists.

## ARM workflow

Use a standalone raw manifest to hook ARM and Thumb code in one build.

### Map the image

This example assumes a little-endian ARMv7-A image loaded at `0x8000000`,
two verified function extents and a verified executable gap. Replace the
addresses and lengths with measurements from your image. Save this as
`firmware.yaml`.

```yaml
binary: firmware.bin
isa: armv7a
arm: {float_abi: soft}
regions:
  - {start_address: 0x8000000, file_offset: 0, length: 0x1000, permissions: rx}
entry_points: [0x8000000, 0x8000011]
functions:
  adjust:
    start_address: 0x8000000
    length: 8
    state: arm
    declaration: "extern int adjust(int value);"
  scale:
    start_address: 0x8000010
    length: 4
    state: thumb
    declaration: "extern int scale(int value);"
freed:
  - {address: 0x8000800, length: 0x800, permissions: rx}
```

- Keep the YAML `isa: armv7a` for mixed code. Omit the CLI `--isa`
  override. Supply `state` on every function, including imported helpers.
  Use word-aligned ARM entries and even Thumb code addresses. Exclude
  literal pools from function extents.
- List external entries such as reset and interrupt handlers in
  `entry_points`. A Thumb pointer may carry bit zero, as in `0x8000011`
  above. Its code address is `0x8000010`. Every listed entry in a mixed
  image needs state coverage. If recr flags a reset entry, verify the
  function at that address and add its record or supply Ghidra TMode
  coverage. An entry point alone does not declare instruction state.
- For Thumb-only Cortex-M firmware, use the matching profile such as
  `isa: cortex_m3` and omit per-function states. Match the float ABI to
  the firmware. See `recr --docs compilers` for the supported profiles.
- With a Ghidra export, omit `functions` and provide TMode ranges for
  mixed code. See `recr --docs raw` for generic ARM language defaults.

### Measure, place and verify

Save the two hooks as `hooks.re.c`. The first wraps the original and
the second replaces it.

```c
int @adjust(int value) { return adjust(value) + 1; }
int @scale(int value) { return value * 2; }
```

```sh
recr --requirements firmware.yaml hooks.re.c
recr --plan --codezipless firmware.yaml hooks.re.c
recr --codezipless firmware.yaml hooks.re.c -o patched -r receipt.yaml
```

1. If you have yet to identify space, omit `freed` for the first command.
   Compare `requirements` with the runtime memory map. Check permissions
   and references before adding ranges. Fill bytes can cover live RAM.
2. Run the plan with verified ranges. Check each hook name against its
   entry and state. Here only `adjust` needs a trampoline.
3. Build, then compare original and patched behavior on the target or
   emulator. Exercise both states, unchanged paths and error responses.
