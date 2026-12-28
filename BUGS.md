# Commit review

Reviewed all 138 commits in `git rev-list --reverse 5f48eb8e` order. Entries use that numbering and cite line numbers at the reviewed HEAD.

Each finding must have been introduced by the named commit and still be present at HEAD `5f48eb8e2988264749d1421c35b91fe4f6e0b111`. Commits 1–6 changed only documentation.

## Recommended fix order

The numbers refer to commits in the review below. A number appears more than
once when its findings have different priorities. The ranking weighs the
consequence of a successful run, the conditions needed to trigger it, and how
far the reported reproduction went. Trigger frequency in real builds is unknown.

**Addressed since the review** · #8, #9, #13, #15, #16, #17 (reference collection), #18, #19, #21, #24, #27, #29, #35, #40, #41, #42, #44, #47, #52, #53, #54, #68, #69, #71 (compiler arguments), #74, #76, #78, #80, #81, #82, #91, #92, #94, #99, #101, #105, #112, #115, #118, #121, #122, #126, #128, #130, #131, #132 and #137.
The usability gateway joins each event's `data:` lines before reading token
counts and costs while forwarding each line unchanged.
Vulkan resolves overlapping mappings once and uses binary search to find
the spans that intersect each staging window.
Recr derives missing original types from the hook in scope, including
inline enum definitions. Templates recognize parenthesized hook names.
Saved labels use the decoded RAM address to find their data type across absolute and image-relative encodings.
Recr reports the Ghidra project path when it cannot resolve a home directory.
Raw inspection and template generation check for an existing export file
or Ghidra project before consuming the first symbol argument as metadata.
Inspection indexes requested addresses in one pass and looks up exact names directly.
The parameter storage check counts equivalent i386 `long long` spellings as eight bytes.
Codezip honors `report_space=True` with an in-memory receipt.
RISC-V call analysis sorts new destinations once and uses binary search
to find functions with new interior entries.
Recr computes function overlaps once and uses binary search to find
references and exported labels inside each replacement body.
Reference diagnostics reuse a lazily built interval tree for source owners
and a set of split-function entries.
The sample export uses a fresh Ghidra project, handles paths with spaces
and checks the new XML and referenced bytes before replacing the previous files.
PowerPC accepts both hint values on `lwarx` and, on PPC64, `ldarx`.
Template headers preserve import declaration order and append missing hook
prototypes in source order.
The outliner scores contiguous subsets by index and constructs only the
winning replacement. Link liveness includes successor blocks.
When function endings diverge, the outliner continues searching each
subgroup and compares their combined savings with the shorter shared ending.
The end-to-end runner verifies the SHA-256 of cached Ghidra XML before reuse.
The XML parser skips external entries before checking switch label bodies.
Ghidra functions with mismatched entries are skipped with a warning.
Split sizes include all fragments and exclude gaps. Unsupported XML encodings
follow the normal parser error path.
Compaction preserves overlapping functions. x86 decoding enforces the 15-byte limit and includes
the XBEGIN abort edge. AMD64 calls now include R10 as a possible static
chain input. x86-64 keeps EIP-relative LEA in place and rejects
outline sites exposed to escaped stack addresses. Codezip requires separate
binary and receipt destinations. Both tools reject overlapping ELF load
segments in virtual memory. Permission lookups use binary search to find
the mappings that intersect each extent and preserve their original order.
Recr checks output destinations before building
and skips expired patch ranges as it walks the segments. Output writes
remain separate, so a later I/O failure can still leave partial results.
Recr discovers hooks after preprocessing
and rejects conflicting active markers for the same name.
Compiler diagnostics restore hook markers and map columns and carets
back to matching source tokens. XML imports and
hooks use the entry's formal prototype and honor explicit non-root typedefs
that share a Ghidra scalar name. Raw RISC-V targets distinguish compressed
extensions from names such as `zicsr`. RV64 absolute `HI20` relocations
accept high addresses representable by a sign-extended LUI and a signed low immediate.
The uplifter uses binary search to check each function extent against sorted
fallthrough targets and merged protected ranges. Reference scans retain the
original range boundaries.
Codezip validates the selected decoder
against the ELF header. x86-64 outlining excludes shadow stack instructions
and functions with MOV to SS. FNSTENV in executable code pins x87 instructions.
Outgoing references (#17) are deduplicated in discovery order using a dictionary.
Duplicate entry handling is WONTFIX because compaction warns about overlaps
and keeps those functions intact.
In-place binary output (#23) is intentional.
Both #20 cases are deferred for the compiler-generated code use case.

### P0 · Block release

All release blockers from this review have been addressed. The ELF32
regression for #78 confirmed that compaction freed a live function reached
through the second LEA. The fixed scanner keeps it live.

### P1 · Address next

All P1 findings from this review have been addressed.

### P2 · Schedule after rewrite and output risks

All P2 findings from this review have been addressed or closed.

### P3 · Backlog

All P3 findings from this review have been addressed or closed.

## Findings

### #7 · WONTFIX · `079cac9` · Equality recurses through IR ownership

In `ir.py:129–160` the generated dataclass equality follows both `Function.basic_blocks` and `BasicBlock.containing_function`. For a function with a block pointing back to its owner, `function == copy.deepcopy(function)` raises `RecursionError` on both revisions. No CLI trigger was identified.

### #8 · `3a15f47` · Ghidra sample export can skip a rebuild or fail on paths with spaces

- `test/Makefile:23–24,44–52` reuses a fixed project. If a previous run left a project containing `sample`, Ghidra skips the conflicting import by default. `-deleteProject` only deletes newly created projects. A stale XML file can survive. This follows from Ghidra's headless import rules. An interrupted export was not simulated.
- The recipe expands paths unquoted. `make -n -C test ghidra-xml GHIDRA_HOME='/opt/Ghidra Suite'` shows a command that tries to execute `/opt/Ghidra`. Project and checkout paths with spaces also split.

### #9 · `b82993d` · Ghidra XML can inflate function extents and leak parser exceptions

- With `ENTRY_POINT="1000"` and one `ADDRESS_RANGE` from `1010` to `1011`, `parsers/ghidra_xml.py:321–339` warns but returns an 18-byte function. The first 16 bytes lie outside its declared body. If it qualifies for removal, `optimizers/function_remover.py:43` reports the entire length as free. The parser result was reproduced. No binary was rewritten.
- At `parsers/ghidra_xml.py:30–36,53–55`, XML declarations with `encoding="nonesuch"` or `encoding="shift_jis"` raise `LookupError` or `ValueError`, respectively. These bypass the expected `False` from `is_supported()` and `ParseError` from `parse()`. Both cases reproduced on the introducing commit and HEAD.

### #11 · WONTFIX · `c95a923` · Malformed ELF program header offset produces a traceback

Setting ELF64 `e_phoff` to `0xffffffffffffffff` in an in-memory copy of `/bin/true` raises `OverflowError` during segment iteration on both revisions. It escapes `binary/elf.py:63,98` and the CLI handler at `codezip.py:613`.

### #13 · `3a68d90` · x86-64 decoder misses a relative operand, a branch and the instruction length limit

- **Relocation changes an address.** For `67 48 8d 05 55 00 00 00` at `0x1000`, long-mode LEA uses EIP and computes `0x105d`. The displacement finder misses it (`isa/sleigher/sla.py:2119–2131`), so `reassemble` leaves the bytes unchanged at `0x2000`, computing `0x205d` (`isa/sleigher/sleigher.py:77–96`). On HEAD both `is_outlinable` and `can_encode` accept the move.
- **XBEGIN is classified as arithmetic.** At `0x1000`, `c7 f8 55 00 00 00` falls through to `0x1006` on success and branches to `0x105b` on abort. The classification at `isa/sleigher/sla.py:2079–2094` survives in HEAD, where the decoder reports only fallthrough. The x86-64 outliner separately excludes XBEGIN.
- **Overlong instructions decode.** The direct SLEIGH parser accepts fifteen `66` prefixes followed by `90` as a 16-byte NOP (`isa/sleigher/sleigher.py:54–59`). The architectural maximum is 15 bytes. This concerns callers supplying at least 16 bytes.

### #15 · `79443c1` · Outlining can change observable x86-64 state

The x86-64 checks at `isa/x86_64/isa.py:465–485` accept all three examples on both revisions. In-memory HEAD checks outlined copies at `0x1000`, `0x1100` and `0x1200` to `0x3000`. Effects inferred from instruction semantics were not run natively.

- `d9e8 d937 8b470c 48894720 48894728 ddd8 c3` uses FLD1 and FNSTENV to expose the x87 instruction pointer. Reading `[rdi+12]` now gives the shared FLD1 address for all three functions.
- With CET shadow stacks enabled, `f3480f1ec8 488907 48894708 48894710 c3` reads the shadow stack pointer using RDSSPQ and stores it. The extra outline call moves that pointer down eight bytes, changing the stored values.
- In `8cd0 48890f 48894f08 48894f10 8ed0 4889e0 c3`, MOV SS protects the next instruction from interrupts. The outlined body ended in `8ed0 c3`, so RET takes the place of MOV RAX,RSP in that protected window. The x86-32 backend already excludes this case.

### #16 · `b8a39d3` · The x86-64 flow list omits the XBEGIN abort edge

Building on the classification in #13, this commit introduced an incorrect `flows_to` list. At `0x1000`, `c7 f8 10 00 00 00` resolves an abort target of `0x1016` but reports only `0x1006` (`isa/sleigher/sla.py:2195,2231`). Reference scans can therefore miss abort-only targets. The test expectation at `test/isa/test_intel_manual.py:76` also assumes fallthrough only.

### #17 · `405aef7` · Duplicate function entries change reclaimed space with input order

- **Duplicate function entries · WONTFIX.** `uplifter.py:136` overwrites a function at the same entry. With `75 01 c3 c3` at `0x1000`, both 3-byte and 4-byte declarations lift. Reversing their order changes the retained extent on both revisions. HEAD's in-memory pipeline succeeds and reports either 3 or 4 free bytes.
- **Quadratic reference collection.** Each new outbound reference triggers a linear list search (`uplifter.py:379–381,469–472`). Synthetic flow recovery with 1,000, 2,000 and 4,000 indirect calls took about 0.04, 0.16 and 0.66 CPU seconds, respectively, on both revisions.

### #18 · `ad52216` · AMD64 call dependencies omit the nested function static chain

GCC can pass captured state to a nested function in R10. An `-O1` example emitted `movq %rsp, %r10` before a call whose callee reads `(%r10)`. The argument model at `isa/sleigher/sla.py:266–278` omits R10. HEAD lists the register only as modified. The observed effect is inaccurate IR. No miscompilation was demonstrated.

### #19 · `b052f8f` · Codezip accepts a decoder that disagrees with the ELF machine

The pipeline uses the export or `--isa` override at `codezip.py:243`. For example, a RISC-V ELF paired with an x86-64 export bypasses the machine checks at `codezip.py:293–305`. Bytes that decode as x86-64 then receive the wrong control-flow analysis. Verified by tracing the code. The original unchecked dispatch predates the later RISC-V backend.

### #20 · `29b1610` · Two live targets can be reported as free

- **Call to the next instruction.** With the caller missing from metadata, `e8 00 00 00 00 90 eb fe` at `0x401000` calls `0x401005`. The filter introduced at `uplifter.py:112–116` now lives at `isa/isa.py:40`. It drops the call because its target equals the return address. HEAD freed the three target bytes in memory.
- **RIP-relative address followed by an indirect call.** At `0x401000`, `48 8d 05 03 00 00 00 ff d0 c3 c3` computes and calls `0x40100a`. HEAD found no reference and freed the target in memory. The original scanner missed these operands. The later scan at `isa/x86_64/isa.py:427` still excludes raw and fixed-address ELF images.

### #21 · `8f178df` · Removing one function can erase another function's entry

In a fixed-address x86-64 ELF, declare `90 c3` at `0x401000` as `outer` and its last byte as `inner`. Put a pointer to `0x401001` immediately afterwards and the ELF entry elsewhere. Both revisions recover the pointer to `inner` but mark both bytes of `outer` free (`optimizers/function_remover.py:36–45`). The original pipeline stopped there as designed. HEAD wrote `ff ff`. The overlap checks at `codezip.py:271–278,340–343` do not cover this target.

### #23 · `f49682f` · Intentional in-place output

Passing the source binary itself to `-o` requests in-place compaction. This is supported behavior.

### #24 · `705303d` · A receipt can replace the output binary

On both reviewed revisions, using the same destination for `-o` and `--receipt` returned success and left only YAML. Codezip wrote the receipt after the binary without checking for a collision (`codezip.py:574–584`).

### #25 · WONTFIX · `acfebe3` · The end-to-end verifier accepts a range extending outside the mapping

With a single 56-byte PT_LOAD at `0x401000` and more bytes in the file, claim two freed bytes at `0x401037` and fill both corresponding file bytes with `ff`. Both versions of `_verify_codezipped` counted two verified bytes. Only the first is mapped. The check at `test/e2e/run_e2e.py:745–755` translates the first address and checks the remaining length against the file size.

### #27 · `2c747a7` · Cached ELF segment selection depends on read order

With synthetic segments mapping `ABCDE` at 100 and `abcde` at 103, single-byte reads at 103, 107 and 103 returned `D`, `e` and `a` on both revisions. The image never changed. The last-segment shortcut bypasses the normal first-match rule in the overlap (`binary/elf.py:229–236`). Writes use the same lookup.

### #29 · `2962ee6` · The Ghidra export cache accepts a changed XML file

After a simulated successful export, replacing the XML with the text `unrelated` still produced a cache hit on both revisions. The key covers inputs but the cached file itself only has to exist (`test/e2e/run_e2e.py:609–618`). A stale, parseable export could silently change the workload. This check used a stub exporter.

### #30 · WONTFIX · `a2601ad` · Mutation sampling can loop forever on overlapping file ranges

`test/e2e/mutation_check.py:94–124,145–164` sums PT_LOAD sizes but selects distinct file offsets. With ranges [0, 2) and [1, 3), four flips pass the size check even though only three offsets exist. A bounded random generator stopped both revisions after 1,000 draws with the loop still running.

### #35 · `6dcce93` · An alias created before the outline window hides a live red-zone value

For `4889e2 48897c24f8 48894708 48894710 48894718 488b42f8 c3`, the function copies RSP to RDX, saves RDI at [RSP-8], performs three stores, then returns the saved value through [RDX-8]. The prefix walk tracks stack depth but misses the alias (`isa/x86_64/isa.py:864–885,1215–1250`).

With three copies varying the alias and saved registers (RDX/RDI, RCX/RSI, R8/R9), the parent commit kept the functions intact. Both #35 and HEAD replaced the three common stores at `0x1008` with a call to `0x3000`. Its return address overwrites the saved value. Verified the emitted bytes in memory, without native execution.

### #39 · WONTFIX · `8eb1435` · Duplicate YAML merge keys silently replace function metadata

Two `<<` keys in the same function record bypass duplicate detection (`parsers/yaml.py:37–41`). With each merging a complete record, first at `0x1000` with length 3 and then at `0x2000` with length 4, both revisions returned `True` from `is_supported` and kept only the second extent. This concerns repeated keys, distinct from a single merge with explicit overrides.

### #40 · `2523d88` · Hook discovery treats a continued C comment as code

Place a backslash immediately before the newline in a `//` comment, then put `int @gone(void);` on the next line. C line splicing keeps the declaration inside the comment. Both versions of `rewrite_hooks` returned `gone` as a requested hook and rewrote the comment text (`recompiler/compiler.py:18–22,58–72`).

### #41 · `72d10f8` · RV64 rejects a representable absolute address

For an RV64 object with `lui a0,%hi(data)` and `addi a0,a0,%lo(data)`, GNU ld with `--no-relax --defsym=data=0xffffffffffffe000` emitted LUI word `ffffe537` and a zero low immediate. Both versions of `riscv.apply` rejected the same `R_RISCV_HI20` value but emitted that word for `-8192`, the same RV64 bit pattern. The upper-immediate calculation normalizes only 32-bit values (`recompiler/riscv.py:95–106,195–204`).

### #42 · `637f3f9` · Raw RISC-V architecture strings misidentify compressed instructions

With ABI `lp64`, GCC 15.3 set the RVC flag for `rv64i_mc`, `rv64im_c2` and `rv64imc`. Both revisions required four-byte alignment and rejected the compiler's own objects for the first two spellings. Conversely, `rv64izicsr` selected two-byte alignment even though GCC set no RVC flag. Inserting an underscore before `zicsr` restored four-byte alignment. The test at `recompiler/target.py:213–216` counts any `c` in the first group and recognizes only selected spellings in later groups.

### #44 · `4ad2e32` · A namespaced function inherits an unrelated import prototype

In synthetic Ghidra XML, give `app::compute` an `int` return and the formal signature `int app::compute(int x)`. Add a separate `FUNCTION_DEF` named `compute` returning `void` with no parameters. The parent emitted no import. Both #44 and HEAD generated `extern void compute(void);` because the unqualified fallback takes precedence over the entry's own signature (`recompiler/exports.py:479–492`). HEAD generated the correct `extern int compute(int);` for the hook at the very same entry.

### #47 · `18f90b7` · Skipping rejected extents adds a quadratic overlap scan

`entries_to_preserve` scans all lifted functions for each rejected range (`uplifter.py:190–195`). With equal numbers of one-byte functions and disjoint rejected ranges, 1,000, 2,000 and 4,000 of each took about 0.04, 0.15 and 0.61–0.66 CPU seconds on the two revisions. The synthetic benchmark stubbed out the ISA scans to isolate overlap checks.

### #52 · `9a946f6` · Fallthrough checks add a second quadratic scan

Even with the range list empty, `entries_to_preserve` tests every unmatched fallthrough target against every lifted function (`uplifter.py:183–189`). With one-byte functions at `4*i` and targets at `4*i+1`, 1,000, 2,000 and 4,000 of each took about 0.05, 0.18 and 0.75 CPU seconds on both revisions. This cost is independent of #47.

### #53 · `484a66a` · Switch labels bypass the artificial-memory filter

Declare an artificial Ghidra memory section at `0x1000` of length `0x100` and a function named `caseD_0` there. The parent skipped the entry with or without a body. Both #53 and HEAD preserved `[0x1000, 0x1010)` as a switch range when given that body and raised `ParseError` when the body was absent. Switch processing at `parsers/ghidra_xml.py:86–96` runs before the artificial-block check at lines 293–302.

### #54 · `bbbc289` · Patch stream failure can leave a new binary with an old receipt

On both revisions, a raw x86-64 build with a 64-byte spare function and `int extra(void){return 3;}` succeeded with a regular patch file. With an existing directory as the `-p` destination, recr returned 1 and reported `Is a directory`, but the output already contained the new function and the receipt still contained its old text. The loop at `recr.py:1658–1672` replaces the binary before it tries to install the stream. Tested on disposable files.

The same commit introduced a separate scaling problem. `_mapped_spans` restarts the sorted range walk for each segment (`recompiler/patchstream.py:49–54`). With one matching one-byte range per disjoint segment, 1,000, 2,000 and 4,000 segments took about 0.03, 0.10 and 0.40 CPU seconds on both revisions.

### #59 · WONTFIX · `66ba1b3` · A missing CUDA driver symbol interrupts optional backend detection

With `nvcc` discovery stubbed and a simulated driver providing `cuInit` and `cuDeviceGet` but no `cuDeviceComputeCapability`, `gpu.available()` raised `AttributeError` on both revisions. The architecture probe at `gpu/backend.py:53–65` runs before the handler for missing symbols in the compiled kernel library at lines 288–292. The parent had no such probe. No physical CUDA device was tested.

### #67 · WONTFIX · `0b8773d` · Truncated Cortex-M3 test results produce a traceback

For one case, `_host_comparable` accepted the little-endian signed words `[0, 0, -1, -1]`. Removing the final matcher status raised `StopIteration`. With `[0, 0, 1, 0]`, a missing capture endpoint raised `RuntimeError: generator raised StopIteration`. Both revisions diagnose surplus records but fail to identify incomplete ones (`test/e2e/run_cortex_m3.py:151–169,205–206`).

### #68 · `bb1c9a3` · An in-memory receipt suppresses an explicitly requested space report

With one x86-64 RET at `0x1000`, `run_pipeline(..., report_space=True)` reported one reclaimed byte on both revisions. Adding `in_memory_receipt={}` returned success with the same byte in the receipt and empty stderr. The library path returns at `codezip.py:563–566` before the reporting branch at lines 587–600.

### #69 · `56e342f` · Loader metadata checks scale quadratically · Fixed

`LoaderMetadata.protects` previously scanned all targets and ranges for each
miss. It now caches sorted targets and range starts, along with the furthest
end reached through each range. Two binary searches suffice even when ranges
overlap or nest. The original targets and ranges remain available to callers.

### #71 · `c1a424b` · CFG compilation loses include paths and PE tests miss dropped checksums

- **Compiler arguments · Fixed.** Renaming an include directory to `include.lib` sent it to the linker. The dangling `-I` consumed `-Xclang`, so Clang reported `unknown argument '-cfguard'`. The suffix rule also sent `-DMODULE=foo.o` to the linker. Recr now keeps recognized options with their arguments and checks file suffixes only on positional inputs.
- **Checksum verification · WONTFIX.** The PE workload checks `update_checksum()` for the full and patched outputs (`test/e2e/run_recr_pcre2.py:569,586`). On a disposable MinGW EXE, both versions returned `True` for an incorrect nonzero checksum but `False` for both the correct checksum and a cleared field. Zero disables the update (`binary/pe.py:229–235`), so the test would miss a build dropping a previously nonzero checksum. No such loss was observed in a real build.

### #74 · `bccc2cc` · AArch64 compilation depends on Zig's executable name

Recr now compiles and links separately for all compiler commands, including versioned Zig executables.

The original Zig exception at `recompiler/compiler.py:243,257` checks the exact basename `zig`. On both revisions, `compile_rec` built `int value(void){return 17;}` with `zig cc -target aarch64-linux-musl`. Invoking the same Zig 0.17.1 through a symlink named `zig-0.17` added GCC's diagnostic option and failed with `invalid value 'text' in '-fdiagnostics-format text'`.

### #76 · `1af6129` · Codezip misreports why it skipped AArch64 outlining

Codezip now reports why it skipped outlining for an image, including when it cannot recover ELF unwind ranges.

With one RET in an AArch64 ELF without a section table, `--report-outline-matches` printed `0 profitable basic-block match(es)`. Adding a `PT_GNU_EH_FRAME` header changed the message to `outlining is not supported by this ISA` on both revisions. The backend supports outlining. Codezip disabled it for this image because it could not recover the unwind ranges (`codezip.py:84–88,329–332,504–514`). Both commands returned the documented status of 1.

### #78 · `3bbe858` · x86-32 address recovery stops after the first LEA

At `0x1000`, `e800000000 5b 8d4320 8d5330` saves `0x1005` in EBX via CALL/POP, then computes `0x1025` in EAX and `0x1035` in EDX. Both addresses were mapped and requested. Both versions of `iter_address_references` returned only `(0x1006, 0x1025)`. The loop at `isa/x86_32.py:166–171` stops after the first LEA even when the base register is unchanged. Verified the instructions with objdump and tested the raw scanner in isolation.

### #80 · `69e0c1c` · Forwarded GCC warnings point at the wrong source column

In `int @foo(void) { int unused; return 7; }`, `unused` starts at column 22. With `-Wunused-variable`, the parent compiled silently. Both #80 and HEAD compiled successfully and printed the original source with a warning at column 33. Expanding `@` to `__recr_hook_` shifts the column by 11. The `#line` directive restores the file and line, but the forwarded warning retains the shifted column and caret (`recompiler/compiler.py:58–72,280,304–305`).

### #81 · `2d25384` · A disabled declaration forces an ordinary hook

Put `int @@sample(void);` inside `#if 0` before `int @sample(void) {return 2;}`. GCC preprocessing produced the same definition with or without the disabled block. On both revisions, only the version with the disabled declaration added `sample` to the forced set. Hook discovery collects every `@@` occurrence before preprocessing (`recompiler/compiler.py:58–72`), and the build uses that flag for the active definition (`recr.py:1307,1370`). Tested discovery and preprocessing only.

### #82 · `03bf14d` · Overlapping ELF mappings duplicate freed bytes in receipts

A synthetic fixed-address x86-64 ELF had two identical 16-byte RX `PT_LOAD` mappings at `0x401000` and one unused RET at `0x401008`. Codezip reported one free byte in one range. The parent wrote one receipt entry. Both #82 and HEAD wrote two identical entries for the same byte. `permissions_for` intersects each extent with every mapping, and the receipt keeps every intersection (`binary/binary.py:86–95`, `codezip.py:177–185,558–562`).

Even without overlaps, the nested scan took about 0.04, 0.15–0.16 and 0.63–0.66 CPU seconds on the two revisions for 1,000, 2,000 and 4,000 disjoint four-byte mappings with one two-byte extent per mapping.

### #91 · `2f089d1` · A namespaced 16-bit typedef becomes a 128-bit integer

In synthetic x86-64 Ghidra XML, define `/types/uint16` as `ushort` and give both the return and parameter types the explicit namespace `/types`. The parent generated `extern unsigned short read_value(unsigned short);`. Both #91 and HEAD generated `extern unsigned __int128 read_value(unsigned __int128);` for the import and hook. The resolver handles the built-in spelling before looking up the requested namespace (`recompiler/ghidra_types.py:122–125,157–165`).

### #92 · `c26d574` · A negative split-function length affects hook selection

For inclusive ranges `0x1000–0x1005` and `0x1010–0x1015` with entry `0x1020`, `parsers/ghidra_xml.py:313–319` computes a length of −10 bytes. The parent skipped split records. Both #92 and HEAD passed this length to hook selection. Paired with an eight-byte namesake, the selector reported `ignoring presumed thunk` with `(-10 bytes)` and chose the namesake (`recr.py:160–169`). Even a valid entry at `0x1010` made this 12-byte body count as six bytes for the comparison. HEAD separately rejects direct imports with an entry outside the ranges.

### #94 · `1615499` · Replacement checks rescan all functions and exported addresses per hook

With one hook and one exported name per disjoint eight-byte function, `_replacement_tails` took 0.053, 0.207 and 0.827 CPU seconds for 1,000, 2,000 and 4,000 replacements on #94 and 0.072, 0.284 and 1.142 on HEAD. A stub image with no mapped ranges isolated metadata processing from binary scanning (`recr.py:905–918,931`).

### #99 · `44b41a6` · PowerPC rejects load-reserve instructions with a hint

GNU `as -mpower8` emitted `7cc12029` for `lwarx 6,1,4,1` and `7c6120a9` for `ldarx 3,1,4,1`. Capstone decoded both, and a PPC64 fixture executed both under QEMU and exited with the expected loaded value of 11. Both #99 and HEAD reported `invalid PowerPC indexed transfer` for each word and accepted both with the hint cleared. The bit-zero check at `isa/powerpc/state.py:84–87` excludes the hint.

### #100 · WONTFIX · `4fd11ff` · Optimized Python disables the outlining audit's output check

The QEMU output comparison at `test/e2e/audit_outlining.py:252–255` uses `assert`, as do checks for file size, fixed instructions and required extractions. On both revisions, a temporary harness changed one byte of the rewritten PPC32 program's captured QEMU output. Ordinary Python rejected the simulated mismatch. Under `python -O`, the audit returned all 30 family results and wrote `results.json` despite the difference. The harness left both binaries unchanged.

### #101 · `4b694c9` · A failed outline match can take cubic time

For three PPC32 leaf functions with `n` distinct `addi 3,3,i` instructions and a final `blr`, the live link register rules out every call. `_best_subset` retries contiguous runs and builds new keys and instruction tuples for each (`optimizers/outliner.py:931–946`). At 40, 80 and 160 additions per leaf, `run_optimizer` took about 0.07, 0.51 and 3.9 CPU seconds on both #101 and HEAD. The parent took under 0.003 seconds at 160. All runs selected zero matches.

### #105 · `e39c1d1` · An extra Thumb function can hide a profitable shared ending · Fixed

Two copies of `00f10100 00f10200 00f10300 0090 7047` saved eight bytes via a shared tail in a Cortex-M3 raw image. Adding `00f10400 0090 7047` reduced savings to zero on both revisions. `_find_tail_matches` groups all three by the final stack store and return, then stops extending when their preceding instructions differ (`optimizers/outliner.py:539–564`). It never tries the longer suffix shared by the first two. The parent did not support tail sharing.

### #107 · WONTFIX · `ab816c5` · Fedora’s RISC-V compiler command breaks when `$HOME` contains a space

After sourcing the export from `install.sh:70–80,116`, `RISCV64_CC` contains a bare path. The test runners split it into words (`test/check_setup.py:39`, `test/test_recr_riscv.py:29`, `test/e2e/run_e2e.py:258–269`). With an existing SDK linked under a temporary `test home/opt`, running `configure_riscv` and sourcing its export on both revisions made `test -x "$RISCV64_CC"` succeed, but `_check_executable` reported the truncated `…/test` path missing.

### #108 · WONTFIX · `f1999b2` · A glibc compiler override still skips PCRE2’s French locale test

With `X86_CC='gcc -m32'`, the preprocessor reported `__GLIBC__` but `_target` still chose `i686-linux-musl` (`test/e2e/run_e2e.py:154–160`). A temporary Makefile recording `_run_check` arguments saw an empty selector on the parent and `~3` on both #108 and HEAD (`test/e2e/run_e2e.py:566–572`). This excludes RunTest 3 even with glibc. The probe checked test selection only.

### #112 · `87971ce` · Checking new RISC-V call destinations takes quadratic time

`isa/riscv/call_targets.py:105–110` scans every newly proven destination for each function with a resolved call. Synthetic RV64 functions containing `lui t0,imm`, `jalr ra,0(t0)` and `ret` called distinct addresses outside all listed functions. On both revisions, `indirect_targets` took about 0.04, 0.16 and 0.61 CPU seconds for 1,000, 2,000 and 4,000 functions. It returned one result per function and no function needed a second pass.

### #113 · WONTFIX · `1fa6290` · Sectionless ELF builds share a compactness baseline

Two x86-64 programs linked with GNU `ld -z nosectionheader` differed in their exit codes. `input_id` hashed the empty byte string for both because it iterates only ELF sections (`test/e2e/compactness.py:27–37`). With a temporary minima file and synthetic savings of eight then six bytes under one workload key, both revisions reported a two-byte regression for the second build instead of identifying a new build. The probe used specially linked files. No current workload was shown to produce them.

### #115 · `e9094cd` · Multiline server-sent events lose token counts

A mock streaming response with `{"usage": {"total_tokens": 7, "cost": 0.25}}` on one `data:` line recorded seven tokens. Splitting the JSON after `"usage":` across two `data:` lines in the same event left the count unset on both revisions. The gateway forwards both lines intact but parses each independently (`usability_testing/gateway.py:85–89`). The probe ran in memory without contacting a provider.

### #118 · `e053b03` · Template generation can break valid C declaration order

Declare two raw symbols in order, `extern int z_value;` and `extern char a_copy[sizeof(z_value)];`. GCC accepted the normal import header. On both revisions `--template` with no filters succeeded but sorted `a_copy` first (`recr.py:1141–1163`). Including its header failed with `‘z_value’ undeclared` even though both symbols were present.

### #121 · `af07770` · A saved label can lose its type when address encodings differ

The parser decodes a label's address but looks up the corresponding data by encoded key (`parsers/ghidra_db.py:314–321`). In synthetic `test_ghidra_db.tables` records, `ABS + 0x100041` and `REL + 0x41` both decode to `0x100041`. A `flag` label with the former and data type 4 at the latter lost its type on both revisions, so `database_exports` omitted `extern char flag[];` (`recompiler/database_exports.py:65–71`). Matching encodings retained it. The mixed encodings have not been observed in a real save.

The project selector also leaks an exception for an unknown home directory. On both revisions `recr foo 'sample@~recr_missing_user__no_home/project.gpr' sample.re.c` printed a traceback ending in `RuntimeError: Could not determine home directory.` The call to `expanduser` bypasses the parser's `ParseError` handling (`parsers/ghidra_project.py:21,122`).

### #122 · `c5907d9` · Equivalent i386 integer types produce different parameter warnings

For an i386 `int` following a `long long int`, `signed long long` or `unsigned long long int`, both revisions warned that the second parameter belonged at `Stack[0x8]` despite the recorded `Stack[0xc]`. Plain `long long` produced no warning. The probe extended the synthetic built-ins in `test_parameter_storage._compare`. GCC with `-m32 -O2 -S` read `b` at `12(%esp)` for `int f(long long int a, int b) { return b; }`. The width check recognizes only some spellings (`recompiler/parameter_storage.py:92–97,111–120`), so `-Werror` can reject a correct declaration.

### #123 · WONTFIX · `af129ff` · A project stem ending in `.gbf` is treated as a standalone file

After renaming the project fixture to `demo.gbf.gpr`, the selector `sample@/…/demo.gbf` reached `db.1.gbf` on the parent and produced the expected truncated-database diagnostic for the empty fixture. Both #123 and HEAD tried to open the literal `sample@…` path and reported a missing file. The CLI checks the suffix before parsing the selector (`recr.py:1892–1906`). Both `locate_database` and the explicit `.gpr` form still resolved the project.

### #126 · `b1d108a` · Reference diagnostics rescan every function for each source

`source_owner` walks all function bodies for every saved source in `reference_description` (`recompiler/exports.py:85–101`). Describing one target with a read in each of 1,000, 2,000 and 4,000 synthetic functions took 18, 73 and 294 ms of CPU time on #126 and 18, 71 and 290 ms on HEAD.

### #128 · `9e98fe8` · An inline enum return type breaks source prototype inference

With no recorded prototype, `enum State { off, on } @state(void) {return on;}` failed in `compile_rec` on both revisions. GCC accepted the rewritten function alone. During inference, `_hook_declarators` resets the declaration start after the enum's closing brace, so `_declare_originals` inserts a pragma between the return type and the name (`recompiler/compiler.py:75–94,144–160`). GCC reported `expected identifier or '(' before '#pragma'`. Defining the enum separately and writing `enum State @state(void) {return on;}` compiled on both revisions.

### #130 · `a650665` · Vulkan staging rescans every segment for each address window

`Device._window` visits every segment even for a four-byte request wholly inside a single mapping (`gpu/vulkan/__init__.py:32–55`). With four-byte segments spaced 32 bytes apart and one request per segment, 500, 1,000 and 2,000 requests took about 0.015, 0.061 and 0.245 CPU seconds on both revisions. Each window returned the expected bytes. The probe stubbed library initialization and measured only Python staging, without GPU dispatch.

### #131 · `26bba9e` · Template extraction rejects a parenthesized hook name

With an XML function named `state` and no recorded prototype, `int (@state)(void) {return 1;}` compiled through `compile_rec` on both revisions. Yet `--template in.yml in.xml h.re.c state` reported `cannot extract a C prototype for @state`. Removing the parentheses around the name produced `extern int state(void);`. The extractor requires the parameter list to follow the name immediately apart from whitespace (`recompiler/compiler.py:113–118,135–140`).

### #132 · `3354079` · Cost tracking misses multiline usage events

With the mock response from #115, both #132 and HEAD recorded a cost of 0.25 for a single-line event but left the cost unset for the equivalent two-line event. The cost parser requires a complete JSON object and the streaming handler supplies one line at a time (`usability_testing/gateway.py:24–38,85–89`). The framing issue predates this commit, which introduced cost reporting.

### #133 · WONTFIX · `a646894` · Filtering split declarations repeatedly follows the same thunk chain

For each exported name, `filter_split_declarations` follows the remaining path to a rejected split entry independently (`recompiler/exports.py:152–174`). For synthetic chains of 1,000, 2,000 and 4,000 named entries ending at one rejected split, the filter alone took 0.034, 0.139 and 0.535 CPU seconds on #133 and 0.035, 0.142 and 0.574 on HEAD. It removed all the affected declarations correctly.

### #137 · `15da2d6` · Raw inspection consumes some symbol names as metadata paths

Given a raw manifest with `calc@8` at `0x1010` and `read.xml` at `0x1015`, `--inspect in.yml 'calc@8'` and `--inspect in.yml read.xml` both reported that a query was required. The first argument after the manifest is reserved for metadata if it contains `@` or ends in `.xml` or `.gbf` (`recr.py:1864–1870`). On both revisions, querying `0x1010`, using `'*'` or putting another query before `calc@8` returned the symbol.

Exact address queries also rescan all exported names per query (`recompiler/inspection.py:104–119`). With one name and declaration per address and one query for each, `select_entries` took about 0.019, 0.075 and 0.30 CPU seconds for 1,000, 2,000 and 4,000 addresses on both revisions. The synthetic probe timed selection alone and returned one entry per query.

### #138 · WONTFIX · `5f48eb8` · The incompatible-prototype test accepts unrelated compiler errors

`test_recr_rejects_incompatible_prototypes` now accepts any compiler error naming the symbol alongside the compile-or-link failure message (`test/test_recr.py:853–857`). A temporary harness simulated the failed driver call, left both output files untouched and supplied real GCC diagnostics. The parent and HEAD both accepted a conflicting return type. Only HEAD also passed when the diagnostic said `__recr_hook_min_int` was undeclared, which does not establish a type conflict. The undefined-type test uses the same relaxed check at `test/test_recr.py:1110–1115`.
