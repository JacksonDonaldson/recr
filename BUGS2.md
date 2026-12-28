# Commit review

This second review covers the 183 commits in `git rev-list --reverse b1b570e` order. Entries use that numbering and cite line numbers at the reviewed main commit, `b1b570e48525bc2ada6c8ad7bfe7fdcbd7d61cf7`.

Each finding must have been introduced by the named commit and still be present at that revision of main. Issues already recorded in [BUGS.md](BUGS.md) are excluded.

## Review progress

Numbers are inclusive. A checked range includes commits with no new finding.

| Commits | Status |
| --- | --- |
| #1–32 | Checked |
| #33–53 | Checked |
| #54–75 | Checked |
| #76–98 | Checked |
| #99–120 | Checked |
| #121–138 | Checked |
| #139–152 | Checked |
| #153–183 | Checked |

## Recommended fix order

The 33 findings span 30 commits. Each row ranks one finding at `b1b570e`.
The numbers prefixed with `#` identify commits in this review. The order weighs
what a successful run can change, how specific the trigger is and how far the
reproduction went. Frequency in real builds is unknown.

**Addressed since the review** · #15, #17, #20 (signed immediate), #23, #30, #33, #36,
both #37 findings, #51, #67, #71, #74, #78, #91, #99, #112, #121 (saved data label),
#131, #139 and #140. The x86-64 outliner now keeps x87 instructions at their
original addresses when executable code
contains FXSAVE, FXSAVE64, FNSAVE or FSAVE. The x86-64 pointer scan now
checks both zero-extended and sign-extended 32-bit values.
Flow recovery now deduplicates targets per source instruction, preserving
predecessor order without repeatedly scanning the incoming edges.
Codezip and recr now warn about overlapping ELF file
ranges and preserve both segments. The grep corpus
runner rejects a timed-out baseline and reports a timeout during comparison.
The x86-64 outliner compares RIP-relative operands by their full absolute
targets and checks displacement reach at placement.
Recr rejects hooks and imports for Ghidra overlay functions and functions
intersecting RAM overlays. Compaction preserves their fragments.
Recr preserves nested array bounds when a Ghidra XML typedef points to an array.
Thumb reference recovery now recognizes MOVS followed by MOVT.
PE pointer scans now resolve ordinary 32-bit RVAs against the preferred image base.
The AArch64 scan now recognizes ADRP with 32-bit immediate ADD and SUB.
On x86-32, functions containing POP SS are excluded from outlining and
recr rejects trampolines that would relocate POP SS.
The PPC64 scan follows both the tracked `r12` values and the possible
ELFv2 entry address for `addis r2,r12,imm`.
The MIPS scanner tracks addresses formed with `SLL` in both byte orders.
The RISC-V reference scan combines GP candidates across mappings and tracks
logical right shifts by immediate counts. The outliner only uses callee
return summaries for RISC-V calls that write `ra`, resolving #112
(previously marked WONTFIX).
Recr skips declarations for saved data labels that match C keywords or
known header macros and warns with `-Wghidra-label-name`.
Recr accepts explicit A32 `BLX` calls with `R_ARM_CALL` and selects `BL` or
`BLX` according to the destination's instruction state.
Recr checks split imports in templates even when a hook source file is supplied.
For intact x86-64 ELF and raw hook sections, recr now chooses a start
within reach of both the entry jumps and known PC-relative targets.

**WONTFIX** · #20 (direct branch), #43 (skipped raw extent), #69 (x86-64 PIE
mapping boundary), #76 (AArch64 call movement), #92 (forced x86 hook),
#102 (x86-32 call/pop), #115 (joined Ghidra ranges),
#121 (external helper thunk), #159 (GCC response files), #175 (old-style C
definition) and #183 (CR-only event streams).

**Deferred** · #13 (Intel prefixed transfers).

### P0 · Block release (20)

These cases overwrite live bytes, patch the wrong target or change an
observable result. The order puts shared mapping and reachability errors
first, then weighs the evidence for each affected target.

| Rank | Finding | Reason |
| --- | --- | --- |
| 1 | #23 ELF file aliases | Clearing an apparently unused mapping overwrites the live entry. The virtual ranges are disjoint, so the existing overlap check accepts both. |
| 2 | #20 x86-64 direct branch · WONTFIX | Codezip decodes the jump but erases the destination `RET` in an adjacent function on fixed-address ELF. |
| 3 | #115 joined Ghidra ranges · WONTFIX | Joining a NOP gap turns a live fragment into an interior target. The same scan misses the call and all nine bytes are cleared. |
| 4 | #43 skipped raw extent · WONTFIX | Skipping a body that crosses regions drops protection for the bytes reached by fallthrough from a declared entry. |
| 5 | #36 Ghidra XML overlays | An ordinary `@` hook for an overlay can patch RAM. The overlap warning excludes both functions from compaction but still allows the hook. |
| 6 | #67 Thumb MOVS/MOVT | Clang emitted this sequence. The rewritten firmware faults at a destination that previously returned 42. |
| 7 | #71 PE RVA tables | An ordinary image-relative table entry can be the only reference to live code. The rewritten indirect jump faults. |
| 8 | #112 RISC-V alternate link | A return through `ra` bypasses the assumed overwrite after `jal t0`. Outlining corrupts `s0` on both RV32 and RV64. |
| 9 | #76 AArch64 call movement · WONTFIX | Moving a nonrecursive `BL` changes the link value a callee observes even when the previous X30 value is dead. |
| 10 | #102 x86-32 call/pop · WONTFIX | The scanner finds the address, but outlining moves the target and leaves a local data pointer reading cleared bytes. |
| 11 | #159 GCC response files · WONTFIX | Omitting an object at link time can bind the hook to an image function with the same name. Both builds can succeed and return different values. |
| 12 | #37 stripped RISC-V GP | Initialization and use in separate mappings lose the destination when the symbol is absent. Codezip clears the target. |
| 13 | #74 AArch64 narrow ADD | The scan misses the zero-extended W-register result after `ADRP`. The rewritten program faults. |
| 14 | #69 x86-64 PIE mapping boundary · WONTFIX | Splitting one RIP-relative instruction across adjacent executable mappings is enough to lose the target and cause a fault. |
| 15 | #20 x86-64 signed immediate | A high-address callee is erased if the sign-extended immediate is its only reference. A full pointer elsewhere can mask the error. |
| 16 | #99 PPC64 ADDIS | Assuming an ELFv2 entry discards a known `r12` value. Raw compaction clears the destination in both byte orders. |
| 17 | #37 RV64 SRLI | The right shift loses a computed destination. The left-shift control works and the rewritten right-shift case faults. |
| 18 | #139 MIPS32 SLL | A computed destination is erased in both byte orders. Both rewritten programs fault. |
| 19 | #15 x86-64 x87 state | Native probes read a changed instruction pointer through both `FXSAVE` and `FNSAVE`. The existing `FNSTENV` check misses both. |
| 20 | #92 forced x86 hook · WONTFIX | An earlier declared entry can fall through to a real jump. Only `@@` accepts the patch that overwrites its destination. |

### P1 · Address next (5)

| Rank | Finding | Reason |
| --- | --- | --- |
| 21 | #30 matching corpus timeouts | A false pass can hide differences and skip later cases in the group. Reject incomplete baselines before comparing outputs. |
| 22 | #13 Intel prefixed transfers · Deferred | The tested Intel processor and the decoder disagree on instruction boundaries, targets and the call continuation. The probe covered decoding only. |
| 23 | #78 x86-32 POP SS | The trampoline puts its jump in the protected slot. The emitted bytes confirm the change, while the runtime effect depends on interrupt timing. |
| 24 | #91 nested array bounds | The generated C compiles with the wrong pointer stride. GCC measured 8 bytes where the declared type requires 32. |
| 25 | #121 external helper thunk · WONTFIX | A named stub bypasses the target's return-type check for both hooks and imports. The probe establishes incorrect declarations. |

### P2 · Build failures, inconsistent results and scaling (5)

| Rank | Finding | Reason |
| --- | --- | --- |
| 26 | #121 saved data label | One unused keyword or macro name can prevent unrelated extensions from compiling. |
| 27 | #51 preferred placement | A valid placement exists in the same interval. The build rejects the chosen displacement and preserves prior outputs. |
| 28 | #140 explicit ARM BLX | A valid mixed-state call fails validation. Starting with `BL` works and the failed build preserves prior outputs. |
| 29 | #131 split import in templates | Adding hook source produces a misleading declaration, but planning still rejects the invalid entry. |
| 30 | #17 predecessor collection | List membership makes lifting quadratic for many branches to one block. Doubling from 4,000 to 8,000 branches raised CPU time from 0.91 to 3.43 seconds. |

### P3 · Backlog (3)

| Rank | Finding | Reason |
| --- | --- | --- |
| 31 | #175 old-style C definition · WONTFIX | GCC rejects the leftover marker. A prototype-style definition avoids the discovery failure. |
| 32 | #33 RIP-relative matching | The high-base example loses 24 bytes of savings. The missed match leaves the code intact. |
| 33 | #183 CR-only event streams · WONTFIX | The trial gateway loses usage and cost for bare CR delimiters. It forwards the response unchanged. |

### Additional evidence from prioritization

Three checks went beyond the original probes at the same revision.

- **#36** — With 192 spare RX bytes and `int @bank_handler(void) { return 31; }`,
  the ELF build replaced `b8 07 00 00 00 c3` at RAM address `0x400100` with
  `e9 3b 00 00 00 c3`. A raw build with both entries at `0x1000` rejected the overlap.
- **#99** — Passing the two raw PPC64 cases through the compaction pipeline
  replaced the four-byte `blr` at `0x11238` with `ff ff ff ff` in both byte orders.
- **#159** — In a raw x86-64 build with `--codezipless` and GCC `-O2`, the
  image's `helper` returned 7 and `helper.o` supplied a version returning 42. Under
  Unicorn, a hook returning `helper() + 1` returned 43 with the object passed
  directly and 8 with its path in a GCC response file. GCC warned about an
  unused linker input and recr still wrote the second image.

## Findings

### #13 · Deferred · `3a68d90` · Operand-size-prefixed relative transfers decode incorrectly on Intel

On the local GenuineIntel host in long mode, `66 e9 02 00 00 00` at `0x1000` jumps to `0x1008`. SLEIGH consumes four bytes on #13 and main (`isa/sleigher/sleigher.py:53–61`). The corresponding `66 e8 02 00 00 00` calls `0x1008` and pushes `0x1006` on that host. Since #16, the flow model instead reports destination `0x1006` and continuation `0x1004`.

Native assembly probes initialized EDI to 17 and put an increment at offset six. Both transfers skipped the increment and exited 17. The CALL probe also checked its pushed return address. This establishes a decoder discrepancy on the tested processor. No CLI corruption was demonstrated.

### #15 · `79443c1` · FXSAVE and FNSAVE expose relocated x87 instruction addresses

The x86-64 outliner accepts x87 instructions while its image-wide observer check recognizes `FNSTENV` alone (`isa/x86_64/isa.py:464–484,2004–2006,2029,2071–2081`). `FXSAVE` and `FNSAVE` can also expose the saved x87 instruction pointer.

Adapt the native x87 regression to reserve 512 stack bytes, use `fxsave [rsp]` and read `[rsp+8]`. Main outlined three functions and changed the observed address from `0x401069` to `0x401060`. With `fnsave [rsp]` and `[rsp+12]`, it changed `0x401068` to `0x40105f`. The repeated x87 instructions pass `is_outlinable` and `can_encode` on #15, which introduced this outlining eligibility. These probes extend the FNSTENV case recorded in the first review.

### #17 · `405aef7` · A block with many predecessors takes quadratic time to lift

`_recover_flow` checks `source not in target_instruction.flows_from` against a growing list (`uplifter.py:427`). Construct a function with N conditional `JE rel32` instructions that all target the trailing `RET`, each also falling through to the next branch.

For 1,000, 2,000, 4,000 and 8,000 branches, the flow recovery took approximately 0.059, 0.232, 0.912 and 3.428 CPU seconds on main. #17 took 0.060, 0.231, 0.908 and 3.411 seconds. This probe has no outgoing references and exercises predecessor collection independently of the outgoing-reference issue in BUGS.md.

### #20 · WONTFIX · `29b1610` · A direct branch into a function interior fails to keep it live

Fixed-address x86-64 ELF builds leave interior scanning disabled (`codezip.py:304,490–501`, `uplifter.py:246–263`). In a sectionless executable, put `eb 01 90 c3` at entry `0x401000`, followed by a pointer to `0x401000`. Export two adjacent functions, each two bytes long, beginning at `0x401000` and `0x401002`.

The first function jumps to the second function's `RET` at `0x401003`. #20 and main decode the transfer but assign no incoming reference to the second function. Main successfully writes `eb 01 ff ff`, erasing the live return. The original commit introduced reference recovery and stopped before output generation. This is an additional #20 case beyond the two in BUGS.md.

### #20 · `29b1610` · A sign-extended x86-64 immediate fails to keep its callee live

#20 introduced a pointer scan that read eight-byte values. #22 (`26c0980`) added unsigned four-byte readings. Both still miss a 32-bit immediate that `MOV` sign-extends to a 64-bit address (`isa/x86_64/isa.py:1472–1477,1480–1489`).

In a sectionless ELF64 executable, put `48 c7 c0 0a 00 00 81 ff d0 c3 c3` at entry `0xffffffff81000000`, followed by a 64-bit pointer to the entry. Export a ten-byte caller and the following one-byte callee. The caller loads `0xffffffff8100000a` into RAX and calls it. The four-byte scan sees `0x8100000a`. #22 marked the callee free and main replaced its `RET` with `ff`.

This result depends on the absence of another reference. A GCC `-mcmodel=kernel` example also used a sign-extended immediate, but its mapped ELF headers contained the full target address. #22 and main preserved that callee. The high-address examples were checked by disassembly and output inspection without executing them.

### #23 · `f49682f` · Clearing one ELF mapping overwrites live code in another

Two `PT_LOAD` segments can map the same file bytes at disjoint virtual addresses. The overlap check accepts them (`binary/elf.py:107–116`). A write through either address changes both mappings (`binary/elf.py:423–424`).

In a sectionless x86-64 executable, map ten bytes at file offset `0x1000` as RX at both `0x401000` and `0x402000`. Use `90 c3` followed by a little-endian pointer to `0x401000`, set the entry to `0x401000` and export a two-byte function at each address. On #23, which introduced writing the optimized image, and on main, Codezip freed only `0x402000`. Both outputs contained `ff ff` at the live entry.

### #30 · `a2601ad` · Matching baseline timeouts count as successful end-to-end comparisons

`_run_case_files` converts a baseline timeout into `RunResult(-999, b'', b'special corpus timed out')`. `compare` accepts the same result from the rewritten program (`test/e2e/grep_corpus.py:327–328,604–617,665–675`). The timeout also abandons the remaining cases in that group.

A shell stand-in answered normal modes immediately and slept one second for the special pattern. With a 0.05-second timeout, `capture` returned the sentinel and `compare` returned success on #30 and main. A failed baseline therefore reduces coverage while the comparison reports success.

### #33 · `56b5d7c` · A fixed comparison address hides valid RIP-relative outline matches

The x86-64 matcher normalizes RIP-relative instructions at address zero before comparing them. This drops instructions whose original targets are beyond the signed displacement range from zero, even when all the functions and a possible shared body are close to their targets (`optimizers/outliner.py:46,2136–2169`).

A sectionless ELF contained three identical 36-byte functions at base plus `0x100`, `0x200` and `0x300`. Each made five RIP-relative loads from shared data near base plus `0x800` and returned. On #33 and main, the match report found one match at base `0x400000` and zero at base `0x90000000`. On both revisions the high-address load `48 8b 05 f9 06 00 00` was outlinable and encodable at base plus `0x500`. With a 128-byte spare function, main reported 152 bytes free at the low base and 128 at the high base.

### #36 · `722a117` · Ghidra overlay addresses are treated as RAM addresses

The XML parser drops the address space prefix, so an overlay function can be mistaken for code at the same virtual address in RAM (`parsers/ghidra_xml.py:328–342,377–415`).

A synthetic export described `primary` at `0000000000400100` and `bank_handler` at `bank1::ram:0000000000400100`, each with a six-byte body and its own memory section. The parent warned and skipped the overlay function. #36 and main reported both at `0x400100` without a warning. On a matching sectionless ELF with only the RAM bytes mapped, main's `recr --inspect` reported ordinary `@` eligibility for `bank_handler` using the RAM window `[0x400100,0x400106)`. The probe stopped at inspection.

### #37 · `467afb3` · Stripped RISC-V GP recovery loses initialization across mappings

GP recovery derives candidate values independently for each scan range (`isa/riscv/references.py:209,224–225`, `uplifter.py:273–277`). A stripped RV64 ELF used three RX mappings. At entry `0x10000`, `auipc gp,0x20; addi gp,gp,256; j 0x20000` establishes GP as `0x30100`. The second mapping contains `jalr zero,32(gp)`. The destination at `0x30120` contains `ret`.

With only the destination exported in XML, #37 and main reclaimed its four bytes and wrote `ff ff ff ff`. Supplying the equivalent `__global_pointer$` symbol in memory recovered the reference from `0x20000` on both revisions. #37 introduced RISC-V support.

### #37 · `467afb3` · RV64 misses an indirect destination formed with SRLI

The reference scan tracks a left shift in address construction but loses the constant at `SRLI` (`isa/riscv/references.py:24–33,220–240`).

In a sectionless ELF, the caller at `0x40000` ran `lui t0,0x400`, `srli t0,t0,4` and `jalr zero,288(t0)`. Both the caller and the 16-byte destination at `0x40120` were exported. A mapped pointer to `0x40000` kept the caller live on #37. The original exited 42 under QEMU. Both #37 and main cleared the destination, and both outputs stopped with `SIGILL`. Using `lui t0,0x4` and `slli t0,t0,4` to form the same base kept the destination live and preserved the exit status on both revisions.

### #43 · WONTFIX · `0f5ad98` · Skipping a raw function drops protection for its mapped bytes

Raw function validation skips a body spanning adjacent executable regions and checks overlaps only among accepted functions (`recompiler/raw.py:236–242,257,347`). In a raw x86-64 image, use `90 90 c3`, adjacent RX mappings `[0x1000,0x1001)` and `[0x1001,0x1003)`, entry point `0x1000`, an outer function of length three at `0x1000` and an inner function of length two at `0x1001`.

The parent rejects the outer function. #43 and main skip it, pass no protection for its remaining bytes into compaction and write `90 ff ff`. Execution from the declared entry falls through into the cleared inner body.

### #51 · `ad9d5f5` · Preferred placement rejects a hook that fits within relocation range

Placement prefers the address closest to the hook entry. It tries a candidate near that end of the free interval, then rejects the relocation without trying addresses farther inside the same interval (`recompiler/placement.py:398–423,668–681,707–737`).

In a raw x86-64 image, put `transform` at `0x90100000`, a helper returning 42 at `0x10000000`, and a spare NOP/RET function at `[0x8fffff00,0x90000100)`. Build `int @transform(void) { return helper() + 1; }` with `-O2`. The parent placed the 17-byte hook at `0x8fffff10`. #51 and main rejected the `R_X86_64_PLT32` field at `0x900000e5` because its displacement was out of range. Both preserved the existing output and receipt. Shortening the spare function to `0xfc` bytes let both place the hook at `0x8fffffe0`.

### #67 · `0b8773d` · Thumb address recovery misses MOVS followed by MOVT

The Thumb reference scanner recognizes `MOVW` as a low-half source for `MOVT` (`isa/cortex_m3/isa.py:883–887`). Clang's Cortex-M3 output for a call to `0x08000081` instead uses `movs r0,#129; movt r0,#2048; bx r0`.

Place that sequence at `0x08000000` and `movs r0,#42; bx lr` at `0x08000080`, exporting only the four-byte destination. Under Unicorn the original returns 42. Both #67 and main reclaim all four bytes, after which execution raises `UC_ERR_INSN_INVALID`. #67 introduced the Thumb scanner.

### #69 · WONTFIX · `56e342f` · A PIE reference instruction crossing adjacent mappings is missed

The x86-64 RIP-relative scan reads each mapping separately (`isa/x86_64/isa.py:443–444`). In a PIE, put `48 8d` at `0xffe` and `05 14 01 00 00 ff e0` at `0x1000` in the next adjacent RX mapping. Together they form `lea target(%rip),%rax; jmp *%rax`, targeting `0x1119`.

With only the 13-byte destination exported, #69 and main reclaim it. The original exits 42 under QEMU and both rewritten outputs stop with `SIGILL`. #69 introduced PIE support and this RIP-relative scanner. Standalone Codezip already accepted ET_DYN in its parent, which lacked the scanner.

### #71 · `c1a424b` · PE RVA tables fail to keep their targets live

The PE reference scan compares stored integer values to preferred virtual addresses (`isa/x86_64/isa.py:410–415,1472–1475`, `binary/pe.py:357`). A MinGW executable used a data slot defined with `.rva target`, holding `0x1020`, and entry code that adds that value to `__ImageBase` before an indirect jump to `0x140001020`.

Export only `target`, containing `mov $42,%eax; ret`. Both #71 and main reclaim its six bytes. Under Unicorn the original returns 42 and both compacted outputs raise `UC_ERR_INSN_INVALID` at the target. #71 introduced PE support.

### #74 · `bccc2cc` · AArch64 misses a branch target computed with a 32-bit ADD

The AArch64 reference scan pairs `ADRP` with 64-bit immediate `ADD` and `SUB` only (`isa/aarch64/isa.py:712–724`). In a Zig-linked ELF, `_start` ran `adrp x0,target`, `add w0,w0,:lo12:target` and `br x0`. The W-register write zero-extends the sum to the correct address, `0x101022c`.

After `0x100` bytes of padding, `target` contained `mov x0,#42`, `mov x8,#93`, `svc #0` and `ret`. With just this 16-byte function in the YAML export, Codezip reclaimed all 16 bytes on #74 and main. Under QEMU the original exited with status 42 and both outputs stopped with `SIGILL`.

### #76 · WONTFIX · `1af6129` · AArch64 outlining changes the return address observed by a callee

The outliner treats a later call as killing the incoming X30 value. It keeps a recursive BL at its original address but can move a BL to another function (`isa/aarch64/isa.py:486–491`, `isa/link_liveness.py:98–108`). The callee can read the new link address.

In a Zig-linked ELF, `_start` calls three 48-byte functions and exits with X0. Each function runs `stp x29,x30,[sp,#-16]!`, the eight instructions in `BODY` from `test/optimizers/test_aarch64_outliner.py`, `bl helper`, `ldp x29,x30,[sp],#16` and `ret`. The helper returns X30 in X0. A 260-byte spare function supplies space. Under QEMU the original and #75 exited 200. Both #76 and main moved the last call's return address from `0x10101c8` to `0x10101ac` and exited 172.

### #78 · `3bbe858` · An x86-32 trampoline changes the protected successor of POP SS

Like MOV SS, POP SS inhibits interrupts through the following instruction. The relocation check recognizes only the MOV encoding (`isa/x86_32.py:265–271`, `isa/x86_64/isa.py:622–630`).

In a raw i386 image, put `8c d0 50 90 17 89 e0 c3` at `0x1000` and declare 192 free RX bytes at `0x1040`. With `--codezipless` and `int @fn(void){return fn()+2;}`, both #78 and main emitted `8c d0 50 90 17 e9 bb ff ff ff` at the trampoline. The return jump takes the protected slot originally occupied by `mov eax,esp`. This probe checked the emitted bytes.

### #91 · `2f089d1` · Nested array bounds change a generated pointer type

With `<TYPE_DEF NAME="P" DATATYPE="int[3] *"/>` representing `typedef int (*P)[3]`, resolve `P[4] *` and render the declarator `foo`. The resolver appends the new bounds after the element type's existing suffix (`recompiler/ghidra_types.py:152–155`). Both #91 and main emitted `int (* (* foo))[3][4]` instead of `int (* (* foo)[4])[3]`.

On x86-64, GCC measured `sizeof(*foo)` as 8 bytes versus 32 for `P (*expected)[4]`. The probe used the datatype module directly because #91 contained unresolved merge markers in `recr.py`.

### #92 · WONTFIX · `c26d574` · A forced x86 hook overlooks fallthrough from a declared alternate entry

The check for a scan hit inside another instruction rules out known entries at the hit itself. It can miss execution from an earlier entry inside the same instruction (`recr.py:552–575,614–615`).

In a 256-byte raw i386 RX image at `0x1000`, export `other` with bytes `b8 90 eb 0d 00 c3` and `fn` at `0x1010` with `90 90 90 90 90 c3`. Declare entries at `0x1000`, `0x1001` and `0x1010` and the final 192 bytes free. From `0x1001`, a NOP falls through to the jump at `0x1002` targeting `0x1011`.

With `--codezipless`, both #92 and main accepted `int @@fn(void){return 2;}` and replaced the jump destination with part of the entry jump's displacement. Both rejected the ordinary hook. Moving only the alternate entry to `0x1002` made both reject the forced hook as well.

### #99 · `44b41a6` · PPC64 treats an ordinary ADDIS as an ELFv2 global entry

The address scanner substitutes the instruction address for `r12` on every `addis r2,r12,imm`, even when it has just recovered a different constant (`isa/powerpc/__init__.py:304–315`). In a raw image, place `li r12,0x1234`, `addis r2,r12,1`, `addi r12,r2,4`, `mtctr r12` and `bctr` at `0x1000`. The branch reaches a four-byte `blr` function at `0x11238`.

After `Uplifter.build_xrefs`, the function remover with `0x1000` protected marked the entire destination free on #99 and main, in both byte orders. Changing only the intermediate register from `r2` to `r9` kept the destination. This probe stopped at the free list.

### #102 · WONTFIX · `ae20839` · Outlining leaves an x86-32 call/pop pointer aimed at reclaimed bytes

#102 allows outlining after a call to the next instruction followed by a register POP. The parent treated the stack effect as unknown (`isa/x86_32.py:224–238,249–257`). The scanner recovers addresses formed from the pushed EIP, but the uplifter drops references to the same function's interior (`uplifter.py:273–281`).

Use three identical functions beginning with `call next; next: pop edx; add edx,tail-next`, followed by repeated arithmetic on ECX and `test edx,edx; jz tail; movzx eax,byte [edx]; ret; tail: nop; ret`. On main the scanner found the first tail at `0x804904e`. Codezip moved it to `0x804902a` and retargeted the conditional jump, leaving EDX pointing at the old location. QEMU i386 exited with 144 (`90`) before rewriting and 255 (`ff`) afterwards. The execution probe ran on main only.

### #112 · `87971ce` · RISC-V liveness assumes a return through the wrong link register

The outliner applies the callee's ordinary `ret` summary to a call that writes its link to `t0` (`isa/riscv/liveness.py:83–86,114–118`). Set `s0` to 37 in `_start`, call three functions with `jal ra` and exit with `s0`. Each function runs the same eight arithmetic instructions using `a0` and `t0`, then `jal t0,helper`, a load of 0, 1 or 2 into `s0`, and `ret`. The helper contains only `ret`, which jumps through `ra` straight to `_start` and bypasses the load.

Codezip borrowed `s0` for the shared body because it counted the bypassed load as an overwrite. Under QEMU the original and the parent's output exited with 37 on both targets. The outputs of #112 and main exited with 240 on RV32 and 44 on RV64.

### #115 · WONTFIX · `e9094cd` · Joining split Ghidra ranges exposes a live fragment to removal

Joining ranges across alignment NOPs brings previously preserved fragments into compaction (`codezip.py:324`). In a fixed-address x86-64 ELF, the later ranges then face the interior scanning limitation described in #20 (`codezip.py:304,490–501`).

At `0x401000`, call `0x401013` directly. Export a split function with ranges `[0x401010,0x401012)` and `[0x401013,0x401019)`. The bytes `eb 01 90 b8 25 00 00 00 c3` include a single NOP gap. The parent preserved both fragments. #115 and main joined the ranges, reported nine free bytes and overwrote all nine with `ff`, including the call destination.

### #121 · `af07770` · A saved Ghidra data label can break unrelated extension builds

Saved data labels that match the identifier pattern become C declarations in the generated import header (`recompiler/database_exports.py:65–71,89–97`). This admits C keywords and macros defined by the header's includes. A saved program with one mapped `int` label named `switch` at `0x1000` produces `extern int switch;`.

On #121 and main, GCC rejected the generated header followed by `int unrelated(void) { return 3; }` even though the extension never used the label. Naming the label `NULL` also failed. Changing only its name to `switch_value` compiled successfully. #121 introduced saved program imports.

### #121 · WONTFIX · `af07770` · A named thunk to an external runtime helper bypasses prototype checks

The saved program parser takes the signature from the external target and keeps the local stub as the hook address (`parsers/ghidra_db.py:311–321,340`). The ABI check then uses the stub's name (`recompiler/database_exports.py:50–55,62`, `recompiler/database_types.py:127`). In synthetic x86-64 tables, a local thunk named `alias` at `0x401000` linked to external `__addtf3` with a committed `void(void)` prototype.

On #121, #122 and main, both hook and import declarations contained `extern void alias(void);` even though this helper returns a value. Leaving the stub unnamed or naming it `__addtf3` correctly suppressed both declarations. #121 introduced saved program imports. The local thunk changes in #122 leave this external case unchanged.

### #131 · `26bba9e` · Supplying hook source restores a rejected split import in templates

Template generation adds source hook names to the available imports and looks up their hook declarations separately (`recr.py:1219,1245–1255`). In `test/test_recr_split_imports.py`, use `_raw(tmp_path, end=0x1043)` so the five-byte MOV crosses the four-byte entry range. Put `int @@helper(void) { return 2; }` in `a.re.c`.

On #131 and main, `--template a.yaml a.xml helper` rejected the invalid entry, as did `--plan` with the hook source. Yet `--template a.yaml a.xml a.re.c helper` emitted `extern int helper(void);`. The parent rejected the template invocation with source.

### #139 · `efcaceb` · MIPS32 misses an indirect destination formed with SLL

The MIPS reference scanner handles the 64-bit `DSLL` and `DSLL32` forms but drops the constant when the 32-bit `SLL` form writes the register (`isa/mips/__init__.py:203–246`).

In a sectionless O32 ELF, put `lui $8,0x20`, `sll $8,$8,2`, `addiu $8,$8,0x120`, `jr $8` and a delay-slot NOP at `0x800000`. Export the caller and the 20-byte destination at `0x800120`, and include a mapped pointer to the caller. Under QEMU, the original exited 42 in both byte orders. #139 and main reclaimed the destination, and both outputs stopped with `SIGILL`. Using `lui $8,0x80` and a NOP to create the same intermediate value preserved the destination and exit status on both revisions.

### #140 · `11e8167` · An explicit ARM BLX to a Thumb import is rejected

For an ARM-state `R_ARM_CALL`, relocation validation accepts an encoded `BL` but rejects an encoded `BLX`, which also uses that relocation. The placement step can emit `BLX` when the call starts as `BL` and the destination is Thumb (`recompiler/arm.py:65–73,105–114`).

In a mixed raw ARMv7-A image, export the ARM function `adjust` at `0x08000000` and the Thumb function `scale` at `0x08000010`. Using GNU ARM tools and `--codezipless`, build an ARM hook for `adjust` whose inline assembly calls `scale`. On #140 and main, `bl scale` built successfully. Changing only the mnemonic to `blx scale` failed with `R_ARM_CALL ... has an unexpected ARM instruction encoding`. Both failures preserved the existing output and receipt.

### #159 · WONTFIX · `decfbd0` · GCC response files lose linker inputs

The separate compile and link invocations send a GCC `@response-file` argument to preprocessing and compilation alone. Only flags explicitly classified as linker or shared driver arguments reach the link step (`recompiler/compiler.py:161–195,294–309`).

Compile an extension calling `helper()` and pass either `helper.o` directly or a response file containing its path. On the parent, both invocations defined `helper` in the linked object. On #159 and main, the direct path still defined it and the response file left it undefined. This probe inspected the intermediate ELF symbol table.

### #175 · WONTFIX · `c8ce5da` · Hook discovery rejects old-style C definitions with a known prototype

The C parser skips a function definition containing an old-style parameter declaration list. The hook name then keeps its literal `@` when the source reaches GCC. This also happens when the original function has a separate, usable prototype and recr can skip source prototype inference (`recompiler/c_source.py:67–76,231–246`).

Using GCC and the existing declaration `extern int work(int);`, the parent discovered and compiled `int @work(x) int x; { return x + 1; }`. On #175 and main, discovery returned no hooks and GCC rejected the unrewritten marker as a stray `@`. The probe used the compiler API.

### #183 · WONTFIX · `b1b570e` · The gateway drops usage in CR-delimited event streams

The gateway accumulates `data:` lines and records an event only on a blank LF or CRLF line. It misses streams whose line endings are bare CR (`usability_testing/gateway.py:85–93`).

A stub upstream returned one event with `total_tokens` of 7 and `cost` of 0.25, followed by an empty line. The parent and main both forwarded the body byte for byte. Using LF or CRLF, both recorded 7 and 0.25. Using CR, the parent recorded both values and main left both unset.
