# Classic MIPS

| ISA | ABI | Byte order | Example compiler for `--cc` |
| --- | --- | --- | --- |
| `mips32` | O32 | big | `zig cc -target mips-linux-musleabihf` |
| `mips32le` | O32 | little | `zig cc -target mipsel-linux-musleabihf` |
| `mips64` | N64 | big | `zig cc -target mips64-linux-muslabi64` |
| `mips64le` | N64 | little | `zig cc -target mips64el-linux-muslabi64` |

Use static, non-PIC executables or raw images with four-byte instruction
alignment. The ELF flags select release 1 or 2. Raw manifests select
release 2 through the ISA name. For direct use, pass `march="mips32"` or
`march="mips64"` for Release 1. An explicit `r1` or `r2` suffix selects
that release. An omitted `march` defaults to Release 2. Hooks use the
standard hard-float ABI.
Decoding optional instructions assumes a CPU that implements them. O32
FP64 hook ABIs, N32, MIPS16, microMIPS, release 6, dynamic linking and
functions requiring a PIC entry value in `$t9` are outside this backend.

## Hooks and placement

The entry jump and return jump are each a J followed by a NOP. Their
destinations must lie in the 256 MiB region selected by PC + 4. Recr
steals at least eight bytes, keeping any branch and slot together. It
can relocate direct non-linking transfers, including a conditional
branch with its original slot, and ordinary returns. Original calls,
indirect jumps, reservations and barriers prevent entry relocation.
JALR and JALR.HB read PC when they write a link register with PC + 8.
JR and JALR with a discarded link use only the register target and can
move without a fixup. An entry hook still rejects an unresolved destination,
including in a forced hook. A non-linking .HB transfer can move with
its slot in order. Its hazard barrier still excludes inserted calls.
A target inside a bundle cannot be an internal CFG entry. External
references to a slot protect the containing function from compaction.

Branch offsets use a signed 16-bit count of words from PC + 4. Both
target arithmetic and the PC + 8 continuation wrap at the native width.
The instruction and its slot must fit in the address space. Trampoline
bounds retain the branch destination on the source side of a wrap because
the return J must reach the original continuation.
The execution walk through unlisted callers records a reachable PC + 8
as a reference when it enters a listed function. A conditional link can
skip the call. Even an unconditional link to a non-returning callee can
resume at PC + 8 through an exception in its slot.

Each extension section requires contiguous space. Recr uses static
direct calls and disables small-data addressing. Supported fixups are
R_MIPS_32, R_MIPS_26, R_MIPS_HI16 and R_MIPS_LO16. O32 pairs the
implicit high parts with the following matching low part. N64 uses
explicit addends and also accepts R_MIPS_64, R_MIPS_HIGHER and
R_MIPS_HIGHEST. Compound relocations, new GOT entries and GP-relative
fixups are unsupported.

## Instruction inventory

The [manual corpus](../../test/isa/mips_manual.txt) covers the alphabetical
instruction lists in section 3.2 of MIPS Technologies' Volume II manuals for
[MIPS32, revision 2.62](https://www.cse.iitb.ac.in/~br/courses/cs305-autumn2011/labs/lab05/MD00086-2B-MIPS32BIS-AFP-02_62.pdf)
and [MIPS64, revision 2.50](https://0x04.net/~mwk/doc/mips/MD00087-2B-MIPS64BIS-AFP-02.50.pdf).
Each row records the manual pages, expected ABI support and one instruction
word. The [manual tests](../../test/isa/test_mips_manual.py) cover each
listed format and all 16 comparison conditions. Every supported row checks
both decoder paths, exact state names, widths and kinds, absolute flows,
fallthrough and original placement. The tests check the bytes, length and
both decoders at a different PC or require all three placement APIs to
reject a move for a [specified reason](../../test/isa/mips_cases.py).
The branch cases include the signed displacement limits and the first
unencodable word on each side. The [Vulkan tests](../../test/gpu/test_mips.py)
check each row's manual flow expectation and compare device range and
control-flow scans with scalar decoding.

| Profile, per byte order | Index pages | Accepted words | Unchanged moves | Branch fixups | Fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| MIPS32 Release 1, O32 FR=0 | 157 | 207 | 143 | 21 | 43 |
| MIPS32 Release 2, O32 FR=0 | 185 | 241 | 168 | 21 | 52 |
| MIPS32 Release 2, O32 FR=1 or unspecified | 200 | 293 | 220 | 21 | 52 |
| MIPS64 Release 1, N64 | 221 | 315 | 246 | 21 | 48 |
| MIPS64 Release 2, N64 | 246 | 340 | 262 | 21 | 57 |

Both manuals give B and BAL their own entries. They encode BEQ with two
zero registers and BGEZAL with a zero source. The newer MIPS32 manual
also lists PAUSE, giving 340 distinct words across both manuals and 339
in the MIPS64 index. The counts describe the indexed operands. A word
that encodes an older operation in Release 1 counts once under that
operation. Additional tests vary registers, condition fields, trap
predicates, shifts, prefetch hints and delay slots.

The [profile tests](../../test/isa/test_mips_manual.py) apply the release
assignments in Volume II, Appendices A and B. Release 1 excludes SPECIAL3
(bit fields, shuffles and RDHWR), SYNCI, DI, EI, shadow register moves,
high-half coprocessor moves and the .HB transfers. The rotate selector
encodes a shift on older cores. The EHB word acts as SSNOP and the PAUSE
word acts as SLL zero,zero,5.
On MIPS32, Release 1 also excludes COP1X, reciprocal and reciprocal
square root, long conversions and paired singles. MIPS64 already has
those operations. MIPS32 Release 1 reserves opcode 19 for user-defined
COP3 operations, outside the portable profile (Volume II §3.1 and Table
A.2, note 1). Both decoder paths validate the selected profile in
each slot, including a slot whose effects are annulled.

The inventory covers the classic base encodings and optional facilities
in the two cited editions. ELF selection excludes separately advertised
ASEs and CPU-specific ISA extensions. In particular the MIPS-3D ASE
entries in the COP1 and COP1X tables (MIPS32 Appendix A, Tables A.13–A.20)
include BC1ANY2, BC1ANY4, ADDR.PS and MULR.PS. They require that separate
extension. Paired-single base operations remain in scope. JALX requires
MIPS16e interworking. Compressed instruction streams, vendor extensions
and later architecture releases have no profile here.

The [delay-slot tests](../../test/isa/test_mips_slots.py) pair each of
the 32 delayed transfer examples with SYSCALL, BREAK and SDBBP at both
ends of the 20-bit code field. They assemble both limits in a BNEL
slot, including the two 10-bit operands of BREAK. They check the
eight-byte bundle and the independent four-byte instruction at its
second word. Vulkan checks the same transfer and exception combinations
with the largest code.
The [QEMU tests](../../test/test_recr_mips.py) run a live exit SYSCALL
in a slot, move a branch with an annulled trap into a trampoline and
check that two functions share an outlined body only when the slot
is always annulled and no other transfer enters it.

Set `MIPS_AS=mips64-linux-gnu-as` to check every example against GNU
binutils with 64-bit FPRs enabled. With the default Zig toolchain, the
tests assemble the scalar corpus and check the additional forms using
the pinned manual encodings. Both configurations check all 340 words on
each target, including rejection of the 47 N64-only forms on O32.

The [assembler corpus](../../test/isa/mips_cases.py) specifies operands
and canonical register effects. The [decoder tests](../../test/isa/test_mips.py)
check both lists below against the exercised mnemonics. Every legal EXT
and INS position and size is assembled, including the N64 doubleword forms.
The [malformed tests](../../test/isa/test_mips_malformed.py) cover reserved
fields, unsupported formats, invalid bitfields and the complete COP1
arithmetic and COP1X function matrices. Seeded cases randomize legal
registers, branch offsets and slots as well as prohibited operand fields.
The selected fields determine the expected effects and move before decoding.

Both ABIs support these forms.

```
add addu addi addiu sub subu slt sltu slti sltiu and andi or ori xor xori nor
lui movn movz movf movt clz clo seb seh wsbh ext ins sll sllv srl srlv sra
srav rotr rotrv mult multu div divu mul madd maddu msub msubu mfhi mflo mthi mtlo
lb lbu lh lhu lw lwl lwr sb sh sw swl swr ll sc
j jal jr jr.hb jalr jalr.hb beq bne blez bgtz bltz bgez bltzal bgezal
beql bnel blezl bgtzl bltzl bgezl bltzall bgezall bc1f bc1fl bc1t bc1tl
nop ssnop ehb pause sync syscall break teq tne tge tgeu tlt tltu rdhwr
mfc1 mtc1 mfhc1 mthc1 cfc1 ctc1 lwc1 ldc1 swc1 sdc1 lwxc1 ldxc1 swxc1 sdxc1
add.s add.d sub.s sub.d mul.s mul.d div.s div.d sqrt.s sqrt.d abs.s abs.d
neg.s neg.d recip.s recip.d rsqrt.s rsqrt.d madd.s madd.d msub.s msub.d
nmadd.s nmadd.d nmsub.s nmsub.d mov.s mov.d movf.s movf.d movt.s movt.d
movn.s movn.d movz.s movz.d cvt.s.d cvt.d.s cvt.s.w cvt.d.w cvt.w.s cvt.w.d
round.w.s round.w.d trunc.w.s trunc.w.d ceil.w.s ceil.w.d floor.w.s floor.w.d
cvt.d.l cvt.s.l cvt.l.d cvt.l.s round.l.s round.l.d trunc.l.s trunc.l.d
ceil.l.s ceil.l.d floor.l.s floor.l.d
teqi tgei tgeiu tlti tltiu tnei cache pref prefx synci sdbbp
mfc0 mtc0 di ei rdpgpr wrpgpr tlbp tlbr tlbwi tlbwr wait eret deret
bc2f bc2fl bc2t bc2tl mfc2 mtc2 mfhc2 mthc2 cfc2 ctc2 cop2 lwc2 ldc2 swc2 sdc2
luxc1 suxc1 abs.ps add.ps sub.ps mul.ps neg.ps madd.ps msub.ps nmadd.ps nmsub.ps
alnv.ps pll.ps plu.ps pul.ps puu.ps cvt.ps.s cvt.s.pl cvt.s.pu
mov.ps movf.ps movt.ps movn.ps movz.ps
c.f.ps c.un.ps c.eq.ps c.ueq.ps c.olt.ps c.ult.ps c.ole.ps c.ule.ps
c.sf.ps c.ngle.ps c.seq.ps c.ngl.ps c.lt.ps c.nge.ps c.le.ps c.ngt.ps
c.f.s c.un.s c.eq.s c.ueq.s c.olt.s c.ult.s c.ole.s c.ule.s
c.sf.s c.ngle.s c.seq.s c.ngl.s c.lt.s c.nge.s c.le.s c.ngt.s
c.f.d c.un.d c.eq.d c.ueq.d c.olt.d c.ult.d c.ole.d c.ule.d
c.sf.d c.ngle.d c.seq.d c.ngl.d c.lt.d c.nge.d c.le.d c.ngt.d
```

N64 adds these forms.

```
dadd daddu daddi daddiu dsub dsubu dclz dclo dsbh dshd
dext dextm dextu dins dinsm dinsu dmult dmultu ddiv ddivu
dsll dsll32 dsllv dsrl dsrl32 dsrlv dsra dsra32 dsrav drotr drotr32 drotrv
lwu ld ldl ldr sd sdl sdr lld scd dmfc1 dmtc1 dmfc0 dmtc0 dmfc2 dmtc2
```

RDHWR selectors 0–3 read CPUNum, SYNCI_Step, CC and CCRes. They use the
shared CP0 state. Selectors 4–28 are reserved. Implementation-defined
selectors 30 and 31 stay fixed. The indexed example uses CPUNum, which
both cited editions define. The optional selector 29 aliases UserLocal,
CP0 register 4 select 2. See MIPS32 Volume II table 3.31 and
[MIPS64 Volume III revision 3.12](https://faculty.kfupm.edu.sa/COE/mudawar/coe501/tools_manuals/MIPS64_Vol3.pdf#page=113)
sections 9.9 and 9.14 for the Release 2 definition.

CFC1 selector 0 reads the 32-bit, read-only FIR. CFC1 and CTC1 access
FCSR at selector 31. FCCR, FEXR and FENR (25, 26 and 28) access parts of
the same register. A partial write depends on the previous FCSR value.
See MIPS32 Volume II pp. 99 and 104–105 and MIPS64 pp. 104–105 and 110–111.
Every CTC1 rechecks the resulting FCSR (Volume II Figure 2.23).
A matching Cause and Enable pair or the unimplemented-operation cause
alone can expose the PC in EPC. Even FCCR and a zero write to FENR
preserve that cause. Only a zero-register write to FEXR or FCSR
guarantees that all causes clear. Other CTC1 writes stay fixed, including
in executable slots.

State tracking uses full 64-bit FPRs. N64 uses FR=1. MIPS32 Release 1
and fixed FP32 O32 ELF inputs use FR=0. Other Release 2 O32 inputs,
including FPXX, leave the runtime mode unspecified. Direct decoders can
select `fr=0` or `fr=1`. FR=0 doubles and high words require aligned
pairs. FR=1 permits individual registers including odd MFHC1 and MTHC1
operands (MIPS32 Volume II pp. 162 and 181). With unknown FR, keep both
possible aliases unless an odd double operand requires FR=1 for the
entire instruction. Paired singles, long conversions and LUXC1/SUXC1
require FR=1 and name a single FPR even on MIPS32. MOVF, MOVT, MOVN and
MOVZ retain a dependency on the old destination. Arithmetic and comparisons conservatively include
FCSR updates. Movable FP operations keep their bytes and stay outside
shared bodies and reordering. BC1 and BC2 branches relocate
with their slots using the same signed displacement checks as integer branches.

CP0 and CP2 each have a conservative shared state. The decoder treats the
implementation-specific fields and operations of CP2 as opaque.
Non-branch CP2 operations lack portable register, memory and hazard
semantics. CACHE can inspect or change tags and lines affected by fetching
relocated code. SYNCI can invalidate the line containing itself or the
instructions before the corresponding hazard barrier (MIPS32 Volume II
pp. 255–256). LL/SC and LLD/SCD require a contiguous reservation sequence
within a 2048-byte region. These operations stay fixed.
PREF and PREFX hints 0, 1, 4–7 and 25 can move.
Hint 30 can zero a cache line on a miss and stays fixed. Hints 21–24,
26–29 and 31 have implementation-specific behavior and stay fixed. The
decoder rejects reserved hints 2–3 and 8–20. This follows the later
Release 2 assignments in MIPS32 Volume II table 3.30 for both widths.
ERET and DERET have no delay slot or fallthrough. ERET also clears the reservation.
SDBBP uses the same exception and resumption model as BREAK.

CP0 instructions retain their order and stay out of shared bodies. MFC0
can move unchanged when reading PRId (15,0), Config1 (16,1), Config3
(16,3) or BadVAddr (8,0). The first three registers describe the CPU and
are read-only. BadVAddr records an earlier addressing exception, whose
entry clears pending hazards. N64 also permits DMFC0 for BadVAddr. DMFC0
on a 32-bit register has unpredictable results (MIPS64 Volume II p. 150).
The indexed examples use PRId for MFC0, BadVAddr for DMFC0, Status for
MTC0 and EPC for DMTC0.

Other CP0 register transfers stay fixed. A read of a writable register can depend
on the spacing after a previous CP0 write. Random can change as instructions
execute. Writes may affect the next fetch, interrupt delivery or a later
exception return. Config2 has implementation-specific writable fields.
CMGCRBase reflects a memory-mapped device register. Unknown selectors
have no portable move semantics. RDPGPR and WRPGPR depend on SRSCtl.PSS
and its write hazards (§9.22 in MIPS32). A discarded destination or
a read of the previous bank's zero register gives the same result in
every bank and permits an ordered move.
See Volume III revision 3.12, Tables 8.1–8.2 and 9.1,
[MIPS32 §§9.14, 9.26, 9.31 and 9.33](https://riteme.site/nscscc/doc/mips/Volume%20III%3A%20MIPS32%20Privileged%20Resource%20Architecture.pdf#page=79)
and [MIPS64 §§9.15, 9.27, 9.32 and 9.34](https://faculty.kfupm.edu.sa/COE/mudawar/coe501/tools_manuals/MIPS64_Vol3.pdf#page=86).
The [CP0 tests](../../test/isa/test_mips_cp0.py) vary all 256 register
and select pairs, assemble each movable read with every GPR, check it
in a branch slot and execute representative replay trampolines under
Unicorn. The [hook tests](../../test/test_recr_mips.py) distinguish
the adjacent PRId and EBase selectors in both byte orders.

Integer traps stay fixed when their predicate can be true. Equal operands
make TNE, TLT and TLTU harmless. Unsigned less-than also fails for any
source compared to zero. For an immediate trap with source zero, the
decoder tests the signed or unsigned comparison after sign extension.
See MIPS32 Volume II pp. 258–275 and MIPS64 pp. 355–373.

SSNOP preserves issue spacing and EHB clears execution hazards. Both
can move unchanged in order, preserving that spacing and the surrounding
sequence. SYNC with stype 0, 4 or 16–19 orders memory independently of PC
(MIPS32 Volume II Table 3.32, using the later Release 2 assignments for
both widths). Other stypes stay fixed because their semantics are reserved
or implementation-specific. Barriers cannot be reordered, extracted into
a shared body or displaced by a hook. An active issue or execution hazard
barrier also excludes outlining elsewhere in its function.

In Release 2, SLL with both registers zero has special meanings at shifts 1 (SSNOP),
3 (EHB) and 5 (PAUSE). PAUSE tests the reservation bit and may save PC + 4
in EPC. A delay slot cannot contain a branch, jump, ERET, DERET, WAIT
or PAUSE. EHB and SYNC are legal there. An executable fixed slot keeps
the whole bundle fixed, including on calls, and prevents outlining in
that function. See MIPS32 Volume II pp. 85, 120, 197–198, 226, 237 and 278.

SYSCALL, BREAK and SDBBP can execute in a delay slot. The saved
[EPC](https://faculty.kfupm.edu.sa/COE/mudawar/coe501/tools_manuals/MIPS64_Vol3.pdf#page=157)
or [DEPC](https://faculty.kfupm.edu.sa/COE/mudawar/coe501/tools_manuals/MIPS64_Vol3.pdf#page=199)
can expose the branch PC to the handler. The bundle retains its ordinary
successors and includes one unknown nonlocal edge for the handler.
The handler can resume after a call even when the callee never returns.

BNEL with identical registers, BGTZL with a zero source and BLTZL with
a zero source always annul their slot. The decoder validates the slot
but omits its effects. Relocation preserves its bytes and fixes up the
branch displacement. BLTZALL with a zero source also annuls its slot
but still writes PC + 8 to ra and stays fixed. Ordinary branches
execute their slot even on the untaken path. See MIPS32 Volume II
pp. 76, 81–85 and MIPS64 Volume II pp. 74, 81–86.

Only independent non-trapping integer operations that leave the stack,
link and reserved registers alone can enter a shared subroutine. Each
continuation must overwrite the old link before any read. A J with a
NOP slot skips reclaimed bytes before a fixed call. Single-block stack
tails ending in JR $ra with a NOP slot can instead share an exact suffix
through a non-linking jump.

## Reference scans

The CPU and Vulkan scan both byte orders for pointers and aligned
control transfers. The CPU also tracks LUI, ADDIU, DADDIU, ORI,
SLL, DSLL, DSLL32, integer copies, indexed COP1X accesses and common memory
offsets in linear instruction order. SLL keeps the low 32 bits of the
shifted value and sign-extends them on MIPS64. LUXC1 and SUXC1 round the
address down to a doubleword boundary.

A computed address and a memory access have separate effects. Loads and
stores protect every four-byte instruction word they touch, including the
entry and individual delay slots. A byte at entry + 1 protects the entry.
A doubleword can protect two instructions. Left/right merges use only
the transferred side of the aligned unit in the selected byte order.
Accesses from outside a function prevent removal and sharing. An internal
access to its own interior prevents sharing if the function survives.
That access alone cannot make the function reachable. Even a forced
hook rejects memory accesses overlapping its entry window. Direct patch
validation checks the actual touched words. A computed address with
an unresolved use retains the conservative eight-byte overlap check.
A load or store from an unlisted caller also protects a replacement body.

The scan retains alternate values at conditional moves, shadow-set copies,
forward branches and annulled slots. It also keeps the original base after
an in-place SLL or an in-place ADDU, DADDU or OR with a separate nonzero
register. An unmodeled operation can reverse the shift or remove the index.
The scan stops if these updates leave more than 4,096 possible bases or an
operation needs more than 4,096 address pairs. Full register overwrites
discard stale definitions. A return ends the linear path after its slot.
Pending forward branches can still reach the slot or bypass the return.

ELF instruction construction scans use executable mappings. Pointer scans
cover mapped memory outside validated plain ELF unwind records. For
static ELF, the scanner reads the global pointer
from `.reginfo`, the register record in `.MIPS.options` or the `_gp` symbol.
It follows pointer-width loads relative to that register, including local
GOT page entries followed by a signed low part. It also recognizes the
three GP-relative literals skipped by the musl entry BAL. This analysis
can overestimate references across unrelated instructions and cannot
resolve arbitrary PIC code or computed addresses. Include additional
indirect entries in the metadata. Use `--vulkan` to require
Vulkan. CUDA is unsupported.

## Safety mutation checks

The following tests caught isolated mutations of the indicated checks.
The [ISA tests](../../test/isa/test_mips.py) exercise the decoder and
outliner. The [profile tests](../../test/isa/test_mips_profiles.py) vary
the release, FPR model, access bounds and hazard operands. The [recr tests](../../test/test_recr_mips.py) cover placement
and CLI failures. The [Vulkan tests](../../test/gpu/test_mips.py) compare
the two scan paths and the resulting builds.

| Tests | Changed or disabled checks |
| --- | --- |
| `test_release_flags`, `test_o32_fp_flags` | Propagating the ELF release and FP mode to the uplifter, split imports and patch targets |
| `test_release_slot`, `test_manual_profiles`, `test_odd_high_half` | Release gating, PAUSE and its slot restriction, FR=1 requirements and aliases, odd FPR rejection and acceptance |
| `test_invalid_profile`, `test_fr_one_assembly` | Invalid release and FR combinations, mixed even and odd FR=1 operands |
| `test_control_selectors` | Potential CTC1 exceptions, clearing causes with zero and retained Cause.E in FCCR and FENR |
| `test_ordered_barriers`, `test_ordered_slot`, `test_link_proof` | Unknown and standard SYNC types, .HB, annulled barriers and outlining across hazards |
| `test_unsafe_hook`, `test_unsafe_window`, `test_continuation_shape` | Hook and patch barriers, handler release and FP mode validation |
| `test_shadow_operands` | Previous-bank reads and writes with observable effects |
| `test_manual_form`, `test_access_boundaries`, `test_musl_address_recovery` | IR widths, byte rounding, exact unaligned targets, second words, merge direction, LDL/LDR and GP-relative byte loads |
| `test_unlisted_mips_replacement`, `test_mips_patch_read` | Unlisted accesses to replacement bodies, adjacent and overlapping loads and unresolved addresses at patch sites |
| `test_code_as_data`, `test_local_code_read` | Entry reads, forced hooks, protecting a live self-read and freeing a body referenced only by itself |
| `test_wrapped_branch`, `test_wrapped_trampoline_bounds`, `test_last_instruction_fallthrough` | Native address width, PC + 4, limits, target validation, source-relative placement bounds and wrapped continuation |
| `test_zero_branch_predicates`, `test_manual_form` | BLEZ and BGEZ variants on zero, BEQ and J flow, skippable links and extra scan references |
| `test_register_trap_predicates`, `test_immediate_trap_predicates` | Register equality, signed versus unsigned comparisons, sign extension and zero operands |
| `test_control_selectors`, `test_reserved_operands` | Legal and reserved RDHWR selectors, opaque hardware registers, read-only FIR and partial FCSR writes |
| `test_zero_shift_aliases`, `test_prefetch_hints`, `test_paired_fields` | Barrier aliases, PAUSE dependencies and EPC, prefetch fields, implementation-defined hints and PrepareForStore |
| `test_manual_form`, `test_invalid`, `test_link_proof`, `test_unsafe_hook` | Nested transfers, WAIT and PAUSE, fixed slots on returns and calls, unsafe trampoline slots and forced indirect jumps |
| `test_exception_slots`, `test_slot_continuation`, `test_exception_call_extent` | Exception opcode and code fields, system state, separate slot scans, handler edges, jump fallthrough and no-return call metadata |
| `test_unlisted_mips_call_continuation`, `test_unlisted_mips_noreturn_entry`, `test_unlisted_mips_continuation_wrap` | Reachable continuations through omitted callers, conditional and unconditional links, handler paths, native-width wrap and function removal under QEMU |
| `test_annulled_slot_moves`, `test_annulled_slot_effects`, `test_executable_trap_slot` | Branch-likely predicates, register equality, zero sources, REGIMM selectors, slot effects, handler suppression and preservation of relocated slot bytes |
| `test_annulled_slot_legality`, `test_link_proof`, `test_unsafe_hook` | Validation of skipped words, fixed calls with active or annulled slots and moving an executable BREAK into a trampoline |
| `test_annulled_slot_outline` | Equal and different BNEL operand registers, and protection of an independent entry at PC + 4 |
| `test_system_fields`, `test_manual_form` | CP0 selectors and reserved fields, TLB and exception opcodes, CP2 width and operation fields, immediate traps and cache barriers |
| `test_extended_operands`, `test_manual_form` | CP0 UserLocal alias, cache tag loads and stores, shadow register aliases, ERET reservation, SDBBP flow, FPR width and paired conditional writes |
| `test_paired_fields`, `test_fp_opcode_matrix`, `test_reserved_operands` | Even paired FCCs, conversion formats, unused operands, PREFX and unaligned indexed memory fields |
| `test_cache_addresses`, `test_shadow_copy`, `test_bc2_likely_slot` | Indexed and SYNCI references, ignored low address bits, alternate register banks and annulled slots |
| `test_mips_vulkan_manual`, `test_unsafe_hook` | Missing exception returns or SDBBP from transfer scans and moving DI into a trampoline |
| `test_reserved_operands` | COP1 and COP1X reserved fields, O32 double pairs, FCC selectors, MOVF/T, RDHWR, DSBH and DSHD |
| `test_forbidden_bitfields`, `test_fp_opcode_matrix` | O32 width restrictions, doubleword bitfield limits and FP conversion formats |
| `test_form_corpus`, `test_system_forms`, `test_transfer_forms` | FP state, paired and high-half accesses, conditional writes, FP outline exclusion, UserLocal and ABI effects |
| `test_conditional_pointer_copy`, `test_fp_links_and_indexed_addresses` | Either outcome of conditional copies, reads of ra and indexed FP memory references |
| `test_mips_vulkan_flow_corpus` | Removing non-branch coprocessor words from Vulkan control-flow candidates |
| `test_invalid`, `test_code_address_overflow` | Address alignment, address width, bundle ends on decode and relocation, nested transfers and fixed instructions in slots |
| `test_form_corpus`, `test_branch_corpus`, `test_jump_region_and_call_link` | Fixed instruction relocation, signed displacement limits and PC + 4 region |
| `test_link_proof`, `test_narrow_skip_rejected` | Reads of ra, potential slot annulment, reservation context, interior calls and room for a skip |
| `test_outline_operands` | Trapping operations, reserved inputs and outputs, stack base, stack operand and frame restore direction |
| `test_forward_references`, `test_annulled_slot_address`, `test_address_combinations` | Forward joins, skipped slot writes and bounds on combinations |
| `test_sll_indirect_destination`, `test_sll_address_references`, `test_address_overwrites` | Missing SLL propagation, word truncation and sign extension, shift counts, destination selection, branch alternatives, unknown inputs and reserved fields |
| `test_sll_restored_base`, `test_sll_restored_indexed_base`, `test_sll_candidate_limit` | Losing the original base through a shift or a temporary index and exceeding the bound on alternative values |
| `test_address_overwrites`, `test_return_address_scan`, `test_return_slot_reads_link` | Stale constants, partial writes, annulled slots and forward branches across returns |
| `test_address_scan_data_segment`, `test_musl_address_recovery` | Executable mappings, startup literals, O32 and N64 GP records and GOT page loads |
| `test_slot_reference_protects_function`, `test_mips_jalx_scan` | Slot entries and conservative JALX destination calculation in unlifted bytes |
| `test_reject_flags`, `test_mips_rejects_required_cuda` | ELF flag mask and explicit CUDA rejection |
| `test_unsafe_hook`, `test_self_read_in_entry`, `test_pic_original` | Entry in an external delay slot, stealing calls, reads of patched words and imports using t9 for GP setup |
| `test_static_relocations`, `test_implicit_high_carry` | Relocation bounds, alignment, opcode, supported kinds, missing low part, high-part carry and implicit addend pairing |
| `test_relocation_reach`, `test_n64_truncated_high_pair` | Address width and missing upper parts of N64 addresses |

The address-width and CUDA tests also check the diagnostic because a
later field write or unavailable device backend can independently fail.
The tests assume correct function extents and ABI metadata. They cannot
establish that every indirect target is present in an export.
