# Cortex-M and ARMv7-A

The shared decoder handles Thumb-2 on Cortex-M3, M4, M7, M33 and ARMv7-A.
[ARM state](../armv7a.py) shares the register model and implements separate
word-aligned A32 flow, reference recovery, relocation and outlining.

The [manual index](../../test/isa/manual/arm.txt) pairs assembly and GNU
encoding bytes with Arm DDI 0403E.e A7.7, DDI 0406C.c A8.8 and, for M33
additions, DDI 0553A.e C2.4. The [operand rules](../../test/isa/arm_manual.py)
derive state and control flow from the source, applying the [IR contract](../../ir.md)
and [AAPCS32](https://github.com/ARM-software/abi-aa/blob/main/aapcs32/aapcs32.rst)
sections 6 and 7.1.2 for calls. The [profile tests](../../test/isa/test_arm_manual.py)
assemble each source and any displaced operand separately. A second PC
must exercise an encodable move unless the rule identifies an observable
PC or required execution context. This includes moving CBZ and CBNZ back
to keep their targets within the forward-only encoding.

## Cortex-M3 base instructions

The backend decodes little-endian ARMv7-M Thumb instructions with Capstone.
The [GNU-assembled inventory](../../test/isa/cortex_m3_cases.py) follows the
Cortex-M3 instruction set and records the state and flow expected for each
case. The [corpus tests](../../test/isa/test_cortex_m3_corpus.py) check exact
bytes, GNU instruction widths, canonical reads and writes, flow edges, and
each proper byte prefix. The relocation tests also check fixed encodings at
the other halfword alignment and rejection of context-dependent moves.

| Corpus group | Instruction forms and operand variants |
| --- | --- |
| ALU | Narrow and wide register and immediate arithmetic, carry, logical, compare, shift and rotate operations, high registers and SP, multiplication, accumulation and division |
| Bit operations | Byte reversal, sign and zero extension with rotation, CLZ, RBIT, bitfields, and saturation |
| Memory | Byte, halfword, word, and doubleword accesses, signed loads, register and immediate offsets, scaled indices, writeback, stack and multiple-register transfers, prefetch, and exclusives |
| Control and system | Narrow and wide branches, compare-and-branch, calls and returns, table branches, exceptions, hints, barriers, and special-register access |

ARM-state changes, post-v7-M instructions, DSP and floating-point extensions,
coprocessor instructions, and reserved operand combinations are outside the
M3 decoder. The malformed suite covers rejected encodings and invalid
IT sequences. IT predicates are applied when lifting a contiguous function.
The [execution walk](../../test/test_interior_control_flow.py) through
unlisted Thumb code tracks ITSTATE separately for each incoming path.
A skipped branch, return or call to a non-returning function can reach the
following instruction. IT AL always executes the transfer. BL and BLX
report their explicit destination exactly once even if PC + 4 wraps to
zero or equals that target. An active IT block cannot cross into a listed
function because that function is lifted without the incoming ITSTATE.

References use even code addresses. Pointer reads consider every mapped byte
offset for a little-endian 32-bit value and clear its Thumb bit. Direct flow
scans consider halfword-aligned starts. Address construction recovery covers
narrow and wide ADR, PC-relative literal and prefetch operands, and immediate
moves. Narrow MOVS, wide MOV or MOVS, and MOVW supply both a complete value
and a possible low half for MOVT. For example, `movs r0,#129` followed by
`movt r0,#2048` builds the Thumb pointer to `0x08000080`. The scanner
normally matches both halves independently within a mapping and can read a
consecutive MOVT across a mapping boundary. This covers register copies,
instruction scheduling and addresses formed across function boundaries.

The [literal access tests](../../test/isa/test_arm_literals.py) cover each
halfword touched by a byte, halfword, word or doubleword load or A32 store.
The [FP transfer tests](../../test/isa/test_armv7a_fp_transfers.py) extend
this check to 128-byte A32 register lists.
An access can start at an odd address, cross a function boundary or wrap
at 32 bits. Both A32 and Thumb scans protect a function even when only the
second halfword of an instruction is accessed. ADR and prefetch hints
form addresses without accessing the instruction bytes.

The second half of a wide Thumb instruction can resemble a literal load
or the first half of one. The scanner discounts that reading only inside
a lifted block after checking alternate entries. An unresolved local
transfer, a possible wide instruction straddling the preceding boundary,
or an alternate entry into the second halfword keeps the read. The original
address remains a possible reference in either case. Entry checks use the
unrestricted whole-image scans described below.

During whole-image reference recovery, an unconditional MOVW immediately
followed by MOVT on the same register can establish the low half for that
MOVT alone. Both instructions must share a lifted block with a single
fallthrough into MOVT. An unresolved transfer in their function, an IT
predicate, or another possible entry at MOVT or the second halfword of
MOVW prevents this refinement. The check uses the original pointer, branch
and address scans across all mappings, plus ELF, Ghidra and raw entry
metadata. The low half remains available to other MOVT instructions.

This analysis assumes compiler-generated code where indirect transfers
between functions use function entries or other identified targets. Describe
contiguous functions without embedded literal pools and include any
application-specific indirect entries in the raw manifest or export.

Direct branches, ADR, supported literal accesses and prefetches retain their
original width when relocated. Decoded PC-relative operands and fallthrough
addresses wrap at 32 bits. Generated jumps and outline calls use linear
placement bounds. A32 ADR can use either ADD or SUB when its immediate
is encodable as a rotated byte. An A32 ADR writing PC is a direct
interworking branch (DDI 0406C.c A8.8.12). Its target in the IR is even.
The encoded result keeps bit zero to select Thumb. An even result with
bit one set cannot select ARM state. Hook placement checks the possible
offsets inside each free range and in new ELF space. A32 literal LDRD uses a
direction bit and two immediate nibbles. Thumb literal LDRD uses a
direction bit and a word-scaled offset. Loading PC from a literal still requires a
fixup based on aligned PC + 4. An indirect branch using a register alone
retains its bytes. The fixed-address encoder rejects placements
outside the original encoding's range, unsupported PC uses, and displaced IT
members. A Thumb BL to the next instruction can expose its original PC
through LR and stays fixed. An ordinary Thumb BL cannot move to a PC where
its target would become the continuation. This check uses wrapped addresses
for decoded calls and leaves the untargeted outline placeholder available.

For A32 and Thumb single-register loads and stores with writeback, the base
cannot be PC or the transferred register, including single-register PUSH
and POP aliases. Thumb byte and halfword transfers exclude SP and PC as
data. A32 excludes PC as the register offset. Doubleword writeback excludes
PC and both data registers. Thumb STRD can store the same register twice.
LDRD requires distinct destinations. A32 doubleword transfers require an
even register followed by the next register, excluding PC.

The [synchronization tests](../../test/isa/test_arm_manual.py) check
register restrictions for exclusive accesses and M33 acquire/release
instructions. PC cannot supply the base or a register operand. Thumb
allows SP as a base only. A32 can also use SP as a data register.
An exclusive store's status register must differ from the base and
all stored registers. LDREXD needs two distinct destinations. Thumb
STREXD can store the same register twice.

The address of a barrier, special-register access or acquire/release is
independent of its operands. Moving one assumes unchanged execution order
and processor context. System state prevents reordering and outlining.
Both C hooks and assembly patches reject displaced windows that access
this state. A write that can remap instruction fetch or change the bank
seen by the following instruction requires the original context.

The outliner emits a four-byte BL and a two-byte BX LR. It admits a subset of
nontrapping, register-only Thumb instructions and checks every continuation
for an LR read before a definite overwrite or an ABI return through the
stack. A recursive BL to the function entry and a narrow or wide ADR
targeting an address outside the function keep their original PCs. An
outline call before either returns to a B.N or B.W over the reclaimed
bytes. Other PC-relative uses, local address materializations, calls into
the function interior, IT, system or exclusive-monitor instructions, and
external references to interior instructions exclude the function.
Thumb ELF outlining is disabled for images carrying EHABI unwind recipes.

For single-block functions ending in BX LR, a B.W can share identical
endings with immediate-offset word loads and stores through SP. The
ending can include a narrow ADD to SP and a wide POP restoring LR.
The branch preserves SP and LR even if a stack access faults.

CUDA and Vulkan scan Thumb pointers and direct flow candidates from the mapped image.
Range decoding classifies direct flows and common narrow arithmetic and NOP
encodings on the device. Capstone validates direct flows and classifies the
other encodings. The backend uses the shared GPU outline matcher and falls
back to scalar scans on ordinary runs when acceleration is unavailable.

For both ARM and Thumb, the decoder reuses the most recent immutable set of
pointer targets with both encodings of the Thumb bit. It rebuilds the set
for mutable inputs. Vulkan uses scalar scans for ranges smaller than 4 KiB
or with more targets than bytes. A build requiring a device scan still
dispatches its first eligible range, even on a small image.

Forced Thumb hooks can rejoin an entry halfword split by Ghidra's Thumb
address marker. They can also cover a narrow conditional branch and its
fallthrough within a verified entry range.

Run the [Cortex-M3 pcre2 workload](../../test/e2e/README.md#arm-pcre2-firmware)
with `make -C test e2e-cortex-m3`. It executes three calls to an outlined
body on Unicorn and compares the original and compacted result streams.


## Additional profiles

The [profile tests](../../test/isa/test_arm_profiles.py) assemble DSP,
VFP, acquire/release and A32 examples. The compiler and extension object
must agree with the selected profile and float ABI. Raw declarations must
match the hardware. The disassembler recognizes the profile's optional
instructions independently of the calling convention.

- ARMv7E-M adds parallel arithmetic, saturation, multiply-accumulate and
  selection. GE and sticky Q alias xPSR. Only the operations whose
  pseudocode sets GE or Q write those bits. Parallel saturating operations
  such as QADD16 leave Q unchanged. M4F supports single precision.
  M7 additionally supports FPv5 and double precision.
- M33 supports ARMv8-M Mainline including the stack-limit registers. Acquire
  and release operations are system barriers. Security transitions and
  nonsecure register access remain excluded.
- Thumb FP operations include arithmetic, VCVTB and VCVTT conversions,
  transfers, scalar loads and stores, multiple-register stack operations
  and status transfers. Each S register aliases its D register. Writing
  one half reads the other half unless the instruction replaces both.
  FP operations conservatively read and write FPSCR. On FP-capable
  profiles a call can read and clobber D0–D7 and FPSCR. ARMv7-A calls
  can also clobber D16–D31. Exceptions expose the entire FP bank.
  Literal VLDR uses a signed, word-scaled offset of up to 1020 bytes.
  A VMOV that writes two core registers needs distinct destinations.
  Both data sources may be identical for the opposite direction.
  Deprecated FLDMX and FSTMX also transfer FP registers and memory.
  The extra word in their odd immediate affects writeback only. The
  register list cannot extend beyond D15 (DDI 0406C.c A8.8.50).
  M-profile FP status transfers access FPSCR. M profiles exclude NEON.
- A32 handles integer data processing, register and immediate shifts,
  multiply, loads/stores, stack and multiple transfers, B, BL, BLX,
  BX and stack returns. A32 B uses PC + 8 and a signed 24-bit word offset.
  Register shifts read Rs, including LR, even if a disassembler reports
  it only as part of another operand. Long multiply requires distinct
  destination registers in both instruction states.
  Relocation supports direct branches, encodable ADR, LDR/B, STR/B, VLDR
  and VSTR through PC, PLD and PLI. LDRD, LDRH, LDRSB, LDRSH, STRD and
  STRH literal forms split an eight-bit displacement across two nibbles,
  with a separate direction bit. Their maximum byte displacement is 255,
  including in trampolines. VSTR uses the same word scale and 1020-byte
  limit as VLDR. A32 PC-based immediate stores without writeback keep the
  target at PC + 8 plus the signed offset. Storing PC itself exposes the
  original PC, even when PC is also the address base. Register-offset
  accesses through PC also stay fixed. Thumb VSTR cannot use PC.
  A32 VLDMIA and VSTMIA permit a PC base without writeback. Their lists
  begin at PC + 8 and have no displacement. A single S or D register can
  use the same-width VLDR or VSTR encoding after a move (A8.8.332–333,
  .412–413). Longer lists stay fixed. Thumb forbids PC as a list base.
  The [transfer tests](../../test/isa/test_armv7a_transfers.py) assemble
  both placements and execute all six store forms in Unicorn.
  The reference scan also checks MOVW low halves. It treats rotated MOV
  and MVN immediates as both complete addresses and possible low halves
  for MOVT, clearing the Thumb bit. MOVW and MOVT scans exclude Advanced
  SIMD encodings in the unconditional space.
  Predicated data processing retains the encoded condition at a new PC
  with the same flags. A conditional LR write or return cannot prove LR
  dead on the fallthrough path. Existing A32 calls and ADRs keep their
  PCs across outlining. Windows use unconditional register-only ALU
  instructions or a tail branch to a shared stack suffix ending in BX LR.
- A-profile CPSIE and CPSID accept the asynchronous abort mask as well
  as IRQ and FIQ masks, including wide Thumb encodings (DDI 0406C.c
  B9.3.1–2). CPS with a mode operand accepts allocated modes and stays
  fixed because a mode change can switch register banks. CPS cannot be
  inside IT. SETEND and HVC are also forbidden in IT. A-profile MRS
  CPSR and its APSR spelling can observe the endianness and interrupt
  masks, so they read system state as well as flags (B9.3.8).
- ELF mapping symbols distinguish A32, Thumb and literal data. Ghidra XML
  REGISTER_VALUE_RANGE records for TMode and saved context register ranges
  can supply state when symbols are absent. Mixed raw manifests can declare
  state per function. A split hook requires the same state in every range.
- Both decoders scan all mapped bytes against shared targets, including
  alternate halfword entries. Thumb MOVW/MOVT proofs check A32 references
  too. Each outliner pass sees only candidates of its own state. Both
  passes draw from the same remaining space.
- A32 `R_ARM_CALL` accepts BL and immediate BLX. Mixed builds use GCC
  per-function target attributes and long calls.
  Function pointers carry the destination state. Direct interworking
  calls require a checked BLX, including the A32 H bit and aligned Thumb
  PC base. Cross-state direct jumps are rejected. Extension code sections
  must each contain one instruction state. Recr preserves the tails of
  replaced functions in mixed builds. ELF32 PIE is unsupported.

### ARMv7-A extensions

The [Advanced SIMD inventory](../../test/isa/manual/armv7a_neon.txt)
covers the NEON operations in DDI 0406C.c A8.8.277–423 for A32 and T32.
Qn spans D(2n) and D(2n+1). A lane insert or load preserves the other
lanes, so it reads the old D register. Structure loads and stores track
the whole register list, base and optional post-index register. Lists
cannot wrap past D31. The [SIMD tests](../../test/isa/test_armv7a_neon.py)
check both states, including encodings that would resemble A32 ADR or
MOV instructions if the unconditional prefix were ignored.

The [CP14 inventory](../../test/isa/manual/armv7a_cp14.txt) and
[operand rules](../../test/isa/armv7a_cp14.py) follow DDI 0406C.c
C1.1, C6.4 and C8.3. They cover the required Debug interface, the
architected v7 and v7.1 Debug selectors, and the 64-bit DBGDRAR and
DBGDSAR reads with LPAE. Only DBGDSCRint permits MRC to APSR_nzcv.
Debug communications channel (DCC) transfers update system state and
LDC/STC access one word. With PC as the base, A32 LDC/STC and T32 LDC
can rebase a scaled displacement by up to 1,020 bytes in either direction.
The unindexed A32 form has an option byte and no displacement, so it
stays fixed. The [tests](../../test/isa/test_armv7a_cp14.py) also check
the ThumbEE and Jazelle control registers defined in A2-14 and A2-16.
Actual register availability and access depend on CPU options and privilege.

The [CP15 inventory](../../test/isa/manual/armv7a_cp15.txt) follows
DDI 0406C.c B3.17.2, B3.18, B8 and C12. MRC/MCR and MRRC/MCRR use
the VMSA register selectors and access directions, including optional
security, virtualization, large physical addresses, timer and performance
monitor registers. A selector's availability and privilege level still
depend on the CPU and mode. Transfers access system state. Cache and TLB
maintenance, translation operations and data barriers also order memory.
Reads such as TPIDRURO and writes such as TPIDRURW can move in unchanged
context. Writes to translation controls and all TLB invalidations can
change where instruction fetch resolves, so they stay fixed. Data TLB
operations also affect a unified TLB (B4.2.2, Table B4-36). SCR writes
can select another bank of translation tables via NS (B1.5.1 and B3.3.3).
See the [selector tests](../../test/isa/test_armv7a_cp15.py).

The [system inventory](../../test/isa/armv7a_system.py) covers the A32 and
T32 exception, User bank, status and banked-register transfers from B9.2
and B9.3, plus PLDW and BXJ. HVC and SMC expose the exception PC and
saved state. RFE, ERET, SUBS PC and related ALU forms, and LDM returning
through PC with the S bit set are exception returns. They restore CPSR
and have no sequential successor unless predicated. SRS stores LR and
SPSR through the selected bank's SP. The [system tests](../../test/isa/test_armv7a_system.py)
check movement in the same privilege and register context. These operations
remain ineligible for shared bodies and displaced hook windows.

A32 [ALU exception returns](armv7a_alu.py) use either a modified
immediate (B9.3.20 A1) or an immediate shift of a register (A2).
Both operands can read the same PC, equal registers can cancel, and a
shift or mask can discard every variable bit. RRX and the arithmetic
use the same incoming carry. For each carry permitted by the predicate,
the decoder reports destinations that are independent of unknown
registers after alignment. BranchWritePC (A2.3.2) uses the state restored
from SPSR. The decoder lists the word-aligned ARM address before the
halfword-aligned Thumb address and removes duplicates. The reference
scan keeps even a target at the next instruction. Only a failed predicate
falls through.

Relocation preserves the entire 32-bit result before alignment for
both carries. The encoder first checks the original bytes. It then tries
modified immediates and immediate shifts, preferring the same or a
paired operation. ADCS can use SBCS with a complemented operand. Swapping
operands can use RSB in place of SUB or RSC in place of SBC. Other
operations from B9.3.20 may express the same result because the restored
CPSR supplies the flags.

A PC-dependent form has at most one variable register. The substitutions
introduce no new register. When PC wraps to zero, `ADCS pc,pc,r1,lsl #1`
can use `ADCS pc,r1,r1`. Only this arithmetic alias uses the register
twice. At fixed carry, each shifted bit is constant or copies one input
bit. Logic against constants can also invert individual bits. Every result is
therefore a constant plus a weighted sum of those bits modulo 2³².
For a changed expression the encoder verifies the constant and every
weight for both carries. A successful move records the actual reads
of the new encoding. The [return tests](../../test/isa/test_armv7a_exception_return.py)
execute SUBS and RRXS in supervisor mode. The [substitution tests](../../test/isa/test_armv7a_return_fixups.py)
check predicates, wrapping PCs, shifts and register effects against GNU
assembly.

An explicit exception return into a C hook window can resume in the
interrupted context. Recr rejects that window, including the first
instruction, even with `@@`. Such returns from other code also prevent
reusing the referenced body of a replacement. The [hook tests](../../test/test_recr_arm_returns.py)
cover local and unlisted handlers, both instruction states and inline data.

The decoder targets ARM and Thumb state. On a processor with the optional
ThumbEE extension, two [transition instructions](../../test/isa/test_armv7a_transitions.py)
also execute in ordinary Thumb state (DDI 0406C.c A9.3.1). LEAVEX then
acts as a movable NOP. ENTERX is a fixed transfer to PC + 4 in ThumbEE
state. Neither is permitted in IT. The uplifter rejects ENTERX in a
declared body or on a reachable unlisted Thumb path before interpreting
the next bytes. BXJ models a transfer out of the current instruction stream.
ThumbEE and Jazelle instruction streams,
implementation-specific coprocessor operations and separately specified
trace interfaces remain outside this backend. The [device tests](../../test/gpu/test_armv7a.py)
compare the extension inventories with batched device flow decoding.

For example, A32 `mov r3,#128` followed by `movt r3,#0x800` builds
`0x08000080`. The scan reports the reference at the low write. It considers
MOVT immediates across all mappings, so a branch or register copy can
separate the two instructions. To avoid mistaking unrelated constants for
addresses, it follows direct branches and simple arithmetic for up to 16
instructions. An unconditional immediate write that replaces the register
without reading it ends that path. A possible copy, call, unknown instruction
or exhausted search budget keeps all matching high halves as candidates.

Run `make -C test e2e-recr-arm` for the ARM workloads. The end-to-end tests
use QEMU user mode for Linux-compatible code and Unicorn M-profile models
for the DSP hook. CUDA and Vulkan batch A32 direct branches. Vulkan also
scans for matching B, BL and immediate BLX targets and possible conditional
fallthroughs. Capstone checks predicated indirect branches. The host
resolves ADR and static exception return candidates from the Vulkan scan.
