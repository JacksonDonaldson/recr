# x86-64 ISA

The x86-64 backend uses Ghidra's SLEIGH processor specification.
SLEIGH defines the
address spaces, registers, context variables, disassembly semantics, and
P-code semantics we need for the IR.

## Layout

```text
isa/x86_64/
  __init__.py       # exports X86_64ISA
  isa.py            # decoding, outlining checks, stack-space biasing
  ghidra/           # pinned Ghidra 12.2 x86-64 language files
  test/             # NASM assembly fixtures
```

## Ghidra specification

The production decoder uses `ghidra/intel64.sla`, built with
[local corrections](../../other_peoples_bugs.md#ghidra-122-x86-changes-shared-by-both-modes).
The directory also contains these stock Ghidra 12.2 files.

- `x86-64.sla` — original compiled SLEIGH specification for strict checks
  of upstream behavior against Intel SDM requirements.
- `x86-64.slaspec` — top-level SLEIGH source. Rebuilding it requires the rest
  of Ghidra's `Processors/x86/data/languages` tree.
- `x86-64.pspec` — processor spec for `x86:LE:64:default`.
- `x86.ldefs` — language definitions used to locate the spec.

The [EVEX prefix tests](../../test/isa/test_x86_evex.py) follow
[Intel SDM vol. 2A §2.7, including Table 2-50](https://cdrdv2-public.intel.com/782156/325383-sdm-vol-2abcd.pdf).
An earlier 66H, F2H, F3H or long-mode REX prefix makes the encoding
invalid. The decoder remembers the presence of these prefixes even when
a second prefix changes the operand size again. Memory examples exercise
legal 67H address overrides and FS or GS segment overrides.
[Table 2-42](https://cdrdv2-public.intel.com/843847/253666-sdm-vol-2a-dec-24.pdf#page=74)
requires a nonzero writemask for EVEX.z. A memory or mask-register
destination cannot use zeroing. A store-direction opcode with a vector
register destination can still use zeroing when it supports writemasking.
In both modes, unused EVEX.vvvv and V′ must encode ones. VSIB uses V′
as an index extension and has separate rules. The data moves, compressions
and expansions in the [EVEX tests](../../test/isa/test_x86_evex.py)
reserve EVEX.b. For VMOVSH, VMOVSS and VMOVSD, the register form uses
vvvv/V′ for a source while the memory form reserves it.

Source tag:
[`Ghidra_12.2_build`](https://github.com/NationalSecurityAgency/ghidra/releases/tag/Ghidra_12.2_build),
`Ghidra/Processors/x86/data/languages/`.

## Python interface research

Existing Python interfaces wrap Ghidra's SLEIGH library, but none expose both
the complete address-space/symbol metadata and an encoder suitable for
codezip's reassembly requirements.

Alternatives:

- **PyGhidra** (official): exposes the full Ghidra Java API, including the
  complete SLEIGH address-space and symbol tables. It needs Ghidra and a JDK
  and is much heavier.
  [PyGhidra README](https://github.com/NationalSecurityAgency/ghidra/tree/master/Ghidra/Features/PyGhidra)
- **ghidra_bridge / Ghidrathon**: Python scripting inside or against a running
  Ghidra instance; useful for full-API access but not a standalone parser.
- **libsla**: Rust bindings to Ghidra's SLEIGH library, not a Python package.
  [libsla](https://crates.io/crates/libsla)
- **lifting-bits/sleigh**: C++ build and CLI for SLEIGH, no maintained Python
  binding. [lifting-bits/sleigh](https://github.com/lifting-bits/sleigh)

Chosen approach: parse the compiled `.sla` directly in `isa/sleigher/`. It
exposes the full address spaces, symbol table, and the encoding path needed for
instruction relocation.

## Reassembly

Ghidra's Java assembler (`ghidra.app.plugin.assembler.Assemblers`) is generic
over SLEIGH languages and can assemble x86-64. With Ghidra 12.2 headless:

```text
ADD EAX,0x20                 -> 83c020
MOV RAX,0x1122334455667788   -> 48b88877665544332211
```

It does not guarantee the encoding length or form we want. For example, at
`0x400000` it assembled `JMP 0x401070` as `66e96c10`, a 16-bit relative form.
Any use of the assembler must therefore constrain selection and verify the
result with disassembly, `can_encode`, and length checks.

Full state-space access is available through the Ghidra `Language` API:

- `Language.getAddressFactory().getAllAddressSpaces()`
- `Language.getRegisters()` / `Language.getContextRegisters()`
- `Language.parse(...)` for the matched `InstructionPrototype`

## Forward branches in both x86 modes

Outlining can move a short branch and its local label together. A branch
with a displacement of +127 still fits when both move back four bytes.
If the original label is out of reach, the [outliner](../../optimizers/outliner.py)
reserves the branch width until the new label address is known. It retargets
the branch at the original PC, then checks `can_encode` before moving that
instruction. Both encodings must fit the original width. A missing label,
a rejected move or a new label too far from the original PC prevents
the rewrite. Calls, context-dependent instructions and branches to other
functions cannot use this retry.

The [branch tests](../../test/optimizers/test_outliner.py) exercise both
outcomes of a conditional jump in Unicorn, including a second shared
sequence between the branch and its target.

For a new x86-64 shared body, the outliner intersects the ranges reachable
by its rel32 calls or tail jumps with the ranges allowed by the body's
RIP-relative operands and any direct exit. Each range can wrap through
zero. An EIP-relative disp32 reaches
any 32-bit operand address. The outliner considers interior starts and
validates the instructions at the chosen address before writing.

## Near transfers in long mode

Direct transfers, continuations and RIP-relative operands use unsigned
64-bit addresses. Adding a signed displacement to the next RIP can wrap
through zero. Relocation takes the signed difference modulo 2⁶⁴ and checks
the original field width. For example, `eb de` at `0x10` and `eb 0e` at
`0xffffffffffffffe0` both jump to `0xfffffffffffffff0`. The instruction
bytes themselves must fit a contiguous address range. The
[boundary tests](../../test/isa/test_x86_64_isa.py) cover both directions,
including XBEGIN rel16, RIP-relative LEA and a trailing immediate.
An address-size override truncates a relative memory address to 32 bits.
It leaves the PC width of a direct transfer unchanged.

The `x86_64` target has no CPU vendor setting.
[Intel SDM vol. 1 §6.4.7](https://www.intel.com/content/dam/develop/external/us/en/documents-tps/253665-sdm-vol-11.pdf#page=160)
fixes near transfers at 64 bits. The [October 2017 SDM vol. 2A](https://kib.kiev.ua/x86docs/Intel/SDMs/325383-064.pdf)
lists rel32 and r/m64 for near CALL and JMP and rel32 for near Jcc.
[AMD64 APM vol. 1, rev. 3.24, table 3-9](https://docs.amd.com/api/khub/documents/68GKiN0gMEd6bMddsmhPwg/content#page=128)
lists a 16-bit override even though the next page describes a fixed size.
[AMD64 APM vol. 2, rev. 3.42, §2.5.6](https://www.amd.com/content/dam/amd/en/documents/processor-tech-docs/programmer-references/24593.pdf#page=93)
explicitly permits this override.

The decoder rejects an effective `66H` prefix when these interpretations
disagree. `E8`, `E9` and `0F 80–8F` would consume different displacements.
`FF /2` and `FF /4` would read different target widths. Near CALL and
RET (`C2`, `C3`) would use different stack slots. Short JMP, Jcc, LOOP,
LOOPcc and JECXZ/JRCXZ keep their rel8 and can move when the taken
destination is already in `0..0xffff`. Only then does truncating RIP to
16 bits preserve that address.

Original direct and indirect calls stay at their original addresses.
A callee can copy the return RIP from `[rsp]` and still return normally.
When an outline would shift a later call anywhere in the function, the
outliner jumps over the reclaimed bytes to the unchanged suffix. It
charges the two-byte or five-byte jump against savings at each site,
including when it retries a smaller set of sites. A new outline call
has no original return address to preserve.

A zero-displacement `CALL rel32` counts as an eight-byte push in the
stack walk because its successor can consume the saved RIP directly.
With CET shadow stacks enabled, only the nonzero form also pushes a
shadow-stack entry ([Intel SDM vol. 2A, CALL](https://github.com/intel/SDM/blob/main/data/sdm/CALL.docbook)).

An effective REX.W takes precedence over `66H` (SDM vol. 2A §2.2.1.2 and
[AMD64 APM vol. 3, rev. 3.37, §1.2.2](https://docs.amd.com/api/khub/documents/j44LvPXzuuXgM0WyHKQfeQ/content#page=47)).
Far transfers, XBEGIN rel16 and IA-32 have separate encodings and rules.
An ambiguous transfer in a lifted function or reached from a known entry
through omitted code stops compaction. The same bytes inside an immediate
or found only by a speculative scan do not stop it.

The GPU range scanners defer the long-mode `66H` prefix and both modes'
VSIB and waiting x87 constructors to the scalar decoder for checks outside
the SLA tables. For FCLEX, FINIT, FSAVE, FSTCW, FSTENV and FSTSW, a prefix
before WAIT applies only to WAIT. A truncated second instruction also leaves
a complete WAIT. See the [boundary examples](../../other_peoples_bugs.md#ghidra-122-x86-changes-shared-by-both-modes),
the [flow and relocation tests](../../test/isa/test_flows.py) and
the [device tests](../../test/gpu/test_gpu_decode.py).

## RIP-relative references

For fixed-address and position-independent ELF images and for PE, the
reference scan checks executable mappings for RIP-relative operands. It
includes code outside the exported functions. A `LEA` that materializes a
function entry keeps that function live even if the subsequent call is
indirect. The decoder checks the displacement against the end of the
whole instruction, including any trailing immediate.

An instruction can straddle adjacent file-backed executable mappings.
In fixed-address ELF images, the RIP-relative scan checks function entries
for removal and candidate endings for outlining. In raw images it also
protects shared endings and C hook windows.

C hooks check executable code for RIP- and EIP-relative loads and stores,
including the displaced instructions and callers missing from the export.
The [entry tests](../../test/test_patch_x86.py) cover scalar, vector and
tile configuration transfers beginning before the first overwritten
byte. A load or store reaching the jump or its
padding blocks both `@` and `@@`. A reference confined to a preserved
ENDBR64, a direct call or a LEA of the entry remains valid. An alternate
start after an address-size override can still access the window if a
branch or address reference reaches that start.

For C hooks and direct assembly patches, the PC-relative check uses
the state-area sizes in [Intel SDM vol. 2](https://kib.kiev.ua/x86docs/Intel/SDMs/325383-064.pdf).
SLEIGH exposes only a one-byte memory token for these operands.
FLDENV and F[N]STENV use 28 bytes, or 14 with an effective `66H`
override. FRSTOR and F[N]SAVE add 80 bytes for the x87 registers.
FXSAVE and FXRSTOR reserve the full 512-byte area, including bytes the
processor may leave untouched. For XSAVE, XSAVEOPT, XSAVEC, XSAVES,
XRSTOR and XRSTORS, the target CPU and enabled components are unknown.
The scanner conservatively checks up to `0xffffffff` bytes, the largest
size representable by CPUID leaf 0DH, subleaves 0 and 1. This can reject
a patch beyond the state area of a particular machine. An ambiguous
start also matters here. Skipping the F3H prefix of CLRSSBSY yields
XSAVEOPT, so the shorter access alone cannot clear an unlisted caller.

Direct calls and branches have a separate check. An external transfer into a
function's interior preserves the entire function, even in fixed-address ELF
images. The uplifter uses the lifted control-flow graph and follows the
image entry point through omitted callers. This avoids mistaking a call opcode
inside an immediate for a separate instruction.

Pointer scans consider full 64-bit addresses and both zero-extended and
sign-extended 32-bit values. Call-based outlining compares RIP-relative
operands by absolute target even above 2 GiB. With a 67H address-size
override, the ModR/M relative form uses the next EIP and wraps at 32 bits
(Intel SDM vol. 2A §2.2.1.6). Reference scanning and relocation apply
that rule to LEA, loads and stores. An absolute displacement through a
base-free SIB remains absolute. If one function cannot be relocated, other
checked sites can still share the body when profitable.

## Ordering and relocation in both x86 modes

The outliners leave LFENCE, MFENCE, SFENCE, locked operations, memory
XCHG and port I/O in program order. They also exclude serializing
instructions such as CPUID, INVD and WBINVD
([Intel SDM vol. 3A §§10.2.5, 10.3](https://cdrdv2-public.intel.com/835754/253668-sdm-vol-3a.pdf#page=301)).
An empty register list on a fence does not permit moving a load or store
across it. The CPU and GPU use the same barrier decisions.

The [ordering tests](../../test/isa/test_x86_ordering.py) also cover
cache-line operations, XEND, RDTSC, RDTSCP, RDPMC and changes to system
state such as XSETBV, WRPKRU, CLTS and LMSW. XGETBV with ECX equal to
one can observe which state components are in use (XINUSE, SDM vol. 2C
p. 5-573 in the 2017 edition). The outliner keeps these
operations ordered even where the SDM gives weaker guarantees than full
serialization. MOV to or from CR8 is outside the serializing group
(SDM vol. 2B, MOV to/from Control Registers, note 1).

MOV to or from DR4 or DR5 stays at its original address. With CR4.DE
clear those operands select DR6 or DR7. With CR4.DE set, the CPU raises
#UD and reports the instruction address (SDM vol. 2B pp. 4-43–44).
The [emulation tests](../../test/optimizers/test_x86_barriers.py) exercise
both settings before and after tail sharing.

An ordinary fence or XSETBV can relocate in the same execution context.
MOV to CR0, CR3 or CR4, WRMSR, WRMSRNS and VMFUNC stay fixed and exclude
their functions from outlining. The same applies to long-mode
[WRMSRLIST](https://cdrdv2-public.intel.com/929356/334569-093-sdm-vol-2d.pdf#page=13).
Changing page tables or execution permissions can leave the next
instruction at a trampoline address inaccessible. For WRMSR and WRMSRNS
the value in ECX can select IA32_EFER, which includes NXE
([SDM vol. 3A ch. 5](https://cdrdv2-public.intel.com/835754/253668-sdm-vol-3a.pdf#page=108)).

x87 control operations and (V)LDMXCSR and (V)STMXCSR remain ordered
even without an observable x87 instruction pointer. The decoder tracks
[x87 condition codes](../sleigher/README.md#x87-control-and-status),
[MMX and x87 tags](../sleigher/README.md#mmx-and-x87-tags) and
[MXCSR dependencies](../sleigher/README.md#simd-control-and-status).
The [optimizer tests](../../test/optimizers/test_x86_barriers.py) check
admitted and rejected call sites, tail sharing and the result of an
ADDSS that depends on the rounding mode. They also check the caller's
saved tag word when EMMS separates two parts of a candidate outline.

## Intel extensions

Both modes decode the scalar memory forms of AESENC128KL, AESDEC128KL,
AESENC256KL and AESDEC256KL and the 128-bit and 256-bit register and memory
forms of AVX-VNNI-INT8. The [operand fixtures](../../test/isa/test_x86_operand_regressions.py)
check NASM bytes and moves. These instructions preserve their memory
addresses when moved, including RIP-relative operands in 64-bit mode.
The scalar Key Locker instructions read the internal wrapping key and
stay ordered. The other Key Locker instructions remain outside this coverage.

ENQCMD and ENQCMDS read a 64-byte command and can write 64 bytes to an MMIO
address held in a register. ENQCMD takes the process identifier from
IA32_PASID. ENQCMDS takes it from the source and requires CPL 0. The IR
tracks this privilege check through CS. Both instructions can move in order
but exclude reordering and outlining. Their conditional write cannot make
an ordinary stack slot dead. The source alone can be RIP- or EIP-relative.
Unknown transfers clobber IA32_PASID and IWKey along with other system state.

In both modes the [vector and system cases](../../test/isa/test_x86_vector_system.py)
check these additional forms.

- GF2P8MULB and VGF2P8MULB end at the register or memory operand.
  The affine GFNI instructions have a trailing immediate. Unused VEX.vvvv
  must encode all ones. A scalar VMOVSS or VMOVSD with register operands
  can use that field for a source.
- The [Xeon Phi instructions](ghidra/xeon_phi.sinc) V4FMADDPS/SS,
  V4FNMADDPS/SS, VP4DPWSSD and VP4DPWSSDS read the aligned group of four registers
  containing the encoded source, the accumulator and a 16-byte memory
  operand. The four FMA operations also depend on and update MXCSR.
  As with other vector operations, the IR tracks full ZMM aliases.
- WBNOINVD, XSUSLDTRK and XRESLDTRK preserve execution order. In long
  mode F3 0F 01 EE selects CLUI, which clears the user interrupt flag.
  It can move in order. INVPCID keeps a native-width type register when
  67H changes the addressing mode of the 16-byte descriptor.

The [extension tests](../../test/isa/test_x86_extensions.py) cover the
following encodings from the [Intel SDM 325462-090US](https://cdrdv2-public.intel.com/874240/325462-090-sdm-vol-1-2abcd-3abcd-4.pdf).

- In both modes the [VMX instructions](https://cdrdv2-public.intel.com/774497/326019-sdm-vol-3c.pdf#page=167)
  retain their order because the current VMCS, its contents and VMX
  operation are implicit. VMREAD and VMWRITE use native-width operands
  and report success or failure in the status flags. VMREAD writes its
  destination only on success. VMPTRST stores eight bytes even without
  a current VMCS. INVEPT and INVVPID read a 16-byte descriptor and a
  native-width type register, including under a 67H address override.
  VMFUNC function zero uses EAX and ECX to select an eight-byte EPTP-list
  entry and can change the translation of the next fetch. VMCALL,
  VMLAUNCH, VMRESUME and the SMX instruction GETSEC stay fixed as opaque
  transfers. The IR retains the ordinary continuation for cases that
  return locally.
- In both modes the SGX opcode selects ENCLS, ENCLV or ENCLU and EAX
  selects the leaf. All three have opaque effects. ENCLS and ENCLV can
  move within the original execution context. ENCLU can transfer through
  enclave state or a register, or continue locally. It stays fixed because
  EENTER places the following instruction address in ECX or RCX.
- The mandatory 66H prefix on `0F 01 CF` selects SEAMCALL in long
  mode. [Intel TDX chapter 2](https://cdrdv2-public.intel.com/733582/intel-tdx-cpu-architectural-specification.pdf#page=25)
  defines TDCALL for both modes and SEAMRET, SEAMOPS and SEAMCALL
  for long mode. The VM transfers follow the same fixed-position,
  opaque trap model as VMCALL and VMRESUME. SEAMOPS can move.
- RDSSPD and RDSSPQ use REX.B to select extended destinations.
  The IR reads CR4, SSP and the old destination because disabling shadow
  stacks leaves the register unchanged. INCSSP checks CR4.CET and uses
  the low byte of the register selected by r/m and REX.B. It reads the
  first and, for a nonzero count, last shadow-stack elements, discarding
  their values. WRSS and WRUSS use a memory
  destination. A shadow stack write cannot establish that an ordinary
  return slot was overwritten. MOVDIRI writes four bytes by default and
  eight with REX.W. The direct store is weakly ordered. Both instruction
  families can move while retaining their ordering barriers.
- Both modes treat shadow stack token operations as ordering barriers.
  Each checks CR4.CET, accesses an eight-byte token and updates SSP.
  RSTORSSP exchanges the restore token for one containing the old SSP.
  SAVEPREVSSP reads CF and pops that token. In IA-32 it may also pop
  four bytes of padding. It stores a zero dword and an aligned restore
  token on the previous stack. SETSSBSY reads IA32_PL0_SSP to locate
  the supervisor token. CLRSSBSY clears the busy bit and zeroes SSP.
  RSTORSSP and CLRSSBSY both set CF according to the token and clear
  the other arithmetic flags.
- AMX-TILE, AMX-INT8, AMX-BF16 and AMX-FP16 use the eight 1,024-byte
  tile registers and 64-byte configuration of palette 1. LDTILECFG and
  TILERELEASE clear the tile data. Row transfers use a SIB stride and
  can restart with earlier rows intact. The IR tracks TILECFG updates
  to the restart row. A stack-based row transfer cannot establish a
  definite overwrite of the temporary return slot. The decoder checks
  register selectors and distinctness. Actual tile shapes and processor
  enablement are run-time conditions.

These instructions stay out of shared bodies. VMX memory forms, MOVDIRI, WRSS, WRUSS,
RSTORSSP, CLRSSBSY, LDTILECFG and STTILECFG with RIP-relative operands
require signed disp32 fixups. The 67H override selects wrapping EIP-relative
addressing. The [C hook window checks](../../test/test_patch_x86.py) intersect
RIP reach with return-jump reach, accounting for every byte of a copied
ENDBR64. They use SLEIGH for instructions missing from the secondary
decoder. Direct assembly patches still require a verified scalar window.

## Outlining and stack-relative operands

`X86_64ISA.is_outlinable` rejects control-flow instructions, anything that
modifies RSP, and anything that uses RSP as a value rather than only as an
address base.  It also rejects trap and control-transfer mnemonics such as
`INT`, `INT3`, `HLT`, `UD2`, and `RSM`, which the SLEIGH decoder classifies as
`ARITHMETIC`, and stack-relative memory operands that cannot be biased in
place. The matching [ENDBR32 or ENDBR64](https://cdrdv2-public.intel.com/782156/325383-sdm-vol-2abcd.pdf#page=456)
must remain at its original indirect target for CET, even if the target
is inside a function. The [placement tests](../../test/isa/test_x86_ordering.py)
cover both modes, extra prefixes on the decoded instruction, and MOV
immediates containing the same bytes. An outline cannot reorder
instructions across the marker.

The ModR/M operand in a [multi-byte NOP](https://cdrdv2-public.intel.com/782151/253667-sdm-vol-2b.pdf#page=167)
does not access memory. Even when its encoding looks RIP-relative or
EIP-relative, the bytes can move unchanged over any distance. LEA and
prefetch instructions still depend on the address, including PREFETCHIT0
and PREFETCHIT1 where the pinned language prints `NOP/reserved`.

Functions that use MPX are excluded from outlining. A new transfer
without a BND prefix can clear bounds registers. BNDMK reads its base
register directly for the lower bound, so adjusting the displacement
cannot preserve both bounds when RSP changes.
In 64-bit mode, BNDMK, BNDLDX and BNDSTX reject the ModR/M form with an
instruction-pointer base. A base-free SIB encoding is still permitted.
Only BND0 through BND3 exist. REX.B can extend a GPR or address base, but
cannot extend a BNDMOV bounds register. Register encodings of BNDMK,
BNDLDX and BNDSTX remain NOPs in both modes.

Each bounds register is a single 16-byte state in both modes. BNDMK
ignores segment bases like LEA. BNDLDX and BNDSTX read a directory
entry using the configuration selected by privilege level. An invalid
entry can update BNDSTATUS. The bounds table holds two bounds and a
pointer. The RAM alias records the widest contiguous access in each
direction, with no direct stack access inferred from the table selector.

STI with IF initially clear and MOV to SS protect the next instruction
([Intel SDM vol. 3A §§7.8.1–7.8.3](https://cdrdv2-public.intel.com/835754/253668-sdm-vol-3a.pdf#page=205)).
Both instructions stay fixed and exclude their function from outlining.
This keeps an inserted call or jump from consuming the interrupt shadow.
LSS creates no shadow. In 64-bit mode the stack pointer
[remains 64 bits](https://cdrdv2-public.intel.com/671110/325383-sdm-vol-2abcd.pdf#page=1133),
so LSS follows the usual register and stack checks.

An explicit shadow stack instruction excludes call-based outlining
throughout its function. A new CALL also writes a shadow return slot.
RET restores SSP and leaves the slot contents in memory. A pointer from
RDSSP can expose that write even when the pointer was acquired before the
call. CLRSSBSY can also leave SSP zero at a candidate site. The
[nonlinking tail checks](../../test/optimizers/test_x86_barriers.py)
still allow a shared suffix after the instruction because JMP leaves
both stacks untouched.

Interrupts, traps and HLT can expose a saved PC. SYSCALL puts its
return PC in RCX.
These instructions and opaque privilege, VM and system-management
transfers stay at their original addresses, including during trampoline
placement. XABORT retains the ordering restriction but gets its fallback
PC from XBEGIN.

F[N]STENV, F[N]SAVE, FXSAVE, XSAVE, XSAVEOPT, XSAVEC and XSAVES in
executable code can expose the last x87 instruction address in both modes.
This includes the REX.W forms in long mode. When such a save is possible,
x87 operations recording their PC stay fixed throughout the image.
Otherwise they can relocate and participate in outlining. The controls listed
in Intel SDM vol. 1 §8.1.8 can move while retaining the ordering and
outlining restrictions. XSAVE component 0 is described in §13.5.1.
The image scan checks alternate entry paths before dismissing a possible
save inside an instruction operand. It considers loader and raw-image
entries, direct transfers and pointers, including instructions spanning
adjacent executable mappings. It also checks RIP-relative references in
long mode and [call/pop and PC thunk references](../x86_32.md) in IA-32.
The IA-32 scan accounts for a 67H prefix that shortens a memory operand
at the end of a mapping.

An escaped or indexed stack address blocks outlining in its block and
downstream blocks. A local or unresolved call in such a function excludes
the entire function. A leading PUSH RBP, optionally after ENDBR64, can
save the caller's frame pointer when the prologue has no back edge.

`uses_red_zone` walks the function's control-flow graph with symbolic RSP and
RBP offsets.  A frame-pointer function that never subtracts from RSP keeps its
locals below RSP, so both RSP- and RBP-relative accesses are checked against the
current stack pointer.

`can_outline_region` also accounts for instructions that lower RSP
without writing the newly exposed memory. For example, `SUB RSP,8`
followed by `POP RAX` can read the previous contents of the slot even
if no instruction addresses memory below RSP. Restoring a lower RBP
into RSP can have the same effect. `LEAVE` performs the restore and
the read in one instruction.

In both `58+rd` and `8F /0`, POP RSP gives RSP an unknown value
and POP RBP clears the tracked frame base. REX.B can select R12 or
R13 instead. [POP](https://github.com/intel/SDM/blob/main/data/sdm/POP.docbook)
reads the old stack top before using the incremented RSP to address
a memory destination. A full write through RSP can end the slot walk
only when the read and write are disjoint.

The outline call pushes its return address at `[rsp - 8, rsp)`, so that
eight-byte slot must be dead at the source site. The moved window must
neither read nor write the slot. The pass then follows every control-flow
path until a full-width store, a call or push at the same stack depth,
or a return makes the slot dead. Any earlier read rejects the site.
The scan also rejects calls at a different stack depth, unmodeled stack
updates, unknown RBP state and indirect flows. It cannot follow aliases
through copies of RSP or RBP into another register or through stack or
frame addresses computed with `LEA`. Sites whose stack pointer is not a
multiple of the pointer size are rejected so two outline sites cannot have
partially overlapping return-address slots.  The outliner drops only the sites
that fail, recomputes the match's savings, and leaves the rest of the function
unchanged.

An FS or GS base can move a stack-relative address away from its
apparent slot. With a 67H address-size override the processor truncates
the effective address to 32 bits before adding the segment base.
Either case prevents a proof about the linear return slot, even if
the encoded displacement can be adjusted to account for a push.
The [address tests](../../test/isa/test_x86_memory.py) and
[outlining tests](../../test/optimizers/test_x86_barriers.py) check
both effects against [Intel SDM vol. 1 §§3.3.7 and 3.7.4.1](https://cdrdv2-public.intel.com/843820/325462-sdm-vol-1-2abcd-3abcd-4-1.pdf#page=74).

`make_call_instruction` and `make_return_instruction` synthesize the outline
call and its terminating return.  `set_instruction_target` repatches the
relative displacement field and refuses targets that do not fit.

`X86_64ISA.add_extra_stack_space` adds the pointer size to every explicit
memory operand whose base is RSP.  RBP is callee-saved and is not changed by
the outlining call, so its displacement is left alone.  The method re-encodes
the existing displacement field and refuses to change the instruction length.
Forms with no displacement field (for example `[rsp]` or `[rsp+rax*4]`) cannot
grow, and a disp8 that would overflow to disp32 is rejected.  EVEX disp8
operands are compressed by the instruction's tuple size; the pinned SLEIGH
specification does not expose that size reliably for every form, so those are
rejected conservatively rather than encoded with a possibly wrong effective
address.  The EVEX prefix is found after any legacy prefixes, so forms such as
`[esp+...]` and segment-relative operands are covered. EVEX disp32 operands
use byte displacements. INVPCID takes its invalidation type from ModR/M.reg.
A SIB byte alone does not make RSP the type operand. Its opaque effects
still exclude INVPCID from outlining.

VSIB stack and frame bases always count as indexed. Index 4 is a vector
register and any signed lane can select the temporary return slot.
The scalar and GPU stack walks require a definite store covering the
entire slot before a later read. Masked EVEX stores, VEX mask moves
and a failed VMREAD can leave all bytes untouched. For stack-relative EVEX disp8 the walk
also declines to infer a range without the tuple size, even on a store
outside the outlined window.

The stack walk uses the width of the memory operand in the SDM. EXTRACTPS
stores four bytes, and SLDT and SMSW store two even under REX.W. None
can prove a full eight-byte overwrite. The [memory tests](../../test/isa/test_x86_memory.py)
check the fixed-size mN operands in both modes using a stack base and
disp32. A register bit offset in BT, BTC, BTR or BTS can select another
word, so those addresses stay unknown. Descriptor-table instructions
access the two-byte limit and the full base, for six or ten bytes in all.

## Test fixtures

`test/opcodes.s` holds the multi-opcode decoder matrix.
`test/intel_64bit_forms.txt` is the original
Intel 64-bit corpus of unique operand labels, assembled through NASM by
`test/intel_cases.py`. The [mode inventory](../../test/isa/manual/README.md#intel)
also covers repeated opcode rows, register and memory alternatives and
the long-mode LAHF and SAHF forms. The [state rules](../../test/isa/intel_manual.py)
use the operand and Operation tables from Intel SDM vol. 2 and the ABI
and alias rules in [ir.md](../../ir.md). NASM supplies original and moved
bytes. Build the original fixtures with

```sh
make -C isa/x86_64/test
```
