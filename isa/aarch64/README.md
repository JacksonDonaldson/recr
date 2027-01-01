# AArch64

The backend decodes little-endian A64 instructions for LP64 images. The
[assembled instruction inventory](../../test/isa/aarch64_cases.py) and
[state and relocation corpus](../../test/isa/test_aarch64.py) check canonical
register effects, control flow, invalid operand combinations, and every
proper byte prefix. The corpus covers integer and floating-point arithmetic,
Advanced SIMD register views, structure and lane transfers, addressing modes,
pair loads and stores, exclusives, atomics, branches, and system instructions.
The relocation tests also check that position-independent forms keep their
assembler bytes when moved and that prohibited placements are rejected.
The [manual inventory](../../test/isa/manual/README.md#aarch64) covers
every selected encoding row. The tests derive register inputs from the
assembly and Arm's operation pseudocode, including partial writes, NZCV
conditions, FPCR and the cumulative saturation flag in FPSR.
Writing either FPCR or FPSR reads the shared `fpstate` to preserve the
other register. The [MSR tests](../../test/isa/test_aarch64_manual.py)
check FPCR.FZ and FPSR.QC before and after relocation in Unicorn.
The profile uses Armv8.5-A and the optional features in the manual
inventory. Decoding checks Capstone feature groups against that profile.
Excluded groups include SVE, SME, MTE, WFxT and HBC. In particular,
BC.cond does not supply a B.cond reference. The backend also checks
the 18 tag-cache SYS encodings and the
[MSR immediate field table](https://www.scs.stanford.edu/~zyedidia/arm64/msr_imm.html)
explicitly. It excludes TCO, SME state, ALLINT, PM and reserved fields.
CFINV, XAFLAG and AXFLAG use the same table with CRm reserved as zero.
Numeric MRS and MSR register transfers, including the TCO register,
follow the separate system register inventory below.

Pointer scans check every mapped byte for both 32-bit and 64-bit little-endian
values. The direct-flow scanner considers 4-byte aligned instruction starts.
The address scan recovers ADR and literal references, page addresses from ADRP
with immediate ADD/SUB or unsigned-offset loads and stores, and constants from
MOVZ/MOVN with optional MOVK or an ORR immediate from the zero register.
A W-register ADD/SUB wraps at 32 bits and
zero-extends the result. X-register arithmetic and load/store addresses use
all 64 bits. The scan associates page and wide-move parts
conservatively across the scanned range and can recognize a consecutive
consumer across a mapping boundary. It treats a page-aligned MOVZ, MOVN
or ORR constant as a possible relocated ADRP. It reports each matching
source because only some of the sites may belong to a listed function.

An LDR or LDRSW literal can observe code as data. The scan protects
every four-byte word it reads, even at a function entry. W, S and LDRSW
read four bytes, X and D read eight, and Q reads sixteen. For example,
an LDR Q that starts twelve bytes before an entry reads its first word.
A hook would change that word, so both normal and forced hooks refuse
the site. ADR, ADRP and PRFM do not read a literal value.

Direct branches, ADR, ADRP, and literal loads keep their width when relocated.
The encoder checks alignment, displacement, and the original absolute target.
If ADR cannot reach a page-aligned target, the encoder tries ADRP with
the same register. The trampoline planner includes the full source pages
in ADRP reach. The [placement tests](../../test/isa/test_aarch64_manual.py)
check both ends of the last page and the next rejected page.
When relative forms cannot reach, ADR and ADRP in a fixed-address
image may become a single MOVZ, MOVN or ORR. MOVN Wd also covers a low
32-bit result with one halfword of ones because the write clears
the upper 32 bits. [ORR immediate](https://www.scs.stanford.edu/~zyedidia/arm64/orr_log_imm.html)
can produce a repeated bitmask using ZR as its input. Register 31
as a destination would write SP, so this alternative excludes it.
ET_EXEC and headerless raw mappings supply the
fixed-address guarantee. ET_DYN, raw images carrying an ELF or PE
header, and inputs with unknown load policy retain relative addressing.
The guarantee belongs to the decoded operand and survives a relative
move. The trampoline planner also rules out absolute moves for PIE.
Decoded references can wrap at the 64-bit address boundary. The planner
keeps generated transfers and file placement within linear bounds.
An original BL that calls PC + 4 can expose that address through X30
([Arm DDI 0602, BL](https://www.scs.stanford.edu/~zyedidia/arm64/bl.html)).
It stays fixed. Moving another BL to four bytes before its callee would
make a return re-enter the callee, so that placement also fails. Both
comparisons wrap at 64 bits. The reference scan reports the explicit
callee once even when it equals the continuation. The outliner can still
place a synthesized call before assigning its target.

Landing pads (including PACIASP and PACIBSP), signed transfers, exclusive
accesses, traps and exception returns stay fixed. PACIA and PACIB using SP
can also consume the signing PC with FEAT_PAuth_LR. Register-only
authentication operations and authenticated loads can keep their bytes
when the keys, registers and execution level are preserved. The same
placement rule covers system register transfers with the conditions below.

## System registers

The [selector rules](system.py) distinguish MRS and MSR (register)
by the complete op0, op1, CRn, CRm, op2 field and direction. The caller
must preserve the CPU features, exception level, register bank, thread,
trap settings and instruction order. For example, MRS X0,TPIDRRO_EL0
(`60 d0 3b d5`) reads the same thread ID at a new PC. Writing that register
requires a privileged context. Matching breakpoints can change the next
instruction executed, so a DBGBVR write stays fixed while a read can move.

- Reads and writes of DLR_EL0 and DSPSR_EL0 require Debug instruction
  injection. Unknown selectors, unsupported directions and implementation
  spaces have no established execution semantics. These transfers stay fixed.
- Writes that can change instruction translation, debug matching or
  the active stack bank stay fixed. The same applies to reset requests
  and implementation-defined control writes. MSR SPSel changes the
  visible SP. Immediate writes to UAO, PAN, SSBS, DIT and DAIFSet/Clr
  can move in context. All four immediate bits are accepted, including
  when the operation uses only bit zero.
- DCC reads consume input and ICC_IAR reads acknowledge interrupts.
  Both modify system state. RNDR and RNDRRS report success through NZCV.
- System transfers remain excluded from outlining. Only reads of
  TPIDR_EL0, NZCV, FPCR and FPSR may enter a hook trampoline.

The [register tests](../../test/isa/test_aarch64_manual.py) derive the
named accessors from the [Armv8.5-A system register XML](https://developer.arm.com/-/media/Files/ATG/Beta10/SysReg_xml_v85A-2019-06.tar.gz)
(DDI 0595, 2019-06, archive SHA-256
`aa921d1c543f0286ba90786315c460c4943c0d173f1c36e1ed9b7ec690426360`).
Excluding the five SVE selectors leaves 558 selectors with 550 MRS and
467 MSR directions. The tests assemble the numeric selectors with X0,
X30 and XZR and check each against the named register's effects and
placement constraints. They also check all 99 absent reverse directions.
Regenerate the test inventory from the extracted XML directory.

```sh
python test/isa/manual/aarch64_registers.py /path/to/SysReg_xml_v85A-2019-06 > test/isa/manual/aarch64_registers.txt
```

## Outlining and acceleration

Call-based outlining uses a four-byte BL and a four-byte RET. It moves a subset of
nontrapping integer instructions after proving that the old X30 value is
dead along every continuation. A recursive BL to the function entry and
an ADR targeting an address outside the function keep their original PCs.
An outline call before either returns to a B over the reclaimed bytes.
The outliner excludes calls into the function interior, ADRs targeting
the function itself, ADRP, literal accesses, context-dependent instructions,
and interior address materializations or references. ELF outlining also
excludes images with GNU branch protection and source or placement ranges
covered by runtime unwind records.

In single-block functions, a direct B can share identical endings with
unsigned-offset W or X loads and stores through SP. The ending can include
a post-indexed LDP of X29 and X30 before RET. The branch leaves SP and
X30 alone, preserving their values at each potentially faulting access.

CUDA scans pointers and direct-flow candidates and supplies batched flow
decoding. It classifies direct branches and common integer instructions.
Capstone validates control-flow candidates and decodes other forms. The
shared CUDA outline matcher handles A64 instruction encodings. Ordinary runs
fall back to scalar implementations when CUDA is unavailable.

Run `make -C test e2e-aarch64` for the pcre2 workloads and a QEMU fixture
that executes a shared outlined body from three call sites. Run
`make -C test e2e-recr ARCH=aarch64 CUDA=1` for the hook and patch replay
workload with required CUDA.
