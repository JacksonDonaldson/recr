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
Scalable vector and matrix instruction sets are excluded.

Pointer scans check every mapped byte for both 32-bit and 64-bit little-endian
values. The direct-flow scanner considers 4-byte aligned instruction starts.
The address scan recovers ADR and literal references, page addresses from ADRP
with immediate ADD/SUB or unsigned-offset loads and stores, and constants from
MOVZ/MOVN with optional MOVK. A W-register ADD/SUB wraps at 32 bits and
zero-extends the result. X-register arithmetic and load/store addresses use
all 64 bits. The scan associates page and wide-move parts
conservatively across the scanned range and can recognize a consecutive
consumer across a mapping boundary.

An LDR or LDRSW literal can observe code as data. The scan protects
every four-byte word it reads, even at a function entry. W, S and LDRSW
read four bytes, X and D read eight, and Q reads sixteen. For example,
an LDR Q that starts twelve bytes before an entry reads its first word.
A hook would change that word, so both normal and forced hooks refuse
the site. ADR, ADRP and PRFM do not read a literal value.

Direct branches, ADR, ADRP, and literal loads keep their width when relocated.
The encoder checks alignment, displacement, and the original absolute target.
Decoded references can wrap at the 64-bit address boundary. The planner
keeps generated transfers and file placement within linear bounds.
Landing pads (including PACIASP and PACIBSP), signed transfers, exclusive
accesses, traps and exception returns stay fixed. PACIA and PACIB using SP
can also consume the signing PC with FEAT_PAuth_LR. Register-only
authentication operations and authenticated loads can keep their bytes
when the keys, registers and execution level are preserved. The same
placement rule covers writes to NZCV, FPCR, FPSR, UAO, PAN and DAIFSet/Clr.
They remain excluded from hook trampolines and outlining. Reads of
TPIDR_EL0, NZCV, FPCR and FPSR can move into a trampoline.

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
