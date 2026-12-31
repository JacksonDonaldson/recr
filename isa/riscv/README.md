# RISC-V ISA

The RV32 and RV64 little-endian backends use the shared packed SLEIGH parser.
The two stock specifications in `ghidra/` come from Ghidra 12.2,
`Ghidra/Processors/RISCV/data/languages/`. The corresponding processor specs
set `MXL` to 1 for ILP32D and 2 for LP64D.

| Specification | SHA-256 |
| --- | --- |
| `riscv.ilp32d.sla` | `1344c5d0875db3602a9d2a2752bf4d58d1fc6b495386465bb6a8bde29e5b4d6a` |
| `riscv.lp64d.sla` | `f9b79778dac6ed67836795cdc783b19be624fd78bbe51b937f54ce3b9f7af207` |

The decoder uses `rv32.sla` and `rv64.sla`, compiled from those sources
with [three additional fence constructors](../../other_peoples_bugs.md#fence-encodings).
See the [manual coverage tables](../../test/isa/manual/README.md#risc-v)
for the instruction sets tested at each word size.

## Architecture selection

The uplifter uses the ELF `Tag_RISCV_arch` attribute or the raw manifest's
`riscv.march`. Direct callers can use
`create_isa("riscv64", march="rv64im_zca_zcmp")`. A version suffix such as
`zcmp1p0` selects that extension. The decoder does not emulate historical
versions of an extension. Embedded E profiles are unsupported. The ELF
RVC flag also permits compressed code when a local `.option rvc` left the
file attribute unchanged. Without an architecture declaration the decoder
uses G, C, H, V, B and Zbc.
The raw compaction cache includes the architecture declaration.
The C and Zc extensions permit two-byte instruction alignment.

[Profile selection](profile.py) expands extension dependencies. The
[supplemental decoder](extensions.py) checks the enabled
[opcode table](opcodes.py) before falling back to SLEIGH. Full decoding,
flow scans, GPU candidates and re-encoding use the same selection. For
example, `42 be` is CM.POPRET with Zcmp and C.FSDSP with Zcd. Zcmp and
Zcmt conflict with Zcd. On RV32, Zclsd conflicts with Zcf. Incompatible
declarations fail at profile selection. Base encodings used as hints can
retain their base meaning when the hint extension is absent.

On both XLENs, [Zvbb and its Zvkb subset, §§31.2.1 and 31.2.3](https://docs.riscv.org/reference/isa/v20250508/unpriv/vector-crypto.html)
enable vector bit manipulation. Zvkb provides VANDN, VBREV8, VREV8,
VROL and VROR. Zvbb adds VBREV, VCLZ, VCTZ, VCPOP.V and VWSLL.
Either implies Zve32x. A plain V declaration leaves these forms disabled.
The [supplemental tests](../../test/isa/test_riscv_extensions.py) check
masked and unmasked forms, all six bits of VROR.VI and all five bits of
VWSLL.VI against independent encodings.

Under [Vector Crypto §31.2](https://docs.riscv.org/reference/isa/v20250508/unpriv/vector-crypto.html),
Zvbc and Zvknhb imply Zve64x on either XLEN. Zvkg, Zvkned, Zvknha,
Zvksed, Zvksh and Zvkt imply Zve32x. These individual declarations
enable ordinary integer vector instructions. Adding Zvbb or Zvkb keeps
the wider element support, so RV32I_Zvbb_Zvbc permits VLE64.V.

The decoder handles all four Zvbc multiply forms, the two Zvkg operations,
eleven Zvkned forms, the three instructions shared by Zvknha and Zvknhb,
three Zvksed forms and two Zvksh forms. Zvkt adds a latency requirement
without adding an opcode. The composite extensions in §§31.2.9–14
enable their constituent instructions, including Zvkb. Zvkn, Zvknc,
Zvkng and Zvksc require Zve64x. Zvks and Zvksg require Zve32x.

The [operand tests](../../test/isa/test_riscv_extensions.py) exercise
both values of vm on Zvbc, the fixed vm bit on OP-VE, all 32 values of
each immediate and forbidden group overlaps from §31.1.5. For example,
VAESDM.VV can alias its source but VAESDM.VS cannot. Equal group starts
prove overlap independently of VLEN and LMUL. Checks that require the
runtime element or group size remain execution conditions. These operations
preserve their bytes during relocation in the same vector context and
remain barriers to outlining and reordering.

The [profile tests](../../test/isa/test_riscv_extensions.py) check all
371 RV32 and 375 RV64 V examples under each individual declaration and
four combinations with Zvbb or Zvkb. Zve32x admits 259 of those examples
on either XLEN. Zve64x admits 270 on RV32 and 274 on RV64, where 64-bit
vector indices are available. GNU as 2.47 requires the implied Zve
extension to be named explicitly for the byte comparison. The decoder
tests use the individual declarations directly, with and without versions.

[V §§29.18.2–5](https://docs.riscv.org/reference/isa/v20250508/unpriv/v-st-ext.html)
define the vector floating-point widths. Zvfhmin and Zvfh both imply
Zve32f. Zvfh also implies scalar Zfhmin. Widening arithmetic, widening
reductions and round-to-odd narrowing need an FP16/FP32 pair (Zvfh) or
an FP32/FP64 pair (Zve64d, including V). Zvfhmin alone adds the ordinary
VFWCVT.F.F.V and VFNCVT.F.F.W conversions between FP16 and FP32.
Zve32f can convert between 16-bit integers and FP32. Converting between
a wider integer and a narrower float needs 64-bit integer elements
(Zve64x with Zve32f) or FP16 arithmetic (Zvfh). Scalar D and scalar
Zfh alone do not add any vector formats. The tests exercise both mask
settings of all 35 width-changing V floating-point forms on both XLENs.

## Decoding and relocation

The decoder reads one 16-bit or 32-bit instruction at a time. It rejects
unaligned addresses, truncated parcels, parcels spanning the XLEN address
boundary, unsupported longer instruction
lengths, and unresolved constructors. Integer and floating-point register
state uses ABI names. RAM, CSR accesses, and atomic reservations are tracked
separately. After matching enabled extensions, the
[RV64I listing](https://docs.riscv.org/reference/isa/v20260120/unpriv/rv-32-64g.html)
permits only ADDIW and the W shifts under OP-IMM-32. The draft ADDIWU
encoding in the stock grammar is outside this profile. B and Zicond name
their scalar operands. Every floating-point
view uses FLEN, including implicit call effects. F alone has 32-bit
registers, D has 64-bit registers and Q has 128-bit registers. With no
declared FP register file, conservative ABI effects keep 64-bit FP state.
Zfinx, Zdinx and Zhinx use integer registers and RV32 doubles use even
register pairs. The encoder rejects register views whose widths conflict
with XLEN or FLEN. It also checks FP register-file selection, including
the shared encodings of F and Zfinx. The same compressed transfer can
select a floating-point register on RV32 and an integer register on RV64.
The compiler still requires a supported ABI.
The decoder checks rounding modes, including on exact
widening conversions. FMIN and FMAX can set floating-point status flags.

V instructions conservatively account for the whole vector register file
when register groups depend on runtime state. They track scalar operands,
CSR state and memory direction separately. Decoding checks static field
constraints including register pairs, whole-register alignment, the RV32
index width and [register overlap in V §29.5.2](https://docs.riscv.org/reference/isa/v20250508/unpriv/v-st-ext.html).
A narrow source cannot start at the first register of a wider result.
An already wide source may share that start, and reductions have a scalar
destination. Reading one register with two different element widths in a
single instruction is reserved, including use as a predicate and as data.
VZEXT.VF8 and VSEXT.VF8 require Zve64x on either XLEN. Even an eight-bit
source needs a 64-bit result under [V §29.11.3 and Table 19](https://docs.riscv.org/reference/isa/v20250508/unpriv/v-st-ext.html).
The [Vulkan tests](../../test/gpu/test_riscv_vectors.py) check reserved
overlaps alongside legal uses of the same instruction families.
Group sizes and any overlap that depends on SEW or LMUL remain runtime
conditions, as do vector length, privilege and CSR availability.

Relocation in the same execution context preserves the bytes of vector,
register-pair and Zalasr memory operations, atomics, cache operations,
fences, MOPs and the Zcmp register moves. They remain subject to ordering,
hook and outlining checks. Zcmp stack operations and Zcmt table transfers
stay fixed because restart or a table fetch fault can expose the original PC.
WFI and Zawrs can save the next PC on interrupt. NTL hints must stay with
the following instruction. LPAD, shadow-stack checks that can trap and
privileged returns also require their original context.
CM.POPRET and CM.POPRETZ end the function. CM.JT
has an unresolved jump target and CM.JALT has an indirect call target and a
continuation. A Zicfilp hook preserves a leading LPAD and aligns its
trampoline to four bytes. Replacing an entry can still succeed when a
trampoline importing the original would require moving a fixed instruction.

The [machine ISA's `misa` rule](https://docs.riscv.org/reference/isa/v20250508/priv/machine.html)
suppresses a write that increases IALIGN when the following instruction
would be misaligned. CSRRW, CSRRC with a nonzero source register, CSRRWI
with bit 2 clear and CSRRCI with bit 2 set can clear `misa.C`. Moving
one of these writes must preserve the PC modulo four. Reads, set-only
operations and masks that preserve C retain normal placement. On a
compressed target a word-aligned write that can disable C prevents
outlining and tail merging in the function, since an added transfer
could lead to a halfword-aligned instruction.

The [fetch analysis](fetch.py) also protects other functions reached
with C disabled, including a caller's continuation after a callee or
tail chain clears C. Recr includes [replacement hooks](../../recompiler/README.md#entry-checks)
that can return with a different IALIGN from the original function.
The analysis follows direct control flow from listed functions,
raw and ELF entry points, and imports, including through unlisted code.
It follows adjacent AUIPC, LUI or C.LUI and JALR pairs, including
compressed jumps and pairs split across address zero. A JR through ra or
t0 can be both a return and a jump through a preceding upper immediate.
A jump can skip that definition and leave another link register intact.
An indirect JALR can then return through that register even while
writing a new link. The analysis checks the ordinary call's continuation
separately for a restore of C.
If the high parcel of a word is another possible C.LUI, the fetch analysis
considers both destinations. For known instruction starts the uplifter
records the jump as a reference to the destination entry, including
across mappings. Interior control-flow warnings require known instruction
starts for both halves of each pair.

JAL and JALR can write the return PC to any nonzero destination
register. The uplifter follows that PC at XLEN width in both listed
and omitted callers. For example, a callee entered by `jal t1,callee`
can return through `jr t1` to a LUI and JR pair. The function reached by
the pair must remain live. A jump writing `zero` supplies no return PC.

The outliner also checks register targets within the same function.
For example, `lui ra,2` followed by `ret` jumps to `0x2000`. If that
address is in the movable interior, both call and tail outlining keep
the layout fixed. Retargeting an ordinary branch to the same instruction
would leave the register transfer pointing at the old bytes. The check
tracks constants on the fallthrough path, including compressed forms,
and drops a value when its register is overwritten. Transfers to the
fixed entry or outside the function do not impose this restriction.

The analysis also includes statically resolved calls in the lifted
functions. A lifted unresolved local jump can enter
any instruction in its function. A JALR writing a link retains both
the resolved callee and these possible local targets. A return from
any of them can reach the link PC, including across address zero.
An explicit word-aligned CSRRSI setting
bit 2 stops propagation of the disabled state along that path.

An ordinary call through ra is assumed to return to its continuation.
A different link can bypass that continuation by returning through ra.
For an unresolved external transfer, code outside the recovered graph
must preserve the image's instruction alignment on entry and return.
Images that change IALIGN across opaque function pointers or traps
require the author to establish this condition separately. The analysis
does not simulate the writable bits of a particular processor's CSR.

For large function sets, CUDA batches SLEIGH resolution and state recovery
for common scalar arithmetic and integer memory operations, including
compressed forms. Results are valid for the current image revision. The
scalar CPU decoder handles other forms and keeps running during a cold CUDA
build. Per-address decode diagnostics are preserved for malformed inputs.

Relocation preserves the absolute destinations of direct jumps and branches.
The [local PC idiom in RV32I §1.1.4.1](https://docs.riscv.org/reference/isa/v20260120/unpriv/rv32.html)
uses JAL to the next instruction. The link register can supply the address
of that instruction as data. JAL writing x1 or x5 with displacement `+4`
and RV32 C.JAL with displacement `+2` therefore stay fixed. Moving an
ordinary call so its new return address equals the callee entry would
make the return enter the callee again. Both checks also apply to JALR
through x0, whose target is the sign-extended displacement with bit zero
cleared. Return addresses wrap at XLEN. JAL x0 and C.J can still move
when the destination is reachable.

An AUIPC can move when its original result remains encodable in the
original instruction width. The encoder rejects relocation that would
require editing a separate low-immediate instruction.
An AUIPC with destination x0 discards its result. Outside Zicfilp this
[RV32I Table 4 HINT](https://docs.riscv.org/reference/isa/v20260120/unpriv/rv32.html)
can move unchanged at any instruction-aligned address, including in a
trampoline or a split extension section. A Zicfilp LPAD encoded in the
same space retains its original address.
For RV64 absolute `HI20` relocations, [recr](../../recompiler/riscv.py)
accepts high addresses reachable with a sign-extended LUI and a signed
12-bit offset.

[RV32I §1.1.7, Table 3](https://docs.riscv.org/reference/isa/v20260120/unpriv/rv32.html)
requires implementations to ignore FENCE's unused rd and rs1 fields.
Only fm=8 with both masks set to RW selects FENCE.TSO. Reserved modes
use normal FENCE ordering. With [Zifencei](https://docs.riscv.org/reference/isa/unpriv/zifencei.html),
FENCE.I ignores funct12, rs1 and rd. The decoder retains every field
in the instruction bytes, and each fence blocks reordering and outlining.

### Semihosting

The [semihosting sequence in RV32I §1.1.8](https://docs.riscv.org/reference/isa/v20260120/unpriv/rv32.html)
uses three adjacent 32-bit instructions, `slli x0,x0,31`, `ebreak` and
`srai x0,x0,7`. A debugger reads the surrounding words to recognize the
service call. The decoder checks the mapped neighbors, including across
function ranges and GPU decode batches. All three instructions stay at their
original addresses. Isolated shift hints can move. A compressed `c.ebreak`
does not form the sequence.

The [debugger interface](https://docs.riscv.org/reference/semihosting/v1.0/binary-interface.html)
also matters when the entry marker is absent. If `ebreak` is followed by
the exact exit marker, call and tail outlining exclude the function.
Reordering the preceding four bytes could create or erase the entry
marker, even when those bytes straddle two instructions in compressed
code. When the entry marker spans a 32-bit instruction and C.ADDI4SPN,
neither can move into a trampoline. A debugger can read the two parcels
on opposite sides of address zero even though each actual instruction
must fit within the address space. This also applies to floating-point,
vector and cache instructions. The decoder tracks the marker separately
from the instruction's own context so that an isolated vector operation
can still move and a PREFETCH.R cannot change into an ORI under another
profile. The [outlining tests](../../test/optimizers/test_riscv_outliner.py)
and [hook tests](../../test/test_recr_riscv.py) exercise both layouts
and nearby one-bit changes.

When an existing branch ends immediately before the second parcel of
the entry marker, a new target may change the low parcel of the branch.
Its high parcel must still match `13 10` if it matched before, or remain
different if it did not. The high parcel of the exit shift can also be
an independent entry at `c.lw a2,68(s0)`. The reference scan records
reads across function boundaries, even if the export omits the function
containing EBREAK. Compaction and replacement keep those bytes intact.

An entry jump can also create a marker. If the retained code starts with
`f0 01`, EBREAK and the exit shift, a JAL ending in `13 10` completes
the marker. In the [J-type format in RV32I §1.1.5](https://docs.riscv.org/reference/isa/v20260120/unpriv/rv32.html),
this fixes every immediate bit except bits 15 through 12. The 16 affected
displacements range from `+0x30900` through `+0x3f900` in steps of
`0x1000`. The planner excludes these addresses at the hook symbol,
including when the linker splits a section or extends an ELF image.
With four-byte instruction alignment there is no such overlap.

## Outlining

The shared call uses `jal rd, target` and the return uses `jalr zero, 0(rd)`.
Both encodings are four bytes, and stack-relative operands keep their offsets.
The same register must work at every participating site. The outliner can
choose any integer register except `zero`, `sp`, `gp` and `tp`. It prefers
`t0` and then `ra` when savings tie. A function that saved `ra` can borrow it
if the original code restores or overwrites it before any read. Under
Zicfilp only x1, x5 and x7 can return to a continuation without an LPAD.

A function that contains NTL or C.NTL keeps its original transfers so that
inserting a call or branch cannot displace a hint's immediate consumer.
Enabling Zihintntl alone leaves unrelated sequences eligible for outlining.
The [outlining tests](../../test/optimizers/test_riscv_outliner.py) run
both cases under QEMU with a vector result live across the shared body.

A backward analysis tracks all candidates together. The shared instructions
must neither read nor write the chosen register. The reordered continuation
must overwrite it before any read or return on every path. A caller using
a function pointer can observe the value even if every known caller ignores
it. Functions with LR/SC are excluded to preserve reservation progress.

For a direct or statically resolved call to an eligible entry, the outliner
tracks which incoming registers the callee reads before writing and which
can return unchanged. Unchanged values require a proof after the call.
Calls retain their conservative argument reads. Unknown transfers and
unresolved call cycles keep incoming values live. An explicit link write
replaces the old value before entering a callee, except when JALR reads
that register to compute the target. Only calls that write `ra` use the
callee's return summary. A `ret` can bypass the continuation of a call
that writes `t0`.

The callee's `ret` or `c.jr ra` must still use the original return PC.
For example, `lui ra,2` followed by `ret` can enter a helper at 0x2000
that reads a caller's live registers. The analysis tracks exact register
copies made by ADDI with a zero immediate or C.MV. Every incoming path
must preserve the copy, including across nested calls and loop backedges.
On RV64 a matching C.SDSP and C.LDSP can also prove a restore. The
analysis follows the 64 doubleword slots relative to the current SP.
Another C.SDSP updates its own slot. A call, a change to SP or another
possible memory write invalidates the saved slots. An unproven restore
keeps surviving inputs live. A branch that writes a nonstandard link can also return
through a separate local region. Its only guaranteed overwrite is the
link itself, and JALR can read that register before writing it.

For each instruction order, the planner compares savings from the sites
that can use each register. This applies to full matches and subsets.
A four-byte `jal zero` skips reclaimed bytes before a later call, preserving
the original return PC. The planner charges that jump to the site. The
patched call supplies the register for the shared return. Input JAL and
JALR instructions writing a link outside the conventional `ra` and `t0`
pair retain their branch classification. A possible local continuation
starts an independent region without adding an edge to the decoded
branch. Such a function keeps its original layout. When a direct edge
also reaches the continuation, its register values can differ from
those on return. The [call-target analysis](call_targets.py) retains a
possible callee for function removal and requires the base to be known
on every incoming path before using the callee's liveness summary.

The outliner emits C.J only when the matched ending contains compressed
code. If the retained ending moves during layout, the outliner can retry with
another copy. Each retry drops the previous target, preserves the shared
suffix and remaining branch widths, and rechecks layout and placement.

The optional CUDA solver still handles the `t0` bit for batched graphs.
The CPU solves the remaining bits and handles the entire graph on fallback.

## Cross-references

The pipeline scans raw pointers at every byte and checks direct control flow
and address construction at every aligned offset in each mapped range. With
a CUDA compiler and device, RV32 and RV64 batch the pointer scan and search
standard and compressed instruction parcels for possible direct references on
the GPU. SLEIGH validates each candidate on the CPU. The CPU scan handles
unsupported mappings and resumes at the first unfinished batch if CUDA fails.

The CPU tracks address constants through LUI, AUIPC, immediate and register
arithmetic, compressed forms, loads and indirect jumps. Logical right shifts
include SRLI, C.SRLI and RV64 SRLIW. Both scanners follow SH1ADD, SH2ADD
and SH3ADD plus RV64 ADD.UW, SH1ADD.UW, SH2ADD.UW, SH3ADD.UW and SLLI.UW.
The .UW operations zero-extend the first input before shifting and adding.
The scan combines `__global_pointer$`
with every GP value formed by adjacent AUIPC/ADDI or LUI/ADDI instructions
in the mapped scan ranges. A pair can span adjacent mappings. The Python
and native scanners use these candidates anywhere in the image, even before the
initializer in address order. Other registers follow linear instruction
sequences within a scan range.

For lifted functions, a separate analysis follows register constants across
control flow to resolve JALR and C.JALR calls. It handles AUIPC and LUI,
register copies and integer arithmetic, including compressed forms. It
intersects known values at joins and loop headers. Alternate entries start
with unknown registers. Loads invalidate their destination, and calls
discard prior constants. An unresolved local jump prevents proofs that
depend on an earlier register write.

An external branch, direct call or resolved JALR transfer into a function's
interior excludes the entire function from removal and outlining. This check
also applies to fixed-address ELF images. For callers missing from an ELF
export, the uplifter follows direct control flow from the ELF entry point
and lifted code. It also recognizes a decoded AUIPC or LUI immediately
followed by a JALR using the same nonzero base register. This covers
unrelaxed calls and tail calls in both lifted and omitted callers. Requiring known
instruction starts keeps the upper half of a 32-bit instruction from
being mistaken for a compressed branch.

The uplifter keeps call references from the normal entry even when another
call can enter partway through an address calculation. This includes cases
where a branch places the low half of a calculation earlier in the file.
The outliner checks the targets again with unknown registers at every
possible entry before using the callee's register effects. Only calls
to exact function entries participate. Targets that depend on a logical
right shift or Zba arithmetic are used for reference recovery only. The
outliner keeps the conservative register effects of an unresolved call in those cases.
The underlying instructions retain their indirect control-flow classification.

## Tests

`test/isa/test_riscv_extensions.py` checks the supplemental instruction
inventory, profile collisions, register and alignment restrictions, and
agreement among decoding and relocation paths. See the
[coverage notes](../../test/isa/manual/README.md#risc-v) for sources and regeneration.

`test/isa/test_riscv_compressed.py` checks every 16-bit encoding in the
three compressed quadrants of RV32GC and RV64GC against the C 2.0 field
diagrams. It checks both decode paths, rejects reserved and custom slots
in these profiles and tests a second placement for every legal instruction.
GNU as and ld verify the non-HINT words and every changed displacement.

`test/isa/test_riscv.py` uses GNU RISC-V binutils to assemble both RV32 and RV64
fixtures. Tests check instruction boundaries against GNU objdump, register and
memory effects against independently specified results, and relocation across
the corpus against newly assembled bytes. Direct branches and jumps are
checked against GNU-linked bytes at their displacement limits. Both decode
paths check reserved encodings and every proper prefix of the corpus.
The device tests check the same compressed quadrants against the manual,
compare RV32 and RV64 scans with the scalar decoder and cover
pointer widths, address wrapping, malformed parcels, mapping boundaries, and
CPU fallback after a failed batch. The RV32 and RV64 end-to-end checks run the
pcre2 suite and pcre2grep corpus under QEMU.

```sh
python -m pytest -q test/isa/test_riscv.py test/isa/test_riscv_references.py
python -m pytest -q test/isa/test_riscv_manual.py test/isa/test_riscv_extensions.py test/isa/test_riscv_compressed.py
python -m pytest -q test/gpu -k 'riscv or rv32'
make -C test e2e-riscv
make -C test e2e-riscv32
```
