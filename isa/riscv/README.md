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

## Decoding and relocation

The decoder reads one 16-bit or 32-bit instruction at a time. It rejects
unaligned addresses, truncated parcels, unsupported longer instruction
lengths, and unresolved constructors. Integer and floating-point register
state uses ABI names. RAM, CSR accesses, and atomic reservations are tracked
separately. Instructions with absent P-code, including most vector forms in
the pinned spec, have opaque state effects.

For large function sets, CUDA batches SLEIGH resolution and state recovery
for common scalar arithmetic and integer memory operations, including
compressed forms. Results are valid for the current image revision. The
scalar CPU decoder handles other forms and keeps running during a cold CUDA
build. Per-address decode diagnostics are preserved for malformed inputs.

Relocation preserves the absolute destinations of direct jumps and branches.
It preserves the value of an AUIPC result when the new PC leaves that value
encodable in the original instruction width. The encoder rejects relocation
that would require editing a separate low-immediate instruction.

## Outlining

The shared call uses `jal rd, target` and the return uses `jalr zero, 0(rd)`.
Both encodings are four bytes, and stack-relative operands keep their offsets.
The same register must work at every participating site. The outliner can
choose any integer register except `zero`, `sp`, `gp` and `tp`. It prefers
`t0` and then `ra` when savings tie. A function that saved `ra` can borrow it
if the original code restores or overwrites it before any read.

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

For each instruction order, the planner compares savings from the sites
that can use each register. This applies to full matches and subsets.
A four-byte `jal zero` skips reclaimed bytes before a later call, preserving
the original return PC. The planner charges that jump to the site. The
patched call supplies the register for the shared return. Input JALs
outside the conventional `ra` and `t0` pair retain their branch classification.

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
include SRLI, C.SRLI and RV64 SRLIW. The scan combines `__global_pointer$`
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

The uplifter keeps call references from the normal entry even when another
call can enter partway through an address calculation. This includes cases
where a branch places the low half of a calculation earlier in the file.
The outliner checks the targets again with unknown registers at every
possible entry before using the callee's register effects. Only calls
to exact function entries participate. Targets that depend on a logical
right shift are used for reference recovery only. The outliner keeps the
conservative register effects of an unresolved call in those cases.
The underlying instructions retain their indirect control-flow classification.

## Tests

`test/isa/test_riscv.py` uses GNU RISC-V binutils to assemble both RV32 and RV64
fixtures. Tests check instruction boundaries against GNU objdump, register and
memory effects against independently specified results, and relocation across
the corpus against newly assembled bytes. Direct branches and jumps are
checked against GNU-linked bytes at their displacement limits. Both decode
paths check reserved encodings and every proper prefix of the corpus.
The CUDA tests compare RV32 and RV64 scans with the scalar decoder and cover
pointer widths, address wrapping, malformed parcels, mapping boundaries, and
CPU fallback after a failed batch. The RV32 and RV64 end-to-end checks run the
pcre2 suite and pcre2grep corpus under QEMU.

```sh
python -m pytest -q test/isa/test_riscv.py test/isa/test_riscv_references.py
python -m pytest -q test/gpu -k 'riscv or rv32'
make -C test e2e-riscv
make -C test e2e-riscv32
```
