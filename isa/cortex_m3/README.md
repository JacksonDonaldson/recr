# Cortex-M3 Thumb-2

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
supported decoder. The malformed suite covers rejected encodings and invalid
IT sequences. IT predicates are applied when lifting a contiguous function.

References use even code addresses. Pointer reads consider every mapped byte
offset for a little-endian 32-bit value and clear its Thumb bit. Direct flow
scans consider halfword-aligned starts. Address construction recovery covers
narrow and wide ADR, PC-relative literal and prefetch operands, and MOVW/MOVT.
The wide-move scan normally matches both halves independently and can read
a consecutive MOVT across a mapping boundary. This covers register copies,
instruction scheduling and addresses formed across function boundaries.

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

Direct branches, ADR, supported literal loads and prefetches retain their
original width when relocated. Literal LDRD uses a signed direction bit and
an unsigned word-scaled offset. The fixed-address encoder rejects placements
outside the original encoding's range, unsupported PC uses, and displaced IT
members.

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

CUDA scans Thumb pointers and direct flow candidates from the mapped image.
Range decoding classifies direct flows and common narrow arithmetic and NOP
encodings on the device. Capstone validates direct flows and classifies the
other encodings. The backend uses the shared CUDA outline matcher and falls
back to scalar scans on ordinary runs when CUDA is unavailable.

Run the [Cortex-M3 pcre2 workload](../../test/e2e/README.md#cortex-m3-pcre2-firmware)
with `make -C test e2e-cortex-m3`. It executes three calls to an outlined
body on Unicorn and compares the original and compacted result streams.
