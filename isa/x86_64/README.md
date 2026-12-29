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

- `x86-64.sla` — original compiled SLEIGH specification for regression tests.
- `x86-64.slaspec` — top-level SLEIGH source. Rebuilding it requires the rest
  of Ghidra's `Processors/x86/data/languages` tree.
- `x86-64.pspec` — processor spec for `x86:LE:64:default`.
- `x86.ldefs` — language definitions used to locate the spec.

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

## RIP-relative references

For fixed-address and position-independent ELF images and for PE, the
reference scan checks executable mappings for RIP-relative operands. It
includes code outside the exported functions. A `LEA` that materializes a
function entry keeps that function live even if the subsequent call is
indirect. The decoder checks the displacement against the end of the
whole instruction, including any trailing immediate.

The instruction must fit in one file-backed executable mapping. In fixed-address
ELF images, the RIP-relative scan checks function entries for removal and
candidate endings for outlining. In raw images it protects shared endings only.

Direct calls and branches have a separate check. An external transfer into a
function's interior preserves the entire function, even in fixed-address ELF
images. The uplifter uses the lifted control-flow graph and follows the
image entry point through omitted callers. This avoids mistaking a call opcode
inside an immediate for a separate instruction.

Pointer scans consider full 64-bit addresses and both zero-extended and
sign-extended 32-bit values. Call-based outlining compares RIP-relative
operands by absolute target even above 2 GiB. An EIP-relative LEA must
stay at its original address. If one function cannot be relocated, other
checked sites can still share the body when profitable.

## Outlining and stack-relative operands

`X86_64ISA.is_outlinable` rejects control-flow instructions, anything that
modifies RSP, and anything that uses RSP as a value rather than only as an
address base.  It also rejects trap and control-transfer mnemonics such as
`INT`, `INT3`, `HLT`, `UD2`, and `RSM`, which the SLEIGH decoder classifies as
`ARITHMETIC`, and stack-relative memory operands that cannot be biased in
place.  `ENDBR32`/`ENDBR64` stay at their function entries for CET.

Functions that use MPX are excluded from outlining. A new transfer
without a BND prefix can clear bounds registers. BNDMK reads its base
register directly for the lower bound, so adjusting the displacement
cannot preserve both bounds when RSP changes.

MOV to SS excludes the function from outlining. Shadow stack instructions
cannot enter shared bodies. An FNSTENV, FSTENV, FNSAVE, FSAVE, FXSAVE or
FXSAVE64 in executable code can expose the last x87 instruction address,
so x87 instructions stay fixed throughout that image.

An escaped or indexed stack address blocks outlining in its block and
downstream blocks. A local or unresolved call in such a function excludes
the entire function. A leading PUSH RBP, optionally after ENDBR64, can
save the caller's frame pointer when the prologue has no back edge.

`uses_red_zone` walks the function's control-flow graph with symbolic RSP and
RBP offsets.  A frame-pointer function that never subtracts from RSP keeps its
locals below RSP, so both RSP- and RBP-relative accesses are checked against the
current stack pointer.

`can_outline_region` uses that analysis to decide whether a red-zone function
may still be outlined.  The outline call pushes its return address at
`[rsp - 8, rsp)`, so that 8-byte slot must be dead at the source site.  The moved
window must neither read nor write the slot.  The pass then follows every
control-flow path until the slot is overwritten by a full-width store, a call or
push at the same stack depth, or a return; any read before that point rejects the
site.  Calls at a different stack depth, unmodeled stack updates, unknown RBP
state, indirect flows, and instructions that copy RSP or RBP into another
register or compute an RSP- or RBP-relative address with `LEA` are rejected;
the scan cannot follow those aliases.  Sites whose stack pointer is not a
multiple of the pointer size are rejected so two outline sites cannot have
partially overlapping return-address slots.  The outliner drops only the sites
that fail, recomputes the match's savings, and leaves the rest of the function
unchanged.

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
`[esp+...]` and segment-relative operands are covered.  EVEX disp32 operands
are handled normally.  The pinned SLEIGH model for `INVPCID` also resolves its
register operand from the r/m field, so stack-relative `INVPCID` forms are
conservatively treated as RSP value uses.

## Test fixtures

`test/opcodes.s` holds the multi-opcode decoder matrix.
`test/intel_64bit_forms.txt` is the original
Intel 64-bit corpus of unique operand labels, assembled through NASM by
`test/intel_cases.py`. The [mode inventory](../../test/isa/manual/README.md#intel)
also covers repeated opcode rows, register and memory alternatives and
the long-mode LAHF and SAHF forms. Build the original fixtures with

```sh
make -C isa/x86_64/test
```
