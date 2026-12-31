# sleigher

Direct reader and interpreter for Ghidra's compiled SLEIGH `.sla` files.

## Modules

- `sla.py` decodes the packed format, address spaces, symbol table,
  constructors, decision trees, pattern expressions, and P-code templates.
- `sleigher.py` is the base decoder interface (`parse`, `reassemble`).
- `x86_sleigher.py` binds the pinned x86-32 and x86-64 specifications and context defaults.
- `x86_vsib.py` validates vector addressing and extracts gather operands.

## Current coverage

`X86Sleigher` decodes instructions by resolving the SLEIGH decision tree and
constructor operands recursively. It applies constructor context changes, which
covers prefix wrappers such as REX, VEX, and EVEX, and propagates the updated
context into nested constructors. Registers, flags, and memory effects are
derived from the constructor's P-code template.

The reader checks handle selectors when parsing a template and again
when evaluating it, including templates loaded from a cache.
Space, offset, size and the shifted or offset form use selectors 0–3.
An unknown selector raises `SlaError` even if the operand has no varnode.

Both x86 modes limit decoding to 15 bytes and report the abort target
and success fallthrough of `XBEGIN`. In long mode, the address-size
override on a relative address operand selects EIP. The local table marks
the displacement of `LEA`, loads and stores. Reassembly uses the next
instruction address and 32-bit wrapping arithmetic. Near branches have
[separate operand-size rules](../x86_64/README.md#near-transfers-in-long-mode).
The ENCLU constructor defers to the CPU during device scans because its
run-time leaf can select either a transfer or a normal continuation.
Both paths report an unresolved local edge and the next PC.

Registers are canonicalized before they reach the IR. GPR subregisters map to
their mode's full-width parent, vector views and XMM/YMM registers map to ZMM, MM views map
to MM, x87 high words map to ST, and flags/eflags/rflags as well as the x87
condition codes C0-C3 map to the single flag state. SLEIGH scratch registers
(for example `XmmResult`, `xmmTmp*`, and `BCST*`) are excluded rather than
leaked as machine state.

In long mode, AMX palette 1 adds TILECFG and TMM0 through TMM7 to
the register vocabulary. These registers also participate in opaque
effects and unknown transfer clobbers. The [AMX constructors](../x86_64/ghidra/amx.sinc)
record reads and writes at the register level. They leave numerical
results and dynamically sized memory rows to userops.

The x86 reader tracks register bytes already defined by the current
instruction within each straight-line P-code sequence. Reading a result
to zero-extend it or to assemble the next vector lane adds no incoming
dependency when all its bytes have been written. The reader visits inputs
before recording a definition and clears those definitions at branches,
calls, returns and labels. Memory aliases remain conservative. This
analysis is opt-in for each architecture.

The IR aliases all flags. A partial flag update counts as a write, as
with INC preserving CF and ROL preserving SF, ZF, AF and PF. RCL and
RCR also consume CF. Shift and rotate opcodes accepting CL or imm8 retain
an incoming flags dependency for a possible zero masked count. This
conservative rule covers each opcode without constant-folding individual
immediates, including 3. The D0 and D1 opcodes always count one. See the
SDM vol. 2 Flags Affected entries for rotates, shifts, SHLD and SHRD.

Both x86 modes use the ModR/M reg field for control and debug register
selectors, and r/m for the general-purpose register (SDM vol. 2B
pp. 4-40–44). The [selector tests](../../test/isa/test_x86_system_moves.py)
cover all four Mod values. No SIB or displacement follows. The decoder
rejects CR1, CR5–CR7, CR9–CR15 and DR8–DR15. DR4 and DR5 read CR4.DE
and use the DR6 and DR7 state spaces on successful execution.

DIV, IDIV and MOV to or from control and debug registers leave the
arithmetic flags undefined (SDM vol. 2, Flags Affected). They clobber
the flag state so a comparison feeding SETcc cannot cross them. This
includes MOV to or from CR8, even though it is not serializing.

### x87 control and status

The SDM vol. 2 FPU Flags Affected tables define the condition bits
C0–C3 or leave some of them undefined. Both cases clobber the shared
flag state and the containing status word. Partial updates depend on
its incoming value. For example, FXCH exchanges ST(0) with ST(i),
defaulting to ST(1), and clears C1. FADD and FRNDINT report whether
rounding went up in C1. FPREM and FPREM1 use C2 to signal incomplete
reduction. With complete reduction C0, C3 and C1 hold the three low
quotient bits. FNSTSW AX reads the prior status before its own C bits
become undefined.

The control word supplies precision, rounding and exception masks.
Waiting instructions also check pending unmasked exceptions. This
distinguishes FINIT from FNINIT, FSTSW from FNSTSW and FCLEX from
FNCLEX. The [status tests](../../test/isa/test_x86_ordering.py) include
those pairs. The [outliner tests](../../test/optimizers/test_x86_barriers.py)
observe results and quotient bits before and after rewriting.

### Saved x87 pointers and opcode

Non-control x87 instructions record their address in FIP. They can
also change the data pointer (FDP) and the 11-bit opcode (FOP).
With CPUID leaf 7, subleaf 0, EBX bit 6 set, updating FDP requires
an unmasked x87 exception. Without a memory operand the architectural
value of FDP is undefined. FOP can update on an unmasked exception or
in opcode compatibility mode. The IR covers all these cases with
possible writes to `FPUInstructionPointer`, `FPUDataPointer` and
`FPULastInstructionOpcode`. Both pointers use the mode's native width
and the opcode occupies two bytes. See [Intel SDM vol. 1 §§8.1.8–10](https://cdrdv2-public.intel.com/843827/253665-sdm-vol-1-dec-24.pdf#page=211).

Of those three fields, FNOP, FINCSTP, FDECSTP and FFREE update only
FIP. See [vol. 1 §8.3.11](https://cdrdv2-public.intel.com/843827/253665-sdm-vol-1-dec-24.pdf#page=225)
and vol. 2A FNOP. The [saved state tests](../../test/isa/test_x86_ordering.py)
also cover controls that save, clear or restore these fields, and
the existing movement restrictions when an instruction records its
own address.

### MMX and x87 tags

MM0–MM7 name the low 64 bits of physical x87 registers. An MM write
also sets bits 79–64 of that slot to ones. ST(i) names a logical slot
relative to TOP, so the same MM register can alias different ST(i)
operands. The decoder orders both views through the shared status
and tag words. Every MM register access, including a store, resets TOP
and marks all eight tags valid. EMMS resets TOP and marks every tag
empty. Both check for pending unmasked x87 exceptions, which adds
control and status word inputs. See [Intel SDM vol. 3A Table 14-2 and
§14.5.1](https://cdrdv2-public.intel.com/835754/253668-sdm-vol-3a.pdf#page=483).

The [transition tests](../../test/isa/test_x86_ordering.py) distinguish
MM operands from XMM and memory alternatives. CVTPI2PD and CVTPI2PS
with an m64 source leave x87 state alone. SDM 325383-064US vol. 2A
pp. 3-246–247 makes this distinction explicit only for CVTPI2PD.
The [earlier CVTPI2PS entry](https://www.c-jump.com/CIS77/reference/Intel/CIS77_24319102/pg_0162.htm)
also exempts m64 from the transition and pending x87 exception check.
See [vol. 1 §11.6.7](https://cdrdv2-public.intel.com/843827/253665-sdm-vol-1-dec-24.pdf#page=288).

x87 operands and pushes check occupancy. Results, pops and FFREE
update individual tags, preserving the rest. FINCSTP and FDECSTP rotate
TOP while leaving the physical tags intact. FLDENV and F[N]STENV can
classify nonempty slots from the existing data. FRSTOR loads new data.
For the reset after a save, the decoder follows the individual vol. 2A
operations. F[N]SAVE initializes the FPU, while F[N]STENV masks
exceptions and preserves occupancy despite the grouping in vol. 3A
Table 14-3. See [vol. 1 §§8.1.7 and 8.5.1.1](https://cdrdv2-public.intel.com/843827/253665-sdm-vol-1-dec-24.pdf#page=210).
The [outline tests](../../test/optimizers/test_x86_barriers.py) check
the abridged tag word saved by FXSAVE in the caller.

### SIMD control and status

The x86 decoder supplements P-code with MXCSR inputs and outputs
([Intel SDM vol. 1 §10.2.3 and Table 15-4](https://cdrdv2-public.intel.com/843827/253665-sdm-vol-1-dec-24.pdf)).
SIMD operations that can raise a floating-point exception read the
control and sticky status bits and can update the status. This keeps
two such operations in order even when their vector registers differ.
The IR models the whole register and allows for any active lane.

For an EVEX register operand, exception suppression (including embedded
rounding) removes the status write. A memory broadcast using the same
EVEX.b bit can still set status. Denormal handling can require the input
even with suppressed exceptions. VFPCLASS, VRCP14 and VRSQRT14 use
control bits without setting exception flags. Logical operations such
as XORPS and exact conversions from dword integers to binary64 have no
MXCSR dependency. See the [SDM cases](../../test/isa/test_x86_ordering.py).

### Masking, opaque operations and coverage

EVEX masking reads a prior vector destination for merge masking. Zero
masking and disabled masking omit that input unless the operation also
uses the destination as data. A masked store can leave inactive memory
lanes untouched. The stack analysis requires a definite covering store
before treating a temporary return slot as dead. The shared x86 tables
reject EVEX.z without a writemask, zeroing of a memory or mask-register
destination and an encoded mask on instructions without a mask operand.

Opaque userops are handled conservatively. A `CALLOTHER` with no result
varnode, or the `cpuid` family (whose implicit input is not in P-code), is
treated as reading and writing every tracked register, flag, and memory state.
Userops whose results are fully described by P-code keep their precise effects.
The [VMX corrections](../x86_64/ghidra/operands.py) give VMREAD distinct
data and status results and VMPTRST a memory output. The scalar decoder
adds the eight-byte EPTP-list read for VMFUNC.

Tests cover a data-driven matrix of x86-64 instructions, a hand-written
category matrix covering partial registers, SIMD, x87, mask registers, memory
addressing and segments, and [manual-derived operand and state rules](../../test/isa/intel_manual.py)
for each tested Intel form in both modes. Malformed and truncated byte
sequences must return `None` unless a shorter instruction is complete.
The [prefix tests](../../test/isa/test_x86_memory.py) check that `9B` is
a complete WAIT even before a partial FN instruction. An unprefixed WAIT
and its complete matching FN instruction can be decoded as a pair. A
prefix before WAIT belongs to WAIT alone. Both device backends defer
the six [waiting forms](../x86_64/README.md) to this scalar check.

IA-32 uses [a compiled extension of the stock specification](../../other_peoples_bugs.md#ghidra-122-ia-32-constructors).
The [mode inventory](../../test/isa/manual/README.md) tests both x86 modes
and keeps separate opcode rows even when their operand labels coincide.

The original Intel 64-bit instruction corpus under `isa/x86_64/test/` covers 3,377
unique labels from the Intel instruction tables. Every form is decoded and
reassembled, with bytes checked against NASM assembled at a relocated origin.
Both x86 modes restore the trailing immediate on
[five scalar EVEX forms](../../other_peoples_bugs.md#ghidra-122-sleigh-missing-evex-immediate)
in the tables used by the CPU and GPU. Only direct tests of the unmodified
Ghidra specifications mark those forms as expected failures. The
[source correction examples](../../test/isa/test_x86_sleigh.py) also
exercise the published Ghidra 12.2 tables and the locally built versions
against the same Intel SDM requirements.

`reassemble()` preserves position-independent encodings and repatches direct
relative branch/call and RIP-relative displacement fields so the absolute
target stays fixed. The x86-64 decoder wraps RIP sums to 64 bits and uses
the signed modular difference when checking reach. A 67H prefix on a
relative memory operand selects a 32-bit sum. Dedicated tests cover RIP-relative loads, stores, `lea`,
`cmp`, `call`, `jmp`, vector loads, target preservation, and disp32 overflow
rejection.

This is not a full SLEIGH compiler. It implements the runtime subset needed for
instruction decoding, state-space recovery, and relative relocation.
