"""Core intermediate representation shared by every stage.

The normative description of these types lives in ``ir.md``.  This module
defines the data model; ISA-specific behaviour lives on the ISA implementations.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


class AddressKind(Enum):
    """How a control-flow or data-flow target is known."""

    ABSOLUTE = auto()
    UNK_LOCAL = auto()
    UNK_NONLOCAL = auto()


@dataclass(frozen=True, slots=True)
class Address:
    """A resolved or unresolved location.

    ``value`` is meaningful only for :attr:`AddressKind.ABSOLUTE`.
    """

    kind: AddressKind
    value: int = 0

    @classmethod
    def absolute(cls, value: int) -> "Address":
        return cls(AddressKind.ABSOLUTE, value)

    @classmethod
    def unknown_local(cls) -> "Address":
        return cls(AddressKind.UNK_LOCAL)

    @classmethod
    def unknown_nonlocal(cls) -> "Address":
        return cls(AddressKind.UNK_NONLOCAL)


@dataclass(frozen=True, slots=True)
class JumpRange:
    """Inclusive linear displacements measured from the jump instruction's start."""

    minimum: int
    maximum: int

    def destinations(self, source: int) -> tuple[int, int]:
        return source + self.minimum, source + self.maximum

    def sources(self, destination: int) -> tuple[int, int]:
        return destination - self.maximum, destination - self.minimum


class StateSpaceKind(Enum):
    REGISTER = auto()
    FLAG = auto()
    MEMORY = auto()


@dataclass(frozen=True, slots=True)
class StateSpace:
    """A unit of machine state used for dependency tracking.

    Registers are canonical (sub-registers map to their parent), all flags are
    one state space, and memory is conservatively aliased until an alias
    analysis exists. On x86, SIMD operations that depend on MXCSR read it
    and those that can accumulate exceptions also write it.
    AMX palette 1 on x86-64 uses 1024-byte TMM0 through TMM7 registers
    and a 64-byte TILECFG. RDSSP reads CR4, SSP and the old destination.
    INCSSP reads CR4, SSP, the count register and shadow-stack memory.
    Shadow-stack token operations read CR4, access eight-byte tokens and
    write SSP. RSTORSSP and CLRSSBSY write flags. SETSSBSY reads
    IA32_PL0_SSP. SAVEPREVSSP reads CF and may pop IA-32 padding.
    The x87 condition codes alias flags and FPUStatusWord. Waiting forms
    read the status and control words to check pending exceptions.
    MMX register operands and EMMS also check pending exceptions and
    reset TOP. MMX register operations mark all x87 tags valid and
    EMMS marks them empty. Stack operations share FPUTagWord.
    Non-control x87 operations can change the saved instruction pointer,
    data pointer and last opcode. The latter two effects include undefined
    values and updates conditional on processor features and exceptions.
    In both x86 modes, instructions recording their own x87 PC stay fixed
    when an environment save can expose that address.
    On PowerPC, GPRs, LR, CTR and XER are 64-bit in both computation
    modes. PC uses the effective address width. Floating-point and vector
    views alias full VSX registers, accumulators overlap four VSX registers, and all
    condition fields share CR. Partial CR updates depend on the old CR.
    PowerPC SPR placement depends on the selector and transfer direction.
    Reading saved exception state such as SRR0 permits a move in order.
    MIPS floating conditions share FCSR. MIPS FPR state covers the full
    64-bit register.
    O32 doubles and high words cover an aligned pair when FR=0
    is possible. FR=1 uses individual registers. Memory transfers use
    their width in bytes, including the full unit for left/right merges.
    CP0 and CP2 each use one shared state. Isolated
    MFC0 reads of PRId, BadVAddr, Config1 and Config3 and native DMFC0
    reads of BadVAddr can move in order in the same context. RISC-V F,
    D and Q use the full 32-, 64- or 128-bit FP register respectively.
    Zfinx uses integer state and RV32 pairs name both
    registers unless the pair starts at zero. Dynamic RISC-V vector groups
    conservatively alias the vector file. Vector width pairs depend on
    the vector profile independently of scalar FLEN. On 32-bit ARM,
    each pair of S registers aliases a D register and GE and Q share xPSR.
    ARMv7-A Qn aliases D(2n) and D(2n+1). CP14 and CP15 share system
    state, including side effects on reads. MRS CPSR also reads flags.
    On AArch64, FPCR and FPSR alias fpstate. Writing either register
    preserves the other and depends on the incoming fpstate.
    RNDR and RNDRRS also write NZCV. A DCC or ICC_IAR read changes
    system state. A write to SPSel can change the visible SP.
    """

    kind: StateSpaceKind
    name: str
    size: int

    # TODO(alias analysis): add base/index/scale/displacement or an opaque
    # alias set for memory state spaces.


class InstructionType(Enum):
    CALL = auto()
    CALL_INDIRECT = auto()
    BRANCH = auto()
    RET = auto()
    NOP = auto()
    ARITHMETIC = auto()
    RIP_RELATIVE = auto()
    OUTLINE_RESULT_CALL = auto()  # Synthesized call with architecture-specific link or stack effects.
    PC_RELATIVE = auto()  # Forms a PC-relative data address without branching.


@dataclass
class Instruction:
    """A single decoded machine instruction with its own mutable state and flows.

    A delayed MIPS transfer owns its delay slot in the same instruction.
    An active CTC1 that can trigger an exception pins the whole bundle.
    Standard barriers can move in order with their sequence intact.
    Both words count toward its length. State includes the slot unless
    the branch always annuls it. A reachable SYSCALL, BREAK or SDBBP
    in the slot adds an unknown nonlocal edge after the ordinary targets
    unless the edge already exists. The continuation is PC + 8.
    A PowerPC prefix and suffix also form a single eight-byte instruction.
    PC_RELATIVE preserves the data address across relocation, using PC + 4
    for ADDPCIS and the prefix PC for a prefixed displacement.

    The ISA's outline key can include an absolute target that is wider than
    its encoded displacement. The instruction's length and original_data
    describe its actual machine code.

    An ISA can allow outlining around a context-dependent instruction when
    its context is preserved, as with a PowerPC call kept at its original PC.
    The outliner can also pin an otherwise relocatable instruction, as with
    a recursive ARM call or a RISC-V call whose link value is observable.
    On x86, STI, MOV to SS and (in 32-bit mode) POP SS stay fixed and exclude
    their entire function from outlining to preserve the interrupt shadow.
    A mode-matching ENDBR marks an indirect target and stays at its PC.
    Explicit shadow-stack operations exclude call-based outlines throughout
    their function. A non-linking jump preserves the shadow stack.
    ENCLU stays fixed and has an unknown local branch and a continuation.
    ENCLS and ENCLV can relocate. Enclave state effects cover every leaf.
    TDCALL, SEAMCALL and SEAMRET stay fixed. SEAMOPS can relocate in order.
    MOV to CR0, CR3 or CR4, WRMSR, WRMSRNS and VMFUNC stay fixed because
    they can change instruction fetch. So does WRMSRLIST in long mode.
    WBNOINVD, XSUSLDTRK, XRESLDTRK and long-mode CLUI can relocate in
    order. VMX operations preserve order. VMREAD
    reports status in flags and may leave its destination unchanged.
    MOV with DR4 or DR5 stays fixed because CR4.DE can
    cause an invalid-opcode exception. Ordering barriers such as fences,
    locked operations and floating-point control transfers cannot be
    outlined or reordered.
    In 32-bit mode LSS can change the stack segment and pointer width.
    It can relocate but prevents reordering and outlining.
    A direct call's target precedes its continuation in flows_to, even
    when no-return metadata permits the call to end a function. On x86-64,
    direct and indirect calls both depend on and clobber R10, which can
    carry the static chain of a nested function.
    Both x86 modes pin original direct and indirect calls because the
    callee can observe the pushed return address. Synthesized outline
    calls can move. A zero-displacement x86-64 CALL rel32 pushes eight
    bytes for the following instruction to consume.
    RIP-relative targets and continuations wrap modulo 2**64. A 67H
    memory operand uses EIP and wraps modulo 2**32.
    A stack adjustment or frame restore can expose an earlier return
    slot to a read even when no operand addresses memory below RSP.
    RISC-V call analysis can prove an indirect target without changing these flows.
    A move of an original JAL or JALR through ra or t0, or RV32 C.JAL,
    must not remove or create a call to its own continuation. This
    includes known JALR targets with a zero base.
    RISC-V writes that can clear misa.C retain their PC modulo four
    because an IALIGN increase can suppress the write.
    On RISC-V all GPRs are live at every original RET. A synthesized
    outline call modifies the chosen link register and the matching
    return depends on it, even when raw decoding would report a branch.
    An EBREAK followed by the semihosting exit marker prevents outlining
    because a debugger can observe the four bytes before EBREAK. A split
    entry marker keeps both contributing instructions at their original PCs.
    A branch target change must preserve the presence or absence of that
    marker. Reads of either marker can cross function boundaries.
    On ARM, moving a decoded Thumb or A64 BL must not remove or create
    a call to its own continuation. Thumb MOV from PC to a low register
    can become narrow ADR. MOV PC,PC T1 can become a narrow B.
    An A32 ALU operation can materialize a constant PC-derived
    result if width, predicate and observable flags are preserved.
    An A32 ALU branch preserves the target instruction state. Its
    unresolved edge, if present, precedes known addresses in carry
    order. A failed predicate adds the continuation last.
    A literal access can cover several instruction
    words or Thumb halfwords, including a movable function entry.
    A32 ALU exception returns preserve raw results for each input carry.
    Known targets use restored alignment. Predicate failure follows the explicit
    targets. ENTERX branches to PC + 4 in ThumbEE state and stays fixed.
    In ThumbEE, LEAVEX switches back. A redundant transition is a NOP.
    A ThumbEE check lists its UNK_NONLOCAL handler before the success
    edges. Its LR result depends on PC. A32 BX PC branches to PC + 8.
    Thumb BX PC branches to PC + 4 in ARM state and stays fixed.
    A wide Thumb ADR may become MOVW, MOV.W or MVN.W. A64 ADR or
    ADRP requires fixed_load_address to use an absolute constant.
    Thumb ITSTATE distinguishes paths that can skip a transfer from paths
    that must take it. IT AL always executes its members. An unlisted
    instruction that spans a function entry references those bytes.
    A synthesized outline call has a continuation. A BRANCH with an
    outline_target transfers to a shared function ending without linking.
    This target can be a block owned by the original function, with a new
    leader at the start of its retained suffix, or a separately placed block.
    """

    original_data: bytes
    type: InstructionType
    length: int
    address: int = 0

    outline_target: Optional["BasicBlock"] = None

    modifies: list[StateSpace] = field(default_factory=list)
    depends_on: list[StateSpace] = field(default_factory=list)
    flows_from: list[Address] = field(default_factory=list)
    # A target equal to the next address may be an explicit branch or call.
    # x86 and RISC-V list coincident target and continuation addresses once.
    flows_to: list[Address] = field(default_factory=list)
    # A new PC may be encodable within the original execution context.
    # Hooking, outlining and reordering have separate constraints.
    context_dependent: bool = False
    # ThumbEE uses a different opcode map and load/store semantics.
    thumb_ee: bool = False
    # A64 ADR/ADRP may use absolute moves only for fixed-address images.
    fixed_load_address: bool = False


@dataclass
class BasicBlock:
    """A maximal straight-line sequence ending at a branch or return.

    Calls do not end a block.  The block owns its instructions.
    """

    start_location: Address
    containing_function: Optional["Function"] = None
    instructions: list[Instruction] = field(default_factory=list)
    used_for_outlining: bool = False
    tail_referenced: bool = False  # An independent entry or data reference can observe the ending.


@dataclass
class Function:
    """A function recovered from the input description.

    Rejoined Ghidra functions retain half-open ranges of alignment NOPs.
    For split Ghidra hooks, the callable entry starts one of the ranges.
    Length sums all fragment sizes, excluding gaps. Use the ranges for
    address bounds. Earlier ranges can own blocks before the entry
    block in address order. Only the declared ranges own instructions,
    and the function is kept out of compaction.
    After outlining, blocks may be separated by reclaimed space. The declared
    start and length still describe the original extent.
    """

    name: str
    file_offset: int
    start_address: int
    length: int

    basic_blocks: list[BasicBlock] = field(default_factory=list)
    incoming_references: list["Reference"] = field(default_factory=list)
    outgoing_references: list["Reference"] = field(default_factory=list)
    alignment_gaps: tuple[tuple[int, int], ...] = ()
    arm_state: str | None = None  # Verified ARMv7-A decoder for this function.

    def has_unk_local_reference(self) -> bool:
        """Return whether any outgoing reference is :attr:`AddressKind.UNK_LOCAL`."""
        return any(
            reference.to.kind is AddressKind.UNK_LOCAL
            for reference in self.outgoing_references
        )

    def pretty_print(self) -> None:
        """Write a human-readable dump of the uplifted function to stdout."""
        instruction_count = sum(
            len(block.instructions) for block in self.basic_blocks
        )
        print(
            f"function {self.name} @ {self.start_address:#x} "
            f"({self.length:#x} bytes, "
            f"{_format_count(len(self.basic_blocks), 'block')}, "
            f"{_format_count(instruction_count, 'instruction')})"
        )
        if self.file_offset >= 0:
            print(f"  file offset: {self.file_offset:#x}")

        if self.incoming_references:
            print(
                "  incoming references "
                f"({_format_count(len(self.incoming_references), 'reference')}):"
            )
            for reference in self.incoming_references:
                print(
                    f"    {_format_address(reference.from_)} -> "
                    f"{_format_address(reference.to)}"
                )

        if self.outgoing_references:
            print(
                "  outgoing references "
                f"({_format_count(len(self.outgoing_references), 'reference')}):"
            )
            for reference in self.outgoing_references:
                print(
                    f"    {_format_address(reference.from_)} -> "
                    f"{_format_address(reference.to)}"
                )

        for index, block in enumerate(self.basic_blocks):
            if index:
                print()
            byte_length = sum(
                instruction.length for instruction in block.instructions
            )
            print(
                f"  block {index} @ {_format_address(block.start_location)} "
                f"({_format_count(len(block.instructions), 'instruction')}, "
                f"{byte_length:#x} bytes)"
            )
            for instruction in block.instructions:
                details: list[str] = []
                if instruction.modifies:
                    details.append(
                        "mod=" + _format_states(instruction.modifies)
                    )
                if instruction.depends_on:
                    details.append(
                        "dep=" + _format_states(instruction.depends_on)
                    )
                if instruction.flows_from:
                    details.append(
                        "from=" + _format_addresses(instruction.flows_from)
                    )
                if instruction.flows_to:
                    details.append(
                        "to=" + _format_addresses(instruction.flows_to)
                    )

                prefix = (
                    f"    {instruction.address:#x}  "
                    f"{instruction.original_data.hex():<30} "
                    f"{instruction.type.name.lower():<14}"
                ).rstrip()
                suffix = "  " + " ".join(details) if details else ""
                if len(prefix) + len(suffix) <= _PRETTY_WIDTH:
                    print(prefix + suffix)
                    continue
                print(prefix)
                for detail in details:
                    for line in textwrap.wrap(
                        detail,
                        width=_PRETTY_WIDTH,
                        initial_indent=_DETAIL_INDENT,
                        subsequent_indent=_DETAIL_INDENT,
                        break_long_words=False,
                        break_on_hyphens=False,
                    ):
                        print(line)


_PRETTY_WIDTH = 110
_DETAIL_INDENT = "      "
_STATE_LIST_LIMIT = 20
_STATE_SAMPLE = 8


def _format_count(count: int, singular: str) -> str:
    """Render a count with a singular or regular plural noun."""
    noun = singular if count == 1 else singular + "s"
    return f"{count} {noun}"


def _format_states(states: list[StateSpace]) -> str:
    """Render a state list, summarizing very large conservative sets."""
    names = [state.name for state in states]
    if len(names) <= _STATE_LIST_LIMIT:
        return ", ".join(names)
    sample = ", ".join(names[:_STATE_SAMPLE])
    omitted = len(names) - _STATE_SAMPLE
    return f"{len(names)} states ({sample}, ... +{omitted})"


def _format_address(address: Address) -> str:
    """Render an :class:`Address` for diagnostics."""
    if address.kind is AddressKind.ABSOLUTE:
        return f"{address.value:#x}"
    return address.kind.name


def _format_addresses(addresses: list[Address]) -> str:
    """Render a list of addresses for diagnostics."""
    return "[" + ", ".join(_format_address(address) for address in addresses) + "]"


@dataclass(frozen=True)
class Reference:
    """A reference between two addresses, possibly inferred outside the CFG.

    The execution walk through unlisted code records reachable fallthroughs
    and call continuations into listed functions. The sliding scan alone
    cannot distinguish these paths from adjacent padding.

    On x86-64 a 32-bit value can refer to both its zero-extended and
    sign-extended 64-bit addresses. For PE table entries, both the slot
    and its RVA target use preferred virtual addresses.
    """

    # ``from`` is a Python keyword, so the field is named ``from_``.
    from_: Address
    to: Address


@dataclass
class FreeSpace:
    """A contiguous range that is no longer occupied by live code."""

    start: Address
    size: int
    diagnostic: str = ""
