"""ISA encoding contract shared by the uplifter, optimizers, and ISAs.

The normative description lives in ``ir.md``.  This class is the interface each
concrete ISA implements; see :mod:`isa.x86_64` for the first implementation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, AbstractSet, Callable, ClassVar, Iterable, Iterator, Sequence

from ir import Address, AddressKind, Instruction, InstructionType, JumpRange

if TYPE_CHECKING:
    from binary.binary import Binary
    from ir import BasicBlock, Function


@dataclass(frozen=True)
class DecodedFlow:
    """Control-flow facts about one decoded instruction.

    :meth:`ISA.decode_flows` returns these instead of an
    :class:`~ir.Instruction` because state effects dominate decode time and a
    whole-image scan only needs the control flow.
    """

    address: int
    length: int
    type: InstructionType
    flows_to: tuple[Address, ...]

    def references(self, targets: AbstractSet[int]) -> Iterator[tuple[int, int]]:
        fallthrough = self.address + self.length
        for target in self.flows_to:
            if target.kind is not AddressKind.ABSOLUTE or target.value not in targets:
                continue
            if self.type is InstructionType.BRANCH or target.value != fallthrough:
                yield self.address, target.value


class ISA(ABC):
    """Interface for an instruction-set architecture."""

    name: ClassVar[str] = ""
    supports_outlining: ClassVar[bool] = False
    pointer_size: ClassVar[int] = 0
    track_interior_references: ClassVar[bool] = False

    @abstractmethod
    def disassemble(self, binary: "Binary", address: int) -> Instruction:
        """Decode one instruction at ``address`` and fill in its dependencies."""
        raise NotImplementedError

    def prepare_disassembly(self, binary: "Binary", functions: Sequence["Function"]) -> None:
        """Optionally batch decoding for the supplied function extents."""

    def apply_decode_context(self, instructions: Sequence[Instruction]) -> None:
        """Apply context that spans instructions in one linear function extent."""

    @abstractmethod
    def decode_flows(self, binary: "Binary", address: int) -> DecodedFlow:
        """Decode one instruction's control flow at ``address``.

        Return the same address, length, type, and flow targets as
        :meth:`disassemble` without computing state effects.  Raise
        :class:`ValueError` if no instruction decodes at ``address``.
        """
        raise NotImplementedError

    def call_may_be_skipped(self, instruction: Instruction) -> bool:
        """Whether a CALL can fall through without invoking its target."""
        return instruction.context_dependent

    def fallthrough_target(self, instruction: Instruction) -> int | None:
        """Return the implicit next address of a decoded instruction, if any."""
        target = instruction.address + instruction.length
        return target if Address.absolute(target) in instruction.flows_to else None

    def decode_range(
        self, binary: "Binary", start: int, end: int
    ) -> Iterator[DecodedFlow | None]:
        """Decode one instruction at every address in ``[start, end)``.

        Yields ``None`` where no instruction decodes.  The default
        implementation decodes one address at a time; an ISA may override this
        to batch the work, for example on a GPU.  The yielded flows are
        identical to calling :meth:`decode_flows` at each address.
        """
        for address in range(start, end):
            try:
                yield self.decode_flows(binary, address)
            except ValueError:
                yield None

    def decode_control_flow_range(
        self, binary: "Binary", start: int, end: int
    ) -> Iterator[DecodedFlow]:
        """Yield the flows in ``[start, end)`` that can produce a reference.

        Straight-line instructions are skipped because their only flow is the
        fallthrough, which is never a cross-reference.  This is a filter over
        :meth:`decode_range`, so an override must not yield anything the
        default would have dropped.
        """
        for flow in self.decode_range(binary, start, end):
            if flow is None:
                continue
            if flow.type in (
                InstructionType.ARITHMETIC,
                InstructionType.NOP,
            ):
                continue
            yield flow

    def iter_pointer_references(
        self,
        binary: "Binary",
        start: int,
        end: int,
        targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        """Yield ``(address, target)`` for pointer readings of ``targets``.

        ``targets`` holds the addresses that are worth reporting.  The default
        implementation reads every address; an ISA may override this to scan a
        whole range at once.
        """
        for address in range(start, end):
            for pointer in self.try_interpret_as_pointer(binary, address):
                if (
                    pointer.kind is AddressKind.ABSOLUTE
                    and pointer.value in targets
                ):
                    yield address, pointer.value

    def iter_control_flow_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        """Yield cross-references to targets from decoded control flow."""
        for flow in self.decode_control_flow_range(binary, start, end):
            yield from flow.references(targets)

    def outline_call_target_bounds(self, first: int, last: int) -> tuple[int, int] | None:
        """Return inclusive bounds for a destination reachable from both call sites."""
        return None

    def outline_call_target_intervals(self, first: int, last: int) -> tuple[tuple[int, int], ...] | None:
        """Bound targets of a call anywhere in an inclusive source extent."""
        return None

    def outline_body_starts(
        self, instructions: Sequence[Instruction], first: int, last: int, bounds: tuple[int, int] | None,
    ) -> Iterator[int]:
        """Suggest placements in one free range, subject to final encoding checks."""
        if bounds is None or bounds[0] <= first <= bounds[1]:
            yield first
        if last != first and (bounds is None or bounds[0] <= last <= bounds[1]):
            yield last

    def jump_displacement_range(self) -> JumpRange:
        """Return non-wrapping bounds for the recompiler's fixed-width direct jump."""
        raise NotImplementedError(f"fixed-width direct jump placement is unavailable for {self.name}")

    def iter_address_references(
        self, binary: "Binary", start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        """Yield references formed by architecture-specific instruction sequences."""
        return iter(())

    def is_outlinable(self, instruction: Instruction) -> bool:
        """Return whether ``instruction`` may be moved into an outlined block."""
        return False

    def is_call_outlinable(self, instruction: Instruction) -> bool:
        """Return whether the instruction may participate in a call-based match."""
        return self.is_outlinable(instruction)

    def outline_key(self, instruction: Instruction) -> bytes | None:
        """Compare call-outlinable instructions by operands and absolute targets."""
        try:
            if not self.can_encode(instruction, 0):
                return None
            return self.relocate_instruction(instruction, 0).original_data
        except ValueError:
            return None

    def tail_context(self, function: "Function") -> bool:
        """Check function-wide constraints once before considering any endings."""
        return False

    def is_tail_return(self, item: Instruction) -> bool:
        return item.original_data == self.make_return_instruction().original_data

    def is_tail_jump(self, item: Instruction) -> bool:
        """Recognize an unconditional direct jump with no other effects."""
        return False

    def outline_tail(self, block: "BasicBlock") -> tuple[int, int] | None:
        """Find movable suffix starts in a function admitted by tail_context."""
        items = block.instructions
        if not items or block.containing_function is None:
            return None
        end = items[-1]
        if end.context_dependent:
            return None
        if end.type is InstructionType.RET:
            if end.flows_to or not self.is_tail_return(end):
                return None
        elif end.type is InstructionType.BRANCH:
            if (len(end.flows_to) != 1 or end.flows_to[0].kind is not AddressKind.ABSOLUTE
                    or not self.is_tail_jump(end)):
                return None
            fn = block.containing_function
            if fn.start_address <= end.flows_to[0].value < fn.start_address + fn.length:
                return None
        else:
            return None
        start = len(items) - 1
        while start:
            prev = items[start - 1]
            if (prev.context_dependent or prev.type in (InstructionType.RIP_RELATIVE, InstructionType.PC_RELATIVE)
                    or prev.address + prev.length != items[start].address
                    or prev.flows_to != [Address.absolute(items[start].address)]
                    or any(edge != Address.absolute(prev.address) for edge in items[start].flows_from)
                    or not self.is_outlinable(prev)):
                break
            start -= 1
        return (start, len(items) - 2) if start < len(items) - 1 else None

    def short_tail_branch(self, ending: Sequence[Instruction]) -> Instruction | None:
        """Optional short transfer for a known destination."""
        return None

    def make_tail_branch(self) -> Instruction:
        """Return an untargeted non-linking branch with the outline call's size and reach."""
        raise ValueError(f"tail sharing is disabled for {self.name}")

    def can_reorder_across(self, instruction: Instruction) -> bool:
        """Return whether dependency analysis may move code across this instruction."""
        return True

    def add_extra_stack_space(
        self, instruction: Instruction, pointer_size: int
    ) -> Instruction:
        """Return ``instruction`` with stack-relative operands biased.

        Outlined instructions run with ``pointer_size`` more bytes on the
        stack, so every stack-relative memory operand is shifted by that
        amount.  Raise :class:`ValueError` if the instruction cannot be
        re-encoded in place without changing its length or semantics.
        """
        raise ValueError(f"outlining is disabled for {self.name}")

    def make_call_instruction(self) -> Instruction:
        """Return a direct-call placeholder for an outline source site.

        The returned instruction is not yet targeted; the outliner patches it
        with :meth:`set_instruction_target` after placing the shared block.
        """
        raise ValueError(f"outlining is disabled for {self.name}")

    def make_return_instruction(self) -> Instruction:
        """Return a return instruction for the end of a shared block."""
        raise ValueError(f"outlining is disabled for {self.name}")

    def make_return_for_call(self, call: Instruction) -> Instruction:
        """Build the shared return matching a patched outline call."""
        return self.make_return_instruction()

    def make_outline_skip(self, function: "Function", address: int, resume: int) -> Instruction | None:
        """Optionally jump from the outline call's return PC to the unshifted suffix.

        Return None for ordinary compaction. Raise ValueError if a required
        jump cannot leave any reusable space before the suffix.
        """
        if self._needs_outline_skip(function, resume):
            return self._encode_outline_skip(address, resume)
        return None

    def _needs_outline_skip(self, function: "Function", resume: int) -> bool:
        return False

    def _encode_outline_skip(self, address: int, resume: int) -> Instruction:
        raise ValueError(f"outline jumps are disabled for {self.name}")

    def uses_red_zone(self, function: "Function") -> bool:
        """Return whether ``function`` accesses memory below the stack pointer."""
        return False

    def outline_context(
        self, functions: Sequence["Function"], *, callers: Iterable["Function"] | None = None,
    ) -> AbstractContextManager[None]:
        """Use eligible callees for proofs and all lifted functions to check alternate entries."""
        return nullcontext()

    def can_outline_region(
        self,
        function: "Function",
        block: "BasicBlock",
        instructions: list[Instruction],
        window_start: int,
        window_length: int,
    ) -> bool:
        """Return whether the call and return preserve state at the window.

        ``instructions`` is the block's instruction order after outlining
        reorders it, and the window is ``instructions[window_start:...]``.
        The default implementation allows every region; an ISA with a red zone
        overrides this to prove that the call's pushed return address does not
        overwrite a live stack value.
        """
        return True

    @abstractmethod
    def relocate_instruction(
        self, instruction: Instruction, new_base_address: int
    ) -> Instruction:
        """Re-encode ``instruction`` for ``new_base_address`` without growing it."""
        raise NotImplementedError

    @abstractmethod
    def set_instruction_target(
        self, instruction: Instruction, new_target_address: Address
    ) -> Instruction:
        """Re-encode a branch or call to target ``new_target_address``."""
        raise NotImplementedError

    @abstractmethod
    def can_encode(self, instruction: Instruction, address: int) -> bool:
        """Return whether ``instruction`` can be encoded at ``address``."""
        raise NotImplementedError

    @abstractmethod
    def required_length(self, instruction: Instruction, address: int) -> int:
        """Return the encoded length of ``instruction`` at ``address``."""
        raise NotImplementedError

    @abstractmethod
    def try_interpret_as_pointer(
        self, binary: "Binary", offset: int
    ) -> set[Address]:
        """Interpret bytes at ``offset`` as 64-bit and 32-bit addresses."""
        raise NotImplementedError

    def call_instruction_length(self) -> int:
        """Return the length of the call emitted at an outline source site."""
        raise ValueError(f"outlining is disabled for {self.name}")

    def ret_instruction_length(self) -> int:
        """Return the length of the return emitted at an outline target site."""
        raise ValueError(f"outlining is disabled for {self.name}")


def indexed_outline_skip(isa: ISA, function: "Function") -> Callable[[int, int], Instruction | None]:
    """Cache suffix scans, never jump encodings, for an unchanged function."""
    if getattr(isa.make_outline_skip, "__func__", None) is not ISA.make_outline_skip:
        return lambda address, resume: isa.make_outline_skip(function, address, resume)

    @cache
    def needed(resume: int) -> bool:
        return isa._needs_outline_skip(function, resume)

    def encode(address: int, resume: int) -> Instruction | None:
        return isa._encode_outline_skip(address, resume) if needed(resume) else None

    return encode
