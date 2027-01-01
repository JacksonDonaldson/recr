"""x86-64 ISA backend.

Disassembly and IR are driven by Ghidra's x86-64 SLEIGH specification.  The
backend also knows how to bias explicit stack-relative memory operands, which
the outliner needs when it moves instructions into a block that runs with a
different stack pointer.
"""

from __future__ import annotations

from array import array
from collections import deque
from dataclasses import dataclass, replace
from enum import IntEnum
from functools import partial
from itertools import chain
import re
from typing import TYPE_CHECKING, AbstractSet, Callable, Iterable, Iterator, Sequence
from weakref import ReferenceType, ref

from binary.binary import Binary
from binary.elf import ELF, reference_ranges
from binary.pe import PE
from binary.raw import RawBinary
from ir import (
    Address,
    AddressKind,
    Instruction,
    InstructionType,
    JumpRange,
    StateSpace,
    StateSpaceKind,
)
from isa.isa import DecodedFlow, ISA
from isa.sleigher import X86Sleigher
from isa.sleigher.sla import ResolvedConstructor, ResolvedOperand
from isa.sleigher.x86_sleigher import RIP_MASK, ambiguous_near_transfer, conditional_debug_move
from isa.sleigher.x86_vsib import decode_vsib

if TYPE_CHECKING:
    from ir import BasicBlock, Function
    # ``gpu`` is imported lazily inside the range methods: it pulls in the
    # SLEIGH parser, which imports this package.
    import gpu


class AmbiguousNearTransfer(ValueError):
    """A known x86-64 instruction boundary admits vendor-dependent control flow."""


class _NotAdjustable(ValueError):
    """Raised when a stack-relative operand cannot be biased in place."""


@dataclass(frozen=True)
class _StackDisplacement:
    """An encoded displacement field that must be shifted."""

    offset: int
    size: int
    value: int


# Values shared with both GPU stack-slot walkers.
class _StackOp(IntEnum):
    KEEP = 0
    ADJUST = 1
    PUSH = 2
    POP = 3
    POP_FRAME = 4
    LEAVE = 5
    SET_FRAME = 6
    RESTORE_STACK = 7
    CLEAR_FRAME = 8
    UNKNOWN = 9


@dataclass(frozen=True, slots=True)
class _StackAccess:
    ranges: list[tuple[str, int, int]] | None
    reads: bool
    writes: bool


@dataclass(frozen=True, slots=True)
class _StackWalk:
    block: "BasicBlock"
    instructions: list[Instruction]
    window_start: int
    window_end: int
    rsp: int
    rbp: int | None


@dataclass(slots=True)
class _PackedStackFunction:
    rows: array
    by_start: dict[int, int]
    positions: dict[int, int]


class _StackFlags(IntEnum):
    READS = 1
    WRITES = 2
    UNTRACKED = 4
    DEFER = 8
    RETURN = 16
    CALL = 32
    HAS_SUCCESSORS = 64
    FAR_RETURN = 128


# Stack rows contain an operation, amount, access base/displacement/width,
# flags, and up to two successor indices (all int32). The site records start
# with their function's row offset and the reordered block's bounds.
_STACK_ROW_WORDS = 8
_STACK_UNKNOWN_RBP = -(1 << 31)
_StackRegion = tuple["BasicBlock", list[Instruction], int, int]
_RIP_MODRM = re.compile(bytes([ord("["), *(5 | reg << 3 for reg in range(8)), ord("]")]))


class X86ISA(ISA):
    """Shared x86 instruction decoding, relinking, and outlining."""

    supports_outlining = True
    pointer_size = 8
    display_name = "x86-64"
    stack_register = "RSP"
    frame_register = "RBP"
    sleigher_type = X86Sleigher
    _ENDBR = "ENDBR64"

    # x86 instructions are at most 15 bytes.
    _MAX_INSTRUCTION_LENGTH = 15

    # A block reached with more distinct stack states than this is too
    # ambiguous to prove anything about.
    _MAX_STACK_STATES = 8

    _NON_OUTLINABLE_TYPES = frozenset(
        {
            InstructionType.CALL,
            InstructionType.CALL_INDIRECT,
            InstructionType.BRANCH,
            InstructionType.RET,
            InstructionType.OUTLINE_RESULT_CALL,
        }
    )

    # The SLEIGH decoder classifies these traps and control transfers as
    # ARITHMETIC because it trusts the printed mnemonic.  They are not
    # straight-line instructions: they trap, halt, or transfer control through
    # a table that is not part of the instruction stream.
    #
    # ENDBR is kept at function entry points: moving it into a shared block
    # would leave indirect branch targets without the mark required by CET.
    _MPX = frozenset({"BNDCL", "BNDCU", "BNDCN", "BNDLDX", "BNDSTX", "BNDMK", "BNDMOV"})
    _NON_OUTLINABLE_MNEMONICS = frozenset(
        {
            "ENDBR32",
            "ENDBR64",
            "GETSEC",
            "HLT",
            "INT",
            "INT1",
            "INT3",
            "INTO",
            "RSM",
            "SKINIT",
            "STGI",
            "CLGI",
            "SYSCALL",
            "SYSENTER",
            "SYSEXIT",
            "SYSRET",
            "UD0",
            "UD1",
            "UD2",
            "UIRET",
            "VMCALL",
            "VMLAUNCH",
            "VMMCALL",
            "VMRESUME",
            "VMRUN",
            "VMXOFF",
            "XABORT",
        }
    )
    # SDM vol. 2 INT, HLT, UD and SYSCALL expose the current or following
    # PC in a trap frame or RCX. Also keep opaque privilege, VM and SMM
    # transitions fixed. XABORT takes its fallback address from XBEGIN.
    _FIXED_TRANSFERS = frozenset({
        "HLT", "INT", "INT1", "INT3", "INTO", "UD0", "UD1", "UD2", "SYSCALL",
        "SYSENTER", "SYSEXIT", "SYSRET", "UIRET", "GETSEC", "RSM", "SKINIT",
        "VMCALL", "VMLAUNCH", "VMMCALL", "VMRESUME", "VMRUN",
        "TDCALL", "SEAMCALL", "SEAMRET",
    })

    _LEGACY_PREFIXES = frozenset(
        {
            0x26,
            0x2E,
            0x36,
            0x3E,
            0x64,
            0x65,
            0x66,
            0x67,
            0xF0,
            0xF2,
            0xF3,
        }
    )

    def __init__(self) -> None:
        self._sleigher = self.sleigher_type()
        self._gpu_tables: gpu.GpuTables | None = None
        self._gpu_device: gpu.Device | None = None
        self._gpu_binary: object | None = None
        self._gpu_revision: tuple[int, str] | None = None
        # The outliner asks about the same function many times.  Functions are
        # not mutated during the planning pass, so the red-zone verdict and
        # block-entry states are stable for the life of the object.
        self._outline_states: dict[
            int, tuple[ReferenceType[Function], dict[int, set[tuple[int, int | None]]] | None]
        ] = {}
        self._stack_access_cache: dict[
            tuple[bytes, tuple[StateSpace, ...], tuple[StateSpace, ...]], _StackAccess
        ] = {}
        self._stack_operation_cache: dict[tuple[bytes, bool], tuple[_StackOp, int]] = {}
        self._near_returns: dict[bytes, bool] = {}

        self._env_image: Binary | None = None
        self._env_revision: int | None = None
        self._env_functions: Sequence[Function] = ()
        self._embedded_env_opcodes: set[int] = set()
        self._has_env_store: bool | None = None
        # An observer from another input remains relevant while the
        # decoder switches between the original image and object sections.
        self.preserve_x87_pointer = False

    def _decode_error(self, data: bytes, address: int) -> ValueError:
        message = f"cannot decode instruction at {address:#x} as {self.display_name}"
        if self.pointer_size == 8 and ambiguous_near_transfer(data, address):
            return AmbiguousNearTransfer(f"{message}. 66H near transfer differs between Intel and AMD")
        return ValueError(f"{message}. Available bytes are {data.hex(' ') or '<none>'}")

    def disassemble(self, binary: "Binary", address: int) -> Instruction:
        self._sync_env_image(binary)
        data = self._read_instruction_bytes(binary, address)
        instruction = self._sleigher.parse(data, address)
        if instruction is None:
            raise self._decode_error(data, address)
        if (not self._has_env_store and self._ENV_STORE_PREFIX.search(instruction.original_data)
                and self._stores_x87_environment(instruction.original_data)):
            self._has_env_store = True
        return instruction

    def decode_flows(self, binary: "Binary", address: int) -> DecodedFlow:
        data = self._read_instruction_bytes(binary, address)
        flow = self._sleigher.parse_flow(data, address)
        if flow is None:
            raise self._decode_error(data, address)
        return flow

    def fallthrough_target(self, instruction: Instruction) -> int | None:
        next_address = self._sleigher.spec.next_address(instruction.address, instruction.length)
        target = next_address if Address.absolute(next_address) in instruction.flows_to else None
        if target is not None and instruction.type is InstructionType.BRANCH:
            if self._mnemonic(instruction) == "JMP":
                return None
        return target

    # ------------------------------------------------------------ range scans

    # Addresses are handed to the device in batches so the scratch buffers stay
    # small on very large images.
    _RANGE_CHUNK = 1 << 20

    def tables(self) -> gpu.GpuTables:
        """Return the flattened decode tables for this specification."""
        import gpu

        if self._gpu_tables is None:
            spec = self._sleigher.spec
            self._gpu_tables = gpu.build_tables(spec, scalar_constructors=spec.scalar_constructors(self._sleigher.context))
        return self._gpu_tables

    def device(self, binary: "Binary") -> gpu.Device | None:
        """Return a compute device holding ``binary``, or ``None``.

        The device caches the image, so it is rebuilt whenever the binary is
        patched.  Anything that cannot be uploaded falls back to the CPU.
        """
        import gpu

        if not hasattr(binary, "mapped_segments") or not gpu.available():
            return None
        revision = (binary.image_revision(), gpu.backend_name())
        if self._gpu_binary is binary and self._gpu_revision == revision:
            return self._gpu_device

        self._gpu_device = None
        self._gpu_binary = None
        try:
            device = gpu.Device.from_nonoverlapping_image(binary, self.tables().blob)
        except (gpu.BackendError, ValueError) as exc:
            gpu.fail_on_fallback(exc)
            return None

        self._gpu_device = device
        self._gpu_binary = binary
        self._gpu_revision = revision
        return device

    def _gpu_chunks(
        self, device: gpu.Device, start: int, end: int
    ) -> Iterator[tuple[int, int, tuple | None]]:
        import gpu

        tables = self.tables()
        context = self._sleigher.context
        position = start
        while position < end:
            count = min(self._RANGE_CHUNK, end - position)
            try:
                avail = device.check_addresses(position, count)
                batch = device.decode_range(
                    position, count, avail, tables.root, context, pointer_size=self.pointer_size,
                )
            except gpu.BackendError as exc:
                gpu.fail_on_fallback(exc)
                batch = None
            yield position, count, batch
            position += count

    @staticmethod
    def _flow_from(
        position: int, index: int, types, lengths, targets, kinds
    ) -> DecodedFlow:
        """Build one flow from the kernel's per-address columns."""
        import gpu

        length = lengths[index * 2] | (lengths[index * 2 + 1] << 8)
        values: list[Address] = []
        for slot in (0, 1):
            kind = kinds[index * 2 + slot]
            if kind == gpu.KIND_NONE:
                continue
            if kind == gpu.KIND_ABSOLUTE:
                # Device results use signed storage for unsigned addresses.
                values.append(Address.absolute(targets[index * 2 + slot] & RIP_MASK))
            elif kind == gpu.KIND_UNK_LOCAL:
                values.append(Address.unknown_local())
            else:
                values.append(Address.unknown_nonlocal())
        return DecodedFlow(
            address=position + index,
            length=length,
            type=gpu.tables.TYPE_FROM_CODE[types[index]],
            flows_to=tuple(values),
        )

    def decode_range(
        self, binary: "Binary", start: int, end: int
    ) -> Iterator[DecodedFlow | None]:
        import gpu

        device = self.device(binary)
        if device is None:
            yield from super().decode_range(binary, start, end)
            return

        for position, count, batch in self._gpu_chunks(device, start, end):
            if batch is None:
                yield from super().decode_range(binary, position, position + count)
                continue
            status, types, lengths, targets, kinds = batch
            for index, state in enumerate(status):
                address = position + index
                if state == gpu.STATUS_DEFER:
                    yield self._defer(binary, address)
                    continue
                if state == gpu.STATUS_UNDECODED:
                    yield None
                    continue
                yield self._flow_from(
                    position, index, types, lengths, targets, kinds
                )

    def _defer(self, binary: "Binary", address: int) -> DecodedFlow | None:
        data = self._read_instruction_bytes(binary, address)
        return self._sleigher.parse_flow(data, address)

    def decode_control_flow_range(
        self, binary: "Binary", start: int, end: int
    ) -> Iterator[DecodedFlow]:
        import gpu

        device = self.device(binary)
        if device is None:
            yield from super().decode_control_flow_range(binary, start, end)
            return

        for position, count, batch in self._gpu_chunks(device, start, end):
            if batch is None:
                # Call the CPU range implementation directly instead of
                # reentering the GPU override via ISA.decode_control_flow_range.
                for flow in super().decode_range(binary, position, position + count):
                    if flow is not None and flow.type not in (InstructionType.ARITHMETIC, InstructionType.NOP):
                        yield flow
                continue
            status, types, lengths, targets, kinds = batch
            flow_index = status.find(gpu.STATUS_FLOW)
            defer_index = status.find(gpu.STATUS_DEFER)
            while flow_index != -1 or defer_index != -1:
                if defer_index == -1 or 0 <= flow_index < defer_index:
                    yield self._flow_from(position, flow_index, types, lengths, targets, kinds)
                    flow_index = status.find(gpu.STATUS_FLOW, flow_index + 1)
                else:
                    flow = self._defer(binary, position + defer_index)
                    if flow is not None and flow.type not in (InstructionType.ARITHMETIC, InstructionType.NOP):
                        yield flow
                    defer_index = status.find(gpu.STATUS_DEFER, defer_index + 1)

    def iter_control_flow_references(
        self, binary: "Binary", start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        for flow in self.decode_control_flow_range(binary, start, end):
            # The implicit continuation of a call can wrap to address zero.
            next_pc = self._sleigher.spec.next_address(flow.address, flow.length)
            for source, target in flow.references(targets):
                if flow.type is InstructionType.BRANCH or target != next_pc:
                    yield source, target

    def iter_pointer_references(
        self,
        binary: "Binary",
        start: int,
        end: int,
        targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        import gpu

        if not targets:
            return
        device = self.device(binary)
        if device is None:
            yield from super().iter_pointer_references(
                binary, start, end, targets
            )
            return

        # The device compares raw words. A single word can name both a low
        # address and a high address loaded by MOV r/m64, imm32.
        entries = frozenset(targets)
        signed_targets = {}
        if self.pointer_size == 8:
            signed_targets = {
                target & 0xFFFFFFFF: target for target in entries
                if 0xFFFFFFFF80000000 <= target < 1 << 64
            }
            if signed_targets:
                entries = entries.union(signed_targets)
        if isinstance(binary, PE):
            entries = entries.union(
                target - binary.image_base for target in targets
                if 0 < target - binary.image_base < binary.image_size
            )
        position = start
        while position < end:
            count = min(self._RANGE_CHUNK, end - position)
            try:
                references = device.scan_pointers(position, count, entries, pointer_size=self.pointer_size)
            except gpu.BackendError as exc:
                gpu.fail_on_fallback(exc)
                yield from super().iter_pointer_references(binary, position, position + count, targets)
            else:
                if signed_targets or isinstance(binary, PE):
                    yield from sorted({
                        (source, target)
                        for source, value in references
                        for target in (
                            value, signed_targets.get(value),
                            binary.rva_pointer(source, value) if isinstance(binary, PE) else None,
                        )
                        if target is not None and target in targets
                    })
                else:
                    yield from sorted(references)
            position += count

    def iter_address_references(
        self, binary: "Binary", start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        if not targets or not isinstance(binary, (ELF, PE)):
            return
        yield from self.iter_rip_references(binary, start, end, targets)

    @staticmethod
    def _executable_ranges(binary: Binary) -> list[tuple[int, int]]:
        """An instruction can straddle adjacent executable mappings."""
        ranges = []
        for region in sorted(binary.file_backed_permissions(), key=lambda r: r.start):
            if not region.flags & 1 or not region.size:
                continue
            if ranges and ranges[-1][1] == region.start:
                ranges[-1] = ranges[-1][0], region.end
            else:
                ranges.append((region.start, region.end))
        return ranges

    def iter_rip_references(
        self, binary: "Binary", start: int, end: int, targets: AbstractSet[int],
        *, include_state_areas: bool = False,
    ) -> Iterator[tuple[int, int]]:
        """Find RIP-relative operands, optionally including candidates for large state transfers."""
        spec = self._sleigher.spec
        for lo, hi in self._executable_ranges(binary):
            base = max(lo, start)
            limit = min(hi, end)
            if base >= limit:
                continue
            data = binary.read(base, min(hi, limit + self._MAX_INSTRUCTION_LENGTH - 1) - base)
            for match in _RIP_MODRM.finditer(data, 1):
                offset = match.end()
                displacement_end = offset + 4
                if displacement_end > len(data):
                    break
                displacement = int.from_bytes(data[offset:displacement_end], "little", signed=True)
                # An immediate can follow the displacement. Check its possible
                # lengths before resolving candidate instruction starts.
                first_target = base + displacement_end + displacement
                # FNSAVE/FRSTOR, FX* and X* can extend beyond the ordinary
                # 64-byte lookbehind. The caller checks the decoded form.
                state = include_state_areas and (
                    data[offset - 2] == 0xdd or data[offset - 3:offset - 1] in (b"\x0f\xae", b"\x0f\xc7")
                )
                if not state and not any(
                    (first_target + length) & RIP_MASK in targets or (first_target + length) & 0xffffffff in targets
                    for length in (0, 1, 2, 4)
                ):
                    continue
                for at in range(max(0, displacement_end - self._MAX_INSTRUCTION_LENGTH), min(offset - 1, limit - base)):
                    raw = data[at:at + self._MAX_INSTRUCTION_LENGTH]
                    resolved = spec.resolve(raw, self._sleigher.context)
                    if resolved is None or resolved.length > len(raw):
                        continue
                    relative = spec.relative_target(resolved, raw, base + at)
                    if relative is not None and relative[1:] == (offset - at, 4) and (state or relative[0] in targets):
                        yield base + at, relative[0]

    def tail_context(self, function: "Function") -> bool:
        return not any(self._blocks_outlining(item) for b in function.basic_blocks for item in b.instructions)

    def is_tail_return(self, item: Instruction) -> bool:
        return item.original_data == b"\xc3" or (item.length == 3 and item.original_data[0] == 0xc2)

    def is_tail_jump(self, item: Instruction) -> bool:
        return item.original_data[0] in (0xeb, 0xe9)

    def _tail_jump(self, raw: bytes) -> Instruction:
        jump = self._sleigher.parse(raw, 0)
        if jump is None:
            raise ValueError("cannot decode tail jump")
        return jump

    def make_tail_branch(self) -> Instruction:
        return self._tail_jump(b"\xe9" + bytes(4))

    def short_tail_branch(self, ending: Sequence[Instruction]) -> Instruction:
        return self._tail_jump(b"\xeb\0")

    def is_outlinable(self, instruction: Instruction) -> bool:
        if self.is_call_outlinable(instruction):
            return True
        if instruction.type is not InstructionType.ARITHMETIC or not self._is_fallthrough(instruction):
            return False
        data = instruction.original_data
        # Near epilogues may restore SP or pop a GPR without a new return slot.
        if self.pointer_size == 8 and data[0] == 0x41:
            return len(data) == 2 and 0x58 <= data[1] <= 0x5f
        if len(data) == 1:
            return data[0] == 0xc9 or 0x58 <= data[0] <= 0x5f and data[0] != 0x5c
        if self.pointer_size == 8:
            if data[0] != 0x48:
                return False
            data = data[1:]
        return (data in (b"\x89\xec", b"\x8b\xe5")
                or data[:2] == b"\x83\xc4" and len(data) == 3
                or data[:2] == b"\x81\xc4" and len(data) == 6)

    def is_call_outlinable(self, instruction: Instruction) -> bool:
        if instruction.type in self._NON_OUTLINABLE_TYPES:
            return False
        if not self._is_fallthrough(instruction):
            return False
        if self._modifies_rsp(instruction):
            return False

        try:
            resolved = self._resolve(instruction)
            mnemonic = self._sleigher.spec.mnemonic(resolved).upper()
            if mnemonic in self._NON_OUTLINABLE_MNEMONICS or mnemonic in self._MPX:
                return False
            if self._vsib_stack_address(mnemonic, instruction.original_data):
                return False
            if self._uses_rsp_as_value(resolved, instruction.original_data):
                return False
            self._stack_displacements(
                resolved, instruction.original_data, self.pointer_size
            )
        except _NotAdjustable:
            return False
        return True

    def add_extra_stack_space(
        self, instruction: Instruction, pointer_size: int
    ) -> Instruction:
        if pointer_size < 0:
            raise ValueError("pointer size must be non-negative")
        if pointer_size == 0:
            return self._copy_instruction(instruction)

        resolved = self._resolve(instruction)
        if self._uses_rsp_as_value(resolved, instruction.original_data):
            raise _NotAdjustable(
                "instruction uses RSP as a value, not only as an address base"
            )

        displacements = self._stack_displacements(
            resolved, instruction.original_data, pointer_size
        )
        if not displacements:
            return self._copy_instruction(instruction)

        data = bytearray(instruction.original_data)
        for displacement in displacements:
            try:
                encoded = displacement.value.to_bytes(
                    displacement.size, "little", signed=True
                )
            except OverflowError as exc:
                raise _NotAdjustable(
                    "stack displacement does not fit in its encoding"
                ) from exc
            data[
                displacement.offset : displacement.offset + displacement.size
            ] = encoded

        adjusted = bytes(data)
        self._verify_adjustment(instruction, adjusted)
        return self._copy_instruction(instruction, original_data=adjusted)

    @staticmethod
    def _original_call(instruction: Instruction) -> bool:
        # A generated OUTLINE_RESULT_CALL has no existing return PC to preserve.
        return instruction.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT)

    def _needs_outline_skip(self, function: Function, resume: int) -> bool:
        # Layout is linear across blocks. Even a call on another path can
        # observe its return address, so leave every later call in place.
        return any(
            item.address >= resume and self._original_call(item)
            for block in reversed(function.basic_blocks) for item in reversed(block.instructions)
        )

    def _encode_outline_skip(self, address: int, resume: int) -> Instruction:
        if not 0 <= address < address + 2 < resume < 1 << (8 * self.pointer_size):
            raise ValueError("no room for an x86 outline jump")
        template = b"\xeb\x00" if resume - (address + 2) <= 127 else b"\xe9\x00\x00\x00\x00"
        jump = self._sleigher.parse(template, address)
        if jump is None:
            raise ValueError("cannot decode the x86 outline jump")
        return self.set_instruction_target(jump, Address.absolute(resume))

    def make_call_instruction(self) -> Instruction:
        """Return a zero-displacement ``call rel32`` placeholder."""
        decoded = self._sleigher.parse(bytes.fromhex("e800000000"), 0)
        if decoded is None:
            raise ValueError("cannot decode the outline call template")
        return replace(
            decoded,
            type=InstructionType.OUTLINE_RESULT_CALL,
            address=0,
            outline_target=None,
            flows_from=[],
            flows_to=[],
        )

    def make_return_instruction(self) -> Instruction:
        """Return a one-byte ``ret``."""
        decoded = self._sleigher.parse(b"\xc3", 0)
        if decoded is None:
            raise ValueError("cannot decode the outline return template")
        return replace(
            decoded,
            address=0,
            outline_target=None,
            flows_from=[],
            flows_to=[],
        )

    def uses_red_zone(self, function: "Function") -> bool:
        """Return whether a function accesses memory below the stack pointer.

        RSP and RBP are tracked as offsets from the RSP at function entry.
        A frame-pointer function that never subtracts from RSP keeps its locals
        in the red zone even though they are addressed through RBP, so checking
        only explicit RSP operands is not enough.
        """
        return self._scan_stack(function, check_slot=False)

    def _scan_stack(self, function: "Function", *, check_slot: bool) -> bool:
        """Find red-zone accesses and, for outlining, changes that can expose the slot."""
        blocks = function.basic_blocks
        if not blocks:
            return False

        by_start = {block.start_location.value: block for block in blocks}
        entry = blocks[0].start_location.value
        pending: deque[tuple[int, int, int | None]] = deque(
            [(entry, 0, None)]
        )
        seen: dict[int, set[tuple[int, int | None]]] = {}
        visited: set[int] = set()

        while pending:
            start, rsp_delta, rbp_delta = pending.popleft()
            block = by_start.get(start)
            if block is None:
                continue
            state = (rsp_delta, rbp_delta)
            states = seen.setdefault(start, set())
            if state in states:
                continue
            if len(states) >= self._MAX_STACK_STATES:
                return True
            states.add(state)
            visited.add(start)

            current_rsp = rsp_delta
            current_rbp = rbp_delta
            for instruction in block.instructions:
                if self._accesses_below_rsp(
                    instruction, current_rsp, current_rbp
                ):
                    return True
                effect = self._stack_effect(
                    instruction, current_rsp, current_rbp
                )
                if effect is None:
                    return True
                if check_slot and effect != (current_rsp, current_rbp):
                    # SUB RSP,8 / POP can read an earlier link without a
                    # negative memory operand. LEAVE pops from RBP before
                    # advancing RSP. A full PUSH writes the bytes it exposes.
                    operation, amount = self._stack_operation(instruction)
                    if operation is _StackOp.ADJUST and amount < 0:
                        return True
                    if (operation in (_StackOp.RESTORE_STACK, _StackOp.LEAVE)
                            and current_rbp is not None and current_rbp < current_rsp):
                        return True
                current_rsp, current_rbp = effect

            last = block.instructions[-1]
            for target in last.flows_to:
                if target.kind is not AddressKind.ABSOLUTE:
                    return True
                if target.value in by_start:
                    pending.append(
                        (target.value, current_rsp, current_rbp)
                    )

        return len(visited) != len(blocks)

    def can_outline_region(
        self,
        function: "Function",
        block: "BasicBlock",
        instructions: list[Instruction],
        window_start: int,
        window_length: int,
    ) -> bool:
        """Prove the outline call's return-address slot is dead on every path."""
        walks = self._stack_walks(function, block, instructions, window_start, window_length)
        return walks is not None and all(self._region_stays_clear(function, walk) for walk in walks)

    # Intel SDM vol. 1 §8.1.8. The x87 control instructions can read,
    # restore or clear the saved FIP without recording their own address.
    # SLEIGH also combines the waiting forms with the FWAIT prefix.
    _X87_CONTROLS = frozenset({
        "FCLEX", "FNCLEX", "FINIT", "FNINIT", "FLDCW", "FLDENV", "FRSTOR",
        "FSAVE", "FNSAVE", "FSTCW", "FNSTCW", "FSTENV", "FNSTENV", "FSTSW",
        "FNSTSW", "FWAIT", "WAIT",
    })

    def _is_x87(self, instruction: Instruction) -> bool:
        opcode = self._opcode_info(instruction.original_data)
        return opcode is not None and (0xD8 <= opcode[-1] <= 0xDF or opcode[-1] == 0x9B)

    # Intel SDM vol. 3A §§10.2.5 and 10.3. Keep fences, serializing
    # instructions and cache operations in program order. The IR has no
    # dependency key for outstanding transactions, translations or timing.
    _SHADOW_WRITES = frozenset({"WRSSD", "WRSSQ", "WRUSSD", "WRUSSQ", "RSTORSSP", "CLRSSBSY"})
    _SHADOW_STACK = frozenset({
        *_SHADOW_WRITES, "RDSSPD", "RDSSPQ", "INCSSPD", "INCSSPQ", "SAVEPREVSSP", "SETSSBSY",
    })
    _TILE_ROWS = frozenset({"TILELOADD", "TILELOADDT1", "TILESTORED"})
    AMX_MNEMONICS = frozenset({
        "LDTILECFG", "STTILECFG", "TILERELEASE", "TILEZERO", *_TILE_ROWS,
        "TDPBF16PS", "TDPFP16PS", "TDPBSSD", "TDPBSUD", "TDPBUSD", "TDPBUUD",
    })
    _ORDERED = frozenset({
        "LFENCE", "MFENCE", "SFENCE", "INVD", "WBINVD", "CPUID", "SERIALIZE",
        "WBNOINVD", "XSUSLDTRK", "XRESLDTRK", "CLUI",
        "INVEPT", "INVLPG", "INVPCID", "INVVPID", "LGDT", "LIDT", "LLDT", "LTR",
        # VMCS contents, the current VMCS pointer and VMX operation are
        # implicit state. Preserve order even for disjoint GPR operands.
        "VMCLEAR", "VMPTRLD", "VMPTRST", "VMREAD", "VMWRITE", "VMXOFF", "VMXON",
        "CLFLUSH", "CLFLUSHOPT", "CLWB", "RDTSC", "RDTSCP", "RDPMC", "XEND",
        # XGETBV with ECX = 1 can observe which state components are
        # still initial. XINUSE is outside our register vocabulary.
        "WRPKRU", "CLTS", "LMSW", "XSETBV", "XGETBV",
        # Vol. 1 §§8.1, 10.2.3. Changes to rounding, exception masks
        # and status must stay ordered even when FIP cannot be observed.
        "LDMXCSR", "STMXCSR", "VLDMXCSR", "VSTMXCSR",
        # Direct stores are weakly ordered. Enclave transitions, shadow
        # stack operations and restartable AMX state need execution order.
        "MOVDIRI", "ENCLS", "ENCLV", "SEAMOPS", "ENQCMD", "ENQCMDS",
        "AESENC128KL", "AESDEC128KL", "AESENC256KL", "AESDEC256KL",
        *_SHADOW_STACK, *AMX_MNEMONICS,
    })

    def _ordering_barrier(self, instruction: Instruction) -> bool:
        data = instruction.original_data
        info = self._opcode_info(data)
        if info is None:
            return False
        _, _, rex_r, _, offset, opcode = info
        if opcode == 0xC7 and instruction.type is InstructionType.BRANCH:
            return True  # XBEGIN starts a transaction even when its fallback moves.
        # IRET, port I/O, LOCK and implicitly locked memory XCHG.
        if (opcode == 0xCF or 0x6C <= opcode <= 0x6F or 0xE4 <= opcode <= 0xE7
                or 0xEC <= opcode <= 0xEF or 0xF0 in data[:offset]):
            return True
        if opcode in (0x86, 0x87):
            return offset + 1 < len(data) and data[offset + 1] < 0xC0
        if opcode == 0x9B or 0xD8 <= opcode <= 0xDF:
            return self._mnemonic(instruction) in self._X87_CONTROLS
        if opcode not in (0x0F, 0xC4, 0xC5):
            return False
        if opcode == 0x0F and offset + 2 < len(data):
            # Vol. 2 MOV CR* note 1 excepts CR8 in both directions.
            if data[offset + 1] in (0x20, 0x22):
                return not (rex_r and data[offset + 2] & 0x38 == 0)
            if data[offset + 1] == 0x23:  # MOV to DRn
                return True
        return self._mnemonic(instruction) in self._ORDERED

    def _changes_fetch(self, data: bytes) -> bool:
        # SDM vol. 3A ch. 5. A paging or fetch-permission change can
        # unmap the instruction following the write at a trampoline PC.
        # WRMSR and WRMSRNS can select IA32_EFER.NXE. VMFUNC can switch the EPT
        # pointer for all subsequent accesses (vol. 3C §26.5.6.3).
        if b"\x0f\x22" not in data and b"\x0f\x30" not in data and b"\x0f\x01" not in data:
            return False
        info = self._opcode_info(data)
        if info is None:
            return False
        _, _, rex_r, _, offset, _ = info
        op = data[offset:]
        if op == b"\x0f\x01\xc6":
            # Only F2 (RDMSRLIST) reads. F3 (WRMSRLIST) can also change mappings.
            return 0xf2 not in data[:offset] or 0xf3 in data[:offset]
        return op in (b"\x0f\x30", b"\x0f\x01\xd4") or (
            len(op) == 3 and op[:2] == b"\x0f\x22" and not rex_r and op[2] & 0x38 in (0, 0x18, 0x20)
        )

    def is_landing_pad(self, instruction: Instruction) -> bool:
        """Recognize a mode-matching CET target even with extra prefixes."""
        # SDM vol. 2A ENDBR32/64. The opcode bytes can also occur inside an immediate.
        return b"\x0f\x1e" in instruction.original_data and self._mnemonic(instruction) == self._ENDBR

    def _fixed_system_instruction(self, instruction: Instruction) -> bool:
        # Relocating a single instruction cannot guarantee that a trampoline
        # jump will leave the protected successor immediately after it.
        # With CR4.DE set, #UD saves the address of the DR4/DR5 access.
        if (self.is_landing_pad(instruction) or self._interrupt_shadow(instruction)
                or self._changes_fetch(instruction.original_data)
                or conditional_debug_move(instruction.original_data)):
            return True
        if instruction.type is InstructionType.BRANCH:
            # ENCLU[EENTER] exposes the following EIP/RIP via ECX/RCX.
            return instruction.original_data.endswith(b"\x0f\x01\xd7") and self._mnemonic(instruction) == "ENCLU"
        if instruction.type is not InstructionType.ARITHMETIC:
            return False
        opcode = self._opcode_info(instruction.original_data)
        return (opcode is not None and opcode[-1] in (0x0F, 0xCC, 0xCD, 0xCE, 0xF1, 0xF4)
                and self._mnemonic(instruction) in self._FIXED_TRANSFERS)

    def _interrupt_shadow(self, instruction: Instruction) -> bool:
        # Intel SDM vol. 3A §§7.8.1, 7.8.3. STI can start with IF clear.
        # MOV and POP to SS protect the next instruction. LSS does not.
        data = instruction.original_data
        if b"\xfb" not in data and b"\x8e" not in data and b"\x17" not in data:
            return False
        opcode = self._opcode_info(data)
        if opcode is None:
            return False
        offset, byte = opcode[-2:]
        if byte == 0xFB:
            return True
        if byte == 0x17:  # POP SS is invalid in 64-bit mode.
            return self.pointer_size == 4
        return byte == 0x8E and offset + 1 < len(data) and (data[offset + 1] & 0x38) == 0x10

    def _blocks_outlining(self, item: Instruction) -> bool:
        # A new CALL or JMP could consume the shadow in a successor block.
        # An inserted transfer without a BND prefix can clear bounds registers.
        data = item.original_data
        return self._interrupt_shadow(item) or self._changes_fetch(data) or (
            (b"\x0f\x1a" in data or b"\x0f\x1b" in data) and self._mnemonic(item) in self._MPX
        )

    def _needs_outline_stack_walk(self, function: "Function") -> bool:
        return self._scan_stack(function, check_slot=True)

    def _stack_walks(
        self,
        function: "Function",
        block: "BasicBlock",
        instructions: list[Instruction],
        window_start: int,
        window_length: int,
    ) -> list[_StackWalk] | None:
        """Check the prefix and window, then return one walk per entry state."""
        key = function.start_address
        cached = self._outline_states.get(key)
        if cached is None or cached[0]() is not function:
            # An alias can hide both the store and the load, even in another
            # block. Check before taking the no-red-zone shortcut.
            aliases = self._stack_alias_blocks(function)
            # None skips the walk. An empty map rejects every site.
            states = None
            # RET restores SSP but leaves the extra return address in
            # memory. An earlier RDSSP can supply an alias, or CLRSSBSY
            # can clear SSP before the site. Nonlinking tail jumps leave
            # the shadow stack untouched.
            if any(
                self._blocks_outlining(item)
                or b"\x0f" in item.original_data and self._mnemonic(item) in self._SHADOW_STACK
                for b in function.basic_blocks for item in b.instructions
            ):
                states = {}
            elif aliases or self._needs_outline_stack_walk(function):
                states = self._block_entry_states(function) or {}
                if states and aliases:
                    self._exclude_alias_paths(function, aliases, states)
            self._outline_states[key] = ref(function), states
        else:
            states = cached[1]
        if states is None:
            return []
        entry_states = states.get(block.start_location.value)
        if not entry_states:
            return None

        walks = []
        for rsp, rbp in entry_states:
            walk = self._outline_site_walk(block, instructions, window_start, window_length, rsp, rbp)
            if walk is None:
                return None
            walks.append(walk)
        return walks

    def outline_region_checker(self) -> Callable[[Sequence[_StackRegion]], list[bool]] | None:
        """Create a batched checker with a CFG cache scoped to one planning pass."""
        import gpu

        if not gpu.available():
            return None
        return partial(self._check_outline_regions, {})

    def _check_outline_regions(
        self,
        packed: dict[int, _PackedStackFunction],
        sites: Sequence[_StackRegion],
    ) -> list[bool]:
        import gpu

        results = [True] * len(sites)
        jobs = []
        for index, (block, instructions, start, length) in enumerate(sites):
            function = block.containing_function
            assert function is not None
            walks = self._stack_walks(function, block, instructions, start, length)
            if walks is None:
                results[index] = False
            else:
                jobs.extend((index, function, walk) for walk in walks)

        # Small groups cost less to walk on the CPU than to upload and launch.
        if len(jobs) < 16:
            for index, function, walk in jobs:
                results[index] = results[index] and self._region_stays_clear(function, walk)
            return results

        rows = array("i")
        orders = array("i")
        requests = array("i")
        offsets: dict[int, int] = {}
        submitted = []
        for index, function, walk in jobs:
            if not results[index]:
                continue
            # The original terminator provides this block's successor list.
            if (
                walk.window_end == len(walk.instructions)
                or walk.instructions[-1] is not walk.block.instructions[-1]
                or not _STACK_UNKNOWN_RBP < walk.rsp < 1 << 31
                or (walk.rbp is not None and not _STACK_UNKNOWN_RBP < walk.rbp < 1 << 31)
            ):
                results[index] = self._region_stays_clear(function, walk)
                continue
            key = id(function)
            if key not in packed:
                packed[key] = self._pack_stack_function(function)
            graph = packed[key]
            if key not in offsets:
                offsets[key] = len(rows) // _STACK_ROW_WORDS
                rows.extend(graph.rows)
            start = graph.by_start[walk.block.start_location.value]
            # Run the reordered block at its original indices so a back edge
            # can recognize the call even if its first instruction moved.
            order = -1
            if walk.instructions is not walk.block.instructions:
                order = len(orders)
                orders.extend(graph.positions[id(item)] for item in walk.instructions)
            requests.extend((
                offsets[key], start, start + len(walk.instructions),
                start + walk.window_start, start + walk.window_end, order, walk.rsp, _STACK_UNKNOWN_RBP if walk.rbp is None else walk.rbp,
            ))
            submitted.append((index, function, walk))

        try:
            verdicts = gpu.outline_stack_slots(rows, orders, requests, pointer_size=self.pointer_size) if submitted else ()
        except gpu.BackendError as exc:
            gpu.fail_on_fallback(exc)
            verdicts = (None,) * len(submitted)
        for (index, function, walk), verdict in zip(submitted, verdicts, strict=True):
            if results[index]:
                results[index] = self._region_stays_clear(function, walk) if verdict is None else verdict
        return results

    def _pack_stack_function(self, function: "Function") -> _PackedStackFunction:
        """Pack stack transfers and block successors using function-local indices."""
        by_start = {}
        positions = {}
        offset = 0
        for block in function.basic_blocks:
            by_start[block.start_location.value] = offset
            offset += len(block.instructions)

        rows = array("i")
        for block in function.basic_blocks:
            for index, instruction in enumerate(block.instructions):
                positions[id(instruction)] = len(rows) // _STACK_ROW_WORDS
                operation, amount = self._stack_operation(instruction)
                access = self._stack_access(instruction)
                flags = (_StackFlags.READS if access.reads else 0) | (_StackFlags.WRITES if access.writes else 0)
                base = displacement = width = 0
                if access.ranges is None:
                    flags |= _StackFlags.UNTRACKED  # Alias or unknown stack operand.
                elif len(access.ranges) > 1:
                    flags |= _StackFlags.DEFER  # Defer uncommon multi-access instructions.
                elif access.ranges:
                    register, displacement, width = access.ranges[0]
                    base = 1 if register == self.stack_register else 2
                if instruction.type is InstructionType.RET:
                    flags |= _StackFlags.RETURN
                    if not self._is_near_return(instruction):
                        flags |= _StackFlags.FAR_RETURN
                elif instruction.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT):
                    flags |= _StackFlags.CALL
                successors = [-1, -1]
                if index == len(block.instructions) - 1 or instruction.type is InstructionType.BRANCH:
                    flags |= _StackFlags.HAS_SUCCESSORS
                    targets = instruction.flows_to
                    if 0 < len(targets) <= 2 and all(
                        target.kind is AddressKind.ABSOLUTE and target.value in by_start for target in targets
                    ):
                        successors[:len(targets)] = [by_start[target.value] for target in targets]
                    elif len(targets) > 2:
                        flags |= _StackFlags.DEFER
                if any(not -(1 << 31) <= value < 1 << 31 for value in (amount, displacement, width)):
                    flags |= _StackFlags.DEFER
                    amount = displacement = width = 0
                rows.extend((operation, amount, base, displacement, width, flags, *successors))
        return _PackedStackFunction(rows, by_start, positions)

    def _block_entry_states(
        self, function: "Function"
    ) -> dict[int, set[tuple[int, int | None]]] | None:
        """Return the possible stack states at each block entry.

        States are relative to the stack pointer at function entry.  ``None``
        means a stack update could not be modeled, a flow is unresolved, or a
        block has too many distinct states to analyze.
        """
        blocks = function.basic_blocks
        if not blocks or not all(block.instructions for block in blocks):
            return None

        by_start = {block.start_location.value: block for block in blocks}
        entry = blocks[0].start_location.value
        pending: deque[tuple[int, int, int | None]] = deque(
            [(entry, 0, None)]
        )
        states: dict[int, set[tuple[int, int | None]]] = {}

        while pending:
            start, rsp_delta, rbp_delta = pending.popleft()
            block = by_start.get(start)
            if block is None:
                return None

            state = (rsp_delta, rbp_delta)
            seen = states.setdefault(start, set())
            if state in seen:
                continue
            if len(seen) >= self._MAX_STACK_STATES:
                return None
            seen.add(state)

            current_rsp = rsp_delta
            current_rbp = rbp_delta
            for instruction in block.instructions:
                effect = self._stack_effect(
                    instruction, current_rsp, current_rbp
                )
                if effect is None:
                    return None
                current_rsp, current_rbp = effect

            last = block.instructions[-1]
            for target in last.flows_to:
                if last.type in (
                    InstructionType.CALL,
                    InstructionType.CALL_INDIRECT,
                    InstructionType.OUTLINE_RESULT_CALL,
                ):
                    # A call continues at its fallthrough, not at its target.
                    if (
                        target.kind is AddressKind.ABSOLUTE
                        and target.value == self._sleigher.spec.next_address(last.address, last.length)
                        and target.value in by_start
                    ):
                        pending.append(
                            (target.value, current_rsp, current_rbp)
                        )
                    continue
                if target.kind is not AddressKind.ABSOLUTE:
                    return None
                if target.value in by_start:
                    pending.append(
                        (target.value, current_rsp, current_rbp)
                    )

        return states

    def _outline_site_walk(
        self,
        block: "BasicBlock",
        instructions: list[Instruction],
        window_start: int,
        window_length: int,
        rsp_delta: int,
        rbp_delta: int | None,
    ) -> _StackWalk | None:
        current_rsp = rsp_delta
        current_rbp = rbp_delta
        for instruction in instructions[:window_start]:
            effect = self._stack_effect(
                instruction, current_rsp, current_rbp
            )
            if effect is None:
                return None
            current_rsp, current_rbp = effect

        site_rsp = current_rsp
        if site_rsp % self.pointer_size:
            # Sites whose stack pointers differ by a partial pointer could
            # have partially overlapping return-address slots.
            return None
        limit = window_start + window_length
        end, current_rbp = self._clear_window_end(instructions, window_start, limit, site_rsp, current_rbp)
        if end != limit:
            return None

        # The call restores RSP.  The window cannot modify RSP, but its RBP
        # changes persist after the shared block returns.
        return _StackWalk(
            block, instructions, window_start, window_start + window_length, site_rsp, current_rbp,
        )

    def _clear_window_end(
        self, instructions: list[Instruction], first: int, limit: int, site_rsp: int, current_rbp: int | None,
    ) -> tuple[int, int | None]:
        """Stop before the first unmodelled effect or access to the pushed slot."""
        region_start = site_rsp - self.pointer_size
        region_end = site_rsp

        current_rsp = site_rsp
        for index in range(first, limit):
            instruction = instructions[index]
            accesses = self._stack_access(instruction).ranges
            if accesses is None:
                return index, current_rbp
            for base, displacement, width in accesses:
                start, end = self._access_range(
                    base,
                    displacement,
                    width,
                    current_rsp,
                    current_rbp,
                )
                if start is None:
                    return index, current_rbp
                if self._overlaps(
                    start, end, region_start, region_end
                ):
                    return index, current_rbp
            effect = self._stack_effect(
                instruction, current_rsp, current_rbp
            )
            if effect is None:
                return index, current_rbp
            current_rsp, current_rbp = effect

        return limit, current_rbp

    def contiguous_outline_limit(self, function: "Function", block: "BasicBlock", start: int, limit: int) -> int:
        """Check all indexed, contiguous prefixes starting at the same call site."""
        items = block.instructions
        walks = self._stack_walks(function, block, items, start, 1)
        if walks is None:
            return start
        for walk in walks:
            # Indexed instructions fall through and never change SP. Moving
            # the window end across a slot-free instruction preserves the
            # continuation's stack state, including changes to BP. The first
            # overlap (even a covering store) cannot enter the shared body.
            if not self._region_stays_clear(function, walk):
                return start
            limit, _ = self._clear_window_end(items, start + 1, limit, walk.rsp, walk.rbp)
        return limit

    def _region_stays_clear(self, function: "Function", walk: _StackWalk) -> bool:
        start_block = walk.block
        start_instructions = walk.instructions
        window_start = walk.window_start
        site_rsp = region_end = walk.rsp
        region_start = site_rsp - self.pointer_size
        by_start = {
            block.start_location.value: block
            for block in function.basic_blocks
        }
        pending: deque[
            tuple[list[Instruction], int, int, int | None, bool]
        ] = deque()
        if walk.window_end == len(start_instructions):
            # A fallthrough can end a block when another edge targets the
            # following instruction. The temporary slot is still live there.
            if not self._enqueue_successors(
                pending, start_instructions[-1], site_rsp, walk.rbp,
                start_block, start_instructions, by_start,
            ):
                return False
        else:
            pending.append((start_instructions, walk.window_end, site_rsp, walk.rbp, True))
        visited: set[tuple[int, int, int, int | None]] = set()

        while pending:
            instructions, index, rsp_delta, rbp_delta, is_start = (
                pending.popleft()
            )
            while index < len(instructions):
                if is_start and index == window_start:
                    # A branch back to the outline call.  It overwrites the
                    # slot only when it pushes at the same stack depth.
                    if rsp_delta == site_rsp:
                        break
                    return False

                key = (id(instructions), index, rsp_delta, rbp_delta)
                if key in visited:
                    break
                visited.add(key)

                instruction = instructions[index]
                access = self._stack_access(instruction)
                if access.ranges is None:
                    return False
                terminated = False
                for base, displacement, width in access.ranges:
                    start, end = self._access_range(
                        base,
                        displacement,
                        width,
                        rsp_delta,
                        rbp_delta,
                    )
                    if start is None:
                        return False
                    if not self._overlaps(
                        start, end, region_start, region_end
                    ):
                        continue
                    if access.reads or not access.writes:
                        return False
                    if start <= region_start and end >= region_end:
                        # The slot is overwritten before any read, so the
                        # outline call's value is dead.
                        terminated = True
                        break
                if terminated:
                    break

                if instruction.type is InstructionType.RET:
                    if self._overlaps(
                        rsp_delta,
                        rsp_delta + self.pointer_size,
                        region_start,
                        region_end,
                    ):
                        return False
                    if not self._is_near_return(instruction):
                        return False
                    break

                if instruction.type in (
                    InstructionType.CALL,
                    InstructionType.CALL_INDIRECT,
                ):
                    if rsp_delta == site_rsp:
                        break
                    return False

                effect = self._stack_effect(
                    instruction, rsp_delta, rbp_delta
                )
                if effect is None:
                    return False
                if effect != (rsp_delta, rbp_delta):
                    operation, _ = self._stack_operation(instruction)
                    if operation is _StackOp.PUSH and rsp_delta == site_rsp:
                        break
                    if (
                        operation in (_StackOp.POP, _StackOp.POP_FRAME)
                        and self._overlaps(
                            rsp_delta,
                            rsp_delta + self.pointer_size,
                            region_start,
                            region_end,
                        )
                    ):
                        return False
                    if operation is _StackOp.LEAVE and (
                        rbp_delta is None
                        or self._overlaps(
                            rbp_delta,
                            rbp_delta + self.pointer_size,
                            region_start,
                            region_end,
                        )
                    ):
                        return False
                rsp_delta, rbp_delta = effect

                if instruction.type is InstructionType.BRANCH:
                    if not self._enqueue_successors(
                        pending,
                        instruction,
                        rsp_delta,
                        rbp_delta,
                        start_block,
                        start_instructions,
                        by_start,
                    ):
                        return False
                    break

                index += 1
                if index == len(instructions):
                    if not self._enqueue_successors(
                        pending,
                        instruction,
                        rsp_delta,
                        rbp_delta,
                        start_block,
                        start_instructions,
                        by_start,
                    ):
                        return False
                    break

        return True

    def _enqueue_successors(
        self,
        pending: deque[
            tuple[list[Instruction], int, int, int | None, bool]
        ],
        instruction: Instruction,
        rsp_delta: int,
        rbp_delta: int | None,
        start_block: "BasicBlock",
        start_instructions: list[Instruction],
        by_start: dict[int, "BasicBlock"],
    ) -> bool:
        if not instruction.flows_to:
            return False
        for target in instruction.flows_to:
            if target.kind is not AddressKind.ABSOLUTE:
                return False
            if target.value == start_block.start_location.value:
                pending.append(
                    (
                        start_instructions,
                        0,
                        rsp_delta,
                        rbp_delta,
                        True,
                    )
                )
                continue
            block = by_start.get(target.value)
            if block is None:
                return False
            pending.append(
                (block.instructions, 0, rsp_delta, rbp_delta, False)
            )
        return True

    def _stack_access(self, instruction: Instruction) -> _StackAccess:
        key = instruction.original_data, tuple(instruction.modifies), tuple(instruction.depends_on)
        access = self._stack_access_cache.get(key)
        if access is None:
            reads = self._reads_memory(instruction)
            writes = self._writes_memory(instruction)
            ranges = None if self._has_stack_alias(instruction) else self._stack_memory_accesses(instruction)
            if reads and writes and ranges and self._stack_operation(instruction)[0] is _StackOp.POP:
                # POP reads the old stack top before its destination write.
                # Both walks check that read separately, unless a covering
                # write ends the walk first. Allow this only for disjoint ranges.
                base, offset, _ = ranges[0]
                if base == self.stack_register and abs(offset) >= self.pointer_size:
                    reads = False
            # Only a definite write can make the return slot dead. A
            # masked store with every lane disabled leaves all bytes intact.
            # Keep the possible access range for both scalar and GPU walks.
            if ranges and writes and self._conditional_store(instruction):
                writes = False
            access = _StackAccess(ranges, reads, writes)
            if len(self._stack_access_cache) >= 8192:
                self._stack_access_cache.clear()
            self._stack_access_cache[key] = access
        return access

    def _conditional_store(self, instruction: Instruction) -> bool:
        # SDM vol. 2A §2.6.4 and VMASKMOV / VPMASKMOV. EVEX.aaa
        # selects an opmask. The older instructions use a vector mask.
        data = instruction.original_data
        opcode = self._opcode_info(data)
        if opcode is None:
            return True
        offset, byte = opcode[-2:]
        if byte == 0x62:
            return len(data) <= offset + 3 or bool(data[offset + 3] & 7)
        # VMfail and a rejected enqueue report status without storing.
        if data[offset:offset + 2] == b"\x0f\x78" or (
            data[offset:offset + 3] == b"\x0f\x38\xf8"
            and self._mnemonic(instruction) in {"ENQCMD", "ENQCMDS"}
        ):
            return True
        return byte == 0xC4 and self._mnemonic(instruction) in {
            "VMASKMOVPS", "VMASKMOVPD", "VPMASKMOVD", "VPMASKMOVQ",
        }

    def _is_near_return(self, instruction: Instruction) -> bool:
        data = instruction.original_data
        if data not in self._near_returns:
            self._near_returns[data] = self._mnemonic(instruction) in ("RET", "RETN")
        return self._near_returns[data]

    def _stack_memory_accesses(
        self, instruction: Instruction
    ) -> list[tuple[str, int, int]] | None:
        """Return the stack-relative memory ranges an instruction touches.

        Each entry is ``(base, displacement, width)``.  ``None`` means a
        stack-relative operand exists but its width or address could not be
        determined.
        """
        if not self._reads_memory(instruction) and not self._writes_memory(
            instruction
        ):
            return []
        try:
            resolved = self._resolve(instruction)
        except _NotAdjustable:
            return None

        data = instruction.original_data
        accesses: list[tuple[str, int, int]] = []
        unknown = False

        def walk(
            operand: ResolvedOperand,
            context: int,
            width: int | None,
        ) -> None:
            nonlocal unknown
            try:
                location = self._sleigher.spec._location_for_operand(
                    operand, data, context
                )
            except _NotAdjustable:
                location = None
            if location is not None:
                state = self._sleigher.spec._state_space(
                    (location.space_index, location.offset, location.size)
                )
                if (
                    state is not None
                    and state.kind is StateSpaceKind.MEMORY
                ):
                    width = location.size

            if operand.resolved is not None and self._is_address_operand(
                operand, operand.resolved
            ):
                try:
                    base = self._base_register(operand, data)
                    if base in (self.stack_register, self.frame_register):
                        displacement = self._address_displacement(operand, data, base)
                except _NotAdjustable:
                    unknown = True
                    return
                if base in (self.stack_register, self.frame_register):
                    if width is None:
                        unknown = True
                        return
                    accesses.append((base, displacement, width))

            if operand.resolved is not None:
                for child in operand.resolved.operands:
                    walk(child, operand.resolved.context, width)

        for operand in resolved.operands:
            walk(operand, resolved.context, None)

        if unknown:
            return None
        return accesses

    @staticmethod
    def _reads_memory(instruction: Instruction) -> bool:
        return any(
            state.kind is StateSpaceKind.MEMORY
            for state in instruction.depends_on
        )

    @staticmethod
    def _writes_memory(instruction: Instruction) -> bool:
        return any(
            state.kind is StateSpaceKind.MEMORY
            for state in instruction.modifies
        )

    def _mnemonic(self, instruction: Instruction) -> str | None:
        try:
            resolved = self._resolve(instruction)
        except _NotAdjustable:
            return None
        return self._sleigher.spec.mnemonic(resolved).upper()

    def _stack_alias_blocks(self, function: "Function") -> list["BasicBlock"]:
        aliases = []
        for index, block in enumerate(function.basic_blocks):
            items = block.instructions
            # A leading PUSH RBP saves the caller's register. Only skip it
            # on first entry, with no back edge into the prologue. A branch
            # to the push after ENDBR64 would start a separate block.
            if self.pointer_size == 8 and index == 0 and items and not items[0].flows_from:
                if items[0].original_data == b"\xf3\x0f\x1e\xfa":
                    items = items[1:]
                if items and items[0].original_data == b"\x55":
                    items = items[1:]
            if any(self._has_stack_alias(item) for item in items):
                aliases.append(block)
        return aliases

    def _exclude_alias_paths(
        self,
        function: "Function",
        aliases: list["BasicBlock"],
        states: dict[int, set[tuple[int, int | None]]],
    ) -> None:
        """Keep only blocks that cannot be reached with an escaped stack address."""
        by_start = {b.start_location.value: b for b in function.basic_blocks}
        # IA-32 retains its whole-function rule. A local or unresolved call
        # could return an alias outside the ordinary branch successor graph.
        start = function.start_address
        end = start + function.length
        if self.pointer_size == 4 or len(states) != len(by_start) or any(
            inst.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT)
            and (
                not inst.flows_to or inst.flows_to[0].kind is not AddressKind.ABSOLUTE
                or start <= inst.flows_to[0].value < end
            )
            for block in function.basic_blocks for inst in block.instructions
        ):
            states.clear()
            return
        pending = [block.start_location.value for block in aliases]
        while pending:
            start = pending.pop()
            if states.pop(start, None) is None:
                continue
            last = by_start[start].instructions[-1]
            pending.extend(t.value for t in last.flows_to if t.kind is AddressKind.ABSOLUTE)

    def _vsib_stack_address(self, mnemonic: str, data: bytes) -> bool | None:
        """Identify stack-based vector addressing, or None for ordinary SIB."""
        if not mnemonic.startswith(self._sleigher.spec._vsib_prefixes):
            return None
        # A signed lane can select any offset, including the new return
        # slot. VSIB index 4 is a vector, even if the ordinary SIB table
        # omitted its index operand. Index 5 never means the frame pointer.
        fields = decode_vsib(data, self.pointer_size == 4)
        return fields is None or self.stack_register in fields.address or self.frame_register in fields.address

    def _has_stack_alias(self, instruction: Instruction) -> bool:
        """Detect an escaped or indexed stack address the slot walk cannot track."""
        tracked = (self.stack_register, self.frame_register)
        registers = {state.name for state in instruction.depends_on if state.name in tracked}
        if not registers:
            return False
        try:
            resolved = self._resolve(instruction)
        except _NotAdjustable:
            return True
        # LEA takes an address, including when the frame pointer is a SIB index.
        mnemonic = self._sleigher.spec.mnemonic(resolved).upper()
        # A tile transfer may address multiple rows with a register
        # stride and a dynamic row width. Even a zero stride leaves
        # the size of a possible overwrite unknown.
        if mnemonic == "LEA" or mnemonic in self._TILE_ROWS:
            return True
        # A shadow stack store cannot prove that an ordinary return
        # slot has been overwritten, even at the same displacement.
        if mnemonic in self._SHADOW_WRITES:
            return True
        vsib = self._vsib_stack_address(mnemonic, instruction.original_data)
        if vsib is not None:
            return vsib
        for operand in self._address_operands(resolved):
            assert operand.resolved is not None
            names = (child.operand.name.lower() for child in operand.resolved.operands)
            if any(name.startswith("index") or name.endswith("_vsib") for name in names):
                # CALL also reads RSP implicitly, even for a non-stack table.
                address = self._sleigher.spec._register_states_for_operand(
                    operand, instruction.original_data, operand.resolved.context,
                )
                if any(state.name in tracked for state in address):
                    return True
        if not self._writes_memory(instruction) and not any(
            state.kind is StateSpaceKind.REGISTER and state.name not in tracked
            for state in instruction.modifies
        ):
            return False
        return any(self._uses_register_as_value(resolved, instruction.original_data, name) for name in registers)

    def _access_range(
        self,
        base: str,
        displacement: int,
        width: int,
        rsp_delta: int,
        rbp_delta: int | None,
    ) -> tuple[int | None, int | None]:
        origin = rsp_delta if base == self.stack_register else rbp_delta
        if origin is None:
            return None, None
        start = origin + displacement
        return start, start + width

    @staticmethod
    def _overlaps(
        start: int,
        end: int,
        region_start: int,
        region_end: int,
    ) -> bool:
        return start < region_end and region_start < end

    def relocate_instruction(
        self, instruction: Instruction, new_base_address: int
    ) -> Instruction:
        relocated = self._sleigher.reassemble(instruction, new_base_address)
        if relocated is None:
            raise ValueError(
                f"cannot relocate instruction {instruction.original_data.hex(' ')} "
                f"from {instruction.address:#x} to {new_base_address:#x} with its existing encoding"
            )
        return relocated

    def set_instruction_target(
        self, instruction: Instruction, new_target_address: Address
    ) -> Instruction:
        if new_target_address.kind is not AddressKind.ABSOLUTE:
            raise ValueError(
                f"instruction target must be an absolute address. Received {new_target_address.kind.name} "
                f"for instruction at {instruction.address:#x}"
            )
        if instruction.type not in (
            InstructionType.BRANCH,
            InstructionType.CALL,
            InstructionType.OUTLINE_RESULT_CALL,
        ):
            raise ValueError(
                f"instruction type {instruction.type.name} at {instruction.address:#x} has no direct target"
            )

        data = bytearray(instruction.original_data)
        resolved = self._sleigher.resolve_instruction(instruction)
        if resolved is None:
            raise ValueError(f"instruction {data.hex(' ')} at {instruction.address:#x} cannot be resolved for retargeting")
        relative = self._sleigher.spec.relative_target(
            resolved, bytes(data), instruction.address
        )
        if relative is None:
            raise ValueError(f"instruction {data.hex(' ')} at {instruction.address:#x} has no relative target field")
        _, offset, size = relative

        displacement = self._sleigher.spec.relative_displacement(
            resolved, bytes(data), new_target_address.value, instruction.address, size,
        )
        try:
            encoded = displacement.to_bytes(size, "little", signed=True)
        except OverflowError as exc:
            raise ValueError(
                f"target {new_target_address.value:#x} does not fit the signed {size * 8}-bit "
                f"displacement from instruction {instruction.address:#x} (requires {displacement:+#x})"
            ) from exc
        data[offset : offset + size] = encoded

        patched = bytes(data)
        decoded = self._sleigher.parse(patched, instruction.address)
        if decoded is None or decoded.length != instruction.length:
            raise ValueError(
                f"patched instruction {patched.hex(' ')} at {instruction.address:#x} does not decode in place "
                f"with the original length of {instruction.length} bytes"
            )
        if (
            not decoded.flows_to
            or decoded.flows_to[0].kind is not AddressKind.ABSOLUTE
            or decoded.flows_to[0].value != new_target_address.value
        ):
            raise ValueError(
                f"patched instruction {patched.hex(' ')} at {instruction.address:#x} "
                f"does not reach the requested target {new_target_address.value:#x}"
            )

        if instruction.type is InstructionType.OUTLINE_RESULT_CALL:
            flows_to = [
                new_target_address,
                Address.absolute(self._sleigher.spec.next_address(instruction.address, instruction.length)),
            ]
        else:
            flows_to = list(decoded.flows_to)

        return replace(
            instruction,
            original_data=patched,
            flows_to=flows_to,
        )

    def can_encode(self, instruction: Instruction, address: int) -> bool:
        return self._sleigher.reassemble(instruction, address) is not None

    def required_length(self, instruction: Instruction, address: int) -> int:
        relocated = self._sleigher.reassemble(instruction, address)
        if relocated is None:
            raise ValueError(
                f"cannot encode instruction {instruction.original_data.hex(' ')} "
                f"from {instruction.address:#x} at {address:#x} with its existing encoding"
            )
        return relocated.length

    def try_interpret_as_pointer(
        self, binary: "Binary", offset: int
    ) -> set[Address]:
        """Read full pointers, zero- and sign-extended words, and possible PE RVAs.

        Each width is read independently so a 32-bit value near the end of a
        mapped range is still recovered when a full pointer-sized read would
        cross into unmapped memory.  Unreadable widths contribute nothing.
        """
        pointers: set[Address] = set()
        if offset < 0:
            return pointers

        try:
            data = binary.read(offset, self.pointer_size)
        except ValueError:
            data = None
        if data is not None and len(data) == self.pointer_size:
            pointers.add(Address.absolute(int.from_bytes(data, "little")))
        else:
            try:
                data = binary.read(offset, 4)
            except ValueError:
                return pointers
            if len(data) != 4:
                return pointers
        word = int.from_bytes(data[:4], "little")
        pointers.add(Address.absolute(word))
        if word & 0x80000000:
            pointers.add(Address.absolute(0xFFFFFFFF00000000 | word))
        if isinstance(binary, PE):
            target = binary.rva_pointer(offset, word)
            if target is not None:
                pointers.add(Address.absolute(target))
        return pointers

    def call_instruction_length(self) -> int:
        """Return the length of a ``call rel32`` used at an outline site."""
        return 5

    def jump_displacement_range(self) -> JumpRange:
        # JMP rel32 measures its signed displacement from the end of the instruction.
        reach = 1 << 31
        return JumpRange(5 - reach, 5 + reach - 1)

    def ret_instruction_length(self) -> int:
        """Return the length of a one-byte ``ret`` used at a target site."""
        return 1

    @classmethod
    def _read_instruction_bytes(
        cls, binary: "Binary", address: int
    ) -> bytes:
        """Read up to one instruction without crossing mapped memory.

        ``Binary.read`` rejects a request that crosses into unmapped virtual
        memory.  Shrink the request until it fits so an instruction at the end
        of a mapped segment can still be decoded.
        """
        last_error: ValueError | None = None
        for length in range(cls._MAX_INSTRUCTION_LENGTH, 0, -1):
            try:
                data = binary.read(address, length)
            except ValueError as exc:
                last_error = exc
                continue
            if len(data) >= length:
                return data
        raise ValueError(
            f"cannot read instruction bytes at {address:#x}"
        ) from last_error

    def _resolve(self, instruction: Instruction) -> ResolvedConstructor:
        resolved = self._sleigher.spec.resolve(
            instruction.original_data, self._sleigher.context
        )
        if resolved is None:
            raise _NotAdjustable("instruction cannot be resolved")
        return resolved

    @staticmethod
    def _copy_instruction(
        instruction: Instruction, *, original_data: bytes | None = None
    ) -> Instruction:
        return replace(
            instruction,
            original_data=(
                instruction.original_data
                if original_data is None
                else original_data
            ),
            modifies=list(instruction.modifies),
            depends_on=list(instruction.depends_on),
            flows_from=list(instruction.flows_from),
            flows_to=list(instruction.flows_to),
        )

    def _is_fallthrough(self, instruction: Instruction) -> bool:
        if not instruction.flows_to:
            # Before code-flow recovery both lists are empty.  Once recovery
            # has run, an instruction with incoming edges but no outgoing edge
            # is not a straight-line instruction.
            return not instruction.flows_from
        if len(instruction.flows_to) != 1:
            return False

        target = instruction.flows_to[0]
        if target.kind is not AddressKind.ABSOLUTE:
            return False

        # flows_from holds predecessor addresses, not the instruction's own
        # address, so the fallthrough is always relative to this instruction.
        return target.value == self._sleigher.spec.next_address(instruction.address, instruction.length)

    def _modifies_rsp(self, instruction: Instruction) -> bool:
        return any(
            state.kind is StateSpaceKind.REGISTER and state.name == self.stack_register
            for state in instruction.modifies
        )

    def _verify_adjustment(
        self, instruction: Instruction, adjusted: bytes
    ) -> None:
        decoded = self._sleigher.parse(adjusted, instruction.address)
        if decoded is None or decoded.length != instruction.length:
            raise _NotAdjustable(
                "adjusted instruction does not decode to the same length"
            )
        if decoded.type is not instruction.type:
            raise _NotAdjustable(
                "adjusted instruction changes its instruction type"
            )

    def _stack_displacements(
        self,
        resolved: ResolvedConstructor,
        data: bytes,
        pointer_size: int,
    ) -> list[_StackDisplacement]:
        vsib = self._vsib_stack_address(self._sleigher.spec.mnemonic(resolved).upper(), data)
        if vsib is False:
            return []
        if vsib and self.pointer_size == 4:
            raise _NotAdjustable("indexed stack address")
        displacements: list[_StackDisplacement] = []
        for operand in self._address_operands(resolved):
            base = self._base_register(operand, data)
            # Only RSP changes when the outliner replaces the source region
            # with a call.  RBP is callee-saved and must keep its displacement.
            if base != self.stack_register:
                continue
            if self._sleigher.spec.mnemonic(resolved).upper() == "BNDMK":
                raise _NotAdjustable("BNDMK uses the stack pointer as its lower bound")

            field = self._modrm_displacement(data, operand.offset)
            if field is None:
                raise _NotAdjustable(
                    "stack-relative operand has no displacement field"
                )
            size, offset = field
            if size == 1 and self._starts_with_evex(data):
                # EVEX disp8 is compressed by the instruction's tuple size.
                # The pinned SLEIGH specification does not expose that size
                # reliably for every form, so reject rather than risk
                # encoding the wrong effective address.
                raise _NotAdjustable(
                    "EVEX compressed displacement is not supported"
                )

            if offset + size > len(data):
                raise _NotAdjustable("displacement extends past instruction")

            current = int.from_bytes(
                data[offset : offset + size], "little", signed=True
            )
            value = current + pointer_size
            if size == 1 and not -0x80 <= value <= 0x7F:
                raise _NotAdjustable(
                    "stack displacement no longer fits in disp8"
                )
            if size == 4 and not -0x80000000 <= value <= 0x7FFFFFFF:
                raise _NotAdjustable(
                    "stack displacement no longer fits in disp32"
                )
            displacements.append(_StackDisplacement(offset, size, value))
        return displacements

    def _accesses_below_rsp(
        self,
        instruction: Instruction,
        rsp_delta: int,
        rbp_delta: int | None,
    ) -> bool:
        """Return whether ``instruction`` reads or writes below RSP."""
        if not any(
            state.kind is StateSpaceKind.MEMORY
            for state in (*instruction.modifies, *instruction.depends_on)
        ):
            # LEA computes an address but does not access memory.  Its
            # displacement is biased by the outliner like any other RSP-based
            # address, but it cannot clobber the red zone itself.
            return False

        try:
            resolved = self._resolve(instruction)
        except _NotAdjustable:
            return True

        if (self._sleigher.spec.mnemonic(resolved) in self._TILE_ROWS
                and self._has_stack_alias(instruction)):
            # The SIB index is a signed stride. Any later row can reach
            # below the stack pointer even with positive displacement.
            return True

        try:
            for operand in self._address_operands(resolved):
                base = self._base_register(
                    operand, instruction.original_data
                )
                if base not in (self.stack_register, self.frame_register):
                    continue
                displacement = self._address_displacement(
                    operand, instruction.original_data, base
                )
                if base == self.stack_register:
                    if rsp_delta + displacement < rsp_delta:
                        return True
                else:
                    if rbp_delta is None:
                        return True
                    if rbp_delta + displacement < rsp_delta:
                        return True
        except _NotAdjustable:
            return True
        return False

    def _address_displacement(
        self, operand: ResolvedOperand, data: bytes, base: str
    ) -> int:
        """Return a displacement usable as a linear offset from SP or BP."""
        # SDM vol. 1 §§3.3.7, 3.7.4.1. In long mode 67H truncates
        # the offset to 32 bits before FS/GS add their full base.
        # Biasing an encoded displacement can still preserve the address,
        # but the slot walk cannot compare it with the call's stack write.
        info = self._opcode_info(data)
        if info is None or any(byte in (0x64, 0x65, 0x67) for byte in data[:info[-2]]):
            raise _NotAdjustable("unknown linear stack address")
        # SDM vol. 2B POP 8F /0. An SP-based destination is addressed
        # after the increment. Express it relative to the incoming SP.
        advance = 0
        if info[-1] == 0x8F and base == self.stack_register:
            advance = self._pop_width(info[0], info[3])
        field = self._modrm_displacement(data, operand.offset)
        if field is None:
            return advance
        size, offset = field
        if size == 1 and self._starts_with_evex(data):
            # SDM vol. 2A §2.6.5. The encoded byte is a multiplier.
            # Neither a load nor a covering store has a proven address
            # until the instruction-specific tuple size is known.
            raise _NotAdjustable("unknown EVEX compressed stack displacement")
        if offset + size > len(data):
            raise _NotAdjustable("displacement extends past instruction")
        return advance + int.from_bytes(data[offset : offset + size], "little", signed=True)

    def _pop_width(self, full_width: bool, has_66: bool) -> int:
        """Return the operand size of POP r/m or POP register. REX.W overrides 66H."""
        if has_66 and (self.pointer_size == 4 or not full_width):
            return 2
        return self.pointer_size

    def _stack_effect(
        self,
        instruction: Instruction,
        rsp_delta: int,
        rbp_delta: int | None,
    ) -> tuple[int, int | None] | None:
        """Apply the instruction's stack transfer to the symbolic offsets."""
        operation, amount = self._stack_operation(instruction)
        if operation is _StackOp.KEEP:
            return rsp_delta, rbp_delta
        if operation in (_StackOp.ADJUST, _StackOp.PUSH, _StackOp.POP):
            return rsp_delta + amount, rbp_delta
        if operation is _StackOp.POP_FRAME:
            return rsp_delta + amount, None
        if operation is _StackOp.SET_FRAME:
            return rsp_delta, rsp_delta
        if operation is _StackOp.CLEAR_FRAME:
            return rsp_delta, None
        if rbp_delta is not None:
            if operation is _StackOp.RESTORE_STACK:
                return rbp_delta, rbp_delta
            if operation is _StackOp.LEAVE:
                return rbp_delta + amount, None
        return None

    def _stack_operation(self, instruction: Instruction) -> tuple[_StackOp, int]:
        if instruction.type in (
            InstructionType.CALL, InstructionType.CALL_INDIRECT,
            InstructionType.OUTLINE_RESULT_CALL, InstructionType.RET,
        ):
            # Calls restore RSP when they return; returns end the block.
            return _StackOp.KEEP, 0
        modifies_rsp = self._modifies_register(instruction, self.stack_register)
        if not modifies_rsp and not self._modifies_register(instruction, self.frame_register):
            return _StackOp.KEEP, 0
        key = instruction.original_data, modifies_rsp
        transfer = self._stack_operation_cache.get(key)
        if transfer is None:
            transfer = self._decode_stack_operation(instruction, modifies_rsp)
            if len(self._stack_operation_cache) >= 4096:
                self._stack_operation_cache.clear()
            self._stack_operation_cache[key] = transfer
        return transfer

    def _decode_stack_operation(self, instruction: Instruction, modifies_rsp: bool) -> tuple[_StackOp, int]:
        try:
            resolved = self._resolve(instruction)
        except _NotAdjustable:
            return _StackOp.UNKNOWN, 0
        mnemonic = self._sleigher.spec.mnemonic(resolved).upper()
        data = instruction.original_data
        info = self._opcode_info(data)
        if info is None:
            return _StackOp.UNKNOWN, 0
        full_width, rex_b, rex_r, has_66, opcode_index, opcode = info

        if mnemonic == "PUSH":
            if has_66:
                return _StackOp.UNKNOWN, 0
            return _StackOp.PUSH, -self.pointer_size
        if mnemonic in ("POP", "POPF", "POPFD", "POPFQ"):
            if opcode == 0x8F:
                if self.pointer_size == 4 or opcode_index + 1 >= len(data):
                    return _StackOp.UNKNOWN, 0
                modrm = data[opcode_index + 1]
                if modrm >= 0xC0:
                    # SDM POP. 8F /0 with mod=11 names the same register
                    # as 58+rd, including REX.B for R8 through R15.
                    opcode = 0x58 + (modrm & 7)
            if has_66 and not (opcode == 0x8F or 0x58 <= opcode <= 0x5F):
                return _StackOp.UNKNOWN, 0
            if self._pop_width(full_width, has_66) != self.pointer_size:
                return _StackOp.UNKNOWN, 0
            if opcode == 0x5C and not rex_b:
                # pop rsp takes its new value from memory.
                return _StackOp.UNKNOWN, 0
            operation = _StackOp.POP_FRAME if opcode == 0x5D and not rex_b else _StackOp.POP
            return operation, self.pointer_size
        if mnemonic == "LEAVE" and not has_66:
            return _StackOp.LEAVE, self.pointer_size
        if mnemonic == "ENTER":
            return _StackOp.UNKNOWN, 0

        if opcode in (0x89, 0x8B) and full_width and not has_66:
            if opcode_index + 1 >= len(data):
                return _StackOp.UNKNOWN, 0
            modrm = data[opcode_index + 1]
            if modrm >> 6 != 3:
                return _StackOp.UNKNOWN, 0
            if opcode == 0x8B:
                destination = (modrm >> 3) & 7
                source = modrm & 7
                if rex_r:
                    destination += 8
                if rex_b:
                    source += 8
            else:
                destination = modrm & 7
                source = (modrm >> 3) & 7
                if rex_b:
                    destination += 8
                if rex_r:
                    source += 8
            if destination == 5 and source == 4:
                # mov rbp, rsp
                return _StackOp.SET_FRAME, 0
            if destination == 4 and source == 5:
                # mov rsp, rbp
                return _StackOp.RESTORE_STACK, 0
            if destination == 4:
                return _StackOp.UNKNOWN, 0
            if destination == 5:
                return _StackOp.CLEAR_FRAME, 0

        if mnemonic in ("SUB", "ADD") and opcode in (0x83, 0x81):
            if not full_width or has_66 or rex_b or rex_r:
                return _StackOp.UNKNOWN, 0
            modrm_index = opcode_index + 1
            if modrm_index >= len(data):
                return _StackOp.UNKNOWN, 0
            modrm = data[modrm_index]
            if modrm >> 6 != 3 or (modrm & 7) != 4:
                return _StackOp.UNKNOWN, 0
            operation = (modrm >> 3) & 7
            if mnemonic == "SUB" and operation != 5:
                return _StackOp.UNKNOWN, 0
            if mnemonic == "ADD" and operation != 0:
                return _StackOp.UNKNOWN, 0
            immediate_index = modrm_index + 1
            immediate_size = 1 if opcode == 0x83 else 4
            if immediate_index + immediate_size > len(data):
                return _StackOp.UNKNOWN, 0
            amount = int.from_bytes(
                data[immediate_index : immediate_index + immediate_size],
                "little",
                signed=True,
            )
            return _StackOp.ADJUST, -amount if mnemonic == "SUB" else amount

        if modifies_rsp:
            return _StackOp.UNKNOWN, 0
        return _StackOp.CLEAR_FRAME, 0

    @staticmethod
    def _modifies_register(
        instruction: Instruction, name: str
    ) -> bool:
        return any(
            state.kind is StateSpaceKind.REGISTER and state.name == name
            for state in instruction.modifies
        )

    def _opcode_info(
        self, data: bytes
    ) -> tuple[bool, bool, bool, bool, int, int] | None:
        """Return REX and opcode facts for an x86 instruction."""
        index = 0
        has_66 = False
        rex = 0
        while index < len(data):
            byte = data[index]
            if byte in self._LEGACY_PREFIXES:
                if byte == 0x66:
                    has_66 = True
                index += 1
                continue
            if self.pointer_size == 8 and 0x40 <= byte <= 0x4F:
                rex = byte
                index += 1
                continue
            break
        if index >= len(data):
            return None
        return (
            self.pointer_size == 4 or bool(rex & 0x08),
            bool(rex & 0x01),
            bool(rex & 0x04),
            has_66,
            index,
            data[index],
        )

    def _address_operands(
        self, resolved: ResolvedConstructor
    ) -> Iterator[ResolvedOperand]:
        for operand in resolved.operands:
            child = operand.resolved
            if child is None:
                continue
            if self._is_address_operand(operand, child):
                yield operand
            yield from self._address_operands(child)

    @staticmethod
    def _is_address_operand(
        operand: ResolvedOperand, resolved: ResolvedConstructor
    ) -> bool:
        name = operand.operand.name.lower()
        if name.startswith(("addr", "vaddr", "bndmk_addr")):
            return True
        return any(
            kind == "text" and value == "["
            for kind, value in resolved.constructor.print_pieces
        )

    def _base_register(
        self, operand: ResolvedOperand, data: bytes
    ) -> str | None:
        if operand.resolved is None:
            return None
        for child in operand.resolved.operands:
            name = child.operand.name.lower()
            if not name.startswith(("base", "rmr")):
                continue
            location = self._sleigher.spec._location_for_operand(
                child, data, operand.resolved.context
            )
            if location is None:
                continue
            state = self._sleigher.spec._state_space(
                (location.space_index, location.offset, location.size)
            )
            if (
                state is not None
                and state.kind is StateSpaceKind.REGISTER
            ):
                return state.name
        return None

    @classmethod
    def _starts_with_evex(cls, data: bytes) -> bool:
        """Return whether the instruction begins with an EVEX prefix.

        EVEX may follow legacy prefixes such as 0x67 or 0x64, so the check
        must skip them before looking for 0x62.
        """
        for offset, byte in enumerate(data):
            if byte in cls._LEGACY_PREFIXES:
                continue
            # SDM vol. 2A §2.6. In 32-bit mode 62h with ModR/M.mod
            # below 11b is BOUND, whose disp8 is measured in bytes.
            return byte == 0x62 and (
                cls.pointer_size == 8 or offset + 1 >= len(data) or data[offset + 1] >= 0xc0
            )
        return False

    @staticmethod
    def _modrm_displacement(
        data: bytes, offset: int
    ) -> tuple[int, int] | None:
        """Return ``(size, offset)`` for the ModRM displacement field."""
        if offset >= len(data):
            raise _NotAdjustable("address operand is outside the instruction")

        modrm = data[offset]
        mod = modrm >> 6
        rm = modrm & 7
        if mod == 3:
            return None

        position = offset + 1
        if rm == 4:
            if position >= len(data):
                raise _NotAdjustable("missing SIB byte")
            sib = data[position]
            position += 1
            base = sib & 7
            if mod == 0 and base == 5:
                return 4, position
        elif rm == 5 and mod == 0:
            return 4, position

        if mod == 0:
            return None
        if mod == 1:
            return 1, position
        return 4, position

    def _uses_rsp_as_value(
        self, resolved: ResolvedConstructor, data: bytes
    ) -> bool:
        return self._uses_register_as_value(resolved, data, self.stack_register)

    def _uses_register_as_value(
        self,
        resolved: ResolvedConstructor,
        data: bytes,
        name: str,
    ) -> bool:
        def walk(
            constructor: ResolvedConstructor, in_address: bool
        ) -> bool:
            for operand in constructor.operands:
                child = operand.resolved
                is_address = (
                    child is not None
                    and self._is_address_operand(operand, child)
                )
                if child is not None:
                    if walk(child, in_address or is_address):
                        return True
                    continue
                if in_address:
                    continue
                location = self._sleigher.spec._location_for_operand(
                    operand, data, constructor.context
                )
                if location is None:
                    continue
                state = self._sleigher.spec._state_space(
                    (location.space_index, location.offset, location.size)
                )
                if (
                    state is not None
                    and state.kind is StateSpaceKind.REGISTER
                    and state.name == name
                ):
                    return True
            return False

        return walk(resolved, False)

    # ------------------------------------------ saved x87 instruction pointer

    # SDM vol. 1 §13.5.1. All four XSAVE variants can save component 0
    # (x87). Resolve their ModR/M bytes separately, even in zero-fill.
    _ENV_STORE_PREFIX = re.compile(rb"[\xd9\xdd][\x30-\x37\x70-\x77\xb0-\xb7]|\x0f[\xae\xc7]")
    _ENV_MNEMONICS = frozenset({
        "FNSTENV", "FSTENV", "FNSAVE", "FSAVE", "FXSAVE", "FXSAVE64",
        "XSAVE", "XSAVE64", "XSAVEOPT", "XSAVEOPT64",
        "XSAVEC", "XSAVEC64", "XSAVES", "XSAVES64",
    })

    def prepare_disassembly(self, binary: Binary, functions: Sequence["Function"]) -> None:
        self._env_image = binary
        self._env_revision = binary.image_revision() if isinstance(binary, Binary) else None
        self._env_functions = functions
        self._embedded_env_opcodes.clear()
        self._has_env_store = None

    def _sync_env_image(self, binary: Binary) -> None:
        # A write can add or remove a save, or invalidate the boundaries
        # used to dismiss a save encoding inside an operand.
        if binary is not self._env_image or (
            self._env_revision is not None and binary.image_revision() != self._env_revision
        ):
            self.prepare_disassembly(binary, ())

    def _stores_x87_environment(self, data: bytes) -> bool:
        spec = self._sleigher.spec
        resolved = spec.resolve(data, self._sleigher.context)
        return (resolved is not None and resolved.length <= len(data)
                and spec.mnemonic(resolved).upper() in self._ENV_MNEMONICS)

    def _possible_env_store(self, data: bytes, offset: int, raw: bytes) -> bool:
        # Scans start at the opcode, after any 67H prefix. IA-32 addr16
        # can omit a SIB or use a shorter displacement at the mapping end.
        if self._stores_x87_environment(raw):
            return True
        if self.pointer_size == 4:
            for start in range(offset - 1, max(-1, offset - self._MAX_INSTRUCTION_LENGTH), -1):
                if data[start] not in self._LEGACY_PREFIXES:
                    break
                if data[start] == 0x67:
                    return self._stores_x87_environment(b"\x67" + raw)
        return False

    def contains_possible_x87_save(self, data: bytes) -> bool:
        """Check for environment saves even at starts inside another instruction."""
        return any(
            self._possible_env_store(data, match.start(), data[match.start():match.start() + self._MAX_INSTRUCTION_LENGTH])
            for match in self._ENV_STORE_PREFIX.finditer(data)
        )

    @staticmethod
    def _env_opcode_addresses(instructions: Sequence[Instruction]) -> Iterator[int]:
        # An apparent store can start in one instruction and end in the next.
        for item in instructions:
            for offset, byte in enumerate(item.original_data):
                if byte in (0xD9, 0xDD, 0x0F):
                    yield item.address + offset

    def apply_decode_context(self, instructions: Sequence[Instruction]) -> None:
        # Standalone lifters can omit prepare_disassembly. Retain boundaries
        # only after decoding the complete extent, never on a speculative read.
        if not self._env_functions and not self._has_env_store:
            if not any(Address.unknown_local() in item.flows_to for item in instructions):
                self._embedded_env_opcodes.update(self._env_opcode_addresses(instructions))

    def _env_entries(self, binary: Binary, start: int, opcode: int) -> set[int]:
        """Find alternate starts from which execution can reach a save by falling through."""
        entries = {opcode}
        first = opcode
        at = opcode - 1
        while at >= start and first - at <= self._MAX_INSTRUCTION_LENGTH:
            raw = self._read_instruction_bytes(binary, at)
            flow = self._sleigher.parse_flow(raw, at)
            if flow is not None:
                following = at + flow.length
                # A prefixed save contains the opcode. Other instructions
                # must reach a known start on the alternate path.
                if ((following > opcode and self._stores_x87_environment(raw))
                        or (following in entries and Address.absolute(following) in flow.flows_to)):
                    entries.add(at)
                    first = at
            at -= 1
        return entries

    def _unlisted_env_store(
        self, *, known_entries: Iterable[int] = (),
        verify: Callable[[AbstractSet[int]], Iterator[Function]] | None = None,
    ) -> bool:
        """Find stores of the x87 instruction pointer outside lifted code."""
        binary = self._env_image
        if not isinstance(binary, Binary):
            return False
        candidates: set[int] = set()
        ranges = self._executable_ranges(binary)
        for start, end in ranges:
            data = binary.read(start, end - start)
            for match in self._ENV_STORE_PREFIX.finditer(data):
                address = start + match.start()
                raw = self._read_instruction_bytes(binary, address)
                if self._possible_env_store(data, match.start(), raw):
                    candidates.add(address)
        if not candidates:
            return False
        # A verified lift rules out embedded opcodes only on the ordinary
        # path. An unresolved local branch can also enter an operand.
        unverified = candidates - self._embedded_env_opcodes
        functions = iter(self._env_functions)
        if verify is not None and unverified:
            functions = chain(functions, verify(frozenset(unverified)))
        for function in functions:
            if function.has_unk_local_reference():
                continue
            for block in function.basic_blocks:
                # Supplied functions and verification lifts can both come
                # from another decoder that saw an actual save.
                if any(
                    self._ENV_STORE_PREFIX.search(item.original_data)
                    and self._stores_x87_environment(item.original_data)
                    for item in block.instructions
                ):
                    return True
                unverified.difference_update(self._env_opcode_addresses(block.instructions))
        if unverified:
            return True
        entries = set()
        for start, end in ranges:
            for address in candidates:
                if start <= address < end:
                    entries.update(self._env_entries(binary, start, address))
        if isinstance(binary, RawBinary) and entries.intersection(binary.entry_points):
            return True
        if isinstance(binary, (ELF, PE)) and entries.intersection(binary.loader_metadata.targets):
            return True
        if entries.intersection(known_entries):
            return True
        for start, end in reference_ranges(binary):
            if any(self.iter_pointer_references(binary, start, end, entries)):
                return True
        for start, end in ranges:
            # A conditional fallthrough within an alternate stream is not
            # evidence of an independent entry into that stream.
            for source, _ in self.iter_control_flow_references(binary, start, end, entries):
                if source not in entries:
                    return True
            addresses = self.iter_rip_references if self.pointer_size == 8 else self.iter_address_references
            if any(addresses(binary, start, end, entries)):
                return True
        return False

    def image_saves_x87_pointer(
        self, binary: Binary, *, known_entries: Iterable[int] = (),
        verify: Callable[[AbstractSet[int]], Iterator[Function]] | None = None,
    ) -> bool:
        """Determine whether the original image itself can save the x87 pointer."""
        self._sync_env_image(binary)
        if not self._has_env_store:
            self._has_env_store = self._unlisted_env_store(known_entries=known_entries, verify=verify)
        return self._has_env_store

    def _local_x87_observer(self) -> bool:
        if self._env_image is not None:
            self._sync_env_image(self._env_image)
        if self._has_env_store is None:
            self._has_env_store = self._unlisted_env_store()
        return self._has_env_store

    def _x87_barrier(self, instruction: Instruction) -> bool:
        return self._is_x87(instruction) and (self.preserve_x87_pointer or self._local_x87_observer())

    def x87_requires_original_pc(self, instruction: Instruction) -> bool:
        """Whether another instruction can observe the PC this operation records."""
        return self._x87_barrier(instruction) and self._mnemonic(instruction) not in self._X87_CONTROLS


class X86_64ISA(X86ISA):
    """x86-64 long mode."""

    name = "x86_64"

    def _calls_next(self, instruction: Instruction) -> bool:
        """Does a decoded CALL target its continuation?"""
        if instruction.type is not InstructionType.CALL:
            return False
        data = instruction.original_data
        info = self._opcode_info(data)
        if info is None or info[-1] != 0xe8:
            return False
        return data[-4:] == bytes(4)

    def _stack_operation(self, instruction: Instruction) -> tuple[_StackOp, int]:
        if self._calls_next(instruction):
            # There is no intervening callee to restore RSP.
            return _StackOp.PUSH, -self.pointer_size
        return super()._stack_operation(instruction)

    def can_reorder_across(self, instruction: Instruction) -> bool:
        if (self._x87_barrier(instruction) or self._fixed_system_instruction(instruction)
                or self._ordering_barrier(instruction) or self._original_call(instruction)):
            return False
        data = instruction.original_data
        if b"\xc6" in data and self._mnemonic(instruction) == "XABORT":
            return False
        return True

    def outline_tail(self, block: "BasicBlock") -> tuple[int, int] | None:
        bounds = super().outline_tail(block)
        if bounds is None:
            return None
        # SLEIGH also classifies RIP-relative memory operands as arithmetic.
        # Equal displacements at different PCs refer to different data.
        first, last = bounds
        for index in range(last, first - 1, -1):
            item = block.instructions[index]
            if self._sleigher.spec.relative_target(self._resolve(item), item.original_data, item.address) is not None:
                return (index + 1, last) if index < last else None
        return bounds

    def is_call_outlinable(self, instruction: Instruction) -> bool:
        return self.can_reorder_across(instruction) and super().is_call_outlinable(instruction)

    def outline_key(self, instruction: Instruction) -> bytes:
        data = instruction.original_data
        relative = self._sleigher.spec.relative_target(self._resolve(instruction), data, instruction.address)
        if relative is None:
            return data
        target, offset, size = relative
        # Keep the key longer than any ordinary x86 instruction (15 bytes).
        absolute = target.to_bytes(16, "little")
        return bytes((offset, size)) + data[:offset] + absolute + data[offset + size:]

    @staticmethod
    def _rip_intervals(first: int, last: int) -> tuple[tuple[int, int], ...]:
        if last - first >= RIP_MASK:
            return ((0, RIP_MASK),)
        first, last = first & RIP_MASK, last & RIP_MASK
        if first <= last:
            return ((first, last),)
        return ((0, last), (first, RIP_MASK))

    def outline_call_target_intervals(self, first: int, last: int) -> tuple[tuple[int, int], ...]:
        reach = self.jump_displacement_range()
        return self._rip_intervals(first + reach.minimum, last + reach.maximum)

    def outline_body_starts(
        self, instructions: Sequence[Instruction], first: int, last: int, bounds: tuple[int, int] | None,
    ) -> Iterator[int]:
        if bounds is not None:
            first, last = max(first, bounds[0]), min(last, bounds[1])
        if first > last:
            return
        starts = ((first, last),)
        offset = 0
        spec = self._sleigher.spec
        for item in instructions:
            offset += item.length
            resolved = self._resolve(item)
            relative = spec.relative_target(resolved, item.original_data, item.address)
            if relative is None or spec._relative_to_eip(resolved):
                continue
            target, _, width = relative
            reach = 1 << (8 * width - 1)
            # Solve target = start + offset + signed displacement for start.
            intervals = self._rip_intervals(target - offset - reach + 1, target - offset + reach)
            starts = tuple((max(lo, lower), min(hi, upper)) for lo, hi in starts for lower, upper in intervals
                           if lo <= upper and lower <= hi)
            if not starts:
                return
        for lo, hi in starts:
            yield lo
            if lo != hi:
                yield hi

    def can_encode(self, instruction: Instruction, address: int) -> bool:
        # Shrinking a preceding block can move x87 even outside the match.
        if address != instruction.address and (
            self.x87_requires_original_pc(instruction) or self._fixed_system_instruction(instruction)
            or self._original_call(instruction)
        ):
            return False
        return super().can_encode(instruction, address)

    def _check_address(self, instruction: Instruction, address: int) -> None:
        if address == instruction.address:
            return
        if self.x87_requires_original_pc(instruction):
            raise ValueError(f"an FPU state save can observe the x87 instruction at {instruction.address:#x}")
        if self._fixed_system_instruction(instruction):
            raise ValueError(f"cannot move {self._mnemonic(instruction)} at {instruction.address:#x}")
        if self._original_call(instruction):
            raise ValueError(f"cannot move CALL at {instruction.address:#x} because the callee can read the return address")

    def required_length(self, instruction: Instruction, address: int) -> int:
        self._check_address(instruction, address)
        return super().required_length(instruction, address)

    def relocate_instruction(self, instruction: Instruction, new_base_address: int) -> Instruction:
        self._check_address(instruction, new_base_address)
        return super().relocate_instruction(instruction, new_base_address)
