"""Little-endian RV32 and RV64 decoding and fixed-width re-encoding."""

from __future__ import annotations

from array import array
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator, Sequence, Set
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from struct import Struct
from typing import TYPE_CHECKING

from isa.isa import DecodedFlow, ISA
from isa.riscv.call_targets import has_local_jump, linked_branch
from isa.riscv.cuda_states import StateBatch, state_spaces, state_tables, transfer_effects
from isa.riscv.encoding import (
    COMPRESSED_JUMP, JUMP, UPPER, RelativeImmediate, may_disable_compressed, relative_immediate,
    relocation_immediate, sign_extend,
)
from isa.riscv.extensions import ExtensionDecoder
from isa.riscv.liveness import (
    ALL, LINKS, T0, CallLinks, LinkRow, analyze_calls, link_transfer, live_block_exits, register_mask,
    solve_link_graph, summarize_link_graph,
)
from isa.riscv.native_references import ImageCache
from isa.riscv.references import global_pointer_values, scan
from isa.riscv.sleigher import RISCVSlaSpec
from isa.sleigher.sla import ResolvedConstructor
from ir import Address, AddressKind, BasicBlock, Function, Instruction, InstructionType, JumpRange

if TYPE_CHECKING:
    import gpu
    from binary.binary import Binary


_WORD = Struct("<I")
_DOUBLEWORD = Struct("<Q")
_GPU_FLOW = Struct("<IIQ")
# Flow tags from riscvFlow in gpu/vulkan/scan.slang. The jump is the only
# transfer with no continuation. A zero tag defers to SLEIGH.
_GPU_JUMP = 4
_GPU_TYPES = (
    None, InstructionType.ARITHMETIC, InstructionType.NOP, InstructionType.PC_RELATIVE,
    InstructionType.BRANCH, InstructionType.BRANCH, InstructionType.CALL, InstructionType.CALL_INDIRECT,
)
_GPU_MIN_BLOCKS_PER_FUNCTION = 4
_GPU_MAX_BLOCKS_PER_FUNCTION = 1024
_GPU_MIN_LINK_BATCH_BLOCKS = 32
_GPU_MAX_LINK_BATCH_BLOCKS = 8192
# RV32I §1.1.8. A debugger distinguishes this EBREAK from a breakpoint
# by inspecting both adjacent 32-bit shifts, even on a compressed target.
_SEMIHOST_ENTRY = bytes.fromhex("1310f001")  # SLLI x0,x0,31
_EBREAK = bytes.fromhex("73001000")
_SEMIHOST_EXIT = bytes.fromhex("13507040")  # SRAI x0,x0,7
_SEMIHOSTING = {_SEMIHOST_ENTRY: 0, _EBREAK: 4, _SEMIHOST_EXIT: 8}
_SPLIT_SUFFIX = _SEMIHOST_ENTRY[2:] + _EBREAK + _SEMIHOST_EXIT
_ORDINARY_COMPRESSED = frozenset({
    "c.add", "c.addi", "c.addi16sp", "c.addi4spn", "c.addiw", "c.addw",
    "c.and", "c.andi", "c.li", "c.lui", "c.mv", "c.or", "c.slli", "c.srai",
    "c.srli", "c.sub", "c.subw", "c.xor", "c.lw", "c.lwsp", "c.ld",
    "c.ldsp", "c.sw", "c.swsp", "c.sd", "c.sdsp", "c.fld", "c.fldsp",
    "c.flw", "c.flwsp", "c.fsd", "c.fsdsp", "c.fsw", "c.fswsp",
})


@dataclass(kw_only=True)
class _SemihostingInstruction(Instruction):
    """A debugger observes these bytes independently of the opcode's own context."""

    intrinsic_context: bool


class _ObservedBranch(Instruction):
    """Retargeting this branch in place must not create a missing entry marker."""


@lru_cache(maxsize=2)
def _load_spec(filename: str) -> RISCVSlaSpec:
    return RISCVSlaSpec(Path(__file__).with_name("ghidra") / filename)


class _RISCVISA(ISA):
    supports_outlining = True
    outline_registers = LINKS
    _RANGE_CHUNK = 1 << 20
    _GPU_STATE_MIN_BYTES = 1 << 14
    _sla_filename: str
    _mxl: int

    def __init__(self, *, march: str | None = None) -> None:
        self.spec = _load_spec(self._sla_filename)
        self.context = self.spec.build_context({"MXL": self._mxl})
        self.xlen = self.pointer_size * 8
        self.extensions = ExtensionDecoder(self.spec, march)
        self.alignment = 2 if "zca" in self.extensions.names else 4
        # The return from a shared body lands on an ordinary instruction.
        # Only these JALR bases avoid requiring a landing pad under Zicfilp.
        if "zicfilp" in self.extensions.names:
            self.outline_registers = (5, 1, 7)
        self._link_mask = sum(1 << reg for reg in self.outline_registers)
        self.address_mask = (1 << self.xlen) - 1
        self._gpu_image: tuple[Binary, int, str, gpu.Device | None] | None = None
        self._decode_image: tuple[Binary, int] | None = None
        self._decode_regions: list[tuple[int, int]] = []
        self._state_batches: list[StateBatch] = []
        self._state_starts: list[int] = []
        self._state_spaces = state_spaces(self.pointer_size)
        self._state_tables: tuple[gpu.GpuTables, int] | None = None
        self._reference_image = ImageCache()
        self._gp_cache: tuple[Binary, int, frozenset[int]] | None = None
        # Cache the base encoding only after checking profile-sensitive state.
        self._base_encoding = lru_cache(maxsize=1)(self._encode_fields)
        self._independent_encoding = lru_cache(maxsize=32768)(self._check_independent_encoding)
        self._call_links: CallLinks | None = None
        self._outline_liveness: dict[
            int, tuple[tuple[list[Instruction], ...], dict[int, int] | None]
        ] = {}

    def _check_address(self, address: int) -> None:
        if not 0 <= address <= self.address_mask or address % self.alignment:
            raise ValueError(
                f"invalid RV{self.xlen} instruction address {address:#x}. "
                f"Expected a {self.alignment}-byte aligned address in [0x0, {self.address_mask:#x}]"
            )

    def _read_instruction(self, binary: Binary, address: int) -> bytes:
        self._check_address(address)
        first = binary.read(address, 2)
        if len(first) != 2:
            raise ValueError(f"truncated instruction at {address:#x}. Expected a 2-byte first parcel, got {len(first)} bytes")
        if first[0] & 3 != 3:
            return first
        if first[0] & 0x1F == 0x1F:
            raise ValueError(f"unsupported instruction length at {address:#x}. First parcel {first.hex(' ')} indicates more than 4 bytes")
        if address + 2 > self.address_mask:
            raise ValueError(f"RISC-V instruction crosses the address limit at {address:#x}")
        return first + binary.read(address + 2, 2)

    def _resolve(self, data: bytes, address: int) -> ResolvedConstructor:
        if len(data) >= 2:
            length = 4 if data[0] & 3 == 3 else 2
            if len(data) == length and data[0] & 0x1F != 0x1F:
                resolved = self.spec.resolve(data, self.context)
                if resolved is None and length == 4 and data[0] & 0x7F == 0x0F:
                    # RV32I Table 3 and Zifencei. The pinned constructors
                    # require zeroed unused fields. Ignore them only for
                    # lookup, preserving the original bytes for relocation.
                    word = int.from_bytes(data, "little")
                    if word & 0x7000 == 0:
                        # Reserved modes use normal FENCE with the same
                        # predecessor/successor sets. TSO requires RW,RW.
                        mask = 0xFFF0007F if word >> 20 == 0x833 else 0x0FF0007F
                        resolved = self.spec.resolve((word & mask).to_bytes(4, "little"), self.context)
                    elif word & 0x7000 == 0x1000:
                        resolved = self.spec.resolve(b"\x0f\x10\x00\x00", self.context)
                if resolved is not None and resolved.length == length:
                    if length == 2:
                        word = int.from_bytes(data, "little")
                        rd = (word >> 7) & 31
                        funct3 = word >> 13
                        if rd == 0 and (
                            word == 0x8002
                            or (word & 3 == 1 and funct3 == 1 and self.xlen == 64)
                            or (word & 3 == 2 and funct3 in ((2, 3) if self.xlen == 64 else (2,)))
                        ):
                            raise ValueError(f"reserved RISC-V instruction at {address:#x}: {data.hex()}")
                    return resolved
        raise ValueError(f"invalid RISC-V instruction at {address:#x}: {data.hex()}")

    def _semihosting_offset(self, data: bytes) -> int | None:
        """Position of a possible instruction relative to the entry marker."""
        # EBREAK - 4 can point into the second parcel of a 32-bit
        # instruction. The entry word then ends in a C.ADDI4SPN.
        if self.alignment == 2:
            if data[2:] == _SEMIHOST_ENTRY[:2]:
                return -2
            if data == _SEMIHOST_ENTRY[2:]:
                return 2
            # A separate entry can start on the C.LW in the exit word.
            if data == _SEMIHOST_EXIT[2:]:
                return 10
        return _SEMIHOSTING.get(data)

    @staticmethod
    def is_semihosting_marker(instruction: Instruction) -> bool:
        """Whether a debugger observes this instruction as part of a service sequence."""
        return isinstance(instruction, _SemihostingInstruction)

    def _matches_parcels(self, binary: Binary, address: int, data: bytes) -> bool:
        # A debugger's reads can cross mappings and the address-space boundary.
        try:
            return all(
                binary.read((address + i) & self.address_mask, 2) == data[i:i + 2]
                for i in range(0, len(data), 2)
            )
        except ValueError:
            return False

    def semihosting_references(self, binary: Binary, start: int, end: int) -> Iterator[tuple[int, int]]:
        """Yield external EBREAKs and the first bytes they inspect inside [start, end)."""
        # Removing or repurposing code can create a marker as well as
        # destroy one. Match the portion outside the candidate range.
        for gap in range(0, 4, self.alignment):
            if self._matches_parcels(binary, end, _SEMIHOST_ENTRY[4 - gap:] + _EBREAK + _SEMIHOST_EXIT):
                yield (end + gap) & self.address_mask, max(start, end + gap - 4)
            if self._matches_parcels(binary, start - 8 - gap, _SEMIHOST_ENTRY + _EBREAK + _SEMIHOST_EXIT[:gap]):
                yield (start - 4 - gap) & self.address_mask, start

    def semihosting_jump_targets(self, binary: Binary, address: int) -> frozenset[int]:
        """JAL x0 destinations that would turn the following breakpoint into a service call."""
        if self.alignment != 2:
            return frozenset()
        # With RVC the debugger can see the upper parcel of a jump as
        # the start of SLLI x0,x0,31. The remaining bytes must match too.
        if not self._matches_parcels(binary, address + 4, _SPLIT_SUFFIX):
            return frozenset()
        # RV32I §1.1.5. Bits 15:12 are the only variable bits left in
        # the J-type immediate once the upper parcel and rd are fixed.
        upper = int.from_bytes(_SEMIHOST_ENTRY[:2], "little") << 16
        return frozenset(address + JUMP.decode(upper | low << 12 | 0x6f) for low in range(16))

    def _semihosting_context(self, binary: Binary, instruction: Instruction) -> bool:
        offset = self._semihosting_offset(instruction.original_data)
        if offset is None:
            return False

        start = instruction.address - offset
        if instruction.original_data == _EBREAK:
            # Reordering can also create a missing entry marker across RVC parcels.
            return self._matches_parcels(binary, instruction.address + 4, _SEMIHOST_EXIT)
        return all(
            self._matches_parcels(binary, start + pos, word)
            for word, pos in _SEMIHOSTING.items() if pos != offset
        )

    def disassemble(self, binary: Binary, address: int) -> Instruction:
        instruction = None
        image = self._decode_image
        if image is not None and image[0] is binary and image[1] == binary.image_revision():
            self._check_address(address)
            if self._decode_regions:
                self._prepare_gpu_states(binary, address)
            index = bisect_right(self._state_starts, address) - 1
            if index >= 0:
                instruction = self._state_batches[index].instruction(address, self.address_mask, self._state_spaces)
        data = instruction.original_data if instruction is not None else self._read_instruction(binary, address)
        effect = self.extensions.decode(data)
        if effect is not None:
            instruction = effect.instruction(data, address, self.address_mask)
        else:
            if instruction is None:
                instruction = self.spec.make_instruction(data, address, self._resolve(data, address), self.context)
            instruction = self.extensions.normalize(instruction)
        if self._semihosting_context(binary, instruction):
            instruction = _SemihostingInstruction(**vars(instruction), intrinsic_context=instruction.context_dependent)
            instruction.context_dependent = True
        elif (self.alignment == 2 and len(data) == 4 and data[0] & 0x7f in (0x63, 0x6f)
              and self._matches_parcels(binary, address + 4, _SPLIT_SUFFIX)):
            instruction = _ObservedBranch(**vars(instruction))
        return instruction

    def prepare_disassembly(self, binary: Binary, functions: Sequence[Function]) -> None:
        self._decode_image = None
        self._decode_regions.clear()
        self._state_batches.clear()
        self._state_starts.clear()
        if sum(function.length for function in functions) < self._GPU_STATE_MIN_BYTES:
            return

        # Coalesce nearby extents to amortize launches. Unmapped spans can
        # still use the per-instruction decoder with its normal diagnostics.
        for function in sorted(functions, key=lambda item: item.start_address):
            start = (function.start_address + 1) & ~1
            end = min(function.start_address + function.length, self.address_mask + 1, (1 << 63) - 8) & ~1
            if start < 0 or end <= start:
                continue
            if self._decode_regions and start <= self._decode_regions[-1][1] + 64:
                previous, previous_end = self._decode_regions[-1]
                self._decode_regions[-1] = previous, max(end, previous_end)
            else:
                self._decode_regions.append((start, end))
        self._decode_image = (binary, binary.image_revision())

    def _prepare_gpu_states(self, binary: Binary, address: int) -> None:
        import gpu

        # Continue CPU uplift while a cold run builds the kernel library.
        if gpu.build_pending():
            return
        regions, self._decode_regions = self._decode_regions, []
        first = address & ~1
        regions = [(max(start, first), end) for start, end in regions if end > first]
        if (sum(end - start for start, end in regions) < self._GPU_STATE_MIN_BYTES
                or not gpu.available()):
            self._decode_image = None
            return
        try:
            if self._state_tables is None:
                self._state_tables = state_tables(self.spec)
                self._gpu_image = None
            tables, recipes = self._state_tables
            device = self.device(binary)
            if device is None:
                self._decode_image = None
                return
            transfers = transfer_effects(self.spec, self.context)
            for start, end in regions:
                for address in range(start, end, self._RANGE_CHUNK):
                    stop = min(end, address + self._RANGE_CHUNK)
                    data = self._read_scan_range(binary, address, stop)
                    if data is None:
                        continue
                    effects = device.riscv_states(address, len(data), tables.root, self.context, recipes, self.xlen)
                    self._state_starts.append(address)
                    self._state_batches.append(StateBatch(address, data, effects, transfers))
        except (gpu.BackendError, ValueError) as exc:
            gpu.fail_on_fallback(exc)
            return

    def decode_flows(self, binary: Binary, address: int) -> DecodedFlow:
        data = self._read_instruction(binary, address)
        return self._flow(data, address)

    def _flow(self, data: bytes, address: int) -> DecodedFlow:
        self._check_address(address)
        effect = self.extensions.decode(data)
        if effect is not None:
            return effect.flow(address, len(data), self.address_mask)
        return self.spec.decode_flow(data, address, self._resolve(data, address))

    def fallthrough_target(self, instruction: Instruction) -> int | None:
        target = (instruction.address + instruction.length) & self.address_mask
        if Address.absolute(target) not in instruction.flows_to:
            return None
        if instruction.type is InstructionType.BRANCH:
            word = int.from_bytes(instruction.original_data, "little")
            immediate = relative_immediate(word, instruction.length, self.xlen)
            if immediate in (JUMP, COMPRESSED_JUMP) or (
                instruction.length == 4 and word & 0x7F == 0x67
            ):
                return None
        return target

    def _gpu_flow(self, address: int, word: int, info: int, target: int) -> DecodedFlow | None:
        length, kind = info & 255, info >> 8
        if not length or address % self.alignment:
            return None
        raw = word.to_bytes(length, "little")
        try:
            if not kind:
                return self._flow(raw, address)
            effect = self.extensions.decode(raw)
            if effect is not None:
                return effect.flow(address, length, self.address_mask)
        except ValueError:
            return None
        following = (address + length) & self.address_mask
        if kind < _GPU_JUMP:
            flows = (Address.absolute(following),)
        else:
            flows = (Address.absolute(target),)
            if kind != _GPU_JUMP and target != following:
                flows += (Address.absolute(following),)
        return DecodedFlow(address, length, _GPU_TYPES[kind], flows)

    def decode_range(
        self, binary: Binary, start: int, end: int,
    ) -> Iterator[DecodedFlow | None]:
        import gpu

        device = self.device(binary) if gpu.backend_name() == "vulkan" and 0 <= start < end < 1 << 63 else None
        while device is not None and start < end:
            stop = min(end, start + self._RANGE_CHUNK)
            aligned = start + (start & 1)
            try:
                rows = device.decode_riscv(aligned, (stop - aligned + 1) // 2, self.pointer_size)
            except gpu.BackendError as exc:
                self._gpu_image = (binary, binary.image_revision(), gpu.backend_name(), None)
                gpu.fail_on_fallback(exc)
                break
            if start != aligned:
                yield None
            for i, (word, info, target) in enumerate(_GPU_FLOW.iter_unpack(rows)):
                address = aligned + 2 * i
                yield self._gpu_flow(address, word, info, target)
                if address + 1 < stop:
                    yield None
            start = stop

        if start >= end:
            return
        data = self._read_scan_range(binary, start, end)
        if data is None or start < 0 or end - 1 > self.address_mask:
            yield from super().decode_range(binary, start, end)
            return

        # Leave the final parcel to the scalar decoder, which can read across
        # the end of the requested interval if the next bytes are mapped.
        bulk_end = max(start, end - 3)
        for address in range(start, bulk_end):
            if address & 1:
                yield None
                continue
            offset = address - start
            first = data[offset]
            if first & 0x1F == 0x1F:
                yield None
                continue
            length = 4 if first & 3 == 3 else 2
            raw = data[offset:offset + length]
            try:
                yield self._flow(raw, address)
            except ValueError:
                yield None

        yield from super().decode_range(binary, bulk_end, end)

    def iter_control_flow_references(
        self, binary: Binary, start: int, end: int, targets: Set[int],
    ) -> Iterator[tuple[int, int]]:
        if not targets or start >= end:
            return
        for start, candidates in self._gpu_batches(binary, start, end, targets, control_flow=True):
            for address, word in candidates:
                length = 4 if word & 3 == 3 else 2
                yield from self._flow_references(word.to_bytes(length, "little"), address, targets)
        if start >= end:
            return
        data = self._read_scan_range(binary, start, end)
        mask = self.address_mask
        if data is None or start < 0 or end - 1 > mask:
            yield from super().iter_control_flow_references(binary, start, end, targets)
            return

        bulk_end = max(start, end - 3)
        for address in range(start + (start & 1), bulk_end, 2):
            offset = address - start
            first = data[offset]
            opcode = first & 0x7f
            if first & 0x1f == 0x1f:
                continue
            length = 4 if first & 3 == 3 else 2
            # Conditional branches also report their fallthrough. The few
            # parcels abutting known targets always get a full flow decode.
            if (address + length) & mask not in targets:
                if length == 4:
                    if opcode not in (0x63, 0x67, 0x6f):
                        continue
                    word, = _WORD.unpack_from(data, offset)
                else:
                    if first & 3 != 1 or data[offset + 1] >> 5 not in (1, 5, 6, 7):
                        continue
                    word = first | data[offset + 1] << 8

                # SLEIGH gives other transfers only unknown or fallthrough
                # targets. Validate all surviving encodings with that decoder.
                immediate = relative_immediate(word, length, self.xlen)
                if immediate is not None:
                    destination = (address + immediate.decode(word)) & mask
                elif length == 4 and opcode == 0x67 and (word >> 15) & 31 == 0:
                    destination = sign_extend(word >> 20, 12) & mask & ~1
                else:
                    continue
                if destination not in targets:
                    continue

            yield from self._flow_references(data[offset:offset + length], address, targets)

        yield from super().iter_control_flow_references(binary, bulk_end, end, targets)

    def _flow_references(
        self, raw: bytes, address: int, targets: Set[int],
    ) -> Iterator[tuple[int, int]]:
        try:
            flow = self._flow(raw, address)
        except ValueError:
            return
        if flow.type not in (InstructionType.ARITHMETIC, InstructionType.NOP):
            yield from flow.references(targets)

    def device(self, binary: Binary) -> gpu.Device | None:
        """Return the current device image when its mappings can be scanned there."""
        import gpu

        if not hasattr(binary, "mapped_segments") or not gpu.available():
            return None
        revision = binary.image_revision()
        cached = self._gpu_image
        if cached is not None and cached[0] is binary and cached[1] == revision and cached[2] == gpu.backend_name():
            return cached[3]

        self._gpu_image = None
        device = None
        try:
            tables = self._state_tables[0].blob if self._state_tables is not None else None
            device = gpu.Device.from_nonoverlapping_image(binary, tables)
        except gpu.BackendError as exc:
            gpu.fail_on_fallback(exc)
        self._gpu_image = (binary, revision, gpu.backend_name(), device)
        return device

    def _gpu_batches(
        self, binary: Binary, start: int, end: int, targets: Set[int], *, control_flow: bool,
    ) -> Iterator[tuple[int, list[tuple[int, int]]]]:
        """Yield each completed batch's end and hits so the CPU can resume on failure."""
        import gpu

        # Device addresses are signed and pointer reads can look seven bytes ahead.
        if not 0 <= start < end <= (1 << 63) - 7:
            if start < end:
                gpu.fail_on_fallback(f"the scan range [{start:#x}, {end:#x}) exceeds device address limits")
            return
        device = self.device(binary)
        if device is None:
            return

        entries = frozenset(targets)
        for position in range(start, end, self._RANGE_CHUNK):
            count = min(self._RANGE_CHUNK, end - position)
            try:
                if control_flow:
                    hits = device.scan_riscv_flow_candidates(position, count, entries, self.pointer_size)
                else:
                    hits = device.scan_pointers(position, count, entries, pointer_size=self.pointer_size)
            except gpu.BackendError as exc:
                self._gpu_image = (binary, binary.image_revision(), gpu.backend_name(), None)
                gpu.fail_on_fallback(exc)
                return
            yield position + count, sorted(hits)

    @staticmethod
    def _read_scan_range(binary: Binary, start: int, end: int) -> bytes | None:
        try:
            data = binary.read(start, end - start)
        except ValueError:
            return None
        return data if len(data) == end - start else None

    def _ordinary_instruction(self, instruction: Instruction) -> bool:
        """Recognize scalar forms whose GPR destinations are definite writes."""
        if instruction.type is not InstructionType.ARITHMETIC or instruction.context_dependent:
            return False
        if instruction.length == 2:
            effect = self.extensions.decode(instruction.original_data)
            if effect is not None:
                return effect.name != "c.mop.N"
            resolved = self._resolve(instruction.original_data, instruction.address)
            return self.spec.mnemonic(resolved).lower() in _ORDINARY_COMPRESSED
        opcode = instruction.original_data[0] & 0x7F
        if opcode in (0x07, 0x27):
            return (instruction.original_data[1] >> 4) & 7 in (2, 3)
        return opcode in (0x03, 0x13, 0x1B, 0x23, 0x33, 0x37, 0x3B)

    def _definitely_writes_link(self, instruction: Instruction) -> bool:
        return bool(instruction.modifies) and (
            instruction.type is InstructionType.PC_RELATIVE
            or self._ordinary_instruction(instruction)
        )

    def is_outlinable(self, instruction: Instruction) -> bool:
        flows = instruction.flows_to
        return (
            not instruction.context_dependent
            and self._ordinary_instruction(instruction)
            and len(flows) == 1
            and flows[0].kind is AddressKind.ABSOLUTE
            and flows[0].value == instruction.address + instruction.length
        )

    def can_reorder_across(self, instruction: Instruction) -> bool:
        return not instruction.context_dependent and (
            instruction.type is InstructionType.NOP or self._ordinary_instruction(instruction)
        )

    def _fixed_context(self, lists: tuple[list[Instruction], ...]) -> bool:
        # A nonstandard link can return to a separate local region. The
        # raw branch graph has no edge preserving that continuation.
        if any(items and linked_branch(items[-1]) for items in lists[:-1]) or has_local_jump(lists, self.xlen):
            return True
        # Added transfers can disturb shadow stacks, landing pads, hint
        # adjacency and constrained LR/SC forward progress.
        cfi = self.extensions.names & {"zicfilp", "zicfiss"}
        if cfi or "zihintntl" in self.extensions.names:
            for item in (i for items in lists for i in items if i.context_dependent):
                if cfi:
                    return True
                effect = self.extensions.decode(item.original_data)
                if effect is not None and effect.non_temporal_hint:
                    return True
        return any(
            isinstance(item, (_SemihostingInstruction, _ObservedBranch))
            or item.length == 4 and item.original_data[0] & 0x7F == 0x2F
            and item.original_data[3] >> 3 in (2, 3)
            # A successful change to IALIGN would invalidate halfword
            # aligned entries, bridge jumps and returns in the new layout.
            or self.alignment == 2 and item.length == 4 and item.original_data[0] & 0x7F == 0x73
            and item.address % 4 == 0 and may_disable_compressed(int.from_bytes(item.original_data, "little"))
            for items in lists for item in items
        )

    @staticmethod
    def _live_exit_masks(function: Function, verdicts: Sequence[int]) -> dict[int, int]:
        return {b.start_location.value: live for b, live in zip(function.basic_blocks, verdicts, strict=True)}

    @contextmanager
    def outline_context(
        self, functions: Sequence[Function], *, callers: Iterable[Function] | None = None,
    ) -> Iterator[None]:
        previous = self._call_links
        self._call_links = analyze_calls(functions, self._definitely_writes_link, callers, self.xlen)
        self._outline_liveness.clear()
        try:
            yield
        finally:
            self._call_links = previous
            self._outline_liveness.clear()

    def prepare_outline_liveness(self, functions: Iterable[Function]) -> None:
        """Cache liveness for a bounded batch of CFGs in match priority order."""
        import gpu

        if not gpu.available():
            return
        candidates = {}
        block_count = 0
        for function in functions:
            key = id(function)
            if key in candidates or key in self._outline_liveness:
                continue
            count = len(function.basic_blocks)
            if not _GPU_MIN_BLOCKS_PER_FUNCTION <= count <= _GPU_MAX_BLOCKS_PER_FUNCTION:
                continue
            if block_count + count > _GPU_MAX_LINK_BATCH_BLOCKS:
                break
            candidates[key] = function
            block_count += count
        if block_count < _GPU_MIN_LINK_BATCH_BLOCKS:
            return

        graphs: list[tuple[Function, tuple[list[Instruction], ...], list[LinkRow]]] = []
        rows = array("i")
        offsets = array("i", [0])
        for function in candidates.values():
            lists = tuple(block.instructions for block in function.basic_blocks)
            if self._fixed_context(lists):
                self._outline_liveness[id(function)] = lists, None
                continue
            graph = summarize_link_graph(function, self._definitely_writes_link, self._call_links)
            if graph is None:
                continue
            # Keep the existing single-register device format for t0.
            for reads, passes, open_exit, left, right in graph:
                transfer = 1 if reads & T0 else 0 if passes & T0 else 2
                rows.extend((transfer, int(open_exit), left, right))
            offsets.append(offsets[-1] + len(graph))
            graphs.append((function, lists, graph))
        if not graphs:
            return
        try:
            result = gpu.riscv_link_liveness(rows, offsets)
        except gpu.BackendError as exc:
            gpu.fail_on_fallback(exc)
            result = b""
        for index, (function, lists, graph) in enumerate(graphs):
            device = result[offsets[index]:offsets[index + 1]]
            if not device or 2 in device:
                verdicts = solve_link_graph(graph)
            else:
                verdicts = solve_link_graph(graph, ALL ^ T0)
                for i, live in enumerate(device):
                    if live:
                        verdicts[i] |= T0
            self._outline_liveness[id(function)] = lists, self._live_exit_masks(function, verdicts)

    def can_outline_region(
        self, function: Function, block: BasicBlock, instructions: list[Instruction],
        window_start: int, window_length: int,
    ) -> bool:
        return bool(self.outline_link_mask(function, block, instructions, window_start, window_length))

    def outline_link_mask(
        self, function: Function, block: BasicBlock, instructions: list[Instruction],
        window_start: int, window_length: int,
    ) -> int:
        """Return one bit per usable JAL destination at this site."""
        window_end = window_start + window_length
        if any(not self.is_outlinable(item) for item in instructions[window_start:window_end]):
            return 0
        self._invalidate_changed_exits(function)
        return self._indexed_link_mask(function, block, instructions, window_start, window_length)

    def _invalidate_changed_exits(self, function: Function) -> None:
        cached = self._outline_liveness.get(id(function))
        if cached is not None and (
            len(cached[0]) != len(function.basic_blocks)
            or any(old is not new.instructions for old, new in zip(cached[0], function.basic_blocks))
        ):
            del self._outline_liveness[id(function)]

    def indexed_outline_checker(self) -> Callable[[Function, BasicBlock, list[Instruction], int, int], int]:
        """Start a planning pass over unchanged CFGs and indexed instructions."""
        self._outline_liveness.clear()
        return self._indexed_link_mask

    def _indexed_link_mask(
        self, function: Function, block: BasicBlock, instructions: list[Instruction],
        window_start: int, window_length: int,
    ) -> int:
        exits = self._outline_exits(function)
        if exits is None:
            return 0

        # The shared body must neither consume the old value nor destroy
        # the new link. The reordered suffix must kill it before observation.
        end = window_start + window_length
        live = exits[block.start_location.value]
        for index in range(len(instructions) - 1, end - 1, -1):
            reads, passes = link_transfer(instructions[index], self._definitely_writes_link, self._call_links)
            live = reads | (passes & live)
        for item in instructions[window_start:end]:
            live |= register_mask(item.depends_on) | register_mask(item.modifies)
        return self._link_mask & ~live

    def _outline_exits(self, function: Function) -> dict[int, int] | None:
        key = id(function)
        if key not in self._outline_liveness:
            lists = tuple(block.instructions for block in function.basic_blocks)
            if self._fixed_context(lists):
                exits = None
            else:
                graph = summarize_link_graph(function, self._definitely_writes_link, self._call_links)
                exits = (
                    live_block_exits(function, self._definitely_writes_link, self._call_links)
                    if graph is None else self._live_exit_masks(function, solve_link_graph(graph))
                )
            self._outline_liveness[key] = lists, exits
        else:
            exits = self._outline_liveness[key][1]
        return exits

    def contiguous_outline_links(self, function: Function, block: BasicBlock) -> Callable[[int, int], list[int]]:
        """Index the suffix once, then accumulate touched registers for each prefix."""
        self._invalidate_changed_exits(function)
        exits = self._outline_exits(function)
        if exits is None:
            return lambda start, count: [0] * count
        items = block.instructions
        live = exits[block.start_location.value]
        available = [0] * len(items)
        touched = [0] * len(items)
        for index in reversed(range(len(items))):
            item = items[index]
            available[index] = self._link_mask & ~live
            touched[index] = register_mask(item.depends_on) | register_mask(item.modifies)
            reads, passes = link_transfer(item, self._definitely_writes_link, self._call_links)
            live = reads | (passes & live)

        def prefixes(start: int, count: int) -> list[int]:
            masks = []
            used = 0
            for index in range(start, start + count):
                used |= touched[index]
                masks.append(available[index] & ~used)
            return masks

        return prefixes

    def add_extra_stack_space(self, instruction: Instruction, pointer_size: int) -> Instruction:
        # JAL writes its link without pushing a return address.
        return instruction

    def make_call_instruction(self, link: int = 5) -> Instruction:
        if link not in self.outline_registers:
            raise ValueError("invalid RISC-V outline link register")
        data = (0x6F | link << 7).to_bytes(4, "little")
        return Instruction(data, InstructionType.OUTLINE_RESULT_CALL, 4, modifies=[self._state_spaces[link]])

    def _needs_outline_skip(self, function: Function, resume: int) -> bool:
        # A callee can observe the exact link PC even if it ignores incoming t0.
        if self._call_links is not None:
            return self._call_links.last_call.get(function.start_address, -1) >= resume
        return any(
            item.address >= resume and item.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT)
            for block in reversed(function.basic_blocks) for item in reversed(block.instructions)
        )

    def tail_context(self, function: Function) -> bool:
        return not self._fixed_context(tuple(b.instructions for b in function.basic_blocks))

    def is_tail_return(self, item: Instruction) -> bool:
        return item.original_data in (b"\x67\x80\0\0", b"\x82\x80")

    def is_tail_jump(self, item: Instruction) -> bool:
        word = int.from_bytes(item.original_data, "little")
        return word & 0xe003 == 0xa001 if item.length == 2 else word & 0xfff == 0x6f

    def short_tail_branch(self, ending: Sequence[Instruction]) -> Instruction | None:
        # Require evidence of compressed instructions at every matched site.
        if any(i.length == 2 for i in ending):
            return Instruction(b"\x01\xa0", InstructionType.BRANCH, 2)
        return None

    def make_tail_branch(self) -> Instruction:
        return Instruction(b"\x6f\0\0\0", InstructionType.BRANCH, 4)

    def _encode_outline_skip(self, address: int, resume: int) -> Instruction:
        if resume <= address + 4:
            raise ValueError("no space for a RISC-V jump before the original call")
        jump = Instruction(b"\x6f\0\0\0", InstructionType.BRANCH, 4, address)
        return self.set_instruction_target(jump, Address.absolute(resume))

    def make_return_instruction(self, link: int = 5) -> Instruction:
        if link not in self.outline_registers:
            raise ValueError("invalid RISC-V outline link register")
        data = (0x67 | link << 15).to_bytes(4, "little")
        return Instruction(data, InstructionType.RET, 4, depends_on=[self._state_spaces[link]])

    def make_return_for_call(self, call: Instruction) -> Instruction:
        link = (int.from_bytes(call.original_data, "little") >> 7) & 31
        return self.make_return_instruction(link)

    def call_instruction_length(self) -> int:
        return 4

    def ret_instruction_length(self) -> int:
        return 4

    def jump_displacement_range(self) -> JumpRange:
        reach = 1 << (JUMP.width - 1)
        return JumpRange(-reach, reach - JUMP.alignment)

    def outline_call_target_bounds(self, first: int, last: int) -> tuple[int, int] | None:
        reach = 1 << (JUMP.width - 1)
        if first < reach or last + reach > self.address_mask:
            # A signed displacement can wrap around the architectural address space.
            return None
        return last - reach, first + reach - JUMP.alignment

    def outline_call_target_intervals(self, first: int, last: int) -> tuple[tuple[int, int], ...]:
        displacement = self.jump_displacement_range()
        lower = first + displacement.minimum
        upper = last + displacement.maximum
        mask = self.address_mask
        if not 0 <= first <= last <= mask or upper - lower >= mask:
            return ((0, mask),)
        lower &= mask
        upper &= mask
        if lower <= upper:
            return ((lower, upper),)
        return ((0, upper), (lower, mask))

    def _check_independent_encoding(
        self, data: bytes, length: int, instruction_type: InstructionType,
    ) -> bool:
        """Validate a straight-line encoding once for all its addresses."""
        try:
            resolved = self._resolve(data, 0)
        except ValueError:
            return False
        if resolved.length != length or resolved.constructor.template is None:
            return False
        if relative_immediate(int.from_bytes(data, "little"), length, self.xlen) is not None:
            return False
        flow = self.spec.decode_flow(data, 0, resolved)
        return flow.type is instruction_type and flow.flows_to == (Address.absolute(length),)

    def _patch_relative(
        self, immediate: RelativeImmediate, word: int, origin: int, address: int, target: int,
    ) -> int:
        displacement = sign_extend((target - address) & self.address_mask, self.xlen)
        try:
            return immediate.encode(word, displacement)
        except ValueError as exc:
            raise ValueError(f"instruction at {origin:#x} cannot reach {target:#x} from {address:#x}. {exc}") from exc

    def _checked_encoding(
        self, instruction: Instruction, address: int, target: int | None,
    ) -> tuple[bytes, DecodedFlow]:
        data, length, instruction_type = instruction.original_data, instruction.length, instruction.type
        origin, context_dependent = instruction.address, instruction.context_dependent
        self._check_address(address)
        if address + length - 1 > self.address_mask:
            raise ValueError(f"RISC-V instruction crosses the address limit at {address:#x}")
        # A wake-up interrupt records WFI's following PC in mepc. Check
        # before the cached straight-line path, which sees only fallthrough.
        if data == b"\x73\x00\x50\x10" and address != origin:
            raise ValueError(f"cannot relocate WFI at {origin:#x}")
        # Privileged ISA, misa. An IALIGN increase is suppressed if the
        # next PC (four bytes later) would violate the new alignment.
        if (origin ^ address) & 2 and may_disable_compressed(int.from_bytes(data, "little")):
            raise ValueError(f"moving misa write from {origin:#x} to {address:#x} changes IALIGN suppression")
        effect = self.extensions.decode(data)
        if isinstance(instruction, _SemihostingInstruction):
            if address != origin or self._semihosting_offset(data) is None:
                raise ValueError(f"cannot split a RISC-V semihosting sequence at {origin:#x}")
            context_dependent = instruction.intrinsic_context
        if context_dependent != (effect is not None and effect.context_dependent):
            # Zcmp/Zclsd overlap compressed FP transfers. Zicfiss redefines
            # several MOPs. A move must not silently switch interpretations.
            raise ValueError(f"cannot reinterpret a RISC-V instruction at {origin:#x}")
        # XLEN and FLEN govern explicit and implicit register views.
        # Even the same two bytes can denote C.FLW on RV32 or C.LD on RV64.
        for state in (*instruction.depends_on, *instruction.modifies):
            if state != self.extensions.states.get(state.name):
                raise ValueError(f"cannot reinterpret {state.name} at {origin:#x}")
        if effect is not None:
            if target is not None or len(data) != length or effect.kind is not instruction_type:
                raise ValueError(f"invalid re-encoding of {effect.name} at {origin:#x}")
            # F, D and Zfh share encodings with their integer-register
            # counterparts. Both the input and output register files matter.
            if effect.name.startswith("f") and (
                set(instruction.depends_on) != set(effect.reads) or set(instruction.modifies) != set(effect.writes)
            ):
                raise ValueError(f"cannot reinterpret {effect.name} operands at {origin:#x}")
            if effect.fixed and address != origin:
                raise ValueError(f"cannot relocate context-dependent {effect.name} at {origin:#x}")
            return data, effect.flow(address, length, self.address_mask)
        return self._base_encoding(data, length, instruction_type, origin, address, target)

    def _encode_fields(
        self, data: bytes, length: int, instruction_type: InstructionType,
        origin: int, address: int, target: int | None,
    ) -> tuple[bytes, DecodedFlow]:
        if (target is None and instruction_type in (InstructionType.ARITHMETIC, InstructionType.NOP)
                and self._independent_encoding(data, length, instruction_type)):
            fallthrough = Address.absolute((address + length) & self.address_mask)
            return data, DecodedFlow(address, length, instruction_type, (fallthrough,))
        # A nonstandard JAL destination is a branch in an input binary.
        # Only synthesized calls carry proof of a matching return.
        if instruction_type is InstructionType.OUTLINE_RESULT_CALL:
            word = int.from_bytes(data, "little")
            if length != 4 or len(data) != 4 or word & 0x7F != 0x6F or ((word >> 7) & 31) not in self.outline_registers:
                raise ValueError("invalid RISC-V outline call")
            if target is None:
                target = (origin + JUMP.decode(word)) & self.address_mask
            word = self._patch_relative(JUMP, word, origin, address, target)
            flows = (Address.absolute(target), Address.absolute((address + length) & self.address_mask))
            return word.to_bytes(length, "little"), DecodedFlow(address, length, InstructionType.CALL, flows)
        if instruction_type is InstructionType.RET and length == len(data) == 4:
            word = int.from_bytes(data, "little")
            if word & ~(31 << 15) == 0x67 and ((word >> 15) & 31) in self.outline_registers and target is None:
                return data, DecodedFlow(address, length, InstructionType.RET, ())
        original = self._resolve(data, origin)
        if original.length != length:
            raise ValueError(f"invalid RISC-V instruction length at {origin:#x}. Recorded {length}, decoded {original.length}")
        word = int.from_bytes(data, "little")
        immediate = relocation_immediate(word, original.length, self.xlen)
        if target is not None and (immediate is None or immediate is UPPER):
            raise ValueError(f"instruction {data.hex(' ')} at {origin:#x} has no direct branch or call target")
        if address != origin:
            # The local fence constructors have no P-code. They order
            # memory and translation accesses but never consume the PC.
            if original.constructor.template is None and self.spec.mnemonic(original).lower() not in {
                "fence.tso", "hfence.vvma", "hfence.gvma",
            }:
                raise ValueError(f"cannot relocate instruction {data.hex(' ')} from {origin:#x} to {address:#x}. It has opaque semantics")
            if immediate is JUMP or (original.length == 4 and word & 0x7F == 0x67):
                rd = (word >> 7) & 31
                if rd not in (0, 1, 5):
                    raise ValueError(f"cannot relocate instruction at {origin:#x}. Moving it to {address:#x} changes the explicit link value written to x{rd}")
            if immediate is None and self.spec.mnemonic(original).lower() in {
                "ecall", "ebreak", "c.ebreak", "unimp", "dret", "mret", "sret", "uret",
            }:
                raise ValueError(f"cannot relocate a trap or exception transfer from {origin:#x} to {address:#x} ({data.hex(' ')})")
        resolved = original
        if immediate is not None:
            if target is None:
                target = (origin + immediate.decode(word)) & self.address_mask
            patched = self._patch_relative(immediate, word, origin, address, target)
            data = patched.to_bytes(original.length, "little")
            if patched != word:
                resolved = self._resolve(data, address)

        flow = self.spec.decode_flow(data, address, resolved)
        if flow.type is not instruction_type:
            raise ValueError(f"re-encoding instruction at {origin:#x} for {address:#x} changed the type from {instruction_type.name} to {flow.type.name}")
        if address != origin and flow.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT):
            # The absolute callee survives a move, including JALR through
            # x0. It must not coincide with either return address. The
            # original link may supply the PC as data (RV32I §1.1.4.1),
            # and a return to the new link would re-enter the callee.
            callee = flow.flows_to[0]
            if callee.kind is AddressKind.ABSOLUTE and callee.value in (
                (origin + length) & self.address_mask, (address + length) & self.address_mask,
            ):
                raise ValueError(f"cannot move a call at {origin:#x} with a target equal to its return address")
        return data, flow

    def _encode(self, instruction: Instruction, address: int, target: int | None) -> Instruction:
        data, flow = self._checked_encoding(instruction, address, target)
        if target is not None and isinstance(instruction, (_SemihostingInstruction, _ObservedBranch)):
            if self._semihosting_offset(data) != self._semihosting_offset(instruction.original_data):
                raise ValueError(f"retargeting the branch at {address:#x} changes a RISC-V semihosting marker")
        if type(instruction) is Instruction or (
            isinstance(instruction, _ObservedBranch) and address != instruction.address
        ):
            return Instruction(
                data, instruction.type, instruction.length, address,
                outline_target=instruction.outline_target, modifies=instruction.modifies,
                depends_on=instruction.depends_on, flows_from=instruction.flows_from,
                flows_to=list(flow.flows_to), context_dependent=instruction.context_dependent,
            )
        return replace(instruction, address=address, original_data=data, flows_to=list(flow.flows_to))

    def relocate_instruction(self, instruction: Instruction, new_base_address: int) -> Instruction:
        return self._encode(instruction, new_base_address, None)

    def set_instruction_target(self, instruction: Instruction, new_target_address: Address) -> Instruction:
        if new_target_address.kind is not AddressKind.ABSOLUTE:
            raise ValueError(
                f"instruction target must be an absolute address. Received {new_target_address.kind.name} "
                f"for instruction at {instruction.address:#x}"
            )
        self._check_address(new_target_address.value)
        return self._encode(instruction, instruction.address, new_target_address.value)

    def can_encode(self, instruction: Instruction, address: int) -> bool:
        try:
            self._checked_encoding(instruction, address, None)
        except ValueError:
            return False
        return True

    def required_length(self, instruction: Instruction, address: int) -> int:
        return self._encode(instruction, address, None).length

    def try_interpret_as_pointer(self, binary: Binary, offset: int) -> set[Address]:
        pointers = set()
        for width in {4, self.pointer_size}:
            try:
                data = binary.read(offset, width)
            except ValueError:
                continue
            if len(data) == width:
                pointers.add(Address.absolute(int.from_bytes(data, "little")))
        return pointers

    def iter_pointer_references(
        self, binary: Binary, start: int, end: int, targets: Set[int],
    ) -> Iterator[tuple[int, int]]:
        if not targets or start >= end:
            return
        for start, hits in self._gpu_batches(binary, start, end, targets, control_flow=False):
            yield from hits
        if start >= end:
            return
        data = self._read_scan_range(binary, start, end)
        if data is None:
            yield from super().iter_pointer_references(binary, start, end, targets)
            return

        # A 64-bit reading below 2**32 duplicates its low 32-bit reading.
        wide_targets = (
            {target for target in targets if target >= 1 << 32}
            if self.pointer_size == 8 else set()
        )
        width = _DOUBLEWORD.size if wide_targets else _WORD.size
        limit = max(0, len(data) - width + 1)
        for offset in range(limit):
            word, = _WORD.unpack_from(data, offset)
            if word in targets:
                yield start + offset, word
            if wide_targets:
                doubleword, = _DOUBLEWORD.unpack_from(data, offset)
                if doubleword in wide_targets:
                    yield start + offset, doubleword

        yield from super().iter_pointer_references(binary, start + limit, end, targets)

    def iter_address_references(
        self, binary: Binary, start: int, end: int, targets: Set[int],
    ) -> Iterator[tuple[int, int]]:
        revision = binary.image_revision()
        cached = self._gp_cache
        if cached is None or cached[0] is not binary or cached[1] != revision:
            cached = binary, revision, global_pointer_values(binary, self.address_mask)
            self._gp_cache = cached
        return scan(binary, start, end, targets, self.xlen, cached[2], self._reference_image)


class RISCV32ISA(_RISCVISA):
    name = "riscv32"
    pointer_size = 4
    _sla_filename = "rv32.sla"
    _mxl = 1


class RISCV64ISA(_RISCVISA):
    name = "riscv64"
    pointer_size = 8
    _sla_filename = "rv64.sla"
    _mxl = 2
