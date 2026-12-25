"""Backend for classic fixed-width PowerPC instructions."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from itertools import chain
from struct import Struct
from typing import AbstractSet, Iterator

from capstone import CS_ARCH_PPC, CS_MODE_32, CS_MODE_64, CS_MODE_BIG_ENDIAN, Cs

import gpu
from binary.binary import Binary
from ir import Address, AddressKind, Function, Instruction, InstructionType as Kind, JumpRange
from isa.isa import DecodedFlow
from isa.link_liveness import LinkRegisterISA, TailOperation
from isa.powerpc import encoding as enc
from isa.powerpc.state import Form, State, classify


_GPU_ROW = Struct("<II")  # Word and status from decodePpc.


class PPC32ISA(LinkRegisterISA):
    _RANGE_CHUNK = 1 << 20
    name = "ppc32"
    pointer_size = 4
    byteorder = "big"
    track_interior_references = True
    supports_outlining = True

    def __init__(self) -> None:
        self._gpu_image: tuple[Binary, int, gpu.Device] | None = None
        self.bits = self.pointer_size * 8
        self.mask = (1 << self.bits) - 1
        self.state = State(self.pointer_size)
        self._outline_registers = frozenset(self.state.gpr) - {self.state.gpr[i] for i in (1, 2, 13)}
        mode = CS_MODE_32 if self.bits == 32 else CS_MODE_64
        self.decoder = Cs(CS_ARCH_PPC, mode | (CS_MODE_BIG_ENDIAN if self.byteorder == "big" else 0))

    def _flow(self, word: int, address: int) -> DecodedFlow:
        op, xo = word >> 26, word >> 1 & 1023
        following = Address.absolute((address + 4) & self.mask)
        conditional = (word >> 21 & 20) != 20
        if op in (16, 18):
            target = Address.absolute(enc.destination(word, address, self.bits))
            kind = Kind.CALL if word & 1 else Kind.BRANCH
            flows = (target, following) if word & 1 or op == 16 and conditional else (target,)
        elif op == 19 and xo in (16, 528):
            if word & 1:
                kind, flows = Kind.CALL_INDIRECT, (Address.unknown_nonlocal(), following)
            elif xo == 16 and not conditional:
                kind, flows = Kind.RET, ()
            else:
                kind = Kind.BRANCH
                flows = (Address.unknown_local(), following) if conditional else (Address.unknown_local(),)
        elif op in (2, 3, 17) or op == 31 and xo in (4, 68):
            kind, flows = Kind.CALL_INDIRECT, (Address.unknown_nonlocal(), following)
        else:
            kind = Kind.NOP if word == enc.NOP else Kind.ARITHMETIC
            flows = (following,)
        return DecodedFlow(address, 4, kind, flows)

    def _decode(self, data: bytes, address: int) -> tuple[int, Form, DecodedFlow]:
        word = int.from_bytes(data, self.byteorder)
        if len(data) != 4 or next(self.decoder.disasm_lite(data, address, 1), None) is None:
            raise ValueError(f"invalid PowerPC instruction at {address:#x}")
        return word, classify(word, self.bits == 64), self._flow(word, address)

    def _instruction(self, data: bytes, address: int) -> Instruction:
        word, form, flow = self._decode(data, address)
        reads, writes, fixed = self.state.effects(word, form)
        return Instruction(data, flow.type, 4, address, depends_on=reads, modifies=writes,
                           flows_to=list(flow.flows_to), context_dependent=fixed)

    def disassemble(self, binary: Binary, address: int) -> Instruction:
        enc.check_address(address, self.bits)
        return self._instruction(binary.read(address, 4), address)

    def decode_flows(self, binary: Binary, address: int) -> DecodedFlow:
        enc.check_address(address, self.bits)
        return self._decode(binary.read(address, 4), address)[2]

    def call_may_be_skipped(self, instruction: Instruction) -> bool:
        # Link register effects pin even unconditional calls. Check the BO
        # field for branch-conditional instructions that ignore both CR and CTR.
        word = int.from_bytes(instruction.original_data, self.byteorder)
        return word >> 26 == 16 and (word >> 21 & 20) != 20

    def fallthrough_target(self, instruction: Instruction) -> int | None:
        if instruction.type is Kind.BRANCH and len(instruction.flows_to) == 1:
            return None
        following = (instruction.address + 4) & self.mask
        return following if Address.absolute(following) in instruction.flows_to else None

    def jump_displacement_range(self) -> JumpRange:
        return enc.BRANCH

    def outline_call_target_bounds(self, first: int, last: int) -> tuple[int, int]:
        return max(0, last + enc.BRANCH.minimum), min(self.mask & ~3, first + enc.BRANCH.maximum)

    def outline_call_target_intervals(self, first: int, last: int) -> tuple[tuple[int, int], ...]:
        return (self.outline_call_target_bounds(last, first),)

    def call_instruction_length(self) -> int:
        return 4

    def ret_instruction_length(self) -> int:
        return 4

    def make_call_instruction(self) -> Instruction:
        return Instruction((0x48000001).to_bytes(4, self.byteorder), Kind.OUTLINE_RESULT_CALL, 4,
                           depends_on=[self.state.pc], modifies=[self.state.lr, self.state.pc])

    def make_return_instruction(self) -> Instruction:
        return self._instruction(enc.BLR.to_bytes(4, self.byteorder), 0)

    def make_tail_branch(self) -> Instruction:
        return self._instruction((0x48000000).to_bytes(4, self.byteorder), 0)

    def _tail_operation(self, instruction: Instruction) -> TailOperation | None:
        word = int.from_bytes(instruction.original_data, self.byteorder)
        op, reg, base = word >> 26, word >> 21 & 31, word >> 16 & 31
        if word == 0x7C0803A6 or word >> 15 == 0x7042:  # MTLR r0 or ADDI r1,r1,+imm
            return TailOperation.FRAME_RESTORE
        # LWZ/STW or LD/STD with r1 base, no update or index register.
        if base == 1 and (op in (32, 36) or self.bits == 64 and op in (58, 62) and not word & 3):
            if reg == 0 and op in (32, 58):
                return TailOperation.FRAME_RESTORE
            if self.state.gpr[reg] in self._outline_registers and reg != 0:
                return TailOperation.STACK_ACCESS
        return None

    def make_outline_skip(self, function: Function, address: int, resume: int) -> Instruction | None:
        if not any(i.context_dependent and i.address >= resume
                   for block in function.basic_blocks for i in block.instructions):
            return None
        if resume <= address + 4:
            raise ValueError("no room for a PowerPC outline jump")
        word = enc.encode(0x48000000, address, resume, self.bits)
        return self._instruction(word.to_bytes(4, self.byteorder), address)

    def is_call_outlinable(self, instruction: Instruction) -> bool:
        if (instruction.context_dependent or instruction.type not in (Kind.ARITHMETIC, Kind.NOP)
                or instruction.flows_to != [Address.absolute(instruction.address + 4)]):
            return False
        # Only non-recording integer operations. Exclude SP, TOC and
        # thread/small-data registers and all memory and special state.
        return (self._outline_registers.issuperset(instruction.modifies)
                and self._outline_registers.issuperset(instruction.depends_on))

    def add_extra_stack_space(self, instruction: Instruction, pointer_size: int) -> Instruction:
        return instruction

    def _valid_outline_context(self, function: Function, by_address: dict[int, Instruction]) -> bool:
        # The skip keeps later link values and barriers at their original
        # PCs. Local links can still materialize an address inside the window.
        for item in by_address.values():
            if not item.context_dependent:
                continue
            word = int.from_bytes(item.original_data, self.byteorder)
            if classify(word, self.bits == 64) is Form.BARRIER:
                continue
            if not enc.is_link_branch(word):
                return False
            if item.type is Kind.CALL:
                target = item.flows_to[0].value
                if target in by_address and target != function.start_address:
                    return False

        words = ((i.address, int.from_bytes(i.original_data, self.byteorder)) for i in by_address.values())
        if any(target in by_address and target != function.start_address for _, target in self._constructions(words)):
            return False

        return True

    def _link_is_dead(self, instruction: Instruction) -> bool | None:
        if self.state.lr in instruction.depends_on:
            return False
        if self.state.lr in instruction.modifies:
            return True
        return None

    def _encoded(self, item: Instruction, address: int) -> bytes:
        enc.check_address(address, self.bits)
        if item.length != 4 or len(item.original_data) != 4:
            raise ValueError("PowerPC requires 4-byte instructions")
        if address == item.address:
            return item.original_data
        if item.context_dependent:
            raise ValueError("PowerPC instruction requires its original execution context")
        word = int.from_bytes(item.original_data, self.byteorder)
        if word >> 26 in (16, 18) and item.flows_to:
            target = enc.destination(word, item.address, self.bits)
            return enc.encode(word, address, target, self.bits).to_bytes(4, self.byteorder)
        return item.original_data

    def required_length(self, instruction: Instruction, address: int) -> int:
        return len(self._encoded(instruction, address))

    def can_encode(self, instruction: Instruction, address: int) -> bool:
        try:
            self._encoded(instruction, address)
        except ValueError:
            return False
        return True

    def _updated(self, item: Instruction, data: bytes, address: int, *, targeted: bool = False) -> Instruction:
        flows = self._flow(int.from_bytes(data, self.byteorder), address).flows_to
        if item.type is Kind.OUTLINE_RESULT_CALL and not targeted and not item.flows_to:
            flows = ()
        return replace(item, address=address, original_data=data, flows_from=[], flows_to=list(flows))

    def relocate_instruction(self, instruction: Instruction, new_base_address: int) -> Instruction:
        data = self._encoded(instruction, new_base_address)
        return self._updated(instruction, data, new_base_address)

    def set_instruction_target(self, instruction: Instruction, new_target_address: Address) -> Instruction:
        if new_target_address.kind is not AddressKind.ABSOLUTE:
            raise ValueError("expected an absolute PowerPC target")
        word = int.from_bytes(instruction.original_data, self.byteorder)
        encoded = enc.encode(word, instruction.address, new_target_address.value, self.bits)
        return self._updated(instruction, encoded.to_bytes(4, self.byteorder), instruction.address, targeted=True)

    def try_interpret_as_pointer(self, binary: Binary, offset: int) -> set[Address]:
        result = set()
        for width in range(4, self.pointer_size + 1, 4):
            try:
                data = binary.read(offset, width)
            except ValueError:
                continue
            result.add(Address.absolute(int.from_bytes(data, self.byteorder)))
        return result

    def _words(self, binary: Binary, start: int, end: int) -> Iterator[tuple[int, int]]:
        for address in range((max(0, start) + 3) & ~3, min(end, self.mask + 1), 4):
            try:
                data = binary.read(address, 4)
            except ValueError:
                continue
            yield address, int.from_bytes(data, self.byteorder)

    def device(self, binary: Binary) -> gpu.Device | None:
        if gpu.backend_name() != "vulkan" or not hasattr(binary, "mapped_segments") or not gpu.available():
            return None
        revision = binary.image_revision()
        cached = self._gpu_image
        if cached is not None and cached[0] is binary and cached[1] == revision:
            return cached[2]
        try:
            device = gpu.Device.from_nonoverlapping_image(binary)
        except gpu.BackendError as exc:
            gpu.fail_on_fallback(exc)
            return None
        self._gpu_image = (binary, revision, device)
        return device

    def iter_pointer_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        if not targets or start >= end:
            return
        device = self.device(binary) if 0 <= start < end < 1 << 63 else None
        if device is not None:
            entries = frozenset(targets)
            while start < end:
                count = min(self._RANGE_CHUNK, end - start)
                try:
                    hits = device.scan_pointers(start, count, entries, pointer_size=self.pointer_size,
                                                big_endian=self.byteorder == "big")
                except gpu.BackendError as exc:
                    self._gpu_image = None
                    gpu.fail_on_fallback(exc)
                    break
                yield from sorted(hits)
                start += count
        yield from super().iter_pointer_references(binary, start, end, targets)

    def _scan_words(
        self, binary: Binary, start: int, end: int, *, control_only: bool,
        targets: AbstractSet[int] | None = None,
    ) -> Iterator[tuple[int, int]]:
        start = (max(0, start) + 3) & ~3
        end = min(end, self.mask + 1)
        device = self.device(binary) if start < end < 1 << 63 else None
        if device is not None:
            entries = frozenset(targets) if targets is not None else None
            big_endian = self.byteorder == "big"
            while start < end:
                count = min(self._RANGE_CHUNK, end - start)
                words = (count + 3) // 4
                try:
                    if entries is not None:
                        hits = device.scan_ppc_flow_candidates(start, count, entries, self.pointer_size,
                                                               big_endian=big_endian)
                    else:
                        rows = device.decode_ppc(start, words, big_endian=big_endian)
                except gpu.BackendError as exc:
                    self._gpu_image = None
                    gpu.fail_on_fallback(exc)
                    break
                if entries is not None:
                    yield from sorted(hits)
                else:
                    for i, (word, status) in enumerate(_GPU_ROW.iter_unpack(rows)):
                        if status == 2 or status == 1 and not control_only:
                            yield start + i * 4, word
                start += words * 4
        if not control_only:
            yield from self._words(binary, start, end)
            return
        for address, word in self._words(binary, start, end):
            op, xo = word >> 26, word >> 1 & 1023
            if (op in (2, 3, 16, 17, 18)
                    or op == 19 and xo in (16, 528) or op == 31 and xo in (4, 68)):
                yield address, word

    def _decoded_words(self, words: Iterable[tuple[int, int]]) -> Iterator[DecodedFlow]:
        for address, word in words:
            try:
                yield self._decode(word.to_bytes(4, self.byteorder), address)[2]
            except ValueError:
                continue

    def decode_range(self, binary: Binary, start: int, end: int) -> Iterator[DecodedFlow | None]:
        words = self._scan_words(binary, start, end, control_only=False)
        for flow in self._decoded_words(words):
            for _ in range(start, flow.address):
                yield None
            yield flow
            start = flow.address + 1
        for _ in range(start, end):
            yield None

    def decode_control_flow_range(self, binary: Binary, start: int, end: int) -> Iterator[DecodedFlow]:
        yield from self._decoded_words(self._scan_words(binary, start, end, control_only=True))

    def iter_control_flow_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        if not targets:
            return
        words = self._scan_words(binary, start, end, control_only=True, targets=targets)
        for flow in self._decoded_words(words):
            # A link branch to the next word explicitly targets its continuation.
            if flow.type is Kind.CALL and flow.flows_to[0].value == flow.address + 4 and flow.address + 4 in targets:
                yield flow.address, flow.address + 4
            yield from flow.references(targets)

    def iter_address_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        if not targets or start >= end:
            return
        # Include one immediately adjacent consumer across a mapping boundary.
        # Credit the last mapped word only for a two-instruction construction.
        words = self._scan_words(binary, start, end, control_only=False)
        after = (end + 3) & ~3
        if after - 4 >= start:
            words = chain(words, self._words(binary, after, after + 4))
        for source, target in self._constructions(words, after):
            if target in targets:
                yield source, target

    def _constructions(
        self, words: Iterable[tuple[int, int]], after: int | None = None,
    ) -> Iterator[tuple[int, int]]:
        # Track constant-building instructions through register copies. Keep
        # potential bases across unrelated instructions, never across holes.
        values: dict[int, int] = {}
        link = previous = None
        for address, word in words:
            if previous != address - 4:
                values.clear()
                link = None
            previous = address
            op, t, a, b = word >> 26, word >> 21 & 31, word >> 16 & 31, word >> 11 & 31
            low = word & 0xFFFF
            if address == after:
                if not (op in (24, 25) and t in values or op == 14 and a and a in values):
                    break
            if enc.is_link_branch(word):
                link = address + 4
                continue
            if word & 0xFC1FFFFF == 0x7C0803A6:  # mtlr replaces the previous link
                link = None
                continue
            if word & 0xFC1FFFFF == 0x7C0802A6 and link is not None:  # mflr
                dest, result = t, link
            elif op == 31 and word >> 1 & 1023 == 444 and t == b and t in values:  # mr
                dest, result = a, values[t]
            elif op in (24, 25) and t in values:  # ori / oris
                dest, result = a, values[t] | (low << (16 if op == 25 else 0))
            elif self.bits == 64 and word & 0xFC00FFFF == 0x780007C6 and t in values:  # sldi 32
                dest, result = a, values[t] << 32
            elif op in (14, 15) or 32 <= op <= 55 or op in (58, 62):
                if self.bits == 64 and word >> 16 == 0x3C4C:  # ELFv2 global entry, r12 = entry
                    base = address
                elif a == 0:
                    base = 0
                elif a in values:
                    base = values[a]
                else:
                    continue
                offset = enc.signed(low & (~3 if op in (58, 62) else -1), 16)
                result = base + (offset << (16 if op == 15 else 0))
                dest = t if op < 32 else None
            else:
                continue
            result &= self.mask
            if dest is not None:
                values[dest] = result
            yield (address - 4 if address == after else address), result


class PPC64ISA(PPC32ISA):
    name = "ppc64"
    pointer_size = 8


class PPC64LEISA(PPC64ISA):
    name = "ppc64le"
    byteorder = "little"
