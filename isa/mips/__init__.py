"""Classic MIPS32 and MIPS64 instructions with atomic branch/slot bundles."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import replace
from typing import AbstractSet

from binary.binary import Binary
from binary.elf import ELF
from ir import Address, AddressKind, Function, Instruction, InstructionType as Kind, JumpRange
from isa.isa import DecodedFlow
from isa.link_liveness import LinkRegisterISA, TailOperation
from isa.mips import encoding as enc
from isa.mips.memory import access_width, accessed_words
from isa.mips.state import State
from isa.word_scan import WordScanISA


_MAX_ADDRESS_COMBINATIONS = 4096


class MIPS32ISA(WordScanISA, LinkRegisterISA):
    name = "mips32"
    pointer_size = 4
    byteorder = "big"
    track_interior_references = True
    supports_outlining = True
    _mips = True

    def __init__(self, *, march: str | None = None, fr: int | None = None) -> None:
        self.bits = self.pointer_size * 8
        self.mask = (1 << self.bits) - 1
        base = f"mips{self.bits}"
        if march not in (None, "", base, base + "r1", base + "r2"):
            raise ValueError(f"invalid {base} architecture {march!r}")
        self.release = 1 if march in (base, base + "r1") else 2
        if (fr not in (None, 0, 1) or self.bits == 64 and fr == 0
                or self.bits == 32 and self.release == 1 and fr == 1):
            raise ValueError(f"invalid FR={fr} for {base} Release {self.release}")
        if self.bits == 64:
            fr = 1
        elif self.release == 1:
            fr = 0
        self.state = State(self.pointer_size, self.release, fr)
        self._reserved = frozenset(self.state.reg[26:32])

    def _word(self, item: Instruction) -> int:
        return int.from_bytes(item.original_data[:4], self.byteorder)

    def _may_transfer(self, word: int) -> bool:
        return enc.delayed(word) or enc.exception_call(word) or word in (0x42000018, 0x4200001f)

    def in_delay_slot(self, binary: Binary, address: int) -> bool:
        try:
            previous = binary.read(address - 4, 4)
        except ValueError:
            return False
        return enc.delayed(int.from_bytes(previous, self.byteorder))

    def requires_t9(self, binary: Binary, function: Function) -> bool:
        # Both the O32 .cpload and N64 .cpsetup sequences add the
        # incoming function address to a linker-supplied GP displacement.
        start = function.start_address
        for _, word in self._words(binary, start, start + function.length):
            if word >> 26 == 0 and word & 63 in (33, 45) and 25 in (word >> 21 & 31, word >> 16 & 31):
                return True
        return False

    def _decode_flow(self, data: bytes, address: int) -> DecodedFlow:
        word = int.from_bytes(data[:4], self.byteorder)
        op = word >> 26
        length = 8 if enc.delayed(word) else 4
        if len(data) != length or address + length > self.mask + 1:
            raise ValueError(f"truncated MIPS instruction or delay slot at {address:#x}")
        self.state.form(word)
        following = Address.absolute((address + length) & self.mask)
        if length == 4:
            if word in (0x42000018, 0x4200001f):
                return DecodedFlow(address, 4, Kind.RET, ())
            if enc.exception_call(word):
                return DecodedFlow(address, 4, Kind.CALL_INDIRECT, (Address.unknown_nonlocal(), following))
            return DecodedFlow(address, 4, Kind.ARITHMETIC if word else Kind.NOP, (following,))

        slot = int.from_bytes(data[4:], self.byteorder)
        # Nested branches, ERET, DERET, PAUSE and WAIT are forbidden even
        # when the condition would annul the slot. Validate both words.
        if (enc.delayed(slot) or slot in (0x42000018, 0x4200001f)
                or slot == 0x140 and self.release == 2 or slot & 0xfe00003f == 0x42000020):
            raise ValueError(f"unsupported MIPS delay slot at {address + 4:#x}")
        self.state.form(slot)
        # The handler can resume the delayed transfer. Keep its normal
        # targets first. An indirect call already has the nonlocal edge.
        handler = (Address.unknown_nonlocal(),) if enc.exception_call(slot) and not enc.annulled_slot(word) else ()
        if op == 0:
            if word >> 11 & 31:
                return DecodedFlow(address, 8, Kind.CALL_INDIRECT, (Address.unknown_nonlocal(), following))
            if word >> 21 & 31 == 31:
                return DecodedFlow(address, 8, Kind.RET, handler)
            return DecodedFlow(address, 8, Kind.BRANCH, (Address.unknown_local(), *handler))
        target = Address.absolute(enc.destination(word, address, self.bits))
        if op == 3 or op == 1 and word >> 16 & 16:
            return DecodedFlow(address, 8, Kind.CALL, (target, following, *handler))
        targets = (target,) if enc.always_taken(word) else (target, following)
        return DecodedFlow(address, 8, Kind.BRANCH, (*targets, *handler))

    def _decode(self, data: bytes, address: int) -> Instruction:
        flow = self._decode_flow(data, address)
        word = int.from_bytes(data[:4], self.byteorder)
        effects = self.state.effects(word)
        reads, writes = list(effects.reads), list(effects.writes)
        fixed = effects.fixed
        if flow.length == 8 and not enc.annulled_slot(word):
            extra = self.state.effects(int.from_bytes(data[4:], self.byteorder))
            fixed |= extra.fixed
            reads.extend(r for r in extra.reads if r not in reads)
            writes.extend(r for r in extra.writes if r not in writes)
        return Instruction(data, flow.type, flow.length, address, depends_on=reads, modifies=writes,
                           flows_to=list(flow.flows_to), context_dependent=fixed)

    def _read(self, binary: Binary, address: int, word: int | None = None) -> bytes:
        if word is None:
            enc.check_address(address, self.bits)
            data = binary.read(address, 4)
            if len(data) != 4:
                raise ValueError(f"truncated MIPS word at {address:#x}")
            word = int.from_bytes(data, self.byteorder)
        else:
            data = word.to_bytes(4, self.byteorder)
        if enc.delayed(word):
            data += binary.read(address + 4, 4)
        return data

    def disassemble(self, binary: Binary, address: int) -> Instruction:
        return self._decode(self._read(binary, address), address)

    def decode_flows(self, binary: Binary, address: int) -> DecodedFlow:
        return self._decode_flow(self._read(binary, address), address)

    def call_may_be_skipped(self, instruction: Instruction) -> bool:
        word = self._word(instruction)
        if word >> 26 == 1 and not enc.always_taken(word):
            return True
        # A slot handler can resume at PC + 8 even for a no-return callee.
        return enc.exception_call(int.from_bytes(instruction.original_data[4:], self.byteorder))

    def fallthrough_target(self, instruction: Instruction) -> int | None:
        if instruction.type is Kind.BRANCH and enc.always_taken(self._word(instruction)):
            return None
        following = (instruction.address + instruction.length) & self.mask
        return following if Address.absolute(following) in instruction.flows_to else None

    def _flows(self, binary: Binary, words: Iterable[tuple[int, int]]) -> Iterator[DecodedFlow]:
        for address, word in words:
            try:
                yield self._decode_flow(self._read(binary, address, word), address)
            except ValueError:
                continue

    def decode_range(self, binary: Binary, start: int, end: int) -> Iterator[DecodedFlow | None]:
        for flow in self._flows(binary, self._scan_words(binary, start, end, control_only=False)):
            for _ in range(start, flow.address):
                yield None
            yield flow
            start = flow.address + 1
        for _ in range(start, end):
            yield None

    def decode_control_flow_range(self, binary: Binary, start: int, end: int) -> Iterator[DecodedFlow]:
        words = self._scan_words(binary, start, end, control_only=True)
        # Vulkan returns all coprocessor words as potential transfers.
        yield from self._flows(binary, ((pc, word) for pc, word in words if self._may_transfer(word)))

    def iter_control_flow_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        # Even an unsupported slot in unlifted code must not hide a direct target.
        for address, word in self._scan_words(binary, start, end, control_only=True, targets=targets):
            if enc.delayed(word) and word >> 26:
                target = enc.destination(word, address, self.bits)
                if target in targets:
                    yield address, target
                op = word >> 26
                if not enc.always_taken(word) and op != 29 and not (op == 1 and word >> 16 & 16):
                    following = (address + 8) & self.mask
                    if following in targets and following != target:
                        yield address, following

    def _startup_literals(self, binary: Binary, ra: int) -> Iterator[tuple[int, int]]:
        # The musl entry BAL skips three inline pointer-sized literals.
        # They hold RA - GP, the startup function - GP and _DYNAMIC - GP.
        width = self.pointer_size
        try:
            table = binary.read(ra, 3 * width)
        except ValueError:
            return
        base = ra - int.from_bytes(table[:width], self.byteorder)
        for i in (width, 2 * width):
            yield ra + i, (base + int.from_bytes(table[i:i + width], self.byteorder)) & self.mask

    def _constructions(
        self, words: Iterable[tuple[int, int]], binary: Binary | None = None,
    ) -> Iterator[tuple[int, int]]:
        for source, value, _ in self._references(words, binary):
            yield source, value

    def _references(
        self, words: Iterable[tuple[int, int]], binary: Binary | None,
    ) -> Iterator[tuple[int, int, int]]:
        """Yield the effective address and its access word, or zero for a computed value."""
        gp = binary.mips_gp if isinstance(binary, ELF) else None
        # Track alternative definitions at forward branch targets. Likely
        # branches annul the slot on the not-taken path, so the old register
        # value can also reach the linear continuation.
        values: dict[int, frozenset[int]] = {}
        pending: dict[int, dict[int, frozenset[int]]] = {}
        previous = branch_target = None
        after_return = likely = False
        for address, word in words:
            if previous != address - 4:
                values = {0: frozenset({0})}
                pending.clear()
                branch_target = None
                after_return = likely = False
            previous = address
            slot_entry = address in pending
            for reg, candidates in pending.pop(address, {}).items():
                values[reg] = values.get(reg, frozenset()) | candidates
            op, s, t, d = word >> 26, word >> 21 & 31, word >> 16 & 31, word >> 11 & 31
            dest, low = t, word & 0xffff
            indexed = op == 19 and word & 63 in (0, 1, 5, 8, 9, 13, 15)
            offset_access = op >= 32 or self.bits == 64 and op in (26, 27) or op == 1 and t == 31
            shadow_copy = op == 16 and s in (10, 14) and not (word & 0x7ff)
            conditional_copy = shadow_copy or not op and word & 63 in (1, 10, 11)
            copy_source = t if shadow_copy else s
            retain_base = False
            results = set()
            if op == 15:
                results.add(enc.signed(low << 16, 32))
            elif op in (8, 9, 24, 25) and s in values:
                for base in values[s]:
                    value = base + enc.signed(low, 16)
                    results.add(enc.signed(value, 32) if op in (8, 9) else value)
            elif op == 13 and s in values:
                results = {base | low for base in values[s]}
            elif conditional_copy and copy_source in values:
                dest = d
                results.update(values[copy_source])
            elif not op and not s and word & 63 == 0 and d and t in values:
                # SLL sign-extends the low word even on MIPS64.
                dest = d
                shift = word >> 6 & 31
                results = {enc.signed(base << shift, 32) for base in values[t]}
                # An unmodeled right shift or rotate can undo an in-place SLL.
                retain_base = d == t
            elif not op and word & 63 in (56, 60) and t in values:
                dest = d
                shift = (word >> 6 & 31) + (32 if word & 4 else 0)
                results = {base << shift for base in values[t]}
            elif (indexed or not op and word & 63 in (33, 37, 45)) and s in values and t in values:
                dest = 0 if indexed else d
                # A shifted index can be added or ORed into a base and
                # removed again by an unmodeled SUBU, DSUBU or XOR.
                retain_base = s != t and 0 not in (s, t) and dest in (s, t)
                # Bound the product of alternatives on images with many
                # overlapping address constructions. Never drop a candidate.
                if len(values[s]) * len(values[t]) > _MAX_ADDRESS_COMBINATIONS:
                    raise ValueError(f"too many possible MIPS address pairs at {address:#x}")
                for a in values[s]:
                    for b in values[t]:
                        value = a | b if word & 63 == 37 else a + b
                        if indexed and word & 63 in (5, 13):  # LUXC1/SUXC1 ignore address bits 2..0.
                            value &= -8
                        results.add(enc.signed(value, 32) if word & 63 == 33 else value)
            elif offset_access and s in values:
                dest = 0
                results = {base + enc.signed(low, 16) for base in values[s]}
            elif op == 3 or op == 1 and t in (16, 17, 18, 19):
                values[31] = frozenset({address + 8})
                if binary is not None and word == 0x04110001 + 3 * self.pointer_size // 4:
                    for source, value in self._startup_literals(binary, address + 8):
                        yield source, value, 0

            # Kill stale definitions only on unconditional overwrites.
            # Retain partial loads, read-modify-write operations and likely
            # slots that may have been annulled.
            if (not likely and (not results or op >= 32)
                    and (not op or 8 <= op <= 14 or op >= 32 or op in (24, 25))):
                reg = d if not op else t
                if reg and reg in values and self.state.overwrites(word, reg):
                    values.pop(reg)
            written = None
            if results and (dest or offset_access or indexed):
                candidates = frozenset(v & self.mask for v in results)
                if dest:
                    written = dest
                    values[dest] = (candidates | values.get(dest, frozenset())
                                    if likely or conditional_copy or retain_base else candidates)
                    if retain_base and len(values[dest]) > _MAX_ADDRESS_COMBINATIONS:
                        raise ValueError(f"too many possible MIPS base addresses at {address:#x}")
                for value in sorted(candidates):
                    yield address, value, word if indexed or offset_access else 0
            if gp is not None and s == 28 and offset_access:
                slot = (gp + enc.signed(low, 16)) & self.mask
                if slot not in results:
                    yield address, slot, word
            # A local GOT entry can supply just the rounded high part.
            # The low part arrives later in ADDIU or DADDIU.
            if binary is not None and gp is not None and s == 28 and t and op == (35 if self.bits == 32 else 55):
                slot = (gp + enc.signed(low, 16)) & self.mask
                try:
                    pointer = int.from_bytes(binary.read(slot, self.pointer_size), self.byteorder)
                except ValueError:
                    pass
                else:
                    written = t
                    values[t] = values.get(t, frozenset()) | {pointer}
                    yield address, pointer, 0
            if branch_target is not None and branch_target > address:
                incoming = pending.setdefault(branch_target, {})
                for reg, candidates in values.items():
                    incoming[reg] = incoming.get(reg, frozenset()) | candidates
            # A return has no linear successor. Keep pending forward
            # branches and account for independent entries into the slot.
            if after_return and not slot_entry:
                values = {0: values[0]} if written is None else {0: values[0], written: values[written]}
            after_return = word == 0x03e00008
            likely = (op in (20, 21, 22, 23) or op == 1 and t in (2, 3, 18, 19)
                      or op in (16, 17, 18) and s == 8 and bool(t & 2))
            branch_target = (enc.destination(word, address, self.bits)
                             if enc.delayed(word) and op not in (0, 3, 29) else None)

    def iter_address_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
        *, memory_references: set[tuple[int, int]] | None = None,
    ) -> Iterator[tuple[int, int]]:
        for source, target, access in self.iter_data_references(binary, start, end, targets):
            if access and memory_references is not None:
                memory_references.add((source, target))
            yield source, target

    def iter_data_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int, bool]]:
        # Only executable ELF segments contain instructions. Pointer scans
        # still cover every mapping, including large read-only data tables.
        if isinstance(binary, ELF) and not any(
            start < hi and lo < end for lo, hi in binary.executable_file_ranges()
        ):
            return
        # Include preceding words for a split N64 constant across adjacent mappings.
        words = self._scan_words(binary, start - 24, end, control_only=False)
        for source, target, access in self._references(words, binary):
            if source < start:
                continue
            if access and access_width(access):
                for pc in accessed_words(access, target, self.byteorder, self.mask):
                    if pc in targets:
                        yield source, pc, True
                if target % 4 and target in targets:
                    yield source, target, True
            elif target in targets:
                yield source, target, False

    def jump_displacement_range(self) -> JumpRange:
        return enc.JumpRegion(self.bits)

    def outline_call_target_bounds(self, first: int, last: int) -> tuple[int, int]:
        jump = self.jump_displacement_range()
        return jump.destinations(last)[0], jump.destinations(first)[1]

    def outline_call_target_intervals(self, first: int, last: int) -> tuple[tuple[int, int], ...]:
        return (self.outline_call_target_bounds(last, first),)

    def call_instruction_length(self) -> int:
        return 8

    def ret_instruction_length(self) -> int:
        return 8

    def _transfer(self, word: int, address: int = 0) -> Instruction:
        return self._decode(word.to_bytes(4, self.byteorder) + bytes(4), address)

    def make_call_instruction(self) -> Instruction:
        return Instruction((3 << 26).to_bytes(4, self.byteorder) + bytes(4), Kind.OUTLINE_RESULT_CALL,
                           8, depends_on=[self.state.pc], modifies=[self.state.ra, self.state.pc])

    def make_return_instruction(self) -> Instruction:
        return self._transfer(0x03e00008)

    def make_tail_branch(self) -> Instruction:
        return self._transfer(2 << 26)

    def _needs_outline_skip(self, function: Function, resume: int) -> bool:
        return any(i.context_dependent and i.address >= resume for b in function.basic_blocks for i in b.instructions)

    def _encode_outline_skip(self, address: int, resume: int) -> Instruction:
        if address + 8 >= resume:
            raise ValueError("no room for a MIPS outline jump")
        return self._transfer(enc.encode(2 << 26, address, resume, self.bits), address)

    def is_call_outlinable(self, instruction: Instruction) -> bool:
        return (not instruction.context_dependent and instruction.length == 4
                and instruction.flows_to == [Address.absolute(instruction.address + 4)]
                and self.state.effects(self._word(instruction)).pure
                and self._reserved.isdisjoint(instruction.modifies)
                and self._reserved.isdisjoint(instruction.depends_on))

    def is_tail_jump(self, item: Instruction) -> bool:
        return self._word(item) >> 26 == 2 and item.original_data[4:] == bytes(4)

    def _tail_operation(self, instruction: Instruction) -> TailOperation | None:
        word = self._word(instruction)
        op, base, reg = word >> 26, word >> 21 & 31, word >> 16 & 31
        if base == 29:
            if op in (9, 25) and reg == 29 and enc.signed(word, 16) > 0:
                return TailOperation.FRAME_RESTORE
            if op in (35, 55) and reg == 31:
                return TailOperation.FRAME_RESTORE
            if op in (35, 43, 55, 63) and reg < 26:
                return TailOperation.STACK_ACCESS
        return None

    def has_barrier(self, item: Instruction, *, include_sync: bool = True) -> bool:
        """An in-order move need not tolerate an inserted call or hazard."""
        word = self._word(item)
        if word & 0xfc0007ff in (0x408, 0x409):  # JR.HB, JALR.HB
            return True
        if item.length == 8:
            if enc.annulled_slot(word):
                return False
            word = int.from_bytes(item.original_data[4:], self.byteorder)
        return word in (0x40, 0xc0) or include_sync and word & ~0x7c0 == 15

    def _valid_outline_context(self, function: Function, by_address: dict[int, Instruction]) -> bool:
        for item in by_address.values():
            if self.has_barrier(item, include_sync=False):
                return False
            if item.context_dependent:
                word = self._word(item)
                if item.length != 8 or item.type not in (Kind.CALL, Kind.CALL_INDIRECT):
                    return False
                # A fixed call alone can be skipped. In particular a
                # reservation or hazard in its slot still bars outlining.
                slot = int.from_bytes(item.original_data[4:], self.byteorder)
                if not enc.annulled_slot(word) and self.state.form(slot).fixed:
                    return False
                if item.type is Kind.CALL and item.flows_to[0].value in by_address:
                    if item.flows_to[0].value != function.start_address:
                        return False
        words = ((i.address + off, int.from_bytes(i.original_data[off:off + 4], self.byteorder))
                 for i in by_address.values() for off in range(0, i.length, 4))
        return not any(function.start_address < target < function.start_address + function.length
                       for _, target in self._constructions(words))

    def _link_is_dead(self, instruction: Instruction) -> bool | None:
        word = self._word(instruction)
        if instruction.type in (Kind.CALL, Kind.CALL_INDIRECT):
            # JAL writes before the slot. A register target is read first.
            return word >> 26 == 3 or (word >> 26 == 0 and word >> 11 & 31 == 31 and word >> 21 & 31 != 31)
        if self.state.ra in instruction.depends_on:
            return False
        if self.state.ra in instruction.modifies:
            # A likely branch may annul its slot.
            return instruction.length == 4
        return None

    def add_extra_stack_space(self, instruction: Instruction, pointer_size: int) -> Instruction:
        return instruction

    def _encoded(self, item: Instruction, address: int) -> bytes:
        enc.check_address(address, self.bits)
        if item.length != len(item.original_data) or address + item.length > self.mask + 1:
            raise ValueError("invalid MIPS instruction extent")
        if address == item.address:
            return item.original_data
        if item.context_dependent:
            raise ValueError("MIPS instruction requires its original execution context")
        word = self._word(item)
        if item.length == 8 and word >> 26 and item.flows_to:
            target = enc.destination(word, item.address, self.bits)
            word = enc.encode(word, address, target, self.bits)
            return word.to_bytes(4, self.byteorder) + item.original_data[4:]
        return item.original_data

    def required_length(self, instruction: Instruction, address: int) -> int:
        return len(self._encoded(instruction, address))

    def can_encode(self, instruction: Instruction, address: int) -> bool:
        try:
            self._encoded(instruction, address)
        except ValueError:
            return False
        return True

    def relocate_instruction(self, instruction: Instruction, new_base_address: int) -> Instruction:
        data = self._encoded(instruction, new_base_address)
        flows = self._decode(data, new_base_address).flows_to if instruction.flows_to else []
        return replace(instruction, original_data=data, address=new_base_address, flows_from=[], flows_to=flows)

    def set_instruction_target(self, instruction: Instruction, new_target_address: Address) -> Instruction:
        if new_target_address.kind is not AddressKind.ABSOLUTE or instruction.length != 8:
            raise ValueError("expected a direct MIPS transfer and absolute target")
        word = enc.encode(self._word(instruction), instruction.address, new_target_address.value, self.bits)
        data = word.to_bytes(4, self.byteorder) + instruction.original_data[4:]
        flows = self._decode(data, instruction.address).flows_to
        return replace(instruction, original_data=data, flows_from=[], flows_to=flows)


class MIPS32LEISA(MIPS32ISA):
    name = "mips32le"
    byteorder = "little"


class MIPS64ISA(MIPS32ISA):
    name = "mips64"
    pointer_size = 8


class MIPS64LEISA(MIPS64ISA):
    name = "mips64le"
    byteorder = "little"
