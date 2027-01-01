"""Backend for Power ISA word and prefixed instructions."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
from itertools import chain
from typing import AbstractSet, Iterator

from binary.binary import Binary
from ir import Address, AddressKind, Function, Instruction, InstructionType as Kind, JumpRange
from isa.isa import DecodedFlow
from isa.link_liveness import LinkRegisterISA, TailOperation
from isa.powerpc import encoding as enc, extended
from isa.powerpc.opcodes import Opcode, lookup
from isa.powerpc.state import Form, State, classify
from isa.word_scan import WordScanISA


_MAX_ADDRESS_COMBINATIONS = 4096
_LR = 32  # Register slots 0 through 31 hold GPRs.
_CALL_LR = 33  # Implicit return addresses arriving on taken call edges.


def _merge_values(values: dict[int, set[int]], incoming: dict[int, set[int]], address: int) -> None:
    """Union branch paths without mutating sets shared by copies or pending branches."""
    for reg, candidates in incoming.items():
        current = values.get(reg)
        if current is None:
            values[reg] = candidates
        elif current is not candidates:
            combined = current | candidates
            if len(combined) > _MAX_ADDRESS_COMBINATIONS:
                raise ValueError(f"too many possible PowerPC base addresses at {address:#x}")
            values[reg] = combined


class PPC32ISA(WordScanISA, LinkRegisterISA):
    name = "ppc32"
    pointer_size = 4
    byteorder = "big"
    track_interior_references = True
    supports_outlining = True

    def __init__(self) -> None:
        self.bits = self.pointer_size * 8
        self.mask = (1 << self.bits) - 1
        self.state = State(self.pointer_size)
        self._outline_registers = frozenset(self.state.gpr) - {self.state.gpr[i] for i in (1, 2, 13)}

    def _flow(self, word: int, address: int, name: str) -> DecodedFlow:
        length = 8 if word > 0xffffffff else 4
        op, xo = word >> 26, word >> 1 & 1023
        following = Address.absolute((address + length) & self.mask)
        conditional = (word >> 21 & 20) != 20
        if name == "nop":
            kind, flows = Kind.NOP, (following,)
        elif name in extended.RETURNS:
            kind, flows = Kind.RET, ()
        elif name == "addpcis" or extended.displacement_form(name) and word & (1 << 52):
            kind, flows = Kind.PC_RELATIVE, (following,)
        elif op in (16, 18):
            target = Address.absolute(enc.destination(word, address, self.bits))
            kind = Kind.CALL if word & 1 else Kind.BRANCH
            flows = (target, following) if word & 1 or op == 16 and conditional else (target,)
        elif op == 19 and xo in (16, 528, 560):
            if word & 1:
                kind, flows = Kind.CALL_INDIRECT, (Address.unknown_nonlocal(), following)
            elif xo == 16 and not conditional:
                kind, flows = Kind.RET, ()
            else:
                kind = Kind.BRANCH
                flows = (Address.unknown_local(), following) if conditional else (Address.unknown_local(),)
        elif op in (2, 3, 17) or op == 31 and xo in (4, 68, 690, 754):
            kind, flows = Kind.CALL_INDIRECT, (Address.unknown_nonlocal(), following)
        else:
            kind = Kind.NOP if word == enc.NOP or name == "pnop" else Kind.ARITHMETIC
            flows = (following,)
        return DecodedFlow(address, length, kind, flows)

    def _read(self, binary: Binary, address: int, first: int | None = None) -> bytes:
        enc.check_address(address, self.bits)
        data = binary.read(address, 4) if first is None else first.to_bytes(4, self.byteorder)
        if int.from_bytes(data, self.byteorder) >> 26 == 1:
            data += binary.read(address + 4, 4)
        return data

    def _decode(self, data: bytes, address: int) -> tuple[int, Form | Opcode, DecodedFlow]:
        word = int.from_bytes(data[:4], self.byteorder)
        if word >> 26 == 1:
            if len(data) != 8 or address % 64 == 60:
                raise ValueError(f"invalid prefixed PowerPC instruction at {address:#x}")
            word = word << 32 | int.from_bytes(data[4:], self.byteorder)
        elif len(data) != 4:
            raise ValueError(f"invalid PowerPC instruction length at {address:#x}")
        if word >> 26 == 31 and (word >> 1 & 1023) in (530, 562, 594, 626):
            # Book I §1.8.3 assigns the complete extended opcodes as no-ops.
            return word, Form.NOP, self._flow(word, address, "nop")
        opcode = lookup(word, self.bits == 64)
        extended.validate(word, opcode)
        if extended.is_noop(word, opcode.name):
            return word, Form.NOP, self._flow(word, address, "nop")
        form = classify(word) if opcode.reads is None else opcode
        return word, form, self._flow(word, address, opcode.name)

    def _instruction(self, data: bytes, address: int) -> Instruction:
        word, form, flow = self._decode(data, address)
        if isinstance(form, Form):
            reads, writes, fixed = self.state.effects(word, form)
        else:
            reads, writes = extended.effects(self.state, word, form)
            fixed = extended.requires_context(word, form.name)
        # CR is a single dependency. Only MTCRF with all eight fields
        # selected replaces it in full (Book I, Move To CR Fields).
        if self.state.cr in writes and self.state.cr not in reads:
            if form is not Form.MOVE_CR or word >> 12 & 255 != 255:
                reads.append(self.state.cr)
                reads.sort(key=lambda s: s.name)
        return Instruction(data, flow.type, flow.length, address, depends_on=reads, modifies=writes,
                           flows_to=list(flow.flows_to), context_dependent=fixed)

    def disassemble(self, binary: Binary, address: int) -> Instruction:
        return self._instruction(self._read(binary, address), address)

    def decode_flows(self, binary: Binary, address: int) -> DecodedFlow:
        return self._decode(self._read(binary, address), address)[2]

    def in_prefixed_suffix(self, binary: Binary, address: int) -> bool:
        """An alternate word entry can share bytes with the previous instruction."""
        try:
            return self.decode_flows(binary, address - 4).length == 8
        except ValueError:
            return False

    def call_may_be_skipped(self, instruction: Instruction) -> bool:
        # Link register effects pin even unconditional calls. Check the BO
        # field for branch-conditional instructions that ignore both CR and CTR.
        word = int.from_bytes(instruction.original_data, self.byteorder)
        return word >> 26 in (16, 19) and (word >> 21 & 20) != 20

    def fallthrough_target(self, instruction: Instruction) -> int | None:
        if instruction.type is Kind.BRANCH and len(instruction.flows_to) == 1:
            return None
        following = (instruction.address + instruction.length) & self.mask
        return following if Address.absolute(following) in instruction.flows_to else None

    def jump_displacement_range(self) -> JumpRange:
        return enc.BRANCH

    def outline_call_target_bounds(self, first: int, last: int) -> tuple[int, int]:
        return max(0, last + enc.BRANCH.minimum), min(self.mask & ~3, first + enc.BRANCH.maximum)

    def outline_call_target_intervals(self, first: int, last: int) -> tuple[tuple[int, int], ...]:
        return (self.outline_call_target_bounds(last, first),)

    def outline_body_starts(
        self, instructions: Sequence[Instruction], first: int, last: int, bounds: tuple[int, int] | None,
    ) -> Iterator[int]:
        if bounds is not None:
            first, last = max(first, bounds[0]), min(last, bounds[1])
        first, last = (first + 3) & ~3, last & ~3
        if first > last:
            return
        if any(item.length == 8 for item in instructions):
            # Prefix positions repeat every 64 bytes. Try each residue once,
            # even if both endpoints put a prefix at the end of a block.
            yield from range(first, min(first + 64, last + 1), 4)
        else:
            yield from super().outline_body_starts(instructions, first, last, bounds)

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

    def is_tail_jump(self, item: Instruction) -> bool:
        return item.length == 4 and int.from_bytes(item.original_data, self.byteorder) & 0xfc000003 == 0x48000000

    def _tail_operation(self, instruction: Instruction) -> TailOperation | None:
        if instruction.length != 4:
            return None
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

    def _needs_outline_skip(self, function: Function, resume: int) -> bool:
        # Keep ADDPCIS on its 64 KiB residue and prefixes in their fetch block.
        return any(i.address >= resume and (i.context_dependent or i.type is Kind.PC_RELATIVE or i.length == 8)
                   for block in function.basic_blocks for i in block.instructions)

    def _encode_outline_skip(self, address: int, resume: int) -> Instruction:
        if resume <= address + 4:
            raise ValueError("no room for a PowerPC outline jump")
        word = enc.encode(0x48000000, address, resume, self.bits)
        return self._instruction(word.to_bytes(4, self.byteorder), address)

    def is_call_outlinable(self, instruction: Instruction) -> bool:
        if (instruction.context_dependent or instruction.type not in (Kind.ARITHMETIC, Kind.NOP)
                or instruction.flows_to != [Address.absolute(instruction.address + instruction.length)]):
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
            if item.length != 4 or lookup(word, self.bits == 64).reads is not None:
                return False
            if classify(word) is Form.BARRIER:
                continue
            if not enc.is_link_branch(word):
                return False
            if item.type is Kind.CALL:
                target = item.flows_to[0].value
                if target in by_address and target != function.start_address:
                    return False

        # The suffix can also be a separate entry. Scan both words in memory
        # order and protect loads and stores even at the first byte of the body.
        words = {
            item.address + offset: int.from_bytes(item.original_data[offset:offset + 4], self.byteorder)
            for item in by_address.values() for offset in range(0, item.length, 4)
        }
        return not any(access or target != function.start_address
                       for _, target, access in self._constructions(words.items(), words.keys()))

    def _link_is_dead(self, instruction: Instruction) -> bool | None:
        if self.state.lr in instruction.depends_on:
            return False
        if self.state.lr in instruction.modifies:
            return True
        return None

    def _encoded(self, item: Instruction, address: int) -> bytes:
        enc.check_address(address, self.bits)
        if item.length != len(item.original_data) or item.length not in (4, 8):
            raise ValueError("invalid PowerPC instruction length")
        word = enc.instruction_word(item.original_data, self.byteorder)
        if item.length == 8 or word >> 26 == 1:
            self._decode(item.original_data, address)
        if address == item.address:
            return item.original_data
        if item.context_dependent:
            raise ValueError("PowerPC instruction requires its original execution context")
        # Book I §1.10.3 leaves the next sequential address undefined at
        # the top of the address space. ADDPCIS also uses it as an operand.
        if (max(address, item.address) + item.length > self.mask
                and self.fallthrough_target(item) is not None):
            raise ValueError("PowerPC next sequential address is undefined")
        if item.type is Kind.PC_RELATIVE:
            return enc.relocate_data(word, item.address, address, self.bits, self.byteorder)
        if word >> 26 in (16, 18) and item.flows_to:
            target = enc.destination(word, item.address, self.bits)
            return enc.encode(word, address, target, self.bits, wrap=item.type is Kind.BRANCH).to_bytes(4, self.byteorder)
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
        flows = self._decode(data, address)[2].flows_to
        if item.type is Kind.OUTLINE_RESULT_CALL and not targeted and not item.flows_to:
            flows = ()
        return replace(item, address=address, original_data=data, flows_from=[], flows_to=list(flows))

    def relocate_instruction(self, instruction: Instruction, new_base_address: int) -> Instruction:
        data = self._encoded(instruction, new_base_address)
        return self._updated(instruction, data, new_base_address)

    def set_instruction_target(self, instruction: Instruction, new_target_address: Address) -> Instruction:
        if instruction.length != 4 or new_target_address.kind is not AddressKind.ABSOLUTE:
            raise ValueError("expected an absolute PowerPC target")
        word = int.from_bytes(instruction.original_data, self.byteorder)
        encoded = enc.encode(word, instruction.address, new_target_address.value, self.bits)
        return self._updated(instruction, encoded.to_bytes(4, self.byteorder), instruction.address, targeted=True)

    def _may_transfer(self, word: int) -> bool:
        op, xo = word >> 26, word >> 1 & 1023
        return (op in (1, 2, 3, 16, 17, 18)
                or op == 19 and (word & 62 == 4 or xo in (16, 18, 82, 146, 274, 306, 528, 560))
                or op == 31 and xo in (4, 68, 690, 754))

    def _decoded_words(self, binary: Binary, words: Iterable[tuple[int, int]]) -> Iterator[DecodedFlow]:
        for address, word in words:
            try:
                yield self._decode(self._read(binary, address, word), address)[2]
            except ValueError:
                continue

    def decode_range(self, binary: Binary, start: int, end: int) -> Iterator[DecodedFlow | None]:
        words = self._scan_words(binary, start, end, control_only=False)
        for flow in self._decoded_words(binary, words):
            for _ in range(start, flow.address):
                yield None
            yield flow
            start = flow.address + 1
        for _ in range(start, end):
            yield None

    def decode_control_flow_range(self, binary: Binary, start: int, end: int) -> Iterator[DecodedFlow]:
        words = self._scan_words(binary, start, end, control_only=True)
        for flow in self._decoded_words(binary, words):
            if flow.type not in (Kind.ARITHMETIC, Kind.NOP):
                yield flow

    def iter_control_flow_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int]]:
        if not targets:
            return
        words = self._scan_words(binary, start, end, control_only=True, targets=targets)
        for flow in self._decoded_words(binary, words):
            if flow.type in (Kind.ARITHMETIC, Kind.NOP):
                continue
            # A link branch to the next word explicitly targets its continuation.
            if flow.type is Kind.CALL and flow.flows_to[0].value == flow.address + 4 and flow.address + 4 in targets:
                yield flow.address, flow.address + 4
            yield from flow.references(targets)

    def iter_address_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
        *, accessed: set[int] | None = None, memory_references: set[tuple[int, int]] | None = None,
    ) -> Iterator[tuple[int, int]]:
        for source, target, access in self.iter_data_references(binary, start, end, targets):
            if access and accessed is not None:
                accessed.add(target)
            if access and memory_references is not None:
                memory_references.add((source, target))
            yield source, target

    def iter_data_references(
        self, binary: Binary, start: int, end: int, targets: AbstractSet[int],
    ) -> Iterator[tuple[int, int, bool]]:
        """Distinguish memory accesses from materialized addresses."""
        if not targets or start >= end:
            return
        # Finish a split prefix and include one adjacent consumer, which
        # may itself be prefixed. Never carry a base across a hole.
        words = self._scan_words(binary, start, end, control_only=False)
        after = (end + 3) & ~3
        if after - 4 >= start:
            words = chain(words, self._words(binary, after, after + 12))
        yield from self._constructions(words, targets, after)

    def _access_words(self, addresses: set[int], width: int) -> set[int]:
        # Include the exact addresses and every aligned instruction word
        # touched by the access, even when it begins before the window.
        return addresses | {pos & self.mask for base in addresses
                            for pos in range(base & ~3, base + width, 4)}

    def _constructions(
        self, words: Iterable[tuple[int, int]], targets: AbstractSet[int], after: int | None = None,
    ) -> Iterator[tuple[int, int, bool]]:
        # Keep the conservative linear sweep for unknown control flow. Its
        # speculative restores must not feed back into every forward branch.
        linear: dict[int, set[int]] = {}
        overwritten: dict[int, set[int]] = {}
        paths: dict[int, set[int]] = {}
        saved_links: set[int] = set()
        joins: dict[int, dict[int, set[int]]] = {}
        previous = prefix = None
        consumer = after
        for address, word in words:
            if previous != address - 4:
                linear.clear()
                overwritten.clear()
                paths.clear()
                saved_links.clear()
                joins.clear()
                prefix = None
            previous = address
            if address == after and prefix is not None:
                consumer = address + 4
            if consumer is not None and address > consumer + 4:
                break
            op = word >> 26
            incoming = joins.pop(address, None)
            if incoming is not None or op in (16, 18, 19):
                linear.update(overwritten)
                overwritten.clear()
            if incoming is not None:
                _merge_values(paths, incoming, address)
            # A linking branch writes LR on both paths, including the edge
            # to a forward target that may itself start with MFLR.
            if enc.is_link_branch(word):
                linear[_LR] = paths[_LR] = {(address + 4) & self.mask}
                paths.pop(_CALL_LR, None)
            if op in (16, 18):
                target = enc.destination(word, address, self.bits)
                if target > address and (consumer is None or target <= consumer + 4):
                    outgoing = paths.copy()
                    if word & 1:
                        outgoing[_CALL_LR] = outgoing.pop(_LR)
                    if target in joins:
                        _merge_values(joins[target], outgoing, target)
                    else:
                        joins[target] = outgoing
            # Do not invent fallthrough from unconditional jumps or returns.
            indirect = op == 19 and word >> 1 & 1023 in (16, 528, 560)
            if not word & 1 and (op == 18 or (op == 16 or indirect) and word >> 21 & 20 == 20):
                paths.clear()

            hits = set(self._word_references(address, word, prefix, after, consumer, targets,
                                             linear, overwritten=overwritten))
            hits.update(self._word_references(address, word, prefix, after, consumer, targets,
                                              paths, saved_links=saved_links))
            yield from sorted(hits)
            prefix = word if op == 1 else None

    def _word_references(
        self, address: int, word: int, prefix: int | None, after: int | None, consumer: int | None,
        targets: AbstractSet[int], values: dict[int, set[int]], *,
        overwritten: dict[int, set[int]] | None = None, saved_links: set[int] | None = None,
    ) -> Iterator[tuple[int, int, bool]]:
        op, t, a, b = word >> 26, word >> 21 & 31, word >> 16 & 31, word >> 11 & 31
        low = word & 0xFFFF
        if consumer is not None and address > consumer:
            if address != consumer + 4 or prefix is None or not a or a not in values:
                return
        # A prefixed D-form can use the CIA of the prefix. Its suffix
        # can also be entered independently as a word instruction.
        # PNOP allows a suffix that would overwrite a register if
        # entered separately. The prefixed path keeps its old value.
        suffix = prefix is not None
        pnop = prefix == 0x07000000
        alternatives: set[int] = set()
        if prefix is not None and not pnop:
            addresses, width = extended.prefixed_addresses(prefix, word, address - 4, self.mask, values)
            if width:
                addresses = self._access_words(addresses, width)
            else:
                alternatives = addresses
            for result in addresses & targets:
                source = after - 4 if after is not None and address > after else address - 4
                yield source, result, bool(width)
        if consumer is not None and address > consumer:
            return
        source = after - 4 if after is not None and address >= after else address
        if word & 0xFC0007FF == 0x7C0003A6 and a + 32 * b in (8, 9, 815):
            # Branches via LR, CTR and TAR discard the low two bits.
            # An aligned saved return PC may not have been reported yet.
            candidates = values.get(t, set())
            destinations = {v & ~3 for v in candidates if v & 3}
            if saved_links:
                destinations.update(candidates & saved_links)
            for target in destinations & targets:
                yield source, target, False
            if a == 8 and not pnop:  # MTLR replaces the previous link
                values.pop(_LR, None)
                values.pop(_CALL_LR, None)
            return
        read_lr = word & 0xFC1FFFBF == 0x7C0802A6  # MFLR or MFTB with SPR=LR
        shift = self.bits == 64 and word & 0xFC00FFFF == 0x780007C6  # SLDI 32
        if address == consumer:
            if not (op == 1 or read_lr or (op in (24, 25) or shift) and t in values
                    or op == 31 and (b in values or a in values)
                    or a and a in values and (op in (6, 14, 15, 61, 62) or 32 <= op <= 58)):
                return
        move = op == 31 and word >> 1 & 1023 == 444 and t == b
        if saved_links is not None and not suffix:
            # Even with an unknown source these forms replace their destination.
            if (24 <= op <= 29 or move) and t not in values:
                values.pop(a, None)
            if op in (14, 15) and a and a not in values:
                values.pop(t, None)
            # RLDICL (including SRDI) writes all of RA from RS. A shift
            # into a different register can replace a saved PC with a count.
            if self.bits == 64 and word & 0xFC00001C == 0x78000000 and a != t:
                values.pop(a, None)
        if word == enc.NOP and saved_links is not None:
            return
        if read_lr and (_LR in values or _CALL_LR in values):
            # Saving an incoming return PC does not create an independent
            # entry into the caller. Keep it for arithmetic and data accesses.
            dest, results = t, values.get(_LR, set())
            alternatives = values.get(_CALL_LR, set())
            if saved_links is not None:
                saved_links.update(alternatives & targets)
        elif move and t in values:  # mr
            dest, results = a, values[t]
        elif op in (24, 25) and t in values:  # ori / oris
            immediate = low << (16 if op == 25 else 0)
            dest, results = a, {value | immediate for value in values[t]}
        elif shift and t in values:
            dest, results = a, {(value << 32) & self.mask for value in values[t]}
        elif op == 19 and word & 62 == 4:  # addpcis
            dest, results = t, {(address + 4 + enc.data_offset(word)) & self.mask}
        elif op == 31 and (not a or a in values):
            transfer = extended.x_access(word, self.bits == 64)
            if transfer is None:
                return
            width, update = transfer.width, transfer.update
            bases = values[a] if a else {0}
            indexes = values.get(b, set()) if transfer.offset is None else {transfer.offset}
            if len(bases) * len(indexes) > _MAX_ADDRESS_COMBINATIONS:
                raise ValueError(f"too many possible PowerPC index addresses at {address:#x}")
            results = {(base + index) & self.mask for base in bases for index in indexes}
            if transfer.requires_alignment:
                results = {result for result in results if result % transfer.alignment == 0}
            elif transfer.alignment > 1:
                results = {result & -transfer.alignment for result in results}
            if not results:
                return
            dest = None
        elif op in (6, 14, 15) or 32 <= op <= 58 or op in (61, 62):
            bases = {0} if a == 0 else values.get(a, set())
            # Capture the old base before a load such as LD r7,0(r7).
            # A suffix can execute differently on the prefixed path.
            if not suffix and t in values and (32 <= op <= 35 or 40 <= op <= 43 or op == 58 and word & 3 != 3):
                old = values.pop(t)
                if overwritten is not None:
                    overwritten[t] = old
            if self.bits == 64 and op == 15 and t == 2 and a == 12:
                # ADDIS r2,r12 can use the preceding r12 or be entered
                # directly with r12 equal to the ELFv2 global entry.
                bases = bases | {address}
            if not bases:
                return
            if op in (6, 56) or op == 61 and word & 3 == 1:
                low &= ~15  # DQ
            elif op in (57, 58, 61, 62):
                low &= ~3  # DS
            offset = enc.signed(low, 16)
            if op == 15:
                offset <<= 16
            results = {(base + offset) & self.mask for base in bases} if offset else bases
            dest = t if op in (14, 15) else None
            if dest is None:
                width = extended.access_size(word)
                update = (32 <= op <= 55 and op % 2 == 1 and op != 47
                          or op in (58, 62) and word & 3 == 1)
        else:
            return
        if dest is None:
            if update and a:
                # PLWA, for example, leaves RA unchanged even though
                # entering its suffix separately executes LHZU.
                values[a] = results | bases if suffix else results
                if suffix and len(values[a]) > _MAX_ADDRESS_COMBINATIONS:
                    raise ValueError(f"too many possible PowerPC base addresses at {address:#x}")
            results = self._access_words(results, width)
        else:
            if overwritten is not None:
                overwritten.pop(dest, None)
            if pnop:
                alternatives = alternatives | values.get(dest, set())
            values[dest] = results | alternatives if alternatives else results
            # Each independently executable suffix can double the set.
            if alternatives and len(values[dest]) > _MAX_ADDRESS_COMBINATIONS:
                raise ValueError(f"too many possible PowerPC base addresses at {address:#x}")
        for result in results & targets:
            yield source, result, dest is None


class PPC64ISA(PPC32ISA):
    name = "ppc64"
    pointer_size = 8


class PPC64LEISA(PPC64ISA):
    name = "ppc64le"
    byteorder = "little"
