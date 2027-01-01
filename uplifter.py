"""Lift recovered functions into instructions, basic blocks, and a CFG."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import deque
from collections.abc import Sequence
from functools import partial
from itertools import chain
from typing import AbstractSet

from binary.binary import Binary
from binary.elf import ELF, reference_ranges
from binary.pe import PE
from binary.raw import RawBinary
from ir import (
    Address,
    AddressKind,
    BasicBlock,
    Function,
    Instruction,
    InstructionType,
    Reference,
)
from isa import (
    ISA, AArch64ISA, ARMv7AThumbISA, ArmISA, MIPS32ISA, PPC32ISA, RISCV32ISA, RISCV64ISA, X86_32ISA, X86_64ISA,
    create_isa,
)
from isa.cortex_m3.thumbee import execution_modes, successor_mode
from isa.riscv.call_targets import adjacent_jump_target, indirect_targets, jump_writes_link, linked_branch
from isa.x86_64.isa import AmbiguousNearTransfer


_BLOCK_ENDING_TYPES = frozenset(
    {
        InstructionType.BRANCH,
        InstructionType.RET,
    }
)


class FunctionExtentError(ValueError):
    """The decoded instructions are inconsistent with the declared extent."""

    def __init__(self, message: str, covered_end: int) -> None:
        super().__init__(message)
        self.covered_end = covered_end


class FunctionFallthroughError(FunctionExtentError):
    """The last instruction can continue beyond the declared extent."""

    def __init__(self, function: Function, last: Instruction, target: int) -> None:
        hint = ""
        if last.type in (InstructionType.CALL, InstructionType.CALL_INDIRECT):
            callee = "The callee"
            if last.type is InstructionType.CALL and last.flows_to[0].kind is AddressKind.ABSOLUTE:
                callee += f" at {last.flows_to[0].value:#x}"
            hint = (
                f". {callee} may be non-returning. If so, mark it as No Return in Ghidra and save the program. "
                "Only unconditional direct calls can end a function this way"
            )
        super().__init__(
            f"cannot uplift function {function.name}: last instruction at "
            f"{last.address:#x} falls through to {target:#x} outside the declared extent{hint}",
            last.address + last.length,
        )
        self.target = target


class Uplifter:
    """Turn function locations from an input description into IR."""

    def __init__(self, isa: str, binary: "Binary", *, noreturn_entries: frozenset[int] = frozenset()) -> None:
        self.noreturn_entries = noreturn_entries
        march = getattr(binary, "riscv_march", None)
        if isa.startswith("mips"):
            self.isa: ISA = create_isa(isa, march=getattr(binary, "mips_march", None), fr=getattr(binary, "mips_fr", None))
        else:
            self.isa = create_isa(isa) if march is None else create_isa(isa, march=march)
        self.binary = binary
        self.function_map: dict[Address, Function] = {}
        self.accessed_code: set[int] = set()
        self.self_accessed_entries: set[int] = set()
        self.interior_control_flow: set[Reference] = set()

    def extent_fallthrough(self, last: Instruction) -> int | None:
        """Check a final call against Ghidra without changing decoded flows."""
        if self.noreturn_entries and last.type is InstructionType.CALL:
            callee = last.flows_to[0]
            if (callee.kind is AddressKind.ABSOLUTE and callee.value in self.noreturn_entries
                    and not self.isa.call_may_be_skipped(last)):
                return None
        return self.isa.fallthrough_target(last)

    def uplift_function(
        self, function: Function, *, require_terminator: bool = False,
        body_ranges: tuple[tuple[int, int], ...] = (),
    ) -> None:
        """Disassemble ``function``, recover its flow graph, and index it.

        The whole declared extent is decoded first.  Control flow is then
        recovered by walking ``flows_to`` from the entry point.  A function is
        rejected if an instruction does not decode, an instruction crosses the
        declared end, a flow target lands in the middle of an instruction, or
        decoded bytes other than verified alignment padding are unreachable
        from the entry.

        With ``require_terminator``, reject an extent whose final instruction
        can fall through to code outside the extent.

        An unresolved local flow (for example an indirect switch jump) can hide
        its successors from static recovery.  When a reachable instruction has
        such a flow, the remaining decoded bytes are treated as additional
        entry regions instead of being rejected.  The function keeps its
        :attr:`~ir.AddressKind.UNK_LOCAL` outgoing reference, so passes that
        require a complete CFG can skip it.

        Hook callers can supply the ordered body ranges of a split function.
        A transfer into an omitted range stays at its original address, and
        decoded code beyond the gap can have additional entry regions.
        """
        if function.arm_state and function.arm_state != self.isa.name:
            raise ValueError(f"cannot decode {function.name} in {self.isa.name}, expected {function.arm_state}")
        if function.length <= 0:
            raise ValueError(
                f"cannot uplift function {function.name}: "
                "the function has no bytes"
            )

        start = function.start_address
        end = body_ranges[-1][1] if body_ranges else start + function.length
        instructions = self._decode_linear(function, start, end) if not body_ranges else {
            address: instruction
            for lo, hi in body_ranges
            for address, instruction in self._decode_linear(function, lo, hi).items()
        }
        if start not in instructions:
            raise FunctionExtentError(f"cannot uplift function {function.name}: missing entry at {start:#x}", end)
        if instructions[start].thumb_ee:
            raise ValueError(f"ordinary Thumb entry inside ThumbEE at {start:#x}")
        padding = self._alignment_padding(function, instructions) if function.alignment_gaps else set()
        if require_terminator:
            last = instructions[next(reversed(instructions))]
            target = self.extent_fallthrough(last)
            if target is not None:
                raise FunctionFallthroughError(function, last, target)
        basic_blocks, outgoing_references = self._recover_flow(
            function, instructions, start, end, padding, body_ranges=body_ranges,
        )

        function.basic_blocks = basic_blocks
        function.outgoing_references = outgoing_references
        self.function_map[Address.absolute(start)] = function

    def _alignment_padding(
        self, function: Function, instructions: dict[int, Instruction], *, failed_at: int | None = None,
    ) -> set[int]:
        """Verify padding after context recovery or diagnose a partial decode."""
        preceding = {i.address + i.length: i for i in instructions.values()}
        padding = set()
        for start, end in function.alignment_gaps:
            if failed_at is not None and failed_at < start:
                break
            before = preceding.get(start)
            gap = f"gap [{start:#x}, {end:#x}) in {function.name}"
            if before is None or (end not in instructions and (failed_at is None or end < failed_at)):
                boundary = start if before is None else end
                raise ValueError(f"{gap} cuts through an instruction at {boundary:#x}")
            if self.isa.fallthrough_target(before) is not None:
                raise ValueError(f"instruction at {before.address:#x} falls through into {gap}")
            address = start
            while address < end:
                if address == failed_at:
                    raise ValueError(f"{gap} failed to decode at {address:#x} using {self.isa.name}")
                insn = instructions[address]
                if insn.type is not InstructionType.NOP:
                    raise ValueError(f"{gap} contains a non-NOP instruction at {address:#x} ({insn.type.name})")
                if insn.context_dependent:
                    raise ValueError(f"{gap} contains a context-dependent NOP at {address:#x}")
                padding.add(address)
                address += insn.length
        return padding

    def entries_to_preserve(
        self, preserved_ranges: Sequence[tuple[int, int]], *,
        fallthrough_targets: AbstractSet[int] = frozenset(),
    ) -> frozenset[int]:
        """Preserve functions overlapping or reachable from protected code ranges."""
        if not preserved_ranges and not fallthrough_targets:
            return frozenset()

        functions = self.function_map.values()
        owners = {
            instruction.address: function.start_address
            for function in functions
            for block in function.basic_blocks
            for instruction in block.instructions
        }
        targets = frozenset(owners)
        protected: set[int] = set()
        if fallthrough_targets:
            fallthroughs = sorted(fallthrough_targets)
            for function in functions:
                start = function.start_address
                index = bisect_left(fallthroughs, start)
                if index < len(fallthroughs) and fallthroughs[index] < start + function.length:
                    protected.add(start)
        if preserved_ranges:
            # Merge only for overlap queries. ISA scans need the original boundaries.
            merged: list[tuple[int, int]] = []
            for start, end in sorted(preserved_ranges):
                if merged and start <= merged[-1][1]:
                    lo, hi = merged[-1]
                    merged[-1] = lo, max(hi, end)
                else:
                    merged.append((start, end))
            for function in functions:
                start = function.start_address
                index = bisect_right(merged, start, key=lambda span: span[1])
                if index < len(merged) and merged[index][0] < start + function.length:
                    protected.add(start)
        for start, end in reference_ranges(self.binary, preserved_ranges):
            protected.update(
                owners[target]
                for _, target in chain(
                    self.isa.iter_pointer_references(self.binary, start, end, targets),
                    self.isa.iter_address_references(self.binary, start, end, targets),
                )
            )
            for flow in self.isa.decode_control_flow_range(self.binary, start, end):
                protected.update(
                    owners[target.value] for target in flow.flows_to
                    if target.kind is AddressKind.ABSOLUTE and target.value in owners
                )
        return frozenset(protected)

    def _record_interior_control_flow(self, endings: dict[int, BasicBlock], *, mixed_arm: bool) -> None:
        """Record external transfers separately from speculative whole-image scans.

        The sliding scan can decode operands as branches. Use the lifted CFGs
        and follow known entry points through callers missing from the export.
        """
        functions = sorted(self.function_map.values(), key=lambda f: f.start_address)
        starts = [f.start_address for f in functions]

        def owner(pc: int) -> Function | None:
            i = bisect_right(starts, pc) - 1
            if i >= 0 and pc < starts[i] + functions[i].length:
                return functions[i]
            return None

        if isinstance(self.binary, Binary):
            executable: list[tuple[int, int]] = []
            for region in sorted(self.binary.file_backed_permissions(), key=lambda r: r.start):
                if region.flags & 1:
                    if executable and executable[-1][1] == region.start:
                        executable[-1] = executable[-1][0], region.end
                    else:
                        executable.append((region.start, region.end))
        else:
            executable = sorted((base, base + size) for base, size in self.binary.mapped_ranges())

        def in_code(pc: int, length: int = 1) -> bool:
            i = bisect_right(executable, pc, key=lambda span: span[0]) - 1
            return i >= 0 and pc + length <= executable[i][1]

        # A Thumb transfer reached under IT has a different set of paths
        # from the same instruction reached directly by another caller.
        arm_thumb = isinstance(self.isa, ARMv7AThumbISA) and self.isa.thumb
        listed_ee = {item.address for function in functions for block in function.basic_blocks
                     for item in block.instructions if item.thumb_ee} if arm_thumb or mixed_arm else set()
        pending: list[tuple[int, int, bool]] = []
        if isinstance(self.binary, (ELF, PE)):
            pending.extend((pc, 0, False) for pc in sorted(self.binary.loader_metadata.entry_points))
        elif isinstance(self.binary, RawBinary):
            pending.extend((pc, 0, False) for pc in sorted(self.binary.entry_points))

        if listed_ee:
            for entry, _, _ in pending:
                if entry in listed_ee:
                    raise ValueError(f"ordinary Thumb entry inside ThumbEE at {entry:#x}")

        riscv = isinstance(self.isa, (RISCV32ISA, RISCV64ISA))

        def follow(source: int, target: int, itstate: int = 0, ee: bool = False) -> None:
            if target in listed_ee and not ee:
                raise ValueError(f"Thumb execution enters a ThumbEE instruction at {target:#x}")
            callee = owner(target)
            if arm_thumb and self.isa.enters_arm(self.binary, source, target):
                if callee is None and (mixed_arm or not in_code(target)):
                    return  # Only declared functions have known states in a mixed image.
                if callee is None or callee.arm_state != "armv7a":
                    raise ValueError(f"Thumb BX PC at {source:#x} requires an ARM target at {target:#x}")
            if callee is None:
                pending.append((target, itstate, ee))
                return
            start = callee.start_address
            if target == start or start <= source < start + callee.length:
                return
            ref = Reference(Address.absolute(source), Address.absolute(target))
            self.interior_control_flow.add(ref)
            _append_unique(callee.incoming_references, ref)
            if target in endings:
                endings[target].tail_referenced = True

        def riscv_target(source: int, target: int) -> None:
            # The sliding scan can miss a return PC or an indirect target.
            address = Address.absolute(target)
            entry = self.function_map.get(address)
            if entry is not None:
                _append_unique(entry.incoming_references, Reference(Address.absolute(source), address))
            else:
                follow(source, target)

        for function in functions:
            if function.arm_state and function.arm_state != self.isa.name:
                continue
            end = function.start_address + function.length
            if riscv:
                end &= self.isa.address_mask
            for ref in function.outgoing_references:
                if ref.to.kind is not AddressKind.ABSOLUTE or not in_code(ref.from_.value):
                    continue
                # The CFG retains the continuation even for a final call to
                # a known non-returning function. It need not lead to code.
                if self.noreturn_entries and ref.to.value == end:
                    last = function.basic_blocks[-1].instructions[-1]
                    if (ref.from_.value == last.address and last.type is InstructionType.CALL
                            and last.flows_to[0] != ref.to and self.extent_fallthrough(last) is None):
                        continue
                if riscv and ref.to.value == end:
                    riscv_target(ref.from_.value, end)
                else:
                    follow(ref.from_.value, ref.to.value)

        lengths: dict[int, int] = {}
        jumps: set[int] = set()

        def riscv_pairs(pc: int, length: int, kind: InstructionType, data: bytes | None = None) -> None:
            # Both starts must be known. Either one may be discovered first,
            # including across an extent boundary or address zero.
            lengths[pc] = length
            if kind in (InstructionType.CALL_INDIRECT, InstructionType.BRANCH, InstructionType.RET):
                jumps.add(pc)
            mask = self.isa.address_mask
            if kind is InstructionType.BRANCH and length == 4 and in_code(pc, length):
                # A nonstandard link does not appear in flows_to. The
                # callee can return through it to another unlisted pair.
                word = int.from_bytes(data or self.binary.read(pc, length), "little")
                if jump_writes_link(word):
                    riscv_target(pc, (pc + length) & mask)
            for jump, width in ((pc, 4), (pc, 2), ((pc + length) & mask, length)):
                upper = (jump - width) & mask
                if (jump in jumps and lengths.get(upper) == width
                        and in_code(upper, width) and in_code(jump, lengths[jump])):
                    resolved = adjacent_jump_target(self.binary, jump, lengths[jump], self.isa.xlen, width)
                    if resolved is not None:
                        riscv_target(jump, resolved)

        if riscv:
            for function in functions:
                for block in function.basic_blocks:
                    for item in block.instructions:
                        riscv_pairs(item.address, item.length, item.type, item.original_data)
            # A branch can separate AUIPC from its consumer in file order.
            for call, target in indirect_targets(functions, self.isa.xlen):
                callee = self.function_map.get(Address.absolute(target))
                if callee is None and target in endings:
                    endings[target].tail_referenced = True
                    callee = endings[target].containing_function
                if callee is not None:
                    _append_unique(callee.incoming_references, Reference(
                        Address.absolute(call.address), Address.absolute(target),
                    ))
                if in_code(call.address, call.length):
                    follow(call.address, target)

        # An unlisted ARM caller can switch states. Only the lifted functions
        # have verified decoder assignments in mixed images.
        if mixed_arm:
            return
        visited: set[tuple[int, int]] = set()
        modes: dict[int, bool] = {}
        while pending:
            pc, itstate, ee = pending.pop()
            if arm_thumb and modes.setdefault(pc, ee) != ee:
                raise ValueError(f"conflicting Thumb and ThumbEE paths at {pc:#x}")
            if (pc, itstate) in visited or owner(pc) is not None or not in_code(pc):
                continue
            decoder = self.isa.thumbee if ee else self.isa
            try:
                flow = decoder.decode_flows(self.binary, pc)
            except AmbiguousNearTransfer:
                # A reachable, omitted caller can enter code we would
                # otherwise reclaim. Its instruction boundary is known.
                raise
            except ValueError as exc:
                if ee:
                    raise ValueError(f"invalid or truncated ThumbEE instruction at {pc:#x}: {exc}") from exc
                continue
            if not in_code(pc, flow.length):
                if ee:
                    raise ValueError(f"truncated ThumbEE instruction at {pc:#x}")
                continue
            next_ee = False
            if arm_thumb:
                next_ee = successor_mode(self.binary.read(pc, flow.length), ee, itstate, pc)
                if ee and (flow.type is InstructionType.RET or Address.unknown_local() in flow.flows_to):
                    raise ValueError(f"unresolved ThumbEE successor at {pc:#x}")
            visited.add((pc, itstate))
            # An omitted instruction can consume a whole listed function
            # as operand bytes. Protect every entry it fetches, even when
            # neither its start nor its successor is in that function.
            first = bisect_right(starts, pc)
            for i in range(first, bisect_left(starts, pc + flow.length, lo=first)):
                self.accessed_code.add(starts[i])
                _append_unique(functions[i].incoming_references, Reference(
                    Address.absolute(pc), Address.absolute(starts[i]),
                ))
            next_itstate = 0
            if isinstance(self.isa, ArmISA) and self.isa.thumb:
                flow, next_itstate = decoder.apply_flow_context(self.binary, flow, itstate)
            if riscv:
                riscv_pairs(pc, flow.length, flow.type)
            for index, target in enumerate(flow.flows_to):
                if target.kind is not AddressKind.ABSOLUTE:
                    continue
                if (index and flow.type is InstructionType.CALL
                        and flow.flows_to[0].value in self.noreturn_entries):
                    raw = self.binary.read(pc, flow.length)
                    if isinstance(self.isa, ArmISA):
                        may_skip = self.isa.predicated_call(raw, itstate)
                    else:
                        may_skip = self.isa.call_may_be_skipped(Instruction(raw, flow.type, flow.length, pc))
                    if not may_skip:
                        continue
                # The sliding scan skips call continuations and ordinary
                # fallthroughs. Here a known execution path reaches the
                # entry, where the walk stops and the lifted CFG takes over.
                if next_ee and (owner(target.value) is not None or not in_code(target.value)):
                    raise ValueError(f"ThumbEE execution leaves unlisted code at {target.value:#x}")
                if next_itstate and owner(target.value) is not None:
                    raise ValueError(f"execution enters a listed function inside a Thumb IT block at {target.value:#x}")
                entry = self.function_map.get(target)
                if entry is not None:
                    _append_unique(entry.incoming_references, Reference(Address.absolute(pc), target))
                if entry is None or arm_thumb:
                    follow(pc, target.value, next_itstate, next_ee)

    def build_xrefs(
        self, *, include_interior: bool = False, include_interior_pointers: bool = False,
        thumb_entries: AbstractSet[int] = frozenset(), arm_decoder: ISA | None = None,
    ) -> None:
        """Recover cross-references across the full binary.

        This runs after every function has been uplifted.  It scans mapped
        memory rather than trusting the input function list, which may be
        incomplete: both pointer-sized values and successfully decoded
        instructions are checked for references to known function entries.

        Only control flow is decoded here, not state effects, because the
        scan visits every byte of mapped memory.
        """
        if not self.function_map:
            return

        entries = {
            key.value: (key, function.incoming_references)
            for key, function in self.function_map.items()
            if key.kind is AddressKind.ABSOLUTE
        }
        entry_targets = frozenset(entries)
        if isinstance(self.isa, (RISCV32ISA, RISCV64ISA)):
            # A debugger reads adjacent instruction bytes, even when its
            # EBREAK belongs to a function absent from the export.
            for function in self.function_map.values():
                start = function.start_address
                for source, target in self.isa.semihosting_references(self.binary, start, start + function.length):
                    self.accessed_code.add(target)
                    ref = Reference(Address.absolute(source), Address.absolute(target))
                    _append_unique(function.incoming_references, ref)
        interior_owners = {}
        literal_halves: dict[int, Function] = {}
        if include_interior or include_interior_pointers or self.isa.track_interior_references:
            for function in self.function_map.values():
                for block in function.basic_blocks:
                    for instruction in block.instructions:
                        # MIPS slots and PowerPC suffixes can have separate entries.
                        starts = (instruction.address,)
                        if isinstance(self.isa, (MIPS32ISA, PPC32ISA)) and instruction.length == 8:
                            starts = (instruction.address, instruction.address + 4)
                        # A Thumb alternate entry can start in the second half of a wide instruction.
                        elif arm_decoder is not None and instruction.length == 4:
                            starts = (instruction.address, instruction.address + 2)
                        elif isinstance(self.isa, ArmISA) and instruction.length == 4:
                            # A literal can read the high halfword even when
                            # the export allows no instruction to start there.
                            literal_halves[instruction.address + 2] = function
                        for address in starts:
                            if address not in entries:
                                entries[address] = Address.absolute(address), function.incoming_references
                                interior_owners[address] = function
        targets = frozenset(entries)
        # ELF loader metadata covers rebased pointers into function bodies.
        # Searching the raw image for those small offsets finds unrelated data.
        pointer_targets = targets if include_interior_pointers or self.isa.track_interior_references else entry_targets
        address_references = self.isa.iter_address_references
        memory_references: set[tuple[int, int]] = set()
        if isinstance(self.isa, (AArch64ISA, ArmISA, MIPS32ISA, PPC32ISA)):
            # A local load observes an instruction even when a second
            # instruction in the function merely computes its address.
            address_references = partial(self.isa.iter_address_references, memory_references=memory_references)
        if isinstance(self.isa, ArmISA) and self.isa.thumb:
            functions = tuple(f for f in self.function_map.values() if not f.arm_state or f.arm_state == self.isa.name)
            possible_entries = entry_targets.union(thumb_entries)
            if isinstance(self.binary, RawBinary):
                possible_entries = possible_entries.union(pc & ~1 for pc in self.binary.entry_points)
            inputs, excluded = self.isa.thumb_reference_context(
                self.binary, functions, possible_entries, arm_decoder=arm_decoder,
            )
            address_references = partial(address_references, movt_inputs=inputs, excluded_literals=excluded)
        # Some targets scan only function entries for removal. Tail sharing
        # must also respect alternate entries and code read as data, including
        # offsets within an instruction. Keep these extra hits out of the
        # independent function-removal and call-placement decisions.
        endings: dict[int, BasicBlock] = {}
        if isinstance(self.isa, (X86_32ISA, X86_64ISA, RISCV32ISA, RISCV64ISA)):
            for function in self.function_map.values():
                for block in function.basic_blocks:
                    bounds = self.isa.outline_tail(block)
                    if bounds is None:
                        continue
                    first = block.instructions[bounds[0]]
                    last = block.instructions[-1]
                    for pc in range(first.address, last.address + last.length):
                        endings[pc] = block
        scan_targets = targets.union(endings) if endings else targets
        address_targets = scan_targets.union(literal_halves) if literal_halves else scan_targets
        scan_pointers = scan_targets if pointer_targets is targets else pointer_targets.union(endings)
        raw_rip = isinstance(self.isa, X86_64ISA) and isinstance(self.binary, RawBinary)
        seen: dict[int, set[Reference]] = {}
        for start, end in sorted(reference_ranges(self.binary)):
            scans = [
                (self.isa.iter_pointer_references, pointer_targets, scan_pointers, False),
                (address_references, targets, address_targets, False),
                (self.isa.iter_control_flow_references, targets, scan_targets, True),
            ]
            if raw_rip and endings:
                scans.append((self.isa.iter_rip_references, frozenset(), endings.keys(), False))
            for scan, regular, search, control in scans:
                for address, target in scan(self.binary, start, end, search):
                    block = endings.get(target)
                    if block is not None:
                        owner = block.containing_function
                        local = owner.start_address <= address < owner.start_address + owner.length
                        # An entry jump preserves calls to the entry, but
                        # even the first byte can be loaded as data.
                        if not control or (not local and target != owner.start_address):
                            block.tail_referenced = True
                    access = scan is address_references and (address, target) in memory_references
                    if access:
                        self.accessed_code.add(target)
                    if target not in regular:
                        if access and target in literal_halves:
                            ref = Reference(Address.absolute(address), Address.absolute(target))
                            _append_unique(literal_halves[target].incoming_references, ref)
                        continue
                    owner = interior_owners.get(target)
                    if owner is not None and owner.start_address <= address < owner.start_address + owner.length:
                        if not access:
                            continue
                        if isinstance(self.isa, MIPS32ISA):
                            # A local data access pins a surviving body, but
                            # cannot make its own function reachable.
                            self.self_accessed_entries.add(owner.start_address)
                            continue
                    destination, references = entries[target]
                    known = seen.get(target)
                    if known is None:
                        known = seen[target] = set(references)
                    reference = Reference(Address.absolute(address), destination)
                    if reference not in known:
                        known.add(reference)
                        references.append(reference)

        self._record_interior_control_flow(endings, mixed_arm=arm_decoder is not None)

    def _decode_linear(
        self, function: Function, start: int, end: int
    ) -> dict[int, Instruction]:
        """Decode every instruction in ``[start, end)`` into an address map."""
        instructions: dict[int, Instruction] = {}
        address = start

        ee_addresses = set()
        if isinstance(self.isa, ARMv7AThumbISA) and self.isa.thumb:
            ee_addresses = execution_modes(self.isa, self.binary, start, end, function.alignment_gaps)
        while address < end:
            try:
                decoder = self.isa.thumbee if address in ee_addresses else self.isa
                instruction = decoder.disassemble(self.binary, address)
            except ValueError as exc:
                # A later decode error must not mask an earlier bad gap.
                if function.alignment_gaps:
                    self._alignment_padding(function, instructions, failed_at=address)
                raise ValueError(
                    f"cannot uplift function {function.name}: failed to decode instruction at {address:#x} "
                    f"in extent [{start:#x}, {end:#x}) using {self.isa.name}. {exc}"
                ) from exc

            if instruction.address != address:
                raise ValueError(
                    f"cannot uplift function {function.name}: decoder returned "
                    f"address {instruction.address:#x} for instruction at "
                    f"{address:#x}"
                )
            if instruction.length <= 0:
                raise ValueError(
                    f"cannot uplift function {function.name}: instruction at "
                    f"{address:#x} has non-positive length"
                )
            if address + instruction.length > end:
                if function.alignment_gaps:
                    self._alignment_padding(function, instructions, failed_at=address)
                raise FunctionExtentError(
                    f"cannot uplift function {function.name}: instruction at "
                    f"{address:#x} extends past the function end {end:#x}. "
                    f"The {instruction.length}-byte instruction ends at {address + instruction.length:#x} (exclusive)",
                    address + instruction.length,
                )

            instructions[address] = instruction
            address += instruction.length

        try:
            self.isa.apply_decode_context(tuple(instructions.values()))
        except ValueError as exc:
            raise FunctionExtentError(f"cannot uplift function {function.name}: {exc}", end) from exc
        return instructions

    def _recover_flow(
        self,
        function: Function,
        instructions: dict[int, Instruction],
        start: int,
        end: int,
        padding: set[int],
        *, body_ranges: tuple[tuple[int, int], ...] = (),
    ) -> tuple[list[BasicBlock], list[Reference]]:
        """Recover predecessors, outgoing references, and basic blocks."""
        outgoing_references: dict[Reference, None] = {}
        leaders = {start}
        visited: set[int] = set()
        pending = deque([start])
        riscv = isinstance(self.isa, (RISCV32ISA, RISCV64ISA))
        accepted_unknown_local = False
        possible_entries = None

        while pending or accepted_unknown_local or body_ranges:
            if not pending:
                if possible_entries is None:
                    possible_entries = iter(sorted(instructions))
                next_root = next(
                    (
                        address
                        for address in possible_entries
                        if address not in visited
                    ),
                    None,
                )
                if next_root is None:
                    break

                # An unresolved local jump can reach any of these bytes.  The
                # earliest unvisited instruction has no unvisited predecessor,
                # so it starts a region; walk from there to recover its internal
                # edges and keep its basic blocks maximal.
                leaders.add(next_root)
                pending.append(next_root)

            address = pending.popleft()
            if address in visited:
                continue

            instruction = instructions[address]
            visited.add(address)
            source = Address.absolute(address)

            # Retain an independent return region without adding an
            # unproven successor or predecessor to the raw branch.
            if riscv and linked_branch(instruction):
                resume = (address + instruction.length) & self.isa.address_mask
                if resume in instructions and resume not in visited:
                    pending.append(resume)

            # Each source is visited once, so only repeated targets of this
            # instruction can add the same predecessor twice.
            seen_targets: set[int] = set()
            for target in instruction.flows_to:
                if target.kind is not AddressKind.ABSOLUTE:
                    if target.kind is AddressKind.UNK_LOCAL:
                        accepted_unknown_local = True
                    outgoing_references[Reference(source, target)] = None
                    continue

                target_address = target.value
                if target_address in seen_targets:
                    continue
                seen_targets.add(target_address)
                if body_ranges:
                    internal = target_address in instructions or any(lo <= target_address < hi for lo, hi in body_ranges)
                else:
                    internal = start <= target_address < end
                if not internal:
                    outgoing_references[Reference(source, target)] = None
                    continue

                if target_address not in instructions:
                    raise ValueError(
                        f"cannot uplift function {function.name}: instruction "
                        f"at {address:#x} flows to {target_address:#x}, which "
                        "is not an instruction boundary"
                    )

                if (instruction.length == 2 and isinstance(self.isa, ARMv7AThumbISA) and self.isa.thumb
                        and self.isa.enters_arm(self.binary, address, target_address)):
                    raise ValueError(f"Thumb BX PC at {address:#x} enters ARM inside a Thumb function")
                if body_ranges and instructions[target_address].thumb_ee and not successor_mode(
                    instruction.original_data, instruction.thumb_ee, 0, address,
                ):
                    raise ValueError(f"ordinary Thumb path enters ThumbEE at {target_address:#x}")

                # Sequential fallthrough does not start a new block.  A
                # branch's fallthrough is handled by splitting after the
                # branch itself.
                if target_address != instruction.address + instruction.length:
                    leaders.add(target_address)

                instructions[target_address].flows_from.append(source)
                if target_address not in visited:
                    pending.append(target_address)

        # Only connect skipped NOPs after walking the actual control flow.
        # Starting the walk at a gap could hide unreachable code after it.
        for address in padding - visited:
            successor = instructions[address + instructions[address].length]
            successor.flows_from.append(Address.absolute(address))
            visited.add(address)
        if len(visited) != len(instructions):
            unreachable = set(instructions) - visited
            raise FunctionExtentError(
                f"cannot uplift function {function.name}: "
                f"{len(unreachable)} decoded instruction(s) are unreachable "
                f"from entry {start:#x} (first at {min(unreachable):#x})",
                end,
            )

        return (
            self._build_basic_blocks(function, instructions, leaders),
            list(outgoing_references),
        )

    @staticmethod
    def _build_basic_blocks(
        function: Function,
        instructions: dict[int, Instruction],
        leaders: set[int],
    ) -> list[BasicBlock]:
        """Group instructions into maximal straight-line basic blocks."""
        basic_blocks: list[BasicBlock] = []
        current_block: BasicBlock | None = None
        previous: Instruction | None = None

        for address in sorted(instructions):
            instruction = instructions[address]
            starts_new_block = current_block is None
            if not starts_new_block:
                assert previous is not None
                starts_new_block = (
                    address in leaders
                    or previous.type in _BLOCK_ENDING_TYPES
                    or address != previous.address + previous.length
                )

            if starts_new_block:
                current_block = BasicBlock(
                    start_location=Address.absolute(address),
                    containing_function=function,
                )
                basic_blocks.append(current_block)

            current_block.instructions.append(instruction)
            previous = instruction

        return basic_blocks


def _append_unique(references: list[Reference], reference: Reference) -> None:
    """Append ``reference`` unless an equal reference is already present."""
    if reference not in references:
        references.append(reference)
