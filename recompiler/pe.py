"""Keep Windows unwind and base relocation tables valid after placement."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from struct import pack

from capstone import CS_ARCH_X86, CS_GRP_CALL, CS_GRP_JUMP, CS_MODE_32, CS_MODE_64, Cs
from capstone.x86 import X86_OP_IMM, X86_OP_MEM, X86_REG_INVALID, X86_REG_RIP

from binary.pe import (
    EXCEPTION, GUARD_EXPORT_INFO, GUARD_FUNCTION_TABLE, GUARD_IAT_TABLE, RELOC, RUNTIME_FUNCTION, PE,
)
from ir import Instruction, InstructionType, StateSpaceKind
from recompiler import coff
from recompiler.placement import Fragment, Object, Space


def import_tail_jump(image: PE, instruction: Instruction) -> bool:
    """Recognize a stack-neutral jump through a loader-managed IAT slot."""
    raw = instruction.original_data
    if image.bits != 64 or instruction.type is not InstructionType.BRANCH or len(raw) != 6 or raw[:2] != b"\xff\x25":
        return False
    slot = instruction.address + 6 + int.from_bytes(raw[2:], "little", signed=True)
    return any(slot in slots for slots in image.imports[0].values())


def trampoline_unwind(image: PE, entry: int, instructions: Sequence[Instruction]) -> bytes:
    """Describe the prefix of the original prologue that runs in a trampoline."""
    base = image.image_base
    start = instructions[0].address
    end = instructions[-1].address + instructions[-1].length
    runtime = [
        (begin, finish, unwind) for begin, finish, unwind in image.runtime_functions
        if base + begin < end and entry < base + finish
    ]
    if any(item.type in (InstructionType.BRANCH, InstructionType.CALL, InstructionType.CALL_INDIRECT)
           for item in instructions):
        if not runtime and len(instructions) == 1 and import_tail_jump(image, instructions[0]):
            return b""
        raise ValueError("cannot move Windows control flow into a trampoline")

    stack = "ESP" if image.bits == 32 else "RSP"

    def modifies_stack(after: int, frame: str = "") -> bool:
        return any(item.address >= after and any(
            state.kind == StateSpaceKind.REGISTER and state.name in (stack, frame)
            for state in item.modifies
        ) for item in instructions)

    for begin, finish, unwind in runtime:
        if base + begin != entry or end > base + finish:
            raise ValueError("entry window overlaps a different Windows runtime function")
        version_flags, prolog, count, frame = image.read(base + unwind, 4)
        if version_flags & 7 != 1 or version_flags >> 3 & ~3:
            raise ValueError("cannot relocate a Windows prologue with unsupported or chained unwind metadata")
        if version_flags >> 3 and end > entry + prolog:
            raise ValueError("entry window extends beyond a Windows prologue with an exception handler")
        frame_name = ("", "RCX", "RDX", "RBX", "RSP", "RBP", "RSI", "RDI",
                      "R8", "R9", "R10", "R11", "R12", "R13", "R14", "R15")[frame & 15]
        if modifies_stack(entry + prolog, frame_name):
            raise ValueError("cannot move a Windows stack adjustment beyond the prologue")
        raw = image.read(base + unwind + 4, 2 * count)
        slots = bytearray()
        previous = prolog
        has_frame = False
        boundaries = {item.address + item.length - entry for item in instructions}
        cursor = 0
        while cursor < count:
            offset, code = raw[2 * cursor:2 * cursor + 2]
            operation, info = code & 15, code >> 4
            widths = {0: 1, 1: 2 if info == 0 else 3, 2: 1, 3: 1, 4: 2, 5: 3, 8: 2, 9: 3}
            width = widths.get(operation)
            if width is None or (operation == 1 and info > 1) or cursor + width > count or offset > previous:
                raise ValueError("unsupported or malformed Windows unwind operation")
            if start - entry < offset <= end - entry:
                if offset not in boundaries:
                    raise ValueError("Windows unwind operation ends inside a relocated instruction")
                slots.extend((offset, code))
                slots.extend(raw[2 * (cursor + 1):2 * (cursor + width)])
                has_frame |= operation == 3
            elif offset <= start - entry:
                raise ValueError("entry window skips a Windows unwind operation")
            previous = offset
            cursor += width
        if not slots:
            return b""
        # Include the jump to the original body in the synthetic prologue.
        # The unwinder must apply these slots when RIP is on that jump.
        header = bytes((1, end - entry + 5, len(slots) // 2, frame if has_frame else 0))
        return header + slots + bytes(-len(slots) % 4)

    if modifies_stack(start):
        raise ValueError("cannot move a Windows stack adjustment without unwind metadata")
    return b""


def cfg_references(
    image: PE, extension: Object, trampolines: Sequence[Fragment],
) -> tuple[set[int], set[int]]:
    """Check indirect transfers and identify address-taken functions and IAT slots."""
    guard = image.guard_cf
    if guard is None:
        return set(), set()
    base = image.image_base
    function_addresses = set()
    for symbol in extension.function_symbols:
        section = extension.sections[symbol.section]
        if not 0 <= symbol.offset < len(section.data):
            raise ValueError(f"CFG function {symbol.name!r} is outside executable bytes in {section.name}")
        function_addresses.add(section.address(symbol.offset))
    trampoline_addresses = {fragment.address for fragment in trampolines}
    function_addresses.update(trampoline_addresses)
    iat = {address for slots in image.imports[0].values() for address in slots}
    iat.update(base + rva for rva in guard.iat_entries)
    allowed_slots = iat | ({guard.dispatch} if guard.dispatch else set())
    executable = image.executable_file_ranges()
    placed = [(fragment.address, fragment.address + len(fragment.data))
              for section in extension.sections.values() for fragment in section.fragments]
    targets, imports = set(), set()

    def reference(address: int, location: int) -> None:
        if address in function_addresses:
            if address % 16:
                raise ValueError(f"CFG target at {address:#x} needs 16-byte alignment (reference at {location:#x})")
            targets.add(address - base)
        elif address in iat:
            imports.add(address - base)
        elif (any(lo <= address < hi for lo, hi in executable)
              and not any(lo <= address < hi for lo, hi in placed)):
            entry = guard.function_entries.get(address - base)
            if entry is None or any(entry):
                raise ValueError(f"extension takes the address of a missing or suppressed CFG target at {address:#x}")

    decoder = Cs(CS_ARCH_X86, CS_MODE_32 if image.bits == 32 else CS_MODE_64)
    decoder.detail = True
    instruction_entries = set(trampoline_addresses)
    for section in extension.sections.values():
        if section.name.startswith((".pdata", ".xdata")):
            continue
        direct_sites = set()
        if section.flags & 4:
            fragment, = section.fragments
            end = fragment.address
            for instruction in decoder.disasm(bytes(fragment.data), fragment.address):
                if instruction.address in function_addresses:
                    instruction_entries.add(instruction.address)
                end = instruction.address + instruction.size
                control = instruction.group(CS_GRP_CALL) or instruction.group(CS_GRP_JUMP)
                if not instruction.operands:
                    continue
                operand = instruction.operands[0]
                if control and operand.type == X86_OP_IMM:
                    direct_sites.add(instruction.address + instruction.imm_offset)
                    continue
                rip_targets = [
                    end + operand.mem.disp for operand in instruction.operands
                    if operand.type == X86_OP_MEM and operand.mem.base == X86_REG_RIP
                ]
                if control:
                    if (operand.type != X86_OP_MEM or operand.mem.segment != X86_REG_INVALID
                            or len(rip_targets) != 1 or rip_targets[0] not in allowed_slots):
                        raise ValueError(f"unguarded indirect transfer in {section.name} at {instruction.address:#x}")
                    direct_sites.add(instruction.address + instruction.disp_offset)
                else:
                    for address in rip_targets:
                        reference(address, instruction.address)
            if any(fragment.data[end - fragment.address:]):
                raise ValueError(f"cannot verify CFG for undecodable code in {section.name} at {end:#x}")
        for relocation in section.relocations:
            location = section.address(relocation.offset)
            if location in direct_sites:
                continue
            kind = relocation.kind
            width, relative = coff.relocation_format(kind)
            value = section.read_word(location, width)
            if relative:
                if value & 0x80000000:
                    value -= 1 << 32
                value += location + width + kind - coff.REL32
            elif kind == coff.ADDR32NB:
                value += base
            reference(value, location)
    invalid = targets - {address - base for address in instruction_entries}
    if invalid:
        raise ValueError(f"CFG target at RVA {min(invalid):#x} is not at a decoded instruction boundary")
    return targets, imports



def metadata_fragments(
    image: PE, extension: Object, space: Space, trampolines: list[tuple[Fragment, bytes]],
    cfg_targets: set[int], cfg_imports: set[int],
) -> tuple[list[Fragment], list[Fragment]]:
    """Build sorted loader tables in reclaimed space and redirect their directories."""
    base = image.image_base
    tables = []
    headers = []

    def store(data: bytes | bytearray, label: str, *, readonly: bool = False) -> int:
        candidate = next(
            ((index, address) for index, address in space.candidates(len(data), 4, 4)
             if not readonly or not space.ranges[index].flags & 2),
            None,
        )
        if candidate is not None:
            region = space.take(*candidate, len(data))
        elif space.growth is not None:
            region = space.growth.allocate(len(data), 4, 4)
        else:
            permissions = "read-only" if readonly else "readable"
            raise ValueError(f"insufficient {permissions} cleared space for PE {label} ({len(data)} contiguous bytes)")
        tables.append(Fragment(region.start, bytearray(data), permissions=region.flags))
        return region.start - base

    def directory(index: int, data: bytes | bytearray, label: str) -> None:
        rva = store(data, label)
        headers.append(Fragment(image.directory_address(index), bytearray(pack("<II", rva, len(data)))))

    unwind_regions = [(fragment.address - base, fragment.data)
                      for section in extension.sections.values() if section.name.startswith(".xdata")
                      for fragment in section.fragments]
    records = []
    for section in extension.sections.values():
        if not section.name.startswith(".pdata"):
            continue
        if image.bits == 32:
            raise ValueError("unsupported PE32 extension runtime function table")
        data = section.fragments[0].data
        if len(data) % RUNTIME_FUNCTION.size:
            raise ValueError(f"invalid extension runtime function table {section.name}")
        for start, end, unwind in RUNTIME_FUNCTION.iter_unpack(data):
            if not any(
                fragment.address <= base + start < base + end <= fragment.address + len(fragment.data)
                for executable in extension.sections.values() if executable.flags & 4
                for fragment in executable.fragments
            ) or unwind % 4:
                raise ValueError(f"invalid extension runtime function at RVA {start:#x}")
            for address, info in unwind_regions:
                if address <= unwind <= address + len(info) - 4:
                    version, _, count, _ = info[unwind - address:unwind - address + 4]
                    if version != 1 or unwind - address + 4 + ((count + 1) & ~1) * 2 > len(info):
                        raise ValueError("unsupported or truncated extension unwind information")
                    break
            else:
                raise ValueError(f"extension unwind information at RVA {unwind:#x} is outside .xdata")
            records.append((start, end, unwind))
    for fragment, info in trampolines:
        if info:
            start = fragment.address - base
            records.append((start, start + len(fragment.data), store(info, "trampoline unwind information")))
    if records:
        records.extend(image.runtime_functions)
        records.sort()
        if any(left[1] > right[0] for left, right in zip(records, records[1:])):
            raise ValueError("overlapping PE runtime function records after extension placement")
        directory(EXCEPTION, b"".join(RUNTIME_FUNCTION.pack(*entry) for entry in records), "exception table")

    cfg_slots = set()
    guard = image.guard_cf
    if guard is not None:
        if image.requires_new_sections and (cfg_targets or cfg_imports):
            raise ValueError("this PE image does not support adding CFG targets or IAT entries")

        def rewrite_guard_table(offset: int, existing: dict[int, bytes], additions: set[int], label: str) -> None:
            if not additions.difference(existing):
                return
            entries = existing | dict.fromkeys(additions.difference(existing), bytes(guard.extra_bytes))
            table = b"".join(pack("<I", rva) + extra for rva, extra in sorted(entries.items()))
            rva = store(table, label, readonly=True)
            address = guard.address + offset
            headers.append(Fragment(address, bytearray(pack("<QQ", base + rva, len(entries)))))
            cfg_slots.add(address - base)

        rewrite_guard_table(GUARD_FUNCTION_TABLE, guard.function_entries, cfg_targets, "CFG function table")
        if guard.flags & GUARD_EXPORT_INFO:
            rewrite_guard_table(GUARD_IAT_TABLE, guard.iat_entries, cfg_imports, "CFG address-taken IAT table")

    if image.position_independent:
        sites = cfg_slots | {
            section.address(relocation.offset) - base
            for section in extension.sections.values() for relocation in section.relocations
            if relocation.kind == (coff.ADDR32 if image.bits == 32 else coff.ADDR64)
            and relocation.symbol.section != "SHN_ABS"
        }
        if sites:
            relocations = image.base_relocations | dict.fromkeys(sites, 3 if image.bits == 32 else 10)
            pages = defaultdict(list)
            for rva, kind in sorted(relocations.items()):
                page, offset = divmod(rva, 4096)
                pages[page].append(kind << 12 | offset)
            data = bytearray()
            for page, items in pages.items():
                if len(items) % 2:
                    items.append(0)
                data.extend(pack("<II", page * 4096, 8 + len(items) * 2))
                data.extend(pack(f"<{len(items)}H", *items))
            directory(RELOC, data, "base relocation table")
    return tables, headers
