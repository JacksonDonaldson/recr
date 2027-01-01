"""Resolve direct assembly sites and check their displaced windows in the original image."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import chain

from elftools.elf.elffile import ELFFile

from binary.binary import Binary
from binary.elf import ELF, reference_ranges
import codezip
from ir import Address, Function, Instruction, InstructionType
from isa import AArch64ISA, ArmISA, ISA, MIPS32ISA
from isa.powerpc import PPC32ISA
from isa.x86_64 import X86ISA
from parsers.base import ParseResult
from recompiler import patch_arm, patch_riscv, patch_x86, powerpc
from recompiler.assembly_patches import Binding, RESUME, backend
from recompiler.c_source import HOOK_PREFIX
from recompiler.exports import Exports
from recompiler.target import Target
from uplifter import Uplifter


@dataclass(frozen=True)
class Site:
    binding: Binding
    owner: Function
    requested: int
    target: Target
    instructions: tuple[Instruction, ...]

    @property
    def start(self) -> int:
        return self.instructions[0].address

    @property
    def end(self) -> int:
        last = self.instructions[-1]
        return last.address + last.length

    @property
    def original(self) -> bytes:
        return b"".join(insn.original_data for insn in self.instructions)


def _owner(address: int, parsed: ParseResult, exports: Exports) -> Function:
    candidates = [f for f in parsed.functions if f.start_address <= address < f.start_address + f.length]
    if len(candidates) != 1:
        raise ValueError(f"{address:#x} must belong to one contiguous function, found {len(candidates)}")
    owner, = candidates
    lo, hi = owner.start_address, owner.start_address + owner.length
    if not any(s.flags & 1 and s.start <= lo < hi <= s.start + s.size for s in exports.segments):
        raise ValueError("owner is outside file-backed executable memory")
    extra = chain(
        ((f.start_address, f.start_address + f.length) for f in parsed.functions if f is not owner),
        (span for split in parsed.split_functions for span in split.ranges),
        ((start, end) for start, end, _ in parsed.skipped_ranges),
    )
    if parsed.overlay_at(lo, hi) or any(a < hi and lo < b for a, b in extra):
        raise ValueError("owner overlaps another function, skipped range or overlay")
    if any(entry == lo for _, entry in exports.plt_hooks):
        raise ValueError("cannot patch an import stub")
    return owner


def _entry_start(image: Binary, function: Function, target: Target, lifter: Uplifter) -> int:
    entry = function.start_address
    if isinstance(lifter.isa, X86ISA):
        first = function.basic_blocks[0].instructions[0]
        return entry + first.length if lifter.isa.is_landing_pad(first) else entry
    prefix = image.read(entry, min(function.length, 8))
    if target.machine == "EM_AARCH64" and int.from_bytes(prefix[:4], "little") & 0xffffff3f == 0xd503241f:
        return entry + 4  # Retain BTI with its original permitted branch types.
    if target.machine == "EM_RISCV" and "zicfilp" in lifter.isa.extensions.names:
        if int.from_bytes(prefix[:4], "little") & 0xfff == 0x17:
            return entry + 4
    if target.elfv2:
        local = image.ppc64_local_entries.get(entry, 0) if isinstance(image, ELF) else 0
        if powerpc.toc_prologue(prefix, target.byteorder) and local in (0, 8):
            return entry + 8
        if local or int.from_bytes(prefix[:4], target.byteorder) >> 16 == 0x3C4C:
            raise ValueError("unsupported PowerPC64 global entry")
    return entry


def _window(
    image: Binary, function: Function, requested: int, target: Target, lifter: Uplifter,
) -> tuple[Instruction, ...]:
    isa = lifter.isa
    first = _entry_start(image, function, target, lifter)
    start = first if requested == function.start_address else requested
    if start < first or start % target.alignment:
        raise ValueError(f"{start:#x} is misaligned or inside a protected prefix")
    blocks = function.basic_blocks
    starts = {insn.address for block in blocks for insn in block.instructions}
    if start not in starts:
        raise ValueError(f"{start:#x} is not an instruction boundary in {function.name!r}")
    block = next(b for b in blocks if b.instructions[0].address <= start <= b.instructions[-1].address)
    end = start
    displaced = []
    for insn in block.instructions:
        if insn.address < start:
            continue
        if (insn.address != end or insn.context_dependent or insn.type in (
            InstructionType.CALL, InstructionType.CALL_INDIRECT, InstructionType.BRANCH, InstructionType.RET,
        ) or insn.flows_to != [Address.absolute(end + insn.length)]):
            raise ValueError(f"cannot displace control flow or context-dependent instruction at {insn.address:#x}")
        displaced.append(insn)
        end += insn.length
        if end - start >= target.jump_size:
            break
    if end - start < target.jump_size or end not in starts:
        raise ValueError(f"need {target.jump_size} bytes in one basic block and a verified successor")
    if any(lo < end and start < hi for lo, hi in function.alignment_gaps):
        raise ValueError("window overlaps an alignment gap")
    backend(target).validate_window(image, function, tuple(displaced), target, isa)
    return tuple(displaced)


def _entry_reference(image: Binary, isa: ISA, start: int, source: int | None, kind: str) -> bool:
    if kind in ("manifest entry", "thunk", "fallthrough") or kind.startswith("manifest symbol "):
        return True
    if kind.endswith((" jump", " call", "call terminator", "jump terminator")):
        return True
    if kind == "XML memory reference" and source is not None:
        # XML loses the reference kind. Only a decoded direct transfer is conclusive.
        item = isa.disassemble(image, source)
        return (item.type in (InstructionType.BRANCH, InstructionType.CALL)
                and item.flows_to[0] == Address.absolute(start))
    return False


def _elf_targets(image: ELF, target: Target) -> set[int]:
    """Include statically defined text labels omitted by the export and loader."""
    targets = set()
    with open(image.path, "rb") as stream:
        elf = ELFFile(stream)
        if target.machine == "EM_ARM" and codezip._has_arm_unwind(elf):
            raise ValueError("cannot patch ARM ELF with EHABI unwind data")
        table = elf.get_section_by_name(".symtab")
        if table is None:
            return targets
        text = {i for i, section in enumerate(elf.iter_sections()) if section["sh_flags"] & 6 == 6}
        for symbol in table.iter_symbols():
            if symbol["st_shndx"] not in text or not symbol.name:
                continue
            if symbol.name.split(".")[0] in ("$a", "$d", "$t", "$x"):
                continue
            value = symbol["st_value"]
            if target.machine == "EM_ARM" and symbol["st_info"]["type"] == "STT_FUNC":
                value &= ~1
            targets.add(value)
    return targets


def _check_site(image: Binary, parsed: ParseResult, exports: Exports, site: Site, isa: ISA,
                elf_targets: set[int]) -> None:
    start, end = site.start, site.end
    if site.binding.expect is not None and site.original != site.binding.expect:
        raise ValueError(f"expected {site.binding.expect.hex(' ')} at {start:#x}, found {site.original.hex(' ')}")
    if any(a < end and start < b for a, b in parsed.switch_case_ranges):
        raise ValueError("window overlaps a switch case")
    for source, kind in exports.reference_details.get(start, ()):
        if not _entry_reference(image, isa, start, source, kind):
            raise ValueError(f"{kind} may access the first overwritten byte at {start:#x}")
    targets = set(chain(exports.references, exports.local_jumps, *exports.addresses.values()))
    if isinstance(image, ELF):
        if any(seg.virtual_address < end and start < seg.virtual_address + seg.memory_size for seg in image.overlapping_loads):
            raise ValueError("window overlaps shared ELF load bytes")
        coverage = image.unwind_info.coverage
        if coverage is None or any(a < end and start < b for a, b in coverage):
            raise ValueError("unknown or overlapping ELF unwind coverage")
        if any(a < end and start < b for a, b in image.loader_metadata.ranges):
            raise ValueError("window overlaps ELF loader bytes")
        targets.update(image.loader_metadata.targets, elf_targets)
    hit = next((pc for pc in range(start + 1, end) if pc in targets), None)
    if hit is not None:
        raise ValueError(f"symbol or reference at {hit:#x} enters [{start:#x}, {end:#x})")


def _scan(image: Binary, sites: list[Site], lifters: dict[str, Uplifter]) -> None:
    interior = {pc: s for s in sites for pc in range(s.start + 1, s.end)}
    written = {pc: s for s in sites for pc in range(s.start, s.end)}
    for lifter in lifters.values():
        isa = lifter.isa
        for lo, hi in reference_ranges(image):
            pointers = () if isinstance(isa, X86ISA) else isa.iter_pointer_references(image, lo, hi, interior.keys())
            for source, dest in chain(pointers, isa.iter_control_flow_references(image, lo, hi, interior.keys())):
                site = interior[dest]
                raise ValueError(f"{site.binding.label}: reference from {source:#x} enters displaced bytes at {dest:#x}")
            if isinstance(isa, X86ISA):
                patch_x86.check_reads(image, isa, lo, hi, written)
            elif isinstance(isa, (ArmISA, AArch64ISA)):
                patch_arm.check_reads(image, isa, lo, hi, written)
            elif isinstance(isa, MIPS32ISA):
                # Retain the conservative eight-byte span for addresses
                # whose eventual use is unknown. Loads and stores report
                # the individual words they can actually touch.
                address_windows = dict(written)
                for site in sites:
                    for pc in range(max(0, site.start - 7), site.start):
                        address_windows.setdefault(pc, site)
                for source, dest, access in isa.iter_data_references(image, lo, hi, address_windows.keys()):
                    site = (written if access else address_windows).get(dest)
                    if site is not None:
                        kind = "data" if access else "address"
                        raise ValueError(f"{site.binding.label}: {kind} reference from {source:#x} to {dest:#x}")
            elif isinstance(isa, PPC32ISA):
                for source, dest, access in isa.iter_data_references(image, lo, hi, written.keys()):
                    if access or dest in interior:
                        raise ValueError(f"{written[dest].binding.label}: data reference from {source:#x} to {dest:#x}")
            else:
                width = 16 if isa.name.startswith("riscv") else 8
                starts = {pc - i for pc in written for i in range(width) if pc >= i}
                for source, dest in isa.iter_address_references(image, lo, hi, starts):
                    size = width
                    if dest not in written and isa.name.startswith("riscv"):
                        size = patch_riscv.access_width(image, source, 8 * isa.pointer_size)
                    for pc in range(dest, dest + size):
                        if pc in written:
                            label = written[pc].binding.label
                            raise ValueError(f"{label}: address reference from {source:#x} to {dest:#x}")


def resolve(
    bindings: tuple[Binding, ...], image: Binary, parsed: ParseResult, exports: Exports,
    lifters: dict[str, Uplifter], c_entries: set[int],
) -> list[Site]:
    if not bindings:
        return []
    if exports.target.pe_image_base is not None:
        raise ValueError("direct assembly patches require ELF or raw input")
    sites = []
    elf_targets = _elf_targets(image, exports.target) if isinstance(image, ELF) else set()
    lifted = set()
    for binding in bindings:
        try:
            if binding.handler.startswith((HOOK_PREFIX, RESUME)) or binding.continuation in exports.addresses:
                raise ValueError("reserved or conflicting patch symbol")
            if any(s.binding.handler == binding.handler for s in sites):
                raise ValueError("duplicate handler name")
            name = binding.selector
            requested = int(name, 16) if name.lower().startswith("0x") else exports.address(name)
            if name in exports.declarations and name not in exports.functions:
                raise ValueError(f"{name!r} is a data symbol")
            owner = _owner(requested, parsed, exports)
            if owner.start_address in c_entries:
                raise ValueError(f"conflicts with a C hook on {owner.name!r}")
            target = exports.target
            if target.arm_mixed:
                target = replace(target, isa=owner.arm_state or target.isa)
            lifter = lifters[target.isa]
            if owner.start_address not in lifted:
                lifter.uplift_function(owner, require_terminator=True)
                lifted.add(owner.start_address)
            if owner.has_unk_local_reference():
                raise ValueError("owner has unresolved local control flow")
            instructions = _window(image, owner, requested, target, lifter)
            site = Site(binding, owner, requested, target, instructions)
            _check_site(image, parsed, exports, site, lifter.isa, elf_targets)
            for previous in sites:
                if previous.start < site.end and site.start < previous.end:
                    raise ValueError(f"overlaps {previous.binding.label}")
            sites.append(site)
        except ValueError as exc:
            raise ValueError(f"{binding.label}: {exc}") from exc
    _scan(image, sites, lifters)
    return sites
