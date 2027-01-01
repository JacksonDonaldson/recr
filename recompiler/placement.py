"""Place a compiled extension into file-backed codezip receipt ranges."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from elftools.elf.elffile import ELFFile
from elftools.elf.enums import ENUM_RELOC_TYPE_i386, ENUM_RELOC_TYPE_x64
from elftools.elf.relocation import RelocationSection

from binary.permissions import PermissionRange, format_permissions
from ir import Address, AddressKind, Instruction, InstructionType, JumpRange
from isa.isa import ISA
from isa.riscv.encoding import UPPER, relocation_immediate
from isa.x86_64 import X86_64ISA, X86ISA
from recompiler import aarch64, arm, coff, mips, powerpc, powerpc_elfv1, riscv
from recompiler.growth import Growth
from recompiler.target import PPC_MACHINES, X86_64, LoadTimeRelocationError, Target


_I386_RELOCATION_NAMES = {value: name for name, value in ENUM_RELOC_TYPE_i386.items()}
_I386_RELOCATION_FORMATS = {1: (4, False, False), 2: (4, False, True), 4: (4, False, True)}
_I386_RELOCATION_MASK = (1 << 32) - 1

_X86_RELOCATION_NAMES = {value: name for name, value in ENUM_RELOC_TYPE_x64.items()}
# R_X86_64_64, PC32, PLT32, 32, 32S, and PC64.
_X86_RELOCATION_FORMATS = {
    1: (8, False, False), 2: (4, True, True), 4: (4, True, True),
    10: (4, False, False), 11: (4, True, False), 24: (8, True, True),
}


@dataclass(frozen=True)
class Symbol:
    name: str
    section: int | str
    offset: int
    thumb: bool = False
    section_symbol: bool = False


@dataclass(frozen=True)
class Relocation:
    offset: int
    kind: int
    symbol: Symbol
    addend: int

    def fixed_value(self, imports: dict[str, int]) -> int | None:
        if self.symbol.section == "SHN_ABS":
            return self.symbol.offset + self.addend
        if self.symbol.section == "SHN_UNDEF" and self.symbol.name in imports:
            return imports[self.symbol.name] + self.addend
        return None

    def describe(self, section: Section, kind: str, sections: dict[int, Section] | None = None) -> str:
        symbol = self.symbol
        if symbol.name:
            name = f"symbol {symbol.name!r}"
        elif sections and isinstance(symbol.section, int) and symbol.section in sections:
            name = f"section {sections[symbol.section].name} at offset {symbol.offset:#x}"
        else:
            name = f"section {symbol.section} at offset {symbol.offset:#x}"
        addend = f" (addend {self.addend:+#x})" if self.addend else ""
        return f"{kind} at {section.name}+{self.offset:#x} for {name}{addend}"


@dataclass
class Section:
    name: str
    data: bytes
    flags: int
    alignment: int
    relocations: list[Relocation] = field(default_factory=list)
    fragments: list[Fragment] = field(default_factory=list)
    instruction_addresses: dict[int, int] = field(default_factory=dict)
    pc_bias: dict[int, int] = field(default_factory=dict)
    promoted_branches: dict[int, int] = field(default_factory=dict)
    arm_thumb: bool | None = None
    # Section-relative entry offset to forbidden absolute jump destinations.
    excluded_entries: dict[int, frozenset[int]] = field(default_factory=dict)
    # ELF rel32 fields belonging to direct CALLs in split x86-64 code.
    split_call_fields: set[int] = field(default_factory=set)
    # A connected RISC-V section can leave compressed fetch disabled.
    word_fetch: bool = False

    @property
    def excluded_starts(self) -> frozenset[int]:
        return frozenset(address - offset for offset, sites in self.excluded_entries.items() for address in sites)

    @property
    def permissions(self) -> int:
        return 4 | (2 if self.flags & 1 else 0) | (1 if self.flags & 4 else 0)

    def placement_alignment(self, target: Target) -> int:
        if not self.flags & 4:
            return self.alignment
        if target.compressed and (self.word_fetch or riscv.misa_writes(self.data)):
            return max(self.alignment, 4)
        minimum = 16 if target.guard_cf else 4 if target.machine == "EM_ARM" else target.alignment
        return max(self.alignment, minimum)

    def address(self, offset: int) -> int:
        if not self.instruction_addresses:
            return self.fragments[0].address + offset
        if offset in self.instruction_addresses:
            return self.instruction_addresses[offset]
        if offset == len(self.data):
            fragment = self.fragments[-1]
            return fragment.address + len(fragment.data)
        raise ValueError(f"reference into a non-instruction boundary in split section {self.name}+{offset:#x}")

    def _location(self, address: int, width: int) -> tuple[bytearray, int]:
        for fragment in self.fragments:
            offset = address - fragment.address
            if 0 <= offset and offset + width <= len(fragment.data):
                return fragment.data, offset
        raise ValueError(f"{width}-byte relocation at {address:#x} extends outside the placed bytes of {self.name}")

    def read_word(self, address: int, width: int) -> int:
        data, offset = self._location(address, width)
        return int.from_bytes(data[offset:offset + width], "little")

    def write_word(
        self, address: int, value: int, width: int, *, signed: bool = False, byteorder: str = "little",
    ) -> None:
        data, offset = self._location(address, width)
        try:
            encoded = value.to_bytes(width, byteorder, signed=signed)
        except OverflowError as exc:
            field = "signed" if signed else "unsigned"
            raise ValueError(f"value {value:#x} at {address:#x} does not fit a {field} {width * 8}-bit field") from exc
        data[offset:offset + width] = encoded


@dataclass
class Fragment:
    """Bytes to write, with the destination range's permissions for placed data."""

    address: int
    data: bytearray
    permissions: int = 0


@dataclass
class Object:
    sections: dict[int, Section]
    symbols: dict[str, Symbol]
    function_symbols: tuple[Symbol, ...] = ()

    @classmethod
    def read(cls, path: Path, target: Target = X86_64) -> Object:
        if target.pe_image_base is not None:
            return coff.read(path, guarded=target.guard_cf, bits=target.bits)
        sections = {}
        symbols = {}
        with path.open("rb") as stream:
            elf = ELFFile(stream)
            if not target.accepts_object(elf):
                endian = "little-endian" if elf.little_endian else "big-endian"
                raise ValueError(
                    f"GCC must produce a relocatable ELF object matching the {target.isa} ABI (flags {target.flags:#x}). "
                    f"Produced ELF{elf.elfclass} {endian} {elf.header.e_machine} {elf.header.e_type} "
                    f"with flags {elf.header.e_flags:#x}. Check --cc and the compiler flags after --"
                )
            for index, section in enumerate(elf.iter_sections()):
                flags = section["sh_flags"]
                if not flags & 2 or not section["sh_size"]:
                    continue
                if section.name in (".eh_frame", ".note.gnu.property"):
                    continue
                if target.machine == "EM_MIPS" and section["sh_type"] in (
                    "SHT_MIPS_ABIFLAGS", "SHT_MIPS_REGINFO", "SHT_MIPS_OPTIONS",
                ):
                    continue
                if flags & 0x400 or section["sh_type"] not in ("SHT_PROGBITS", "SHT_NOBITS"):
                    raise ValueError(
                        f"unsupported loadable extension section {section.name!r} "
                        f"with type {section['sh_type']} and flags {flags:#x}"
                    )
                sections[index] = Section(
                    section.name, section.data(), flags, section["sh_addralign"] or 1,
                )
            symtab = elf.get_section_by_name(".symtab")
            if symtab is None:
                raise ValueError("the extension object has no .symtab symbol table. Check for strip options in the compiler command")
            local_entries: dict[int, set[int]] = {}
            for entry in symtab.iter_symbols():
                if target.machine == "EM_PPC64" and entry["st_shndx"] in sections and entry["st_info"]["type"] == "STT_FUNC":
                    local = entry["st_other"]["local"]
                    if local == 3 and target.elfv2:
                        local_entries.setdefault(entry["st_shndx"], set()).add(entry["st_value"])
                    elif local > 1 or local and target.elfv1:
                        raise ValueError(f"unsupported PowerPC64 local entry for {entry.name!r}")
                if target.machine == "EM_ARM" and entry["st_shndx"] in sections:
                    code = sections[entry["st_shndx"]]
                    marker = entry.name.split(".")[0]
                    if marker in ("$a", "$t") or entry["st_info"]["type"] == "STT_FUNC":
                        thumb = marker == "$t" if marker in ("$a", "$t") else bool(entry["st_value"] & 1)
                        if (not target.arm_mixed and thumb != target.thumb
                                or code.arm_thumb is not None and code.arm_thumb != thumb):
                            raise ValueError(f"{target.isa} extension contains incompatible instruction state")
                        code.arm_thumb = thumb
                if entry.name and entry["st_shndx"] in sections:
                    symbols[entry.name] = _symbol(entry, target)
            for section in elf.iter_sections():
                if not isinstance(section, RelocationSection) or section["sh_info"] not in sections:
                    continue
                explicit = section.is_RELA()
                if target.machine == "EM_MIPS" and explicit != (target.bits == 64):
                    raise ValueError("MIPS requires O32 REL or N64 RELA relocations")
                if not explicit and target.machine not in ("EM_ARM", "EM_386", "EM_MIPS"):
                    raise ValueError(f"extension relocations require explicit addends. Section {section.name!r} uses REL")
                destination = sections[section["sh_info"]]
                for entry in section.iter_relocations():
                    if target.machine == "EM_MIPS" and target.bits == 64 and (
                        entry["r_info_type2"] or entry["r_info_type3"] or entry["r_info_ssym"]
                    ):
                        raise ValueError(f"unsupported compound MIPS relocation in {section.name}")
                    kind = entry["r_info_type"]
                    if kind and not (target.machine == "EM_RISCV" and kind == riscv.RELAX):
                        offset = entry["r_offset"]
                        if explicit:
                            addend = entry["r_addend"]
                        elif target.machine == "EM_MIPS":
                            addend = 0  # Pair implicit addends after reading the section.
                        elif target.machine == "EM_386":
                            if offset + 4 > len(destination.data):
                                raise ValueError(f"truncated i386 relocation field at {destination.name}+{offset:#x}")
                            addend = int.from_bytes(destination.data[offset:offset + 4], "little", signed=True)
                        else:
                            addend = arm.implicit_addend(destination.data, offset, kind)
                        destination.relocations.append(Relocation(
                            offset, kind, _symbol(symtab.get_symbol(entry["r_info_sym"]), target), addend,
                        ))
            if target.machine == "EM_MIPS" and target.bits == 32:
                for destination in sections.values():
                    mips.implicit_addends(destination, target)
            for index, entries in local_entries.items():
                powerpc.use_local_entries(sections[index], entries, target)
        obj = cls(sections, symbols)
        if target.elfv1:
            powerpc_elfv1.resolve_entries(obj, target.elfv1)
        return obj

    def imports(self) -> set[str]:
        return {
            r.symbol.name for section in self.sections.values() for r in section.relocations
            if r.symbol.section == "SHN_UNDEF" and r.symbol.name
        }


def _relocation_name(kind: int, target: Target) -> str:
    if target.pe_image_base is not None:
        return coff.relocation_name(kind)
    if target.machine == "EM_MIPS":
        return mips.relocation_name(kind)
    if target.machine in PPC_MACHINES:
        return powerpc.relocation_name(kind, target.bits)
    if target.machine == "EM_RISCV":
        return riscv.relocation_name(kind)
    if target.machine == "EM_ARM":
        return arm.relocation_name(kind)
    if target.machine == "EM_AARCH64":
        return aarch64.relocation_name(kind)
    if target.machine == "EM_386":
        return _I386_RELOCATION_NAMES.get(kind, f"i386 relocation type {kind}")
    return _X86_RELOCATION_NAMES.get(kind, f"x86-64 relocation type {kind}")


def validate_relocations(object_: Object, imports: dict[str, int], target: Target) -> list[str]:
    """Report invalid fixups that can be diagnosed before allocating space."""
    errors = []
    explained_pointers = False
    for section in object_.sections.values():
        load_bias = Counter()
        if target.position_independent and target.machine == "EM_RISCV":
            # RISC-V represents a difference of two addresses as ADD/SUB
            # relocations on the same field. The load bias must cancel.
            for relocation in section.relocations:
                kind = relocation.kind
                if 33 <= kind <= 40 and relocation.symbol.section != "SHN_ABS":
                    load_bias[relocation.offset, (kind - 33) % 4] += 1 if kind <= 36 else -1
        for relocation in section.relocations:
            symbol = relocation.symbol
            value = relocation.fixed_value(imports)
            try:
                if target.pe_image_base is not None:
                    kind = relocation.kind
                    width, signed = coff.relocation_format(kind)
                    if symbol.section not in (*object_.sections, "SHN_UNDEF", "SHN_ABS"):
                        raise ValueError("references an unsupported COFF symbol or section")
                    if kind >= coff.REL32:
                        if target.position_independent and symbol.section == "SHN_ABS":
                            raise ValueError("cannot encode a relative reference to a fixed absolute address in a relocatable PE")
                        width = None
                    elif kind == coff.ADDR32NB:
                        if symbol.section == "SHN_ABS":
                            raise ValueError("cannot encode an image RVA for a fixed absolute symbol")
                        if value is not None:
                            value -= target.pe_image_base
                    elif target.bits == 64 and target.position_independent and kind == coff.ADDR32 and symbol.section != "SHN_ABS":
                        raise ValueError("an image address in a relocatable PE requires a 64-bit base relocation")
                elif target.machine == "EM_RISCV":
                    riscv.validate_relocation(object_, relocation, value, target.bits)
                    width, signed = riscv.ABSOLUTE_WIDTHS.get(relocation.kind), False
                elif target.machine == "EM_ARM":
                    arm.validate_relocation(
                        section, relocation, thumb=target.thumb if section.arm_thumb is None else section.arm_thumb,
                    )
                    continue
                elif target.machine == "EM_MIPS":
                    mips.validate(section, relocation, target)
                    width, signed = {mips.ABS32: 4, mips.ABS64: 8}.get(relocation.kind), False
                elif target.machine in PPC_MACHINES:
                    width, signed = powerpc.validate_relocation(section, relocation, target)
                elif target.machine == "EM_AARCH64":
                    width, signed = aarch64.validate_relocation(section, relocation, target.position_independent)
                else:
                    formats = _I386_RELOCATION_FORMATS if target.machine == "EM_386" else _X86_RELOCATION_FORMATS
                    if relocation.kind not in formats:
                        raise ValueError(f"unsupported {target.isa} relocation {relocation.kind}")
                    size, signed, relative = formats[relocation.kind]
                    width = None if relative else size
                    if target.machine == "EM_386" and value is not None:
                        value &= _I386_RELOCATION_MASK
                if target.pe_image_base is None and target.position_independent and target.machine != "EM_AARCH64":
                    kind = relocation.kind
                    absolute = symbol.section == "SHN_ABS"
                    if target.machine == "EM_RISCV":
                        if 33 <= kind <= 40:
                            needs_fixup = load_bias[relocation.offset, (kind - 33) % 4] != 0
                        elif kind in (riscv.ALIGN, riscv.PCREL_LO12_I, riscv.PCREL_LO12_S):
                            needs_fixup = False
                        else:
                            relative = kind not in (riscv.ABS32, riscv.ABS64, riscv.HI20, riscv.LO12_I, riscv.LO12_S)
                            needs_fixup = relative == absolute
                    else:
                        needs_fixup = relative == absolute
                    if needs_fixup:
                        raise LoadTimeRelocationError()
            except ValueError as exc:
                site = relocation.describe(section, _relocation_name(relocation.kind, target), object_.sections)
                message = f"{site} {exc}"
                if isinstance(exc, LoadTimeRelocationError) and not section.flags & 4 and not explained_pointers:
                    message += (
                        ". Check static pointer initializers and address tables. Where possible, compute "
                        "addresses at runtime. See recr --docs elf"
                    )
                    explained_pointers = True
                errors.append(message)
                continue
            if value is not None and width is not None:
                try:
                    value.to_bytes(width, "little", signed=signed)
                except OverflowError:
                    field = "signed" if signed else "unsigned"
                    site = relocation.describe(section, _relocation_name(relocation.kind, target), object_.sections)
                    errors.append(f"{site} resolves to {value:#x}, outside the {field} {width * 8}-bit range")
    return errors


def _symbol(entry, target: Target) -> Symbol:
    value = entry["st_value"]
    kind = entry["st_info"]["type"]
    thumb = target.machine == "EM_ARM" and kind == "STT_FUNC" and bool(value & 1)
    section_symbol = target.machine == "EM_ARM" and kind == "STT_SECTION"
    return Symbol(entry.name, entry["st_shndx"], value & ~1 if thumb else value, thumb, section_symbol)


class Space:
    def __init__(self, freed: Iterable[PermissionRange], growth: Growth | None = None):
        self.growth = growth
        self.ranges = list(freed)

    @staticmethod
    def aligned(address: int, align: int) -> int:
        return (address + align - 1) // align * align

    @staticmethod
    def nearest(lower: int, upper: int, align: int, near: int | None) -> int:
        if near is None:
            return lower
        return min(upper, max(lower, (near + (align - 1) // 2) // align * align))

    def take(self, index: int, start: int, size: int) -> PermissionRange:
        region = self.ranges.pop(index)
        end = start + size
        if region.start < start:
            self.ranges.append(PermissionRange(region.start, start, region.flags))
        if end < region.end:
            self.ranges.append(PermissionRange(end, region.end, region.flags))
        return PermissionRange(start, end, region.flags)

    def spans(
        self, size: int, align: int, flags: int, bounds: tuple[int, int] | None,
        *, residue: int = 0, allowed_starts: tuple[int, ...] | None = None,
        excluded_starts: frozenset[int] = frozenset(),
    ) -> Iterator[tuple[int, int, int]]:
        """Yield aligned start bounds, optionally restricted to sorted discrete addresses."""
        excluded = sorted(at for at in excluded_starts if (at - residue) % align == 0)
        for index, region in enumerate(self.ranges):
            if region.flags & flags != flags:
                continue
            lower, upper = region.start, region.end - size
            if bounds is not None:
                lower, upper = max(lower, bounds[0]), min(upper, bounds[1])
            first = self.aligned(lower - residue, align) + residue
            last = (upper - residue) // align * align + residue
            if allowed_starts is not None:
                lo, hi = bisect_left(allowed_starts, first), bisect_right(allowed_starts, last)
                for at in allowed_starts[lo:hi]:
                    if (at - first) % align == 0 and at not in excluded_starts:
                        yield index, at, at
                continue
            if excluded:
                lo, hi = bisect_left(excluded, first), bisect_right(excluded, last)
                for at in excluded[lo:hi]:
                    if first < at:
                        yield index, first, at - align
                    first = at + align
            if first <= last:
                yield index, first, last

    def candidates(
        self, size: int, align: int, flags: int, *, bounds: tuple[int, int] | None = None,
        near: int | None = None, endpoints: bool = False, residue: int = 0,
        allowed_starts: tuple[int, ...] | None = None,
        excluded_starts: frozenset[int] = frozenset(),
    ) -> Iterator[tuple[int, int]]:
        candidates = []
        for index, first, last in self.spans(
            size, align, flags, bounds, residue=residue, allowed_starts=allowed_starts, excluded_starts=excluded_starts,
        ):
            region = self.ranges[index]
            start = first if near is None else (
                self.nearest(first - residue, last - residue, align, near - residue) + residue
            )
            starts = {start, first, last} if endpoints else (start,)
            # Preserve writable and larger ranges for objects that need them.
            excess = (region.flags & ~flags).bit_count()
            for address in starts:
                distance = abs(address - near) if near is not None else 0
                candidates.append((excess, region.end - region.start, distance, address, index))
        for _, _, _, address, index in sorted(candidates):
            yield index, address

    def allocate(
        self, size: int, align: int, flags: int, *, bounds: tuple[int, int] | None = None,
        near: int | None = None, excluded_starts: frozenset[int] = frozenset(),
    ) -> PermissionRange | None:
        candidate = next(self.candidates(
            size, align, flags, bounds=bounds, near=near, excluded_starts=excluded_starts,
        ), None)
        if candidate is not None:
            return self.take(*candidate, size)
        return None

    def describe_capacity(self, align: int, flags: int, bounds: tuple[int, int] | None = None) -> str:
        permissions = format_permissions(flags)
        usable = [self.ranges[index].end - first for index, first, _ in self.spans(1, align, flags, bounds)]
        reach = f" with a start address in [{bounds[0]:#x}, {bounds[1]:#x}]" if bounds is not None else ""
        return (
            f"needs {permissions} permissions and {align}-byte alignment{reach}. "
            f"{sum(usable)} usable bytes across {len(usable)} cleared ranges, "
            f"with {max(usable, default=0)} bytes in the largest"
        )


@dataclass(frozen=True)
class _Instruction:
    original: Instruction
    data: bytes
    falls_through: bool
    branch: int | None
    relative_data: bool
    branch_offset: int = 0
    elf_relocated: bool = False

    @property
    def offset(self) -> int:
        return self.original.address


class _Image:
    def __init__(self, data: bytes):
        self.data = data

    def read(self, address: int, length: int) -> bytes:
        if address < 0 or address + length > len(self.data):
            raise ValueError(f"read of {length} bytes at section offset {address:#x} falls outside the {len(self.data)} compiled bytes")
        return self.data[address:address + length]


def _instructions(section: Section, isa: ISA, target: Target = X86_64) -> list[_Instruction]:
    image = _Image(section.data)
    items = []
    offset = 0
    relocations = {relocation.offset: relocation.kind for relocation in section.relocations}
    while offset < len(section.data):
        try:
            original = isa.disassemble(image, offset)
        except ValueError as exc:
            raise ValueError(f"cannot decode compiled instruction at {section.name}+{offset:#x}. {exc}") from exc
        raw = original.original_data
        following = offset + original.length
        branch = None
        relative_data = False
        branch_offset = 0
        elf_relocated = False
        if target.machine == "EM_RISCV":
            kind = relocations.get(offset)
            word = int.from_bytes(raw, "little")
            immediate = relocation_immediate(word, len(raw), target.bits)
            elf_relocated = immediate is UPPER and kind is not None
            if immediate is UPPER:
                relative_data = not elf_relocated
            elif immediate is not None:
                if kind not in riscv.BRANCH_RELOCS:
                    branch = offset + immediate.decode(word)
                else:
                    elf_relocated = True
                raw, branch_offset = riscv.promote(raw, target.bits)
                if kind in riscv.BRANCH_RELOCS and len(raw) != original.length:
                    section.promoted_branches[offset] = branch_offset
        else:
            assert isinstance(isa, X86ISA)
            resolved = isa._sleigher.spec.resolve(raw, isa._sleigher.context)
            relative = isa._sleigher.spec.relative_target(resolved, raw, offset)
            for location in range(offset, following):
                if location in relocations:
                    section.pc_bias[location] = following - location
            if relative is not None and offset + relative[1] not in relocations:
                if original.type in (InstructionType.BRANCH, InstructionType.CALL):
                    branch = relative[0]
                    if raw[0] == 0xEB and original.length == 2:
                        raw = b"\xe9\0\0\0\0"
                    elif 0x70 <= raw[0] <= 0x7F and original.length == 2:
                        raw = bytes((0x0F, raw[0] + 0x10)) + bytes(4)
                else:
                    relative_data = True
        falls_through = original.type is not InstructionType.RET and (
            original.type is not InstructionType.BRANCH
            or any(flow.value == following for flow in original.flows_to)
        )
        items.append(_Instruction(
            original, raw, falls_through, branch, relative_data, branch_offset, elf_relocated,
        ))
        offset = following
    return items


def _x86_split_call_fields(section_index: int, section: Section, items: list[_Instruction]) -> set[int]:
    """Distinguish unlinked E8 operands from instructions that push RIP as data."""
    writes: Counter[int] = Counter()
    rel32 = {}
    for relocation in section.relocations:
        encoding = _X86_RELOCATION_FORMATS.get(relocation.kind)
        if encoding is None:
            continue  # _apply_x86 diagnoses unsupported relocations.
        width, _, relative = encoding
        writes.update(range(relocation.offset, relocation.offset + width))
        if relative and width == 4:
            rel32[relocation.offset] = relocation

    fields = set()
    for item in items:
        call = item.original
        if call.type is not InstructionType.CALL or call.flows_to[0].kind is not AddressKind.ABSOLUTE:
            continue
        end = item.offset + call.length
        original_target = item.branch
        written = sum(writes[at] for at in range(item.offset, end))
        if written:
            if end - 4 not in rel32 or written != 4:
                raise ValueError(f"cannot split {section.name} with an invalid CALL fixup at {item.offset:#x}")
            fixup = rel32[end - 4]
            if fixup.symbol.section == section_index:
                # In S + A - P both section bases cancel. CALL measures
                # its displacement from the end of the four-byte field.
                original_target = fixup.symbol.offset + fixup.addend + 4
            fields.add(end - 4)
        if original_target == end:
            raise ValueError(f"cannot split {section.name} with CALL to the next instruction at {item.offset:#x}")
    return fields


def _x86_entry_offsets(isa: X86_64ISA, source: Section, relocation: Relocation, offset: int) -> set[int]:
    """Resolve possible entries referenced by an ELF field."""
    if not source.flags & 4 or relocation.kind not in (2, 4):
        return {offset}
    # PC32 and PLT32 use the relocation field as P. Only a matching
    # instruction adds a RIP bias, which includes any trailing immediate.
    field = relocation.offset
    entries = set()
    spec = isa._sleigher.spec
    for start in range(max(0, field + 4 - isa._MAX_INSTRUCTION_LENGTH), field):
        raw = source.data[start:start + isa._MAX_INSTRUCTION_LENGTH]
        resolved = spec.resolve(raw, isa._sleigher.context)
        if resolved is None or resolved.length > len(raw):
            continue
        relative = spec.relative_target(resolved, raw, start)
        if relative is not None and relative[1:] == (field - start, 4):
            entries.add(offset + start + resolved.length - field)
    return entries or {offset}  # A pointer table can also live in executable bytes.


def _x86_saves_fip(
    isa: X86_64ISA, extension: Object, index: int, hooks: Iterable[Symbol], *, include_relative_tables: bool = False,
) -> bool:
    """Check for an x87 instruction-pointer save in an executable section."""
    section = extension.sections[index]
    data = section.data
    if not isa.contains_possible_x87_save(data):
        return False
    # The same bytes can be a MOV operand at one entry and FNSTENV at another.
    pending = set()
    for symbol in (*extension.symbols.values(), *extension.function_symbols, *hooks):
        if symbol.section == index:
            pending.add(symbol.offset)
    for source in extension.sections.values():
        for relocation in source.relocations:
            if relocation.symbol.section == index:
                offset = relocation.symbol.offset + relocation.addend
                pending.update(_x86_entry_offsets(isa, source, relocation, offset))
                if include_relative_tables:
                    # A matching speculative decode can hide the real target
                    # of a relative pointer table in an executable section.
                    pending.add(offset)

    rel32 = {r.offset for r in section.relocations if r.kind in (2, 4)}
    image = _Image(data)
    seen = set()
    # Sweep the section once, including unlisted code after returns. Alternate
    # entries then follow their own control flow, which can end inside an operand.
    linear = 0
    while linear < len(data) or pending:
        offset = linear if linear < len(data) else pending.pop()
        if offset in seen or not 0 <= offset < len(data):
            continue
        seen.add(offset)
        try:
            flow = isa.decode_flows(image, offset)
        except ValueError:
            return True
        following = offset + flow.length
        raw = data[offset:following]
        if isa._ENV_STORE_PREFIX.search(raw) and isa._stores_x87_environment(raw):
            return True
        if offset == linear:
            linear = following
        replaced = None
        if flow.length >= 5:
            spec = isa._sleigher.spec
            resolved = spec.resolve(raw, isa._sleigher.context)
            relative = spec.relative_target(resolved, raw, offset)
            if relative is not None and relative[2] == 4:
                if offset + relative[1] in rel32:
                    # RELA replaces the encoded target. With a zero placeholder
                    # the decoder merges CALL/Jcc's continuation and target.
                    if relative[0] != following or spec.mnemonic(resolved).upper() == "JMP":
                        replaced = relative[0]
                elif flow.type not in (InstructionType.BRANCH, InstructionType.CALL):
                    # A RIP-relative LEA can expose another local entry.
                    pending.add(relative[0])
        for destination in flow.flows_to:
            if destination.kind is not AddressKind.ABSOLUTE:
                return True
            if destination.value in (linear, replaced):
                continue
            pending.add(destination.value)
    return False


def extension_saves_x87_pointer(isa: X86ISA, extension: Object, target: Target) -> bool:
    """Check all executable input sections before rewriting the original image."""
    if not isinstance(isa, X86_64ISA) or target.pe_image_base is not None:
        # IA-32 REL and COFF entry fixups differ from x86-64 ELF RELA. Retain
        # candidates until their instruction boundaries can be established.
        return any(isa.contains_possible_x87_save(section.data)
                   for section in extension.sections.values() if section.flags & 4)
    return any(_x86_saves_fip(isa, extension, index, (), include_relative_tables=True)
               for index, section in extension.sections.items() if section.flags & 4)


def x86_original_entries(
    isa: X86_64ISA, extension: Object, imports: dict[str, int], target: Target,
) -> Iterator[int]:
    """Include original code addresses named by extension relocation addends."""
    yield from imports.values()
    for section in extension.sections.values():
        for relocation in section.relocations:
            value = relocation.fixed_value(imports)
            if value is None:
                continue
            # An ELF PC32 table may be in executable bytes. Speculatively
            # decoding an instruction at the field cannot rule out a table.
            yield value
            if target.pe_image_base is None:
                yield from _x86_entry_offsets(isa, section, relocation, value)


def _split(
    section_index: int, section: Section, space: Space, isa: ISA, target: Target,
    hook_bounds: dict[int, tuple[int, int]], jump: JumpRange, *, saves_fip: bool,
) -> None:
    items = _instructions(section, isa, target)
    if saves_fip:
        # Per-section disassembly resets the ISA's image context. A save in
        # any executable section can still expose the previous x87 PC.
        assert isinstance(isa, X86_64ISA)
        isa._has_env_store = True
    if target.machine == "EM_X86_64":
        section.split_call_fields = _x86_split_call_fields(section_index, section, items)
    offsets = {item.offset for item in items}
    for offset in hook_bounds.keys() - offsets:
        raise ValueError(f"hook entry at {section.name}+{offset:#x} is not an instruction boundary")
    remaining = items
    groups = []
    bridge_bounds = None
    pair_interiors = {
        relocation.offset + 4 for relocation in section.relocations
        if target.machine == "EM_RISCV" and relocation.kind in riscv.CALL_PAIRS
    }
    writes = riscv.misa_writes(section.data) if target.compressed else set()
    # After a successful write a bridge must still reach a word-aligned
    # instruction. A suppressed write only constrains its own PC.
    changes_alignment = section.word_fetch or any(offset % 4 == 0 for offset in writes)
    while remaining:
        align = max(section.alignment, target.alignment) if not groups else target.alignment
        residue = 0
        if changes_alignment:
            align = max(align, 4)
            residue = remaining[0].offset % 4
        candidates = [
            (space.ranges[index].end, first, index, last)
            for index, first, last in space.spans(1, align, section.permissions, bridge_bounds, residue=residue)
        ]
        candidates.sort(key=lambda item: (item[0] - item[1], item[1], item[2]), reverse=True)
        for end, first, index, last in candidates:
            count = 0
            payload = 0
            excluded = set()
            step = align
            for i, item in enumerate(remaining, 1):
                if item.offset in writes or (changes_alignment and item.original.length == 4):
                    # A branch can skip a promoted compressed instruction
                    # and reach any word while C is disabled. Preserve the
                    # word's residue even when the write itself did not move.
                    if (first + payload - item.offset) % 4:
                        if step >= 4:
                            break
                        first += 2
                    step = max(step, 4)
                bounds = hook_bounds.get(item.offset)
                if bounds is not None:
                    # Promotion can change the offset of an entry within a fragment.
                    first += max(0, space.aligned(bounds[0] - payload - first, step))
                    last = min(last, bounds[1] - payload)
                    excluded.update(at - payload for at in section.excluded_entries.get(item.offset, ()))
                while first in excluded:
                    first += step
                payload += len(item.data)
                if first > last or first + payload > end:
                    break
                if i < len(remaining) and remaining[i].offset in pair_interiors:
                    continue
                glue = target.jump_size if i < len(remaining) and item.falls_through else 0
                if first + payload + glue <= end:
                    count, start, total, glue_size = i, first, payload + glue, glue
            if count:
                break
        else:
            reach = " while satisfying hook entry jump ranges" if hook_bounds else ""
            if section.excluded_entries:
                reach += " and avoiding RISC-V semihosting markers"
            raise ValueError(
                f"insufficient cleared executable space for {section.name}+{remaining[0].offset:#x}{reach}. "
                f"The next fragment starts with a {len(remaining[0].data)}-byte instruction and "
                f"{space.describe_capacity(align, section.permissions, bridge_bounds)}"
            )

        region = space.take(index, start, total)
        bridge_bounds = jump.destinations(start + total - glue_size) if glue_size else None
        fragment = Fragment(start, bytearray(total), permissions=region.flags)
        section.fragments.append(fragment)
        members, remaining = remaining[:count], remaining[count:]
        groups.append((fragment, members))
        position = start
        for item in members:
            section.instruction_addresses[item.offset] = position
            position += len(item.data)

    for index, (fragment, members) in enumerate(groups):
        cursor = 0
        for item in members:
            address = fragment.address + cursor
            raw = item.data
            original = item.original
            if isinstance(isa, X86_64ISA) and isa.x87_requires_original_pc(original):
                # A section-relative offset is not the PC of an intact section.
                raise ValueError(
                    f"cannot encode split instruction {raw.hex(' ')} in {section.name}+{item.offset:#x} at {address:#x}. "
                    "An x87 save can observe its instruction pointer"
                )
            if item.offset + original.length - 4 in section.split_call_fields:
                # RELA supplies the target later. Check the template at its
                # actual PC without treating the object offset as a target.
                original = Instruction(raw, InstructionType.OUTLINE_RESULT_CALL, len(raw), address)
            elif (isinstance(isa, X86_64ISA) and original.type is InstructionType.CALL
                  and original.flows_to[0].kind is not AddressKind.ABSOLUTE):
                # An indirect call in an unlinked object has no previous PC.
                # Check its first placement, including any address operand.
                original = Instruction(raw, original.type, len(raw), address)
            if item.branch is not None:
                destination = section.address(item.branch)
                if (target.machine == "EM_X86_64" and original.type is InstructionType.CALL
                        and destination == address + len(raw)):
                    raise ValueError(f"cannot split {section.name} into a zero-displacement CALL at {item.offset:#x}")
                tail = raw[item.branch_offset:]
                # A full decode would replace the section's x87 save context
                # with that of the isolated branch template.
                template = isa.decode_flows(_Image(tail), 0)
                branch_address = address + item.branch_offset
                try:
                    instruction = isa.set_instruction_target(
                        Instruction(tail, template.type, len(tail), branch_address), Address.absolute(destination),
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"cannot encode split branch at {section.name}+{item.offset:#x} "
                        f"from {branch_address:#x} to {destination:#x}. {exc}"
                    ) from exc
                if not isa.can_encode(instruction, branch_address):
                    raise ValueError(f"cannot encode split branch at {section.name}+{item.offset:#x} from {branch_address:#x} to {destination:#x}")
                raw = raw[:item.branch_offset] + instruction.original_data
            elif item.relative_data:
                raise ValueError(f"cannot split {section.name} with an unrelocated PC-relative operand at offset {item.offset:#x}")
            # ELF fixups validate the final displacements for unlinked operands.
            elif not item.elf_relocated and not isa.can_encode(original, address):
                raise ValueError(f"cannot encode split instruction {item.original.original_data.hex(' ')} in {section.name}+{item.offset:#x} at {address:#x}")
            fragment.data[cursor:cursor + len(raw)] = raw
            cursor += len(raw)
        if cursor < len(fragment.data):
            try:
                fragment.data[cursor:] = target.jump(fragment.address + cursor, groups[index + 1][0].address)
            except ValueError as exc:
                raise ValueError(f"cannot join split fragments of {section.name}. {exc}") from exc


def _x86_64_relocation_bounds(
    object_: Object, section: Section, imports: dict[str, int],
) -> Iterator[tuple[Relocation, int, int]]:
    """Yield the inclusive section start range for each known ELF PC-relative target."""
    for relocation in section.relocations:
        encoding = _X86_RELOCATION_FORMATS.get(relocation.kind)
        if encoding is None:
            continue
        width, _, relative = encoding
        if not relative:
            continue
        value = relocation.fixed_value(imports)
        if value is None:
            destination = object_.sections.get(relocation.symbol.section)
            # Split destinations need the instruction's PC bias during final relocation.
            if destination is None or not destination.fragments or destination.instruction_addresses:
                continue
            value = destination.address(relocation.symbol.offset + relocation.addend)
        # The signed field holds S + A - (section start + field offset).
        limit = 1 << (8 * width - 1)
        base = value - relocation.offset
        yield relocation, base - (limit - 1), base + limit


def _x86_64_placement_error(
    object_: Object, section: Section, imports: dict[str, int], address: int,
) -> ValueError:
    errors = []
    for relocation, lo, hi in _x86_64_relocation_bounds(object_, section, imports):
        if not lo <= address <= hi:
            site = relocation.describe(section, _X86_RELOCATION_NAMES[relocation.kind], object_.sections)
            width = _X86_RELOCATION_FORMATS[relocation.kind][0]
            errors.append(
                f"{site} requires a section start in [{lo:#x}, {hi:#x}] for a signed {8 * width}-bit field. "
                f"Preferred start is {address:#x}"
            )
    return ValueError("\n  ".join(errors))


def place(
    object_: Object, space: Space, imports: dict[str, int], isa: ISA, target: Target = X86_64,
    *, hook_entries: dict[Symbol, int] | None = None, thumb_imports: frozenset[str] = frozenset(),
    handler_bounds: dict[Symbol, tuple[int, int]] | None = None,
) -> list[Fragment]:
    if target.compressed:
        riscv.require_word_fetch(object_)
    jump = isa.jump_displacement_range()
    entry_bounds: dict[int | str, dict[int, tuple[int, int]]] = {}
    for symbol, source in (hook_entries or {}).items():
        sites = entry_bounds.setdefault(symbol.section, {})
        reach = jump
        if target.arm_mixed:
            from isa import create_isa
            reach = create_isa("armv7a_thumb" if symbol.thumb else "armv7a").jump_displacement_range()
        lower, upper = reach.destinations(source)
        if symbol.offset in sites:
            old_lower, old_upper = sites[symbol.offset]
            lower, upper = max(lower, old_lower), min(upper, old_upper)
        sites[symbol.offset] = lower, upper

    intact_sections = set()
    for symbol, (lo, hi) in (handler_bounds or {}).items():
        sites = entry_bounds[symbol.section]
        lower, upper = sites[symbol.offset]
        sites[symbol.offset] = max(lo, lower), min(hi, upper)
        intact_sections.add(symbol.section)

    sections = sorted(
        object_.sections.items(),
        key=lambda item: (
            not bool(item[1].flags & 1), bool(item[1].flags & 4),
            item[0] not in entry_bounds, -len(item[1].data),
        ),
    )
    overflow = []

    @cache
    def saves_fip() -> bool:
        return isinstance(isa, X86_64ISA) and any(
            _x86_saves_fip(isa, object_, index, hook_entries or ())
            for index, section in sections if section.flags & 4
        )

    def split_or_grow(
        index: int, alignment: int, sites: dict[int, tuple[int, int]], bounds: tuple[int, int] | None,
    ) -> None:
        section = object_.sections[index]
        if space.growth is None:
            _split(index, section, space, isa, target, sites, jump, saves_fip=saves_fip())
            return
        # Splitting can add bridge instructions but cannot shrink the payload.
        if sum(r.size for r in space.ranges if r.flags & section.permissions == section.permissions) < len(section.data):
            overflow.append((section, alignment, bounds))
            return
        # A failed split may already have consumed ranges and promoted branches.
        # Try it in isolation before falling back to an intact section.
        trial = Space(space.ranges)
        candidate = Section(
            section.name, section.data, section.flags, alignment, section.relocations,
            excluded_entries=section.excluded_entries, word_fetch=section.word_fetch,
        )
        try:
            _split(index, candidate, trial, isa, target, sites, jump, saves_fip=saves_fip())
        except ValueError:
            overflow.append((section, alignment, bounds))
        else:
            space.ranges = trial.ranges
            section.fragments = candidate.fragments
            section.instruction_addresses = candidate.instruction_addresses
            section.pc_bias = candidate.pc_bias
            section.promoted_branches = candidate.promoted_branches
            section.split_call_fields = candidate.split_call_fields

    split = []
    for index, section in sections:
        sites = entry_bounds.get(index, {})
        bounds = None
        near = None
        if sites:
            lower = max(start - offset for offset, (start, _) in sites.items())
            upper = min(end - offset for offset, (_, end) in sites.items())
            bounds = lower, upper
            near = (lower + upper) // 2
        # Keep the entry preference. Only an intact section has fixed field
        # offsets, and growth has a single start checked by final relocation.
        intact_bounds = bounds
        if intact_bounds is not None and target.machine == "EM_X86_64" and target.pe_image_base is None:
            for _, lo, hi in _x86_64_relocation_bounds(object_, section, imports):
                intact_bounds = max(intact_bounds[0], lo), min(intact_bounds[1], hi)
        alignment = section.placement_alignment(target)
        region = space.allocate(
            len(section.data), alignment, section.permissions, bounds=intact_bounds, near=near,
            excluded_starts=section.excluded_starts,
        )
        if region is not None:
            section.fragments.append(Fragment(region.start, bytearray(section.data), permissions=region.flags))
            continue
        if index in intact_sections:
            if space.growth is None:
                raise ValueError(f"no contiguous placement in reach for assembly section {section.name}")
            overflow.append((section, alignment, intact_bounds))
            continue
        if intact_bounds != bounds:
            # If the section fits under entry reach alone, the splitter could
            # reuse the same unreachable slot as a single fragment.
            candidate = next(space.candidates(
                len(section.data), alignment, section.permissions, bounds=bounds, near=near,
            ), None)
            if candidate is not None:
                if space.growth is None:
                    raise _x86_64_placement_error(object_, section, imports, candidate[1])
                overflow.append((section, alignment, bounds))
                continue
        if section.flags & 4 and target.pe_image_base is None and target.machine in ("EM_X86_64", "EM_RISCV"):
            if sites:
                split_or_grow(index, alignment, sites, bounds)
            else:
                split.append((index, alignment))
        elif space.growth is not None:
            overflow.append((section, alignment, bounds))
        else:
            raise ValueError(
                f"insufficient cleared space for {section.name} ({len(section.data)} contiguous bytes). "
                f"The section {space.describe_capacity(alignment, section.permissions, bounds)}"
            )
    for index, alignment in split:
        split_or_grow(index, alignment, {}, None)

    # Trampolines precede code, and PE loader tables follow read-only data.
    order = {5: 0, 7: 1, 6: 2, 4: 3}
    for section, alignment, bounds in sorted(overflow, key=lambda item: order[item[0].permissions]):
        assert space.growth is not None
        region = space.growth.allocate(
            len(section.data), alignment, section.permissions, bounds=bounds, excluded_starts=section.excluded_starts,
        )
        section.fragments.append(Fragment(region.start, bytearray(section.data), permissions=region.flags))

    def resolve(symbol: Symbol, addend: int) -> int:
        return _symbol_address(object_, symbol, addend, imports)

    errors = []
    for _, section in sections:
        for relocation in section.relocations:
            try:
                if target.pe_image_base is not None:
                    kind = relocation.kind
                    width, signed = coff.relocation_format(kind)
                    address = section.address(relocation.offset)
                    value = resolve(relocation.symbol, relocation.addend)
                    if kind == coff.ADDR32NB:
                        value -= target.pe_image_base
                    elif kind >= coff.REL32:
                        value -= address + width + kind - coff.REL32
                    section.write_word(address, value, width, signed=signed)
                elif target.machine == "EM_RISCV":
                    riscv.apply(object_, section, relocation, resolve, target.bits)
                elif target.machine == "EM_ARM":
                    arm.apply(object_, section, relocation, imports, thumb_imports, interwork=target.arm_mixed)
                elif target.machine == "EM_MIPS":
                    mips.apply(section, relocation, resolve, target)
                elif target.machine in PPC_MACHINES:
                    powerpc.apply(section, relocation, resolve, target)
                elif target.machine == "EM_AARCH64":
                    aarch64.apply(section, relocation, resolve)
                else:
                    _apply_x86(object_, section, relocation, imports, isa, target)
            except ValueError as exc:
                site = relocation.describe(section, _relocation_name(relocation.kind, target), object_.sections)
                errors.append(f"{site} failed. {exc}")
    if errors:
        raise ValueError("\n  ".join(errors))
    return [fragment for _, section in sections for fragment in section.fragments]


def _symbol_address(object_: Object, symbol: Symbol, addend: int, imports: dict[str, int]) -> int:
    if symbol.section == "SHN_UNDEF":
        if symbol.name not in imports:
            raise ValueError(f"undefined relocation symbol {symbol.name!r}")
        return imports[symbol.name] + addend
    if symbol.section == "SHN_ABS":
        return symbol.offset + addend
    if symbol.section in object_.sections:
        return object_.sections[symbol.section].address(symbol.offset + addend)
    raise ValueError(f"relocation references an unsupported section for {symbol.name!r}")


def _apply_x86(
    object_: Object, section: Section, relocation: Relocation,
    imports: dict[str, int], isa: ISA, target: Target,
) -> None:
    formats = _I386_RELOCATION_FORMATS if target.machine == "EM_386" else _X86_RELOCATION_FORMATS
    if relocation.kind not in formats:
        raise ValueError(f"unsupported {target.isa} relocation {relocation.kind} in {section.name}")
    width, signed, relative = formats[relocation.kind]
    offset = relocation.offset
    if section.instruction_addresses:
        starts = [start for start in section.instruction_addresses if start <= offset]
        if not starts:
            raise ValueError(f"relocation outside instructions in {section.name}")
        start = max(starts)
        address = section.address(start) + offset - start
    else:
        address = section.address(offset)

    symbol = relocation.symbol
    addend = relocation.addend
    destination = object_.sections.get(symbol.section)
    if destination is not None and destination.instruction_addresses and relative:
        if not section.pc_bias and section.flags & 4:
            _instructions(section, isa)
        bias = section.pc_bias.get(offset, 0)
    else:
        bias = 0
    value = _symbol_address(object_, symbol, addend + bias, imports) - bias

    if relative:
        value -= address
    if offset in section.split_call_fields and value == 0:
        raise ValueError("split CALL would have zero displacement")
    if target.machine == "EM_386":
        value &= _I386_RELOCATION_MASK
    section.write_word(address, value, width, signed=signed)
