"""Find x86 function imports that already have an ELF PLT stub."""

from __future__ import annotations

from dataclasses import dataclass

from elftools.elf.dynamic import DynamicSegment
from elftools.elf.elffile import ELFFile
from elftools.elf.relocation import RelocationSection
from elftools.elf.sections import Section


def plt_addresses(elf: ELFFile) -> dict[str, set[int]]:
    landing_pad = b"\xf3\x0f\x1e" + (b"\xfa" if elf.elfclass == 64 else b"\xfb")
    slots = {}
    for section in elf.iter_sections():
        if not isinstance(section, RelocationSection) or not section["sh_flags"] & 2:
            continue
        symbols = elf.get_section(section["sh_link"])
        for relocation in section.iter_relocations():
            if relocation["r_info_type"] in (6, 7):  # GLOB_DAT, JUMP_SLOT
                symbol = symbols.get_symbol(relocation["r_info_sym"])
                if symbol.name and symbol["st_shndx"] == "SHN_UNDEF":
                    slots[relocation["r_offset"]] = symbol.name

    entries: dict[str, set[int]] = {}
    matched_slots = set()
    # Prefer the public IBT entry over the lazy resolver stub for the same slot.
    for name, default_stride in ((".plt.sec", 16), (".plt.got", 8), (".plt", 16)):
        section = elf.get_section_by_name(name)
        if section is None:
            continue
        code = section.data()
        # GNU i386 can report the PLT's four-byte word size here.
        stride = section["sh_entsize"] or default_stride
        if elf.elfclass == 32:
            stride = max(stride, default_stride)
        for offset in range(0, len(code), stride):
            stub = code[offset:offset + stride]
            opcode = 4 if stub.startswith(landing_pad) else 0
            if stub[opcode:opcode + 1] == b"\xf2":
                opcode += 1
            if len(stub) < opcode + 6 or stub[opcode:opcode + 2] != b"\xff\x25":
                continue
            address = section["sh_addr"] + offset
            operand = stub[opcode + 2:opcode + 6]
            if elf.elfclass == 64:
                slot = address + opcode + 6 + int.from_bytes(operand, "little", signed=True)
            else:
                slot = int.from_bytes(operand, "little")
            if slot in slots and slot not in matched_slots:
                entries.setdefault(slots[slot], set()).add(address)
                matched_slots.add(slot)
    return entries


@dataclass(frozen=True)
class PltHook:
    jump: int
    slot: int

    @property
    def end(self) -> int:
        return self.jump + 6


def plt_hooks(elf: ELFFile, imports: dict[str, set[int]]) -> dict[tuple[str, int], PltHook]:
    """Identify AMD64 PLT jumps whose GOT slot and resolver path can be preserved."""
    if elf.header.e_machine != "EM_X86_64" or not imports:
        return {}
    dynamic = next((segment for segment in elf.iter_segments() if isinstance(segment, DynamicSegment)), None)
    if dynamic is None:
        return {}
    # The loader may rewrite these PLT entries after binding (-z mark-plt).
    if any(tag["d_tag"] in (
        0x70000000, 0x70000001, 0x70000003, "DT_X86_64_PLT", "DT_X86_64_PLTSZ", "DT_X86_64_PLTENT",
    ) for tag in dynamic.iter_tags()):
        return {}
    tables = dynamic.get_relocation_tables()
    slots: dict[int, list[tuple[str, int | None]]] = {}
    for table_name in ("JMPREL", "RELA"):
        table = tables.get(table_name)
        if table is None or not table.is_RELA():
            continue
        for index, relocation in enumerate(table.iter_relocations()):
            matches = slots.setdefault(relocation["r_offset"], [])
            expected_type = 7 if table_name == "JMPREL" else 6  # JUMP_SLOT or GLOB_DAT.
            if (relocation["r_info_type"] != expected_type or relocation["r_addend"]
                    or not relocation["r_info_sym"]):
                matches.append(("", None))
                continue
            symbol = dynamic.get_symbol(relocation["r_info_sym"])
            undefined_function = symbol["st_shndx"] == "SHN_UNDEF" and symbol["st_info"]["type"] == "STT_FUNC"
            name = symbol.name if undefined_function else ""
            matches.append((name, index if table_name == "JMPREL" else None))
    for table_name in ("REL", "RELR"):
        if table := tables.get(table_name):
            for relocation in table.iter_relocations():
                if relocation["r_offset"] in slots:
                    slots[relocation["r_offset"]].append(("", None))

    plt = elf.get_section_by_name(".plt")
    got = next((tag["d_ptr"] for tag in dynamic.iter_tags("DT_PLTGOT")), None)
    resolver_code = _executable_section_bytes(elf, plt)
    resolver_base = plt["sh_addr"] if resolver_code else 0
    header = resolver_code[:12]
    has_resolver = (
        got is not None and len(header) == 12
        and header[:2] == b"\xff\x35" and _displaced(header[:6], resolver_base) == got + 8
        and header[6:8] == b"\xff\x25" and _displaced(header[6:], resolver_base + 6) == got + 16
    )
    hooks = {}
    endbr = b"\xf3\x0f\x1e\xfa"
    for section_name in (".plt", ".plt.sec", ".plt.got"):
        section = elf.get_section_by_name(section_name)
        code = _executable_section_bytes(elf, section)
        if not code:
            continue
        base = section["sh_addr"]
        for name, addresses in imports.items():
            for entry in addresses:
                if not base <= entry < base + len(code):
                    continue
                offset = entry - base
                pad = 4 if code[offset:offset + 4] == endbr else 0
                jump = entry + pad
                raw = code[offset + pad:offset + pad + 6]
                if len(raw) != 6 or raw[:2] != b"\xff\x25":
                    continue
                slot = _displaced(raw, jump)
                matches = slots.get(slot, ())
                if len(matches) != 1 or matches[0][0] != name:
                    continue
                index = matches[0][1]
                file_offsets = list(elf.address_offsets(slot, 8))
                if len(file_offsets) != 1:
                    continue
                elf.stream.seek(file_offsets[0])
                initial = int.from_bytes(elf.stream.read(8), "little")
                if section_name == ".plt.got":
                    if index is not None or initial:
                        continue
                else:
                    if index is None or not has_resolver:
                        continue
                    resolver = resolver_base + 16 * (index + 1)
                    if section_name == ".plt":
                        if entry != resolver or pad or initial != jump + 6:
                            continue
                    elif pad != 4 or initial != resolver:
                        continue
                    push_offset = initial - resolver_base
                    if resolver_code[push_offset:push_offset + 4] == endbr:
                        push_offset += 4
                    tail = resolver_code[push_offset:push_offset + 10]
                    if (
                        len(tail) != 10 or tail[0] != 0x68 or int.from_bytes(tail[1:5], "little") != index
                        or tail[5] != 0xE9 or _displaced(tail[5:], resolver_base + push_offset + 5) != resolver_base
                    ):
                        continue
                hooks[name, entry] = PltHook(jump, slot)
    return hooks


def _displaced(instruction: bytes, address: int) -> int:
    return address + len(instruction) + int.from_bytes(instruction[-4:], "little", signed=True)


def _executable_section_bytes(elf: ELFFile, section: Section | None) -> bytes:
    if section is None or not section["sh_flags"] & 4 or not section["sh_size"]:
        return b""
    start = section["sh_addr"]
    end = start + section["sh_size"]
    mapped = [
        segment for segment in elf.iter_segments(type="PT_LOAD")
        if segment["p_vaddr"] <= start and end <= segment["p_vaddr"] + segment["p_filesz"]
    ]
    if len(mapped) != 1 or not mapped[0]["p_flags"] & 1:
        return b""
    segment, = mapped
    if segment["p_offset"] + start - segment["p_vaddr"] != section["sh_offset"]:
        return b""
    return section.data()
