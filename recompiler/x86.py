"""Find x86 function imports that already have an ELF PLT stub."""

from elftools.elf.elffile import ELFFile
from elftools.elf.relocation import RelocationSection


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
