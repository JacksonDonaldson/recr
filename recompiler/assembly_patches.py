"""Read direct patch bindings and verify their assembly and linked handler symbols."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import re

from elftools.elf.elffile import ELFFile

from ir import JumpRange
from isa import ISA
from recompiler import patch_x86, riscv
from recompiler.placement import Object, Relocation, Symbol
from recompiler.target import PPC_MACHINES, Target, X86_MACHINES


RESUME = "__recr_resume_"
_BINDING = re.compile(
    rb'@\{(0[xX][0-9a-fA-F]+|[a-zA-Z_]\w*)\}\s*->\s*([a-zA-Z_]\w*)'
    rb'(?:\s+expect\s+"([a-fA-F0-9]{2}(?:[ \t]+[a-fA-F0-9]{2})*)")?'
)
_COMMENTS = re.compile(rb'/\*.*?\*/|//[^\n]*|\#[^\n]*|"(?:\\.|[^"\\])*"', re.DOTALL)


@dataclass(frozen=True)
class Binding:
    path: Path
    line: int
    selector: str
    handler: str
    expect: bytes | None

    @property
    def continuation(self) -> str:
        return RESUME + self.handler

    @property
    def label(self) -> str:
        return f"{self.path}:{self.line}: assembly patch {self.handler!r} at {self.selector}"


def read_bindings(path: Path) -> tuple[tuple[Binding, ...], bytes | None]:
    """Leave unmarked assembly with the driver. Preserve line numbers in marked inputs."""
    data = path.read_bytes()
    if b"@{" not in data:
        return (), None
    visible = _COMMENTS.sub(
        lambda m: m[0] if m[0].startswith(b'"') else re.sub(rb'[^\n]', b' ', m[0]), data,
    )
    lines = data.split(b"\n")
    bindings = []
    started = False
    for index, raw in enumerate(visible.split(b"\n")):
        line = raw.strip()
        if not line.startswith(b"@{"):
            started |= bool(line)
            continue
        if started:
            raise ValueError(f"{path}:{index + 1}: assembly patch bindings must precede assembly statements")
        match = _BINDING.fullmatch(line)
        if not match:
            raise ValueError(f"{path}:{index + 1}: expected @{{symbol or 0xADDRESS}} -> handler [expect \"hh hh ...\"]")
        bindings.append(Binding(
            path, index + 1, match[1].decode(), match[2].decode(),
            bytes.fromhex(match[3].decode()) if match[3] else None,
        ))
        # Keep any part of a multi-line comment on the same line.
        start = raw.index(line)
        lines[index] = lines[index][:start] + b" " * len(line) + lines[index][start + len(line):]
    return tuple(bindings), b"\n".join(lines) if bindings else None


def backend(target: Target):
    if target.machine in X86_MACHINES:
        return patch_x86
    if target.machine == "EM_RISCV":
        from recompiler import patch_riscv
        return patch_riscv
    if target.machine in ("EM_ARM", "EM_AARCH64"):
        from recompiler import patch_arm
        return patch_arm
    if target.machine in ("EM_MIPS", *PPC_MACHINES):
        from recompiler import patch_mips_ppc
        return patch_mips_ppc
    raise ValueError(f"unsupported assembly patch target {target.isa}")


def definitions(path: Path, bindings: tuple[Binding, ...], target: Target) -> dict[str, int]:
    """Check ownership before the linker can satisfy a missing handler from another unit."""
    with path.open("rb") as stream:
        elf = ELFFile(stream)
        table = elf.get_section_by_name(".symtab")
        if table is None:
            raise ValueError(f"{path} has no symbol table for assembly patch validation")
        for entry in table.iter_symbols():
            if entry.name.startswith(RESUME) and entry["st_shndx"] != "SHN_UNDEF":
                raise ValueError(f"cannot define reserved continuation {entry.name!r}")
        sizes = {}
        spans = {}
        for binding in bindings:
            matches = table.get_symbol_by_name(binding.handler) or []
            if len(matches) != 1:
                raise ValueError(f"{binding.label} requires one definition in its own assembly file")
            entry = matches[0]
            index = entry["st_shndx"]
            if (not isinstance(index, int) or entry["st_info"]["bind"] != "STB_GLOBAL"
                    or entry["st_info"]["type"] != "STT_FUNC" or not entry["st_size"]):
                raise ValueError(f"{binding.label} requires a global function with .type and nonzero .size")
            section = elf.get_section(index)
            offset = entry["st_value"] & (-2 if target.machine == "EM_ARM" else -1)
            if (section["sh_flags"] & 6 != 6 or section["sh_type"] != "SHT_PROGBITS"
                    or offset + entry["st_size"] > section["sh_size"]):
                raise ValueError(f"{binding.label} must fit inside executable code")
            sizes[binding.handler] = entry["st_size"]
            spans.setdefault(index, []).append((offset, offset + entry["st_size"], binding))
        # GAS can resolve same-section transfers without a relocation. Keep
        # those sections exclusive to straight-line handlers and padding.
        for index, windows in spans.items():
            section = elf.get_section(index)
            end = 0
            for start, stop, binding in sorted(windows, key=lambda w: w[0]):
                if start < end:
                    raise ValueError(f"{binding.label} overlaps another handler")
                if start != end:
                    raise ValueError(f"{binding.label} requires a handler-only section")
                end = stop
            padding = section.data()[end:]
            thumb_nops = target.machine == "EM_ARM" and padding == b"\x00\xbf" * (len(padding) // 2)
            if padding and (len(padding) >= section["sh_addralign"] or any(padding) and not thumb_nops):
                raise ValueError(f"{binding.label} requires a handler-only section")
        for entry in table.iter_symbols():
            if (entry["st_shndx"] in spans and entry.name not in sizes
                    and (entry["st_info"]["bind"] != "STB_LOCAL" or entry["st_info"]["type"] == "STT_FUNC")):
                raise ValueError(f"unexpected alias {entry.name!r} in a handler section")
        return sizes


@dataclass(frozen=True)
class Handler:
    binding: Binding
    symbol: Symbol
    size: int
    relocation: Relocation
    target: Target

    def bounds(self, isa: ISA, continuation: int) -> tuple[int, int]:
        """Inclusive handler start limits imposed by its final jump."""
        reach = isa.jump_displacement_range()
        width = self.target.jump_size
        if self.target.machine == "EM_RISCV" and self.relocation.kind == riscv.RVC_JUMP:
            reach, width = JumpRange(-2048, 2046), 2
        lo, hi = reach.sources(continuation)
        return lo - self.size + width, hi - self.size + width

    def validate(self, extension: Object, continuation: int | None = None) -> None:
        section = extension.sections[self.symbol.section]
        start = self.symbol.offset
        address = start
        data = section.data
        if continuation is not None:
            fragment, = section.fragments
            address = fragment.address + start
            data = bytes(fragment.data)
        try:
            if address % self.target.alignment:
                raise ValueError("misaligned handler")
            backend(self.target).validate_handler(
                data[start:start + self.size], address, self.relocation, self.target, continuation,
            )
        except ValueError as exc:
            raise ValueError(f"{self.binding.label}: {exc}") from exc


def check_handlers(
    path: Path, extension: Object, bindings: tuple[Binding, ...], targets: dict[str, Target],
) -> list[Handler]:
    """Require one private continuation relocation per handler in the retained code."""
    sizes = definitions(path, bindings, targets[bindings[0].handler])
    references: dict[str, list[tuple[int, Relocation]]] = {b.continuation: [] for b in bindings}
    for index, section in extension.sections.items():
        for reloc in section.relocations:
            name = reloc.symbol.name
            if name.startswith(RESUME):
                if name not in references or reloc.symbol.section != "SHN_UNDEF":
                    raise ValueError(f"unknown or redefined assembly continuation {name!r}")
                references[name].append((index, reloc))
    handlers = []
    for binding in bindings:
        symbol = extension.symbols.get(binding.handler)
        if symbol is None:
            raise ValueError(f"{binding.label} requires retained executable code")
        size = sizes[binding.handler]
        target = targets[binding.handler]
        if target.machine == "EM_ARM" and symbol.thumb != target.thumb:
            raise ValueError(f"{binding.label} requires a handler in {target.isa} state")
        start, end = symbol.offset, symbol.offset + size
        uses = references[binding.continuation]
        if len(uses) != 1 or uses[0][0] != symbol.section or not start <= uses[0][1].offset < end:
            raise ValueError(f"{binding.label} must jump once to its own {binding.continuation}")
        relocation = uses[0][1]
        for section in extension.sections.values():
            for r in section.relocations:
                if r.symbol.section == symbol.section:
                    raise ValueError(f"{binding.label} cannot be called or referenced by the extension")
                if section is not extension.sections[symbol.section] or r is relocation:
                    continue
                # Reject any other writer to the terminal transfer, including
                # its opcode and the delay slot on MIPS.
                tail = relocation.offset - int(target.machine in X86_MACHINES)
                width = 8 if target.machine == "EM_X86_64" and r.kind in (1, 24) else 4
                if r.offset < end and r.offset + width > tail:
                    raise ValueError(f"{binding.label} has a conflicting continuation fixup")
        handler = Handler(binding, symbol, size, replace(relocation, offset=relocation.offset - start), target)
        handler.validate(extension)
        handlers.append(handler)
    return handlers
