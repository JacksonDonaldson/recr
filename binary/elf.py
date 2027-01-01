"""ELF binary support."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
import io
from itertools import pairwise
from pathlib import Path
import shutil
import struct

from elftools.common.exceptions import ELFError as PyElfError
from elftools.elf.dynamic import DynamicSegment
from elftools.elf.elffile import ELFFile
from elftools.elf.sections import SymbolTableSection

from binary.binary import Binary, LoaderMetadata
from binary.permissions import PermissionRange
from binary.unwind import UnwindInfo, read_unwind_info
from parsers.base import ParseResult


class ELFError(ValueError):
    """Raised when a file cannot be parsed as an ELF binary."""


def mips_fr_mode(elf: ELFFile) -> int | None:
    """Return FR=0 for fixed O32 FP32. FPXX permits either model at run time."""
    abi = elf.get_section_by_name(".MIPS.abiflags")
    if abi is not None and elf.elfclass == 32:
        data = abi.data()
        if len(data) == 24 and data[7] == 1:
            return 0
    return None


def riscv_arch(elf: ELFFile) -> str | None:
    """Return the file's RISC-V architecture attribute, if present."""
    attributes = elf.get_section_by_name(".riscv.attributes")
    if not hasattr(attributes, "iter_subsections"):
        return None
    architectures = {
        attribute.value
        for subsection in attributes.iter_subsections()
        for scope in subsection.iter_subsubsections()
        for attribute in scope.iter_attributes()
        if attribute.tag == "TAG_ARCH"
    }
    if len(architectures) > 1:
        raise ELFError("conflicting RISC-V architecture attributes")
    return next(iter(architectures), None)


@dataclass(frozen=True)
class _LoadSegment:
    virtual_address: int
    file_offset: int
    file_size: int
    memory_size: int
    flags: int

    def contains(self, address: int) -> bool:
        return self.virtual_address <= address < (
            self.virtual_address + self.memory_size
        )


class ELF(Binary):
    """An ELF binary parsed into its loadable segments."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._data = bytearray(self.path.read_bytes())
        self._segments, self._relro = self._parse_segments()
        self._last_segment: _LoadSegment | None = None
        self._revision = 0

    @classmethod
    def open(cls, path: str | Path) -> "ELF":
        return cls(path)

    def _parse_segments(self) -> tuple[list[_LoadSegment], list[tuple[int, int]]]:
        relro = []
        try:
            with io.BytesIO(self._data) as stream:
                elf = ELFFile(stream)
                self.fixed_load_address = elf.header.e_type == "ET_EXEC"
                self.position_independent = elf.header.e_type == "ET_DYN"
                self.machine = elf.header.e_machine
                if self.machine == "EM_MIPS":
                    revision = "r2" if elf.header.e_flags >> 28 >= 7 else ""
                    self.mips_march = f"mips{elf.elfclass}{revision}"
                    self.mips_fr = mips_fr_mode(elf)
                if self.machine == "EM_RISCV":
                    self.riscv_march = riscv_arch(elf)
                    if self.riscv_march and elf.header.e_flags & 1:
                        # Assemblers can set EF_RISCV_RVC via .option rvc
                        # without updating the file-wide ISA attribute.
                        from isa.riscv.profile import extensions
                        if "zca" not in extensions(elf.elfclass, self.riscv_march):
                            self.riscv_march += "_c"
                segments: list[_LoadSegment] = []

                for segment in elf.iter_segments():
                    if segment["p_type"] == "PT_GNU_RELRO":
                        start = segment["p_vaddr"]
                        relro.append((start, start + segment["p_memsz"]))
                    if segment["p_type"] != "PT_LOAD":
                        continue

                    file_offset = int(segment["p_offset"])
                    virtual_address = int(segment["p_vaddr"])
                    file_size = int(segment["p_filesz"])
                    memory_size = int(segment["p_memsz"])

                    if file_size > memory_size:
                        raise ELFError(
                            f"loadable segment at {virtual_address:#x} in {self.path} has "
                            f"a file size of {file_size:#x}, larger than its memory size of {memory_size:#x}"
                        )
                    if file_size and file_offset + file_size > len(self._data):
                        raise ELFError(
                            f"loadable segment at {virtual_address:#x} extends past the end of the file {self.path}. "
                            f"File offsets [{file_offset:#x}, {file_offset + file_size:#x}) exceed the ELF size {len(self._data):#x}"
                        )

                    if memory_size:
                        segments.append(
                            _LoadSegment(
                                virtual_address=virtual_address,
                                file_offset=file_offset,
                                file_size=file_size,
                                memory_size=memory_size,
                                flags=segment["p_flags"],
                            )
                        )
        except ELFError:
            raise
        except (PyElfError, ValueError, IndexError, KeyError, struct.error) as exc:
            raise ELFError(f"failed to parse ELF {self.path}: {exc}") from exc

        if not segments:
            raise ELFError(f"ELF {self.path} has no loadable segments")

        # Validate the full mappings, including zero fill, without changing
        # the program header order exposed by mapped_segments().
        for left, right in pairwise(sorted(segments, key=lambda s: s.virtual_address)):
            end = left.virtual_address + left.memory_size
            if end > right.virtual_address:
                raise ELFError(
                    f"overlapping PT_LOAD virtual ranges in {self.path}: "
                    f"[{left.virtual_address:#x}, {end:#x}) and "
                    f"[{right.virtual_address:#x}, {right.virtual_address + right.memory_size:#x})"
                )

        return segments, relro

    @cached_property
    def overlapping_loads(self) -> tuple[_LoadSegment, ...]:
        """Return every load sharing file bytes with another, in program header order."""
        shared = set()
        widest = None
        end = 0
        for segment in sorted(self._segments, key=lambda s: s.file_offset):
            if not segment.file_size:
                continue
            # A nested load can end before the next overlap with its parent.
            if widest is not None and segment.file_offset < end:
                shared.update((widest, segment))
            if segment.file_offset + segment.file_size > end:
                widest = segment
                end = segment.file_offset + segment.file_size
        return tuple(segment for segment in self._segments if segment in shared)

    def export_bias(self, image_base: int | None) -> int:
        """Return the amount Ghidra added to the ELF's linked addresses."""
        if not self.position_independent or image_base is None:
            return 0
        return image_base - min(segment.virtual_address for segment in self._segments)

    def executable_file_ranges(self) -> list[tuple[int, int]]:
        return [
            (segment.virtual_address, segment.virtual_address + segment.file_size)
            for segment in self._segments if segment.flags & 1
        ]

    def normalize_export(self, parsed: ParseResult) -> ParseResult:
        bias = self.export_bias(parsed.image_base)
        if not bias:
            return parsed
        return replace(
            parsed,
            image_base=min(segment.virtual_address for segment in self._segments),
            arm_ranges=tuple((lo - bias, hi - bias, state) for lo, hi, state in parsed.arm_ranges),
            thumb_entry_points=frozenset(address - bias for address in parsed.thumb_entry_points),
            functions=[
                replace(function, start_address=function.start_address - bias)
                for function in parsed.functions
            ],
            switch_case_ranges=[(start - bias, end - bias) for start, end in parsed.switch_case_ranges],
            noreturn_entries=frozenset(address - bias for address in parsed.noreturn_entries),
            split_functions=[split.rebased(bias) for split in parsed.split_functions],
            skipped_ranges=[(lo - bias, hi - bias, name) for lo, hi, name in parsed.skipped_ranges],
            overlay_ranges=[(lo - bias, hi - bias, name) for lo, hi, name in parsed.overlay_ranges],
        )

    @cached_property
    def loader_metadata(self) -> LoaderMetadata:
        """Find entry addresses and bytes used by the ELF runtime loader."""
        metadata, plt = self._loader_metadata_parts
        return replace(metadata, ranges=plt + metadata.ranges)

    @property
    def loader_fixup_metadata(self) -> LoaderMetadata:
        """Return loader targets and writes independently of reserved PLT text."""
        return self._loader_metadata_parts[0]

    @cached_property
    def _loader_metadata_parts(self) -> tuple[LoaderMetadata, tuple[tuple[int, int], ...]]:
        try:
            return self._read_loader_metadata()
        except (PyElfError, ValueError, IndexError, KeyError, StopIteration, struct.error) as exc:
            raise ELFError(f"failed to read loader metadata in {self.path}. {exc}") from exc

    def _read_loader_metadata(self) -> tuple[LoaderMetadata, tuple[tuple[int, int], ...]]:
        with io.BytesIO(self._data) as stream:
            elf = ELFFile(stream)
            machine = elf.header.e_machine
            code_mask = ~1 if machine == "EM_ARM" else -1
            entry = elf.header.e_entry
            targets = {entry & code_mask} if entry else set()
            executable = self.executable_file_ranges()
            plt = tuple(
                (section["sh_addr"], section["sh_addr"] + section["sh_size"])
                for section in elf.iter_sections()
                if section.name in (".plt", ".plt.got", ".plt.sec", ".iplt") and section["sh_flags"] & 4
            )
            ranges = []
            dynamic = next((s for s in elf.iter_segments() if isinstance(s, DynamicSegment)), None)
            entries = set(targets)
            if dynamic is not None:
                self._dynamic_metadata(elf, dynamic, executable, targets, ranges, entries)
            return LoaderMetadata(frozenset(targets), tuple(ranges), frozenset(entries)), plt

    def _dynamic_metadata(
        self, elf: ELFFile, dynamic: DynamicSegment, executable: list[tuple[int, int]],
        targets: set[int], ranges: list[tuple[int, int]], entries: set[int],
    ) -> None:
        machine = elf.header.e_machine
        # RELATIVE, IRELATIVE, and x86-64 RELATIVE64 carry an image address.
        relative_types = {
            "EM_386": {8, 42}, "EM_X86_64": {8, 37, 38}, "EM_RISCV": {3, 58}, "EM_ARM": {23, 160}, "EM_AARCH64": {1027, 1032},
        }.get(machine, set())
        copy_type = {"EM_386": 5, "EM_X86_64": 5, "EM_RISCV": 4, "EM_ARM": 20, "EM_AARCH64": 1024}.get(machine)
        code_mask = ~1 if machine == "EM_ARM" else -1
        width = elf.elfclass // 8
        byteorder = "little" if elf.little_endian else "big"
        tags = {tag["d_tag"]: tag["d_val"] for tag in dynamic.iter_tags()}

        def preserve(value: int) -> None:
            address = value & code_mask
            if any(start <= address < end for start, end in executable):
                targets.add(address)

        for tag in ("DT_INIT", "DT_FINI"):
            if tag in tags:
                preserve(tags[tag])
        for tag in ("DT_PREINIT_ARRAY", "DT_INIT_ARRAY", "DT_FINI_ARRAY"):
            if tag in tags:
                data = self.read(tags[tag], tags[tag + "SZ"])
                for offset in range(0, len(data), width):
                    preserve(int.from_bytes(data[offset:offset + width], byteorder))
        # Only the startup and teardown routines above are execution roots.
        # Symbols and relocations below can also name data in executable pages.
        entries.update(targets)
        if "DT_SYMTAB" in tags:
            for symbol in dynamic.iter_symbols():
                if symbol["st_shndx"] != "SHN_UNDEF" and symbol["st_info"]["type"] != "STT_TLS":
                    preserve(symbol["st_value"])
        for table_name, table in dynamic.get_relocation_tables().items():
            for relocation in table.iter_relocations():
                address = relocation["r_offset"]
                if table_name == "RELR":
                    size = width
                    preserve(int.from_bytes(self.read(address, width), byteorder))
                else:
                    kind = relocation["r_info_type"]
                    if kind == 0:
                        continue
                    symbol_index = relocation["r_info_sym"]
                    symbol = dynamic.get_symbol(symbol_index) if symbol_index else None
                    # Ordinary fixups write at most two words (a TLS descriptor).
                    size = symbol["st_size"] if kind == copy_type and symbol is not None else 2 * width
                    if kind in relative_types:
                        addend = relocation["r_addend"] if table.is_RELA() else int.from_bytes(
                            self.read(address, width), byteorder,
                        )
                        preserve(addend)
                    elif symbol is not None and symbol["st_shndx"] != "SHN_UNDEF":
                        if symbol["st_info"]["type"] != "STT_TLS" and table.is_RELA():
                            preserve(symbol["st_value"] + relocation["r_addend"])
                if any(start < address + size and address < end for start, end in executable):
                    ranges.append((address, address + size))

    def _segment_containing(self, address: int) -> _LoadSegment | None:
        last = self._last_segment
        if last is not None and last.contains(address):
            return last
        for segment in self._segments:
            if segment.contains(address):
                self._last_segment = segment
                return segment
        return None

    @cached_property
    def unwind_info(self) -> UnwindInfo:
        with io.BytesIO(self._data) as stream:
            return read_unwind_info(ELFFile(stream))

    def mapped_ranges(self) -> list[tuple[int, int]]:
        return [
            (segment.virtual_address, segment.memory_size)
            for segment in sorted(
                self._segments, key=lambda segment: segment.virtual_address
            )
        ]

    def mapped_segments(self) -> list[tuple[int, int, int, int]]:
        return [
            (
                segment.virtual_address,
                segment.file_offset,
                segment.file_size,
                segment.memory_size,
            )
            for segment in self._segments
        ]

    def file_backed_permissions(self) -> list[PermissionRange]:
        ranges = []
        for segment in self._segments:
            start = segment.virtual_address
            end = start + segment.file_size
            cuts = sorted({start, end} | {
                boundary for interval in self._relro for boundary in interval if start < boundary < end
            })
            for lower, upper in zip(cuts, cuts[1:]):
                flags = segment.flags & 7
                if any(lower < hi and lo < upper for lo, hi in self._relro):
                    flags &= ~2
                ranges.append(PermissionRange(lower, upper, flags))
        return ranges

    def image_bytes(self) -> bytes:
        return bytes(self._data)

    def image_revision(self) -> int:
        return self._revision

    @cached_property
    def mips_gp(self) -> int | None:
        """Read the static global pointer even when the symbol table was stripped."""
        with io.BytesIO(self._data) as stream:
            elf = ELFFile(stream)
            order = "little" if elf.little_endian else "big"
            reginfo = elf.get_section_by_name(".reginfo")
            if reginfo is not None and reginfo["sh_size"] == 24:
                return int.from_bytes(reginfo.data()[20:], order)
            options = elf.get_section_by_name(".MIPS.options")
            if options is not None:
                data = options.data()
                offset = 0
                while offset + 8 <= len(data):
                    kind, size = data[offset:offset + 2]
                    if size < 8 or offset + size > len(data):
                        break
                    if kind == 1 and size == 40:  # ODK_REGINFO with Elf64_RegInfo
                        return int.from_bytes(data[offset + 32:offset + 40], order)
                    offset += size
        return self.symbol_address("_gp")

    @cached_property
    def ppc64_local_entries(self) -> dict[int, int]:
        """Map ELFv2 global entry addresses to nonzero local entry offsets."""
        offsets = {}
        with io.BytesIO(self._data) as stream:
            for section in ELFFile(stream).iter_sections():
                if not isinstance(section, SymbolTableSection):
                    continue
                for symbol in section.iter_symbols():
                    local = symbol["st_other"]["local"]
                    if local > 1 and symbol["st_info"]["type"] == "STT_FUNC" and symbol["st_shndx"] != "SHN_UNDEF":
                        entry = symbol["st_value"]
                        if offsets.setdefault(entry, 1 << local) != 1 << local:
                            raise ELFError(f"conflicting PowerPC64 local entries at {entry:#x}")
        return offsets

    @lru_cache(maxsize=16)
    def symbol_address(self, name: str) -> int | None:
        with io.BytesIO(self._data) as stream:
            elf = ELFFile(stream)
            for section in elf.iter_sections():
                if isinstance(section, SymbolTableSection):
                    for symbol in section.get_symbol_by_name(name) or ():
                        if symbol['st_shndx'] != 'SHN_UNDEF':
                            return int(symbol['st_value'])
        return None

    def read(self, address: int, length: int) -> bytes:
        if length < 0:
            raise ValueError(f"read length must be non-negative. Received {length} at {address:#x}")
        if length == 0:
            return b""

        segment = self._segment_containing(address)
        if segment is None:
            raise ValueError(f"virtual address {address:#x} is not mapped in {self.path}")

        offset = address - segment.virtual_address
        if offset + length <= segment.memory_size:
            # The read stays inside one segment; BSS bytes past the file image
            # read as zero.
            file_length = max(0, min(length, segment.file_size - offset))
            start = segment.file_offset + offset
            data = bytes(self._data[start : start + file_length])
            if file_length < length:
                data += b"\0" * (length - file_length)
            return data

        result = bytearray()
        current = address
        remaining = length

        while remaining:
            segment = self._segment_containing(current)
            if segment is None:
                raise ValueError(f"reading {length} bytes from {address:#x} in {self.path} reaches virtual address {current:#x}, which is not mapped")

            offset = current - segment.virtual_address
            chunk_length = min(remaining, segment.memory_size - offset)
            file_length = max(0, min(chunk_length, segment.file_size - offset))

            if file_length:
                start = segment.file_offset + offset
                result.extend(self._data[start : start + file_length])
            if chunk_length > file_length:
                result.extend(b"\0" * (chunk_length - file_length))

            current += chunk_length
            remaining -= chunk_length

        return bytes(result)

    def virtual_to_file(self, address: int) -> int:
        segment = self._segment_containing(address)
        if segment is None:
            raise ValueError(f"virtual address {address:#x} is not mapped in {self.path}")

        offset = address - segment.virtual_address
        if offset >= segment.file_size:
            raise ValueError(f"virtual address {address:#x} is not file-backed in {self.path}. The segment's file-backed bytes end at {segment.virtual_address + segment.file_size:#x} (exclusive)")

        return segment.file_offset + offset

    def write(self, address: int, data: bytes) -> None:
        if address < 0:
            raise ValueError(f"write address must be non-negative. Received {address:#x}")

        if not data:
            return

        segment = self._segment_containing(address)
        if segment is None:
            raise ValueError(f"write at virtual address {address:#x} is not mapped in {self.path}")
        if segment in self.overlapping_loads:
            raise ELFError(f"cannot write at {address:#x} in {self.path} due to overlapping PT_LOAD file ranges")

        offset = address - segment.virtual_address
        if offset + len(data) > segment.file_size:
            raise ValueError(
                f"write of {len(data)} bytes at {address:#x} is not file-backed in {self.path}. "
                f"The segment's file-backed bytes end at {segment.virtual_address + segment.file_size:#x} (exclusive)"
            )

        start = segment.file_offset + offset
        self._data[start : start + len(data)] = data
        self._revision += 1
        self.__dict__.pop("unwind_info", None)

    def write_to_disk(self, path: str | Path) -> None:
        """Apply metadata fixups and write the in-memory image to ``path``.

        Unwind information, relocations, and symbol sizes are not rewritten
        yet.  The input file's permission bits are copied so the output stays
        executable.
        """
        output = Path(path)
        output.write_bytes(bytes(self._data))
        shutil.copymode(self.path, output)


def reference_ranges(
    image: Binary, ranges: Iterable[tuple[int, int]] | None = None,
) -> Iterator[tuple[int, int]]:
    """Yield half-open scan ranges without plain ELF unwind records."""
    if ranges is None:
        ranges = ((base, base + size) for base, size in image.mapped_ranges())
    skip = image.unwind_info.plain_records if isinstance(image, ELF) else ()
    for start, end in ranges:
        for lo, hi in skip:
            if end <= lo:
                break
            if start < lo:
                yield start, lo
            start = max(start, hi)
        if start < end:
            yield start, end
