"""Run recr on inputs with no reclaimable space."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from struct import pack_into, unpack_from
import subprocess

from elftools.elf.elffile import ELFFile
from elftools.elf.enums import ENUM_RELOC_TYPE_x64
import pytest
import yaml

from binary.elf import ELF
from binary.pe import PE
from binary.permissions import PermissionRange
from recr import main
from recompiler.growth import Growth
from recompiler.placement import Space


@pytest.fixture(params=[
    "exec", "pie",
    pytest.param("pe", marks=pytest.mark.skipif(
        not shutil.which("x86_64-w64-mingw32-gcc"), reason="requires MinGW-w64",
    )),
])
def small_image(request, tmp_path: Path):
    kind = request.param
    pe = kind == "pe"
    binary = tmp_path / ("small.exe" if pe else "small")
    code = tmp_path / "small.c"
    code.write_text("""
        __attribute__((noinline)) int transform(int n) { return n + 2; }
        int main(void) { return transform(5); }
    """)
    cc = "x86_64-w64-mingw32-gcc" if pe else "gcc"
    # MinGW's CRT debug records can contain offsets that match RVAs
    # inside transform's entry window. Keep the COFF symbols for nm.
    flags = ["-Wl,--strip-debug"] if pe else ["-pie" if kind == "pie" else "-no-pie"]
    subprocess.run([cc, *flags, str(code), "-o", str(binary)], check=True)
    if pe:
        symbols = subprocess.check_output(["x86_64-w64-mingw32-nm", binary], text=True)
        entry, = [int(row.split()[0], 16) for row in symbols.splitlines() if row.endswith(" T transform")]
        image = PE(binary)
        size, = [hi - lo for lo, hi, _ in image.runtime_functions if image.image_base + lo == entry]
    else:
        with binary.open("rb") as stream:
            symbol, = ELFFile(stream).get_section_by_name(".symtab").get_symbol_by_name("transform")
            entry, size = symbol["st_value"], symbol["st_size"]
    xml = tmp_path / "small.xml"
    xml.write_text(f"""
        <PROGRAM><PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default"/><FUNCTIONS>
          <FUNCTION NAME="transform" ENTRY_POINT="{entry:x}">
            <ADDRESS_RANGE START="{entry:x}" END="{entry + size - 1:x}"/>
            <TYPEINFO_CMT>int transform(int n)</TYPEINFO_CMT>
          </FUNCTION>
        </FUNCTIONS></PROGRAM>
    """)
    source = tmp_path / "hooks.re.c"
    source.write_text("""
        volatile int state = 3;
        volatile int count;
        const int values[8] = {0, 0, 0, 0, 0, 4};
        int @transform(int n) {
            count++;
            return transform(n) + state + count + values[n & 7];
        }
    """)
    return binary, xml, source


def test_growth(small_image, tmp_path, capsys):
    binary, xml, source = small_image
    binary.chmod(0o555)
    original = binary.read_bytes()
    output, receipt = tmp_path / "out", tmp_path / "receipt"
    args = [str(binary), str(xml), str(source), "-o", str(output), "-r", str(receipt)]
    assert main(["--requirements", *args]) == 0
    sizes = json.loads(capsys.readouterr().out)
    assert sizes["success"] and not output.exists() and not receipt.exists()
    assert set(sizes["requirements"]) == {"r", "rw", "rx"}
    assert main(["--plan", *args]) == 0
    report = json.loads(capsys.readouterr().out)
    assert sizes["requirements"] == report["requirements"]
    assert sizes["hooks"] == report["hooks"]
    assert report["success"] and not output.exists() and not receipt.exists()
    assert main(args) == 0
    stderr = capsys.readouterr().err
    assert stderr.count("[-Wnew-section]") == 3
    assert original == binary.read_bytes() and output.stat().st_size > len(original)
    assert output.stat().st_mode == binary.stat().st_mode
    totals = json.loads(stderr.splitlines()[-1])
    changes = yaml.safe_load(receipt.read_text())
    assert not changes["freed"]
    modified = {(m["address"], m["length"]) for m in changes["modified"]}
    for section in report["sections"]:
        fragment, = section["placements"]
        assert (fragment["address"], fragment["size"]) in modified
    if binary.suffix:
        image = PE(output)
        names = {s.name: s.address for s in image.sections}
        assert len(image.runtime_functions) > len(PE(binary).runtime_functions)
        assert not image.update_checksum()
    else:
        image = ELF(output)
        with output.open("rb") as stream:
            elf = ELFFile(stream)
            names = {s.name: s["sh_addr"] for s in elf.iter_sections()}
            for name, flags in ((".text2", 6), (".rodata2", 2), (".data2", 3)):
                assert elf.get_section_by_name(name)["sh_flags"] == flags
            phdr, = elf.iter_segments(type="PT_PHDR")
            assert image.virtual_to_file(phdr["p_vaddr"]) == elf.header.e_phoff
            assert phdr["p_filesz"] == elf.num_segments() * elf.header.e_phentsize
            loads = list(elf.iter_segments(type="PT_LOAD"))
            cursor = len(original)
            previous = loads[-5]
            for segment in loads[-4:]:
                addr, offset = segment["p_vaddr"], segment["p_offset"]
                assert addr // 4096 > (previous["p_vaddr"] + previous["p_memsz"] - 1) // 4096
                assert (addr - offset) % segment["p_align"] == 0
                assert cursor <= offset < cursor + 64
                cursor = offset + segment["p_filesz"]
                previous = segment
            assert loads[-1]["p_offset"] == elf.header.e_phoff
            assert loads[-1]["p_flags"] == 4
            assert elf.header.e_phoff % 8 == 0
        assert subprocess.run([output]).returncode == 15
    for name, flags, permissions in ((".text2", 5, "rx"), (".rodata2", 4, "r"), (".data2", 6, "rw")):
        assert name in stderr
        address = names[name]
        region, = [r for r in image.file_backed_permissions() if r.start == address]
        assert region.flags == flags
        assert report["space"][permissions]["added"] == totals[permissions]["added"] == region.size
        assert 0 < report["space"][permissions]["used"] == totals[permissions]["used"] <= region.size
        assert totals[permissions]["freed"] == 0
    assert report["trampolines"]["transform"]["address"] == names[".text2"]
    assert main(["-Wno-new-section", *args]) == 0
    assert "[-Wnew-section]" not in capsys.readouterr().err
    saved = output.read_bytes(), receipt.read_bytes()
    assert main(["-Werror=new-section", *args]) == 1
    assert "[-Werror=new-section]" in capsys.readouterr().err
    assert saved == (output.read_bytes(), receipt.read_bytes())


@pytest.mark.parametrize("small_image", ["exec", "pie"], indirect=True)
def test_overaligned_hook_after_trampoline(small_image, tmp_path: Path, capsys) -> None:
    binary, xml, source = small_image
    # The later hook raises the RX alignment above the 4 KiB loader page.
    # Choose an EOF that disagrees with that page's offset modulo 64 KiB.
    end = max(a + n for a, n in ELF(binary).mapped_ranges())
    page = (end + 4095) & -4096
    original = binary.read_bytes()
    binary.write_bytes(original + bytes((page + 0x1800 - len(original)) % 65536))
    size = binary.stat().st_size
    source.write_text("""
        __attribute__((aligned(65536))) int @transform(int n) { return transform(n) + 1; }
    """)
    output = tmp_path / "out"
    args = [str(binary), str(xml), str(source), "-o", str(output)]
    assert main(["--plan", *args]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert main(args) == 0
    image = ELF(output)
    trampoline = plan["trampolines"]["transform"]["address"]
    section, = plan["sections"]
    handler = section["placements"][0]["address"]
    assert image.virtual_to_file(trampoline) == size
    assert image.virtual_to_file(handler) == (size + 65535) & -65536
    assert handler % 65536 == 0
    with output.open("rb") as stream:
        load, = [s for s in ELFFile(stream).iter_segments(type="PT_LOAD") if s["p_vaddr"] == trampoline]
        assert load["p_align"] == 65536
        assert (load["p_vaddr"] - load["p_offset"]) % 65536 == 0
    assert subprocess.run([output]).returncode == 8


def test_growth_reach_boundary(tmp_path, capsys):
    source, binary, xml, hook, output, receipt = (tmp_path / n for n in
        ("code.s", "input", "input.xml", "hook.re.c", "out", "receipt"))
    source.write_text("""
        .text
        .global _start
        _start:
        .fill 5,1,0x90
        ret
        .section .far,"a"
        .byte 1
    """)
    hook.write_text('int @target(void) { __asm__ volatile(".rept 20; nop; .endr"); return 0; }')
    xml.write_text("""
        <PROGRAM><PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default"/><FUNCTIONS>
          <FUNCTION NAME="target" ENTRY_POINT="401000">
            <ADDRESS_RANGE START="401000" END="401005"/>
            <TYPEINFO_CMT>int target(void)</TYPEINFO_CMT>
          </FUNCTION>
        </FUNCTIONS></PROGRAM>
    """)
    args = [str(binary), str(xml), str(hook), "-o", str(output), "-r", str(receipt)]
    # Last reachable page for a rel32 jump from 0x401000, then one page farther.
    for far in (0x80400000, 0x80401000):
        subprocess.run(["gcc", "-nostdlib", "-no-pie", "-Wl,-Ttext=0x401000",
                        f"-Wl,--section-start=.far={far:#x}", source, "-o", binary], check=True)
        if far == 0x80400000:
            assert main(args) == 0
            assert ELF(output).read(0x401000, 5) == bytes.fromhex("e9 fb ff ff 7f")
            saved = output.read_bytes(), receipt.read_bytes()
        else:
            assert main(args) == 1
            assert "outside jump range" in capsys.readouterr().err
            assert saved == (output.read_bytes(), receipt.read_bytes())


def test_growth_retry_for_import(tmp_path: Path, capsys) -> None:
    # A jump from target reaches either layout. The hook's call back to
    # remote reaches from the page start but not from the compact offset.
    binary, xml, hook, output = (tmp_path / name for name in ("in", "in.xml", "hook.re.c", "out"))
    subprocess.run([
        "gcc", "-nostdlib", "-no-pie", "-Wl,-Ttext=0x401000,--section-start=.far=0x80400000",
        "-x", "assembler", "-", "-o", binary,
    ], input=b"""
        .text
        .org 0x100
        mov $7, %eax
        ret
        .org 0x800
        .global _start
        _start:
        .fill 5,1,0x90
        ret
        .section .far,"a"
        .byte 1
    """, check=True)
    original = binary.read_bytes()
    binary.write_bytes(original + bytes((0x600 - len(original)) % 4096))
    xml.write_text("""
        <PROGRAM><PROCESSOR LANGUAGE_PROVIDER="x86:LE:64:default"/><FUNCTIONS>
          <FUNCTION NAME="remote" ENTRY_POINT="401100">
            <ADDRESS_RANGE START="401100" END="401105"/>
            <TYPEINFO_CMT>int remote(void)</TYPEINFO_CMT>
          </FUNCTION>
          <FUNCTION NAME="target" ENTRY_POINT="401800">
            <ADDRESS_RANGE START="401800" END="401805"/>
            <TYPEINFO_CMT>int target(void)</TYPEINFO_CMT>
          </FUNCTION>
        </FUNCTIONS></PROGRAM>
    """)
    hook.write_text("extern int remote(void); int @target(void) { return remote() + 1; }")
    args = [str(binary), str(xml), str(hook), "-o", str(output)]
    assert main(["--plan", *args]) == 0
    section, = json.loads(capsys.readouterr().out)["sections"]
    fragment, = section["placements"]
    assert fragment["address"] == 0x80401000
    assert main(args) == 0
    image = ELF(output)
    data = image.read(fragment["address"], fragment["size"])
    call = data.index(b"\xe8")
    displacement = int.from_bytes(data[call + 1:call + 5], "little", signed=True)
    assert fragment["address"] + call + 5 + displacement == 0x401100


@pytest.mark.parametrize("tail", [0xf11, 0xffd1, 0xfffc])
def test_compact_elf_growth(tmp_path: Path, tail: int) -> None:
    binary = tmp_path / "small"
    subprocess.run([
        "gcc", "-nostdlib", "-no-pie", "-Wl,--build-id=none,-z,max-page-size=65536,-z,noseparate-code",
        "-x", "assembler", "-", "-o", binary,
    ], input=b".global _start\n_start: ret\n", check=True)
    binary.write_bytes(binary.read_bytes().ljust(tail, b"\0"))
    original = ELF(binary)
    end = max(a + size for a, size in original.mapped_ranges())
    growth = Growth(original)
    # The trampoline needs a nonzero residue. The next allocation increases
    # the segment alignment without imposing that alignment on its start.
    trampoline = growth.allocate(16, 16, 5, residue=4)
    handler = growth.allocate(12, 32, 5)
    data = growth.allocate(9, 8, 6)
    output = tmp_path / "out"
    image = growth.materialize(output)
    assert output.stat().st_size < tail + 2048
    assert trampoline.start % 16 == 4 and handler.start % 32 == 0
    assert data.start % 8 == 0
    assert image.virtual_to_file(trampoline.start) == tail + (4 - tail) % 16
    assert image.virtual_to_file(handler.start) - image.virtual_to_file(trampoline.start) == handler.start - trampoline.start
    with output.open("rb") as stream:
        elf = ELFFile(stream)
        text, writable, table = list(elf.iter_segments(type="PT_LOAD"))[-3:]
        for load, flags in zip((text, writable, table), (5, 6, 4), strict=True):
            assert load["p_flags"] == flags
            assert load["p_align"] == 65536
            assert load["p_vaddr"] // 65536 > (end - 1) // 65536
            assert (load["p_vaddr"] - load["p_offset"]) % 65536 == 0
            end = load["p_vaddr"] + load["p_memsz"]
        assert writable["p_offset"] == (text["p_offset"] + text["p_filesz"] + 7) & -8
        assert table["p_offset"] == elf.header.e_phoff == (writable["p_offset"] + 9 + 7) & -8
        for name in (".text2", ".data2"):
            section = elf.get_section_by_name(name)
            assert section["sh_addr"] % section["sh_addralign"] == 0
            assert section["sh_offset"] % section["sh_addralign"] == 0


def test_compact_growth_reach_limit(sample_elf: Path, tmp_path: Path) -> None:
    path = tmp_path / "in"
    data = sample_elf.read_bytes()
    path.write_bytes(data + bytes((512 - len(data)) % 4096))
    image = ELF(path)
    base = (max(a + n for a, n in image.mapped_ranges()) + 4095) & -4096
    for limit, expected in ((512, base + 512), (511, base)):
        growth = Growth(image)
        region = growth.allocate(8, 4, 5, bounds=(base, base + limit))
        assert region.start == expected
    with pytest.raises(ValueError, match="outside jump range"):
        Growth(image).allocate(8, 4, 5, bounds=(base - 8, base - 1))


def test_sparse_replay_ranges() -> None:
    ranges = [PermissionRange(0x1000, 0x1100, 5), PermissionRange(0x2000, 0x2100, 4)]
    space = Space(ranges)
    allowed = (0xffc, 0x1004, 0x1010, 0x1014, 0x1024, 0x10fc, 0x2004)
    spans = list(space.spans(8, 8, 5, (0x1008, 0x1fff), residue=4, allowed_starts=allowed))
    assert spans == [(0, 0x1014, 0x1014), (0, 0x1024, 0x1024)]
    candidates = space.candidates(8, 8, 5, near=0x1020, residue=4, allowed_starts=allowed)
    assert list(candidates) == [(0, 0x1024), (0, 0x1014), (0, 0x1004)]
    assert not list(space.candidates(8, 8, 5, allowed_starts=()))
    # Ignore an unaligned hole inside a valid span. Two adjacent aligned
    # exclusions split the range into two remaining pairs of starts.
    blocked = frozenset({0x1006, 0x1014, 0x101c})
    spans = list(space.spans(8, 8, 5, (0x1004, 0x102c), residue=4, excluded_starts=blocked))
    assert spans == [(0, 0x1004, 0x100c), (0, 0x1024, 0x102c)]
    candidates = space.candidates(8, 8, 5, near=0x1014, residue=4, allowed_starts=allowed, excluded_starts=blocked)
    assert list(candidates) == [(0, 0x1004), (0, 0x1024)]
    assert space.ranges == ranges


def test_sparse_replay_growth(sample_elf: Path, tmp_path: Path) -> None:
    # A file-aligned compact load would begin 512 bytes into the page,
    # too late for the first admissible position.
    data = sample_elf.read_bytes()
    path = tmp_path / "in"
    path.write_bytes(data + bytes((512 - len(data)) % 4096))
    image = ELF(path)
    base = (max(a + n for a, n in image.mapped_ranges()) + 4095) & -4096
    growth = Growth(image)
    allowed = tuple(base + i for i in (-4, 0, 4, 12, 16, 20, 28, 36))
    with pytest.raises(ValueError, match="no encodable placement"):
        growth.allocate(8, 8, 5, residue=4, allowed_starts=())
    assert not growth.sections
    with pytest.raises(ValueError, match="no encodable placement"):
        growth.allocate(8, 8, 5, residue=4, allowed_starts=allowed, bounds=(base, base + 20),
                        excluded_starts=frozenset({base + 4, base + 12, base + 20}))
    assert not growth.sections
    first = growth.allocate(8, 8, 5, residue=4, allowed_starts=allowed)
    assert first == PermissionRange(base + 4, base + 12, 5)
    second = growth.allocate(8, 8, 5, residue=4, allowed_starts=allowed, bounds=(base + 16, base + 24))
    assert second == PermissionRange(base + 20, base + 28, 5)
    section = growth.sections[5]
    assert (section.start, section.end, section.used) == (first.start, second.end, 16)
    for invalid in ((), (base + 20,), (base + 32,), (base + 36,)):
        with pytest.raises(ValueError, match="no encodable placement"):
            growth.allocate(8, 8, 5, residue=4, allowed_starts=invalid, bounds=(base, base + 32))
        assert (section.start, section.end, section.used) == (first.start, second.end, 16)


def test_growth_without_section_table(sample_elf, tmp_path):
    data = bytearray(sample_elf.read_bytes())
    pack_into("<Q", data, 40, 0)
    pack_into("<HHH", data, 58, 0, 0, 0)
    binary = tmp_path / "stripped"
    binary.write_bytes(data)
    for suffix in (2, 3):
        growth = Growth(ELF(binary))
        region = growth.allocate(12, 4, 6)
        binary = tmp_path / f"out{suffix}"
        image = growth.materialize(binary)
        with binary.open("rb") as stream:
            elf = ELFFile(stream)
            assert elf.get_section_by_name(f".data{suffix}")["sh_addr"] == region.start
        assert image.read(region.start, 12) == bytes(12)


@pytest.mark.parametrize("zero_fill", [0, 64, 8192])
def test_growth_preserves_readonly_tail(tmp_path: Path, zero_fill: int) -> None:
    # The loader cannot clear appended bytes through a read-only mapping.
    script, binary, output = (tmp_path / name for name in ("link.ld", "in", "out"))
    script.write_text("""
        PHDRS { text PT_LOAD FILEHDR PHDRS FLAGS(5); }
        SECTIONS {
            . = 0x400000 + SIZEOF_HEADERS;
            .text : { *(.text) } :text
            .bss : { *(.bss) } :text
            /DISCARD/ : { *(.note*) }
        }
    """)
    source = """
        .text
        .global _start
        _start:
        movzbl first(%rip), %edi
        mov $60, %eax
        syscall
        .balign 8
        .bss
        first:
    """ + (f".space {zero_fill}\n" if zero_fill else "")
    subprocess.run(["gcc", "-nostdlib", "-no-pie", f"-Wl,--build-id=none,-T,{script}",
                    "-x", "assembler", "-", "-o", binary], input=source, text=True, check=True)
    with binary.open("rb") as stream:
        load, = ELFFile(stream).iter_segments(type="PT_LOAD")
        end = load["p_filesz"]
        assert load["p_memsz"] == end + zero_fill
    raw = bytearray(binary.read_bytes()[:end])
    pack_into("<Q", raw, 40, 0)
    pack_into("<HHH", raw, 58, 0, 0, 0)
    binary.write_bytes(raw)
    growth = Growth(ELF(binary))
    region = growth.allocate(1, 1, 4)
    image = growth.materialize(tmp_path / "expanded")
    image.write(region.start, bytes([42]))
    image.write_to_disk(output)
    if zero_fill:
        assert subprocess.run([binary]).returncode == 0
        assert subprocess.run([output]).returncode == 0
    assert image.virtual_to_file(region.start) == min(4096, end + zero_fill)


def test_elf_growth_limits(sample_elf, tmp_path):
    data = bytearray(sample_elf.read_bytes())
    phoff, = unpack_from("<Q", data, 32)
    with sample_elf.open("rb") as stream:
        elf = ELFFile(stream)
        index = next(i for i, seg in enumerate(elf.iter_segments()) if seg["p_type"] == "PT_LOAD")
    entry = phoff + index * 56
    path = tmp_path / "invalid"
    pack_into("<Q", data, entry + 48, 4097)
    path.write_bytes(data)
    with pytest.raises(ValueError, match="invalid segment alignment"):
        Growth(ELF(path)).allocate(8, 8, 4)
    pack_into("<Q", data, entry + 48, 4096)
    pack_into("<Q", data, entry + 16, (1 << 64) - 8192)
    path.write_bytes(data)
    growth = Growth(ELF(path))
    with pytest.raises(ValueError, match="exceeds the image address space"):
        growth.allocate(4097, 1, 4)
    growth.allocate(4096, 1, 4)
    with pytest.raises(ValueError, match="header tables exceed loader limits"):
        growth.materialize(tmp_path / "out")

    # Only the start of the final virtual page can hold the program table.
    pack_into("<Q", data, entry + 16, (1 << 64) - 3 * 4096)
    data.extend(bytes((0xfe0 - len(data)) % 4096))
    path.write_bytes(data)
    growth = Growth(ELF(path))
    assert growth.allocate(8, 8, 4).start == (1 << 64) - 4096 - 32
    grown = growth.materialize(tmp_path / "out")
    assert grown.mapped_ranges()[-1][0] == (1 << 64) - 4096


@pytest.mark.parametrize(("field", "value", "diagnostic"), [
    (54, 55, "nonstandard ELF header tables"),
    (60, 0xfffe, "truncated ELF header table"),
    (62, 0xfffe, "invalid section name table index"),
])
def test_elf_header_limits(sample_elf, field, value, diagnostic):
    from recompiler.growth import Addition, _extend_elf

    data = bytearray(sample_elf.read_bytes())
    pack_into("<H", data, field, value)
    with pytest.raises(ValueError, match=diagnostic):
        _extend_elf(data, [Addition(".data2", 0x500000, 0x500004, 6)], 4096)


@pytest.mark.parametrize("slot", [7, 10])
def test_split_before_growth(sample_elf, slot):
    from binary.permissions import PermissionRange
    from isa.x86_64 import X86_64ISA
    from recompiler.placement import Object, Section, Space, place

    section = Section(".text", b"\x90" * 13 + b"\xc3", 6, 1)
    ranges = [PermissionRange(lo, lo + slot, 5) for lo in (0x401000, 0x402000)]
    space = Space(ranges, Growth(ELF(sample_elf)))
    fragments = place(Object({1: section}, {}), space, {}, X86_64ISA())
    if slot == 10:
        assert len(fragments) == 2
        assert not space.growth.sections
    else:
        # Both slots could hold the payload, but not the five-byte bridge.
        fragment, = fragments
        assert fragment.data == section.data
        assert fragment.address == space.growth.sections[5].start
        assert space.ranges == ranges
        assert not section.instruction_addresses


@pytest.mark.parametrize("reachable", [True, False], ids=["grow", "out-of-range"])
def test_hook_growth_with_distant_import(sample_elf: Path, reachable: bool) -> None:
    from binary.permissions import PermissionRange
    from isa.x86_64 import X86_64ISA
    from recompiler.placement import Object, Relocation, Section, Space, Symbol, place

    entry = 0x401000
    remote = Symbol("remote", "SHN_UNDEF", 0)
    call = Relocation(1, ENUM_RELOC_TYPE_x64["R_X86_64_PLT32"], remote, -4)
    section = Section(".text", bytes.fromhex("e800000000 c3"), 6, 1, [call])
    extension = Object({1: section}, {})
    growth = Growth(ELF(sample_elf))
    hooks = {Symbol("hook", 1, 0): entry}
    if reachable:
        # The entry jump reaches the slot, but only a new section can reach remote.
        slot = PermissionRange(0x1000, 0x1010, 5)
        space = Space([slot], growth)
        imports = {"remote": 0x80400000}
        fragment, = place(extension, space, imports, X86_64ISA(), hook_entries=hooks)
        assert space.ranges == [slot] and fragment.address == growth.sections[5].start
        assert fragment.address + 5 + int.from_bytes(fragment.data[1:5], "little", signed=True) == imports["remote"]
    else:
        # The new section is within entry reach, but the call is still too far.
        with pytest.raises(ValueError, match="R_X86_64_PLT32.*remote.*signed 32-bit"):
            place(extension, Space([], growth), {"remote": 0x100000000}, X86_64ISA(), hook_entries=hooks)
