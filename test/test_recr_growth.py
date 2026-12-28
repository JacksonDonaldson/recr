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
from recr import main
from recompiler.growth import Growth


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
