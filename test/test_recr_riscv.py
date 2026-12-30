"""Cross-build and exercise RISC-V sample executables under QEMU."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import xml.etree.ElementTree as ET

from elftools.elf.elffile import ELFFile
import pytest
import yaml

from binary.binary import Binary
from binary.elf import ELF
from binary.permissions import PermissionRange
from ir import Address
from isa import create_isa
from recr import Hook, _trampoline, _trampoline_window, main
from recompiler import compaction_cache
from recompiler.growth import Growth
from recompiler.placement import Object, Section, Space, Symbol, _Image, place
from recompiler.raw import read_raw_input
from recompiler.target import raw_target
from test.test_recr import _apply_patchstream, _assert_ghidra_matches_elf


TEST = Path(__file__).resolve().parent
FIXTURES = TEST / "fixtures"
RISCV64_CC = shlex.split(os.environ.get("RISCV64_CC", "riscv64-linux-gnu-gcc"))
RISCV64_SYSROOT = os.environ.get("RISCV64_SYSROOT", "/usr/riscv64-linux-gnu")


def _assert_jal_zero(data: bytes, pc: int, destination: int) -> None:
    """RV32I §1.1.5. J-type immediate bits 20, 10:1, 11 and 19:12."""
    word = int.from_bytes(data, "little")
    assert len(data) == 4 and word & 0xFFF == 0x06F
    displacement = (word & 0xFF000) | ((word >> 20 & 1) << 11) | (word >> 20 & 0x7FE)
    assert pc + displacement - ((word >> 31) << 20) == destination


@pytest.mark.parametrize("bits,abi", [(32, "ilp32"), (64, "lp64")])
@pytest.mark.parametrize("extensions,compressed", [
    ("imc", True), ("i_mc", True), ("im_c2", True), ("im2p0c2p0_zicsr", True),
    ("i_zca", True), ("izca1", True), ("i_zicsr_zca1p0", True), ("i_zcmp", True),
    ("i_zicsr_c2", True), ("i_zca1", True), ("imczicsr", True), ("i_zcafoo", False),
    ("izicsr", False), ("i_zicsr", False), ("isstc", False), ("ixtheadcondmov", False),
])
def test_raw_riscv_compressed_extensions(bits: int, abi: str, extensions: str, compressed: bool) -> None:
    march = f"rv{bits}{extensions}"
    target = raw_target(f"riscv{bits}", {"march": march, "abi": abi})
    assert target.compiler_flags[:2] == (f"-march={march}", f"-mabi={abi}")
    assert target.compressed is compressed
    assert target.alignment == (2 if compressed else 4)
    if compressed:
        assert target.padding(2) == b"\x01\x00"
    else:
        with pytest.raises(ValueError, match="4-byte alignment"):
            target.padding(2)


@pytest.mark.parametrize("offset", [0x100000, 0x100002], ids=["last-reachable", "out-of-range"])
def test_trampoline_placement_checks_reach_from_the_return_instruction(offset):
    isa = create_isa("riscv64")
    target = raw_target("riscv64", {"march": "rv64ic", "abi": "lp64"})
    original = 0x400000
    instruction = isa.disassemble(_Image(bytes.fromhex("13051500")), 0)
    instruction.address = original
    hook = Hook("transform", original, (instruction,), b"")
    slot = original + offset
    ranges = [PermissionRange(address, address + 8, 5) for address in (0x10000, slot)]
    space = Space(ranges)

    if offset == 0x100002:
        before = space.ranges.copy()
        with pytest.raises(ValueError, match=r"within jump range of its return to 0x400004"):
            _trampoline(hook, space, isa, target)
        assert space.ranges == before
        return

    trampoline = _trampoline(hook, space, isa, target)
    assert trampoline.address == slot
    _assert_jal_zero(trampoline.data[4:], slot + 4, hook.resume)
    assert slot + 4 - (1 << 20) == hook.resume


@pytest.mark.parametrize("size", [0x1000, 0x8fe, 0x8fc], ids=["interior", "at-end", "too-short"])
def test_trampoline_finds_an_interior_auipc_placement(size: int) -> None:
    isa = create_isa("riscv64")
    target = raw_target("riscv64", {"march": "rv64ic", "abi": "lp64"})
    original = 0xb0005346
    instruction = isa.disassemble(_Image(bytes.fromhex("97 97 2e 00")), 0)
    instruction.address = original
    hook = Hook("transform", original, (instruction,), b"")
    space = Space([PermissionRange(0xb0003a50, 0xb0003a50 + size, 5)])

    if size == 0x8fc:
        before = space.ranges.copy()
        with pytest.raises(ValueError, match="It must be a multiple of 0x1000"):
            _trampoline(hook, space, isa, target)
        assert space.ranges == before
        return

    trampoline = _trampoline(hook, space, isa, target)

    assert trampoline.address == 0xb0004346
    assert trampoline.data == bytes.fromhex("97 a7 2e 00 6f 10 00 00")
    assert trampoline.address + 0x2ea000 == original + 0x2e9000


def test_rv32_trampoline_can_wrap_the_auipc_displacement() -> None:
    isa = create_isa("riscv32")
    target = raw_target("riscv32", {"march": "rv32i", "abi": "ilp32"})
    original, slot = 0x400000, 0x3ff000
    instruction = isa.disassemble(_Image(bytes.fromhex("97 f7 ff 7f")), 0)
    instruction.address = original
    hook = Hook("transform", original, (instruction,), b"")
    space = Space([PermissionRange(slot, slot + 8, 5)])

    trampoline = _trampoline(hook, space, isa, target)

    assert trampoline.address == slot
    assert trampoline.data[:4] == bytes.fromhex("97 07 00 80")
    assert (slot - 0x80000000) & 0xffffffff == original + 0x7ffff000


@pytest.mark.parametrize("bits,abi", [(32, "ilp32"), (64, "lp64")])
def test_auipc_hint_placement(bits: int, abi: str) -> None:
    """RV32I Table 4. Only AUIPC with a real destination needs a page-congruent PC."""
    target = raw_target(f"riscv{bits}", {"march": f"rv{bits}ic", "abi": abi})
    isa = create_isa(target.isa, march=target.march)
    original, slot = 0x400000, 0x400102
    for rd in (0, 1):
        raw = (0x80000017 | rd << 7).to_bytes(4, "little")
        item = isa.disassemble(_Image(raw), 0)
        item.address = original
        hook = Hook("worker", original, (item,), b"")
        window = _trampoline_window(hook, isa, target)
        assert window.alignment == (4096 if rd else 2)
        space = Space([PermissionRange(slot, slot + 8, 5)])
        if rd:
            before = space.ranges.copy()
            with pytest.raises(ValueError, match="cannot relocate"):
                _trampoline(hook, space, isa, target)
            assert space.ranges == before
        else:
            assert window.bounds == window.return_bounds
            placed = _trampoline(hook, space, isa, target)
            assert placed.address == slot and placed.data[:4] == raw

        # The same distinction matters when a compiled hook must be split.
        section = Section(".text.hook", raw + bytes.fromhex("13000000 67800000"), 6, 2)
        space = Space([PermissionRange(site, site + 8, 5) for site in (slot, slot + 16)])
        if rd:
            with pytest.raises(ValueError, match="unrelocated PC-relative operand"):
                place(Object({1: section}, {}), space, {}, isa, target)
        else:
            first, second = place(Object({1: section}, {}), space, {}, isa, target)
            assert first.data[:4] == raw
            _assert_jal_zero(first.data[4:], first.address + 4, second.address)
            assert second.data == section.data[4:]


def test_split_riscv_hook_uses_reachable_first_and_continuation_fragments():
    isa = create_isa("riscv64")
    target = raw_target("riscv64", {"march": "rv64ic", "abi": "lp64"})
    original = 0x400000
    section = Section(".text.hook", b"\x01\x00" * 12 + bytes.fromhex("67800000"), 6, 2)
    symbol = Symbol("hook", 1, 0)
    ranges = [PermissionRange(address, address + size, 5) for address, size in ((0x20000, 28), (0x300100, 16), (0x300200, 16))]
    space = Space(ranges)
    placed = place(Object({1: section}, {}), space, {}, isa, target, hook_entries={symbol: original})

    first, second = placed
    assert {first.address, second.address} == {0x300100, 0x300200}
    assert section.address(symbol.offset) == first.address
    _assert_jal_zero(first.data[-4:], first.address + len(first.data) - 4, second.address)


def test_riscv_entry_jump_range_applies_to_the_symbol_inside_its_section():
    isa = create_isa("riscv64")
    target = raw_target("riscv64", {"march": "rv64ic", "abi": "lp64"})
    original = 0x400000
    section = Section(".text.hook", b"\x01\x00" * 2 + bytes.fromhex("67800000"), 6, 2)
    symbol = Symbol("hook", 1, 4)
    last_target = original + 0xffffe
    slot = last_target - symbol.offset
    ranges = [PermissionRange(address, address + 8, 5) for address in (0x10000, slot)]
    space = Space(ranges)
    placed, = place(Object({1: section}, {}), space, {}, isa, target, hook_entries={symbol: original})

    assert placed.address == slot
    assert section.address(symbol.offset) == last_target
    _assert_jal_zero(target.jump(original, last_target), original, last_target)


@pytest.mark.parametrize("layout", ["intact", "split", "trial", "growth"])
def test_riscv_semihosting_section_placement(layout: str, riscv64_sample: Path) -> None:
    """RV32I §§1.1.5, 1.1.8. The immediate restriction applies at the symbol's final PC."""
    isa = create_isa("riscv64", march="rv64ic")
    target = raw_target("riscv64", {"march": "rv64ic", "abi": "lp64"})
    image = ELF(riscv64_sample)
    slot = (max(start + size for start, size in image.mapped_ranges()) + 4095) & -4096
    symbol = Symbol("hook", 1, 4)
    pc = slot + 4 - 0x30900
    excluded = frozenset(pc + 0x30900 + n * 4096 for n in range(16))
    code = b"\x01\x00" * 12 + bytes.fromhex("67800000")
    section = Section(".text.hook", code, 6, 2, excluded_entries={4: excluded})
    ranges = []
    if layout == "intact":
        ranges.append(PermissionRange(slot, slot + 30, 5))
    elif layout in ("split", "trial"):
        ranges.extend([PermissionRange(slot, slot + 18, 5), PermissionRange(slot + 64, slot + 80, 5)])
    growth = Growth(image, compact=False) if layout in ("trial", "growth") else None
    space = Space(ranges, growth)
    fragments = place(Object({1: section}, {}), space, {}, isa, target, hook_entries={symbol: pc})
    assert section.address(symbol.offset) == slot + 6
    assert target.jump(pc, slot + 6) == bytes.fromhex("6f003310")
    if layout in ("split", "trial"):
        first, second = fragments
        assert first.address == slot + 2 and second.address == slot + 64
        assert first.data[:-4] + second.data == code
        _assert_jal_zero(first.data[-4:], first.address + len(first.data) - 4, second.address)
    else:
        fragment, = fragments
        assert fragment.address == slot + 2 and fragment.data == code
    if growth is not None:
        assert bool(growth.sections) == (layout == "growth")


def _qemu_command(binary: Path, bits: int) -> list[str | Path]:
    variable = f"RISCV{bits}_QEMU"
    qemu = os.environ.get(variable) or shutil.which(f"qemu-riscv{bits}-static")
    qemu = qemu or f"qemu-riscv{bits}"
    sysroot = ["-L", RISCV64_SYSROOT] if bits == 64 else []
    return [*shlex.split(qemu), *sysroot, binary]


@pytest.mark.parametrize("adjust_size,march", [(2, "rv64i_mc"), (4, "rv64im_c2")], ids=["compressed", "mixed-width"])
def test_recr_hooks_a_halfword_aligned_riscv_branch_entry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], adjust_size: int, march: str,
) -> None:
    assembly = tmp_path / "entry.S"
    adjust = "c.addi sp, -16" if adjust_size == 2 else ".insn i 0x13, 0, sp, sp, -16"
    assembly.write_text(f"""
        .text
        .global _start, transform, spare
    _start:
        c.li a0, 0
        jal ra, transform
        c.mv s0, a0
        c.li a0, 7
        jal ra, transform
        c.add a0, s0
        li a7, 93
        ecall
        .balign 4
        c.nop
    transform:
        c.beqz a0, taken
        {adjust}
        c.addi a0, 3
        c.addi sp, 16
        ret
    taken:
        c.li a0, 2
        ret
        .size transform, .-transform
        .balign 4
    spare:
        .zero 128
    """)
    binary = tmp_path / "original"
    subprocess.run([
        *RISCV64_CC, "-march=rv64ic", "-mabi=lp64", "-nostdlib", "-static", "-no-pie",
        "-Wl,--no-relax,-Ttext=0x400000", assembly, "-o", binary,
    ], check=True, capture_output=True)

    with binary.open("rb") as stream:
        elf = ELFFile(stream)
        symbols = elf.get_section_by_name(".symtab")
        transform, = symbols.get_symbol_by_name("transform")
        taken, = symbols.get_symbol_by_name("taken")
        spare, = symbols.get_symbol_by_name("spare")
        entry, length = transform["st_value"], transform["st_size"]
        slot = spare["st_value"]
        section = elf.get_section_by_name(".text")
        text = dict(start_address=section["sh_addr"], file_offset=section["sh_offset"],
                    length=section["sh_size"], permissions="rx")
    assert entry % 4 == 2
    window_size = 2 + adjust_size
    resume = entry + window_size
    layout = {
        "binary": binary.name, "isa": "riscv64", "riscv": {"march": march, "abi": "lp64"},
        "regions": [text], "freed": [{"address": slot, "length": 128, "permissions": "rx"}],
        "entry_points": [resume],
        "functions": {"transform": dict(start_address=entry, length=length, declaration="int transform(int value);")},
    }
    manifest, source, output, receipt = (tmp_path / name for name in ("raw.yaml", "hook.re.c", "hooked", "receipt"))
    manifest.write_text(yaml.safe_dump(layout))
    source.write_text("int @transform(int value) { return transform(value) + 10; }\n")
    args = [str(manifest), str(source), "--codezipless", "--cc", shlex.join(RISCV64_CC),
            "-o", str(output), "-r", str(receipt)]

    assert subprocess.run(_qemu_command(binary, 64)).returncode == 12
    assert main(args) == 0
    assert subprocess.run(_qemu_command(output, 64)).returncode == 32

    original, rewritten = Binary(binary), Binary(output)
    isa = create_isa("riscv64")
    destination = Address.absolute(taken["st_value"])
    assert isa.disassemble(original, entry).flows_to == [destination, Address.absolute(entry + 2)]
    assert len(output.read_bytes()) == len(binary.read_bytes())
    assert rewritten.read(entry, 1) == b"\x6f"  # jal zero, hook, directly at the halfword-aligned entry
    if adjust_size == 4:
        assert rewritten.read(entry + 4, 2) == b"\x01\x00"  # c.nop over the last parcel of the moved addi
    assert rewritten.read(resume, length - window_size) == original.read(resume, length - window_size)
    assert isa.disassemble(rewritten, slot).flows_to == [destination, Address.absolute(slot + 2)]
    assert rewritten.read(slot + 2, adjust_size) == original.read(entry + 2, adjust_size)
    _assert_jal_zero(rewritten.read(slot + window_size, 4), slot + window_size, resume)

    previous = output.read_bytes(), receipt.read_bytes()
    layout["riscv"]["march"] = "rv64izicsr"
    manifest.write_text(yaml.safe_dump(layout))
    assert main(args) == 1
    assert f"Is at {entry:#x}, length {length:#x}, but must be aligned to 0x4" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous

    layout["riscv"]["march"] = march
    layout["entry_points"] = [entry + 2]
    manifest.write_text(yaml.safe_dump(layout))
    assert main(args) == 1
    assert f"has a reference into its entry window [{entry:#x}, {resume:#x}) at {entry + 2:#x}" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous


def _run_riscv(binary: Path) -> str:
    result = subprocess.run(_qemu_command(binary, 64), check=True, text=True, capture_output=True)
    return result.stdout


def _build_sample(binary: Path, *extra: str) -> None:
    subprocess.run([
        *RISCV64_CC, "-O0", "-g3", "-fno-omit-frame-pointer", "-fno-inline",
        "-fno-pie", "-no-pie", str(TEST / "sample.c"), *extra, "-o", binary,
    ], check=True, capture_output=True)


@pytest.fixture(scope="module")
def riscv64_sample(tmp_path_factory: pytest.TempPathFactory) -> Path:
    binary = tmp_path_factory.mktemp("sample-rv64") / "sample"
    _build_sample(binary)
    return binary


def test_sample_c_runs_on_riscv64(riscv64_sample: Path) -> None:
    assert _run_riscv(riscv64_sample).splitlines() == [
        "total=9836 factorial=720 first=1 last=9",
        "global_string=global string other_global_string=other global string",
    ]


@pytest.fixture(scope="module")
def riscv64_hook_image(tmp_path_factory: pytest.TempPathFactory) -> Path:
    binary = tmp_path_factory.mktemp("recr-rv64") / "sample"
    _build_sample(
        binary, str(FIXTURES / "recr_space_riscv64.S"), str(FIXTURES / "recr_scale.c"),
        "-Wl,--section-start=.recr_space=0x80000",
    )
    return binary


@pytest.fixture(scope="module")
def riscv64_hook_xml(riscv64_hook_image: Path, ghidra_export: Callable[[Path], Path]) -> Path:
    return ghidra_export(riscv64_hook_image)


def test_riscv64_ghidra_export_matches_hook_image(riscv64_hook_image: Path, riscv64_hook_xml: Path) -> None:
    _assert_ghidra_matches_elf(
        riscv64_hook_image, riscv64_hook_xml, "riscv64", "main", "min_int", "recr_spare_a", "recr_scale",
    )


def test_recr_hooks_the_riscv64_sample(
    riscv64_hook_image: Path, riscv64_hook_xml: Path, tmp_path: Path,
) -> None:
    output = tmp_path / "hooked"
    assert main([
        str(riscv64_hook_image), str(riscv64_hook_xml), str(FIXTURES / "sample.re.c"),
        "-o", str(output), "--cc", shlex.join(RISCV64_CC),
    ]) == 0
    assert output.stat().st_size == riscv64_hook_image.stat().st_size
    assert _run_riscv(output).splitlines() == [
        "min_int just got called",
        "original min_int=3 add=6 subtract=1",
        "typed result=2.5",
        "in hook: global_string=alobal string other_global_string=cook global string",
        "total=9835 factorial=720 first=1 last=9",
        "global_string=alobal string other_global_string=other global string",
    ]
    original, rewritten = Binary(riscv64_hook_image), Binary(output)
    entry = original.symbol_address("min_int")
    assert entry is not None
    assert rewritten.read(entry, 1) == b"\x6f"  # jal zero, hook


def test_recr_splits_riscv64_code_and_relinks_pcrel_pairs(
    riscv64_hook_image: Path, riscv64_hook_xml: Path, tmp_path: Path,
) -> None:
    library = tmp_path / "library.c"
    library.write_text("int bonus(int arg) { return arg + 5; }\n")
    obj = tmp_path / "library.o"
    archive = tmp_path / "libbonus.a"
    subprocess.run([*RISCV64_CC, "-Os", "-mno-relax", "-c", library, "-o", obj], check=True)
    subprocess.run(["ar", "rcs", archive, obj], check=True)
    source = tmp_path / "split.re.c"
    source.write_text(r'''
        extern int bonus(int);
        int @min_int(int a, int b) {
            if (b) __asm__ volatile(".rept 280\n nop\n .endr");
            global_string[0] = 'b';
            return min_int(bonus(a), b);
        }
    ''')
    output = tmp_path / "split"
    receipt = tmp_path / "receipt.yaml"
    assert main([
        str(riscv64_hook_image), str(riscv64_hook_xml), str(source), "-o", str(output),
        "-r", str(receipt), "--cc", shlex.join(RISCV64_CC), "--", "-mcmodel=medany",
        str(archive),
    ]) == 0
    assert _run_riscv(output).splitlines() == [
        "total=9841 factorial=720 first=1 last=9",
        "global_string=blobal string other_global_string=other global string",
    ]
    modified = yaml.safe_load(receipt.read_text())["modified"]
    assert sum(region["address"] >= 0x80000 and region["length"] >= 100 for region in modified) >= 2


def test_recr_hooks_a_riscv64_variadic_method(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "app.c"
    source.write_text("""
        #include <stdarg.h>
        struct main_app { int base; };
        __attribute__((noipa))
        int AppVprintf(struct main_app *self, char *format, ...) {
            va_list args;
            va_start(args, format);
            int total = self->base + *format;
            for (int i = 1; i <= 8; i++)
                total += i * va_arg(args, int);
            va_end(args);
            return total;
        }
        void _start(void) {
            struct main_app app = {3};
            char format[] = {7, 0};
            register long result asm("a0") = AppVprintf(&app, format, 1, 2, 3, 4, 5, 6, 7, 8);
            register long syscall asm("a7") = 93;
            asm volatile("ecall" : : "r"(result), "r"(syscall) : "memory");
            __builtin_unreachable();
        }
    """, encoding="utf-8")
    binary = tmp_path / "app"
    subprocess.run([
        *RISCV64_CC, "-march=rv64gc", "-mabi=lp64d", "-Os", "-fno-pie", "-no-pie",
        "-fno-stack-protector", "-ffreestanding", "-nostdlib", "-static",
        "-Wl,--no-relax,--section-start=.recr_space=0x80000", source,
        FIXTURES / "recr_space_riscv64.S", "-o", binary,
    ], check=True, capture_output=True)
    root = ET.Element("PROGRAM")
    ET.SubElement(root, "PROCESSOR", LANGUAGE_PROVIDER="RISCV:LE:64:default:gcc")
    ET.SubElement(ET.SubElement(root, "DATATYPES"), "STRUCTURE", NAME="main_app", NAMESPACE="/", SIZE="0x4")
    functions = ET.SubElement(root, "FUNCTIONS")
    with binary.open("rb") as stream:
        symbols = ELFFile(stream).get_section_by_name(".symtab")
        for symbol in symbols.iter_symbols():
            name = symbol.name
            if name not in ("_start", "AppVprintf") and not name.startswith("recr_spare_"):
                continue
            start = symbol["st_value"]
            qualified = "main_app::AppVprintf" if name == "AppVprintf" else name
            function = ET.SubElement(functions, "FUNCTION", NAME=qualified, ENTRY_POINT=f"ram:{start:x}")
            if name == "AppVprintf":
                ET.SubElement(function, "RETURN_TYPE", DATATYPE="int")
            ET.SubElement(function, "ADDRESS_RANGE", START=f"ram:{start:x}", END=f"ram:{start + symbol['st_size'] - 1:x}")
            if name == "AppVprintf":
                ET.SubElement(function, "TYPEINFO_CMT").text = "int __thiscall AppVprintf(char * format, ...)"
                receiver = ET.SubElement(function, "REGISTER_VAR", NAME="this", REGISTER="a1",
                                         DATATYPE="main_app *", DATATYPE_NAMESPACE="/")
                ET.SubElement(function, "REGISTER_VAR", NAME="format", REGISTER="a1", DATATYPE="char *")
    export, hook = tmp_path / "app.xml", tmp_path / "hook.re.c"
    hook.write_text("""
        #include <stdarg.h>
        int @AppVprintf(struct main_app *self, char *format, ...) {
            va_list args;
            va_start(args, format);
            int values[8];
            for (int i = 0; i < 8; i++)
                values[i] = va_arg(args, int);
            va_end(args);
            return AppVprintf(self, format, values[0], values[1], values[2], values[3],
                              values[4], values[5], values[6], values[7]) + 5;
        }
    """, encoding="utf-8")
    output, receipt = tmp_path / "hooked", tmp_path / "receipt"
    output.write_bytes(b"previous binary")
    receipt.write_bytes(b"previous receipt")
    command = [str(binary), str(export), str(hook), "-o", str(output), "-r", str(receipt),
               "--cc", shlex.join(RISCV64_CC)]

    ET.ElementTree(root).write(export)
    assert main(command) == 1
    assert "no usable prototype for 'main_app::AppVprintf'" in capsys.readouterr().err
    assert output.read_bytes() == b"previous binary"
    assert receipt.read_bytes() == b"previous receipt"

    receiver.set("REGISTER", "a0")
    ET.ElementTree(root).write(export)
    assert main(command) == 0
    assert subprocess.run(_qemu_command(binary, 64)).returncode == 214
    assert subprocess.run(_qemu_command(output, 64)).returncode == 219


@pytest.mark.parametrize("pie", [False, True], ids=["exec", "pie"])
def test_recr_hooks_a_riscv32_elf_without_compressed_instructions(tmp_path: Path, pie: bool) -> None:
    assembly = tmp_path / "bare.S"
    assembly.write_text("""
        .text
        .option norvc
        .global _start, transform, spare, adjustment
    _start:
        addi a0,zero,7
        jal ra,transform
        addi a7,zero,93
        ecall
        .size _start, .-_start
    transform:
        addi a0,a0,1
        addi a0,a0,2
        jalr zero,0(ra)
        .size transform, .-transform
    spare:
        .fill 31,4,0x00000013
        jalr zero,0(ra)
        .size spare, .-spare
        .data
        .align 2
    adjustment:
        .word 5
    """)
    binary = tmp_path / "bare"
    link = ["-pie", "-Wl,--no-dynamic-linker"] if pie else ["-static", "-no-pie"]
    subprocess.run([
        *RISCV64_CC, "-march=rv32i", "-mabi=ilp32", "-nostdlib", *link,
        "-Wl,--no-relax", assembly, "-o", binary,
    ], check=True)
    root = ET.Element("PROGRAM")
    ET.SubElement(root, "PROCESSOR", LANGUAGE_PROVIDER="RISCV:LE:32:default:gcc")
    functions = ET.SubElement(root, "FUNCTIONS")
    with binary.open("rb") as stream:
        elf = ELFFile(stream)
        assert elf.header.e_type == ("ET_DYN" if pie else "ET_EXEC")
        symbols = elf.get_section_by_name(".symtab")
        adjustment, = symbols.get_symbol_by_name("adjustment")
        ET.SubElement(
            ET.SubElement(root, "SYMBOL_TABLE"), "SYMBOL",
            NAME="adjustment", ADDRESS=f"{adjustment['st_value']:x}",
        )
        for name in ("_start", "transform", "spare"):
            symbol, = symbols.get_symbol_by_name(name)
            start = symbol["st_value"]
            function = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=f"{start:x}")
            ET.SubElement(function, "ADDRESS_RANGE", START=f"{start:x}", END=f"{start + symbol['st_size'] - 1:x}")
            if name == "transform":
                ET.SubElement(function, "RETURN_TYPE", DATATYPE="int")
                ET.SubElement(function, "TYPEINFO_CMT").text = "int transform(int arg)"
    export = tmp_path / "bare.xml"
    ET.ElementTree(root).write(export)
    source = tmp_path / "hook.re.c"
    source.write_text("extern int adjustment; int @transform(int arg) { return transform(arg) + adjustment; }\n")
    output = tmp_path / "hooked"
    patch = tmp_path / "hooked.patch"
    args = [str(binary), str(export), str(source), "--cc", shlex.join(RISCV64_CC)]
    assert main([*args, "-o", str(output), "-p", str(patch)]) == 0
    assert _apply_patchstream(Binary(binary), patch.read_bytes(), "I") == output.read_bytes()
    assert subprocess.run(_qemu_command(binary, 32)).returncode == 10
    assert subprocess.run(_qemu_command(output, 32)).returncode == 15


@pytest.mark.parametrize("bits,abi", [(32, "ilp32"), (64, "lp64")])
@pytest.mark.parametrize("lead,arch", [("", "i"), ("1308", "ic"), ("4300", "gc")],
                         ids=["word", "split", "fmadd"])
@pytest.mark.parametrize("hook", ["@", "@@"])
def test_riscv_semihosting_trampoline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bits: int, abi: str, lead: str, arch: str, hook: str,
) -> None:
    """RV32I §1.1.8. Moving the entry marker turns a semihosting call into a breakpoint."""
    image, manifest, source = (tmp_path / name for name in ("image.bin", "raw.yaml", "hook.re.c"))
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    base = 0x400000
    # With compression the marker can span ADDI or FMADD.S and C.ADDI4SPN.
    prefix = bytes.fromhex(lead + "1310f001 73001000")
    manifest.write_text(yaml.safe_dump({
        "binary": image.name, "isa": f"riscv{bits}", "riscv": {"march": f"rv{bits}{arch}", "abi": abi},
        "regions": [dict(start_address=base, file_offset=0, length=544, permissions="rx")],
        "functions": {"worker": dict(start_address=base, length=len(prefix) + 8, declaration="int worker(void);")},
        "freed": [dict(address=base + 32, length=512, permissions="rx")],
    }))
    source.write_text(f"int {hook}worker(void) {{ return worker() + 1; }}")
    args = [str(manifest), str(source), "--codezipless", "--cc", shlex.join(RISCV64_CC),
            "-o", str(output), "-r", str(receipt)]
    # An exit shift of six leaves the entry HINT independent.
    image.write_bytes((prefix + bytes.fromhex("13506040 67800000")).ljust(544, b"\x00"))
    assert main(args) == 0
    previous = output.read_bytes(), receipt.read_bytes()
    assert prefix[:4] in previous[0][32:]
    capsys.readouterr()
    image.write_bytes((prefix + bytes.fromhex("13507040 67800000")).ljust(544, b"\x00"))
    assert main(args) == 1
    assert "semihosting" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("bits,abi", [(32, "ilp32"), (64, "lp64")])
@pytest.mark.parametrize("hook", ["@", "@@"])
@pytest.mark.parametrize("original", [True, False], ids=["resume", "replace"])
def test_riscv_semihosting_entry_jump(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bits: int, abi: str, hook: str, original: bool,
) -> None:
    """RV32I §§1.1.5, 1.1.8. The new JAL must not turn EBREAK into a service call."""
    base = 0x400000
    image, manifest, source = (tmp_path / name for name in ("image.bin", "raw.yaml", "hook.re.c"))
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    value = "worker() + 1" if original else "17"
    source.write_text(f"int {hook}worker(void) {{ return {value}; }}")
    args = [str(manifest), str(source), "--codezipless", "--cc", shlex.join(RISCV64_CC),
            "-o", str(output), "-r", str(receipt)]

    def prepare(size: int, shift: int = 7) -> None:
        # ADDI a6,tp,257 ends in 1210. The debugger checks the last
        # parcel of the entry jump and the following C.ADDI4SPN.
        code = bytes.fromhex(f"13081210 f001 73001000 1350{shift << 4:02x}40 67800000")
        slots = [(0x1000, 8), (0x30900, size)] if original else [(0x30900, size)]
        regions = [dict(start_address=base, file_offset=0, length=len(code), permissions="rx")]
        for offset, length in slots:
            regions.append(dict(start_address=base + offset, file_offset=len(code), length=length, permissions="rx"))
            code += bytes(length)
        image.write_bytes(code)
        manifest.write_text(yaml.safe_dump({
            "binary": image.name, "isa": f"riscv{bits}", "riscv": {"march": f"rv{bits}ic", "abi": abi},
            "regions": regions,
            "functions": {"worker": dict(start_address=base, length=18, declaration="int worker(void);")},
            "freed": [dict(address=base + offset, length=length, permissions="rx") for offset, length in slots],
        }))

    # JAL x0,+0x30900 encodes as 6f001310. The first eight free bytes
    # hold ADDI and the jump back to C.ADDI4SPN.
    prepare(512)
    assert main(["--plan", *args]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert main(args) == 0
    data = output.read_bytes()
    assert data[2:6] != bytes.fromhex("1310f001")
    assert data[4:18] == image.read_bytes()[4:18]
    if original:
        assert plan["trampolines"]["worker"]["address"] == base + 0x1000
        assert data[18:22] == bytes.fromhex("13081210")
        _assert_jal_zero(data[22:26], base + 0x1004, base + 4)
    else:
        assert not plan["trampolines"]
    text, = [s for s in plan["sections"] if s["permissions"] == "rx" and s["size"]]
    align = text["placement_alignment"]
    _assert_jal_zero(data[:4], base, base + 0x30900 + align)

    # With only one placement, the exact exit shift determines eligibility.
    if original:
        assert text["size"] > 8
    prepare(text["size"], 6)
    assert main(args) == 0
    previous = output.read_bytes(), receipt.read_bytes()
    assert previous[0][:6] == bytes.fromhex("6f001310 f001")
    capsys.readouterr()
    prepare(text["size"])
    for options in (["--plan"], []):
        assert main([*options, *args]) == 1
        assert "semihosting" in capsys.readouterr().err
        assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("bits,abi", [(32, "ilp32"), (64, "lp64")])
@pytest.mark.parametrize("hook", ["@", "@@"])
@pytest.mark.parametrize("offset", [0, 8, 10], ids=["entry", "external-breakpoint", "exit-parcel"])
def test_riscv_semihosting_replacement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bits: int, abi: str, hook: str, offset: int,
) -> None:
    """RV32I §1.1.8. The debugger reads both markers even across function extents."""
    base = 0x400000
    image, manifest, source = (tmp_path / name for name in ("image.bin", "raw.yaml", "hook.re.c"))
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    source.write_text(f"int {hook}worker(void) {{ return 17; }}")
    manifest.write_text(yaml.safe_dump({
        "binary": image.name, "isa": f"riscv{bits}", "riscv": {"march": f"rv{bits}ic", "abi": abi},
        "regions": [dict(start_address=base, file_offset=0, length=544, permissions="rx")],
        "functions": {"worker": dict(start_address=base + offset, length=16 - offset,
                                     declaration="int worker(void);")},
        "freed": [dict(address=base + 32, length=512, permissions="rx")],
    }))
    args = [str(manifest), str(source), "--cc", shlex.join(RISCV64_CC), "-o", str(output), "-r", str(receipt)]
    image.write_bytes(bytes.fromhex("1310f001 73001000 13506040 67800000").ljust(544, b"\x00"))
    assert main(["--codezipless", *args]) == 0
    previous = output.read_bytes(), receipt.read_bytes()
    assert previous[0][:offset] == image.read_bytes()[:offset]
    _assert_jal_zero(previous[0][offset:offset + 4], base + offset, base + 32)
    capsys.readouterr()
    image.write_bytes(bytes.fromhex("1310f001 73001000 13507040 67800000").ljust(544, b"\x00"))
    for options in (["--plan", "--codezipless"], ["--codezipless"], []):
        assert main([*options, *args]) == 1
        assert "semihosting" in capsys.readouterr().err
        assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("bits,abi", [(32, "ilp32"), (64, "lp64")])
@pytest.mark.parametrize("external", [False, True], ids=["internal", "neighbor"])
def test_riscv_semihosting_replacement_body(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bits: int, abi: str, external: bool,
) -> None:
    """Keep debugger-visible markers even when there is no import of the old body."""
    base = 0x400000
    image, manifest, source = (tmp_path / name for name in ("image.bin", "raw.yaml", "hook.re.c"))
    output = tmp_path / "output"
    source.write_text("int @worker(void) { return 17; }")
    # In the short function, JAL x0,+0x30902 ends in 33 10. Reusing
    # its bytes could supply 13 10 to a neighboring EBREAK instead.
    length = 8 if external else 20
    entry = "6f003310 f001" if external else "1310f001"
    manifest.write_text(yaml.safe_dump({
        "binary": image.name, "isa": f"riscv{bits}", "riscv": {"march": f"rv{bits}ic", "abi": abi},
        "regions": [dict(start_address=base, file_offset=0, length=544, permissions="rx")],
        "functions": {"worker": dict(start_address=base, length=length, declaration="int worker(void);")},
        "freed": [dict(address=base + 32, length=512, permissions="rx")],
    }))
    args = [str(manifest), str(source), "--cc", shlex.join(RISCV64_CC), "-o", str(output)]
    for shift in (6, 7):
        code = bytes.fromhex(f"13051500 {entry} 73001000 1350{shift << 4:02x}40 67800000")
        image.write_bytes(code.ljust(544, b"\x00"))
        assert main(["--plan", *args]) == 0
        plan = json.loads(capsys.readouterr().out)
        if shift == 6:
            assert plan["replacements"] == {"worker": {"address": base + 4, "size": length - 4}}
        else:
            assert plan["replacements"] == {}
            assert main(args) == 0
            assert output.read_bytes()[4:len(code)] == code[4:]


@pytest.mark.parametrize("bits,abi", [(32, "ilp32"), (64, "lp64")])
def test_riscv_profile_reaches_raw_hooks(tmp_path, capsys, monkeypatch, bits, abi):
    image = tmp_path / "img.bin"
    image.write_bytes(bytes.fromhex("42b842be") + bytes(60))
    manifest = tmp_path / "image.yaml"
    monkeypatch.setattr(compaction_cache, "_directory", lambda uid: tmp_path / "cache")

    def inspect(arch: str, length: int = 4):
        manifest.write_text(yaml.safe_dump({
            "binary": image.name, "isa": f"riscv{bits}", "riscv": {"march": f"rv{bits}{arch}", "abi": abi},
            "regions": [{"file_offset": 0, "length": 64, "permissions": "rx", "start_address": 4096}],
            "functions": {"worker": {"start_address": 4096, "length": length, "declaration": "int worker(void);"}},
        }))
        assert main(["--inspect", str(manifest), "worker", "--json"]) == 0
        raw = read_raw_input(manifest)
        assert raw.binary.riscv_march == raw.exports.target.march == f"rv{bits}{arch}"
        key = compaction_cache.entry_path(raw, frozenset(), frozenset())
        assert key is not None
        return json.loads(capsys.readouterr().out)["entries"][0], key

    push_pop, compressed = inspect("im_zca_zcmp")
    assert push_pop["hook"] == "@" and push_pop["normal_error"] is None
    stores, double = inspect("gc")
    assert stores["normal_error"]["reason"] == "extent-fallthrough"
    assert compressed != double

    # Zcmp and the double stores enabled by GC occupy the same space.
    config = yaml.safe_load(manifest.read_text())
    config["riscv"]["march"] += "_zcmp"
    manifest.write_text(yaml.safe_dump(config))
    source, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    source.write_text("int @worker(void) { return 5; }\n")
    output.write_bytes(b"existing binary")
    receipt.write_bytes(b"existing receipt")
    assert main([str(manifest), str(source), "-o", str(output), "-r", str(receipt)]) == 1
    assert "incompatible RISC-V extensions" in capsys.readouterr().err
    assert output.read_bytes() == b"existing binary"
    assert receipt.read_bytes() == b"existing receipt"

    image.write_bytes(bytes.fromhex("1730120067800000") + bytes(56))
    pad, _ = inspect("i_zicfilp", 8)
    assert pad["window"] == [4100, 4104]
    auipc, _ = inspect("i", 8)
    assert auipc["window"] == [4096, 4100]
    assert image.read_bytes()[:8].hex() == "1730120067800000"


@pytest.mark.parametrize("length", [12, 14, 16])
def test_zicfilp_trampoline_alignment(length: int) -> None:
    target = raw_target("riscv64", {"march": "rv64ic_zicfilp", "abi": "lp64"})
    isa = create_isa("riscv64", march=target.march)
    item = isa.disassemble(_Image(bytes.fromhex("13000000")), 0)
    item.address = 0x1004
    pad = bytes.fromhex("17301200")
    hook = Hook("subject", item.address, (item,), pad)
    space = Space([PermissionRange(0x2002, 0x2002 + length, 5)])
    if length == 12:
        previous = space.ranges.copy()
        with pytest.raises(ValueError, match="LPAD"):
            _trampoline(hook, space, isa, target)
        assert space.ranges == previous
    else:
        result = _trampoline(hook, space, isa, target)
        assert result.address == 0x2004
        assert result.data[:4] == pad
