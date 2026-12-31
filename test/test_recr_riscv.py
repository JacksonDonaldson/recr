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
from binary.raw import RawBinary, Region
from ir import Address
from isa import create_isa
from recr import Hook, _trampoline, _trampoline_window, main
from recompiler import compaction_cache, riscv
from recompiler.growth import Growth
from recompiler.placement import Object, Relocation, Section, Space, Symbol, _Image, place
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
@pytest.mark.parametrize("pc", [0x1000, 0x1002])
@pytest.mark.parametrize("lead", ["", "0100"])
def test_misa_trampoline_placement(bits: int, abi: str, pc: int, lead: str) -> None:
    target = raw_target(f"riscv{bits}", {"march": f"rv{bits}ic_zicsr", "abi": abi})
    isa = create_isa(target.isa, march=target.march)
    for raw, clears_c in (("73701230", True), ("73700230", False)):
        code = bytes.fromhex(lead + raw)
        instructions = []
        offset = 0
        while offset < len(code):
            item = isa.disassemble(_Image(code), offset)
            item.address += pc
            instructions.append(item)
            offset += item.length
        hook = Hook("worker", pc, tuple(instructions), b"")
        window = _trampoline_window(hook, isa, target)
        assert (window.alignment, window.residue) == ((4, pc % 4) if clears_c else (2, 0))
        size = len(code) + 4
        start = pc + 0x102
        for extra in (0, 4):
            space = Space([PermissionRange(start, start + size + extra, 5)])
            if clears_c and extra == 0:
                before = space.ranges.copy()
                with pytest.raises(ValueError, match="misa"):
                    _trampoline(hook, space, isa, target)
                assert space.ranges == before
                continue
            fragment = _trampoline(hook, space, isa, target)
            assert fragment.address == start + (2 if clears_c else 0)
            assert fragment.data[:-4] == code
            _assert_jal_zero(fragment.data[-4:], fragment.address + len(code), hook.resume)


@pytest.mark.parametrize("bits,abi", [(32, "ilp32"), (64, "lp64")])
@pytest.mark.parametrize("prefix", [6, 8], ids=["suppressed", "effective"])
@pytest.mark.parametrize("split", [False, True])
def test_misa_section_placement(bits: int, abi: str, prefix: int, split: bool) -> None:
    """Keep a compiled write at its section-relative word position, even across a bridge."""
    target = raw_target(f"riscv{bits}", {"march": f"rv{bits}ic_zicsr", "abi": abi})
    isa = create_isa(target.isa, march=target.march)
    lead = bytes.fromhex("0100") * (prefix // 2)
    for op, sensitive in (("73701230", True), ("73601230", False)):
        tail = bytes.fromhex(op + "67800000")
        section = Section(".text.worker", lead + tail, 6, 2)
        if split:
            # The larger range fits the prefix and a JAL. The smaller
            # range fits the write and RET at two adjacent halfwords.
            slot = 0x2000 + ((prefix + 2) % 4)
            ranges = [PermissionRange(0x1000, 0x100c, 5), PermissionRange(slot, slot + 10, 5)]
        else:
            slot = 0x1002
            ranges = [PermissionRange(slot, slot + len(section.data) + 2, 5)]
        fragments = place(Object({1: section}, {}), Space(ranges), {}, isa, target)
        address = slot + (2 if sensitive else 0)
        if split:
            first, second = fragments
            assert first.data[:-4] == lead and second.data == tail
            assert second.address == address
            _assert_jal_zero(first.data[-4:], first.address + prefix, second.address)
        else:
            fragment, = fragments
            assert fragment.address == address and fragment.data == section.data
        if sensitive:
            assert section.address(prefix) % 4 == prefix % 4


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


@pytest.mark.parametrize("bits,abi", [(32, "ilp32"), (64, "lp64")])
def test_misa_hook_preserves_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bits: int, abi: str,
) -> None:
    image, manifest, source = (tmp_path / name for name in ("image.bin", "raw.yaml", "hook.re.c"))
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    source.write_text("int @worker(void) { return worker() + 1; }")
    args = [str(manifest), str(source), "--codezipless", "--cc", shlex.join(RISCV64_CC),
            "-o", str(output), "-r", str(receipt)]
    base = 0x400000

    def prepare(slot: int, size: int, restore: str = "73601230", text_offset: int = 0x2000) -> None:
        # A compressed hook can return from the original after it restores C.
        code = bytes.fromhex("73701230" + restore + "67800000")
        image.write_bytes(code + bytes(8 + size))
        regions = [dict(start_address=base, file_offset=0, length=len(code), permissions="rx")]
        freed = []
        for start, offset, length in ((slot, len(code), 8), (base + text_offset, len(code) + 8, size)):
            regions.append(dict(start_address=start, file_offset=offset, length=length, permissions="rx"))
            freed.append(dict(address=start, length=length, permissions="rx"))
        manifest.write_text(yaml.safe_dump({
            "binary": image.name, "isa": f"riscv{bits}",
            "riscv": {"march": f"rv{bits}ic_zicsr", "abi": abi}, "regions": regions, "freed": freed,
            "functions": {"worker": dict(start_address=base, length=len(code), declaration="int worker(void);")},
        }))

    prepare(base + 0x1000, 512)
    assert main(["--plan", *args]) == 0
    plan = json.loads(capsys.readouterr().out)
    text, = [s for s in plan["sections"] if s["permissions"] == "rx" and s["size"]]
    assert text["size"] > 8
    prepare(base + 0x1000, text["size"])
    assert main(args) == 0
    previous = output.read_bytes(), receipt.read_bytes()
    assert previous[0][4:12] == bytes.fromhex("73601230 67800000")
    assert previous[0][12:16] == bytes.fromhex("73701230")
    _assert_jal_zero(previous[0][16:20], base + 0x1004, base + 4)
    capsys.readouterr()
    prepare(base + 0x1002, text["size"])
    for options in (["--plan"], []):
        assert main([*options, *args]) == 1
        # Rejecting the eight-byte slot forces the trampoline into the
        # only space large enough for the compiled hook.
        failure = capsys.readouterr()
        assert "insufficient cleared executable space" in failure.err
        if options:
            replay = json.loads(failure.out)["trampolines"]["worker"]
            assert (replay["address"], replay["alignment"], replay["residue"]) == (base + 0x2000, 4, 0)
        assert (output.read_bytes(), receipt.read_bytes()) == previous

    # With no alternative slot the diagnostic fallback attempts the
    # misaligned address. The encoder itself must reject this move.
    prepare(base + 0x1002, 2)
    assert main(args) == 1
    assert "misa" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous

    # A word-aligned trampoline alone does not protect the compiled
    # continuation. Try no restore, the wrong mask and another CSR.
    for restore in ("", "73601130", "73600234"):
        prepare(base + 0x1000, 512, restore)
        assert main(args) == 1
        assert "misa.C" in capsys.readouterr().err
        assert (output.read_bytes(), receipt.read_bytes()) == previous

    # Make the object alignment two, even though every instruction is a word.
    # The original only changes misa, so t0 can hold the outer return address.
    source.write_text(
        '__attribute__((naked, aligned(2))) int @worker(void) {'
        ' __asm__(".option norvc\\n mv t0,ra\\n call worker\\n addi a0,a0,1\\n jr t0"); }'
    )
    for restore, alignment in (("73601230", 2), ("", 4)):
        prepare(base + 0x1000, 22, restore, 0x2002)
        assert main(["--plan", *args]) == 0
        text, = [s for s in json.loads(capsys.readouterr().out)["sections"] if s["permissions"] == "rx"]
        assert (text["size"], text["alignment"], text["placement_alignment"]) == (20, 2, alignment)
        assert text["placements"] == [dict(address=base + 0x2000 + alignment, size=20)]
    assert main(args) == 0
    code = output.read_bytes()
    _assert_jal_zero(code[:4], base, base + 0x2004)
    assert code[4:12] == bytes.fromhex("67800000 73701230")
    _assert_jal_zero(code[12:16], base + 0x1004, base + 4)
    # The AUIPC/JALR pair at +0x2008 targets +0x1000 with link +0x2010.
    assert code[16:] == bytes.fromhex("0000 93820000 97f0ffff e78080ff 13051500 67800200")
    previous = code, receipt.read_bytes()
    capsys.readouterr()
    prepare(base + 0x1000, 20, "", 0x2002)
    assert main(args) == 1
    assert "insufficient cleared executable space" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("bits,abi", [(32, "ilp32"), (64, "lp64")])
def test_misa_growth_retry(tmp_path: Path, capsys: pytest.CaptureFixture[str], bits: int, abi: str) -> None:
    """Retry the call to remote at the page boundary after compact growth exceeds JAL reach."""
    image, export, source, output = (tmp_path / name for name in ("elf", "image.xml", "hook.re.c", "out"))
    subprocess.run([
        *RISCV64_CC, f"-march=rv{bits}ic_zicsr", f"-mabi={abi}", "-nostdlib", "-static", "-no-pie",
        "-Wl,--no-relax,-Ttext=0x400000,--section-start=.far=0x4ff000", "-x", "assembler", "-", "-o", image,
    ], input=b"""
        .text
        .option norvc
        .org 0x100
        csrci misa,4
        ret
        .org 0x800
        .globl _start
    _start:
        nop
        ret
        nop
        ret
        .section .far,"a"
        .byte 1
    """, check=True)
    # The first JAL would be at 0x50061c, out of range of 0x400100.
    original = image.read_bytes()
    image.write_bytes(original + bytes((0x600 - len(original)) % 4096))
    root = ET.Element("PROGRAM")
    ET.SubElement(root, "PROCESSOR", LANGUAGE_PROVIDER=f"RISCV:LE:{bits}:default:gcc")
    functions = ET.SubElement(root, "FUNCTIONS")
    for name, start in (("remote", 0x400100), ("target", 0x400800), ("other", 0x400808)):
        node = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=f"{start:x}")
        ET.SubElement(node, "ADDRESS_RANGE", START=f"{start:x}", END=f"{start + 7:x}")
        ET.SubElement(node, "TYPEINFO_CMT").text = f"int {name}(void)"
    ET.ElementTree(root).write(export)
    # The unrelated hook gets 22 bytes. Its successor needs an extra
    # two-byte gap on the retry even though its ELF alignment is two.
    source.write_text(
        '__attribute__((naked, aligned(2))) int @other(void) {'
        ' __asm__(".option rvc\\n .rept 10\\n c.nop\\n .endr\\n c.jr ra"); }\n'
        '__attribute__((naked, aligned(2))) int @target(void) {'
        ' __asm__(".option norvc\\n mv t0,ra\\n jal ra,remote\\n jr t0"); }'
    )
    args = [str(image), str(export), str(source), "--cc", shlex.join(RISCV64_CC), "-o", str(output)]
    assert main(["--plan", *args]) == 0
    sections = {s["size"]: s for s in json.loads(capsys.readouterr().out)["sections"]}
    assert (sections[12]["alignment"], sections[12]["placement_alignment"]) == (2, 4)
    assert sections[22]["placements"] == [dict(address=0x500000, size=22)]
    assert sections[12]["placements"] == [dict(address=0x500018, size=12)]
    assert main(args) == 0
    result = ELF(output)
    _assert_jal_zero(result.read(0x400800, 4), 0x400800, 0x500018)
    # Clear rd=ra after checking it, then use the same independent J decoder.
    jump = result.read(0x50001c, 4)
    assert jump[0] == 0xef
    _assert_jal_zero(b"\x6f" + jump[1:], 0x50001c, 0x400100)


@pytest.mark.parametrize("bits,abi", [(32, "ilp32"), (64, "lp64")])
@pytest.mark.parametrize("transfer", ["tail", "call", "incoming", "entry", "import", "local", "resume"])
def test_misa_hook_call_chain(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bits: int, abi: str, transfer: str,
) -> None:
    """The writer can be in a separate, even unlisted, function on either side of a hook."""
    image, manifest, source = (tmp_path / name for name in ("image.bin", "raw.yaml", "hook.re.c"))
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    callee = "helper" if transfer == "import" else "worker"
    marker = "@@" if transfer == "local" else "@"
    source.write_text(f"int {marker}worker(void) {{ return {callee}() + 1; }}")
    args = [str(manifest), str(source), "--codezipless", "--cc", shlex.join(RISCV64_CC),
            "-o", str(output), "-r", str(receipt)]
    base = 0x400000

    def prepare(mask: str, slot: int = 0x1000, size: int = 512) -> None:
        # JAL x0,+0x100 or save ra in t0 and JAL ra,+0xfc.
        leaf = mask + "67800000"
        worker = {"tail": "6f000010", "call": "93820000 ef00c00f 67800200"}.get(transfer, "13051500 67800000")
        if transfer == "resume":
            worker = "ef000010 73601230 6f000000"  # JAL ra,+0x100, restore C, loop
        if transfer == "local":
            # JR a0 can enter the second block, which is otherwise unreachable.
            worker, leaf = "67000500" + leaf, "67800000"
        incoming = transfer in ("entry", "incoming")
        if incoming:
            # Helper precedes worker. Its JAL x0,+0xfc enters the hook.
            leaf = mask + "6f00c00f"
        parts = {"worker": bytes.fromhex(worker), "helper": bytes.fromhex(leaf)}
        regions, functions, data = [], {}, bytearray()
        order = ("helper", "worker") if incoming else ("worker", "helper")
        for index, name in enumerate(order):
            address = base + 0x100 * index
            code = parts[name]
            regions.append(dict(start_address=address, file_offset=len(data), length=len(code), permissions="rx"))
            data.extend(code)
            if name == "worker" or transfer not in ("call", "entry"):
                functions[name] = dict(start_address=address, length=len(code), declaration=f"int {name}(void);")
        regions.append(dict(start_address=base + slot, file_offset=len(data), length=size, permissions="rx"))
        image.write_bytes(data + bytes(size))
        manifest.write_text(yaml.safe_dump({
            "binary": image.name, "isa": f"riscv{bits}", "functions": functions, "regions": regions,
            "riscv": {"march": f"rv{bits}ic_zicsr", "abi": abi},
            "entry_points": [base] if transfer == "entry" else [],
            "freed": [dict(address=base + slot, length=size, permissions="rx")],
        }))

    prepare("73700230")
    assert main(args) == 0
    if transfer in ("tail", "call", "import"):
        prepare("73701230 73601230")
        assert main(args) == 0
    previous = output.read_bytes(), receipt.read_bytes()
    capsys.readouterr()
    if transfer == "resume":
        # The helper returns to a relocated continuation before the original
        # restores C. The compiled caller itself cannot see C disabled.
        prepare("73701230", 0x1002)
        assert main(["--plan", *args]) == 0
        planned = json.loads(capsys.readouterr().out)
        replay = planned["trampolines"]["worker"]
        assert (replay["alignment"], replay["address"]) == (4, base + 0x1004)
        assert planned["sections"][0]["placement_alignment"] == 2
        return
    prepare("73701230")
    for options in (["--plan"], []):
        assert main([*options, *args]) == 1
        assert "misa.C" in capsys.readouterr().err
        assert (output.read_bytes(), receipt.read_bytes()) == previous
    if transfer == "incoming":
        # An uncompressed extension can accept this transfer. Its call to
        # the displaced ADDI still needs a word-aligned trampoline.
        plain = [*args, "--", f"-march=rv{bits}i_zicsr"]
        prepare("73701230", 0x1002)
        assert main(["--plan", *plain]) == 0
        replay = json.loads(capsys.readouterr().out)["trampolines"]["worker"]
        assert (replay["alignment"], replay["address"]) == (4, base + 0x1004)
        prepare("73701230", 0x1002, 8)
        assert main(plain) == 1
        assert "changes instruction alignment with misa.C disabled" in capsys.readouterr().err
        assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("bits,abi", [(32, "ilp32"), (64, "lp64")])
def test_misa_suppressed_hook(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bits: int, abi: str,
) -> None:
    """The entry can never disable C at this PC, so only its own residue protects it."""
    base = 0x400002
    image, manifest, source = (tmp_path / name for name in ("image.bin", "raw.yaml", "hook.re.c"))
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    source.write_text("int @worker(void) { return worker() + 1; }")
    args = [str(manifest), str(source), "--codezipless", "--cc", shlex.join(RISCV64_CC),
            "-o", str(output), "-r", str(receipt)]

    def prepare(slot: int, size: int) -> None:
        image.write_bytes(bytes.fromhex("73701230 0545 8280") + bytes(size))  # csrci, c.li a0,1, c.ret
        manifest.write_text(yaml.safe_dump({
            "binary": image.name, "isa": f"riscv{bits}", "riscv": {"march": f"rv{bits}ic_zicsr", "abi": abi},
            "functions": {"worker": dict(start_address=base, length=8, declaration="int worker(void);")},
            "regions": [dict(start_address=base, file_offset=0, length=8, permissions="rx"),
                        dict(start_address=slot, file_offset=8, length=size, permissions="rx")],
            "freed": [dict(address=slot, length=size, permissions="rx")],
        }))

    slot = 0x401000
    prepare(slot, 512)
    assert main(["--plan", *args]) == 0
    replay = json.loads(capsys.readouterr().out)["trampolines"]["worker"]
    assert (replay["alignment"], replay["residue"], replay["address"]) == (4, 2, slot + 2)
    assert main(args) == 0
    previous = output.read_bytes(), receipt.read_bytes()
    assert previous[0][10:14] == bytes.fromhex("73701230")
    _assert_jal_zero(previous[0][14:18], slot + 6, base + 4)
    capsys.readouterr()
    prepare(slot, 8)
    assert main(args) == 1
    assert "changes IALIGN suppression" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("bits,abi", [(32, "ilp32"), (64, "lp64")])
def test_misa_branch_promotion(bits: int, abi: str) -> None:
    """Promoting C.BEQZ by six bytes must not suppress a following write."""
    target = raw_target(f"riscv{bits}", {"march": f"rv{bits}ic_zicsr", "abi": abi})
    isa = create_isa(target.isa, march=target.march)
    # C.BEQZ a0,+8 skips C.NOP and CSRRCI. Its promoted inverse skips JAL.
    tail = bytes.fromhex("73701230 13000000 13000000 13000000 67800000")
    section = Section(".text.worker", bytes.fromhex("01c5 0100") + tail, 6, 2)
    space = Space([PermissionRange(0x1000, 0x1016, 5), PermissionRange(0x2000, 0x2014, 5)])
    first, second = place(Object({1: section}, {}), space, {}, isa, target)
    assert first.address == 0x1000 and second.address == 0x2000
    assert first.data[:4] == bytes.fromhex("63140500")  # bne a0,zero,+8
    _assert_jal_zero(first.data[4:8], 0x1004, 0x2004)
    assert first.data[8:10] == bytes.fromhex("0100")
    _assert_jal_zero(first.data[10:], 0x100a, 0x2000)
    assert second.data == tail


@pytest.mark.parametrize("bits,abi", [(32, "ilp32"), (64, "lp64")])
def test_misa_bridge_target(bits: int, abi: str) -> None:
    """A bridge following an effective misa write must still land on a word."""
    target = raw_target(f"riscv{bits}", {"march": f"rv{bits}ic_zicsr", "abi": abi})
    isa = create_isa(target.isa, march=target.march)
    code = bytes.fromhex("73701230 13000000 13000000 13000000 67800000")
    section = Section(".text.worker", code, 6, 2)
    space = Space([PermissionRange(0x1002, 0x1010, 5), PermissionRange(0x2002, 0x2010, 5)])
    first, second = place(Object({1: section}, {}), space, {}, isa, target)
    assert first.address % 4 == second.address % 4 == 0
    assert first.data[:-4] + second.data == code
    _assert_jal_zero(first.data[-4:], first.address + 8, second.address)


@pytest.mark.parametrize("bits,abi", [(32, "ilp32"), (64, "lp64")])
def test_misa_jump_over_promotion(bits: int, abi: str) -> None:
    """A JAL can bypass compressed code and reach a word before C is restored."""
    target = raw_target(f"riscv{bits}", {"march": f"rv{bits}ic_zicsr", "abi": abi})
    isa = create_isa(target.isa, march=target.march)
    head = bytes.fromhex("73701230 6f008000 01c5 0100")  # csrci, jal +8, c.beqz, c.nop
    tail = bytes.fromhex("13000000 73601230 13000000 13000000 13000000 67800000")
    section = Section(".text.worker", head + tail, 6, 2)
    space = Space([PermissionRange(0x1000, 0x101c, 5), PermissionRange(0x2000, 0x2018, 5)])
    fragments = place(Object({1: section}, {}), space, {}, isa, target)
    assert section.address(12) % 4 == 0
    _assert_jal_zero(fragments[0].data[4:8], 0x1004, section.address(12))
    assert all(section.address(i) % 4 == 0 for i in range(12, len(head + tail), 4))


@pytest.mark.parametrize("condition", ["first-excluded", "later-entry", "halfword-start"])
def test_misa_split_constraints(condition: str) -> None:
    """A hook bound or an excluded entry must not drop an earlier alignment constraint."""
    target = raw_target("riscv64", {"march": "rv64ic_zicsr", "abi": "lp64"})
    isa = create_isa(target.isa, march=target.march)
    lead = bytes.fromhex("0100") * 7
    tail = bytes.fromhex("73701230 67800000")
    entries = {}
    excluded = {}
    if condition == "halfword-start":
        # The second fragment begins with C.NOP just before an effective write.
        tail = bytes.fromhex("0100") + tail
        site = 0x2002
    elif condition == "first-excluded":
        # The suppressed write must retain its residue while skipping 0x2002.
        entries[Symbol("hook", 1, 14)] = 0x4000
        excluded[14] = frozenset({0x2002})
        site = 0x2006
    else:
        # The second entry must be >= 0x2008. The first address that
        # also preserves the write's residue is 0x200a.
        entries[Symbol("hook", 1, 18)] = 0x102008
        site = 0x2006
    section = Section(".text.worker", lead + tail, 6, 2, excluded_entries=excluded)
    space = Space([PermissionRange(0x1000, 0x1012, 5), PermissionRange(0x2000, site + len(tail), 5)])
    first, second = place(Object({1: section}, {}), space, {}, isa, target, hook_entries=entries)
    assert first.data[:-4] == lead and second.data == tail
    assert second.address == site
    _assert_jal_zero(first.data[-4:], 0x100e, site)


@pytest.mark.parametrize("bits,abi", [(32, "ilp32"), (64, "lp64")])
@pytest.mark.parametrize("layout", ["intact", "split", "trial"])
def test_misa_cross_section_placement(bits: int, abi: str, layout: str, riscv64_sample: Path) -> None:
    """A JAL can enter a helper with C disabled, including through a second section."""
    target = raw_target(f"riscv{bits}", {"march": f"rv{bits}ic_zicsr", "abi": abi})
    isa = create_isa(target.isa, march=target.march)
    for op, effective in (("73701230", True), ("73700230", False)):
        # R_RISCV_JAL uses the section symbol plus the relocation addend.
        writer = Section(".text.writer", bytes.fromhex(op + "6f000000"), 6, 2,
                         [Relocation(4, 17, Symbol("", 2, 0), 0)])
        relay = Section(".text.relay", bytes.fromhex("6f000000"), 6, 2,
                        [Relocation(0, 17, Symbol("helper", 3, 0), 0)])
        helper = Section(".text.helper", bytes.fromhex("13000000" * 4 + "67800000"), 6, 2)
        unrelated = Section(".text.other", bytes.fromhex("8280"), 6, 2)
        obj = Object({1: writer, 2: relay, 3: helper, 4: unrelated}, {})
        ranges = [PermissionRange(0x1000, 0x1008, 5), PermissionRange(0x1802, 0x1808, 5),
                  PermissionRange(0x802, 0x804, 5)]
        if layout == "intact":
            ranges.append(PermissionRange(0x2002, 0x2018, 5))
        else:
            ranges.extend([PermissionRange(0x2002, 0x2010, 5), PermissionRange(0x3002, 0x3010, 5)])
        growth = Growth(ELF(riscv64_sample)) if layout == "trial" else None
        place(obj, Space(ranges, growth), {}, isa, target)
        residue = 0 if effective else 2
        assert writer.address(0) == 0x1000 and relay.address(0) == 0x1802 + (2 if effective else 0)
        _assert_jal_zero(writer.fragments[0].data[4:], 0x1004, relay.address(0))
        _assert_jal_zero(relay.fragments[0].data, relay.address(0), helper.address(0))
        assert unrelated.address(0) == 0x802
        assert len(helper.fragments) == (1 if layout == "intact" else 2)
        assert all(fragment.address % 4 == residue for fragment in helper.fragments)
        if layout != "intact":
            first, second = helper.fragments
            assert first.data[:-4] + second.data == helper.data
            _assert_jal_zero(first.data[-4:], first.address + 8, second.address)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("writer", ["extension", "original"])
def test_misa_extension_imports(tmp_path: Path, bits: int, writer: str) -> None:
    """Only connected sections and original callees inherit the word fetch constraint."""
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}ic_zicsr")
    image = tmp_path / "raw"
    first = "73701230" if writer == "original" else "13000000"
    # First import can disable C. Second import jumps to a third function
    # whose first word restores C. Split the possible write across mappings.
    image.write_bytes(bytes.fromhex(first + "67800000 6f004000 73601230 67800000"))
    binary = RawBinary(image, [Region(0x1000, 0, 2, 5), Region(0x1002, 2, 18, 5)])
    imports = {"first": 0x1000, "second": 0x1008}
    # The caller invokes helper, which calls both imports via R_RISCV_CALL.
    prefix = "73701230" if writer == "extension" else "13000000"
    pair = "97000000 e7800000"
    helper = Section(".text.helper", bytes.fromhex(prefix + pair * 2 + "67800000"), 6, 2, [
        Relocation(4, 18, Symbol("first", "SHN_UNDEF", 0), 0),
        Relocation(12, 18, Symbol("second", "SHN_UNDEF", 0), 0),
    ])
    caller = Section(".text.caller", bytes.fromhex(pair + "67800000"), 6, 2,
                     [Relocation(0, 19, Symbol("helper", 1, 0), 0)])
    other = Section(".text.other", bytes.fromhex("8280"), 6, 2)
    extension = Object({1: helper, 2: caller, 3: other}, {})
    fetch, sections = riscv.extension_fetch(isa, binary, [], extension, imports, {})
    riscv.check_word_fetch(extension, sections)
    assert fetch.returns_disabled == ({0x1000} if writer == "original" else set())
    assert 0x1008 in fetch.disabled and 0x100c in fetch.disabled and 0x1010 not in fetch.disabled
    assert caller.word_fetch and not other.word_fetch
    if writer == "original":
        assert sections == {1, 2}
        for raw in ("01000100", "0300"):
            caller.data = bytes.fromhex(pair + raw)
            with pytest.raises(ValueError, match=r"\.text.caller.*misa.C"):
                riscv.check_word_fetch(extension, sections)


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("writer", ["extension", "original", "shared", "none"])
def test_misa_import_table(tmp_path: Path, bits: int, writer: str) -> None:
    """A call can load its import address from a read-only pointer table."""
    isa = create_isa(f"riscv{bits}", march=f"rv{bits}ic_zicsr")
    image = tmp_path / "raw"
    first = "73701230" if writer in ("original", "shared") else "13000000"
    # An original JAL at 0x1010 calls the replaced function at 0x101c.
    # Both its continuation and the replaced entry restore C.
    image.write_bytes(bytes.fromhex(
        first + "67800000 73601230 67800000 ef00c000 73601230 6f000000 73601230 67800000",
    ))
    binary = RawBinary(image, [Region(0x1000, 0, 36, 5)])
    binary.entry_points = frozenset((0x1010,))
    prefix = "73701230" if writer == "extension" else "13000000"
    # Load both pointers from the table, call the first, then either
    # return or jump to the second. The first import preserves t3 and t4.
    loads = "03a30200 83ae4200" if bits == 32 else "03b30200 83be8200"
    pointer = Symbol("table", 2, 0)
    code = bytes.fromhex(prefix + "138e0000 b7020000 93820200" + loads + "e7000300 93000e00 63040500 67800e00 67800000")
    caller = Section(".text.caller", code, 6, 2, [
        Relocation(8, riscv.HI20, pointer, 0), Relocation(12, riscv.LO12_I, pointer, 0),
    ])
    width = bits // 8
    kind = riscv.ABS32 if bits == 32 else riscv.ABS64
    imports = {"first": 0x1000, "second": 0x1008, "other": 0x100c}
    table = Section(".rodata", bytes(width * 2), 2, width, [
        Relocation(0, kind, Symbol("first", "SHN_UNDEF", 0), 0),
        Relocation(width, kind, Symbol("second", "SHN_UNDEF", 0), 0),
    ])
    other = Section(".rodata.other", bytes(width), 2, width, [
        Relocation(0, kind, Symbol("other", "SHN_UNDEF", 0), 0),
    ])
    extension = Object({1: caller, 2: table, 3: other}, {})
    # Another component can already reach both imports with C disabled.
    # The new return to 0x1014 must propagate even without a new import.
    if writer == "shared":
        pair = "97000000 e7800000"
        extension.sections[4] = Section(".text.shared", bytes.fromhex("73701230" + pair * 2 + "6f000000"), 6, 2, [
            Relocation(4, riscv.CALL, Symbol("first", "SHN_UNDEF", 0), 0),
            Relocation(12, riscv.CALL, Symbol("second", "SHN_UNDEF", 0), 0),
        ])
    fetch, sections = riscv.extension_fetch(isa, binary, [], extension, imports, {0x101c: 1})
    assert (0x1008 in fetch.disabled) == (writer != "none")
    assert (0x1014 in fetch.disabled) == (writer != "none")
    assert 0x1018 not in fetch.disabled
    assert 0x100c not in fetch.disabled
    assert sections == {"original": {1}, "shared": {1, 4}}.get(writer, set())
    riscv.check_word_fetch(extension, sections)
    assert not table.word_fetch and not other.word_fetch


@pytest.mark.parametrize("bits,abi", [(32, "ilp32"), (64, "lp64")])
@pytest.mark.parametrize("link", ["", "jal", "jalr"])
@pytest.mark.parametrize("wrap", [False, True])
def test_adjacent_entry_compaction(tmp_path: Path, bits: int, abi: str, wrap: bool, link: str) -> None:
    """Compaction must retain the function reached only by an omitted LUI/JR pair."""
    image, manifest, source = (tmp_path / name for name in ("image.bin", "raw.yaml", "hook.re.c"))
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    upper = (1 << bits) - 4 if wrap else 0x1004
    pc = 0 if wrap else 0x1008
    target = bytes.fromhex("13051500 67800000")
    data = bytes.fromhex("b7220000 6780c200") + target + bytes.fromhex("13000000 67800000" * 2) + bytes(64)
    regions = [(upper, 0, 4), (pc, 4, 4), (0x200c, 8, 8), (0x3000, 16, 8), (0x4000, 24, 8), (0x5000, 32, 64)]
    start = upper
    if link:
        # JAL t1,+16 or AUIPC t1,0 and JALR t1,20(t1). JR t1 returns to the pair.
        call = bytes.fromhex("6f030001" if link == "jal" else "17030000 67034301")
        start -= len(call)
        regions.extend([(start, len(data), len(call)), (pc + 8, len(data) + len(call), 4)])
        data += call + bytes.fromhex("67000300")
    image.write_bytes(data)
    manifest.write_text(yaml.safe_dump({
        "binary": image.name, "isa": f"riscv{bits}", "riscv": {"march": f"rv{bits}ic", "abi": abi},
        "regions": [dict(start_address=at, file_offset=offset, length=length, permissions="rx")
                    for at, offset, length in regions],
        "functions": {name: dict(start_address=at, length=8, declaration=f"int {name}(void);")
                      for name, at in (("target", 0x200c), ("spare", 0x3000), ("worker", 0x4000))},
        "entry_points": [start],
        "freed": [dict(address=0x5000, length=64, permissions="rx")],
    }))
    source.write_text("int @worker(void) { return 1; }")
    args = [str(manifest), str(source), "--cc", shlex.join(RISCV64_CC), "-o", str(output), "-r", str(receipt)]
    assert main(args) == 0
    assert output.read_bytes()[8:16] == target
    freed = {item["address"] for item in yaml.safe_load(receipt.read_text())["freed"]}
    assert 0x3000 in freed and 0x200c not in freed


@pytest.mark.parametrize("bits,abi", [(32, "ilp32"), (64, "lp64")])
@pytest.mark.parametrize("caller", [False, True])
def test_misa_extension_callee_compaction(tmp_path: Path, bits: int, abi: str, caller: bool) -> None:
    """Word fetches can reach an outline candidate by an import or by a replacement's return."""
    image, manifest, source = (tmp_path / name for name in ("image.bin", "raw.yaml", "hook.re.c"))
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    args = [str(manifest), str(source), "--cc", shlex.join(RISCV64_CC), "-o", str(output), "-r", str(receipt)]
    base = 0x400000
    body = bytes.fromhex("13051500 13052500 13053500 13054500 13055500 13056500 67800000")
    # Save ra in t0, JAL ra,-0x404 to worker, restore ra and jump over
    # a NOP. Keep the observed return address outside the common block.
    lead = bytes.fromhex("93820000 eff0dfbf 93800200 6304a500 13000000") if caller else b""
    relay = bytes.fromhex("67800000" if caller else "6f000030")
    data, functions, regions = bytearray(), {}, []
    # Relay jumps from +0x100 to +0x400. Three identical tails are profitable.
    for index, (name, code) in enumerate((
        ("worker", bytes.fromhex("13000000 67800000")), ("relay", relay),
        ("other", body), ("second", body), ("candidate", lead + body),
    )):
        address = base + 0x100 * index
        regions.append(dict(start_address=address, file_offset=len(data), length=len(code), permissions="rx"))
        functions[name] = dict(start_address=address, length=len(code), declaration=f"int {name}(void);")
        data.extend(code)
    # Calls from an unlisted root keep the three candidates live without
    # making their entries protected roots of the compaction pass.
    end = len(data)
    regions.append(dict(start_address=base + 0x180, file_offset=end, length=16, permissions="rx"))
    data.extend(bytes.fromhex("ef000008 ef00c017 ef008027 6f000000"))
    regions.append(dict(start_address=base + 0x1002, file_offset=len(data), length=512, permissions="rx"))
    image.write_bytes(data + bytes(512))
    manifest.write_text(yaml.safe_dump({
        "binary": image.name, "isa": f"riscv{bits}", "functions": functions, "regions": regions,
        "riscv": {"march": f"rv{bits}ic_zicsr", "abi": abi},
        "entry_points": [base + 0x180],
        "freed": [dict(address=base + 0x1002, length=512, permissions="rx")],
    }))
    for mask in (3, 4):
        operation = f"csrci misa,{mask}\\n ret" if caller else (
            f"mv t3,ra\\n csrci misa,{mask}\\n call relay\\n csrsi misa,4\\n jr t3"
        )
        source.write_text(
            '__attribute__((naked)) int @worker(void) {'
            f' __asm__(".option norvc\\n {operation}"); }}'
        )
        assert main(args) == 0
        result = output.read_bytes()
        # Three tails retain the middle copy. With the candidate excluded
        # only two are left, so the first copy wins the tie.
        retained = base + (0x200 if mask == 4 else 0x300)
        for region in regions[2:5]:
            pc, offset = region["start_address"], region["file_offset"]
            candidate = pc == base + 0x400
            if candidate:
                assert result[offset:offset + len(lead)] == lead
                pc += len(lead)
                offset += len(lead)
            if pc == retained or (mask == 4 and candidate):
                assert result[offset:offset + len(body)] == body
            else:
                _assert_jal_zero(result[offset:offset + 4], pc, retained)
