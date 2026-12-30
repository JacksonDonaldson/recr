"""Execute x86 direct assembly patches and check all three jumps and both patch stream formats."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from elftools.elf.elffile import ELFFile
import pytest
import unicorn
from unicorn import x86_const as x86
import yaml

from binary.binary import Binary
from isa import create_isa
from recr import Hook, _trampoline_at, _trampoline_window, main
from recompiler.patch_x86 import rip_bounds
from recompiler.raw import read_raw_input
from recompiler.target import X86_64
from test.isa.manual_cases import Image
from test.test_recr import _apply_patchstream
from test.test_recr_raw import Firmware, firmware


def _handler(name: str = "adjust", body: str = "lea 5(%rdi), %edi") -> str:
    return f"""
    .section .text.{name},"ax",@progbits
    .globl {name}
    .type {name}, @function
{name}:
    {body}
    jmp __recr_resume_{name}
    .size {name}, .-{name}
    .section .note.GNU-stack,"",@progbits
"""


def _jump(data: bytes, start: int) -> int:
    assert data[0] == 0xe9
    return start + 5 + int.from_bytes(data[1:5], "little", signed=True)


@pytest.mark.parametrize("isa,suffix", [("x86", "0f1efb"), ("x86_64", "0f1efa")])
@pytest.mark.parametrize("prefix", ["f3", "2ef3", "f366", "2e646766f3", "immediate"])
@pytest.mark.parametrize("mode", ["replace", "original", "forced", "assembly"])
def test_x86_entry_landing_pad(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], isa: str, suffix: str, prefix: str, mode: str,
) -> None:
    """SDM vol. 2A ENDBR32/64. Keep the whole decoded pad before the entry jump."""
    base = 0x1000
    image, manifest, output, receipt = (tmp_path / name for name in ("image", "raw.yaml", "out", "receipt"))
    source = tmp_path / ("hook.re.s" if mode == "assembly" else "hook.re.c")
    if prefix == "immediate":
        pad, mov = b"", bytes.fromhex("b8f3" + suffix)
    else:
        pad, mov = bytes.fromhex(prefix + suffix), bytes.fromhex("b801000000")

    def write_image(body: bytes) -> None:
        data = pad + body + b"\xc3"
        image.write_bytes(data.ljust(256, b"\0"))
        manifest.write_text(yaml.safe_dump({
            "binary": image.name, "isa": isa,
            "regions": [dict(start_address=base, file_offset=0, length=256, permissions="rx")],
            "functions": {"fn": dict(start_address=base, length=len(data), declaration="int fn(void);")},
            "freed": [dict(address=base + 64, length=192, permissions="rx")],
        }))

    write_image(mov)
    if mode == "assembly":
        source.write_text("@{fn} -> adjust\n" + _handler(body=""))
    else:
        marker = "@@" if mode == "forced" else "@"
        expression = "17" if mode == "replace" else "fn() + 2"
        source.write_text(f"int {marker}fn(void) {{ return {expression}; }}")
    args = [str(manifest), str(source), "--codezipless", "-o", str(output), "-r", str(receipt)]
    assert main(["--plan", *args]) == 0
    plan = json.loads(capsys.readouterr().out)
    item, = plan["assembly_patches" if mode == "assembly" else "hooks"]
    assert item["patch_address"] == base + len(pad)
    assert main(args) == 0
    result = output.read_bytes()
    assert result.startswith(pad + b"\xe9") and result[len(pad) + 5] == 0xc3
    if mode != "replace":
        addr = item["trampoline_address"] if mode == "assembly" else plan["trampolines"]["fn"]["address"]
        replay = mov if mode == "assembly" else pad + mov
        offset = addr - base
        assert result[offset:offset + len(replay)] == replay
        back = offset + len(replay)
        assert _jump(result[back:back + 5], base + back) == base + len(pad) + 5
    previous = result, receipt.read_bytes()
    capsys.readouterr()

    # Only four bytes remain including RET. Even @@ must leave the pad alone.
    write_image(b"\x90" * 3)
    assert main(args) == 1
    expected = ("cannot displace control flow" if mode == "assembly" else "no 5-byte entry window")
    assert expected in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("isa,suffix", [("x86", "0f1efb"), ("x86_64", "0f1efa")])
@pytest.mark.parametrize("mode", ["replace", "forced", "original", "assembly"])
def test_x86_interior_landing_pad(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], isa: str, suffix: str, mode: str,
) -> None:
    """SDM vol. 2A ENDBR32/64. A second target need not appear in the export."""
    base = 0x400000
    image, manifest, output, receipt = (tmp_path / name for name in ("image", "raw.yaml", "out", "receipt"))
    source = tmp_path / ("hook.re.s" if mode == "assembly" else "hook.re.c")
    pad = bytes.fromhex("2ef3" + suffix)
    if mode == "assembly":
        source.write_text("@{worker} -> adjust\n" + _handler(body=""))
    else:
        marker = "@@" if mode == "forced" else "@"
        expression = "worker() + 2" if mode == "original" else "17"
        source.write_text(f"int {marker}worker(void) {{ return {expression}; }}")
    args = [str(manifest), str(source), "--codezipless", "-o", str(output), "-r", str(receipt)]

    def write_image(prefix: bytes) -> bytes:
        data = prefix + pad + bytes.fromhex("b801000000 c3")
        image.write_bytes(data.ljust(256, b"\0"))
        manifest.write_text(yaml.safe_dump({
            "binary": image.name, "isa": isa,
            "regions": [dict(start_address=base, file_offset=0, length=256, permissions="rx")],
            "functions": {"worker": dict(start_address=base, length=len(data), declaration="int worker(void);")},
            "freed": [dict(address=base + 64, length=192, permissions="rx")],
        }))
        return data

    data = write_image(b"\x90" * 5)
    assert main(args) == 0
    previous = output.read_bytes(), receipt.read_bytes()
    assert previous[0][0] == 0xe9 and previous[0][5:len(data)] == data[5:]
    capsys.readouterr()
    # Check a long overlap, one byte too early, and two consecutive pads.
    for prefix in (b"\x90", b"\x90" * 4, bytes.fromhex("f3" + suffix)):
        write_image(prefix)
        assert main(args) == 1
        error = "unsupported x86 instruction" if mode == "assembly" else "cannot overwrite an ENDBR landing pad"
        assert f"{error} at {base + len(prefix):#x}" in capsys.readouterr().err
        assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("isa,active,inactive", [("x86", "fb", "fa"), ("x86_64", "fa", "fb")])
@pytest.mark.parametrize("backward", [False, True], ids=["boundary", "backward"])
def test_x86_replacement_landing_pad(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], isa: str, active: str, inactive: str, backward: bool,
) -> None:
    """An indirect entry can use code on either side of its ENDBR."""
    base = 0x400000
    image, manifest, source, output, receipt = (
        tmp_path / name for name in ("image", "raw.yaml", "hook.re.c", "out", "receipt")
    )
    pad = bytes.fromhex("f30f1e" + active)
    other = bytes.fromhex("f30f1e" + inactive)
    mov = bytes.fromhex("b801000000")
    if backward:
        # TEST EAX,EAX / JNZ pad. The alternate entry jumps back to MOV / RET.
        before = pad + mov + bytes.fromhex("85c0 7506") + mov + b"\xc3"
        worker = before + b"\x2e" + pad + bytes.fromhex("ebf3")
    else:
        before = mov
        worker = before + pad + mov + b"\xc3"
    # Only a real, mode-matching interior pad needs protection. A leading
    # pad, the other mode and MOV EAX,imm32 still permit reuse.
    donor = pad + b"\x90" + other + b"\xb8" + pad
    original = worker.ljust(64, b"\0") + (donor + other).ljust(63, b"\x90") + b"\xc3"
    image.write_bytes(original)
    manifest.write_text(yaml.safe_dump({
        "binary": image.name, "isa": isa,
        "regions": [dict(start_address=base, file_offset=0, length=len(original), permissions="rx")],
        "functions": {
            "worker": dict(start_address=base, length=len(worker), declaration="int worker(void);"),
            "donor": dict(start_address=base + 64, length=64, declaration="int donor(void);"),
        },
    }))
    source.write_text("int @@worker(void) { return 17; }\nint @donor(void) { return 23; }")
    args = [str(manifest), str(source), "-o", str(output), "-r", str(receipt)]
    assert main(["--plan", *args]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["replacements"] == {"donor": {"address": base + 64 + 9, "size": 55}}
    assert main(args) == 0
    patched = output.read_bytes()
    end = len(pad) + 5 if backward else 5
    assert patched[end:len(worker)] == worker[end:]
    previous = patched, receipt.read_bytes()
    assert all(r["address"] >= base + 64 + 9 for r in yaml.safe_load(previous[1])["freed"])

    def call(program: bytes, offset: int) -> int:
        # Check the target's behavior separately from the exact ENDBR bytes.
        ia32 = isa == "x86"
        cpu = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_32 if ia32 else unicorn.UC_MODE_64)
        cpu.mem_map(base, 4096)
        cpu.mem_write(base, program)
        cpu.mem_write(base + 256, b"\xff\xd0")  # CALL EAX or RAX
        cpu.reg_write(x86.UC_X86_REG_ESP if ia32 else x86.UC_X86_REG_RSP, base + 2048)
        cpu.reg_write(x86.UC_X86_REG_EAX, base + offset)
        cpu.emu_start(base + 256, base + 258, count=64)
        assert cpu.reg_read(x86.UC_X86_REG_EIP if ia32 else x86.UC_X86_REG_RIP) == base + 258
        return cpu.reg_read(x86.UC_X86_REG_EAX)

    assert call(original, 0) == call(original, len(before)) == call(patched, len(before)) == 1
    assert call(patched, 0) == 17 and call(patched, 64) == 23

    # Change only the mode of the donor's last ENDBR. Neither tail can now be reused.
    image.write_bytes(original.replace(donor + other, donor + pad))
    assert main(args) == 1
    assert "insufficient cleared" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("prefix", ["", "67", "6648"])
def test_x64_call_next_trampoline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], prefix: str,
) -> None:
    """SDM vol. 2A CALL. POP RAX can return the original next RIP verbatim."""
    base = 0x400000
    image, manifest, source, output, receipt = (
        tmp_path / name for name in ("image", "raw.yaml", "hook.re.c", "out", "receipt")
    )
    op = bytes.fromhex(prefix + "e8")
    following = base + len(op) + 4
    source.write_text("unsigned long @value(void) { return value() + 2; }")
    args = [str(manifest), str(source), "--codezipless", "-o", str(output), "-r", str(receipt)]

    def write_image(code: bytes, size: int) -> None:
        image.write_bytes(code.ljust(256, b"\0"))
        manifest.write_text(yaml.safe_dump({
            "binary": image.name, "isa": "x86_64",
            "regions": [dict(start_address=base, file_offset=0, length=256, permissions="rx")],
            "functions": {"value": dict(start_address=base, length=size, declaration="unsigned long value(void);")},
            "freed": [dict(address=base + 64, length=192, permissions="rx")],
        }))

    def execute(data: bytes) -> int:
        cpu = unicorn.Uc(unicorn.UC_ARCH_X86, unicorn.UC_MODE_64)
        cpu.mem_map(base, 4096)
        cpu.mem_write(base, data)
        cpu.reg_write(x86.UC_X86_REG_RSP, base + 2040)
        cpu.mem_write(base + 2040, (base + 512).to_bytes(8, "little"))
        cpu.emu_start(base, base + 512, count=32)
        assert cpu.reg_read(x86.UC_X86_REG_RIP) == base + 512
        assert cpu.reg_read(x86.UC_X86_REG_RSP) == base + 2048
        return cpu.reg_read(x86.UC_X86_REG_RAX)

    # CALL helper / RET, with the helper just one byte past the continuation.
    normal = op + bytes.fromhex("01000000 c3 b82a000000 c3")
    write_image(normal, following - base + 1)
    assert execute(normal) == 42
    assert main(args) == 0
    previous = output.read_bytes(), receipt.read_bytes()
    assert execute(previous[0]) == 44
    capsys.readouterr()

    get_pc = op + bytes.fromhex("00000000 58 c3")
    write_image(get_pc, len(get_pc))
    assert execute(get_pc) == following
    assert main(args) == 1
    error = capsys.readouterr().err
    assert "cannot relocate entry instruction" in error and "CALL" in error
    assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("opcode", [
    "0f1f05", "660f1f05", "410f1f05",  # NOP r/m32, r/m16 and REX.B
    "0f1805", "0f1835", "0f183d",  # PREFETCHNTA, PREFETCHIT1 and PREFETCHIT0
    "0f0d0d", "0f1c05",  # PREFETCHW and CLDEMOTE
    "8d05", "8b05",  # LEA and MOV
])
@pytest.mark.parametrize("prefix", ["", "67"], ids=["rip", "eip"])
def test_modrm_replay_bounds(opcode: str, prefix: str) -> None:
    """SDM vol. 2A §2.2.1.6 and vol. 2B NOP. Compare real address uses at the negative disp32 limit."""
    isa = create_isa("x86_64")
    base = 0x400000
    raw = bytes.fromhex(prefix + opcode + "00000080")
    item = isa.disassemble(Image(raw, base), base)
    nop = opcode.endswith("0f1f05")
    upper = (1 << 64) - 1 if nop or prefix else base
    assert rip_bounds((item,), X86_64) == (0, upper)
    assert isa.can_encode(item, base + 1) == (nop or bool(prefix))
    if nop or prefix:
        moved = isa.relocate_instruction(item, base + 1)
        assert moved.original_data == (raw if nop else raw[:-4] + bytes.fromhex("ffffff7f"))


def test_addr32_wrapping_window() -> None:
    """An EIP-relative disp32 covers every low word, even across 4 GiB."""
    isa = create_isa("x86_64")
    base, offset = 0x1_FFFFFFE0, 0x40
    for prefix in ("67", ""):
        # A displacement of -2**31 cannot decrease further in RIP addressing.
        raw = bytes.fromhex(prefix + "488d0500000080")
        item = isa.disassemble(Image(raw, base), base)
        hook = Hook("value", base, (item,), b"", direct=True)
        window = _trampoline_window(hook, isa, X86_64)
        if prefix:
            assert window.bounds == window.return_bounds
            copy = _trampoline_at(hook, base + offset, isa, X86_64)
            assert copy.data[:8] == bytes.fromhex("67488d05c0ffff7f")
        else:
            assert window.bounds[1] == base
            with pytest.raises(ValueError, match="cannot relocate entry instruction"):
                _trampoline_at(hook, base + offset, isa, X86_64)


@pytest.mark.parametrize("firmware", ["x86", "x86_64"], indirect=True)
def test_direct_x86_patch(firmware: Firmware, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ia32 = firmware.isa == "x86"
    body = "addl $5, 4(%esp)" if ia32 else "lea 5(%rdi), %edi"
    displaced = "8b 44 24 04 83 c0 03" if ia32 else "89 f8 83 c0 03"
    patch = tmp_path / "adjust.re.s"
    patch.write_text(f'@{{transform}} -> adjust expect "{displaced}"\n' + _handler(body=body))
    output, receipt, checked, unchecked = (tmp_path / name for name in ("patched", "receipt", "checked", "unchecked"))
    args = [str(firmware.manifest), str(patch), "-o", str(output), "-r", str(receipt),
            "-p", str(checked), "--yolopatchstream", str(unchecked)]
    assert main(["--requirements", *args]) == 0
    report = json.loads(capsys.readouterr().out)
    item, = report["assembly_patches"]
    assert item["displaced_bytes"] == displaced
    assert "trampoline_address" not in item
    size = len(bytes.fromhex(displaced))
    assert report["requirements"]["rx"]["size"] == size + 5 + (10 if ia32 else 8)
    assert main(["--plan", *args]) == 0
    item, = json.loads(capsys.readouterr().out)["assembly_patches"]
    assert item["continuation"] == "__recr_resume_adjust"
    assert not any(path.exists() for path in (output, receipt, checked, unchecked))
    assert firmware.run(firmware.binary, tmp_path / "before") == 14
    assert main(args) == 0
    assert firmware.run(output, tmp_path / "after") == 19
    patched = output.read_bytes()
    assert len(patched) == len(firmware.binary.read_bytes())
    for stream, verify in ((checked, True), (unchecked, False)):
        raw = read_raw_input(firmware.manifest).binary
        assert _apply_patchstream(raw, stream.read_bytes(), "I" if ia32 else "Q", verify=verify) == patched

    def read(address: int, length: int) -> bytes:
        region = next(r for r in firmware.layout["regions"]
                      if r["start_address"] <= address < r["start_address"] + r["length"])
        offset = region["file_offset"] + address - region["start_address"]
        return patched[offset:offset + length]

    site = firmware.layout["functions"]["transform"]["start_address"]
    handler = _jump(read(site, 5), site)
    jump = handler + (5 if ia32 else 3)
    trampoline = _jump(read(jump, 5), jump)
    assert handler == item["handler_address"]
    assert trampoline == item["trampoline_address"]
    assert read(trampoline, size) == bytes.fromhex(displaced)
    assert _jump(read(trampoline + size, 5), trampoline + size) == site + size == item["resume_address"]
    previous = [p.read_bytes() for p in (output, receipt, checked, unchecked)]
    assert main(args) == 0
    assert [p.read_bytes() for p in (output, receipt, checked, unchecked)] == previous


@pytest.mark.parametrize("pie,operand", [
    (False, "rip"), (True, "rip"), (False, "eip"), (False, "lea"),
], ids=["fixed", "pie", "addr32", "addr32-lea"])
@pytest.mark.parametrize("change", [False, True], ids=["identity", "change"])
def test_interior_x86_patch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], pie: bool, operand: str, change: bool,
) -> None:
    original, program, xml, source, patched = (tmp_path / n for n in (
        "original", "program.s", "functions.xml", "patch.re.s", "patched",
    ))
    # SDM Vol. 2A §2.2.1.6. An address-size override truncates the
    # effective address, so use a fixed image below 4 GiB for EIP cases.
    operation, prefix = {
        "rip": ("add %eax, amount(%rip)", "0105"),
        "eip": ("add %eax, amount(%eip)", "670105"),
        "lea": ("lea amount(%eip), %rdx\n    add %eax, (%rdx)", "67488d15"),
    }[operand]
    program.write_text(f"""
    .text
    .globl _start
_start:
    mov $7, %edi
    call transform
    mov %eax, %edi
    mov $60, %eax
    syscall
    .type transform, @function
transform:
    endbr64
    movl $13, -8(%rsp)
    mov %edi, %eax
site:
    {operation}
    jz fail
    mov amount(%rip), %eax
    add -8(%rsp), %eax
    ret
fail:
    xor %eax, %eax
    ret
    .size transform, .-transform
    .data
amount:
    .long -7
    """)
    subprocess.run(["gcc", "-nostdlib", "-pie" if pie else "-no-pie", program, "-o", original], check=True)
    assert subprocess.run([original]).returncode == 0
    with original.open("rb") as stream:
        table = ELFFile(stream).get_section_by_name(".symtab")
        func, = table.get_symbol_by_name("transform")
        entry = func["st_value"]
        end = entry + func["st_size"]
        site = table.get_symbol_by_name("site")[0]["st_value"]
        amount = table.get_symbol_by_name("amount")[0]["st_value"]
    xml.write_text(f"""<PROGRAM><PROCESSOR NAME="x86" LANGUAGE_PROVIDER="x86:LE:64:default:gcc"/>
        <FUNCTIONS><FUNCTION NAME="transform" ENTRY_POINT="{entry:x}">
        <ADDRESS_RANGE START="{entry:x}" END="{end - 1:x}"/></FUNCTION></FUNCTIONS></PROGRAM>""")
    source.write_text(f"@{{{site:#x}}} -> adjust\n" + _handler(body="lea 5(%rax), %eax" if change else ""))
    args = [str(original), str(xml), str(source), "-o", str(patched)]
    assert main(["--plan", *args]) == 0
    item, = json.loads(capsys.readouterr().out)["assembly_patches"]
    assert main(args) == 0
    result = Binary(patched)
    trampoline = item["trampoline_address"]
    size = len(bytes.fromhex(prefix)) + 4
    moved = result.read(trampoline, size)
    assert moved[:-4] == bytes.fromhex(prefix)
    mask = (1 << (64 if operand == "rip" else 32)) - 1
    assert (trampoline + size + int.from_bytes(moved[-4:], "little", signed=True)) & mask == amount
    assert result.read(site, size)[5:] == b"\x90" * (size - 5)
    assert result.read(entry, site - entry) == Binary(original).read(entry, site - entry)
    assert subprocess.run([patched]).returncode == (18 if change else 0)


@pytest.mark.parametrize("extra, error", [
    (".global alternate\n.type alternate, @function\nalternate:", "symbol or reference"),
    (".cfi_startproc", "ELF unwind coverage"),
])
def test_elf_window_metadata(tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: str, error: str) -> None:
    original, program, xml, source = (tmp_path / n for n in ("original", "a.s", "a.xml", "a.re.s"))
    end = ".cfi_endproc" if extra == ".cfi_startproc" else ""
    program.write_text(f"""
    .text
    .globl _start
_start:
    mov %edi, %eax
    {extra}
    add $3, %eax
    ret
    {end}
    """)
    subprocess.run(["gcc", "-nostdlib", "-no-pie", "-Wl,-Ttext=0x401000", program, "-o", original], check=True)
    xml.write_text("""<PROGRAM><PROCESSOR NAME="x86" LANGUAGE_PROVIDER="x86:LE:64:default:gcc"/>
        <FUNCTIONS><FUNCTION NAME="transform" ENTRY_POINT="401000">
        <ADDRESS_RANGE START="401000" END="401005"/></FUNCTION></FUNCTIONS></PROGRAM>""")
    source.write_text("@{transform} -> adjust\n" + _handler())
    assert main(["--requirements", str(original), str(xml), str(source)]) == 1
    assert error in capsys.readouterr().err
