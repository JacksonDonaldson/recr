"""Execute x86 direct assembly patches and check all three jumps and both patch stream formats."""

from __future__ import annotations

from dataclasses import replace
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
from recompiler.patch_x86 import decoder, rip_bounds
from recompiler.raw import read_raw_input
from recompiler.target import Target, X86_32, X86_64
from test.isa.intel_extensions import extensions, tdx_forms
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
def test_x64_call_trampoline(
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

    # A five-byte prefix lets the trampoline resume right at the original call.
    normal = op + bytes.fromhex("01000000 c3 488b0424 c3")
    padded = b"\x90" * 5 + normal
    write_image(padded, following - base + 6)
    assert execute(padded) == following + 5
    assert main(args) == 0
    previous = output.read_bytes(), receipt.read_bytes()
    assert execute(previous[0]) == following + 7
    capsys.readouterr()

    get_pc = op + bytes.fromhex("00000000 58 c3")
    assert execute(get_pc) == execute(normal) == following
    indirect = bytes.fromhex("ffd7 909090 c3")
    for code, size in ((get_pc, len(get_pc)), (normal, following - base + 1), (indirect, len(indirect))):
        write_image(code, size)
        assert main(args) == 1
        error = capsys.readouterr().err
        assert "cannot relocate entry instruction" in error and "CALL" in error
        assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("opcode", [
    "0f1f05", "660f1f05", "410f1f05",  # NOP r/m32, r/m16 and REX.B
    "0f1805", "0f1835", "0f183d",  # PREFETCHNTA, PREFETCHIT1 and PREFETCHIT0
    "0f0d0d", "0f1c05",  # PREFETCHW and CLDEMOTE
    "8d05", "8b05",  # LEA and MOV
    "440f38f905", "480f38f90d",  # MOVDIRI m32 and m64
    "c4e2784905", "c4e2794905",  # LDTILECFG and STTILECFG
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


@pytest.mark.parametrize("name,target", [("x86", X86_32), ("x86_64", X86_64)])
def test_vmfunc_replay(name: str, target: Target) -> None:
    """An EPTP switch can change the mapping before the trampoline jumps back."""
    isa = create_isa(name)
    base = 0x400000
    for opcode in ("0f01d4", "670f01d4"):
        raw = bytes.fromhex(opcode)
        item = isa.disassemble(Image(raw, base), base)
        hook = Hook("switch", base, (item,), b"", direct=True)
        with pytest.raises(ValueError, match="cannot relocate entry instruction"):
            _trampoline_at(hook, base + 64, isa, target)


@pytest.mark.parametrize("name,target", [("x86", X86_32), ("x86_64", X86_64)])
def test_sgx_replay(name: str, target: Target) -> None:
    # EENTER exposes the PC. The other two opcodes dispatch management
    # leaves which can replay without changing the saved PC.
    isa = create_isa(name)
    base = 0x400000
    for selector in (0xcf, 0xc0, 0xd7):
        raw = bytes((0x0f, 1, selector))
        item = isa.disassemble(Image(raw, base), base)
        hook = Hook("enclave", base, (item,), b"", direct=True)
        if selector == 0xd7:
            with pytest.raises(ValueError, match="cannot relocate entry instruction"):
                _trampoline_at(hook, base + 64, isa, target)
        else:
            assert _trampoline_at(hook, base + 64, isa, target).data.startswith(raw)


@pytest.mark.parametrize("opcode", ["440f38f905", "480f38f90d", "c4e2784905", "c4e2794905"])
def test_extension_replay_window(opcode: str) -> None:
    isa = create_isa("x86_64")
    pc = 1 << 33
    head = bytes.fromhex(opcode)
    # The second instruction ends at a different offset. Both bounds
    # constrain the start of the entire replay window.
    leading = isa.disassemble(Image(b"\x90", pc), pc)
    # The five-byte return JMP must reach the continuation at both edges.
    original = head + (-5).to_bytes(4, "little", signed=True)
    item = isa.disassemble(Image(original, pc + 1), pc + 1)
    hook = Hook("extension", pc, (leading, item), b"")
    lo, hi = rip_bounds(hook.instructions, X86_64)
    assert (lo, hi) == (pc - 5 - 0x7fffffff, pc - 5 + 0x80000000)
    assert _trampoline_window(hook, isa, X86_64).bounds == (lo, hi)
    for address, disp in ((lo, 0x7fffffff), (hi, -0x80000000)):
        data = _trampoline_at(hook, address, isa, X86_64).data
        assert data.startswith(b"\x90" + head + disp.to_bytes(4, "little", signed=True))
    for address in (lo - 1, hi + 1):
        with pytest.raises(ValueError, match="cannot relocate entry instruction"):
            _trampoline_at(hook, address, isa, X86_64)


def test_incomplete_tile_config_replay() -> None:
    isa = create_isa("x86_64")
    raw = bytes.fromhex("c4e278490500000000")
    item = isa.disassemble(Image(raw, 0x400000), 0x400000)
    with pytest.raises(ValueError, match="cannot verify replay"):
        rip_bounds((item,), X86_32)
    bad = replace(item, original_data=raw[:-1], length=len(raw) - 1)
    with pytest.raises(ValueError, match="cannot verify replay"):
        rip_bounds((bad,), X86_64)
    with pytest.raises(ValueError, match="cannot verify replay"):
        _trampoline_window(Hook("value", bad.address, (bad,), b""), isa, X86_64)


@pytest.mark.parametrize("target", [X86_32, X86_64])
def test_unverified_replay_rejects_non_tile_instructions(target: Target) -> None:
    isa = create_isa(target.isa)
    base = 0x400000
    # TDCALL also lacks a Capstone constructor. It must never gain
    # AMX's displacement fallback simply because its bytes are recognized.
    tdcall = isa.disassemble(Image(bytes.fromhex("660f01cc"), base), base)
    with pytest.raises(ValueError, match="cannot verify replay"):
        rip_bounds((tdcall,), target)
    # A shorter decode of an otherwise ordinary MOV also fails closed.
    raw = bytes.fromhex("89c090")
    mov = isa.disassemble(Image(raw, base), base)
    with pytest.raises(ValueError, match="cannot verify replay"):
        rip_bounds((replace(mov, original_data=raw, length=3),), target)


_TILE_FORMS = [
    (label.split()[0].lower(), case.data)
    for label, case in extensions(64) if case.data.startswith(b"\xc4")
]


@pytest.mark.parametrize("name,data", _TILE_FORMS)
def test_non_relative_tile_replay(name: str, data: bytes) -> None:
    isa = create_isa("x86_64")
    item = isa.disassemble(Image(data, 0x400000), 0x400000)
    assert isa._mnemonic(item) == name.upper()
    assert rip_bounds((item,), X86_64) == (0, (1 << 64) - 1)


@pytest.mark.parametrize("target,name,data", [
    *((X86_64, name, data) for name, data in _TILE_FORMS),
    (X86_64, "ldtilecfg", bytes.fromhex("c4e278490500000080")),
    (X86_64, "sttilecfg", bytes.fromhex("c4e279490500000080")),
    *((target, name.lower(), case.data) for target in (X86_32, X86_64) for name, case in tdx_forms(target.bits)),
])
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Capstone 6.0.0a11 omits AMX and TDX")
def test_capstone_extensions(target: Target, name: str, data: bytes) -> None:
    item = next(decoder(target).disasm(data, 0x400000), None)
    assert item is not None and (item.mnemonic, item.size) == (name, len(data))


@pytest.mark.parametrize("pad", ["", "f30f1efa", "2e646766f30f1efa"])
@pytest.mark.parametrize("opcode,disp", [
    ("c4e2784905", -0x80000000), ("c4e2794905", 0x7fffffff),
    ("67c4e2784905", -0x80000000), ("440f38f905", 0x7fffffff),
    ("660f01ce90", None),  # SEAMOPS followed by NOP. Capstone lacks SEAMOPS.
])
def test_original_hook_replay_bounds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], pad: str, opcode: str, disp: int | None,
) -> None:
    """The trampoline begins at the copied ENDBR, before the displaced operation."""
    base = 0x200000000
    image, manifest, source = (tmp_path / name for name in ("image", "raw.yaml", "hook.re.c"))
    source.write_text("int @value(void) { return value() + 2; }")
    body = bytes.fromhex(pad + opcode)
    if disp is not None:
        body += disp.to_bytes(4, "little", signed=True)
    image.write_bytes((body + b"\xc3").ljust(512, b"\0"))
    manifest.write_text(yaml.safe_dump({
        "binary": image.name, "isa": "x86_64",
        "regions": [dict(start_address=base, file_offset=0, length=512, permissions="rx")],
        "functions": {"value": dict(start_address=base, length=len(body) + 1, declaration="int value(void);")},
        "freed": [dict(address=base + 128, length=384, permissions="rx")],
    }))
    args = [str(manifest), str(source), "--codezipless"]
    assert main(["--requirements", *args]) == 0
    replay = json.loads(capsys.readouterr().out)["trampolines"]["value"]
    # The return JMP is five bytes. A signed-limit RIP displacement
    # constrains exactly one endpoint. Address-size override wraps at EIP.
    lo, hi = base - 5 - 0x7fffffff, base - 5 + 0x80000000
    if disp == 0x7fffffff:
        lo = base
    if disp == -0x80000000 and not opcode.startswith("67"):
        hi = base
    assert replay["size"] == len(body) + 5
    assert replay["bounds"] == [lo, hi]
    if hi == base:
        # Move the last encodable PC onto the first free byte, then
        # one byte short. Check the actual replay and failed output.
        output, receipt = tmp_path / "out", tmp_path / "receipt"
        args.extend(("-o", str(output), "-r", str(receipt)))
        for delta in (128, 127):
            data = body[:-4] + (delta - 0x80000000).to_bytes(4, "little", signed=True)
            image.write_bytes((data + b"\xc3").ljust(512, b"\0"))
            if delta == 128:
                assert main(args) == 0
                previous = output.read_bytes(), receipt.read_bytes()
                assert previous[0][128:128 + len(body)] == body
                capsys.readouterr()
            else:
                assert main(args) == 1
                assert "cannot relocate entry instruction" in capsys.readouterr().err
                assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("opcode,width,access", [
    ("c4e2784905", 64, "load"), ("c4e2794905", 64, "store"),
    ("440f38f905", 4, "store"), ("480f38f90d", 8, "store"),
    ("480f38f60d", 8, "store"), ("660f38f50d", 4, "store"),
    ("f30f012d", 8, "store"), ("f30fae35", 8, "store"),
    ("8b05", 4, "load"), ("8905", 4, "store"),
])
@pytest.mark.parametrize("prefix,marker", [("", "@"), ("67", "@@")])
def test_x86_hook_entry_access(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], opcode: str, width: int, access: str, prefix: str, marker: str,
) -> None:
    """The replay must not read the new jump or overwrite any byte of it."""
    image, manifest, source, output, receipt = (
        tmp_path / name for name in ("image", "raw.yaml", "hook.re.c", "out", "receipt")
    )
    base = 0x400000
    head = bytes.fromhex(prefix + opcode)
    pad = bytes.fromhex("2ef30f1efa") if prefix else b""
    size = len(head) + 4
    source.write_text(f"int {marker}value(void) {{ return value() + 2; }}")
    args = [str(manifest), str(source), "--codezipless", "-o", str(output), "-r", str(receipt)]
    manifest.write_text(yaml.safe_dump({
        "binary": image.name, "isa": "x86_64",
        "regions": [dict(start_address=base - 64, file_offset=0, length=512, permissions="rwx")],
        "functions": {"value": dict(start_address=base, length=len(pad) + size + 1, declaration="int value(void);")},
        "freed": [dict(address=base + 128, length=256, permissions="rx")],
    }))
    for offset in (-width, -width + 1, 0, size - 1):
        item = head + (offset - size).to_bytes(4, "little", signed=True)
        image.write_bytes((bytes(64) + pad + item + b"\xc3").ljust(512, b"\0"))
        if offset == -width:
            assert main(args) == 0
            previous = output.read_bytes(), receipt.read_bytes()
            capsys.readouterr()
        else:
            assert main(args) == 1
            error = capsys.readouterr().err
            assert "relative " + access in error and "entry window" in error
            assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("opcode,width,access", [
    ("c4e2784905", 64, "load"), ("c4e2794905", 64, "store"), ("440f38f905", 4, "store"),
    ("67c4e2784905", 64, "load"), ("67480f38f90d", 8, "store"),
    ("f30f012d", 8, "store"), ("f30fae35", 8, "store"),
])
def test_x86_unlisted_entry_access(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], opcode: str, width: int, access: str,
) -> None:
    """An omitted caller can reach the first overwritten byte through a wider access."""
    # Without a proven owner, F3 0F AE /6 (CLRSSBSY) can also be
    # entered at 0F AE /6 (XSAVEOPT). Align that alternate state area.
    clrssbsy = opcode == "f30fae35"
    base = 0x400008 if clrssbsy else 0x400000
    pc = base + 512 + ((1 << 32) if opcode.startswith("67") else 0)
    image, manifest, source, output, receipt = (
        tmp_path / name for name in ("image", "raw.yaml", "hook.re.c", "out", "receipt")
    )
    source.write_text("int @@value(void) { return value() + 2; }")
    args = [str(manifest), str(source), "--codezipless", "-o", str(output), "-r", str(receipt)]
    raw = bytes.fromhex("b801000000 c3").ljust(512, b"\0")
    head = bytes.fromhex(opcode)
    cases = [(1 - width, "r"), (-width, "rx"), (1 - width, "rx")]
    if clrssbsy:
        cases.append((-width - 64, "rx"))
    for delta, permissions in cases:
        displacement = base + delta - ((pc & 0xffffffff) + len(head) + 4)
        body = head + displacement.to_bytes(4, "little", signed=True) + b"\xc3"
        image.write_bytes(raw + body)
        manifest.write_text(yaml.safe_dump({
            "binary": image.name, "isa": "x86_64",
            "regions": [
                dict(start_address=base, file_offset=0, length=512, permissions="rwx"),
                dict(start_address=pc, file_offset=512, length=len(body), permissions=permissions),
            ],
            "functions": {"value": dict(start_address=base, length=6, declaration="int value(void);")},
            "freed": [dict(address=base + 128, length=256, permissions="rx")],
        }))
        alternate = clrssbsy and delta <= -width
        if permissions == "r" or (delta == -width and not alternate):
            assert main(args) == 0
            previous = output.read_bytes(), receipt.read_bytes()
            capsys.readouterr()
        else:
            assert main(args) == 1
            error = capsys.readouterr().err
            assert "relative " + access in error and hex(pc + int(alternate)) in error and "entry window" in error
            assert (output.read_bytes(), receipt.read_bytes()) == previous
            assert main(["--inspect", "--json", str(manifest), "value"]) == 0
            row, = json.loads(capsys.readouterr().out)["entries"]
            assert row["hook"] is None and "relative " + access in row["forced_error"]["diagnostic"]


@pytest.mark.parametrize("opcode,width,access", [
    ("d935", 28, "store"), ("d925", 28, "load"), ("9bd935", 28, "store"),
    ("66d935", 14, "store"), ("66d925", 14, "load"),
    ("6648d935", 28, "store"), ("6640d925", 14, "load"),
    ("dd35", 108, "store"), ("dd25", 108, "load"), ("9bdd35", 108, "store"),
    ("66dd35", 94, "store"), ("66dd25", 94, "load"),
    ("6648dd35", 108, "store"), ("6640dd25", 94, "load"),
    ("0fae05", 512, "store"), ("0fae0d", 512, "load"),
    ("480fae05", 512, "store"), ("67480fae0d", 512, "load"),
    ("0fae25", 0xffffffff, "store"), ("0fae2d", 0xffffffff, "load"),
    ("0fae35", 0xffffffff, "store"), ("0fc71d", 0xffffffff, "load"),
    ("0fc725", 0xffffffff, "store"), ("0fc72d", 0xffffffff, "store"),
    ("480fae25", 0xffffffff, "store"), ("67480fae2d", 0xffffffff, "load"),
    ("480fae35", 0xffffffff, "store"), ("480fc71d", 0xffffffff, "load"),
    ("480fc725", 0xffffffff, "store"), ("480fc72d", 0xffffffff, "store"),
    ("0fae05", 512, "assembly"), ("0fc71d", 0xffffffff, "assembly"),
    ("488d05", 8, "assembly"),  # Direct patches still protect LEA references.
])
def test_state_area_entry_access(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], opcode: str, width: int, access: str,
) -> None:
    """SDM vol. 2 x87, FX*, X* operands and CPUID. Keep the state area aligned."""
    image, manifest, output, receipt = (tmp_path / name for name in ("image", "raw.yaml", "out", "receipt"))
    if access == "assembly":
        source = tmp_path / "hook.re.s"
        source.write_text("@{value} -> adjust\n" + _handler(body=""))
    else:
        source = tmp_path / "hook.re.c"
        source.write_text("int @@value(void) { return value() + 2; }")
    args = [str(manifest), str(source), "--codezipless", "-o", str(output), "-r", str(receipt)]
    area = 0x400000
    # Put a 66H byte in the displacement, outside any operand-size prefix.
    head = bytes.fromhex(opcode)
    end = area + 0x109a
    pc = end - len(head) - 4 + ((1 << 32) if opcode.startswith("67") else 0)
    body = head + (area - end).to_bytes(4, "little", signed=True) + b"\xc3"
    image.write_bytes(bytes.fromhex("b801000000 c3").ljust(512, b"\0") + body)
    offsets = (width, width - 1) if width <= 512 else (width, -5, -4, 8192, width - 1)
    for offset in offsets:
        base = area + offset
        functions = {"value": dict(start_address=base, length=6, declaration="int value(void);")}
        if opcode.startswith(("66", "67")):
            # Prove that an alternate width or address is interior.
            functions["reader"] = dict(start_address=pc, length=len(body))
        manifest.write_text(yaml.safe_dump({
            "binary": image.name, "isa": "x86_64",
            "regions": [
                dict(start_address=base, file_offset=0, length=512, permissions="rwx"),
                dict(start_address=pc, file_offset=512, length=len(body), permissions="rx"),
            ],
            "functions": functions,
            "freed": [dict(address=base + 128, length=256, permissions="rx")],
        }))
        if offset in (width, -5):
            # Users of the ordinary scanner still request exact addresses.
            binary = read_raw_input(manifest).binary
            scan = create_isa("x86_64").iter_rip_references
            assert not list(scan(binary, pc, pc + 1, {base}))
            assert list(scan(binary, pc, pc + 1, {area})) == [(pc, area)]
            assert main(args) == 0
            previous = output.read_bytes(), receipt.read_bytes()
            capsys.readouterr()
        else:
            assert main(args) == 1
            error = capsys.readouterr().err
            message = "RIP-relative reference" if access == "assembly" else "PC-relative " + access
            assert message in error and hex(pc) in error
            assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("raw,base", [
    ("488d05f9ffffff", 0x400000),  # LEA
    ("0f1f05f9ffffff", 0x400000),  # NOP
    ("e8fbffffff", 0x400000),      # direct CALL to the entry
    ("67c4e2784905f6ffffff", 0x100400000),  # EIP addresses low memory
])
def test_x86_entry_address_without_overlap(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], raw: str, base: int,
) -> None:
    image, manifest = (tmp_path / name for name in ("image", "raw.yaml"))
    data = bytes.fromhex(raw + "c3")
    image.write_bytes(data)
    manifest.write_text(yaml.safe_dump({
        "binary": image.name, "isa": "x86_64",
        "regions": [dict(start_address=base, file_offset=0, length=len(data), permissions="rx")],
        "functions": {"value": dict(start_address=base, length=len(data), declaration="int value(void);")},
    }))
    assert main(["--inspect", "--json", str(manifest), "value"]) == 0
    row, = json.loads(capsys.readouterr().out)["entries"]
    assert row["hook"] == "@"


@pytest.mark.parametrize("op", ["488d05", "e9"])
def test_x86_alternate_entry_access(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], op: str,
) -> None:
    """A hidden entry after 67H restores RIP-relative addressing above 4 GiB."""
    base = 0x100400000
    image, manifest = (tmp_path / name for name in ("image", "raw.yaml"))
    data = bytes.fromhex("67c4e2784905f6ffffffc3").ljust(64, b"\x90")
    pc = base + len(data)
    code = bytes.fromhex(op)
    caller = code + (base + 1 - pc - len(code) - 4).to_bytes(4, "little", signed=True)
    image.write_bytes(data + caller)
    manifest.write_text(yaml.safe_dump({
        "binary": image.name, "isa": "x86_64",
        "regions": [dict(start_address=base, file_offset=0, length=len(data + caller), permissions="rx")],
        "functions": {"value": dict(start_address=base, length=11, declaration="int value(void);")},
    }))
    assert main(["--inspect", "--json", str(manifest), "value"]) == 0
    row, = json.loads(capsys.readouterr().out)["entries"]
    assert row["hook"] is None
    assert "PC-relative load" in row["forced_error"]["diagnostic"]


@pytest.mark.parametrize("opcode", ["440f38f905", "c4e2784905", "c4e2794905"])
def test_hook_extension_replay_and_enclu_refusal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], opcode: str,
) -> None:
    base = 0x400000
    image, manifest, source, output, receipt = (
        tmp_path / name for name in ("image", "raw.yaml", "hook.re.c", "out", "receipt")
    )
    source.write_text("int @value(void) { return value() + 2; }")
    args = [str(manifest), str(source), "--codezipless", "-o", str(output), "-r", str(receipt)]
    manifest.write_text(yaml.safe_dump({
        "binary": image.name, "isa": "x86_64",
        "regions": [dict(start_address=base, file_offset=0, length=512, permissions="rx")],
        "functions": {"value": dict(start_address=base, length=10, declaration="int value(void);")},
        "freed": [dict(address=base + 128, length=384, permissions="rx")],
    }))
    head = bytes.fromhex(opcode)
    raw = head + (64 - 9).to_bytes(4, "little") + b"\xc3"
    image.write_bytes(raw.ljust(512, b"\0"))
    assert main(["--plan", *args]) == 0
    replay = json.loads(capsys.readouterr().out)["trampolines"]["value"]["address"]
    assert main(args) == 0
    previous = output.read_bytes(), receipt.read_bytes()
    start = replay - base
    assert previous[0][start:start + 9] == head + (64 - start - 9).to_bytes(4, "little", signed=True)
    assert _jump(previous[0][start + 9:start + 14], replay + 9) == base + 9
    capsys.readouterr()

    # An ENCLU leaf can exit through a register and expose the original
    # context. The unresolved edge must reach hook validation.
    image.write_bytes((bytes.fromhex("0f01d7") + b"\x90" * 6 + b"\xc3").ljust(512, b"\0"))
    assert main(args) == 1
    assert "unresolved local control flow" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous

    # VMFUNC continues locally but can change the mapping of the replay PC.
    image.write_bytes((bytes.fromhex("0f01d4") + b"\x90" * 6 + b"\xc3").ljust(512, b"\0"))
    assert main(args) == 1
    assert "cannot move VMFUNC" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous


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
