"""Execute RV32 and RV64 direct patches, including compressed, mixed-width windows."""

from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess
import xml.etree.ElementTree as ET

from elftools.elf.elffile import ELFFile
import pytest
import yaml

from binary.binary import Binary
from ir import Address, BasicBlock, Function
from isa import create_isa
from recr import main
from recompiler import riscv
from recompiler.patch_riscv import validate_handler, validate_window
from recompiler.placement import Relocation, Symbol, _Image
from recompiler.target import raw_target
from test.test_recr import _apply_patchstream
from test.test_recr_riscv import RISCV64_CC, _qemu_command


def _jal_destination(image: Binary, address: int) -> int:
    # Independently read the J-type immediate and verify rd=x0 (no link).
    word = int.from_bytes(image.read(address, 4), "little")
    assert word & 0xfff == 0x6f
    return (address + (word >> 20 & 0x7fe) + (word >> 9 & 0x800)
            + (word & 0xff000) - (word >> 31 << 20))


def _program(tmp_path: Path, bits: int, abi: str, compressed: bool) -> tuple[Path, int, list[str]]:
    march = f"rv{bits}i" + ("c" if compressed else "")
    program = tmp_path / "program.S"
    program.write_text(f"""
        .text
        .global _start, transform, spare
    _start:
        li a0, 2
        jal ra, transform
        li a7, 93
        ecall
        .size _start, .-_start
        .balign 4
    transform:
        {"c.addi a0, 1" if compressed else ""}
        {"c.addi a0, 2" if compressed else ""}
        .insn i 0x13, 0, a0, a0, 3
        addi a0, a0, 4
        ret
        .size transform, .-transform
        .zero 16
        .balign 4
    spare:
        .fill 31,4,0x00000013
        .insn i 0x67, 0, zero, ra, 0
        .size spare, .-spare
    """)
    original = tmp_path / "original"
    subprocess.run([
        *RISCV64_CC, f"-march={march}", f"-mabi={abi}", "-nostdlib", "-static", "-no-pie",
        "-Wl,--no-relax,-Ttext=0x400000", program, "-o", original,
    ], check=True, capture_output=True)
    with original.open("rb") as stream:
        elf = ELFFile(stream)
        symbols = elf.get_section_by_name(".symtab")
        transform, = symbols.get_symbol_by_name("transform")
        spare, = symbols.get_symbol_by_name("spare")
        entry = transform["st_value"]
        if not compressed:
            root = ET.Element("PROGRAM")
            ET.SubElement(root, "PROCESSOR", LANGUAGE_PROVIDER=f"RISCV:LE:{bits}:default:gcc")
            functions = ET.SubElement(root, "FUNCTIONS")
            for name in ("_start", "transform", "spare"):
                symbol, = symbols.get_symbol_by_name(name)
                start = symbol["st_value"]
                node = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=f"{start:x}")
                ET.SubElement(node, "ADDRESS_RANGE", START=f"{start:x}", END=f"{start + symbol['st_size'] - 1:x}")
            export = tmp_path / "program.xml"
            ET.ElementTree(root).write(export)
            return original, entry, [str(original), str(export)]
        slot = spare["st_value"]
        section = elf.get_section_by_name(".text")
        text = dict(start_address=section["sh_addr"], file_offset=section["sh_offset"],
                    length=section["sh_size"], permissions="rx")
    manifest = tmp_path / "raw.yaml"
    manifest.write_text(yaml.safe_dump({
        "binary": original.name, "isa": f"riscv{bits}", "riscv": {"march": march, "abi": abi},
        "regions": [text], "freed": [{"address": slot, "length": 128, "permissions": "rx"}],
        "entry_points": [entry],
        "functions": {"transform": dict(start_address=entry, length=transform["st_size"])},
    }))
    return original, entry + 2, [str(manifest), "--codezipless"]


@pytest.mark.parametrize("bits,abi", [(32, "ilp32"), (64, "lp64")])
@pytest.mark.parametrize("compressed", [False, True], ids=["elf-entry", "raw-mixed-width-interior"])
def test_direct_riscv_patch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bits: int, abi: str, compressed: bool,
) -> None:
    original, site, inputs = _program(tmp_path, bits, abi, compressed)
    size = 6 if compressed else 4
    before = Binary(original)
    displaced = before.read(site, size)
    successor = before.read(site + size, 4)
    selector = hex(site) if compressed else "transform"
    source = tmp_path / "double.re.s"
    source.write_text(f"""
        @{{{selector}}} -> twice expect "{displaced.hex(' ')}"
        .section .text.twice,"ax",@progbits
        .globl twice
        .type twice, @function
    twice:
        slli a0, a0, 1
        j __recr_resume_twice
        .size twice, .-twice
        .section .note.GNU-stack,"",@progbits
    """)
    output, receipt, patch = (tmp_path / name for name in ("patched", "receipt", "stream"))
    args = [*inputs, str(source), "--cc", shlex.join(RISCV64_CC),
            "-o", str(output), "-r", str(receipt), "-p", str(patch)]

    assert subprocess.run(_qemu_command(original, bits), timeout=5).returncode == (12 if compressed else 9)
    assert main(["--plan", *args]) == 0
    report, = json.loads(capsys.readouterr().out)["assembly_patches"]
    assert report["requested_address"] == report["patch_address"] == site
    assert report["size"] == size
    assert report["resume_address"] == site + size
    assert report["state"] == f"riscv{bits}"
    assert main(args) == 0
    assert _apply_patchstream(before, patch.read_bytes(), "I" if bits == 32 else "Q") == output.read_bytes()
    image = Binary(output)
    handler = _jal_destination(image, site)
    assert handler == report["handler_address"]
    if compressed:
        assert image.read(site + 4, 2) == b"\x01\x00"
    shift = bytes.fromhex("06 05" if compressed else "13 15 15 00")
    assert image.read(handler, len(shift)) == shift
    replay = _jal_destination(image, handler + len(shift))
    assert replay == report["trampoline_address"]
    assert image.read(replay, size) == displaced
    assert _jal_destination(image, replay + size) == site + size
    assert image.read(site + size, 4) == successor
    assert subprocess.run(_qemu_command(output, bits), timeout=5).returncode == (15 if compressed else 11)

    # Calling instead of jumping would corrupt the original return address.
    outputs = {path: path.read_bytes() for path in (output, receipt, patch)}
    source.write_text(source.read_text().replace("j __recr", "jal ra, __recr"))
    assert main(args) == 1
    assert "non-linking" in capsys.readouterr().err
    assert all(path.read_bytes() == data for path, data in outputs.items())


@pytest.mark.parametrize("bits,abi", [(32, "ilp32"), (64, "lp64")])
@pytest.mark.parametrize("incoming", [False, True])
def test_misa_assembly_patch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bits: int, abi: str, incoming: bool,
) -> None:
    """A patch inside a word-only path needs an aligned handler and replay."""
    image, manifest, source = (tmp_path / name for name in ("image", "raw.yaml", "inc.re.s"))
    output, receipt = tmp_path / "output", tmp_path / "receipt"
    args = [str(manifest), str(source), "--codezipless", "--cc", shlex.join(RISCV64_CC),
            "-o", str(output), "-r", str(receipt)]
    base = 0x400000
    prefix = bytes.fromhex("6f004000 13053500") if incoming else b""
    site = base + 4 + len(prefix)

    def prepare(clear: bool, compressed: bool, operation: str = "addi a0,a0,2") -> None:
        mask = bytes.fromhex("73701230" if clear else "73700230")
        code = mask + prefix + bytes.fromhex("13051500 73601230 67800000")
        image.write_bytes(code + bytes(20))
        owner = base + (8 if incoming else 0)
        functions = {"worker": dict(start_address=owner, length=base + len(code) - owner)}
        if incoming:
            functions["caller"] = dict(start_address=base, length=8)
        slots = [base + 0x1002, base + 0x2002]
        regions = [dict(start_address=base, file_offset=0, length=len(code), permissions="rx")]
        regions.extend(dict(start_address=at, file_offset=len(code) + 10 * i, length=10, permissions="rx")
                       for i, at in enumerate(slots))
        manifest.write_text(yaml.safe_dump({
            "binary": image.name, "isa": f"riscv{bits}", "riscv": {"march": f"rv{bits}ic_zicsr", "abi": abi},
            "regions": regions, "functions": functions,
            "freed": [dict(address=at, length=10, permissions="rx") for at in slots],
        }))
        source.write_text(f"""
            @{{{site:#x}}} -> inc
            .section .text.inc,"ax",@progbits
            .globl inc
            .type inc,@function
        inc:
            {".option rvc" if compressed else ".option norvc"}
            {operation}
            .option norvc
            j __recr_resume_inc
            .size inc,.-inc
        """)

    prepare(False, True)
    assert main(args) == 0
    capsys.readouterr()
    prepare(True, False)
    assert main(["--plan", *args]) == 0
    plan = json.loads(capsys.readouterr().out)
    patch, = plan["assembly_patches"]
    assert patch["trampoline_alignment"] == 4
    assert (patch["trampoline_address"], patch["handler_address"]) == (base + 0x1004, base + 0x2004)
    assert main(args) == 0
    previous = output.read_bytes(), receipt.read_bytes()
    slots = previous[0][-20:]
    assert slots[:6] == bytes.fromhex("0000 13051500")
    assert slots[10:16] == bytes.fromhex("0000 13052500")
    capsys.readouterr()
    prepare(True, True)
    for options in (["--plan"], []):
        assert main([*options, *args]) == 1
        assert "misa.C" in capsys.readouterr().err
        assert (output.read_bytes(), receipt.read_bytes()) == previous

    # A handler cannot change IALIGN between the site and its private
    # continuation. The straight-line handler check rejects system writes.
    prepare(False, False, "csrci misa,4")
    for options in (["--plan"], []):
        assert main([*options, *args]) == 1
        assert "expected straight-line RISC-V assembly" in capsys.readouterr().err
        assert (output.read_bytes(), receipt.read_bytes()) == previous


_RV32 = raw_target("riscv32", {"march": "rv32iac", "abi": "ilp32"})
_RESUME = Symbol("__recr_resume_twice", "SHN_UNDEF", 0)


@pytest.mark.parametrize("raw,kind,offset,addend,diagnostic", [
    ("6f000000", riscv.BRANCH_RELOC, 0, 0, "R_RISCV_JAL"),
    ("6f000000", riscv.JAL, 0, 2, "non-linking"),
    ("6f000000 6f000000", riscv.JAL, 0, 0, "non-linking"),
    ("ef000000", riscv.JAL, 0, 0, "non-linking"),
    ("0120", riscv.RVC_JUMP, 0, 0, "non-linking"),  # RV32 C.JAL
    ("8280 6f000000", riscv.JAL, 2, 0, "straight-line"),  # C.JR ra
    ("73000000 6f000000", riscv.JAL, 4, 0, "straight-line"),  # ECALL
    ("1305 6f000000", riscv.JAL, 2, 0, "outside"),  # middle of ADDI
], ids=["kind", "addend", "offset", "jal", "c.jal", "early-ret", "ecall", "overlap"])
def test_invalid_riscv_handler(raw: str, kind: int, offset: int, addend: int, diagnostic: str) -> None:
    relocation = Relocation(offset, kind, _RESUME, addend)
    with pytest.raises(ValueError, match=diagnostic):
        validate_handler(bytes.fromhex(raw), 0x4000, relocation, _RV32, None)


def test_compressed_continuation() -> None:
    code = bytes.fromhex("0605 11a0")  # c.slli a0, 1 followed by c.j +4
    relocation = Relocation(2, riscv.RVC_JUMP, _RESUME, 0)
    validate_handler(code, 0x4000, relocation, _RV32, 0x4006)
    with pytest.raises(ValueError, match="destination"):
        validate_handler(code, 0x4000, relocation, _RV32, 0x4004)
    no_rvc = raw_target("riscv32", {"march": "rv32i", "abi": "ilp32"})
    with pytest.raises(ValueError, match="R_RISCV_JAL"):
        validate_handler(code[-2:], 0x4000, Relocation(0, riscv.RVC_JUMP, _RESUME, 0), no_rvc, None)


@pytest.mark.parametrize("raw,site,diagnostic", [
    ("2fa20510 13051500", 4, "LR/SC"),
    ("13051500 2fa24518", 0, "LR/SC"),
    ("13051500 17301200", 0, "context-dependent"),
    ("33002000 13051500", 4, "context-dependent"),
    ("17301200 13051500", 4, None),
    ("0f00f00f", 0, "unsupported"),
    ("1310f001 73001000 13507040", 0, "context-dependent"),
    ("1310f001 73001000 13507040", 8, "context-dependent"),
    ("1310f001 73001000 13506040", 0, None),
], ids=["after-lr", "before-sc", "interior-lpad", "after-ntl", "entry-lpad", "fence",
        "semihosting-entry", "semihosting-exit", "standalone-hint"])
def test_riscv_window_context(raw: str, site: int, diagnostic: str | None) -> None:
    target = raw_target("riscv32", {"march": "rv32ia_zicfilp_zihintntl", "abi": "ilp32"})
    isa = create_isa(target.isa, march=target.march)
    image = _Image(bytes.fromhex(raw))
    function = Function("f", 0, 0, len(image.data))
    block = BasicBlock(Address.absolute(0), function)
    function.basic_blocks.append(block)
    block.instructions = [isa.disassemble(image, pc) for pc in range(0, len(image.data), 4)]
    window = (block.instructions[site // 4],)
    if diagnostic is None:
        validate_window(image, function, window, target, isa)
    else:
        with pytest.raises(ValueError, match=diagnostic):
            validate_window(image, function, window, target, isa)
