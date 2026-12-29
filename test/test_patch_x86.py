"""Execute x86 direct assembly patches and check all three jumps and both patch stream formats."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from elftools.elf.elffile import ELFFile
import pytest

from binary.binary import Binary
from recr import main
from recompiler.raw import read_raw_input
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


@pytest.mark.parametrize("pie", [False, True], ids=["fixed", "pie"])
@pytest.mark.parametrize("change", [False, True], ids=["identity", "change"])
def test_interior_x86_patch(tmp_path: Path, capsys: pytest.CaptureFixture[str], pie: bool, change: bool) -> None:
    original, program, xml, source, patched = (tmp_path / n for n in (
        "original", "program.s", "functions.xml", "patch.re.s", "patched",
    ))
    program.write_text("""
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
    add %eax, amount(%rip)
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
    moved = result.read(trampoline, 6)
    assert moved[:2] == b"\x01\x05"
    assert trampoline + 6 + int.from_bytes(moved[2:], "little", signed=True) == amount
    assert result.read(site, 6)[5:] == b"\x90"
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
