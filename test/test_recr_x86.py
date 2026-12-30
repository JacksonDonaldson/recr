"""Run rewritten ELF32 fixtures and verify x86 CLI safety checks."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

from elftools.elf.elffile import ELFFile
import pytest
import yaml

from binary.binary import Binary
import codezip
from ir import Address, InstructionType
from isa import create_isa
import recr
from recompiler.raw import read_raw_input
from test.test_recr import _apply_patchstream


def run_x86(path: Path) -> int:
    runner = os.environ.get("X86_QEMU") or shutil.which("qemu-i386-static") or shutil.which("qemu-i386")
    return subprocess.run([runner, path] if runner else [path], timeout=10).returncode


@pytest.fixture
def elf32(tmp_path: Path) -> tuple[Path, Path, dict[str, tuple[int, int]]]:
    return _build_elf32(tmp_path, r"""
        .text
        .globl _start
        .type _start,@function
    _start:
        lea fn_a, %edi
        push $1
        call *%edi
        add $4, %esp
        mov %eax, %ebx
        call 2f
    2:  pop %esi
        lea fn_b-2b(%esi), %esi
        push $2
        call *%esi
        add $4, %esp
        add %eax, %ebx
        push $3
        call fn_c
        add $4, %esp
        add %eax, %ebx
        mov $1, %eax
        int $0x80
    1:  jmp 1b
        .size _start, .-_start

        .macro calc name, extra
        .type \name,@function
    \name:
        endbr32
        mov 4(%esp), %eax
        imul $13, %eax
        xor $3, %eax
        rol $2, %eax
        add $4, %eax
        add $\extra, %eax
        ret
        .size \name, .-\name
        .endm

        calc fn_a, 1
        calc fn_b, 2
        calc fn_c, 3

        .type spare,@function
    spare:
        .fill 1023, 1, 0x90
        ret
        .size spare, .-spare
        .section .note.GNU-stack,"",@progbits
    """)


def _build_elf32(tmp_path: Path, source: str) -> tuple[Path, Path, dict[str, tuple[int, int]]]:
    asm = tmp_path / "fixture.S"
    asm.write_text(source, encoding="utf-8")
    binary = tmp_path / "fixture"
    subprocess.run(["gcc", "-m32", "-nostdlib", "-static", "-no-pie", asm, "-o", binary], check=True)
    export = tmp_path / "fixture.xml"
    root = ET.Element("PROGRAM")
    ET.SubElement(root, "PROCESSOR", LANGUAGE_PROVIDER="x86:LE:32:default:gcc", ENDIAN="little")
    functions = ET.SubElement(root, "FUNCTIONS")
    locations = {}
    with binary.open("rb") as stream:
        elf = ELFFile(stream)
        assert elf.elfclass == 32 and elf.header.e_machine == "EM_386"
        symbols = elf.get_section_by_name(".symtab")
        for name in ("_start", "fn_a", "fn_b", "fn_c", "spare"):
            symbol, = symbols.get_symbol_by_name(name)
            start, length = symbol["st_value"], symbol["st_size"]
            locations[name] = start, length
            function = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=f"{start:x}")
            ET.SubElement(function, "ADDRESS_RANGE", START=f"{start:x}", END=f"{start + length - 1:x}")
            if name.startswith("fn_"):
                ET.SubElement(function, "TYPEINFO_CMT").text = f"int {name}(int value)"
                ET.SubElement(function, "RETURN_TYPE", DATATYPE="int")
    ET.ElementTree(root).write(export)
    return binary, export, locations


@pytest.mark.parametrize("inline", [False, True], ids=["pc-thunk", "call-pop"])
def test_elf32_outline_preserves_observed_eip(tmp_path: Path, inline: bool) -> None:
    # Each function returns the pushed EIP relative to its own entry.
    source = r"""
        .text
        .globl _start
        .type _start,@function
    _start:
        mov $1, %ebx
        .irp name, fn_a, fn_b, fn_c
        call \name
        cmp $20, %eax
        jne 1f
        .endr
        xor %ebx, %ebx
    1:  mov $1, %eax
        int $0x80
    2:  jmp 2b
        .size _start, .-_start

        .irp name, fn_a, fn_b, fn_c
        .type \name,@function
    \name:
        mov $1, %eax
        mov $2, %ecx
        mov $3, %edx
        GET_PC
        sub $\name, %eax
        ret
        .size \name, .-\name
        .endr
    thunk:
        mov (%esp), %eax
        ret
        .type spare,@function
    spare:
        .fill 15, 1, 0x90
        ret
        .size spare, .-spare
        .section .note.GNU-stack,"",@progbits
    """
    get_pc = "call 1f\n1: pop %eax" if inline else "call thunk"
    binary, export, locations = _build_elf32(tmp_path, source.replace("GET_PC", get_pc))
    output, receipt = tmp_path / "optimized", tmp_path / "receipt.yaml"
    assert run_x86(binary) == 0
    assert codezip.main([str(binary), str(export), "-o", str(output), "-r", str(receipt)]) == 0
    assert run_x86(output) == 0
    assert binary.stat().st_size == output.stat().st_size
    original, image = Binary(binary), Binary(output)
    freed = {(item["address"], item["length"]) for item in yaml.safe_load(receipt.read_text())["freed"]}
    for name in ("fn_a", "fn_b", "fn_c"):
        start, length = locations[name]
        assert image.read(start + 15, length - 15) == original.read(start + 15, length - 15)
        assert (start + 7, 8) in freed
        assert image.read(start + 7, 8) == b"\xff" * 8
        assert image.read(start + 5, 2) == b"\xeb\x08"


def test_elf32_keeps_function_referenced_only_by_second_lea(tmp_path: Path) -> None:
    binary, export, locations = _build_elf32(tmp_path, r"""
        .text
        .globl _start
        .type _start,@function
    _start:
        call 1f
    1:  pop %ebx
        lea fn_a-1b(%ebx), %eax
        lea fn_b-1b(%ebx), %edx
        xor %ebx, %ebx
        call *%eax
        call *%edx
        call fn_c
        mov $1, %eax
        int $0x80
    2:  jmp 2b
        .size _start, .-_start

        .macro calc name, value
        .type \name,@function
    \name:
        add $\value, %ebx
        ret
        .size \name, .-\name
        .endm
        calc fn_a, 1
        calc fn_b, 2
        calc fn_c, 4
        calc spare, 8
        .section .note.GNU-stack,"",@progbits
    """)
    output, receipt = tmp_path / "optimized", tmp_path / "receipt.yaml"
    assert run_x86(binary) == 7
    assert codezip.main([str(binary), str(export), "-o", str(output), "-r", str(receipt)]) == 0
    freed = [(item["address"], item["length"]) for item in yaml.safe_load(receipt.read_text())["freed"]]
    assert freed == [locations["spare"]]
    start, length = locations["fn_b"]
    assert Binary(output).read(start, length) == Binary(binary).read(start, length)
    assert run_x86(output) == 7


def test_elf32_outline_and_keep_absolute_lea_reference(elf32, tmp_path: Path) -> None:
    binary, export, locations = elf32
    output, receipt = tmp_path / "optimized", tmp_path / "codezip.yaml"
    original = binary.read_bytes()
    result = run_x86(binary)
    assert result == (61 + 106 + 151) % 256
    assert codezip.main([str(binary), str(export), "-o", str(output), "-r", str(receipt)]) == 0
    assert run_x86(output) == result
    assert binary.read_bytes() == original
    assert len(output.read_bytes()) == len(original)

    image = Binary(output)
    isa = create_isa("x86")
    destinations = set()
    for name in ("fn_a", "fn_b", "fn_c"):
        start, _ = locations[name]
        assert image.read(start, 4) == bytes.fromhex("f30f1efb")
        call = isa.decode_flows(image, start + 4)
        assert call.type is InstructionType.CALL
        assert call.flows_to[1] == Address.absolute(start + 9)
        destinations.add(call.flows_to[0].value)
    assert len(destinations) == 1
    payload = yaml.safe_load(receipt.read_text())
    assert payload["modified"]
    assert sum(item["length"] for item in payload["freed"]) > 900
    for item in payload["freed"]:
        assert image.read(item["address"], item["length"]) == b"\xff" * item["length"]
    described = set()
    for item in payload["freed"] + payload["modified"]:
        start = image.virtual_to_file(item["address"])
        described.update(range(start, start + item["length"]))
    assert {i for i, (before, after) in enumerate(zip(original, output.read_bytes())) if before != after} <= described


@pytest.mark.parametrize("prefix,blocked", [
    ("8cd0 50 17", True),   # MOV EAX,SS / PUSH EAX / POP SS
    ("90 6a17 58", False),  # NOP / PUSH 0x17 / POP EAX
])
def test_elf32_pop_ss_blocks_outlining(elf32, tmp_path: Path, prefix: str, blocked: bool) -> None:
    binary, export, locations = elf32
    output = tmp_path / "optimized"
    original = Binary(binary)
    sites = [locations[name] for name in ("fn_a", "fn_b", "fn_c")]
    for start, _ in sites:
        assert original.read(start, 4) == bytes.fromhex("f30f1efb")
        original.write(start, bytes.fromhex(prefix))
    original.write_to_disk(binary)
    assert run_x86(binary) == (61 + 106 + 151) % 256
    assert codezip.main([str(binary), str(export), "-o", str(output)]) == 0
    assert run_x86(output) == run_x86(binary)
    image = Binary(output)
    isa = create_isa("x86")
    targets = set()
    for start, length in sites:
        if blocked:
            assert image.read(start, length) == original.read(start, length)
        else:
            assert image.read(start, 4) == original.read(start, 4)
            call = isa.decode_flows(image, start + 4)
            assert call.type is InstructionType.CALL
            targets.add(call.flows_to[0])
    if not blocked:
        assert len(targets) == 1


@pytest.mark.parametrize("name,encoding", [
    ("x86", "17"), ("x86", "8ed0"), ("x86", "fb"),
    ("x86_64", "8ed0"), ("x86_64", "fb"), ("x86_64", "66fb"),
])
def test_raw_x86_interrupt_shadow_trampoline_boundary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str, encoding: str,
) -> None:
    # Intel SDM vol. 3A §§7.8.1, 7.8.3. A trampoline's return jump
    # must never replace the instruction protected by STI or MOV/POP SS.
    prefix = bytes.fromhex("8cd0 50 90" if encoding == "17" else "8cd0 90 90")
    pair = bytes.fromhex(encoding + " 89e0")
    length = len(prefix) + len(pair) + 2
    image, manifest, source = (tmp_path / file for file in ("image.bin", "raw.yaml", "hook.re.c"))
    output, receipt = tmp_path / "patched", tmp_path / "receipt.yaml"
    manifest.write_text(yaml.safe_dump({
        "binary": image.name, "isa": name,
        "regions": [dict(start_address=0x1000, file_offset=0, length=256, permissions="rx")],
        "functions": {"fn": dict(start_address=0x1000, length=length, declaration="int fn(void);")},
        "freed": [dict(address=0x1040, length=192, permissions="rx")],
    }))
    source.write_text("int @fn(void) { return fn() + 2; }")
    args = [str(manifest), str(source), "--codezipless", "-o", str(output), "-r", str(receipt)]
    # The five-byte entry jump ends immediately before the protected pair.
    image.write_bytes((prefix + b"\x90" + pair + b"\xc3").ljust(256, b"\0"))
    assert recr.main(args) == 0
    previous = output.read_bytes(), receipt.read_bytes()
    assert previous[0][0] == 0xe9 and previous[0][5:length] == pair + b"\xc3"
    capsys.readouterr()

    # Moving one NOP before the RET would split the pair.
    original = (prefix + pair + b"\x90\xc3").ljust(256, b"\0")
    image.write_bytes(original)
    assert recr.main(args) == 1
    assert "cannot relocate entry instruction of 'fn' from 0x1004" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == previous
    assert image.read_bytes() == original


def test_elf32_recr_hook_and_patch_replay(elf32, tmp_path: Path) -> None:
    binary, export, locations = elf32
    source, output, patch = (tmp_path / name for name in ("hook.re.c", "patched", "patch"))
    source.write_text("int @fn_a(int value) { return fn_a(value) + fn_b(1) + 5; }\n")
    assert recr.main([str(binary), str(export), str(source), "-o", str(output), "-p", str(patch)]) == 0
    assert run_x86(output) == (run_x86(binary) + 67) % 256
    assert output.read_bytes() == _apply_patchstream(Binary(binary), patch.read_bytes(), "I")
    assert Binary(output).read(locations["fn_a"][0], 5) == bytes.fromhex("f30f1efbe9")


@pytest.mark.parametrize("convention", ["__cdecl", "__stdcall", "__fastcall", "__regparm3"])
def test_i386_hook_checks_exported_calling_convention(elf32, tmp_path: Path, capsys, convention: str) -> None:
    binary, export, _ = elf32
    xml = ET.parse(export)
    xml.find("FUNCTIONS/FUNCTION[@NAME='fn_a']/TYPEINFO_CMT").text = f"int {convention} fn_a(int value)"
    xml.write(export)
    source, output, receipt = (tmp_path / name for name in ("hook.re.c", "patched", "recr.yaml"))
    source.write_text("int @fn_a(int value) { return fn_a(value) + 1; }\n")
    for path in (output, receipt):
        path.write_bytes(b"previous")
    status = recr.main([str(binary), str(export), str(source), "-o", str(output), "-r", str(receipt)])
    if convention == "__cdecl":
        assert status == 0
        assert run_x86(output) == run_x86(binary) + 1
    else:
        assert status == 1
        diagnostic = capsys.readouterr().err
        assert "'fn_a'" in diagnostic
        assert f"unsupported i386 calling convention {convention!r}" in diagnostic
        assert output.read_bytes() == receipt.read_bytes() == b"previous"


def test_i386_absolute_relocation_wraps_like_gnu_ld(elf32, tmp_path: Path) -> None:
    binary, export, locations = elf32
    source, output = tmp_path / "hook.re.c", tmp_path / "patched"
    body = "{ return (unsigned)fn_b - 0x10000000u; }"
    source.write_text(f"int @fn_a(int value) {body}\n")
    assert locations["fn_b"][0] < 0x10000000
    assert recr.main([str(binary), str(export), str(source), "-o", str(output)]) == 0

    oracle, obj, linked = (tmp_path / name for name in ("oracle.c", "oracle.o", "oracle"))
    oracle.write_text(f"extern int fn_b(int);\nint oracle(int value) {body}\n")
    subprocess.run(["gcc", "-m32", "-Os", "-fno-pie", "-c", oracle, "-o", obj], check=True)
    subprocess.run([
        "ld", "-m", "elf_i386", "-e", "oracle", "--defsym", f"fn_b={locations['fn_b'][0]:#x}",
        obj, "-o", linked,
    ], check=True)
    with linked.open("rb") as stream:
        expected = ELFFile(stream).get_section_by_name(".text").data()
    image = Binary(output)
    entry = locations["fn_a"][0] + 4  # Skip ENDBR32.
    branch = create_isa("x86").decode_flows(image, entry)
    assert branch.type is InstructionType.BRANCH
    assert image.read(branch.flows_to[0].value, len(expected)) == expected


@pytest.fixture
def raw_x86(elf32, tmp_path: Path) -> tuple[Path, dict]:
    binary, _, locations = elf32
    with binary.open("rb") as stream:
        text = ELFFile(stream).get_section_by_name(".text")
        region = dict(start_address=text["sh_addr"], length=text["sh_size"], file_offset=text["sh_offset"])
    return tmp_path / "firmware.yaml", {
        "binary": binary.name, "isa": "x86", "entry_points": [locations["_start"][0]], "regions": [region],
    }


@pytest.mark.parametrize("split", [False, True])
def test_raw_i386_retains_function_referenced_across_mappings(
    elf32, raw_x86, tmp_path: Path, split: bool,
) -> None:
    binary, export, locations = elf32
    manifest, document = raw_x86
    xml = ET.parse(export)
    functions = xml.find("FUNCTIONS")
    functions.remove(functions.find("FUNCTION[@NAME='_start']"))
    xml.write(export)  # The entry point is protected by the manifest.
    if split:
        region, = document["regions"]
        entry, length = locations["_start"]
        data = Binary(binary).read(entry, length)
        boundary = entry + data.index(bytes.fromhex("e8000000005e")) + 5
        offset = boundary - region["start_address"]
        document["regions"] = [
            {**region, "length": offset},
            dict(start_address=boundary, length=region["length"] - offset, file_offset=region["file_offset"] + offset),
        ]
    manifest.write_text(yaml.safe_dump(document))
    source, output, receipt = (tmp_path / name for name in ("hook.re.c", "patched", "recr.yaml"))
    source.write_text("int @fn_a(int value) { return fn_a(value) + 1; }\n")
    assert recr.main([str(manifest), str(export), str(source), "-o", str(output), "-r", str(receipt)]) == 0
    freed = yaml.safe_load(receipt.read_text())["freed"]
    live, _ = locations["fn_b"]
    spare, length = locations["spare"]
    assert all(not item["address"] <= live < item["address"] + item["length"] for item in freed)
    assert any(spare <= item["address"] < item["address"] + item["length"] <= spare + length for item in freed)
    assert Binary(output).read(live, 4) == bytes.fromhex("f30f1efb")
    assert run_x86(output) == run_x86(binary) + 1


def test_raw_i386_rejects_ghidra_real_mode(elf32, raw_x86, tmp_path: Path, capsys) -> None:
    binary, export, _ = elf32
    manifest, document = raw_x86
    manifest.write_text(yaml.safe_dump(document))
    raw = read_raw_input(manifest, export)
    assert (raw.parsed.isa, raw.exports.target.machine, raw.exports.target.bits) == ("x86", "EM_386", 32)

    xml = ET.parse(export)
    xml.find("PROCESSOR").attrib.update(NAME="x86", LANGUAGE_PROVIDER="x86:LE:16:Real Mode")
    xml.write(export)
    source, output, receipt = (tmp_path / name for name in ("hook.re.c", "patched", "recr.yaml"))
    source.write_text("int @fn_a(int value) { return fn_a(value) + 1; }\n")
    for path in (output, receipt):
        path.write_bytes(b"previous")
    original = binary.read_bytes()
    assert recr.main([str(manifest), str(export), str(source), "-o", str(output), "-r", str(receipt)]) == 1
    assert "unsupported Ghidra processor: 'x86:LE:16:Real Mode'" in capsys.readouterr().err
    assert output.read_bytes() == receipt.read_bytes() == b"previous"
    assert binary.read_bytes() == original


def test_wrong_elf_isa_keeps_existing_output_and_receipt(elf32, tmp_path: Path, capsys) -> None:
    binary, export, _ = elf32
    output, receipt = tmp_path / "optimized", tmp_path / "codezip.yaml"
    output.write_bytes(b"previous output")
    receipt.write_bytes(b"previous receipt")
    assert codezip.main([
        str(binary), str(export), "--isa", "x86_64", "-o", str(output), "-r", str(receipt),
    ]) == 1
    assert "expected an ELF and function export for x86" in capsys.readouterr().err
    assert output.read_bytes() == b"previous output"
    assert receipt.read_bytes() == b"previous receipt"


def test_i386_absolute_plt_and_pie_rejection(tmp_path: Path, capsys) -> None:
    from recompiler.x86 import plt_addresses

    library, source = tmp_path / "library.S", tmp_path / "startup.S"
    library.write_text(".globl answer\n.type answer,@function\nanswer: mov $42,%eax; ret\n")
    source.write_text(".globl _start\n.type _start,@function\n_start: call answer@PLT; mov %eax,%ebx; mov $1,%eax; int $0x80\n")
    so, executable, pie = (tmp_path / name for name in ("libanswer.so", "exec", "pie"))
    gcc = ("gcc", "-m32", "-nostdlib")
    subprocess.run([*gcc, "-shared", library, "-o", so], check=True)
    subprocess.run([*gcc, "-no-pie", source, so, "-o", executable], check=True)
    subprocess.run([*gcc, "-pie", source, so, "-o", pie], check=True)
    with executable.open("rb") as stream:
        elf = ELFFile(stream)
        (stub,) = plt_addresses(elf)["answer"]
        code = Binary(executable).read(stub, 6)
        assert code[:2] == b"\xff\x25"
        slot = int.from_bytes(code[2:], "little")
        (reloc,) = elf.get_section_by_name(".rel.plt").iter_relocations()
        assert reloc["r_offset"] == slot

    export = tmp_path / "functions.yaml"
    export.write_text("isa: x86\nfunctions: {}\n")
    output, receipt = tmp_path / "optimized", tmp_path / "codezip.yaml"
    for path in output, receipt:
        path.write_bytes(b"previous")
    assert codezip.main([str(pie), str(export), "-o", str(output), "-r", str(receipt)]) == 1
    assert "position-independent x86-32 ELF is unsupported" in capsys.readouterr().err
    assert output.read_bytes() == receipt.read_bytes() == b"previous"
