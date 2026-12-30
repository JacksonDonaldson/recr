"""Exercise Cortex-M3 ELF and raw firmware through the command-line entry points."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

from elftools.elf.elffile import ELFFile
import pytest
import yaml

from binary.binary import Binary
from binary.permissions import PermissionRange
import codezip
from ir import Address
from isa import create_isa
from parsers import ghidra_xml
from recr import Hook, _trampoline_at, _trampoline_window, main
from recompiler import compaction_cache
from recompiler.placement import Object, Space, place, validate_relocations
from recompiler.raw import read_raw_input
from recompiler.target import CORTEX_M3
from test.e2e.run_e2e import verify_retained_tail
from test.isa.test_cortex_m3 import Image, assemble
from test.optimizers.test_cortex_m3_outliner import BODY
from test.test_recr import _apply_patchstream


_BASE = 0x08001000
_FIRMWARE = r"""
.syntax unified
.thumb
.text
.global _start, transform, helper, vector_handler, address_target, spare

.macro start name
    .type \name,%function
    .thumb_func
\name:
.endm
.macro end name
    .size \name, . - \name
.endm

start _start
    movw r3,#:lower16:address_target
    movt r3,#:upper16:address_target
    movs r0,#3
    bl transform
    movs r7,#1
    svc #0
    bx lr
end _start

start transform
    ldr.n r1, literal
    adds r0,r0,r1
    lsls r0,r0,#1
    bx lr
end transform

start helper
    adds r0,#4
    bx lr
end helper

start vector_handler
    bx lr
end vector_handler

start address_target
    bx lr
end address_target

start spare
    .rept 96
    eors r1,r1
    .endr
    bx lr
end spare

.balign 4
literal:
.word 5
.global vector
vector:
.word vector_handler
"""


def build(directory: Path, source: str, cpu: str = "cortex-m3", *, state="thumb", abi="soft", base: int = _BASE) -> Path:
    assembly, elf = directory / "firmware.S", directory / "firmware.elf"
    assembly.write_text((".eabi_attribute 28, 1\n" if abi == "hard" else "") + source)
    subprocess.run([
        "arm-none-eabi-gcc", f"-mcpu={cpu}", f"-m{state}", f"-mfloat-abi={abi}", "-nostdlib", f"-Wl,-Ttext={base:#x}",
        assembly, "-o", elf,
    ], check=True, capture_output=True)
    return elf


@pytest.fixture
def firmware(tmp_path):
    return arm_firmware(tmp_path)


def arm_firmware(tmp_path, isa="cortex_m3", abi="soft", source=_FIRMWARE):
    cpu = "cortex-a9" if isa.startswith("armv7a") else isa.replace("_", "-")
    language = "v7" if isa.startswith("armv7a") else "Cortex"
    state = "arm" if isa == "armv7a" else "thumb"
    if state == "arm":
        source = source.replace(".thumb_func", "").replace(".thumb", ".arm").replace("ldr.n", "ldr")
    elf = build(tmp_path, source, cpu, state=state, abi=abi)
    xml, manifest, raw = (tmp_path / name for name in ("functions.xml", "firmware.yaml", "firmware.bin"))
    program = ET.Element("PROGRAM")
    ET.SubElement(program, "PROCESSOR", LANGUAGE_PROVIDER=f"ARM:LE:32:{language}:default", ENDIAN="little")
    functions = ET.SubElement(program, "FUNCTIONS")
    records = {}
    with elf.open("rb") as stream:
        image = ELFFile(stream)
        text = image.get_section_by_name(".text").data()
        symtab = image.get_section_by_name(".symtab")
        for name in ("_start", "transform", "helper", "vector_handler", "address_target", "spare"):
            symbol, = symtab.get_symbol_by_name(name)
            start, size = symbol["st_value"] & ~1, symbol["st_size"]
            node = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=f"{start:x}")
            ET.SubElement(node, "ADDRESS_RANGE", START=f"{start:x}", END=f"{start + size - 1:x}")
            records[name] = {"start_address": start, "length": size}
            if name in ("transform", "helper"):
                ET.SubElement(node, "TYPEINFO_CMT").text = f"int {name}(int value)"
                ET.SubElement(node, "RETURN_TYPE", DATATYPE="int")
                ET.SubElement(node, "REGISTER_VAR", NAME="value", DATATYPE="int", REGISTER="r0")
                records[name]["declaration"] = f"int {name}(int value);"
        vector, = symtab.get_symbol_by_name("vector")
        vector_address = vector["st_value"]
    ET.ElementTree(program).write(xml)
    raw.write_bytes(text)
    manifest.write_text(yaml.safe_dump({
        "binary": raw.name,
        "isa": isa,
        "arm": {"float_abi": abi},
        "regions": [{"start_address": _BASE, "file_offset": 0, "length": len(text)}],
        "entry_points": [_BASE | (state == "thumb")],
        "functions": records,
    }))
    return elf, xml, raw, manifest, records, vector_address


def _run(executable: Path) -> int:
    # Linux user mode needs an A-profile CPU. The fixture uses only ARMv7-M
    # instructions and the Linux exit syscall to report the firmware result.
    emulator = shutil.which("qemu-arm-static") or "qemu-arm"
    return subprocess.run([emulator, "-cpu", "cortex-a15", executable], timeout=10).returncode


def _wrap(elf: Path, raw: Path, output: Path) -> Path:
    image = bytearray(elf.read_bytes())
    with elf.open("rb") as stream:
        offset = ELFFile(stream).get_section_by_name(".text")["sh_offset"]
    text = raw.read_bytes()
    image[offset:offset + len(text)] = text
    output.write_bytes(image)
    output.chmod(0o755)
    return output


@pytest.mark.parametrize("marked", (False, True))
def test_forced_hook_recovers_a_thumb_tag_in_the_first_halfword(firmware, tmp_path, capsys, marked):
    elf, xml, _, _, records, _ = firmware
    root = ET.parse(xml)
    functions = root.find("FUNCTIONS")
    function = functions.find("FUNCTION[@NAME='transform']")
    original = function.find("ADDRESS_RANGE")
    start = records["transform"]["start_address"]
    original.set("START", f"{start + 2:x}")
    ET.SubElement(function, "ADDRESS_RANGE", START=f"{start:x}", END=f"{start:x}")
    if marked:
        alias = ET.SubElement(functions, "FUNCTION", NAME="thumb_alias", ENTRY_POINT=f"{start + 1:x}")
        ET.SubElement(alias, "ADDRESS_RANGE", START=f"{start + 1:x}", END=f"{start + 1:x}")
        ET.SubElement(ET.SubElement(root.getroot(), "SYMBOL_TABLE"), "SYMBOL",
                      NAME="thumb_alias", ADDRESS=f"{start + 1:x}", SOURCE_TYPE="IMPORTED")
    root.write(xml)
    source, output = (tmp_path / name for name in ("hook.re.c", "patched"))
    source.write_text("int @@transform(int value) { return transform(value) + 1; }")
    if marked:
        assert main([str(elf), str(xml), str(source), "-o", str(output)]) == 0
        assert _run(elf) == 16
        assert _run(output) == 17
        before = output.read_bytes()
        ET.SubElement(ET.SubElement(root.getroot(), "MEMORY_MAP"), "MEMORY_SECTION",
                      START_ADDR=f"bank::ram:{start + 1:x}", LENGTH="1")
        root.write(xml)
        assert main([str(elf), str(xml), str(source), "-o", str(output)]) == 1
        assert "Ghidra overlay" in capsys.readouterr().err
        assert output.read_bytes() == before
    else:
        assert main([str(elf), str(xml), str(source), "-o", str(output)]) == 1
        assert "within its entry range" in capsys.readouterr().err
        assert not output.exists()


@pytest.mark.parametrize("mode", ["elf", "raw", "codezipless"])
def test_hook_calls_original_and_thumb_function_pointer(firmware, tmp_path, mode):
    elf, xml, raw, manifest, records, _ = firmware
    raw_input = mode != "elf"
    source, output, patch = (tmp_path / name for name in ("hook.re.c", "patched", "patch"))
    source.write_text("int @transform(int value) { int (*volatile fn)(int) = helper; return fn(transform(value)) + 1; }")
    inputs = [manifest] if raw_input else [elf, xml]
    options = []
    if mode == "codezipless":
        document = yaml.safe_load(manifest.read_text())
        spare = records["spare"]
        document["freed"] = [{"address": spare["start_address"], "length": spare["length"], "permissions": "rx"}]
        manifest.write_text(yaml.safe_dump(document))
        options.append("--codezipless")
    assert _run(elf) == 16
    assert main([*map(str, inputs), str(source), "-o", str(output), "-p", str(patch), *options]) == 0
    assert output.stat().st_size == (raw if raw_input else elf).stat().st_size
    image = read_raw_input(manifest).binary if raw_input else Binary(elf)
    assert output.read_bytes() == _apply_patchstream(image, patch.read_bytes(), "I")
    if raw_input:
        executable = _wrap(elf, output, tmp_path / "patched.elf")
    else:
        executable = output
    assert _run(executable) == 21


def test_codezip_preserves_entry_and_vector_targets(firmware, tmp_path):
    elf, xml, raw, _, records, _ = firmware
    output, receipt = tmp_path / "compacted", tmp_path / "receipt.yaml"
    assert codezip.main([str(elf), str(xml), "-o", str(output), "--receipt", str(receipt)]) == 0
    assert _run(output) == 16
    freed = {record["address"] for record in yaml.safe_load(receipt.read_text())["freed"]}
    assert freed == {records[name]["start_address"] for name in ("spare", "helper")}
    original, compacted = Binary(elf), Binary(output)
    target = records["address_target"]["start_address"]
    entry = records["_start"]["start_address"]
    isa = create_isa("cortex_m3")
    assert not list(isa.iter_pointer_references(original, _BASE, _BASE + raw.stat().st_size, {target}))
    assert (entry, target) in set(isa.iter_address_references(original, entry, entry + 8, {target}))
    assert compacted.read(target, 2) == original.read(target, 2)


@pytest.mark.parametrize("move", ["movs r0,#129", "movs.w r0,#0x00810081"])
def test_codezip_preserves_thumb_movs_movt_target(tmp_path, move):
    import unicorn
    from unicorn import arm_const as arm

    base = 0x08000000
    elf = build(tmp_path, f"""
        .syntax unified
        .thumb
        .text
        .global _start
        .thumb_func
    _start:
        {move}
        movt r0,#2048
        bx r0
        .org 0x80
        movs r0,#42
        bx lr
        movs r0,#43
        bx lr
    """, base=base)
    # The caller is absent from the export. Neither a branch nor a literal points at live.
    export, output, receipt = (tmp_path / name for name in ("functions.yaml", "compacted", "receipt.yaml"))
    export.write_text(yaml.safe_dump({"isa": "cortex_m3", "functions": {
        "live": dict(start_address=base + 0x80, length=4, file_offset=-1),
        "spare": dict(start_address=base + 0x84, length=4, file_offset=-1),
    }}))
    assert codezip.main([str(elf), str(export), "-o", str(output), "-r", str(receipt)]) == 0
    for path in (elf, output):
        cpu = unicorn.Uc(unicorn.UC_ARCH_ARM, unicorn.UC_MODE_THUMB | unicorn.UC_MODE_MCLASS)
        cpu.ctl_set_cpu_model(arm.UC_CPU_ARM_CORTEX_M3)
        cpu.mem_map(base, 4096)
        cpu.mem_write(base, Binary(path).read(base, 0x88))
        stop = base + 0x100
        cpu.reg_write(arm.UC_ARM_REG_LR, stop | 1)
        cpu.emu_start(base | 1, stop, count=10)
        assert cpu.reg_read(arm.UC_ARM_REG_PC) == stop
        assert cpu.reg_read(arm.UC_ARM_REG_R0) == 42
    assert Binary(output).read(base, 0x88) == Binary(elf).read(base, 0x84) + b"\xff" * 4
    freed, = yaml.safe_load(receipt.read_text())["freed"]
    assert (freed["address"], freed["length"]) == (base + 0x84, 4)


@pytest.mark.parametrize("entry", [None, "symbol", "reference", "elf"])
def test_codezip_thumb_movt_alternate_entries(tmp_path, entry):
    # Only the low half of the spare's address is used in other. The
    # unconnected indirect jump there must not invalidate the pair in load.
    source = r"""
.syntax unified
.thumb
.text
.global _start
.thumb_func
_start:
    bl load
    movs r0,#7
    movs r7,#1
    svc #0
    bx lr
.size _start, . - _start
.thumb_func
load:
    movw r3,#0x1234
    movt r3,#0x0800
    bx lr
.size load, . - load
.thumb_func
other:
    movw r0,#:lower16:spare
    movt r0,#0x2000
    bx r1
.size other, . - other
.thumb_func
spare:
    bx lr
.size spare, . - spare
.word other
"""
    if entry == "elf":
        source = source.replace("    movt r3", ".global alternate\nalternate:\n    movt r3")
    elf = build(tmp_path, source)
    program = ET.Element("PROGRAM")
    ET.SubElement(program, "PROCESSOR", LANGUAGE_PROVIDER="ARM:LE:32:Cortex:default")
    functions = ET.SubElement(program, "FUNCTIONS")
    with elf.open("rb") as stream:
        table = ELFFile(stream).get_section_by_name(".symtab")
        for name in ("_start", "load", "other", "spare"):
            symbol, = table.get_symbol_by_name(name)
            start = symbol["st_value"] & ~1
            node = ET.SubElement(functions, "FUNCTION", NAME=name, ENTRY_POINT=f"{start:x}")
            ET.SubElement(node, "ADDRESS_RANGE", START=f"{start:x}", END=f"{start + symbol['st_size'] - 1:x}")
    original = Binary(elf)
    high = (original.symbol_address("load") & ~1) + 4
    spare = original.symbol_address("spare") & ~1
    if entry == "symbol":
        ET.SubElement(ET.SubElement(program, "SYMBOL_TABLE"), "SYMBOL", NAME="alternate", ADDRESS=f"{high | 1:x}")
    if entry == "reference":
        ET.SubElement(ET.SubElement(program, "MARKUP"), "MEMORY_REFERENCE",
                      ADDRESS=f"{_BASE:x}", TO_ADDRESS=f"ram:{high:x}")
    export, output, receipt = (tmp_path / name for name in ("input.xml", "compacted", "receipt.yaml"))
    ET.ElementTree(program).write(export)
    parsed = ghidra_xml.parse(str(export))
    assert parsed.isa == "cortex_m3"
    assert (high in parsed.thumb_entry_points) == (entry in ("symbol", "reference"))
    assert codezip.main([str(elf), str(export), "-o", str(output), "-r", str(receipt)]) == 0
    assert _run(elf) == _run(output) == 7
    freed = {item["address"] for item in yaml.safe_load(receipt.read_text())["freed"]}
    assert (spare in freed) == (entry is None)
    assert Binary(output).read(spare, 2) == (b"\xff\xff" if entry is None else original.read(spare, 2))


def test_thumb_raw_movt_entry_invalidates_cached_placement(firmware, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(compaction_cache, "_directory", lambda uid: tmp_path / "cache")
    _, _, raw, manifest, _, _ = firmware
    document = yaml.safe_load(manifest.read_text())
    code = raw.read_bytes()
    load, spare = _BASE + len(code), 0x217b6e10
    pair = assemble(tmp_path, "movw r3,#0x6d00; movt r3,#0x217b; bx lr")
    code += pair + assemble(tmp_path, "movw r0,#0x6e10; movt r0,#0x0807; bx lr")
    storage = assemble(tmp_path, "nop; nop; nop; bx lr")
    raw.write_bytes(code + storage)
    document["regions"][0]["length"] = len(code)
    document["regions"].append(dict(start_address=spare, length=len(storage), file_offset=len(code), permissions="rwx"))
    document["functions"]["load"] = dict(start_address=load, length=len(pair))
    document["functions"]["storage"] = dict(start_address=spare, length=len(storage))
    document["entry_points"].append(load | 1)
    manifest.write_text(yaml.safe_dump(document))
    source, output, receipt = (tmp_path / name for name in ("hook.re.c", "patched", "receipt.yaml"))
    source.write_text("static volatile int count = 1; int @transform(int value) { return value + count; }")
    args = [str(manifest), str(source), "-o", str(output), "-r", str(receipt)]
    assert main(args) == 0
    before = output.read_bytes(), receipt.read_bytes()
    assert before[0][len(code):len(code) + 4] == (1).to_bytes(4, "little")

    # Both runs protect the same function. The second entry bypasses MOVW.
    document["entry_points"].append((load + 4) | 1)
    manifest.write_text(yaml.safe_dump(document))
    assert load + 4 in read_raw_input(manifest).parsed.thumb_entry_points
    assert main(args) == 1
    assert "insufficient cleared space for .data" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == before


@pytest.mark.parametrize("guard", ["interior_reference", "unwind_recipe"])
def test_codezip_guards_thumb_outline_sites(tmp_path, guard, capsys):
    unwind = guard == "unwind_recipe"
    source = r"""
.syntax unified
.thumb
.text
.macro start name
    .type \name,%function
    .thumb_func
\name:
.endm
.macro end name
    .size \name, .-\name
.endm
.global _start
start _start
    movs r0,#5
    bl site_a
    bl site_b
    bl site_c
    movs r7,#1
    svc #0
    bx lr
end _start
"""
    if unwind:
        source += ".global __aeabi_unwind_cpp_pr0\n.thumb_set __aeabi_unwind_cpp_pr0,_start\n"
    sites = ("site_a", "site_b", "site_c")
    for name in sites:
        source += f"start {name}\n"
        if unwind:
            source += ".fnstart\n.save {r4,lr}\n"
        source += f"push {{r4,lr}}\n{BODY}\npop {{r4,pc}}\nend {name}\n"
        if unwind:
            source += ".fnend\n"
    source += "start spare\n.rept 32\nnop\n.endr\nbx lr\nend spare\n"
    if not unwind:
        source += ".balign 4\n.word site_a + 2\n"
    elf = build(tmp_path, source)
    export, output, receipt = (tmp_path / name for name in ("functions.yaml", "compacted", "receipt.yaml"))
    with elf.open("rb") as stream:
        image = ELFFile(stream)
        symbols = image.get_section_by_name(".symtab")
        records = {}
        for name in ("_start", *sites, "spare"):
            symbol, = symbols.get_symbol_by_name(name)
            records[name] = {"start_address": symbol["st_value"] & ~1, "length": symbol["st_size"], "file_offset": -1}
        assert codezip._has_arm_unwind(image) is unwind
    export.write_text(yaml.safe_dump({"isa": "cortex_m3", "functions": records}))
    if unwind:
        assert codezip.main([str(elf), str(export), "--report-outline-matches"]) == 1
        assert capsys.readouterr().out.strip() == "outlining skipped: ARM ELF has EHABI unwind data"
    assert codezip.main([str(elf), str(export), "-o", str(output), "-r", str(receipt)]) == 0
    assert output.stat().st_size == elf.stat().st_size
    assert _run(output) == _run(elf)
    original, compacted = Binary(elf), Binary(output)
    isa = create_isa("cortex_m3")
    for name in sites:
        start, length = records[name]["start_address"], records[name]["length"]
        if unwind or name == "site_a":
            assert compacted.read(start, length) == original.read(start, length)
    if not unwind:
        verify_retained_tail(isa, original, compacted, [records[n]["start_address"] + 2 for n in sites[1:]], length - 2)
    ranges = yaml.safe_load(receipt.read_text())
    spare = records["spare"]["start_address"]
    assert any(spare <= row["address"] < spare + records["spare"]["length"] for row in ranges["freed"])
    assert bool(ranges.get("modified")) is not unwind


def test_thumb_pointer_scan_can_be_overridden_for_a_hook(firmware, tmp_path, capsys):
    elf, _, raw, manifest, records, vector = firmware
    data = bytearray(raw.read_bytes())
    target = records["transform"]["start_address"] + 2
    data[vector - _BASE:vector - _BASE + 4] = (target | 1).to_bytes(4, "little")
    raw.write_bytes(data)
    source, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    hook = "int @transform(int value) { return transform(value) + 1; }"
    source.write_text(hook)
    output.write_bytes(b"existing output")
    receipt.write_bytes(b"existing receipt")
    args = [str(manifest), str(source), "-o", str(output), "-r", str(receipt)]
    assert main(args) == 1
    diagnostic = capsys.readouterr().err
    assert f"into its entry window at {target:#x}" in diagnostic
    assert "@@transform" in diagnostic and "risky" in diagnostic
    assert output.read_bytes() == b"existing output"
    assert receipt.read_bytes() == b"existing receipt"

    # The fixture never reads the vector, so this pointer-shaped word can be ignored.
    source.write_text(hook.replace("@transform", "@@transform"))
    assert main(args) == 0
    assert _run(_wrap(elf, output, tmp_path / "hooked")) == 17


def test_thumb_it_in_hook_window_is_rejected(firmware, tmp_path, capsys):
    _, _, raw, manifest, records, _ = firmware
    data = bytearray(raw.read_bytes())
    offset = records["transform"]["start_address"] - _BASE
    data[offset:offset + 2] = bytes.fromhex("18bf")  # IT NE
    raw.write_bytes(data)
    source = tmp_path / "hook.re.c"
    source.write_text("int @transform(int value) { return value + 1; }")
    assert main([str(manifest), str(source)]) == 1
    assert "cannot move Thumb control flow or an IT block" in capsys.readouterr().err
    assert not raw.with_suffix(".bin.recr").exists()


def test_thumb_ldrd_hook_trampoline_bounds_match_the_encoder(tmp_path):
    isa = create_isa("cortex_m3")
    image = Image(assemble(tmp_path, "ldrd r8,r10,[pc,#0]"), _BASE)
    instruction = isa.disassemble(image, image.base)
    hook = Hook("transform", image.base, (instruction,), b"")
    window = _trampoline_window(hook, isa, CORTEX_M3)
    assert window.bounds == (_BASE - 1020, _BASE + 1023)
    for address, offset in ((_BASE - 1020, 1020), (_BASE + 1022, -1020)):
        result = _trampoline_at(hook, address, isa, CORTEX_M3)
        assert result.data[:4] == assemble(tmp_path, f"ldrd r8,r10,[pc,#{offset}]")
    with pytest.raises(ValueError, match="Thumb PC-relative data offset"):
        _trampoline_at(hook, _BASE + 1024, isa, CORTEX_M3)


def test_thumb_conditional_branch_trampoline_bounds_match_the_encoder(tmp_path):
    isa = create_isa("cortex_m3")
    image = Image(assemble(tmp_path, "nop\nbne.n .+16"), _BASE)
    instructions = tuple(isa.disassemble(image, _BASE + offset) for offset in (0, 2))
    hook = Hook("transform", _BASE, instructions, b"")
    # DDI 0403E.e B T1 adds a signed imm8:0 to the branch PC + 4.
    destination = Address.absolute(_BASE + 2 + 16)
    assert instructions[-1].flows_to == [destination, Address.absolute(_BASE + 4)]
    lower, upper = _trampoline_window(hook, isa, CORTEX_M3).bounds
    assert (lower, upper) == (destination.value - 260, destination.value + 250)
    for address, displacement in ((lower, 258), (upper, -252)):
        result = _trampoline_at(hook, address, isa, CORTEX_M3)
        assert result.data[:4] == assemble(tmp_path, f"nop\nbne.n .{displacement:+d}")
        assert isa.decode_flows(Image(result.data, address), address + 2).flows_to == (
            destination, Address.absolute(address + 4),
        )
    for address in (lower - 2, upper + 2):
        with pytest.raises(ValueError, match="Thumb branch displacement"):
            _trampoline_at(hook, address, isa, CORTEX_M3)


def test_rejects_incompatible_arm_profile(tmp_path, capsys):
    elf = build(tmp_path, _FIRMWARE, "cortex-m4")
    source = tmp_path / "hook.re.c"
    source.write_text("")
    # A-profile metadata cannot describe an M-profile image.
    xml = tmp_path / "functions.xml"
    xml.write_text('<PROGRAM><PROCESSOR LANGUAGE_PROVIDER="ARM:LE:32:v7:default"/></PROGRAM>')
    assert main([str(elf), str(xml), str(source)]) == 1
    assert "ARM ELF uses 'cortex_m4'" in capsys.readouterr().err


def test_arm_static_relocations_match_gnu_linker(tmp_path):
    source = tmp_path / "fixups.s"
    source.write_text("""
.syntax unified
.thumb
.section .text,"ax"
.global fixture
.thumb_func
fixture:
    bl remote
    b.w remote
    bne.w remote
    movw r0,#:lower16:remote+4
    movt r0,#:upper16:remote+4
    .word remote
    .word remote - .
""")
    remote = tmp_path / "remote.s"
    remote.write_text("""
.syntax unified
.thumb
.section .remote,"ax"
.global remote
.thumb_func
remote:
    bx lr
""")
    obj, target_obj = tmp_path / "fixups.o", tmp_path / "remote.o"
    for asm, output in ((source, obj), (remote, target_obj)):
        subprocess.run(["arm-none-eabi-as", "-mcpu=cortex-m3", "-o", output, asm], check=True)
    linked = tmp_path / "oracle.elf"
    destination = _BASE - 0x1000
    subprocess.run([
        "arm-none-eabi-ld", "-e", "fixture", "-Ttext", hex(_BASE), f"--section-start=.remote={destination:#x}",
        "-o", linked, obj, target_obj,
    ], check=True, capture_output=True)
    with linked.open("rb") as stream:
        expected = ELFFile(stream).get_section_by_name(".text").data()
    object_ = Object.read(obj, CORTEX_M3)
    imports = {"remote": destination}
    assert validate_relocations(object_, imports, CORTEX_M3) == []
    space = Space([PermissionRange(_BASE, _BASE + len(expected), 5)])
    fragments = place(
        object_, space, imports, create_isa("cortex_m3"), CORTEX_M3, thumb_imports=frozenset(imports),
    )
    assert len(fragments) == 1
    assert fragments[0].address == _BASE
    assert fragments[0].data == expected
