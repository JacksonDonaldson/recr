"""Exercise C hooks against ARM literal accesses to changing instruction bytes."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import pytest
import yaml

from recr import main
from test.isa.test_arm_profiles import _assemble
from test.test_recr_arm import _mixed_firmware, _states
from test.test_recr_cortex_m3 import _FIRMWARE, _run, arm_firmware


def _omit_caller(xml: Path) -> None:
    tree = ET.parse(xml)
    functions = tree.find("FUNCTIONS")
    functions.remove(functions.find("FUNCTION[@NAME='_start']"))
    tree.write(xml)


@pytest.mark.parametrize("caller,callee", [
    ("armv7a", "armv7a"), ("cortex_m3", "cortex_m3"),
    ("armv7a", "armv7a_thumb"), ("armv7a_thumb", "armv7a"),
])
@pytest.mark.parametrize("omitted", [False, True])
@pytest.mark.parametrize("marker", ["@", "@@"])
def test_arm_entry_literal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], caller: str, callee: str, omitted: bool, marker: str,
) -> None:
    """DDI 0406C.c A8.8.73 and DDI 0403E.e A7.7.51 LDRD read two adjacent words."""
    source = _FIRMWARE.replace("ldr.n r1, literal", "movw r1,#5")
    source = source.replace("start transform", ".balign 8\n.word 2,5\n.Lentry:\nstart transform")
    isa = caller
    if caller != callee:
        isa = "armv7a_thumb"
        arm = "_start" if caller == "armv7a" else "transform"
        source = source.replace(f"start {arm}", f".arm\n.type {arm},%function\n{arm}:")
        source = source.replace(f"end {arm}", f"end {arm}\n.thumb")
    hook, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    hook.write_text(f"int {marker}transform(int value) {{ return transform(value) + 1; }}")
    for distance in (8, 4):
        program = source.replace("movs r0,#3", f"ldrd r2,r3,.Lentry-{distance}\n    mov r0,r3")
        elf, xml, _, _, records, _ = arm_firmware(tmp_path, isa, source=program)
        if omitted:
            _omit_caller(xml)
            if isa == "cortex_m3":
                subprocess.run(["arm-none-eabi-strip", "--strip-all", elf], check=True)
        status = main([str(elf), str(xml), str(hook), "-o", str(output), "-r", str(receipt)])
        if distance == 8:
            assert status == 0
            assert _run(elf) == 20 and _run(output) == 21
            previous = output.read_bytes(), receipt.read_bytes()
        else:
            # MOVW's first byte is 05 in A32 and 40 in T32. The original
            # returns the low byte of (r3 + 5) << 1 through the exit call.
            assert _run(elf) == (20 if callee == "armv7a" else 138)
            assert status == 1
            error = capsys.readouterr().err
            assert "literal" in error and "entry window" in error
            assert hex(records["_start"]["start_address"] + 8) in error
            assert hex(records["transform"]["start_address"]) in error
            assert (output.read_bytes(), receipt.read_bytes()) == previous
            assert main(["--inspect", "--json", str(elf), str(xml), "transform"]) == 0
            row, = json.loads(capsys.readouterr().out)["entries"]
            assert row["hook"] is None and "literal" in row["forced_error"]["diagnostic"]


@pytest.mark.parametrize("isa,op,offset,mixed", [
    ("armv7a", "ldrb", 3, False), ("armv7a", "ldrsh", 2, False),
    ("armv7a_thumb", "ldrb", 3, False), ("cortex_m3", "ldrh", 2, False),
    ("cortex_m3", "ldrb", 5, False), ("armv7a", "ldrb", 0, True),
    ("armv7a_thumb", "ldrsb", 1, True),
    ("armv7a", "str", 0, False), ("armv7a", "strb", 3, False),
    ("armv7a", "strh", 2, False), ("armv7a", "str", 0, True),
    ("armv7a", "ldc", 0, False), ("armv7a", "stc", 0, False), ("armv7a_thumb", "ldc", 0, False),
])
def test_arm_entry_literal_source(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], isa: str, op: str, offset: int, mixed: bool,
) -> None:
    """An unlisted executable range can observe either end of a four- or six-byte window."""
    if mixed:
        _, _, raw, manifest, records, _ = _mixed_firmware(tmp_path, thumb_hook=isa == "armv7a")
        _states(records, thumb_hook=isa == "armv7a")
    else:
        first = "movs r1,#5\n    movw r1,#5" if offset == 5 else "movw r1,#5"
        program = _FIRMWARE.replace("ldr.n r1, literal", first)
        _, _, raw, manifest, records, _ = arm_firmware(tmp_path, isa, source=program)
    document = yaml.safe_load(manifest.read_text())
    document["functions"] = records
    entry = records["transform"]["start_address"]
    spare = records["spare"]
    document["freed"] = [dict(address=spare["start_address"], length=spare["length"], permissions="rx")]
    pc = document["regions"][0]["start_address"] - 64
    base = pc + (8 if isa == "armv7a" else 4)
    register = "p14,c5" if op in ("ldc", "stc") else "r1"
    code = _assemble(tmp_path, isa, f"{op} {register},[pc,#{entry + offset - base}]")
    region = dict(start_address=pc, file_offset=raw.stat().st_size, length=len(code))
    raw.write_bytes(raw.read_bytes() + code)
    hook, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    hook.write_text("int @@transform(int value) { return transform(value) + 1; }")
    args = [str(manifest), str(hook), "--codezipless", "-o", str(output), "-r", str(receipt)]
    for permissions in (None, "r", "split", "rx"):
        if permissions == "split":
            assert len(code) == 4
            document["regions"] = [
                document["regions"][0],
                dict(region, length=2, permissions="rx"),
                dict(region, length=2, permissions="r", start_address=pc + 2, file_offset=region["file_offset"] + 2),
            ]
        elif permissions:
            document["regions"] = [document["regions"][0], dict(region, permissions=permissions)]
        manifest.write_text(yaml.safe_dump(document))
        if permissions != "rx":
            assert main(args) == 0
            previous = output.read_bytes(), receipt.read_bytes()
        else:
            assert main(args) == 1
            error = capsys.readouterr().err
            kind = "literal store" if op.startswith("st") else "literal load"
            assert kind in error and hex(pc) in error and hex(entry + (offset & ~1)) in error
            assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("op", ["strd r2,r3", ".fpu vfpv3\n    vstr d1"])
def test_arm_store_entry_overlap(tmp_path: Path, capsys: pytest.CaptureFixture[str], op: str) -> None:
    """Only the second word of the store reaches the entry in the rejected case."""
    hook, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    hook.write_text("int @transform(int value) { return transform(value) + 1; }")
    for displacement in (-16, -12):
        source = _FIRMWARE.replace("ldr.n r1, literal", f"{op},[pc,#{displacement}]")
        elf, xml, *_ = arm_firmware(tmp_path, "armv7a", source=source)
        status = main([str(elf), str(xml), str(hook), "-o", str(output), "-r", str(receipt)])
        if displacement == -16:
            assert status == 0
            previous = output.read_bytes(), receipt.read_bytes()
        else:
            assert status == 1
            assert "writes a literal overlapping its entry window" in capsys.readouterr().err
            assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("marker", ["@", "@@"])
def test_arm_unlisted_replacement_store(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], marker: str,
) -> None:
    """An unlisted STRB must not be allowed to overwrite reclaimed code."""
    source = _FIRMWARE.replace("end transform", "end transform\n.Lend:\n.word 33")
    hook, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    hook.write_text(f"int {marker}transform(int value) {{ return 15; }}")
    for suffix in ("", "-1"):
        program = source.replace("movs r0,#3", f"strb r0,.Lend{suffix}")
        elf, xml, *_ = arm_firmware(tmp_path, "armv7a", source=program)
        _omit_caller(xml)
        status = main([str(elf), str(xml), str(hook), "-o", str(output), "-r", str(receipt)])
        if not suffix:
            assert status == 0
            previous = output.read_bytes(), receipt.read_bytes()
        else:
            assert status == 1
            error = capsys.readouterr().err
            assert "reference into replacement body" in error and "literal store" in error
            assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("word,kind", [
    (0xEC9F0A20, "literal load"), (0xEC8F0B20, "literal store"),
    (0xEC9F0B21, "literal load"), (0xEC8F0B21, "literal store"),
])
def test_arm_fp_multiple_window(tmp_path: Path, capsys: pytest.CaptureFixture[str], word: int, kind: str) -> None:
    """An unlisted PC-based list either stops before the entry or spans the first word."""
    program = _FIRMWARE.replace("ldr.n r1, literal", "movw r1,#5")
    _, _, raw, manifest, records, _ = arm_firmware(tmp_path, "armv7a", source=program)
    document = yaml.safe_load(manifest.read_text())
    entry = records["transform"]["start_address"]
    spare = records["spare"]
    document["freed"] = [dict(address=spare["start_address"], length=spare["length"], permissions="rx")]
    offset = raw.stat().st_size
    raw.write_bytes(raw.read_bytes() + word.to_bytes(4, "little"))
    hook, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    hook.write_text("int @@transform(int value) { return transform(value) + 1; }")
    args = [str(manifest), str(hook), "--codezipless", "-o", str(output), "-r", str(receipt)]
    for overlap in (0, 4):
        pc = entry - 8 - 128 + overlap
        region = dict(start_address=pc, file_offset=offset, length=4, permissions="rx")
        document["regions"] = [document["regions"][0], region]
        manifest.write_text(yaml.safe_dump(document))
        if not overlap:
            assert main(args) == 0
            previous = output.read_bytes(), receipt.read_bytes()
        else:
            assert main(args) == 1
            error = capsys.readouterr().err
            assert kind in error and hex(pc) in error and hex(entry) in error
            assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("profile", ["armv7a_thumb", "cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33"])
def test_thumb_writeback_hook_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str], profile: str) -> None:
    """LDR.W with a distinct destination is valid. Writeback to Rt is unpredictable."""
    hook, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    hook.write_text("int @transform(int value) { return transform(value) + 1; }")
    for target in (1, 3):
        program = _FIRMWARE.replace("ldr.n r1, literal", f".inst.w 0xf853{target}f04")
        _, _, _, manifest, *_ = arm_firmware(tmp_path, profile, source=program)
        status = main([str(manifest), str(hook), "-o", str(output), "-r", str(receipt)])
        if target == 1:
            assert status == 0
            previous = output.read_bytes(), receipt.read_bytes()
        else:
            assert status == 1
            assert "failed to decode instruction" in capsys.readouterr().err
            assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("isa", ["armv7a", "armv7a_thumb", "cortex_m3"])
@pytest.mark.parametrize("omitted", [False, True])
@pytest.mark.parametrize("marker", ["@", "@@"])
def test_arm_replacement_literal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], isa: str, omitted: bool, marker: str,
) -> None:
    """LDRB reads the final byte of BX LR or the first byte beyond it."""
    hook, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    hook.write_text(f"int {marker}transform(int value) {{ return 15; }}")
    source = _FIRMWARE.replace("end transform", "end transform\n.Lend:\n.word 33")
    for suffix in ("", "-1"):
        program = source.replace("movs r0,#3\n    bl transform", f"ldrb r0,.Lend{suffix}")
        elf, xml, _, _, records, _ = arm_firmware(tmp_path, isa, source=program)
        if omitted:
            _omit_caller(xml)
        status = main([str(elf), str(xml), str(hook), "-o", str(output), "-r", str(receipt)])
        if not suffix:
            assert status == 0
            assert _run(elf) == _run(output) == 33
            previous = output.read_bytes(), receipt.read_bytes()
        else:
            assert _run(elf) == (0xE1 if isa == "armv7a" else 0x47)
            assert status == 1
            error = capsys.readouterr().err
            assert "reference into replacement body" in error
            assert hex(records["_start"]["start_address"] + 8) in error
            function = records["transform"]
            assert hex(function["start_address"] + function["length"] - 2) in error
            assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("isa,operand", [
    ("armv7a", "adr r1,.Lentry+2"), ("armv7a", ".word .Lentry+2"),
    ("armv7a_thumb", "adr r1,.Lentry"), ("armv7a_thumb", "pld .Lentry"),
    ("armv7a_thumb", ".arm\n.inst 0xe1a04800\n.thumb"),
    *((isa, f".word 0xe1a0480{n}") for isa in ("armv7a_thumb", "cortex_m3") for n in (0, 1)),
])
def test_arm_nonliteral_reference(tmp_path: Path, isa: str, operand: str) -> None:
    """0x4800 and 0x4801 would be T16 literal loads in Thumb code."""
    source = _FIRMWARE.replace("start transform", f".balign 4\n{operand}\n.Lentry:\nstart transform")
    elf, xml, *_ = arm_firmware(tmp_path, isa, source=source)
    hook, output = (tmp_path / name for name in ("hook.re.c", "output"))
    hook.write_text("int @transform(int value) { return value + 22; }")
    assert main([str(elf), str(xml), str(hook), "-o", str(output)]) == 0
    assert _run(elf) == 16 and _run(output) == 25
