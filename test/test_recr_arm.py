"""Exercise ARM hooks and their ABIs through recr, GNU binutils and QEMU."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

from elftools.elf.elffile import ELFFile
import pytest
import yaml

from binary.binary import Binary
from binary.elf import ELF
from binary.permissions import PermissionRange
import codezip
from isa import create_isa
from recr import Hook, _trampoline, _trampoline_at, _trampoline_space_error, _trampoline_window, main
from recompiler.arm import CALL, JUMP24, validate_relocation
from recompiler.docs import documentation
from recompiler.growth import Growth
from recompiler.placement import Object, Relocation, Section, Space, Symbol, place, validate_relocations
from recompiler.raw import read_raw_input
from recompiler.target import arm_target, executable_target
from test.e2e.run_e2e import verify_retained_tail
from test.isa.test_arm_profiles import _assemble
from test.isa.test_cortex_m3 import Image
from test.test_recr import _apply_patchstream
from test.test_recr_cortex_m3 import _FIRMWARE, _run, _wrap, arm_firmware, build


PROFILES = ("cortex_m4", "cortex_m7", "cortex_m33", "armv7a", "armv7a_thumb")


@pytest.mark.parametrize("direct", [False, True], ids=["c", "assembly"])
@pytest.mark.parametrize(("isa", "operation", "allowed"), [
    *((state, operation, allowed) for state in ("cortex_m3", "armv7a", "armv7a_thumb")
      for operation, allowed in (("dmb sy", False), ("mrs r1,apsr", state == "cortex_m3"), ("movw r1,#5", True))),
    *((state, operation, False) for state in ("armv7a", "armv7a_thumb")
      for operation in ("mrc p15,0,r1,c13,c0,3", "mcr p15,0,r1,c13,c0,2", "srsdb sp!,#19",
                        "mrc p14,0,r1,c0,c0,0", "stc p14,c5,[r1]")),
    ("cortex_m3", "msr primask,r1", False),
    ("cortex_m3", "mrs r1,primask", False),
    ("cortex_m33", "tt r1,r0", False),
    ("cortex_m33", "ttt r1,r0", False),
    ("cortex_m33", "sg", True),
])
def test_arm_trampoline_system_state(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], direct: bool, isa: str, operation: str, allowed: bool,
) -> None:
    """A hook may change the system context even for a position-independent instruction."""
    source = _FIRMWARE.replace("ldr.n r1, literal", operation)
    elf, _, _, manifest, records, _ = arm_firmware(tmp_path, isa, source=source)
    site = records["transform"]["start_address"]
    output, receipt = tmp_path / "patched", tmp_path / "receipt.yaml"
    output.write_bytes(b"old image")
    receipt.write_bytes(b"old receipt")
    if direct:
        hook = tmp_path / "hook.re.s"
        mode = ".arm" if isa == "armv7a" else ".thumb\n.thumb_func"
        branch = "b" if isa == "armv7a" else "b.w"
        hook.write_text(f'''@{{transform}} -> adjust expect "{Binary(elf).read(site, 4).hex(" ")}"
            .syntax unified
            .section .text.adjust,"ax",%progbits
            .balign 4
            .global adjust
            .type adjust,%function
            {mode}
        adjust:
            {branch} __recr_resume_adjust
            .size adjust, .-adjust
        ''')
    else:
        hook = tmp_path / "hook.re.c"
        hook.write_text("int @transform(int x) { return transform(x) + 1; }")
    result = main([str(manifest), str(hook), "-o", str(output), "-r", str(receipt)])
    if allowed:
        assert result == 0
        assert output.read_bytes() != b"old image" and receipt.read_bytes() != b"old receipt"
    else:
        assert result == 1
        assert "cannot move ARM system" in capsys.readouterr().err
        assert output.read_bytes() == b"old image" and receipt.read_bytes() == b"old receipt"


@pytest.mark.parametrize("state", ("armv7a", "armv7a_thumb"))
def test_arm_neon_trampoline(tmp_path: Path, state: str) -> None:
    """The entry writes Q0, whose S0 alias is read after resuming the function."""
    source = _FIRMWARE.replace("ldr.n r1, literal", ".fpu neon\n    veor q0,q0,q0\n    vmov r1,s0")
    elf, xml, *_ = arm_firmware(tmp_path, state, source=source)
    hook, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    hook.write_text("int @transform(int x) { return transform(x) + 1; }")
    assert _run(elf) == 6
    assert main([str(elf), str(xml), str(hook), "-o", str(output), "-r", str(receipt)]) == 0
    assert _run(output) == 7


@pytest.mark.parametrize(("name", "branch"), [
    ("armv7a", "bne"), ("armv7a_thumb", "bne.w"), ("cortex_m3", "b.w"),
])
@pytest.mark.parametrize(("start", "delta"), [(0xffffffe0, 64), (0x20, -64)])
def test_arm_wrapped_branch_trampoline(tmp_path: Path, name: str, branch: str, start: int, delta: int) -> None:
    """A wrapped direct target is reachable from a nearby trampoline on the source side."""
    target = arm_target(name)
    isa = create_isa(name)
    raw = _assemble(tmp_path, name, f"{branch} .{delta:+}")
    item = isa.disassemble(Image(raw, start), start)
    hook = Hook("transform", start, (item,), b"")
    window = _trampoline_window(hook, isa, target)
    lo, hi = window.bounds
    site = start - 16
    assert lo <= site <= hi
    trampoline = _trampoline_at(hook, site, isa, target)
    assert trampoline.data[:4] == _assemble(tmp_path, name, f"{branch} .{delta + 16:+}")


@pytest.mark.parametrize("start,offset,delta", [
    (0x400000, 0, 1040), (0x400000, 0, -1040),
    (0x400000, 4, 1044), (0x400000, -4, -1044),
    (0xfffe0240, 0x40000, -0x1000), (0x200, -1024, 16),
    (0x04000000, 0xff000000, 1040 - 0x01000000),
    (0x04000000, 0, 0xff0000),
])
def test_arm_adr_interior_trampoline(tmp_path: Path, start: int, offset: int, delta: int) -> None:
    """A5.2.4. 1040 is 65 rotated right 28. Neither adjacent word fits."""
    target = arm_target("armv7a")
    isa = create_isa(target.isa)
    at = start + delta

    def adr(displacement: int) -> bytes:
        if displacement == 0xff000000:
            # Force ADD. GAS otherwise substitutes SUB #0x01000000,
            # which would hide the wrap in the candidate calculation.
            return _assemble(tmp_path, target.isa, "add r0,pc,#255,8")
        return _assemble(tmp_path, target.isa, f"{'add' if displacement >= 0 else 'sub'} r0,pc,#{abs(displacement)}")

    item = isa.disassemble(Image(adr(offset), start), start)
    hook = Hook("transform", start, (item,), b"")
    space = Space([PermissionRange(at - 4, at + 12, 5)])
    assert _trampoline_space_error(hook, space, isa, target) is None
    fragment = _trampoline(hook, space, isa, target)
    assert fragment.address == at
    moved = (offset - delta + 2**31) % 2**32 - 2**31
    assert fragment.data == adr(moved) + _assemble(tmp_path, target.isa, f"b .{-delta:+d}")
    assert space.ranges == [PermissionRange(at - 4, at, 5), PermissionRange(at + 8, at + 12, 5)]
    for invalid in (at - 4, at + 4):
        only = Space([PermissionRange(invalid, invalid + 8, 5)])
        assert _trampoline_space_error(hook, only, isa, target) is not None
        with pytest.raises(ValueError, match="no encodable trampoline|insufficient cleared"):
            _trampoline(hook, only, isa, target)


@pytest.mark.parametrize("source,result", [
    ("movne r1,pc", 0x400008), ("lslne r1,pc,#1", 0x800010), ("addne r1,pc,pc", 0x800010),
    ("lsrne r1,pc,#1", 0x200004), ("asrne r1,pc,#1", 0x200004),
    ("eorne r1,pc,pc,lsl #1", 0xC00018), ("addne r1,pc,r2,lsr #32", 0x400008),
])
def test_arm_pc_alu_interior_trampoline(tmp_path: Path, source: str, result: int) -> None:
    target = arm_target("armv7a")
    isa = create_isa(target.isa)
    start, at = 0x400000, result - 8 + 1040
    raw = _assemble(tmp_path, isa.name, source)
    item = isa.disassemble(Image(raw, start), start)
    hook = Hook("transform", start, (item,), b"")
    assert [isa.can_encode(item, pc) for pc in (at - 4, at, at + 4)] == [False, True, False]
    space = Space([PermissionRange(at - 4, at + 12, 5)])
    assert _trampoline_space_error(hook, space, isa, target) is None
    fragment = _trampoline(hook, space, isa, target)
    assert fragment.address == at
    assert fragment.data[:4] == _assemble(tmp_path, isa.name, "subne r1,pc,#1040")
    for invalid in (at - 4, at + 4):
        only = Space([PermissionRange(invalid, invalid + 8, 5)])
        assert _trampoline_space_error(hook, only, isa, target) is not None
        with pytest.raises(ValueError):
            _trampoline(hook, only, isa, target)


@pytest.mark.parametrize("source,start,site", [
    ("lsr r1,pc,#4", 0x400000, 0x400004),
    ("asr r1,pc,#4", 0x80400000, 0x80400004),
    ("lsl r1,pc,#12", 0x40C000, 0x50C000),
    ("and r1,pc,pc,lsr #1", 0x600000, 0x600008),
])
def test_arm_pc_same_bytes_trampoline(tmp_path: Path, source: str, start: int, site: int) -> None:
    """The same shifted result can survive a placement with no encodable ADR."""
    target = arm_target("armv7a")
    isa = create_isa(target.isa)
    raw = _assemble(tmp_path, isa.name, source)
    item = isa.disassemble(Image(raw, start), start)
    assert isa.can_encode(item, site)
    assert isa.relocate_instruction(item, site).original_data == raw
    hook = Hook("transform", start, (item,), b"")
    space = Space([PermissionRange(site, site + 8, 5)])
    assert _trampoline_space_error(hook, space, isa, target) is None
    assert _trampoline(hook, space, isa, target).data[:4] == raw


@pytest.mark.parametrize("source,start,period", [
    ("lsl r1,pc,#12", 0x40C000, 0x100000),
    ("mvneq r1,pc,lsl #12", 0x40C000, 0x100000),
    ("lsls r1,pc,#12", 0x40C000, 0x200000),
    ("adds r1,r2,pc,lsl #12", 0x40C000, 0x100000),
    ("tst r2,pc,lsl #12", 0x40C000, 0x200000),
    ("ands r1,pc,r2,lsr #12", 0x40C000, 0x100000),
    ("lsls r1,pc,#30", 0x1004, 8),
])
def test_arm_pc_shift_periodic_trampoline(tmp_path: Path, source: str, start: int, period: int) -> None:
    """LSL #12 repeats after 1 MiB, or 2 MiB when its carry is observable."""
    target = arm_target("armv7a")
    isa = create_isa(target.isa)
    raw = _assemble(tmp_path, isa.name, source)
    item = isa.disassemble(Image(raw, start), start)
    hook = Hook("transform", start, (item,), b"")
    for sign in (-1, 1):
        at = start + sign * period
        assert [isa.can_encode(item, pc) for pc in (at - 4, at, at + 4)] == [False, True, False]
        space = Space([PermissionRange(at - 4, at + 12, 5)])
        assert _trampoline_space_error(hook, space, isa, target) is None
        fragment = _trampoline(hook, space, isa, target)
        assert fragment.address == at and fragment.data[:4] == raw
        for invalid in (at - 4, at + 4):
            only = Space([PermissionRange(invalid, invalid + 8, 5)])
            assert _trampoline_space_error(hook, only, isa, target) is not None
            with pytest.raises(ValueError):
                _trampoline(hook, only, isa, target)
    if source.startswith("lsls"):
        # A rejected handler placement can exclude both ends of the next span.
        first, last = start + period, start + 3 * period
        space = Space([PermissionRange(first, last + 8, 5)])
        assert _trampoline(hook, space, isa, target, {first, last}).address == first + period


@pytest.mark.parametrize("source,start,at,after", [
    ("ands r1,pc,pc,lsr #1", 0x600000, 0x600008, 8),
    ("bics r1,pc,pc,lsl #1", 0x600000, 0x600010, 4),
    ("orrs r1,pc,pc,ror #16", 0x600000, 0x600020, 4),
    ("eors r1,pc,pc,ror #16", 0x600000, 0x640004, 4),
    ("teq pc,pc,ror #16", 0x40003FF8, 0x40043FFC, 4),
    ("adds r1,pc,pc,ror #16", 0x600000, 0x63FFFC, 4),
    ("adc r1,pc,pc,ror #16", 0x600000, 0x63FFFC, 4),
    ("cmp pc,pc,ror #16", 0x40003FF8, 0x40043FFC, 4),
    ("rscs r1,pc,pc,ror #16", 0x600000, 0x640004, 4),
])
def test_arm_pc_shift_two_inputs(tmp_path: Path, source: str, start: int, at: int, after: int) -> None:
    """Both operands read PC. Neither free-range endpoint preserves their combination."""
    target = arm_target("armv7a")
    isa = create_isa(target.isa)
    raw = _assemble(tmp_path, isa.name, source)
    item = isa.disassemble(Image(raw, start), start)
    hook = Hook("transform", start, (item,), b"")
    assert [isa.can_encode(item, pc) for pc in (at - 4, at, at + after)] == [False, True, False]
    space = Space([PermissionRange(at - 4, at + after + 8, 5)])
    assert _trampoline_space_error(hook, space, isa, target) is None
    fragment = _trampoline(hook, space, isa, target)
    assert fragment.address == at and fragment.data[:4] == raw
    for invalid in (at - 4, at + after):
        only = Space([PermissionRange(invalid, invalid + 8, 5)])
        assert _trampoline_space_error(hook, only, isa, target) is not None
        with pytest.raises(ValueError):
            _trampoline(hook, only, isa, target)


@pytest.mark.parametrize("compact", [False, True])
def test_arm_pc_shift_extended_trampoline(tmp_path: Path, compact: bool) -> None:
    """An unchanged LSR can fit at the next load page even when ADR cannot."""
    target = arm_target("armv7a")
    isa = create_isa(target.isa)
    first = 0x08010000
    start = first - 4
    source = ".arm\n.global _start\n_start: lsr r1,pc,#4\n"
    elf = ELF(build(tmp_path, source, "cortex-a9", state="arm", base=start))
    item = isa.disassemble(elf, start)
    hook = Hook("transform", start, (item,), b"")
    growth = Growth(elf, compact=compact)
    space = Space([], growth)
    fragment = _trampoline(hook, space, isa, target)
    assert fragment.address == first and fragment.data[:4] == item.original_data
    assert growth.sections[5].used == 8
    retry = _trampoline(hook, Space([], Growth(elf, compact=compact)), isa, target, {first})
    assert retry.address == first + 4 and retry.data[:4] == item.original_data


@pytest.mark.parametrize("source,value", [
    ("mov r1,pc", 0x1008), ("add r1,pc,#4", 0x100C), ("orr r1,pc,#4", 0x100C),
    ("adchi r1,pc,#0", 0x1009),
])
def test_arm_pc_movw_trampoline(tmp_path: Path, source: str, value: int) -> None:
    target = arm_target("armv7a")
    isa = create_isa(target.isa)
    start, at = 0x1000, 0x234564
    data = _assemble(tmp_path, isa.name, source)
    hook = Hook("transform", start, (isa.disassemble(Image(data, start), start),), b"")
    assert _trampoline_window(hook, isa, target).allowed_starts is None
    space = Space([PermissionRange(at, at + 8, 5)])
    assert _trampoline_space_error(hook, space, isa, target) is None
    mnemonic = "movwhi" if source.startswith("adchi") else "movw"
    assert _trampoline(hook, space, isa, target).data[:4] == _assemble(tmp_path, isa.name, f"{mnemonic} r1,#{value}")


@pytest.mark.parametrize("source,result", [("adc r1,pc,pc", 0x800010), ("adc r1,pc,#4", 0x40000C)])
def test_arm_pc_carry_trampoline(tmp_path: Path, source: str, result: int) -> None:
    target = arm_target("armv7a")
    isa = create_isa(target.isa)
    start, at = 0x400000, result - 8 - 1040
    data = _assemble(tmp_path, isa.name, source)
    hook = Hook("transform", start, (isa.disassemble(Image(data, start), start),), b"")
    space = Space([PermissionRange(at - 4, at + 12, 5)])
    fragment = _trampoline(hook, space, isa, target)
    assert fragment.address == at
    assert fragment.data[:4] == _assemble(tmp_path, isa.name, "adc r1,pc,#1040")


@pytest.mark.parametrize("name", ["cortex_m3", "cortex_m4", "cortex_m7", "cortex_m33", "armv7a_thumb"])
def test_thumb_pc_trampoline_bounds(name: str) -> None:
    isa, target = create_isa(name), arm_target(name)
    start = 0x1000
    image = Image(bytes.fromhex("7f46 00bf"), start)
    hook = Hook("transform", start, tuple(isa.disassemble(image, pc) for pc in (start, start + 2)), b"")
    for delta in (-1022, -1020, -1018, -4, 4):
        site = start + delta
        space = Space([PermissionRange(site, site + 8, 5)])
        if -1020 <= delta <= 0:
            assert _trampoline_space_error(hook, space, isa, target) is None
            fragment = _trampoline(hook, space, isa, target)
            assert fragment.data[:4] == bytes([-(delta // 4), 0xA7, 0, 0xBF])
        else:
            assert _trampoline_space_error(hook, space, isa, target) is not None
            with pytest.raises(ValueError):
                _trampoline(hook, space, isa, target)


@pytest.mark.parametrize("name", ["cortex_m3", "armv7a_thumb", "armv7a"])
def test_arm_pc_replay(tmp_path: Path, name: str) -> None:
    """Replay the original PC result before returning through a C hook."""
    source = _FIRMWARE.replace("ldr.n r1, literal", "mov r1,pc")
    spare = source[source.index("start spare"):source.index("end spare") + len("end spare")]
    source = source.replace(spare, "").replace("start transform", f"{spare}\n.balign 4\nstart transform")
    elf, _, _, manifest, records, _ = arm_firmware(tmp_path, name, source=source)
    hook, output = tmp_path / "hook.re.c", tmp_path / "patched"
    hook.write_text("int @transform(int x) { return transform(x) + 1; }")
    assert main([str(manifest), str(hook), "-o", str(output)]) == 0
    pc = records["transform"]["start_address"] + (8 if name == "armv7a" else 4)
    assert _run(elf) == (3 + pc) * 2 % 256
    assert _run(_wrap(elf, output, tmp_path / "wrapped")) == ((3 + pc) * 2 + 1) % 256


@pytest.mark.parametrize("operation", ["mov r1,pc", "mov r8,pc", "nop\n    mov r1,pc"])
def test_thumb_pc_impossible_replay(tmp_path: Path, capsys: pytest.CaptureFixture[str], operation: str) -> None:
    """Only later free space is available, and narrow ADR cannot subtract."""
    source = _FIRMWARE.replace("ldr.n r1, literal", operation)
    _, _, _, manifest, _, _ = arm_firmware(tmp_path, "cortex_m3", source=source)
    hook, output, receipt = tmp_path / "hook.re.c", tmp_path / "patched", tmp_path / "receipt.yaml"
    output.write_bytes(b"old image")
    receipt.write_bytes(b"old receipt")
    hook.write_text("int @transform(int x) { return transform(x) + 1; }")
    assert main([str(manifest), str(hook), "-o", str(output), "-r", str(receipt)]) == 1
    assert "no possible trampoline placement" in capsys.readouterr().err
    assert output.read_bytes() == b"old image" and receipt.read_bytes() == b"old receipt"


def test_arm_adr_extended_trampoline(tmp_path: Path) -> None:
    """The first location after the ELF load pages can also be in a gap."""
    target = arm_target("armv7a")
    isa = create_isa(target.isa)
    first = 0x08010000
    start = first - 1036
    path = build(tmp_path, ".arm\n.global _start\n_start: add r0,pc,#0\nmov r7,#1\nsvc #0",
                 "cortex-a9", state="arm", base=start)
    elf = ELF(path)
    assert elf.read(start, 4) == bytes.fromhex("00008fe2")
    item = isa.disassemble(elf, start)
    hook = Hook("transform", start, (item,), b"")
    growth = Growth(elf, compact=False)
    fragment = _trampoline(hook, Space([], growth), isa, target)
    assert fragment.address == first + 4
    assert fragment.data == bytes.fromhex("410e4fe2 fa fe ff ea")
    assert growth.sections[5].start == first + 4
    result = tmp_path / "extended"
    expanded = growth.materialize(result)
    expanded.write(start, _assemble(tmp_path, target.isa, "b .+1040"))
    expanded.write(fragment.address, fragment.data)
    expanded.write_to_disk(result)
    assert _run(path) == _run(result) == (start + 8) & 255
    # A failed handler placement can force replay into the next legal slot.
    alternate = _trampoline(hook, Space([], Growth(elf, compact=False)), isa, target, {first + 4})
    assert alternate.address == first + 20


@pytest.mark.parametrize("compact", [False, True])
def test_retry_extended_trampoline(tmp_path: Path, compact: bool) -> None:
    """A failed placement leaves the following instruction boundary available."""
    target = arm_target("armv7a")
    isa = create_isa(target.isa)
    start = 0x08001000
    elf = ELF(build(tmp_path, ".arm\n.global _start\n_start: add r0,r0,#1\n",
                    "cortex-a9", state="arm", base=start))
    hook = Hook("entry", start, (isa.disassemble(elf, start),), b"")
    first = _trampoline(hook, Space([], Growth(elf, compact=compact)), isa, target).address
    growth = Growth(elf, compact=compact)
    alternate = _trampoline(hook, Space([], growth), isa, target, {first, first + 4})
    assert alternate.address == first + 8
    assert alternate.data[:4] == elf.read(start, 4)
    assert growth.sections[5].used == 8


def test_arm_adr_intersect_placements(tmp_path: Path) -> None:
    target = arm_target("armv7a")
    isa = create_isa(target.isa)
    start = 0x400000
    raw = _assemble(tmp_path, target.isa, "add r0,pc,#0\nsub r1,pc,#16")
    items = tuple(isa.disassemble(Image(raw, start), start + i) for i in (0, 4))
    window = _trampoline_window(Hook("value", start, items, b""), isa, target)
    # Both 1040 and 1056 fit. A magnitude of 1036 fails either instruction.
    assert window.allowed_starts is not None
    assert start + 1040 in window.allowed_starts
    assert start + 1020 not in window.allowed_starts
    assert start - 1036 not in window.allowed_starts


def test_arm_adr_pc_trampoline() -> None:
    """ADR fits the middle slot. A predicated branch can reach the target from either side."""
    target, start = arm_target("armv7a"), 0x400000
    isa = create_isa(target.isa)
    item = isa.disassemble(Image(bytes.fromhex("00f08f12"), start), start)
    hook = Hook("transform", start, (item,), b"")
    at = start + 1040
    for site, raw in ((at - 4, "fdfeff1a"), (at, "41fe4f12"), (at + 4, "fbfeff1a")):
        space = Space([PermissionRange(site, site + 8, 5)])
        assert _trampoline_space_error(hook, space, isa, target) is None
        fragment = _trampoline(hook, space, isa, target)
        assert fragment.address == site and fragment.data[:4] == bytes.fromhex(raw)


@pytest.mark.parametrize("rd", ["r0", "pc"])
@pytest.mark.parametrize("start,site,alternate", [(0x400000, 0x1FFFFC, True), (0x412000, 0x208FFC, False)])
def test_arm_pc_carry_shifted_site(tmp_path: Path, rd: str, start: int, site: int, alternate: bool) -> None:
    """Only the first range has an immediate alternative at site + 4."""
    target = arm_target("armv7a")
    isa = create_isa(target.isa)
    raw = _assemble(tmp_path, target.isa, f"adc {rd},pc,#0")
    item = isa.disassemble(Image(raw, start), start)
    hook = Hook("entry", start, (item,), b"")
    assert (site + 8) * 2 == start + 8
    assert [isa.can_encode(item, pc) for pc in (site - 4, site, site + 4)] == [False, True, alternate]
    space = Space([PermissionRange(site - 4, site + 12, 5)])
    fragment = _trampoline(hook, space, isa, target, {site + 4} if alternate else set())
    assert fragment.address == site
    assert fragment.data[:4] == _assemble(tmp_path, target.isa, f"adc {rd},pc,pc")


@pytest.mark.parametrize("source,start,site,expected", [
    ("tst pc,#4", 0x1000, 0x1040, "tst pc,#4"),
    ("orrs r1,pc,#64", 0x1000, 0x1040, "orrs r1,pc,#64"),
    ("adds r1,pc,#1040", 0x400000, 0x400000 - 16, "adds r1,pc,#1056"),
    ("eors r1,pc,#1040", 0x400000, 0x400000 + 32, "eors r1,pc,#1072"),
    ("subs r1,pc,#1040", 0x400000, 0x400000 + 16, "subs r1,pc,#1056"),
    ("rsbs r1,pc,#1040", 0x400000, 0x400000 + 16, "rsbs r1,pc,#1056"),
])
def test_arm_pc_immediate_interior(tmp_path: Path, source: str, start: int, site: int, expected: str) -> None:
    target = arm_target("armv7a")
    isa = create_isa(target.isa)
    raw = _assemble(tmp_path, target.isa, source)
    item = isa.disassemble(Image(raw, start), start)
    hook = Hook("entry", start, (item,), b"")
    assert [isa.can_encode(item, pc) for pc in (site - 4, site, site + 4)] == [False, True, False]
    space = Space([PermissionRange(site - 4, site + 12, 5)])
    assert _trampoline_space_error(hook, space, isa, target) is None
    fragment = _trampoline(hook, space, isa, target)
    assert fragment.address == site
    assert fragment.data[:4] == _assemble(tmp_path, target.isa, expected)


@pytest.mark.parametrize("source", ["tst pc,pc", "cmp pc,r1,lsr #32", "cmn pc,r1,asr #32"])
def test_arm_pc_comparison_window(tmp_path: Path, source: str) -> None:
    """The last positive PC is the only placement preserving N on all paths."""
    target = arm_target("armv7a")
    start, site = 0x7FFFFFE0, 0x7FFFFFF4
    isa = create_isa(target.isa)
    raw = _assemble(tmp_path, target.isa, source)
    item = isa.disassemble(Image(raw, start), start)
    hook = Hook("entry", start, (item,), b"")
    space = Space([PermissionRange(site, site + 16, 5)])
    assert _trampoline_window(hook, isa, target, space).allowed_starts == (site,)
    assert _trampoline_window(hook, isa, target, space, {site}).allowed_starts == ()
    fragment = _trampoline(hook, space, isa, target)
    assert fragment.address == site and fragment.data[:4] == raw


@pytest.mark.parametrize("word,movable", [
    (0xEC9F0A01, True), (0xEC8F0B03, True), (0xEC9F0A02, False), (0xEC8F0B04, False),
])
def test_arm_fp_list_trampoline(word: int, movable: bool) -> None:
    target, start = arm_target("armv7a"), 0x400000
    isa = create_isa(target.isa)
    item = isa.disassemble(Image(word.to_bytes(4, "little"), start), start)
    hook = Hook("transform", start, (item,), b"")
    window = _trampoline_window(hook, isa, target)
    limit = 1020 if movable else 0
    assert window.bounds == (start - limit, start + limit)
    for delta in (-1024, -1020, 1020, 1024):
        space = Space([PermissionRange(start + delta, start + delta + 8, 5)])
        assert (_trampoline_space_error(hook, space, isa, target) is None) == (abs(delta) <= limit)


@pytest.mark.parametrize("op,offset,limit", [
    ("ldrsb r1", 3, 255), ("strh r1", 3, 255), ("strd r2,r3", 3, 255),
    ("vstr s0", 4, 1020), ("vstr d0", 4, 1020),
])
def test_arm_split_literal_trampoline_bounds(tmp_path: Path, op: str, offset: int, limit: int) -> None:
    """DDI 0406C.c A8.8.85, .210, .217 and .413. Split and scaled offsets have different ranges."""
    target = arm_target("armv7a")
    isa = create_isa("armv7a")
    start = 0x8001000

    def assemble(imm: int) -> bytes:
        return _assemble(tmp_path, isa.name, f".fpu vfpv3-d16\n{op},[pc,#{imm}]")

    raw = assemble(offset)
    instruction = isa.disassemble(Image(raw, start), start)
    hook = Hook("transform", start, (instruction,), b"")
    window = _trampoline_window(hook, isa, target)
    assert window.bounds == (start + offset - limit, start + offset + limit)
    low, high = offset - limit, (offset + limit) & ~3
    for delta in (low, high):
        trampoline = _trampoline_at(hook, start + delta, isa, target)
        assert trampoline.data[:4] == assemble(offset - delta)
    for delta in (low - 4, high + 4):
        with pytest.raises(ValueError, match="offset does not fit"):
            _trampoline_at(hook, start + delta, isa, target)


def test_documented_mixed_arm_workflow(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    guide = documentation(["raw-arm"])
    manifest, source, commands = re.findall(r"```(?:yaml|c|sh)\n(.*?)```", guide, re.S)
    path = tmp_path / "firmware.yaml"
    path.write_text(manifest)
    (tmp_path / "hooks.re.c").write_text(source)
    # ARM add r0, r0, #1 and Thumb adds r0, #2, each followed by bx lr.
    image = bytearray(b"\xff" * 4096)
    image[:8] = bytes.fromhex("010080e2 1eff2fe1")
    image[16:20] = bytes.fromhex("0230 7047")
    (tmp_path / "firmware.bin").write_bytes(image)
    measure, plan, build = [line.removeprefix("recr ").split() for line in commands.splitlines()]
    doc = yaml.safe_load(manifest)
    del doc["freed"]
    path.write_text(yaml.safe_dump(doc))
    assert main(["--inspect", "--json", str(path), "adjust", "scale"]) == 0
    entries = json.loads(capsys.readouterr().out)["entries"]
    assert [(e["name"], e["hook"], e["window"]) for e in entries] == [
        ("adjust", "@", [0x8000000, 0x8000004]), ("scale", "@", [0x8000010, 0x8000014]),
    ]
    assert main(["--inspect", str(path), "0x8000002", "0x8000012", "--json"]) == 0
    arm, thumb = json.loads(capsys.readouterr().out)["entries"]
    assert arm["owner"] == "adjust" and arm["instruction_boundary"] is False
    assert thumb["owner"] == "scale" and thumb["instruction_boundary"] is True
    assert main(measure) == 0
    sizes = json.loads(capsys.readouterr().out)
    assert sizes["success"] and set(sizes["requirements"]) == {"rx"}
    assert set(sizes["trampolines"]) == {"adjust"}
    trampoline = sizes["trampolines"]["adjust"]
    assert trampoline["size"] == 8 and trampoline["alignment"] == 4
    assert sizes["requirements"]["rx"]["size"] == sum(s["size"] for s in sizes["sections"]) + 8
    assert all(s["placement_alignment"] >= 4 for s in sizes["sections"])
    hooks = {h["name"]: h for h in sizes["hooks"]}
    for name, state, address, reach, pc, step in (
        ("adjust", "arm", 0x8000000, 1 << 25, 8, 4),
        ("scale", "thumb", 0x8000010, 1 << 24, 4, 2),
    ):
        hook = hooks[name]
        assert hook["entry"] == hook["patch_address"] == address
        assert hook["state"] == state and hook["calls_original"] == (name == "adjust")
        assert hook["destination_bounds"] == [address + pc - reach, address + pc + reach - step]
        assert hook["section"] in {s["name"] for s in sizes["sections"]}
    path.write_text(manifest)
    assert main(plan) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["hooks"] == sizes["hooks"] and report["requirements"] == sizes["requirements"]
    assert report["space"]["rx"]["used"] == sizes["requirements"]["rx"]["size"]
    assert not Path("patched").exists() and not Path("receipt.yaml").exists()
    assert main(build) == 0
    patched = Path("patched").read_bytes()
    assert patched[:4] != image[:4] and patched[16:20] != image[16:20]

    for key, value, diagnostic in (("entry_points", [0x8000020], "entry_points[0]"), ("isa", None, "'isa'")):
        path.write_text(yaml.safe_dump({**doc, key: value}))
        assert main(measure) == 1
        error = capsys.readouterr().err
        assert diagnostic in error and "recr --docs raw-arm" in error
        assert Path("patched").read_bytes() == patched

    # The shared export defaults to ARM, but scale still needs Thumb entry checks.
    receipt = Path("receipt.yaml").read_bytes()
    image[16:22] = bytes.fromhex("18bf 0230 7047")  # IT NE, ADDNE, BX LR
    Path("firmware.bin").write_bytes(image)
    doc = yaml.safe_load(manifest)
    doc["functions"]["scale"]["length"] = 6
    path.write_text(yaml.safe_dump(doc))
    assert main(build) == 1
    assert "cannot move Thumb control flow or an IT block" in capsys.readouterr().err
    assert Path("patched").read_bytes() == patched and Path("receipt.yaml").read_bytes() == receipt


@pytest.mark.parametrize("isa", PROFILES)
@pytest.mark.parametrize("raw_input", (True, False))
def test_arm_hook_and_pointers(tmp_path, isa, raw_input):
    source = _FIRMWARE.replace("    adds r0,#4", "    sadd16 r0,r0,r0\n    adds r0,#4")
    elf, xml, raw, manifest, records, _ = arm_firmware(tmp_path, isa, source=source)
    hook, output, patch, receipt = (tmp_path / name for name in ("hook.re.c", "out", "patch", "receipt"))
    hook.write_text("int @transform(int x) { int (*volatile p)(int) = helper; return p(transform(x)) + 1; }")
    assert _run(elf) == 16
    inputs = [manifest] if raw_input else [elf, xml]
    assert main([*map(str, inputs), str(hook), "-o", str(output), "-p", str(patch), "-r", str(receipt)]) == 0
    image = read_raw_input(manifest).binary if raw_input else Binary(elf)
    assert output.read_bytes() == _apply_patchstream(image, patch.read_bytes(), "I")
    assert output.stat().st_size == (raw if raw_input else elf).stat().st_size
    assert _run(_wrap(elf, output, tmp_path / "wrapped") if raw_input else output) == 37
    assert codezip.main([str(elf), str(xml), "-o", str(output), "--receipt", str(receipt)]) == 0
    freed = {r["address"] for r in yaml.safe_load(receipt.read_text())["freed"]}
    assert freed == {records[name]["start_address"] for name in ("spare", "helper")}
    assert _run(output) == 16


@pytest.mark.parametrize("operation,distance", [
    ("subs pc,pc,#4", 4), ("adds pc,pc,#16", 24), ("adcs pc,pc,#15", 24),
    ("movs pc,pc", 8), ("adds pc,pc,pc,lsr #24", 16),
    ("orr r0,pc,#4", 12), ("eor r0,pc,#4", 12), ("orr pc,pc,#4", 12), ("mov pc,pc", 8),
])
def test_codezip_preserves_static_return(tmp_path: Path, operation: str, distance: int) -> None:
    """Only a static PC expression in unlisted code points to the live function."""
    base = 0x08000000
    handler = 0x40
    live = handler + distance
    elf = build(tmp_path, f"""
        .syntax unified
        .arm
        .text
        .global _start
    _start:
        mov r0,#17
        mov r7,#1
        svc #0
        bx lr  @ Stop the entry walk before the unlisted handler.
        .org {handler}
        {operation}
        .org {live}
        bx lr
        .org 0x80
        bx lr
    """, "cortex-a9", state="arm", base=base)
    metadata, output, receipt = (tmp_path / name for name in ("functions.yaml", "out", "receipt.yaml"))
    metadata.write_text(yaml.safe_dump({"isa": "armv7a", "functions": {
        "live": dict(start_address=base + live, length=4, file_offset=-1),
        "unused": dict(start_address=base + 0x80, length=4, file_offset=-1),
    }}))
    assert codezip.main([str(elf), str(metadata), "-o", str(output), "-r", str(receipt)]) == 0
    assert _run(elf) == _run(output) == 17
    assert Binary(output).read(base + live, 4) == bytes.fromhex("1eff2fe1")
    assert yaml.safe_load(receipt.read_text())["freed"] == [
        dict(address=base + 0x80, length=4, permissions="rx"),
    ]


@pytest.mark.parametrize("transfer", ["blx r3", "adr lr, done; bx r3"])
@pytest.mark.parametrize("thumb", [False, True])
def test_codezip_preserves_a32_mov_movt_target(tmp_path: Path, transfer: str, thumb: bool) -> None:
    base = 0x08000000
    live, unused = base + 0x80, base + 0x88
    elf = build(tmp_path, f"""
        .syntax unified
        .arm
        .text
        .global _start
    _start:
        mov r3,#{0x80 | thumb}
        movt r3,#0x800
        {transfer}
    done:
        mov r7,#1
        svc #0
        .org 0x80
        {".thumb" if thumb else ".arm"}
        mov r0,#27
        bx lr
        .org 0x88
        .arm
        mov r0,#28
        bx lr
    """, "cortex-a9", state="arm", base=base)
    # The caller is absent from the export. No relocation or literal names live.
    metadata, output, receipt = (tmp_path / name for name in ("functions.yaml", "out", "receipt.yaml"))
    metadata.write_text(yaml.safe_dump({"isa": "armv7a", "functions": {
        "live": dict(start_address=live, length=6 if thumb else 8, file_offset=-1),
        "unused": dict(start_address=unused, length=8, file_offset=-1),
    }}))
    original = Binary(elf)
    assert original.read(base, 8) == bytes([0x80 | thumb]) + bytes.fromhex("30a0e3 003840e3")
    assert _run(elf) == 27
    assert codezip.main([str(elf), str(metadata), "-o", str(output), "-r", str(receipt)]) == 0
    assert _run(output) == 27
    assert yaml.safe_load(receipt.read_text()) == {
        "freed": [{"address": unused, "length": 8, "permissions": "rx"}],
    }
    expected = bytearray(elf.read_bytes())
    offset = original.virtual_to_file(unused)
    expected[offset:offset + 8] = b"\xff" * 8
    assert output.read_bytes() == expected


@pytest.mark.parametrize("isa", PROFILES)
@pytest.mark.parametrize("abi", ("softfp", "hard"))
def test_float_argument_and_return(tmp_path, isa, abi):
    load = "vmov.f32 s0,#3.0" if abi == "hard" else "mov r0,#0\n    movt r0,#0x4040"
    transfer = "" if abi == "hard" else "vmov s0,r0"
    result = "" if abi == "hard" else "vmov r0,s0"
    source = _FIRMWARE.replace("movs r0,#3\n    bl transform", f"""{load}
    bl transform
    {transfer}
    vcvt.s32.f32 s0,s0
    vmov r0,s0""")
    source = source[:source.index("    ldr.n")] + f"""    {transfer}
    vadd.f32 s0,s0,s0
    {result}
    bx lr
""" + source[source.index("end transform"):]
    elf, xml, raw, manifest, _, _ = arm_firmware(tmp_path, isa, abi, source)
    root = ET.parse(xml)
    node = root.find("FUNCTIONS/FUNCTION[@NAME='transform']")
    node.find("TYPEINFO_CMT").text = "float transform(float value)"
    node.find("RETURN_TYPE").set("DATATYPE", "float")
    node.find("REGISTER_VAR").set("DATATYPE", "float")
    node.find("REGISTER_VAR").set("REGISTER", "s0" if abi == "hard" else "r0")
    root.write(xml)
    document = yaml.safe_load(manifest.read_text())
    document["functions"]["transform"]["declaration"] = "float transform(float value);"
    manifest.write_text(yaml.safe_dump(document))
    with elf.open("rb") as stream:
        target = executable_target(ELFFile(stream))
    assert target.isa == isa
    assert f"-mfloat-abi={abi}" in target.compiler_flags
    assert read_raw_input(manifest).exports.target.arm.float_abi == abi
    hook, output = tmp_path / "hook.re.c", tmp_path / "output"
    hook.write_text("float @transform(float x) { return transform(x) + 1.0f; }")
    assert _run(elf) == 6
    for inputs in ([elf, xml], [manifest]):
        assert main([*map(str, inputs), str(hook), "-o", str(output)]) == 0
        assert _run(output if inputs[0] == elf else _wrap(elf, output, tmp_path / "wrapped")) == 7


@pytest.mark.parametrize("failure", ("flags", "object", "profile", "raw"))
def test_reject_abi_mismatch_preserves_outputs(tmp_path: Path, capsys, failure):
    elf, xml, _, manifest, _, _ = arm_firmware(tmp_path, "cortex_m4", "hard")
    hook, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    hook.write_text("int @transform(int x) { return transform(x) + 1; }")
    inputs = [str(manifest)] if failure == "raw" else [str(elf), str(xml)]
    args = [*inputs, str(hook), "-o", str(output), "-r", str(receipt)]
    assert main(args) == 0
    before = output.read_bytes(), receipt.read_bytes()
    if failure == "flags":
        image = bytearray(elf.read_bytes())
        image[36:40] = (0x05000200).to_bytes(4, "little")
        elf.write_bytes(image)
        expected = "inconsistent ARM"
    elif failure == "object":
        args += ["--", "-mfloat-abi=softfp"]
        expected = "matching the cortex_m4 ABI"
    elif failure == "profile":
        args += ["--isa", "cortex_m3"]
        expected = "selects 'cortex_m3'"
    else:
        manifest.write_text(manifest.read_text().replace("float_abi: hard", "float_abi: harder"))
        expected = "arm.float_abi"
    assert main(args) == 1
    assert expected in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == before


def _mixed_firmware(tmp_path, thumb_hook=True, *, call_helper=False):
    source = _FIRMWARE.replace("    ldr.n r1, literal", "    movw r1,#5")
    source = source.replace("start helper", ".balign 4\n.arm\n.type helper,%function\nhelper:")
    source = source.replace("end helper", "end helper\n.thumb")
    if not thumb_hook:
        source = source.replace("start transform", ".balign 4\n.arm\n.type transform,%function\ntransform:")
        source = source.replace(".arm\n.type helper,%function\nhelper:", ".thumb\nstart helper")
    if call_helper:
        source = source.replace("    movs r7,#1", "    bl helper\n    movs r7,#1")
    return arm_firmware(tmp_path, "armv7a_thumb", source=source)


@pytest.mark.parametrize("thumb_hook", [True, False])
def test_interworking_hook_calls_other_state(tmp_path, thumb_hook):
    elf, xml, _, _, records, _ = _mixed_firmware(tmp_path, thumb_hook)
    hook, output = tmp_path / "hook.re.c", tmp_path / "output"
    hook.write_text("int @transform(int x) { return helper(transform(x)) + 1; }")
    args = [str(elf), str(xml), str(hook), "-o", str(output)]
    assert _run(elf) == 16
    assert main(args) == 0
    assert _run(output) == 21
    spare = records["spare"]
    assert Binary(output).read(spare["start_address"], spare["length"]) != Binary(elf).read(
        spare["start_address"], spare["length"])
    assert codezip.main([str(elf), str(xml), "-o", str(output)]) == 0
    assert _run(output) == 16
    assert Binary(output).read(spare["start_address"], spare["length"]) == b"\xff" * spare["length"]


def _states(records, thumb_hook):
    arm = "helper" if thumb_hook else "transform"
    for name, record in records.items():
        record["state"] = "arm" if name == arm else "thumb"


def test_raw_arm_blx_to_thumb_import(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    elf, _, raw, manifest, records, _ = _mixed_firmware(tmp_path, thumb_hook=False)
    _states(records, thumb_hook=False)
    spare = records.pop("spare")
    document = yaml.safe_load(manifest.read_text())
    document["functions"] = records
    document["freed"] = [{"address": spare["start_address"], "length": spare["length"], "permissions": "rx"}]
    manifest.write_text(yaml.safe_dump(document))
    hook, output, receipt = (tmp_path / name for name in ("hook.re.c", "patched", "receipt"))
    args = ["--codezipless", str(manifest), str(hook), "-o", str(output), "-r", str(receipt)]
    hook.write_text(r"""
        __attribute__((naked)) int @transform(int x) {
            __asm__("push {r4, lr}\nblx helper\npop {r4, pc}");
        }
    """)
    assert main(args) == 0
    assert output.stat().st_size == raw.stat().st_size
    assert _run(_wrap(elf, output, tmp_path / "patched.elf")) == 7  # helper(3)

    # Map the Thumb import separately to exercise both ends of BLX's reach.
    base = document["regions"][0]["start_address"]
    call = ((spare["start_address"] + 3) & ~3) + 4  # after push
    offset = call - base
    helper = records["helper"]
    image = raw.read_bytes()
    start = helper["start_address"] - base
    raw.write_bytes(image + image[start:start + helper["length"]])
    remote = {"file_offset": len(image), "length": helper["length"]}
    document["regions"].append(remote)

    def build_at(destination: int) -> int:
        remote["start_address"] = helper["start_address"] = destination
        manifest.write_text(yaml.safe_dump(document))
        return main(args)

    for displacement, step in ((-(1 << 25), -2), ((1 << 25) - 2, 2)):
        delta = displacement + 8
        assert build_at(call + delta) == 0
        before = output.read_bytes(), receipt.read_bytes()
        assert before[0][offset:offset + 4] == _assemble(tmp_path, "armv7a", f"blx .{delta:+d}")
        assert build_at(call + delta + step) == 1
        error = capsys.readouterr().err
        assert "R_ARM_CALL" in error and "out of range" in error
        assert (output.read_bytes(), receipt.read_bytes()) == before


def _tmode(xml, records):
    tree = ET.parse(xml)
    values = ET.SubElement(tree.getroot(), "REGISTER_VALUES")
    for record in records.values():
        ET.SubElement(values, "REGISTER_VALUE_RANGE", REGISTER="TMode",
                      VALUE=hex(int(record["state"] == "thumb")),
                      START_ADDRESS=hex(record["start_address"]), LENGTH=hex(record["length"]))
    tree.write(xml)


@pytest.mark.parametrize("thumb_hook", [True, False])
@pytest.mark.parametrize("mode", ["elf", "stripped", "raw", "xml"])
@pytest.mark.parametrize("separate", [False, True])
def test_both_hook_states(tmp_path, thumb_hook, mode, separate):
    elf, xml, raw, manifest, records, _ = _mixed_firmware(tmp_path, thumb_hook, call_helper=True)
    _states(records, thumb_hook)
    document = yaml.safe_load(manifest.read_text())
    if mode in ("xml", "stripped"):
        _tmode(xml, records)
    if mode == "stripped":
        subprocess.run(["arm-none-eabi-strip", "--strip-all", elf], check=True)
    if mode == "xml":
        del document["functions"], document["isa"]
    else:
        document["functions"] = records
    manifest.write_text(yaml.safe_dump(document))
    raw_input = mode in ("raw", "xml")
    inputs = {"raw": [manifest], "xml": [manifest, xml]}.get(mode, [elf, xml])
    hook, output, patch = (tmp_path / name for name in ("hook.re.c", "out", "patch"))
    transform = "int @transform(int x) { return transform(x) + 1; }"
    helper = """
        __attribute__((noinline)) static int adjust(int x) { return x + 7; }
        int @helper(int x) { return adjust(helper(x)); }
    """
    inputs.append(hook)
    if separate:
        hook.write_text("int @helper(int);\n" + transform)
        other = tmp_path / "helper.re.c"
        other.write_text(helper)
        inputs.append(other)
    else:
        hook.write_text(transform + helper)
    assert _run(elf) == 20
    assert main([*map(str, inputs), "-o", str(output), "-p", str(patch)]) == 0
    image = read_raw_input(manifest, xml if mode == "xml" else None).binary if raw_input else Binary(elf)
    assert output.read_bytes() == _apply_patchstream(image, patch.read_bytes(), "I")
    patched = _wrap(elf, output, tmp_path / "wrapped") if raw_input else output
    for name in ("transform", "helper"):
        address = records[name]["start_address"]
        assert Binary(elf).read(address, 4) != Binary(patched).read(address, 4)
    assert _run(patched) == 28


@pytest.mark.parametrize("isa,flag", [
    ("cortex_m4", "-mfpu=vfpv4-d16"), ("cortex_m33", "-mfpu=fpv5-d16"),
    ("armv7a", "-mfpu=neon"), ("armv7a", "-mthumb"),
])
def test_disallow_extension_state_upgrade(tmp_path, capsys, isa, flag):
    elf, xml, _, _, _, _ = arm_firmware(tmp_path, isa, "hard")
    hook = tmp_path / "hook.re.c"
    hook.write_text("int @transform(int x) { return transform(x) + 1; }")
    output = tmp_path / "output"
    assert main([str(elf), str(xml), str(hook), "-o", str(output), "--", flag]) == 1
    assert "cannot load compiled extension" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("isa", ["armv7a", "armv7a_thumb"])
def test_raw_state_must_be_explicit(tmp_path, isa):
    _, xml, raw, manifest, _, _ = arm_firmware(tmp_path, isa)
    document = yaml.safe_load(manifest.read_text())
    del document["functions"]
    manifest.write_text(yaml.safe_dump(document))
    assert read_raw_input(manifest, xml).parsed.isa == isa
    del document["isa"]
    manifest.write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="explicit isa"):
        read_raw_input(manifest, xml)


@pytest.mark.parametrize("isa,option,value,flag", [
    ("cortex_m7", "single_only", True, "-mfpu=fpv5-sp-d16"),
    ("cortex_m33", "dsp", False, "-mcpu=cortex-m33+nodsp"),
    ("armv7a", None, None, "-marm"),
])
def test_raw_arm_options_and_alignment(tmp_path, capsys, isa, option, value, flag):
    _, _, _, manifest, _, _ = arm_firmware(tmp_path, isa, "hard")
    document = yaml.safe_load(manifest.read_text())
    if option:
        document["arm"][option] = value
        manifest.write_text(yaml.safe_dump(document))
    assert flag in read_raw_input(manifest).exports.target.compiler_flags
    hook, output, receipt = (tmp_path / name for name in ("hook.re.c", "out", "receipt"))
    hook.write_text("int @transform(int x) { return transform(x) + 1; }")
    args = [str(manifest), str(hook), "-o", str(output), "-r", str(receipt)]
    assert main(args) == 0
    before = output.read_bytes(), receipt.read_bytes()
    if option:
        document["arm"][option] = int(value)
        diagnostic = f"arm.{option}"
    else:
        document["entry_points"][0] += 2
        diagnostic = "word aligned"
    manifest.write_text(yaml.safe_dump(document))
    assert main(args) == 1
    assert diagnostic in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == before


@pytest.mark.parametrize("fault", ["missing", "state", "data"])
def test_arm_mapping_required(tmp_path, capsys, fault):
    elf, xml, _, _, _, _ = arm_firmware(tmp_path, "armv7a")
    hook, output, receipt = (tmp_path / name for name in ("hook.re.c", "out", "receipt"))
    hook.write_text("int @transform(int x) { return transform(x) + 1; }")
    args = [str(elf), str(xml), str(hook), "-o", str(output), "-r", str(receipt)]
    assert main(args) == 0
    before = output.read_bytes(), receipt.read_bytes()
    if fault == "missing":
        subprocess.run(["arm-none-eabi-strip", "--strip-all", elf], check=True)
        diagnostic = "requires ARM/Thumb mapping symbols"
    elif fault == "state":
        data = bytearray(elf.read_bytes())
        data[24] |= 1  # Tag the A32 entry as Thumb.
        elf.write_bytes(data)
        diagnostic = "state conflicts"
    else:
        root = ET.parse(xml)
        extent = root.find("FUNCTIONS/FUNCTION[@NAME='transform']/ADDRESS_RANGE")
        with elf.open("rb") as stream:
            literal, = ELFFile(stream).get_section_by_name(".symtab").get_symbol_by_name("literal")
        extent.set("END", f"{literal['st_value']:x}")
        root.write(xml)
        diagnostic = "cannot verify ARM/Thumb state"
    assert main(args) == 1
    assert diagnostic in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == before


@pytest.mark.parametrize("isa,load", [
    ("armv7a", "ldr r1,[pc,#-8]"),
    ("armv7a_thumb", "ldr.w r1,[pc,#-4]"),
    ("cortex_m4", "vldr d0,[pc,#-8]"),
])
def test_original_must_not_read_overwritten_entry(tmp_path, capsys, isa, load):
    source = _FIRMWARE.replace("ldr.n r1, literal", load)
    elf, xml, _, _, _, _ = arm_firmware(tmp_path, isa, "hard", source)
    hook = tmp_path / "hook.re.c"
    hook.write_text("int @transform(int x) { return transform(x); }")
    assert main([str(elf), str(xml), str(hook)]) == 1
    assert "literal overlapping" in capsys.readouterr().err


def test_mixed_arm_blx_into_thumb_entry(tmp_path, capsys):
    source = _FIRMWARE.replace("start helper", ".balign 4\n.arm\n .inst 0xfbfffffc\n.thumb\nstart helper")
    elf, xml, _, _, records, _ = arm_firmware(tmp_path, "armv7a_thumb", source=source)
    start = records["transform"]["start_address"]
    assert Binary(elf).read(start + 8, 4) == bytes.fromhex("fcfffffb")  # BLX start + 2
    hook = tmp_path / "hook.re.c"
    hook.write_text("int @transform(int x) { return x; }")
    assert main([str(elf), str(xml), str(hook)]) == 1
    assert "into Thumb entry window" in capsys.readouterr().err
    assert main(["--inspect", "--json", str(elf), str(xml), "transform"]) == 0
    entry, = json.loads(capsys.readouterr().out)["entries"]
    assert entry["hook"] is None
    assert "into Thumb entry window" in entry["forced_error"]["diagnostic"]


def test_arm_fixups_against_gnu_ld(tmp_path):
    base, dest = 0x8001000, 0x8000000
    source = tmp_path / "fixups.s"
    source.write_text("""
.syntax unified
.arm
.text
.global fixture
fixture:
    bl remote
    blx remote
    b remote
    movw r0,#:lower16:remote+4
    movt r0,#:upper16:remote+4
    .word remote
    .word remote - .
""")
    obj, linked = tmp_path / "fixed.o", tmp_path / "output.elf"
    subprocess.run(["arm-none-eabi-as", "-mcpu=cortex-a9", "-o", obj, source], check=True)
    subprocess.run(["arm-none-eabi-ld", "-e", "fixture", "-Ttext", hex(base), f"--defsym=remote={dest}",
                    "-o", linked, obj], check=True)
    with linked.open("rb") as stream:
        expected = ELFFile(stream).get_section_by_name(".text").data()
    target = arm_target("armv7a")
    extension = Object.read(obj, target)
    assert not validate_relocations(extension, {"remote": dest}, target)
    space = Space([PermissionRange(base, base + len(expected), 5)])
    fragment, = place(extension, space, {"remote": dest}, create_isa("armv7a"), target)
    assert fragment.data == expected


@pytest.mark.parametrize("isa", ["cortex_m4", "cortex_m7", "cortex_m33"])
def test_microcontroller_cpu_models(tmp_path, isa):
    import unicorn
    from unicorn import arm_const as arm

    # Execute on the selected M-profile core as well as QEMU's Linux user-mode CPU.
    source = _FIRMWARE.replace("ldr.n r1, literal", "sadd16 r1,r0,r0")
    _, _, raw, manifest, records, _ = arm_firmware(tmp_path, isa, source=source)
    hook, output = tmp_path / "hook.re.c", tmp_path / "out"
    hook.write_text("int @transform(int x) { return transform(x) + 1; }")
    assert main([str(manifest), str(hook), "-o", str(output)]) == 0
    start = records["_start"]["start_address"]
    for path, expected in ((raw, 18), (output, 19)):
        machine = unicorn.Uc(unicorn.UC_ARCH_ARM, unicorn.UC_MODE_THUMB | unicorn.UC_MODE_MCLASS)
        machine.ctl_set_cpu_model(getattr(arm, "UC_CPU_ARM_" + isa.upper()))
        machine.mem_map(start, 4096)
        machine.mem_write(start, path.read_bytes())
        machine.mem_map(0x20000000, 4096)
        machine.reg_write(arm.UC_ARM_REG_SP, 0x20001000)
        machine.reg_write(arm.UC_ARM_REG_R0, 3)
        machine.reg_write(arm.UC_ARM_REG_LR, start | 1)
        machine.emu_start(records["transform"]["start_address"] | 1, start, count=200)
        assert machine.reg_read(arm.UC_ARM_REG_PC) == start
        assert machine.reg_read(arm.UC_ARM_REG_R0) == expected


@pytest.mark.parametrize("fault,diagnostic", [
    ("overlap", "conflicting ARM/Thumb state"),
    ("incomplete", "invalid Ghidra ARM TMode"),
    ("conflict", "conflicts with TMode"),
    ("short", "cannot verify ARM/Thumb state"),
    ("missing", "cannot verify ARM/Thumb state"),
    ("tag", "Thumb-tagged entry point"),
    ("state", "state must be arm or thumb"),
    ("override", "disagrees with the hook instruction state"),
])
def test_mixed_metadata_rejection(tmp_path, capsys, fault, diagnostic):
    elf, xml, _, manifest, records, _ = _mixed_firmware(tmp_path, call_helper=True)
    _states(records, True)
    _tmode(xml, records)
    hook, output, receipt = (tmp_path / name for name in ("hook.re.c", "out", "receipt"))
    hook.write_text("int @transform(int x) { return x; } int @helper(int x) { return x; }")
    document = yaml.safe_load(manifest.read_text())
    document["functions"] = records
    manifest.write_text(yaml.safe_dump(document))
    raw = fault in ("tag", "missing", "state")
    if fault in ("short", "overlap"):
        subprocess.run(["arm-none-eabi-strip", "--strip-all", elf], check=True)
    args = ([str(manifest)] if raw else [str(elf), str(xml)]) + [str(hook), "-o", str(output), "-r", str(receipt)]
    assert main(args) == 0
    before = output.read_bytes(), receipt.read_bytes()
    if raw:
        helper = records["helper"]
        if fault == "missing":
            del helper["state"]
        elif fault == "tag":
            document["entry_points"].append(helper["start_address"] | 1)
        else:
            helper["state"] = "unknown"
        manifest.write_text(yaml.safe_dump(document))
    elif fault == "override":
        args.extend(["--isa", "armv7a_thumb"])
    else:
        tree = ET.parse(xml)
        values = tree.find("REGISTER_VALUES")
        transform = values[1]
        if fault == "overlap":
            ET.SubElement(values, "REGISTER_VALUE_RANGE", {**transform.attrib, "VALUE": "0"})
        elif fault == "incomplete":
            del transform.attrib["LENGTH"]
        elif fault == "short":
            transform.set("LENGTH", hex(records["transform"]["length"] - 1))
        else:
            transform.set("VALUE", "0")
        tree.write(xml)
    assert main(args) == 1
    assert diagnostic in capsys.readouterr().err
    assert before == (output.read_bytes(), receipt.read_bytes())


@pytest.mark.parametrize("thumb,offset", [(True, 0), (True, 2), (False, 0), (False, 2)])
def test_interworking_call_fixup(tmp_path, thumb, offset):
    from dataclasses import replace

    base, destination = 0x8001000, 0x8000000
    if not thumb:
        destination += offset
    mode, other = ("thumb", "arm") if thumb else ("arm", "thumb")
    source = tmp_path / "exchange.s"
    prefix = "nop" if thumb and offset else ""
    explicit = "" if thumb else "blx remote\n    blx remote+2"
    source.write_text(f"""
.syntax unified
.{mode}
.text
.global fixture
.type fixture,%function
fixture:
    {prefix}
    bl remote
    {explicit}
    bx lr
""")
    remote = tmp_path / "remote.s"
    remote.write_text(f"""
.syntax unified
.{other}
.section .remote,"ax"
.global remote
.type remote,%function
remote: bx lr
""")
    obj, target_obj, linked = (tmp_path / name for name in ("local.o", "remote.o", "linked"))
    for name, path in ((source, obj), (remote, target_obj)):
        subprocess.run(["arm-none-eabi-as", "-mcpu=cortex-a9", "-o", path, name], check=True)
    subprocess.run(["arm-none-eabi-ld", "-e", "fixture", "-Ttext", hex(base),
                    f"--section-start=.remote={destination:#x}", "-o", linked, obj, target_obj], check=True)
    with linked.open("rb") as stream:
        expected = ELFFile(stream).get_section_by_name(".text").data()
    target = replace(arm_target("armv7a_thumb" if thumb else "armv7a"), arm_mixed=True)
    extension = Object.read(obj, target)
    if not thumb:
        section, = extension.sections.values()
        # Both values of H occur in the object. Only imm24 contributes to a REL addend.
        assert section.data[:12] == bytes.fromhex("feffffeb fefffffa fefffffb")
        assert [(r.kind, r.addend) for r in section.relocations] == [(CALL, -8)] * 3
    assert not validate_relocations(extension, {"remote": destination}, target)
    space = Space([PermissionRange(base, base + len(expected), 5)])
    fragment, = place(extension, space, {"remote": destination}, create_isa(target.isa), target,
                      thumb_imports=frozenset() if thumb else frozenset({"remote"}))
    assert fragment.data == expected


@pytest.mark.parametrize("word,kind,offset", [
    (0xFAFFFFFE, JUMP24, 0),
    (0xFBFFFFFE, JUMP24, 0),
    (0xEAFFFFFE, CALL, 0),  # B
    (0xFCFFFFFE, CALL, 0),
    (0xE12FFF30, CALL, 0),  # BLX r0
    (0xFAFFFFFE, CALL, 2),
])
def test_invalid_arm_blx_relocation(word: int, kind: int, offset: int) -> None:
    section = Section(".text", bytes(offset) + word.to_bytes(4, "little"), 6, 4)
    relocation = Relocation(offset, kind, Symbol("remote", "SHN_UNDEF", 0), -8)
    with pytest.raises(ValueError, match="unexpected ARM instruction encoding"):
        validate_relocation(section, relocation, thumb=False)


def test_mixed_outline_groups_and_references(tmp_path, monkeypatch, capsys):
    from optimizers import outliner

    build_index = outliner._build_instruction_index

    def check_group(functions, isa, cache):
        assert all(f.arm_state == isa.name for f in functions)
        return build_index(functions, isa, cache)

    monkeypatch.setattr(outliner, "_build_instruction_index", check_group)
    # The Thumb entry calls ARM functions and an ARM driver. Only that
    # driver calls the other Thumb functions. Each set shares an ALU body.
    names = [f"{mode}{n}" for mode in ("arm", "thumb") for n in range(3)]
    source = [".syntax unified", ".text", ".global _start"]
    def function(name, mode, body):
        source.extend([f".{mode}", ".balign 4", f".type {name},%function", f"{name}:", body,
                       f".size {name},.-{name}"])

    function("_start", "thumb", "movs r0,#1; bl arm0; bl arm1; bl arm2; bl driver; movs r7,#1; svc #0; bx lr")
    function("driver", "arm", "push {r4,lr}; bl thumb0; bl thumb1; bl thumb2; pop {r4,pc}")
    for name in names:
        mode = name[:-1]
        add = "add" if mode == "arm" else "adds"
        body = "; ".join(f"{add} r0,r0,#{n}" for n in range(1, 10))
        function(name, mode, "push {r4,lr}; " + body + "; pop {r4,pc}")
    function("unused", "arm", ".rept 64\nadd r0,r0,#1\n.endr\nbx lr")
    elf = build(tmp_path, "\n".join(source) + "\n", "cortex-a9")
    document = {"isa": "armv7a", "functions": {}}
    with elf.open("rb") as stream:
        symbols = ELFFile(stream).get_section_by_name(".symtab")
        for name in [*names, "_start", "driver", "unused"]:
            symbol, = symbols.get_symbol_by_name(name)
            document["functions"][name] = dict(start_address=symbol["st_value"] & ~1,
                                                file_offset=-1, length=symbol["st_size"])
    metadata, out = tmp_path / "mixed.yml", tmp_path / "compacted"
    metadata.write_text(yaml.safe_dump(document))
    assert _run(elf) == 15
    assert codezip.main([str(elf), str(metadata), "-o", str(out)]) == 0
    # Each shared body contains nine additions and a return, 40 ARM bytes and 20 Thumb bytes.
    assert capsys.readouterr().err.splitlines()[-1] == (
        "codezip reclaimed 368 bytes, used 0 bytes for outlined code, "
        "and left 368 bytes free in 5 ranges."
    )
    original, image = Binary(elf), Binary(out)
    for mode, isa, width in (("arm", "armv7a", 4), ("thumb", "armv7a_thumb", 2)):
        sites = [document["functions"][name]["start_address"] + width for name in names if name.startswith(mode)]
        verify_retained_tail(create_isa(isa), original, image, sites, width * 10)
    assert _run(out) == 15


@pytest.mark.parametrize("transfer", [".inst 0xfbfffffb", ".word transform+2", ".inst 0xe320f000"])
def test_mixed_alternate_halfword(tmp_path, transfer):
    source = _FIRMWARE.replace("bl transform", "movw r0,#16").replace("ldr.n r1, literal", "movw r1,#5")
    source = source.replace(
        "start helper", f".balign 4\n.arm\n{transfer}\n.arm\nbx lr\n.thumb\nstart helper")
    elf, xml, _, _, records, _ = arm_firmware(tmp_path, "armv7a_thumb", source=source)
    output = tmp_path / "out"
    start = records["transform"]["start_address"]
    assert codezip.main([str(elf), str(xml), "-o", str(output)]) == 0
    assert create_isa("armv7a_thumb").decode_flows(Binary(elf), start).length == 4
    original = Binary(elf).read(start, 10)
    assert Binary(output).read(start, 10) == (b"\xff" * 10 if "e320f000" in transfer else original)


@pytest.mark.parametrize("transfer", [".inst 0xfafffffc", ".inst 0xfbfffffb", "movw r1,#5", "nop"])
def test_mixed_movt_bypass(tmp_path, transfer):
    from binary.raw import RawBinary, Region
    from ir import Function
    from uplifter import Uplifter

    data = _assemble(tmp_path, "armv7a_thumb", f"""
        movw r3,#0x6d00
        movt r3,#0x217b
        bx lr
        nop
        .arm
        {transfer}
    """)
    base = 0x8000000
    path = tmp_path / "pair.bin"
    path.write_bytes(data)
    image = RawBinary(path, [Region(base, 0, len(data), 5)])
    up = Uplifter("armv7a_thumb", image)
    function = Function("pair", -1, base, 10)
    up.uplift_function(function)
    inputs = up.isa.movt_inputs(image, [function], set(), arm_decoder=create_isa("armv7a"))
    assert inputs == ({base + 4: 0x6d00} if transfer == "nop" else {})


@pytest.mark.parametrize("op,verb", [("ldr", "reads"), ("str", "writes")])
def test_mixed_literal_in_another_hook(tmp_path, capsys, op: str, verb: str):
    source = _FIRMWARE.replace("start transform", "literal_entry:\nstart transform")
    source = source.replace("start helper", ".balign 4\n.arm\n.type helper,%function\nhelper:")
    source = source.replace("adds r0,#4", f"{op} r0, literal_entry").replace("end helper", "end helper\n.thumb")
    elf, xml, _, _, _, _ = arm_firmware(tmp_path, "armv7a_thumb", source=source)
    hook, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    args = [str(elf), str(xml), str(hook), "-o", str(output), "-r", str(receipt)]
    hook.write_text("int @helper(int x) { return helper(x); }")
    assert main(args) == 0
    before = output.read_bytes(), receipt.read_bytes()
    hook.write_text("int @helper(int x) { return helper(x); } int @@transform(int x) { return x; }")
    assert main(args) == 1
    assert f"{verb} a literal overlapping the entry window of 'transform'" in capsys.readouterr().err
    assert before == (output.read_bytes(), receipt.read_bytes())


@pytest.mark.parametrize("thumb,opcode,delta", [
    (True, "bl", 2), (False, "bl", 1), (False, "blx", 1), (False, "b", 0), (True, "b.w", 0),
])
def test_reject_unsafe_exchange(tmp_path, thumb, opcode, delta):
    from dataclasses import replace

    source, obj = tmp_path / "call.s", tmp_path / "call.o"
    source.write_text(f".syntax unified\n.{'thumb' if thumb else 'arm'}\n.text\n{opcode} remote\n")
    subprocess.run(["arm-none-eabi-as", "-mcpu=cortex-a9", "-o", obj, source], check=True)
    target = replace(arm_target("armv7a_thumb" if thumb else "armv7a"), arm_mixed=True)
    extension = Object.read(obj, target)
    imports = {"remote": 0x1000 + delta}
    assert not validate_relocations(extension, imports, target)
    with pytest.raises(ValueError, match="word-aligned ARM|ARM-state destination|halfword-aligned Thumb"):
        place(extension, Space([PermissionRange(0x2000, 0x2100, 5)]), imports, create_isa(target.isa), target,
              thumb_imports=frozenset() if thumb else frozenset({"remote"}))


def test_mixed_extension_requires_separate_code_sections(tmp_path):
    from dataclasses import replace

    source, obj = tmp_path / "two.s", tmp_path / "two.o"
    source.write_text(".syntax unified\n.arm\n.text\nbx lr\n.thumb\nbx lr\n")
    subprocess.run(["arm-none-eabi-as", "-mcpu=cortex-a9", "-o", obj, source], check=True)
    with pytest.raises(ValueError, match="incompatible instruction state"):
        Object.read(obj, replace(arm_target("armv7a"), arm_mixed=True))
