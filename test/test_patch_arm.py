"""Execute direct assembly patches for each ARM profile and verify all three jumps."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shlex
from types import SimpleNamespace

from capstone import CS_ARCH_AARCH64, CS_ARCH_ARM, CS_MODE_ARM, CS_MODE_LITTLE_ENDIAN, CS_MODE_THUMB, Cs
import pytest
import yaml

from binary.binary import Binary
from ir import Address, BasicBlock, Function
from isa import create_isa
from recr import main
from recompiler.arm_target import ARM_ISAS, M_PROFILE
from recompiler.patch_arm import check_reads, literal_span, validate_handler, validate_window
from recompiler.placement import Relocation, Symbol
from recompiler.target import AARCH64, CORTEX_M3, Target, arm_target
from test.aarch64_toolchain import compiler, run
from test.isa.test_cortex_m3 import Image
from test.test_recr_aarch64 import _PROGRAM, _firmware
from test.test_recr_arm import _mixed_firmware
from test.test_recr_cortex_m3 import _FIRMWARE, _run, _wrap, arm_firmware


def _handler(isa: str, name: str = "adjust") -> str:
    if isa == "aarch64":
        state, add, branch = "", "add w0, w0, #7", "b"
    elif isa == "armv7a":
        state, add, branch = ".syntax unified\n.arm", "add r0, r0, #7", "b"
    else:
        state, add, branch = ".syntax unified\n.thumb\n.thumb_func", "add.w r0, r0, #7", "b.w"
    return f"""
    .section .text.{name},"ax",%progbits
    .balign 4
    .global {name}
    .type {name},%function
    {state}
{name}:
    {add}
    {branch} __recr_resume_{name}
    .size {name}, .-{name}
"""


def _landings(original: Binary, patched: Binary, patch: dict, site: int, isa: str, size: int = 4) -> None:
    handler = patch["handler_address"]
    trampoline = patch["trampoline_address"]
    assert patch["state"] == isa
    assert patch["patch_address"] == site
    assert patch["size"] == size and patch["resume_address"] == site + size
    assert patch["displaced_bytes"] == original.read(site, size).hex(" ")
    # Capstone computes the destinations independently of recr's branch fields.
    if isa == "aarch64":
        engine, add = Cs(CS_ARCH_AARCH64, CS_MODE_LITTLE_ENDIAN), "001c0011"
    elif isa == "armv7a":
        engine, add = Cs(CS_ARCH_ARM, CS_MODE_ARM), "070080e2"
    else:
        engine, add = Cs(CS_ARCH_ARM, CS_MODE_THUMB), "00f10700"
    engine.detail = True
    assert patched.read(handler, 4) == bytes.fromhex(add)
    for source, dest in ((site, handler), (handler + 4, trampoline), (trampoline + size, site + size)):
        jump, = engine.disasm(patched.read(source, 4), source)
        assert jump.mnemonic in ("b", "b.w") and jump.operands[0].imm == dest
    assert patched.read(site + size, 2) == original.read(site + size, 2)
    # In the entry case, the displaced literal load must still read the
    # original constant, even when the encoded displacement changes.
    decoder = create_isa(isa)
    offset = 0
    while offset < size:
        before = decoder.disassemble(original, site + offset)
        replay = decoder.disassemble(patched, trampoline + offset)
        assert before.length == replay.length
        if span := literal_span(decoder, before):
            assert literal_span(decoder, replay) == span
        else:
            assert replay.original_data == before.original_data
        offset += before.length
    assert offset == size


def _trace_cortex_m(isa: str, start: int, transform: int, code: bytes, patch: dict) -> None:
    # QEMU runs the Linux exit syscall on an A-profile CPU. Exercise each
    # M-profile CPU separately and check the actual sequence of visited PCs.
    import unicorn
    from unicorn import arm_const as arm

    machine = unicorn.Uc(unicorn.UC_ARCH_ARM, unicorn.UC_MODE_THUMB | unicorn.UC_MODE_MCLASS)
    machine.ctl_set_cpu_model(getattr(arm, "UC_CPU_ARM_" + isa.upper()))
    machine.mem_map(start, 4096)
    machine.mem_write(start, code)
    machine.reg_write(arm.UC_ARM_REG_R0, 3)
    machine.reg_write(arm.UC_ARM_REG_LR, start | 1)
    trace = []
    machine.hook_add(unicorn.UC_HOOK_CODE, lambda uc, pc, size, data: trace.append(pc))
    machine.emu_start(transform | 1, start, count=32)
    site = patch["patch_address"]
    handler, replay = patch["handler_address"], patch["trampoline_address"]
    assert trace[trace.index(site):][:7] == [site, handler, handler + 4, replay, replay + 2, replay + 4, site + 4]
    assert machine.reg_read(arm.UC_ARM_REG_PC) == start
    assert machine.reg_read(arm.UC_ARM_REG_R0) == 30


def test_adr_patch_interior_space(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A32 ADR can use SUB #1040, with the handler in the four preceding bytes."""
    from unicorn import Uc, UC_ARCH_ARM, UC_MODE_ARM
    from unicorn.arm_const import UC_ARM_REG_LR, UC_ARM_REG_R0

    base = 0x400000
    image, manifest, patch, output, receipt = (tmp_path / name for name in (
        "original", "input.yaml", "probe.re.s", "patched", "receipt",
    ))
    # ADD r0,pc,#0 and BX lr. The result must remain the original PC+8.
    image.write_bytes(bytes.fromhex("00008fe2 1eff2fe1").ljust(1060, b"\0"))
    stamp = {
        "binary": image.name, "isa": "armv7a", "arm": {"float_abi": "soft"},
        "regions": [dict(start_address=base, file_offset=0, length=1060, permissions="rx")],
        "functions": {"value": dict(start_address=base, length=8)},
        "freed": [dict(address=base + 1036, length=16, permissions="rx")],
    }
    manifest.write_text(yaml.safe_dump(stamp))
    patch.write_text("@{value} -> adjust\n" + _handler("armv7a").replace("add r0, r0, #7", ""))
    args = [str(manifest), str(patch), "--codezipless", "-o", str(output), "-r", str(receipt)]
    assert main(["--plan", *args]) == 0
    replay, = json.loads(capsys.readouterr().out)["assembly_patches"]
    assert replay["trampoline_address"] == base + 1040
    assert main(args) == 0
    assert output.read_bytes()[1040:1048] == bytes.fromhex("410e4fe2 fa fe ff ea")
    for path in (image, output):
        cpu = Uc(UC_ARCH_ARM, UC_MODE_ARM)
        cpu.mem_map(base, 4096)
        cpu.mem_write(base, path.read_bytes())
        cpu.reg_write(UC_ARM_REG_LR, base + 128)
        cpu.emu_start(base, base + 128, count=16)
        assert cpu.reg_read(UC_ARM_REG_R0) == base + 8
    prior = output.read_bytes(), receipt.read_bytes()
    stamp["freed"] = [dict(address=base + 1044, length=16, permissions="rx")]
    manifest.write_text(yaml.safe_dump(stamp))
    assert main(args) == 1
    assert "trampoline" in capsys.readouterr().err
    assert (output.read_bytes(), receipt.read_bytes()) == prior


@pytest.mark.parametrize("isa", (*ARM_ISAS, "aarch64"))
@pytest.mark.parametrize("interior", [False, True], ids=["symbol", "address"])
def test_direct_patch_arm(tmp_path: Path, capsys: pytest.CaptureFixture[str], isa: str, interior: bool) -> None:
    if isa == "aarch64":
        elf, xml, _, _, records, _, _ = _firmware(tmp_path)
        args = [str(elf), str(xml), "--cc", shlex.join(compiler())]
        execute, baseline = run, 18
    else:
        elf, xml, _, manifest, records, _ = arm_firmware(tmp_path, isa)
        # Raw metadata selects the exact M-profile, even when two cores
        # have the same ELF architecture attributes.
        args = [str(manifest)] if isa in M_PROFILE else [str(elf), str(xml)]
        execute, baseline = _run, 16
    assert execute(elf) == baseline
    original = Binary(elf)
    site = records["transform"]["start_address"]
    if interior:
        site += create_isa(isa).disassemble(original, site).length
    selector = hex(site) if interior else "transform"
    source, out = tmp_path / "patch.re.s", tmp_path / "out"
    source.write_text(f'@{{{selector}}} -> adjust expect "{original.read(site, 4).hex(" ")}"\n' + _handler(isa))
    receipt = tmp_path / "receipt.yaml"
    args.extend([str(source), "-r", str(receipt)])
    assert main(["--plan", *args]) == 0
    patch, = json.loads(capsys.readouterr().out)["assembly_patches"]
    assert patch["requested_address"] == site
    assert main([*args, "-o", str(out)]) == 0
    executable = _wrap(elf, out, tmp_path / "patched.elf") if isa in M_PROFILE else out
    _landings(original, Binary(executable), patch, site, isa)
    # transform(x) = 2 * (x + 5). The handler adds 7 before the multiply.
    assert execute(executable) == baseline + 14
    if isa in M_PROFILE:
        _trace_cortex_m(
            isa, records["_start"]["start_address"], records["transform"]["start_address"], out.read_bytes(), patch,
        )
    if interior:
        previous = out.read_bytes(), receipt.read_bytes()
        source.write_text(source.read_text().replace("b.w __recr", "bl __recr").replace("b __recr", "bl __recr"))
        assert main([*args, "-o", str(out)]) == 1
        assert "final direct branch" in capsys.readouterr().err
        assert (out.read_bytes(), receipt.read_bytes()) == previous


def test_direct_patch_mixed_arm(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    elf, xml, _, _, records, _ = _mixed_firmware(tmp_path, thumb_hook=True, call_helper=True)
    source, out = tmp_path / "patch.re.s", tmp_path / "out"
    source.write_text(
        "@{transform} -> adjust\n@{helper} -> adjust_arm\n"
        + _handler("armv7a_thumb") + _handler("armv7a", "adjust_arm")
    )
    args = [str(elf), str(xml), str(source)]
    assert _run(elf) == 20
    assert main(["--plan", *args]) == 0
    patches = {p["handler"]: p for p in json.loads(capsys.readouterr().out)["assembly_patches"]}
    assert main([*args, "-o", str(out)]) == 0
    for handler, name, isa in (("adjust", "transform", "armv7a_thumb"), ("adjust_arm", "helper", "armv7a")):
        _landings(Binary(elf), Binary(out), patches[handler], records[name]["start_address"], isa)
    assert _run(out) == 41  # Thumb transform adds 2 * 7 and the A32 helper adds 7.
    source.write_text("@{transform} -> adjust\n" + _handler("armv7a"))
    assert main([*args, "-o", str(out)]) == 1
    assert "requires a handler in armv7a_thumb state" in capsys.readouterr().err
    assert _run(out) == 41


def test_thumb_patch_whole_wide_instruction(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    program = _FIRMWARE.replace("ldr.n r1, literal", "adds r0,#1\n    movw r1,#5")
    elf, _, _, manifest, records, _ = arm_firmware(tmp_path, source=program)
    site = records["transform"]["start_address"]
    source, out = tmp_path / "patch.re.s", tmp_path / "out"
    source.write_text("@{transform} -> adjust\n" + _handler("cortex_m3"))
    args = [str(manifest), str(source)]
    assert main(["--plan", *args]) == 0
    patch, = json.loads(capsys.readouterr().out)["assembly_patches"]
    assert main([*args, "-o", str(out)]) == 0
    executable = _wrap(elf, out, tmp_path / "out.elf")
    patched = Binary(executable)
    _landings(Binary(elf), patched, patch, site, "cortex_m3", 6)
    assert patched.read(site + 4, 2) == bytes.fromhex("00bf")
    assert _run(elf) == 18 and _run(executable) == 32


@pytest.mark.parametrize("pad", ["bti", "bti c", "bti j", "bti jc"])
def test_direct_patch_a64_bti(tmp_path: Path, capsys: pytest.CaptureFixture[str], pad: str) -> None:
    program = _PROGRAM.replace("function transform\n", f"function transform\n    {pad}\n")
    elf, xml, _, _, records, _, _ = _firmware(tmp_path, program=program)
    entry = records["transform"]["start_address"]
    original = Binary(elf)
    source, out = tmp_path / "patch.re.s", tmp_path / "out"
    source.write_text(
        f'@{{transform}} -> adjust expect "{original.read(entry + 4, 4).hex(" ")}"\n' + _handler("aarch64")
    )
    args = [str(elf), str(xml), str(source), "--cc", shlex.join(compiler())]
    assert main(["--plan", *args]) == 0
    patch, = json.loads(capsys.readouterr().out)["assembly_patches"]
    assert patch["requested_address"] == entry
    assert main([*args, "-o", str(out)]) == 0
    patched = Binary(out)
    assert patched.read(entry, 4) == original.read(entry, 4)
    _landings(original, patched, patch, entry + 4, "aarch64")
    assert run(elf) == 18 and run(out) == 32


def test_direct_patch_a64_pac_is_not_bti(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    program = _PROGRAM.replace("function transform\n", "function transform\n    paciasp\n")
    elf, xml, *_ = _firmware(tmp_path, program=program)
    source = tmp_path / "patch.re.s"
    source.write_text("@{transform} -> adjust\n" + _handler("aarch64"))
    assert main(["--plan", str(elf), str(xml), str(source), "--cc", shlex.join(compiler())]) == 1
    assert "context-dependent" in capsys.readouterr().err


_RESUME = Symbol("__recr_resume_adjust", "SHN_UNDEF", 0)
_ARM = arm_target("armv7a")


@pytest.mark.parametrize("target,kind,addend,branch,wrong", [
    (CORTEX_M3, 30, -4, "fff7 febf", "fff7 feff"),  # B.W vs BL
    (_ARM, 29, -8, "feffffea", "feffff1a"),  # B vs BNE
    (AARCH64, 282, 0, "00000014", "00000094"),  # B vs BL
])
def test_arm_terminal_jump(target: Target, kind: int, addend: int, branch: str, wrong: str) -> None:
    code = bytes.fromhex(branch)
    relocation = Relocation(0, kind, _RESUME, addend)
    validate_handler(code, 0, relocation, target, None)
    for invalid in (replace(relocation, kind=0), replace(relocation, addend=addend + 4), replace(relocation, offset=2)):
        with pytest.raises(ValueError, match="final direct branch"):
            validate_handler(code, 0, invalid, target, None)
    with pytest.raises(ValueError, match="unconditional"):
        validate_handler(bytes.fromhex(wrong), 0, relocation, target, None)
    with pytest.raises(ValueError, match="unconditional"):
        validate_handler(code, 0x1000, relocation, target, 0x1004)


@pytest.mark.parametrize("body", ["7047", "00e0", "08bf", "00df", "1ff8"], ids=["bx", "b", "it", "svc", "split"])
def test_arm_handler_prefix(body: str) -> None:
    # 1f f8 followed by the first half of B.W would decode as PLD.
    code = bytes.fromhex(body + " fff7 febf")
    with pytest.raises(ValueError, match="straight-line|falls outside"):
        validate_handler(code, 0, Relocation(2, 30, _RESUME, -4), CORTEX_M3, None)


def test_a64_context_dependent_handler() -> None:
    with pytest.raises(ValueError, match="straight-line"):
        # BTI c requires its original landing context.
        validate_handler(bytes.fromhex("5f2403d5 00000014"), 0, Relocation(4, 282, _RESUME, 0), AARCH64, None)


@pytest.mark.parametrize("isa,code,start,width", [
    ("cortex_m3", "0348", 16, 4),  # LDR r0, [pc, #12]
    ("armv7a", "09009fe5", 17, 4),  # LDR r0, [pc, #9], unaligned
    ("armv7a", "09008fe5", 17, 4),  # STR r0, [pc, #9], unaligned
    ("armv7a", "f820cfe1", 16, 8),  # STRD r2, r3, [pc, #8]
    ("armv7a", "200a9fec", 8, 128),  # VLDMIA pc,{s0-s31}
    ("armv7a", "210b8fec", 8, 128),  # FSTMIAX pc,{d0-d15}
    ("aarch64", "80000098", 16, 4),  # LDRSW x0, pc+16
    ("aarch64", "80000058", 16, 8),  # LDR x0, pc+16
    ("aarch64", "8000009c", 16, 16),  # LDR q0, pc+16
])
def test_external_arm_literal(isa: str, code: str, start: int, width: int) -> None:
    image = Image(bytes.fromhex(code))
    decoder = create_isa(isa)
    lo, hi = image.base, image.base + len(image.data)
    assert literal_span(decoder, decoder.disassemble(image, lo)) == (lo + start, lo + start + width)
    site = SimpleNamespace(binding=SimpleNamespace(label="patch"))
    check_reads(image, decoder, lo, hi, {lo + start + width: site})
    with pytest.raises(ValueError, match="address reference"):
        check_reads(image, decoder, lo, hi, {lo + (start & ~1): site})
    last = (lo + start + width - 1) & (-2 if isa == "cortex_m3" else -4)
    if last > lo + start:
        with pytest.raises(ValueError, match="literal from"):
            check_reads(image, decoder, lo, hi, {last: site})


@pytest.mark.parametrize("code", ["001c0011", "800000d8"], ids=["add", "prfm"])
def test_a64_instruction_without_literal_read(code: str) -> None:
    image = Image(bytes.fromhex(code))
    decoder = create_isa("aarch64")
    assert literal_span(decoder, decoder.disassemble(image, image.base)) is None


@pytest.mark.parametrize("target,code,reason", [
    (CORTEX_M3, "00bf 18bf 0130", "Thumb IT"),
    (CORTEX_M3, "00bf 00bf 51e8 000f", "exclusive"),  # LDREX after the window
    (_ARM, "0000a0e1 0c101fe5", "literal overlapping"),  # LDR r1, [pc,#-12]
    (_ARM, "0000a0e1 0c100fe5", "writes a literal overlapping"),  # STR r1, [pc,#-12]
    (AARCH64, "1f2003d5 c0ffff9c", "literal overlapping"),  # LDR q0, pc-8 spans the site
])
def test_arm_patch_window(target: Target, code: str, reason: str) -> None:
    image = Image(bytes.fromhex(code))
    isa = create_isa(target.isa)
    fn = Function("transform", 0, image.base, len(image.data))
    block = BasicBlock(Address.absolute(image.base), fn)
    fn.basic_blocks.append(block)
    pc = image.base
    while pc < image.base + fn.length:
        item = isa.disassemble(image, pc)
        block.instructions.append(item)
        pc += item.length
    window = tuple(i for i in block.instructions if i.address < image.base + 4)
    with pytest.raises(ValueError, match=reason):
        validate_window(image, fn, window, target, isa)


def test_a64_page_access_overlaps_site() -> None:
    image = Image(bytes.fromhex("00000090 000840f9"))  # ADRP x0, page + LDR x0, [x0, #16]
    decoder = create_isa("aarch64")
    page = image.base & ~4095
    with pytest.raises(ValueError, match="may overlap"):
        check_reads(image, decoder, image.base, image.base + 8, {page + 20: SimpleNamespace(binding=SimpleNamespace(label="site"))})


def test_arm_ehabi_site(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = _FIRMWARE.replace("start transform", "start transform\n.fnstart\n.save {r4,lr}")
    source = source.replace("end transform", "end transform\n.fnend")
    source += "\n.global __aeabi_unwind_cpp_pr0\n.thumb_set __aeabi_unwind_cpp_pr0,_start\n"
    elf, xml, *_ = arm_firmware(tmp_path, source=source)
    patch = tmp_path / "patch.re.s"
    patch.write_text("@{transform} -> adjust\n" + _handler("cortex_m3"))
    assert main(["--requirements", str(elf), str(xml), str(patch)]) == 1
    assert "EHABI unwind" in capsys.readouterr().err


def test_thumb_trailing_padding(tmp_path: Path) -> None:
    _, _, _, manifest, *_ = arm_firmware(tmp_path)
    patch = tmp_path / "patch.re.s"
    body = _handler("cortex_m3").replace("add.w r0, r0, #7", "movw r0, #7\n    nop")
    patch.write_text("@{transform} -> adjust\n" + body)
    assert main(["--plan", str(manifest), str(patch)]) == 0


def test_thumbee_patch_window() -> None:
    from recompiler.patch_sites import _window
    from uplifter import Uplifter

    raw = bytes.fromhex("bff31f8f 0121 0222 bff30f8f 0121 0222 7047")
    image = Image(raw)
    up = Uplifter("armv7a_thumb", image)
    fn = Function("ee", 0, 0x1000, len(raw))
    up.uplift_function(fn)
    target = arm_target("armv7a_thumb")
    assert [i.address for i in _window(image, fn, 0x100c, target, up)] == [0x100c, 0x100e]
    with pytest.raises(ValueError, match="ThumbEE"):
        _window(image, fn, 0x1004, target, up)


def test_thumbee_exclusive_patch_window() -> None:
    from recompiler.patch_sites import _window
    from uplifter import Uplifter

    raw = bytes.fromhex("bff31f8f 52e8001f bff30f8f 0131 00bf bff31f8f 42e80013 bff30f8f 7047")
    image = Image(raw)
    up = Uplifter("armv7a_thumb", image)
    fn = Function("ee", 0, 0x1000, len(raw))
    up.uplift_function(fn)
    with pytest.raises(ValueError, match="exclusive sequence"):
        _window(image, fn, 0x100c, arm_target("armv7a_thumb"), up)
