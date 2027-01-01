"""Execute direct MIPS and PowerPC patches and verify the three installed jumps."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shlex

import pytest

from binary.binary import Binary
from ir import Function
from recr import main
from recompiler.patch_mips_ppc import validate_handler
from recompiler.patch_sites import _window
from recompiler.placement import Relocation, Symbol
from recompiler.target import MIPS_TARGETS, PPC_TARGETS, Target
from test import mips_toolchain, powerpc_toolchain
from test.isa.manual_cases import Image
from test.test_recr_mips import _PROGRAM, _firmware
from test.test_recr_powerpc import firmware as powerpc_firmware
from uplifter import Uplifter


_TARGETS = MIPS_TARGETS | PPC_TARGETS


def _destination(image: Binary, pc: int, target: Target) -> int:
    """Decode the jump independently of the patcher's encoder."""
    word = int.from_bytes(image.read(pc, 4), target.byteorder)
    if target.machine == "EM_MIPS":
        assert word >> 26 == 2
        assert image.read(pc + 4, 4) == bytes(4)
        return ((pc + 4) & ~0xfffffff) | ((word & 0x3ffffff) << 2)
    assert word & 0xfc000003 == 0x48000000
    return pc + (word & 0x1fffffc) - (word & 0x2000000)


def _exercise(firmware, raw: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    name, elf, xml, manifest, records, offset = firmware
    target = _TARGETS[name]
    site = records["transform"]["start_address"] + (4 if raw else 0)
    selector = hex(site) if raw else "transform"
    if name in MIPS_TARGETS:
        tools, before, after = mips_toolchain, 19, 27
        setup = ".set noreorder\n.option pic0"
        body, added = "addiu $4,$4,4\n    j __recr_resume_adjust\n    nop", 0x24840004
    else:
        tools, before, after = powerpc_toolchain, 18, 26
        setup = ".abiversion 2" if target.bits == 64 else ""
        body, added = "addi 3,3,4\n    b __recr_resume_adjust", 0x38630004
    assert tools.run(name, elf) == before
    original = Binary(elf)
    size = target.jump_size
    displaced = original.read(site, size)
    source, out, receipt = (tmp_path / part for part in ("change.re.s", "patched", "receipt.yaml"))
    source.write_text(f"""@{{{selector}}} -> adjust expect "{displaced.hex(" ")}"
{setup}
.section .text.adjust,"ax",@progbits
.globl adjust
.type adjust,@function
adjust:
    {body}
.size adjust,.-adjust
""")
    inputs = [str(manifest)] if raw else [str(elf), str(xml)]
    args = [*inputs, str(source), "--cc", shlex.join(tools.compiler(name)), "-o", str(out), "-r", str(receipt)]
    assert main(["--plan", *args]) == 0
    patch, = json.loads(capsys.readouterr().out)["assembly_patches"]
    assert patch["state"] == name
    assert patch["requested_address"] == patch["patch_address"] == site
    assert patch["size"] == size and patch["resume_address"] == site + size
    assert patch["displaced_bytes"] == displaced.hex(" ")
    assert patch["handler"] == "adjust" and patch["continuation"] == "__recr_resume_adjust"
    assert main(args) == 0
    executable = out
    if raw:
        data = bytearray(elf.read_bytes())
        assert out.stat().st_size == (tmp_path / "image.bin").stat().st_size
        data[offset:offset + out.stat().st_size] = out.read_bytes()
        executable = tmp_path / "raw.elf"
        executable.write_bytes(data)
        executable.chmod(0o755)

    patched = Binary(executable)
    handler = _destination(patched, site, target)
    assert handler == patch["handler_address"]
    assert patched.read(handler, 4) == added.to_bytes(4, target.byteorder)
    trampoline = _destination(patched, handler + 4, target)
    assert trampoline == patch["trampoline_address"]
    assert patched.read(trampoline, size) == displaced
    assert _destination(patched, trampoline + size, target) == site + size
    assert patched.read(site + size, 4) == original.read(site + size, 4)
    # transform doubles its intermediate value, then an indirect helper runs.
    # Adding four before the multiply must therefore add eight to the exit status.
    assert tools.run(name, executable) == after

    # Linking jumps share the continuation relocation type but clobber RA/LR.
    saved = out.read_bytes(), receipt.read_bytes()
    source.write_text(source.read_text().replace("j __recr", "jal __recr").replace("b __recr", "bl __recr"))
    assert main(args) == 1
    assert "expected a final" in capsys.readouterr().err
    assert (out.read_bytes(), receipt.read_bytes()) == saved


@pytest.mark.parametrize("name", mips_toolchain.TARGETS)
@pytest.mark.parametrize("raw", [False, True], ids=["elf-symbol", "raw-interior"])
def test_mips_direct_patch(name: str, raw: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Keep the two arithmetic words together before the return and its delay slot.
    program = _PROGRAM.replace("begin transform\n", "begin transform\n    nop\n") if raw else _PROGRAM
    _exercise(_firmware(tmp_path, name, program=program), raw, tmp_path, capsys)


@pytest.mark.parametrize("raw", [False, True], ids=["elf-symbol", "raw-interior"])
def test_powerpc_direct_patch(powerpc_firmware, raw: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _exercise(powerpc_firmware, raw, tmp_path, capsys)


@pytest.mark.parametrize("name", _TARGETS)
def test_continuation_shape(name: str) -> None:
    target = _TARGETS[name]
    mips = name in MIPS_TARGETS
    pc, destination = 0x1000, 0x1080
    relocation = Relocation(4, 4 if mips else 10, Symbol("__recr_resume_adjust", "SHN_UNDEF", 0), 0)
    word = (0x24840004 if mips else 0x38630004).to_bytes(4, target.byteorder)
    tail = (0x08000000 if mips else 0x48000000).to_bytes(4, target.byteorder) + (bytes(4) if mips else b"")
    validate_handler(word + tail, pc, relocation, target, None)
    for invalid in (replace(relocation, offset=0), replace(relocation, kind=1), replace(relocation, addend=4)):
        with pytest.raises(ValueError, match="expected a final"):
            validate_handler(word + tail, pc, invalid, target, None)
    if mips:
        if target.bits == 32:
            odd = (0x44621800).to_bytes(4, target.byteorder)
            validate_handler(odd + tail, pc, relocation, target, None)
            with pytest.raises(ValueError, match="odd"):
                validate_handler(odd + tail, pc, relocation, replace(target, mips_fr=0), None)
        for barrier in (0x40, 0xc0, 0xf):
            with pytest.raises(ValueError, match="straight-line"):
                validate_handler(barrier.to_bytes(4, target.byteorder) + tail, pc, relocation, target, None)
        with pytest.raises(ValueError, match="Release 1"):
            validate_handler((0x7c821040).to_bytes(4, target.byteorder) + tail, pc, relocation,
                             replace(target, march=f"mips{target.bits}"), None)
        with pytest.raises(ValueError, match="nop delay slot"):
            validate_handler(word + tail[:4] + word, pc, relocation, target, None)
    with pytest.raises(ValueError, match="straight-line"):
        validate_handler(tail + tail, pc, replace(relocation, offset=len(tail)), target, None)
    reservation = (0xc0820000 if mips else 0x7c602028).to_bytes(4, target.byteorder)
    with pytest.raises(ValueError, match="straight-line"):
        validate_handler(reservation + tail, pc, relocation, target, None)
    with pytest.raises(ValueError, match="incomplete instruction"):
        validate_handler(word[:3] + tail, pc, replace(relocation, offset=3), target, None)
    incomplete = tail[:4] if mips else (0x06100000).to_bytes(4, target.byteorder)
    with pytest.raises(ValueError, match="incomplete instruction"):
        validate_handler(incomplete + tail, pc, relocation, target, None)
    linked = word + target.jump(pc + 4, destination)
    validate_handler(linked, pc, relocation, target, destination)
    with pytest.raises(ValueError, match="expected a final"):
        validate_handler(linked, pc, relocation, target, destination + 4)


@pytest.mark.parametrize("name", _TARGETS)
def test_unsafe_window(name: str) -> None:
    target = _TARGETS[name]
    mips = name in MIPS_TARGETS
    pc = 0x1000
    preceding = 0x03e00008 if mips else 0x06100000
    ordinary = 0x24840004 if mips else 0x38800010
    reservation = 0xc0820000 if mips else 0x7c602028

    def check(first: int, second: int, *, entry: bool = False, site: int = pc + 4) -> int:
        words = (first, second, ordinary) + ((0x03e00008, 0) if mips else (0x4e800020,))
        image = Image(b"".join(w.to_bytes(4, target.byteorder) for w in words), pc)
        start = pc + 4 if entry else pc
        function = Function("owner", start - pc, start, pc + len(image.data) - start)
        lifter = Uplifter(name, image)
        lifter.uplift_function(function, require_terminator=True)
        return _window(image, function, site, target, lifter)[0].address

    assert check(ordinary, ordinary) == pc + 4
    if mips:
        with pytest.raises(ValueError, match="barrier"):
            check(ordinary, 0xf)
    with pytest.raises(ValueError, match="delay slot" if mips else "suffix"):
        check(preceding, ordinary, entry=True)
    with pytest.raises(ValueError, match="instruction context"):
        check(reservation, ordinary)
    if target.machine == "EM_PPC64":
        assert check(0x3c4c0001, 0x38420000, site=pc) == pc + 8
        with pytest.raises(ValueError, match="protected prefix"):
            check(0x3c4c0001, 0x38420000)


@pytest.mark.parametrize("name", PPC_TARGETS)
def test_powerpc_handler_prefix_placement(name: str) -> None:
    target = PPC_TARGETS[name]
    # PADDI may end at a 64-byte boundary but must never straddle it.
    prefix = b"".join(w.to_bytes(4, target.byteorder) for w in (0x06100000, 0x38800010))
    relocation = Relocation(8, 10, Symbol("__recr_resume_adjust", "SHN_UNDEF", 0), 0)
    validate_handler(prefix + target.jump(0x1040, 0x1080), 0x1038, relocation, target, 0x1080)
    with pytest.raises(ValueError, match="invalid prefixed"):
        validate_handler(prefix + target.jump(0x1044, 0x1080), 0x103c, relocation, target, 0x1080)


@pytest.mark.parametrize("name", mips_toolchain.TARGETS)
def test_mips_patch_read(name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source, output, receipt = (tmp_path / part for part in ("change.re.s", "out", "receipt.yaml"))
    for offset, indirect in ((-1, False), (0, False), (0, True), (-4, True)):
        label = f"transform{offset:+d}"
        if indirect:
            # The scan sees the materialized address but cannot track SUBU.
            read = f"addiu $8,$8,%lo({label})\n    subu $9,$8,$zero\n    lw $9,{abs(offset)}($9)"
        else:
            read = f"lbu $9,%lo({label})($8)"
        program = _PROGRAM.replace("    jal transform", f"""    lui $8,%hi({label})
    {read}
    jal transform""")
        _, elf, xml, _, records, _ = _firmware(tmp_path, name, program=program)
        site = records["transform"]["start_address"]
        source.write_text(f"""@{{transform}} -> adjust expect "{Binary(elf).read(site, 8).hex(" ")}"
.set noreorder
.option pic0
.section .text.adjust,"ax",@progbits
.globl adjust
.type adjust,@function
adjust:
    addiu $4,$4,4
    j __recr_resume_adjust
    nop
.size adjust,.-adjust
""")
        status = main([str(elf), str(xml), str(source), "--cc", shlex.join(mips_toolchain.compiler(name)),
                       "-o", str(output), "-r", str(receipt)])
        if offset == -1:
            assert status == 0
            assert mips_toolchain.run(name, output) == 27
            saved = output.read_bytes(), receipt.read_bytes()
        else:
            assert status == 1
            diagnostic = "address reference" if indirect else "data reference"
            assert diagnostic in capsys.readouterr().err
            assert (output.read_bytes(), receipt.read_bytes()) == saved
