"""C hook windows cannot intercept an explicit A32 return from an exception."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from binary.raw import RawBinary, Region
from diagnostics import Diagnostics
from ir import Function
from isa import create_isa
from parsers.base import ParseResult
from recr import Exports, Hook, _entry_control_references, _replacement_tails, main
from recompiler.arm_target import ArmMapping
from recompiler.target import arm_target
from test.isa.test_arm_profiles import _assemble
from test.test_recr_arm import _mixed_firmware, _states
from test.test_recr_cortex_m3 import _FIRMWARE, arm_firmware


@pytest.mark.parametrize("marker", ["@", "@@"])
@pytest.mark.parametrize("allowed,rejected,offset", [
    ("subs pc,pc,#8", "subs pc,pc,#12", 4),
    ("subsne pc,pc,#8", "subsne pc,pc,#12", 4),
    ("blne transform", "subsne pc,pc,#12", 4),  # A call can enter the hook normally.
    ("subs pc,pc,#8", "subs pc,pc,#10", 4),  # ARM rounds to entry, Thumb to entry + 2.
    ("sbcscc pc,pc,#12", "sbcs pc,pc,#12", 4),  # Only C=1 enters the window.
    ("subs pc,pc,pc,lsr #24", "subs pc,pc,pc,lsr #23", 8),
])
def test_local_exception_return(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], marker: str, allowed: str, rejected: str, offset: int,
) -> None:
    hook, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    hook.write_text(f"int {marker}transform(int x) {{ return transform(x) + 1; }}")
    for operation in (allowed, rejected):
        start, end = _FIRMWARE.index("    ldr.n"), _FIRMWARE.index("end transform")
        body = "    mov r0,r0\n" * (offset // 4) + f"    {operation}\n"
        if "cc " in operation or "ne " in operation:
            body += "    bx lr\n"
        source = _FIRMWARE[:start] + body + _FIRMWARE[end:]
        _, _, _, manifest, records, _ = arm_firmware(tmp_path, "armv7a", source=source)
        entry = records["transform"]["start_address"]
        status = main([str(manifest), str(hook), "-o", str(output), "-r", str(receipt)])
        if operation == allowed:
            assert status == 0
            previous = output.read_bytes(), receipt.read_bytes()
            capsys.readouterr()
        else:
            assert status == 1
            message = capsys.readouterr().err
            if "#10" in operation:
                # The Thumb option already fails uplifting the stated A32 body.
                detail = "not an instruction boundary"
                assert f"{entry + offset:#x} flows to {entry + 2:#x}" in message
            else:
                detail = "control flow into its entry window"
                assert f"from instruction {entry + offset:#x} to {entry:#x}" in message
            assert detail in message
            assert (output.read_bytes(), receipt.read_bytes()) == previous
            assert main(["--inspect", "--json", str(manifest), "transform"]) == 0
            row, = json.loads(capsys.readouterr().out)["entries"]
            assert row["hook"] is None and detail in row["forced_error"]["diagnostic"]


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("marker", ["@", "@@"])
def test_unlisted_exception_return(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], mixed: bool, marker: str,
) -> None:
    """The entry marker accepts calls, but an unlisted handler restores SPSR before reaching the entry."""
    if mixed:
        _, _, raw, manifest, records, _ = _mixed_firmware(tmp_path)
        _states(records, thumb_hook=True)
    else:
        source = _FIRMWARE.replace("ldr.n r1, literal", "movw r1,#5")
        _, _, raw, manifest, records, _ = arm_firmware(tmp_path, "armv7a", source=source)
    document = yaml.safe_load(manifest.read_text())
    document["functions"] = records
    entry = records["transform"]["start_address"]
    spare = records["spare"]
    document["freed"] = [dict(address=spare["start_address"], length=spare["length"], permissions="rx")]
    handler = document["regions"][0]["start_address"] - 64
    image = raw.read_bytes()
    region = dict(start_address=handler, file_offset=len(image), length=4, permissions="rx")
    document["regions"].append(region)
    hook, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    hook.write_text(f"int {marker}transform(int x) {{ return transform(x) + 1; }}")
    for operation, permissions in (("adcscc", "rx"), ("adcs", "r"), ("adcs", "rx")):
        # C=0 gives entry - 1. C=1 can resume the interrupted code at entry.
        code = _assemble(tmp_path, "armv7a", f"{operation} pc,pc,#{entry - handler - 9}")
        raw.write_bytes(image + code)
        region["permissions"] = permissions
        manifest.write_text(yaml.safe_dump(document))
        args = [str(manifest), str(hook), "--codezipless", "-o", str(output), "-r", str(receipt)]
        status = main(args)
        if operation == "adcscc" or permissions == "r":
            assert status == 0
            previous = output.read_bytes(), receipt.read_bytes()
            capsys.readouterr()
        else:
            assert status == 1
            error = capsys.readouterr().err
            assert "entry window" in error and hex(handler) in error and hex(entry) in error
            assert (output.read_bytes(), receipt.read_bytes()) == previous
            assert main(["--inspect", "--json", str(manifest), "transform"]) == 0
            row, = json.loads(capsys.readouterr().out)["entries"]
            assert row["hook"] is None and "entry window" in row["forced_error"]["diagnostic"]


@pytest.mark.parametrize("offset", [0, 2])
def test_mapped_exception_return(tmp_path: Path, capsys: pytest.CaptureFixture[str], offset: int) -> None:
    """Only the A32 instruction is an exception return. The same bits can be data or Thumb code."""
    source = _FIRMWARE.replace("ldr.n r1, literal", "movw r1,#5")
    source = source.replace("start helper", ".balign 4\n.arm\n.type helper,%function\nhelper:")
    source = source.replace("end helper", "end helper\n.thumb")
    hook, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    hook.write_text("int @transform(int x) { return transform(x) + 1; }")
    word = 0xE25FF004 - offset  # SUBS PC,PC,#(4-offset)
    padding = ".hword 0xbf00\n" if offset else ""
    for state, directive in (
        ("data", f".word {word:#x}"),
        ("thumb", f".inst.n {word & 65535:#x}\n.inst.n 0xe25f"),
        ("arm", f".arm\n.inst {word:#x}\n.thumb"),
    ):
        code = source.replace("start transform", f".balign 4\n{directive}\n{padding}start transform")
        elf, xml, _, _, records, _ = arm_firmware(tmp_path, "armv7a_thumb", source=code)
        entry = records["transform"]["start_address"]
        assert entry % 4 == offset
        status = main([str(elf), str(xml), str(hook), "-o", str(output), "-r", str(receipt)])
        if state != "arm":
            assert status == 0
            previous = output.read_bytes(), receipt.read_bytes()
            capsys.readouterr()
        else:
            assert status == 1
            error = capsys.readouterr().err
            assert "exception return" in error and hex(entry) in error and hex(entry - 4 - offset) in error
            assert (output.read_bytes(), receipt.read_bytes()) == previous


@pytest.mark.parametrize("word", [0xE25FF000, 0xE1B0F00F, 0xE2DFF000])
@pytest.mark.parametrize("permissions,state", [(5, None), (5, "$a"), (5, "$t"), (5, "$d"), (4, None)])
def test_exception_return_replacement_tail(
    tmp_path: Path, word: int, permissions: int, state: str | None,
) -> None:
    """A missing handler can resume at the sole word available after a replacement's entry jump."""
    isa = create_isa("armv7a")
    path = tmp_path / "image"
    path.write_bytes(word.to_bytes(4, "little") + bytes.fromhex("0000a0e1 1eff2fe1"))
    image = RawBinary(path, [Region(0x1000, 0, 4, permissions), Region(0x1004, 4, 8, 5)])
    function = Function("target", 4, 0x1004, 8)
    hooks = [Hook("target", 0x1004, (), b"")]
    parsed = ParseResult(isa.name, [function])
    exports = Exports({}, {}, {}, [], set(), target=arm_target(isa.name))
    mapping = ArmMapping(((0x1000, 0x1004, state),), isa.name, False) if state else None
    known = permissions == 5 and state in (None, "$a")
    expected = [(0x1000, 0x1008, "exception return")] if known else []
    assert list(_entry_control_references(image, isa, 0x1000, 0x1004, {0x1008}, mapping)) == expected

    def tails(imports: dict[str, int]) -> dict[str, tuple[int, int]]:
        return _replacement_tails(hooks, {"target": function}, imports, parsed, exports, image, isa,
                                  Diagnostics("recr"), verbose=False, mapping=mapping)

    assert tails({"target": 0x1004}) == {}  # The hook imports the original, preserving its body.
    if known:
        with pytest.raises(ValueError, match="replacement body of 'target'.*exception return from 0x1000 to 0x1008"):
            tails({})
    else:
        assert tails({}) == {"target": (0x1008, 0x100C)}


@pytest.mark.parametrize("marker", ["@", "@@"])
def test_unlisted_return_replacement_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], marker: str,
) -> None:
    """A whole-body replacement must not reuse the continuation of an unlisted executable handler."""
    source = _FIRMWARE.replace("ldr.n r1, literal", "movw r1,#5")
    _, _, raw, manifest, records, _ = arm_firmware(tmp_path, "armv7a", source=source)
    target = records["transform"]
    entry = target["start_address"]
    document = yaml.safe_load(manifest.read_text())
    handler = document["regions"][0]["start_address"] - 64
    image = raw.read_bytes()
    region = dict(start_address=handler, file_offset=len(image), length=4)
    document["regions"].append(region)
    hook, output, receipt = (tmp_path / name for name in ("hook.re.c", "output", "receipt"))
    hook.write_text(f"int {marker}transform(int x) {{ return 17; }}")
    for offset, permissions in ((target["length"], "rx"), (4, "r"), (4, "rx")):
        region["permissions"] = permissions
        raw.write_bytes(image + _assemble(tmp_path, "armv7a", f"adds pc,pc,#{entry + offset - handler - 8}"))
        manifest.write_text(yaml.safe_dump(document))
        status = main([str(manifest), str(hook), "-o", str(output), "-r", str(receipt)])
        if permissions == "r" or offset == target["length"]:
            assert status == 0
            previous = output.read_bytes(), receipt.read_bytes()
            capsys.readouterr()
        else:
            assert status == 1
            error = capsys.readouterr().err
            assert "reference into replacement body" in error and "exception return" in error
            assert hex(handler) in error and hex(entry + offset) in error
            assert (output.read_bytes(), receipt.read_bytes()) == previous
